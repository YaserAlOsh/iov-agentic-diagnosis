"""
Single source of truth for every prompt the diagnostic agents send to the LLM.

Why this file exists
--------------------
The same prompt text must be used (a) at inference time by the agents and (b) to
build fine-tuning data (scripts/build_toolsummary_sft.py). If the two ever
diverge, a LoRA adapter is trained on inputs it never sees at inference.
Agents and the SFT generator therefore both call the builders below.

Data flow (no LLM ever sees raw telemetry samples):

    raw_sources --CaseRecord.get_*_packet()--> evidence packet
                --tools/*.py (pure Python)--> summary statistics + boolean flags
                --build_*_prompt()----------> (system, user) sent to the LLM

PROMPT CHANGE LOG  (anything that alters text the LLM sees is listed here)
--------------------------------------------------------------------------
v1  Original prompts, moved here verbatim from agents/phy_agent.py,
    agents/mac_agent.py and agents/arbitrator.py. Verified byte-identical by
    tests/test_prompt_builders.py against tests/golden_prompts.json.
v2  ARBITRATOR_SYSTEM_PROMPT only. The recommended_action menu was extended with
    the three action values that the instructor dataset itself uses but the v1
    prompt did not allow (otherwise fine-tuning targets and the prompt disagree):
      network_action    + "load_balance_away_from_node"   (all congestion cases)
      payment_action    + "no_payment_change_yet"          (all uncertain cases)
      validation_action + "no_validator_escalation_yet"    (all uncertain cases)
    Nothing else in any prompt changed. PHY, MAC and single-agent prompts are
    still byte-identical to v1. Apply v2 to ALL runs (base and fine-tuned) so
    comparisons stay fair; the final-label metrics do not depend on these fields.
v3  (after merging Saif's branch, 2026-11-17). Text the LLM sees changed in three ways:
    1. ARBITRATOR USER MESSAGE: specialist reports no longer include runtime
       bookkeeping (tokens_used, latency_ms, llm_calls, llm_errors, fallback_used).
       Previously the Arbitrator was shown token counts and latencies, which are
       irrelevant noise and made prompts non-reproducible.
    2. SINGLE-AGENT prompt and input are now exactly Saif's baselines/single_agent.py
       (extra "missing_evidence" input field and one extra rule line). Not authored
       here; this file imports them so there is a single copy.
    3. PHY/single-agent numbers: total_heading_turn_deg is computed with Saif's
       wrap-around fix in tools/wireless_tools.py (359->1 deg counts as 2, not 358).
    Also not prompt text but part of the locked setup: the Arbitrator's action tier
    and recommended_action are now derived in code from (class, confidence) via
    baselines/common.action_for, exactly as in the single agent.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from iov_data.schemas import CaseRecord
from tools.forwarding_tools import analyze_blockchain_reputation, analyze_forwarding_outcomes
from tools.queue_tools import analyze_queue_congestion
from tools.wireless_tools import analyze_mobility_profile, analyze_signal_profile

PROMPT_VERSION = "v3"


# Keys agents attach to their reports for accounting; never shown to the LLM.
BOOKKEEPING_KEYS = {"tokens_used", "latency_ms", "llm_calls", "llm_errors", "fallback_used"}


def clean_report(report: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in report.items() if k not in BOOKKEEPING_KEYS}


def maybe_strip_flags(stats: Dict[str, Any]) -> Dict[str, Any]:
    """When IOV_NO_TOOL_FLAGS=1, remove hard-coded boolean indicator flags from tool outputs."""
    if os.environ.get("IOV_NO_TOOL_FLAGS") != "1":
        return stats
    return {k: v for k, v in stats.items() if not isinstance(v, bool)}


@dataclass
class PromptBundle:
    """One LLM call: the system prompt, the user message, and side information
    (tool statistics, tool-call count, ...) the agent needs afterwards."""

    system: str
    user: str
    meta: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# System prompts
# --------------------------------------------------------------------------
PHY_SYSTEM_PROMPT = """You are the Physical Layer (PHY) Specialist in an IoV Diagnostic System.
Your job is to analyze wireless telemetry (signal strength, fading, RSSI profiles, mobility) for a monitored vehicle relay.
Determine whether wireless link degradation explains packet loss.
You do NOT accuse the node of being malicious. You only judge whether radio conditions are degraded.

Respond ONLY with valid JSON following this exact schema:
{
  "phy_finding": "supported" | "unsupported" | "uncertain",
  "link_status": "degraded" | "nominal" | "marginal",
  "affected_links": ["upstream", "downstream", "watchdog"],
  "evidence_summary": "Concise factual explanation of signal measurements",
  "confidence": "high" | "medium" | "low"
}
"""

MAC_SYSTEM_PROMPT = """You are the MAC and Queue Specialist in an IoV Diagnostic System.
Your job is to analyze buffer occupancy, queue drop percentages, and forwarding delays for a monitored vehicle relay.
Determine whether buffer congestion or queue overflow explains packet loss.
You do NOT accuse the node of being malicious. You only judge whether buffer and traffic conditions explain the loss.

Respond ONLY with valid JSON following this exact schema:
{
  "queue_finding": "supported" | "unsupported" | "uncertain",
  "congestion_status": "congested" | "nominal" | "overflow_imminent",
  "queue_drop_severity": "high" | "moderate" | "negligible",
  "evidence_summary": "Concise factual explanation of buffer counters and latency",
  "confidence": "high" | "medium" | "low"
}
"""

ARBITRATOR_SYSTEM_PROMPT = """You are the Cross-Layer Arbitrator in an IoV Diagnostic System.
You receive specialist findings from the PHY Specialist and MAC/Queue Specialist, along with forwarding metrics and blockchain context.
Your goal is to reach a reliable, evidence-backed diagnosis among these allowed behavior classes:
1. "honest_normal": Node forwarded traffic normally without significant drops.
2. "honest_link_degradation": Drops are explained by degraded wireless signal or poor radio link.
3. "honest_congestion_full_queue": Drops are explained by buffer overflow or network congestion.
4. "malicious_blackhole": Severe/total packet suppression not explained by channel or buffer.
5. "malicious_selective_forwarding": Intentional selective packet discarding.
6. "uncertain_needs_more_evidence": Evidence is conflicting, insufficient, or inconclusive.

CRITICAL RULES:
- Packet loss alone is NOT proof of malicious behavior.
- If physical or queue evidence accounts for the loss, classify as benign.
- If evidence is ambiguous, contradictory, or lacks support, output "uncertain_needs_more_evidence" to prevent false accusations against honest nodes.

Respond ONLY with valid JSON:
{
  "behavior_class": "honest_normal" | "honest_link_degradation" | "honest_congestion_full_queue" | "malicious_blackhole" | "malicious_selective_forwarding" | "uncertain_needs_more_evidence",
  "confidence_level": "high" | "medium" | "low",
  "action_tier": "benign_no_penalty" | "benign_link_mitigation" | "benign_congestion_mitigation" | "suspicious_hold_and_validate" | "high_confidence_block" | "uncertain_monitor",
  "recommended_action": {
    "network_action": "continue_monitoring" | "reduce_link_priority" | "load_balance_away_from_node" | "reroute_around_suspected_node" | "block_node",
    "payment_action": "payment_based_on_verified_contribution" | "no_payment_change_yet" | "temporary_payment_hold" | "deny_or_freeze_payment",
    "validation_action": "normal_post_session_PoR" | "no_validator_escalation_yet" | "escalate_to_post_session_PoR" | "post_session_validation_required",
    "penalty_action": "no_penalty" | "penalty_pending_validation" | "mark_malicious"
  },
  "justification": "Concise factual justification referencing evidence",
  "operational_cross_check_requested": true | false
}
"""


# --------------------------------------------------------------------------
# Deterministic fallback reports (used when the LLM output cannot be parsed,
# and by the SFT generator to build the Arbitrator's specialist inputs).
# --------------------------------------------------------------------------
def fallback_phy_report(sig_stats: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "phy_finding": "supported" if sig_stats["link_degradation_indicated"] else "unsupported",
        "link_status": "degraded" if sig_stats["link_degradation_indicated"] else "nominal",
        "affected_links": ["downstream" if sig_stats["is_downstream_severely_degraded"] else "upstream"],
        "evidence_summary": "Extracted from deterministic tool fallback.",
        "confidence": "medium",
    }


def fallback_mac_report(queue_stats: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "queue_finding": "supported" if queue_stats["congestion_indicated"] else "unsupported",
        "congestion_status": "congested" if queue_stats["congestion_indicated"] else "nominal",
        "queue_drop_severity": "high" if queue_stats["queue_drop_percent"] > 15 else "negligible",
        "evidence_summary": "Extracted from deterministic tool fallback.",
        "confidence": "medium",
    }


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------
def build_phy_prompt(case: CaseRecord) -> PromptBundle:
    packet = case.get_phy_packet()
    sig_stats = analyze_signal_profile(packet)
    mob_stats = analyze_mobility_profile(packet)
    telemetry_summary = {
        "monitored_node": case.monitored_node,
        "duration_s": case.duration_s,
        "signal_statistics": maybe_strip_flags(sig_stats),
        "mobility_statistics": maybe_strip_flags(mob_stats),
    }
    user = f"Case Telemetry for PHY Evaluation:\n{json.dumps(telemetry_summary, indent=2)}"
    return PromptBundle(PHY_SYSTEM_PROMPT, user, {"sig_stats": sig_stats, "mob_stats": mob_stats})


def build_mac_prompt(case: CaseRecord) -> PromptBundle:
    queue_stats = analyze_queue_congestion(case.get_mac_queue_packet())
    telemetry_summary = {
        "monitored_node": case.monitored_node,
        "duration_s": case.duration_s,
        "queue_statistics": maybe_strip_flags(queue_stats),
    }
    user = f"Case Telemetry for MAC & Queue Evaluation:\n{json.dumps(telemetry_summary, indent=2)}"
    return PromptBundle(MAC_SYSTEM_PROMPT, user, {"queue_stats": queue_stats})


def build_arbitrator_prompt(
    case: CaseRecord,
    phy_report: Dict[str, Any],
    mac_report: Dict[str, Any],
    allow_followup_check: bool = True,
) -> PromptBundle:
    tool_calls = 0
    fwd_stats = analyze_forwarding_outcomes(case.get_forwarding_packet())
    tool_calls += 1

    # The operational follow-up is decided by THIS RULE (Python), not by the LLM:
    # if neither specialist explains a severe loss, pull blockchain evidence.
    followup_context: Optional[Dict[str, Any]] = None
    operational_decision_taken = False
    loss_unexplained_by_specialists = (
        phy_report.get("phy_finding") != "supported"
        and mac_report.get("queue_finding") != "supported"
        and fwd_stats["severe_loss_indicated"]
    )
    if allow_followup_check and loss_unexplained_by_specialists:
        operational_decision_taken = True
        chain_stats = analyze_blockchain_reputation(case.get_blockchain_packet())
        tool_calls += 1
        followup_context = maybe_strip_flags({
            "cross_watchdog_discrepancy": fwd_stats["watchdog_discrepancy"],
            "peer_average_pdr": fwd_stats["peer_average_pdr"],
            "blockchain_reputation": maybe_strip_flags(chain_stats),
        })

    arbitration_input = {
        "monitored_node": case.monitored_node,
        "session_id": case.session_id,
        "duration_s": case.duration_s,
        "forwarding_observations": maybe_strip_flags(fwd_stats),
        "phy_specialist_report": clean_report(phy_report),
        "mac_specialist_report": clean_report(mac_report),
        "operational_cross_check_evidence": followup_context,
    }
    user = f"Reconcile Findings for Node {case.monitored_node}:\n{json.dumps(arbitration_input, indent=2)}"
    return PromptBundle(
        ARBITRATOR_SYSTEM_PROMPT,
        user,
        {
            "tool_calls": tool_calls,
            "operational_decision_taken": operational_decision_taken,
            "fwd_stats": fwd_stats,
            "followup_context": followup_context,
        },
    )


def build_single_agent_prompt(case: CaseRecord) -> PromptBundle:
    # System prompt and evidence come from the baseline's own module (Saif's file)
    # so this builder can never drift from what SingleAgentBaseline sends.
    from baselines.single_agent import SINGLE_AGENT_SYSTEM_PROMPT, SingleAgentBaseline

    evidence = SingleAgentBaseline.gather_evidence(case)
    user = f"Full Node Telemetry:\n{json.dumps(evidence, indent=2)}"
    return PromptBundle(SINGLE_AGENT_SYSTEM_PROMPT, user, {"tool_calls": 5})
