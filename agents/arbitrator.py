"""
Cross-Layer Arbitrator Agent.
Reconciles specialist findings, performs operational cross-checking decisions,
and issues the final diagnosis with uncertainty handling.
"""

from __future__ import annotations
import json
import time
from typing import Any, Dict, List, Optional
from iov_llm.client import LLMClient
from iov_data.schemas import CaseRecord, DiagnosisOutput
from tools.forwarding_tools import analyze_forwarding_outcomes, analyze_blockchain_reputation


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
    "network_action": "continue_monitoring" | "reduce_link_priority" | "reroute_around_suspected_node" | "block_node",
    "payment_action": "payment_based_on_verified_contribution" | "temporary_payment_hold" | "deny_or_freeze_payment",
    "validation_action": "normal_post_session_PoR" | "escalate_to_post_session_PoR" | "post_session_validation_required",
    "penalty_action": "no_penalty" | "penalty_pending_validation" | "mark_malicious"
  },
  "justification": "Concise factual justification referencing evidence",
  "operational_cross_check_requested": true | false
}
"""


class ArbitratorAgent:
    def __init__(self, llm_client: LLMClient, allow_followup_check: bool = True):
        self.llm = llm_client
        self.allow_followup_check = allow_followup_check

    def arbitrate(
        self,
        case: CaseRecord,
        phy_report: Dict[str, Any],
        mac_report: Dict[str, Any],
    ) -> DiagnosisOutput:
        start_time = time.perf_counter()
        tool_calls = 0
        tokens_used = phy_report.get("tokens_used", 0) + mac_report.get("tokens_used", 0)

        fwd_stats = analyze_forwarding_outcomes(case.get_forwarding_packet())
        tool_calls += 1

        # Check if operational follow-up is triggered
        followup_context: Optional[Dict[str, Any]] = None
        operational_decision_taken = False

        # Operational Decision Logic:
        # If specialists cannot explain loss (both unsupported) AND loss is severe,
        # request follow-up cross-check of blockchain reputation and multi-watchdog consistency.
        loss_unexplained_by_specialists = (
            phy_report.get("phy_finding") != "supported"
            and mac_report.get("queue_finding") != "supported"
            and fwd_stats["severe_loss_indicated"]
        )

        if self.allow_followup_check and loss_unexplained_by_specialists:
            operational_decision_taken = True
            chain_stats = analyze_blockchain_reputation(case.get_blockchain_packet())
            tool_calls += 1
            followup_context = {
                "cross_watchdog_discrepancy": fwd_stats["watchdog_discrepancy"],
                "peer_average_pdr": fwd_stats["peer_average_pdr"],
                "blockchain_reputation": chain_stats,
            }

        arbitration_input = {
            "monitored_node": case.monitored_node,
            "session_id": case.session_id,
            "duration_s": case.duration_s,
            "forwarding_observations": fwd_stats,
            "phy_specialist_report": phy_report,
            "mac_specialist_report": mac_report,
            "operational_cross_check_evidence": followup_context,
        }

        user_content = f"Reconcile Findings for Node {case.monitored_node}:\n{json.dumps(arbitration_input, indent=2)}"

        response = self.llm.chat(
            messages=[{"role": "user", "content": user_content}],
            system_prompt=ARBITRATOR_SYSTEM_PROMPT,
            json_mode=True,
        )
        tokens_used += response.total_tokens

        parsed = response.parsed_json or {}
        behavior = parsed.get("behavior_class", "uncertain_needs_more_evidence")
        confidence = parsed.get("confidence_level", "medium")
        action_tier = parsed.get("action_tier", "suspicious_hold_and_validate")
        recommended_action = parsed.get("recommended_action", {})
        justification = parsed.get("justification", "Arbitrator synthesis completed.")

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return DiagnosisOutput(
            case_id=case.sample_id,
            predicted_behavior=behavior,
            confidence=confidence,
            action_tier=action_tier,
            recommended_action=recommended_action,
            justification=justification,
            agent_disagreement=(phy_report.get("phy_finding") != mac_report.get("queue_finding")),
            runtime_ms=round(elapsed_ms, 2),
            tool_calls_count=tool_calls,
            tokens_used=tokens_used,
            workflow_name="Track1_Collaborative" if self.allow_followup_check else "Track1_Ablation_NoFollowup",
        )
