"""
Baseline 3: Single Tool-Using LLM Agent.

One LLM call per case (plus at most one retry) receives the outputs of all five
deterministic evidence tools (signal, mobility, queue, forwarding, blockchain) and
returns the final diagnosis. It uses the same LLMClient (same model, temperature
and token limit) as the Track 1 collaborative workflow, and the same class
definitions and critical rules as the collaborative Arbitrator's prompt.

Differences from the collaborative workflow that the comparison must state (the
comparison does NOT isolate role separation alone):
  * Evidence: same tools and derived statistics, but the single agent always sees
    blockchain reputation; the Arbitrator sees it only when its follow-up fires.
    The single agent is also told which raw fields were missing (the shared
    schema fills missing reputation/PoR/delay with placeholder values).
  * Budget: single agent = 1 LLM call per case (2 on retry); collaborative =
    3 calls per case (PHY, MAC, Arbitrator), no retries.
  * Output handling: the single agent validates the label and maps class +
    confidence to the action tier deterministically; the collaborative Arbitrator
    chooses its own action tier and its labels are not validated.
  * Tool invocation is fixed (all five tools, every case); the LLM does not choose
    tools. The same holds for the collaborative specialists.

Operational reliability:
  * Bounded attempts: at most ``max_attempts`` LLM calls per case (default 2).
    A retry happens only on a transport error/timeout or an invalid output.
  * Output validation: ``behavior_class`` must be one of the 6 allowed labels and
    ``confidence_level`` one of high/medium/low.
  * If every attempt fails, the case is returned as
    ``uncertain_needs_more_evidence`` with ``error_message`` set, so failed
    executions are distinguishable from genuine abstentions and are never a
    confident diagnosis.
  * Action tier / recommended action are derived deterministically from the
    validated class and confidence (``baselines/common.py``), so the LLM cannot
    pair a benign class with a punitive action.
  * Circuit breaker: after ``breaker_threshold`` consecutive cases whose every
    attempt hit a transport error (service down), remaining cases fail fast with
    ``error_message`` "circuit_open" instead of waiting on timeouts.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Tuple

from iov_llm.client import LLMClient
from iov_data.schemas import BEHAVIOR_CLASSES, CaseRecord, DiagnosisOutput
from tools.wireless_tools import analyze_signal_profile, analyze_mobility_profile
from tools.queue_tools import analyze_queue_congestion
from tools.forwarding_tools import analyze_forwarding_outcomes, analyze_blockchain_reputation
from .common import action_for
from .features import extract_features


# Class definitions and critical rules are copied from agents/arbitrator.py so both
# workflows receive the same task definition.
SINGLE_AGENT_SYSTEM_PROMPT = """You are a Centralized Diagnostic Agent for an IoV/VANET network.
You have access to all wireless, queue, forwarding, and blockchain evidence for a monitored relay vehicle.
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
- Fields listed under "missing_evidence" were NOT observed; any value shown for them is a placeholder, not a measurement.

Respond ONLY with valid JSON:
{
  "behavior_class": "...",
  "confidence_level": "high" | "medium" | "low",
  "action_tier": "...",
  "recommended_action": {
    "network_action": "...",
    "payment_action": "...",
    "validation_action": "...",
    "penalty_action": "..."
  },
  "justification": "..."
}
"""

RETRY_NOTE = (
    "Your previous reply was not valid. Reply again with ONLY the JSON object, using exactly one of the "
    "permitted behavior_class values and confidence_level high, medium or low."
)

CONFIDENCE_LEVELS = {"high", "medium", "low"}

TOOL_EVIDENCE_REFS = [
    "tool:analyze_signal_profile",
    "tool:analyze_mobility_profile",
    "tool:analyze_queue_congestion",
    "tool:analyze_forwarding_outcomes",
    "tool:analyze_blockchain_reputation",
]


def validate_output(parsed: Optional[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Return (normalised_output, None) if valid, else (None, reason)."""
    if not isinstance(parsed, dict):
        return None, "response was not a JSON object"
    behavior = str(parsed.get("behavior_class", "")).strip()
    if behavior not in BEHAVIOR_CLASSES:
        return None, f"invalid behavior_class {behavior!r}"
    confidence = str(parsed.get("confidence_level", "")).strip().lower()
    if confidence not in CONFIDENCE_LEVELS:
        return None, f"invalid confidence_level {confidence!r}"
    justification = parsed.get("justification")
    justification = str(justification).strip() if justification else "(no justification given)"
    return {"behavior_class": behavior, "confidence_level": confidence, "justification": justification[:1000]}, None


def missing_evidence(case: CaseRecord) -> List[str]:
    """Raw fields that were absent, derived from the explicit missing flags in baselines/features.py."""
    f = extract_features(case)
    checks = [
        ("blockchain_read.historical_reputation_score", f["reputation_missing"]),
        ("blockchain_read.historical_por_summary", f["por_missing"]),
        ("blockchain_read.payment_status", f["payment_missing"]),
        ("watchdog_direct_observation.avg_forwarding_delay_ms", f["forwarding_delay_missing"]),
        ("node_or_neighbor_query.monitored_node_report.queue_drop_percent", f["queue_drop_missing"]),
        ("other_watchdog_query.watchdog_reports", f["peer_reports_missing"]),
        ("watchdog_direct_observation.packets_overheard_*", f["local_counts_missing"]),
        ("other_watchdog_query.upstream_sent/downstream_received counters", f["counters_missing"]),
        ("watchdog_direct_observation.watchdog_measured_rssi_from_node_dbm_samples", float(f["wd_rssi_count"] == 0)),
        ("node_or_neighbor_query.reported_link_quality_window.upstream_to_monitored_rssi_dbm_samples", float(f["up_rssi_count"] == 0)),
        ("node_or_neighbor_query.reported_link_quality_window.monitored_to_downstream_rssi_dbm_samples", float(f["down_rssi_count"] == 0)),
        ("node_or_neighbor_query.monitored_node_report.queue_occupancy_percent_samples", float(f["queue_occ_count"] == 0)),
        ("protocol_message.advertised_mobility_window.speed_samples_mps", float(f["speed_count"] == 0)),
    ]
    return [name for name, flag in checks if flag]


class SingleAgentBaseline:
    def __init__(self, llm_client: LLMClient, max_attempts: int = 2, breaker_threshold: int = 3):
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.llm = llm_client
        self.max_attempts = max_attempts
        self.breaker_threshold = breaker_threshold
        self._consecutive_down = 0  # cases in a row where every attempt was a transport error

    @staticmethod
    def gather_evidence(case: CaseRecord) -> Dict[str, Any]:
        from agents.prompts import maybe_strip_flags

        phy = case.get_phy_packet()
        return {
            "monitored_node": case.monitored_node,
            "session_id": case.session_id,
            "duration_s": case.duration_s,
            "signal_profile": maybe_strip_flags(analyze_signal_profile(phy)),
            "mobility_profile": maybe_strip_flags(analyze_mobility_profile(phy)),
            "queue_profile": maybe_strip_flags(analyze_queue_congestion(case.get_mac_queue_packet())),
            "forwarding_profile": maybe_strip_flags(analyze_forwarding_outcomes(case.get_forwarding_packet())),
            "blockchain_profile": maybe_strip_flags(analyze_blockchain_reputation(case.get_blockchain_packet())),
            "missing_evidence": missing_evidence(case),
        }

    def diagnose_case(self, case: CaseRecord) -> DiagnosisOutput:
        start = time.perf_counter()
        tokens = 0
        llm_calls = 0
        errors: List[str] = []
        result: Optional[Dict[str, Any]] = None
        tool_calls = 0

        try:
            evidence = self.gather_evidence(case)
            tool_calls = len(TOOL_EVIDENCE_REFS)
        except Exception as e:
            evidence = None
            errors.append(f"evidence_tools_failed: {type(e).__name__}: {e}")

        circuit_open = self.breaker_threshold > 0 and self._consecutive_down >= self.breaker_threshold
        if circuit_open:
            errors.append(f"circuit_open: LLM service failed on {self._consecutive_down} consecutive cases; not called")
        transport_failures = 0
        if evidence is not None and not circuit_open:
            messages = [{"role": "user", "content": f"Full Node Telemetry:\n{json.dumps(evidence, indent=2)}"}]
            for attempt in range(1, self.max_attempts + 1):
                llm_calls += 1
                try:
                    response = self.llm.chat(messages=messages, system_prompt=SINGLE_AGENT_SYSTEM_PROMPT, json_mode=True)
                except Exception as e:  # ConnectionError, TimeoutError, HTTP errors, ...
                    errors.append(f"attempt {attempt}: llm_error: {type(e).__name__}: {e}")
                    transport_failures += 1
                    continue
                tokens += response.total_tokens
                result, reason = validate_output(response.parsed_json)
                if result is not None:
                    break
                errors.append(f"attempt {attempt}: invalid_output: {reason}")
                # Show the model its invalid reply once and ask again (bounded by max_attempts).
                messages = messages[:1] + [
                    {"role": "assistant", "content": (response.content or "")[:2000]},
                    {"role": "user", "content": RETRY_NOTE},
                ]

        if not circuit_open and evidence is not None:
            self._consecutive_down = self._consecutive_down + 1 if transport_failures == llm_calls else 0

        if result is not None:
            behavior, confidence = result["behavior_class"], result["confidence_level"]
            justification = result["justification"]
            if errors:  # succeeded after a retry: keep it visible in the trace, but it is not a failed execution
                justification += f" [recovered after {len(errors)} failed attempt(s): {' | '.join(errors)}]"
            error_message = None
        else:
            behavior, confidence = "uncertain_needs_more_evidence", "low"
            justification = "Execution failed; abstaining instead of emitting an unsupported diagnosis."
            error_message = " | ".join(errors) or "unknown failure"
        tier, action = action_for(behavior, confidence)

        return DiagnosisOutput(
            case_id=case.sample_id,
            predicted_behavior=behavior,
            confidence=confidence,
            action_tier=tier,
            recommended_action=action,
            justification=justification,
            evidence_references=list(TOOL_EVIDENCE_REFS) if tool_calls else [],
            runtime_ms=round((time.perf_counter() - start) * 1000.0, 2),
            tool_calls_count=tool_calls,
            tokens_used=tokens,
            llm_calls=llm_calls,
            workflow_name="Baseline_Single_Agent",
            error_message=error_message,  # set only when no valid diagnosis was obtained
        )

    def diagnose_batch(self, cases: List[CaseRecord]) -> List[DiagnosisOutput]:
        return [self.diagnose_case(c) for c in cases]
