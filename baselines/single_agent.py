"""
Baseline 3: Single Tool-Using LLM Agent.
Receives all tools and full non-label evidence in a single unified prompt.
Used as the primary comparison against the collaborative multi-agent architecture.
"""

from __future__ import annotations
import json
import time
from typing import List, Optional
from iov_llm.client import LLMClient
from iov_data.schemas import CaseRecord, DiagnosisOutput
from tools.wireless_tools import analyze_signal_profile, analyze_mobility_profile
from tools.queue_tools import analyze_queue_congestion
from tools.forwarding_tools import analyze_forwarding_outcomes, analyze_blockchain_reputation


SINGLE_AGENT_SYSTEM_PROMPT = """You are a Centralized Diagnostic Agent for an IoV/VANET network.
You have access to all wireless, queue, forwarding, and blockchain evidence for a monitored relay vehicle.
Your task is to classify the monitored node behavior, estimate confidence, and choose an action tier.

Permitted behavior classes:
- "honest_normal"
- "honest_link_degradation"
- "honest_congestion_full_queue"
- "malicious_blackhole"
- "malicious_selective_forwarding"
- "uncertain_needs_more_evidence"

Remember:
- Packet loss alone does not imply malicious intent.
- Consider link degradation, congestion, and limited watchdog observability.
- If evidence is conflicting or inconclusive, return "uncertain_needs_more_evidence".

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


class SingleAgentBaseline:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def diagnose_case(self, case: CaseRecord) -> DiagnosisOutput:
        start_time = time.perf_counter()

        # Single agent calls all tools
        sig_stats = analyze_signal_profile(case.get_phy_packet())
        mob_stats = analyze_mobility_profile(case.get_phy_packet())
        queue_stats = analyze_queue_congestion(case.get_mac_queue_packet())
        fwd_stats = analyze_forwarding_outcomes(case.get_forwarding_packet())
        chain_stats = analyze_blockchain_reputation(case.get_blockchain_packet())

        all_evidence = {
            "monitored_node": case.monitored_node,
            "session_id": case.session_id,
            "duration_s": case.duration_s,
            "signal_profile": sig_stats,
            "mobility_profile": mob_stats,
            "queue_profile": queue_stats,
            "forwarding_profile": fwd_stats,
            "blockchain_profile": chain_stats,
        }

        user_content = f"Full Node Telemetry:\n{json.dumps(all_evidence, indent=2)}"

        response = self.llm.chat(
            messages=[{"role": "user", "content": user_content}],
            system_prompt=SINGLE_AGENT_SYSTEM_PROMPT,
            json_mode=True,
        )

        parsed = response.parsed_json or {}
        behavior = parsed.get("behavior_class", "uncertain_needs_more_evidence")
        confidence = parsed.get("confidence_level", "medium")
        action_tier = parsed.get("action_tier", "suspicious_hold_and_validate")
        recommended_action = parsed.get("recommended_action", {})
        justification = parsed.get("justification", "Single agent analysis completed.")

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return DiagnosisOutput(
            case_id=case.sample_id,
            predicted_behavior=behavior,
            confidence=confidence,
            action_tier=action_tier,
            recommended_action=recommended_action,
            justification=justification,
            runtime_ms=round(elapsed_ms, 2),
            tool_calls_count=5,
            tokens_used=response.total_tokens,
            workflow_name="Baseline_Single_Agent",
        )

    def diagnose_batch(self, cases: List[CaseRecord]) -> List[DiagnosisOutput]:
        return [self.diagnose_case(c) for c in cases]
