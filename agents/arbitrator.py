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
from .prompts import ARBITRATOR_SYSTEM_PROMPT, build_arbitrator_prompt  # noqa: F401 (re-exported)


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
        tokens_used = phy_report.get("tokens_used", 0) + mac_report.get("tokens_used", 0)

        prompt = build_arbitrator_prompt(
            case, phy_report, mac_report, allow_followup_check=self.allow_followup_check
        )
        tool_calls = prompt.meta["tool_calls"]

        response = self.llm.chat(
            messages=[{"role": "user", "content": prompt.user}],
            system_prompt=prompt.system,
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
