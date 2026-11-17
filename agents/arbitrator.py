"""
Cross-Layer Arbitrator Agent.
Reconciles specialist findings, performs operational cross-checking decisions,
and issues the final diagnosis with uncertainty handling.

Output handling matches the single-agent baseline (see agents/prompts.py, v3):
the model supplies behavior_class / confidence_level / justification; the action
tier and recommended action are derived in code from (class, confidence); an
invalid reply is retried once and, if it still fails, the case is returned as
an abstention with `error_message` set (a failed execution, not a real answer).
"""

from __future__ import annotations
import time
from typing import Any, Dict
from iov_data.schemas import CaseRecord, DiagnosisOutput
from baselines.common import action_for
from .llm_utils import JSONCaller, validate_arbitrator
from .prompts import ARBITRATOR_SYSTEM_PROMPT, build_arbitrator_prompt  # noqa: F401 (re-exported)


class ArbitratorAgent:
    def __init__(self, llm_client, allow_followup_check: bool = True):
        self.caller = JSONCaller.wrap(llm_client)
        self.allow_followup_check = allow_followup_check

    def arbitrate(
        self,
        case: CaseRecord,
        phy_report: Dict[str, Any],
        mac_report: Dict[str, Any],
    ) -> DiagnosisOutput:
        start_time = time.perf_counter()
        specialist_tokens = phy_report.get("tokens_used", 0) + mac_report.get("tokens_used", 0)
        specialist_calls = phy_report.get("llm_calls", 0) + mac_report.get("llm_calls", 0)
        fallbacks = int(bool(phy_report.get("fallback_used"))) + int(bool(mac_report.get("fallback_used")))

        prompt = build_arbitrator_prompt(
            case, phy_report, mac_report, allow_followup_check=self.allow_followup_check
        )
        res = self.caller.call(prompt, validate_arbitrator)

        if res.ok:
            behavior, confidence = res.parsed["behavior_class"], res.parsed["confidence_level"]
            justification, error_message = res.parsed["justification"], None
            if res.errors:  # recovered on retry: visible in the trace, not a failed execution
                justification += f" [recovered after {len(res.errors)} failed attempt(s): {' | '.join(res.errors)}]"
        else:
            behavior, confidence = "uncertain_needs_more_evidence", "low"
            justification = "Execution failed; abstaining instead of emitting an unsupported diagnosis."
            error_message = " | ".join(res.errors) or "unknown failure"
        tier, action = action_for(behavior, confidence)

        return DiagnosisOutput(
            case_id=case.sample_id,
            predicted_behavior=behavior,
            confidence=confidence,
            action_tier=tier,
            recommended_action=action,
            justification=justification,
            agent_disagreement=(phy_report.get("phy_finding") != mac_report.get("queue_finding")),
            runtime_ms=round((time.perf_counter() - start_time) * 1000.0, 2),
            tool_calls_count=prompt.meta["tool_calls"],
            tokens_used=specialist_tokens + res.tokens,
            llm_calls=specialist_calls + res.llm_calls,
            fallbacks_used=fallbacks,
            workflow_name="Track1_Collaborative" if self.allow_followup_check else "Track1_Ablation_NoFollowup",
            error_message=error_message,
        )
