"""
3-specialist collaborative workflow ("collaborative_rep"): PHY + MAC + Reputation specialists
feed the Arbitrator. Every evidence domain has a specialist; reputation always reaches the
Arbitrator (no 5%-trigger Python follow-up rule). Prompts: agents/prompts_rep.py (v4-rep).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

from iov_data.schemas import CaseRecord, DiagnosisOutput

from .arbitrator import ArbitratorAgent
from .llm_utils import CONFIDENCE, JSONCaller, _validate
from .mac_agent import MACSpecialistAgent
from .phy_agent import PHYSpecialistAgent
from .prompts_rep import build_arbitrator_rep_prompt, build_reputation_prompt, fallback_reputation_report


def validate_reputation(parsed):
    return _validate(
        parsed,
        {"reputation_finding": {"suspicious", "trusted", "neutral"}, "confidence": CONFIDENCE},
        {"evidence_summary": ""},
    )


class ReputationSpecialistAgent:
    def __init__(self, llm_client):
        self.caller = JSONCaller.wrap(llm_client)

    def inspect(self, case: CaseRecord) -> Dict[str, Any]:
        prompt = build_reputation_prompt(case)
        res = self.caller.call(prompt, validate_reputation)
        output = res.parsed if res.ok else fallback_reputation_report(prompt.meta["chain_stats"])
        output.update(tokens_used=res.tokens, latency_ms=res.latency_ms, llm_calls=res.llm_calls,
                      llm_errors=res.errors, fallback_used=not res.ok)
        return output


class ArbitratorRepAgent(ArbitratorAgent):
    WORKFLOW_NAME = "Track1_Collaborative_3Specialists"

    def _build_prompt(self, case, phy_report, mac_report, extra_reports):
        return build_arbitrator_rep_prompt(case, phy_report, mac_report, extra_reports[0])


class CollaborativeRepWorkflow:
    def __init__(self, llm_client):
        caller = JSONCaller.wrap(llm_client)
        self.phy, self.mac = PHYSpecialistAgent(caller), MACSpecialistAgent(caller)
        self.rep = ReputationSpecialistAgent(caller)
        self.arbitrator = ArbitratorRepAgent(caller, allow_followup_check=False)

    def diagnose_case(self, case: CaseRecord) -> DiagnosisOutput:
        start = time.perf_counter()
        phy, mac, rep = self.phy.inspect(case), self.mac.inspect(case), self.rep.inspect(case)
        d = self.arbitrator.arbitrate(case, phy, mac, extra_reports=[rep])
        d.runtime_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return d

    def diagnose_batch(self, cases: List[CaseRecord]) -> List[DiagnosisOutput]:
        return [self.diagnose_case(c) for c in cases]
