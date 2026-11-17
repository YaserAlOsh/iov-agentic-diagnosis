"""
Physical Layer (PHY) Specialist Agent.
Inspects wireless telemetry and radio link quality.
"""

from __future__ import annotations
from typing import Any, Dict
from iov_data.schemas import CaseRecord
from .llm_utils import JSONCaller, validate_phy
from .prompts import PHY_SYSTEM_PROMPT, build_phy_prompt, fallback_phy_report  # noqa: F401 (re-exported)


class PHYSpecialistAgent:
    def __init__(self, llm_client):
        """llm_client: an LLMClient, or a shared JSONCaller (preferred inside a workflow)."""
        self.caller = JSONCaller.wrap(llm_client)

    def inspect(self, case: CaseRecord) -> Dict[str, Any]:
        prompt = build_phy_prompt(case)
        res = self.caller.call(prompt, validate_phy)
        output = res.parsed if res.ok else fallback_phy_report(prompt.meta["sig_stats"])
        # Accounting only; stripped before the report is shown to the Arbitrator.
        output.update(
            tokens_used=res.tokens, latency_ms=res.latency_ms, llm_calls=res.llm_calls,
            llm_errors=res.errors, fallback_used=not res.ok,
        )
        return output
