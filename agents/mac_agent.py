"""
MAC and Queue Specialist Agent.
Inspects buffer occupancy, congestion counters, and transmission delays.
"""

from __future__ import annotations
from typing import Any, Dict
from iov_data.schemas import CaseRecord
from .llm_utils import JSONCaller, validate_mac
from .prompts import MAC_SYSTEM_PROMPT, build_mac_prompt, fallback_mac_report  # noqa: F401 (re-exported)


class MACSpecialistAgent:
    def __init__(self, llm_client):
        """llm_client: an LLMClient, or a shared JSONCaller (preferred inside a workflow)."""
        self.caller = JSONCaller.wrap(llm_client)

    def inspect(self, case: CaseRecord) -> Dict[str, Any]:
        prompt = build_mac_prompt(case)
        res = self.caller.call(prompt, validate_mac)
        output = res.parsed if res.ok else fallback_mac_report(prompt.meta["queue_stats"])
        output.update(
            tokens_used=res.tokens, latency_ms=res.latency_ms, llm_calls=res.llm_calls,
            llm_errors=res.errors, fallback_used=not res.ok,
        )
        return output
