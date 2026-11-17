"""
MAC and Queue Specialist Agent.
Inspects buffer occupancy, congestion counters, and transmission delays.
"""

from __future__ import annotations
from typing import Any, Dict
from iov_llm.client import LLMClient
from iov_data.schemas import CaseRecord
from .prompts import MAC_SYSTEM_PROMPT, build_mac_prompt, fallback_mac_report  # noqa: F401 (re-exported)


class MACSpecialistAgent:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def inspect(self, case: CaseRecord) -> Dict[str, Any]:
        prompt = build_mac_prompt(case)
        response = self.llm.chat(
            messages=[{"role": "user", "content": prompt.user}],
            system_prompt=prompt.system,
            json_mode=True,
        )
        output = response.parsed_json or fallback_mac_report(prompt.meta["queue_stats"])
        output["tokens_used"] = response.total_tokens
        output["latency_ms"] = response.latency_ms
        return output
