"""
MAC and Queue Specialist Agent.
Inspects buffer occupancy, congestion counters, and transmission delays.
"""

from __future__ import annotations
import json
from typing import Any, Dict
from iov_llm.client import LLMClient
from iov_data.schemas import CaseRecord
from tools.queue_tools import analyze_queue_congestion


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


class MACSpecialistAgent:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def inspect(self, case: CaseRecord) -> Dict[str, Any]:
        mac_packet = case.get_mac_queue_packet()
        queue_stats = analyze_queue_congestion(mac_packet)

        telemetry_summary = {
            "monitored_node": case.monitored_node,
            "duration_s": case.duration_s,
            "queue_statistics": queue_stats,
        }

        user_content = f"Case Telemetry for MAC & Queue Evaluation:\n{json.dumps(telemetry_summary, indent=2)}"

        response = self.llm.chat(
            messages=[{"role": "user", "content": user_content}],
            system_prompt=MAC_SYSTEM_PROMPT,
            json_mode=True,
        )

        output = response.parsed_json or {
            "queue_finding": "supported" if queue_stats["congestion_indicated"] else "unsupported",
            "congestion_status": "congested" if queue_stats["congestion_indicated"] else "nominal",
            "queue_drop_severity": "high" if queue_stats["queue_drop_percent"] > 15 else "negligible",
            "evidence_summary": "Extracted from deterministic tool fallback.",
            "confidence": "medium",
        }

        output["tokens_used"] = response.total_tokens
        output["latency_ms"] = response.latency_ms
        return output
