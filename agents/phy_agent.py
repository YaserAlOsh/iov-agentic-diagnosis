"""
Physical Layer (PHY) Specialist Agent.
Inspects wireless telemetry and radio link quality.
"""

from __future__ import annotations
import json
from typing import Any, Dict
from iov_llm.client import LLMClient
from iov_data.schemas import CaseRecord
from tools.wireless_tools import analyze_signal_profile, analyze_mobility_profile


PHY_SYSTEM_PROMPT = """You are the Physical Layer (PHY) Specialist in an IoV Diagnostic System.
Your job is to analyze wireless telemetry (signal strength, fading, RSSI profiles, mobility) for a monitored vehicle relay.
Determine whether wireless link degradation explains packet loss.
You do NOT accuse the node of being malicious. You only judge whether radio conditions are degraded.

Respond ONLY with valid JSON following this exact schema:
{
  "phy_finding": "supported" | "unsupported" | "uncertain",
  "link_status": "degraded" | "nominal" | "marginal",
  "affected_links": ["upstream", "downstream", "watchdog"],
  "evidence_summary": "Concise factual explanation of signal measurements",
  "confidence": "high" | "medium" | "low"
}
"""


class PHYSpecialistAgent:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def inspect(self, case: CaseRecord) -> Dict[str, Any]:
        phy_packet = case.get_phy_packet()
        sig_stats = analyze_signal_profile(phy_packet)
        mob_stats = analyze_mobility_profile(phy_packet)

        telemetry_summary = {
            "monitored_node": case.monitored_node,
            "duration_s": case.duration_s,
            "signal_statistics": sig_stats,
            "mobility_statistics": mob_stats,
        }

        user_content = f"Case Telemetry for PHY Evaluation:\n{json.dumps(telemetry_summary, indent=2)}"

        response = self.llm.chat(
            messages=[{"role": "user", "content": user_content}],
            system_prompt=PHY_SYSTEM_PROMPT,
            json_mode=True,
        )

        output = response.parsed_json or {
            "phy_finding": "supported" if sig_stats["link_degradation_indicated"] else "unsupported",
            "link_status": "degraded" if sig_stats["link_degradation_indicated"] else "nominal",
            "affected_links": ["downstream" if sig_stats["is_downstream_severely_degraded"] else "upstream"],
            "evidence_summary": "Extracted from deterministic tool fallback.",
            "confidence": "medium",
        }

        output["tokens_used"] = response.total_tokens
        output["latency_ms"] = response.latency_ms
        return output
