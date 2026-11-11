"""
Unified Tool Registry for Callable Agent Tools.
Provides standard callable functions with schema definitions.
"""

from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional
from iov_data.schemas import CaseRecord
from .wireless_tools import analyze_signal_profile, analyze_mobility_profile
from .queue_tools import analyze_queue_congestion
from .forwarding_tools import analyze_forwarding_outcomes, analyze_blockchain_reputation


class ToolRegistry:
    """
    Central dispatcher providing callable tools to diagnosis agents.
    """

    @classmethod
    def get_tool_definitions(cls, domain: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Returns JSON-compatible tool schemas for LLM tool calling.
        """
        all_tools = [
            {
                "name": "analyze_signal_profile",
                "domain": "phy",
                "description": "Inspects wireless signal stats (mean/min/variance RSSI) for watchdog, upstream, and downstream links to detect physical fading or interference.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "analyze_mobility_profile",
                "domain": "phy",
                "description": "Computes node speed, acceleration, and heading turns to detect Doppler shift or NLOS street-corner shadowing.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "analyze_queue_congestion",
                "domain": "mac",
                "description": "Analyzes buffer occupancy percent, queue drop counter %, and forwarding latency to determine whether packet loss is due to buffer overflow.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "analyze_forwarding_outcomes",
                "domain": "forwarding",
                "description": "Computes local packet delivery ratio (PDR), drop count, upstream/downstream counter differences, and cross-watchdog consistency.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "analyze_blockchain_reputation",
                "domain": "blockchain",
                "description": "Audits ledger reputation score, payment status, and Proof-of-Relay (PoR) dispute history.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        ]
        if domain:
            return [t for t in all_tools if t["domain"] == domain or domain == "all"]
        return all_tools

    @classmethod
    def execute_tool(cls, tool_name: str, case: CaseRecord) -> Dict[str, Any]:
        """
        Executes a named tool on a CaseRecord.
        """
        if tool_name == "analyze_signal_profile":
            return analyze_signal_profile(case.get_phy_packet())
        elif tool_name == "analyze_mobility_profile":
            return analyze_mobility_profile(case.get_phy_packet())
        elif tool_name == "analyze_queue_congestion":
            return analyze_queue_congestion(case.get_mac_queue_packet())
        elif tool_name == "analyze_forwarding_outcomes":
            return analyze_forwarding_outcomes(case.get_forwarding_packet())
        elif tool_name == "analyze_blockchain_reputation":
            return analyze_blockchain_reputation(case.get_blockchain_packet())
        else:
            raise ValueError(f"Unknown tool name: {tool_name}")
