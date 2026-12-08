"""3-specialist variant (collaborative_rep): prompts, accounting and failure handling (stub LLM)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.collaborative_rep import CollaborativeRepWorkflow  # noqa: E402
from agents.prompts_rep import (ARBITRATOR_REP_SYSTEM_PROMPT, build_arbitrator_rep_prompt,  # noqa: E402
                                build_reputation_prompt, fallback_reputation_report)
from iov_data.adapter import DatasetAdapter  # noqa: E402
from iov_llm.client import LLMResponse  # noqa: E402

PHY_OK = {"phy_finding": "unsupported", "link_status": "nominal", "affected_links": [], "evidence_summary": "x", "confidence": "high"}
MAC_OK = {"queue_finding": "unsupported", "congestion_status": "nominal", "queue_drop_severity": "negligible", "evidence_summary": "x", "confidence": "high"}
REP_OK = {"reputation_finding": "suspicious", "evidence_summary": "low score", "confidence": "high"}
ARB_OK = {"behavior_class": "malicious_blackhole", "confidence_level": "high", "justification": "j"}


def case():
    return DatasetAdapter().load_split("medium_validation_sft", max_samples=1)[0]


class Stub:
    def __init__(self, script):
        self.script, self.seen = script, {}

    def chat(self, messages, system_prompt=None, schema=None, json_mode=True):
        role = ("phy" if "Physical Layer" in system_prompt else "mac" if "MAC and Queue" in system_prompt
                else "rep" if "Reputation and Ledger" in system_prompt else "arb")
        self.seen.setdefault(role, []).append(messages[0]["content"])
        seq = self.script[role]
        item = seq[min(len(self.seen[role]) - 1, len(seq) - 1)]
        text = item if isinstance(item, str) else json.dumps(item)
        return LLMResponse(content=text, parsed_json=item if isinstance(item, dict) else None, total_tokens=10, latency_ms=1.0)


def test_four_calls_and_arbitrator_sees_only_the_report():
    stub = Stub({"phy": [PHY_OK], "mac": [MAC_OK], "rep": [REP_OK], "arb": [ARB_OK]})
    d = CollaborativeRepWorkflow(stub).diagnose_case(case())
    assert d.error_message is None and d.llm_calls == 4 and d.fallbacks_used == 0 and d.tokens_used == 40
    arb_in = stub.seen["arb"][0]
    assert "reputation_specialist_report" in arb_in and "suspicious" in arb_in
    assert "historical_reputation_score" not in arb_in  # raw ledger numbers never reach the Arbitrator
    assert "operational_cross_check" not in arb_in
    assert d.workflow_name == "Track1_Collaborative_3Specialists"


def test_reputation_failure_falls_back_and_is_counted():
    stub = Stub({"phy": [PHY_OK], "mac": [MAC_OK], "rep": ["junk"], "arb": [ARB_OK]})
    d = CollaborativeRepWorkflow(stub).diagnose_case(case())
    assert d.fallbacks_used == 1 and d.llm_calls == 5 and d.error_message is None  # rep: 2 attempts, then fallback


def test_system_prompt_differs_from_v3_only_where_documented():
    from agents.prompts import ARBITRATOR_SYSTEM_PROMPT as V3
    assert "operational_cross_check_requested" in V3 and "operational_cross_check_requested" not in ARBITRATOR_REP_SYSTEM_PROMPT
    assert "Reputation Specialist" in ARBITRATOR_REP_SYSTEM_PROMPT
    assert V3.split("CRITICAL RULES")[1].split("Respond ONLY")[0] == ARBITRATOR_REP_SYSTEM_PROMPT.split("CRITICAL RULES")[1].split("Respond ONLY")[0]


def test_reputation_prompt_has_no_label_and_fallback_matches_flags():
    c = case()
    p = build_reputation_prompt(c)
    assert "true_behavior" not in p.user and "malicious_" not in p.user
    assert fallback_reputation_report(p.meta["chain_stats"])["reputation_finding"] in {"suspicious", "trusted", "neutral"}
    a = build_arbitrator_rep_prompt(c, PHY_OK, MAC_OK, REP_OK)
    assert a.meta["tool_calls"] == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
