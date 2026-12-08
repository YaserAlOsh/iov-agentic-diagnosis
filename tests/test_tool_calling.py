"""Setup 2 tool-calling tests (stub LLM, no server)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.tool_calling import CollaborativeToolsWorkflow, SingleAgentToolsBaseline  # noqa: E402
from iov_data.adapter import DatasetAdapter  # noqa: E402
from iov_llm.client import LLMResponse  # noqa: E402

FINAL = {"action": "final", "behavior_class": "malicious_blackhole", "confidence_level": "high", "justification": "j"}
PHY_OK = {"phy_finding": "unsupported", "link_status": "nominal", "affected_links": [], "evidence_summary": "x", "confidence": "high"}
MAC_OK = {"queue_finding": "unsupported", "congestion_status": "nominal", "queue_drop_severity": "negligible", "evidence_summary": "x", "confidence": "high"}


def case():
    return DatasetAdapter().load_split("medium_validation_sft", max_samples=1)[0]


class Seq:
    """Replies in order; PHY/MAC specialist calls are answered separately so the script only covers the tool agent."""
    def __init__(self, replies):
        self.replies, self.i, self.prompts = replies, 0, []

    def chat(self, messages, system_prompt=None, schema=None, json_mode=True):
        if "Physical Layer" in system_prompt:
            item = PHY_OK
        elif "MAC and Queue" in system_prompt:
            item = MAC_OK
        else:
            self.prompts.append(messages[0]["content"])
            item = self.replies[min(self.i, len(self.replies) - 1)]
            self.i += 1
        return LLMResponse(content=json.dumps(item), parsed_json=item, total_tokens=10, latency_ms=1.0)


def test_single_requests_tools_and_rejects_unlisted():
    llm = Seq([{"action": "call_tools", "tools": ["analyze_signal_profile", "os.system('rm -rf /')", "analyze_signal_profile"]}, FINAL])
    d = SingleAgentToolsBaseline(llm).diagnose_case(case())
    assert d.error_message is None and d.predicted_behavior == "malicious_blackhole"
    assert d.llm_calls == 2 and d.tool_calls_count == 1  # duplicate and unlisted name not executed
    assert "tool:analyze_signal_profile" in d.evidence_references
    assert "rejected_tool:os.system('rm -rf /')" in d.evidence_references
    assert "signal_profile" not in llm.prompts[0] and "RSSI" not in llm.prompts[0].split("No tool")[0]  # nothing pre-supplied
    assert "TOOL RESULTS RECEIVED" in llm.prompts[1]  # result was fed back


def test_immediate_final_is_accepted_with_no_tools():
    d = SingleAgentToolsBaseline(Seq([FINAL])).diagnose_case(case())
    assert d.error_message is None and d.tool_calls_count == 0 and d.llm_calls == 1


def test_endless_tool_requests_fail_closed():
    req = {"action": "call_tools", "tools": ["analyze_queue_congestion"]}
    d = SingleAgentToolsBaseline(Seq([req])).diagnose_case(case())  # never gives a final answer
    assert d.predicted_behavior == "uncertain_needs_more_evidence" and d.error_message


def test_arbitrator_can_pull_blockchain_but_not_forwarding():
    llm = Seq([{"action": "call_tools", "tools": ["analyze_blockchain_reputation", "analyze_forwarding_outcomes"]}, FINAL])
    d = CollaborativeToolsWorkflow(llm).diagnose_case(case())
    assert d.error_message is None
    assert "tool:analyze_blockchain_reputation" in d.evidence_references
    assert "rejected_tool:analyze_forwarding_outcomes" in d.evidence_references  # already in its prompt, not in allowlist
    assert d.llm_calls == 4  # PHY + MAC + 2 arbitrator turns


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
