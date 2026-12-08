"""Failure-handling tests for the collaborative workflow (shared retry, fallback accounting,
abstain-with-error, circuit breaker). Uses stub LLMs; no server needed."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.collaborative_workflow import CollaborativeDiagnosisWorkflow  # noqa: E402
from evaluation.metrics import compute_evaluation_metrics  # noqa: E402
from iov_data.adapter import DatasetAdapter  # noqa: E402
from iov_llm.client import LLMResponse  # noqa: E402

PHY_OK = {"phy_finding": "unsupported", "link_status": "nominal", "affected_links": [], "evidence_summary": "x", "confidence": "high"}
MAC_OK = {"queue_finding": "unsupported", "congestion_status": "nominal", "queue_drop_severity": "negligible", "evidence_summary": "x", "confidence": "high"}
ARB_OK = {"behavior_class": "malicious_blackhole", "confidence_level": "high", "justification": "j"}


def case():
    return DatasetAdapter().load_split("medium_validation_sft", max_samples=1)[0]


class Stub:
    """Replies by role (detected from the system prompt); `script` maps role -> list of replies
    (dict = valid JSON, str = raw text, Exception = transport error). Last reply repeats."""
    def __init__(self, script):
        self.script, self.calls = script, []

    def chat(self, messages, system_prompt=None, schema=None, json_mode=True):
        role = "phy" if "Physical Layer" in system_prompt else "mac" if "MAC and Queue" in system_prompt else "arb"
        self.calls.append(role)
        seq = self.script[role]
        item = seq[min(sum(1 for r in self.calls if r == role) - 1, len(seq) - 1)]
        if isinstance(item, Exception):
            raise item
        text = item if isinstance(item, str) else json.dumps(item)
        parsed = item if isinstance(item, dict) else None
        return LLMResponse(content=text, parsed_json=parsed, total_tokens=10, latency_ms=1.0)


def test_all_valid_three_calls():
    stub = Stub({"phy": [PHY_OK], "mac": [MAC_OK], "arb": [ARB_OK]})
    d = CollaborativeDiagnosisWorkflow(stub).diagnose_case(case())
    assert d.predicted_behavior == "malicious_blackhole" and d.error_message is None
    assert d.llm_calls == 3 and d.fallbacks_used == 0 and d.tokens_used == 30
    assert d.action_tier == "high_confidence_block"  # derived in code from class + confidence


def test_invalid_then_valid_is_retried_once():
    stub = Stub({"phy": ["not json", PHY_OK], "mac": [MAC_OK], "arb": [ARB_OK]})
    d = CollaborativeDiagnosisWorkflow(stub).diagnose_case(case())
    assert d.llm_calls == 4 and d.fallbacks_used == 0 and d.error_message is None


def test_specialist_failure_falls_back_and_is_counted():
    stub = Stub({"phy": ["junk"], "mac": [MAC_OK], "arb": [ARB_OK]})
    d = CollaborativeDiagnosisWorkflow(stub).diagnose_case(case())
    assert d.fallbacks_used == 1 and d.llm_calls == 4 and d.error_message is None


def test_arbitrator_failure_is_a_failed_execution_not_an_answer():
    stub = Stub({"phy": [PHY_OK], "mac": [MAC_OK], "arb": [{"behavior_class": "made_up", "confidence_level": "high"}]})
    d = CollaborativeDiagnosisWorkflow(stub).diagnose_case(case())
    assert d.predicted_behavior == "uncertain_needs_more_evidence" and d.error_message
    m = compute_evaluation_metrics([case()], [d])["summary"]
    assert m["failed_executions"] == 1 and m["genuine_abstention_rate"] == 0.0


def test_circuit_breaker_fails_fast_when_server_down():
    stub = Stub({"phy": [ConnectionError("down")], "mac": [ConnectionError("down")], "arb": [ConnectionError("down")]})
    wf = CollaborativeDiagnosisWorkflow(stub)
    cases = DatasetAdapter().load_split("medium_validation_sft", max_samples=4)
    for c in cases:
        wf.diagnose_case(c)
    # breaker opens after 3 consecutive failed steps; later cases make no LLM calls
    assert len(stub.calls) < 4 * 3 * 2, f"breaker did not open: {len(stub.calls)} calls"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
