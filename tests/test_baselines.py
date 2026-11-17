"""
Unit tests for the baselines (no dataset, model server or GPU needed).

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import copy  # noqa: E402

import numpy as np  # noqa: E402

from iov_data.schemas import CaseRecord, DiagnosisOutput, GroundTruth  # noqa: E402
from iov_llm.client import LLMResponse  # noqa: E402
from baselines.common import action_for  # noqa: E402
from baselines.features import TEST_INFORMED_FEATURES, extract_features, feature_names  # noqa: E402
from baselines.pdr_rule import RULE_CLASSES, PDRRuleBaseline, PDRRuleParams, predict_indices, rule_columns  # noqa: E402
from baselines.single_agent import SingleAgentBaseline, missing_evidence  # noqa: E402
from baselines.tabular_rf import TabularRFBaseline  # noqa: E402
from baselines.tune_pdr_rule import score as tuner_score  # noqa: E402
from evaluation.metrics import compute_evaluation_metrics  # noqa: E402
from iov_data.schemas import PHYEvidencePacket  # noqa: E402
from tools.wireless_tools import analyze_mobility_profile  # noqa: E402


class _ExplodingGroundTruth:
    """Any attribute access fails: proves a code path never touches ground truth."""

    def __getattr__(self, name):
        if name.startswith("__"):  # let copy/pickle protocols fall back normally
            raise AttributeError(name)
        raise AssertionError(f"ground truth field {name!r} was read")


def _series(values, start=0):
    return [{"t_s": start + i, "value": v} for i, v in enumerate(values)]


def make_case(rx=100, tx=95, up_sent=100, down_recv=94, occ=30.0, qdrop=2.0, rssi=-60.0, delay=20.0,
              reputation=0.8, reports=None, drop_chain=False) -> CaseRecord:
    raw = {
        "watchdog_direct_observation": {
            "packets_overheard_received": rx,
            "packets_overheard_forwarded": tx,
            "avg_forwarding_delay_ms": delay,
            "observed_route_change_count": 1,
            "watchdog_measured_rssi_from_node_dbm_samples": _series([rssi] * 5),
        },
        "protocol_message": {
            "willingness_samples": _series(["high"] * 3),
            "advertised_mobility_window": {
                "speed_samples_mps": _series([10.0, 11.0, 12.0]),
                "heading_samples_deg": _series([359.0, 1.0, 3.0]),
            },
        },
        "node_or_neighbor_query": {
            "monitored_node_report": {"queue_occupancy_percent_samples": _series([occ] * 5), "queue_drop_percent": qdrop},
            "reported_link_quality_window": {
                "upstream_to_monitored_rssi_dbm_samples": _series([rssi] * 5),
                "monitored_to_downstream_rssi_dbm_samples": _series([rssi] * 5),
            },
        },
        "blockchain_read": {} if drop_chain else {
            "historical_reputation_score": reputation,
            "payment_status": "active",
            "historical_por_summary": "mostly_clean",
        },
        "other_watchdog_query": {
            "upstream_sent_counter": up_sent,
            "downstream_received_counter": down_recv,
            "watchdog_reports": reports if reports is not None else [],
        },
    }
    return CaseRecord(
        sample_id="T1", session_id="S1", monitored_node="N1", difficulty="test",
        duration_s=10.0, raw_sources=raw, ground_truth=_ExplodingGroundTruth(),  # type: ignore[arg-type]
    )


class FeatureTests(unittest.TestCase):
    def test_never_reads_ground_truth(self):
        extract_features(make_case())  # would raise if ground truth were touched

    def test_stable_feature_order(self):
        self.assertEqual(list(extract_features(make_case()).keys()), feature_names("full"))

    def test_missing_evidence_is_nan_with_flag(self):
        f = extract_features(make_case(delay=None, drop_chain=True, reports=[]))
        self.assertTrue(math.isnan(f["forwarding_delay_ms"]))
        self.assertEqual(f["forwarding_delay_missing"], 1.0)
        self.assertTrue(math.isnan(f["reputation"]))
        self.assertEqual(f["reputation_missing"], 1.0)
        self.assertEqual(f["por_missing"], 1.0)
        self.assertEqual(f["peer_reports_missing"], 1.0)
        self.assertTrue(math.isnan(f["peer_pdr_mean"]))

    def test_zero_received_gives_nan_pdr_not_one(self):
        f = extract_features(make_case(rx=0, tx=0))
        self.assertTrue(math.isnan(f["local_pdr"]))

    def test_heading_wraparound(self):
        # 359 -> 1 -> 3 is a 4 degree turn, not 360
        self.assertAlmostEqual(extract_features(make_case())["heading_turn_total_deg"], 4.0)

    def test_peer_features(self):
        reports = [{"watchdog_id": "W2", "packets_overheard_received": 50, "packets_overheard_forwarded": 25,
                    "avg_rssi_from_monitored_node_dbm": -60.0, "report_age_s": 4}]
        f = extract_features(make_case(reports=reports))
        self.assertAlmostEqual(f["peer_pdr_mean"], 0.5)
        self.assertEqual(f["peer_reports_missing"], 0.0)


class RuleTests(unittest.TestCase):
    P = PDRRuleParams(normal_pdr_thresh=0.9, blackhole_pdr_thresh=0.15, selective_pdr_thresh=0.7,
                      queue_occ_thresh=float("inf"), queue_drop_thresh=60.0, rssi_thresh=-84.0, pdr_source="local")

    def diag(self, **kw):
        return PDRRuleBaseline(params=self.P).diagnose_case(make_case(**kw))

    def test_branches(self):
        self.assertEqual(self.diag(tx=95).predicted_behavior, "honest_normal")
        self.assertEqual(self.diag(tx=40, qdrop=70.0).predicted_behavior, "honest_congestion_full_queue")
        self.assertEqual(self.diag(tx=40, rssi=-90.0).predicted_behavior, "honest_link_degradation")
        self.assertEqual(self.diag(tx=5).predicted_behavior, "malicious_blackhole")
        self.assertEqual(self.diag(tx=50).predicted_behavior, "malicious_selective_forwarding")
        self.assertEqual(self.diag(tx=80).predicted_behavior, "uncertain_needs_more_evidence")

    def test_missing_pdr_abstains(self):
        d = self.diag(rx=0, tx=0)
        self.assertEqual(d.predicted_behavior, "uncertain_needs_more_evidence")
        self.assertIsNone(d.error_message)

    def test_blackhole_action_is_block(self):
        d = self.diag(tx=5)
        self.assertEqual(d.action_tier, "high_confidence_block")
        self.assertEqual(d.recommended_action["penalty_action"], "mark_malicious")

    def test_invalid_params_rejected(self):
        with self.assertRaises(ValueError):
            PDRRuleBaseline(params=PDRRuleParams(blackhole_pdr_thresh=0.8, selective_pdr_thresh=0.5))

    def test_malformed_case_abstains(self):
        # raw_sources missing entirely and a non-numeric duration: no crash, no confident diagnosis
        case = make_case()
        case.raw_sources = None  # type: ignore[assignment]
        case.duration_s = "not-a-number"  # type: ignore[assignment]
        d = PDRRuleBaseline(params=self.P).diagnose_case(case)
        self.assertEqual(d.predicted_behavior, "uncertain_needs_more_evidence")


class _FakeLLM:
    """Scripted LLM: each item is a dict (parsed JSON), a string (raw content) or an Exception."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def chat(self, messages, system_prompt=None, schema=None, json_mode=True):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, dict):
            return LLMResponse(content="{}", parsed_json=item, total_tokens=100)
        return LLMResponse(content=item, parsed_json=None, total_tokens=100)


VALID = {"behavior_class": "malicious_selective_forwarding", "confidence_level": "medium", "justification": "x"}


class SingleAgentTests(unittest.TestCase):
    def test_valid_first_try(self):
        llm = _FakeLLM([VALID])
        d = SingleAgentBaseline(llm).diagnose_case(make_case(tx=50))
        self.assertEqual(d.predicted_behavior, "malicious_selective_forwarding")
        self.assertEqual(d.action_tier, "suspicious_hold_and_validate")
        self.assertIsNone(d.error_message)
        self.assertEqual((llm.calls, d.tokens_used, d.tool_calls_count), (1, 100, 5))

    def test_invalid_then_valid_recovers(self):
        llm = _FakeLLM(["not json", VALID])
        d = SingleAgentBaseline(llm).diagnose_case(make_case())
        self.assertEqual(d.predicted_behavior, "malicious_selective_forwarding")
        self.assertIsNone(d.error_message)
        self.assertIn("recovered after 1", d.justification)
        self.assertEqual(llm.calls, 2)

    def test_unknown_label_is_rejected(self):
        bad = {**VALID, "behavior_class": "malicious"}
        d = SingleAgentBaseline(_FakeLLM([bad, bad])).diagnose_case(make_case())
        self.assertEqual(d.predicted_behavior, "uncertain_needs_more_evidence")
        self.assertIn("invalid behavior_class", d.error_message)

    def test_service_down_abstains_with_error(self):
        llm = _FakeLLM([ConnectionError("refused"), TimeoutError("timed out")])
        d = SingleAgentBaseline(llm).diagnose_case(make_case())
        self.assertEqual(d.predicted_behavior, "uncertain_needs_more_evidence")
        self.assertEqual(d.confidence, "low")
        self.assertEqual(d.action_tier, "uncertain_monitor")
        self.assertIn("ConnectionError", d.error_message)
        self.assertIn("TimeoutError", d.error_message)
        self.assertEqual(llm.calls, 2)  # bounded

    def test_attempts_are_bounded(self):
        llm = _FakeLLM(["bad"] * 10)
        SingleAgentBaseline(llm, max_attempts=3).diagnose_case(make_case())
        self.assertEqual(llm.calls, 3)


class ActionMappingTests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(action_for("malicious_blackhole", "high")[0], "high_confidence_block")
        self.assertEqual(action_for("malicious_blackhole", "medium")[0], "suspicious_hold_and_validate")
        self.assertEqual(action_for("honest_link_degradation", "high")[0], "benign_link_mitigation")
        self.assertEqual(action_for("garbage", "high")[0], "uncertain_monitor")


def strip(case: CaseRecord, *paths: str) -> CaseRecord:
    """Return a copy of ``case`` with the given raw_sources entries removed (dotted paths)."""
    c = copy.deepcopy(case)
    for path in paths:
        d = c.raw_sources
        keys = path.split(".")
        for k in keys[:-1]:
            d = d[k]
        d.pop(keys[-1], None)
    return c


def labelled(case: CaseRecord, label: str, sid: str) -> CaseRecord:
    c = copy.deepcopy(case)
    c.sample_id = sid
    c.ground_truth = GroundTruth(true_behavior=label, generation_case="t", difficulty="t",
                                 actual_packets_received=0, actual_packets_forwarded=0)
    return c


class FeatureSetTests(unittest.TestCase):
    def test_clean_set_excludes_test_informed_features(self):
        clean, full = feature_names("clean"), feature_names("full")
        self.assertEqual(set(full) - set(clean), set(TEST_INFORMED_FEATURES))
        with self.assertRaises(ValueError):
            feature_names("bogus")


class MissingEvidenceGateTests(unittest.TestCase):
    P = RuleTests.P

    def test_rule_does_not_accuse_without_link_evidence(self):
        case = strip(make_case(tx=50), "node_or_neighbor_query.reported_link_quality_window")
        d = PDRRuleBaseline(params=self.P).diagnose_case(case)
        self.assertEqual(d.predicted_behavior, "uncertain_needs_more_evidence")
        self.assertIn("link RSSI evidence missing", d.justification)

    def test_rule_does_not_accuse_without_queue_evidence(self):
        case = strip(make_case(tx=5), "node_or_neighbor_query.monitored_node_report")
        d = PDRRuleBaseline(params=self.P).diagnose_case(case)
        self.assertEqual(d.predicted_behavior, "uncertain_needs_more_evidence")

    def test_rule_vectorised_matches_per_case(self):
        cases = [make_case(tx=t, qdrop=q, rssi=r) for t in (5, 40, 50, 80, 95) for q in (2.0, 70.0) for r in (-60.0, -90.0)]
        cases.append(strip(make_case(tx=50), "node_or_neighbor_query.reported_link_quality_window"))
        vec = [RULE_CLASSES[i] for i in predict_indices(rule_columns(cases), self.P)]
        per = [PDRRuleBaseline(params=self.P).diagnose_case(c).predicted_behavior for c in cases]
        self.assertEqual(vec, per)

    def test_single_agent_lists_missing_fields(self):
        case = make_case(delay=None, drop_chain=True)
        miss = missing_evidence(case)
        self.assertIn("blockchain_read.historical_reputation_score", miss)
        self.assertIn("watchdog_direct_observation.avg_forwarding_delay_ms", miss)
        self.assertIn("other_watchdog_query.watchdog_reports", miss)
        self.assertNotIn("node_or_neighbor_query.monitored_node_report.queue_drop_percent", miss)


class TabularRFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train = []
        for i in range(40):
            train.append(labelled(make_case(tx=95 - i % 3), "honest_normal", f"n{i}"))
            train.append(labelled(make_case(tx=3 + i % 3), "malicious_blackhole", f"b{i}"))
        cls.rf = TabularRFBaseline.fit(train, seed=0, n_estimators=20)

    def test_missing_core_evidence_abstains_before_inference(self):
        empty = make_case()
        empty.raw_sources = {}
        d = self.rf.diagnose_case(empty)
        self.assertEqual(d.predicted_behavior, "uncertain_needs_more_evidence")
        self.assertIsNone(d.error_message)
        self.assertIn("Core evidence missing", d.justification)

    def test_bad_case_is_isolated(self):
        bad = make_case()
        bad.raw_sources = {"watchdog_direct_observation": "not-a-dict"}  # .get() on a str raises
        out = self.rf.diagnose_batch([make_case(tx=3), bad, make_case(tx=95)])
        self.assertEqual([d.error_message is None for d in out], [True, False, True])
        self.assertEqual(out[0].predicted_behavior, "malicious_blackhole")
        self.assertEqual(out[2].predicted_behavior, "honest_normal")

    def test_vote_ties_break_like_sklearn_predict(self):
        class _Tied:
            classes_ = np.array(["honest_normal", "malicious_blackhole"])
            feature_importances_ = None

            def predict_proba(self, X):
                return np.tile([0.5, 0.5], (len(X), 1))

        rf = TabularRFBaseline(model=_Tied(), meta={"feature_set": "clean"})
        self.assertEqual(rf.diagnose_case(make_case()).predicted_behavior, "honest_normal")

    def test_justification_cites_case_values(self):
        d = self.rf.diagnose_case(make_case(tx=3))
        self.assertIn("This case's values", d.justification)


class MetricsTests(unittest.TestCase):
    def test_failures_and_decided_quality(self):
        recs = [labelled(make_case(), lab, f"c{i}") for i, lab in enumerate(
            ["honest_normal", "malicious_blackhole", "honest_link_degradation", "uncertain_needs_more_evidence"])]
        diags = [
            DiagnosisOutput("c0", "honest_normal"),
            DiagnosisOutput("c1", "malicious_selective_forwarding"),  # decided, wrong class, still malicious
            DiagnosisOutput("c2", "uncertain_needs_more_evidence", error_message="boom"),  # failed execution
            DiagnosisOutput("c3", "uncertain_needs_more_evidence"),  # genuine abstention
        ]
        s = compute_evaluation_metrics(recs, diags)["summary"]
        self.assertEqual(s["failed_executions"], 1)
        self.assertEqual(s["failure_rate"], 0.25)
        self.assertEqual(s["genuine_abstention_rate"], 0.25)
        self.assertEqual(s["decided_cases"], 2)
        self.assertEqual(s["accuracy_on_decided"], 0.5)
        self.assertEqual(s["malicious_precision_count"], "1 / 1")

    def test_tuner_score_matches_metrics(self):
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 6, 300)
        y_pred = rng.integers(0, 6, 300)
        recs = [labelled(make_case(), RULE_CLASSES[t], f"r{i}") for i, t in enumerate(y_true)]
        diags = [DiagnosisOutput(f"r{i}", RULE_CLASSES[p]) for i, p in enumerate(y_pred)]
        m = compute_evaluation_metrics(recs, diags)["summary"]
        f1, far = tuner_score(y_true, y_pred)
        self.assertAlmostEqual(round(f1, 4), m["macro_f1"])
        self.assertAlmostEqual(round(far, 4), m["false_accusation_rate"])


class CircuitBreakerTests(unittest.TestCase):
    def test_breaker_stops_calling_dead_service(self):
        llm = _FakeLLM([ConnectionError("down")] * 100)
        agent = SingleAgentBaseline(llm, max_attempts=2, breaker_threshold=3)
        out = agent.diagnose_batch([make_case() for _ in range(6)])
        self.assertEqual(llm.calls, 6)  # 3 cases x 2 attempts, then the breaker opens
        self.assertTrue(all(d.error_message for d in out))
        self.assertIn("circuit_open", out[-1].error_message)
        self.assertEqual(out[-1].llm_calls, 0)

    def test_success_resets_breaker(self):
        llm = _FakeLLM([ConnectionError("x"), ConnectionError("x"), VALID, ConnectionError("x"), ConnectionError("x"), VALID])
        agent = SingleAgentBaseline(llm, max_attempts=2, breaker_threshold=2)
        out = agent.diagnose_batch([make_case() for _ in range(4)])
        self.assertEqual([d.error_message is None for d in out], [False, True, False, True])


class SharedToolTests(unittest.TestCase):
    def test_heading_wraparound_in_shared_tool(self):
        pkt = PHYEvidencePacket("s", "s", "n", 10.0, [], [], [], [], [{"t_s": 0, "value": 359.0}, {"t_s": 1, "value": 1.0}], [])
        self.assertAlmostEqual(analyze_mobility_profile(pkt)["total_heading_turn_deg"], 2.0)


if __name__ == "__main__":
    unittest.main()
