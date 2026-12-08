"""
Non-Agentic Baseline 1: PDR Threshold Rule.

A fixed, documented decision list over a handful of agent-visible measurements.
The STRUCTURE of the rule is fixed in code; only the numeric thresholds (and the
choice of which delivery ratio to use) are tuned, on the validation split only,
by ``baselines/tune_pdr_rule.py``. Tuned values live in
``baselines/configs/pdr_rule_thresholds.json``.

Decision list (first matching rule wins):
  0. delivery ratio missing                         -> uncertain_needs_more_evidence
  1. pdr >= normal_pdr_thresh                       -> honest_normal
  2. queue occupancy mean >= queue_occ_thresh
     OR queue drop % >= queue_drop_thresh            -> honest_congestion_full_queue
  3. worst link (up/down) mean RSSI <= rssi_thresh  -> honest_link_degradation
  3b. queue OR link evidence missing (so a benign
      explanation could not be ruled out)           -> uncertain_needs_more_evidence
  4. pdr <= blackhole_pdr_thresh                    -> malicious_blackhole
  5. pdr <= selective_pdr_thresh                    -> malicious_selective_forwarding
  6. otherwise                                      -> uncertain_needs_more_evidence

``pdr`` is the local watchdog PDR, the upstream/downstream counter PDR, or the
minimum of the two, selected by ``pdr_source``. A missing queue or RSSI signal
never fires its benign rule, and (rule 3b) it also blocks any accusation: the rule
only accuses when both benign explanations were actually tested and rejected.

Configs: ``pdr_rule_thresholds.json`` is the pre-registered operating point (max dev
macro-F1). ``pdr_rule_thresholds_farcap05.json`` is a second operating point added
after the audit (max dev macro-F1 subject to dev FAR <= 0.05), also chosen on
validation only.

Confidence is a fixed per-branch label, not a probability: blackhole -> high,
other substantive branches -> medium, abstention -> low.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from iov_data.schemas import CaseRecord, DiagnosisOutput
from .common import action_for
from .features import build_matrix, extract_features, feature_names

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "pdr_rule_thresholds.json"
FARCAP_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "pdr_rule_thresholds_farcap05.json"

# Index order used by the vectorised rule.
RULE_CLASSES = [
    "honest_normal",
    "honest_link_degradation",
    "honest_congestion_full_queue",
    "malicious_blackhole",
    "malicious_selective_forwarding",
    "uncertain_needs_more_evidence",
]
_IDX = {c: i for i, c in enumerate(RULE_CLASSES)}

BRANCH_CONFIDENCE = {
    "honest_normal": "medium",
    "honest_link_degradation": "medium",
    "honest_congestion_full_queue": "medium",
    "malicious_blackhole": "high",
    "malicious_selective_forwarding": "medium",
    "uncertain_needs_more_evidence": "low",
}

PDR_SOURCES = ("local", "network", "min")

# Feature columns the rule reads.
RULE_FEATURES = ["local_pdr", "network_pdr", "queue_occ_mean", "queue_drop_percent", "worst_link_rssi_mean"]


@dataclass
class PDRRuleParams:
    normal_pdr_thresh: float = 0.90
    blackhole_pdr_thresh: float = 0.20
    selective_pdr_thresh: float = 0.75
    queue_occ_thresh: float = float("inf")  # inf disables the occupancy test
    queue_drop_thresh: float = 10.0
    rssi_thresh: float = -72.0
    pdr_source: str = "local"

    def validate(self) -> None:
        if self.pdr_source not in PDR_SOURCES:
            raise ValueError(f"pdr_source must be one of {PDR_SOURCES}, got {self.pdr_source!r}")
        if not (self.blackhole_pdr_thresh <= self.selective_pdr_thresh <= self.normal_pdr_thresh):
            raise ValueError("Require blackhole_pdr_thresh <= selective_pdr_thresh <= normal_pdr_thresh")

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "PDRRuleParams":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        params = data.get("params", data)
        known = {k: v for k, v in params.items() if k in cls.__dataclass_fields__}
        # JSON cannot store inf; tuner writes null for "disabled".
        for k in ("queue_occ_thresh", "queue_drop_thresh"):
            if k in known and known[k] is None:
                known[k] = float("inf")
        out = cls(**known)
        out.validate()
        return out

    def to_json_dict(self) -> Dict[str, object]:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, float) and np.isinf(v):
                d[k] = None
        return d


def select_pdr(local_pdr: np.ndarray, network_pdr: np.ndarray, source: str) -> np.ndarray:
    if source == "local":
        return local_pdr
    if source == "network":
        return network_pdr
    # "min": the more pessimistic of the two; if one is missing use the other.
    return np.fmin(local_pdr, network_pdr)


def predict_indices(cols: Dict[str, np.ndarray], p: PDRRuleParams) -> np.ndarray:
    """Vectorised rule. ``cols`` maps RULE_FEATURES names to 1-D arrays. Returns class indices."""
    pdr = select_pdr(cols["local_pdr"], cols["network_pdr"], p.pdr_source)
    n = pdr.shape[0]
    out = np.full(n, _IDX["uncertain_needs_more_evidence"], dtype=np.int64)
    undecided = ~np.isnan(pdr)  # rule 0: missing PDR -> stays uncertain

    with np.errstate(invalid="ignore"):  # NaN comparisons are False, which is the intended semantics
        r1 = undecided & (pdr >= p.normal_pdr_thresh)
        out[r1] = _IDX["honest_normal"]
        undecided &= ~r1

        congested = (cols["queue_occ_mean"] >= p.queue_occ_thresh) | (cols["queue_drop_percent"] >= p.queue_drop_thresh)
        r2 = undecided & congested
        out[r2] = _IDX["honest_congestion_full_queue"]
        undecided &= ~r2

        r3 = undecided & (cols["worst_link_rssi_mean"] <= p.rssi_thresh)
        out[r3] = _IDX["honest_link_degradation"]
        undecided &= ~r3

        # 3b: never accuse unless both benign explanations could actually be tested.
        undecided &= queue_testable(cols, p) & ~np.isnan(cols["worst_link_rssi_mean"])

        r4 = undecided & (pdr <= p.blackhole_pdr_thresh)
        out[r4] = _IDX["malicious_blackhole"]
        undecided &= ~r4

        r5 = undecided & (pdr <= p.selective_pdr_thresh)
        out[r5] = _IDX["malicious_selective_forwarding"]
        undecided &= ~r5
    return out


def queue_testable(cols: Dict[str, np.ndarray], p: PDRRuleParams) -> np.ndarray:
    """True where at least one ENABLED queue test has data."""
    ok = np.zeros(cols["queue_occ_mean"].shape[0], dtype=bool)
    if np.isfinite(p.queue_occ_thresh):
        ok |= ~np.isnan(cols["queue_occ_mean"])
    if np.isfinite(p.queue_drop_thresh):
        ok |= ~np.isnan(cols["queue_drop_percent"])
    return ok


def rule_columns(cases: Sequence[CaseRecord]) -> Dict[str, np.ndarray]:
    names = feature_names()
    X = build_matrix(cases, names)
    return {k: X[:, names.index(k)] for k in RULE_FEATURES}


class PDRRuleBaseline:
    def __init__(
        self,
        params: Optional[PDRRuleParams] = None,
        config_path: Optional[Union[str, Path]] = None,
    ):
        """
        Args:
            params: explicit thresholds. Takes precedence over ``config_path``.
            config_path: JSON produced by ``tune_pdr_rule.py``. If neither argument is
                given, the tuned default config is used when present, otherwise the
                untuned hand-set defaults (and ``self.tuned`` is False).
        """
        if params is not None:
            self.params, self.config_source = params, "explicit"
        else:
            path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
            if path.exists():
                self.params, self.config_source = PDRRuleParams.from_json(path), str(path)
            elif config_path:
                raise FileNotFoundError(f"PDR rule config not found: {path}")
            else:
                self.params, self.config_source = PDRRuleParams(), "untuned_defaults"
        self.params.validate()
        self.tuned = self.config_source not in ("untuned_defaults",)
        if not self.tuned:
            self.workflow_name = "Baseline_PDR_Rule_untuned"
        elif Path(self.config_source).name == FARCAP_CONFIG_PATH.name:
            self.workflow_name = "Baseline_PDR_Rule_FARcap05"
        else:
            self.workflow_name = "Baseline_PDR_Rule"

    def _justify(self, behavior: str, f: Dict[str, float], pdr: float, cols: Dict[str, np.ndarray]) -> str:
        p = self.params
        if np.isnan(pdr):
            return f"No {p.pdr_source} delivery ratio available; cannot attribute loss."
        if behavior == "uncertain_needs_more_evidence" and pdr < p.normal_pdr_thresh:
            missing = []
            if not queue_testable(cols, p)[0]:
                missing.append("queue")
            if np.isnan(f["worst_link_rssi_mean"]):
                missing.append("link RSSI")
            if missing:
                return f"PDR {pdr:.2f} below normal but {' and '.join(missing)} evidence missing; cannot rule out a benign cause."
        if behavior == "honest_normal":
            return f"{p.pdr_source} PDR {pdr:.2f} >= {p.normal_pdr_thresh}."
        if behavior == "honest_congestion_full_queue":
            return (
                f"PDR {pdr:.2f} below normal; queue occupancy mean {f['queue_occ_mean']:.1f}% "
                f"(thr {p.queue_occ_thresh}) / queue drop {f['queue_drop_percent']:.1f}% (thr {p.queue_drop_thresh})."
            )
        if behavior == "honest_link_degradation":
            return f"PDR {pdr:.2f} below normal; worst link mean RSSI {f['worst_link_rssi_mean']:.1f} dBm <= {p.rssi_thresh}."
        if behavior == "malicious_blackhole":
            return f"PDR {pdr:.2f} <= {p.blackhole_pdr_thresh} with no queue or link explanation."
        if behavior == "malicious_selective_forwarding":
            return f"PDR {pdr:.2f} <= {p.selective_pdr_thresh} with no queue or link explanation."
        return f"PDR {pdr:.2f} between {p.selective_pdr_thresh} and {p.normal_pdr_thresh} with no benign explanation."

    def diagnose_case(self, case: CaseRecord) -> DiagnosisOutput:
        start = time.perf_counter()
        try:
            f = extract_features(case)
            cols = {k: np.asarray([f[k]], dtype=float) for k in RULE_FEATURES}
            behavior = RULE_CLASSES[int(predict_indices(cols, self.params)[0])]
            pdr = float(select_pdr(cols["local_pdr"], cols["network_pdr"], self.params.pdr_source)[0])
            confidence = BRANCH_CONFIDENCE[behavior]
            tier, action = action_for(behavior, confidence)
            justification = self._justify(behavior, f, pdr, cols)
            error = None
        except Exception as e:  # never emit a confident diagnosis on failure
            behavior, confidence = "uncertain_needs_more_evidence", "low"
            tier, action = action_for(behavior, confidence)
            justification, error = "Rule evaluation failed; abstaining.", f"{type(e).__name__}: {e}"

        return DiagnosisOutput(
            case_id=case.sample_id,
            predicted_behavior=behavior,
            confidence=confidence,
            action_tier=tier,
            recommended_action=action,
            justification=justification,
            evidence_references=self._evidence_refs(),
            runtime_ms=round((time.perf_counter() - start) * 1000.0, 3),
            tool_calls_count=0,
            tokens_used=0,
            workflow_name=self.workflow_name,
            error_message=error,
        )

    def _evidence_refs(self) -> List[str]:
        p = self.params
        pdr_ref = {
            "local": "watchdog_direct_observation.packets_overheard_received/forwarded",
            "network": "other_watchdog_query.upstream_sent_counter/downstream_received_counter",
            "min": "watchdog_direct_observation.packets_overheard_* + other_watchdog_query.*_counter",
        }[p.pdr_source]
        refs = [pdr_ref]
        if np.isfinite(p.queue_occ_thresh):
            refs.append("node_or_neighbor_query.monitored_node_report.queue_occupancy_percent_samples")
        if np.isfinite(p.queue_drop_thresh):
            refs.append("node_or_neighbor_query.monitored_node_report.queue_drop_percent")
        refs.append("node_or_neighbor_query.reported_link_quality_window.{upstream,downstream}_rssi_dbm_samples")
        return refs

    def diagnose_batch(self, cases: List[CaseRecord]) -> List[DiagnosisOutput]:
        return [self.diagnose_case(c) for c in cases]
