"""
Baseline 2: Supervised tabular classifier (Random Forest).

Trains a scikit-learn RandomForestClassifier on features extracted from the
agent-visible telemetry only (``baselines/features.py``) and predicts the 6
behaviour classes directly, including ``uncertain_needs_more_evidence``.

Protocol:
  * Fit on ``medium_train_sft`` only.
  * Choose hyper-parameters on ``medium_validation_sft`` only, over the grid below.
    Objective: 6-class macro-F1 (rounded 4dp); tie-break lower FAR; then first grid point.
  * Report validation variation across seeds 0, 1, 2; the seed-0 model is frozen and
    applied unchanged to every test split (test-split seed variation is reported by
    ``baselines/report_baselines.py``).

Feature sets: ``clean`` (default, primary) excludes three derived features whose
design may have been influenced by seeing test-only scenario names; ``full`` keeps
them and is a disclosed sensitivity run. See baselines/features.py and README.md.

Missing evidence: features are NaN with explicit ``*_missing`` indicators; the
RandomForest handles NaN natively. Because core evidence is never missing in the
training data, the forest has not learned what missing core evidence means, so a
case with no forwarding counts, no queue evidence, or no link RSSI is answered
``uncertain_needs_more_evidence`` BEFORE inference (``missing_core_evidence``).

Confidence: the forest's top-class vote share mapped to labels
(>= 0.80 high, >= 0.50 medium, else low). It is NOT a calibrated probability.

Usage:
    python -m baselines.tabular_rf                       # clean set: select, train, save
    python -m baselines.tabular_rf --feature_set full    # disclosed sensitivity variant
    python -m baselines.tabular_rf --no_search           # retrain with the saved selected params
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iov_data.schemas import BEHAVIOR_CLASSES, CaseRecord, DiagnosisOutput  # noqa: E402
from baselines.common import action_for  # noqa: E402
from baselines.features import (  # noqa: E402
    FEATURE_SETS,
    build_matrix,
    extract_features,
    feature_names,
    missing_core_evidence,
)

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
MODEL_DIR = Path(__file__).resolve().parent / "models"

TRAIN_SPLIT = "medium_train_sft"
DEV_SPLIT = "medium_validation_sft"

FIXED_PARAMS = {"n_estimators": 300, "n_jobs": -1, "class_weight": None}
GRID = {
    "max_depth": [None, 12, 20],
    "min_samples_leaf": [1, 3, 5, 10],
    "max_features": ["sqrt", 0.3, 0.5],
}
SEEDS = [0, 1, 2]

HIGH_CONF, MEDIUM_CONF = 0.80, 0.50


def model_path_for(feature_set: str) -> Path:
    return MODEL_DIR / ("tabular_rf.joblib" if feature_set == "clean" else f"tabular_rf_{feature_set}.joblib")


def selection_path_for(feature_set: str) -> Path:
    return CONFIG_DIR / ("tabular_rf_selection.json" if feature_set == "clean" else f"tabular_rf_{feature_set}_selection.json")


DEFAULT_MODEL_PATH = model_path_for("clean")
SELECTION_PATH = selection_path_for("clean")


def _confidence_label(p: float) -> str:
    if p >= HIGH_CONF:
        return "high"
    if p >= MEDIUM_CONF:
        return "medium"
    return "low"


class TabularRFBaseline:
    def __init__(self, model: Any = None, names: Optional[List[str]] = None, meta: Optional[Dict[str, Any]] = None):
        self.model = model
        self.meta = meta or {}
        self.feature_set = self.meta.get("feature_set", "clean")
        self.names = names or feature_names(self.feature_set)

    @property
    def workflow_name(self) -> str:
        return "Baseline_Tabular_RF" if self.feature_set == "clean" else f"Baseline_Tabular_RF_{self.feature_set}"

    # ---------- training ----------
    @staticmethod
    def labels(cases: Sequence[CaseRecord]) -> np.ndarray:
        """Ground-truth labels: used ONLY as training targets / for scoring, never as features."""
        return np.array([c.ground_truth.true_behavior for c in cases])

    @classmethod
    def fit(cls, cases: Sequence[CaseRecord], seed: int = 0, feature_set: str = "clean", **params: Any) -> "TabularRFBaseline":
        from sklearn.ensemble import RandomForestClassifier

        names = feature_names(feature_set)
        X = build_matrix(cases, names)
        y = cls.labels(cases)
        model = RandomForestClassifier(random_state=seed, **{**FIXED_PARAMS, **params})
        model.fit(X, y)
        meta = {"seed": seed, "params": params, "n_train": len(cases), "feature_set": feature_set}
        return cls(model=model, names=names, meta=meta)

    # ---------- persistence ----------
    def save(self, path: Union[str, Path, None] = None) -> Path:
        import joblib
        import sklearn

        path = Path(path) if path else model_path_for(self.feature_set)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": self.model, "names": self.names, "meta": {**self.meta, "sklearn": sklearn.__version__}},
            path,
        )
        return path

    @classmethod
    def load(cls, path: Union[str, Path, None] = None, feature_set: str = "clean") -> "TabularRFBaseline":
        import joblib

        path = Path(path) if path else model_path_for(feature_set)
        if not path.exists():
            flag = "" if feature_set == "clean" else f" --feature_set {feature_set}"
            raise FileNotFoundError(f"No trained model at {path}. Train it first: python -m baselines.tabular_rf{flag}")
        blob = joblib.load(path)
        meta = blob.get("meta", {})
        fs = meta.get("feature_set", "full")  # models saved before feature sets existed used every feature
        if blob["names"] != feature_names(fs):
            raise ValueError("Saved model was trained on a different feature set; retrain it.")
        return cls(model=blob["model"], names=blob["names"], meta=meta)

    # ---------- inference ----------
    def predict_proba(self, cases: Sequence[CaseRecord]) -> np.ndarray:
        return self.model.predict_proba(build_matrix(cases, self.names))

    def _top_feature_idx(self, k: int = 3) -> List[int]:
        imp = getattr(self.model, "feature_importances_", None)
        return [] if imp is None else list(np.argsort(imp)[::-1][:k])

    def diagnose_case(self, case: CaseRecord) -> DiagnosisOutput:
        return self.diagnose_batch([case])[0]

    def diagnose_batch(self, cases: List[CaseRecord]) -> List[DiagnosisOutput]:
        """Per-case feature extraction (failures isolated to the case), one batched inference call."""
        if self.model is None:
            raise RuntimeError("Model not trained or loaded.")
        t0 = time.perf_counter()
        n = len(cases)
        rows: List[Optional[List[float]]] = [None] * n
        outcome: List[Optional[tuple]] = [None] * n  # (behavior, conf, justification, error)
        for i, case in enumerate(cases):
            try:
                feats = extract_features(case)
                missing = missing_core_evidence(feats)
                if missing:
                    outcome[i] = ("uncertain_needs_more_evidence", "low",
                                  f"Core evidence missing ({', '.join(missing)}); abstaining before model inference.", None)
                else:
                    rows[i] = [feats.get(name, float("nan")) for name in self.names]
            except Exception as e:
                outcome[i] = ("uncertain_needs_more_evidence", "low",
                              "Feature extraction failed; abstaining.", f"{type(e).__name__}: {e}")

        todo = [i for i in range(n) if rows[i] is not None]
        if todo:
            X = np.asarray([rows[i] for i in todo], dtype=float)
            try:
                proba = self.model.predict_proba(X)
            except Exception as e:  # model-level failure: abstain on the affected cases only
                proba = None
                for i in todo:
                    outcome[i] = ("uncertain_needs_more_evidence", "low",
                                  "Model inference failed; abstaining.", f"{type(e).__name__}: {e}")
            if proba is not None:
                classes = list(self.model.classes_)
                top_idx = self._top_feature_idx(3)
                for r, i in enumerate(todo):
                    order = np.argsort(-proba[r], kind="stable")  # ties -> first class, same as sklearn predict()
                    behavior, p_top = classes[int(order[0])], float(proba[r, order[0]])
                    runner_up = classes[int(order[1])] if len(classes) > 1 else behavior
                    cited = ", ".join(f"{self.names[j]}={X[r, j]:.3g}" for j in top_idx)
                    outcome[i] = (
                        behavior, _confidence_label(p_top),
                        f"RandomForest vote share {p_top:.2f} for {behavior} (runner-up {runner_up}, "
                        f"{float(proba[r, order[1]]):.2f}). This case's values for the most important features: {cited}.",
                        None,
                    )

        per_case_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n)
        refs = [f"feature:{self.names[j]}" for j in self._top_feature_idx(3)] + [
            "all agent-visible raw_sources (baselines/features.py)"
        ]
        out = []
        for case, (behavior, conf, just, error) in zip(cases, outcome):
            if behavior not in BEHAVIOR_CLASSES:
                behavior, conf = "uncertain_needs_more_evidence", "low"
            tier, action = action_for(behavior, conf)
            out.append(DiagnosisOutput(
                case_id=case.sample_id,
                predicted_behavior=behavior,
                confidence=conf,
                action_tier=tier,
                recommended_action=action,
                justification=just,
                evidence_references=list(refs),
                runtime_ms=round(per_case_ms, 3),
                tool_calls_count=0,
                tokens_used=0,
                workflow_name=self.workflow_name,
                error_message=error,
            ))
        return out

    def top_features(self, k: int = 10) -> List[str]:
        return [self.names[i] for i in self._top_feature_idx(k)]

    def feature_importances(self) -> Dict[str, float]:
        imp = self.model.feature_importances_
        order = np.argsort(imp)[::-1]
        return {self.names[i]: round(float(imp[i]), 5) for i in order}


# ---------------------------------------------------------------------------
# Selection / training CLI
# ---------------------------------------------------------------------------

def _score(records: Sequence[CaseRecord], diagnoses: List[DiagnosisOutput]) -> Dict[str, Any]:
    from evaluation.metrics import compute_evaluation_metrics

    return compute_evaluation_metrics(list(records), diagnoses)["summary"]


def main() -> None:
    from iov_data.adapter import DatasetAdapter

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_dir", default=str(ROOT / "Monitoring-Dataset"))
    ap.add_argument("--feature_set", choices=FEATURE_SETS, default="clean")
    ap.add_argument("--model_out", default=None, help="Default: baselines/models/tabular_rf[_<set>].joblib")
    ap.add_argument("--selection_out", default=None, help="Default: baselines/configs/tabular_rf[_<set>]_selection.json")
    ap.add_argument("--no_search", action="store_true", help="Reuse params from the saved selection file.")
    args = ap.parse_args()
    model_out = Path(args.model_out) if args.model_out else model_path_for(args.feature_set)
    selection_out = Path(args.selection_out) if args.selection_out else selection_path_for(args.feature_set)

    adapter = DatasetAdapter(args.dataset_dir)
    train = adapter.load_split(TRAIN_SPLIT)
    dev = adapter.load_split(DEV_SPLIT)
    print(f"Feature set: {args.feature_set} ({len(feature_names(args.feature_set))} features)")
    print(f"Train: {TRAIN_SPLIT} ({len(train)})  |  Dev: {DEV_SPLIT} ({len(dev)})")

    t0 = time.time()
    if args.no_search:
        with open(selection_path_for(args.feature_set), encoding="utf-8") as f:
            saved = json.load(f)
        best_params = saved["selected_params"]
        search_log = saved.get("search_log", [])
    else:
        keys = list(GRID)
        search_log = []
        best = None
        for values in itertools.product(*(GRID[k] for k in keys)):
            params = dict(zip(keys, values))
            clf = TabularRFBaseline.fit(train, seed=0, feature_set=args.feature_set, **params)
            s = _score(dev, clf.diagnose_batch(dev))
            search_log.append({"params": params, "dev_macro_f1": s["macro_f1"], "dev_far": s["false_accusation_rate"]})
            key = (round(s["macro_f1"], 4), -round(s["false_accusation_rate"], 4))
            print(f"  {params} -> macro-F1 {s['macro_f1']:.4f}  FAR {s['false_accusation_rate']:.4f}")
            if best is None or key > best[0]:
                best = (key, params)
        best_params = best[1]

    seed_runs = []
    final = None
    for seed in SEEDS:
        clf = TabularRFBaseline.fit(train, seed=seed, feature_set=args.feature_set, **best_params)
        s = _score(dev, clf.diagnose_batch(dev))
        seed_runs.append({"seed": seed, **{k: s[k] for k in ("macro_f1", "false_accusation_rate", "attack_recall", "coverage")}})
        if seed == SEEDS[0]:
            final = clf
    f1s = np.array([r["macro_f1"] for r in seed_runs])
    fars = np.array([r["false_accusation_rate"] for r in seed_runs])

    model_path = final.save(model_out)
    import sklearn

    selection = {
        "feature_set": args.feature_set,
        "selected_params": best_params,
        "fixed_params": FIXED_PARAMS,
        "final_model_seed": SEEDS[0],
        "train_split": TRAIN_SPLIT,
        "dev_split": DEV_SPLIT,
        "objective": "dev macro_f1 (6 classes, rounded 4dp); tie-break lower FAR; then first grid point",
        "grid": GRID,
        "search_log": search_log,
        "seed_variation_on_dev": {
            "runs": seed_runs,
            "macro_f1_mean": round(float(f1s.mean()), 4),
            "macro_f1_std": round(float(f1s.std(ddof=1)), 4),
            "far_mean": round(float(fars.mean()), 4),
            "far_std": round(float(fars.std(ddof=1)), 4),
        },
        "confidence_mapping": {"high": f">= {HIGH_CONF}", "medium": f">= {MEDIUM_CONF}", "low": "otherwise", "note": "vote share, not calibrated"},
        "n_features": len(final.names),
        "feature_names": final.names,
        "feature_importances": final.feature_importances(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
    }
    selection_out.parent.mkdir(parents=True, exist_ok=True)
    with open(selection_out, "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2)

    print(f"\nSelected params: {best_params}")
    print(f"Dev macro-F1 over seeds {SEEDS}: {f1s.mean():.4f} +/- {f1s.std(ddof=1):.4f}; FAR {fars.mean():.4f} +/- {fars.std(ddof=1):.4f}")
    print(f"Top features: {final.top_features(10)}")
    print(f"Model -> {model_path}\nSelection -> {selection_out}\nTotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
