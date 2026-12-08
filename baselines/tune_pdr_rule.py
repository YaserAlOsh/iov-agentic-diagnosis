"""
Tune the PDR threshold rule on the VALIDATION split only.

Selection procedure (the default run is the pre-registered one):
  * Data: ``medium_validation_sft`` only. No test split is loaded by this script.
  * Search space: exhaustive grid below (rule structure in ``pdr_rule.py`` is fixed).
    Grid v2: the first run's optimum sat on the grid edge for ``rssi_thresh`` (-82)
    and ``queue_drop_thresh`` (60), so those two ranges were widened. Objective,
    data and rule structure were unchanged.
  * Objective: macro-F1 over the 6 behaviour classes (same definition as
    ``evaluation/metrics.py``), rounded to 4 decimals.
  * Tie-breaks: lower False Accusation Rate, then the first grid point in
    iteration order (deterministic).
  * ``--far_cap X`` (added AFTER the test splits had been scored, in response to an
    independent audit that the unconstrained optimum sits at a high-FAR point):
    only grid points with validation FAR <= X are eligible; same objective and
    tie-breaks. Written to a separate config. Still validation-only.

Usage:
    python -m baselines.tune_pdr_rule
    python -m baselines.tune_pdr_rule --far_cap 0.05      # -> configs/pdr_rule_thresholds_farcap05.json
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iov_data.adapter import DatasetAdapter  # noqa: E402
from iov_data.schemas import BENIGN_CLASSES, MALICIOUS_CLASSES  # noqa: E402
from baselines.pdr_rule import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    FARCAP_CONFIG_PATH,
    PDR_SOURCES,
    RULE_CLASSES,
    PDRRuleParams,
    predict_indices,
    rule_columns,
)

GRID = {
    "normal_pdr_thresh": [0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
    "blackhole_pdr_thresh": [0.10, 0.15, 0.20, 0.25, 0.30],
    "selective_pdr_thresh": [0.40, 0.50, 0.60, 0.70, 0.80],
    "queue_occ_thresh": [65.0, 70.0, 75.0, 80.0, 85.0, 90.0, float("inf")],
    "queue_drop_thresh": [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, float("inf")],
    "rssi_thresh": [-95.0, -92.0, -90.0, -88.0, -86.0, -84.0, -82.0, -80.0, -78.0, -76.0, -74.0, -72.0, -70.0],
    "pdr_source": list(PDR_SOURCES),
}

BENIGN_IDX = np.array([RULE_CLASSES.index(c) for c in BENIGN_CLASSES])
MALICIOUS_IDX = np.array([RULE_CLASSES.index(c) for c in MALICIOUS_CLASSES])


def score(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Return (macro_f1, FAR) with the same conventions as evaluation/metrics.py."""
    k = len(RULE_CLASSES)
    cm = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    pred_tot = cm.sum(axis=0).astype(float)
    true_tot = cm.sum(axis=1).astype(float)
    prec = np.divide(tp, pred_tot, out=np.zeros(k), where=pred_tot > 0)
    rec = np.divide(tp, true_tot, out=np.zeros(k), where=true_tot > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    benign_rows = cm[BENIGN_IDX]
    n_benign = benign_rows.sum()
    far = benign_rows[:, MALICIOUS_IDX].sum() / n_benign if n_benign else 0.0
    return float(f1.mean()), float(far)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="medium_validation_sft")
    ap.add_argument("--dataset_dir", default=str(ROOT / "Monitoring-Dataset"))
    ap.add_argument("--out", default=None, help="Output config (default depends on --far_cap).")
    ap.add_argument("--far_cap", type=float, default=None, help="Only consider points with validation FAR <= this.")
    args = ap.parse_args()
    if args.out is None:
        args.out = str(DEFAULT_CONFIG_PATH if args.far_cap is None else FARCAP_CONFIG_PATH)

    if "test" in args.split:
        raise SystemExit(f"Refusing to tune on a test split ({args.split}). Use validation data only.")

    records = DatasetAdapter(args.dataset_dir).load_split(args.split)
    cols = rule_columns(records)
    y_true = np.array([RULE_CLASSES.index(r.ground_truth.true_behavior) for r in records])
    print(f"Tuning on {args.split}: {len(records)} cases")

    keys = list(GRID)
    best = None  # (f1_rounded, -far, params, f1, far)
    n_eval = 0
    t0 = time.time()
    for values in itertools.product(*(GRID[k] for k in keys)):
        p = PDRRuleParams(**dict(zip(keys, values)))
        if not (p.blackhole_pdr_thresh < p.selective_pdr_thresh < p.normal_pdr_thresh):
            continue
        f1, far = score(y_true, predict_indices(cols, p))
        n_eval += 1
        if args.far_cap is not None and far > args.far_cap + 1e-12:
            continue
        key = (round(f1, 4), -round(far, 4))
        if best is None or key > best[0]:  # strict '>' keeps the first grid point on full ties
            best = (key, p, f1, far)
    if best is None:
        raise SystemExit(f"No grid point satisfies FAR <= {args.far_cap}")
    _, p_best, f1_best, far_best = best
    elapsed = time.time() - t0

    # Untuned reference (hand-set defaults) on the same data, for the report.
    f1_def, far_def = score(y_true, predict_indices(cols, PDRRuleParams()))

    out = {
        "params": p_best.to_json_dict(),
        "selection": {
            "split": args.split,
            "n_cases": len(records),
            "objective": "macro_f1 (6 classes, rounded 4dp); tie-break lower FAR; then first grid point",
            "far_cap": args.far_cap,
            "grid": {k: [None if (isinstance(v, float) and np.isinf(v)) else v for v in vs] for k, vs in GRID.items()},
            "grid_points_evaluated": n_eval,
            "validation_macro_f1": round(f1_best, 4),
            "validation_far": round(far_best, 4),
            "untuned_defaults_validation_macro_f1": round(f1_def, 4),
            "untuned_defaults_validation_far": round(far_def, 4),
            "tuned_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Evaluated {n_eval} grid points in {elapsed:.1f}s")
    print(f"Untuned defaults: macro-F1={f1_def:.4f} FAR={far_def:.4f}")
    print(f"Best:             macro-F1={f1_best:.4f} FAR={far_best:.4f}")
    print(json.dumps(out["params"], indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
