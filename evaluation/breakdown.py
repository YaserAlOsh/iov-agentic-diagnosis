"""
Per-scenario breakdown of a saved evaluation (scoring only; uses ground truth).

Groups test cases by the dataset's ``generation_case`` (scenario type) and reports,
per group: true class, accuracy, fraction predicted malicious, and fraction
abstained. Also marks scenario types never seen in ``medium_train_sft`` so the
in-distribution vs. unseen-scenario gap is visible.

Usage:
    python -m evaluation.breakdown experiment_results/baselines/eval_case_heldout_test_sft_tabular_rf_nollm.json
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iov_data.adapter import DatasetAdapter  # noqa: E402
from iov_data.schemas import BENIGN_CLASSES, MALICIOUS_CLASSES, UNCERTAIN_CLASSES  # noqa: E402

TRAIN_SPLIT = "medium_train_sft"


def breakdown(result_path: Path, dataset_dir: Path) -> dict:
    data = json.loads(result_path.read_text(encoding="utf-8"))
    # File name: eval_<split>_<workflow>_<backend>.json
    split = next(s for s in DatasetAdapter.AVAILABLE_SPLITS if result_path.name.startswith(f"eval_{s}_"))
    adapter = DatasetAdapter(dataset_dir)
    gt = {r.sample_id: r.ground_truth for r in adapter.load_split(split)}
    seen = {r.ground_truth.generation_case for r in adapter.load_split(TRAIN_SPLIT)}

    out = {}
    for workflow, block in data.items():
        if not isinstance(block, dict) or "traces" not in block:  # run metadata, skipped workflows
            continue
        groups = collections.defaultdict(list)
        by_seen = {True: [], False: []}
        for t in block["traces"]:
            g = gt[t["case_id"]]
            groups[g.generation_case].append((g.true_behavior, t["predicted"]))
            by_seen[g.generation_case in seen].append((g.true_behavior, t["predicted"]))
        rows = {}
        for case, items in sorted(groups.items()):
            n = len(items)
            rows[case] = {
                "n": n,
                "true_class": collections.Counter(t for t, _ in items).most_common(1)[0][0],
                "seen_in_train": case in seen,
                "accuracy": round(sum(t == p for t, p in items) / n, 3),
                "pred_malicious": round(sum(p in MALICIOUS_CLASSES for _, p in items) / n, 3),
                "pred_uncertain": round(sum(p in UNCERTAIN_CLASSES for _, p in items) / n, 3),
                "top_prediction": collections.Counter(p for _, p in items).most_common(1)[0][0],
            }
        out[workflow] = {
            "split": split,
            "by_generation_case": rows,
            "seen_vs_unseen_scenarios": {
                ("seen_in_train" if k else "unseen_in_train"): _aggregate(v) for k, v in by_seen.items() if v
            },
        }
    return out


def _aggregate(items: list) -> dict:
    """Headline metrics for a group of (true, predicted) pairs."""
    benign = [(t, p) for t, p in items if t in BENIGN_CLASSES]
    mal = [(t, p) for t, p in items if t in MALICIOUS_CLASSES]
    far_n = sum(p in MALICIOUS_CLASSES for _, p in benign)
    rec_n = sum(p in MALICIOUS_CLASSES for _, p in mal)
    return {
        "n": len(items),
        "accuracy": round(sum(t == p for t, p in items) / len(items), 4),
        "far": round(far_n / len(benign), 4) if benign else None,
        "far_count": f"{far_n} / {len(benign)}",
        "attack_recall": round(rec_n / len(mal), 4) if mal else None,
        "attack_recall_count": f"{rec_n} / {len(mal)}",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_files", nargs="+")
    ap.add_argument("--dataset_dir", default=str(ROOT / "Monitoring-Dataset"))
    ap.add_argument("--save", action="store_true", help="Write <result>_breakdown.json next to each input.")
    args = ap.parse_args()

    for path in map(Path, args.result_files):
        res = breakdown(path, Path(args.dataset_dir))
        for wf, block in res.items():
            print(f"\n== {block['split']} | {wf}")
            print(f"{'generation_case':<60}{'true_class':<32}{'n':>4} {'acc':>6} {'mal':>6} {'unc':>6}  top_prediction")
            for case, r in block["by_generation_case"].items():
                tag = "" if r["seen_in_train"] else " *unseen"
                print(f"{case + tag:<60}{r['true_class']:<32}{r['n']:>4} {r['accuracy']:>6.2f} "
                      f"{r['pred_malicious']:>6.2f} {r['pred_uncertain']:>6.2f}  {r['top_prediction']}")
            for grp, a in block["seen_vs_unseen_scenarios"].items():
                print(f"  {grp}: n={a['n']} acc={a['accuracy']} FAR={a['far']} ({a['far_count']}) "
                      f"attack_recall={a['attack_recall']} ({a['attack_recall_count']})")
        if args.save:
            out_path = path.with_name(path.stem + "_breakdown.json")
            out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
