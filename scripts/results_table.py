"""Collect all experiment_results/eval_*.json into one markdown table.

Usage: python scripts/results_table.py [glob]     (default: experiment_results/eval_*.json)
Columns: split, workflow, run tag, Macro-F1, FAR, attack recall, coverage, failed executions.
"""
import glob
import json
import sys


def main(pattern):
    rows = []
    for p in sorted(glob.glob(pattern)):
        d = json.load(open(p, encoding="utf-8"))
        meta = d.get("_run_metadata", {})
        for wf, res in d.items():
            if wf.startswith("_") or "metrics" not in res:
                continue
            s = res["metrics"]["summary"]
            rows.append((meta.get("split", "?"), wf, meta.get("run_tag") or meta.get("backend") or "-",
                         meta.get("max_samples"), s["macro_f1"], s["false_accusation_rate"],
                         s["attack_recall"], s["coverage"], s.get("failed_executions", "n/a")))
    print("| split | workflow | tag | n_max | Macro-F1 | FAR | attack recall | coverage | failed |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda x: (x[0], x[1], str(x[2]))):
        print("| " + " | ".join(str(x) for x in r) + " |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "experiment_results/eval_*.json")
