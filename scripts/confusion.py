"""Print true-vs-predicted class counts for result files.

Usage: python scripts/confusion.py experiment_results/eval_medium_validation_sft_*_base.json
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from iov_data.adapter import DatasetAdapter  # noqa: E402


def main(paths):
    adapter = DatasetAdapter()
    truth_cache = {}
    for p in paths:
        d = json.load(open(p, encoding="utf-8"))
        split = d["_run_metadata"]["split"]
        if split not in truth_cache:
            truth_cache[split] = {c.sample_id: c.ground_truth.true_behavior for c in adapter.load_split(split)}
        truth = truth_cache[split]
        for wf, res in d.items():
            if wf.startswith("_") or "traces" not in res:
                continue
            table = defaultdict(Counter)
            for t in res["traces"]:
                table[truth.get(t["case_id"], "?")][t["predicted"]] += 1
            print(f"\n=== {Path(p).name} :: {wf}  (rows = TRUE class, entries = predicted)")
            for true_cls in sorted(table):
                row = ", ".join(f"{k}:{v}" for k, v in table[true_cls].most_common())
                print(f"  {true_cls} ({sum(table[true_cls].values())}) -> {row}")


if __name__ == "__main__":
    main(sys.argv[1:])
