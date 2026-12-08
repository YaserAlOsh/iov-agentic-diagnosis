"""
Produce every number reported in baselines/README.md from scratch.

Steps (all scoring uses ground truth for evaluation only):
  1. Score the non-LLM baselines on validation and all test splits via run_experiments.py:
     rule (pre-registered), rule_farcap (validation FAR <= 0.05), tabular_rf (clean
     features, primary) and tabular_rf_full (disclosed sensitivity variant).
  2. Per-scenario and seen-vs-unseen breakdowns for the splits with unseen scenarios.
  3. RF seed variation (seeds 0, 1, 2) on every split, using the frozen selected params.
  4. Data / leakage sanity checks: shuffled-label control, best single feature,
     session-ID overlap with train, node-ID range, node-majority predictor.

Outputs: experiment_results/baselines/eval_*.json, *_breakdown.json, summary.json, summary.md

Usage (models must be trained first, see README):
    python -m baselines.report_baselines            # ~10 min on a laptop CPU
    python -m baselines.report_baselines --skip_checks
"""

from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iov_data.adapter import DatasetAdapter  # noqa: E402
from iov_data.schemas import BENIGN_CLASSES  # noqa: E402
from evaluation.breakdown import breakdown  # noqa: E402
from evaluation.metrics import compute_evaluation_metrics  # noqa: E402
from baselines.features import build_matrix, feature_names  # noqa: E402
from baselines.tabular_rf import SEEDS, TabularRFBaseline, selection_path_for  # noqa: E402

OUT = ROOT / "experiment_results" / "baselines"
DEV = "medium_validation_sft"
TESTS = ["easy_test_sft", "medium_test_sft", "hard_stress_test_sft", "case_heldout_test_sft"]
SPLITS = [DEV] + TESTS
WORKFLOWS = ["rule", "rule_farcap", "tabular_rf", "tabular_rf_full"]
UNSEEN_SPLITS = ["hard_stress_test_sft", "case_heldout_test_sft"]


def run_workflows() -> dict:
    table = {}
    for split in SPLITS:
        for wf in WORKFLOWS:
            cmd = [sys.executable, str(ROOT / "run_experiments.py"), "--workflow", wf, "--split", split,
                   "--max_samples", "0", "--output_dir", str(OUT.relative_to(ROOT))]
            subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)
            res = json.loads((OUT / f"eval_{split}_{wf}_nollm.json").read_text(encoding="utf-8"))[wf]
            s, cost = res["metrics"]["summary"], res["metrics"]["execution_cost"]
            table[(split, wf)] = {**s, "avg_runtime_ms": cost["avg_runtime_ms"]}
    return table


def benign_blocked(split: str, wf: str, adapter: DatasetAdapter) -> str:
    res = json.loads((OUT / f"eval_{split}_{wf}_nollm.json").read_text(encoding="utf-8"))[wf]
    truth = {r.sample_id: r.ground_truth.true_behavior for r in adapter.load_split(split)}
    benign = [t for t in res["traces"] if truth[t["case_id"]] in BENIGN_CLASSES]
    blocked = sum(t["action_tier"] == "high_confidence_block" for t in benign)
    return f"{blocked} / {len(benign)}"


def seed_variation(adapter: DatasetAdapter, feature_set: str) -> dict:
    params = json.loads(selection_path_for(feature_set).read_text(encoding="utf-8"))["selected_params"]
    train = adapter.load_split("medium_train_sft")
    splits = {s: adapter.load_split(s) for s in SPLITS}
    runs = collections.defaultdict(list)
    for seed in SEEDS:
        clf = TabularRFBaseline.fit(train, seed=seed, feature_set=feature_set, **params)
        for s, recs in splits.items():
            m = compute_evaluation_metrics(recs, clf.diagnose_batch(recs))["summary"]
            runs[s].append((m["macro_f1"], m["false_accusation_rate"], m["attack_recall"]))
    out = {}
    for s, vals in runs.items():
        a = np.array(vals)
        out[s] = {
            "macro_f1_mean": round(float(a[:, 0].mean()), 4), "macro_f1_sd": round(float(a[:, 0].std(ddof=1)), 4),
            "far_mean": round(float(a[:, 1].mean()), 4), "far_sd": round(float(a[:, 1].std(ddof=1)), 4),
            "attack_recall_mean": round(float(a[:, 2].mean()), 4), "attack_recall_sd": round(float(a[:, 2].std(ddof=1)), 4),
            "seeds": SEEDS,
        }
    return out


def sanity_checks(adapter: DatasetAdapter) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score

    params = json.loads(selection_path_for("clean").read_text(encoding="utf-8"))["selected_params"]
    train, dev = adapter.load_split("medium_train_sft"), adapter.load_split(DEV)
    names = feature_names("clean")
    Xtr, Xdv = build_matrix(train, names), build_matrix(dev, names)
    ytr = np.array([c.ground_truth.true_behavior for c in train])
    ydv = np.array([c.ground_truth.true_behavior for c in dev])

    # Shuffled-label control: checks the training/scoring pipeline, NOT whether a feature proxies the label.
    rng = np.random.default_rng(0)
    shuffled = []
    for i in range(5):
        m = RandomForestClassifier(300, random_state=i, n_jobs=-1, **params).fit(Xtr, rng.permutation(ytr))
        shuffled.append(round(float(f1_score(ydv, m.predict(Xdv), average="macro")), 4))

    # Best single feature: RF with the selected params (100 trees) on one column at a time.
    single = []
    for j, n in enumerate(names):
        m = RandomForestClassifier(100, random_state=0, n_jobs=-1, **params).fit(Xtr[:, [j]], ytr)
        single.append((round(float(f1_score(ydv, m.predict(Xdv[:, [j]]), average="macro")), 4), n))
    single.sort(reverse=True)

    # Session / node ID checks.
    tr_sessions = {c.session_id for c in train}
    sess = {}
    node_major = {}
    tr_nodes = collections.defaultdict(collections.Counter)
    for c in train:
        tr_nodes[c.monitored_node][c.ground_truth.true_behavior] += 1
    all_nodes = set(tr_nodes)
    for s in SPLITS:
        recs = adapter.load_split(s)
        all_nodes |= {c.monitored_node for c in recs}
        shared = sum(c.session_id in tr_sessions for c in recs)
        sess[s] = f"{shared} / {len(recs)} ({100 * shared / len(recs):.1f}%)"
        y = [c.ground_truth.true_behavior for c in recs]
        fallback = collections.Counter(ytr).most_common(1)[0][0]
        pred = [tr_nodes[c.monitored_node].most_common(1)[0][0] if c.monitored_node in tr_nodes else fallback for c in recs]
        node_major[s] = round(float(f1_score(y, pred, average="macro")), 4)
    node_ids = sorted(int(n[1:]) for n in all_nodes if n[1:].isdigit())

    return {
        "shuffled_label_dev_macro_f1": shuffled,
        "best_single_features_dev_macro_f1": single[:5],
        "train_unique_sessions": len(tr_sessions),
        "records_sharing_session_id_with_train": sess,
        "node_id_range": f"N{node_ids[0]}..N{node_ids[-1]} ({len(all_nodes)} distinct)",
        "node_majority_class_predictor_macro_f1": node_major,
    }


def write_markdown(summary: dict) -> str:
    L = ["# Baselines summary (generated by baselines/report_baselines.py)\n"]
    L.append("| Split | Baseline | Macro-F1 | FAR (n/N) | Attack recall (n/N) | Coverage | Acc. on decided | Malicious precision (n/N) | Benign blocked | ms/case | Failed |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for row in summary["results"]:
        L.append(
            f"| {row['split']} | {row['workflow']} | {row['macro_f1']:.3f} | {row['false_accusation_rate']:.3f} ({row['false_accusations_count']}) "
            f"| {row['attack_recall']:.3f} ({row['attack_detected_count']}) | {row['coverage']:.3f} | {row['accuracy_on_decided']:.3f} "
            f"| {row['malicious_precision']:.3f} ({row['malicious_precision_count']}) | {row['benign_high_confidence_block']} "
            f"| {row['avg_runtime_ms']} | {row['failed_executions']} |"
        )
    for fs, sv in summary["rf_seed_variation"].items():
        L.append(f"\n## RF seed variation ({fs} features, seeds {SEEDS})\n")
        L.append("| Split | Macro-F1 mean ± sd | FAR mean ± sd | Attack recall mean ± sd |")
        L.append("|---|---|---|---|")
        for s, v in sv.items():
            L.append(f"| {s} | {v['macro_f1_mean']:.4f} ± {v['macro_f1_sd']:.4f} | {v['far_mean']:.4f} ± {v['far_sd']:.4f} "
                     f"| {v['attack_recall_mean']:.4f} ± {v['attack_recall_sd']:.4f} |")
    L.append("\n## Seen vs. unseen scenario types\n")
    L.append("| Split | Baseline | Group | n | Accuracy | FAR (n/N) | Attack recall (n/N) |")
    L.append("|---|---|---|---|---|---|---|")
    for key, groups in summary["seen_vs_unseen"].items():
        split, wf = key.split("|")
        for g, a in groups.items():
            L.append(f"| {split} | {wf} | {g} | {a['n']} | {a['accuracy']:.3f} | {a['far']} ({a['far_count']}) "
                     f"| {a['attack_recall']} ({a['attack_recall_count']}) |")
    if "checks" in summary:
        L.append("\n## Data / leakage sanity checks\n```")
        L.append(json.dumps(summary["checks"], indent=2))
        L.append("```")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip_checks", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    adapter = DatasetAdapter(ROOT / "Monitoring-Dataset")
    t0 = time.time()

    table = run_workflows()
    results = []
    for (split, wf), s in table.items():
        results.append({"split": split, "workflow": wf, **s, "benign_high_confidence_block": benign_blocked(split, wf, adapter)})
    print(f"[{time.time() - t0:.0f}s] scored {len(results)} split x workflow combinations")

    seen_unseen = {}
    for split in UNSEEN_SPLITS:
        for wf in WORKFLOWS:
            path = OUT / f"eval_{split}_{wf}_nollm.json"
            res = breakdown(path, ROOT / "Monitoring-Dataset")
            path.with_name(path.stem + "_breakdown.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            seen_unseen[f"{split}|{wf}"] = res[wf]["seen_vs_unseen_scenarios"]
    print(f"[{time.time() - t0:.0f}s] breakdowns written")

    summary = {
        "results": results,
        "rf_seed_variation": {fs: seed_variation(adapter, fs) for fs in ("clean", "full")},
        "seen_vs_unseen": seen_unseen,
    }
    print(f"[{time.time() - t0:.0f}s] seed variation done")
    if not args.skip_checks:
        summary["checks"] = sanity_checks(adapter)
        print(f"[{time.time() - t0:.0f}s] sanity checks done")

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "summary.md").write_text(write_markdown(summary), encoding="utf-8")
    print(f"Wrote {OUT / 'summary.json'} and {OUT / 'summary.md'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
