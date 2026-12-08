# Baselines (Teammate 2: Saif Aljneibi)

> **Work in progress:** the numbers below predate the audit fixes and will be replaced from
> `experiment_results/baselines/summary.md` (`python -m baselines.report_baselines`).
> The scored `eval_*.json` files in `experiment_results/baselines/` are current.

Three comparison baselines for the Track 1 collaborative system. All three emit
`DiagnosisOutput` records and are scored by the shared `evaluation/metrics.py`.

| Baseline | File | Uses LLM | Tuned / trained on |
|---|---|---|---|
| 1. PDR threshold rule | `pdr_rule.py`, `tune_pdr_rule.py` | no | `medium_validation_sft` (thresholds only) |
| 2. Random Forest | `tabular_rf.py` | no | fit on `medium_train_sft`, settings chosen on `medium_validation_sft` |
| 3. Single tool-using LLM agent | `single_agent.py` | yes (same `LLMClient` as the collaborative workflow) | not tuned |

Shared pieces: `features.py` (feature extraction), `common.py` (class + confidence → action tier).

## Reproduce

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v              # 17 tests, no data or model server needed

python -m baselines.tune_pdr_rule                    # ~15 s -> baselines/configs/pdr_rule_thresholds.json
python -m baselines.tabular_rf                       # ~1.5 min -> baselines/models/tabular_rf.joblib (git-ignored)
                                                     #             + baselines/configs/tabular_rf_selection.json
# Score a split (the rule and RF ignore --backend):
python run_experiments.py --workflow rule       --split medium_test_sft --max_samples 0 --output_dir experiment_results/baselines
python run_experiments.py --workflow tabular_rf --split medium_test_sft --max_samples 0 --output_dir experiment_results/baselines
# Single agent (needs the team's model endpoint; use the same --model_name as the collaborative runs):
python run_experiments.py --workflow single_agent --split medium_test_sft --max_samples 0 --backend ollama --model_name llama3.1:8b
# Per-scenario breakdown of any saved result:
python -m evaluation.breakdown experiment_results/baselines/eval_hard_stress_test_sft_tabular_rf_nollm.json
```

Tested with Python 3.11.9, numpy 2.4.6, scikit-learn 1.9.1, joblib 1.6.0 on Windows 11, CPU only.

## Protocol (fixed before any test split was scored)

* **Inputs**: only the agent-visible telemetry (`CaseRecord.raw_sources`). No ground truth,
  no sample/session/node IDs, no generation-case metadata. Enforced by a unit test that
  makes any ground-truth access raise.
* **Missing evidence**: a missing value becomes `NaN` with an explicit `*_missing` flag; no
  silent imputation. The RF handles `NaN` natively; in the rule, a missing queue or RSSI
  signal never counts as a benign explanation, and a missing PDR makes the rule abstain.
* **Selection objective** (both baselines): 6-class macro-F1 on validation, ties broken by
  lower FAR, then by first grid point. No test split is loaded during tuning, and the
  tuner refuses any split whose name contains `test`.
* **Rule grid v2**: the first tuning run's optimum sat on the edge of the grid for
  `rssi_thresh` and `queue_drop_thresh`, so those two ranges were widened and the
  tuning rerun. Objective, data and rule structure were unchanged.
* **Confidence** is a label, not a probability. Rule: fixed per branch. RF: top-class
  vote share (≥0.80 high, ≥0.50 medium, else low). Neither is calibrated.
* **Determinism**: the rule is deterministic. The RF uses `random_state=0`, and retraining
  reproduces identical predictions. Seed variation (seeds 0–2) on validation:
  macro-F1 0.9471 ± 0.0023, FAR 0.0240 ± 0.0020. Single-agent runs at temperature 0
  still need ≥3 repetitions when run (the spec requires this for stochastic workflows).
* **Leakage checks**: training the RF on shuffled labels gives chance-level validation
  macro-F1 (0.15–0.19), and no single feature exceeds 0.51 macro-F1 on its own.
  Session IDs are near-unique (about 1% repeat across splits, consistent with random
  collisions). Node IDs N0–N249 recur in every split, so they are names, not entities,
  and are excluded from the features.

Chosen rule thresholds: normal PDR ≥ 0.90, blackhole ≤ 0.15, selective ≤ 0.70,
queue drop ≥ 60 % (occupancy test disabled), worst-link RSSI ≤ −84 dBm, local PDR.
Chosen RF: 300 trees, `max_depth=None`, `min_samples_leaf=1`, `max_features=0.3`, 70 features.

## Results (all cases, 0 failed executions)

| Split | Baseline | Macro-F1 | FAR (n/N) | Attack recall (n/N) | Coverage |
|---|---|---|---|---|---|
| medium_validation (dev) | rule | 0.674 | 0.154 (77/501) | 0.928 (310/334) | 0.876 |
| | RF | 0.948 | 0.026 (13/501) | 0.958 (320/334) | 0.854 |
| easy_test | rule | 0.685 | 0.128 (32/250) | 0.935 (159/170) | 0.890 |
| | RF | 0.925 | 0.028 (7/250) | 0.888 (151/170) | 0.858 |
| medium_test | rule | 0.676 | 0.142 (71/499) | 0.946 (314/332) | 0.881 |
| | RF | 0.957 | 0.030 (15/499) | 0.973 (323/332) | 0.848 |
| hard_stress_test | rule | 0.567 | 0.180 (81/450) | 0.885 (301/340) | 0.845 |
| | RF | 0.706 | 0.062 (28/450) | 0.629 (214/340) | 0.618 |
| case_heldout_test | rule | 0.451 | 0.277 (65/235) | 0.941 (160/170) | 0.816 |
| | RF | 0.604 | 0.200 (47/235) | 0.571 (97/170) | 0.646 |

Insufficient-evidence handling in the metrics: `uncertain_needs_more_evidence` is a scored
class in the confusion matrix and macro-F1; it counts as a miss for attack recall, as
not-accused for FAR, and as not covered. Failed executions are scored as abstentions and
counted separately (`failed_executions`).

Machine-readable results, with full per-case traces, are in `experiment_results/baselines/`;
the `*_breakdown.json` files give per-scenario numbers.

## Findings for the report

1. **In-distribution, the supervised RF is a strong baseline** (macro-F1 0.93–0.96,
   FAR ≈ 3 %). The agentic system has to be compared against this honestly, not only
   against the rule.
2. **Unseen scenario types break the RF.** `case_heldout_test` contains only scenario
   types absent from training; `hard_stress_test` has 7 of 14. There, RF attack recall
   drops to 0.57–0.63:
   * `fake_link_excuse_selective` (attacker claims a bad link): RF abstains 57–71 % and
     flags only 18–35 % as malicious. The rule flags 76–89 % because its tuned RSSI cutoff
     (−84 dBm) rarely accepts the excuse.
   * `mobility_route_instability` (honest node, link loss from mobility): RF accuses 59 %
     on case_heldout, which is most of its FAR there.
3. **The rule cannot abstain sensibly.** On `contradictory_watchdogs` and
   `local_forwarding_but_downstream_missing` (true class: uncertain) it accuses 40–65 %,
   while the RF correctly abstains ≈ 90 %. The rule ignores peer watchdog reports by design.
4. **The rule's main false-accusation source** is honest link degradation that the
   −84 dBm cutoff does not catch, which then gets labelled selective forwarding
   (77 of 167 such cases on validation).

## Limitations

* The RF's high in-distribution score reflects synthetic scenarios that share generators
  with the training data; the unseen-scenario splits are the more realistic estimate.
* Both non-LLM baselines see all evidence at once. The single agent sees all tool
  outputs, including blockchain reputation on every case, whereas the collaborative
  Arbitrator sees reputation only when its follow-up check fires. State this
  evidence-access difference in the comparison.
* The single agent calls a fixed set of five tools on every case; the LLM does not
  choose tools. The same is true of the collaborative specialists, so the comparison
  is matched, but it should not be described as autonomous tool selection.
