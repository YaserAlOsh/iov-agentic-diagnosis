# Hand-off for the report lead (Yiwen): fine-tuned LLM track

Written by Yaser's track. Everything needed for the report's LLM / fine-tuning sections is here, so you do
not need HPC access. Overall status is in [PROGRESS.md](../PROGRESS.md); every run is in [results/RESULTS_TABLE.md](../results/RESULTS_TABLE.md).
All numbers are final. All test splits were run once, with no tuning on them. Wording of the interpretation
is a suggestion; adjust it after you have read the methodology and results.

## 1. What this track added to the project
Beyond the Track 1 pipeline (PHY + MAC + Arbitrator), we fine-tuned an open model and compared it with the
non-fine-tuned model and with Saif's baselines.

- **Model**: Qwen3.5-9B, bf16, served with vLLM, temperature 0, thinking disabled, max 1024 output tokens.
- **Fine-tuning**: one shared LoRA adapter (rank 16, lr 2e-4, 2 epochs, ~64 min on one H200).
  Training data: 14,000 examples built from `medium_train_sft` (7,000 cases x two prompt types: single agent
  and Arbitrator). The loss is computed on the answer tokens only. A second adapter (rep variant) was trained
  the same way for the 3-specialist system.
- **What the LLM sees**: never raw telemetry. Python tools turn each case into short text summaries (signal,
  mobility, queue, forwarding, reputation); the LLM reads those. The LLM outputs class, confidence and a
  justification. The action tier and recommended action are derived in code from (class, confidence).
- **Workflows compared**
  - `single_agent`: one agent sees all summaries.
  - `collaborative`: PHY + MAC specialists (base model, prompted) -> Arbitrator (fine-tuned). A Python
    follow-up rule adds blockchain evidence for the Arbitrator, but it fires in only ~5% of cases.
  - `ablation_no_followup`: the same with that rule disabled (the required Track 1 ablation).
  - `collaborative_rep`: PHY + MAC + Reputation specialists -> Arbitrator; reputation always arrives and
    there is no Python rule. A pre-declared extra variant.
  - Setup 2 (`single_agent_tools`, `collaborative_tools`): base model only; the model *requests* tools by
    name instead of Python running them. See section 6.

## 2. Main results (test splits, Macro-F1; FAR = false accusation rate; recall = attack recall)

| split | base single | LoRA single (FAR / recall) | LoRA collab | LoRA no-followup | LoRA collab_rep | RF | PDR rule |
|---|---|---|---|---|---|---|---|
| medium_test | 0.398 | **0.909** (2.4% / 88%) | 0.770 | 0.763 | 0.801 | 0.958 | 0.676 |
| easy_test | 0.421 | **0.889** (3.6% / 84%) | 0.770 | 0.766 | 0.776 | 0.919 | 0.685 |
| hard_stress_test | 0.309 | 0.694 (12% / 68%) | 0.637 | 0.641 | 0.651 | 0.681 | 0.567 |
| case_heldout_test | 0.343 | 0.596 (18.3% / 61%) | 0.570 | 0.563 | 0.578 | 0.559 | 0.451 |

- Base collaborative runs score 0.22-0.30 on every split, with attack recall near 0%.
- A second single-agent LoRA (trained alongside the rep variant) scores 0.913 / 0.885 / 0.687 / 0.608,
  i.e. within noise of the first, so the table lists one.
- RF and PDR rule are Saif's baselines (RF = `tabular_rf` and PDR = `rule` in `experiment_results/baselines/`).
  RF with all features is slightly higher on hard (0.706) and case-heldout (0.604).
- FAR for the collaborative variants: medium 2.2-2.4%, hard 9-10%, case-heldout 17-19%.
- All runs had 0 failed executions.
- Each cell is one run, no confidence intervals. Differences of about 0.02 or less are not meaningful.

## 3. What the results support (and what they do not)
1. **Fine-tuning is the main effect**: +0.3 to +0.5 macro-F1 over the base model. The base model never
   accuses attackers (recall ~0) and labels attacks as link degradation or congestion.
2. **The fine-tuned single agent roughly matches the Random Forest under distribution shift**
   (hard, case-heldout) but stays behind it in distribution (medium 0.909 vs 0.958).
3. **The single agent beats the collaborative system** by 0.11-0.14 on medium and by 0.03 on case-heldout.
   Adding the Reputation specialist raised collaborative F1 by only 0.006-0.03, so the extra evidence is not
   the whole explanation.
4. **The follow-up rule makes no measurable difference** (differences under 0.01; it fires in 5% of cases).
5. **False accusations rise under shift** to 10-18% (vs 2-4% in distribution). This is a limitation, and we
   did not tune against the test splits to reduce it.

Where the single-vs-collaborative gap sits (medium_test, rep variant; both fine-tuned):
- Honest-normal, congestion and blackhole are nearly perfect in both workflows.
- Selective forwarding: 128/166 correct for single, 99/166 for collaborative; the 58 collaborative misses
  are mostly called link degradation.
- `uncertain`: 137/169 vs 67/169. Collaborative commits to a firm class (50 as selective forwarding) where
  single abstains. This also explains why collaborative has higher coverage (0.92 vs 0.85) with lower accuracy.
- FAR is the same for both (2.2% vs 2.4%): the honest-class errors are the same ~11-12 link-degradation
  cases called selective forwarding.
- Why the collaborative system loses this information is a hypothesis, not a tested result (see section 5).

## 4. Data and method facts to state in the report
- Splits: train 7,000 / validation 1,000 / medium test 1,000 / easy 500 / hard 1,000 / case-heldout 500.
  Prompts and PHY/MAC thresholds were developed on validation only; test splits were run once.
- Only the final diagnosis label is reliable. The PHY and MAC proxy labels derived from `true_behavior` are
  not clean, so the PHY and MAC specialists were not fine-tuned (prompted base model only).
- The fine-tuning targets are a fixed function of the class, so the model learns to emit the class and the
  justification text is largely templated. Do not present the justifications as evidence of reasoning.

## 5. Limitations to include
- Single runs, no confidence intervals (bootstrap CIs not done).
- Rising FAR under shift (hard, case-heldout).
- The Random Forest remains ahead in distribution.
- The follow-up rule fires in 5% of cases while the single agent always sees reputation: a confound.
- Train/inference mismatch: the Arbitrator was trained on specialist reports from deterministic fallbacks, but
  at inference the specialist reports come from the base LLM. Likely contributes to the collaborative gap
  (hypothesis, not isolated by an ablation).
- Both LoRA adapters were trained on `medium_train_sft` only.
- Setup 2 uses the base model only (see below).

## 6. Setup 2 (agent-requested tool calls) - base model only, full test splits done
Instead of Python running the tools, the model starts with little or no evidence and asks for tools by name
(JSON text protocol, at most 2 rounds, each tool once, unknown names rejected). Details:
[SETUP2_TOOL_CALLING.md](SETUP2_TOOL_CALLING.md). Run once per split, prompts `tools-v1` fixed beforehand.

| split | single_tools F1 (FAR / recall / cov) | collab_tools F1 (FAR / recall / cov) | base Setup 1 single | base Setup 1 collab |
|---|---|---|---|---|
| medium_test | 0.385 (1.2% / 18% / 0.92) | 0.284 (0.4% / 1.2% / 0.72) | 0.398 | 0.276 |
| easy_test | 0.439 (2.0% / 22% / 0.95) | 0.293 (0.4% / 3.5% / 0.72) | 0.421 | 0.301 |
| hard_stress_test | 0.279 (5.8% / 18% / 0.95) | 0.232 (0.2% / 1.8% / 0.75) | 0.309 | 0.220 |
| case_heldout_test | 0.348 (0.9% / 13% / 0.95) | 0.278 (0.4% / 1.8% / 0.77) | 0.343 | 0.260 |

All runs: 0 failed executions, 0 rejected tool requests.

What happened (observations):
- **The protocol works.** The base model produced valid requests, the system executed the tools, and the
  results were fed back before the final answer.
- **Single agent asked for all four available tools in every case** (signal, queue, forwarding, reputation:
  1000/1000 on medium and hard, 500/500 on easy and case-heldout). The choice of tools carries no
  per-case information.
- **Collaborative agents were selective.** On medium (1000 cases): queue 640, reputation 635, signal 588,
  mobility 141, so each specialist skipped a tool in roughly 35-40% of cases (the pattern is the same on the
  other splits).
- **Accuracy is at the base-model level**, within about 0.03 of the Setup 1 base rows (single runs, so
  differences of this size are not meaningful). The model still does not accuse attackers: recall is 1-4% for
  the collaborative variant and 13-22% for the single agent.
- The collaborative variant is very cautious: FAR is under 0.5% but coverage is only 0.72-0.77, i.e. it
  abstains in about a quarter of cases.
- Not tested: whether the cases where a specialist skipped a tool are the ones that get abstained.
- No fine-tuned Setup 2 model exists: it would need request-results-answer trajectory data.
- A reasonable conclusion is that the mechanism is feasible with this model, and that tool access alone does not
  fix the base model's inability to separate attacks from benign causes. The fine-tuned models, not tool access,
  produce the gains.

## 7. What the report still needs from you (per the course rubric)
- 6x6 confusion matrices: already in `results/llm_metrics/*.json` (key `confusion_matrix` under each workflow's
  `metrics`). `scripts/confusion.py` prints them readably but needs the full result files (with traces).
- Three qualitative cases (malicious correct, benign correct, failure/uncertain). Suggestion for case C: an
  `uncertain` case that the collaborative system labelled `malicious_selective_forwarding`.
  `docs/WORKED_EXAMPLE.md` and `python scripts/show_case_views.py --sample-id <ID>` show exactly what each
  agent saw for a case.
- "Material changes from Assignment 2" section, deck and contribution statement.
- Contribution statement for this track: fine-tuning pipeline, prompts v3 / v4-rep, the reputation variant,
  Setup 2 tool calling, and evaluation scripts.

## 8. Where things are in the repo
| item | location |
|---|---|
| prompts (v3, v4-rep) | `agents/prompts.py`, `agents/prompts_rep.py` |
| workflows | `agents/collaborative_workflow.py`, `agents/collaborative_rep.py`, `agents/tool_calling.py`, `baselines/single_agent.py` |
| SFT data builder, training | `scripts/build_toolsummary_sft.py`, `scripts/train_unsloth_lora.py`, `scripts/train.sbatch` |
| evaluation on the HPC | `scripts/eval_llm.sbatch`, `run_experiments.py` |
| tables / confusion | `scripts/results_table.py`, `scripts/confusion.py` |
| worked example | `docs/WORKED_EXAMPLE.md` |
| Setup 2 details | `docs/SETUP2_TOOL_CALLING.md` |
| backup helper | `scripts/backup.sh` |

Metrics for every run (summary, per-class scores, **confusion matrices**) are committed in
[../results/llm_metrics/](../results/llm_metrics/), and [../results/RESULTS_TABLE.md](../results/RESULTS_TABLE.md)
lists all runs in one table. Saif's baseline results are in `experiment_results/baselines/`. The per-case traces
(needed to pick the three qualitative cases) and the adapters are too large for git and live in Yaser's backup;
ask for them when you pick the cases. `python scripts/export_results.py` regenerates the committed files.
