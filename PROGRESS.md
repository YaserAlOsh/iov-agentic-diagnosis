# Project progress

Last updated: 2026-11-18. Deadline: 2026-11-22. Per-person detail: [docs/HANDOFF_REPORT_LEAD.md](docs/HANDOFF_REPORT_LEAD.md)
(results, for the report), [docs/PRESENTATION_GUIDE.md](docs/PRESENTATION_GUIDE.md) (talking points), [TEAM_PROJECT_PLAN.md](TEAM_PROJECT_PLAN.md) (roles).

## Done
| track | item | status |
|---|---|---|
| Yaser | Fine-tuning (LoRA, Qwen3.5-9B), shared adapter + rep adapter | done |
| Yaser | Setup 1: single agent, collaborative, no-follow-up ablation, base and LoRA, validation + 4 test splits | done, 0 failed executions |
| Yaser | Reputation-specialist variant (`collaborative_rep`): base on validation, LoRA on validation + 4 test splits | done |
| Yaser | Setup 2 tool calling: implemented, 50-case check on base model | done (works; accuracy at base level) |
| Saif | PDR rule and Random Forest on validation + 4 test splits | done (results in `experiment_results/baselines/`) |

| Yaser | Setup 2 on the base model, 4 test splits (`single_agent_tools`, `collaborative_tools`) | done, 0 failed executions; accuracy at base-model level, see hand-off section 6 |
| Yaser | Backup after Setup 2 (adapters, all results, logs) | done; metrics committed in `results/` |

## In progress
- Nothing is running on the HPC.

## Not done / open
- Bootstrap confidence intervals (optional).
- Fine-tuning for Setup 2 (would need tool-use trajectory data; future work).
- Report, 3 qualitative case studies, "Material changes from Assignment 2", demo deck, contribution statement (Yiwen).
- Confirm every number in the report against the result files before submission.

## Headline results (Macro-F1, test splits)
| | medium | easy | hard | case-heldout |
|---|---|---|---|---|
| base single | 0.398 | 0.421 | 0.309 | 0.343 |
| LoRA single | 0.909 | 0.889 | 0.694 | 0.596 |
| LoRA collaborative | 0.770 | 0.770 | 0.637 | 0.570 |
| LoRA collaborative + reputation | 0.801 | 0.776 | 0.651 | 0.578 |
| Random Forest | 0.958 | 0.919 | 0.681 | 0.559 |
| PDR rule | 0.676 | 0.685 | 0.567 | 0.451 |

Setup 2 (base model, agent-requested tools): single 0.385 / 0.439 / 0.279 / 0.348, collaborative 0.284 / 0.293 / 0.232 / 0.278,
about the same as the base Setup 1 rows. All runs: [results/RESULTS_TABLE.md](results/RESULTS_TABLE.md); confusion matrices and
per-class scores: [results/llm_metrics/](results/llm_metrics/).

Key points: fine-tuning is the main effect; the single agent beats collaborative; false accusations rise to 10-18%
under shift; the follow-up rule fires in 5% of cases and changes nothing. Single runs, no confidence intervals.
