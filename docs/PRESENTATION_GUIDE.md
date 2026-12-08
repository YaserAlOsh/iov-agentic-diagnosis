# Presentation guide: the fine-tuning track in one page

For Yaser, to explain the project without notes. Numbers match [HANDOFF_REPORT_LEAD.md](HANDOFF_REPORT_LEAD.md).

## The problem (20 seconds)
A vehicle relays packets for others. When packets go missing, is the relay *malicious* (blackhole, selective
forwarding) or just *unlucky* (weak signal, full queue)? Punishing an honest relay is worse than missing one,
so the system must be able to say "uncertain". There are 6 classes: honest_normal, honest_link_degradation,
honest_congestion_full_queue, malicious_blackhole, malicious_selective_forwarding, uncertain_needs_more_evidence.

## How a case flows through the system
```
telemetry packet -> Python tools (signal, queue, forwarding, reputation) -> short text summaries
                 -> LLM reads the summaries -> class + confidence + justification
                 -> code derives the action (block / monitor / ...) from (class, confidence)
```
The LLM never sees raw telemetry, only the tool summaries. Ground truth is hidden from every agent.

## The three things we compared
1. **Base vs fine-tuned Qwen3.5-9B.** LoRA = a small trained add-on to the model. We trained it on 14,000
   examples from the training split. Result: macro-F1 about 0.4 -> 0.9 on the medium test. This is the big effect.
2. **One agent vs several.** Single agent sees everything. Collaborative: PHY specialist (signal), MAC
   specialist (queue), optionally a Reputation specialist (blockchain scores), and an Arbitrator that decides.
   The single agent was better: 0.909 vs 0.770 (medium).
3. **Who runs the tools.** Setup 1: Python always runs them. Setup 2: the model *asks* for the tools it wants.
   The base model can do this (valid requests, tools run, results fed back), but accuracy stays at base level
   (single 0.28-0.44, collaborative 0.23-0.29 across the test splits). The single agent asked for all four tools
   every time; the collaborative specialists were selective.

Plus Saif's baselines: a PDR threshold rule and a Random Forest.

## Results table (test splits, Macro-F1)
| | medium | easy | hard | case-heldout |
|---|---|---|---|---|
| base single | 0.398 | 0.421 | 0.309 | 0.343 |
| LoRA single | **0.909** | **0.889** | 0.694 | 0.596 |
| LoRA collaborative | 0.770 | 0.770 | 0.637 | 0.570 |
| LoRA collaborative + reputation | 0.801 | 0.776 | 0.651 | 0.578 |
| Random Forest | 0.958 | 0.919 | 0.681 | 0.559 |
| PDR rule | 0.676 | 0.685 | 0.567 | 0.451 |

Metrics: **FAR** = share of honest relays wrongly accused (lower is better). **Attack recall** = share of attacks
caught. **Coverage** = share of cases where the system committed to an answer.

## Five messages to say out loud
1. Fine-tuning turns a model that never catches attackers (recall ~0) into one that catches 60-88%.
2. The fine-tuned single agent ~ Random Forest under distribution shift, but the Random Forest wins in distribution.
3. More agents did not help: the collaborative system loses information when specialists pass summaries on.
   Adding a Reputation specialist helped a little (+0.01 to +0.03).
4. The Python "follow-up" rule is irrelevant: it fires in only 5% of cases (the required ablation).
5. Honest limitation: under shift the system wrongly accuses 10-18% of honest relays.

## Where the collaborative system fails (use for a case study)
On medium test, almost all errors are in two classes. *Selective forwarding* is mistaken for link degradation
(58 cases vs 31 for the single agent). *Uncertain* cases get a firm label (collaborative: 102 of 169; single
agent: 32). The other four classes are near perfect in both.

## Likely questions
- **Why not fine-tune PHY and MAC?** Their proxy labels derived from the dataset's `true_behavior` are unreliable.
  Only the final label is clean.
- **Is the model reasoning or memorising?** Targets are a function of the class, so the justification is largely
  templated. We report classification, not reasoning quality.
- **Did you tune on the test sets?** No. Prompts and thresholds were fixed on validation; each test split was run once.
- **Why is the collaborative system worse?** Information passes through text summaries, and there is a
  train/inference mismatch for the Arbitrator (trained on deterministic specialist reports, tested with LLM-written
  ones). Both are hypotheses we did not isolate.
- **Are the differences significant?** Single runs, no confidence intervals; differences of ~0.02 are noise.
- **Why Qwen3.5-9B and LoRA?** It fits on one GPU, so training took ~1 hour and evaluation ~40 minutes per split.
- **What would you do next?** Fine-tune the specialists on clean labels, train tool-use trajectories for
  Setup 2, add bootstrap confidence intervals, tune the system against false accusations under shift.

## If asked to show it live
`python scripts/show_case_views.py --sample-id <ID>` prints what the data holds for one case and exactly what
each agent sees ([WORKED_EXAMPLE.md](WORKED_EXAMPLE.md) has a saved example).
