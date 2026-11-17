# Setup 2 (experimental): agent-requested tool calls

Status: implemented and unit-tested with stub LLMs; NOT yet run on the HPC.
If it is not used in the final report, delete: `agents/tool_calling.py`, `tests/test_tool_calling.py`,
this file, and the `single_agent_tools` / `collaborative_tools` branches in `run_experiments.py`.

## What changes versus Setup 1
Setup 1: Python always runs the tools and the LLM reads summaries.
Setup 2: the LLM starts with no (single agent) or partial (Arbitrator) evidence and asks for tools by name.

| | single_agent_tools | collaborative_tools |
|---|---|---|
| Starts with | node id, missing-evidence list | specialist reports + forwarding stats |
| Allowlist | all 5 tools | the 4 not already in its prompt (signal, mobility, queue, blockchain) |
| Python follow-up rule | n/a | OFF (model decides, replaces the 5%-trigger rule) |
| LLM calls / case | 1-3 | 2 specialists + 1-3 |

Same mechanism for both (`ToolLoop`): JSON text protocol, <= 2 tool-request rounds, each tool once,
no model-supplied arguments, unlisted names rejected and logged (`rejected_tool:*` in `evidence_references`),
shared retry / circuit-breaker (`JSONCaller`), endless requests fail closed as a failed execution.
Action tier / recommended action are still derived in code from (class, confidence).

## Run
```
sbatch --export=ALL,MODEL=unsloth/Qwen3.5-9B,TAG=base_tools,WORKFLOWS="single_agent_tools collaborative_tools" scripts/eval_llm.sbatch
```
Analyse which tools were requested: `evidence_references` in each trace (`tool:*`).

## Caveats to state in the report
* The fine-tuned adapter was trained on Setup 1 prompts (fixed evidence, direct answer). It will likely ignore the
  tool protocol and answer with no evidence, so Setup 2 is evaluated on the BASE model only. Fine-tuning for Setup 2
  would need trajectory data (request -> results -> answer), which was not built.
* Prompt version `tools-v1`; Setup 1 prompts (v3) are untouched, golden tests still pass.
