# Qwen LoRA and Multi-Agent Experiment Plan

## Objective

Use one open-weight Qwen instruct model and one shared LoRA adapter for a
controlled comparison of:

1. PDR rule baseline.
2. Random Forest baseline.
3. Single-agent LLM baseline.
4. Collaborative PHY/MAC/Arbitrator workflow.
5. Collaborative workflow without the operational follow-up check.

The LLM-based comparisons must use the same base model, adapter, generation
settings, and dataset protocol. The only intentional difference is the
workflow and role prompts.

## Option A architecture

The multi-agent system does not require separate model weights or GPU
instances. The same Qwen model can run sequentially with different prompts:

```text
Qwen + PHY prompt + PHY telemetry
    -> structured PHY report

Qwen + MAC prompt + MAC/queue telemetry
    -> structured MAC report

Qwen + Arbitrator prompt + specialist reports + forwarding evidence
    -> final DiagnosisOutput

Optional deterministic follow-up:
    blockchain and multi-watchdog tools
```

The current implementation uses one `LLMClient` sequentially. Separate
instances are a throughput optimization, not a requirement for the research
definition of multi-agent collaboration.

## Data protocol and leakage rules

| Purpose | Split |
|---|---|
| LoRA supervised training | `medium_train_sft` |
| Prompt/configuration selection | `medium_validation_sft` |
| Final evaluation | `easy_test_sft`, `medium_test_sft` |
| Stress/held-out evaluation | `hard_stress_test_sft`, `case_heldout_test_sft` |

Never tune prompts, LoRA settings, model choice, or thresholds on test labels.
The earlier 20-case `easy_test_sft` run is exploratory only and must not be
used to select the final adapter or prompt.

The preparation script reconstructs inputs from observable `window` and
`raw_sources` only. It excludes top-level ground truth and evaluator metadata,
and replaces identifiers with placeholders. The assistant diagnosis remains
the supervised target.

## Local Windows development

Run commands from the repository root in PowerShell.

### 1. Confirm the local Qwen server

The current server is:

```text
http://127.0.0.1:8001/v1
model: use the ID returned by /v1/models
```

Check it:

```powershell
Invoke-RestMethod http://127.0.0.1:8001/v1/models | ConvertTo-Json -Depth 6
```

For development, keep one server process and run requests sequentially.
Use a completion budget of at least 4096 because Qwen may consume part of the
budget for reasoning before emitting the required JSON.
For the local llama.cpp Qwen server, pass `--disable_thinking` to use the
server-supported `enable_thinking=false` chat-template option and avoid
spending most of the completion budget on hidden reasoning.

### 2. Run an inference smoke test

Use the model ID printed by `/v1/models`:

```powershell
python .\run_experiments.py `
  --workflow single_agent `
  --split easy_test_sft `
  --max_samples 1 `
  --backend openai `
  --endpoint_url "http://127.0.0.1:8001/v1" `
  --model_name "<qwen-model-id>" `
  --max_tokens 2048
```

Then test one collaborative case:

```powershell
python .\run_experiments.py `
  --workflow collaborative `
  --split easy_test_sft `
  --max_samples 1 `
  --backend openai `
  --endpoint_url "http://127.0.0.1:8001/v1" `
  --model_name "<qwen-model-id>"
```

Do not run multiple experiment processes against the one local model.

### 3. Prepare SFT data

```powershell
python .\scripts\prepare_sft_data.py
```

Outputs are intentionally outside the root source files:

```text
artifacts/sft_data/medium_train_sft.jsonl
artifacts/sft_data/medium_validation_sft.jsonl
```

The script fails if forbidden evaluator fields appear in model inputs.

### 4. Install the Unsloth training stack

Use the installation command recommended by the current Unsloth documentation
for the installed CUDA/PyTorch combination. Do not mix a random PyTorch wheel
with the Unsloth environment. Verify the environment before training:

```powershell
python -c "import torch, unsloth, transformers, trl, datasets; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### 5. Fine-tune Qwen with one shared LoRA adapter

The model argument can be a Hugging Face model ID or a local Transformers
checkpoint. A GGUF server file is for inference and is not the normal input to
Unsloth training; use the corresponding trainable Qwen checkpoint.

```powershell
python .\scripts\train_unsloth_lora.py `
  --model "<qwen-9b-instruct-transformers-checkpoint>" `
  --train-file ".\artifacts\sft_data\medium_train_sft.jsonl" `
  --validation-file ".\artifacts\sft_data\medium_validation_sft.jsonl" `
  --output-dir ".\outputs\qwen9b-iov-lora" `
  --max-seq-length 8192 `
  --epochs 1 `
  --learning-rate 0.0002 `
  --lora-rank 16
```

The first run is a development run. Select settings only from validation
metrics. Keep the final adapter, prompts, and generation configuration fixed
before test evaluation.

## H200 HPC migration

Port the repository and prepared data to the cluster; do not copy the local
GGUF server state as the training artifact. On the H200 node:

```bash
git clone <repository-url>
cd iov-agentic-diagnosis
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the cluster-compatible PyTorch and Unsloth stack according to the
cluster CUDA module, then install project dependencies. Copy or regenerate:

```text
Monitoring-Dataset/
scripts/
agents/
iov_data/
iov_llm/
tools/
evaluation/
run_experiments.py
```

Prepare data on the node:

```bash
python scripts/prepare_sft_data.py
```

Train:

```bash
python scripts/train_unsloth_lora.py \
  --model <qwen-9b-instruct-transformers-checkpoint> \
  --train-file artifacts/sft_data/medium_train_sft.jsonl \
  --validation-file artifacts/sft_data/medium_validation_sft.jsonl \
  --output-dir outputs/qwen9b-iov-lora \
  --max-seq-length 8192 \
  --epochs 1 \
  --learning-rate 0.0002 \
  --lora-rank 16
```

Serve the frozen base model plus adapter using the cluster's supported
OpenAI-compatible serving command. Record the resulting endpoint and model
ID. The experiment runner only needs:

```text
endpoint_url = https://<cluster-host>/v1
model_name = <served-model-id>
backend = openai
```

## Final evaluation protocol

After selecting the model, adapter, prompts, and generation settings on
`medium_validation_sft`, run each workflow on the untouched test splits:

```powershell
python .\run_experiments.py --workflow single_agent --split easy_test_sft --max_samples 0 --backend openai --endpoint_url "<endpoint>/v1" --model_name "<model>"
python .\run_experiments.py --workflow collaborative --split easy_test_sft --max_samples 0 --backend openai --endpoint_url "<endpoint>/v1" --model_name "<model>"
python .\run_experiments.py --workflow ablation_no_followup --split easy_test_sft --max_samples 0 --backend openai --endpoint_url "<endpoint>/v1" --model_name "<model>"
```

Repeat for `medium_test_sft`, `hard_stress_test_sft`, and
`case_heldout_test_sft`. Report Macro-F1, the 6x6 confusion matrix, FAR,
attack recall, coverage, runtime, token usage, tool calls, and the difference
between collaborative and no-follow-up ablation.

## Reproducibility record

For every final run record:

- base model and exact revision;
- LoRA rank, alpha, dropout, learning rate, epochs, seed;
- tokenizer and maximum sequence length;
- serving engine and quantization;
- temperature, maximum output tokens, and endpoint model ID;
- dataset split and sample count;
- git commit and output artifact path.
