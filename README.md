# Evidence-Based Forwarding Diagnosis in Internet of Vehicles Networks

**COSC 630/788 Advanced Computer Networks | Khalifa University | Saif Aljneibi, Yaser Alesh, Yiwen Xiong**

A collaborative multi-agent diagnostic framework for identifying forwarding misbehavior (blackhole and selective forwarding attacks) versus benign network impairments (wireless fading and queue congestion) in crowdsourced Internet of Vehicles (IoV) networks.

## Submission Packages

- **`IoV_Submission_Package.zip`** (Main Package): Contains the full source code (`iov-agentic-diagnosis/`), dataset (`Monitoring-Dataset/`), tests, scripts, consolidated evaluation metrics (`experiment_results/all_results_metrics.csv`, `experiment_results/summary_table.md`), and final reports/presentations (`iov_complete/`).
- **`IoV_LoRA_Adapters.zip`** (Adapter Weights — Separate Archive): Contains the 5 fine-tuned Qwen3.5 LoRA adapter weight directories (`qwen35-4b-iov-lora-rep`, `qwen35-9b-iov-lora`, `qwen35-9b-iov-lora-rep`, `qwen35-9b-iov-lora-rep-noflags`, `qwen35-27b-iov-lora-rep`) with `adapter_model.safetensors`, `adapter_config.json`, and tokenizer/template files (intermediate checkpoints and merged full-model weights are excluded).

## Features
- **Strict Ground-Truth Isolation**: Agents receive only telemetry slices; labels are kept strictly evaluator-side.
- **Deterministic Tool Calling**: Functions for wireless statistics, queue occupancy, delay, and cross-watchdog consistency.
- **Track 1 Multi-Agent Workflow**: Physical Layer Specialist + MAC/Queue Specialist + Cross-Layer Arbitrator with operational follow-up decisions.
- **Track 1 Ablation**: Toggleable cross-check operational decision.
- **Complete Metric Accounting**: 6x6 Confusion Matrix, Macro-F1, False Accusation Rate (FAR), Attack Recall, and Coverage.
- **Decoupled LLM Backend**: Run via Local Ollama, Remote HTTP / `zrok` tunnel, OpenAI-compatible APIs, or offline Mock.

## Quickstart

### 1. Verify Pipeline (Offline Mock - No GPU Needed)
```bash
python run_experiments.py --workflow all --split easy_test_sft --max_samples 20 --backend mock
```

### 2. Run with Local Ollama
```bash
python run_experiments.py --workflow collaborative --split easy_test_sft --max_samples 50 --backend ollama --model_name llama3.1:8b
```

### 3. Run with Remote Work Machine via zrok Tunnel
On the work machine running Ollama:
```bash
ollama run llama3.1:8b
zrok share public http://localhost:11434
```
On your experiment machine:
```bash
python run_experiments.py --workflow collaborative --split easy_test_sft --max_samples 50 --backend remote_http --endpoint_url "https://<your-token>.share.zrok.io"
```

### 4. Run once with a Standard OpenAI-Compatible Endpoint
The runner reads the API key from `STRATA_API_KEY` (or `OPENAI_API_KEY`) and
sends it as a Bearer token without storing it in the repository:
```powershell
$env:STRATA_API_KEY = "<your-api-key>"
python run_experiments.py --workflow collaborative --split easy_test_sft --max_samples 1 --backend openai --endpoint_url "https://<provider-host>/v1" --model_name "<provider-model>"
```
Use `--workflow ablation_no_followup` for the one-time ablation run. Do not use
`--workflow all` with a one-time quota, because it invokes four workflows.

### 5. Run the Local Strata Model
Strata is supported directly through its local OpenAI-compatible endpoint at
`http://127.0.0.1:8080/v1`. The model name defaults to the currently reported
loaded model (`swift-1.5-iq2_xs`):
```powershell
python run_experiments.py --workflow single_agent --split easy_test_sft --max_samples 1 --backend strata
```
This sends one request for one case and is the safest first test when only one
large model instance is available. Requests are made sequentially; do not run
multiple experiment processes against Strata concurrently. The collaborative
workflow makes multiple LLM calls per case, so use it only after confirming
Strata can handle the additional sequential requests.

## Project Status
See [PROGRESS.md](PROGRESS.md) for what is done, what is running and what is still open, with the headline results.
All LLM run metrics and confusion matrices: [results/RESULTS_TABLE.md](results/RESULTS_TABLE.md) and `results/llm_metrics/`.
Fine-tuning track write-ups: [docs/HANDOFF_REPORT_LEAD.md](docs/HANDOFF_REPORT_LEAD.md) (for the report) and
[docs/PRESENTATION_GUIDE.md](docs/PRESENTATION_GUIDE.md) (talking points).

## Team Coordination
See [TEAM_PROJECT_PLAN.md](TEAM_PROJECT_PLAN.md) for detailed tasks, role definitions, and prompts for each teammate and their AI agents.
