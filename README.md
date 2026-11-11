# IoV Forwarding Degradation Diagnosis (COSC 630/788)

A collaborative multi-agent diagnostic framework for identifying forwarding misbehavior (blackhole and selective forwarding attacks) versus benign network impairments (wireless fading and queue congestion) in crowdsourced Internet of Vehicles (IoV) networks.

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

## Team Coordination
See [TEAM_PROJECT_PLAN.md](TEAM_PROJECT_PLAN.md) for detailed tasks, role definitions, and prompts for each teammate and their AI agents.
