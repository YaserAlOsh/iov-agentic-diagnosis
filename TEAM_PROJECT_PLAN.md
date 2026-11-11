# COSC 630/788 Course Project: Collaborative Agentic Diagnosis for IoV Forwarding Degradation

**Track**: Track 1 — Collaborative Diagnosis Agents  
**Team Members**: Saif Aljneibi (100068005), Yaser Alesh (100067945), Yiwen Xiong (100070033)  
**Final Submission Deadline**: Monday, November 22, 2026  

---

## 1. Executive Summary & Grading Rubric

This project implements and evaluates an **Agentic AI Watchdog** system for crowdsourced Internet of Vehicles (IoV) networks. When packets are dropped at an intermediate relay, the system distinguishes **benign causes** (wireless signal fading, queue congestion) from **malicious behavior** (blackhole suppression, selective forwarding). When evidence is conflicting or insufficient, the system abstains with `uncertain_needs_more_evidence` rather than falsely accusing honest relays.

### Grading Weights (From Official Course Specification)
| Criterion | Weight | Key Expectations |
| :--- | :--- | :--- |
| **Working Pipeline & Implementation** | 30% | Robust execution, data adapter, tool calling, error handling, clean configuration. |
| **Agentic Design & Track 1 Mechanism** | 25% | Multi-agent role separation (PHY vs MAC vs Arbitrator), cross-checking operational decisions, ablation study. |
| **Evaluation Quality & Analysis** | 25% | 6x6 Confusion Matrix, Macro-F1, False Accusation Rate (FAR), Attack Recall, Coverage, 3 qualitative case studies. |
| **Report & Demonstration** | 20% | Research-paper format report, updated literature, changes from Assignment 2, live walkthrough. |

---

## 2. Project Architecture & Directory Layout

The codebase is strictly modularized into independent packages so all teammates can work concurrently without merge conflicts.

```
project/
├── iov_llm/                    # Decoupled LLM client package (Ollama, zrok HTTP, OpenAI, Mock)
│   ├── client.py               # Unified LLM client with token & latency accounting
│   └── __init__.py
├── iov_data/                   # Dataset adapter & strict schema isolation
│   ├── schemas.py              # Typed dataclasses (Ground Truth strictly hidden from agents)
│   ├── adapter.py              # Loader for 6 JSONL dataset splits
│   └── __init__.py
├── tools/                      # Callable deterministic domain evidence functions
│   ├── wireless_tools.py       # PHY signal & mobility stats
│   ├── queue_tools.py          # MAC buffer occupancy & drop rate
│   ├── forwarding_tools.py     # Local PDR & multi-watchdog cross-check
│   ├── registry.py             # Callable function dispatcher with JSON schemas
│   └── __init__.py
├── baselines/                  # Mandatory comparison baselines
│   ├── pdr_rule.py             # Baseline 1: Non-agentic PDR threshold rule
│   ├── tabular_rf.py           # Baseline 2: Supervised Random Forest classifier
│   ├── single_agent.py         # Baseline 3: Centralized single tool-using LLM agent
│   └── __init__.py
├── agents/                     # Track 1 Collaborative Multi-Agent System
│   ├── phy_agent.py            # Physical Layer Specialist (wireless fading)
│   ├── mac_agent.py            # MAC & Queue Specialist (buffer congestion)
│   ├── arbitrator.py           # Cross-Layer Arbitrator (operational follow-up cross-check)
│   ├── collaborative_workflow.py # Full collaborative pipeline & ablation runner
│   └── __init__.py
├── evaluation/                 # Metrics & accounting engine
│   ├── metrics.py              # 6x6 Confusion Matrix, FAR, Attack Recall, Coverage, Costs
│   └── __init__.py
├── Monitoring-Dataset/         # Provided JSONL benchmarks
│   ├── easy_test_sft.jsonl     (500 cases)
│   ├── medium_test_sft.jsonl   (1,000 cases)
│   ├── hard_stress_test_sft.jsonl (1,000 cases - stress test under partial observability)
│   ├── medium_train_sft.jsonl  (7,000 cases - for baseline calibration & prompts)
│   └── medium_validation_sft.jsonl (1,000 cases)
├── experiment_results/         # Generated metrics JSON files and case traces
├── run_experiments.py          # Unified CLI experiment execution script
├── TEAM_PROJECT_PLAN.md        # This master coordination plan
└── README.md                   # Environment and execution quickstart
```

---

## 3. Parallel Work Breakdown Structure (3 Teammates)

Each teammate has their own AI coding agent. Below is the self-contained prompt and task plan for each teammate.

```
+---------------------------------------------------------------------------------------+
|                                MASTER WORK DIVISION                                   |
+------------------------------------+--------------------------------------------------+
| Teammate 1 (Yaser Alesh)           | Multi-Agent Coordination & LLM Infrastructure    |
| Teammate 2 (Saif Aljneibi)         | Baselines & Classification Specialist            |
| Teammate 3 (Yiwen Xiong)           | Benchmarking, Stress Testing & Final Report Lead |
+------------------------------------+--------------------------------------------------+
```

---

### Teammate 1: Multi-Agent & LLM Infrastructure Lead (Yaser Alesh)

**Goal**: Own the LLM serving backend, prompt engineering, multi-agent arbitration, operational follow-up decisions, and Track 1 ablations.

#### Specific Responsibilities:
1. **LLM Serving & Remote zrok Tunnel**:
   - Host the open-weight model (`llama3.1:8b` or `qwen2.5:7b`) on your 16GB work machine via Ollama.
   - Run `zrok share public http://localhost:11434` to produce a secure HTTPS endpoint.
   - Configure `iov_llm/client.py` with `backend="remote_http"` pointing to the zrok tunnel.
2. **Track 1 Agent Prompts & Operational Decision**:
   - Refine the specialist prompts in `agents/phy_agent.py` and `agents/mac_agent.py`.
   - In `agents/arbitrator.py`, ensure the **operational cross-checking decision** triggers whenever PHY and MAC specialists report "unsupported" but forwarding drops are severe. In that case, the Arbitrator calls `cross_validate_multi_watchdogs` and `query_blockchain_reputation`.
3. **Track 1 Ablation Experiment**:
   - Implement and run the ablation variant (`--workflow ablation_no_followup`) where the follow-up check is disabled.
   - Record what the operational cross-check contributes to reducing false accusations.

> **Prompt to feed your AI Agent**:
> *"You are working as Teammate 1 (Multi-Agent & LLM Infrastructure Lead) on the COSC 788 IoV Forwarding Degradation project. Read TEAM_PROJECT_PLAN.md and inspect agents/arbitrator.py, agents/phy_agent.py, agents/mac_agent.py, and iov_llm/client.py. Your task is to verify that the Arbitrator makes an explicit operational cross-check decision when evidence is conflicting or unresolved, and verify that the Track 1 ablation (workflow with follow-up disabled) is logged cleanly in experiment_results."*

---

### Teammate 2: Baselines & Tabular Classifier Specialist (Saif Aljneibi)

**Goal**: Implement, calibrate, and evaluate the non-agentic baseline, the tabular supervised classifier, and the single-agent comparison baseline.

#### Specific Responsibilities:
1. **Baseline 1 — PDR Threshold Rule (`baselines/pdr_rule.py`)**:
   - Use `Monitoring-Dataset/medium_validation_sft.jsonl` to tune threshold values ($\tau_{\text{normal}}$, $\tau_{\text{blackhole}}$, $\tau_{\text{selective}}$).
   - Document how thresholds were selected without peeking at the test sets.
2. **Baseline 2 — Supervised Tabular Classifier (`baselines/tabular_rf.py`)**:
   - Write a lightweight feature extraction script extracting: `local_pdr`, `rssi_mean`, `rssi_min`, `queue_occupancy_mean`, `queue_drop_percent`, `delay_ms`, `reputation_score`, etc.
   - Train a Random Forest classifier (`scikit-learn`) on `medium_train_sft.jsonl`.
   - Output predictions adhering to `DiagnosisOutput` so it plugs directly into `evaluation/metrics.py`.
3. **Baseline 3 — Single Tool-Using LLM Agent (`baselines/single_agent.py`)**:
   - Run the centralized single-agent baseline on the same test cases with a matched tool and token budget.
   - Compare its performance against the 3-agent collaborative system.

> **Prompt to feed your AI Agent**:
> *"You are working as Teammate 2 (Baselines Specialist) on the COSC 788 IoV project. Read TEAM_PROJECT_PLAN.md. Your task is to: (1) Calibrate baselines/pdr_rule.py on medium_validation_sft.jsonl; (2) Create baselines/tabular_rf.py training a Random Forest on medium_train_sft.jsonl; and (3) Run baselines/single_agent.py to generate comparative baseline results on easy_test_sft and medium_test_sft."*

---

### Teammate 3: Benchmarking, Stress Testing & Report Lead (Yiwen Xiong)

**Goal**: Execute comprehensive evaluation across all dataset splits (Easy, Medium, Hard Stress), perform the 3 required qualitative case audits, and lead the research paper drafting.

#### Specific Responsibilities:
1. **Benchmark Execution across Difficulty Tiers**:
   - Run `run_experiments.py` on:
     - `easy_test_sft.jsonl`
     - `medium_test_sft.jsonl`
     - `hard_stress_test_sft.jsonl` (critical for demonstrating resilience under partial observability & conflicting evidence).
   - Collate the summary metrics: 6x6 Confusion Matrix, Macro-F1, False Accusation Rate (FAR), Attack Recall, and Coverage.
2. **Three In-Depth Qualitative Case Studies (Mandatory for Section 6 of Spec)**:
   - Case A: **A Correct Malicious Diagnosis** (show raw evidence, PHY/MAC findings, Arbitrator reasoning, and final block action).
   - Case B: **A Correct Benign Case** (show how poor signal or queue drops prevented an unjust penalty on an honest vehicle).
   - Case C: **An Uncertain or Failure Case** (explain why evidence was insufficient or where the agents struggled, identifying real system limitations).
3. **Final Report & Demonstration Deck**:
   - Lead the paper writeup using standard IEEE/ACM research paper format.
   - Include the explicit section: **"Material Changes from Assignment 2"** (moving from raw log slicing to pre-windowed multi-modal JSONL benchmark with the 6-class schema).
   - Prepare the demo slide deck and contribution statement.

> **Prompt to feed your AI Agent**:
> *"You are working as Teammate 3 (Benchmarking & Report Lead) on the COSC 788 IoV project. Read TEAM_PROJECT_PLAN.md. Your task is to: (1) Run evaluation across easy_test_sft and hard_stress_test_sft; (2) Select 3 specific sample IDs from the generated traces for qualitative audit (1 correct malicious, 1 correct benign, 1 uncertain/failure); and (3) Structure the Final Project Report draft following the rubric in Section 8."*

---

## 4. Ground Truth Isolation & Metric Definitions

### Label Space
```
                +-------------------------------------------------------+
                |                    All Telemetry                      |
                +---------------------------+---------------------------+
                                            |
                    +-----------------------+-----------------------+
                    |                                               |
             [Benign Classes]                              [Malicious Classes]
      - honest_normal                                - malicious_blackhole
      - honest_link_degradation                      - malicious_selective_forwarding
      - honest_congestion_full_queue
                                            |
                                            v
                                   [Abstention Class]
                            - uncertain_needs_more_evidence
```

### Metrics Formula Cheat Sheet
1. **False Accusation Rate (FAR)**:
   $$\text{FAR} = \frac{\text{Benign Cases Predicted as Malicious}}{\text{Total Ground-Truth Benign Cases}}$$
   *(Report both numerator and denominator!)*
2. **Attack Recall**:
   $$\text{Attack Recall} = \frac{\text{Malicious Cases Predicted as Malicious}}{\text{Total Ground-Truth Malicious Cases}}$$
   *(Abstentions count as misses)*
3. **Coverage**:
   $$\text{Coverage} = \frac{\text{Cases with Substantive Decision (Non-Abstained)}}{\text{Total Cases}}$$

---

## 5. How to Share and Collaborate

### Option 1: Git Repository (Recommended)
1. Initialize git and commit the codebase:
   ```bash
   git init
   git add .
   git commit -m "feat: complete modular IoV diagnostic framework"
   ```
2. Create a private GitHub or GitLab repository and push:
   ```bash
   git remote add origin <your-repo-url>
   git push -u origin main
   ```
3. Each teammate clones the repository, checks out their branch (`feat-yaser`, `feat-saif`, `feat-yiwen`), and works with their AI agent.

### Option 2: Zip Archive
If sharing as a `.zip`:
- Include: `iov_llm/`, `iov_data/`, `tools/`, `baselines/`, `agents/`, `evaluation/`, `run_experiments.py`, `README.md`, `TEAM_PROJECT_PLAN.md`.
- Include the `Monitoring-Dataset/` folder (or have teammates unzip `Monitoring-Dataset 2.zip` locally).
- Exclude: `__pycache__`, `.venv`, and `experiment_results/` large JSON runs.

---

## 6. Execution Quickstart

### 1. Test offline with Mock backend (Instantaneous 0-GPU check):
```bash
python run_experiments.py --workflow all --split easy_test_sft --max_samples 20 --backend mock
```

### 2. Run with Local Ollama:
```bash
python run_experiments.py --workflow collaborative --split easy_test_sft --max_samples 50 --backend ollama --model_name llama3.1:8b
```

### 3. Run with Remote Work Machine via zrok:
```bash
# On your 16GB work machine:
ollama run llama3.1:8b
zrok share public http://localhost:11434

# On your local machine running experiments:
python run_experiments.py --workflow collaborative --split easy_test_sft --max_samples 50 --backend remote_http --endpoint_url "https://<token>.share.zrok.io"
```
