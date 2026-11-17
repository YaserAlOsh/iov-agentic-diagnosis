#!/bin/bash
#SBATCH -A kuex0079
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH -J iov-eval
#SBATCH -o logs/eval_%j.out

# Serve a model with vLLM on this job's GPU, run the three LLM workflows against it
# IN PARALLEL (vLLM batches their requests), then stop the server.
#
#   Base model, quick check (50 cases):
#     sbatch --export=ALL,MODEL=unsloth/Qwen3.5-9B,TAG=base_check,MAX_SAMPLES=50 scripts/eval_llm.sbatch
#   Base model, full validation split:
#     sbatch --export=ALL,MODEL=unsloth/Qwen3.5-9B,TAG=base scripts/eval_llm.sbatch
#   Fine-tuned (merged) model:
#     sbatch --export=ALL,MODEL=$IOV/outputs/qwen35-9b-iov-lora-merged,TAG=lora scripts/eval_llm.sbatch
#
# Optional: SPLIT (default medium_validation_sft), MAX_SAMPLES (default 0 = all),
#           WORKFLOWS (default "single_agent collaborative ablation_no_followup")
# LOCKED SETTINGS (do not change between base and fine-tuned runs):
#   prompts v3, temperature 0 (client default), thinking disabled, max_tokens 1024, bf16.

set -uo pipefail
IOV=/dpc/kuex0079/100067945_ku/iov
export HF_HOME=$IOV/hf_cache
export TMPDIR=${SLURM_TMPDIR:-/tmp}
MODEL=${MODEL:?set MODEL (HF id or merged-model directory)}
TAG=${TAG:?set TAG (e.g. base, lora)}
SPLIT=${SPLIT:-medium_validation_sft}
MAX_SAMPLES=${MAX_SAMPLES:-0}
WORKFLOWS=${WORKFLOWS:-"single_agent collaborative ablation_no_followup"}
PORT=$((8000 + SLURM_JOB_ID % 1000))
NAME=qwen-iov
cd $IOV/iov-agentic-diagnosis
echo "git: $(git rev-parse --short HEAD)  model: $MODEL  tag: $TAG  split: $SPLIT  max_samples: $MAX_SAMPLES  port: $PORT"

# ---- 1. start vLLM (serving env)
source $IOV/envs/iov-serve/bin/activate
vllm serve "$MODEL" --served-model-name $NAME --port $PORT --dtype bfloat16 \
  --max-model-len 8192 --gpu-memory-utilization 0.90 > logs/vllm_$SLURM_JOB_ID.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

echo "waiting for server (up to 20 min)..."
for i in $(seq 1 240); do
  if curl -sf http://localhost:$PORT/v1/models > /dev/null; then echo "server up after $((i*5))s"; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then echo "ERROR: vLLM exited early; see logs/vllm_$SLURM_JOB_ID.log"; tail -30 logs/vllm_$SLURM_JOB_ID.log; exit 1; fi
  sleep 5
done
curl -sf http://localhost:$PORT/v1/models > /dev/null || { echo "ERROR: server never came up"; tail -30 logs/vllm_$SLURM_JOB_ID.log; exit 1; }
deactivate

# ---- 2. run workflows in parallel (evaluation env needs only numpy/scikit-learn)
source $IOV/envs/iov-train/bin/activate
pids=()
for WF in $WORKFLOWS; do
  python run_experiments.py --workflow $WF --split $SPLIT --max_samples $MAX_SAMPLES \
    --backend openai --endpoint_url http://localhost:$PORT/v1 --model_name $NAME \
    --disable_thinking --max_tokens 1024 --timeout 300 --run_tag $TAG \
    > logs/eval_${SLURM_JOB_ID}_$WF.out 2>&1 &
  pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done

echo "=== summaries ==="
for WF in $WORKFLOWS; do echo "--- $WF"; grep -E "Macro|False Accus|Attack Recall|Coverage|Failed Exec|Completed" logs/eval_${SLURM_JOB_ID}_$WF.out; done
echo "results in experiment_results/ (files tagged $TAG)"
exit $rc
