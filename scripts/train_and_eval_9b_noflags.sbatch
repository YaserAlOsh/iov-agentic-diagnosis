#!/bin/bash
#SBATCH -A kuex0079
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -J iov-9b-noflags
#SBATCH -o logs/train_eval_9b_noflags_%j.out

# Fine-tune Qwen3.5-9B WITHOUT hard-coded boolean tool flags (summary stats only),
# merge 16-bit weights, serve with vLLM, and evaluate single_agent + collaborative_rep
# across medium_test_sft, hard_stress_test_sft, and case_heldout_test_sft.
#
# Submit from iov-agentic-diagnosis/:
#   mkdir -p logs
#   sbatch scripts/train_and_eval_9b_noflags.sbatch

set -euo pipefail
IOV=/dpc/kuex0079/100067945_ku/iov
export HF_HOME=$IOV/hf_cache PIP_CACHE_DIR=$IOV/pip_cache
export TMPDIR=${SLURM_TMPDIR:-/tmp}
export IOV_NO_TOOL_FLAGS=1

cd $IOV/iov-agentic-diagnosis
source $IOV/envs/iov-train/bin/activate

MODEL=unsloth/Qwen3.5-9B
SFT_DIR=artifacts/sft_toolsummary_rep_noflags
OUT=$IOV/outputs/qwen35-9b-iov-lora-rep-noflags
MERGED=${OUT}-merged

echo "git: $(git rev-parse --short HEAD)  model: $MODEL  IOV_NO_TOOL_FLAGS=$IOV_NO_TOOL_FLAGS"
nvidia-smi --query-gpu=name,memory.total --format=csv

# 1. Build SFT data without boolean flags
python scripts/build_toolsummary_sft.py --variant rep --output-dir "$SFT_DIR"

# 2. Train 9B LoRA (same hyperparameters as 9B LoRA-rep)
python scripts/train_unsloth_lora.py \
  --model "$MODEL" \
  --train-file "$SFT_DIR/train.jsonl" \
  --validation-file "$SFT_DIR/validation.jsonl" \
  --output-dir "$OUT" \
  --max-seq-length 2048 --batch-size 8 --grad-accum 4 \
  --epochs 2 --learning-rate 2e-4 --lora-rank 16

# 3. Merge into 16-bit weights for vLLM
python scripts/merge_lora.py --adapter "$OUT" --out "$MERGED"
deactivate

# 4. Serve merged model via vLLM
PORT=$((8000 + SLURM_JOB_ID % 1000))
NAME=qwen-iov
source $IOV/envs/iov-serve/bin/activate
vllm serve "$MERGED" --served-model-name $NAME --port $PORT --dtype bfloat16 \
  --max-model-len 8192 --gpu-memory-utilization 0.90 > logs/vllm_${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM on port $PORT..."
for i in $(seq 1 240); do
  if curl -sf http://localhost:$PORT/v1/models > /dev/null; then
    echo "server up after $((i*5))s"
    break
  fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    echo "ERROR: vLLM exited early"
    tail -30 logs/vllm_${SLURM_JOB_ID}.log
    exit 1
  fi
  sleep 5
done
curl -sf http://localhost:$PORT/v1/models > /dev/null || { echo "ERROR: server timeout"; exit 1; }
deactivate

# 5. Evaluate single_agent + collaborative_rep across all 3 main splits
source $IOV/envs/iov-train/bin/activate
for SPLIT in medium_test_sft hard_stress_test_sft case_heldout_test_sft; do
  echo "=== Evaluating $SPLIT (IOV_NO_TOOL_FLAGS=$IOV_NO_TOOL_FLAGS) ==="
  pids=()
  for WF in single_agent collaborative_rep; do
    python run_experiments.py --workflow $WF --split $SPLIT --max_samples 0 \
      --backend openai --endpoint_url http://localhost:$PORT/v1 --model_name $NAME \
      --disable_thinking --max_tokens 1024 --timeout 300 --run_tag 9b_lora_rep_noflags \
      > logs/eval_${SLURM_JOB_ID}_${SPLIT}_${WF}.out 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  for WF in single_agent collaborative_rep; do
    echo "--- $SPLIT / $WF ---"
    grep -E "Macro|False Accus|Attack Recall|Coverage|Failed Exec|Completed" logs/eval_${SLURM_JOB_ID}_${SPLIT}_${WF}.out || true
  done
done

echo "Done! Results saved with tag 9b_lora_rep_noflags in experiment_results/"
