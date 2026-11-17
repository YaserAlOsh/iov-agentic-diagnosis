#!/bin/bash
#SBATCH -A kuex0079
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -J iov-lora
#SBATCH -o logs/train_%j.out

# Fine-tune Qwen with ONE LoRA adapter on tool-summary data (single-agent + arbitrator prompts).
#
#   mkdir -p logs
#   sbatch --export=ALL,MODEL=unsloth/Qwen3.5-9B scripts/train.sbatch                  # full run
#   sbatch --export=ALL,MODEL=unsloth/Qwen3.5-9B,MAX_STEPS=20 scripts/train.sbatch     # smoke test
#
# Optional env vars: EPOCHS (default 2), OUT_NAME (default qwen35-9b-iov-lora), LR (default 2e-4),
#   VARIANT (base | rep; default base). rep = Arbitrator trained on 3-specialist prompts (v4-rep); use a different OUT_NAME, e.g.
#   sbatch --export=ALL,MODEL=unsloth/Qwen3.5-9B,VARIANT=rep,OUT_NAME=qwen35-9b-iov-lora-rep scripts/train.sbatch

set -euo pipefail
IOV=/dpc/kuex0079/100067945_ku/iov
export HF_HOME=$IOV/hf_cache PIP_CACHE_DIR=$IOV/pip_cache
export TMPDIR=${SLURM_TMPDIR:-/tmp}   # node-local: avoids "Device or resource busy" cleanup errors on /dpc
source $IOV/envs/iov-train/bin/activate
cd $IOV/iov-agentic-diagnosis

MODEL=${MODEL:?set MODEL, e.g. unsloth/Qwen3.5-9B}
MAX_STEPS=${MAX_STEPS:--1}
EPOCHS=${EPOCHS:-2}
LR=${LR:-2e-4}
VARIANT=${VARIANT:-base}
SFT_DIR=artifacts/sft_toolsummary; [ "$VARIANT" = "rep" ] && SFT_DIR=artifacts/sft_toolsummary_rep
OUT=$IOV/outputs/${OUT_NAME:-qwen35-9b-iov-lora}

echo "git commit: $(git rev-parse --short HEAD)  model: $MODEL  out: $OUT  variant: $VARIANT"
nvidia-smi --query-gpu=name,memory.total --format=csv

# 1. consistency checks (fail the job early if prompts drifted or failure handling broke)
python tests/test_prompt_builders.py
python tests/test_agent_failures.py
python tests/test_reputation_agent.py

# 2. build tool-summary SFT data (inputs identical to inference prompts)
python scripts/build_toolsummary_sft.py --variant "$VARIANT"

# 3. train. Examples are <= ~1.5k tokens, so 2048 is enough; bf16 LoRA (no 4-bit) on the H200.
python scripts/train_unsloth_lora.py \
  --model "$MODEL" \
  --train-file $SFT_DIR/train.jsonl \
  --validation-file $SFT_DIR/validation.jsonl \
  --output-dir "$OUT" \
  --max-seq-length 2048 --batch-size 8 --grad-accum 4 \
  --epochs "$EPOCHS" --learning-rate "$LR" --lora-rank 16 \
  --max-steps "$MAX_STEPS"

# 4. merge the adapter into a plain 16-bit model that vLLM can serve (skipped for smoke tests)
if [ "$MAX_STEPS" = "-1" ]; then
  python scripts/merge_lora.py --adapter "$OUT" --out "$OUT-merged" || echo "WARNING: merge failed; adapter is still saved in $OUT"
fi
