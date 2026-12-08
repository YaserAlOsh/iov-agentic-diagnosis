#!/usr/bin/env bash
# Back up everything not in git (adapters, results, logs, SFT data) into one tarball.
# Run on the HPC from the repo root:   bash scripts/backup.sh [label]
# Then on your laptop:
#   scp <user>@<hpc-host>:/dpc/kuex0079/100067945_ku/iov/backups/<name>.tar.gz <parent-of-project>/
# The merged models (~18 GB each) are skipped: rebuild with scripts/merge_lora.py.
set -euo pipefail

IOV=${IOV:-/dpc/kuex0079/100067945_ku/iov}
LABEL=${1:-$(date +%m%d_%H%M)}
NAME=backup_$LABEL
B=$IOV/backups/$NAME

[ -d experiment_results ] || { echo "Run from the repo root (experiment_results/ not found)"; exit 1; }
mkdir -p "$B/adapters"

# LoRA adapters (all variants), without training checkpoints or merged models
for d in "$IOV"/outputs/*/; do
  n=$(basename "$d")
  case "$n" in *-merged) continue;; esac
  rsync -a --exclude 'checkpoint-*' "$d" "$B/adapters/$n/"
done

cp -r experiment_results "$B/"
cp -r logs "$B/"
mkdir -p "$B/artifacts"
for d in artifacts/sft_toolsummary*; do
  [ -d "$d" ] && cp -r "$d" "$B/artifacts/"
done
[ -d baselines/models ] && cp -r baselines/models "$B/baseline_models"
git rev-parse HEAD > "$B/git_commit.txt"
[ -d notes ] && cp -r notes "$B/"

tar czf "$B.tar.gz" -C "$IOV/backups" "$NAME"
echo "Backup: $B.tar.gz ($(du -h "$B.tar.gz" | cut -f1))"
