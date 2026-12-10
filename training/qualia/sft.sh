#!/usr/bin/env bash
# Training-only SFT job for Qualia GPU boxes (no emulator / mGBA / ROM required).
# Runs LoRA (r=16) SFT on the regenerated adapter-v7 data and finishes with the
# held-out greedy action-accuracy eval built into `training.sft`.
#
# TODO: Add your cluster/scheduler directives below as needed:
# TODO: #SBATCH --job-name=porygon-sft
# TODO: #SBATCH --gpus=1
# TODO: #SBATCH --cpus-per-task=8
# TODO: #SBATCH --mem=48G
# TODO: #SBATCH --time=04:00:00
# TODO: #SBATCH --output=runs/rl40/sft/slurm-%j.out
#
# Usage (from repo root on the GPU machine):
#   bash training/qualia/sft.sh
#   bash training/qualia/sft.sh --max-steps 5 --eval-limit 16   # optional GPU smoke check
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA_DIR="${DATA_DIR:-runs/rl40/data}"
OUT_DIR="${OUT_DIR:-runs/rl40/sft}"
PYTHON="${PYTHON:-python3}"

for f in "$DATA_DIR/sft_train.jsonl" "$DATA_DIR/sft_heldout.jsonl"; do
  if [ ! -f "$f" ]; then
    echo "error: missing $f (copy runs/rl40/data/ to this machine first)" >&2
    exit 1
  fi
done

# Ensure the training-only Python stack is available (no emulator packages needed).
if ! "$PYTHON" -c "import torch, transformers, peft, accelerate, tqdm" 2>/dev/null; then
  echo "Installing training-only Python dependencies (torch, transformers, peft, accelerate, tqdm)..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install torch transformers peft accelerate tqdm
  else
    "$PYTHON" -m pip install --upgrade torch transformers peft accelerate tqdm
  fi
fi

# Detect GPU VRAM (MiB) and select 7B (>= 40 GB) or 3B (< 40 GB).
VRAM_MIB=0
if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
else
  VRAM_MIB="$("$PYTHON" -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory // (1024**2)) if torch.cuda.is_available() else 0)')"
fi

if [ "${VRAM_MIB:-0}" -lt 1 ]; then
  echo "error: no CUDA GPU detected (VRAM_MIB=${VRAM_MIB:-0}); aborting training job" >&2
  exit 1
fi

if [ -z "${MODEL:-}" ]; then
  if [ "$VRAM_MIB" -ge 40960 ]; then
    MODEL="Qwen/Qwen2.5-7B-Instruct"
    DEFAULT_NAME="sft-7b-r16"
  else
    MODEL="Qwen/Qwen2.5-3B-Instruct"
    DEFAULT_NAME="sft-3b-r16"
  fi
else
  DEFAULT_NAME="sft-r16"
fi
RUN_NAME="${RUN_NAME:-$DEFAULT_NAME}"

echo "GPU VRAM: ${VRAM_MIB} MiB -> model=${MODEL}, run_name=${RUN_NAME}"
echo "Data: ${DATA_DIR} -> output: ${OUT_DIR}/${RUN_NAME}"

# Runs LoRA SFT (r=16) and automatically runs held-out greedy eval at the end,
# writing config.json, metrics.jsonl, adapter/, and eval.json under $OUT_DIR/$RUN_NAME.
"$PYTHON" -m training.sft \
  --data "$DATA_DIR" \
  --model "$MODEL" \
  --name "$RUN_NAME" \
  --rank 16 \
  --alpha 32 \
  --epochs 2 \
  --lr 1e-4 \
  --batch 4 \
  --accum 8 \
  --out "$OUT_DIR" \
  "$@"

echo "Done. Artifacts:"
echo "  adapter: ${OUT_DIR}/${RUN_NAME}/adapter"
echo "  metrics: ${OUT_DIR}/${RUN_NAME}/metrics.jsonl"
echo "  eval:    ${OUT_DIR}/${RUN_NAME}/eval.json"
