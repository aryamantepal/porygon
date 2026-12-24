#!/usr/bin/env bash
# Training-only VLM LoRA SFT job for Qualia GPU boxes (no emulator / mGBA / ROM required).
# Trains a language-model-only LoRA (r=16, alpha=32) on Qwen/Qwen3-VL-8B-Instruct with the
# vision encoder frozen, 4x nearest-neighbor frame scaling (240x160 -> 960x640), and finishes
# with the held-out greedy eval built into `training.vlm_sft`.
#
# TODO: Add your cluster/scheduler directives below as needed:
# TODO: #SBATCH --job-name=porygon-vlm-sft
# TODO: #SBATCH --gpus=1
# TODO: #SBATCH --cpus-per-task=8
# TODO: #SBATCH --mem=48G
# TODO: #SBATCH --time=06:00:00
# TODO: #SBATCH --output=runs/rl40/vlm_sft/slurm-%j.out
#
# Usage (from repo root on the GPU machine):
#   bash training/qualia/vlm_sft.sh
#   bash training/qualia/vlm_sft.sh --max-steps 10 --eval-limit 32   # pilot: measure sec/step & peak VRAM
set -euo pipefail
cd "$(dirname "$0")/../.."

DATA_DIR="${DATA_DIR:-runs/vlm/data}"
OUT_DIR="${OUT_DIR:-runs/rl40/vlm_sft}"
MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
RUN_NAME="${RUN_NAME:-vlm-sft-qwen3vl8b-r16}"
FRAME_SCALE="${FRAME_SCALE:-4}"
BATCH="${BATCH:-1}"
ACCUM="${ACCUM:-32}"
EVAL_BATCH="${EVAL_BATCH:-4}"
PYTHON="${PYTHON:-python3}"

for f in "$DATA_DIR/vlm_train.jsonl" "$DATA_DIR/vlm_heldout.jsonl"; do
  if [ ! -f "$f" ]; then
    echo "error: missing $f (copy runs/vlm/data/ and frames to this machine first)" >&2
    exit 1
  fi
done

# Ensure the training-only Python stack is available (no emulator packages needed).
if ! "$PYTHON" -c "import torch, transformers, peft, accelerate, PIL, tqdm" 2>/dev/null; then
  echo "Installing training-only Python dependencies (torch, transformers, peft, accelerate, pillow, tqdm)..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install torch transformers peft accelerate pillow tqdm
  else
    "$PYTHON" -m pip install --upgrade torch transformers peft accelerate pillow tqdm
  fi
fi

# Detect GPU VRAM (MiB).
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

echo "GPU VRAM: ${VRAM_MIB} MiB -> model=${MODEL}, run_name=${RUN_NAME}, frame_scale=${FRAME_SCALE}"
echo "Data: ${DATA_DIR} -> output: ${OUT_DIR}/${RUN_NAME}"

# Runs language-model-only LoRA SFT (r=16, alpha=32) and automatically runs held-out greedy eval
# at the end, writing config.json, metrics.jsonl (with sec/step & peak_vram_mib), adapter/, and
# eval.json under $OUT_DIR/$RUN_NAME. Forwarded flags (e.g. --max-steps, --eval-limit) override defaults.
"$PYTHON" -m training.vlm_sft \
  --data "$DATA_DIR" \
  --model "$MODEL" \
  --name "$RUN_NAME" \
  --frame-scale "$FRAME_SCALE" \
  --rank 16 \
  --alpha 32 \
  --epochs 2 \
  --lr 1e-4 \
  --batch "$BATCH" \
  --accum "$ACCUM" \
  --eval-batch "$EVAL_BATCH" \
  --out "$OUT_DIR" \
  "$@"

echo "Done. Artifacts:"
echo "  adapter: ${OUT_DIR}/${RUN_NAME}/adapter"
echo "  metrics: ${OUT_DIR}/${RUN_NAME}/metrics.jsonl"
echo "  eval:    ${OUT_DIR}/${RUN_NAME}/eval.json"
