#!/bin/zsh
# Pilot gate for the 500-batch MLX SFT adapter (experiments/rl40/mlx_sft_r16_pilot.yaml).
# Run from anywhere after training finishes:
#   MLX_PYTHON=<python with mlx-lm> PROJECT_PYTHON=<project python> training/mlx_pilot_gate.sh
# Gate, fixed before results: pass only if the pilot's reply-only NLL on runs/rl40/mlx_data/valid.jsonl
# is below the base model's 2.5625, AND its macro non-WAIT accuracy on all held-out records is at least
# the base model's + 0.10. Otherwise report and stop (no full-epoch run). Downstairs and leave-house x10,
# base vs pilot, are a pipeline check only: those states are in the training data.
set -euo pipefail
cd "$(dirname "$0")/.."
MLX=${MLX_PYTHON:-runs/mlx-venv/bin/python}
PY=${PROJECT_PYTHON:-.venv/bin/python}
ADAPTER=runs/rl40/mlx_sft/pilot-500
OUT=runs/rl40/mlx_eval
mkdir -p $OUT
export PYTHONPATH=.

echo "=== reply NLL on valid (200), pilot $(date +%H:%M)"
$MLX -m training.mlx_eval logprobs runs/rl40/mlx_data/valid.jsonl --adapter $ADAPTER --out $OUT/pilot_valid_logprobs.json | tail -30
echo "=== held-out accuracy (all 1214), pilot $(date +%H:%M)"
$MLX -m training.mlx_eval accuracy runs/rl40/data/sft_heldout.jsonl --adapter $ADAPTER --out $OUT/pilot_heldout_accuracy.json | tail -60
echo "=== held-out accuracy (all 1214), base $(date +%H:%M)"
$MLX -m training.mlx_eval accuracy runs/rl40/data/sft_heldout.jsonl --out $OUT/base_heldout_accuracy.json | tail -60

$PY - <<'EOF'
import json
nll = json.load(open("runs/rl40/mlx_eval/pilot_valid_logprobs.json"))["mean_token_nll"]
p = json.load(open("runs/rl40/mlx_eval/pilot_heldout_accuracy.json"))["macro_accuracy_excluding_WAIT"]
b = json.load(open("runs/rl40/mlx_eval/base_heldout_accuracy.json"))["macro_accuracy_excluding_WAIT"]
gate = {"pilot_reply_nll": nll, "base_reply_nll": 2.5625, "pilot_macro_nonwait": p, "base_macro_nonwait": b,
        "nll_ok": nll < 2.5625, "macro_ok": p >= b + 0.10}
gate["passed"] = gate["nll_ok"] and gate["macro_ok"]
json.dump(gate, open("runs/rl40/mlx_eval/pilot_gate.json", "w"), indent=1)
print("GATE", json.dumps(gate))
EOF

serve() {  # $1: adapter path or empty
  if [[ -n "$1" ]]; then $MLX -m mlx_lm server --model mlx-community/Qwen2.5-7B-Instruct-4bit --adapter-path "$1" --port 8080 &
  else $MLX -m mlx_lm server --model mlx-community/Qwen2.5-7B-Instruct-4bit --port 8080 & fi
  SERVER=$!
  until curl -s localhost:8080/v1/models >/dev/null; do sleep 2; done
}
for tag in base sft_pilot; do
  if [[ $tag == base ]]; then serve ""; else serve $ADAPTER; fi
  for task in downstairs leavehouse; do
    echo "=== $task $tag $(date +%H:%M)"
    $PY -m experiments.run experiments/rl40/firered_direct_${task}_mlx_${tag}.json --run-dir runs/rl40-mlx-${task}-${tag} | tail -12
  done
  kill $SERVER; wait $SERVER 2>/dev/null || true
done
echo "=== done $(date +%H:%M)"
