#!/bin/zsh
# Pilot gate for the 500-batch MLX SFT adapter (experiments/rl40/mlx_sft_r16_pilot.yaml).
# Run from anywhere after training finishes:
#   MLX_PYTHON=<python with mlx-lm> PROJECT_PYTHON=<project python> training/mlx_pilot_gate.sh
# Gate, fixed before results: pass only if the pilot's reply-only NLL on runs/rl40/mlx_data/valid.jsonl
# is below the base model's 2.5625, AND its macro non-WAIT accuracy on all held-out records is at least
# the base model's + 0.10. Otherwise report and stop (no full-epoch run). Downstairs and leave-house x10,
# base vs pilot, are a pipeline check only: those states are in the training data.
# PILOT=unlocked runs the same gate for the pilot trained without input-locked records: its own data,
# adapter and output folder, the base NLL measured on its valid set, and both players served with
# runner.auto_wait (the *_base_autowait and *_sft_pilot_unlocked configs).
set -euo pipefail
cd "$(dirname "$0")/.."
MLX=${MLX_PYTHON:-runs/mlx-venv/bin/python}
PY=${PROJECT_PYTHON:-.venv/bin/python}
if [[ ${PILOT:-} == unlocked ]]; then
  ADAPTER=runs/rl40/mlx_sft/pilot-500-unlocked; OUT=runs/rl40/mlx_eval_unlocked
  DATA=runs/rl40/data_unlocked; MLX_DATA=runs/rl40/mlx_data_unlocked; TAGS=(base_autowait sft_pilot_unlocked)
else
  ADAPTER=runs/rl40/mlx_sft/pilot-500; OUT=runs/rl40/mlx_eval
  DATA=runs/rl40/data; MLX_DATA=runs/rl40/mlx_data; TAGS=(base sft_pilot)
fi
export OUT
mkdir -p $OUT
export PYTHONPATH=.

echo "=== reply NLL on valid (200), pilot $(date +%H:%M)"
$MLX -m training.mlx_eval logprobs $MLX_DATA/valid.jsonl --adapter $ADAPTER --out $OUT/pilot_valid_logprobs.json | tail -30
if [[ ! -f $OUT/base_valid_logprobs.json ]]; then
  echo "=== reply NLL on valid (200), base $(date +%H:%M)"
  $MLX -m training.mlx_eval logprobs $MLX_DATA/valid.jsonl --out $OUT/base_valid_logprobs.json | tail -30
fi
echo "=== held-out accuracy (all), pilot $(date +%H:%M)"
$MLX -m training.mlx_eval accuracy $DATA/sft_heldout.jsonl --adapter $ADAPTER --out $OUT/pilot_heldout_accuracy.json | tail -60
echo "=== held-out accuracy (all), base $(date +%H:%M)"
$MLX -m training.mlx_eval accuracy $DATA/sft_heldout.jsonl --out $OUT/base_heldout_accuracy.json | tail -60

$PY - <<'EOF'
import json, os
out = os.environ["OUT"]
nll = json.load(open(f"{out}/pilot_valid_logprobs.json"))["mean_token_nll"]
base_nll = json.load(open(f"{out}/base_valid_logprobs.json"))["mean_token_nll"]
p = json.load(open(f"{out}/pilot_heldout_accuracy.json"))["macro_accuracy_excluding_WAIT"]
b = json.load(open(f"{out}/base_heldout_accuracy.json"))["macro_accuracy_excluding_WAIT"]
gate = {"pilot_reply_nll": nll, "base_reply_nll": base_nll, "pilot_macro_nonwait": p, "base_macro_nonwait": b,
        "nll_ok": nll < base_nll, "macro_ok": p >= b + 0.10}
gate["passed"] = gate["nll_ok"] and gate["macro_ok"]
json.dump(gate, open(f"{out}/pilot_gate.json", "w"), indent=1)
print("GATE", json.dumps(gate))
EOF

serve() {  # $1: adapter path or empty
  if [[ -n "$1" ]]; then $MLX -m mlx_lm server --model mlx-community/Qwen2.5-7B-Instruct-4bit --adapter-path "$1" --port 8080 &
  else $MLX -m mlx_lm server --model mlx-community/Qwen2.5-7B-Instruct-4bit --port 8080 & fi
  SERVER=$!
  until curl -s localhost:8080/v1/models >/dev/null; do sleep 2; done
}
for tag in $TAGS; do
  if [[ $tag == base* ]]; then serve ""; else serve $ADAPTER; fi
  for task in downstairs leavehouse; do
    echo "=== $task $tag $(date +%H:%M)"
    $PY -m experiments.run experiments/rl40/firered_direct_${task}_mlx_${tag}.json --run-dir runs/rl40-mlx-${task}-${tag} | tail -12
  done
  kill $SERVER; wait $SERVER 2>/dev/null || true
done
echo "=== done $(date +%H:%M)"
