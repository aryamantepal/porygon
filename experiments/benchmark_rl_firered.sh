#!/bin/sh
# Every FireRed policy from sweep_rl_firered.sh through evaluation/runner.py on the a6-rerun10 baselines'
# config: firered-downstairs from saves/start.state, max_steps 60. Greedy (3 trials) and sampled (10 trials).
set -e
cd "$(dirname "$0")/.."
ENV="--env firered --rom roms/firered.gba --state saves/start.state --goal downstairs --max-steps 60 --max-decisions 120"
for dir in runs/rl/firered_*_downstairs_*; do
  name=$(basename "$dir"); mode=$(echo "$name" | cut -d_ -f2)
  ckpt="$dir/policy_best.pt"; [ -f "$ckpt" ] || ckpt="$dir/policy_final.pt"
  tag=${name#firered_}
  out="runs/rl-bench-firered_${tag}_greedy"
  [ -d "$out" ] || .venv/bin/python -m experiments.benchmark_rl "$ckpt" $ENV --mode "$mode" --trials 3 --run-dir "$out"
  out="runs/rl-bench-firered_${tag}_sample"
  [ -d "$out" ] || .venv/bin/python -m experiments.benchmark_rl "$ckpt" $ENV --mode "$mode" --trials 10 --sample --seed 0 --run-dir "$out"
done
