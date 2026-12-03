#!/bin/sh
# Every policy from sweep_rl_gridworld.sh through evaluation/runner.py, on the baselines' budgets
# (80 steps, 160 decisions): the baselines' task (milestone, greedy, 3 trials), every milestone
# (greedy, 3 trials), and every milestone with sampled actions (10 trials, for reliability).
set -e
cd "$(dirname "$0")/.."
for dir in runs/rl/gridworld_*_all_*; do
  name=$(basename "$dir"); mode=$(echo "$name" | cut -d_ -f2)
  ckpt="$dir/policy_best.pt"; [ -f "$ckpt" ] || ckpt="$dir/policy_final.pt"
  tag=${name#gridworld_}
  for goal in milestone all; do
    out="runs/ladder1-gridworld_rl_${tag}_goal-${goal}"
    [ -d "$out" ] || .venv/bin/python -m experiments.benchmark_rl "$ckpt" --mode "$mode" --goal "$goal" --trials 3 --run-dir "$out"
  done
  out="runs/ladder1-gridworld_rl_${tag}_goal-all_sample"
  [ -d "$out" ] || .venv/bin/python -m experiments.benchmark_rl "$ckpt" --mode "$mode" --goal all --trials 10 --sample --seed 0 --run-dir "$out"
done
