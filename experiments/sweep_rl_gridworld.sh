#!/bin/sh
# PPO vs PPO+RND on GridWorld (all milestones), BOTH and VISUAL observation modes, 3 seeds each.
# Runs 6 trainings at a time on CPU. Output: runs/rl/<name>/ (gitignored).
set -e
cd "$(dirname "$0")/.."
STEPS=${STEPS:-2000000}
jobs=""
for mode in both visual; do
  for algo in ppo rnd; do
    for seed in 0 1 2; do
      flag=""; [ "$algo" = rnd ] && flag="--rnd"
      jobs="$jobs $mode:$seed:$flag"
    done
  done
done
echo $jobs | tr ' ' '\n' | xargs -P 6 -I{} sh -c '
  spec={}; mode=${spec%%:*}; rest=${spec#*:}; seed=${rest%%:*}; flag=${rest#*:}
  .venv/bin/python -m experiments.train_rl --mode $mode --goal all --steps '"$STEPS"' --seed $seed $flag
'
