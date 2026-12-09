#!/bin/sh
# PPO vs PPO+RND on firered-downstairs from saves/start.state, STRUCTURED mode (the LLM baselines' mode).
# Two trainings at a time, 5 emulator processes each. Output: runs/rl/<name>/ (gitignored).
set -e
cd "$(dirname "$0")/.."
STEPS=${STEPS:-300000}
MODE=${MODE:-structured}
COMMON="--env firered --rom roms/firered.gba --state saves/start.state --mode $MODE --goal downstairs \
  --steps $STEPS --num-envs 5 --rollout 128 --episode-steps 128 --state-dim 1024 --frame-size 160 240 --async-envs --eval-every 4"
for seed in ${SEEDS:-0 1}; do
  .venv/bin/python -m experiments.train_rl $COMMON --seed $seed &
  .venv/bin/python -m experiments.train_rl $COMMON --seed $seed --rnd &
  wait
done
