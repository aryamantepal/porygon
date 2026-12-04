# Training: SFT, then GRPO, for the direct policy

Code that trains an open model to be the direct player. The player in `agents/direct` is
unchanged; it is served the trained weights by model id like any model. Nothing here is
imported by `agents/` or `environments/`. Success is only ever `get_progress()`.

| Module | Does | Needs a GPU |
| --- | --- | --- |
| `experiments/determinism_check.py` | Same state + same presses → same RAM, I/O, CPU and screen, on reload and in a fresh core | no |
| `training/data.py` | Replays an expert trajectory through today's adapter; writes SFT chat records (train / held-out by step), the GRPO start states, and the majority-class baseline | no |
| `training/sft.py` | LoRA SFT on the reply only; held-out action accuracy by greedy generation, parsed as the player parses it | yes |
| `training/grpo.py` | GRPO from start states, groups from identical bytes, reward from `evaluation/reward.py`, greedy evals and an early stop | yes |
| `training/box_setup.sh` | mGBA + bindings, the project, the training stack, then both gates | no |

Training records are built with `agents.direct.player.build_prompt` and the same snapshot
rendering as `agents.common.render_observation`, so the model is trained on exactly the
request it is served (`tests/test_training_data.py` checks this).

## Order of work

Everything under `runs/` is gitignored: data, states, adapters, logs.

```bash
# CPU, on the machine with the ROM and the trajectory
python -m experiments.determinism_check
python -m training.data <claude-play>/runs/claude-play/main/trajectory.jsonl \
    --config experiments/rl40/firered_direct_chain2_base.json      # -> runs/rl40/data/

# GPU box
bash training/box_setup.sh                                          # gates; no GPU time

# Serving check (rerun ReAct+tools against vLLM; expect 10/10)
vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 16384 &
python -m experiments.run experiments/rl40/firered_react_tools_vllm.json
python -m experiments.run experiments/rl40/firered_direct_downstairs_base.json   # untrained direct, same server

# SFT, then the gate: held-out accuracy and the downstairs task, 10 trials
python -m training.sft --model Qwen/Qwen2.5-7B-Instruct --name sft-r16
vllm serve Qwen/Qwen2.5-7B-Instruct --enable-lora --max-lora-rank 16 \
    --lora-modules porygon-sft=runs/rl40/sft/sft-r16/adapter --max-model-len 16384 &
python -m experiments.run experiments/rl40/firered_direct_downstairs_sft.json

# GRPO (stop the server first: the trainer holds the model)
python -m training.grpo --config experiments/rl40/firered_direct_chain2_sft.json \
    --init-adapter runs/rl40/sft/sft-r16/adapter --name grpo --max-hours 20

# Eval: chain v2, 10 trials, served with the best GRPO adapter as porygon-grpo
vllm serve Qwen/Qwen2.5-7B-Instruct --enable-lora --max-lora-rank 16 \
    --lora-modules porygon-sft=runs/rl40/sft/sft-r16/adapter porygon-grpo=runs/rl40/grpo/grpo/best &
python -m experiments.run experiments/rl40/firered_direct_chain2_base.json
python -m experiments.run experiments/rl40/firered_direct_chain2_sft.json
python -m experiments.run experiments/rl40/firered_direct_chain2_grpo.json
```

## Choices worth knowing

- **Environment.** Every config here uses `door_kinds: true` and structured mode, like the
  chain v2 baselines, and the data is replayed under that environment.
- **Labels.** The goal shown with each training record is the level Claude was working on,
  from the chain v3 levels (to the first badge). The held-out split starts at step 8334, the
  first step in the third town.
- **Imbalance.** Claude's records are 71% battle `A` presses. `training.sft` keeps at most 1,500
  of them by default (`--cap battle:A=1500`), so overworld moves are not drowned out.
- **Held-out set.** The held-out records are mostly the gym: 69% are `WAIT` during battle
  animations. The majority action of the training set (`A`) scores 3.7% there, and the
  held-out majority (`WAIT`) scores 74%. Both are reported.
- **GRPO.** Start states come from `training.data`: the states 25, 50 and 100 steps before
  each chain v2 milestone, deduplicated, and the initial state where the cut would be before
  step 0. Each state carries the goal current there. An episode's horizon is twice the k it
  was cut at (at least 30), capped by the level's `max_steps`. The update is on-policy with
  one step per batch, so it needs no ratio, clipping or KL term. Groups where every return is
  equal are skipped.
- **Determinism.** Reloading a state into a core that has already run leaves mGBA's sound
  synthesiser bytes different from a fresh core's. The game state and screen are identical.
  `determinism_check` reports the audio bytes separately.
