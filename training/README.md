# Training: SFT, then PPO, for the direct policy

Code that trains an open model to be the direct player. The player in `agents/direct` is
unchanged; it is served the trained weights by model id like any model. Nothing here is
imported by `agents/` or `environments/`. Success is only ever `get_progress()`.

| Module | Does | Needs a GPU |
| --- | --- | --- |
| `experiments/determinism_check.py` | Same state + same presses → same RAM, I/O, CPU and screen, on reload and in a fresh core | no |
| `training/data.py` | Replays an expert trajectory through today's adapter; writes SFT chat records (train / held-out by step), the RL start states, and the majority-class baseline | no |
| `training/sft.py` | LoRA SFT on the reply only; held-out action accuracy by greedy generation, parsed as the player parses it | yes |
| `training/mlx_data.py` + `experiments/rl40/mlx_sft_r16.yaml` | The same SFT on Apple Silicon with `mlx_lm.lora` (4-bit base) | no (Metal) |
| `training/ppo.py` | PPO with a turn-level critic from start states; progress + novelty reward from `evaluation/reward.py`; greedy evals and an early stop | yes |
| `training/vlm_data.py` + `experiments/rl40/vlm_data_qwen3vl8b.json` | Frame → action chat records for a vision-language model (#98), built from `experiments.replay_check --pairs` with the same filters and split as `training/data.py` | no |
| `training/vlm_sft.py` + `training/qualia/vlm_sft.sh` | Language-model-only LoRA SFT for `Qwen/Qwen3-VL-8B-Instruct` with frozen vision encoder, 4× frame scaling, reply-only loss, and held-out greedy eval (#97, #99) | yes |
| `training/box_setup.sh` | mGBA + bindings, the project, the training stack, then both gates | no |

The VLM trained by `training/vlm_sft.py` plays as the `direct_frame` agent (`agents/direct/frame.py`), in `visual`
mode with the same `frame_scale` it was trained with. `training/vlm_data.py` builds its records from that player's
prompt. Set `runner.auto_wait`: the records leave out steps with input locked, so the model was never asked there.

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

# Apple Silicon pilot (no GPU hours): SFT with MLX, served by mlx_lm.server (OpenAI-compatible)
python -m training.mlx_data                                         # -> runs/rl40/mlx_data/ (caps + upsampling)
python -m training.mlx_sft -c experiments/rl40/mlx_sft_r16_pilot.yaml   # mlx_lm.lora with its loss mask fixed (see the module)
MLX_PYTHON=<mlx venv python> PROJECT_PYTHON=<project python> training/mlx_pilot_gate.sh   # pre-registered pilot gate
python -m mlx_lm server --model mlx-community/Qwen2.5-7B-Instruct-4bit \
    --adapter-path runs/rl40/mlx_sft/sft-r16 --port 8000 &          # then run the *_sft configs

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

# PPO (stop the server first: the trainer holds the model)
python -m training.ppo --config experiments/rl40/firered_direct_chain2_sft.json \
    --init-adapter runs/rl40/sft/sft-r16/adapter --name ppo --max-hours 20

# Eval: chain v2, 10 trials, served with the best PPO adapter as porygon-rl
vllm serve Qwen/Qwen2.5-7B-Instruct --enable-lora --max-lora-rank 16 \
    --lora-modules porygon-sft=runs/rl40/sft/sft-r16/adapter porygon-rl=runs/rl40/ppo/ppo/best &
python -m experiments.run experiments/rl40/firered_direct_chain2_base.json
python -m experiments.run experiments/rl40/firered_direct_chain2_sft.json
python -m experiments.run experiments/rl40/firered_direct_chain2_rl.json
```

## Choices worth knowing

- **Environment.** Every config here uses `door_kinds: true` and structured mode, like the
  chain v2 baselines, and the data is replayed under that environment.
- **Labels.** The goal shown with each training record is the level Claude was working on,
  from the chain v3 levels (to the first badge). The held-out split starts at step 8334, the
  first step in the third town.
- **Imbalance.** Claude's records are 71% battle `A` presses. SFT keeps at most 1,500 of them
  by default (`--cap battle:A=1500`), so overworld moves are not drowned out.
- **Input-locked states.** `training.data` drops every record whose snapshot says a press
  would be lost (`environments.roles.input_locked`: context `busy`, or a battle with
  `input_ready` false), unless `--keep-locked`. On Claude's trajectory that is 3,001 records,
  1,126 of them `WAIT`. Players are then served with `"runner": {"auto_wait": 30}`: the runner
  presses the wait key itself in those states, as an `auto_wait` step that counts toward
  `max_steps` but is not a decision or a model call. `WAIT`s taken when the game would take a
  press stay in the data. `PILOT=unlocked training/mlx_pilot_gate.sh` gates this pilot.
- **Held-out set.** The held-out records are mostly the gym: 69% are `WAIT` during battle
  animations. The majority action of the training set (`A`) scores 3.7% there, and the
  held-out majority (`WAIT`) scores 74%. Both are reported. Held-out accuracy says little
  about navigation; the downstairs task is the gate.
- **Why PPO, not GRPO.** Odysseus (arXiv 2605.00347, Qwen3-VL-8B on Super Mario Land) found
  critic-free GRPO and Reinforce++ unstable past about 100 turns, and PPO with a lightweight
  turn-level critic, a dense reward and positive-advantage filtering stable. `training/ppo.py`
  follows that: the critic is a small MLP on the policy's detached hidden state at the end of
  each prompt, advantages are GAE over turns, and only positive-advantage turns enter the
  clipped policy loss.
- **Reward.** `ProgressReward` for the state's goal (sparse: +1 per goal key that comes to
  match, +1 on completion) plus `NoveltyReward` (dense: by default +0.02 for a `(map, x, y)`
  not seen in the episode and +0.2 for a new map; set with `--novelty`). Early stopping and
  evals use the sparse part only.
- **Start states.** From `training.data`: the states 25, 50 and 100 steps before each chain v2
  milestone, deduplicated, and the initial state where the cut would be before step 0. Each
  carries the goal current there. An episode's horizon is twice the k it was cut at (at least
  30), capped by the level's `max_steps`.
- **Determinism.** Reloading a state into a core that has already run leaves mGBA's sound
  synthesiser bytes different from a fresh core's. The game state and screen are identical.
  `determinism_check` reports the audio bytes separately.
