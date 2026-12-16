# An RL player for Porygon

This note is about the pure-RL path: a small network trained with PPO, played through the same runner as every other player. It reads three prior efforts and proposes one first experiment. Every number below is from the cited source unless it says otherwise. Porygon has no measured FireRed RL result yet.

Issue #40 is a different path: RL fine-tuning of an LLM. Its reward work (step 3) is shared with this note.

## What the sources did

### Pleines et al. 2025, *Pokémon Red via Reinforcement Learning* ([arXiv 2502.19920](https://arxiv.org/abs/2502.19920))

The paper reaches Cerulean City, about 20% of the game. All facts are from the [HTML v2](https://arxiv.org/html/2502.19920).

- **Observation (II-C).** Three stacked frames, grayscale and downsampled to 72×80. A 48×48 binary crop of visited coordinates, centred on the player. A small vector holds party HP and levels plus event flags. Species, stats and moves are left out on purpose.
- **Action (II-D).** Seven buttons, with Select dropped. Each press is held 8 frames and released for 16, so the agent decides once every 24 frames.
- **Reward (II-F).** +2 per completed event and +0.005 per new coordinate in the episode. A heal term pays 2.5 × HP fraction restored. A level term pays 0.5 × min(Σlvl, (Σlvl − 22)/4 + 22). There is no curiosity or count bonus.
- **Episodes (II-E).** Time is the only way an episode ends. It starts at 10,240 steps and gets 2,048 more per event.
- **Start state.** After Oak's parcel, with Squirtle. There is no curriculum.
- **Training (III, Table I).**
  - PPO with a Nature CNN and an MLP or GRU body: 2M parameters, or 4M with the GRU.
  - 32 workers × 2,048 steps per batch, γ 0.997.
  - One run takes about 36 hours. The GRU runs averaged 24 days on CPU (IV-B5).
  - Total steps and the GPU are not stated.
- **Results (Table II, best point over training).**
  - Success rates: Brock 0.99, Mt. Moon 0.97, Cerulean 0.85, Misty 0.27.
  - Steps to Cerulean: the agent took 25,299 steps against 11,188 for humans.
- **Failure modes (IV-B).**
  - Raising the navigation reward ×10 gives an agent that explores and rarely beats Brock.
  - The heal term gets farmed. Bulbasaur drained Zubats on Mt. Moon about 399 times per run (Table III).
  - Discounting biased the starter pick toward whichever starter is reached sooner.
  - No configuration got past the Cut tree in Vermilion.

### drubinstein/pokerl ([writeup site](https://drubinstein.github.io/pokerl), [code](https://github.com/drubinstein/pokemonred_puffer))

The [pokerl repo](https://github.com/drubinstein/pokerl) is only the writeup site. The training code is in `pokemonred_puffer`. The [home page](https://drubinstein.github.io/pokerl) claims they beat Pokémon Red with a policy of under 10M parameters, as of February 2025.

- **Observation** ([observations](https://github.com/drubinstein/pokerl/tree/main/content/docs/chapter-2/observations)).
  - The 72×80 screen, stacked with a 72×80 mask of tiles not yet visited in the current mini-episode.
  - RAM features: map id, bag, the party (6×11 fields), and all 2,560 event bits.
  - Their rule is that the agent sees nothing a human player couldn't see.
- **Action.** Seven buttons. Each step is 24 frames, with the button held for 8 ([`environment.py`](https://github.com/drubinstein/pokemonred_puffer/blob/main/pokemonred_puffer/environment.py), [`config.yaml`](https://github.com/drubinstein/pokemonred_puffer/blob/main/config.yaml)).
- **Reward** ([rewards](https://github.com/drubinstein/pokerl/tree/main/content/docs/chapter-2/rewards), [`config.yaml`](https://github.com/drubinstein/pokemonred_puffer/blob/main/config.yaml)).
  - Many weighted terms: required events 7.0, HMs 7.5, badges 3.0, events 0.75, level 1.05, and about 0.019 per new tile.
  - Tiles on maps that hold the current objective are boosted about 9.5×.
  - Rewards for A presses and menus "slowed down training tremendously".
- **Exploration** ([swarm](https://github.com/drubinstein/pokerl/tree/main/content/docs/chapter-3/swarm)).
  - The emulator is never reset. Exploration memory clears every 19,816 steps, and visited tiles decay.
  - *Swarming*, after Go-Explore: when one environment completes a required objective, every environment loads its save state. Without it the data was "too random", which "plagued us for months".
- **Scripts.** Several mechanics are still scripted: Strength puzzles, Surf, Flash, the Poké Flute, a full bag, and infinite money. A win with every script off has not been shown ([results](https://github.com/drubinstein/pokerl/blob/main/content/docs/chapter-4/results.md)).
- **Compute** ([running](https://github.com/drubinstein/pokerl/tree/main/content/docs/chapter-3/running), [env setup](https://github.com/drubinstein/pokerl/blob/main/content/docs/chapter-2/env-setup.md)).
  - PufferLib PPO with an LSTM and 288 environments, at a peak of about 10,000 steps/s.
  - Four machines, each with an RTX 4090.
  - Training takes "between 7 hours and 1 week". Brock falls in under 30 minutes.
- **Failure modes.**
  - With reward for coordinates only, the agent never fights Brock.
  - Without gating, agents farm levels in Lavender Tower and farm the slot machines.
  - Removing the level reward always failed.

### PokéAgent Challenge ([site](https://pokeagentchallenge.com/), [paper arXiv 2603.15563](https://arxiv.org/abs/2603.15563))

This was a NeurIPS 2025 competition. Its [speedrunning track](https://pokeagentchallenge.com/speedrunning.html) plays Emerald up to the first gym. It ranks agents by milestone completion and then by time and action count.

- **Winner.** Heatz finished in 40:13 with Scripted Policy Distillation. An LLM writes scripted policies, those are distilled into a network, and RL refines it ([paper, App. C](https://arxiv.org/html/2603.15563v2)).
- **Second place.** Hamburg PokéRunners finished the first badge in 1:14:43.
  - Recurrent PPO with a CNN on 128×128 grayscale frames, plus coordinates, location and a binary milestone vector.
  - "Only positive rewards": "All negative rewards they tried, such as step penalties, resulted in model degradation" (same source).
- **LLMs.** Raw frontier VLMs without a harness made "effectively 0%" progress. The organizers ran no RL baseline for speedrunning.
- **Not read.** The parts of the paper after Section 5 and the starter-kit repo.

## What transfers to Porygon

- **Timing.** Porygon's FireRed press is already 8 frames held and 16 released (`environments/pokemon_firered/adapter.py`). That is the same 24-frame step both Red projects use.
- **Coverage reward is necessary but dangerous.** All three projects reward visiting new places, and both Red projects found that coverage alone never beats a gym. Porygon can count distinct `(map, x, y)` from `get_progress()` without game knowledge, if the key names come from config, the way `Goal.success` does today.
- **Milestones are the event reward.** `experiments/ladders/firered.json` and `environments/pokemon_firered/milestones.py` already list the rungs. Pleines and pokerl pay a few points per rung, far more than per tile.
- **Reward only gains.** Hamburg found negative terms hurt. Porygon's `ProgressReward` charges a lost key and has a `step_cost`, so set `step_cost=0`.
- **Start states replace swarming at first.** `experiments/saves.md` has seven checkpoint states. Starting from them gives most of swarming's benefit with no change to the trainer.
- **Avoid terms progress can't judge.** The heal and level terms got farmed in both projects. They also need party HP and levels, which `get_progress()` does not report. Leave them out until a run shows they are needed.
- **Agents stay game-agnostic.** `agents/rl/encoding.py` hashes the snapshot without naming fields. Pokerl hand-picks RAM features, which would break this rule, so Porygon should not.

## Recommended first experiment

**PPO with a coverage term, from `saves/parcel_delivered.state` to the forest entrance (`map` [1, 0]).** This is the same start point Pleines and pokerl use. Claude's play covered this stretch in 711 presses: from step 2136 to step 2847 in `experiments/saves.md`. The stretch is navigation only, with no story event in the way. That tests whether PPO plus coverage reward moves through FireRed at all before battles enter.

What it needs:

1. **Reward.**
   - `ProgressReward` on the goal `{"map": [1, 0]}`, with `step_cost=0`.
   - New: a coverage bonus, for example +0.005 per new distinct `(map, x, y)` in an episode as in Pleines, with the key names set by config. It belongs in `evaluation/reward.py`, so it stays game-agnostic.
   - Check the reward on Claude's recorded trajectory before training, as #40 asks.
2. **Observation.**
   - `structured` mode, which `sweep_rl_firered.sh` already uses.
   - Optional: a visited-tile input. Both Red projects found it mattered, but it adds encoder work.
3. **Trainer changes.**
   - `--state` and a goal entry for this start in `experiments/train_rl.py`'s `GOALS`.
   - Episodes much longer than today's 128 steps. Pleines start at 10,240.
4. **Budget.**
   - Measure FireRed steps per second with the current 5-environment setup first. No FireRed throughput is recorded in the repo.
   - Then cap the run at a fixed number of environment steps, for example 10M, and run 2 seeds with and without the coverage term.
   - Score it with `experiments/benchmark_rl.py` and the ladder, like the LLM runs.
5. **Next rungs, if it works.** From `forest.state` to the third town (`map` [3, 2]), then from `gym_leader.state` to `badge_count` 1. Battles start on those rungs. At that point the missing progress fields (battle result, party level) and swarming come into play.

## In the repo vs missing

| Have | Missing |
| --- | --- |
| PPO and RND networks (`agents/rl/ppo.py`), with an MLP body | A CNN or recurrent body, which all three sources used |
| A Gym wrapper over any adapter (`evaluation/gym_env.py`) | Picking one of several start states at reset. `reset()` always restores one config state |
| Training and benchmark scripts. FireRed has only been trained on the `downstairs` goal (`experiments/sweep_rl_firered.sh`) | A coverage or novelty reward from progress, and a multi-milestone ladder reward |
| Seven milestone save states (`experiments/saves.md`) | Swarming, which loads the best environment's state into the others |
| 24-frame presses, and ladder scoring for any run (`docs/ladder.md`) | A FireRed throughput number, and more than 5 parallel emulators |
| `ram_state()` with event flags, used only by the milestone grader | Progress fields for battle result, party levels and the parcel. `get_progress()` has only map, x, y, badges and party count |
