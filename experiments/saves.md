# Milestone save states

Seven FireRed states, each saved at a milestone of Claude's play through the first badge.

- **Source.** They come from replaying `runs/claude-play/main/trajectory.jsonl` with `experiments/play.py` from `saves/start.state`.
- **Not in git.** Like every state, they stay out of git (`saves/` is ignored). Each `<name>.state` has the `<name>.state.json` sidecar that `FireRedEnv.load` checks against the running ROM.
- **Using one.** Point a config's `environment.state` at it, or call `env.load(path)`.

The replay reproduced the trajectory exactly: all 9,795 steps had the same action, the same snapshot before and after, and the same `get_progress()`.

## The states

**Step** is the trajectory step after which the state was saved.

| State | Step | Map | Position | Facing | Where |
|---|---|---|---|---|---|
| `saves/starter.state` | 410 | 4.3 | (8, 5) | UP | Lab, in front of the chosen ball. The first free step after the starter is handed over (`party_count` 0 → 1 at step 351, then the nickname prompt and the rival's pick). |
| `saves/rival_beaten.state` | 699 | 4.3 | (7, 8) | DOWN | Lab, the first free step after the rival battle (won at step 620) and the rival's parting words. |
| `saves/second_town.state` | 1074 | 3.1 | (24, 39) | UP | The first step in the second town, from Route 1. |
| `saves/parcel_delivered.state` | 2136 | 4.3 | (6, 4) | DOWN | Lab, in front of the professor. The first free step after he takes the parcel and hands over the Pokédex (step 2001) and five balls (step 2030). |
| `saves/forest.state` | 2847 | 1.0 | (29, 62) | UP | Forest entrance. The first free step after the warp in from the gate (entered at step 2839). |
| `saves/third_town.state` | 8334 | 3.2 | (23, 39) | UP | The first step in the third town, from the north road. |
| `saves/gym_leader.state` | 9078 | 6.2 | (6, 4) | DOWN | Gym, facing the leader (object_1 at (6, 5)), one `A` before the talk that starts the battle (step 9079). |

Every state is in `context: overworld`, so a player has control from the first step.

## `get_progress()`

`get_progress()` for each state, as returned after loading it. `badges` is all false in each of these states, and `badge_count` is 0. The first badge comes at step 9711, after the last of them ([below](#after-the-first-badge)).

| State | `map` | `x`, `y` | `party_count` |
|---|---|---|---|
| starter | [4, 3] | 8, 5 | 1 |
| rival_beaten | [4, 3] | 7, 8 | 1 |
| second_town | [3, 1] | 24, 39 | 1 |
| parcel_delivered | [4, 3] | 6, 4 | 1 |
| forest | [1, 0] | 29, 62 | 1 |
| third_town | [3, 2] | 23, 39 | 1 |
| gym_leader | [6, 2] | 6, 4 | 1 |

The ladder-relevant fields of `get_progress()` don't change when the parcel is delivered. `parcel_delivered` differs from `starter` and `rival_beaten` only in position. The game's own record of the errand is the snapshot's `events.parcel_delivered` since adapter 9 (flag `FLAG_SYS_POKEDEX_GET`): false through `second_town`, true from `parcel_delivered` on. Adapter 11 also returns `events` from `get_progress()`, so the ladder's `firered-deliver-parcel` reads it (`tests/test_firered_rom.py::test_the_parcel_milestone_holds_from_the_delivery_on`). `experiments/replay_check.py` compares only the keys a recorded trajectory has, so trajectories recorded before adapter 11 still replay: 232 steps of `a6-firered_7b_chain2_crystal_harness_doorkinds` trial 0 matched.

## After the first badge

`saves/brock.state` is the gym (map 6.2, (6, 4), facing DOWN, `context: overworld`) after step 9793, the first free step after the leader's battle (badge at step 9711) and his talk about the technique disk. It starts `experiments/opus/firered_opus_chain_badge2_crystal_harness.json`.

It comes from the same trajectory, replayed the same way (see [Making them again](#making-them-again)), on adapter 12:

```
python -m experiments.play experiments/firered_7b_chain2_crystal_harness_doorkinds_manual.json replay <actions of steps 0-9793>
```

All 9,794 steps had the trajectory's `get_progress()`. Loaded, the state's `get_progress()` has `badges` `[true, false, false, false, false, false, false, false]`, `badge_count` 1 and `party_count` 1. The party is the starter alone, at level 14 with 34 of 39 HP.

## After the second badge

`saves/misty.state` is the second gym (map 7.5, (8, 7), facing UP, `context: overworld`), the first free step after the leader's talk. It starts `experiments/opus/firered_opus_chain_badge3_crystal_harness.json`.

It comes from trial 0 of the second-badge rerun (`opus-chain-badge2-fixes-20261216`), which ended on the badge at step 6369 with the leader still talking. Replay that trial, then press `A` 42 times, through the talk and the TM she gives:

```
python -m experiments.replay_check runs/opus-chain-badge2-fixes-20261216/trials/000/steps.jsonl --save-at 6369=saves/misty.state
python -m experiments.play experiments/opus/firered_opus_chain_badge3_crystal_harness.json misty $(printf 'A %.0s' {1..42})
cp runs/claude-play/misty/state.state saves/misty.state
```

All 6,369 steps had the trial's `get_progress()`. Loaded, the state's `get_progress()` has `badges` `[true, true, false, false, false, false, false, false]`, `badge_count` 2, `party_count` 1, and false for both events adapter 17 adds. The party is one Ivysaur, level 22 with 49 of 63 HP, that knows Tackle, Sleep Powder, Leech Seed and Razor Leaf.

Adapter 17 adds `got_ss_ticket` and `got_hm_cut` to `events`, in the snapshot and in `get_progress()`. They are the game's flags 0x234 and 0x237, which the third-badge chain's first two levels read. What a press does is unchanged.

Adapter 21 adds `party_levels`, `pokedex_seen` and `pokedex_caught` to `get_progress()`, and `parcel_fetched`, `elite_four_beaten` and `champion` to its `events`. No snapshot shows those three. `"events": false` in a config's environment block leaves `events` out of the snapshot altogether, and `get_progress()` still reports them. What a press does is unchanged.

## The mart clerk

`saves/mart_clerk.state` is the second town's mart (map 5.3, (2, 5), facing UP), one `A` from the clerk's "May I help you?". It comes from step 2027 of trial 0 of the first-badge Opus run (`opus-chain3-crystal_harness`, the run with the shop loop), the step before that trial first talked to the clerk:

```
python -m experiments.replay_check runs/opus-chain3-crystal_harness/trials/000/steps.jsonl --limit 2028 --save-at 2027=saves/mart_clerk.state
```

The shop-menu tests in `tests/test_firered_rom.py` use it and skip without it.

## Two battle choices

Both come from trial 0 of the second-badge Opus run (`opus-chain-badge2-20261216`), which forgot its only plain attack and later got stuck in a fight it could not finish:

```
python -m experiments.replay_check runs/opus-chain-badge2-20261216/trials/000/steps.jsonl --limit 3024 --save-at 524=saves/learn_move.state --save-at 3023=saves/no_attack.state
```

- `saves/learn_move.state` is the first Route 3 trainer battle with the yes/no box of "Delete a move to make room for POISONPOWDER?" open, cursor on YES. The starter knows Tackle, Growl, Leech Seed and Vine Whip. Once it is answered, the game asks the same for Sleep Powder.
- `saves/no_attack.state` is the trainer battle at map 3.21, (36, 6), on the action menu against a Metapod with 32 HP. Sleep Powder has 15 uses left, Growl 40, and Leech Seed and Vine Whip none.

Adapter 13 adds `battle.learn_move`, the prompt with a `forget` option for each known move and `skip`, each with its keys, and a `struggle` option (kind `fallback`) on the action menu once no move has uses left. `get_progress()` and what a press does are unchanged: the 3,023 steps above matched. The tests at the end of `tests/test_firered_rom.py` use both states and skip without them.

Adapter 14 reports the same prompt when a TM or an evolution brings it up. After a battle it is `battle.learn_move` again; from the party menu it is `learn_move` at the top of the snapshot, with `context: menu`. No recorded run has met either, so there is no save of them: the tests start from `saves/brock.state` with the leader's TM changed in memory to one the starter can learn, and from `saves/learn_move.state` with the starter changed to a Metapod, which evolves when the battle ends.

## Oak's tutorial prompt

`saves/oak_tutorial.state` is the first rival battle with Oak's text "The TRAINER that makes the other TRAINER's POKéMON faint..." waiting for a press. Make it from step 300 of trial 0 of the `gemini4neon-full-game-react` run:

```
python -m experiments.replay_check runs/gemini4neon-full-game-react/trials/000/steps.jsonl --limit 301 --save-at 300=saves/oak_tutorial.state
```

Oak's text has its own printer, which `input_ready` follows since adapter 20. The test in `tests/test_firered_rom.py` uses the state and skips without it.

## The Easy Chat word editor

`saves/easy_chat.state` is map 6.5 (12, 2), in the dialogue "What's your profile?", one `A` from the profile word editor. It comes from step 2990 of trial 1 of `opus-chain3-viridian-fix`, the step before the `A` that opened the editor, where that trial stalled until step 4581:

```
python -m experiments.replay_check runs/opus-chain3-viridian-fix/trials/001/steps.jsonl --state saves/start.state --limit 3002 --save-at 2990=saves/easy_chat.state
```

The replay matched `get_progress()` at every step (adapter 9, 3,001 steps checked). `--state` is given because the run's own state path is relative.

Adapter 10 reads the editor from `gMain.callback2` (`CB2_EasyChatScreen`, 0x080FEC0D) with its run task (`Task_RunEasyChat`, 0x080FEC91) live. It reports `context: menu` with `menu.name` `easy_chat`, one option `QUIT`, `exit` 0 and `exit_keys` `["B", "UP", "A"]`: B opens "Quit editing?" with the cursor on NO, UP moves to YES, A confirms. With a prompt up the menu is `easy_chat_quit` ("Quit editing?", `YES` / `NO`, `exit` 0) or `easy_chat_confirm` ("Your profile is as shown. Okay?", opened by START). Which one comes from a byte in the editor's own screen struct (the `sEasyChatScreen` pointer at 0x02003204, offset 0x14: 0 editing, 4 quit, 6 confirm), not from the yes/no cursor bytes, which keep the last prompt's values after it closes. The word-editor tests in `tests/test_firered_rom.py` use the state and skip without it.

Adapter 11 adds `events` to `get_progress()` (see above) and changes nothing else: no state or replay differs.

## Checks

`tests/test_firered_rom.py::test_a_milestone_state_observes_the_same_on_every_load` loads each state twice into one environment, with a press between the two loads, and once into a fresh environment. All three loads must give an identical `observe()`: screen, frame count and snapshot. It skips a state that isn't there and runs with the other ROM tests:

```
PORYGON_ROM=roms/firered.gba PORYGON_STATE=saves/start.state uv run --group dev pytest tests/test_firered_rom.py
```

## Making them again

Replay the trajectory into a new session, a stretch of actions per `play.py` call. After the call that ends on a milestone's step, copy that session's `state.state` and `state.state.json` to `saves/<name>.state` and `saves/<name>.state.json`:

```
python -m experiments.play experiments/firered_7b_chain2_crystal_harness_doorkinds_manual.json replay <actions of steps 0-410>
```

The config is the one the trajectory records. `play.py` saves the state after every step, so the session's state after a call is the state after that call's last step.

## `saves/battle.state`

`tests/test_firered_rom.py::test_battle_block_describes_the_rival_fight` loads this file and reads the first `observe()`, with no presses in between. The adapter lists a `bag` option only while the action menu is taking input (`environments/pokemon_firered/adapter.py`, `_battle_options`). The state has to be that menu of the rival fight, and the block the test reads is:

- the player's Bulbasaur, level 5, 20/20 HP, Tackle (35 power, 35 uses) and Growl
- a level-5 trainer Pokémon at 18/18 HP
- an option with `id` `bag` and `kind` `item`

The file stays out of git, with its `.state.json` sidecar. The test skips unless `PORYGON_BATTLE_STATE` is set. [#82](https://github.com/aryamantepal/porygon/issues/82) reports a local copy whose options omit `bag`. Recapture that state on the action menu and leave the test as it is. The milestone states in the table above are overworld, so they are the wrong source. The fake memory image in `tests/test_battle.py` covers the bag option without a ROM (`test_trainer_battles_offer_no_run_and_no_catch`).
