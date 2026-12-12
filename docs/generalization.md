# When the game changes

The README asks which mechanisms still help when the game changes. This page fixes what a changed game is, how to rebuild it, and how to compare players on it. Nothing here has been run yet.

## The definition

**A changed game is the FireRed ROM run through a randomizer at a fixed version, settings file and seed, with map warps left alone.** Starters, wild encounters, trainer parties and field items change. Maps, story and the events that gate progress stay where they are.

The reason is that this is the largest change the current ladder can still score. `experiments/ladders/firered.json` and the chain configs judge levels by `map`, `party_count` and `badge_count` from `get_progress()`. A randomizer that keeps warps keeps every map id, so every level and milestone means the same thing on the changed game, and no agent or evaluation code changes. What the player can't rely on any more is content it may have learned or been told: which ball holds which creature, what the rival sends out, what lives in the grass, what types the gym leader uses. `experiments/knowledge/firered_claude_mapped.json` says "the left one holds a grass creature" and "uses two rock creatures". On a randomized ROM both can be false, which is the point.

Warp randomization is out. It moves map ids, so a level like "reach Route 1, `map` [3, 19]" stops meaning anything, and the ladder would have to be rebuilt per seed.

## The four options

| Option | What changes | Ladder | Adapter work | Verdict |
|---|---|---|---|---|
| 1. Randomizer seed (no warps) | Creatures, trainers, items | Unchanged | Small: state sidecar, start state per seed | **Recommended** |
| 2. FireRed ROM hack | Maps, story, sometimes engine | Rebuilt by hand | New symbol table unless the hack ships pret-style symbols, new saves, new goals | Later. Too many moving parts to tell an agent failure from an adapter bug |
| 3. Same engine, other game | LeafGreen: almost nothing. Emerald or Crystal: everything | LeafGreen: unchanged. Others: new | LeafGreen: a `BPGE` symbol table. Emerald or Crystal: a new folder under `environments/` | LeafGreen differs from FireRed in version exclusives, so it barely tests anything. Emerald (#38) is the real cross-title test, after option 1 |
| 4. In-game perturbation | Start state only | Unchanged | None | Already possible with `experiments/saves.md` states. It measures recovery, not generalization |

## Inputs someone else can rebuild

Nothing below goes in git except the settings file, the hashes and the configs. ROMs, randomizer output and states stay in the gitignored `roms/` and `saves/`.

**Base ROM.** Pokémon FireRed (USA), header game code `BPRE`, revision 0, 16,777,216 bytes. The local `roms/firered.gba` hashes to:

```
sha1    41cb23d8dccc8ebd7c649cd8fbb58eeace6e2fdc
sha256  3d0c79f1627022e18765766f6cb5ea067f6b5bf7dca115552189ad65a5c3a8ac
```

Check yours with `shasum -a 1 roms/firered.gba` before patching. A different hash is a different base and every downstream hash changes.

**Randomizer.** Universal Pokemon Randomizer ZX. Pin the release at setup time and write its version and the sha256 of the jar here. No version is recorded yet because none has been installed and checked.

**Settings.** Export the randomizer's settings file and commit it as `experiments/generalization/upr-firered.rnqs`. It is our configuration, not game data. Turn on:

- starters (random, any type)
- wild encounters (random)
- trainer parties (random)
- field items (random)

Leave off: warps, move data, types, evolutions, abilities, text, and every option that edits code or the intro. The first group changes what the player meets. The second would change what the adapter's ROM reads (`battle_moves`, `move_names`) or the events the milestones read, and that confounds an agent result with an adapter result.

**Seeds.** Fixed integers, three to start, listed in the table below once chosen. For each seed, record the output ROM's sha1 and sha256 in a table here. The output hash is the real pin. If someone rebuilds with the same base, version, settings and seed and gets another hash, they have a different game and should not compare.

| Seed | Output file | sha1 | sha256 |
|---|---|---|---|
| (pick at setup) | `roms/firered-rand-<seed>.gba` | | |

**Start state.** One per seed, `saves/rand-<seed>/start.state`, in the bedroom like `saves/start.state`. First try loading `saves/start.state` on the randomized ROM and saving it with `FireRedEnv.save`. The player's RAM is then identical across seeds and only ROM data differs. This is untested. If mGBA refuses the load, or `tests/test_firered_rom.py` fails against the result, boot the randomized ROM through the intro with the same name and options instead, and write down the presses. The milestone states in `experiments/saves.md` (`starter`, `forest`, `gym_leader` and the rest) don't carry over, because they hold a vanilla party in RAM.

## A fair comparison

A vanilla run and a randomized run are comparable when they share everything except `environment.rom` and `environment.state`:

- the same ladder, `experiments/ladders/firered.json`, scored with `evaluation.ladder`
- the same chain, budgets (`max_steps`, `max_decisions`, per-level `max_steps`) and trial count
- the same model id, temperature and `max_tokens`
- the same observation mode and agent switches
- the same `adapter.version` in `config.json`. Rerun the vanilla side if the adapter changed since the old runs.
- the same `scaffolding` block, which `evaluation.results --scaffolding` shows

`experiments/run.py` already writes the sha256 of the ROM, state and backbone into each run, so a reader can confirm two rows used the inputs this page names.

## What carries over

**Agent code.** All of it, unchanged. No agent learns it is on a randomized ROM. A diff that adds `if seed` or a game check to `agents/` is wrong by `AGENTS.md`.

**Backbones.** Reuse `experiments/knowledge/firered_manual.json`. It is manual-level, written from `experiments/briefs/firered.txt`, and names no species, so it is as true on a randomized ROM as on vanilla. Don't regenerate it with `evaluation.brief`, because the brief hasn't changed. `firered_walkthrough.json` and `firered_claude_mapped.json` describe vanilla content. Using them on a randomized ROM is a separate condition, stale knowledge, and has to be labeled that way, not as the default.

**Learned state.** Voyager's `library_path`, Continual Harness's `harness_path` with `carry_across_trials`, and the Crystal harness's `knowledge_path` notes all start empty in the first experiment, on both sides. That asks whether a mechanism helps on a game it has never seen. Loading a library learned on vanilla into the randomized game asks whether learned content transfers. That is a second experiment with its own row label, and it should come after the first, so a transfer effect isn't mistaken for a mechanism effect.

## Adapter changes and the tests that prove them

**`environments/pokemon_firered/adapter.py`.** `FireRedEnv.save` writes only the game code and revision to the `.state.json` sidecar, and `load` checks only those. A randomizer that keeps the `BPRE` header (check this on the first output) would let a vanilla state load silently on a randomized ROM. Add the ROM's sha256 to the sidecar and refuse a mismatch. Bump `ADAPTER_VERSION`.

**`environments/pokemon_firered/symbols.py`.** RAM addresses (save blocks, party, `object_events`, `tasks`) shouldn't move, because the randomizer mostly edits ROM data tables, not the engine's RAM layout. The ROM-side entries (`battle_moves`, `move_names`, `map_groups`) and the code pointers (`CHOOSE_ACTION`, `CB1_OVERWORLD`, `TASK_*`, `CB2_SCREENS`) hold only if the randomizer doesn't repoint those tables or patch that code. The settings above are chosen to avoid both, and the ROM tests below confirm it per seed. If a seed's ROM still fails, the table is keyed by `(game_code, revision)` and can't tell the two ROMs apart, so the fix is a key that includes the ROM hash, not a second copy of `BPRE`.

**`environments/pokemon_firered/milestones.py`.** No change. Its checks read flags, badges and the Mt. Moon map ids, and warps stay fixed.

**`experiments/saves.md`.** Add a section for the randomized start states: seed, how each was made, and its sha256.

**`tests/test_firered_contract.py`.** Add a test beside `test_rejects_state_from_another_revision`: a state saved under one ROM hash is refused on a ROM with the same game code and revision but a different hash. It runs on `FakeGBA`, so it needs no ROM.

**`tests/test_firered_rom.py`.** Run it per seed:

```
PORYGON_ROM=roms/firered-rand-<seed>.gba PORYGON_STATE=saves/rand-<seed>/start.state \
  uv run --group dev pytest tests/test_firered_rom.py
```

The tests that start from `PORYGON_STATE` (reset, symbols, the bedroom role snapshot, the stairs, dialogue context, warps, the lab-table ball) are the proof that the adapter meets the contract on that ROM. The tests that load `saves/<milestone>.state` read vanilla states. With the sidecar hash check they should skip on another ROM rather than fail, which means `_milestone_path` checks the sidecar too. Tests that replay vanilla presses past the starter may diverge, because the rival's party differs. Mark those vanilla-only. Don't loosen them.

## First experiment

One seed, the chain v2 goal (`downstairs`, `leave-house`, `starter`, `reach-route-1`, 1,720 presses), 3 trials, `qwen2.5:7b-instruct`, structured mode with `door_kinds`, backbone `firered_manual.json`, and no carried state. One config per player family, each copied from that family's vanilla config with only `environment.rom` and `environment.state` changed. ReAct, Reflexion and the Crystal harness have chain v2 configs (`experiments/firered_7b_chain2_*_manual.json`). Direct, Voyager and Continual Harness need one written from the same goal and budgets. Vanilla and randomized run in the same batch.

The table it produces, one row per family, from `evaluation.ladder --markdown` on each side:

| Player | Vanilla score | Randomized score | Vanilla `auc` | Randomized `auc` | Starter (V / R) | Route 1 (V / R) |
|---|---|---|---|---|---|---|
| Direct | | | | | /3 | /3 |
| ReAct | | | | | /3 | /3 |
| Reflexion | | | | | /3 | /3 |
| Voyager | | | | | /3 | /3 |
| Crystal harness | | | | | /3 | /3 |
| Continual Harness | | | | | /3 | /3 |

What this can show is narrow, and the results write-up should say so next to the numbers. The first two levels are the same house and town on both ROMs. The starter level differs only in which creature is in the ball. The real change inside chain v2 is the rival battle and the Route 1 grass, so a gap in the Route 1 column is where randomization shows up, and no gap there says little about later content. The next run after this one is chain v3 (`experiments/firered_7b_chain3_crystal_harness_doorkinds_mapped.json` is the only one so far) on the same seed, where the gym leader's party changes too.

## Still to decide

- The randomizer release, and the exact options in the settings file.
- The seeds.
- Whether the loaded-state start works, or each seed needs its own boot through the intro.
- Whether the first table also gets a stale-knowledge row (`firered_claude_mapped.json` on the randomized ROM) for the Crystal harness.
