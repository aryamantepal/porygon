# Comparing architectures

One comparison is a set of configs that share the trial and differ in the player, plus the runs of those configs on one commit. The ladder table is printed only when that holds.

```sh
uv run python -m evaluation.compare experiments/comparisons/firered_opus_chain2.json
uv run python -m evaluation.compare experiments/comparisons/firered_opus_chain2.json runs/chain2-* --markdown --svg chain2_presses.svg
```

The second command is the gate in front of `evaluation.ladder`. It scores the same logs, so a milestone still comes from `get_progress()`.

## What has to match

- The environment, including observation mode, the ROM path, and the start state.
- The model.
- The goal, including each chain level's text, success condition, and step cap. A milestone list, when a config has one, matches too.
- The budgets and the trial count.
- One run of each config, and no extra run.
- The same git commit, with `code.dirty` false. A run from a dirty tree can contain agent code the commit does not.
- The same adapter version.
- The same SHA-256 for the ROM and the start state. The runner records both in `config.json`.

The `agent` block is the difference. Tools, reflections, a skill library, and the other mechanisms that live there are what the comparison is about. `uv run python -m evaluation.results runs/* --scaffolding` belongs beside the ladder, because those mechanisms are different support. Two configs that name the same agent are rejected.

A chain trial stops when a level's own step cap runs out (`evaluation/runner.py` counts presses since the level started). The trial cap has to be at least the sum of the level caps, or a later level's cap cannot be spent.

## The chain2 set

`experiments/comparisons/firered_opus_chain2.json` names the six Opus chain2 configs from issue #81: direct, ReAct, Reflexion, Voyager, the Crystal harness, and Continual Harness.

These fields were aligned so the six can be run as one comparison:

- Direct's observation mode was `both`. The other five were `structured`. Direct is `structured` as well, so one player does not also see the screen.
- ReAct had `goal_status: true`, which puts the environment's "not met yet" into the prompt. The other five do not, and the player defaults to off, so the key is removed. ReAct still uses the tool interface and specialists, as Reflexion and Voyager do in this set. The Crystal harness has its own tools. Direct emits every press.
- The Route 1 level cap was 600 on all six. It is 1200, the cap already used by the 7B chain2 configs and by `experiments/opus/firered_opus_chain3_crystal_harness_mapped.json`. The first three levels cap at 60, 60, and 400 presses. Under a trial cap of 1200 at least 680 presses remained on Route 1, so the level cap of 600 bound first. The trial cap is 1720, the sum of the four level caps, so the Route 1 cap can be spent. `max_decisions` stays twice `max_steps` (3440). `max_model_calls` is 1720, equal to `max_steps`, so a player that spends one call per press can use the step budget. The previous 1500 would have stopped that player while a tool-using player could still spend presses.
- The 7B chain2 note records a separate, earlier measurement: a 120-step Route 1 cap ran out 59 steps into the rival battle on both Opus trials of 2026-12-09. Aligning these configs does not remeasure that.

The agent blocks, which are allowed to differ:

| config | player | what the block turns on |
| --- | --- | --- |
| `firered_opus_chain2_direct.json` | direct | the snapshot and the legal actions |
| `firered_opus_chain2_react_tools.json` | react | tools, specialists, 10 turns of history |
| `firered_opus_chain2_reflexion_insights_tools.json` | reflexion | reflections, insights, tools, specialists |
| `firered_opus_chain2_voyager_tools_params.json` | voyager | curriculum, skill library, iterative prompting, skill parameters, test skills, tools, specialists |
| `firered_opus_chain2_crystal_harness.json` | crystal_harness | dialogue summaries and the stuck ladder; no backbone |
| `firered_opus_chain2_continual.json` | continual | guidance, skills, and memory refinement; no carry across trials |

Shared trial: Opus through `claude_code`, `door_kinds: true`, structured observations, start state `saves/start.state`, 2 trials. Ladder: `experiments/ladders/firered.json` (the four chain levels, then the first badge). A chain2 goal ends at Route 1, so the badge rung is the ceiling from `docs/ladder.md`, and a trial can fail its goal while still scoring on the earlier rungs.

No score is written here. The command prints the table from run directories. Issue #81 runs this set after the word-editor fix (#77, PR #91) is merged, so the six share that adapter. Main's adapter is 9 until that lands. The runs use the Claude Code plan, sequentially, and they need the ROM and `saves/start.state` on the machine that plays.

## Published replays and the full-game configs

PR #108 adds Opus replay bundles to the viewer and says in the pull request that they are not a controlled comparison. The bundles are single trials. Reflexion's last level was given 120 steps. The Crystal runs start with a mapped knowledge graph and play to the first badge, on adapter 11 (`658c528`) and adapter 9 (`dfec960`). The direct run sees the screen and was recorded on adapter 6. Voyager and Continual Harness were recorded from a dirty tree. The viewer has no ReAct bundle. `evaluation.compare` would reject that set. Those bundles are a viewer change; they are not the chain2 table.

PR #109 adds `experiments/firered_full_game_{direct,react,reflexion,voyager,crystal_harness,continual}.json` on branch `feat/107-full-game`. Diffing those six files, they share the environment (structured, `events: false`, `saves/start.state`), the Opus model, one goal string, 16 milestones from downstairs through the Hall of Fame, the budgets (100,000 steps, 20,000 model calls, 40,000,000 tokens), and 2 trials, and they differ in the `agent` block. No backbone is set. The pull request says no model has played them. It also overlaps PR #92: both change `get_progress()` events and the adapter version (main is 9, #92 claims 11, #109 claims 13). After one of those adapter versions is on main, the same checker can name that set. Until runs exist, it has no scores.

## Reading a table this command prints

The score is the mean fraction of the ladder reached. `auc` is how early the milestones came, over the press budget. A median in a milestone column is over the trials that reached it, and the count beside it is how many did. `*` is a trial with no `outcome.json`. `!` is a trial whose model calls all failed. Ladder score is not task success (`docs/ladder.md`).
