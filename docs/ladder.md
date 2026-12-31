# Milestone ladders

When every trial of every run fails its goal, success cannot tell the architectures apart. A milestone ladder scores how far each trial got instead. It is an ordered list of milestones read from `get_progress()`, scored after the run from the logs the runner already writes.

```sh
uv run python -m evaluation.ladder runs/a6-* --ladder experiments/ladders/firered.json
uv run python -m evaluation.ladder runs/a6-* --ladder experiments/ladders/firered.json --markdown --svg calls.svg --x calls
```

The table has one row per run: milestones reached in each trial, the median press of each milestone's first reach, the score, and `auc`. `--json` prints every trial's first reaches, in presses, model calls and tokens, and its score instead. `--svg` draws the curves, and `--x` sets their x axis: presses (the default), model calls, or tokens. The table, the score, and `auc` always use presses.

An open-ended run scores a ladder while it plays. Its config lists `milestones` beside the one goal the player is given, in the form a ladder file's list takes, and each trial's `outcome.json` gets the report: milestones reached, the highest, and the step, model calls and tokens at each first reach (`evaluation/scoreboard.py`). The rules are the ones below, and `tests/test_full_game.py` checks that the live report and this module agree on the same log. `evaluation.results` tabulates it.

## What is scored

A ladder file (`experiments/ladders/*.json`) is `{"ladder": name, "milestones": [{"id", "success", "text"?, "note"?}, ...]}`. Each milestone is a `Goal` (`evaluation/goals.py`), so it holds when every key in its `success` equals the same key in progress, exactly as `Goal.is_met` decides for a goal.

- **First reach.** A milestone is reached at the first logged progress that satisfies it. Its first reach is what the trial had spent by then: presses (environment steps), model calls, and tokens (prompt plus completion), counted through the decision whose press produced that progress. A milestone that already holds at reset is reached at 0 presses.
- **Any order, and it stays reached.** Each milestone is checked on its own, whatever the ladder's order. Losing the condition later, by walking back indoors for example, does not un-reach it, and reaching it again does not move its first reach.
- **Score.** Milestones reached divided by milestones in the ladder, for each trial. A run's score is the mean over its trials.
- **`auc`.** The area under the curve of the fraction reached against presses, from 0 to the trial's press budget `B` (`budgets.max_steps`), divided by `B`. A milestone first reached after `p` presses adds `(B - p) / (B * M)` for a ladder of `M` milestones. It is 0 when nothing is reached, never more than the score, and 1 only when every milestone holds at reset. It separates equal scores by how early the milestones came. A trial that stops before its budget (a chain level's budget ran out, say) holds its last value until `B`.
- **Curves** (`--svg`). For each run, the fraction of the ladder reached (0 to 1) against presses, calls, or tokens. The line is the mean over trials, and the band runs from the lowest trial to the highest. A run's line ends at a dot: its budget on that axis, or the most any of its trials spent when that is more or there is no budget. Calls and tokens usually have no budget, and a call or token budget can be overshot, because the runner checks it before each decision. A run that used none of the axis, such as a PPO policy against calls, is a single point at 0, and the chart says so. Past eight runs the chart splits into panels that share both axes, so no two lines in a panel share a color.

## Where it comes from

Only `config.json` and each trial's `steps.jsonl`, as `evaluation/runner.py` writes them:

- `progress` is in the `reset` record and in every `decision` record that pressed something. The runner reads it from `get_progress()` after each press, so the model's words never enter.
- `step` in a record is the number of presses made so far.
- Calls and tokens are summed from each decision's `calls`, failed calls included, as the runner counts them. A call that reported no token count adds a call and no tokens. The review calls in `trial_end` come after the last press, so they count toward a trial's calls and tokens but never toward a first reach.
- The press budget is `budgets.max_steps` in `config.json`.

So scoring needs no ROM and no model, and it reads any run the runner wrote, including PPO policies run through it (`experiments/benchmark_rl.py`). It also handles:

- **An invalid decision**, one with no action. Its record has no `progress`, so the last progress carries over. Its calls still count.
- **A trial with no `outcome.json`**, one that stopped partway. It is scored from `steps.jsonl` up to where it stopped and marked `*` in the table. A half-written last line is dropped; any other line that is not a JSON object is an error.
- **A trial whose model never answered.** If a trial made model calls and every one failed (the model server was down, say), its count is marked `!` in the table, and `failed_calls` in JSON counts them. It still counts in the score and `auc` like any trial, so a run with `!` trials measured the server more than the player.
- **A milestone whose keys a trial never logged.** It is `n/a` for that trial, which is different from failing it. FireRed runs from before the adapter reported `party_count` could not have registered the starter, and runs from before adapter 11 logged no `events`, so they could not have delivered the parcel. The table shows `n/a` in the milestone's column (`"observable": false` in JSON) when no trial of the run logged the key. An `n/a` milestone is left out of that trial's denominator as well as its numerator: a pre-11 run scores out of five, not six, so adding the parcel rung did not lower its score (two rungs reached is 0.40 before and after). `auc` divides by the same count. When any trial's denominator is below the ladder's, the table's score reads `0.40 (of 5)` (`(of 5-6)` if a run's trials differ), and `of` in JSON gives each trial's. A run whose adapter did log the key but never reached the milestone still counts it as failed. Scores over different denominators order runs by the rungs each could show, so compare them with the rung count in view.

`evaluation/ladder.py` knows nothing about any game. A ladder is data.

## The ladders

`experiments/ladders/firered.json` takes the chain v2 levels' conditions (`experiments/firered_7b_chain2_*.json`) in chain order, with the first badge as the ceiling:

| id | success |
|---|---|
| `firered-downstairs` | `map` [4, 0] |
| `firered-leave-house` | `map` [3, 0] (Pallet Town) |
| `firered-starter` | `party_count` 1 |
| `firered-reach-route-1` | `map` [3, 19] |
| `firered-deliver-parcel` | `events` `parcel_delivered` true (flag `FLAG_SYS_POKEDEX_GET`) |
| `firered-first-badge` | `badge_count` 1 |

`tests/test_ladder.py` checks that every milestone except the parcel and the ceiling is a chain v2 level, in chain order, and that every key is one the adapter's `get_progress()` returns. Chain v2 has no parcel level, so `firered-deliver-parcel` is the one rung that comes from an adapter event flag instead: since adapter 11 `get_progress()` carries `events` (the snapshot's `got_starter` and `parcel_delivered`), and a goal's `success` may name one key inside a mapping, as `{"events": {"parcel_delivered": true}}` does (`Goal.is_met` matches a mapping value key by key, so the ladder code still names no game). The rival battle still has no milestone, because progress has no battle result. The map ids for Route 2 and Pewter City appear only in chain v3, and this ladder takes only chain v2's.

`experiments/ladders/gridworld.json` has GridWorld's four milestones (talk, town, catch, the milestone tile), for tests and for checking a player before it touches the game.

## What it does not claim

- **It is not task success.** Success still comes from each trial's outcome (`evaluation.results`). A trial can score well on a ladder whose milestones were never its goal.
- **Every milestone weighs the same.** Getting the starter is much harder than going downstairs. The score orders runs by how far up the ladder they got, not by how hard each rung was.
- **Compare like with like.** Runs are comparable when they share the ladder, the goal, the initial state, and the press budget. A trial ends when its goal is met, so a run whose goal is one milestone stops climbing there. A bigger budget gives more chances to reach a milestone, and `auc` is normalized by each trial's own budget. `evaluation.compare` checks a named set of configs and runs before it prints their table (docs/comparison.md).
- **It sees what the log saw.** Progress is read once per press, after the press, so a condition that held only partway through a press's frames is never seen. A milestone reached by accident counts the same as one reached on purpose.
- **A median first reach is over the trials that reached the milestone,** so it says how fast, not how often. The `(reached/trials)` beside it says how often.
