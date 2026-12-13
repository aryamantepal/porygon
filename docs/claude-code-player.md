# Claude Code player

`claude -p` (Claude Code in headless mode) plays the game through five MCP tools. It is a player like any other:
the runner calls `decide`, steps the environment, and logs every press to `steps.jsonl`.

## Design

```
runner --decide()--> ClaudeCodePlayer --Unix socket--> agents/claude_code/mcp_bridge.py <--stdio MCP--> claude -p
runner <--Decision(press)--+   (the press call stays open)
runner --step(action)--> env
runner --decide()--> player answers the open press with the new screen, serves the next tool call
```

- **The player owns the loop, the MCP server is a bridge.** `mcp_bridge.py` is about 100 lines of standard-library
  JSON-RPC over stdio. It keeps no state and touches no emulator; each tool call becomes one JSON line on a local
  Unix socket owned by the player.
- **`press` goes through the runner.** The player returns the press as its `Decision` and leaves Claude Code's call
  open. The runner steps the environment, then calls `decide` again, and the player answers the pending call with the
  new screen and state. All serving happens inside `decide` on the runner's thread: no threads, no locks, and the
  emulator is touched only by the runner.
- **Tools** (exactly five, checked by a test): `observe` (frame image, state snapshot, goal, legal buttons), `press`
  (legal buttons only; an illegal one is refused and nothing is stepped), `get_progress` (read-only, the adapter's
  `get_progress`), `notes_read`, `notes_write` (replaces the file; capped at 20,000 characters).
- **No game knowledge in agent code.** The system prompt (`agents/claude_code/prompts.py`) is game-agnostic. The goal
  text comes from the config.
- **No hand-rolled `mcp` dependency.** The official `mcp` package is not a dependency of this repo, and the subset
  Claude Code needs (`initialize`, `tools/list`, `tools/call`, `ping`) is small enough to read in one sitting.

## Overnight mode

A session ends when Claude Code stops by itself, reaches `session_presses` (150 by default; a long session fills its
context with screens), exceeds `session_cost_usd`, or goes silent for `request_timeout` seconds (it is killed). The
next `decide` starts a **fresh session from the same emulator state** (the trial is never reset) with the notes file
as its only memory.

With more than one trial, each trial starts with no notes, so trials stay independent. When trial N+1 starts, trial
N's notes move to `notes.trial-NNN.md` beside `notes_path`; the last trial's notes stay at `notes_path`. The cost cap
covers the whole run, not each trial. If `notes_path` already exists when the run starts (an earlier run's notes),
the player refuses to start rather than hand that memory to a new run.

The run stops on the first of:

| Condition | Where it is checked | Reason in the logs |
| --- | --- | --- |
| Goal met | runner, from `get_progress()` (RAM) | `goal_met` |
| Step budget | runner, `budgets.max_steps` (and per-level `max_steps`) | `max_steps`, `level_max_steps` |
| Wall clock | runner, `budgets.max_wall_seconds` | `max_wall_seconds` |
| Cost cap | player's `stop_reason()`, asked by the runner before each decision | `cost_cap` |
| Sessions that never press | player's `stop_reason()` (`max_failed_sessions` in a row, default 3) | `sessions_failing` |

The runner checks between decisions, and a press is a decision, so a limit takes effect within one press.

**Cost cap.** `max_cost_usd` defaults to **5.0** (all sessions together), `session_cost_usd` to **1.0**. Cost comes from
`total_cost_usd` in each session's `claude --output-format json` result, and each session is started with
`--max-budget-usd` set to the smaller of `session_cost_usd` and what is left of the cap. A session that is killed
(hung) reports no cost, so it counts as 0 and its own `--max-budget-usd` is the bound. On a subscription plan the
figure is the API-equivalent price, not what you are billed. The overnight config raises the cap to 10.0; change
`max_cost_usd` in `agent` to set your own.

Each ended session is one model call in the log; the next press's trace lists `sessions_ended` with its cost and press
count, and `cost_usd_total`.

## Config

`experiments/opus/firered_opus_chain3_claude_code.json` has the same goals and per-level budgets as
`firered_opus_chain3_crystal_harness_mapped.json`, with `mode: "both"` (Claude Code needs the screen), no backbone, and
a wall clock of 8 hours. `budgets.max_model_calls` counts sessions (200). The `model` section gives the model id and
effort; `agent` gives `notes_path` and the limits above.

## Run it overnight (your Mac)

```bash
caffeinate -dimsu uv run python -m experiments.run experiments/opus/firered_opus_chain3_claude_code.json \
  --run-dir runs/claude-code-overnight 2>&1 | tee runs/claude-code-overnight.log
```

`caffeinate -dimsu` keeps the Mac and display awake until the command exits. Keep the lid open or the Mac on power.
The run directory must not exist yet; it holds `steps.jsonl`, frames, `summary.json`, and `notes.md`.

To watch: `tail -f runs/claude-code-overnight/trials/000/steps.jsonl`.

**To stop it,** press Ctrl-C in that terminal (the logged steps so far stay on disk; `summary.json` is not written).
From another terminal: `pkill -INT -f experiments.run`, then `pkill -f mcp_bridge.py` to clear any leftover bridge.
Or lower the cap and let it end by itself.

## Tests

`tests/test_claude_code_player.py` drives the player on GridWorld with `tests/fake_claude.py`, a stub `claude`
executable that acts as an MCP client against the real bridge. No test runs the real `claude` or uses the network.
