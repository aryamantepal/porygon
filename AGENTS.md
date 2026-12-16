# AGENTS.md

Instructions for coding agents and human contributors. This file is public. It describes boundaries that stay true for the life of the project.

The working sequence is `LOCAL.md` at the repo root. That file is gitignored. When it is present, follow it. Do not copy its schedule, status, or "now / later" notes into `README.md`, this file, or commit messages.

## Boundaries

| Package | Owns | May depend on |
| --- | --- | --- |
| `environments` | The adapter: emulator, saves, observations, actions, progress | nothing in `agents` or `evaluation` |
| `agents` | Direct policy, ReAct, Reflexion, Voyager (curriculum, skill library, iterative prompting), and Continual Harness (a Refiner that edits the agent's own harness) | the environment interface only |
| `evaluation` | Goals, trials, budgets, logs, metrics, ablations | environment and agent interfaces |

The adapter is the only code that knows the game is Pokémon. Agents see a snapshot and a goal. Evaluation decides scores from adapter state, budgets, and logs.

An agent imports no emulator, reads no game memory, and parses no save. It does not branch on the title of the game. A button enum or memory address from FireRed stays inside the adapter.

The adapter calls no language model, stores no reflections, and does not keep the skill library.

## Environment

- `reset()` starts or restores a known state. Two trials with the same config start from the same world.
- `observe()` returns the current snapshot.
- `step(action)` applies one environment action and returns the next snapshot.
- `get_progress()` returns progression read from the game.

Observation mode is part of the run config:

- **visual** — the screen only
- **structured** — symbolic state from emulator memory
- **both** — visual and structured together, reported as its own condition

A field a model inferred from pixels belongs to the agent. It is not part of the adapter's structured snapshot.

The adapter defines the legal actions (buttons, menus, movement, NPC interaction, battle choices). A higher-level action is allowed only when its expansion into environment steps is explicit, counted, and logged. Save and restore are adapter operations. Saved states, trajectories, and raw logs stay out of git (`runs/`, `saves/`).

## Agents

The runner calls one interface: observe, decide, step, until the goal is met or a budget runs out. The model id is part of the run config. An open-weights model served locally is a valid model. The player never imports the server, the weights path, or the emulator.

- **Direct policy** — the current snapshot and the legal actions go in; one action comes out. The request includes no earlier turns, reflections, skills, or curriculum. Disable thinking and any other hidden trace so the output is the decision. A typed-decision model uses this same player: one pass, a choice among the actions. Ablation against ReAct is the comparison.
- **ReAct** — reason, act, observe, repeat.
- **Reflexion** — ReAct, plus verbal reflections on failures that later decisions can read. Ablation: reflections off. Optional cross-trial insights (ExpeL) and retrieval of earlier successful trials; each is a switch, off by default.
- **Voyager** — automatic curriculum, skill library, and iterative prompting. The curriculum proposes the next goal from progress and state. The library stores, retrieves, and composes skills. Iterative prompting revises a skill using environment feedback, execution errors, and self-verification. Each of those three can be turned off.
- **Continual Harness** — one model acting through a minimal interface, plus a Refiner that edits the agent's own harness (guidance, skills, memory) mid-trial on a code schedule. Each refinement pass can be turned off. A trial starts from an empty harness unless the config carries one over. Skills are programs the adapter can execute, as in Voyager, and a skill that does not parse against the legal actions is rejected.

Voyager's Minecraft skills are code. FireRed skills have to be something this adapter can execute. Do not invent a Minecraft action space inside the Pokémon adapter.

The goal is data. Completing it is `get_progress()` and related adapter state. A sentence from the model saying the goal is done does not end the trial.

## Evaluation

Every run config records:

- task id, goal, and initial saved state
- agent name and which mechanisms are enabled
- model id
- observation mode
- action space
- budgets: environment steps, model calls, tokens, wall clock as applicable

A goal may be a chain of levels, each judged from `get_progress()` in order within one trial, and a player's state carries from one level to the next.

An open-ended run gives the player one goal for the whole trial. Its milestones are scored from `get_progress()` on every step and written to the outcome. No milestone, and no status of one, enters a prompt, a snapshot, or a call to the player.

Record task success, game progression, environment steps, token usage and cost, recovery, skill reuse, and reliability across repeated trials. Persist prompts, model calls, trajectories, and checkpoints with the run. Ablations are configs for the same runner.

## Viewer

The project ships a public web viewer. A visitor picks an architecture, watches it play, and reads each decision: the snapshot the agent saw, its reasoning, the action, and the result.

- The viewer reads run logs through the published replay format (`docs/replay-format.md`). It imports nothing from `environments`, `agents`, or `evaluation`, and runs no emulator or model.
- A run log must be replayable on its own. Each step records the frame, the snapshot the agent received, the model output, the architecture's reasoning trace, the chosen action and its expansion, and progress. If the viewer needs a field, it goes into the replay format, not a side channel.
- The viewer shows the reasoning each architecture actually produced, not just the action:
  - **Direct policy** — no trace. Thinking is disabled, so the viewer shows the decision alone and says so.
  - **ReAct** — the thought before each action, and the observation it reasoned over next.
  - **Reflexion** — the ReAct thoughts, plus each reflection: when it was written, the failure it responds to, and which later decisions had it in context.
  - **Voyager** — the curriculum's proposed goal and its rationale, the skills retrieved or composed, each skill revision with the feedback that caused it, and the self-verification verdict.
  - **Crystal harness** — the tool calls and plan steps behind each press.
  - **Continual Harness** — the model's turns, plus each Refiner pass: when it ran and what it changed in the harness's guidance, skills, or memory.
  - **RL policies** — no trace. The viewer shows the action alone and says so.
- Reasoning is logged verbatim from the model output. It is not summarized or written after the fact. A mechanism that is ablated off shows as off, not as empty.
- Architectures are compared on the same task and starting state, so switching players in the viewer is a fair comparison.
- No ROM, BIOS, or save state is ever served by the viewer or committed with it. Published runs are curated exports, not raw `runs/`.

## Layout

```text
environments/          # protocol, plus one folder per game
agents/                # protocol, plus one folder per architecture
evaluation/            # goals, runner, metrics, log schema
experiments/           # configs
viewer/                # public viewer over exported run logs
```

Python. Contract tests for `reset` / `observe` / `step` / `get_progress` come before agent tests. Agent tests use a fake environment that implements the interface.

## What stays out of git

`LOCAL.md`, `.env`, `runs/`, `saves/`, emulator save states, API keys, and raw trajectories. Commit source, configs, and docs that still match the interfaces. Commit messages describe the change, not the private schedule.
