# Replay Bundle Format (`porygon-replay`)

A replay bundle is a self-contained static directory exported from a single
recorded trial written by `evaluation/runner.py`. It is designed to be served
directly from static hosting (such as Vercel) without a backend, emulator, ROM,
or save state.

```text
<bundle>/
  replay.json
  frames/
    000000.webp   # or .png without Pillow (the `replay` dependency group) or its WebP support
    000001.webp
    ...
```

Export a bundle from any run directory:

```sh
uv run --group replay python -m evaluation.replay_export runs/<run> --trial 0 --out replay/<name>/
```

## Top-level fields (`replay.json`)

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `format` | `string` | yes | Always `"porygon-replay"`. |
| `version` | `integer` | yes | Format version. Currently `1`. |
| `run` | `object` | yes | Run-level metadata and trial outcome (see below). |
| `steps` | `array<object>` | yes | Ordered list of decisions from the trial (`0` through `N - 1`). |

## `run` fields

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `game` | `string` | yes | Environment/game name from `config.json` (e.g. `"gridworld"`, `"firered"`). |
| `agent` | `string` | yes | Player architecture name (e.g. `"react"`, `"voyager"`, `"continual"`). |
| `model` | `string \| null` | yes | Model identifier from `config.json`, or `null` if none was recorded. |
| `config_hash` | `string` | yes | SHA-256 hex digest of the trial's `config.json`. |
| `trial` | `integer` | yes | Zero-based trial index exported from `trials/NNN/`. |
| `outcome` | `object` | yes | A fixed subset of `outcome.json`: `success`, `reason`, `steps`, `decisions`, `invalid_decisions`, `model_calls`, `prompt_tokens`, `completion_tokens`, `wall_seconds`, `frames`, `final_progress`, and for a chain `levels_reached` and `levels` (each level keeps `task_id`, `met`, `steps`, `decisions`, `model_calls`, `reason`). Other keys are dropped. |
| `task_id` | `string` | no | Task identifier from `config.json`, when present. |
| `goal` | `string` | no | Human-readable goal description from `config.json`, when present. |

## `steps[]` fields

One entry is emitted per `"decision"` record in `trials/NNN/steps.jsonl`.
Prompts, message histories, and raw `calls` arrays are omitted.

Frames are post-press: step `i` shows the screen after its action. The reset
frame (before the first press) is not a step, so the viewer opens on the screen
after step 0.

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `i` | `integer` | yes | Zero-based decision index (`0, 1, ..., N - 1`). |
| `frame` | `string \| null` | yes | Relative path to the post-step frame under the bundle directory (e.g. `"frames/000000.webp"`), or `null` when the trial recorded no visual frames. Consecutive identical frames point to the same file. |
| `action` | `string \| null` | yes | Action label chosen by the agent (e.g. `"RIGHT"`, `"A"`), or `null` for an invalid decision. |
| `reasoning` | `string` | yes | The reasoning the agent recorded: `decision.trace.thought`, else the text of `decision.trace.events`, else `""`. Never a prompt or the raw model reply. |
| `progress` | `object` | yes | Environment `get_progress()` snapshot immediately after the step (or the previous progress on an invalid decision). |

## Frames

- Stored under `frames/` with zero-padded 6-digit indices matching the first step `i` where that frame appeared (`frames/NNNNNN.webp`, or `frames/NNNNNN.png` when Pillow or WebP support is unavailable).
- Downscaled by an integer factor `--scale` (default `1`, full size; FireRed's 240x160 dialogue is unreadable at `2`) using nearest-neighbour resampling, so pixel art stays sharp when scaled up with CSS `image-rendering: pixelated`.
- Consecutive identical frames are deduplicated by SHA-256 content hash; subsequent steps with the same frame reference the earlier relative path.

## Versioning rule

`version` is an integer that starts at `1`.

- **Additive, backward-compatible changes** (adding optional fields that older viewers can safely ignore) keep the same `version`.
- **Breaking changes** (renaming or removing required fields, changing field types or semantics, or altering relative path conventions) **must bump `version`** (e.g. `1 -> 2`). Viewers should reject or warn on unknown `format` values or unsupported `version` numbers.
