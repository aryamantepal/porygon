# Porygon Replay Viewer

A plain static web app (Vite + TypeScript, no backend) for replaying exported
`porygon-replay` v1 bundles: game screen frames, verbatim agent reasoning,
button presses, and post-step progress.

## Routes

- `/` — Lists available replay bundles from `public/replays/index.json`.
- `/r/<name>` — Plays the bundle at `/replays/<name>/replay.json` and its frames.
- `/r/<name>?step=N` — Deep-links directly to step `N` (kept in sync while scrubbing or playing).

Once two or more bundles are listed, the player links to each of them, so a
visitor can switch architectures. A bundle's `replay.json` and frames load only when it is opened.

The index is a paper page: a serif headline, one dithered still, and the runs
in a table. A run page shows one dithered still per ladder level. The screen
you step through is the original frame, undithered, and its filename sits under
the picture. Badges and event flags are written out in words.

`src/architectures.ts` names each architecture and labels the parts of its trace
(a planner call, a Refiner pass, a skill program). The reasoning text itself is
shown verbatim. Under it the pane shows the source of the Voyager skill program that
is running and the Reflexion reflections in context, when the bundle carries them.

## Controls & Keyboard Shortcuts

- `Space` — Play / Pause (`1x`, `4x`, `16x` speeds)
- `←` / `→` — Step backward / forward
- `[` / `]` — Skip to previous / next step where `progress` changed
- `Home` / `End` — Jump to first / last step

## Local Development

```sh
cd viewer
npm ci
npm run dev
```

## Build

```sh
cd viewer
npm ci
npm run build
```

Static output is written to `viewer/dist/`.

## End-to-End Tests

```sh
cd viewer
npm run build
npm run e2e   # PLAYWRIGHT_CHROME_PATH=/path/to/chrome to use an installed Chrome
```

## Adding a Replay Bundle

Export a recorded trial from the repo root using `evaluation.replay_export`:

```sh
uv run --group replay python -m evaluation.replay_export runs/<run> --trial 0 --out viewer/public/replays/<name>/
```

Then add an entry with `name`, `title` and a one-line `summary` to
`viewer/public/replays/index.json`, and copy the run's metrics into it from
`replay.json`:

```sh
cd viewer
npm run replay-index
```

Commit `replay.json` and `index.json`. Frames are gitignored, so a bundle's frames
must be on disk when you deploy, and a fresh clone shows "Missing frame" until
you regenerate them.

Do not commit ROMs or save states. Replay bundles contain only frames the agent
saw and post-step progress; confirm with the repository owner before publishing
a real FireRed run.

### Regenerating the frames of the listed bundles

Every bundle except `opus-route-1-direct` comes from a structured-mode run, so its
frames come from replaying its presses. An adapter version other than the one a
run was recorded on can report different progress, so replay each run with the
`environments/` of the commit below.

| Bundle | Run | Trial | Adapter | Commit |
| --- | --- | --- | --- | --- |
| `opus-first-badge` | `opus-chain3-rerun-20261213` | 0 | 11 | `658c528` |
| `opus-first-badge-2` | `opus-chain3-rerun-20261213` | 1 | 11 | `658c528` |
| `opus-first-badge-3` | `opus-chain3-viridian-fix` | 0 | 9 | `dfec960` |
| `opus-route-1-direct` | `opus-chain2b-direct` | 0 | 6 | `a01c259` |
| `opus-route-1-reflexion` | `opus-chain2r120-reflexion_insights_tools` | 1 | 6 | `634c042` |
| `opus-route-1-voyager` | `opus-chain2-voyager_tools_params` | 0 | 6 | `634c042` |
| `opus-route-1-continual` | `opus-chain2-continual` | 0 | 6 | `634c042` |

The Voyager and Continual Harness runs were recorded from a checkout with
uncommitted changes. Their presses still replay to the recorded progress at every
step, but the commit may not hold the exact agent code that played.

From the repo root, for `opus-first-badge`:

```sh
mkdir -p /tmp/adapter/experiments
git archive 658c528 environments | tar -x -C /tmp/adapter
cp experiments/replay_check.py /tmp/adapter/experiments/
PYTHONPATH=/tmp/adapter uv run python /tmp/adapter/experiments/replay_check.py \
  runs/opus-chain3-rerun-20261213/trials/000/steps.jsonl --frames-dir /tmp/opus-frames
uv run --group replay python -m evaluation.replay_export runs/opus-chain3-rerun-20261213 --trial 0 \
  --out viewer/public/replays/opus-first-badge/ --replay-frames /tmp/opus-frames
```

`opus-route-1-direct` recorded its screens, so it needs only the last command,
without `--replay-frames`.

## Deploying to Vercel

Configure the Vercel project with:

- **Root Directory**: `viewer`
- **Build Command**: `npm run build`
- **Output Directory**: `dist`
- **Environment Variables**: none required

Or deploy from the CLI:

```sh
cd viewer
npx vercel deploy --archive=tgz   # one upload; thousands of separate frames can abort
```
