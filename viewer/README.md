# Porygon Replay Viewer

A plain static web app (Vite + TypeScript, no backend) for replaying exported
`porygon-replay` v1 bundles: game screen frames, verbatim agent reasoning,
button presses, and post-step progress.

## Routes

- `/` — Lists available replay bundles from `public/replays/index.json`.
- `/r/<name>` — Plays the bundle at `/replays/<name>/replay.json` and its frames.
- `/r/<name>?step=N` — Deep-links directly to step `N` (kept in sync while scrubbing or playing).

## Controls & Keyboard Shortcuts

- `Space` — Play / Pause (`1x`, `4x`, `16x` speeds)
- `←` / `→` — Step backward / forward
- `[` / `]` — Skip to previous / next step where `progress` changed
- `Shift+[` / `Shift+]` — Skip to previous / next reasoning `phase` change (when the bundle carries `phase` metadata)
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
npm run e2e
```

## Adding a Replay Bundle

Export a recorded trial from the repo root using `evaluation.replay_export`:

```sh
uv run python -m evaluation.replay_export runs/<run> --trial 0 --out viewer/public/replays/<name>/
```

Then add an entry for `<name>` in `viewer/public/replays/index.json`.

Do not commit ROMs or save states. Replay bundles contain only frames the agent
saw and post-step progress; confirm with the repository owner before publishing
a real FireRed run.

## Deploying to Vercel

Configure the Vercel project with:

- **Root Directory**: `viewer`
- **Build Command**: `npm run build`
- **Output Directory**: `dist`
- **Environment Variables**: none required

Or deploy from the CLI:

```sh
cd viewer
npx vercel deploy
```
