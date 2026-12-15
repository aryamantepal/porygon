// Rewrites public/replays/index.json from each listed bundle's replay.json, so the index page can
// show run metrics without loading the bundles.
//
//   npm run replay-index
//
// `name`, `title` and `summary` are written by hand and kept. Everything else comes from replay.json.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const replaysDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "public", "replays");
const indexPath = path.join(replaysDir, "index.json");

const { replays } = JSON.parse(fs.readFileSync(indexPath, "utf-8"));
const updated = replays.map(({ name, title, summary }) => {
  const { run } = JSON.parse(fs.readFileSync(path.join(replaysDir, name, "replay.json"), "utf-8"));
  const { outcome } = run;
  return {
    name,
    title,
    summary,
    game: run.game,
    agent: run.agent,
    model: run.model,
    success: outcome.success,
    steps: outcome.steps,
    model_calls: outcome.model_calls,
    prompt_tokens: outcome.prompt_tokens,
    completion_tokens: outcome.completion_tokens,
    levels_reached: outcome.levels_reached,
    levels_total: outcome.levels?.length,
    goal: run.goal,
  };
});

fs.writeFileSync(indexPath, `${JSON.stringify({ replays: updated }, null, 2)}\n`);
console.log(`wrote ${updated.length} replays to ${path.relative(process.cwd(), indexPath)}`);
