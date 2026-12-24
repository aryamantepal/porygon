import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const VIEWER_ROOT = path.resolve(__dirname, "..");
const DIST_REPLAYS = path.join(VIEWER_ROOT, "dist", "replays");
// A small bundle for these tests only; the site does not serve it.
const GRIDWORLD_DIR = path.resolve(VIEWER_ROOT, "..", "viewer-fixtures", "gridworld");
const GRIDWORLD_REPLAY = JSON.parse(fs.readFileSync(path.join(GRIDWORLD_DIR, "replay.json"), "utf-8"));

const INDEX = JSON.parse(fs.readFileSync(path.join(VIEWER_ROOT, "public", "replays", "index.json"), "utf-8")).replays;

/** Serve a copy of the GridWorld bundle under another name, with its replay.json changed by `edit`. */
async function withBundle(name: string, edit: (replay: any) => void, body: () => Promise<void>): Promise<void> {
  const dir = path.join(DIST_REPLAYS, name);
  fs.rmSync(dir, { recursive: true, force: true });
  fs.cpSync(GRIDWORLD_DIR, dir, { recursive: true });
  const replay = structuredClone(GRIDWORLD_REPLAY);
  edit(replay);
  fs.writeFileSync(path.join(dir, "replay.json"), JSON.stringify(replay));
  try {
    await body();
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

function stableEqual(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

test.beforeEach(async ({ page }) => {
  const gridworld = { name: "gridworld", game: "gridworld", agent: "react", model: GRIDWORLD_REPLAY.run.model };
  await page.route("**/replays/index.json", (route) => route.fulfill({ json: { replays: [gridworld, ...INDEX] } }));
  await page.route("**/replays/gridworld/**", (route) =>
    route.fulfill({ path: path.join(GRIDWORLD_DIR, new URL(route.request().url()).pathname.replace("/replays/gridworld/", "")) }),
  );
});

test("the site lists only its own bundles, and the switcher tells runs of one architecture apart", async ({ page }) => {
  await page.unrouteAll();
  await page.goto("/");
  await expect(page.locator("[data-testid^='replay-card-']")).toHaveCount(INDEX.length);
  await page.goto(`/r/${INDEX[0].name}`);
  await expect(page.getByTestId("run-metrics")).toBeVisible();
  const links = page.getByTestId("architecture-switcher").getByRole("link");
  await expect(links).toHaveCount(INDEX.length > 1 ? INDEX.length : 0);
  if (INDEX.length > 1) {
    for (const entry of INDEX) await expect(page.getByTestId(`switch-${entry.name}`)).toContainText(entry.title);
    const labels = await links.allTextContents();
    expect(new Set(labels).size).toBe(labels.length);
  }
});

test("index lists replays and navigates to /r/gridworld", async ({ page }) => {
  await page.goto("/");
  const card = page.getByTestId("replay-card-gridworld");
  await expect(card).toBeVisible();
  await card.click();
  await expect(page).toHaveURL(/\/r\/gridworld(\?step=0)?$/);
  await expect(page.getByTestId("step-readout")).toHaveText(`Step 0 / ${GRIDWORLD_REPLAY.steps.length - 1}`);
});

test("step, skip, scrub, and deep-link controls on /r/gridworld", async ({ page }) => {
  const lastIndex = GRIDWORLD_REPLAY.steps.length - 1;

  await page.goto("/r/gridworld");
  const readout = page.getByTestId("step-readout");
  const frame = page.getByTestId("replay-frame");

  await expect(readout).toHaveText(`Step 0 / ${lastIndex}`);
  await expect(frame).toBeVisible();
  await expect(frame).toHaveCSS("image-rendering", "pixelated");
  const naturalWidth = await frame.evaluate((img: HTMLImageElement) => img.naturalWidth);
  expect(naturalWidth).toBeGreaterThan(0);

  // ArrowRight moves step 0 -> 1
  await page.keyboard.press("ArrowRight");
  await expect(readout).toHaveText(`Step 1 / ${lastIndex}`);
  await expect(page).toHaveURL(/\?step=1$/);

  // ']' skips to a step whose progress differs from the previous step
  await page.keyboard.press("]");
  const landedText = await readout.textContent();
  const match = /^Step (\d+) \/ /.exec(landedText || "");
  expect(match).not.toBeNull();
  const landedIndex = Number.parseInt(match![1], 10);
  expect(landedIndex).toBeGreaterThan(1);
  expect(
    stableEqual(
      GRIDWORLD_REPLAY.steps[landedIndex].progress,
      GRIDWORLD_REPLAY.steps[landedIndex - 1].progress,
    ),
  ).toBe(false);

  // Jumping from step 9 skips over unchanged battle steps (10..13) straight to step 14 (caught: true)
  await page.goto("/r/gridworld?step=9");
  await expect(readout).toHaveText(`Step 9 / ${lastIndex}`);
  await page.keyboard.press("]");
  await expect(readout).toHaveText(`Step 14 / ${lastIndex}`);
  await expect(page.locator('[data-progress-key="caught"] td')).toContainText("true");

  // '[' skips back to previous progress change (step 9)
  await page.keyboard.press("[");
  await expect(readout).toHaveText(`Step 9 / ${lastIndex}`);

  // Drag scrubber to the far right end -> lands on last step
  const scrubber = page.getByTestId("scrubber");
  await scrubber.scrollIntoViewIfNeeded();
  const box = await scrubber.boundingBox();
  expect(box).not.toBeNull();
  await page.mouse.move(box!.x + box!.width * 0.1, box!.y + box!.height / 2);
  await page.mouse.down();
  await page.mouse.move(box!.x + box!.width - 2, box!.y + box!.height / 2, { steps: 10 });
  await page.mouse.up();
  await expect(readout).toHaveText(`Step ${lastIndex} / ${lastIndex}`);
  await expect(page.locator('[data-progress-key="milestone"] td')).toContainText("true");

  // Home / End shortcuts
  await page.keyboard.press("Home");
  await expect(readout).toHaveText(`Step 0 / ${lastIndex}`);
  await page.keyboard.press("End");
  await expect(readout).toHaveText(`Step ${lastIndex} / ${lastIndex}`);

  // Deep-link ?step=3 opens directly at step 3
  await page.goto("/r/gridworld?step=3");
  await expect(readout).toHaveText(`Step 3 / ${lastIndex}`);
  await expect(page.getByTestId("step-reasoning")).toContainText("person stands directly to my right");
});

test("bundle with one deleted frame still renders previous frame and shows marker", async ({ page }) => {
  const tempName = "_e2e-missing-frame";
  const tempDir = path.join(DIST_REPLAYS, tempName);
  fs.rmSync(tempDir, { recursive: true, force: true });
  fs.cpSync(GRIDWORLD_DIR, tempDir, { recursive: true });
  // Delete the frame referenced by steps 2..5
  fs.unlinkSync(path.join(tempDir, "frames", "000002.webp"));

  try {
    await page.goto(`/r/${tempName}`);
    const frame = page.getByTestId("replay-frame");
    const marker = page.getByTestId("missing-frame-marker");

    await expect(frame).toBeVisible();
    await expect(marker).toBeHidden();
    const step0Src = await frame.getAttribute("src");
    expect(step0Src).toContain("frames/000000.webp");

    // Step to index 2 whose frame file was deleted
    await page.keyboard.press("ArrowRight");
    await page.keyboard.press("ArrowRight");
    await expect(page.getByTestId("step-readout")).toHaveText(`Step 2 / ${GRIDWORLD_REPLAY.steps.length - 1}`);

    // Marker appears and previous good frame remains visible without blocking
    await expect(marker).toBeVisible();
    await expect(marker).toContainText("Missing frame");
    await expect(frame).toBeVisible();
    expect(await frame.getAttribute("src")).toContain("frames/000000.webp");
    expect(await frame.evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0);

    // Stepping forward to step 6 (valid frame) clears the marker cleanly
    await page.goto(`/r/${tempName}?step=6`);
    await expect(marker).toBeHidden();
    await expect(frame).toBeVisible();
    expect(await frame.getAttribute("src")).toContain("frames/000006.webp");
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true });
  }
});

test("index cards and player headers show the metrics recorded in each replay.json", async ({ page }) => {
  for (const entry of INDEX) {
    const { run } = JSON.parse(
      fs.readFileSync(path.join(VIEWER_ROOT, "public", "replays", entry.name, "replay.json"), "utf-8"),
    );
    const { outcome } = run;
    const expected: Record<string, string> = {
      steps: outcome.steps.toLocaleString("en-US"),
      model_calls: outcome.model_calls.toLocaleString("en-US"),
      tokens: (outcome.prompt_tokens + outcome.completion_tokens).toLocaleString("en-US"),
    };
    if (outcome.levels) expected.levels_reached = `${outcome.levels_reached} / ${outcome.levels.length}`;

    await page.goto("/");
    const card = page.getByTestId(`replay-card-${entry.name}`);
    await expect(card).toContainText(run.model);
    await expect(card).toContainText(outcome.success ? "goal met" : "stopped");
    await expect(card.locator("[data-metric]")).toHaveCount(Object.keys(expected).length);
    for (const [key, value] of Object.entries(expected)) {
      await expect(card.locator(`[data-metric="${key}"]`)).toContainText(value);
    }

    await card.click();
    const header = page.getByTestId("run-metrics");
    await expect(header.locator("[data-metric]")).toHaveCount(Object.keys(expected).length);
    for (const [key, value] of Object.entries(expected)) {
      await expect(header.locator(`[data-metric="${key}"]`)).toContainText(value);
    }
  }
});

test("switcher moves between architectures and loads only the bundle picked", async ({ page }) => {
  const loaded: string[] = [];
  page.on("request", (request) => {
    const match = /\/replays\/([^/]+)\/replay\.json$/.exec(request.url());
    if (match) loaded.push(match[1]);
  });

  await page.goto("/r/gridworld?step=3");
  const switcher = page.getByTestId("architecture-switcher");
  await expect(switcher.getByRole("link")).toHaveCount(INDEX.length + 1);
  await expect(switcher.locator('[aria-current="page"]')).toContainText("ReAct");
  await expect(page.getByTestId("run-agent")).toHaveText("ReAct");
  expect(loaded).toEqual(["gridworld"]);

  await page.getByTestId("switch-opus-first-badge").click();
  await expect(page).toHaveURL(/\/r\/opus-first-badge\?step=0$/);
  await expect(switcher.locator('[aria-current="page"]')).toContainText("Crystal harness");
  await expect(page.getByTestId("run-agent")).toHaveText("Crystal harness");
  expect(loaded).toEqual(["gridworld", "opus-first-badge"]);
});

test("a bundle that finishes loading after the visitor has switched away is dropped", async ({ page }) => {
  let release = (): void => {};
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/replays/opus-first-badge/replay.json", async (route) => {
    await held;
    await route.continue();
  });

  await page.goto("/r/opus-first-badge");
  await page.getByTestId("switch-gridworld").click();
  const readout = page.getByTestId("step-readout");
  const lastIndex = GRIDWORLD_REPLAY.steps.length - 1;
  await expect(readout).toHaveText(`Step 0 / ${lastIndex}`);

  const late = page.waitForResponse("**/replays/opus-first-badge/replay.json");
  release();
  await (await late).finished();
  await page.waitForTimeout(300);

  await page.keyboard.press("ArrowRight");
  await expect(readout).toHaveText(`Step 1 / ${lastIndex}`);
  await expect(page).toHaveURL(/\/r\/gridworld\?step=1$/);
  await expect(page.getByTestId("run-agent")).toHaveText("ReAct");
});

test("trace pane labels each architecture's own fields and keeps the text verbatim", async ({ page }) => {
  const trace = page.getByTestId("step-reasoning");
  const labels = trace.locator(".trace-label");
  const texts = trace.locator(".reasoning-text");

  await page.goto("/r/gridworld?step=3");
  await expect(labels).toHaveText(["Thought"]);
  await expect(texts).toHaveText([GRIDWORLD_REPLAY.steps[3].reasoning]);

  const cases = [
    {
      agent: "crystal_harness",
      reasoning: "[tool_end] arrived / blocked [2, 1] / [plan] Talk to the person first.",
      labels: ["Tool result", "Planner"],
      texts: ["arrived / blocked [2, 1]", "Talk to the person first."],
    },
    {
      agent: "voyager",
      reasoning: "[task] Talk to the person / [program] Walk right, then press A.",
      labels: ["Curriculum task", "Skill program"],
      texts: ["Talk to the person", "Walk right, then press A."],
    },
    {
      agent: "continual",
      reasoning: "[refine] scheduled / [plan] Try the door. / [new_event] from a newer player",
      labels: ["Refiner pass", "Model turn", "New event"],
      texts: ["scheduled", "Try the door.", "from a newer player"],
    },
    {
      agent: "direct",
      reasoning: "",
      labels: [],
      texts: ["No trace: this player is asked for the action alone."],
    },
  ];
  for (const example of cases) {
    const name = `_e2e-trace-${example.agent}`;
    await withBundle(
      name,
      (replay) => {
        replay.run.agent = example.agent;
        replay.steps[0].reasoning = example.reasoning;
      },
      async () => {
        await page.goto(`/r/${name}`);
        await expect(labels).toHaveText(example.labels);
        await expect(texts).toHaveText(example.texts);
      },
    );
  }
});

test("Voyager steps show the source of the program written or running", async ({ page }) => {
  const walk = "skill walk_right\nuntil x == 9 (max 12):\n  RIGHT";
  const lamp = "skill light_lamp\ncall walk_right\nA";
  await withBundle(
    "_e2e-programs",
    (replay) => {
      replay.run.agent = "voyager";
      replay.run.programs = [
        { attempt: 1, source: "skill bad\nJUMP", error: "JUMP is not a legal action" },
        { attempt: 2, name: "light_lamp", source: lamp, calls: { walk_right: walk } },
      ];
      Object.assign(replay.steps[0], { reasoning: "[program] Reuse walk.", programs_written: [0, 1], program_running: 1 });
      Object.assign(replay.steps[1], { reasoning: "", program_running: 1 });
      replay.steps[2].reasoning = "";
    },
    async () => {
      const trace = page.getByTestId("step-reasoning");
      const sources = trace.locator(".skill-source");
      await page.goto("/r/_e2e-programs");
      await expect(trace.locator(".trace-label")).toHaveText([
        "Skill program",
        "Skill source · attempt 1 · rejected",
        "Skill source · light_lamp · attempt 2 · running",
        "Library skill · walk_right",
      ]);
      expect(await sources.allTextContents()).toEqual(["skill bad\nJUMP", lamp, walk]);
      await page.keyboard.press("ArrowRight");
      await expect(sources).toHaveCount(2);
      await page.keyboard.press("ArrowRight");
      await expect(sources).toHaveCount(0);
    },
  );
});

test("Reflexion steps show the reflections in context, and the last step the one written after", async ({ page }) => {
  const reflections = [
    { id: "r0", written_after_trial: 0, failure: "max_steps after 12 steps", text: "Plan: go right." },
    { id: "r1", written_after_trial: 1, failure: "max_steps after 9 steps", text: "Plan: press A." },
  ];
  const trace = page.getByTestId("step-reasoning");
  const shown = trace.locator('[data-trace-type^="reflection"]');
  const edit = (enabled: boolean, ids: string[]) => (replay: any) => {
    Object.assign(replay.run, { agent: "reflexion", trial: 1, reflections_enabled: enabled, reflections: enabled ? reflections : [] });
    for (const step of replay.steps) step.reflections = ids;
  };
  await withBundle("_e2e-reflections", edit(true, ["r0"]), async () => {
    await page.goto("/r/_e2e-reflections");
    await expect(shown).toHaveCount(1);
    await expect(shown).toContainText("Reflection r0 in context · after trial 0, max_steps after 12 steps");
    await expect(shown).toContainText("Plan: go right.");
    await page.keyboard.press("End");
    await expect(shown).toHaveCount(2);
    await expect(shown.last()).toContainText("Reflection r1 written after this trial");
    await expect(shown.last()).toContainText("Plan: press A.");
  });
  await withBundle("_e2e-reflections-none", edit(true, []), async () => {
    await page.goto("/r/_e2e-reflections-none");
    await expect(shown).toContainText("None in context.");
  });
  await withBundle("_e2e-reflections-off", edit(false, []), async () => {
    await page.goto("/r/_e2e-reflections-off");
    await expect(shown).toContainText("Off in this run.");
  });
});

test("the index is a paper table", async ({ page }) => {
  await page.unrouteAll();
  await page.goto("/");
  await expect(page.locator("table.runs")).toBeVisible();
  await expect(page.locator(".pill, .replay-card, .brand-dot")).toHaveCount(0);
  await expect(page.getByTestId("hero-still")).toBeAttached();
  await expect(page.locator("body")).toHaveCSS("background-color", "rgb(250, 249, 246)");
});

test("the frame filename sits under the screen and the screen stays the original image", async ({ page }) => {
  await page.goto("/r/gridworld");
  const frame = page.getByTestId("replay-frame");
  await expect(frame).toBeVisible();
  expect(await frame.evaluate((img: HTMLImageElement) => img.tagName)).toBe("IMG");
  const src = await frame.getAttribute("src");
  expect(src).toContain("frames/");
  expect(src?.startsWith("data:")).toBe(false);
  await expect(page.locator(".stage-viewport")).not.toContainText("frames/");
  await expect(page.getByTestId("frame-caption")).toContainText("frames/");
  await expect(page.getByTestId("frame-caption")).toContainText("original pixels");
  await expect(page.locator(".pill")).toHaveCount(0);
});

test("badges and events read as words", async ({ page }) => {
  await withBundle(
    "_e2e-words",
    (replay) => {
      replay.steps[0].progress = {
        ...replay.steps[0].progress,
        badges: [true, false, false, false, false, false, false, false],
        events: { got_starter: true, parcel_delivered: false },
      };
    },
    async () => {
      await page.goto("/r/_e2e-words");
      const badges = page.locator('[data-progress-key="badges"] td');
      const events = page.locator('[data-progress-key="events"] td');
      await expect(badges).toContainText("Boulder");
      await expect(badges).not.toContainText("[");
      await expect(events).toContainText("got the starter");
      await expect(events).toContainText("has not delivered the parcel");
      await expect(events).not.toContainText("{");
      await expect(events).not.toContainText("true");
    },
  );
});

test("ladder stills are dithered and the playable frame is not", async ({ page }) => {
  await withBundle(
    "_e2e-ladder",
    (replay) => {
      replay.run.goal = "Talk to the person. -> Go outside. -> Catch it.";
      replay.run.outcome.levels = [
        { task_id: "talk", met: true, steps: 4 },
        { task_id: "out", met: true, steps: 5 },
        { task_id: "catch", met: false, steps: 2 },
      ];
      replay.run.outcome.levels_reached = 2;
    },
    async () => {
      await page.goto("/r/_e2e-ladder");
      const strip = page.getByTestId("level-strip");
      await expect(strip.locator("figure")).toHaveCount(3);
      await expect(strip).toContainText("Talk to the person.");
      await expect(strip).toContainText("level met at step 4");
      await expect(strip).toContainText("not met");
      const canvas = strip.locator("canvas").first();
      await expect.poll(async () => canvas.evaluate((node: HTMLCanvasElement) => node.width)).toBeGreaterThan(0);
      const frame = page.getByTestId("replay-frame");
      await expect(frame).toBeVisible();
      expect(await frame.getAttribute("src")).toContain("frames/");
      const ink = await canvas.evaluate((node: HTMLCanvasElement) => {
        const data = node.getContext("2d")?.getImageData(0, 0, node.width, node.height).data;
        if (!data) return false;
        for (let i = 0; i < data.length; i += 16) {
          if (data[i] === 31 && data[i + 1] === 45 && data[i + 2] === 143) return true;
        }
        return false;
      });
      expect(ink).toBe(true);
    },
  );
});
