import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const VIEWER_ROOT = path.resolve(__dirname, "..");
const DIST_REPLAYS = path.join(VIEWER_ROOT, "dist", "replays");
const GRIDWORLD_REPLAY = JSON.parse(
  fs.readFileSync(path.join(VIEWER_ROOT, "public", "replays", "gridworld", "replay.json"), "utf-8"),
);

function stableEqual(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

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
  fs.cpSync(path.join(VIEWER_ROOT, "public", "replays", "gridworld"), tempDir, { recursive: true });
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

test("phase skip jumps to next reasoning phase when phase metadata is present", async ({ page }) => {
  const tempName = "_e2e-phase-skip";
  const tempDir = path.join(DIST_REPLAYS, tempName);
  fs.rmSync(tempDir, { recursive: true, force: true });
  fs.cpSync(path.join(VIEWER_ROOT, "public", "replays", "gridworld"), tempDir, { recursive: true });

  const phased = structuredClone(GRIDWORLD_REPLAY);
  phased.steps.forEach((step: Record<string, unknown>, idx: number) => {
    step.phase = idx < 6 ? "house" : idx < 15 ? "battle" : "milestone";
  });
  fs.writeFileSync(path.join(tempDir, "replay.json"), JSON.stringify(phased, null, 2));

  try {
    await page.goto(`/r/${tempName}`);
    await expect(page.getByTestId("step-phase")).toHaveText("phase: house");
    await page.getByTestId("btn-phase-forward").click();
    await expect(page.getByTestId("step-readout")).toHaveText(`Step 6 / ${phased.steps.length - 1}`);
    await expect(page.getByTestId("step-phase")).toHaveText("phase: battle");
    await page.getByTestId("btn-phase-forward").click();
    await expect(page.getByTestId("step-readout")).toHaveText(`Step 15 / ${phased.steps.length - 1}`);
    await expect(page.getByTestId("step-phase")).toHaveText("phase: milestone");
  } finally {
    fs.rmSync(tempDir, { recursive: true, force: true });
  }
});
