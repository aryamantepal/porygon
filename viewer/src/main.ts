import "./styles.css";
import { ARCHITECTURE_ORDER, architectureLabel, emptyTraceText, parseTrace, programEntries, reflectionEntries, traceSummary, type TraceEntry } from "./architectures";
import { countWord, ladderRungs, levelNumber, rungNote } from "./ladder";
import {
  computeProgressChangeIndices,
  diffProgressKeys,
  findNextProgressChange,
  findPrevProgressChange,
  hasProgressChangedAt,
  metricRows,
  outcomeMetrics,
  parseBundle,
  parseIndex,
  parseStepParam,
  syncStepUrl,
  type ReplayBundle,
  type ReplayIndexEntry,
  type RunMetrics,
} from "./replay";
import { paintClearStill, paintCrisp, paintDither } from "./stills";
import { formatProgress, progressLabel } from "./words";

// The print sample's hero is step 190 of the long first-badge run: Oak's lab, starter balls still on the table.
const HERO_STEP = 190;
const PROJECT_URL = "https://aryamantepal.com/projects/porygon";
const GITHUB_URL = "https://github.com/aryamantepal/porygon";
const SITE_URL = "https://porygon.aryamantepal.com";

const PRELOAD_AHEAD = 20;
const BASE_STEP_MS = 600;
const SPEEDS = [1, 4, 16] as const;

type FrameStatus = "loading" | "ok" | "error";

const app = document.getElementById("app")!;

let cleanupCurrentView: (() => void) | null = null;
// Bumped on every navigation, so a view whose fetch finishes after the visitor has left it stops there.
let routeToken = 0;

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Record<string, string> = {},
  children: (Node | string)[] = [],
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, v);
  }
  for (const child of children) {
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function parseRoute(pathname: string): { kind: "index" } | { kind: "replay"; name: string } {
  const trimmed = pathname.replace(/\/+$/, "") || "/";
  const match = /^\/r\/([^/]+)$/.exec(trimmed);
  if (match) {
    return { kind: "replay", name: decodeURIComponent(match[1]) };
  }
  return { kind: "index" };
}

function navigate(path: string): void {
  window.history.pushState(null, "", path);
  void renderRoute();
}

/** Follow a link inside the app on a plain click; modified clicks keep the browser's behaviour. */
function routeLink<T extends HTMLAnchorElement>(link: T): T {
  link.addEventListener("click", (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
    event.preventDefault();
    navigate(link.pathname);
  });
  return link;
}

function replayHref(name: string): string {
  return `/r/${encodeURIComponent(name)}`;
}

async function fetchIndex(): Promise<ReplayIndexEntry[]> {
  const res = await fetch("/replays/index.json");
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} loading /replays/index.json`);
  }
  const rank = (entry: ReplayIndexEntry): number => {
    const index = ARCHITECTURE_ORDER.indexOf(entry.agent ?? "");
    return index === -1 ? ARCHITECTURE_ORDER.length : index;
  };
  return parseIndex(await res.json()).sort((a, b) => rank(a) - rank(b));
}

function metricsList(metrics: RunMetrics): HTMLDListElement {
  return el(
    "dl",
    { class: "metrics" },
    metricRows(metrics).map(([key, label, value]) =>
      el("div", { class: "metric", "data-metric": key }, [el("dt", {}, [label]), el("dd", {}, [value])]),
    ),
  );
}

/** Links to every listed bundle. A bundle's replay.json loads only when its link is followed. */
function renderSwitcher(nav: HTMLElement, entries: ReplayIndexEntry[], current: string): void {
  if (entries.length < 2) return;
  nav.replaceChildren();
  for (const entry of entries) {
    const detail = entry.title || [entry.game, entry.model].filter(Boolean).join(" · ");
    const link = el("a", { class: "switch-link", href: replayHref(entry.name), "data-testid": `switch-${entry.name}` }, [
      el("span", { class: "switch-agent" }, [entry.agent ? architectureLabel(entry.agent) : entry.name]),
      el("span", { class: "switch-run" }, [detail]),
    ]);
    if (entry.name === current) link.setAttribute("aria-current", "page");
    nav.append(routeLink(link));
  }
  nav.classList.remove("hidden");
  const active = nav.querySelector<HTMLElement>('[aria-current="page"]');
  if (active) nav.scrollLeft = active.offsetLeft - nav.offsetLeft;
}

function traceEntryNode(entry: TraceEntry): HTMLElement {
  const text = entry.code ? el("pre", { class: "skill-source" }, [entry.text]) : el("p", { class: "reasoning-text" }, [entry.text]);
  return el("div", { class: "trace-entry", "data-trace-type": entry.type }, [el("h3", { class: "trace-label" }, [entry.label]), text]);
}

function outcomeWords(success: boolean | undefined): string | null {
  if (success === true) return "goal met";
  if (success === false) return "stopped";
  return null;
}

function featuredEntry(entries: ReplayIndexEntry[]): ReplayIndexEntry | null {
  let best: ReplayIndexEntry | null = null;
  for (const entry of entries) {
    if (!best || (entry.steps ?? -1) > (best.steps ?? -1)) best = entry;
  }
  return best;
}

function frameFile(step: number, ext: string): string {
  return `frames/${String(step).padStart(6, "0")}.${ext}`;
}

function siteFooter(): HTMLElement {
  return el("footer", { class: "site-footer" }, [
    el("span", {}, ["progress read from RAM, never from the model"]),
    el("a", { href: SITE_URL }, ["porygon.aryamantepal.com"]),
  ]);
}

function openingThumb(name: string): HTMLCanvasElement {
  const base = `/replays/${encodeURIComponent(name)}`;
  const canvas = el("canvas", { class: "thumb-frame", "aria-hidden": "true" });
  void (async () => {
    if (await paintCrisp(canvas, `${base}/${frameFile(0, "webp")}`)) return;
    if (await paintCrisp(canvas, `${base}/${frameFile(0, "png")}`)) return;
    canvas.remove();
  })();
  return canvas;
}

async function paintHero(canvas: HTMLCanvasElement, caption: HTMLElement, entry: ReplayIndexEntry, token: number): Promise<void> {
  const step = (entry.steps ?? 0) > HERO_STEP ? HERO_STEP : 0;
  const base = `/replays/${encodeURIComponent(entry.name)}`;
  const candidates = [
    { step, file: frameFile(step, "webp") },
    { step, file: frameFile(step, "png") },
  ];
  if (step !== 0) {
    candidates.push({ step: 0, file: frameFile(0, "webp") }, { step: 0, file: frameFile(0, "png") });
  }
  for (const candidate of candidates) {
    const ok = await paintDither(canvas, `${base}/${candidate.file}`);
    if (token !== routeToken) return;
    if (!ok) continue;
    canvas.classList.add("is-ready");
    caption.textContent = `step ${candidate.step.toLocaleString("en-US")} · dithered still`;
    return;
  }
  if (token !== routeToken) return;
  caption.textContent = "no frame on disk · dithered still";
}

async function renderIndexView(): Promise<void> {
  const token = routeToken;
  document.title = "Porygon Replay Viewer";
  app.innerHTML = "";
  const shell = el("main", { class: "shell" });
  const topbar = el("header", { class: "site-header" }, [
    el("div", { class: "brand-lockup" }, [
      routeLink(el("a", { class: "brand-name", href: "/" }, ["Porygon"])),
      el("span", { class: "brand-rest" }, ["replay viewer"]),
    ]),
    el("div", { class: "header-side" }, [
      el("a", { href: PROJECT_URL }, ["aryamantepal.com/projects/porygon"]),
      " · ",
      el("a", { href: GITHUB_URL }, ["github"]),
    ]),
  ]);

  const heroCopy = el("div", {}, [
    el("h1", {}, ["Recorded Agent Replays"]),
    el("p", { class: "lede" }, [
      "Pick an architecture and step through one of its recorded runs: screen frames, verbatim reasoning, button presses, and progress after each step.",
    ]),
  ]);
  const heroFigure = el("figure", { class: "hero-figure" });
  const hero = el("section", { class: "hero" }, [heroCopy, heroFigure]);
  const status = el("p", { class: "status-line" }, ["Loading replay index…"]);
  shell.append(topbar, hero, status);
  app.append(shell);

  try {
    const entries = await fetchIndex();
    if (token !== routeToken) return;
    status.remove();

    if (entries.length === 0) {
      shell.append(
        el("div", { class: "status-line" }, [
          el("h2", {}, ["No replays listed"]),
          el("p", {}, ["Add exported bundles under public/replays/<name>/ and register them in public/replays/index.json."]),
        ]),
        siteFooter(),
      );
      return;
    }

    const featured = featuredEntry(entries);
    if (featured) {
      const caption = el("span", { "data-testid": "hero-caption" }, ["dithered still"]);
      const canvas = el("canvas", { class: "dither dither-hero", "data-testid": "hero-still", "aria-hidden": "true" });
      heroFigure.append(
        canvas,
        el("figcaption", {}, [caption, el("span", {}, [featured.name])]),
      );
      void paintHero(canvas, caption, featured, token);
    }

    const metricKeys = ["steps", "model_calls", "tokens", "levels_reached"] as const;
    const head = el("tr", {}, [
      el("th", { scope: "col" }, [""]),
      el("th", { scope: "col" }, ["run"]),
      el("th", { scope: "col" }, ["architecture"]),
      el("th", { scope: "col" }, ["model"]),
      ...metricKeys.map((key) => el("th", { class: "num", scope: "col" }, [key === "levels_reached" ? "levels" : key === "model_calls" ? "model calls" : key])),
      el("th", { class: "num", scope: "col" }, ["outcome"]),
    ]);
    const body = el("tbody");
    for (const entry of entries) {
      const href = replayHref(entry.name);
      const title = entry.title || entry.name;
      const link = routeLink(el("a", { class: "run-name", href }, [title]));
      const outcome = outcomeWords(entry.success);
      const values = new Map(metricRows(entry).map(([key, , value]) => [key, value]));
      const row = el("tr", { "data-testid": `replay-card-${entry.name}` }, [
        el("td", { class: "thumb" }, [openingThumb(entry.name)]),
        el("td", {}, [link]),
        el("td", {}, [entry.agent ? architectureLabel(entry.agent) : ""]),
        el("td", {}, [entry.model ?? ""]),
        ...metricKeys.map((key) => {
          const value = values.get(key);
          const cell = el("td", { class: "num" }, [value ?? ""]);
          if (value !== undefined) {
            cell.setAttribute("data-metric", key);
            cell.setAttribute("data-label", key === "levels_reached" ? "levels" : key === "model_calls" ? "model calls" : key);
          }
          return cell;
        }),
        el("td", { class: outcome === "goal met" ? "num tag" : "num", "data-label": "outcome" }, [outcome ?? ""]),
      ]);
      row.addEventListener("click", (event) => {
        if ((event.target as HTMLElement | null)?.closest("a")) return;
        navigate(href);
      });
      body.append(row);
    }
    shell.append(
      el("h2", { class: "section-label" }, ["runs"]),
      el("div", { class: "runs-scroll" }, [el("table", { class: "runs" }, [el("thead", {}, [head]), body])]),
      siteFooter(),
    );
  } catch (err) {
    if (token !== routeToken) return;
    status.replaceChildren(
      el("h2", {}, ["Could not load replay index"]),
      el("p", {}, [err instanceof Error ? err.message : String(err)]),
    );
  }
}

async function renderReplayView(name: string): Promise<void> {
  const token = routeToken;
  document.title = `${name} — Porygon Replay Viewer`;
  app.innerHTML = "";
  const shell = el("main", { class: "shell shell-run" });
  const headerSide = el("div", { class: "header-side" });
  const topbar = el("header", { class: "site-header" }, [
    el("div", { class: "brand-lockup" }, [
      routeLink(el("a", { class: "brand-name", href: "/" }, ["Porygon"])),
      el("span", { class: "brand-rest" }, [`/ ${name}`]),
    ]),
    headerSide,
  ]);

  const switcher = el("nav", { class: "switcher hidden", "aria-label": "Recorded runs", "data-testid": "architecture-switcher" });
  const status = el("p", { class: "status-line" }, [`Loading replay "${name}"…`]);
  shell.append(topbar, switcher, status);
  app.append(shell);
  const indexPromise = fetchIndex().catch(() => [] as ReplayIndexEntry[]);
  void indexPromise.then((entries) => {
    if (token !== routeToken) return;
    renderSwitcher(switcher, entries, name);
  });

  const baseUrl = `/replays/${encodeURIComponent(name)}`;
  let bundle: ReplayBundle;
  try {
    const res = await fetch(`${baseUrl}/replay.json`);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} loading ${baseUrl}/replay.json`);
    }
    bundle = parseBundle(await res.json());
    if (token !== routeToken) return;
  } catch (err) {
    if (token !== routeToken) return;
    status.replaceChildren(
      el("h2", {}, [`Could not load replay "${name}"`]),
      el("p", {}, [err instanceof Error ? err.message : String(err)]),
    );
    return;
  }

  status.remove();

  if (bundle.steps.length === 0) {
    shell.append(
      el("div", { class: "status-line" }, [
        el("h2", {}, ["Empty replay"]),
        el("p", {}, ["This replay bundle contains zero steps."]),
      ]),
    );
    return;
  }

  const indexEntries = await indexPromise;
  if (token !== routeToken) return;
  renderSwitcher(switcher, indexEntries, name);
  const listed = indexEntries.find((entry) => entry.name === name);
  const title = listed?.title || name;
  document.title = `${title} — Porygon Replay Viewer`;

  const appendMeta = (node: Node): void => {
    if (headerSide.childNodes.length > 0) headerSide.append(" · ");
    headerSide.append(node);
  };
  if (bundle.run.game) appendMeta(document.createTextNode(bundle.run.game));
  appendMeta(el("span", { "data-testid": "run-agent" }, [architectureLabel(bundle.run.agent)]));
  if (bundle.run.model) appendMeta(document.createTextNode(bundle.run.model));
  const outcome = outcomeWords(bundle.run.outcome?.success);
  if (outcome) appendMeta(el("span", { class: outcome === "goal met" ? "ink" : "" }, [outcome]));
  appendMeta(document.createTextNode(`trial ${bundle.run.trial}`));

  const rungs = ladderRungs(bundle.run.goal, bundle.run.outcome?.levels, bundle.steps.length);
  const summary = listed?.summary || (rungs.length === 0 ? bundle.run.goal : "") || "";
  shell.append(
    el("div", { class: "run-top" }, [
      el("div", { class: "run-head" }, [
        el("h1", {}, [title]),
        el("div", { class: "sub" }, [
          `trial ${bundle.run.trial} · ${architectureLabel(bundle.run.agent)}${bundle.run.model ? ` · ${bundle.run.model}` : ""}`,
        ]),
      ]),
      ...(summary ? [el("p", { class: "summary" }, [summary])] : []),
    ]),
  );

  const runMetrics = metricsList(outcomeMetrics(bundle.run.outcome ?? {}));
  runMetrics.dataset.testid = "run-metrics";
  shell.append(runMetrics);

  const frameImg = el("img", {
    class: "stage-frame hidden",
    alt: "Game frame",
    decoding: "async",
    "data-testid": "replay-frame",
  });
  frameImg.setAttribute("aria-describedby", "frame-caption");
  const placeholder = el("div", { class: "stage-placeholder" }, ["Loading frame…"]);
  const missingMarker = el("div", {
    class: "missing-marker hidden",
    role: "status",
    "data-testid": "missing-frame-marker",
  });
  const frameCaption = el("span", { class: "frame-note", id: "frame-caption", "data-testid": "frame-caption" });
  const stage = el("section", { class: "stage", "aria-label": "Game screen" }, [
    el("div", { class: "stage-viewport" }, [frameImg, placeholder]),
  ]);

  // Controls & scrubber
  const maxIndex = bundle.steps.length - 1;
  const progressChangeIndices = computeProgressChangeIndices(bundle.steps);

  const stepReadout = el("span", { class: "step-readout", "data-testid": "step-readout" });
  const changeHint = el("span", { class: "step-readout-muted", "data-testid": "change-hint" });

  const scrubber = el("input", {
    type: "range",
    class: "scrubber",
    min: "0",
    max: String(maxIndex),
    step: "1",
    value: "0",
    "aria-label": "Step scrubber",
    "data-testid": "scrubber",
  });

  const tickTrack = el("div", { class: "tick-track", "aria-hidden": "true" });
  if (maxIndex > 0) {
    let lastPct = -1;
    for (const idx of progressChangeIndices) {
      const pct = (idx / maxIndex) * 100;
      if (lastPct >= 0 && pct - lastPct < 0.7) continue;
      lastPct = pct;
      tickTrack.append(el("span", { class: "tick", style: `left: ${pct}%` }));
    }
  }

  const btnFirst = el("button", { type: "button", class: "ctrl-btn", title: "First step (Home)", "aria-label": "First step" }, ["First"]);
  const btnSkipBack = el(
    "button",
    { type: "button", class: "ctrl-btn", title: "Previous progress change ([)", "data-testid": "btn-skip-back" },
    ["Back"],
  );
  const btnPrev = el("button", { type: "button", class: "ctrl-btn", title: "Previous step (Left arrow)", "data-testid": "btn-prev" }, ["Prev"]);
  const btnPlay = el(
    "button",
    { type: "button", class: "ctrl-btn ctrl-btn-primary", title: "Play / Pause (Space)", "data-testid": "btn-play" },
    ["Play"],
  );
  const btnNext = el("button", { type: "button", class: "ctrl-btn", title: "Next step (Right arrow)", "data-testid": "btn-next" }, ["Next"]);
  const btnSkipFwd = el(
    "button",
    { type: "button", class: "ctrl-btn", title: "Next progress change (])", "data-testid": "btn-skip-forward" },
    ["Skip"],
  );
  const btnLast = el("button", { type: "button", class: "ctrl-btn", title: "Last step (End)", "aria-label": "Last step" }, ["Last"]);

  const transportButtons = el("div", { class: "btn-group" }, [
    btnFirst,
    btnSkipBack,
    btnPrev,
    btnPlay,
    btnNext,
    btnSkipFwd,
    btnLast,
  ]);

  const speedGroup = el("div", { class: "speed-group", role: "group", "aria-label": "Playback speed" });
  const speedButtons = new Map<(typeof SPEEDS)[number], HTMLButtonElement>();
  for (const s of SPEEDS) {
    const b = el(
      "button",
      { type: "button", class: "speed-btn", "aria-pressed": s === 1 ? "true" : "false", "data-testid": `speed-${s}x` },
      [`${s}x`],
    );
    speedButtons.set(s, b);
    speedGroup.append(b);
  }

  const copyBtn = el("button", { type: "button", class: "copy-btn" }, ["Copy link"]);
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      copyBtn.textContent = "Copied";
      window.setTimeout(() => {
        copyBtn.textContent = "Copy link";
      }, 1500);
    } catch {
      copyBtn.textContent = window.location.search || "?step=0";
    }
  });

  const controls = el("section", { class: "controls", "aria-label": "Playback controls" }, [
    el("div", { class: "scrubber-header" }, [el("span", {}, ["Playback"]), changeHint]),
    el("div", { class: "scrubber-wrap" }, [scrubber, tickTrack]),
    el("div", { class: "transport-row" }, [transportButtons, el("div", { class: "btn-group" }, [speedGroup, copyBtn])]),
  ]);

  const actionEl = el("span", { class: "action-key", "data-testid": "step-action" });
  const diffBadge = el("span", { class: "changed-line hidden", "data-testid": "progress-changed-badge" });
  const reasoningEl = el("div", { class: "trace", "data-testid": "step-reasoning" });
  const traceNote = traceSummary(bundle.run.agent);
  const progressTbody = el("tbody", { "data-testid": "progress-table-body" });

  const decision = el("div", { "aria-label": "Agent decision" }, [
    el("h2", { class: "panel-label" }, ["Action & reasoning"]),
    actionEl,
    diffBadge,
    reasoningEl,
    ...(traceNote ? [el("p", { class: "trace-note" }, [`${architectureLabel(bundle.run.agent)}: ${traceNote}`])] : []),
    el("div", { class: "progress-block", "aria-label": "Progress after step" }, [
      el("h2", { class: "panel-label" }, ["Progress after this step"]),
      el("table", { class: "progress-table" }, [progressTbody]),
    ]),
  ]);

  if (rungs.length > 0) {
    const strip = el("div", { class: "strip", "data-testid": "level-strip" });
    strip.style.gridTemplateColumns =
      rungs.length < 5
        ? `repeat(${rungs.length}, minmax(140px, 200px))`
        : `repeat(${rungs.length}, minmax(0, 1fr))`;
    const noun = rungs.length === 1 ? "level" : "levels";
    shell.append(el("h2", { class: "ladder-label" }, [`ladder · ${countWord(rungs.length)} ${noun}, dithered stills`]), strip);
    rungs.forEach((rung, rungIndex) => {
      const opened = bundle.steps[rung.stillIndex];
      const canvas = el("canvas", { class: "dither dither-strip", "aria-hidden": "true" });
      const note = el("span", { class: "st" }, [rungNote(rung, opened?.i ?? rung.stillIndex)]);
      const jump = el(
        "button",
        { type: "button", "data-step": String(opened?.i ?? rung.stillIndex), "aria-label": rung.text },
        [canvas],
      );
      jump.addEventListener("click", () => {
        const step = Number(jump.dataset.step);
        if (!Number.isFinite(step)) return;
        stopPlayback();
        renderStep(step);
      });
      strip.append(
        el("figure", {}, [
          jump,
          el("figcaption", {}, [
            el("span", { class: "num" }, [levelNumber(rung.number, rung.total)]),
            el("span", { class: "goal" }, [rung.text]),
            note,
          ]),
        ]),
      );
      const nextStart = rungIndex + 1 < rungs.length ? rungs[rungIndex + 1].stillIndex : bundle.steps.length;
      const last = Math.min(nextStart, rung.stillIndex + 31, bundle.steps.length);
      const candidates = [];
      for (let s = rung.stillIndex; s < last; s += 1) {
        const rel = bundle.steps[s]?.frame;
        if (!rel) continue;
        candidates.push({ step: bundle.steps[s].i, url: `${baseUrl}/${rel}` });
      }
      void paintClearStill(canvas, candidates).then((used) => {
        if (used === null || token !== routeToken || !canvas.isConnected) return;
        canvas.classList.add("is-ready");
        jump.dataset.step = String(used);
        note.textContent = rungNote(rung, used);
      });
    });
  }

  shell.append(
    el("div", { class: "below" }, [
      el("div", {}, [stage, el("div", { class: "srow" }, [stepReadout, frameCaption]), missingMarker, controls]),
      decision,
    ]),
    el("p", { class: "keys" }, [
      el("kbd", {}, ["Space"]),
      " play  ",
      el("kbd", {}, ["←"]),
      " ",
      el("kbd", {}, ["→"]),
      " step  ",
      el("kbd", {}, ["["]),
      " ",
      el("kbd", {}, ["]"]),
      " skip progress  ",
      el("kbd", {}, ["Home"]),
      " ",
      el("kbd", {}, ["End"]),
      " start / end",
    ]),
    siteFooter(),
  );

  // Playback & frame state
  let currentIndex = parseStepParam(window.location.search, maxIndex);
  let playing = false;
  let speed: (typeof SPEEDS)[number] = 1;
  let timerId: number | null = null;
  let renderToken = 0;

  const frameStatus = new Map<string, FrameStatus>();
  let lastGoodFrame: { url: string; stepIndex: number; rel: string } | null = null;

  function frameUrlFor(index: number): string | null {
    const rel = bundle.steps[index]?.frame;
    if (!rel) return null;
    return `${baseUrl}/${rel}`;
  }

  function showPicture(url: string, rel: string, stepIndex: number): void {
    frameImg.src = url;
    frameImg.alt = `Game frame after step ${stepIndex}`;
    frameImg.classList.remove("hidden");
    placeholder.classList.add("hidden");
    lastGoodFrame = { url, stepIndex, rel };
    frameCaption.textContent = `${rel} · original pixels`;
  }

  function preloadAhead(fromIndex: number): void {
    const end = Math.min(maxIndex, fromIndex + PRELOAD_AHEAD);
    for (let k = fromIndex + 1; k <= end; k += 1) {
      const url = frameUrlFor(k);
      if (!url || frameStatus.has(url)) continue;
      frameStatus.set(url, "loading");
      const img = new Image();
      img.onload = () => {
        frameStatus.set(url, "ok");
      };
      img.onerror = () => {
        frameStatus.set(url, "error");
      };
      img.src = url;
    }
  }

  function showMissingFallback(stepIndex: number, token: number): void {
    const setMarker = (fallbackStep: number | null) => {
      missingMarker.textContent =
        fallbackStep !== null
          ? `Missing frame (step ${stepIndex}) — showing step ${fallbackStep}`
          : `Missing frame (step ${stepIndex})`;
      missingMarker.classList.remove("hidden");
    };

    if (lastGoodFrame && lastGoodFrame.stepIndex < stepIndex) {
      showPicture(lastGoodFrame.url, lastGoodFrame.rel, lastGoodFrame.stepIndex);
      setMarker(lastGoodFrame.stepIndex);
      return;
    }

    // Search backwards for the nearest earlier step with a loadable frame
    const tryEarlier = (candidate: number): void => {
      if (token !== renderToken) return;
      if (candidate < 0) {
        if (lastGoodFrame) {
          showPicture(lastGoodFrame.url, lastGoodFrame.rel, lastGoodFrame.stepIndex);
          setMarker(lastGoodFrame.stepIndex);
        } else {
          frameImg.classList.add("hidden");
          placeholder.textContent = `Frame unavailable for step ${stepIndex}`;
          placeholder.classList.remove("hidden");
          frameCaption.textContent = "no frame";
          setMarker(null);
        }
        return;
      }
      const url = frameUrlFor(candidate);
      if (!url || frameStatus.get(url) === "error") {
        tryEarlier(candidate - 1);
        return;
      }
      if (frameStatus.get(url) === "ok") {
        showPicture(url, bundle.steps[candidate]?.frame ?? "", candidate);
        setMarker(candidate);
        return;
      }
      const probe = new Image();
      probe.onload = () => {
        frameStatus.set(url, "ok");
        if (token !== renderToken) return;
        showPicture(url, bundle.steps[candidate]?.frame ?? "", candidate);
        setMarker(candidate);
      };
      probe.onerror = () => {
        frameStatus.set(url, "error");
        tryEarlier(candidate - 1);
      };
      probe.src = url;
    };

    tryEarlier(stepIndex - 1);
  }

  function updateFrame(index: number): void {
    renderToken += 1;
    const token = renderToken;
    const url = frameUrlFor(index);

    if (!url) {
      showMissingFallback(index, token);
      return;
    }

    const rel = bundle.steps[index]?.frame ?? "";
    const statusNow = frameStatus.get(url);
    if (statusNow === "ok") {
      showPicture(url, rel, index);
      missingMarker.classList.add("hidden");
      return;
    }
    if (statusNow === "error") {
      showMissingFallback(index, token);
      return;
    }

    frameStatus.set(url, "loading");
    const loader = new Image();
    loader.onload = () => {
      frameStatus.set(url, "ok");
      if (token !== renderToken) return;
      showPicture(url, rel, index);
      missingMarker.classList.add("hidden");
    };
    loader.onerror = () => {
      frameStatus.set(url, "error");
      if (token !== renderToken) return;
      showMissingFallback(index, token);
    };
    loader.src = url;
  }

  function renderStep(index: number): void {
    currentIndex = Math.max(0, Math.min(maxIndex, index));
    const step = bundle.steps[currentIndex];
    const prevStep = currentIndex > 0 ? bundle.steps[currentIndex - 1] : null;

    syncStepUrl(currentIndex);
    scrubber.value = String(currentIndex);
    stepReadout.textContent = `Step ${step.i} / ${maxIndex}`;

    const nextProgress = findNextProgressChange(bundle.steps, currentIndex);
    const prevProgress = findPrevProgressChange(bundle.steps, currentIndex);
    changeHint.textContent =
      nextProgress > currentIndex
        ? `${progressChangeIndices.length} progress changes · next at step ${nextProgress}`
        : `${progressChangeIndices.length} progress changes · at final change`;

    frameCaption.textContent = step.frame ? `${step.frame} · original pixels` : "no frame";

    if (step.action) {
      actionEl.textContent = step.action;
      actionEl.classList.remove("action-key-invalid");
    } else {
      actionEl.textContent = "invalid";
      actionEl.classList.add("action-key-invalid");
    }

    const changedKeys = diffProgressKeys(prevStep ? prevStep.progress : null, step.progress);
    if (hasProgressChangedAt(bundle.steps, currentIndex)) {
      const names = Array.from(changedKeys).map(progressLabel);
      diffBadge.textContent = names.length > 0 ? `${names.join(", ")} changed` : "progress changed";
      diffBadge.classList.remove("hidden");
    } else {
      diffBadge.classList.add("hidden");
    }

    // Reasoning
    const trace = parseTrace(bundle.run.agent, step.reasoning ?? "");
    const said =
      trace.length > 0
        ? trace.map(traceEntryNode)
        : [el("p", { class: "reasoning-text reasoning-empty" }, [emptyTraceText(bundle.run.agent)])];
    const recorded = [...programEntries(bundle.run, step), ...reflectionEntries(bundle.run, step, currentIndex === maxIndex)];
    reasoningEl.replaceChildren(...said, ...recorded.map(traceEntryNode));

    // Progress table
    progressTbody.innerHTML = "";
    const progressEntries = Object.entries(step.progress || {});
    if (progressEntries.length === 0) {
      progressTbody.append(el("tr", {}, [el("td", { colspan: "2" }, ["(empty)"])]));
    } else {
      for (const [key, value] of progressEntries) {
        const isChanged = changedKeys.has(key);
        const valueCell = el("td");
        if (isChanged && prevStep) {
          valueCell.append(el("span", { class: "delta-prev" }, [`${formatProgress(key, prevStep.progress[key])} →`]));
        }
        valueCell.append(document.createTextNode(formatProgress(key, value)));
        progressTbody.append(
          el("tr", { class: isChanged ? "progress-row-changed" : "", "data-progress-key": key }, [
            el("th", { scope: "row" }, [progressLabel(key)]),
            valueCell,
          ]),
        );
      }
    }

    // Button disabled states
    btnFirst.disabled = currentIndex === 0;
    btnPrev.disabled = currentIndex === 0;
    btnNext.disabled = currentIndex === maxIndex;
    btnLast.disabled = currentIndex === maxIndex;
    btnSkipBack.disabled = prevProgress === currentIndex;
    btnSkipFwd.disabled = nextProgress === currentIndex;

    updateFrame(currentIndex);
    preloadAhead(currentIndex);
  }

  function stopPlayback(): void {
    playing = false;
    if (timerId !== null) {
      window.clearInterval(timerId);
      timerId = null;
    }
    btnPlay.textContent = "Play";
  }

  function startPlayback(): void {
    if (currentIndex >= maxIndex) {
      renderStep(0);
    }
    playing = true;
    btnPlay.textContent = "Pause";
    if (timerId !== null) {
      window.clearInterval(timerId);
    }
    const intervalMs = Math.max(20, Math.round(BASE_STEP_MS / speed));
    timerId = window.setInterval(() => {
      if (currentIndex >= maxIndex) {
        stopPlayback();
        return;
      }
      renderStep(currentIndex + 1);
    }, intervalMs);
  }

  function togglePlayback(): void {
    if (playing) {
      stopPlayback();
    } else {
      startPlayback();
    }
  }

  function setSpeed(nextSpeed: (typeof SPEEDS)[number]): void {
    speed = nextSpeed;
    for (const [s, button] of speedButtons.entries()) {
      button.setAttribute("aria-pressed", s === speed ? "true" : "false");
    }
    if (playing) {
      startPlayback();
    }
  }

  // Control event listeners
  scrubber.addEventListener("input", () => {
    stopPlayback();
    renderStep(Number.parseInt(scrubber.value, 10));
  });
  btnFirst.addEventListener("click", () => {
    stopPlayback();
    renderStep(0);
  });
  btnLast.addEventListener("click", () => {
    stopPlayback();
    renderStep(maxIndex);
  });
  btnPrev.addEventListener("click", () => {
    stopPlayback();
    renderStep(currentIndex - 1);
  });
  btnNext.addEventListener("click", () => {
    stopPlayback();
    renderStep(currentIndex + 1);
  });
  btnSkipBack.addEventListener("click", () => {
    stopPlayback();
    renderStep(findPrevProgressChange(bundle.steps, currentIndex));
  });
  btnSkipFwd.addEventListener("click", () => {
    stopPlayback();
    renderStep(findNextProgressChange(bundle.steps, currentIndex));
  });
  btnPlay.addEventListener("click", () => {
    togglePlayback();
  });
  for (const [s, button] of speedButtons.entries()) {
    button.addEventListener("click", () => setSpeed(s));
  }

  const onKeyDown = (event: KeyboardEvent): void => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const target = event.target as HTMLElement | null;
    if (target && (target.tagName === "TEXTAREA" || (target.tagName === "INPUT" && (target as HTMLInputElement).type !== "range"))) {
      return;
    }

    switch (event.key) {
      case " ":
      case "Spacebar":
        event.preventDefault();
        togglePlayback();
        break;
      case "ArrowRight":
        event.preventDefault();
        stopPlayback();
        renderStep(currentIndex + 1);
        break;
      case "ArrowLeft":
        event.preventDefault();
        stopPlayback();
        renderStep(currentIndex - 1);
        break;
      case "]":
        event.preventDefault();
        stopPlayback();
        renderStep(findNextProgressChange(bundle.steps, currentIndex));
        break;
      case "[":
        event.preventDefault();
        stopPlayback();
        renderStep(findPrevProgressChange(bundle.steps, currentIndex));
        break;
      case "Home":
        event.preventDefault();
        stopPlayback();
        renderStep(0);
        break;
      case "End":
        event.preventDefault();
        stopPlayback();
        renderStep(maxIndex);
        break;
      default:
        break;
    }
  };

  window.addEventListener("keydown", onKeyDown);
  cleanupCurrentView = () => {
    stopPlayback();
    window.removeEventListener("keydown", onKeyDown);
  };

  renderStep(currentIndex);
}

async function renderRoute(): Promise<void> {
  routeToken += 1;
  if (cleanupCurrentView) {
    cleanupCurrentView();
    cleanupCurrentView = null;
  }
  const route = parseRoute(window.location.pathname);
  if (route.kind === "replay") {
    await renderReplayView(route.name);
  } else {
    await renderIndexView();
  }
}

window.addEventListener("popstate", () => {
  void renderRoute();
});

void renderRoute();
