import "./styles.css";
import { ARCHITECTURE_ORDER, architectureLabel, emptyTraceText, parseTrace, traceSummary } from "./architectures";
import {
  computeProgressChangeIndices,
  diffProgressKeys,
  findNextProgressChange,
  findPrevProgressChange,
  formatValue,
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

/** Links to every listed bundle. Only the index is fetched; a bundle loads when its link is followed. */
async function fillSwitcher(nav: HTMLElement, current: string): Promise<void> {
  let entries: ReplayIndexEntry[];
  try {
    entries = await fetchIndex();
  } catch {
    return; // the player works without the switcher
  }
  if (entries.length < 2) return;
  for (const entry of entries) {
    const link = el("a", { class: "switch-link", href: replayHref(entry.name), "data-testid": `switch-${entry.name}` }, [
      el("span", { class: "switch-agent" }, [entry.agent ? architectureLabel(entry.agent) : entry.name]),
      el("span", { class: "switch-run" }, [entry.title || [entry.game, entry.model].filter(Boolean).join(" · ")]),
    ]);
    if (entry.name === current) link.setAttribute("aria-current", "page");
    nav.append(routeLink(link));
  }
  nav.classList.remove("hidden");
  const active = nav.querySelector<HTMLElement>('[aria-current="page"]');
  if (active) nav.scrollLeft = active.offsetLeft - nav.offsetLeft;
}

async function renderIndexView(): Promise<void> {
  const token = routeToken;
  document.title = "Porygon Replay Viewer";
  app.innerHTML = "";
  const shell = el("main", { class: "shell" });
  const topbar = el("header", { class: "topbar" }, [
    el("div", { class: "brand-group" }, [
      el("a", { class: "brand", href: "/" }, [el("span", { class: "brand-dot" }), "Porygon Replay Viewer"]),
    ]),
    el("div", { class: "meta-badges" }, [el("span", { class: "pill" }, ["porygon-replay v1"])]),
  ]);

  const hero = el("section", { class: "hero" }, [
    el("h1", {}, ["Recorded Agent Replays"]),
    el("p", {}, [
      "Pick an architecture and step through one of its recorded runs: screen frames, verbatim reasoning, button presses, and progress after each step.",
    ]),
  ]);

  const status = el("div", { class: "status-box" }, ["Loading replay index..."]);
  shell.append(topbar, hero, status);
  app.append(shell);

  try {
    const entries = await fetchIndex();
    if (token !== routeToken) return;
    status.remove();

    if (entries.length === 0) {
      shell.append(
        el("div", { class: "status-box" }, [
          el("h2", {}, ["No replays listed"]),
          el("p", {}, ["Add exported bundles under public/replays/<name>/ and register them in public/replays/index.json."]),
        ]),
      );
      return;
    }

    const grid = el("section", { class: "replay-grid", "aria-label": "Available replays" });
    for (const entry of entries) {
      const outcomePill =
        entry.success === true
          ? el("span", { class: "pill pill-success" }, ["GOAL MET"])
          : entry.success === false
            ? el("span", { class: "pill pill-warn" }, ["STOPPED"])
            : null;

      const metaBadges: HTMLElement[] = [];
      if (entry.agent) metaBadges.push(el("span", { class: "pill pill-accent" }, [architectureLabel(entry.agent)]));
      if (entry.game) metaBadges.push(el("span", { class: "pill" }, [entry.game]));
      if (entry.model) metaBadges.push(el("span", { class: "pill" }, [entry.model]));

      const about = entry.summary || entry.goal;
      const card = el("a", { class: "replay-card", href: replayHref(entry.name), "data-testid": `replay-card-${entry.name}` }, [
        el("div", { class: "replay-card-head" }, [
          el("h2", {}, [entry.title || entry.name]),
          ...(outcomePill ? [outcomePill] : []),
        ]),
        el("div", { class: "replay-card-meta" }, metaBadges),
        ...(about ? [el("p", { class: "replay-card-goal" }, [about])] : []),
        metricsList(entry),
      ]);
      grid.append(routeLink(card));
    }
    shell.append(grid);
  } catch (err) {
    if (token !== routeToken) return;
    status.classList.add("status-error");
    status.innerHTML = "";
    status.append(
      el("h2", {}, ["Could not load replay index"]),
      el("p", {}, [err instanceof Error ? err.message : String(err)]),
    );
  }
}

async function renderReplayView(name: string): Promise<void> {
  const token = routeToken;
  document.title = `${name} — Porygon Replay Viewer`;
  app.innerHTML = "";
  const shell = el("main", { class: "shell" });

  const backLink = routeLink(el("a", { class: "brand", href: "/" }, [el("span", { class: "brand-dot" }), "Porygon"]));

  const topbar = el("header", { class: "topbar" }, [
    el("div", { class: "brand-group" }, [
      backLink,
      el("span", { class: "crumb-sep", "aria-hidden": "true" }, ["/"]),
      el("span", { class: "run-title" }, [name]),
    ]),
  ]);

  const switcher = el("nav", { class: "switcher hidden", "aria-label": "Architecture", "data-testid": "architecture-switcher" });
  const status = el("div", { class: "status-box" }, [`Loading replay "${name}"...`]);
  shell.append(topbar, switcher, status);
  app.append(shell);
  void fillSwitcher(switcher, name);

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
    status.classList.add("status-error");
    status.innerHTML = "";
    status.append(
      el("h2", {}, [`Could not load replay "${name}"`]),
      el("p", {}, [err instanceof Error ? err.message : String(err)]),
    );
    return;
  }

  status.remove();

  if (bundle.steps.length === 0) {
    shell.append(
      el("div", { class: "status-box" }, [
        el("h2", {}, ["Empty replay"]),
        el("p", {}, ["This replay bundle contains zero steps."]),
      ]),
    );
    return;
  }

  // Header metadata badges
  const metaBadges = el("div", { class: "meta-badges" });
  metaBadges.append(
    el("span", { class: "pill" }, [bundle.run.game]),
    el("span", { class: "pill pill-accent", "data-testid": "run-agent" }, [architectureLabel(bundle.run.agent)]),
  );
  if (bundle.run.model) {
    metaBadges.append(el("span", { class: "pill" }, [bundle.run.model]));
  }
  if (typeof bundle.run.outcome?.success === "boolean") {
    metaBadges.append(
      el(
        "span",
        { class: bundle.run.outcome.success ? "pill pill-success" : "pill pill-warn" },
        [bundle.run.outcome.success ? "GOAL MET" : (bundle.run.outcome.reason || "STOPPED").toUpperCase()],
      ),
    );
  }
  const copyBtn = el("button", { type: "button", class: "copy-btn" }, ["Copy link"]);
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      copyBtn.textContent = "Copied!";
      window.setTimeout(() => {
        copyBtn.textContent = "Copy link";
      }, 1500);
    } catch {
      copyBtn.textContent = window.location.search || "?step=0";
    }
  });
  metaBadges.append(copyBtn);
  topbar.append(metaBadges);

  if (bundle.run.goal) {
    shell.append(
      el("div", { class: "goal-banner" }, [
        el("div", {}, [el("span", { class: "goal-label" }, ["Goal"]), el("span", { class: "goal-text" }, [bundle.run.goal])]),
        el("span", { class: "pill" }, [`trial ${bundle.run.trial}`]),
      ]),
    );
  }

  const runMetrics = metricsList(outcomeMetrics(bundle.run.outcome ?? {}));
  runMetrics.classList.add("metrics-bar");
  runMetrics.dataset.testid = "run-metrics";
  shell.append(runMetrics);

  // Stage (frame at top)
  const frameImg = el("img", {
    class: "stage-frame hidden",
    alt: "Game frame",
    decoding: "async",
    "data-testid": "replay-frame",
  });
  const placeholder = el("div", { class: "stage-placeholder" }, ["Loading frame..."]);
  const missingMarker = el("div", {
    class: "missing-marker hidden",
    role: "status",
    "data-testid": "missing-frame-marker",
  });
  const stageHud = el("div", { class: "stage-hud", "data-testid": "stage-hud" });

  const stageCard = el("section", { class: "stage-card", "aria-label": "Game screen" }, [
    el("div", { class: "stage-viewport" }, [frameImg, placeholder, missingMarker, stageHud]),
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
    for (const idx of progressChangeIndices) {
      const pct = (idx / maxIndex) * 100;
      tickTrack.append(el("span", { class: "tick", style: `left: ${pct}%` }));
    }
  }

  const btnFirst = el("button", { type: "button", class: "ctrl-btn", title: "First step (Home)", "aria-label": "First step" }, ["|◀"]);
  const btnSkipBack = el(
    "button",
    { type: "button", class: "ctrl-btn ctrl-btn-skip", title: "Previous progress change ([)", "data-testid": "btn-skip-back" },
    ["⟪ Skip"],
  );
  const btnPrev = el("button", { type: "button", class: "ctrl-btn", title: "Previous step (Left arrow)", "data-testid": "btn-prev" }, ["◀ Prev"]);
  const btnPlay = el(
    "button",
    { type: "button", class: "ctrl-btn ctrl-btn-primary", title: "Play / Pause (Space)", "data-testid": "btn-play" },
    ["▶ Play"],
  );
  const btnNext = el("button", { type: "button", class: "ctrl-btn", title: "Next step (Right arrow)", "data-testid": "btn-next" }, ["Next ▶"]);
  const btnSkipFwd = el(
    "button",
    { type: "button", class: "ctrl-btn ctrl-btn-skip", title: "Next progress change (])", "data-testid": "btn-skip-forward" },
    ["Skip ⟫"],
  );
  const btnLast = el("button", { type: "button", class: "ctrl-btn", title: "Last step (End)", "aria-label": "Last step" }, ["▶|"]);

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

  const controlsCard = el("section", { class: "controls-card", "aria-label": "Playback controls" }, [
    el("div", { class: "scrubber-header" }, [stepReadout, changeHint]),
    el("div", { class: "scrubber-wrap" }, [scrubber, tickTrack]),
    el("div", { class: "transport-row" }, [transportButtons, speedGroup]),
  ]);

  // Step inspector: reasoning + action (left), progress key/value table (right)
  const actionEl = el("span", { class: "action-key", "data-testid": "step-action" });
  const diffBadge = el("span", { class: "pill pill-success hidden", "data-testid": "progress-changed-badge" });
  const reasoningEl = el("div", { class: "trace", "data-testid": "step-reasoning" });
  const traceNote = traceSummary(bundle.run.agent);

  const reasoningPanel = el("section", { class: "panel", "aria-label": "Agent decision" }, [
    el("div", { class: "panel-head" }, [el("h2", { class: "panel-title" }, ["Action & Reasoning"])]),
    el("div", { class: "action-row" }, [actionEl, diffBadge]),
    reasoningEl,
    ...(traceNote ? [el("p", { class: "trace-note" }, [`${architectureLabel(bundle.run.agent)}: ${traceNote}`])] : []),
  ]);

  const progressTbody = el("tbody", { "data-testid": "progress-table-body" });
  const progressPanel = el("section", { class: "panel", "aria-label": "Progress after step" }, [
    el("div", { class: "panel-head" }, [el("h2", { class: "panel-title" }, ["Progress After Step"])]),
    el("table", { class: "progress-table" }, [progressTbody]),
  ]);

  const inspectorGrid = el("div", { class: "inspector-grid" }, [reasoningPanel, progressPanel]);

  const shortcutsBar = el("footer", { class: "shortcuts-bar" }, [
    el("span", {}, [el("kbd", {}, ["Space"]), "Play / Pause"]),
    el("span", {}, [el("kbd", {}, ["←"]), el("kbd", {}, ["→"]), "Step"]),
    el("span", {}, [el("kbd", {}, ["["]), el("kbd", {}, ["]"]), "Skip progress"]),
    el("span", {}, [el("kbd", {}, ["Home"]), el("kbd", {}, ["End"]), "Start / End"]),
  ]);

  shell.append(stageCard, controlsCard, inspectorGrid, shortcutsBar);

  // Playback & frame state
  let currentIndex = parseStepParam(window.location.search, maxIndex);
  let playing = false;
  let speed: (typeof SPEEDS)[number] = 1;
  let timerId: number | null = null;
  let renderToken = 0;

  const frameStatus = new Map<string, FrameStatus>();
  let lastGoodFrame: { url: string; stepIndex: number } | null = null;

  function frameUrlFor(index: number): string | null {
    const rel = bundle.steps[index]?.frame;
    if (!rel) return null;
    return `${baseUrl}/${rel}`;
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
      frameImg.src = lastGoodFrame.url;
      frameImg.classList.remove("hidden");
      placeholder.classList.add("hidden");
      setMarker(lastGoodFrame.stepIndex);
      return;
    }

    // Search backwards for the nearest earlier step with a loadable frame
    const tryEarlier = (candidate: number): void => {
      if (token !== renderToken) return;
      if (candidate < 0) {
        if (lastGoodFrame) {
          frameImg.src = lastGoodFrame.url;
          frameImg.classList.remove("hidden");
          placeholder.classList.add("hidden");
          setMarker(lastGoodFrame.stepIndex);
        } else {
          frameImg.classList.add("hidden");
          placeholder.textContent = `Frame unavailable for step ${stepIndex}`;
          placeholder.classList.remove("hidden");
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
        lastGoodFrame = { url, stepIndex: candidate };
        frameImg.src = url;
        frameImg.classList.remove("hidden");
        placeholder.classList.add("hidden");
        setMarker(candidate);
        return;
      }
      const probe = new Image();
      probe.onload = () => {
        frameStatus.set(url, "ok");
        if (token !== renderToken) return;
        lastGoodFrame = { url, stepIndex: candidate };
        frameImg.src = url;
        frameImg.classList.remove("hidden");
        placeholder.classList.add("hidden");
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

    const statusNow = frameStatus.get(url);
    if (statusNow === "ok") {
      frameImg.src = url;
      frameImg.alt = `Game frame after step ${index}`;
      frameImg.classList.remove("hidden");
      placeholder.classList.add("hidden");
      missingMarker.classList.add("hidden");
      lastGoodFrame = { url, stepIndex: index };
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
      frameImg.src = url;
      frameImg.alt = `Game frame after step ${index}`;
      frameImg.classList.remove("hidden");
      placeholder.classList.add("hidden");
      missingMarker.classList.add("hidden");
      lastGoodFrame = { url, stepIndex: index };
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

    stageHud.textContent = step.frame ? `${step.frame}` : "no frame";

    // Action & diff pills
    if (step.action) {
      actionEl.textContent = step.action;
      actionEl.classList.remove("action-key-invalid");
    } else {
      actionEl.textContent = "INVALID";
      actionEl.classList.add("action-key-invalid");
    }

    const changedKeys = diffProgressKeys(prevStep ? prevStep.progress : null, step.progress);
    if (hasProgressChangedAt(bundle.steps, currentIndex)) {
      diffBadge.textContent = `Δ ${Array.from(changedKeys).join(", ")}`;
      diffBadge.classList.remove("hidden");
    } else {
      diffBadge.classList.add("hidden");
    }

    // Reasoning
    const trace = parseTrace(bundle.run.agent, step.reasoning ?? "");
    if (trace.length > 0) {
      reasoningEl.replaceChildren(
        ...trace.map((entry) =>
          el("div", { class: "trace-entry", "data-trace-type": entry.type }, [
            el("h3", { class: "trace-label" }, [entry.label]),
            el("p", { class: "reasoning-text" }, [entry.text]),
          ]),
        ),
      );
    } else {
      reasoningEl.replaceChildren(el("p", { class: "reasoning-text reasoning-empty" }, [emptyTraceText(bundle.run.agent)]));
    }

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
          valueCell.append(el("span", { class: "delta-prev" }, [`${formatValue(prevStep.progress[key])} →`]));
        }
        valueCell.append(document.createTextNode(formatValue(value)));
        progressTbody.append(
          el("tr", { class: isChanged ? "progress-row-changed" : "", "data-progress-key": key }, [
            el("th", { scope: "row" }, [key]),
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
    btnPlay.textContent = "▶ Play";
  }

  function startPlayback(): void {
    if (currentIndex >= maxIndex) {
      renderStep(0);
    }
    playing = true;
    btnPlay.textContent = "⏸ Pause";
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
