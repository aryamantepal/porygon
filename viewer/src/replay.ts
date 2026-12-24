export interface ReplayOutcome {
  success?: boolean;
  reason?: string;
  steps?: number;
  decisions?: number;
  invalid_decisions?: number;
  model_calls?: number;
  prompt_tokens?: number;
  completion_tokens?: number;
  wall_seconds?: number;
  frames?: number;
  final_progress?: Record<string, unknown>;
  levels_reached?: number;
  levels?: unknown[];
  [key: string]: unknown;
}

/** A reflection Reflexion wrote after a failed trial. */
export interface ReplayReflection {
  id: string;
  written_after_trial: number;
  failure: string;
  text: string;
}

/** A skill program Voyager wrote. One with an `error` was rejected and never ran. */
export interface ReplayProgram {
  source: string | null;
  attempt: number;
  name?: string;
  definitions?: Record<string, string>;
  calls?: Record<string, string>;
  error?: string;
}

export interface ReplayRun {
  game: string;
  agent: string;
  model: string | null;
  config_hash: string;
  trial: number;
  outcome: ReplayOutcome;
  task_id?: string;
  goal?: string;
  reflections?: ReplayReflection[];
  reflections_enabled?: boolean;
  programs?: ReplayProgram[];
}

export interface ReplayStep {
  i: number;
  frame: string | null;
  action: string | null;
  reasoning: string;
  progress: Record<string, unknown>;
  /** Ids into `run.reflections`. */
  reflections?: string[];
  /** Indices into `run.programs`. */
  programs_written?: number[];
  program_running?: number;
}

export interface ReplayBundle {
  format: string;
  version: number;
  run: ReplayRun;
  steps: ReplayStep[];
}

export interface RunMetrics {
  steps?: number;
  model_calls?: number;
  prompt_tokens?: number;
  completion_tokens?: number;
  levels_reached?: number;
  levels_total?: number;
}

/** One bundle in public/replays/index.json; `npm run replay-index` copies the metrics from its replay.json. */
export interface ReplayIndexEntry extends RunMetrics {
  name: string;
  title?: string;
  summary?: string;
  game?: string;
  agent?: string;
  model?: string | null;
  success?: boolean;
  goal?: string;
}

export function outcomeMetrics(outcome: ReplayOutcome): RunMetrics {
  return { ...outcome, levels_total: outcome.levels?.length };
}

/** `[key, label, value]` for each metric the run recorded. */
export function metricRows(metrics: RunMetrics): [string, string, string][] {
  const rows: [string, string, string][] = [];
  const count = (key: string, label: string, value: number | undefined): void => {
    if (typeof value === "number") rows.push([key, label, value.toLocaleString("en-US")]);
  };
  count("steps", "Steps", metrics.steps);
  count("model_calls", "Model calls", metrics.model_calls);
  if (typeof metrics.prompt_tokens === "number" && typeof metrics.completion_tokens === "number") {
    count("tokens", "Tokens", metrics.prompt_tokens + metrics.completion_tokens);
  }
  if (typeof metrics.levels_reached === "number") {
    const total = metrics.levels_total;
    rows.push(["levels_reached", "Levels", total ? `${metrics.levels_reached} / ${total}` : String(metrics.levels_reached)]);
  }
  return rows;
}

export function stableEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (a === null || b === null || typeof a !== "object" || typeof b !== "object") {
    return false;
  }
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i += 1) {
      if (!stableEqual(a[i], b[i])) return false;
    }
    return true;
  }
  const objA = a as Record<string, unknown>;
  const objB = b as Record<string, unknown>;
  const keysA = Object.keys(objA);
  const keysB = Object.keys(objB);
  if (keysA.length !== keysB.length) return false;
  for (const key of keysA) {
    if (!Object.prototype.hasOwnProperty.call(objB, key)) return false;
    if (!stableEqual(objA[key], objB[key])) return false;
  }
  return true;
}

export function hasProgressChangedAt(steps: readonly ReplayStep[], index: number): boolean {
  if (index <= 0 || index >= steps.length) return false;
  return !stableEqual(steps[index].progress, steps[index - 1].progress);
}

export function computeProgressChangeIndices(steps: readonly ReplayStep[]): number[] {
  const indices: number[] = [];
  for (let i = 1; i < steps.length; i += 1) {
    if (hasProgressChangedAt(steps, i)) {
      indices.push(i);
    }
  }
  return indices;
}

export function findNextProgressChange(steps: readonly ReplayStep[], current: number): number {
  for (let i = current + 1; i < steps.length; i += 1) {
    if (hasProgressChangedAt(steps, i)) {
      return i;
    }
  }
  return current;
}

export function findPrevProgressChange(steps: readonly ReplayStep[], current: number): number {
  for (let i = current - 1; i >= 0; i -= 1) {
    if (i === 0 || hasProgressChangedAt(steps, i)) {
      return i;
    }
  }
  return current;
}

export function diffProgressKeys(
  prev: Record<string, unknown> | null,
  curr: Record<string, unknown>,
): Set<string> {
  const changed = new Set<string>();
  if (!prev) return changed;
  const allKeys = new Set([...Object.keys(prev), ...Object.keys(curr)]);
  for (const key of allKeys) {
    if (!stableEqual(prev[key], curr[key])) {
      changed.add(key);
    }
  }
  return changed;
}

export function parseStepParam(search: string, maxIndex: number): number {
  if (maxIndex <= 0) return 0;
  const params = new URLSearchParams(search);
  const raw = params.get("step");
  if (raw === null || !/^\d+$/.test(raw.trim())) return 0;
  const parsed = Number.parseInt(raw.trim(), 10);
  if (!Number.isFinite(parsed) || parsed < 0) return 0;
  return Math.min(parsed, maxIndex);
}

export function syncStepUrl(stepIndex: number): void {
  const url = new URL(window.location.href);
  if (url.searchParams.get("step") === String(stepIndex)) return;
  url.searchParams.set("step", String(stepIndex));
  window.history.replaceState(null, "", url.pathname + url.search + url.hash);
}

export function formatValue(value: unknown): string {
  if (value === null || value === undefined) return "null";
  if (typeof value === "string") return value;
  if (typeof value === "boolean" || typeof value === "number") return String(value);
  return JSON.stringify(value);
}

export function parseBundle(data: unknown): ReplayBundle {
  if (!data || typeof data !== "object") {
    throw new Error("Invalid replay.json: expected a JSON object.");
  }
  const obj = data as Record<string, unknown>;
  if (obj.format !== "porygon-replay") {
    throw new Error(`Unsupported replay format: ${String(obj.format)}`);
  }
  if (obj.version !== 1) {
    throw new Error(`Unsupported replay version: ${String(obj.version)} (expected 1)`);
  }
  if (!Array.isArray(obj.steps)) {
    throw new Error("Invalid replay.json: missing steps array.");
  }
  return obj as unknown as ReplayBundle;
}

export function parseIndex(data: unknown): ReplayIndexEntry[] {
  if (Array.isArray(data)) {
    return data as ReplayIndexEntry[];
  }
  if (data && typeof data === "object" && Array.isArray((data as { replays?: unknown }).replays)) {
    return (data as { replays: ReplayIndexEntry[] }).replays;
  }
  return [];
}
