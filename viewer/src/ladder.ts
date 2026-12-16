const COUNT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];

export function countWord(n: number): string {
  return COUNT_WORDS[n] ?? String(n);
}

export interface LadderRung {
  number: number;
  total: number;
  text: string;
  met: boolean;
  /** Cumulative presses at the end of this level, as the outcome recorded them. */
  metStep: number;
  /** Step index to open the still on, before a fade is skipped. */
  stillIndex: number;
}

function goalTexts(goal: string | undefined, count: number): string[] | null {
  if (!goal) return null;
  const parts = goal.split(" -> ").map((part) => part.trim()).filter((part) => part.length > 0);
  return parts.length === count ? parts : null;
}

function taskText(id: unknown): string {
  if (typeof id !== "string" || id.length === 0) return "Level";
  const words = id.replace(/[-_]/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/**
 * One rung per recorded level. `metStep` is the running sum of each level's `steps`
 * (presses spent on that level). The still starts at that step, clamped to the last
 * recorded step — the first-badge run records 6,645 presses and its last frame is step 6,644.
 */
export function ladderRungs(goal: string | undefined, levels: unknown[] | undefined, stepCount: number): LadderRung[] {
  if (!Array.isArray(levels) || levels.length === 0 || stepCount <= 0) return [];
  const texts = goalTexts(goal, levels.length);
  let cumulative = 0;
  return levels.map((raw, index) => {
    const row = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
    const spent = typeof row.steps === "number" && Number.isFinite(row.steps) ? row.steps : 0;
    cumulative += spent;
    const metStep = cumulative;
    const stillIndex = Math.min(Math.max(metStep, 0), stepCount - 1);
    return {
      number: index + 1,
      total: levels.length,
      text: texts?.[index] ?? taskText(row.task_id),
      met: row.met === true,
      metStep,
      stillIndex,
    };
  });
}

export function levelNumber(n: number, total: number): string {
  const width = Math.max(2, String(total).length);
  return `${String(n).padStart(width, "0")} / ${String(total).padStart(width, "0")}`;
}

export function rungNote(rung: LadderRung, stillStep: number): string {
  const at = rung.metStep.toLocaleString("en-US");
  if (!rung.met) {
    return rung.metStep > 0 ? `not met · stopped at step ${at}` : "not met";
  }
  const base = `level met at step ${at}`;
  if (stillStep !== rung.metStep) {
    return `${base} · still from step ${stillStep.toLocaleString("en-US")}`;
  }
  return base;
}
