// Names and trace labels per player architecture. The bundle's `reasoning` string is either the
// agent's thought or its trace events as "[type] text / [type] text" (docs/replay-format.md).

import type { ReplayRun, ReplayStep } from "./replay";

interface Architecture {
  label: string;
  /** What this architecture's trace holds, shown above the reasoning. */
  trace: string;
  /** Shown when a step has no reasoning. */
  empty?: string;
  /** Labels for the event types whose meaning is specific to this architecture. */
  events?: Record<string, string>;
}

const ARCHITECTURES: Record<string, Architecture> = {
  direct: {
    label: "Direct policy",
    trace: "One pass from the current snapshot to one action.",
    empty: "No trace: this player is asked for the action alone.",
  },
  direct_frame: {
    label: "Direct policy (screen only)",
    trace: "One pass from the current screen to one action. The player never sees the game's state.",
    empty: "No trace: this player is asked for the action alone.",
  },
  react: {
    label: "ReAct",
    trace: "The thought written before each action.",
  },
  reflexion: {
    label: "Reflexion",
    trace: "The thought written before each action, with reflections on earlier failures in context.",
  },
  voyager: {
    label: "Voyager",
    trace: "Curriculum tasks, the skill programs written for them, and self-verification.",
    events: {
      task: "Curriculum task",
      task_completed: "Task completed",
      task_failed: "Task failed",
      program: "Skill program",
      program_end: "Program error",
      critic: "Self-verification",
    },
  },
  crystal_harness: {
    label: "Crystal harness",
    trace: "The planner's tool calls, the battle and menu specialists, and how each tool ended.",
    events: {
      plan: "Planner",
      plan_check: "Plan step check",
      plan_selector: "Plan selector",
      battle: "Battle specialist",
      menu: "Menu specialist",
      intention_changed: "Intention changed",
      busy: "Waiting for input",
    },
  },
  continual: {
    label: "Continual Harness",
    trace: "The model's turns, and each Refiner pass over the agent's own harness.",
    events: {
      plan: "Model turn",
      refine: "Refiner pass",
      refine_refused: "Refiner pass refused",
      refine_skipped: "Refiner pass skipped",
    },
  },
};

const SHARED_EVENTS: Record<string, string> = {
  tool_end: "Tool result",
  tools_offered: "Tools offered",
  invalid_tool_call: "Invalid tool call",
  gave_up: "Gave up",
};

export const ARCHITECTURE_ORDER = Object.keys(ARCHITECTURES);

export interface TraceEntry {
  type: string;
  label: string;
  text: string;
  /** Skill source, shown as code. */
  code?: boolean;
}

function humanize(name: string): string {
  const words = name.replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function architectureLabel(agent: string): string {
  return ARCHITECTURES[agent]?.label ?? humanize(agent);
}

export function traceSummary(agent: string): string | null {
  return ARCHITECTURES[agent]?.trace ?? null;
}

export function emptyTraceText(agent: string): string {
  return ARCHITECTURES[agent]?.empty ?? "(no reasoning recorded for this step)";
}

/** Split a step's reasoning into labelled parts. The text of each part is verbatim. */
export function parseTrace(agent: string, reasoning: string): TraceEntry[] {
  if (reasoning.trim().length === 0) return [];
  if (!/^\[[a-z_]+\] /.test(reasoning)) {
    return [{ type: "thought", label: "Thought", text: reasoning }];
  }
  return reasoning.split(/ \/ (?=\[[a-z_]+\] )/).map((part) => {
    const end = part.indexOf("] ");
    const type = part.slice(1, end);
    const label = ARCHITECTURES[agent]?.events?.[type] ?? SHARED_EVENTS[type] ?? humanize(type);
    return { type, label, text: part.slice(end + 2) };
  });
}

/** The skill programs a step wrote or was running, and the library skills they call. */
export function programEntries(run: ReplayRun, step: ReplayStep): TraceEntry[] {
  const running = step.program_running;
  const indices = new Set(step.programs_written ?? []);
  if (running !== undefined) indices.add(running);
  return [...indices].flatMap((index) => {
    const program = run.programs?.[index];
    if (!program) return [];
    const state = program.error ? "rejected" : index === running ? "running" : "written";
    const name = program.name ? ` · ${program.name}` : "";
    const source = [...Object.values(program.definitions ?? {}), program.source ?? ""].filter(Boolean).join("\n\n");
    const entries: TraceEntry[] = [];
    if (source) {
      entries.push({ type: "program_source", label: `Skill source${name} · attempt ${program.attempt} · ${state}`, text: source, code: true });
    }
    for (const [called, text] of Object.entries(program.calls ?? {})) {
      entries.push({ type: "library_skill", label: `Library skill · ${called}`, text, code: true });
    }
    return entries;
  });
}

/** The reflections a step had in context, and on the last step the one written after the trial. */
export function reflectionEntries(run: ReplayRun, step: ReplayStep, isLast: boolean): TraceEntry[] {
  if (!step.reflections) return [];
  if (run.reflections_enabled === false) {
    return [{ type: "reflection", label: "Reflections", text: "Off in this run." }];
  }
  const entries: TraceEntry[] = step.reflections.map((id) => {
    const reflection = run.reflections?.find((item) => item.id === id);
    if (!reflection) return { type: "reflection", label: `Reflection ${id} in context`, text: "(text not in the run log)" };
    const label = `Reflection ${id} in context · after trial ${reflection.written_after_trial}, ${reflection.failure}`;
    return { type: "reflection", label, text: reflection.text };
  });
  if (entries.length === 0) entries.push({ type: "reflection", label: "Reflections", text: "None in context." });
  if (isLast) {
    for (const reflection of run.reflections ?? []) {
      if (reflection.written_after_trial !== run.trial) continue;
      const label = `Reflection ${reflection.id} written after this trial · ${reflection.failure}`;
      entries.push({ type: "reflection_written", label, text: reflection.text });
    }
  }
  return entries;
}
