// Names and trace labels per player architecture. The bundle's `reasoning` string is either the
// agent's thought or its trace events as "[type] text / [type] text" (docs/replay-format.md).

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
