"""The harness from "Teaching a Local LLM to Play Pokémon Crystal" (playtesting.dev), rebuilt game-agnostically.

One decision at a time. Each `decide` call routes on the snapshot's context:

    battle    -> battle specialist (code rules out illegal options, model picks);
                 the planner instead, when no move with uses left does damage
    dialogue  -> read it into the journal as leads, then dismiss it
    menu      -> model picks an option; code moves the cursor (a menu that comes
                 back after a choice here takes its exit option, no model call)
    learn_move -> in a battle or a menu, the model says which move to forget or
                 skips the new one; code answers the prompt across its screens
    busy      -> wait (no model call); back out with cancel if it lasts
    otherwise -> planner picks a tool; code runs it press by press

A running tool keeps returning presses until it finishes, fails, or the game
changes context. Then the next decision is routed again. The stuck ladder
watches planner decisions and escalates when the same situation repeats.

The intention is the planner's own words, so it can outlive the errand it names
(walking back to the shop for a parcel already delivered). When the snapshot's
`events`, progress the game records in its memory, gain one, the intention is
dropped and the next planner prompt says which events are new.

Code handlers can loop with no planner decision at all (a shop clerk's "anything
else?" confirmed, the screen it opens backed out of, again and again), and the
ladder never sees that. `HandlerCycles` watches their presses: when one (screen,
key) pair keeps coming back, the next decision goes to the planner whatever the
context, the planner is told what the handlers kept pressing, and the ladder
counts it as one more visit to that situation. Ours, not the write-up's.

What comes from the write-up and what is ours: the component list, the routing
order, the battle invariants, the backbone-plus-notes knowledge graph, the
factual end-of-run summary, and the ladder's rungs are from the write-up. It
publishes no prompts, schemas, or thresholds, so those are ours. Its operator
console and chat inbox are not built yet.

Two switches, off by default, change how the planner's memory is retrieved
(math and deviations in `agents/retrieval.py`):

- utility_retrieval (MemRL, Zhang et al. 2026, arXiv:2601.03192): the notes and
  lessons the agent attached to knowledge nodes are retrieved in two phases. Phase 1
  is the words each shares with the planner's query (goal, intention, situation) and
  its node; phase 2 ranks the top `utility_candidates` by a learned Q, and at most
  `notes_shown` are shown. The reward comes from the navigator, not the model: when a
  planner decision starts a tool, the notes shown in that prompt get r = 1 if the tool
  ends "done" and r = 0 if it ends "failed" (including a call that failed to start).
  A tool the game interrupted (a battle began) is not scored, and neither is a `note`
  call, which is no tool run. A tool that is "done" may still not have moved the game
  toward the goal, so this is a weaker signal than progress read from the game, which
  an agent cannot call. Backbone nodes, edges, and recipes are not scored.
- memory_decay (MemoryBank, Zhong et al. 2023, arXiv:2305.10250): a note's retention
  is `exp(-t / S)`, t the decisions since it was written or last shown, S its strength
  (multiplied by `growth` each showing); below `decay_threshold` it is not shown, and a
  node's full note list drops a forgotten note before the oldest. The journal's leads
  decay the same way within a trial. Both log a `retrieval` event with every candidate's
  similarity, utility, retention, and score, and a `utility_update` event per reward.
  `knowledge_path` saves the Q and strength of each note only while a switch is on.

Two more switches, off by default (`agents/harness/plan.py` has the pieces):

- plan (AdaPlanner, Sun et al. 2023, arXiv:2305.16653): the planner may reply with up to 5
  steps, each a tool call and an `expect` over snapshot fields (map, context, position,
  facing). Code runs them in order and checks each `expect` against the adapter's state
  when the step's tool ends, never against the model's claim. A step that fails its
  tool or its check is an in-plan failure. A step the game interrupts (a battle began)
  runs again afterward, up to twice, and then counts as failed.
- explain_replan (DEPS, Wang et al. 2023, arXiv:2302.01560; works without `plan`): on a
  failed tool or a failed check, one model call gets the plan so far, the failed step, the
  tool result, and the state before, after, and the change between. It returns a short
  explanation and a fix: the steps replacing the failed one and all after it (in-plan
  refinement), or a fresh plan, or one tool when `plan` is off (out-of-plan refinement). The
  explanation goes in the journal and the next planner prompt. At `max_replans` calls in
  one stuck-ladder signature the plan is dropped and the ladder takes over.

Deviations from the papers. Both repositories were read as data. DEPS has no LICENSE file,
so nothing of it is copied; AdaPlanner is MIT, but its prompts write Python programs, so
nothing of it is copied either. All prompts here are ours. DEPS's selector is a learned
model that ranks candidate plans by estimated steps to finish; that is out of scope. Here
the selector only drops a leading step identical to a call that already failed in this
exact situation (the stuck ladder's record). DEPS describes with a model and AdaPlanner
asserts in generated code; here code builds the description and the model only explains
and fixes. AdaPlanner's skill discovery (remembering successful plans) is not built.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agents.common import first_json_object, render_observation
from agents.examples import Examples
from agents.harness import battle as battle_rules
from agents.harness import plan as planning
from agents.harness import prompts, tools
from agents.harness.memory import Journal, KnowledgeGraph
from agents.harness.specialists import Handled, Specialists
from agents.harness.stuck import RUNGS, Attempt, HandlerCycles, StuckLadder, signature
from agents.controls import Control, option_choices, planner_choices
from agents.models import ChatModel, Message, ModelCall
from agents.protocol import Decision, Review, TrialOutcome
from agents.retrieval import MemoryParams, Policy, Stats, trace_event
from environments.protocol import Action, Observation


@dataclass
class _Turn:
    calls: list[ModelCall] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    picks: int = 0  # decisions a no-model control made; they cost no model call but still count toward the per-decision cap


class CrystalHarness:
    name = "crystal_harness"

    def __init__(
        self,
        model: ChatModel,
        *,
        backbone: dict[str, Any] | None = None,
        knowledge_path: Path | None = None,
        summarize_dialogue: bool = True,
        stuck_ladder: bool = True,
        intention_ticks: int = 60,
        max_calls_per_decision: int = 8,
        busy_wait_limit: int = 6,
        examples: Examples | None = None,
        utility_retrieval: bool = False,
        memory_decay: bool = False,
        memory_params: MemoryParams | None = None,
        notes_shown: int = 6,
        plan: bool = False,
        explain_replan: bool = False,
        max_replans: int = 2,
        handler_cycle_limit: int = 3,
        planner_think: bool = False,
    ) -> None:
        self.model = model
        self.control = model if isinstance(model, Control) else None  # a no-model control (agents/controls.py) in the model's place
        if self.control and (plan or explain_replan or summarize_dialogue or planner_think):
            raise ValueError("a no-model control cannot summarize dialogue, plan, explain-and-replan, or think: those are model calls")
        self.planner_think = planner_think  # every planner call reasons first, not only at the deep_think rung
        self._example_replies = examples.tool_calls_text() if examples else ""
        self.utility_retrieval, self.memory_decay = utility_retrieval, memory_decay
        self.policy = Policy(utility=utility_retrieval, decay=memory_decay, params=memory_params)
        self.notes_shown = notes_shown
        self.plan, self.explain_replan, self.max_replans = plan, explain_replan, max_replans
        self.knowledge = KnowledgeGraph(backbone, knowledge_path, self.policy)
        self._clock = self.knowledge.clock  # decisions over the player's life: the time memory_decay counts in
        self.summarize_dialogue = summarize_dialogue
        self.stuck_ladder = stuck_ladder
        self.intention_ticks = intention_ticks
        self.max_calls_per_decision = max_calls_per_decision
        self.busy_wait_limit = busy_wait_limit
        self.handler_cycle_limit = handler_cycle_limit  # 0 turns the hand-back off
        self._specialists = Specialists(model, busy_wait_limit=busy_wait_limit, control=self.control)
        self._trial = -1
        self._reset_trial("")

    def mechanisms(self) -> dict[str, bool]:
        return {
            "navigator": True,
            "battle_specialist": True,
            "dialogue_summaries": self.summarize_dialogue,
            "stuck_ladder": self.stuck_ladder,
            "knowledge_graph": True,
            "few_shot": bool(self._example_replies),
            "thinking": self.planner_think,
            "utility_retrieval": self.utility_retrieval,
            "memory_decay": self.memory_decay,
            "plan": self.plan,
            "explain_replan": self.explain_replan,
            "handler_cycle_handback": self.handler_cycle_limit > 0,
        }

    def _reset_trial(self, goal: str) -> None:
        self._goal = goal
        self._journal = Journal(policy=self.policy)
        self._shown_notes: tuple[str, ...] = ()  # the notes in the last planner prompt
        self._chosen_notes: tuple[str, ...] = ()  # the notes in the prompt that chose the running planner tool
        self._ladder = StuckLadder()
        self._cycles = HandlerCycles(self.handler_cycle_limit)
        self._handback: dict[str, Any] | None = None  # a handler cycle waiting for the planner to act
        self._cycle_screen = ""  # the last text, menu, or screen a handler pressed on since the planner acted
        self._menu_choices: set[tuple] = set()  # menus answered with a non-exit option since the planner acted
        self._events: dict[str, bool] | None = None  # the snapshot's `events` as last seen; None before the first
        self._new_events: tuple[list[str], str] | None = None  # (events just turned true, the intention they outdated)
        self._running: tools.ToolRun | None = None
        self._advanced: Action | tools.ToolEnd | None = None  # what `_running` answered to the observation a checkpoint was taken at, until `decide` uses it
        self._intention = ""
        self._intention_age = 0
        self._bad_reply: str | None = None
        self._battle_goal = "defeat"
        self._kept_option: str | None = None  # the planner's pick for a fight with no damaging move left, repeated until it runs out
        self._tick = 0
        self._plan_run: planning.PlanRun | None = None
        self._bad_plan: tuple[list[str], str] | None = None  # (problems, reply) of the last rejected plan
        self._replans: Counter[str] = Counter()  # explain-and-replan calls per stuck-ladder signature
        self._legal: Sequence[Action] = ()
        self._summarized: set[str] = set()
        self._specialists.reset()
        self._stats = {"tools": 0, "tool_failures": 0, "maps": set(), "dialogues": 0, "help_requests": 0, "plans": 0, "plan_failures": 0, "replans": 0, "handler_cycles": 0}

    def start_trial(self, goal: str) -> None:
        self._trial += 1
        self._reset_trial(goal)

    def next_goal(self, goal: str) -> None:
        """A chain's next level: the journal, notes, and stuck ladder stay; the running tool, plan, and intention belonged to the old goal."""
        self._goal = goal
        self._running = self._advanced = None
        self._plan_run = None
        self._intention = ""
        self._intention_age = 0

    def end_trial(self, outcome: TrialOutcome) -> Review:
        stats = self._stats
        summary = (
            f"Trial {self._trial}: {outcome.reason} after {outcome.steps} steps. "
            f"Tools run: {stats['tools']}, failed: {stats['tool_failures']}. "
            f"Maps seen: {', '.join(sorted(map(str, stats['maps']))) or 'none'}. "
            f"Dialogues read: {stats['dialogues']}. Help requests: {stats['help_requests']}."
        )
        if stats["handler_cycles"]:
            summary += f" Handler cycles handed to the planner: {stats['handler_cycles']}."
        if self.plan or self.explain_replan:
            summary += f" Plans made: {stats['plans']}, steps failed: {stats['plan_failures']}. Explain-and-replan calls: {stats['replans']}."
        self.knowledge.add_run(summary)
        return Review(trace={"summary": summary, "journal": self._journal.entries})

    def checkpoint(self, observation: Observation | None = None) -> dict[str, Any] | None:
        """All the per-trial state the next `decide` depends on, as JSON data for `restore`, or None when it cannot be saved now.

        A running tool is a generator and is never saved. `decide` clears `_running` only on the press after a tool's last
        one, when the tool's generator sees the observation that followed it, so after every press a tool is still
        "running". Given the observation the next `decide` will get, this advances that generator now and keeps its answer
        for `decide` (`_advanced`), which is what `decide` would have asked it first, so play is unchanged. A tool that
        answers with another press is mid-run: None, and the runner keeps its previous checkpoint. One that ended is saved as
        its finished record (what `decide` still has to book about it), with no generator.

        A resume therefore goes back to the end of the last tool that finished. It loses the presses of the tool that was
        running (a tool stops at about MAX_TOOL_PRESSES, with the dialogue-closing presses a walk may add on top) and the
        model calls that chose it, at most `max_calls_per_decision`.

        Raises ValueError for a setup it cannot save: a subclass, a no-model control, `plan`, `explain_replan` (a plan run
        holds running tools too), and `knowledge_path` (a file shared between runs).
        The dict shares its lists and dicts with the player, so serialise it before the player decides again.
        """
        self._check_checkpointable()
        running = self._running
        if running is not None:
            if self._advanced is None and observation is not None:
                self._advanced = running.advance(observation)
            if not isinstance(self._advanced, tools.ToolEnd):
                return None
        stats = self._stats
        return {
            "trial": self._trial,
            "clock": self._clock,
            "goal": self._goal,
            "tick": self._tick,
            "journal": {"entries": self._journal.entries, "stats": [_stats_of(self._journal._stats.get(id(entry))) for entry in self._journal.entries]},
            "knowledge": {"data": self.knowledge.data, "stats": {key: asdict(value) for key, value in self.knowledge.stats.items()}},
            "shown_notes": list(self._shown_notes),
            "chosen_notes": list(self._chosen_notes),
            "ladder": {"seen": dict(self._ladder.seen), "rung": self._ladder.rung, "failures": [asdict(attempt) for attempt in self._ladder.failures]},
            "cycles": {
                "last": self._cycles._last,
                "seen": [list(pair) for pair in self._cycles._seen],
                "revisits": [[*pair, count] for pair, count in self._cycles._revisits.items()],
            },
            "handback": self._handback,
            "cycle_screen": self._cycle_screen,
            "menu_choices": [[map_, position, list(options)] for map_, position, options in sorted(self._menu_choices, key=repr)],
            "events": self._events,
            "new_events": None if self._new_events is None else list(self._new_events),
            "running": None if running is None else _running_to_json(running, self._advanced),
            "intention": self._intention,
            "intention_age": self._intention_age,
            "bad_reply": self._bad_reply,
            "battle_goal": self._battle_goal,
            "kept_option": self._kept_option,
            "bad_plan": None if self._bad_plan is None else list(self._bad_plan),
            "replans": dict(self._replans),
            "summarized": sorted(self._summarized),
            "busy_streak": self._specialists._busy_streak,
            "stats": {**stats, "maps": sorted(stats["maps"], key=repr)},
        }

    def restore(self, saved: dict[str, Any]) -> None:
        """Put what `checkpoint` returned in a fresh player built from the same config (the runner checks the config)."""
        self._check_checkpointable()
        self._reset_trial(saved["goal"])
        self._trial, self._clock, self._tick = saved["trial"], saved["clock"], saved["tick"]
        self.knowledge.clock = self._clock
        self._journal.entries = saved["journal"]["entries"]
        for entry, stats in zip(self._journal.entries, saved["journal"]["stats"], strict=True):
            if stats is not None:
                self._journal._stats[id(entry)] = Stats(**stats)
        self.knowledge.data = saved["knowledge"]["data"]
        self.knowledge.stats = {key: Stats(**value) for key, value in saved["knowledge"]["stats"].items()}
        self._shown_notes, self._chosen_notes = tuple(saved["shown_notes"]), tuple(saved["chosen_notes"])
        ladder = saved["ladder"]
        self._ladder.seen, self._ladder.rung = Counter(ladder["seen"]), ladder["rung"]
        self._ladder.failures = [Attempt(**attempt) for attempt in ladder["failures"]]
        cycles = saved["cycles"]
        self._cycles._last = None if cycles["last"] is None else tuple(cycles["last"])
        self._cycles._seen = {tuple(pair): None for pair in cycles["seen"]}
        self._cycles._revisits = Counter({(signature_, key): count for signature_, key, count in cycles["revisits"]})
        self._handback, self._cycle_screen = saved["handback"], saved["cycle_screen"]
        self._menu_choices = {(map_, position, tuple(options)) for map_, position, options in saved["menu_choices"]}
        self._events = saved["events"]
        self._new_events = None if saved["new_events"] is None else tuple(saved["new_events"])
        if saved["running"] is not None:
            self._running, self._advanced = _running_from_json(saved["running"])
        self._intention, self._intention_age = saved["intention"], saved["intention_age"]
        self._bad_reply, self._battle_goal, self._kept_option = saved["bad_reply"], saved["battle_goal"], saved["kept_option"]
        self._bad_plan = None if saved["bad_plan"] is None else tuple(saved["bad_plan"])
        self._replans = Counter(saved["replans"])
        self._summarized = set(saved["summarized"])
        self._specialists._busy_streak = saved["busy_streak"]
        self._stats = {**saved["stats"], "maps": set(saved["stats"]["maps"])}

    def _check_checkpointable(self) -> None:
        unsupported = [
            why
            for why, bad in (
                ("a subclass", type(self) is not CrystalHarness),
                ("a no-model control", self.control is not None),
                ("plan", self.plan),
                ("explain_replan", self.explain_replan),
                ("a knowledge_path", self.knowledge.path is not None),
            )
            if bad
        ]
        if unsupported:
            raise ValueError(f"the Crystal harness cannot be checkpointed with {', '.join(unsupported)}: its state would not be saved whole")

    # Routing

    def decide(self, observation: Observation, legal_actions: Sequence[Action]) -> Decision:
        self._tick += 1
        self._clock += 1
        self.knowledge.clock = self._clock
        state = observation.state
        self._legal = legal_actions
        keys = tools.controls(state, {action.key for action in legal_actions})
        turn = _Turn()
        if state:
            self._stats["maps"].add(state.get("map"))
            self._watch_events(state, turn)
        while len(turn.calls) + turn.picks < self.max_calls_per_decision:
            if self._running is not None:
                running = self._running
                action = self._advance(observation, turn)
                if action is not None:
                    # one answer to a learn-move prompt crosses the same screens more than once, so only its first press counts
                    if running.handler != "planner" and (running.tool != "learn_move" or running.presses == 1):
                        self._watch_handler(state, running.handler, action.key, turn)
                    return Decision(action, self._trace(turn), tuple(turn.calls))
                continue
            context = (state or {}).get("context", "overworld")
            if context != "busy":
                self._specialists.reset_busy()
            if context != "battle":
                self._kept_option = None
            if self._handback is not None:
                self._plan(observation, keys, legal_actions, turn)
            elif tools.learn_move_prompt(state):
                self._use(self._specialists.learn_move(state, keys, self._goal), turn)
            elif context == "battle" and state.get("battle"):
                self._battle(observation, keys, legal_actions, turn)
            elif context == "dialogue":
                self._read_dialogue(state, keys, turn)
            elif context == "menu" and state.get("menu"):
                self._pick_menu(state, keys, turn)
            elif context == "busy":
                self._use(self._specialists.busy(state, keys), turn)
            else:
                self._plan(observation, keys, legal_actions, turn)
        turn.events.append({"type": "gave_up", "reason": f"{self.max_calls_per_decision} model calls without a press"})
        return Decision(None, self._trace(turn), tuple(turn.calls))

    def _start(self, handler: str, tool: str, args: dict, steps: tools.Step, state) -> None:
        self._running = tools.ToolRun(handler, tool, args, steps, state, chosen=handler == "planner")
        if handler == "planner":
            self._chosen_notes = self._shown_notes
            self._cycles.clear()
            self._handback = None
            self._cycle_screen = ""
            self._menu_choices.clear()

    def _watch_events(self, state, turn: _Turn) -> None:
        """When the game records new progress, the intention written before it is dropped (progress comes from game state)."""
        events = state.get("events")
        if not isinstance(events, dict):
            return
        new = [] if self._events is None else sorted(k for k, done in events.items() if done and not self._events.get(k))
        self._events = dict(events)
        if not new:
            return
        old = self._intention
        self._journal.add(self._tick, "game_event", f"the game now records: {', '.join(new)}")
        turn.events.append({"type": "game_events", "new": new, "dropped_intention": old})
        if self._new_events is not None:
            new = sorted(set(new) | set(self._new_events[0]))
            old = self._new_events[1] or old
        self._new_events = (new, old)
        self._intention, self._intention_age = "", 0

    def _watch_handler(self, state, handler: str, key: str, turn: _Turn) -> None:
        """Count a code handler's press; on a cycle, the next decision goes to the planner."""
        if self.handler_cycle_limit <= 0 or self._handback is not None:
            return
        if not _screen_text(state).startswith("context"):
            self._cycle_screen = _screen_text(state)
        if not self._cycles.press(state, key):
            return
        keys = self._cycles.keys()
        self._handback = {"keys": keys, "laps": self.handler_cycle_limit, "screen": self._cycle_screen or _screen_text(state), "counted": False}
        self._cycles.clear()
        self._stats["handler_cycles"] += 1
        self._journal.add(self._tick, "handler_cycle", f"code handlers pressed {', '.join(keys)} in a cycle at {json.dumps(_situation(state))}")
        turn.events.append({"type": "handler_cycle", "handler": handler, "keys": keys, "laps": self.handler_cycle_limit, "situation": _situation(state)})

    def _use(self, handled: Handled, turn: _Turn) -> None:
        turn.calls.extend(handled.calls)
        turn.events.extend(handled.events)
        self._running = handled.run

    def _advance(self, observation: Observation, turn: _Turn) -> Action | None:
        running = self._running
        step = self._advanced if self._advanced is not None else running.advance(observation)
        self._advanced = None
        if not isinstance(step, tools.ToolEnd):
            return step
        outcome, result = step.outcome, step.result
        if self._already_true(running, outcome, result, observation.state):
            outcome = "done"
        self._running = None
        if running.handler == "planner" and outcome != "interrupted":
            self._credit_notes(self._chosen_notes, float(outcome == "done"), turn)
        turn.events.append({"type": "tool_end", "handler": running.handler, "tool": running.tool, "args": running.args, "outcome": outcome, "result": result, "presses": running.presses})
        if running.handler == "planner":
            self._stats["tools"] += 1
            self._journal.add(self._tick, "tool", f"{running.tool} {json.dumps(running.args)}: {outcome}, {result}")
            if outcome == "failed":
                self._stats["tool_failures"] += 1
                self._ladder.record_failure(running.start_state, running.tool, running.args, result)
            if self._plan_run is not None and self._plan_run.current is running:
                self._plan_step_ended(self._plan_run, outcome, result, running.start_state, observation.state, turn)
            elif outcome == "failed" and self.explain_replan:
                self._explain_and_replan(None, 0, running.tool, running.args, "the tool failed", result, running.start_state, observation.state, turn)
        return None

    def _already_true(self, running: tools.ToolRun, outcome: str, result: str, state) -> bool:
        """A plan step whose tool had nothing to do (a step the game interrupted, run again once the fight was over,
        is already where it was going) is done when its `expect` holds in the game."""
        run = self._plan_run
        if run is None or run.current is not running or outcome != "failed" or not result.startswith("nothing to do"):
            return False
        expect = run.steps[run.index].expect
        return bool(expect) and not planning.check_expect(expect, state)

    # Specialists

    def _battle(self, observation: Observation, keys, legal_actions, turn: _Turn) -> None:
        """The battle specialist's turn, or the planner's when no move with uses left does damage.

        Then there is no good move to pick, only a way out of the fight to settle on, and that is the planner's
        call. Its choice is repeated without asking again while it can still be chosen. A control or a running
        plan leaves the turn to the specialist, under the same rules.
        """
        state = observation.state
        battle = state["battle"]
        spent = battle_rules.spent(battle, self._battle_goal)
        if battle.get("options") and not spent:
            self._kept_option = None
        if spent and self.control is None and self._plan_run is None:
            allowed, removed = self._battle_options(battle)
            kept = next((option for option in allowed if option["id"] == self._kept_option), None)
            if kept is None and len(allowed) > 1:
                self._plan(observation, keys, legal_actions, turn)
                return
            if kept is not None:
                turn.events.append({"type": "battle", "goal": self._battle_goal, "allowed": [o["id"] for o in allowed], "removed": removed, "choice": kept["id"], "why": "the planner's choice, repeated until it runs out"})
                self._start("battle", "choose", {"option": kept["id"]}, battle_rules.option_steps(battle, kept, keys), state)
                return
        self._use(self._specialists.battle(state, keys, self._battle_goal, goal_text=self._goal), turn)

    def _read_dialogue(self, state, keys, turn: _Turn) -> None:
        text = (state.get("dialogue") or {}).get("text", "")
        if text and text not in self._summarized:
            self._summarized.add(text)
            self._stats["dialogues"] += 1
            self._journal.add(self._tick, "dialogue", text)
            if self.summarize_dialogue:
                call = self.model.chat([Message("user", prompts.DIALOGUE.format(text=text))], think=False)
                turn.calls.append(call)
                leads = [line[2:].strip() for line in call.output.splitlines() if line.startswith("- ")]
                for lead in leads:
                    self._journal.add(self._tick, "lead", lead)
                turn.events.append({"type": "dialogue", "text": text, "leads": leads})
            else:
                turn.events.append({"type": "dialogue", "text": text})
        self._use(self._specialists.dialogue(state, keys), turn)

    def _pick_menu(self, state, keys, turn: _Turn) -> None:
        menu = state["menu"]
        options = menu.get("options", [])
        exit_ = menu.get("exit")
        if not (isinstance(exit_, int) and not isinstance(exit_, bool) and 0 <= exit_ < len(options)):
            exit_ = None
        asked = (state.get("map"), json.dumps(state.get("position")), tuple(options))
        if exit_ is not None and asked in self._menu_choices:
            # The same menu came back at the same spot after a choice from it ("Is there anything else I can do?").
            # Choosing again is how the shop loop went round, so leave; the planner decides whether to come back.
            turn.events.append({"type": "menu", "prompt": menu.get("prompt", ""), "choice": exit_, "why": "this menu came back here after a choice from it; took its exit option"})
            self._start("menu", "choose", {"option": exit_}, self._choose(menu, exit_, keys), state)
            return
        if exit_ is not None and len(options) == 1:
            # a screen whose only option is the way out (a word editor): nothing to ask the model
            turn.events.append({"type": "menu", "prompt": menu.get("prompt", ""), "choice": exit_, "why": "the menu's only option is its exit; took it"})
            self._start("menu", "choose", {"option": exit_}, self._choose(menu, exit_, keys), state)
            return
        if self.control:
            index = self.control.pick(self._goal, option_choices(options)) if options else 0
            turn.events.append({"type": "menu", "prompt": menu.get("prompt", ""), "choice": index, "why": f"{self.control.name} control"})
            if exit_ is not None and index != exit_:
                self._menu_choices.add(asked)
            self._start("menu", "choose", {"option": index}, tools.pick_option(menu.get("cursor", 0), index, keys), state)
            return
        call = self.model.chat(
            [Message("user", prompts.MENU.format(prompt=menu.get("prompt", ""), options=json.dumps(options), intention=self._intention or self._goal))],
            think=False,
        )
        turn.calls.append(call)
        reply = first_json_object(call.output) or {}
        option = reply.get("option")
        index = option if isinstance(option, int) and not isinstance(option, bool) and 0 <= option < len(options) else 0
        turn.events.append({"type": "menu", "prompt": menu.get("prompt", ""), "choice": index, "why": reply.get("why", "reply was not usable; took the first option")})
        if exit_ is not None and index != exit_:
            self._menu_choices.add(asked)
        self._start("menu", "choose", {"option": index}, self._choose(menu, index, keys), state)

    @staticmethod
    def _choose(menu, index: int, keys) -> tools.Step:
        """The presses that choose `index`; the way out may be a sequence the adapter names (`exit_keys`) instead of a cursor walk."""
        exit_keys = menu.get("exit_keys")
        if index == menu.get("exit") and isinstance(exit_keys, list) and exit_keys and all(isinstance(key, str) for key in exit_keys):
            return tools.press_sequence(exit_keys)
        return tools.pick_option(menu.get("cursor", 0), index, keys)

    # Planner

    def _plan(self, observation: Observation, keys, legal_actions, turn: _Turn) -> None:
        if self._plan_run is not None:
            self._continue_plan(observation, keys, legal_actions, turn)
            return
        state = observation.state
        if self._handback is not None and not self._handback["counted"] and self.stuck_ladder:
            self._ladder.handler_cycle(state)
            self._handback["counted"] = True
        rung = self._ladder.observe(state) if self.stuck_ladder else 0
        if RUNGS[rung] == "ask_for_help":
            self._stats["help_requests"] += 1
            self._journal.add(self._tick, "help_request", f"stuck at {json.dumps(_situation(state))}")
            turn.events.append({"type": "help_requested", "situation": _situation(state)})
            self._ladder.help_requested(state)
            self._replans[signature(state)] = 0
            rung = 0
        names = _tool_names(state)
        tool_text = _tool_text(names, legal_actions)
        snapshot, images = render_observation(observation)
        system = prompts.PLANNER.format(tools=tool_text)
        if self._example_replies:
            system += "\n\n" + prompts.EXAMPLE_REPLIES.format(replies=self._example_replies)
        if self.plan:
            system += "\n\n" + prompts.PLAN_ADDENDUM.format(max_steps=planning.MAX_PLAN_STEPS, fields=", ".join(planning.EXPECT_FIELDS))
        if self.control:
            offered = planner_choices(state, [a.key for a in legal_actions], [n for n in names if n != "note"])
            call = None
            turn.picks += 1
            reply = dict(offered[self.control.pick(self._goal, [c for c, _ in offered])][1], why=f"{self.control.name} control")
        else:
            call = self.model.chat(
                [Message("system", system), Message("user", self._planner_input(snapshot, state, rung, turn), images)],
                think=self.planner_think or RUNGS[rung] == "deep_think",
            )
            turn.calls.append(call)
            reply = first_json_object(call.output)
        if self.plan and isinstance(reply, dict) and "plan" in reply:
            self._accept_plan(reply, call, names, rung, turn)
            return
        if not isinstance(reply, dict) or reply.get("tool") not in names or not isinstance(reply.get("args") or {}, dict):
            turn.events.append({"type": "plan", "rung": RUNGS[rung], "error": "reply was not a JSON tool call from the list"})
            self._bad_reply = call.output
            self._bad_plan = None
            return
        self._bad_reply = None
        self._bad_plan = None
        self._handback = None
        self._new_events = None
        tool, args, why = reply["tool"], reply.get("args") or {}, reply.get("why", "")
        self._update_intention(reply, why, turn)
        if reply.get("battle_goal") in ("defeat", "catch", "flee"):
            self._battle_goal = reply["battle_goal"]
        event = {"type": "plan", "rung": RUNGS[rung], "tool": tool, "args": args, "why": why, "intention": self._intention, "battle_goal": self._battle_goal}
        if call and call.thinking:
            event["thinking"] = call.thinking
        turn.events.append(event)
        if self.stuck_ladder and self._ladder.is_repeat_failure(state, tool, args):
            turn.events.append({"type": "skipped_repeat", "tool": tool, "args": args})
            self._ladder.record_failure(state, tool, args, "skipped: this exact call already failed here")
            return
        try:
            steps = self._tool_steps(tool, args, observation, keys, legal_actions)
        except tools.ToolError as failure:
            turn.events.append({"type": "tool_end", "handler": "planner", "tool": tool, "args": args, "outcome": "failed", "result": str(failure), "presses": 0})
            self._credit_notes(self._shown_notes, 0.0, turn)
            self._ladder.record_failure(state, tool, args, str(failure))
            self._stats["tool_failures"] += 1
            if self.explain_replan:
                self._explain_and_replan(None, 0, tool, args, "the tool failed", str(failure), state, state, turn)
            return
        self._kept_option = args["option"] if tool == "battle_option" else None
        if steps is not None:
            self._start("planner", tool, args, steps, state)

    # Plans with checked steps, and explain-and-replan (agents/harness/plan.py)

    def _accept_plan(self, reply: dict[str, Any], call: ModelCall, names: list[str], rung: int, turn: _Turn) -> None:
        steps, problems = planning.parse_steps(reply["plan"], names)
        if problems:
            turn.events.append({"type": "plan", "rung": RUNGS[rung], "error": "plan rejected: " + "; ".join(problems), "problems": problems})
            self._bad_plan, self._bad_reply = (problems, call.output.strip()), None
            return
        self._bad_plan = self._bad_reply = None
        self._new_events = None
        why = reply.get("why", "")
        self._update_intention(reply, why, turn)
        if reply.get("battle_goal") in ("defeat", "catch", "flee"):
            self._battle_goal = reply["battle_goal"]
        event = {
            "type": "plan",
            "rung": RUNGS[rung],
            "tool": steps[0].tool,
            "args": dict(steps[0].args),
            "steps": [step.to_json() for step in steps],
            "why": why,
            "intention": self._intention,
            "battle_goal": self._battle_goal,
        }
        if call.thinking:
            event["thinking"] = call.thinking
        turn.events.append(event)
        self._stats["plans"] += 1
        self._plan_run = planning.PlanRun(steps, "planner")

    def _continue_plan(self, observation: Observation, keys, legal_actions, turn: _Turn) -> None:
        """Start the plan's next step, or end the plan."""
        run, state = self._plan_run, observation.state
        kept, dropped = planning.select(run.steps[run.index :], self._ladder, state)
        if dropped:
            turn.events.append({"type": "plan_selector", "dropped": [step.to_json() for step in dropped], "reason": "each already failed in this exact situation"})
            run.steps = run.steps[: run.index] + kept
        if run.index >= len(run.steps):
            turn.events.append({"type": "plan_done", "steps": len(run.steps), "source": run.source})
            self._plan_run = None
            return
        step = run.steps[run.index]
        turn.events.append({"type": "plan_step", "index": run.index, "of": len(run.steps), **step.to_json()})
        try:
            generator = self._tool_steps(step.tool, step.args, observation, keys, legal_actions)
        except tools.ToolError as failure:
            turn.events.append({"type": "tool_end", "handler": "planner", "tool": step.tool, "args": dict(step.args), "outcome": "failed", "result": str(failure), "presses": 0})
            self._credit_notes(self._shown_notes, 0.0, turn)
            self._ladder.record_failure(state, step.tool, step.args, str(failure))
            self._stats["tool_failures"] += 1
            self._plan_step_ended(run, "failed", str(failure), state, state, turn)
            return
        self._start("planner", step.tool, dict(step.args), generator, state)
        run.current = self._running

    def _plan_step_ended(self, run: planning.PlanRun, outcome: str, result: str, before, after, turn: _Turn) -> None:
        """Check the step that just ended against the adapter's state, then go on, retry, or explain and re-plan."""
        index, step = run.index, run.steps[run.index]
        run.current = None
        if outcome == "interrupted":
            run.interrupts += 1
            turn.events.append({"type": "plan_check", "index": index, "tool": step.tool, "outcome": "interrupted", "result": result, "retries": run.interrupts, "passed": None})
            if run.interrupts <= planning.MAX_INTERRUPTS:
                return  # the step runs again once the game is back on the overworld
            outcome, result = "failed", f"interrupted {run.interrupts} times: {result}"
            self._ladder.record_failure(before, step.tool, step.args, result)
        mismatches = planning.check_expect(step.expect, after) if outcome == "done" else []
        run.results.append(planning.StepResult(index, step, outcome, result, mismatches))
        passed = outcome == "done" and not mismatches
        turn.events.append(
            {
                "type": "plan_check",
                "index": index,
                "tool": step.tool,
                "outcome": outcome,
                "result": result,
                "expect": dict(step.expect),
                "actual": {key: (after or {}).get(key) for key in step.expect},
                "passed": passed,
            }
        )
        if passed:
            run.index, run.interrupts = index + 1, 0
            if run.index >= len(run.steps):
                turn.events.append({"type": "plan_done", "steps": len(run.steps), "source": run.source})
                self._plan_run = None
            return
        self._stats["plan_failures"] += 1
        if mismatches:
            what = "; ".join(f"{m['field']} is {json.dumps(m['actual'])}, expected {json.dumps(m['expected'])}" for m in mismatches)
            result = f"{result}. The game does not match the step's expect: {what}"
            self._ladder.record_failure(before, step.tool, step.args, result)
            kind = "the tool finished, but the game does not match the step's expect"
        else:
            kind = "the tool failed"
        self._explain_and_replan(run, index, step.tool, step.args, kind, result, before, after, turn)

    def _explain_and_replan(self, run, index: int, tool: str, args, kind: str, result: str, before, after, turn: _Turn) -> None:
        """DEPS's describe, explain, re-plan, in one model call. `run` is the plan the failed step belonged to, or None
        for a single tool. With a plan the reply replaces the failed step and the rest (in-plan refinement); without one
        it is a fresh plan, or one tool when `plan` is off (out-of-plan refinement). The explanation goes in the journal
        and so into the next planner prompt. At `max_replans` calls in one situation the plan is dropped and the stuck
        ladder (already told of the failure) takes over."""
        signature_ = signature(before)
        if not self.explain_replan or self._replans[signature_] >= self.max_replans:
            if self.explain_replan:
                turn.events.append({"type": "replan_cap", "tool": tool, "args": dict(args), "cap": self.max_replans, "fallback": "stuck_ladder"})
            self._drop_plan(run, "no re-plan left in this situation" if self.explain_replan else "explain_replan is off", turn)
            return
        self._replans[signature_] += 1
        self._stats["replans"] += 1
        in_plan = run is not None
        names = _tool_names(before or after)
        fields = ", ".join(planning.EXPECT_FIELDS)
        if in_plan:
            revision, shape = prompts.REVISE_IN_PLAN.format(fields=fields), prompts.SHAPE_PLAN
        elif self.plan:
            revision, shape = prompts.REVISE_NEW_PLAN.format(max_steps=planning.MAX_PLAN_STEPS, fields=fields), prompts.SHAPE_PLAN
        else:
            revision, shape = prompts.REVISE_ONE_TOOL, prompts.SHAPE_TOOL
        progress = planning.render_progress(run, index) if in_plan else f"The step that failed: {tool} {json.dumps(dict(args))}"
        earlier = self._ladder.failed_here(before)
        failed = "\n" + "\n".join(["Already failed in this exact situation:", *[f"- {a.tool} {json.dumps(a.args)}: {a.result}" for a in earlier[-5:]]]) if earlier else ""
        call = self.model.chat(
            [
                Message("system", prompts.EXPLAIN_REPLAN.format(tools=_tool_text([n for n in names if n != "note"], self._legal), revision=revision, shape=shape)),
                Message(
                    "user",
                    prompts.FAILURE.format(
                        goal=self._goal,
                        intention=self._intention or "none yet",
                        progress=progress,
                        kind=kind,
                        result=result,
                        before=json.dumps(planning.brief(before)),
                        after=json.dumps(planning.brief(after)),
                        change=planning.describe_change(before, after),
                        failed=failed,
                    ),
                ),
            ],
            think=False,
        )
        turn.calls.append(call)
        reply = first_json_object(call.output)
        event: dict[str, Any] = {"type": "explanation", "scope": "in_plan" if in_plan else "out_of_plan", "tool": tool, "args": dict(args), "failure": kind, "step": index if in_plan else None, "replans_in_situation": self._replans[signature_]}
        if not isinstance(reply, dict):
            turn.events.append({**event, "error": "reply was not a JSON object"})
            self._drop_plan(run, "the explain reply was not usable", turn)
            return
        explanation = str(reply.get("explanation") or "").strip()[:400]
        event["explanation"] = explanation
        if explanation:
            self._journal.add(self._tick, "explanation", f"{tool} {json.dumps(dict(args))} ({kind}): {explanation}")
        steps, problems = planning.parse_reply(reply, names, plan_allowed=self.plan)
        if problems:
            turn.events.append({**event, "error": "revision rejected: " + "; ".join(problems), "problems": problems})
            self._drop_plan(run, "the revision was not usable", turn)
            return
        turn.events.append({**event, "revision": [step.to_json() for step in steps]})
        if in_plan:
            run.steps = run.steps[:index] + steps
            run.results = run.results[:index]
            run.index, run.interrupts, run.current = index, 0, None
        else:
            self._plan_run = planning.PlanRun(steps, "revision")
        turn.events.append({"type": "plan_revised", "scope": "in_plan" if in_plan else "out_of_plan", "from_step": index if in_plan else 0, "steps": [step.to_json() for step in steps]})

    def _drop_plan(self, run, reason: str, turn: _Turn) -> None:
        if run is not None:
            turn.events.append({"type": "plan_dropped", "at_step": run.index, "reason": reason})
            self._plan_run = None

    def _tool_steps(self, tool, args, observation, keys, legal_actions):
        if tool == "note":
            ok = self.knowledge.note(str(args.get("node", "")), str(args.get("text", "")))
            if not ok:
                raise tools.ToolError(f"no knowledge node {args.get('node')!r}")
            return None
        if tool == "battle_option":
            battle = (observation.state or {}).get("battle") or {}
            allowed, removed = self._battle_options(battle)
            option = next((o for o in allowed if o["id"] == args.get("option")), None)
            if option is None:
                raise tools.ToolError(f"{args.get('option')!r} cannot be chosen; allowed: {', '.join(o['id'] for o in allowed) or 'none'}; ruled out: {'; '.join(removed) or 'none'}")
            return battle_rules.option_steps(battle, option, keys)
        return tools.tool_steps(tool, args, observation, keys, {a.key for a in legal_actions})

    def _battle_options(self, battle) -> tuple[list[dict], list[str]]:
        return battle_rules.allowed_options(battle, self._battle_goal, spent=battle_rules.spent(battle, self._battle_goal))

    def _target(self, args, state) -> tuple[tuple[int, int], str]:
        return tools.resolve_target(args, state)

    def _update_intention(self, reply, why, turn: _Turn) -> None:
        new = str(reply.get("intention") or "").strip()
        self._intention_age += 1
        if new and new != self._intention:
            if self._intention:
                turn.events.append({"type": "intention_changed", "from": self._intention, "to": new, "reason": why})
            self._intention, self._intention_age = new, 0

    def _credit_notes(self, keys: tuple[str, ...], reward: float, turn: _Turn) -> None:
        """MemRL's update for each note the prompt showed: r is 1 when the tool the planner chose finished, 0 when it failed."""
        for key in keys:
            change = self.knowledge.credit(key, reward)
            if change is not None:
                turn.events.append({"type": "utility_update", "store": "knowledge", "id": key, "reward": reward, "old": round(change[0], 4), "new": round(change[1], 4)})

    def _planner_input(self, snapshot: str, state, rung: int, turn: _Turn) -> str:
        lines = [f"Goal: {self._goal}"]
        if self._intention:
            lines.append(f"Intention: {self._intention} ({self._intention_age}/{self.intention_ticks} turns used)")
            if self._intention_age >= self.intention_ticks:
                lines.append("This intention has used its turns. Keep it only if you can say why; otherwise choose a new one.")
        lines.append(snapshot)
        kinds = ("lead",) if self.summarize_dialogue else ("dialogue",)
        leads = self._journal.recent(6, kinds, now=self._tick)
        if self.memory_decay:
            turn.events.append(trace_event("journal", "", self._journal.retrieval(kinds, leads, self._tick)))
            self._journal.recall(leads, self._tick)
        if leads:
            lines += ["Leads:", *[f"- {e['text']}" for e in leads]]
        recent = self._journal.recent(5, ("tool",))
        if recent:
            lines += ["Recent tool results:", *[f"- {e['text']}" for e in recent]]
        query = f"{self._goal} {self._intention} {json.dumps(_situation(state))}"
        knowledge = self.knowledge.relevant(query, notes_shown=self.notes_shown)
        if self.policy.active:
            turn.events.append(trace_event("knowledge", query, self.knowledge.last_rows))
            self._shown_notes = tuple(row.key for row in self.knowledge.last_rows if row.shown)
        if any(knowledge.values()):
            lines.append("What you know: " + json.dumps(knowledge))
        if self.explain_replan:
            explanations = self._journal.recent(2, ("explanation",))
            if explanations:
                lines += [prompts.EXPLANATIONS, *[f"- {e['text']}" for e in explanations]]
        if self._bad_reply is not None:
            lines.append(prompts.BAD_REPLY.format(reply=self._bad_reply.strip()[:300]))
        if self._bad_plan is not None:
            problems, reply = self._bad_plan
            lines.append(prompts.PLAN_REJECTED.format(problems="\n".join(f"- {p}" for p in problems), reply=reply[:300]))
        if self._new_events is not None:
            new, old = self._new_events
            lines.append(prompts.GAME_EVENTS.format(events=", ".join(new), old=old or "(none)"))
        battle = (state or {}).get("battle") or {}
        if battle_rules.spent(battle, self._battle_goal):
            allowed, removed = self._battle_options(battle)
            lines.append(prompts.SPENT.format(allowed=", ".join(o["id"] for o in allowed), removed="; ".join(removed) or "nothing"))
            if switches := [o for o in allowed if o.get("kind") == "switch"]:
                lines.append("\n".join([prompts.SPENT_SWITCH, *[f"- {({k: v for k, v in o.items() if k != 'keys'})}" for o in switches]]))
        if self._handback is not None:
            back = self._handback
            lines.append(prompts.HANDLER_CYCLE.format(keys=", ".join(back["keys"]), laps=back["laps"], screen=back["screen"]))
        if rung >= 1:
            failures = self._ladder.failed_here(state)
            if failures:
                lines += ["Already failed in this exact situation:", *[f"- {a.tool} {json.dumps(a.args)}: {a.result}" for a in failures[-5:]]]
        if rung >= 2:
            lines.append(prompts.NUDGE.format(count=self._ladder.seen[signature(state)]))
        return "\n".join(lines)

    def _trace(self, turn: _Turn) -> dict[str, Any]:
        running = self._running
        trace = {
            "handler": running.handler if running else None,
            "tool": running.tool if running else None,
            "args": running.args if running else None,
            "press": running.presses if running else None,
            "intention": self._intention,
            "rung": RUNGS[self._ladder.rung],
            "events": turn.events,
        }
        if self._plan_run is not None:
            trace["plan"] = {"step": self._plan_run.index, "of": len(self._plan_run.steps), "source": self._plan_run.source}
        return trace


def _stats_of(stats: Stats | None) -> dict[str, Any] | None:
    return None if stats is None else asdict(stats)


def _running_to_json(running: tools.ToolRun, end: Action | tools.ToolEnd | None) -> dict[str, Any]:
    """A finished tool's record: what `_advance` still reads from it, and how it ended."""
    return {
        "handler": running.handler, "tool": running.tool, "args": running.args, "start_state": running.start_state, "presses": running.presses, "chosen": running.chosen,
        "end": [end.outcome, end.result],
    }


def _running_from_json(saved: dict[str, Any]) -> tuple[tools.ToolRun, tools.ToolEnd]:
    def finished() -> tools.Step:  # the generator is spent; `_advanced` holds its end
        return ""
        yield

    run = tools.ToolRun(saved["handler"], saved["tool"], saved["args"], finished(), saved["start_state"], saved["presses"], True, saved["chosen"])
    return run, tools.ToolEnd(*saved["end"])


def _tool_names(state) -> list[str]:
    navigable = bool(state and state.get("grid") and state.get("position"))
    choosing = bool(state and (state.get("battle") or {}).get("options"))
    return (["go_to", "talk_to"] if navigable else []) + (["battle_option"] if choosing else []) + ["press", "note"]


def _tool_text(names: Sequence[str], legal_actions: Sequence[Action]) -> str:
    return "\n".join(f"- {prompts.TOOLS[name]}" for name in names).replace("KEYS", ", ".join(a.key for a in legal_actions))


def _screen_text(state) -> str:
    """The screen a handler cycle went round on, in a few words for the planner."""
    state = state or {}
    if (state.get("dialogue") or {}).get("text"):
        return f"the text box showed {state['dialogue']['text']!r}"
    if (state.get("menu") or {}).get("prompt"):
        return f"the menu asked {state['menu']['prompt']!r}"
    if state.get("screen"):
        return f"the {state['screen']} was open"
    return f"context {state.get('context', 'unknown')}"


def _situation(state) -> dict[str, Any]:
    if not state:
        return {}
    return {key: state.get(key) for key in ("context", "map", "position")}
