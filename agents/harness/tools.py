"""Tools the planner can call, and how each expands into counted button presses.

The model names a destination or a tool; code does the walking. Each tool is a
generator: it yields one `Press` at a time and receives the observation that
followed, so the runner counts and logs every press. A tool returns a short
result string, or raises `ToolError` (failed) or `Interrupted` (the game
changed context, e.g. a battle started; not a failure).

Everything here reads only role-snapshot fields (environments/roles.py).

`ToolRun` drives a tool one press per decision, and `tool_steps` and
`resolve_target` turn a tool name and arguments into a generator. The Crystal
harness, ReAct, Reflexion, and Voyager all use these, so every architecture
that offers tools expands them the same way.
"""

from __future__ import annotations

from collections.abc import Collection, Generator, Mapping
from dataclasses import dataclass
from typing import Any

from environments.protocol import Observation, Press
from environments.roles import DEFAULT_CONTROLS, DEFAULT_WALKABLE

Step = Generator[Press, Observation, str]
DELTAS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
MAX_TOOL_PRESSES = 150
MAX_PRESS_TIMES = 20
MAX_SWITCH_PRESSES = 40  # the longest switch measured on FireRed, to the fifth member, took 16 with the waits at its end
MAX_SWITCH_WAITS = 6  # this many presses in a row with nothing to choose: the switch is under way
MAX_LEARN_MOVE_PRESSES = 60  # the longest answer measured on FireRed took 15
MAX_DIALOGUE_PRESSES = 20  # cancel presses to close one dialogue a walk bumped into
MAX_DIALOGUES_CLOSED = 3  # dialogues one walk may close before it counts as interrupted
# Cancel presses are on top of MAX_TOOL_PRESSES: at most MAX_DIALOGUES_CLOSED * MAX_DIALOGUE_PRESSES more, each counted and logged.


class ToolError(Exception):
    pass


class Interrupted(Exception):
    pass


def controls(state: Mapping[str, Any] | None, legal_keys: set[str]) -> dict[str, str]:
    mapping = dict(DEFAULT_CONTROLS)
    if state and isinstance(state.get("controls"), Mapping):
        mapping.update(state["controls"])
    return {role: key for role, key in mapping.items() if key in legal_keys}


# Path planning


def find_path(grid: list[str], walkable: str, start: tuple[int, int], goals: set[tuple[int, int]], blocked: set[tuple[int, int]]) -> list[tuple[int, int]] | None:
    """A shortest 4-way path from start to the nearest of `goals`, tiles inclusive, or None.

    Planning lives in `agents/navigation.py` (the merged A*/BFS navigator); this runs its
    deterministic A* once per goal — goals count even on non-walkable tiles (a door), as the
    final step — and keeps a shortest one, ties broken by goal order, so the result is stable.
    """
    from agents import navigation  # lazy: navigation imports Interrupted/ToolError from here

    best: list[tuple[int, int]] | None = None
    for goal in sorted(goals):
        path = navigation.astar_path(grid, walkable, start, goal, blocked, enter_goal=True)
        if path is not None and (best is None or len(path) < len(best)):
            best = path
    return best


def _enterable(grid: list[str], walkable: str, tile: tuple[int, int]) -> bool:
    x, y = tile
    return 0 <= y < len(grid) and 0 <= x < len(grid[y]) and grid[y][x] in walkable


def _direction(a: tuple[int, int], b: tuple[int, int]) -> str:
    return {delta: name for name, delta in DELTAS.items()}[(b[0] - a[0], b[1] - a[1])]


# Tools


def go_to(
    observation: Observation,
    target: tuple[int, int],
    keys: dict[str, str],
    *,
    adjacent: bool = False,
    door: bool = False,
    close_dialogue: bool = False,
) -> Step:
    """Walk to `target` (or next to it, facing it, when `adjacent`).

    Replans after every press. A press that does not move the player (a turn,
    or something in the way) is retried once; a tile that still will not take
    the player is marked blocked and the route goes around it. Some doors
    (stairs, mats) only lead somewhere when you keep walking into them, so on
    arriving at a `door` the navigator keeps stepping the way it was going.

    With `close_dialogue`, a dialogue the walk bumps into (a sign or notice read
    by walking into it) is closed with the cancel key and the walk goes on; the
    tile that opened it is treated as blocked. Every cancel press is yielded, so
    it is counted and logged. Off, any dialogue interrupts the walk.
    """
    state = observation.state
    start_map = state.get("map")
    blocked: set[tuple[int, int]] = set()
    misses = 0
    heading = None
    tried: list[str] = []  # directions already pushed while standing on the door
    closed = 0  # dialogues closed on the way
    bumped: tuple[int, int] | None = None  # the tile the last walking press aimed at
    for _ in range(MAX_TOOL_PRESSES):
        if state.get("map") != start_map:
            return f"went through to {state.get('map')}"
        context = state.get("context", "overworld")
        if context == "busy" and "wait" in keys:
            state = (yield Press(keys["wait"])).state  # a step or warp still finishing
            continue
        if context == "dialogue" and close_dialogue and "cancel" in keys and closed < MAX_DIALOGUES_CLOSED:
            closed += 1
            for _ in range(MAX_DIALOGUE_PRESSES):
                state = (yield Press(keys["cancel"])).state
                if state.get("context") != "dialogue":
                    break
            else:
                raise Interrupted(f"a dialogue did not close after {MAX_DIALOGUE_PRESSES} presses of {keys['cancel']}")
            if bumped is not None and tuple(state["position"]) != bumped:
                blocked.add(bumped)  # the press opened it without moving there: don't walk into it again
            continue
        if context != "overworld":
            raise Interrupted(f"the game switched to {context}")
        position = tuple(state["position"])
        bumped = None
        if adjacent and abs(position[0] - target[0]) + abs(position[1] - target[1]) == 1:
            facing = _direction(position, target)
            if (state.get("facing") or "").lower() == facing:
                return f"standing next to {list(target)}, facing it"
            state = (yield Press(keys[facing])).state
            continue
        if not adjacent and position == target:
            if not door:
                return f"arrived at {list(target)}"
            push = _next_push(heading, tried)
            if push is None:
                raise ToolError(f"standing on the door at {list(target)}, but no direction led anywhere")
            tried.append(push)
            for _ in range(2):  # the first press may only turn the player
                state = (yield Press(keys[push])).state
                if state.get("map") != start_map or tuple(state["position"]) != position or state.get("context") == "busy":
                    break
                if close_dialogue and state.get("context") == "dialogue":
                    break  # this push read a sign; close it and try the next direction
            continue
        goals = {target}
        if adjacent:
            # stand on a tile that can hold the player: a wall beside the person is no place to stand
            walkable = state.get("walkable", DEFAULT_WALKABLE)
            goals = {t for t in ((target[0] + dx, target[1] + dy) for dx, dy in DELTAS.values()) if _enterable(state["grid"], walkable, t) and t not in blocked}
            if not goals:
                raise ToolError(f"nowhere to stand next to {list(target)}")
        path = find_path(state["grid"], state.get("walkable", DEFAULT_WALKABLE), position, goals, blocked)
        if path is None or len(path) < 2:
            raise ToolError(f"no path from {list(position)} to {list(target)}")
        nxt = path[1]
        heading = _direction(position, nxt)
        # only a press that walks (already facing that way) can read the tile ahead; a turn that meets a dialogue says nothing about it
        bumped = nxt if (state.get("facing") or "").lower() == heading else None
        state = (yield Press(keys[heading])).state
        if state.get("map") == start_map and tuple(state["position"]) == position:
            misses += 1
            if misses >= 2:
                if nxt in goals and not door:
                    # the goal itself will not take the player (someone stands there): stop, don't push forever
                    raise ToolError(f"{list(nxt)} cannot be entered; something is in the way there")
                blocked.add(nxt)
                misses = 0
        else:
            misses = 0
    raise ToolError(f"gave up after {MAX_TOOL_PRESSES} presses")


OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}


def _next_push(heading: str | None, tried: list[str]) -> str | None:
    """Directions to try on a door: the way we were going first, back the way we came last."""
    order = [heading] if heading else []
    order += [d for d in DELTAS if d != heading and d != OPPOSITE.get(heading)]
    if heading:
        order.append(OPPOSITE[heading])
    return next((d for d in order if d not in tried), None)


def talk_to(observation: Observation, target: tuple[int, int], keys: dict[str, str]) -> Step:
    result = yield from go_to(observation, target, keys, adjacent=True)
    state = (yield Press(keys["confirm"])).state
    if state.get("context") == "dialogue":
        return f"{result}; started a conversation"
    raise ToolError(f"{result}; pressing {keys['confirm']} started no conversation")


def press(key: str, times: int) -> Step:
    for _ in range(times):
        yield Press(key)
    return f"pressed {key} x{times}"


def press_sequence(keys: list[str]) -> Step:
    for key in keys:
        yield Press(key)
    return f"pressed {' '.join(keys)}"


def pick_option(cursor: int, index: int, keys: dict[str, str]) -> Step:
    """Move a menu cursor from `cursor` to `index`, then confirm."""
    direction = "down" if index > cursor else "up"
    for _ in range(abs(index - cursor)):
        yield Press(keys[direction])
    yield Press(keys["confirm"])
    return f"picked option {index}"


def learn_move_prompt(state: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """The "forget a move for a new one?" prompt, in a battle or out of one; None when it is not up."""
    state = state or {}
    return state.get("learn_move") or (state.get("battle") or {}).get("learn_move")


def switch_member(battle: Mapping[str, Any], choice: str, keys: Mapping[str, str]) -> Step:
    """Choose a "switch" option and follow it across the screens it takes, where it keeps its id.

    One press at a time, from the keys the snapshot gives for `choice` on the screen that is open, and a wait while
    none takes input. It ends once no more screens come up.
    """
    waits = 0
    for _ in range(MAX_SWITCH_PRESSES):
        options = battle.get("options") or []
        option = next((o for o in options if o["id"] == choice), None)
        if option is None and options:
            raise ToolError(f"{choice!r} is no longer one of the options")
        waits = 0 if option else waits + 1
        if waits > MAX_SWITCH_WAITS:
            return f"chose {choice}"
        battle = (yield Press(option["keys"][0] if option else keys.get("wait", keys["cancel"]))).state.get("battle") or {}
    raise ToolError(f"still choosing {choice} after {MAX_SWITCH_PRESSES} presses")


def answer_learn_move(state: Mapping[str, Any], choice: str, keys: Mapping[str, str]) -> Step:
    """Answer a "forget a move for a new one?" prompt with option `choice`, across the screens it takes.

    One press at a time, from the keys the snapshot gives for `choice` on the screen that is open, and a wait while
    none takes input. The prompt leaving the snapshot ends it.
    """
    for _ in range(MAX_LEARN_MOVE_PRESSES):
        learn = learn_move_prompt(state)
        if not learn:
            return f"the prompt closed after choosing {choice}"
        option = next((o for o in learn["options"] if o["id"] == choice), None)
        if option is None and learn["options"]:
            raise ToolError(f"{choice!r} is no longer one of the options")
        state = (yield Press(option["keys"][0] if option else keys.get("wait", keys["cancel"]))).state
    raise ToolError(f"the prompt was still open after {MAX_LEARN_MOVE_PRESSES} presses")


# Building tools from a name and arguments


def navigable(state: Mapping[str, Any] | None) -> bool:
    """Whether the snapshot has what `go_to` and `talk_to` need: a grid and a position."""
    return bool(state and state.get("grid") and state.get("position"))


def resolve_target(args: Mapping[str, Any], state: Mapping[str, Any]) -> tuple[tuple[int, int], str]:
    """The tile a tool names, and the role of the place standing there ("" for a bare tile)."""
    if "place" in args:
        for place in state.get("places", []):
            if place.get("id") == args["place"]:
                return tuple(place["position"]), place.get("role", "")
        raise ToolError(f"no place {args['place']!r} on this map")
    position = args.get("position")
    if isinstance(position, list) and len(position) == 2 and all(isinstance(v, int) for v in position):
        # coordinates of a known place mean that place: a door named by its
        # tile still needs the walk-into-it handling
        for place in state.get("places", []):
            if list(place.get("position", [])) == position:
                return tuple(position), place.get("role", "")
        return tuple(position), ""
    raise ToolError('args need "place" or "position": [x, y]')


def tool_steps(
    tool: str,
    args: Mapping[str, Any],
    observation: Observation,
    keys: Mapping[str, str],
    legal_keys: Collection[str],
    *,
    close_dialogue: bool = False,
) -> Step:
    """The generator for `go_to`, `talk_to`, or `press`; raises `ToolError` if the call is unusable.

    `close_dialogue` applies to `go_to` only (see `go_to`); `talk_to` wants the conversation it starts.
    """
    state = observation.state or {}
    if tool == "press":
        key = str(args.get("key", "")).upper()
        if key not in legal_keys:
            raise ToolError(f"{key!r} is not a legal action")
        times = args.get("times", 1)
        if isinstance(times, bool) or not isinstance(times, int):
            raise ToolError(f'"times" must be a whole number, not {times!r}')
        return press(key, max(1, min(times, MAX_PRESS_TIMES)))
    if tool not in ("go_to", "talk_to"):
        raise ToolError(f"no tool named {tool!r}")
    target, role = resolve_target(args, state)
    if not navigable(state):
        raise ToolError("this observation has no grid and position to walk on")
    needed = ["up", "down", "left", "right"] + (["confirm"] if tool == "talk_to" else [])
    missing = [name for name in needed if name not in keys]
    if missing:
        raise ToolError(f"the action space has no {', '.join(missing)} control")
    if tool == "go_to":
        # a person, object or item stands on its tile, so going to it means standing next to it
        return go_to(observation, target, keys, adjacent=role in ("person", "object", "item"), door=role == "door", close_dialogue=close_dialogue)
    return talk_to(observation, target, keys)


# Running a tool one press per decision


@dataclass
class ToolEnd:
    """How a tool run finished: "done", "failed" (`ToolError`), or "interrupted" (the game changed context)."""

    outcome: str
    result: str


@dataclass
class ToolRun:
    """A tool generator driven one press per `decide`.

    `advance` primes the generator with `next`, then sends each observation
    in, and returns the next `Press` or a `ToolEnd`. `handler` says who
    started it ("planner", "model", "battle", "dialogue", "busy", ...).
    `chosen` marks a tool a model picked: if it ends without pressing anything
    that is a failure ("nothing to do"), not a success.
    """

    handler: str
    tool: str
    args: dict[str, Any]
    steps: Step
    start_state: Mapping[str, Any] | None = None
    presses: int = 0
    primed: bool = False
    chosen: bool = False

    def advance(self, observation: Observation, interrupt_on: Collection[str] = ()) -> Press | ToolEnd:
        """`interrupt_on` ends a run that has already pressed when the context becomes one of these."""
        context = (observation.state or {}).get("context", "overworld")
        if self.presses and context in interrupt_on:
            self.steps.close()
            return ToolEnd("interrupted", f"the game switched to {context}")
        try:
            action = self.steps.send(observation) if self.primed else next(self.steps)
        except StopIteration as done:
            if self.chosen and self.presses == 0:
                return ToolEnd("failed", f"nothing to do: {done.value}")
            return ToolEnd("done", done.value)
        except Interrupted as interruption:
            return ToolEnd("interrupted", str(interruption))
        except ToolError as failure:
            return ToolEnd("failed", str(failure))
        self.primed = True
        self.presses += 1
        return action
