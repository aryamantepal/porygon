"""Deterministic tile-grid navigation over the role snapshot's collision grid.

The grid a planner walks on is `state["grid"]` from the role snapshot
(environments/roles.py). For FireRed that grid is the map's RAM collision cells
read by the adapter (backup_map_layout's collision bits), so the routes here are
planned over the game's own collision map -- but this module never touches the
emulator, game memory, or a save; it reads only the snapshot, like every agent.

Two interchangeable planners, both deterministic (same grid, start, goal, and
blocked set always give the same path) and both optimal (4-way moves, unit cost,
so A*'s Manhattan heuristic is exact and both return a shortest path):

    bfs_path     breadth-first, FIFO tie-breaking in NEIGHBORS order
    astar_path   A*, ties broken by (f, h, insertion order)

`walk_to(x, y)` is a tool generator in the style of agents/harness/tools.py: it
yields one `Press` at a time and receives the observation that followed. It
replans from the observed position after every press, so a wall, a ledge that
slides the player, or an NPC the grid does not show cannot trap it: a press
that does not move the player counts as a miss, and after MAX_MISSES the tile
is marked blocked and the route goes around it. Text boxes and menus met on
the way are dismissed inline with the same safe keys the macros below use, so
walking never burns turns stuck on a dialogue. `walk_to` raises `Interrupted`
when a battle starts and returns early when a door changes the map.

The dismissal macros are safe by construction: they press only while the
snapshot's context says an overlay is actually up (dialogue, menu, busy), never
on the overworld (where confirm talks to things), and they cap their presses so
a stuck box cannot eat the whole budget. A yes/no menu is closed with cancel,
which answers NO; if cancel does not close it, the cursor is moved to the last
option (NO) and confirmed -- never the first, which may commit to something.
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Generator, Mapping
from typing import Any

from agents.harness.tools import Interrupted, ToolError
from environments.protocol import Observation, Press
from environments.roles import DEFAULT_WALKABLE

Step = Generator[Press, Observation, str]

# Fixed expansion order: what makes both planners deterministic.
NEIGHBORS = (("up", (0, -1)), ("down", (0, 1)), ("left", (-1, 0)), ("right", (1, 0)))

MAX_WALK_PRESSES = 200
MAX_MISSES = 2  # presses in a row that do not move the player before the tile is marked blocked
MAX_OVERLAY_PRESSES = 40  # the most one dismissal macro will press before giving up


# Planning


def enterable(grid: list[str], walkable: str, tile: tuple[int, int], blocked: set[tuple[int, int]] | frozenset = frozenset()) -> bool:
    x, y = tile
    return 0 <= y < len(grid) and 0 <= x < len(grid[y]) and grid[y][x] in walkable and tile not in blocked


def bfs_path(
    grid: list[str],
    walkable: str,
    start: tuple[int, int],
    goal: tuple[int, int],
    blocked: set[tuple[int, int]] | frozenset = frozenset(),
) -> list[tuple[int, int]] | None:
    """A shortest 4-way path from `start` to `goal`, tiles inclusive, or None.

    `start` may be any tile the player can stand on; `goal` must be walkable.
    Ties break in NEIGHBORS order, so the same inputs always give the same path.
    """
    if not enterable(grid, walkable, goal, blocked):
        return None
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    queue: deque[tuple[int, int]] = deque([start])
    while queue:
        tile = queue.popleft()
        if tile == goal:
            path = [tile]
            while came_from[path[-1]] is not None:
                path.append(came_from[path[-1]])
            return path[::-1]
        for _, (dx, dy) in NEIGHBORS:
            nxt = (tile[0] + dx, tile[1] + dy)
            if nxt not in came_from and enterable(grid, walkable, nxt, blocked):
                came_from[nxt] = tile
                queue.append(nxt)
    return None


def astar_path(
    grid: list[str],
    walkable: str,
    start: tuple[int, int],
    goal: tuple[int, int],
    blocked: set[tuple[int, int]] | frozenset = frozenset(),
    *,
    enter_goal: bool = False,
) -> list[tuple[int, int]] | None:
    """A shortest 4-way path from `start` to `goal`, tiles inclusive, or None.

    Manhattan distance to the goal is exact on a unit-cost 4-way grid. Heap ties
    break by (f, h, insertion counter), so the same inputs always give the same path.

    `enter_goal` admits a non-walkable `goal` (a door tile) as the final step only;
    every tile before it must still be enterable.
    """
    if not enterable(grid, walkable, goal, blocked) and not (enter_goal and 0 <= goal[1] < len(grid) and 0 <= goal[0] < len(grid[goal[1]])):
        return None

    def estimate(tile: tuple[int, int]) -> int:
        return abs(tile[0] - goal[0]) + abs(tile[1] - goal[1])

    counter = 0
    frontier = [(estimate(start), 0, counter, 0, start)]  # (f, h, tie-break, g, tile)
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    cost = {start: 0}
    while frontier:
        _, _, _, spent, tile = heapq.heappop(frontier)
        if spent > cost[tile]:
            continue  # a stale heap entry: a cheaper route to this tile was found later
        if tile == goal:
            path = [tile]
            while came_from[path[-1]] is not None:
                path.append(came_from[path[-1]])
            return path[::-1]
        for _, (dx, dy) in NEIGHBORS:
            nxt = (tile[0] + dx, tile[1] + dy)
            if not enterable(grid, walkable, nxt, blocked) and not (enter_goal and nxt == goal):
                continue
            if spent + 1 < cost.get(nxt, 1 << 30):
                cost[nxt] = spent + 1
                came_from[nxt] = tile
                counter += 1
                heapq.heappush(frontier, (spent + 1 + estimate(nxt), estimate(nxt), counter, spent + 1, nxt))
    return None


def _direction_name(a: tuple[int, int], b: tuple[int, int]) -> str:
    return {delta: name for name, delta in NEIGHBORS}[(b[0] - a[0], b[1] - a[1])]


# Safe dismissal of whatever covers the overworld


def dismissal_keys(state: Mapping[str, Any] | None, keys: Mapping[str, str], *, cancel_tried: bool = False) -> list[str]:
    """The safe keys that dismiss the current overlay, in order; empty on the overworld.

    dialogue -> confirm (pages the text box); menu -> cancel (answers NO on a
    yes/no prompt), or, once cancel was tried and did not close it, the keys that
    move the cursor to the last option (NO) and confirm it; busy -> wait.
    """
    context = (state or {}).get("context", "overworld")
    if context == "dialogue":
        return [keys["confirm"]] if "confirm" in keys else []
    if context == "menu":
        if not cancel_tried and "cancel" in keys:
            return [keys["cancel"]]
        menu = (state or {}).get("menu") or {}
        options = menu.get("options") or []
        cursor = menu.get("cursor", 0)
        target = len(options) - 1  # the last option: NO commits to nothing
        direction = "down" if target > cursor else "up"
        if options and direction in keys and "confirm" in keys:
            return [keys[direction]] * abs(target - cursor) + [keys["confirm"]]
        return [keys["cancel"]] if "cancel" in keys else ([keys["confirm"]] if "confirm" in keys else [])
    if context == "busy":
        return [keys["wait"]] if "wait" in keys else []
    return []


def dismiss_dialogue(observation: Observation, keys: Mapping[str, str], *, max_presses: int = MAX_OVERLAY_PRESSES) -> Step:
    """Press confirm until the text box is gone. Never presses on the overworld."""
    pressed = 0
    state = observation.state or {}
    for _ in range(max_presses):
        context = (state or {}).get("context", "overworld")
        if context != "dialogue":
            if context == "battle":
                raise Interrupted("a battle started while dismissing dialogue")
            return "no dialogue open" if not pressed else f"dialogue dismissed after {pressed} confirm(s)"
        observation = yield Press(keys["confirm"])
        state = observation.state or {}
        pressed += 1
    raise ToolError(f"the text box is still up after {max_presses} confirms")


def dismiss_menu(observation: Observation, keys: Mapping[str, str], *, max_presses: int = MAX_OVERLAY_PRESSES) -> Step:
    """Close an open menu: cancel first (NO on a yes/no prompt), then answer NO if cancel did not close it."""
    pressed = 0
    cancel_tried = False
    state = observation.state or {}
    for _ in range(max_presses):
        context = (state or {}).get("context", "overworld")
        if context != "menu":
            if context == "battle":
                raise Interrupted("a battle started while dismissing a menu")
            return "no menu open" if not pressed else f"menu dismissed after {pressed} press(es)"
        plan = dismissal_keys(state, keys, cancel_tried=cancel_tried)
        if not plan:
            raise ToolError("no key can dismiss this menu")
        cancel_tried = cancel_tried or plan[0] == keys.get("cancel")
        observation = yield Press(plan[0])
        state = observation.state or {}
        pressed += 1
    raise ToolError(f"the menu is still up after {max_presses} presses")


def dismiss_overlays(observation: Observation, keys: Mapping[str, str], *, max_presses: int = MAX_OVERLAY_PRESSES) -> Step:
    """Clear whatever covers the overworld (text box, menu, busy lock) and stop.

    Presses only while the snapshot says an overlay is up, so it never spends a
    turn on the overworld, and gives up after `max_presses` rather than spin.
    """
    pressed = 0
    cancel_tried = False
    state = observation.state or {}
    for _ in range(max_presses):
        context = (state or {}).get("context", "overworld")
        if context == "overworld":
            return "nothing to dismiss" if not pressed else f"overlays dismissed after {pressed} press(es)"
        if context == "battle":
            raise Interrupted("a battle started")
        plan = dismissal_keys(state, keys, cancel_tried=cancel_tried and context == "menu")
        if not plan:
            raise Interrupted(f"the game is {context} and no key is safe to press")
        cancel_tried = context == "menu" and (cancel_tried or plan[0] == keys.get("cancel"))
        observation = yield Press(plan[0])
        state = observation.state or {}
        pressed += 1
    raise ToolError(f"still not on the overworld after {max_presses} presses")


# Walking


def walk_to(
    observation: Observation,
    x: int,
    y: int,
    keys: Mapping[str, str],
    *,
    blocked: set[tuple[int, int]] | frozenset = frozenset(),
    max_presses: int = MAX_WALK_PRESSES,
) -> Step:
    """Walk to tile (x, y) on the current map, dismissing any text box or menu met on the way.

    Replans from the observed position after every press. A press that leaves the
    player in place (a wall, or something in the way the grid does not show) counts
    as a miss; after MAX_MISSES the tile is marked blocked and the route goes around.
    A ledge that slides the player somewhere else just means the next plan starts
    from where the player actually is. Returns early when a door changes the map.
    """
    state = observation.state or {}
    missing = [role for role in ("up", "down", "left", "right") if role not in keys]
    if missing:
        raise ToolError(f"the action space has no {', '.join(missing)} control")
    grid = state.get("grid") or []
    if not grid or not state.get("position"):
        raise ToolError("this observation has no grid and position to walk on")
    walkable = state.get("walkable", DEFAULT_WALKABLE)
    target = (int(x), int(y))
    if not enterable(grid, walkable, target):
        raise ToolError(f"({target[0]}, {target[1]}) is not a walkable tile")
    start_map = state.get("map")
    blocked = set(blocked)
    misses = 0
    cancel_tried = False
    for _ in range(max_presses):
        if state.get("map") != start_map:
            return f"went through to {state.get('map')}"
        context = (state or {}).get("context", "overworld")
        if context == "battle":
            raise Interrupted("a battle started while walking")
        if context != "overworld":
            plan = dismissal_keys(state, keys, cancel_tried=cancel_tried and context == "menu")
            if not plan:
                raise Interrupted(f"the game is {context} and no key is safe to press")
            cancel_tried = context == "menu" and (cancel_tried or plan[0] == keys.get("cancel"))
            observation = yield Press(plan[0])
            state = observation.state or {}
            continue
        if not state.get("position"):
            raise Interrupted("the snapshot has no position")
        position = (state["position"][0], state["position"][1])
        if position == target:
            return f"arrived at [{target[0]}, {target[1]}]"
        path = astar_path(state["grid"], state.get("walkable", DEFAULT_WALKABLE), position, target, blocked)
        if path is None or len(path) < 2:
            raise ToolError(f"no path from {list(position)} to [{target[0]}, {target[1]}]")
        heading = _direction_name(position, path[1])
        observation = yield Press(keys[heading])
        state = observation.state or {}
        if state.get("map") == start_map and (state or {}).get("context", "overworld") == "overworld" and tuple(state.get("position") or ()) == position:
            misses += 1
            if misses >= MAX_MISSES:
                blocked.add(path[1])
                misses = 0
        else:
            misses = 0
    raise ToolError(f"gave up after {max_presses} presses")
