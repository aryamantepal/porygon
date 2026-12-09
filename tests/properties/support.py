"""Shared strategies and a tiny grid environment for the property tests."""

from __future__ import annotations

from collections import deque

from hypothesis import strategies as st

from agents.harness import tools
from environments.protocol import Observation, ObservationMode, Press

DIRS = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
KEYS = {"up": "UP", "down": "DOWN", "left": "LEFT", "right": "RIGHT", "confirm": "A", "cancel": "B"}


class Grid:
    """A minimal overworld that obeys its own walls. `occupied` tiles look walkable in the
    grid but refuse the player (an NPC the grid does not show)."""

    def __init__(self, rows: list[str], start: tuple[int, int], places=(), occupied=()):
        self.rows, self.pos, self.facing = rows, start, "DOWN"
        self.places, self.occupied = list(places), set(occupied)
        self.visited = [start]
        self.presses = 0

    def walkable(self, tile) -> bool:
        x, y = tile
        return 0 <= y < len(self.rows) and 0 <= x < len(self.rows[y]) and self.rows[y][x] == "."

    def observation(self) -> Observation:
        state = {
            "context": "overworld", "map": "m", "position": list(self.pos), "facing": self.facing,
            "grid": list(self.rows), "places": self.places,
        }
        return Observation(ObservationMode.STRUCTURED, self.presses, None, state)

    def press(self, press: Press) -> Observation:
        self.presses += 1
        dx, dy = DIRS[press.key]
        self.facing = press.key
        target = (self.pos[0] + dx, self.pos[1] + dy)
        if self.walkable(target) and target not in self.occupied:
            self.pos = target
            self.visited.append(target)
        return self.observation()


def drive(grid: Grid, steps, limit: int = 400):
    """Run a tool generator against `grid`. Returns (result_or_None, error_or_None)."""
    obs = grid.observation()
    try:
        action = next(steps)
        for _ in range(limit):
            action = steps.send(grid.press(action))
    except StopIteration as done:
        return done.value, None
    except tools.ToolError as error:
        return None, error
    raise AssertionError("tool did not finish")


@st.composite
def grids(draw, min_side=3, max_side=7, wall=0.3):
    w, h = draw(st.integers(min_side, max_side)), draw(st.integers(min_side, max_side))
    rows = ["".join(draw(st.sampled_from(".#")) for _ in range(w)) for _ in range(h)]
    return rows


def bfs(rows, start, goals, blocked=frozenset()):
    """Shortest number of moves from start to any goal; goals may be entered even if not walkable."""
    def ok(t):
        x, y = t
        return 0 <= y < len(rows) and 0 <= x < len(rows[y]) and rows[y][x] == "." and t not in blocked
    seen, queue = {start: 0}, deque([start])
    while queue:
        t = queue.popleft()
        if t in goals:
            return seen[t]
        for dx, dy in DIRS.values():
            n = (t[0] + dx, t[1] + dy)
            if n not in seen and (ok(n) or n in goals):
                seen[n] = seen[t] + 1
                queue.append(n)
    return None
