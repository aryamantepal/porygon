"""Tests for agents/navigation.py: the deterministic planners, `walk_to`, and the dismissal macros.

The planners are tested on bare grids, and against the collision map the FireRed
adapter reads from RAM (through a fake mGBA). `walk_to` and the macros are driven
press by press against NavWorld, a tiny overworld that obeys its own walls and can
spring occupied tiles, ledges, doors, dialogue, yes/no menus, and battles.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from agents.harness.tools import Interrupted, ToolError
from agents.navigation import astar_path, bfs_path, dismiss_dialogue, dismiss_menu, dismiss_overlays, enterable, walk_to
from environments.pokemon_firered import FireRedConfig, FireRedEnv
from environments.pokemon_firered import symbols as sym
from environments.protocol import Observation, ObservationMode
from tests.fake_gba import SAVE_BLOCK1, FakeGBA

DIRS = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
KEYS = {"up": "UP", "down": "DOWN", "left": "LEFT", "right": "RIGHT", "confirm": "A", "cancel": "B", "wait": "WAIT"}

OPEN = [".....", ".....", "....."]
WALLS = [".....", ".#.#.", "....."]
PILLAR = ["#####", "#...#", "#.#.#", "#...#", "#####"]


# The planners


def check_path(grid, path, start, goal, blocked=()):
    assert path[0] == start and path[-1] == goal
    for a, b in zip(path, path[1:]):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
        assert enterable(grid, ".", b, blocked)


def test_bfs_and_astar_find_a_shortest_path_around_the_pillar():
    for planner in (bfs_path, astar_path):
        path = planner(PILLAR, ".", (1, 1), (3, 3))
        check_path(PILLAR, path, (1, 1), (3, 3))
        assert len(path) == 5  # 4 moves around the pillar at (2, 2)


def test_astar_and_bfs_agree_on_length_across_grids():
    grids = [OPEN, WALLS, PILLAR, ["#....", ".....", "....."], ["..#..", ".##..", "..#..", ".....", "..##."], ]
    for grid in grids:
        for start in [(x, y) for y, row in enumerate(grid) for x, c in enumerate(row) if c == "."]:
            for goal in [(x, y) for y, row in enumerate(grid) for x, c in enumerate(row) if c == "."]:
                bfs, astar = bfs_path(grid, ".", start, goal), astar_path(grid, ".", start, goal)
                assert (bfs is None) == (astar is None)
                if bfs is not None:
                    assert len(bfs) == len(astar)


def test_planners_are_deterministic():
    grid = ["..#..", ".##..", "..#..", ".....", "..##."]
    expected = astar_path(grid, ".", (0, 0), (4, 4))
    assert expected is not None
    for _ in range(5):
        assert astar_path(grid, ".", (0, 0), (4, 4)) == expected
        assert bfs_path(grid, ".", (0, 0), (4, 4)) == bfs_path(grid, ".", (0, 0), (4, 4))


def test_unreachable_or_blocked_goal_returns_none():
    split = [".#.", "###", ".#."]  # (0, 0) and (0, 2) are walkable but walled off from each other
    assert bfs_path(split, ".", (0, 0), (0, 2)) is None
    assert astar_path(split, ".", (0, 0), (0, 2)) is None
    assert astar_path(OPEN, ".", (0, 0), (1, 0), blocked={(1, 0), (0, 1), (1, 1), (2, 1)}) is None


def test_a_wall_goal_is_no_path_and_start_equals_goal_is_one_tile():
    assert astar_path(WALLS, ".", (0, 0), (1, 1)) is None
    assert bfs_path(OPEN, ".", (2, 1), (2, 1)) == [(2, 1)]
    assert astar_path(OPEN, ".", (2, 1), (2, 1)) == [(2, 1)]


def test_blocked_tiles_force_a_detour():
    path = astar_path(OPEN, ".", (0, 0), (2, 0), blocked={(1, 0)})
    check_path(OPEN, path, (0, 0), (2, 0), blocked={(1, 0)})
    assert len(path) == 5  # down, across, up: 4 moves instead of 2


def test_the_pathfinder_runs_on_firered_ram_collision_map():
    """The grid the adapter reports is the map's collision cells in RAM; plan over it."""
    fake = FakeGBA(Path("unused.gba"))
    fake._write(SAVE_BLOCK1 + sym.SB1_POS_X, struct.pack("<hh", 1, 1))
    fake._sync_player_object()
    env = FireRedEnv(
        FireRedConfig(Path("unused.gba"), Path("unused.state"), ObservationMode.STRUCTURED),
        make_emulator=lambda _: fake,
    )
    state = env.observe().state
    grid, walkable = state["grid"], state["walkable"]
    assert grid == ["#....", ".....", "....."]  # the RAM map: a wall at (0, 0), the rest open
    assert state["position"] == [1, 1]
    path = astar_path(grid, walkable, (4, 2), (0, 1))
    check_path(grid, path, (4, 2), (0, 1))
    assert len(path) == 6 and len(bfs_path(grid, walkable, (4, 2), (0, 1))) == 6
    assert astar_path(grid, walkable, (4, 2), (0, 0)) is None  # the wall tile itself


# A tiny overworld for driving the tools


class NavWorld:
    """Obeys its own walls. `occupied` tiles look walkable in the grid but refuse the
    player; `ledges` slide the player one more tile; `doors` change the map;
    `dialogue_at` / `menu_at` / `battle_at` spring when stepped on."""

    def __init__(self, rows, start, *, occupied=(), ledges=None, doors=None, dialogue_at=None, menu_at=None, battle_at=()):
        self.rows, self.pos, self.facing = rows, start, "DOWN"
        self.occupied = set(occupied)
        self.ledges, self.doors = ledges or {}, doors or {}
        self.dialogue_at, self.menu_at, self.battle_at = dialogue_at or {}, menu_at or {}, set(battle_at)
        self.context, self.map = "overworld", "m"
        self.screens_left, self.busy_left, self.menu = 0, 0, None
        self.presses, self.visited = 0, [start]

    def walkable(self, tile):
        x, y = tile
        return 0 <= y < len(self.rows) and 0 <= x < len(self.rows[y]) and self.rows[y][x] == "."

    def observation(self):
        state = {
            "context": self.context,
            "map": self.map,
            "position": list(self.pos),
            "facing": self.facing,
            "grid": list(self.rows),
            "walkable": ".",
            "places": [],
        }
        if self.context == "dialogue":
            state["dialogue"] = {"text": "A sign.", "more": self.screens_left > 1}
        if self.context == "menu":
            state["menu"] = {"prompt": "Choose!", "options": self.menu["options"], "cursor": self.menu["cursor"]}
        return Observation(ObservationMode.STRUCTURED, self.presses, None, state)

    def press(self, key):
        self.presses += 1
        if self.context == "dialogue":
            if key in ("A", "B"):
                self.screens_left -= 1
                if self.screens_left <= 0:
                    self.context = "overworld"
        elif self.context == "menu":
            if key == "B" and self.menu["cancel_closes"]:
                self.context = "overworld"
            elif key in ("UP", "DOWN"):
                self.menu["cursor"] = (self.menu["cursor"] + (1 if key == "DOWN" else -1)) % len(self.menu["options"])
            elif key == "A" and self.menu["cursor"] == len(self.menu["options"]) - 1:  # answered NO
                self.context = "overworld"
        elif self.context == "busy":
            if key == "WAIT":
                self.busy_left -= 1
                if self.busy_left <= 0:
                    self.context = "overworld"
        elif self.context == "battle":
            pass  # these tests never end the battle
        elif key == "WAIT":
            pass
        elif key in DIRS:
            self.facing = key
            dx, dy = DIRS[key]
            target = (self.pos[0] + dx, self.pos[1] + dy)
            if self.walkable(target) and target not in self.occupied:
                self.pos = target
                if target in self.ledges:
                    ldx, ldy = DIRS[self.ledges[target]]
                    slide = (target[0] + ldx, target[1] + ldy)
                    if self.walkable(slide) and slide not in self.occupied:
                        self.pos = slide
                self.visited.append(self.pos)
                if self.pos in self.doors:
                    self.map = self.doors[self.pos]
                elif self.pos in self.dialogue_at:
                    self.context, self.screens_left = "dialogue", self.dialogue_at[self.pos]
                elif self.pos in self.menu_at:
                    spec = self.menu_at[self.pos]
                    self.context = "menu"
                    self.menu = {"options": list(spec["options"]), "cancel_closes": spec["cancel_closes"], "cursor": 0}
                elif self.pos in self.battle_at:
                    self.context = "battle"
        return self.observation()


def drive(world, steps, limit=400):
    """Run a tool generator against `world` one press at a time. Returns (result, error)."""
    try:
        action = next(steps)
        for _ in range(limit):
            action = steps.send(world.press(action.key))
    except StopIteration as done:
        return done.value, None
    except (ToolError, Interrupted) as error:
        return None, error
    raise AssertionError("the tool did not finish")


def walk(world, x, y, **kwargs):
    return drive(world, walk_to(world.observation(), x, y, KEYS, **kwargs))


# walk_to


def test_walk_to_reaches_the_target_in_the_fewest_presses():
    world = NavWorld(OPEN, (0, 0))
    result, error = walk(world, 4, 2)
    assert error is None and result == "arrived at [4, 2]"
    assert world.pos == (4, 2) and world.presses == 6  # the Manhattan distance, no wasted turns


def test_walk_to_routes_around_walls():
    world = NavWorld(WALLS, (0, 0))
    result, error = walk(world, 4, 0)
    assert error is None and result == "arrived at [4, 0]"
    assert world.presses == len(astar_path(WALLS, ".", (0, 0), (4, 0))) - 1
    assert all(world.rows[y][x] == "." for x, y in world.visited)


def test_walk_to_marks_an_occupied_tile_blocked_and_goes_around():
    world = NavWorld(["....", "...."], (0, 0), occupied={(1, 0)})
    result, error = walk(world, 3, 0)
    assert error is None and result == "arrived at [3, 0]"
    assert (1, 0) not in world.visited  # the two presses into it were the only waste
    assert world.presses == 2 + 5  # two misses, then the 5-move detour through row 1


def test_walk_to_dismisses_a_text_box_on_the_way_and_still_arrives():
    world = NavWorld(["...."], (0, 0), dialogue_at={(2, 0): 3})
    result, error = walk(world, 3, 0)
    assert error is None and result == "arrived at [3, 0]"
    assert world.presses == 2 + 3 + 1  # two steps, three confirms to page the box away, one more step
    assert world.context == "overworld"


def test_walk_to_cancels_a_yes_no_menu_on_the_way():
    world = NavWorld(["...."], (0, 0), menu_at={(2, 0): {"options": ["YES", "NO"], "cancel_closes": True}})
    result, error = walk(world, 3, 0)
    assert error is None and result == "arrived at [3, 0]"
    assert world.presses == 2 + 1 + 1


def test_walk_to_answers_no_when_cancel_does_not_close_the_menu():
    world = NavWorld(["...."], (0, 0), menu_at={(2, 0): {"options": ["YES", "NO"], "cancel_closes": False}})
    result, error = walk(world, 3, 0)
    assert error is None and result == "arrived at [3, 0]"
    assert world.presses == 2 + 3 + 1  # B, then DOWN to NO, then A


def test_walk_to_is_interrupted_by_a_battle():
    world = NavWorld(["...."], (0, 0), battle_at={(2, 0)})
    result, error = walk(world, 3, 0)
    assert result is None and isinstance(error, Interrupted)
    assert world.pos == (2, 0) and world.presses == 2  # it stopped pressing the moment the battle started


def test_walk_to_fails_fast_on_an_unreachable_or_walled_target():
    world = NavWorld([".#.", "###", ".#."], (0, 0))
    result, error = walk(world, 0, 2)
    assert result is None and isinstance(error, ToolError) and "no path" in str(error)
    result, error = walk(world, 1, 0)
    assert result is None and isinstance(error, ToolError) and "not a walkable tile" in str(error)
    assert world.presses == 0


def test_walk_to_replans_from_where_a_ledge_slides_the_player():
    world = NavWorld(["...."], (0, 0), ledges={(1, 0): "RIGHT"})
    result, error = walk(world, 3, 0)
    assert error is None and result == "arrived at [3, 0]"
    assert world.presses == 2  # the ledge carried it from (1, 0) to (2, 0)


def test_walk_to_returns_when_a_door_changes_the_map():
    world = NavWorld(["...."], (0, 0), doors={(3, 0): "town"})
    result, error = walk(world, 3, 0)
    assert error is None and result == "went through to town"


def test_walk_to_needs_a_grid_and_directions():
    world = NavWorld(OPEN, (0, 0))
    observation = world.observation()
    observation.state.pop("grid")
    result, error = drive(world, walk_to(observation, 1, 0, KEYS))
    assert isinstance(error, ToolError) and "no grid" in str(error)
    result, error = drive(world, walk_to(world.observation(), 1, 0, {"up": "UP"}))
    assert isinstance(error, ToolError) and "no down" in str(error)


# The dismissal macros


def test_dismiss_dialogue_pages_through_every_screen():
    world = NavWorld(OPEN, (0, 0))
    world.context, world.screens_left = "dialogue", 3
    result, error = drive(world, dismiss_dialogue(world.observation(), KEYS))
    assert error is None and result == "dialogue dismissed after 3 confirm(s)"
    assert world.presses == 3 and world.context == "overworld"


def test_dismiss_dialogue_gives_up_instead_of_spinning_and_never_presses_on_the_overworld():
    world = NavWorld(OPEN, (0, 0))
    world.context, world.screens_left = "dialogue", 100
    result, error = drive(world, dismiss_dialogue(world.observation(), KEYS, max_presses=5))
    assert result is None and isinstance(error, ToolError) and "still up after 5" in str(error)
    assert world.presses == 5
    world2 = NavWorld(OPEN, (0, 0))
    result, error = drive(world2, dismiss_dialogue(world2.observation(), KEYS))
    assert error is None and result == "no dialogue open" and world2.presses == 0


def test_dismiss_dialogue_is_interrupted_by_a_battle():
    world = NavWorld(OPEN, (0, 0))
    world.context = "battle"
    result, error = drive(world, dismiss_dialogue(world.observation(), KEYS))
    assert result is None and isinstance(error, Interrupted) and world.presses == 0


def test_dismiss_menu_cancels_a_yes_no_prompt():
    world = NavWorld(OPEN, (0, 0))
    world.context, world.menu = "menu", {"options": ["YES", "NO"], "cancel_closes": True, "cursor": 0}
    result, error = drive(world, dismiss_menu(world.observation(), KEYS))
    assert error is None and result == "menu dismissed after 1 press(es)"
    assert world.context == "overworld"


def test_dismiss_menu_falls_back_to_no_when_cancel_does_not_close_it():
    world = NavWorld(OPEN, (0, 0))
    world.context, world.menu = "menu", {"options": ["YES", "NO"], "cancel_closes": False, "cursor": 0}
    result, error = drive(world, dismiss_menu(world.observation(), KEYS))
    assert error is None and result == "menu dismissed after 3 press(es)"  # B, DOWN to NO, A
    assert world.context == "overworld"


def test_dismiss_overlays_waits_out_a_busy_lock_and_stops_on_the_overworld():
    world = NavWorld(OPEN, (0, 0))
    world.context, world.busy_left = "busy", 2
    result, error = drive(world, dismiss_overlays(world.observation(), KEYS))
    assert error is None and result == "overlays dismissed after 2 press(es)"
    assert world.presses == 2 and world.context == "overworld"
    world2 = NavWorld(OPEN, (0, 0))
    result, error = drive(world2, dismiss_overlays(world2.observation(), KEYS))
    assert error is None and result == "nothing to dismiss" and world2.presses == 0
    world3 = NavWorld(OPEN, (0, 0))
    world3.context = "battle"
    result, error = drive(world3, dismiss_overlays(world3.observation(), KEYS))
    assert result is None and isinstance(error, Interrupted) and world3.presses == 0
