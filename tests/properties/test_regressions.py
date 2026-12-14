"""One property per bug fixed on firered-roles. Each docstring names the fix commit it guards.

`tests/properties/mutants.py` re-introduces each bug (the pre-fix code) and checks that
the named test then fails; see docs/invariants.md for the counterexamples Hypothesis found.
"""

from __future__ import annotations

import json
import string
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from agents.common import first_json_object
from agents.continual import ContinualHarness
from agents.harness import tools
from agents.harness.player import CrystalHarness
from agents.harness.specialists import Specialists
from agents.knowledge import STOPWORDS, Knowledge
from agents.models import OllamaChat, ScriptedModel
from agents.react import ReAct
from agents.reflexion import Reflexion
from agents.protocol import TrialOutcome
from agents.voyager.skills import SkillError, parse
from environments.gridworld import GridWorld
from environments.lineworld import LineWorld
from environments.protocol import Press
from environments.roles import DEFAULT_CONTROLS
from evaluation.goals import Goal
from experiments.run import file_hashes, make_player
from tests.properties.support import Grid, bfs, drive, grids

KEYS = dict(DEFAULT_CONTROLS)


# Battle rules (0bac220)

@st.composite
def battles(draw, with_catch: bool):
    hp = draw(st.integers(1, 5))
    kinds = ["attack", "flee", "item"] + (["catch"] if with_catch else [])
    options = [
        {"id": f"o{i}", "kind": draw(st.sampled_from(kinds)), "power": draw(st.integers(0, 6)), "uses_left": draw(st.integers(0, 3))}
        for i in range(draw(st.integers(1, 5)))
    ]
    if with_catch and not any(o["kind"] == "catch" for o in options):
        options[0]["kind"] = "catch"
    return {"options": options, "cursor": 0, "opponent": {"hp": hp, "max_hp": 5}}


def _battle(battle, goal):
    handled = Specialists(ScriptedModel(lambda m: "{}")).battle({"battle": battle, "context": "battle"}, KEYS, goal)
    event = next(e for e in handled.events if e["type"] == "battle")
    return handled, event


@given(battles(with_catch=False))
def test_catch_with_no_catch_option_falls_back_to_defeat(battle):
    """0bac220: a catch goal on a menu with no catch option plays as defeat instead of stalling.

    If any option still has uses, the harness must choose one (never press cancel or confirm blind)."""
    handled, event = _battle(battle, "catch")
    if any(o["uses_left"] > 0 for o in battle["options"]):
        assert event["choice"] is not None, event
        assert event["goal"] == "defeat"


@given(battles(with_catch=True))
def test_catch_cancels_once_every_option_is_removed(battle):
    """0bac220: under catch, when the rules remove every option the harness backs out, never confirming the cursor."""
    handled, event = _battle(battle, "catch")
    if event["choice"] is None:
        assert event["press"] == KEYS["cancel"]
        assert next(handled.run.steps) == Press(KEYS["cancel"])


# Door coordinates (0bac220)

@st.composite
def maps_with_places(draw):
    rows = draw(grids())
    cells = [(x, y) for y, row in enumerate(rows) for x in range(len(row))]
    spots = draw(st.lists(st.sampled_from(cells), min_size=1, max_size=4, unique=True))
    places = [{"id": f"p{i}", "role": draw(st.sampled_from(["door", "person", "item", "object"])), "position": list(s)} for i, s in enumerate(spots)]
    return rows, places


@given(maps_with_places(), st.data())
def test_coordinates_of_a_place_resolve_to_that_place(scene, data):
    """0bac220: naming a door by its tile resolves to the door's role (so it gets walk-into-it handling)."""
    rows, places = scene
    place = data.draw(st.sampled_from(places))
    state = {"grid": rows, "position": [0, 0], "places": places}
    assert tools.resolve_target({"position": place["position"]}, state) == tools.resolve_target({"place": place["id"]}, state)


# Navigator (8002866)

@st.composite
def scene_with_person(draw):
    rows = [list(r) for r in draw(grids(4, 7))]
    cells = [(x, y) for y, r in enumerate(rows) for x in range(len(r))]
    start = draw(st.sampled_from(cells))
    person = draw(st.sampled_from([c for c in cells if c != start]))
    rows[start[1]][start[0]] = "."
    rows[person[1]][person[0]] = "#"  # the grid shows a person as a blocked tile
    return ["".join(r) for r in rows], start, person


@given(scene_with_person(), st.sampled_from(["person", "object"]))
def test_go_to_a_person_or_object_stops_next_to_it(scene, role):
    """8002866: `go_to` a person or object targets an adjacent tile, facing it, and never ends on or inside it."""
    rows, start, person = scene
    place = {"id": "who", "role": role, "position": list(person)}
    grid = Grid(rows, start, places=[place], occupied={person})
    steps = tools.tool_steps("go_to", {"place": "who"}, grid.observation(), KEYS, set(tools.DELTAS) | set(KEYS.values()))
    result, error = drive(grid, steps)
    near = [t for t in ((person[0] + dx, person[1] + dy) for dx, dy in tools.DELTAS.values()) if grid.walkable(t)]
    reachable = bfs(rows, start, set(near)) is not None or start in near
    if reachable:
        assert error is None, error
        assert abs(grid.pos[0] - person[0]) + abs(grid.pos[1] - person[1]) == 1
        facing = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}[grid.facing]
        assert facing == (person[0] - grid.pos[0], person[1] - grid.pos[1])
    else:
        assert error is not None
    assert person not in grid.visited


@given(grids(), st.data())
def test_an_occupied_goal_tile_raises_a_tool_error_quickly(rows, data):
    """8002866: a walkable-looking goal tile that will not take the player fails with ToolError, not after pushing for 150 presses."""
    cells = [(x, y) for y, r in enumerate(rows) for x in range(len(r)) if r[x] == "."]
    if len(cells) < 2:
        return
    start, goal = data.draw(st.sampled_from(cells)), data.draw(st.sampled_from(cells))
    if start == goal:
        return
    grid = Grid(rows, start, occupied={goal})
    if bfs(rows, start, {goal}) is None:
        return
    steps = tools.tool_steps("go_to", {"position": list(goal)}, grid.observation(), KEYS, set(KEYS.values()))
    _, error = drive(grid, steps)
    assert isinstance(error, tools.ToolError)
    assert grid.presses <= 4 * (len(rows) + len(rows[0])), grid.presses


# Knowledge query (0b40315)

WORD = st.text(string.ascii_lowercase, min_size=2, max_size=6).filter(lambda w: w not in STOPWORDS)


@given(st.lists(WORD, min_size=1, max_size=4), st.lists(st.sampled_from(sorted(STOPWORDS)), min_size=1, max_size=6), st.lists(st.sampled_from(sorted(STOPWORDS)), max_size=5))
def test_stopwords_never_make_a_node_relevant(about, query_stopwords, node_stopwords):
    """0b40315: a query of only stopwords (the, of, to ...) selects no node, even when node text is full of them."""
    backbone = {"nodes": {"place": {"role": "place", "about": " ".join(node_stopwords + about)}}, "edges": [], "recipes": {}}
    shown = Knowledge(backbone).show(" ".join(query_stopwords))
    assert shown.nodes == () and shown.text == ""


# ReAct / Reflexion (51cf63e, dd732ca, 87ed3f0)

def _react_action(output: str):
    env = LineWorld()
    player = ReAct(ScriptedModel(lambda m: output))
    player.start_trial("go")
    return player.decide(env.reset(), env.legal_actions())


@given(st.text(string.ascii_letters + " ,.", min_size=1, max_size=40))
def test_react_action_label_must_start_a_line(thought):
    """51cf63e: "action:" inside a thought is not the Action line; with no Action line the retry asks for one."""
    decision = _react_action(f"Thought 1: {thought} the best action: RIGHT")
    assert decision.trace["action_retry"] is True


@given(st.integers(0, 6), st.integers(0, 6))
def test_reflexion_window_of_n_keeps_at_most_n(failures, size):
    """dd732ca: memory_size=n puts at most n reflections in the prompt; 0 puts none (xs[-0:] is everything)."""
    player = Reflexion(ScriptedModel(lambda m: "Plan: a.\nAction: LEFT"), memory_size=size)
    env = LineWorld()
    for _ in range(failures):
        player.start_trial("go")
        player.decide(env.reset(), env.legal_actions())
        player.end_trial(TrialOutcome(False, "max_steps", 1))
    player.start_trial("go")
    assert [r.id for r in player._in_context] == [f"r{i}" for i in range(failures)][max(failures - size, 0):]
    assert len(player._in_context) <= size


@given(st.text(string.ascii_letters + string.digits + " _-", min_size=1, max_size=30).filter(lambda s: s.strip()))
def test_react_keeps_an_invalid_action_as_written(text):
    """87ed3f0: an invalid action stays in the history as the model wrote it (no "(invalid: ...)" marker to copy) and the next observation answers it."""
    env = LineWorld()
    player = ReAct(ScriptedModel(lambda m: f"Thought 1: hm\nAction 1: {text}"))
    player.start_trial("go")
    first = player.decide(env.reset(), env.legal_actions())
    if first.action is not None:
        return
    assert "invalid" not in player._turns[-1].action.lower() or "invalid" in text.lower()
    assert player._turns[-1].action == text.strip().splitlines()[0][:80]
    player.decide(env.observe(), env.legal_actions())
    assert player._turns[-1].observation.startswith("Invalid action:")


# JSON replies and malformed args (67812c4, ba2883b)

JSON_DICTS = st.dictionaries(st.text(string.ascii_lowercase, min_size=1, max_size=5), st.one_of(st.integers(), st.text(max_size=8), st.booleans(), st.none()), max_size=4)


@given(JSON_DICTS, st.text(string.ascii_letters + '{},:" ', max_size=30))
def test_first_json_object_ignores_what_follows(obj, tail):
    """67812c4: the first complete JSON object is read even when the model keeps writing (`{...}}, "x": ...`)."""
    assert first_json_object(json.dumps(obj) + tail) == obj
    assert first_json_object("prefix " + json.dumps(obj) + "}" + tail) == obj


ANY_JSON = st.recursive(st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=6), lambda c: st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=4), c, max_size=3), max_leaves=6)


@given(ANY_JSON, ANY_JSON, ANY_JSON)
def test_harness_never_crashes_on_a_malformed_reply(tool_name, args, option):
    """ba2883b: args that are not an object, a non-integer `times`, or a boolean menu option are failures, never exceptions."""
    env = GridWorld()
    replies = [{"tool": tool_name, "args": args}, {"tool": "press", "args": {"key": "A", "times": option}}, {"tool": "go_to", "args": args}, {"tool": "press", "args": args}]
    for reply in replies:
        player = CrystalHarness(ScriptedModel(lambda m, r=reply: json.dumps(r)))
        player.start_trial("go")
        player.decide(env.reset(), env.legal_actions())
    menu = {"context": "menu", "menu": {"prompt": "?", "options": ["a", "b", "c"], "cursor": 0}}
    from environments.protocol import Observation, ObservationMode

    player = CrystalHarness(ScriptedModel(lambda m: json.dumps({"option": True})))
    player.start_trial("go")
    decision = player.decide(Observation(ObservationMode.STRUCTURED, 0, None, menu), env.legal_actions())
    assert decision.action is None or decision.action.key == "A"  # option True must pick index 0 (confirm), not 1 (down)


# Voyager (99e1b32)

IDENT = st.text(string.ascii_lowercase, min_size=1, max_size=6)


@given(IDENT, st.integers(0, 3), st.sampled_from(["repeat 2:", "until x == 3 (max 4):"]))
def test_a_skill_may_not_call_itself(name, depth, header):
    """99e1b32: `call <own name>` is a parse error at any nesting depth."""
    lines = [f"skill {name}"]
    for level in range(depth):
        lines.append("  " * level + header)
    lines.append("  " * depth + f"call {name}")
    with pytest.raises(SkillError, match="calls itself"):
        parse("\n".join(lines), ["LEFT", "RIGHT"])


# Continual skill_as_tool (52d1582)

@given(IDENT.filter(lambda n: n not in ("press", "run_skill", "write_memory", "refine")))
def test_skill_as_tool_runs_a_skill_named_as_the_tool(name):
    """52d1582: with skill_as_tool, {"tool": <library skill>} runs that skill; without it the reply is rejected and nothing is pressed."""
    for on in (False, True):
        player = ContinualHarness(ScriptedModel(lambda m: json.dumps({"tool": name, "args": {}, "why": "go"})), skill_as_tool=on)
        env = LineWorld()
        player.start_trial("go")
        player._keys = [a.key for a in env.legal_actions()]
        player.harness.add_skill(parse(f"skill {name}\nRIGHT x2", player._keys), "walk", "works", 1, "test")
        decision = player.decide(env.reset(), env.legal_actions())
        assert (decision.action == Press("RIGHT")) is on


# Ollama client (7197771, 0fc0533)

class _Reply:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, *a):
        return json.dumps({"message": {"content": "x"}}).encode()


@given(st.integers(0, 10**6), st.integers(1, 8), st.integers(256, 65536))
def test_ollama_seeds_count_up_and_ask_for_the_configured_context(seed, calls, context):
    """7197771, 0fc0533: each call takes the next seed (so trials differ but a run replays) and every request carries num_ctx."""
    import urllib.request
    from unittest import mock

    seen = []

    def fake(request, timeout=None):
        seen.append(json.loads(request.data)["options"])
        return _Reply(request.data)

    with mock.patch.object(urllib.request, "urlopen", fake):
        client = OllamaChat("m", seed=seed, context_length=context)
        for _ in range(calls):
            client.chat([], think=False)
    assert [o["seed"] for o in seen] == [seed + i for i in range(calls)]
    assert all(o["num_ctx"] == context for o in seen)


# Run config hashes and a hermetic missing-backbone message (0bac220, 2928d26)

@given(st.binary(max_size=64))
def test_file_hashes_match_the_files(tmp_path_factory, content):
    """0bac220: the run config's hash of a file is its SHA-256, and a missing file is None."""
    import hashlib

    folder = tmp_path_factory.mktemp("h")
    path = folder / "rom.bin"
    path.write_bytes(content)
    spec = {"environment": {"rom": str(path), "state": str(folder / "absent.ss1")}, "agent": {}}
    assert file_hashes(spec) == {str(path): hashlib.sha256(content).hexdigest(), str(folder / "absent.ss1"): None}


@given(st.text(string.ascii_lowercase, min_size=1, max_size=12))
def test_a_missing_backbone_names_the_command_for_that_path(tmp_path_factory, stem):
    """2928d26: the missing-backbone error holds for any absent path, so it cannot depend on which generated files the repo happens to contain."""
    path = tmp_path_factory.mktemp("b") / f"{stem}.json"
    with pytest.raises(FileNotFoundError) as error:
        make_player({"name": "direct", "backbone": str(path)}, ScriptedModel(lambda m: ""))
    assert "python -m evaluation.brief" in str(error.value) and f"--out {path}" in str(error.value)


# Found by this PR's properties

def test_a_goal_with_no_success_condition_is_rejected():
    """This PR: Goal.is_met uses all() over the named keys, so `success: {}` was met before the first step and scored a free success."""
    with pytest.raises(ValueError, match="no success condition"):
        Goal("empty", "do nothing", {})


def test_a_place_id_ending_in_a_period_parses_back():
    """#48: parse_tool_call stripped the sentence-final period, so a listed id ending in "." could never be named."""
    from agents.harness.calls import parse_tool_call

    call = parse_tool_call("go_to door.", legal_keys=["A"], place_ids=["door."])
    assert call.args == {"place": "door."}
    # The period a small model adds after an ordinary id is still dropped.
    assert parse_tool_call("go_to door_0.", legal_keys=["A"], place_ids=["door_0"]).args == {"place": "door_0"}
    # When both are listed, the id the text spells out wins.
    assert parse_tool_call("talk_to door.", legal_keys=["A"], place_ids=["door", "door."]).args == {"place": "door."}
    assert parse_tool_call("talk_to door", legal_keys=["A"], place_ids=["door", "door."]).args == {"place": "door"}
    # A period after a space belongs to the sentence, not the id.
    assert parse_tool_call("go_to door .", legal_keys=["A"], place_ids=["door", "door."]).args == {"place": "door"}
