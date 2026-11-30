"""Invariants the code relies on without checking. Each docstring says why a break would corrupt results."""

from __future__ import annotations

import inspect
import itertools
import json
import math
import string
from pathlib import Path

import pytest
from hypothesis import example, given, settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from agents.common import parse_action
from agents.continual import ContinualHarness
from agents.direct import DirectPolicy
from agents.harness import CrystalHarness, tools
from agents.harness.calls import ToolCall, ToolCallError, parse_tool_call
from agents.knowledge import Knowledge
from agents.models import ModelCall, ScriptedModel
from agents.protocol import Decision, Review
from agents.react import ReAct
from agents.reflexion import Reflexion
from agents.reflexion.insights import ADD, AGREE, EDIT, REMOVE, InsightSet, Op
from agents.reflexion.trajectories import Trajectory, TrajectoryStore
from agents.retrieval import MemoryParams, Policy, Stats
from agents.voyager import Voyager
from environments.gridworld import MAPS, GridWorld
from environments.lineworld import LineWorld, LineWorldConfig
from environments.protocol import ObservationMode, Press
from evaluation.goals import Chain, Goal, Level
from evaluation.runner import Budgets, run
from tests.properties.support import KEYS, Grid, bfs, drive, grids

# Navigator


def _cells(rows):
    return [(x, y) for y, row in enumerate(rows) for x in range(len(row))]


@given(grids(2, 7), st.data(), st.integers(0, 3))
def test_find_path_is_a_shortest_walkable_route_to_a_goal(rows, data, extra_blocked):
    """A path starts at start, ends in a goal, steps one tile at a time over walkable unblocked tiles, and is shortest;
    None exactly when no goal is reachable. A bad path sends the player into walls and wastes the step budget."""
    cells = _cells(rows)
    start = data.draw(st.sampled_from(cells))
    goals = set(data.draw(st.lists(st.sampled_from(cells), min_size=2, max_size=5)))
    open_cells = [c for c in cells if rows[c[1]][c[0]] == "." and c != start] or [start]
    blocked = set(data.draw(st.lists(st.sampled_from(open_cells), max_size=extra_blocked + 5))) - {start}
    path = tools.find_path(rows, ".", start, goals, blocked)
    expected = bfs(rows, start, goals, blocked)
    if expected is None:
        assert path is None
        return
    assert path[0] == start and path[-1] in goals and len(path) - 1 == expected
    for a, b in zip(path, path[1:]):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
    for tile in path[1:-1]:
        assert rows[tile[1]][tile[0]] == "." and tile not in blocked


@given(grids(), st.data())
def test_go_to_ends_on_the_target_or_says_there_is_no_path(rows, data):
    """go_to over a grid that obeys its walls ends exactly on the requested tile when one is reachable, else raises ToolError;
    every press is one counted environment step."""
    open_cells = [c for c in _cells(rows) if rows[c[1]][c[0]] == "."]
    if not open_cells:
        return
    start, target = data.draw(st.sampled_from(open_cells)), data.draw(st.sampled_from(open_cells))
    grid = Grid(rows, start)
    steps = tools.tool_steps("go_to", {"position": list(target)}, grid.observation(), KEYS, set(KEYS.values()))
    result, error = drive(grid, steps)
    if bfs(rows, start, {target}) is None:
        assert isinstance(error, tools.ToolError)
    else:
        assert error is None and grid.pos == target
        assert grid.presses >= len(grid.visited) - 1
        assert all(grid.walkable(t) for t in grid.visited)


def test_find_path_exhaustive_over_every_3x3_grid():
    """Exhaustive finite-domain check: all 512 grids of 3x3, every start and every single goal, against breadth-first search.
    Includes goals on walls (a door tile), which find_path admits as the final step."""
    checked = 0
    for bits in range(512):
        rows = ["".join("#" if bits >> (3 * y + x) & 1 else "." for x in range(3)) for y in range(3)]
        cells = _cells(rows)
        for start, goal in itertools.product(cells, cells):
            path = tools.find_path(rows, ".", start, {goal}, set())
            expected = bfs(rows, start, {goal})
            assert (path is None) == (expected is None), (rows, start, goal)
            if path:
                assert len(path) - 1 == expected and path[0] == start and path[-1] == goal
                assert all(rows[y][x] == "." for x, y in path[1:-1])
            checked += 1
    assert checked == 512 * 81


@given(st.sampled_from(sorted(KEYS.values())[:4]), st.integers(-5, 40))
def test_press_expands_to_exactly_the_counted_number_of_presses(key, times):
    """Expanding `press` yields 1 to MAX_PRESS_TIMES presses (clamped), and ToolRun counts each one. The runner's step
    count and every cost-to-goal number are these counts."""
    steps = tools.tool_steps("press", {"key": key, "times": times}, _obs(), KEYS, set(KEYS.values()))
    run = tools.ToolRun("model", "press", {}, steps)
    seen = 0
    obs = _obs()
    while isinstance(out := run.advance(obs), Press):
        seen += 1
        assert out.key == key
    assert seen == run.presses == max(1, min(times, tools.MAX_PRESS_TIMES)) and out.outcome == "done"


def _obs():
    return Grid(["..."], (0, 0)).observation()


# Runner: budgets, step counting, chains


class Scripted:
    """A player that follows a script of (key or None, model calls, tokens per call) and checks budgets at each decision."""

    name = "scripted"

    def __init__(self, script, budgets=None, fix_goal=None):
        self.script, self.budgets, self.index = script, budgets, 0
        self.goals: list[str] = []
        self.spent = {"steps": 0, "decisions": 0, "calls": 0, "tokens": 0}
        self.started: list[dict] = []
        self.next_goal = self._next if fix_goal else None

    def _next(self, goal):
        self.goals.append(goal)

    def mechanisms(self):
        return {}

    def start_trial(self, goal):
        self.goals.append(goal)
        self.spent = {"steps": 0, "decisions": 0, "calls": 0, "tokens": 0}

    def decide(self, observation, legal_actions):
        b, spent = self.budgets, self.spent
        if b is not None:  # the runner must not ask for a decision once any budget is used up
            assert spent["steps"] < b.max_steps and spent["decisions"] < b.decisions, spent
            assert b.max_model_calls is None or spent["calls"] < b.max_model_calls, spent
            assert b.max_tokens is None or spent["tokens"] < b.max_tokens, spent
        key, calls, tokens = self.script[self.index % len(self.script)]
        self.index += 1
        spent["decisions"] += 1
        spent["steps"] += key is not None
        spent["calls"] += calls
        spent["tokens"] += calls * tokens
        made = tuple(ModelCall("m", [], "", None, tokens, 0, 0.0) for _ in range(calls))
        return Decision(Press(key) if key else None, None, made)

    def end_trial(self, outcome):
        return Review()


@st.composite
def budgets_and_script(draw):
    caps = Budgets(
        max_steps=draw(st.integers(1, 8)),
        max_decisions=draw(st.none() | st.integers(1, 12)),
        max_model_calls=draw(st.none() | st.integers(1, 10)),
        max_tokens=draw(st.none() | st.integers(1, 12)),
    )
    script = draw(st.lists(st.tuples(st.sampled_from(["LEFT", "RIGHT", None]), st.integers(0, 3), st.integers(0, 3)), min_size=1, max_size=6))
    return caps, script


@given(case=budgets_and_script(), trials=st.integers(1, 3))
def test_runner_never_starts_a_decision_past_a_budget(case, trials, tmp_path_factory):
    """Steps and decisions never exceed their caps; model-call and token caps are checked before every decision, so they
    overshoot by at most one decision's worth. Steps equal the non-invalid decisions. A budget that leaks makes arms of a
    comparison unequal."""
    caps, script = case
    player = Scripted(script, budgets=caps)
    results = run(run_dir=tmp_path_factory.mktemp("r") / "run", env=LineWorld(LineWorldConfig(mode=ObservationMode.STRUCTURED)), player=player, goal=Goal("g", "g", {"x": 99}), budgets=caps, trials=trials)
    per_decision = max(calls for _, calls, _ in script)
    per_decision_tokens = max(calls * tokens for _, calls, tokens in script)
    for r in results:
        assert r.steps <= caps.max_steps and r.decisions <= caps.decisions
        assert r.steps + r.invalid_decisions == r.decisions
        assert not r.success
        if caps.max_model_calls is not None:
            assert r.model_calls < caps.max_model_calls + max(per_decision, 1)
        if caps.max_tokens is not None:
            assert r.prompt_tokens + r.completion_tokens < caps.max_tokens + max(per_decision_tokens, 1)
        assert r.reason in {"max_steps", "max_decisions", "max_model_calls", "max_tokens"}
        if r.reason == "max_steps":
            assert r.steps == caps.max_steps
        if r.reason == "max_decisions":
            assert r.decisions == caps.decisions
        if r.reason == "max_model_calls":
            assert r.model_calls >= caps.max_model_calls
        if r.reason == "max_tokens":
            assert r.prompt_tokens + r.completion_tokens >= caps.max_tokens


def _expected_levels(thresholds, keys, width, max_steps):
    """An independent model of the runner on LineWorld: level i is met when x == thresholds[i], judged from progress only."""
    x, level, steps = 0, 0, 0
    while True:
        while level < len(thresholds) and x == thresholds[level]:
            level += 1
        if level == len(thresholds) or steps >= max_steps:
            return level, steps
        key = keys[steps % len(keys)]
        x = max(0, x - 1) if key == "LEFT" else min(width - 1, x + 1) if key == "RIGHT" else x
        steps += 1


@given(thresholds=st.lists(st.integers(0, 5), min_size=1, max_size=4), keys=st.lists(st.sampled_from(["LEFT", "RIGHT", "A"]), min_size=1, max_size=12), carries=st.booleans())
def test_chain_levels_advance_only_when_progress_says_so_and_in_order(thresholds, keys, carries, tmp_path_factory):
    """A chain advances exactly when get_progress() satisfies the current level (re-checked after advancing), strictly in
    order, and the per-level step counts add up to the trial's steps. Advancing on a claim, or out of order, would score levels never reached."""
    width, max_steps = 6, 14
    chain = Chain("c", tuple(Level(Goal(f"l{i}", f"go {t}", {"x": t})) for i, t in enumerate(thresholds)))
    player = Scripted([(k, 0, 0) for k in keys], fix_goal=carries)
    results = run(run_dir=tmp_path_factory.mktemp("c") / "run", env=LineWorld(LineWorldConfig(width=width, mode=ObservationMode.STRUCTURED)), player=player, goal=chain, budgets=Budgets(max_steps=max_steps))
    reached, steps = _expected_levels(thresholds, keys, width, max_steps)
    r = results[0]
    assert r.levels_reached == reached and r.steps == steps
    assert r.success == (reached == len(thresholds))
    assert [row["met"] for row in r.levels] == [True] * reached + ([False] if reached < len(thresholds) else [])
    assert sum(row["steps"] for row in r.levels) == r.steps
    assert player.goals == [f"go {t}" for t in thresholds[: reached + (0 if reached == len(thresholds) else 1)]]


def test_chain_advance_exhaustive_over_every_short_key_sequence(tmp_path):
    """Exhaustive finite-domain check: every key sequence of length 1..6 over {LEFT, RIGHT, A} on a width-4 LineWorld with a
    three-level chain (including a level already met when it starts), against the independent model above (1,092 runs)."""
    thresholds, count = [0, 2, 3], 0
    for length in range(1, 7):
        for keys in itertools.product(["LEFT", "RIGHT", "A"], repeat=length):
            chain = Chain("c", tuple(Level(Goal(f"l{i}", f"go {t}", {"x": t})) for i, t in enumerate(thresholds)))
            r = run(run_dir=tmp_path / f"{count}", env=LineWorld(LineWorldConfig(width=4, mode=ObservationMode.STRUCTURED)), player=Scripted([(k, 0, 0) for k in keys]), goal=chain, budgets=Budgets(max_steps=length))[0]
            assert (r.levels_reached, r.steps) == _expected_levels(thresholds, keys, 4, length), keys
            count += 1
    assert count == 3 + 9 + 27 + 81 + 243 + 729


@given(st.dictionaries(st.sampled_from("abc"), st.integers(0, 2), min_size=1, max_size=3), st.dictionaries(st.sampled_from("abcd"), st.integers(0, 2), max_size=4))
def test_goal_is_met_exactly_when_every_named_key_matches(success, progress):
    """A goal holds iff every key it names equals the same key in progress, so extra progress keys never matter
    and a missing key is a failure (this is how every success in every table is decided)."""
    assert Goal("t", "t", success).is_met(progress) == all(k in progress and progress[k] == v for k, v in success.items())


@given(st.lists(st.tuples(st.text(string.ascii_lowercase, min_size=1, max_size=5), st.dictionaries(st.sampled_from("xy"), st.integers(0, 3), min_size=1, max_size=2), st.none() | st.integers(1, 9)), min_size=1, max_size=4))
def test_chain_config_round_trips(levels):
    """to_dict then from_dict is the identity, so the run config that records a chain re-creates it."""
    chain = Chain("c", tuple(Level(Goal(t, t, s), m) for t, s, m in levels))
    assert Chain.from_dict({"task_id": "c", **chain.to_dict()}) == chain


# Environments


class GridWorldMachine(RuleBasedStateMachine):
    """Random play on GridWorld: the world stays legal, reset restores the same world, observe changes nothing."""

    def __init__(self):
        super().__init__()
        self.env = GridWorld()
        self.first = self.env.reset()
        self.steps = 0
        self.seen = {"talked": False, "caught": False, "milestone": False}

    @rule(key=st.sampled_from(GridWorld.KEYS))
    def press(self, key):
        before = self.env.get_progress()
        result = self.env.step(Press(key))
        self.steps += 1
        assert result.observation.frame_count == self.steps

    @rule()
    def reset(self):
        assert self.env.reset() == self.first
        self.steps = 0
        self.seen = {k: False for k in self.seen}

    @invariant()
    def standing_on_a_walkable_tile(self):
        progress = self.env.get_progress()
        x, y = progress["position"]
        assert MAPS[progress["map"]][y][x] not in "#N"

    @invariant()
    def progress_flags_never_revert(self):
        progress = self.env.get_progress()
        for name in self.seen:
            assert progress[name] or not self.seen[name]
            self.seen[name] = self.seen[name] or progress[name]

    @invariant()
    def observing_is_pure(self):
        assert self.env.observe() == self.env.observe()


TestGridWorld = GridWorldMachine.TestCase
TestGridWorld.settings = settings(max_examples=40, stateful_step_count=40, deadline=None)


@given(st.integers(2, 12), st.data(), st.lists(st.sampled_from(LineWorld.KEYS), max_size=30))
def test_lineworld_reset_gives_equal_observations_after_any_play(width, data, keys):
    """Two resets under one config give equal observations (frames included), however the world was played in between:
    trials are only comparable if they start from the same world."""
    env = LineWorld(LineWorldConfig(width=width, start=data.draw(st.integers(0, width - 1))))
    first = env.reset()
    for key in keys:
        env.step(Press(key))
    assert env.reset() == first and 0 <= env.get_progress()["x"] < width
    for key in keys:
        env.step(Press(key))
        assert 0 <= env.get_progress()["x"] < width


# Retrieval math


finite = st.floats(-1e3, 1e3, allow_nan=False)


@given(st.floats(0.001, 1), st.floats(0, 1) | st.sampled_from([0.0, 1.0, 0.5, 5e-324, 1 - 2**-53]), st.sampled_from([0.0, 1.0]) | st.floats(0, 1))
def test_q_update_stays_between_the_old_q_and_the_reward(alpha, q, reward):
    """Q <- Q + alpha(r - Q) is a convex combination, so it stays within [min(Q, r), max(Q, r)] and Q stays in [0, 1] for rewards in [0, 1].
    (Floating-point rounding is covered in test_formal.py: the guarantee holds up to one ulp.)"""
    policy = Policy(utility=True, params=MemoryParams(alpha=alpha))
    stats = Stats(q=q, strength=50.0)
    _, new = policy.update(stats, reward)
    slack = 4 * math.ulp(1.0)
    assert min(q, reward) - slack <= new <= max(q, reward) + slack
    assert 0.0 <= new <= 1.0  # Q stays a probability-like score for rewards in {0, 1}

@given(st.floats(0.01, 1000), st.integers(0, 500), st.integers(0, 500), st.floats(1, 4), st.integers(0, 500))
def test_retention_decays_monotonically_and_recall_only_strengthens(strength, t1, t2, growth, last):
    """Retention exp(-t/S) is in [0, 1], never rises as time passes, never falls as strength grows; a recall multiplies S by growth >= 1
    and restarts t. A non-monotone decay would forget a note that was kept and keep one that was dropped."""
    policy = Policy(decay=True, params=MemoryParams(strength=strength, growth=growth))
    stats = Stats(q=0.5, strength=strength, last_access=last)
    early, late = sorted((t1, t2))
    r_early, r_late = policy.retention(stats, early), policy.retention(stats, late)
    assert 0 <= r_late <= r_early <= 1  # exp underflows to exactly 0.0 for t/S > ~745: still forgotten, still monotone
    assert policy.retention(Stats(0.5, strength * 2, last), late) >= r_late
    if policy.forgotten(stats, early):
        assert policy.forgotten(stats, late)
    before = stats.strength
    policy.recall(stats, late)
    assert stats.strength >= before and policy.retention(stats, late) == 1.0


@st.composite
def entries(draw):
    n = draw(st.integers(0, 8))
    out = []
    for i in range(n):
        stats = Stats(q=draw(st.floats(0, 1)), strength=draw(st.floats(1, 100)), last_access=draw(st.integers(0, 50)))
        out.append((f"k{i}", draw(st.floats(0, 1)), stats))
    return out


@given(entries(), st.integers(0, 6), st.integers(0, 120), st.booleans(), st.booleans())
def test_rank_returns_every_entry_once_and_shows_at_most_k_live_ones(rows, k, now, utility, decay):
    """Ranking is a permutation of the candidates; at most k are shown; a forgotten entry is never shown; with both switches off the order is the relevance order."""
    policy = Policy(utility=utility, decay=decay)
    ranked = policy.rank(rows, k, now)
    assert sorted(r.key for r in ranked) == sorted(key for key, _, _ in rows)
    shown = [r for r in ranked if r.shown]
    assert len(shown) <= k and not any(r.reason == "forgotten" for r in shown)
    if not (utility or decay):
        assert [r.key for r in ranked] == [key for key, _, _ in sorted(rows, key=lambda row: -row[1])]


# Knowledge rendering


WORDS = st.text(string.ascii_lowercase, min_size=1, max_size=8)


@given(
    st.dictionaries(st.from_regex(r"[a-z][a-z0-9_]{0,8}", fullmatch=True), st.tuples(WORDS, st.lists(WORDS, min_size=1, max_size=12)), min_size=1, max_size=8),
    st.lists(WORDS, min_size=1, max_size=8),
    st.integers(-8, 3),
    st.integers(1, 8),
)
def test_knowledge_section_fits_the_character_cap(nodes, query, slack, shown):
    """The rendered section never exceeds knowledge_chars (and is empty or whole lines), so a prompt stays inside the model's window."""
    backbone = {"nodes": {k: {"role": role, "about": " ".join(about)} for k, (role, about) in nodes.items()}, "edges": [[a, "next_to", b] for a, b in zip(nodes, list(nodes)[1:])], "recipes": {"how_to": " ".join(query)}}
    full = len(Knowledge(backbone, nodes=shown, max_chars=10**6).show(" ".join(query)).text)
    for max_chars in (max(full + slack, 0), full // 2):  # a cap at, just under and just over the exact size, and a tight one
        section = Knowledge(backbone, nodes=shown, max_chars=max_chars).show(" ".join(query))
        assert len(section.text) <= max_chars
        assert full <= max_chars or len(section.text) < full
        assert section.text == Knowledge(backbone, nodes=shown, max_chars=max_chars).show(" ".join(query)).text


# Parse then render


PLACE = st.from_regex(r"[A-Za-z0-9_:\-][A-Za-z0-9_.:\-]{0,6}[A-Za-z0-9_:\-]|[A-Za-z0-9_:\-]", fullmatch=True)
TOOL_CALLS = st.one_of(
    st.builds(lambda key, times: ToolCall("press", {"key": key, "times": times}), st.sampled_from(["A", "B", "UP", "START"]), st.sampled_from([1, 2, 3, tools.MAX_PRESS_TIMES]) | st.integers(1, tools.MAX_PRESS_TIMES)),
    st.builds(lambda tool, place: ToolCall(tool, {"place": place}), st.sampled_from(["go_to", "talk_to"]), PLACE),
    st.builds(lambda tool, x, y: ToolCall(tool, {"position": [x, y]}), st.sampled_from(["go_to", "talk_to"]), st.integers(-9, 99), st.integers(-9, 99)),
)


@given(TOOL_CALLS)
@example(ToolCall("press", {"key": "A", "times": 2}))
@example(ToolCall("press", {"key": "A", "times": 3}))
def test_a_tool_call_parses_back_from_its_text(call):
    """Rendering a tool call and parsing it returns the same call, so a history line shows exactly what ran."""
    assert parse_tool_call(call.text(), legal_keys=["A", "B", "UP", "START"]) == call


@given(st.sampled_from(LineWorld.KEYS), st.sampled_from(["{}", "`{}`", "**{}**", " {}. ", "'{}'"]), st.booleans())
def test_a_legal_action_parses_back_from_its_name(key, wrapper, lower):
    """Rendering a legal action as its key (decorated or lower-cased) and parsing it is the identity."""
    text = wrapper.format(key.lower() if lower else key)
    assert parse_action(text, LineWorld().legal_actions(), require_label=False) == Press(key)


@given(st.text(max_size=60))
def test_parsers_only_raise_their_declared_errors(text):
    """Model output is arbitrary: the action, tool-call and skill parsers answer with a value or their own error, never another exception."""
    from agents.voyager.skills import SkillError, parse

    parse_action(text, LineWorld().legal_actions(), require_label=True)
    for fn, error in ((lambda: parse_tool_call(text, legal_keys=["A"]), ToolCallError), (lambda: parse(text, ["A"], tools=True, parameters=True), SkillError)):
        try:
            fn()
        except error:
            pass


# Switches


def _player_classes():
    model = ScriptedModel(lambda m: "")
    return {
        "direct": lambda **kw: DirectPolicy(model, **kw),
        "react": lambda **kw: ReAct(model, **kw),
        "reflexion": lambda **kw: Reflexion(model, **kw),
        "voyager": lambda **kw: Voyager(model, **kw),
        "crystal": lambda **kw: CrystalHarness(model, **kw),
        "continual": lambda **kw: ContinualHarness(model, **kw),
    }


@pytest.mark.parametrize("name", sorted(_player_classes()))
def test_mechanisms_report_exactly_the_switches_the_config_sets(name):
    """For every boolean constructor switch that mechanisms() names, the report equals the setting: all-default configs report the
    defaults (off-by-default switches read False) and flipping a switch flips its report. The run config and the scaffolding table are built from this report."""
    make = _player_classes()[name]
    cls = type(make())
    switches = {p: s.default for p, s in inspect.signature(cls.__init__).parameters.items() if isinstance(s.default, bool)}
    base = make().mechanisms()
    checked = 0
    for switch, default in switches.items():
        if switch in base:
            assert base[switch] is default, (name, switch)
            checked += 1
            try:
                flipped = make(**{switch: not default}).mechanisms()
            except ValueError:
                continue  # a switch that needs another one (test_skills needs skill_parameters, specialists needs tools)
            assert flipped[switch] is (not default), (name, switch)
    assert checked or name == "direct", name  # the direct policy has no switches


# Memory caps


@given(st.integers(1, 6), st.lists(st.lists(st.tuples(st.sampled_from([ADD, EDIT, AGREE, REMOVE]), st.integers(1, 7), st.text(string.ascii_lowercase, min_size=1, max_size=4).map(lambda t: t + ".")), max_size=6), min_size=1, max_size=8))
def test_insight_set_never_exceeds_its_limit_and_stays_ranked(limit, rounds):
    """Whatever operations a model sends, the insight list is within its cap, importances are positive and sorted, ids are unique
    (the list is pasted into every later prompt)."""
    insights = InsightSet(limit=limit)
    for trial, ops in enumerate(rounds):
        insights.apply([Op(kind, number, text, text) for kind, number, text in ops], trial)
        items = insights.items
        assert len(items) <= limit and all(i.importance > 0 for i in items)
        assert [i.importance for i in items] == sorted((i.importance for i in items), reverse=True)
        assert len({i.id for i in items}) == len(items)


@given(st.integers(0, 5), st.integers(0, 6), st.lists(st.integers(0, 12), max_size=12))
def test_trajectory_store_keeps_the_last_capacity_trials_and_capped_turns(capacity, max_turns, lengths):
    """The store holds at most `capacity` trials (the newest) and at most `max_turns` turns each, including capacity 0 and max_turns 0."""
    store = TrajectoryStore(capacity=capacity, max_turns=max_turns)
    from agents.react.player import Turn

    for trial, n in enumerate(lengths):
        store.add(Trajectory(trial, "g", tuple(Turn("o", "t", "a") for _ in range(n)), True, "goal_met", n, "o"))
    assert [t.trial for t in store.items] == list(range(len(lengths)))[max(len(lengths) - capacity, 0):]
    assert all(len(t.turns) <= max_turns for t in store.items)
