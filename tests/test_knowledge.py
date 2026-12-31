"""Shared read-only knowledge for Direct, ReAct, Reflexion, Voyager, and Continual Harness,
and the scaffolding block in every run's config. ScriptedModel and toy worlds only: no ROM, no server."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from agents.common import render_observation
from agents.continual import ContinualHarness
from agents.direct import DirectPolicy
from agents.knowledge import Knowledge
from agents.models import ScriptedModel
from agents.protocol import TrialOutcome
from agents.react import ReAct
from agents.reflexion import Reflexion
from agents.voyager import Voyager, prompts
from environments.gridworld import GridWorld, GridWorldConfig
from environments.lineworld import LineWorld
from environments.protocol import ObservationMode
from evaluation import results as results_module
from evaluation.goals import Goal
from evaluation.runner import Budgets, run
from experiments.run import knowledge_level, make_player, run_config, scaffolding
from tests import knowledge_off

ROOT = Path(__file__).resolve().parents[1]
BACKBONE = json.loads((ROOT / "experiments/knowledge/gridworld.json").read_text())
GOAL = "Reach the milestone in town."

# Taken by running tests/knowledge_off.py on the commit before the knowledge switch existed (see that file).
OFF_DIGESTS = {
    "direct": "752163968d9bc6b5",
    "react": "d22e6d4cc48125af",
    "reflexion": "b374ea437f1f28e1",
    "voyager": "d246d2a875bd8265",
    "continual": "38dd276de7705550",
}


def grid():
    return GridWorld(GridWorldConfig(mode=ObservationMode.STRUCTURED))


def snapshot_of(env=None):
    return render_observation((env or grid()).reset())[0]


# The off switch


@pytest.mark.parametrize("name", sorted(OFF_DIGESTS))
def test_with_no_backbone_every_prompt_decision_and_trace_is_what_it_was(name):
    assert knowledge_off.SCENARIOS[name]() == OFF_DIGESTS[name]


def test_an_irrelevant_backbone_leaves_the_prompt_as_it_was():
    # nothing shares a word with this goal or this snapshot, so the section is empty and left out
    nothing = Knowledge({"nodes": {"zebra": {"role": "animal", "about": "stripes"}}, "edges": [], "recipes": {}})
    prompts_seen = []
    for knowledge in (None, nothing):
        model = ScriptedModel(lambda m: "RIGHT")
        player = DirectPolicy(model, knowledge=knowledge)
        player.start_trial("qqq")
        decision = player.decide(LineWorld().reset(), LineWorld().legal_actions())
        prompts_seen.append(model.calls[0].messages)
        assert decision.action.key == "RIGHT"
    assert prompts_seen[0] == prompts_seen[1]


# The module


def test_show_picks_what_shares_words_with_the_query_and_is_deterministic():
    knowledge = Knowledge(BACKBONE)
    shown = knowledge.show(GOAL, snapshot_of())
    assert shown.text.startswith("What you know:\n- ") and "milestone (milestone): marks progress" in shown.text
    assert "Links: " in shown.text and "milestone in town" in shown.text
    assert "how-to catching" not in shown.text  # it shared only stopwords with the milestone goal
    assert "how-to catching" in knowledge.show("Catch a creature in the grass.").text  # a recipe is included when relevant
    assert set(shown.event()) == {"nodes", "recipes", "edges", "chars"} and shown.event()["recipes"] == []
    assert shown.event()["chars"] == len(shown.text)
    assert Knowledge(copy.deepcopy(BACKBONE)).show(GOAL, snapshot_of()) == shown


def test_nothing_relevant_is_an_empty_section():
    shown = Knowledge(BACKBONE).show("qqq zzz")
    assert shown.text == "" and shown.body == "" and shown.event()["nodes"] == [] and shown.event()["chars"] == 0


def test_the_node_cap_and_the_character_cap_hold():
    wide = Knowledge(BACKBONE).show(GOAL, snapshot_of())
    one = Knowledge(BACKBONE, nodes=1).show(GOAL, snapshot_of())
    assert len(wide.nodes) == 4 and len(one.nodes) == 1
    for cap in (60, 150, 260, 400, 2000):
        shown = Knowledge(BACKBONE, max_chars=cap).show(GOAL, snapshot_of())
        assert len(shown.text) <= cap
    # items are dropped whole and in priority order (nodes, then recipes, then links), never cut in half
    tight = Knowledge(BACKBONE, max_chars=150).show(GOAL, snapshot_of())
    assert all(line.startswith(("- ", "Links: ", "What you know:")) and not line.endswith("...") for line in tight.text.splitlines())
    assert tight.nodes == wide.nodes[: len(tight.nodes)]
    assert Knowledge(BACKBONE, max_chars=20).show(GOAL, snapshot_of()).text == ""


def test_the_backbone_is_read_only_for_the_agents():
    before = copy.deepcopy(BACKBONE)
    knowledge = Knowledge(BACKBONE)
    for _ in range(3):
        knowledge.show(GOAL, snapshot_of())
    assert BACKBONE == before
    assert not any(hasattr(knowledge, name) for name in ("note", "add_recipe", "save", "add_run"))
    assert knowledge._graph.path is None and knowledge._graph.policy is None  # nothing is saved, and retrieval is not scored


# Placement in each agent's prompt


def test_direct_puts_one_section_before_the_snapshot():
    model = ScriptedModel(lambda m: "RIGHT")
    player = DirectPolicy(model, knowledge=Knowledge(BACKBONE))
    assert player.mechanisms()["knowledge"] is True and DirectPolicy(model).mechanisms()["knowledge"] is False
    player.start_trial(GOAL)
    env = grid()
    decision = player.decide(env.reset(), env.legal_actions())
    user = model.calls[0].messages[1]["content"]
    assert user.index(f"Goal: {GOAL}") < user.index("What you know:") < user.index("State:") < user.index("Legal actions:")
    assert user.count("What you know:") == 1 and "What you know" not in model.calls[0].messages[0]["content"]
    assert decision.trace == {"knowledge": Knowledge(BACKBONE).show(GOAL, snapshot_of()).event()}


def test_react_puts_the_section_in_the_user_prompt_before_the_history():
    model = ScriptedModel(lambda m: "Thought 1: go.\nAction 1: DOWN")
    player = ReAct(model, knowledge=Knowledge(BACKBONE))
    assert player.mechanisms()["knowledge"] is True and ReAct(model).mechanisms()["knowledge"] is False
    player.start_trial(GOAL)
    env = grid()
    obs = env.reset()
    for _ in range(3):
        decision = player.decide(obs, env.legal_actions())
        obs = env.step(decision.action).observation
    system, user = (model.calls[-1].messages[i]["content"] for i in (0, 1))
    assert "What you know" not in system  # relevance changes every step, so it is not in the system prompt
    assert user.index("Reply in exactly this form") < user.index("What you know:") < user.index("Observation 1:") < user.index("Observation 3:")
    assert decision.trace["knowledge"]["nodes"] and decision.trace["turn"] == 3
    assert all(c.messages[1]["content"].count("What you know:") == 1 for c in model.calls)


def test_react_tools_interface_shows_the_section_too_and_logs_it():
    def reply(messages):
        return "Thought 1: go through the door.\nAction 1: go_to door_to_town"

    model = ScriptedModel(reply)
    player = ReAct(model, action_interface="tools", knowledge=Knowledge(BACKBONE))
    player.start_trial(GOAL)
    env = grid()
    decision = player.decide(env.reset(), env.legal_actions())
    user = model.calls[0].messages[1]["content"]
    assert user.index("Reply in exactly this form") < user.index("What you know:") < user.index("Observation 1:")
    assert decision.trace["knowledge"]["nodes"]


def test_reflexion_shares_reacts_placement_and_keeps_its_own_memory_separate():
    model = ScriptedModel(lambda m: "Thought 1: go.\nAction 1: DOWN" if m[0].role == "system" else "Plan: use the door")
    player = Reflexion(model, knowledge=Knowledge(BACKBONE))
    assert player.mechanisms()["knowledge"] is True and Reflexion(model).mechanisms()["knowledge"] is False
    for trial in range(2):
        player.start_trial(GOAL)
        env = grid()
        decision = player.decide(env.reset(), env.legal_actions())
        player.end_trial(TrialOutcome(False, "max_steps", 1))
    asked = [c for c in model.calls if c.messages[0]["role"] == "system"]
    last = asked[-1].messages
    assert "Your memory for the task below" in last[0]["content"] and "What you know" not in last[0]["content"]
    assert last[1]["content"].index("What you know:") < last[1]["content"].index("Observation 1:")
    assert decision.trace["knowledge"]["nodes"] and decision.trace["reflections_in_context"]
    assert BACKBONE == json.loads((ROOT / "experiments/knowledge/gridworld.json").read_text())  # reflections went to the agent's memory only


def voyager_model(log):
    walk = "Plan:\n1) walk\nCode:\n```skill\nskill walk_right\nuntil x == 9 (max 12):\n  RIGHT\n```"

    def reply(messages):
        system = messages[0].content
        log.append(messages)
        if system.startswith(prompts.CURRICULUM[:40]):
            return "Reasoning: r.\nTask: Walk to the right end"
        if system == prompts.CRITIC:
            return '{"reasoning": "done", "success": true, "critique": ""}'
        if system == prompts.SKILL_DESCRIPTION:
            return "Walks right."
        return walk

    return ScriptedModel(reply)


def test_voyager_puts_the_section_in_the_curriculum_and_the_action_prompt_and_logs_both():
    log = []
    backbone = {"nodes": {"corridor": {"role": "place", "about": "a corridor with a far right end and a lamp"}}, "edges": [], "recipes": {}}
    player = Voyager(voyager_model(log), knowledge=Knowledge(backbone))
    assert player.mechanisms()["knowledge"] is True and Voyager(voyager_model([])).mechanisms()["knowledge"] is False
    player.start_trial("Light the lamp at the far right end of the corridor.")
    env = LineWorld()
    decision = player.decide(env.reset(), env.legal_actions())
    curriculum = next(m for m in log if m[0].content.startswith(prompts.CURRICULUM[:40]))
    action = next(m for m in log if m[0].content.startswith("You are a helpful assistant that writes skill programs"))
    assert curriculum[1].content.index("State:") < curriculum[1].content.index("What you know:") < curriculum[1].content.index("Completed tasks")
    assert action[1].content.index("State:") < action[1].content.index("What you know:") < action[1].content.index("Task:")
    assert "What you know" not in curriculum[0].content and "What you know" not in action[0].content
    seen = [(e["prompt"], e["nodes"]) for e in decision.trace["events"] if e["type"] == "knowledge"]
    assert seen == [("curriculum", ["corridor"]), ("action", ["corridor"])]


def continual_model(log):
    def reply(messages):
        log.append(messages)
        if messages[0].role == "system":
            return json.dumps({"why": "b", "tool": "press", "args": {"key": "RIGHT"}})
        text = messages[0].content
        if text.startswith("You are a prompt optimization expert"):
            return "Walk right until the end."
        return '{"analysis": "none"}'

    return ScriptedModel(reply)


def test_continual_shows_the_section_beside_memory_and_in_every_refiner_pass():
    log = []
    backbone = {"nodes": {"corridor": {"role": "place", "about": "a corridor with a far right end and a lamp"}}, "edges": [], "recipes": {}}
    player = ContinualHarness(continual_model(log), refine_warmup=2, refine_early_every=2, knowledge=Knowledge(backbone))
    assert player.mechanisms()["knowledge"] is True and ContinualHarness(continual_model([])).mechanisms()["knowledge"] is False
    player.start_trial("Walk to the far right end of the corridor.")
    env = LineWorld()
    obs = env.reset()
    decisions = []
    for _ in range(5):
        decisions.append(player.decide(obs, env.legal_actions()))
        obs = env.step(decisions[-1].action).observation
    agent = [m for m in log if m[0].role == "system"]
    assert agent and all(m[1].content.index("### LONG-TERM MEMORY") < m[1].content.index("### WHAT YOU KNOW") for m in agent)
    assert all("what you know" not in m[0].content.lower() for m in agent)
    passes = [m for m in log if m[0].role == "user"]
    assert passes and all("## What you know (read-only game knowledge)\n- corridor (place)" in m[0].content for m in passes)
    kinds = [e for d in decisions for e in d.trace["events"] if e["type"] == "knowledge"]
    assert kinds and all(e["prompt"] == "agent" and e["nodes"] == ["corridor"] for e in kinds)
    refines = [e for d in decisions for e in d.trace["events"] if e["type"] == "refine"]
    assert refines and refines[0]["knowledge"]["nodes"] == ["corridor"]
    assert player.harness.to_dict().get("knowledge") is None  # the backbone is not part of the harness the agent rewrites


# make_player and the configs


def agent_spec(name, **extra):
    return {"name": name, "backbone": "experiments/knowledge/gridworld.json", **extra}


def test_make_player_turns_knowledge_on_with_a_backbone_for_all_five_agents():
    model = ScriptedModel(lambda m: "")
    for name in ("direct", "react", "reflexion", "voyager", "continual"):
        assert make_player({"name": name}, model).mechanisms()["knowledge"] is False
        on = make_player(agent_spec(name), model)
        assert on.mechanisms()["knowledge"] is True and (on.knowledge.nodes, on.knowledge.max_chars) == (6, 2000)
        tuned = make_player(agent_spec(name, knowledge_shown=2, knowledge_chars=500), model)
        assert (tuned.knowledge.nodes, tuned.knowledge.max_chars) == (2, 500)


def test_a_missing_backbone_names_the_generator_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m evaluation.brief"):
        make_player({"name": "react", "backbone": str(tmp_path / "nope.json")}, ScriptedModel(lambda m: ""))


def test_the_backbone_is_hashed_for_every_agent():
    from experiments.run import file_hashes

    spec = {"environment": {"name": "gridworld"}, "agent": agent_spec("direct")}
    assert file_hashes(spec)["experiments/knowledge/gridworld.json"]


def test_a_full_run_with_knowledge_logs_what_was_shown_in_the_trace(tmp_path):
    model = ScriptedModel(lambda m: "DOWN")
    run(run_dir=tmp_path / "run", env=grid(), player=DirectPolicy(model, knowledge=Knowledge(BACKBONE)), goal=Goal("g", GOAL, {"milestone": True}), budgets=Budgets(max_steps=2))
    records = [json.loads(line) for line in (tmp_path / "run/trials/000/steps.jsonl").read_text().splitlines()]
    decision = next(r for r in records if r["kind"] == "decision")
    assert decision["decision"]["trace"]["knowledge"]["nodes"]
    assert json.loads((tmp_path / "run/config.json").read_text())["mechanisms"]["knowledge"] is True


# Scaffolding


def block(config, model=None):
    spec = json.loads((ROOT / f"experiments/{config}.json").read_text())
    return scaffolding(spec, make_player(spec["agent"], model or ScriptedModel(lambda m: "")))


def test_direct_buttons_on_firered():
    assert block("firered_7b_direct") == {
        "goal": "single",
        "state": {"mode": "structured", "privileged_memory": True},
        "tools": [],
        "memory": [],
        "feedback": {"human": False, "automated": []},
        "fine_tuning": "none",
        "knowledge": "none",
        "action_source": "model",
    }


def test_react_tools_on_firered():
    assert block("firered_7b_react_tools") == {
        "goal": "single",
        "state": {"mode": "structured", "privileged_memory": True},
        "tools": ["navigator", "specialists"],
        "memory": [],
        "feedback": {"human": False, "automated": []},
        "fine_tuning": "none",
        "knowledge": "none",
        "action_source": "code",
    }


def test_crystal_harness_chain2_with_the_manual_backbone():
    assert block("firered_7b_chain2_crystal_harness_doorkinds_manual") == {
        "goal": "chained",
        "state": {"mode": "structured", "privileged_memory": True},
        "tools": ["navigator", "specialists"],
        "memory": ["journal", "knowledge_graph"],
        "feedback": {"human": False, "automated": []},
        "fine_tuning": "none",
        "knowledge": "manual",
        "action_source": "code",
    }


def test_goal_status_is_declared_as_automated_feedback():
    plain = block("firered_7b_chain2_reflexion_insights_tools_doorkinds")
    given = block("firered_7b_chain2_reflexion_insights_tools_doorkinds_goalstatus")
    assert plain["feedback"] == {"human": False, "automated": []}
    assert given["feedback"] == {"human": False, "automated": ["goal_status"]}
    assert given["memory"] == ["reflections", "insights"] and {k: v for k, v in given.items() if k != "feedback"} == {k: v for k, v in plain.items() if k != "feedback"}


def test_state_comes_from_the_environment_config():
    model = ScriptedModel(lambda m: "")
    for env, mode, privileged in (
        ({"name": "firered", "mode": "visual"}, "visual", False),
        ({"name": "firered", "mode": "both"}, "both", True),
        ({"name": "firered"}, "both", True),
        ({"name": "gridworld", "mode": "structured"}, "structured", False),  # a toy world's state is its own simulation
    ):
        got = scaffolding({"environment": env, "agent": {"name": "direct"}}, make_player({"name": "direct"}, model))["state"]
        assert got == {"mode": mode, "privileged_memory": privileged}, env


def test_what_each_agent_remembers_and_runs_follows_its_mechanisms():
    model = ScriptedModel(lambda m: "")
    env = {"name": "gridworld", "mode": "structured"}

    def of(agent):
        return scaffolding({"environment": env, "agent": agent}, make_player(agent, model))

    assert of({"name": "react"})["memory"] == [] and of({"name": "reflexion", "reflections": False})["memory"] == []
    assert of({"name": "reflexion", "retrieve_trajectories": True})["memory"] == ["reflections", "retrieved_trajectories"]
    voyager = of({"name": "voyager"})
    assert voyager["tools"] == ["skills"] and voyager["memory"] == ["skill_library", "curriculum_history"] and voyager["action_source"] == "code"
    assert of({"name": "voyager", "skill_library": False, "curriculum": False})["memory"] == []
    skills_only = of({"name": "continual", "refine_prompt": False, "refine_memory": False, "agent_meta_tools": False})
    assert skills_only["memory"] == ["skill_library"] and skills_only["tools"] == ["skills"]
    nothing = of({"name": "continual", "refine_prompt": False, "refine_skills": False, "refine_memory": False, "agent_meta_tools": False})
    assert nothing["memory"] == [] and nothing["tools"] == [] and nothing["action_source"] == "model"


def test_knowledge_level_reads_the_backbones_source(tmp_path):
    def level(data):
        path = tmp_path / "b.json"
        path.write_text(json.dumps({**BACKBONE, **data}))
        return knowledge_level({"backbone": str(path)})

    assert knowledge_level({}) == "none"
    assert knowledge_level({"backbone": "experiments/knowledge/gridworld.json"}) == "hand-written"  # no source block
    assert knowledge_level({"backbone": "experiments/knowledge/firered_manual.json"}) == "manual"
    assert level({"source": {"method": "SPRING (arXiv:2305.15486): questions in dependency order, then the backbone"}}) == "generated"
    assert level({"source": {"method": "copied from a walkthrough", "level": "walkthrough"}}) == "walkthrough"
    assert level({"source": {"method": "x", "level": "manual"}}) == "manual"
    assert level({"source": {"method": "copied from a walkthrough"}}) == "walkthrough"
    assert level({"source": {"method": "something else"}}) == "unspecified"


def test_every_config_has_a_scaffolding_block_and_ablations_differ_only_where_they_should():
    model = ScriptedModel(lambda m: "")
    seen = {}
    for path in sorted(ROOT.glob("experiments/*.json")):
        spec = json.loads(path.read_text())
        if spec["agent"].get("backbone") and not Path(spec["agent"]["backbone"]).is_file():
            continue  # a generated backbone that has not been generated
        got = scaffolding(spec, make_player(spec["agent"], model))
        assert set(got) == {"goal", "state", "tools", "memory", "feedback", "fine_tuning", "knowledge", "action_source"}, path.name
        assert got["fine_tuning"] == "none" and got["feedback"]["human"] is False
        assert got["action_source"] == ("code" if got["tools"] else "model")
        json.dumps(got)
        seen[path.stem] = got
    assert seen["firered_7b_react"]["action_source"] == "model" and seen["firered_7b_react_tools"]["action_source"] == "code"
    assert seen["firered_7b_chain2_crystal_harness_doorkinds_manual"]["knowledge"] == "manual"
    assert seen["firered_7b_chain2_crystal_harness_doorkinds_mapped"]["knowledge"] == "mapped"
    assert seen["firered_7b_chain2_crystal_harness_doorkinds"]["knowledge"] == "none"


def test_the_runner_writes_the_block_into_config_json(tmp_path):
    spec = {"environment": {"name": "gridworld", "mode": "structured"}, "agent": agent_spec("react"), "model": {"id": "scripted"}}
    model = ScriptedModel(lambda m: "Thought 1: down.\nAction 1: DOWN")
    player = make_player(spec["agent"], model)
    config = run_config(spec, Path("experiments/x.json"), player, {})
    assert config["scaffolding"] == scaffolding(spec, player)
    run(run_dir=tmp_path / "run", env=grid(), player=player, goal=Goal("g", GOAL, {"milestone": True}), budgets=Budgets(max_steps=2), config=config)
    written = json.loads((tmp_path / "run/config.json").read_text())
    assert written["scaffolding"]["knowledge"] == "hand-written" and written["scaffolding"]["action_source"] == "model"
    assert written["mechanisms"]["knowledge"] is True


# The results column


def test_results_scaffolding_column_is_optional_and_old_runs_show_a_dash(tmp_path):
    spec = {"environment": {"name": "firered", "mode": "structured"}, "agent": {"name": "react", "action_interface": "tools", "specialists": True}, "model": {"id": "scripted"}}
    model = ScriptedModel(lambda m: "Thought 1: down.\nAction 1: DOWN")
    player = make_player(spec["agent"], model)
    new, old = tmp_path / "new", tmp_path / "old"
    run(run_dir=new, env=grid(), player=player, goal=Goal("g", GOAL, {"x": 1}), budgets=Budgets(max_steps=1), config=run_config(spec, Path("c.json"), player, {}))
    run(run_dir=old, env=grid(), player=make_player({"name": "direct"}, ScriptedModel(lambda m: "DOWN")), goal=Goal("g", GOAL, {"x": 1}), budgets=Budgets(max_steps=1))
    rows = [results_module.summarize(new), results_module.summarize(old)]
    assert rows[0]["scaffolding"]["tools"] == ["navigator", "specialists"] and "scaffolding" not in rows[1]
    plain = results_module.table(rows)
    assert "scaffolding" not in plain
    shown = results_module.table(rows, scaffolding=True).splitlines()
    assert shown[0].endswith("| scaffolding |")
    assert "goal single; structured+memory; tools navigator,specialists; memory -; feedback -; knowledge none; presses code" in shown[2]
    assert shown[3].endswith("| - |")
    assert results_module.scaffolding_summary({**rows[0]["scaffolding"], "feedback": {"human": False, "automated": ["goal_status"]}, "memory": ["reflections", "insights"]}).count("; ") == 6
    assert "feedback goal_status" in results_module.scaffolding_summary({**rows[0]["scaffolding"], "feedback": {"human": False, "automated": ["goal_status"]}})


def test_stopwords_alone_do_not_make_a_node_relevant():
    from agents.knowledge import Knowledge

    backbone = {"nodes": {"lab": {"role": "place", "about": "the professor's lab in the town"}}, "edges": [], "recipes": {}}
    knowledge = Knowledge(backbone)
    assert "lab" not in knowledge.show("Walk to the end of the road").text
    assert "lab" in knowledge.show("Find the professor").text
