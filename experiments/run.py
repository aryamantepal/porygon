"""Run one experiment config: `python -m experiments.run experiments/<config>.json`.

This is the only place that wires concrete environments, players, and model
clients together. A run writes to runs/ (gitignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from agents.controls import CONTROLS, make_control
from agents.examples import Examples
from agents.knowledge import DEFAULT_CHARS, DEFAULT_NODES, Knowledge
from agents.models import ChatModel, ClaudeCodeChat, CodexCliChat, HermesProxyChat, OllamaChat, OpenAICompatibleChat
from agents.retrieval import MemoryParams
from environments.protocol import Environment, ObservationMode
from evaluation.goals import goal_from_dict
from evaluation.ladder import Ladder
from evaluation.runner import Budgets, run


def make_environment(spec: dict[str, Any]) -> Environment:
    mode = ObservationMode(spec.get("mode", "both"))
    if spec["name"] == "lineworld":
        from environments.lineworld import LineWorld, LineWorldConfig

        return LineWorld(LineWorldConfig(width=spec.get("width", 10), start=spec.get("start", 0), mode=mode))
    if spec["name"] == "gridworld":
        from environments.gridworld import GridWorld, GridWorldConfig

        return GridWorld(GridWorldConfig(mode=mode))
    if spec["name"] == "firered":
        from environments.pokemon_firered import FireRedConfig, FireRedEnv

        options = {"door_kinds": spec.get("door_kinds", False), "item_notes": spec.get("item_notes", False), "events": spec.get("events", True)}
        return FireRedEnv(FireRedConfig(rom_path=Path(spec["rom"]), initial_state=Path(spec["state"]), mode=mode, **options))
    raise ValueError(f"unknown environment {spec['name']!r}")


def make_model(spec: dict[str, Any]) -> ChatModel:
    if spec.get("provider") in CONTROLS:  # a no-model control stands where the model would (agents/controls.py)
        return make_control(spec)
    if spec.get("provider", "ollama") == "ollama":
        options = {key: spec[key] for key in ("host", "temperature", "max_tokens", "seed", "context_length") if key in spec}
        return OllamaChat(spec["id"], **options)
    if spec["provider"] == "claude_code":
        options = {key: spec[key] for key in ("effort", "fast_effort", "timeout_seconds") if key in spec}
        return ClaudeCodeChat(spec["id"], **options)
    if spec["provider"] == "codex":
        options = {key: spec[key] for key in ("effort", "fast_effort", "timeout_seconds") if key in spec}
        return CodexCliChat(spec["id"], **options)
    if spec["provider"] == "hermes_proxy":
        options = {
            key: spec[key]
            for key in ("base_url", "temperature", "max_tokens", "effort", "fast_effort", "timeout_seconds", "token_file", "retry_seconds")
            if key in spec
        }
        return HermesProxyChat(spec["id"], **options)
    if spec["provider"] == "openai":  # any OpenAI-compatible server, e.g. vLLM
        options = {key: spec[key] for key in ("host", "temperature", "max_tokens", "seed", "context_length") if key in spec}
        return OpenAICompatibleChat(spec["id"], **options)
    raise ValueError(f"unknown model provider {spec['provider']!r}")


def make_examples(spec: dict[str, Any]) -> Examples | None:
    """The few-shot file named by the agent config, parsed; no key means zero-shot."""
    return Examples.from_dict(json.loads(Path(spec["examples"]).read_text())) if spec.get("examples") else None


def interface(spec: dict[str, Any]) -> dict[str, Any]:
    """The action-interface switches ReAct, Reflexion, and Voyager share: `"action_interface"` ("buttons" or "tools") and `"specialists"` (tools only)."""
    return {"action_interface": spec.get("action_interface", "buttons"), "specialists": spec.get("specialists", False)}


def memory(spec: dict[str, Any]) -> dict[str, Any]:
    """The retrieval switches Voyager, the Crystal harness, and Continual Harness share: `"utility_retrieval"` (MemRL)
    and `"memory_decay"` (MemoryBank), plus their tuning keys (`MemoryParams.from_spec`). Both default to off."""
    return {
        "utility_retrieval": spec.get("utility_retrieval", False),
        "memory_decay": spec.get("memory_decay", False),
        "memory_params": MemoryParams.from_spec(spec),
    }


def read_backbone(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"backbone {path} does not exist. A generated backbone has to be made from its brief first, once:\n"
            f"  python -m evaluation.brief <brief.txt> --model <spec.json or model id> --out {path}"
        )
    return json.loads(path.read_text())


def knowledge(spec: dict[str, Any]) -> dict[str, Any]:
    """The shared read-only knowledge switch for Direct, ReAct, Reflexion, Voyager, and Continual Harness:
    `"backbone"` (a path; absent means off), `"knowledge_shown"` (most relevant nodes, default 6), and
    `"knowledge_chars"` (the whole section's cap, default 2000, so a prompt stays inside 16k)."""
    if not spec.get("backbone"):
        return {"knowledge": None}
    backbone = read_backbone(Path(spec["backbone"]))
    return {"knowledge": Knowledge(backbone, nodes=spec.get("knowledge_shown", DEFAULT_NODES), max_chars=spec.get("knowledge_chars", DEFAULT_CHARS))}


def make_player(spec: dict[str, Any], model: ChatModel):
    name = spec["name"]
    examples = make_examples(spec)
    if name == "direct":
        from agents.direct import DirectPolicy

        return DirectPolicy(model, examples=examples, **knowledge(spec))
    if name == "react":
        from agents.react import ReAct

        return ReAct(
            model,
            history_turns=spec.get("history_turns", 10),
            retry_illegal_action=spec.get("retry_illegal_action", False),
            goal_status=spec.get("goal_status", False),
            reasoning_label=spec.get("reasoning_label", "Thought"),
            examples=examples,
            **knowledge(spec),
            **interface(spec),
        )
    if name == "reflexion":
        from agents.reflexion import Reflexion

        return Reflexion(
            model,
            history_turns=spec.get("history_turns", 10),
            reflections=spec.get("reflections", True),
            memory_size=spec.get("memory_size", 3),
            retry_illegal_action=spec.get("retry_illegal_action", False),
            goal_status=spec.get("goal_status", False),
            reasoning_label=spec.get("reasoning_label", "Thought"),
            examples=examples,
            insights=spec.get("insights", False),
            max_insights=spec.get("max_insights", 10),
            insight_turns=spec.get("insight_turns", 20),
            retrieve_trajectories=spec.get("retrieve_trajectories", False),
            retrieve_k=spec.get("retrieve_k", 1),
            retrieved_turns=spec.get("retrieved_turns", 8),
            trajectories_kept=spec.get("trajectories_kept", 10),
            **knowledge(spec),
            **interface(spec),
        )
    if name == "voyager":
        from agents.voyager import Voyager

        return Voyager(
            model,
            curriculum=spec.get("curriculum", True),
            skill_library=spec.get("skill_library", True),
            iterative_prompting=spec.get("iterative_prompting", True),
            self_verification=spec.get("self_verification", True),
            max_attempts=spec.get("max_attempts", 4),
            library_path=Path(spec["library_path"]) if spec.get("library_path") else None,
            examples=examples,
            skill_parameters=spec.get("skill_parameters", False),
            test_skills=spec.get("test_skills", False),
            **knowledge(spec),
            **memory(spec),
            **interface(spec),
        )
    if name == "crystal_harness":
        from agents.harness import CrystalHarness

        return CrystalHarness(
            model,
            backbone=read_backbone(Path(spec["backbone"])) if spec.get("backbone") else None,
            knowledge_path=Path(spec["knowledge_path"]) if spec.get("knowledge_path") else None,
            summarize_dialogue=spec.get("summarize_dialogue", True),
            stuck_ladder=spec.get("stuck_ladder", True),
            examples=examples,
            notes_shown=spec.get("notes_shown", 6),
            plan=spec.get("plan", False),
            explain_replan=spec.get("explain_replan", False),
            max_replans=spec.get("max_replans", 2),
            handler_cycle_limit=spec.get("handler_cycle_limit", 3),
            planner_think=spec.get("planner_think", False),
            **memory(spec),
        )
    if name == "continual":
        from agents.continual import ContinualHarness

        return ContinualHarness(
            model,
            refiner_model=make_model(spec["refiner_model"]) if spec.get("refiner_model") else None,
            refine_prompt=spec.get("refine_prompt", True),
            refine_skills=spec.get("refine_skills", True),
            refine_memory=spec.get("refine_memory", True),
            agent_meta_tools=spec.get("agent_meta_tools", True),
            carry_across_trials=spec.get("carry_across_trials", False),
            refine_warmup=spec.get("refine_warmup", 25),
            refine_early_every=spec.get("refine_early_every", 25),
            refine_early_until=spec.get("refine_early_until", 200),
            refine_late_every=spec.get("refine_late_every", 100),
            refine_window=spec.get("refine_window", 50),
            refine_cooldown=spec.get("refine_cooldown", 10),
            max_agent_refines=spec.get("max_agent_refines", 3),
            repeat_limit=spec.get("repeat_limit", 3),
            tool_timeout=spec.get("tool_timeout", 0),
            tool_bench_calls=spec.get("tool_bench_calls", 20),
            skill_as_tool=spec.get("skill_as_tool", False),
            max_memory=spec.get("max_memory", 30),
            max_skills=spec.get("max_skills", 12),
            harness_path=Path(spec["harness_path"]) if spec.get("harness_path") else None,
            examples=examples,
            skill_parameters=spec.get("skill_parameters", False),
            skills_shown=spec.get("skills_shown", 6),
            **knowledge(spec),
            **memory(spec),
        )
    raise ValueError(f"unknown agent {name!r}")


def code_version() -> dict[str, Any]:
    """The commit the run's code came from, and whether the tree had uncommitted changes."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def adapter_version(spec: dict[str, Any]) -> dict[str, Any] | None:
    """Which version of the environment adapter produced the run's snapshots, where the adapter has one.

    A fix to what an adapter reports changes what players see, so results from before and after it differ
    in kind; the version tells them apart. None for an environment without one.
    """
    if spec["environment"]["name"] == "firered":
        from environments.pokemon_firered import ADAPTER_VERSION

        return {"name": "firered", "version": ADAPTER_VERSION}
    return None


def file_hashes(spec: dict[str, Any]) -> dict[str, str | None]:
    """SHA-256 of every file the run starts from (ROM, saved state, examples, agent memory files).

    A path alone does not pin a run: a save can be overwritten. None means the
    file did not exist when the run started (a memory file the run will create).
    """
    paths = [spec["environment"].get(key) for key in ("rom", "state")]
    paths += [spec["agent"].get(key) for key in ("backbone", "knowledge_path", "library_path", "harness_path", "examples")]
    hashes = {}
    for path in filter(None, paths):
        file = Path(path)
        hashes[path] = hashlib.sha256(file.read_bytes()).hexdigest() if file.is_file() else None
    return hashes


# Environments whose structured mode reads emulator memory (PokéAgent's "privileged memory"). A toy world's
# state is its own simulation, not read from a running game.
EMULATOR_ENVIRONMENTS = {"firered"}
# Agents whose programs are executed by code whatever their switches say: Voyager writes skill programs.
CODE_SKILL_AGENTS = {"voyager"}
# Environments whose snapshot has quest flags (`events`) that their adapter can leave out.
EVENT_ENVIRONMENTS = {"firered"}
KNOWLEDGE_LEVELS = ("manual", "walkthrough", "mapped", "generated")


def knowledge_level(agent: dict[str, Any]) -> str:
    """Where the backbone's content came from: "none" (no backbone), "hand-written" (a file with no
    `source` block), else the file's `source.level` (manual, walkthrough, mapped by a stronger model playing, or generated) when it has one,
    else read from `source.method`: SPRING (what `evaluation/brief.py` writes) is "generated", "manual-level"
    is "manual", a mention of a walkthrough is "walkthrough", anything else "unspecified"."""
    if not agent.get("backbone"):
        return "none"
    source = read_backbone(Path(agent["backbone"])).get("source")
    if not isinstance(source, dict):
        return "hand-written"
    if source.get("level") in KNOWLEDGE_LEVELS:
        return source["level"]
    method = str(source.get("method", "")).lower()
    if method.startswith("spring"):
        return "generated"
    return next((level for level, words in (("manual", ("manual-level",)), ("walkthrough", ("walkthrough",))) if any(w in method for w in words)), "unspecified")


def goal_mode(spec: dict[str, Any]) -> str:
    """How the player learns what to do: "open_ended" (one goal for the whole trial, milestones hidden from it),
    "chained" (the next subgoal each time one is met), or "single" (one goal, nothing else scored)."""
    if spec.get("milestones"):
        return "open_ended"
    return "chained" if "chain" in spec.get("goal", {}) else "single"


def hidden_ladder(spec: dict[str, Any], player) -> Ladder | None:
    """The config's `milestones` list as the ladder an open-ended run is scored on; None for any other run.

    Refuses a config that would show the player what the ladder scores: a chain of subgoals, the environment's
    verdict in the prompt (`goal_status`), or quest flags in the snapshot (`events`).
    """
    if goal_mode(spec) != "open_ended":
        return None
    env = spec["environment"]
    leaks = {
        "the goal is a chain, which names each subgoal": "chain" in spec["goal"],
        "goal_status puts the environment's verdict in the prompt": player.mechanisms().get("goal_status"),
        'the snapshot carries quest flags; set "events": false in the environment': env["name"] in EVENT_ENVIRONMENTS and env.get("events", True),
    }
    found = [why for why, leaks_now in leaks.items() if leaks_now]
    if found:
        raise ValueError("`milestones` are hidden from the player, but " + "; ".join(found))
    return Ladder.from_dict({"ladder": spec["goal"]["task_id"], "milestones": spec["milestones"]})


def scaffolding(spec: dict[str, Any], player) -> dict[str, Any]:
    """The run's scaffolding along the PokéAgent Challenge's five dimensions (https://pokeagent.github.io/track2.html),
    computed from the environment spec, the agent config's backbone file, and the player's `mechanisms()`.
    Nothing here is written by hand per config, so a table that compares runs compares what they actually had."""
    env = spec["environment"]
    mode = env.get("mode", "both")
    m = player.mechanisms()
    tools = []
    if m.get("navigator") or m.get("tools"):
        tools.append("navigator")
    if m.get("specialists") or m.get("battle_specialist"):
        tools.append("specialists")
    if player.name in CODE_SKILL_AGENTS or m.get("refine_skills"):
        tools.append("skills")
    memory = [
        name
        for name, on in (
            ("reflections", m.get("reflections")),
            ("insights", m.get("insights")),
            ("retrieved_trajectories", m.get("retrieve_trajectories")),
            ("skill_library", m.get("skill_library") or m.get("refine_skills")),
            ("curriculum_history", m.get("curriculum")),
            ("journal", m.get("knowledge_graph")),
            ("knowledge_graph", m.get("knowledge_graph")),  # the notes the Crystal harness writes; a read-only backbone is "knowledge"
            ("learned_guidance", m.get("refine_prompt")),
            ("harness_memory", m.get("refine_memory") or m.get("agent_meta_tools")),
        )
        if on
    ]
    return {
        "goal": goal_mode(spec),
        "state": {"mode": mode, "privileged_memory": env["name"] in EMULATOR_ENVIRONMENTS and mode in ("structured", "both")},
        "tools": tools,
        "memory": memory,
        # goal_status is the environment's automated verdict ("not met yet"); no agent gets human guidance during a run
        "feedback": {"human": False, "automated": ["goal_status"] if m.get("goal_status") else []},
        "fine_tuning": "none",
        "knowledge": knowledge_level(spec["agent"]),
        "action_source": "code" if tools else "model",
    }


def run_config(spec: dict[str, Any], config_file: Path, player, hashes: dict[str, str | None]) -> dict[str, Any]:
    """What `config.json` records beyond what the runner adds itself."""
    return {
        "config_file": str(config_file),
        "code": code_version(),
        "adapter": adapter_version(spec),
        "files": hashes,
        "environment": spec["environment"],
        "model": spec["model"],
        **({"control": player.control.describe()} if getattr(player, "control", None) else {}),
        "agent_config": spec["agent"],
        "scaffolding": scaffolding(spec, player),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", action="store_true", help='go on with the run in --run-dir from its last checkpoint (a config with "checkpoint": true)')
    args = parser.parse_args()
    if args.resume and args.run_dir is None:
        parser.error("--resume needs --run-dir")
    spec = json.loads(args.config.read_text())
    hashes = file_hashes(spec)  # before anything can write to those files

    model = make_model(spec["model"])
    player = make_player(spec["agent"], model)  # before the environment: a missing backbone should not cost a ROM load
    milestones = hidden_ladder(spec, player)
    env = make_environment(spec["environment"])
    goal = goal_from_dict(spec["goal"])
    run_dir = args.run_dir or Path("runs") / f"{time.strftime('%Y%m%d-%H%M%S')}-{goal.task_id}-{player.name}"
    if milestones is None and spec["environment"]["name"] == "firered":
        from experiments.ram_milestones import FIRERED_MILESTONES  # lazy: pulls in the FireRed adapter

        milestones = FIRERED_MILESTONES
    results = run(
        run_dir=run_dir,
        env=env,
        player=player,
        goal=goal,
        budgets=Budgets(**spec["budgets"]),
        trials=spec.get("trials", 1),
        config=run_config(spec, args.config, player, hashes),
        milestones=milestones,
        checkpoint=spec.get("checkpoint", False),
        resume=args.resume,
        auto_wait=spec.get("runner", {}).get("auto_wait", 0),
    )
    for result in results:
        line = {"trial": result.trial, "success": result.success, "reason": result.reason, "steps": result.steps, "invalid": result.invalid_decisions, "model_calls": result.model_calls}
        if result.levels_reached is not None:
            line["levels_reached"] = result.levels_reached
        if result.coverage is not None:  # open-ended
            line["milestones_reached"], line["highest_milestone"] = result.milestones["reached"], result.milestones["highest"]
        print(json.dumps(line))
    print(f"run written to {run_dir}")


if __name__ == "__main__":
    main()
