"""Scenarios for the knowledge off-switch digests. This file imports nothing about knowledge on purpose:
the pinned digests in tests/test_knowledge.py were taken by running exactly these scenarios on the
commit before the knowledge switch existed (`git archive` of that commit, this file copied in), so a
change to one of them means a prompt or a decision changed with no backbone, which is a regression.
"""

from __future__ import annotations

import hashlib
import itertools
import json

from agents.continual import ContinualHarness
from agents.direct import DirectPolicy
from agents.models import ScriptedModel
from agents.protocol import TrialOutcome
from agents.react import ReAct
from agents.reflexion import Reflexion
from agents.voyager import Voyager, prompts
from environments.gridworld import GridWorld
from environments.lineworld import LineWorld


def digest(model, actions, review) -> str:
    """Every request, every chosen action, and the end-of-trial trace."""
    payload = json.dumps({"actions": actions, "calls": [[c.messages, c.output] for c in model.calls], "review": review}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def without_calls(trace):
    """The trace minus the called skills' source on a Voyager program event, logged since #104, after the digests were taken."""
    if not trace or "events" not in trace:
        return trace
    return {**trace, "events": [{k: v for k, v in e.items() if not (e["type"] == "program" and k == "calls")} for e in trace["events"]]}


def drive(player, env, steps, model, goal="Walk to the far right."):
    player.start_trial(goal)
    obs = env.reset()
    actions, traces = [], []
    for _ in range(steps):
        decision = player.decide(obs, env.legal_actions())
        actions.append(decision.action.key if decision.action else None)
        traces.append(without_calls(decision.trace))  # a decision trace is part of what knowledge must not change when off
        if decision.action:
            obs = env.step(decision.action).observation
    review = player.end_trial(TrialOutcome(False, "max_steps", steps))
    return digest(model, [actions, traces], review.trace)


def direct() -> str:
    cycle = itertools.cycle(["RIGHT", "DOWN", "jump", "A"])
    model = ScriptedModel(lambda messages: next(cycle))
    return drive(DirectPolicy(model), GridWorld(), 10, model)


def react() -> str:
    cycle = itertools.cycle(["Go right.\nAction 1: RIGHT", "Hmm.\nAction 3: JUMP", "Go on.\nAction: DOWN"])
    model = ScriptedModel(lambda messages: next(cycle))
    return drive(ReAct(model, history_turns=4), GridWorld(), 9, model)


def reflexion() -> str:
    cycle = itertools.cycle(["Go right.\nAction 1: RIGHT", "Go on.\nAction: DOWN", "Plan: do better"])
    model = ScriptedModel(lambda messages: next(cycle))
    return drive(Reflexion(model), GridWorld(), 7, model)


def voyager() -> str:
    walk = "Explain: none\nPlan:\n1) walk\nCode:\n```skill\nskill walk_right\nuntil x == 9 (max 12):\n  RIGHT\n```"
    light = "Plan:\n1) reuse walk\nCode:\n```skill\nskill light_lamp\ncall walk_right\nA\n```"
    proposed = []

    def reply(messages):
        system = messages[0].content
        if system.startswith(prompts.CURRICULUM[:40]):
            proposed.append(["Reasoning: r.\nTask: Walk to the right end", "Reasoning: r.\nTask: Light the lamp"][min(len(proposed), 1)])
            return proposed[-1]
        if system == prompts.CRITIC:
            return '{"reasoning": "done", "success": true, "critique": ""}'
        if system == prompts.SKILL_DESCRIPTION:
            return "Walks right."
        return light if "Task: Light the lamp" in messages[1].content else walk

    model = ScriptedModel(reply)
    return drive(Voyager(model), LineWorld(), 30, model)


def continual() -> str:
    count = {"i": 0}
    walk = "skill walk_right\nuntil x == 9 (max 12):\n  RIGHT"

    def reply(messages):
        if messages[0].role == "system":
            count["i"] += 1
            if count["i"] % 5 == 0:
                return json.dumps({"why": "b", "tool": "write_memory", "args": {"title": f"fact {count['i']}", "content": "walking right goes to the end", "importance": 3}})
            return json.dumps({"why": "b", "tool": "press", "args": {"key": "LEFT" if count["i"] % 3 == 0 else "RIGHT"}})
        text = messages[0].content
        if text.startswith("You are a prompt optimization expert"):
            return "Walk right until the end."
        if text.startswith("You are a harness evolution system"):
            return json.dumps({"analysis": "x", "add": [{"name": "walk_right", "description": "Walks right.", "code": walk, "effectiveness": "high", "importance": 4}]})
        return '{"analysis": "none"}'

    model = ScriptedModel(reply)
    return drive(ContinualHarness(model, refine_warmup=2, refine_early_every=2), LineWorld(), 40, model)


SCENARIOS = {"direct": direct, "react": react, "reflexion": reflexion, "voyager": voyager, "continual": continual}

if __name__ == "__main__":
    print(json.dumps({name: scenario() for name, scenario in SCENARIOS.items()}, indent=4))
