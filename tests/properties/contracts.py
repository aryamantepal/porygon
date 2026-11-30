"""CrossHair contracts (PEP 316 docstrings) over the real code. Check with

    uv run crosshair check --analysis_kind=PEP316 --per_condition_timeout=20 tests/properties/contracts.py

Each function calls the production code with symbolic arguments and states what must hold. CrossHair searches for
a counterexample up to its timeout; finding none is bounded evidence, not a proof.
"""

from __future__ import annotations

from agents.harness.tools import DELTAS, _next_push
from agents.reflexion.player import _last
from evaluation.goals import Goal, Level
from evaluation.runner import Budgets, TrialResult, _Spent, _stop_reason


def budget_gate(steps: int, decisions: int, calls: int, tokens: int, max_steps: int, max_decisions: int, max_calls: int, max_tokens: int) -> str:
    """
    pre: 0 <= steps <= 50 and 0 <= decisions <= 50 and 0 <= calls <= 50 and 0 <= tokens <= 50
    pre: 1 <= max_steps <= 50 and 1 <= max_decisions <= 50 and 1 <= max_calls <= 50 and 1 <= max_tokens <= 50
    post: (__return__ == "") == (steps < max_steps and decisions < max_decisions and calls < max_calls and tokens < max_tokens)
    """
    result = TrialResult(trial=0, success=False, reason="", steps=steps, decisions=decisions, model_calls=calls, prompt_tokens=tokens)
    budgets = Budgets(max_steps, max_decisions, max_calls, max_tokens)
    return _stop_reason(Level(Goal("g", "g", {"x": 1})), result, budgets, 0.0, _Spent(0, 0, 0, 0))


def level_gate(level_steps: int, spent_steps: int, spent_decisions: int) -> str:
    """
    pre: 1 <= level_steps <= 50 and 0 <= spent_steps <= 100 and 0 <= spent_decisions <= 100
    post: (__return__ == "") == (spent_steps < level_steps and spent_decisions < 2 * level_steps)
    """
    result = TrialResult(trial=0, success=False, reason="")
    return _stop_reason(Level(Goal("g", "g", {"x": 1}), level_steps), result, Budgets(10**6), 0.0, _Spent(spent_steps, spent_decisions, 0, 0))


def default_decision_budget(max_steps: int) -> int:
    """
    pre: 1 <= max_steps <= 10**6
    post: __return__ == 2 * max_steps
    """
    return Budgets(max_steps).decisions


def last_window(items: list[int], n: int) -> list[int]:
    """
    pre: n >= 0
    post: len(__return__) == min(len(items), n)
    post: __return__ == items[len(items) - len(__return__):]
    """
    return _last(items, n)


def door_push(heading: str, tried: list[str]) -> str:
    """
    pre: heading in ("up", "down", "left", "right")
    pre: all(t in ("up", "down", "left", "right") for t in tried)
    post: __return__ is None or (__return__ in ("up", "down", "left", "right") and __return__ not in tried)
    post: __return__ is not None or set(tried) == {"up", "down", "left", "right"}
    """
    return _next_push(heading, tried)
