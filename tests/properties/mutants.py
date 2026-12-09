"""Re-introduce each fixed bug and check that its property test fails.

    uv run python -m tests.properties.mutants            # all mutants
    uv run python -m tests.properties.mutants M4 M10     # some

Each mutant copies the repo to a temp directory, restores the pre-fix code there (the code the
fix commit replaced), runs the named test, and reports whether it failed (good) and the first
counterexample Hypothesis printed. The working tree is never touched.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T = "tests/properties/test_regressions.py::"
I = "tests/properties/test_invariants.py::"


@dataclass(frozen=True)
class Mutant:
    id: str
    fix: str  # the commit that fixed the bug ("this PR" for one found here)
    test: str
    edits: tuple[tuple[str, str, str], ...]  # (file, old text, new text); old "" appends new to the file


OLD_JSON = '''

def first_json_object(text: str):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
'''

MUTANTS = [
    Mutant("M1", "0bac220", T + "test_catch_with_no_catch_option_falls_back_to_defeat", (("agents/harness/specialists.py", '            goal = "defeat"\n        allowed', "            pass\n        allowed"),)),
    Mutant("M2", "0bac220", T + "test_catch_cancels_once_every_option_is_removed", (("agents/harness/specialists.py", 'key = keys["cancel"] if goal == "catch" else keys["confirm"]', 'key = keys["confirm"]'),)),
    Mutant("M3", "0bac220", T + "test_coordinates_of_a_place_resolve_to_that_place", (("agents/harness/tools.py", 'if list(place.get("position", [])) == position:', "if False:"),)),
    Mutant("M4", "8002866", T + "test_go_to_a_person_or_object_stops_next_to_it", (("agents/harness/tools.py", 'adjacent=role in ("person", "object")', "adjacent=False"),)),
    Mutant("M5", "8002866", T + "test_an_occupied_goal_tile_raises_a_tool_error_quickly", (("agents/harness/tools.py", "if nxt in goals and not door:", "if False:"),)),
    Mutant("M6", "0b40315", T + "test_stopwords_never_make_a_node_relevant", (("agents/knowledge.py", '.relevant(_content_words(" ".join(parts))', '.relevant(" ".join(parts)'),)),
    Mutant("M7", "51cf63e", T + "test_react_action_label_must_start_a_line", (("agents/react/player.py", 'r"^\\s*Action\\s*\\d*\\s*:\\s*(.*)", re.IGNORECASE | re.MULTILINE', 'r"Action\\s*\\d*\\s*:\\s*(.*)", re.IGNORECASE'),)),
    Mutant("M8", "dd732ca", T + "test_reflexion_window_of_n_keeps_at_most_n", (("agents/reflexion/player.py", "return items[max(len(items) - n, 0) :]", "return items[-n:]"),)),
    Mutant("M9", "87ed3f0", T + "test_react_keeps_an_invalid_action_as_written", (("agents/react/player.py", "turn.action = _as_written(action_text)", 'turn.action = f"(invalid: {action_text})"'),)),
    Mutant("M10", "67812c4", T + "test_first_json_object_ignores_what_follows", (("agents/common.py", "", OLD_JSON),)),
    Mutant(
        "M11", "ba2883b", T + "test_harness_never_crashes_on_a_malformed_reply",
        (
            ("agents/harness/player.py", 'or not isinstance(reply.get("args") or {}, dict)', ""),
            ("agents/harness/player.py", "isinstance(option, int) and not isinstance(option, bool)", "isinstance(option, int)"),
            ("agents/harness/tools.py", "if isinstance(times, bool) or not isinstance(times, int):", "if False:"),
        ),
    ),
    Mutant("M12", "99e1b32", T + "test_a_skill_may_not_call_itself", (("agents/voyager/skills.py", "if match.group(1) in _calls(body):", "if False:"),)),
    Mutant("M13", "52d1582", T + "test_skill_as_tool_runs_a_skill_named_as_the_tool", (("agents/continual/player.py", "if self.skill_as_tool and tool not in names", "if False and tool not in names"),)),
    Mutant("M14", "7197771", T + "test_ollama_seeds_count_up_and_ask_for_the_configured_context", (("agents/models.py", "self.seed + self._calls", "self.seed"),)),
    Mutant("M15", "0fc0533", T + "test_ollama_seeds_count_up_and_ask_for_the_configured_context", (("agents/models.py", '                "num_ctx": self.context_length,\n', ""),)),
    Mutant("M16", "0bac220", T + "test_file_hashes_match_the_files", (("experiments/run.py", "hashlib.sha256(file.read_bytes())", "hashlib.sha1(file.read_bytes())"),)),
    Mutant("M17", "this PR", T + "test_go_to_a_person_or_object_stops_next_to_it", (("agents/harness/tools.py", "if _enterable(state[\"grid\"], walkable, t) and t not in blocked", "if True"),)),
    Mutant("M18", "this PR", T + "test_a_goal_with_no_success_condition_is_rejected", (("evaluation/goals.py", "        if not self.success:", "        if False:"),)),
    # The invariant properties: a plausible bug in each guarded function
    Mutant("N1", "invariant", I + "test_find_path_is_a_shortest_walkable_route_to_a_goal", (("agents/harness/tools.py", "grid[y][x] in walkable and tile not in blocked", "grid[y][x] in walkable"),)),
    Mutant("N3", "invariant", I + "test_runner_never_starts_a_decision_past_a_budget", (("evaluation/runner.py", "if result.decisions >= budgets.decisions:", "if result.decisions > budgets.decisions:"),)),
    Mutant("N4", "invariant", I + "test_runner_never_starts_a_decision_past_a_budget", (("evaluation/runner.py", "tokens >= budgets.max_tokens", "tokens > budgets.max_tokens"),)),
    Mutant("N5", "invariant", I + "test_chain_levels_advance_only_when_progress_says_so_and_in_order", (("evaluation/runner.py", "                current += 1\n", "                current += 2 if current + 2 < len(levels) and levels[current + 1].goal.is_met(progress) else 1\n"),)),
    Mutant("N6", "invariant", I + "test_chain_advance_exhaustive_over_every_short_key_sequence", (("evaluation/runner.py", "            if level.goal.is_met(progress):\n                close(True", "            if level.goal.is_met(progress) or (result.steps and current == 1 and result.steps % 3 == 0):\n                close(True"),)),
    Mutant("N7", "invariant", I + "test_q_update_stays_between_the_old_q_and_the_reward", (("agents/retrieval.py", "old + self.params.alpha * (reward - old)", "old + 2 * self.params.alpha * (reward - old)"),)),
    Mutant("N8", "invariant", I + "test_retention_decays_monotonically_and_recall_only_strengthens", (("agents/retrieval.py", "math.exp(-max(now - stats.last_access, 0) / stats.strength)", "math.exp(-abs(now - stats.last_access) / stats.strength)"),)),
    Mutant("N9", "invariant", I + "test_knowledge_section_fits_the_character_cap", (("agents/knowledge.py", "budget = self.max_chars - len(HEADER) - 1", "budget = self.max_chars - len(HEADER) + 2"),)),
    Mutant("N10", "invariant", I + "test_a_tool_call_parses_back_from_its_text", (("agents/harness/calls.py", 'f" x{times}" if times != 1 else ""', 'f" x{times}" if times > 2 else ""'),)),
    Mutant("N11", "invariant", T + "test_file_hashes_match_the_files", (("experiments/run.py", "hexdigest() if file.is_file() else None", 'hexdigest() if file.is_file() else ""'),)),
]


def run(mutant: Mutant) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "repo"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".venv", ".git", "__pycache__", ".hypothesis", ".claude", ".pytest_cache"))
        for name, old, new in mutant.edits:
            path = copy / name
            text = path.read_text()
            if old and old not in text:
                return False, f"edit target not found in {name}: {old[:60]!r}"
            path.write_text(text.replace(old, new, 1) if old else text + new)
        env = {**os.environ, "PYTHONPATH": str(copy), "HYPOTHESIS_STORAGE_DIRECTORY": str(Path(tmp) / "hyp")}
        done = subprocess.run([sys.executable, "-m", "pytest", mutant.test, "-x", "-q", "-p", "no:cacheprovider"], cwd=copy, env=env, capture_output=True, text=True)
    lines = done.stdout.splitlines()
    example = []
    for index, line in enumerate(lines):
        if "Failing test case" in line or "Falsifying example" in line:
            example = [row.strip() for row in lines[index : index + 6]]
            break
    return done.returncode != 0, " ".join(example) or (lines[-1] if lines else "")


def main() -> int:
    wanted = set(sys.argv[1:])
    caught = 0
    chosen = [m for m in MUTANTS if not wanted or m.id in wanted]
    for mutant in chosen:
        failed, detail = run(mutant)
        caught += failed
        print(f"{mutant.id} fix {mutant.fix}: {'CAUGHT' if failed else 'NOT CAUGHT'}  {mutant.test.split('::')[1]}\n    {detail[:400]}")
    print(f"{caught}/{len(chosen)} mutants caught")
    return 0 if caught == len(chosen) else 1


if __name__ == "__main__":
    raise SystemExit(main())
