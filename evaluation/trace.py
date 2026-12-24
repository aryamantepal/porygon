"""Read a trial step by step: what the agent said, what it pressed, and what actually changed.

    uv run python -m evaluation.trace runs/gridworld-7b-v2-react            # trial 0
    uv run python -m evaluation.trace runs/gridworld-7b-v2-react --trial 2 --width 0

Each line pairs the agent's reasoning with the environment's progress after the
press, so a claim ("I have moved next to the person") sits beside the position
that says whether it happened. A skill program Voyager wrote is printed in full under
the step that wrote it, and Reflexion's reflections under the step they enter the
context at and the end of the trial that wrote them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def reasoning(decision: dict[str, Any]) -> str:
    """The agent's own words for this decision, whatever architecture wrote them."""
    trace = decision.get("trace") or {}
    if trace.get("thought"):
        return trace["thought"]
    said = []
    for event in trace.get("events") or []:
        for key in ("why", "task", "explain", "error", "reason", "result"):
            if event.get(key):
                said.append(f"[{event['type']}] {event[key]}")
                break
    if said:
        return " / ".join(said)
    calls = decision.get("calls") or []
    return calls[-1].get("output", "") if calls else ""


def programs(decision: dict[str, Any]) -> list[dict[str, Any]]:
    """The skill programs this decision wrote (Voyager), as logged."""
    events = (decision.get("trace") or {}).get("events") or []
    return [event for event in events if isinstance(event, dict) and event.get("type") == "program"]


def written_reflection(record: dict[str, Any]) -> dict[str, Any] | None:
    """The reflection a `trial_end` record holds (Reflexion), or None."""
    review = record.get("review") or {}
    return (review.get("trace") or {}).get("reflection")


def reflections_through(run_dir: Path, trial: int) -> dict[str, dict[str, Any]]:
    """Every reflection written by the end of `trial`, by id.

    A decision logs only the ids it had in context; the text is in the log of the earlier
    trial that wrote it. A trial that was cut short wrote none.
    """
    found = {}
    for index in range(trial + 1):
        path = run_dir / "trials" / f"{index:03d}" / "steps.jsonl"
        lines = path.read_text().splitlines() if path.is_file() else []
        record = json.loads(lines[-1]) if lines else {}
        reflection = written_reflection(record) if record.get("kind") == "trial_end" else None
        if reflection:
            found[reflection["id"]] = reflection
    return found


def _block(text: str) -> list[str]:
    return [f"       | {line}" for line in text.splitlines()]


def _program_lines(program: dict[str, Any]) -> list[str]:
    lines = [f"       program {program.get('name') or '(rejected)'}, attempt {program.get('attempt')}"]
    for source in [*(program.get("definitions") or {}).values(), program.get("source") or ""]:
        lines += _block(source)
    for name, source in (program.get("calls") or {}).items():
        lines += [f"       calls {name}", *_block(source)]
    return lines


def _reflection_lines(id: str, reflection: dict[str, Any] | None, what: str) -> list[str]:
    if reflection is None:
        return [f"reflection {id} {what} (its text is not in this run's logs)"]
    origin = f"trial {reflection['written_after_trial']}, {reflection['failure']}"
    return [f"reflection {id} {what} ({origin})", *_block(reflection["text"])]


def describe(records: list[dict[str, Any]], width: int, reflections: dict[str, dict[str, Any]] | None = None) -> list[str]:
    """`reflections` (from `reflections_through`) gives the text of the ones a decision had in context."""
    lines, before, in_context = [], None, []
    for record in records:
        if record["kind"] == "reset":
            before = record.get("progress")
            lines.append(f"start   {json.dumps(before)}")
            continue
        if record["kind"] == "trial_end":
            lines.append(f"end     {json.dumps({k: v for k, v in record.items() if k != 'kind'})}")
            if written := written_reflection(record):
                lines += _reflection_lines(written["id"], written, "written")
            continue
        if record["kind"] == "level":
            detail = {k: v for k, v in record.items() if k in ("task_id", "steps", "model_calls", "carried_by", "warning")}
            lines.append(f"level {record['level']} {record['event']} at step {record['step']} {json.dumps(detail)}")
            continue
        if record["kind"] != "decision":
            continue
        shown = (record["decision"].get("trace") or {}).get("reflections_in_context") or []
        for id in shown:
            if id not in in_context:
                lines += _reflection_lines(id, (reflections or {}).get(id), "in context")
        in_context = shown
        after = record.get("progress") or {}
        action = record["decision"].get("action")
        pressed = action["key"] if action else "INVALID"
        changed = {k: v for k, v in after.items() if not before or before.get(k) != v}
        effect = json.dumps(changed) if changed else "no change"
        text = " ".join(reasoning(record["decision"]).split())
        if width and len(text) > width:
            text = text[: width - 1] + "…"
        lines.append(f"{record['step']:>4} {pressed:<7} {effect}\n       {text}")
        for program in programs(record["decision"]):
            lines += _program_lines(program)
        before = after or before
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--width", type=int, default=160, help="truncate reasoning to this many characters; 0 for all")
    args = parser.parse_args()
    path = args.run_dir / "trials" / f"{args.trial:03d}" / "steps.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    print("\n".join(describe(records, args.width, reflections_through(args.run_dir, args.trial))))
    outcome = path.parent / "outcome.json"
    if outcome.exists():
        o = json.loads(outcome.read_text())
        tokens = o["prompt_tokens"] + o["completion_tokens"]
        print(f"cost    {o['steps']} presses, {o.get('frames', '?')} frames, {o['model_calls']} model calls, {tokens} tokens, {o['wall_seconds']:.0f}s ({o['reason']})")


if __name__ == "__main__":
    main()
