"""The OpenAI-compatible client, and training records built in the direct player's exact format. No ROM, no GPU."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from agents.common import render_observation
from agents.direct import DirectPolicy
from agents.models import Message, OpenAICompatibleChat, ScriptedModel
from environments.lineworld import LineWorld, LineWorldConfig
from environments.protocol import ObservationMode, Press
from evaluation.goals import Chain, Goal, Level
from training.data import chat_record, current_goal, level_steps, select_records, snapshot_text, teacher_key


def test_openai_request_shape_and_reply():
    seen = {"seeds": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen["seeds"].append(seen["body"]["seed"])
            reply = json.dumps({"choices": [{"message": {"content": "RIGHT"}}], "usage": {"prompt_tokens": 12, "completion_tokens": 1}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=lambda: [server.handle_request() for _ in range(2)], daemon=True).start()
    model = OpenAICompatibleChat("porygon-sft", host=f"http://127.0.0.1:{server.server_port}", seed=7, max_tokens=16)
    model.chat([Message("user", "go")], think=False)
    call = model.chat([Message("user", "go", images=[b"png"])], think=False)
    server.server_close()
    assert seen["seeds"] == [7, 8]
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["model"] == "porygon-sft" and seen["body"]["max_tokens"] == 16
    assert seen["body"]["messages"][0]["content"][1]["image_url"]["url"] == "data:image/png;base64,cG5n"
    assert call.output == "RIGHT" and call.prompt_tokens == 12 and call.completion_tokens == 1
    assert call.messages[0]["images"] == 1


def test_openai_failure_is_logged_not_raised():
    call = OpenAICompatibleChat("m", host="http://127.0.0.1:9", timeout_seconds=1).chat([Message("user", "go")], think=False)
    assert call.error and call.output == ""


def test_training_record_is_the_request_the_direct_player_sends():
    env = LineWorld(LineWorldConfig(mode=ObservationMode.STRUCTURED))
    observation = env.reset()
    model = ScriptedModel(lambda messages: "RIGHT")
    player = DirectPolicy(model)
    goal = Goal("reach-end", "Walk to the far right.", {"x": 9})
    player.start_trial(goal.text)
    player.decide(observation, env.legal_actions())
    sent = model.calls[0].messages

    record = {"snapshot": dict(observation.state), "legal_actions": [a.key for a in env.legal_actions()], "action": "RIGHT",
              "steps": [0, 0], "count": 1}
    built = chat_record(record, goal)["messages"]
    assert built[0]["content"] == sent[0]["content"]
    assert built[1]["content"] == sent[1]["content"]
    assert built[2] == {"role": "assistant", "content": "RIGHT"}
    assert snapshot_text(dict(observation.state)) == render_observation(observation)[0]


def test_novelty_pays_once_per_new_signature_and_counts_the_start_as_seen():
    from evaluation.reward import NoveltyReward

    bonus = NoveltyReward({"tile": ("map", "x", "y"), "map": ("map",)}, {"tile": 0.02, "map": 0.2})
    bonus.reset({"map": [4, 1], "x": 6, "y": 6})
    assert bonus({"map": [4, 1], "x": 6, "y": 6}) == (0.0, ())
    assert bonus({"map": [4, 1], "x": 7, "y": 6}) == (0.02, ("tile",))
    assert bonus({"map": [4, 1], "x": 7, "y": 6}) == (0.0, ())  # revisits earn nothing
    total, names = bonus({"map": [4, 0], "x": 7, "y": 6})
    assert names == ("tile", "map") and abs(total - 0.22) < 1e-9


def test_gae_is_terminal_on_success_and_bootstraps_on_a_cut():
    import pytest

    pytest.importorskip("peft")
    import torch

    from training.ppo import Critic, Episode, Start, Turn, assign_advantages

    critic = Critic(4)
    for module in critic.net:  # a critic that predicts 1.0 everywhere
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.zeros_(module.weight)
            torch.nn.init.zeros_(module.bias)
    critic.net[-1].bias.data.fill_(1.0)
    start = Start(Path("s"), Goal("g", "G", {"x": 1}), 25, 10)
    met = Episode(start, [Turn([1], [2], torch.zeros(4), reward=0.0), Turn([1], [2], torch.zeros(4), reward=2.0)], met=True)
    cut = Episode(start, [Turn([1], [2], torch.zeros(4), reward=0.0)], met=False)
    assign_advantages([met, cut], critic, gamma=1.0, lam=1.0)
    assert met.turns[1].advantage == pytest.approx(2.0 - 1.0)  # terminal: no bootstrap
    assert met.turns[0].advantage == pytest.approx(0.0 + 1.0 - 1.0 + 1.0)  # delta 0, plus the later delta
    assert cut.turns[0].advantage == pytest.approx(0.0 + 1.0 - 1.0)  # bootstraps from its own value


def test_levels_are_met_in_order_and_label_the_steps_before_them():
    chain = Chain("c", (Level(Goal("a", "A", {"x": 1})), Level(Goal("b", "B", {"x": 0})), Level(Goal("c", "C", {"x": 2}))))
    progress = [{"x": 0}, {"x": 1}, {"x": 0}, {"x": 2}]
    met = level_steps(progress, chain)
    assert met == [1, 2, 3]  # level b is not credited at step 0, before a was met
    assert [current_goal(s, chain, met).task_id for s in range(4)] == ["a", "a", "b", "c"]
    assert current_goal(4, chain, met) is None


def test_a_press_that_leaves_the_snapshot_unchanged_is_dropped_unless_kept():
    menu = {"context": "battle", "battle": {"menu": "action", "input_ready": True}}
    moved = {"context": "battle", "battle": {"menu": "move", "input_ready": True}}
    replayed = [
        {"step": 0, "action": "WAIT", "before": menu, "progress": {}, "legal_actions": ["A", "WAIT"], "task_id": "g"},
        {"step": 1, "action": "A", "before": menu, "progress": {}, "legal_actions": ["A", "WAIT"], "task_id": "g"},
        {"step": 2, "action": "WAIT", "before": moved, "progress": {}, "legal_actions": ["A", "WAIT"], "task_id": "g"},
    ]
    goals = {"g": Goal("g", "Win.", {"x": 1})}

    train, _, counts = select_records(replayed, goals, holdout_from=99)
    assert [r["messages"][-1]["content"] for r in train] == ["A", "WAIT"]  # the last step has no next snapshot to compare
    assert counts["dropped_noops"] == {"battle:WAIT": 1}

    train, _, counts = select_records(replayed, goals, holdout_from=99, keep_noops=True)
    assert [r["messages"][-1]["content"] for r in train] == ["WAIT", "A", "WAIT"]
    assert not counts["dropped_noops"]


def test_the_battle_teacher_labels_menus_with_the_first_key_toward_the_strongest_move():
    tackle = {"id": "tackle", "kind": "attack", "power": 35, "effectiveness": 1.0, "uses_left": 35, "keys": ["A"]}
    vine = {"id": "vine whip", "kind": "attack", "power": 35, "effectiveness": 4.0, "uses_left": 10, "keys": ["RIGHT", "DOWN", "A"]}
    menu = {"context": "battle", "battle": {"menu": "move", "input_ready": True, "options": [tackle, vine], "opponent": {}}}
    # the adapter plans each option's keys from the cursor, so once it is on the vine whip that is A
    after = {"context": "battle", "battle": {"menu": "move", "input_ready": True, "options": [{**tackle, "keys": ["LEFT", "A"]}, {**vine, "keys": ["A"]}], "opponent": {}}}
    assert teacher_key(menu) == "RIGHT"
    assert teacher_key({"context": "overworld"}) is None
    replayed = [
        {"step": 0, "action": "A", "before": menu, "progress": {}, "legal_actions": ["A", "RIGHT"], "task_id": "g"},
        {"step": 1, "action": "A", "before": after, "progress": {}, "legal_actions": ["A", "RIGHT"], "task_id": "g"},
    ]
    goals = {"g": Goal("g", "Win.", {"x": 1})}
    train, _, counts = select_records(replayed, goals, holdout_from=99, battle_teacher=True)
    assert train[0]["messages"][-1]["content"] == "RIGHT"
    assert counts["relabeled"] == {"A->RIGHT": 1}
    train, _, counts = select_records(replayed, goals, holdout_from=99)
    assert train[0]["messages"][-1]["content"] == "A" and not counts["relabeled"]
