"""Reward, gym wrapper, encoder, and the PPO player against the shared interfaces."""

import json
from dataclasses import asdict

import pytest

torch = pytest.importorskip("torch")
gym = pytest.importorskip("gymnasium")

from agents.rl.encoding import EncoderConfig, ObservationEncoder
from agents.rl.player import PPOPlayer
from agents.rl.ppo import ActorCritic
from environments.gridworld import GridWorld, GridWorldConfig
from environments.lineworld import LineWorld
from environments.protocol import ObservationMode
from evaluation.goals import Goal
from evaluation.gym_env import EnvironmentGym
from evaluation.reward import ProgressReward
from evaluation.runner import Budgets, run

ALL = Goal("gridworld-all", "Talk, catch, and reach the milestone.", {"talked": True, "caught": True, "milestone": True})
ROUTE = "DOWN RIGHT A A DOWN RIGHT DOWN DOWN A A DOWN DOWN A RIGHT RIGHT RIGHT DOWN".split()


def test_reward_counts_progress_keys_that_change():
    reward = ProgressReward(ALL, per_key=1.0, completion=2.0, step_cost=0.1)
    before = {"talked": False, "caught": False, "milestone": False}
    scored = reward(before, {**before, "talked": True})
    assert scored.gained == ("talked",) and scored.total == pytest.approx(0.9) and not scored.goal_met
    done = reward({**before, "talked": True, "caught": True}, {"talked": True, "caught": True, "milestone": True})
    assert done.goal_met and done.total == pytest.approx(1 + 2 - 0.1)
    assert reward(before, before).total == pytest.approx(-0.1)


@pytest.mark.parametrize("mode", [ObservationMode.BOTH, ObservationMode.VISUAL])
def test_gym_wrapper_scores_the_known_route(mode):
    from gymnasium.utils.env_checker import check_env

    env = GridWorld(GridWorldConfig(mode))
    wrapper = EnvironmentGym(env, ProgressReward(ALL), ObservationEncoder(EncoderConfig(mode, len(env.legal_actions()))), 64)
    check_env(wrapper, skip_render_check=True)
    wrapper.reset()
    keys = [a.key for a in wrapper.actions]
    gained = []
    for key in ROUTE:
        _, _, terminated, truncated, info = wrapper.step(keys.index(key))
        gained += info["gained"]
    assert terminated and not truncated and gained == ["talked", "caught", "milestone"]


def test_encoder_remembers_own_presses_and_resets():
    env = GridWorld(GridWorldConfig(ObservationMode.VISUAL))
    encoder = ObservationEncoder(EncoderConfig(ObservationMode.VISUAL, 6, history=2))
    first = encoder.encode(env.observe())
    encoder.record(3)
    assert (encoder.encode(env.observe()) != first).any()
    encoder.reset()
    assert (encoder.encode(env.observe()) == first).all()


def _untrained_checkpoint(tmp_path, env, mode):
    actions = [asdict(a) for a in env.legal_actions()]
    config = EncoderConfig(mode, len(actions))
    net = ActorCritic(ObservationEncoder(config).size, len(actions), hidden=16)
    path = tmp_path / "policy.pt"
    torch.save({"model": net.state_dict(), "encoder": config.to_dict(), "actions": actions, "hidden": 16, "meta": {"rnd": False, "goal": {}, "reward": {}, "name": "test"}}, path)
    return path


def test_player_runs_under_the_runner_without_model_calls(tmp_path):
    env = LineWorld()
    goal = Goal("line", "Walk to the far right.", {"position": 9})
    player = PPOPlayer(_untrained_checkpoint(tmp_path, env, ObservationMode.BOTH))
    results = run(run_dir=tmp_path / "run", env=env, player=player, goal=goal, budgets=Budgets(max_steps=5))
    assert results[0].steps == 5 and results[0].invalid_decisions == 0 and results[0].model_calls == 0
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert config["agent"] == "rl_ppo" and config["mechanisms"]["history"] is False
