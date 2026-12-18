"""Exercise the public research API against the existing physics/evaluator."""

from dataclasses import asdict

import numpy as np
import pytest

from line_follower import LineFollowingEnv
from line_follower.config import EpisodeConfig, RobotConfig
from line_follower.episodes import run_episode
from line_follower.simulation import Simulation
from line_follower.tracks import straight_track


class ConstantController:
    def reset(self):
        pass

    def act(self, observation, dt):
        return np.array([.4, .4])


def test_matches_original_episode_metrics_and_reward():
    track = straight_track()
    config = RobotConfig()
    expected = asdict(run_episode(Simulation(config), track, ConstantController(),
                                 time_limit=.25, detailed=True))
    with LineFollowingEnv(config, track=track, time_limit=.25) as env:
        obs, info = env.reset(seed=42)
        assert obs.shape == (15,) and obs.dtype == np.float32
        assert set(obs) <= {0, 1}
        total_reward = 0
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step([.4, .4])
            total_reward += reward
            done = terminated or truncated
        assert not terminated and truncated
        assert info['episode_result'] == expected
        assert total_reward == pytest.approx(info['progress_m'])
        with pytest.raises(RuntimeError):
            env.step([0, 0])


def test_stall_is_termination_not_timeout():
    with LineFollowingEnv(track=straight_track(), episode_config=EpisodeConfig(stall_seconds=.1)) as env:
        env.reset()
        for _ in range(20):
            _, _, terminated, truncated, info = env.step([0, 0])
            if terminated or truncated:
                break
        assert terminated and not truncated and info['termination'] == 'stalled'


def test_completion_is_termination():
    with LineFollowingEnv(track=straight_track(.2)) as env:
        env.reset()
        for _ in range(600):
            _, _, terminated, truncated, info = env.step([.5, .5])
            if terminated or truncated:
                break
        assert terminated and not truncated and info['completed']


def test_reset_seed_reproduces_track_and_dynamics():
    with LineFollowingEnv(time_limit=.1) as env:
        traces = []
        for _ in range(2):
            obs, info = env.reset(seed=42)
            observations = [obs.copy()]
            for _ in range(3):
                obs, _, _, _, info = env.step([.25, .2])
                observations.append(obs.copy())
            traces.append((np.array(observations), info))
        np.testing.assert_array_equal(traces[0][0], traces[1][0])
        assert traces[0][1] == traces[1][1]


def test_fixed_track_override_and_reset_after_done():
    original = straight_track(.4)
    other = straight_track(.6)
    with LineFollowingEnv(track=original, time_limit=.01) as env:
        env.reset(track=other)
        assert env.track is other
        env.step([0, 0])
        env.reset()
        assert env.track is original
        env.step([0, 0])


@pytest.mark.parametrize('action', [[1], [1, 2, 3], [np.nan, 0], [0, np.inf]])
def test_invalid_actions_do_not_advance(action):
    with LineFollowingEnv(track=straight_track()) as env:
        env.reset()
        with pytest.raises(ValueError):
            env.step(action)
        assert env.simulation.state.time == 0


def test_clips_actions_and_custom_reward():
    with LineFollowingEnv(track=straight_track(), reward_fn=lambda old, new: 2.5) as env:
        obs, _ = env.reset()
        obs[:] = 9  # Returned observations must not mutate the simulation.
        _, reward, _, _, _ = env.step([2, -2])
        assert reward == 2.5
        np.testing.assert_array_equal(env.simulation.last_action, [1, -1])
        assert set(env.simulation.observation) <= {0, 1}


def test_lifecycle_and_configuration_errors():
    with pytest.raises(ValueError):
        LineFollowingEnv(time_limit=0)
    with pytest.raises(ValueError):
        LineFollowingEnv(difficulty='unknown')
    with LineFollowingEnv(track=straight_track()) as env:
        with pytest.raises(RuntimeError):
            env.step([0, 0])
        env.reset()
        with pytest.raises(RuntimeError):
            env.render()
    with pytest.raises(RuntimeError):
        env.reset()
