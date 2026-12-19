"""Continuation checks use saved populations; never execute evolution."""

import gzip
import os
from pathlib import Path
import pickle
import random
import pytest

from line_follower.config import EpisodeConfig, RobotConfig
from line_follower.experiments import TrainConfig, _save_checkpoint
from line_follower.fitness import progress_fitness
from line_follower.suites import training_batch
from line_follower.tracks import GeneratorConfig, straight_track, validate_track


def test_speed_bonus_requires_completion_and_keeps_completion_dominant():
    def score(p, completed, time, beta=.2):
        return progress_fitness(p, completed, time, 60, 0, 60, beta)
    assert score(.7, False, 5) == score(.7, False, 5, beta=0)
    assert score(0, False, 5) < 0
    assert score(1, True, 20) - score(1, True, 40) == pytest.approx(.1)
    assert score(1, True, 60) > score(.999, False, 0)
    with pytest.raises(ValueError):
        EpisodeConfig(completion_speed_bonus=-.1)
    with pytest.raises(ValueError):
        EpisodeConfig(completion_speed_bonus=1)


def test_checkpoint_retry_keeps_last_committed_state_if_replacement_stays_locked(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pkl.gz"
    _save_checkpoint(path, {"committed": 1})
    original = Path.replace
    attempts = []
    def briefly_locked(temporary, target):
        attempts.append(target)
        if len(attempts) < 3:
            raise PermissionError("Windows reader lock")
        return original(temporary, target)
    monkeypatch.setattr(Path, "replace", briefly_locked)
    monkeypatch.setattr("line_follower.experiments.time.sleep", lambda seconds: None)
    _save_checkpoint(path, {"committed": 2})
    assert len(attempts) == 3
    import gzip, pickle
    with gzip.open(path, "rb") as stream:
        assert pickle.load(stream) == {"committed": 2}
    def permanently_locked(*args):
        raise PermissionError("Persistent lock")
    monkeypatch.setattr(Path, "replace", permanently_locked)
    with pytest.raises(PermissionError):
        _save_checkpoint(path, {"committed": 3})
    with gzip.open(path, "rb") as stream:
        assert pickle.load(stream) == {"committed": 2}


def test_continuation_profile_is_shared_reproducible_and_has_fresh_zigzags():
    fixed = straight_track()
    first = training_batch(0, "multi", 100, 200, fixed, set(), set(), GeneratorConfig(), 4, "zigzag")
    repeated = training_batch(0, "multi", 100, 200, fixed, set(), set(), GeneratorConfig(), 4, "zigzag")
    assert first == repeated
    assert [t.difficulty for t in first] == ["beginner", "intermediate", "advanced", "advanced"]
    assert all("zigzag" in first[i].features for i in (1, 3))
    # Each motif has three 90-degree turns and two 45-degree entrance/exit turns.
    assert sum(s.kind == "corner" and s.feature == "zigzag" for s in first[3].sections) >= 10
    assert all(not validate_track(t) for t in first)
    forbidden = {t.geometry_hash for t in first}
    second = training_batch(0, "multi", 101, 200, fixed, forbidden, set(), GeneratorConfig(), 4, "zigzag")
    assert not forbidden & {t.geometry_hash for t in second}
    with pytest.raises(ValueError, match="multiple of four"):
        TrainConfig(strategy="multi", track_profile="zigzag", episodes_per_genome=3)


def test_dense_zigzag_generation_retries_failed_seeds():
    failures = []
    tracks = training_batch(0, "multi", 104, 200, straight_track(), set(), set(),
                            GeneratorConfig(), 4, "zigzag", generation_failures=failures)
    assert len(tracks) == 4
    assert all(not validate_track(t) for t in tracks)
    assert any(f["seed"] == 16842410141962136783 for f in failures)


@pytest.mark.skipif(os.environ.get("RUN_MUJOCO_GPU_TEST") != "1", reason="Opt-in CUDA backend check")
def test_continuation_speed_and_bonus_use_the_same_cpu_and_gpu_accounting():
    import math
    import neat
    from importlib.resources import files
    from line_follower.controllers import load_neat_config
    from line_follower.experiments import Evaluator

    config = load_neat_config(files("line_follower").joinpath("configs/neat.txt"))
    previous = random.getstate()
    random.seed(42)
    genome = neat.DefaultGenome(1)
    genome.configure_new(config.genome_config)
    random.setstate(previous)
    for node in genome.nodes.values():
        node.bias, node.activation = math.log(.6/.4)/5, "sigmoid"
    for connection in genome.connections.values():
        connection.weight = 0
    robot, episode = RobotConfig(max_speed=.35), EpisodeConfig(completion_speed_bonus=.2)
    with Evaluator(robot, episode, config, time_limit=2) as cpu:
        expected = cpu.validate(genome, [straight_track(.03)])[0]
    with Evaluator(robot, episode, config, backend="gpu", gpu_batch_size=1, time_limit=2) as gpu:
        actual = gpu.validate(genome, [straight_track(.03)])[0]
    assert expected.completed and actual.completed
    assert actual.score == pytest.approx(expected.score, abs=.004)
    assert actual.score == pytest.approx(progress_fitness(actual.progress, True, actual.elapsed_s,
        actual.time_limit_s, actual.legacy_return, actual.control_steps, .2))
