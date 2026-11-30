"""Exercise steering and sensor measurements in the tendon snake example."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "tendon_snake", Path(__file__).resolve().parents[1] / "examples/tendon_snake.py"
)
snake = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snake)


def test_steering_pose_and_tendon_sensors():
    sim = snake.SnakeSim()
    initial, _, lengths, contacts, force = sim.readings()
    assert contacts == 0 and force == 0
    sim.command([0.3, 0, 0, 0])
    sim.step(2000)
    poses, tensions, bent_lengths, _, _ = sim.readings()
    assert poses[-1][0][0] > initial[-1][0][0] + 0.01
    assert bent_lengths[0] < lengths[0]
    np.testing.assert_allclose(tensions, [0.3, 0, 0, 0])
    assert all(np.isclose(np.linalg.norm(q), 1) for _, q in poses)
    with pytest.raises(ValueError):
        sim.command([float("nan")] * 4)


def test_obstacle_contact_in_demo():
    sim = snake.SnakeSim()
    peak = 0
    for _ in range(300):
        snake.demo(sim)
        sim.step(10)
        peak = max(peak, sim.readings()[-1])
    assert peak > 0.001


def test_spec_can_be_extended_before_compilation():
    spec = snake.build_spec()
    spec.worldbody.add_site(name="custom_target", pos=[0, 0, 0.1])
    model = spec.compile()
    assert model.site("custom_target").id >= 0
