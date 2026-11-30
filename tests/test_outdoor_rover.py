"""Check mobile rover motion and navigation sensor measurements."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "outdoor_rover", Path(__file__).resolve().parents[1] / "examples/outdoor_rover.py"
)
rover = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rover)


def test_sensors_and_wheel_drive():
    sim = rover.OutdoorRover()
    initial = sim.read_sensors()
    assert initial["lidar_ranges"].shape == (rover.LIDAR_RAYS,)
    assert np.isfinite(initial["lidar_ranges"]).any()
    assert np.isclose(np.linalg.norm(initial["orientation"]), 1)
    sim.command(3, 3)
    sim.step(1500)
    after = sim.read_sensors()
    assert after["position"][0] > initial["position"][0] + 1
    assert np.all(after["wheel_angles"] > 1)
    assert after["velocity_body"][0] > 0
    assert np.isfinite(after["specific_force_body"]).all()
    with pytest.raises(ValueError):
        sim.command(np.nan, 0)


def test_lidar_detects_obstacle_at_known_distance():
    sim = rover.OutdoorRover()
    # Place a tree trunk 2 metres ahead of the sensor in an unobstructed area.
    sim.data.joint("base").qpos[:3] = [-3, 2, 0.23]
    sim.step(1)
    ranges = sim.lidar()
    forward = np.argmin(np.abs(sim.lidar_angles))
    assert ranges[forward] == pytest.approx(1.84, abs=0.03)


def test_track_controller_completes_a_lap():
    sim = rover.OutdoorRover()
    positions = []
    for _ in range(2000):
        rover.follow_track(sim)
        sim.step(10)
        positions.append(sim.data.xpos[sim.model.body("rover").id, :2].copy())
    positions = np.asarray(positions)
    radial = positions - rover.TRACK_CENTER
    angles = np.unwrap(np.arctan2(radial[:, 1], radial[:, 0]))
    assert angles[-1] - angles[0] > 2 * np.pi
    assert np.max(np.abs(np.linalg.norm(radial, axis=1) - rover.TRACK_RADIUS)) < 0.2
    assert sim.data.xpos[sim.model.body("rover").id, 2] > 0.2


def test_spec_can_be_extended_before_compilation():
    spec = rover.build_spec()
    spec.worldbody.add_site(name="custom_waypoint", pos=[1, 1, 0.5])
    model = spec.compile()
    assert model.site("custom_waypoint").id >= 0
