"""Check mobile rover motion and navigation sensor measurements."""

import importlib.util
from pathlib import Path

import mujoco as mj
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


def test_heightfield_is_uneven_and_supports_the_rover():
    sim = rover.OutdoorRover()
    ground_id = sim.model.geom("ground").id
    assert sim.model.geom_type[ground_id] == mj.mjtGeom.mjGEOM_HFIELD

    # Vertical rays sample the physical surface at several points on the road.
    groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    heights = []
    for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        x, y = rover.TRACK_CENTER + rover.TRACK_RADIUS * np.array(
            [np.cos(angle), np.sin(angle)]
        )
        hit = np.array([-1], dtype=np.int32)
        distance = mj.mj_ray(
            sim.model,
            sim.data,
            np.array([x, y, 0.8]),
            np.array([0.0, 0.0, -1.0]),
            groups,
            True,
            -1,
            hit,
        )
        assert hit[0] == ground_id
        heights.append(0.8 - distance)
    assert np.ptp(heights) > 0.04

    sim.step(500)
    wheels = {sim.model.geom(f"{name}_wheel").id for name in rover.WHEELS}
    assert any(
        ground_id in (contact.geom1, contact.geom2)
        and (contact.geom1 in wheels or contact.geom2 in wheels)
        for contact in sim.data.contact
    )


def test_track_sections_increase_in_roughness_and_follow_physical_surface():
    sim = rover.OutdoorRover()
    ground_id = sim.model.geom("ground").id
    ground_group = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    visual_group = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
    roughness = []
    for section in range(3):
        heights = []
        road_samples = 0
        for progress in np.linspace(0.12, 0.88, 80):
            angle = rover.SECTION_START + (section + progress) * rover.SECTION_LENGTH
            x, y = rover.TRACK_CENTER + rover.TRACK_RADIUS * np.array(
                [np.cos(angle), np.sin(angle)]
            )
            assert rover.track_section(x, y) == section
            origin = np.array([x, y, 0.9])
            direction = np.array([0.0, 0.0, -1.0])
            hit = np.array([-1], dtype=np.int32)
            ground_distance = mj.mj_ray(
                sim.model, sim.data, origin, direction, ground_group, True, -1, hit
            )
            assert hit[0] == ground_id
            heights.append(-ground_distance)
            visual_distance = mj.mj_ray(
                sim.model, sim.data, origin, direction, visual_group, True, -1, hit
            )
            name = sim.model.geom(int(hit[0])).name if hit[0] >= 0 else ""
            if name == f"dirt_track_{section}":
                # The decorative road should lie just above the contact surface.
                assert 0.005 < ground_distance - visual_distance < 0.020
                road_samples += 1
        assert road_samples > 65
        roughness.append(np.sqrt(np.mean(np.diff(heights) ** 2)))
    assert roughness[1] > 2 * roughness[0]
    assert roughness[2] > 2 * roughness[1]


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
