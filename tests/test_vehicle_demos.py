"""Exercise the vehicle dynamics and simplified fluid assumptions."""

import os
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import quadrotor_flight as quad
import surface_boat as boat
import underwater_rov as rov


def run(model, data, step, duration):
    while data.time < duration:
        step(model, data)
        assert not np.any(data.warning.number)
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()


def test_skydio_takes_off_and_tracks_a_full_circle():
    model = quad.build_model()
    data = quad.reset(model)
    assert model.nu == 4
    assert model.body("drone").mass[0] == pytest.approx(1.325)
    np.testing.assert_allclose(
        model.body("drone").inertia, [0.06071129, 0.03646840, 0.02541170], rtol=1e-6
    )
    for i, ((x, y), z) in enumerate(zip(quad.ROTOR_POS, quad.ROTOR_HEIGHT)):
        actuator = model.actuator(f"thrust_{i}")
        assert actuator.trntype[0] == mj.mjtTrn.mjTRN_SITE
        np.testing.assert_allclose(model.site(f"thrust_{i}").pos, [x, y, z])
        assert actuator.gear[5] == pytest.approx(quad.SPIN[i] * quad.YAW_COEF)
        np.testing.assert_allclose(actuator.ctrlrange, [0, quad.MAX_THRUST])
    initial_z = data.body("drone").xpos[2]
    run(model, data, quad.step, 8)
    assert data.body("drone").xpos[2] > initial_z + 0.6
    assert np.linalg.norm(data.body("drone").xpos - quad.target(data.time)) < 0.15
    run(model, data, quad.step, 20)
    assert np.linalg.norm(data.body("drone").xpos - quad.target(data.time)) < 0.15
    assert all(
        0 <= data.actuator(f"thrust_{i}").ctrl[0] <= quad.MAX_THRUST for i in range(4)
    )
    assert np.isfinite(data.sensor("body_gyro").data).all()
    assert np.isfinite(data.sensor("body_acceleration").data).all()
    assert np.linalg.norm(data.sensor("body_quaternion").data) == pytest.approx(1)


def test_drone_target_velocity_matches_trajectory():
    dt = 1e-5
    for t in (0.5, 1.5, 2.5, 4.0, 7.0):
        numerical_velocity = (quad.target(t + dt) - quad.target(t - dt)) / (2 * dt)
        np.testing.assert_allclose(
            quad.target_velocity(t), numerical_velocity, atol=1e-8
        )


def test_rov_neutral_buoyancy_drag_and_cruise():
    model = rov.build_model()
    data = rov.reset(model)
    initial = data.body("rov").xpos.copy()
    mj.mj_step(model, data, nstep=250)
    mj.mj_forward(model, data)
    np.testing.assert_allclose(data.body("rov").xpos, initial, atol=1e-5)
    # Native fluid forces oppose motion in the surrounding medium.
    data.joint("rov_free").qvel[0] = 0.5
    mj.mj_forward(model, data)
    dof = model.jnt_dofadr[model.joint("rov_free").id]
    assert data.qfrc_fluid[dof] < 0
    data = rov.reset(model)
    run(model, data, rov.step, 10)
    position = data.body("rov").xpos.copy()
    assert position[0] > initial[0] + 0.6
    assert np.linalg.norm(position - rov.target(data.time)) < 0.4


def test_rov_cameras_lights_and_altimeter_follow_vehicle():
    model = rov.build_model()
    data = rov.reset(model)
    rov_id = model.body("rov").id
    front = model.camera("front_camera").id
    down = model.camera("down_camera").id
    assert model.cam_bodyid[front] == model.cam_bodyid[down] == rov_id
    front_direction = -data.cam_xmat[front].reshape(3, 3)[:, 2]
    down_direction = -data.cam_xmat[down].reshape(3, 3)[:, 2]
    np.testing.assert_allclose(front_direction, [0.981, 0, -0.196], atol=0.002)
    np.testing.assert_allclose(down_direction, [0, 0, -1], atol=1e-8)
    altitude = float(data.sensor("altitude").data[0])
    assert altitude == pytest.approx(0.585, abs=1e-5)
    lamps = [model.light(f"headlight_{side}").id for side in (-1, 1)]
    assert all(model.light_bodyid[i] == rov_id for i in lamps)
    initial_lights = data.light_xpos[lamps].copy()
    data.joint("rov_free").qpos[2] += 0.2
    mj.mj_forward(model, data)
    np.testing.assert_allclose(
        data.light_xpos[lamps] - initial_lights, [[0, 0, 0.2]] * 2
    )
    assert data.sensor("altitude").data[0] == pytest.approx(altitude + 0.2, abs=1e-5)


@pytest.mark.skipif(os.environ.get("MUJOCO_GL") != "egl", reason="requires EGL")
def test_rov_front_camera_shows_headlight_illumination():
    model = rov.build_model()
    data = rov.reset(model)
    with mj.Renderer(model, height=180, width=240) as renderer:
        renderer.update_scene(data, camera="front_camera")
        illuminated = renderer.render().copy()
        for side in (-1, 1):
            model.light_active[model.light(f"headlight_{side}").id] = 0
        renderer.update_scene(data, camera="front_camera")
        dark = renderer.render().copy()
        renderer.update_scene(data, camera="down_camera")
        downward = renderer.render().copy()
    assert illuminated.shape == downward.shape == (180, 240, 3)
    assert np.abs(illuminated.astype(float) - dark).mean() > 0.5
    assert not np.array_equal(illuminated, downward)


def test_boat_buoyancy_changes_with_immersion_and_rights_roll():
    model = boat.build_model()
    data = boat.reset(model)
    qpos = data.joint("boat_free").qpos
    dof = model.jnt_dofadr[model.joint("boat_free").id]
    forces = []
    for z in (0.25, 0.0, -0.2):
        qpos[2] = z
        mj.mj_forward(model, data)
        boat.fluid_forces(model, data)
        forces.append(data.qfrc_applied[dof + 2])
    assert forces[0] == pytest.approx(0, abs=1e-9)
    assert 0 < forces[1] < forces[2]
    assert forces[2] == pytest.approx(boat.WATER_DENSITY * 9.81 * boat.DISPLACEMENT)
    data = boat.reset(model)
    # Tip the vessel, then leave thrusters off and let buoyancy right it.
    yaw = np.array([2**-0.5, 0, 0, 2**-0.5])
    roll = np.array([np.cos(0.1), np.sin(0.1), 0, 0])
    quaternion = np.empty(4)
    mj.mju_mulQuat(quaternion, yaw, roll)
    data.joint("boat_free").qpos[3:7] = quaternion
    mj.mj_forward(model, data)
    for _ in range(round(2.0 / model.opt.timestep)):
        boat.fluid_forces(model, data, waves=False)
        mj.mj_step(model, data)
    rotation = data.body("boat").xmat.reshape(3, 3)
    final_roll = np.arctan2(rotation[2, 1], rotation[2, 2])
    assert abs(final_roll) < 0.06
    assert -0.05 < data.body("boat").xpos[2] < 0.15
    assert not np.any(data.warning.number)


def test_boat_drives_around_buoys():
    model = boat.build_model()
    data = boat.reset(model)
    initial = data.body("boat").xpos.copy()
    run(model, data, boat.step, 10)
    assert np.linalg.norm(data.body("boat").xpos[:2] - initial[:2]) > 0.5
    assert -0.05 < data.body("boat").xpos[2] < 0.15


def test_boat_gps_and_imu_readings_use_sensor_pose_and_velocity():
    model = boat.build_model()
    data = boat.reset(model)
    initial = boat.read_instruments(model, data, waves=False)
    np.testing.assert_allclose(initial["position"], data.site("gps").xpos)
    assert initial["heave"] == pytest.approx(0, abs=1e-8)
    assert initial["heading"] == pytest.approx(0, abs=1e-8)  # +Y is north
    assert initial["roll"] == pytest.approx(0, abs=1e-8)
    assert initial["pitch"] == pytest.approx(0, abs=1e-8)

    data.joint("boat_free").qpos[3:7] = [1, 0, 0, 0]  # +X is east
    data.joint("boat_free").qvel[:3] = [0.3, 0.4, 0]
    east = boat.read_instruments(model, data, waves=False)
    assert east["heading"] == pytest.approx(90)
    assert east["speed"] == pytest.approx(0.5)
    assert east["wave"] == 0
    assert np.isfinite(east["gyro"]).all()
    assert np.isfinite(east["acceleration"]).all()

    data.time = 2.0
    readings = boat.read_instruments(model, data)
    assert readings["wave"] == pytest.approx(
        boat.wave_height(readings["position"][0], data.time)
    )


def test_boat_buoyancy_oscillations_decay_without_thrusters():
    model = boat.build_model()
    data = boat.reset(model)
    mass = model.body_mass[model.body("boat").id]
    equilibrium = (
        boat.WATER_LEVEL
        + boat.HULL_HEIGHT / 2
        - boat.HULL_HEIGHT * mass / (boat.WATER_DENSITY * boat.DISPLACEMENT)
    )
    # Start slightly displaced to check damping, independently of the
    # now-equilibrated initial state and the optional waves.
    data.joint("boat_free").qpos[2] -= 0.01
    errors = []
    for _ in range(round(10 / model.opt.timestep)):
        boat.fluid_forces(model, data, waves=False)
        mj.mj_step(model, data)
        errors.append(float(data.joint("boat_free").qpos[2] - equilibrium))
    first = np.max(np.abs(errors[: round(2 / model.opt.timestep)]))
    last = np.max(np.abs(errors[-round(2 / model.opt.timestep) :]))
    assert last < first * 0.2
    assert not np.any(data.warning.number)


def test_boat_starts_at_calm_equilibrium_and_waves_change_buoyancy():
    model = boat.build_model()
    data = boat.reset(model)
    boat.fluid_forces(model, data, waves=False)
    mj.mj_forward(model, data)
    np.testing.assert_allclose(data.joint("boat_free").qacc, 0, atol=1e-8)
    initial_height = data.joint("boat_free").qpos[2]
    for _ in range(round(1 / model.opt.timestep)):
        boat.fluid_forces(model, data, waves=False)
        mj.mj_step(model, data)
    assert data.joint("boat_free").qpos[2] == pytest.approx(initial_height, abs=1e-7)

    # At the same pose and time, the changing surface changes buoyancy.
    data = boat.reset(model)
    data.time = 2.0
    boat.fluid_forces(model, data, waves=False)
    dof = model.jnt_dofadr[model.joint("boat_free").id]
    calm_force = data.qfrc_applied[dof + 2]
    boat.fluid_forces(model, data, waves=True)
    assert abs(data.qfrc_applied[dof + 2] - calm_force) > 0.1
    strip = model.body("wave_strip_10").mocapid[0]
    strip_pos = data.mocap_pos[strip]
    assert strip_pos[2] == pytest.approx(boat.wave_height(strip_pos[0], data.time))
    strip_ids = [
        model.body(f"wave_strip_{i}").mocapid[0] for i in range(boat.WAVE_SEGMENTS)
    ]
    assert np.std(data.mocap_pos[strip_ids, 2]) > 0.002
    buoy = model.body("buoy_body_0").mocapid[0]
    buoy_pos = data.mocap_pos[buoy]
    assert buoy_pos[2] == pytest.approx(
        boat.wave_height(buoy_pos[0], data.time) + boat.BUOY_CENTER_HEIGHT
    )

    # The sampled wave field produces actual hull motion without propulsion.
    data = boat.reset(model)
    heights = []
    for _ in range(round(4 / model.opt.timestep)):
        boat.fluid_forces(model, data, waves=True)
        mj.mj_step(model, data)
        heights.append(data.joint("boat_free").qpos[2])
    assert np.ptp(heights) > 0.02
    assert not np.any(data.warning.number)
