"""Behavioral checks for the full hand's underactuated finger joints."""

import importlib.util
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

path = Path(__file__).resolve().parents[1] / "examples" / "shadow_hand_tendon.py"
spec = importlib.util.spec_from_file_location("shadow_hand_tendon", path)
hand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hand)


def angles(data, finger):
    return np.degrees(
        [data.joint(f"rh_{finger}J2").qpos[0], data.joint(f"rh_{finger}J1").qpos[0]]
    )


def test_full_hand_tendon_actuators_and_sequence():
    model = hand.build_spec().compile()
    data = mj.MjData(model)
    assert model.nu == 20
    assert model.ntendon == 4
    assert model.neq == 0
    for f in hand.FINGERS:
        for n in (1, 2):
            with pytest.raises(KeyError):
                model.actuator(f"rh_A_{f}J{n}")
    ids = [model.actuator(f"flexion_{f}").id for f in hand.FINGERS]
    for command, expected in (
        (45, (45, 0)),
        (90, (90, 0)),
        (135, (90, 45)),
        (180, (90, 90)),
        (135, (90, 45)),
        (90, (90, 0)),
        (45, (45, 0)),
        (0, (0, 0)),
    ):
        data.ctrl[ids] = np.deg2rad(command)
        for _ in range(3000):
            mj.mj_step(model, data)
            assert np.all(data.actuator_force[ids] >= -1e-10)
            assert np.all(data.actuator_force[ids] <= hand.FLEXOR_TORQUE_LIMIT + 1e-10)
        for f in hand.FINGERS:
            np.testing.assert_allclose(angles(data, f), expected, atol=2)
    assert not np.any(data.warning.number)


@pytest.mark.parametrize("command", [45, 90, 135, 180])
def test_flexor_step_response_does_not_overshoot(command):
    model = hand.build_spec().compile()
    data = mj.MjData(model)
    for finger in hand.FINGERS:
        data.actuator(f"flexion_{finger}").ctrl[0] = np.deg2rad(command)
    samples = []
    for _ in range(3000):
        mj.mj_step(model, data)
        samples.append([angles(data, finger) for finger in hand.FINGERS])
    samples = np.asarray(samples)
    assert np.max(samples.sum(axis=2)) <= command + 1
    if command <= 90:
        assert np.max(samples[:, :, 1]) < 2
    assert np.all(np.abs(samples[-1].sum(axis=1) - command) < 2)
    assert not np.any(data.warning.number)


def test_flexor_release_does_not_undershoot():
    model = hand.build_spec().compile()
    data = mj.MjData(model)
    actuator = data.actuator("flexion_FF")
    actuator.ctrl[0] = np.pi
    for _ in range(3000):
        mj.mj_step(model, data)
    for command in (135, 90, 45, 0):
        actuator.ctrl[0] = np.deg2rad(command)
        samples = []
        for _ in range(3000):
            mj.mj_step(model, data)
            samples.append(angles(data, "FF").sum())
        assert min(samples) >= samples[-1] - 1
        assert abs(samples[-1] - command) < 2
    assert not np.any(data.warning.number)


def test_flexor_stalls_at_its_force_limit_under_load():
    model = hand.build_spec().compile()
    data = mj.MjData(model)
    data.actuator("flexion_FF").ctrl[0] = np.pi
    for joint in ("rh_FFJ1", "rh_FFJ2"):
        data.qfrc_applied[model.joint(joint).dofadr[0]] = -0.4
    for _ in range(2500):
        mj.mj_step(model, data)
    assert data.actuator("flexion_FF").force[0] == pytest.approx(
        hand.FLEXOR_TORQUE_LIMIT
    )
    assert np.max(np.abs(angles(data, "FF"))) < 1
    assert not np.any(data.warning.number)


def test_fingers_and_other_hand_joints_can_be_controlled_independently():
    model = hand.build_spec().compile()
    data = mj.MjData(model)
    data.actuator("flexion_FF").ctrl[0] = np.deg2rad(45)
    data.actuator("flexion_MF").ctrl[0] = np.deg2rad(135)
    data.actuator("rh_A_THJ4").ctrl[0] = 0.5
    data.actuator("rh_A_RFJ3").ctrl[0] = 0.4
    for _ in range(3000):
        mj.mj_step(model, data)
    np.testing.assert_allclose(angles(data, "FF"), [45, 0], atol=2)
    np.testing.assert_allclose(angles(data, "MF"), [90, 45], atol=2)
    np.testing.assert_allclose(angles(data, "RF"), [0, 0], atol=2)
    assert abs(data.joint("rh_THJ4").qpos[0] - 0.5) < 0.05
    assert abs(data.joint("rh_RFJ3").qpos[0] - 0.4) < 0.05
    assert not np.any(data.warning.number)


def test_contact_can_redirect_motion_from_pip_to_dip():
    spec = hand.build_spec()
    initial_model = spec.compile()
    initial_data = mj.MjData(initial_model)
    mj.mj_forward(initial_model, initial_data)
    proximal = initial_data.body("rh_ffproximal")
    position = proximal.xpos + proximal.xmat.reshape(3, 3) @ [0, -0.022, 0.066]
    spec.worldbody.add_geom(
        name="obstacle",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        pos=position,
        size=[0.005, 0, 0],
    )
    model = spec.compile()
    data = mj.MjData(model)
    data.actuator("flexion_FF").ctrl[0] = np.pi / 2
    for _ in range(500):
        mj.mj_step(model, data)
    pip, dip = angles(data, "FF")
    obstacle = model.geom("obstacle").id
    finger_bodies = {model.body("rh_ffmiddle").id, model.body("rh_ffdistal").id}
    assert any(
        obstacle in (c.geom1, c.geom2)
        and (
            model.geom_bodyid[c.geom1] in finger_bodies
            or model.geom_bodyid[c.geom2] in finger_bodies
        )
        for c in data.contact
    )
    assert pip < 60
    assert dip > 30
    assert not np.any(data.warning.number)


def test_scene_ball_and_tactile_contact():
    tactile_spec = importlib.util.spec_from_file_location(
        "shadow_hand_tactile", path.parent / "shadow_hand_tactile.py"
    )
    tactile_module = importlib.util.module_from_spec(tactile_spec)
    tactile_spec.loader.exec_module(tactile_module)
    model = hand.build_model()
    data = mj.MjData(model)
    tactile = tactile_module.FingertipTactile(model, data)
    ball_body = model.body("ball").id
    assert model.body_jntnum[ball_body] == 0
    assert model.body_parentid[ball_body] == 0
    for finger in ("ff", "mf", "rf", "lf", "th"):
        for i in range(17):
            assert model.site(f"rh_{finger}distal_{i}").rgba[3] == 0
    for _ in range(1000):
        mj.mj_step(model, data)
    assert np.all(data.ctrl == 0)
    np.testing.assert_allclose(data.body("ball").xpos, [0.078, 0, 0.337], atol=0.003)
    for step in range(2500):
        for f in hand.FINGERS:
            data.actuator(f"rh_A_{f}J3").ctrl[0] = 1.4 * min(1, step / 1000)
            data.actuator(f"flexion_{f}").ctrl[0] = 0.5 * min(1, step / 1000)
        mj.mj_step(model, data)
    tactile.update()
    ball = model.geom("ball_surface").id
    distal = {model.body(f"rh_{f}distal").id for f in ("ff", "mf", "rf", "lf")}
    assert any(
        ball in (c.geom1, c.geom2)
        and (
            model.geom_bodyid[c.geom1] in distal or model.geom_bodyid[c.geom2] in distal
        )
        for c in data.contact
    )
    assert any(
        np.linalg.norm(tactile.forces[f]) > 0.01 for f in ("ff", "mf", "rf", "lf")
    )
    np.testing.assert_allclose(data.body("ball").xpos, [0.078, 0, 0.337], atol=1e-12)
    image = hand.all_tactile_images(model, data, tactile)
    assert image.shape == (300, 1600, 3) and image.dtype == np.uint8
    for i, finger in enumerate(("ff", "mf", "rf", "lf", "th")):
        np.testing.assert_array_equal(
            image[:, i * 320 : (i + 1) * 320],
            hand.tactile_image(model, data, tactile, finger),
        )
    assert not np.any(data.warning.number)
