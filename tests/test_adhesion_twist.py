"""Passive adhesion supports a pre-cut specimen until torsion breaks it."""

import importlib.util
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
spec = importlib.util.spec_from_file_location(
    "adhesion_twist", EXAMPLES / "adhesion_twist.py"
)
twist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(twist)


def test_adhesive_specimen_holds_weight_then_breaks_under_twist():
    model = twist.build_model()
    driven = twist.reset(model)
    held = twist.reset(model)
    assert (
        model.nu == 2 and model.neq == 0
    )  # Rotating clamps; no welds or break callbacks.
    bonded = model.geom("bonded_cube_3_1_1").id
    unbonded = model.geom("unbonded_cube_3_1_1").id
    assert model.geom_adhesion[bonded] == 0.6
    assert model.geom_adhesion[unbonded] == 0
    np.testing.assert_array_equal(
        model.geom_friction[bonded], model.geom_friction[unbonded]
    )
    assert (
        model.body_mass[model.geom_bodyid[bonded]]
        == model.body_mass[model.geom_bodyid[unbonded]]
    )

    force = np.zeros(6)
    minimum_normal_force = 0.0
    for i in range(round(1.5 / model.opt.timestep)):
        twist.step(model, driven)
        mj.mj_step(model, held)  # Identical model, but the clamps remain still.
        if i % 20 == 0:
            for contact in range(driven.ncon):
                if driven.contact[contact].adhesion > 0:
                    mj.mj_contactForce(model, driven, contact, force)
                    minimum_normal_force = min(minimum_normal_force, force[0])
        if i == round(twist.SETTLE_TIME / model.opt.timestep) - 1:
            assert twist.free_piece_height(model, driven, "bonded") > 0.55
            assert twist.free_piece_height(model, driven, "unbonded") < 0.3

    assert minimum_normal_force < -0.01  # The passive contacts actually pull.
    assert twist.free_piece_height(model, held, "bonded") > 0.55
    assert twist.free_piece_height(model, driven, "bonded") < 0.3
    assert abs(driven.joint("bonded_twist").qpos[0]) > 0.5
    assert not np.any(driven.warning.number) and not np.any(held.warning.number)
    assert np.isfinite(driven.qpos).all()


def test_reset_restores_both_specimens():
    model = twist.build_model()
    data = twist.reset(model)
    initial = data.qpos.copy()
    for _ in range(50):
        twist.step(model, data)
    assert twist.reset(model, data) is data
    np.testing.assert_array_equal(data.qpos, initial)
    assert data.time == 0
