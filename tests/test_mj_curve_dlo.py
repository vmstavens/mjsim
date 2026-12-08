import os

import numpy as np
import pytest

if os.environ.get("MJSIM_LIGHT_IMPORT") == "1":
    pytest.skip(
        "Skipping MuJoCo-dependent tests in light mode", allow_module_level=True
    )


def _ball_joint_model(mj, child_order):
    spec = mj.MjSpec()
    root = spec.worldbody.add_body(name="root")
    root.add_joint(name="cable/j0", type=mj.mjtJoint.mjJNT_BALL)
    root.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.01], mass=0.01)
    for name in child_order:
        body = root.add_body(name=name)
        body.add_joint(
            name="cable/j1" if name == "link" else "other/j0",
            type=mj.mjtJoint.mjJNT_BALL,
        )
        body.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.01], mass=0.01)
    return spec.compile()


def test_curve_dlo_updates_only_prefixed_ball_joints():
    mj = pytest.importorskip("mujoco")

    from mjsim.utils.math import rotvec_to_quat
    from mjsim.utils.mj import curve_dlo

    model = _ball_joint_model(mj, ("link", "unrelated"))
    data = mj.MjData(model)

    curve_dlo(data, model, theta=0.6, phi=np.pi / 2, forward=False)

    expected = rotvec_to_quat(np.array([0.0, 0.0, 0.3]))
    np.testing.assert_allclose(data.qpos[0:4], expected, atol=1e-15)
    np.testing.assert_allclose(data.qpos[4:8], expected, atol=1e-15)
    np.testing.assert_allclose(data.qpos[8:12], np.array([1.0, 0.0, 0.0, 0.0]))


def test_curve_dlo_rejects_invalid_cable_count_even_without_matches():
    mj = pytest.importorskip("mujoco")

    from mjsim.utils.mj import curve_dlo

    model = mj.MjSpec().compile()
    data = mj.MjData(model)

    with pytest.raises(ValueError, match="num_cables must be > 0"):
        curve_dlo(data, model, theta=0.0, phi=0.0, num_cables=0)


def test_update_dlo_ref_updates_mj_model_ball_joints():
    mj = pytest.importorskip("mujoco")

    from mjsim.utils.mj import update_dlo_ref

    model = _ball_joint_model(mj, ("other", "link"))
    qpos = np.array(
        [
            0.0,
            2.0,
            0.0,
            0.0,
            0.0,
            0.0,
            3.0,
            0.0,
            0.0,
            0.0,
            0.0,
            4.0,
        ]
    )

    updated_model, updated = update_dlo_ref(model, qpos, "cable/")

    assert updated_model is model
    assert updated == ["cable/j0", "cable/j1"]
    np.testing.assert_allclose(model.qpos_spring[0:4], [0.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(model.qpos_spring[4:8], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(model.qpos_spring[8:12], [0.0, 0.0, 0.0, 1.0])


def test_update_dlo_ref_rejects_non_mj_model():
    pytest.importorskip("mujoco")
    pytest.importorskip("spatialmath")

    from mjsim.utils.mj import update_dlo_ref

    with pytest.raises(TypeError, match="model must be an mj.MjModel"):
        update_dlo_ref(object(), np.array([1.0, 0.0, 0.0, 0.0]), "cable/")  # type: ignore[arg-type]
