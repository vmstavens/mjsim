"""Check the GelSight model's separate contacts and rendered response."""

import importlib.util
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest


@pytest.fixture
def example(monkeypatch, tmp_path):
    directory = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(directory))
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location(
        "gelsight_example", directory / "gelsight_demo.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gel_contact_has_its_own_solver_parameters(example):
    model = example.build_model()
    actuator = model.actuator("indent")
    assert actuator.trntype[0] == mj.mjtTrn.mjTRN_JOINT
    np.testing.assert_allclose(actuator.ctrlrange, [-0.071, 0.02])
    gel = model.geom("gel")
    case = model.geom("case")
    assert gel.type[0] == case.type[0] == mj.mjtGeom.mjGEOM_MESH
    assert gel.contype[0] and case.contype[0]
    assert gel.priority[0] > model.geom("indenter").priority[0]
    np.testing.assert_allclose(gel.solref, example.GEL_SOLREF)
    np.testing.assert_allclose(gel.solimp, example.GEL_SOLIMP)
    data = mj.MjData(model)
    data.ctrl[actuator.id] = -0.07
    mj.mj_step(model, data, nstep=1500)
    mj.mj_forward(model, data)
    assert len(data.contact) == 1
    contact = data.contact[0]
    assert set(contact.geom) == {gel.id, model.geom("indenter").id}
    np.testing.assert_allclose(contact.solref, example.GEL_SOLREF)
    np.testing.assert_allclose(contact.solimp, example.GEL_SOLIMP)
    force = np.zeros(6)
    mj.mj_contactForce(model, data, 0, force)
    assert force[0] > 0
    assert not np.any(data.warning.number)
    assert np.isfinite(data.qpos).all()

    # A shorter time constant makes this otherwise identical contact stiffer.
    soft_penetration = -contact.dist
    gel.solref[:] = [0.01, 1]
    mj.mj_resetData(model, data)
    data.ctrl[actuator.id] = -0.07
    mj.mj_step(model, data, nstep=1500)
    mj.mj_forward(model, data)
    assert len(data.contact) == 1
    assert -data.contact[0].dist < soft_penetration - 0.0003


def test_case_contact_uses_case_parameters(example):
    model = example.build_model()
    data = mj.MjData(model)
    # Put the sphere beside the gel to touch only the case.
    model.body("indenter").pos[0] = 0.021
    mj.mj_setConst(model, data)
    data.joint("indenter").qpos[0] = -0.082
    mj.mj_forward(model, data)
    assert len(data.contact) == 1
    contact = data.contact[0]
    assert set(contact.geom) == {model.geom("case").id, model.geom("indenter").id}
    np.testing.assert_allclose(contact.solref, example.CASE_SOLREF)
    np.testing.assert_allclose(contact.solimp, example.CASE_SOLIMP)


@pytest.mark.skipif(
    os.environ.get("MUJOCO_GL") != "egl", reason="requires an EGL renderer"
)
def test_optical_surface_matches_gel_contact_and_shell_is_restored(example):
    model = example.build_model()
    alpha = model.geom_rgba[:, 3].copy()
    data = mj.MjData(model)
    sensor = example.make_sensor(model, data)
    try:
        surface = sensor._max_depth
        assert surface == pytest.approx(0.02324, abs=0.00005)
        depths = []
        contacts = []
        for target in (-0.068, -0.069, -0.071):
            mj.mj_resetData(model, data)
            data.actuator("indent").ctrl[0] = target
            mj.mj_step(model, data, nstep=1500)
            mj.mj_forward(model, data)
            depth = example._without_visible_shell(model, lambda: sensor.tactile_depth_image)
            assert depth.shape == (240, 320) and np.isfinite(depth).all()
            np.testing.assert_array_equal(model.geom_rgba[:, 3], alpha)
            depths.append(depth)
            contacts.append(data.ncon)
        np.testing.assert_allclose(depths[0], surface, atol=1e-6)
        assert contacts[0] == 0
        assert contacts[1] > 0 and depths[1][120, 160] < surface - 0.0001
        # Deeper contact stays curved instead of clipping to the backing.
        assert depths[2][120, 160] < surface - 0.001
        assert depths[2][120, 185] > depths[2][120, 160] + 0.0003
    finally:
        sensor.close()
