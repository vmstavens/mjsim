"""Check the GelSight model and its rendered contact response."""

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


def test_indenter_uses_a_bounded_position_actuator(example):
    model = example.build_model()
    actuator = model.actuator("indent")
    assert actuator.trntype[0] == mj.mjtTrn.mjTRN_JOINT
    np.testing.assert_allclose(actuator.ctrlrange, [-0.071, 0.02])
    pad = model.geom("virtual_gel")
    assert pad.contype[0] == 0 and pad.conaffinity[0] == 0
    assert pad.pos[2] + pad.size[2] == pytest.approx(example.GEL_SURFACE_HEIGHT)
    data = mj.MjData(model)
    data.ctrl[actuator.id] = -0.07
    mj.mj_step(model, data, nstep=1500)
    mj.mj_forward(model, data)
    assert data.ncon > 0
    assert not np.any(data.warning.number)
    assert np.isfinite(data.qpos).all()


@pytest.mark.skipif(
    os.environ.get("MUJOCO_GL") != "egl", reason="requires an EGL renderer"
)
def test_contact_changes_tactile_depth_and_shell_is_restored(example):
    model = example.build_model()
    alpha = model.geom_rgba[:, 3].copy()
    depths = []
    contacts = []
    for target in (-0.055, -0.064, -0.07):
        data = mj.MjData(model)
        data.actuator("indent").ctrl[0] = target
        mj.mj_step(model, data, nstep=1500)
        mj.mj_forward(model, data)
        rgb, tactile, depth = example.capture_images(model, data)
        assert rgb.shape == tactile.shape == (240, 320, 3)
        assert depth.shape == (240, 320)
        assert np.isfinite(depth).all()
        np.testing.assert_array_equal(model.geom_rgba[:, 3], alpha)
        depths.append(depth)
        contacts.append(data.ncon)
    np.testing.assert_allclose(depths[0], 0.03, atol=1e-6)
    # The visible pad marks the optical threshold; it is not a collider.
    assert contacts[1] == 0 and depths[1][120, 160] < 0.029
    assert contacts[2] > 0
    # The camera sees beyond the old 26 mm cutoff. The center must stay
    # deeper than its surrounding pixels instead of becoming a flat patch.
    assert depths[2][120, 160] < 0.025
    assert depths[2][120, 185] > depths[2][120, 160] + 0.0003
    assert depths[2].max() <= 0.03 + 1e-6
