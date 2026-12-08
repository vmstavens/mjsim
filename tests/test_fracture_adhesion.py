"""Check that passive contact adhesion holds pre-cut pieces until impact."""

import importlib.util
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
spec = importlib.util.spec_from_file_location(
    "fracture_adhesion", EXAMPLES / "fracture_adhesion.py"
)
fracture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fracture)


def rollout(adhesion):
    model = fracture.build_model(adhesion)
    data = fracture.reset(model)
    assert model.nu == 0 and model.neq == 0
    ids = np.array(
        [
            model.body(f"block_{row}_{col}").id
            for row in range(fracture.ROWS)
            for col in range(fracture.COLS)
        ]
    ).reshape(fracture.ROWS, fracture.COLS)
    initial = data.xpos[ids].copy()
    tensile_force = 0.0
    peak_adhesion = 0.0
    force = np.zeros(6)
    for i in range(round(1.0 / model.opt.timestep)):
        fracture.step(model, data)
        if i % 20 == 0:
            peak_adhesion = max(peak_adhesion, np.linalg.norm(data.qfrc_adhesion))
            for j in range(data.ncon):
                if data.contact[j].adhesion > 0:
                    mj.mj_contactForce(model, data, j, force)
                    tensile_force = min(tensile_force, force[0])
        if i == round(0.4 / model.opt.timestep) - 1:
            # The ball has not yet reached the wall.
            assert np.max(np.linalg.norm(data.xpos[ids] - initial, axis=2)) < 0.04
    pos = data.xpos[ids]
    distances = np.concatenate(
        (
            np.linalg.norm(pos[1:] - pos[:-1], axis=2).ravel(),
            np.linalg.norm(pos[:, 1:] - pos[:, :-1], axis=2).ravel(),
        )
    )
    separated = np.count_nonzero(distances > fracture.BLOCK + 0.03)
    assert not np.any(data.warning.number)
    assert np.isfinite(data.qpos).all()
    return separated, tensile_force, peak_adhesion


def test_adhesive_wall_breaks_on_impact():
    separated, tensile, peak = rollout(0.2)
    unbonded, unbonded_tensile, unbonded_peak = rollout(0)
    assert 5 < separated < unbonded
    assert tensile < -0.01 and peak > 1
    assert unbonded_tensile == 0 and unbonded_peak == 0


def test_reset_releases_pendulum_from_same_initial_pose():
    model = fracture.build_model()
    data = fracture.reset(model)
    initial = data.qpos.copy()
    for _ in range(50):
        fracture.step(model, data)
    assert data.time > 0
    assert fracture.reset(model, data) is data
    np.testing.assert_array_equal(data.qpos, initial)
    assert data.time == 0
