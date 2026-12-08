"""Break bonds from MuJoCo weld loads and keep failure in the simulation state."""

import importlib.util
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
spec = importlib.util.spec_from_file_location(
    "breakable_bonds", EXAMPLES / "breakable_bonds.py"
)
breakable = importlib.util.module_from_spec(spec)
spec.loader.exec_module(breakable)


def run(model, data, duration, strength):
    while data.time < duration:
        breakable.step(model, data, strength)


def test_impact_breaks_welds_but_held_or_strong_beam_does_not():
    model = breakable.build_model()
    data = breakable.reset(model)
    assert model.nu == 0
    assert model.neq > 0 and np.all(model.eq_type == mj.mjtEq.mjEQ_WELD)
    assert not np.any(model.geom_adhesion)
    run(model, data, 0.25, 20)
    assert np.all(data.eq_active)  # The falling ball has not hit yet.
    run(model, data, 1.0, 20)
    assert 5 < np.count_nonzero(data.eq_active == 0) <= model.neq
    fractured = data.eq_active.copy()
    run(model, data, 1.5, 20)
    assert not np.any(data.eq_active[fractured == 0])  # Broken welds do not heal.
    assert not np.any(data.warning.number)
    assert breakable.reset(model, data) is data
    assert np.all(data.eq_active) and data.time == 0

    strong = breakable.reset(model)
    run(model, strong, 1.0, 100)
    assert np.all(strong.eq_active)
    held_model = breakable.build_model(impact=False)
    held = breakable.reset(held_model)
    run(held_model, held, 1.0, 20)
    assert np.all(held.eq_active)


def test_state_snapshot_preserves_broken_bonds():
    model = breakable.build_model()
    data = breakable.reset(model)
    run(model, data, 0.6, 20)
    assert np.any(data.eq_active == 0)
    state_type = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(model, state_type))
    mj.mj_getState(model, data, state, state_type)
    restored = mj.MjData(model)
    mj.mj_setState(model, restored, state, state_type)
    np.testing.assert_array_equal(restored.eq_active, data.eq_active)
