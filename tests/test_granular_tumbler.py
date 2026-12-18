"""Check the closed containers and the friction comparison."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import granular_tumbler as tumbler


def local_grain_positions(sim, index):
    container = sim.m.body(f"container_{index}").id
    grains = [sim.m.body(f"grain_{index}_{grain}").id for grain in range(72)]
    relative = sim.d.xpos[grains] - sim.d.xpos[container]
    return relative @ sim.d.xmat[container].reshape(3, 3)


def test_rotating_containers_keep_grains_and_show_friction_effect():
    sim = tumbler.Sim(threads=2)
    initial = [local_grain_positions(sim, index) for index in range(4)]
    for positions in initial[1:]:
        np.testing.assert_allclose(positions, initial[0], atol=1e-14)
    for step in range(round(7 / tumbler.TIMESTEP)):
        sim.step()
        if step % 100 == 0:
            # Refresh body positions to inspect them at the current integration state.
            mj.mj_forward(sim.m, sim.d)
            for index in range(4):
                positions = local_grain_positions(sim, index)
                assert np.max(np.abs(positions[:, 0])) < 0.1
                assert np.max(np.abs(positions[:, 2])) < 0.12
            # Contact masks guarantee different containers never share contacts.
            for contact in sim.d.contact:
                assert (
                    sim.m.geom_contype[contact.geom1]
                    == sim.m.geom_contype[contact.geom2]
                )
    assert np.isfinite(sim.d.qpos).all()
    assert not any(warning.number for warning in sim.d.warning)
    # The different coefficients cause different motion from identical initial states.
    low = local_grain_positions(sim, 0)
    high = local_grain_positions(sim, 3)
    assert np.linalg.norm(low - high) > 0.05
    assert sim.d.nisland >= 4


def test_manual_mode_respects_actuator_controls():
    sim = tumbler.Sim(manual=True)
    sim.d.ctrl[:] = [0.1, 0.3, 0.5, 0.7]
    sim.step()
    np.testing.assert_allclose(sim.d.ctrl, [0.1, 0.3, 0.5, 0.7])
    assert tumbler.target_angle(1.0) == 0
    assert np.isclose(tumbler.target_angle(4.0), np.pi)
    assert np.isclose(tumbler.target_angle(7.0), 0)
