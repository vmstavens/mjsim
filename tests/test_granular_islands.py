"""Check that native grain contacts produce the intended island topology."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import granular_islands as granular


def test_dividers_split_the_particle_contact_network():
    separated = granular.Sim(threads=0)
    shared = granular.Sim(threads=0, shared=True)
    for _ in range(round(3 / granular.TIMESTEP)):
        separated.step()
        shared.step()
    split_sizes = sorted(separated.d.island_nv[: separated.d.nisland], reverse=True)
    shared_sizes = sorted(shared.d.island_nv[: shared.d.nisland], reverse=True)
    assert len(split_sizes) >= 4
    assert all(size >= 180 for size in split_sizes[:4])
    assert shared_sizes[0] > max(split_sizes) * 2
    for sim in (separated, shared):
        assert sim.d.ncon > 0
        assert np.isfinite(sim.d.qpos).all()
        assert not any(warning.number for warning in sim.d.warning)


def test_thread_pool_and_island_switch_preserve_a_valid_simulation():
    serial = granular.Sim(threads=0)
    threaded = granular.Sim(threads=2)
    without_islands = granular.Sim(islands=False, threads=0)
    for _ in range(100):
        for sim in (serial, threaded, without_islands):
            sim.step()
    assert not (serial.m.opt.disableflags & mj.mjtDisableBit.mjDSBL_ISLAND)
    assert without_islands.m.opt.disableflags & mj.mjtDisableBit.mjDSBL_ISLAND
    assert serial.d.nisland > 0 and without_islands.d.nisland == 0
    np.testing.assert_allclose(threaded.d.qpos, serial.d.qpos, atol=1e-8, rtol=1e-7)
    for sim in (serial, threaded, without_islands):
        assert np.isfinite(sim.d.qpos).all()
        assert not any(warning.number for warning in sim.d.warning)
