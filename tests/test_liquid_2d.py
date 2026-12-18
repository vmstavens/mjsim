"""Behavior checks for the 2D liquid demo."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import liquid_2d as liquid


def test_internal_forces_conserve_momentum_and_damp_motion():
    # A compressed grid produces pressure; differing velocities also exercise damping.
    x, z = np.meshgrid(np.arange(6), np.arange(6))
    positions = np.column_stack((x.ravel(), z.ravel())) * liquid.SPACING * 0.8
    velocities = np.column_stack((z.ravel(), -x.ravel())) * 0.02
    density, forces = liquid.fluid_forces(positions, velocities, liquid.particle_mass())
    _, pressure_only = liquid.fluid_forces(
        positions, np.zeros_like(velocities), liquid.particle_mass()
    )
    assert density.max() > liquid.REST_DENSITY
    assert np.linalg.norm(pressure_only, axis=1).max() > 0
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-12)
    assert np.sum((forces - pressure_only) * velocities) < 0


def test_dam_break_and_two_way_paddle_contact():
    sim = liquid.Sim()
    initial = sim.positions().copy()
    paddle_geom = sim.m.geom("paddle_geom").id
    touched_paddle = False
    contact_force = np.zeros(6)
    for _ in range(round(4 / liquid.TIMESTEP)):
        sim.step()
        for contact_id in range(sim.d.ncon):
            contact = sim.d.contact[contact_id]
            # Particles interact through SPH rather than MuJoCo contact.
            assert not (
                sim.m.geom_contype[contact.geom1] == 1
                and sim.m.geom_contype[contact.geom2] == 1
            )
            if paddle_geom in (contact.geom1, contact.geom2):
                mj.mj_contactForce(sim.m, sim.d, contact_id, contact_force)
                touched_paddle |= contact_force[0] > 0.01
    positions = sim.positions()
    assert touched_paddle
    assert np.isfinite(positions).all() and np.isfinite(sim.d.qvel).all()
    assert not any(warning.number for warning in sim.d.warning)
    assert sim.d.time > 3.99
    assert positions[:, 0].max() > initial[:, 0].max() + 0.1
    assert np.all(np.abs(positions[:, 0]) < 0.28)
    assert positions[:, 1].min() > -0.01 and positions[:, 1].max() < 0.36
