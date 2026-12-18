"""Check the experimental shaft routing and bend-dependent steering loss."""

import importlib
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module("bronchoscope_friction")


def run_pull(example, bend, friction):
    sim = example.BronchoscopeSim(
        None, shaft_friction=friction, shaft_bend=np.radians(bend)
    )
    for sample in range(300):
        sim.command(tensions=(0.5 * min(sample / 100, 1), 0, 0, 0))
        sim.step(10)
    return sim


def test_frictional_guides_and_handle_reference(example):
    sim = example.BronchoscopeSim(None)
    model = sim.model
    assert model.ntendon == 4
    np.testing.assert_array_equal(model.tendon_capnum, 8)
    np.testing.assert_array_equal(
        model.tendon_tensionref, mj.mjtTendonRef.mjTENREF_FIRST
    )
    assert model.opt.enableflags & mj.mjtEnableBit.mjENBL_PRIMALNOSLIP
    assert model.opt.noslip_iterations > 0
    no_friction = example.BronchoscopeSim(None, shaft_friction=0.0).model
    np.testing.assert_array_equal(no_friction.tendon_capnum, 0)
    # All four tendons start on the handle and continue to the distal tip.
    for name in ("xp", "xm", "yp", "ym"):
        tendon = model.tendon(f"tendon_{name}").id
        start = model.tendon_adr[tendon]
        end = start + model.tendon_num[tendon] - 1
        assert model.wrap_objid[start] == model.site(f"shaft_guide_{name}_base").id
        assert model.wrap_objid[end] == model.site(f"guide_{name}_8").id


def test_curved_shaft_reduces_tip_steering_and_releases(example):
    straight = run_pull(example, 0, 1.0)
    curved_free = run_pull(example, 90, 0.0)
    curved_friction = run_pull(example, 90, 1.0)
    assert example.tip_angle(straight) > 25
    assert example.tip_angle(curved_free) > 30
    assert 0 < example.tip_angle(curved_friction) < 0.5 * example.tip_angle(curved_free)
    # cap_beta contains mu * turn angle at each frictional guide.
    assert (
        curved_friction.data.cap_beta[:8].sum() > 5 * straight.data.cap_beta[:8].sum()
    )
    curved_friction.command()
    curved_friction.step(3000)
    assert abs(example.tip_angle(curved_friction)) < 2
    assert not np.any(curved_friction.data.warning.number)


@pytest.mark.parametrize(
    "tendon,axis,sign", [(0, 0, 1), (1, 0, -1), (2, 1, 1), (3, 1, -1)]
)
def test_all_tendons_steer_curved_shaft(example, tendon, axis, sign):
    sim = example.BronchoscopeSim(None, shaft_friction=1.0, shaft_bend=np.pi / 2)
    tensions = np.zeros(4)
    tensions[tendon] = 0.5
    sim.command(tensions=tensions)
    sim.step(3000)
    root = sim.model.site("tip_root").id
    tip = sim.model.site("scope_tip").id
    local_tip = sim.data.site_xmat[root].reshape(3, 3).T @ (
        sim.data.site_xpos[tip] - sim.data.site_xpos[root]
    )
    assert sign * local_tip[axis] > 0.002
    assert not np.any(sim.data.warning.number)


@pytest.mark.parametrize("friction", [-0.1, np.nan, np.inf])
def test_invalid_friction_is_rejected(example, friction):
    with pytest.raises(ValueError, match="Shaft friction"):
        example.BronchoscopeSim(None, shaft_friction=friction)
