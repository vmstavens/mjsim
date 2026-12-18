"""The experimental grasp must push through the cable, not a plug actuator."""

import importlib
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module("ethernet_mocap_grasp")


def test_welded_cable_grasp_inserts_and_releases(example):
    sim = example.Sim()
    model, data = sim.m, sim.d
    assert model.nu == 0
    assert mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "thumb") == -1
    assert model.eq_type[sim.weld_id] == mj.mjtEq.mjEQ_WELD
    assert model.eq_objtype[sim.weld_id] == mj.mjtObj.mjOBJ_BODY
    assert model.eq_obj1id[sim.weld_id] == model.body("cable_grasp").id
    assert model.eq_obj2id[sim.weld_id] == model.body(example.GRASP_BODY).id
    cable = mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, "cable")
    assert model.flex_dim[cable] == 1

    for _ in range(round(4 / model.opt.timestep)):
        sim.step()
    assert data.eq_active[sim.weld_id]
    assert data.joint("insert").qpos[0] > 0.015
    assert sim.peak_clip_multiplier > 0  # IPC latch contact occurred.
    assert sim.peak_grasp_error < 0.0015
    for _ in range(round(2 / model.opt.timestep)):
        sim.step()
    assert not data.eq_active[sim.weld_id]
    assert data.joint("insert").qpos[0] > 0.015
    assert not np.any(data.warning.number)


def test_mocap_motion_without_weld_does_not_insert(example):
    sim = example.Sim()
    sim.release()
    for _ in range(round(4 / sim.m.opt.timestep)):
        sim.step()
    assert sim.d.mocap_pos[sim.mocap_id, 0] > sim.start[0] + 0.02
    assert abs(sim.d.joint("insert").qpos[0]) < 0.001
    assert sim.peak_clip_multiplier == 0


def test_manual_grasp_moves_releases_and_resets(example):
    sim = example.Sim(manual=True)
    for _ in range(5):
        sim.key(ord("D"))
    for _ in range(round(2 / sim.m.opt.timestep)):
        sim.step()
    assert sim.d.joint("insert").qpos[0] > 0.003
    sim.key(ord("G"))
    assert not sim.d.eq_active[sim.weld_id]
    sim.key(ord("R"))
    assert sim.d.time == 0
    assert sim.d.eq_active[sim.weld_id]
    np.testing.assert_allclose(sim.d.mocap_pos[sim.mocap_id], sim.start)
