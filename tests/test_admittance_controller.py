"""Verify live tuning and response-graph data without opening a browser."""

import importlib.util
from contextlib import nullcontext
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def example(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location(
        "admittance_example", directory / "admittance_controller_gui.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Handle:
    def __init__(self, value=None, data=None):
        self.value = value
        self.data = data
        self.callback = None

    def on_update(self, callback):
        self.callback = callback
        return callback

    on_click = on_update

    def change(self, value):
        self.value = value
        self.callback(None)


class Panel:
    def add_tab(self, _label):
        return nullcontext()

    def float(self, **kwargs):
        self.position = kwargs


class FakeGui:
    def configure_theme(self, **kwargs):
        pass

    def set_panel_label(self, _label):
        pass

    def add_markdown(self, _text):
        pass

    def add_folder(self, *_args, **_kwargs):
        return nullcontext()

    def add_panel(self):
        self.panel = Panel()
        return self.panel

    def add_slider(self, label, **kwargs):
        return Handle(value=kwargs["initial_value"])

    def add_checkbox(self, label, **kwargs):
        return Handle(value=kwargs["initial_value"])

    def add_text(self, *_args, **_kwargs):
        return Handle()

    def add_button(self, *_args, **_kwargs):
        self.reset = Handle()
        return self.reset

    def add_uplot(self, *, data, **_kwargs):
        return Handle(data=data)


def test_gui_controls_update_controller_and_reset_charts(example, monkeypatch):
    sim = SimpleNamespace(
        admittance_mass=8.0,
        admittance_damping=180.0,
        admittance_stiffness=2500.0,
        force_enabled=False,
        update_pusher_control=lambda: None,
    )
    history = example.ResponseHistory()
    gui = FakeGui()
    _, force, displacement, controls = example.add_gui(
        SimpleNamespace(gui=gui), sim, RLock(), history
    )
    controls[0].change(12.0)
    controls[1].change(240.0)
    controls[2].change(4000.0)
    controls[3].change(True)
    assert (sim.admittance_mass, sim.admittance_damping, sim.admittance_stiffness) == (
        12,
        240,
        4000,
    )
    assert sim.force_enabled
    assert gui.panel.position["x"] < 0  # Floating overlay anchored at the right edge.
    history.samples.append((1, 2, 3, 4))
    monkeypatch.setattr(
        example, "reset_sim", lambda target: setattr(target, "force_enabled", False)
    )
    gui.reset.callback(None)
    assert not sim.force_enabled and not controls[3].value
    assert not history.samples
    assert len(force.data) == 2 and len(displacement.data) == 3


def test_mass_damping_and_stiffness_change_admittance_step(example):
    sim = example.Sim.__new__(example.Sim)
    sim._model = SimpleNamespace(opt=SimpleNamespace(timestep=0.01))
    sim.admittance_mass, sim.admittance_damping, sim.admittance_stiffness = (
        2.0,
        4.0,
        20.0,
    )
    sim.admittance_offset = np.array([0.2, 0.0, 0.0])
    sim.admittance_velocity = np.array([1.0, 0.0, 0.0])
    (
        sim.admittance_rot_inertia,
        sim.admittance_rot_damping,
        sim.admittance_rot_stiffness,
    ) = 1.0, 1.0, 1.0
    sim.admittance_rotvec = np.zeros(3)
    sim.admittance_angular_velocity = np.zeros(3)
    sim.max_target_offset, sim.max_target_rotvec = 10.0, 1.0
    sim.admittance_force = lambda: np.array([10.0, 0.0, 0.0])
    sim.admittance_torque = lambda: np.zeros(3)
    sim.update_target_frame = lambda: None
    sim.update_admittance_target()
    np.testing.assert_allclose(sim.admittance_velocity, [1.01, 0, 0])
    np.testing.assert_allclose(sim.admittance_offset, [0.2101, 0, 0])


def test_history_contains_force_and_target_actual_displacements(example):
    history = example.ResponseHistory(max_samples=2)
    sim = SimpleNamespace(
        data=SimpleNamespace(time=1.5, site_xpos=np.array([[0, 0, 0.11]])),
        actual_site_id=0,
        home_target_pos=np.array([0, 0, 0.1]),
        admittance_offset=np.array([0, 0, 0.02]),
        force_world_frame=lambda: np.array([0, 0, -4.0]),
    )
    history.sample(sim)
    sim.data.time = 1.6
    history.sample(sim)
    times, force, target, actual = history.arrays()
    np.testing.assert_allclose(times, [1.5, 1.6])
    np.testing.assert_allclose(force, [-4, -4])
    np.testing.assert_allclose(target, [20, 20])
    np.testing.assert_allclose(actual, [10, 10])


def test_wrist_cylinder_routes_contact_force_and_torque_through_sensor(example):
    import mujoco as mj

    spec = mj.MjSpec()
    spec.option.gravity[:] = 0
    wrist = spec.worldbody.add_body(name="wrist", pos=[0, 0, 0.2])
    wrist.add_joint(name="z", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=[1])
    wrist.add_geom(
        name="source",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, 0.03],
        size=[0.046, 0.02, 0],
        mass=0.2,
        contype=1,
        conaffinity=1,
    )
    wrist.add_site(name="attachment_site")
    spec.worldbody.add_geom(
        name="pusher",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        pos=[0.02, 0, 0.276],
        size=[0.04, 0, 0],
    )
    example.add_wrist_load_cell(spec)
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    flange = model.geom("flange_geom")
    assert flange.type[0] == mj.mjtGeom.mjGEOM_CYLINDER
    np.testing.assert_allclose(flange.size[:2], [0.046, 0.02])
    np.testing.assert_allclose(flange.pos, [0, 0, 0.03])
    assert model.geom("source").contype[0] == 0
    assert model.geom("source").conaffinity[0] == 0
    assert data.ncon == 1
    names = {
        model.geom(data.contact[0].geom1).name,
        model.geom(data.contact[0].geom2).name,
    }
    assert names == {"pusher", "flange_geom"}
    assert data.sensor("force").data[2] > 0
    assert abs(data.sensor("torque").data[1]) > 0.01
