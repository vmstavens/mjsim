"""The offline gallery must load, evolve, and keep styling out of dynamics."""

import importlib.util
import math
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
# Load the examples package without importing unrelated robotics dependencies.
spec = importlib.util.spec_from_file_location(
    "physics", EXAMPLES_DIR / "physics" / "__init__.py"
)
package = importlib.util.module_from_spec(spec)
sys.modules["physics"] = package
spec.loader.exec_module(package)

from physics.catalog import CONNECTOR_FLEX_COLORS, EXAMPLES, drive, load_example
from physics.palette import FLAME, OFF_WHITE, apply_palette


@pytest.mark.parametrize("name", EXAMPLES)
def test_gallery_dynamics_and_palette(name, tmp_path, monkeypatch):
    if tuple(map(int, mj.__version__.split(".")[:3])) < EXAMPLES[name].min_version:
        pytest.skip("model requires a newer MuJoCo version")
    monkeypatch.chdir(tmp_path)
    model, data = load_example(name)
    original, original_data = load_example(name, original_colors=True)
    assert np.all(model.geom_matid == -1)
    if model.nflex:
        for i in range(model.nflex):
            flex_name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_FLEX, i) or ""
            reference = any(
                part in flex_name for part in EXAMPLES[name].reference_flexes
            )
            expected = OFF_WHITE if reference else FLAME
            for fragment, color in CONNECTOR_FLEX_COLORS.get(name, {}).items():
                if fragment in flex_name:
                    expected = color
            np.testing.assert_allclose(model.flex_rgba[i, :3], expected[:3])
    np.testing.assert_array_equal(model.geom_size, original.geom_size)
    np.testing.assert_array_equal(model.body_mass, original.body_mass)
    np.testing.assert_array_equal(model.geom_friction, original.geom_friction)
    assert not np.array_equal(model.geom_rgba, original.geom_rgba)

    # Follow both models through impacts, flex deformation, and driven inputs.
    for _ in range(math.ceil(2 / model.opt.timestep)):
        drive(name, model, data)
        drive(name, original, original_data)
        mj.mj_step(model, data)
        mj.mj_step(original, original_data)
    assert data.time >= 2 - 1e-9
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    assert not any(warning.number for warning in data.warning)
    np.testing.assert_array_equal(data.qpos, original_data.qpos)
    np.testing.assert_array_equal(data.qvel, original_data.qvel)


def test_marker_roles_and_material_transparency():
    spec = mj.MjSpec()
    spec.add_material(name="glass", rgba=[0, 0, 1, 0.35])
    spec.worldbody.add_geom(name="payload", size=[0.1], material="glass")
    spec.worldbody.add_site(name="actual_frame", size=[0.01])
    spec.worldbody.add_site(
        name="target_frame", type=mj.mjtGeom.mjGEOM_BOX, size=[0.02] * 3
    )
    spec.worldbody.add_site(name="hidden_sensor", size=[0.01], rgba=[1, 0, 0, 0])
    model = spec.compile()
    apply_palette(model, ("payload",))
    np.testing.assert_allclose(model.geom("payload").rgba, [*FLAME[:3], 0.35])
    np.testing.assert_allclose(model.site("actual_frame").rgba[:3], OFF_WHITE[:3])
    np.testing.assert_allclose(model.site("target_frame").rgba[:3], FLAME[:3])
    assert model.site("hidden_sensor").rgba[3] == 0


@pytest.mark.parametrize("name,stroke", [("rj45", 0.0162), ("osfp", 0.066)])
def test_connector_insertion_and_release_cycle(name, stroke):
    model, data = load_example(name)
    peak_ipc_force = 0.0
    positions = {}
    for step in range(round(6 / model.opt.timestep)):
        drive(name, model, data)
        mj.mj_step(model, data)
        peak_ipc_force = max(peak_ipc_force, np.max(data.flexvert_lambda, initial=0))
        if step + 1 in (round(2.5 / model.opt.timestep), round(6 / model.opt.timestep)):
            positions[step + 1] = data.joint("insert").qpos[0].copy()
    assert positions[round(2.5 / model.opt.timestep)] > stroke * 0.9
    assert abs(positions[round(6 / model.opt.timestep)]) < stroke * 0.1
    assert peak_ipc_force > 0  # IPC reactions are not counted by data.ncon.
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    assert not any(warning.number for warning in data.warning)


@pytest.mark.parametrize("name", ["rj45", "osfp"])
def test_connector_cable_attaches_bends_and_contacts_floor(name):
    from physics.connector_cables import CABLES

    model, data = load_example(name)
    cable = CABLES[name]
    flex = mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, "cable")
    first = model.flex_vertadr[flex]
    count = model.flex_vertnum[flex]
    initial = data.flexvert_xpos[first : first + count].copy()
    for _ in range(round(2.5 / model.opt.timestep)):
        drive(name, model, data)
        mj.mj_step(model, data)
    mj.mj_forward(model, data)
    positions = data.flexvert_xpos[first : first + count]
    body = data.body(cable.body)
    local_anchor = body.xmat.reshape(3, 3).T @ (positions[-1] - body.xpos)
    np.testing.assert_allclose(local_anchor, cable.anchor, atol=1e-8)
    length = np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()
    assert abs(length / cable.length - 1) < 0.01
    assert positions[0, 2] < initial[0, 2] - 0.003
    assert positions[:, 2].min() > cable.radius - 0.001
    assert any(flex in contact.flex for contact in data.contact)
    assert not any(warning.number for warning in data.warning)


@pytest.mark.parametrize("name", ["rj45", "osfp"])
def test_connector_cable_small_load_matches_bending_rigidity(name):
    from physics.connector_cables import CABLES

    model, data = load_example(name)
    cable = CABLES[name]
    model.opt.gravity[:] = 0
    flex = mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, "cable")
    first = model.flex_vertadr[flex]
    count = model.flex_vertnum[flex]
    data.xfrc_applied[model.body("cable_0").id, 2] = -0.001
    mj.mj_step(model, data, nstep=2500)
    mj.mj_forward(model, data)
    vertices = data.flexvert_xpos[first : first + count]
    # One edge is clamped, so use the remaining length in the cantilever law.
    free_length = cable.length * (count - 2) / (count - 1)
    rigidity = cable.young * np.pi * cable.radius**4 / 4
    expected_deflection = 0.001 * free_length**3 / (3 * rigidity)
    deflection = vertices[-2, 2] - vertices[0, 2]
    assert deflection == pytest.approx(expected_deflection, rel=0.25)
    assert not any(warning.number for warning in data.warning)


@pytest.mark.skipif(
    tuple(map(int, mj.__version__.split(".")[:3])) < (3, 11, 0),
    reason="expanded gallery requires 3.11+",
)
def test_native_rod_rendering_keeps_palette():
    model, data = load_example("coil")
    expected_colors = model.geom_rgba.copy()
    scene = mj.MjvScene(model, maxgeom=1000)
    mj.mjv_updateScene(
        model, data, mj.MjvOption(), None, mj.MjvCamera(), mj.mjtCatBit.mjCAT_ALL, scene
    )
    np.testing.assert_array_equal(model.geom_rgba, expected_colors)


@pytest.mark.skipif(
    not hasattr(mj.MjModel, "geom_surfacevel"), reason="carousel requires MuJoCo 3.11+"
)
def test_carousel_contact_transport_and_controls():
    spec = importlib.util.spec_from_file_location(
        "example_conveyor", EXAMPLES_DIR / "conveyor_belt.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sim = module.Sim()
    assert sim.m.nu == 0  # The luggage must be moved by friction, not body actuators.
    initial_positions = sim.d.xpos[sim.bag_ids].copy()
    original_surfaces = sim.m.geom_surfacevel.copy()
    sim.reverse()
    np.testing.assert_array_equal(sim.m.geom_surfacevel, -original_surfaces)
    sim.reset()
    np.testing.assert_array_equal(sim.m.geom_surfacevel, original_surfaces)
    sim.run_headless(10000)
    positions = sim.d.xpos[sim.bag_ids]
    assert np.all(np.linalg.norm(positions[:, :2], axis=1) < 2.2)
    assert np.all(positions[2:, 1] - initial_positions[2:, 1] > 2)
    assert not any(warning.number for warning in sim.d.warning)
