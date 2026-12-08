"""A pre-fractured beam breaks when the loads on its welds exceed a limit.

Each cube is a rigid body, connected to face neighbours by MuJoCo equality
welds. A ball falls onto the beam. After each step, Python checks the first
three constraint-force rows for each weld and permanently disables overloaded
bonds. No adhesion actuator or geometry adhesion is used.

This is a simple, tunable approximation: cracks can only follow pre-cut cube
boundaries. It is not a continuous fracture solver or a calibrated material.
"""

import argparse
import time
from queue import SimpleQueue

import mujoco as mj
import numpy as np
from physics.palette import GRAPHITE, OFF_WHITE, apply_palette

LENGTH, SIDE = 6, 2
CUBE = 0.105
HEIGHT = 0.65
STRENGTH = 20.0


def build_model(*, impact=True):
    """Build the pre-cut beam and face-neighbour welds using MjSpec."""
    spec = mj.MjSpec()
    spec.modelname = "breakable_bonds"
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_DISCRETE
    spec.option.solver = mj.mjtSolver.mjSOL_NEWTON
    spec.option.iterations = 60
    spec.stat.center = [0, 0, 0.65]
    spec.stat.extent = 1.2
    spec.visual.headlight.ambient = [0.5, 0.5, 0.5]
    world = spec.worldbody
    world.add_light(pos=[-1, -1, 2], dir=[0.3, 0.5, -1])
    world.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1])
    left_x = -(LENGTH - 1) * CUBE / 2
    right_x = -left_x
    for end, x in (("left", left_x - 0.06), ("right", right_x + 0.06)):
        world.add_geom(
            name=f"{end}_support",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[x, 0, HEIGHT / 2],
            size=[0.02, 0.04, HEIGHT / 2],
            contype=0,
            conaffinity=0,
        )
        world.add_geom(
            name=f"{end}_plate",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[x, 0, HEIGHT],
            size=[0.012, 0.13, 0.13],
            contype=0,
            conaffinity=0,
        )
    nodes = {}
    for i in range(LENGTH):
        for j in range(SIDE):
            for k in range(SIDE):
                x = left_x + i * CUBE
                y = (j - 0.5) * CUBE
                z = HEIGHT + (k - 0.5) * CUBE
                if i in (0, LENGTH - 1):
                    # Rigidly mount both end layers to the fixed supports.
                    body = world
                    body_name = "world"
                    local_pos = [x, y, z]
                else:
                    body_name = f"piece_{i}_{j}_{k}"
                    body = world.add_body(name=body_name, pos=[x, y, z])
                    body.add_freejoint()
                    local_pos = [0, 0, 0]
                nodes[(i, j, k)] = body_name
                body.add_geom(
                    name=f"cube_{i}_{j}_{k}",
                    type=mj.mjtGeom.mjGEOM_BOX,
                    pos=local_pos,
                    size=[CUBE / 2 - 0.0005] * 3,
                    mass=0.09,
                    friction=[0.5, 0.01, 0.001],
                )
    bond_count = 0
    for index, body_name in nodes.items():
        for offset in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            neighbour_index = tuple(a + b for a, b in zip(index, offset, strict=True))
            neighbour = nodes.get(neighbour_index)
            if neighbour is None or neighbour == body_name:
                continue
            # Explicitly zero the anchor and leave relpose unspecified, so the
            # compiler derives the reference pose from the initial positions.
            # The torque scale is 0.1 m; only linear rows are used for failure.
            weld_data = [0.0] * mj.mjNEQDATA
            weld_data[10] = 0.1
            spec.add_equality(
                name=f"bond_{bond_count}",
                type=mj.mjtEq.mjEQ_WELD,
                objtype=mj.mjtObj.mjOBJ_BODY,
                name1=body_name,
                name2=neighbour,
                data=weld_data,
                solref=[0.05, 1],
            )
            bond_count += 1
    ball = world.add_body(name="ball", pos=[0, 0, 1.35], gravcomp=0 if impact else 1)
    ball.add_freejoint()
    ball.add_geom(
        name="ball_geom",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        size=[0.11, 0, 0],
        mass=2,
        priority=1,
    )
    model = spec.compile()
    apply_palette(
        model, ("cube_",), geom_colors={"support": GRAPHITE, "plate": OFF_WHITE}
    )
    return model


def reset(model, data=None):
    if data is None:
        data = mj.MjData(model)
    else:
        mj.mj_resetData(model, data)
    mj.mj_forward(model, data)
    return data


def break_overloaded_bonds(model, data, strength):
    """Disable active welds whose linear constraint force exceeds strength.

    This model has only six-row weld equalities. MuJoCo lists their translation
    rows before their rotation rows. The load test intentionally uses only the
    resultant of the three translational components, not rotational torque.
    `efc_force` describes the preceding solver evaluation; changes take effect
    on the next step. A broken equality remains inactive until reset.
    """
    equality = data.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY
    rows = data.efc_id[equality].reshape(-1, 6)
    if not len(rows):
        return 0
    if not np.all(rows == rows[:, :1]):
        raise RuntimeError("Unexpected weld constraint row layout")
    bond_ids = rows[:, 0]
    forces = data.efc_force[equality].reshape(-1, 6)
    force_norm = np.linalg.norm(forces[:, :3], axis=1)
    failing = bond_ids[force_norm > strength]
    data.eq_active[failing] = 0
    return len(failing)


def step(model, data, strength=STRENGTH):
    mj.mj_step(model, data)
    if np.any(data.warning.number) or not np.isfinite(data.qpos).all():
        raise RuntimeError("Simulation produced a warning or a non-finite state")
    return break_overloaded_bonds(model, data, strength)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument(
        "--strength",
        type=float,
        default=STRENGTH,
        help="weld linear-force threshold in N (default: 20)",
    )
    parser.add_argument(
        "--no-impact", action="store_true", help="hold the ball above the beam"
    )
    args = parser.parse_args()
    if args.duration is not None and (
        not np.isfinite(args.duration) or args.duration <= 0
    ):
        parser.error("--duration must be positive and finite")
    if not np.isfinite(args.strength) or args.strength <= 0:
        parser.error("--strength must be positive and finite")
    model = build_model(impact=not args.no_impact)
    data = reset(model)
    if args.headless:
        while data.time < (args.duration if args.duration is not None else 2):
            step(model, data, args.strength)
        print(
            f"t={data.time:.2f} s, broken welds: {model.neq - int(data.eq_active.sum())}/{model.neq}"
        )
        return
    import mujoco.viewer

    print(__doc__, "Press R to reset.", flush=True)
    keys = SimpleQueue()
    with mujoco.viewer.launch_passive(
        model, data, show_right_ui=False, key_callback=keys.put
    ) as viewer:
        viewer.cam.lookat[:] = [0, 0, 0.7]
        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -15
        while viewer.is_running() and (
            args.duration is None or data.time < args.duration
        ):
            start = time.monotonic()
            with viewer.lock():
                while not keys.empty():
                    if keys.get() == ord("R"):
                        reset(model, data)
                for _ in range(round(0.016 / model.opt.timestep)):
                    step(model, data, args.strength)
                broken = model.neq - int(data.eq_active.sum())
            viewer.set_texts(
                (
                    mj.mjtFontScale.mjFONTSCALE_100,
                    mj.mjtGridPos.mjGRID_TOPLEFT,
                    f"Breakable welds: {broken}/{model.neq} broken | threshold: {args.strength:g} N\nR: reset",
                    "",
                )
            )
            viewer.sync()
            time.sleep(max(0, 0.016 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
