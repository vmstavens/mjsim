"""A wrecking ball breaks a wall of pre-cut blocks held by contact adhesion.

This is a visual approximation of fracture: each block starts as a separate
rigid body. No joints are broken and no mesh is cut. Adhesive contacts can
separate under load and can re-form if the blocks touch again.
"""

import argparse
import time
from queue import SimpleQueue

import mujoco as mj
import numpy as np
from physics.palette import FLAME, GRAPHITE, OFF_WHITE, apply_palette

COLS, ROWS = 11, 8
BLOCK = 0.075
DEPTH = 0.075


def build_model(adhesion=0.2):
    if adhesion < 0 or not np.isfinite(adhesion):
        raise ValueError("adhesion must be finite and nonnegative")
    spec = mj.MjSpec()
    spec.modelname = "adhesive_breakaway_wall"
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.stat.center = [0, 0, 0.45]
    spec.stat.extent = 1.4
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    world = spec.worldbody
    world.add_light(pos=[-1, -2, 3], dir=[0.3, 0.5, -1])
    world.add_geom(
        name="floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[4, 4, 0.1],
        priority=1,
        friction=[0.8, 0.01, 0.001],
    )
    for row in range(ROWS):
        for col in range(COLS):
            x = (col - (COLS - 1) / 2) * BLOCK
            body = world.add_body(
                name=f"block_{row}_{col}", pos=[x, 0, (row + 0.5) * BLOCK + 0.001]
            )
            body.add_freejoint(name=f"block_joint_{row}_{col}")
            body.add_geom(
                name=f"block_geom_{row}_{col}",
                type=mj.mjtGeom.mjGEOM_BOX,
                size=[BLOCK / 2, DEPTH / 2, BLOCK / 2],
                mass=0.25,
                adhesion=adhesion,
                gap=0.0005,
                friction=[0.8, 0.01, 0.001],
                solref=[0.01, 1],
            )
    pivot = world.add_body(name="wrecking_pendulum", pos=[0, -0.02, 1.55])
    pivot.add_joint(
        name="swing", type=mj.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0], damping=[0.02, 0, 0]
    )
    pivot.add_geom(
        name="cable",
        type=mj.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0, 0, 0, 0, 0, -1.05],
        size=[0.006, 0, 0],
        mass=0.05,
        contype=0,
        conaffinity=0,
    )
    pivot.add_geom(
        name="wrecking_ball",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        pos=[0, 0, -1.05],
        size=[0.13, 0, 0],
        mass=4.0,
        priority=1,
        friction=[0.5, 0.01, 0.001],
        rgba=FLAME,
    )
    world.add_geom(
        name="pivot_marker",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        pos=[0, -0.02, 1.55],
        size=[0.02, 0, 0],
        contype=0,
        conaffinity=0,
    )
    model = spec.compile()
    apply_palette(
        model,
        ("wrecking_ball",),
        geom_colors={"cable": OFF_WHITE, "pivot_marker": GRAPHITE},
    )
    # Subtle neutral variations make the pre-cut pieces legible before impact.
    for row in range(ROWS):
        for col in range(COLS):
            shade = 0.78 + 0.055 * ((row * 3 + col * 7) % 5)
            model.geom(f"block_geom_{row}_{col}").rgba[:3] = OFF_WHITE[:3] * shade
    return model


def reset(model, data=None):
    if data is None:
        data = mj.MjData(model)
    else:
        mj.mj_resetData(model, data)
    data.joint("swing").qpos[0] = -1.0
    mj.mj_forward(model, data)
    return data


def step(model, data):
    mj.mj_step(model, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument(
        "--adhesion",
        type=float,
        default=0.2,
        help="adhesion per block geom, in newtons",
    )
    args = parser.parse_args()
    if args.duration is not None and (
        not np.isfinite(args.duration) or args.duration <= 0
    ):
        parser.error("--duration must be positive and finite")
    if not np.isfinite(args.adhesion) or args.adhesion < 0:
        parser.error("--adhesion must be finite and nonnegative")
    model = build_model(args.adhesion)
    data = reset(model)
    if args.headless:
        while data.time < (args.duration if args.duration is not None else 4):
            step(model, data)
        if np.any(data.warning.number) or not np.isfinite(data.qpos).all():
            raise RuntimeError("Simulation produced a warning or a non-finite state")
        print(
            f"t={data.time:.2f} s, {data.ncon} contacts; adhesion per block geom: {args.adhesion:g} N"
        )
        return
    import mujoco.viewer

    print(__doc__, "Press R to reset.", flush=True)
    keys = SimpleQueue()
    with mujoco.viewer.launch_passive(
        model, data, show_right_ui=False, key_callback=keys.put
    ) as viewer:
        viewer.cam.lookat[:] = [0, -0.15, 0.65]
        viewer.cam.distance = 2.1
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -18
        while viewer.is_running() and (
            args.duration is None or data.time < args.duration
        ):
            start = time.monotonic()
            with viewer.lock():
                while not keys.empty():
                    if keys.get() == ord("R"):
                        reset(model, data)
                for _ in range(round(0.016 / model.opt.timestep)):
                    step(model, data)
            viewer.sync()
            time.sleep(max(0, 0.016 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
