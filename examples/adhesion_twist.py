"""Twist two pre-cut blocks: adhesive contacts versus ordinary friction.

Each block is made of small rigid cubes. The end layers are fixed to the
clamps; the middle layers are free. The orange block has passive geom adhesion
between cubes, while the pale one has none. Both have the same mass, friction,
gravity and clamp commands. After a short pause, the right clamps rotate; the orange block carries its own weight before
separating under torsion.

This approximates fracture between pre-cut pieces, not cutting or tearing a
continuous object. Adhesion can re-form if separated pieces touch again.
"""

import argparse
import time
from queue import SimpleQueue

import mujoco as mj
import numpy as np
from physics.palette import FLAME, GRAPHITE, OFF_WHITE, apply_palette

SIDE = 3
LENGTH = 7
CUBE = 0.08
SPACING = 0.32
CENTER_HEIGHT = 0.62
SETTLE_TIME = 0.75
DRIVE_TIME = 3.0


def build_model(adhesion=0.6):
    """Build paired specimens; adhesion is per geom contact contribution in N."""
    if not np.isfinite(adhesion) or adhesion < 0:
        raise ValueError("adhesion must be finite and nonnegative")
    spec = mj.MjSpec()
    spec.modelname = "adhesive_twist"
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.stat.center = [0, 0, 0.4]
    spec.stat.extent = 1.3
    spec.visual.headlight.ambient = [0.5, 0.5, 0.5]
    world = spec.worldbody
    world.add_light(pos=[-1, -1, 2], dir=[0.3, 0.5, -1])
    world.add_geom(
        name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], priority=1
    )
    left_x = -(LENGTH - 1) * CUBE / 2
    right_x = -left_x
    for name, y, strength in (("bonded", -SPACING, adhesion), ("unbonded", SPACING, 0)):
        world.add_geom(
            name=f"{name}_fixed_plate",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[left_x - 0.05, y, CENTER_HEIGHT],
            size=[0.01, 0.14, 0.14],
            contype=0,
            conaffinity=0,
        )
        world.add_geom(
            name=f"{name}_stand",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[left_x - 0.05, y, CENTER_HEIGHT / 2],
            size=[0.015, 0.035, CENTER_HEIGHT / 2],
            contype=0,
            conaffinity=0,
        )
        clamp = world.add_body(name=f"{name}_clamp", pos=[right_x, y, CENTER_HEIGHT])
        clamp.add_joint(
            name=f"{name}_twist",
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[1, 0, 0],
            damping=[0.02, 0, 0],
            armature=0.002,
        )
        clamp.add_geom(
            name=f"{name}_moving_plate",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[0.05, 0, 0],
            size=[0.01, 0.14, 0.14],
            mass=0.5,
            contype=0,
            conaffinity=0,
        )
        clamp.add_geom(
            name=f"{name}_marker",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[0.062, 0.09, 0],
            size=[0.004, 0.035, 0.008],
            mass=0.001,
            contype=0,
            conaffinity=0,
        )
        for column in range(LENGTH):
            for row in range(SIDE):
                for level in range(SIDE):
                    local_y = (row - (SIDE - 1) / 2) * CUBE
                    local_z = (level - (SIDE - 1) / 2) * CUBE
                    x = left_x + column * CUBE
                    if column == 0:
                        # One layer is part of the fixed clamp.
                        body = world
                        pos = [x, y + local_y, CENTER_HEIGHT + local_z]
                    elif column == LENGTH - 1:
                        # The opposite layer is rigidly attached to the driven clamp.
                        body = clamp
                        pos = [0, local_y, local_z]
                    else:
                        body = world.add_body(
                            name=f"{name}_piece_{column}_{row}_{level}",
                            pos=[x, y + local_y, CENTER_HEIGHT + local_z],
                        )
                        body.add_freejoint()
                        pos = [0, 0, 0]
                    body.add_geom(
                        name=f"{name}_cube_{column}_{row}_{level}",
                        pos=pos,
                        type=mj.mjtGeom.mjGEOM_BOX,
                        size=[CUBE / 2] * 3,
                        mass=0.08,
                        adhesion=strength,
                        gap=0.0006,
                        friction=[0.4, 0.01, 0.001],
                        solref=[0.012, 1],
                    )
        spec.add_actuator(
            name=f"{name}_twist", target=f"{name}_twist", trntype=mj.mjtTrn.mjTRN_JOINT
        ).set_to_position(kp=4, kv=0.25)
    model = spec.compile()
    apply_palette(
        model,
        ("bonded_cube",),
        geom_colors={
            "fixed_plate": GRAPHITE,
            "stand": GRAPHITE,
            "moving_plate": OFF_WHITE,
            "marker": FLAME,
        },
    )
    # Render each cube with a slightly different shade to reveal the pre-cut grid.
    for name in ("bonded", "unbonded"):
        base = FLAME if name == "bonded" else OFF_WHITE
        for column in range(LENGTH):
            for row in range(SIDE):
                for level in range(SIDE):
                    shade = 0.8 + 0.05 * ((column * 3 + row * 7 + level * 2) % 5)
                    model.geom(f"{name}_cube_{column}_{row}_{level}").rgba[:3] = (
                        base[:3] * shade
                    )
    return model


def reset(model, data=None):
    if data is None:
        data = mj.MjData(model)
    else:
        mj.mj_resetData(model, data)
    mj.mj_forward(model, data)
    return data


def step(model, data):
    progress = np.clip((data.time - SETTLE_TIME) / DRIVE_TIME, 0, 1)
    for name in ("bonded", "unbonded"):
        data.actuator(f"{name}_twist").ctrl[0] = 4.8 * progress
    mj.mj_step(model, data)


def free_piece_height(model, data, name):
    """Mean world Z of the free cubes; excludes both rigidly clamped layers."""
    ids = [
        model.geom(f"{name}_cube_{column}_{row}_{level}").id
        for column in range(1, LENGTH - 1)
        for row in range(SIDE)
        for level in range(SIDE)
    ]
    return float(data.geom_xpos[ids, 2].mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument(
        "--adhesion",
        type=float,
        default=0.6,
        help="bonded cube adhesion per contact contribution, N",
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
            f"t={data.time:.2f} s, free cube heights: bonded "
            f"{free_piece_height(model, data, 'bonded'):.3f} m, unbonded "
            f"{free_piece_height(model, data, 'unbonded'):.3f} m"
        )
        return
    import mujoco.viewer

    print(__doc__, "Press R to reset.", flush=True)
    keys = SimpleQueue()
    with mujoco.viewer.launch_passive(
        model, data, show_right_ui=False, key_callback=keys.put
    ) as viewer:
        viewer.cam.lookat[:] = [0, 0, 0.4]
        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -18
        viewer.set_texts(
            (
                mj.mjtFontScale.mjFONTSCALE_100,
                mj.mjtGridPos.mjGRID_TOPLEFT,
                "Orange: adhesive | Pale: no adhesion\nEnds are clamped; R resets",
                "",
            )
        )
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
