"""A neutrally buoyant ROV cruises over a rocky seabed.

Six ideal body-frame wrench actuators stand in for thrusters; the ROV follows
an automatic path using position and attitude feedback. MuJoCo supplies the
fluid drag for a uniform water-like medium. Gravity compensation approximates
constant fully submerged buoyancy; no free surface or water flow is simulated.
"""

import argparse
import time

import mujoco as mj
import numpy as np
from physics.palette import FLAME, GRAPHITE, OFF_WHITE, apply_palette

CAMERA = ([0, 0, 0.55], 1.6, 125, -23)
AXES = ("x", "y", "z", "roll", "pitch", "yaw")


def build_model():
    spec = mj.MjSpec()
    spec.modelname = "underwater_rov"
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.density = 1000
    spec.option.viscosity = 0.001
    spec.stat.center = [0.5, 0, 0.4]
    spec.stat.extent = 2
    world = spec.worldbody
    world.add_light(pos=[-1, -2, 4], dir=[0.2, 0.4, -1])
    world.add_geom(name="seabed", type=mj.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1])
    for i, (x, y, radius) in enumerate(
        (
            (-0.75, -0.5, 0.2),
            (-0.4, 0.65, 0.16),
            (0.25, -0.8, 0.18),
            (0.75, 0.7, 0.23),
            (1.3, -0.55, 0.21),
            (1.75, 0.5, 0.17),
        )
    ):
        world.add_geom(
            name=f"rock_{i}",
            type=mj.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[x, y, radius * 0.4],
            size=[radius, radius * 0.8, radius * 0.45],
            contype=0,
            conaffinity=0,
        )
        for k in range(3):
            bx = x + (k - 1) * 0.09
            by = y + 0.1
            world.add_geom(
                name=f"plant_{i}_{k}",
                type=mj.mjtGeom.mjGEOM_CAPSULE,
                fromto=[bx, by, 0, bx + 0.04 * (k - 1), by, 0.16 + 0.06 * (k % 2)],
                size=[0.009, 0, 0],
                contype=0,
                conaffinity=0,
            )
    rov = world.add_body(name="rov", pos=[0, 0, 0.65], gravcomp=1)
    rov.add_freejoint(name="rov_free")
    rov.add_geom(
        name="rov_hull", type=mj.mjtGeom.mjGEOM_BOX, size=[0.14, 0.10, 0.06], mass=3.0
    )
    rov.add_geom(
        name="rov_camera",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.14, 0, 0],
        euler=[0, np.pi / 2, 0],
        size=[0.045, 0.025, 0],
        mass=0.1,
        contype=0,
        conaffinity=0,
    )
    for side in (-1, 1):
        rov.add_geom(
            name=f"guard_{side}",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[-0.18, side * 0.16, -0.08, 0.18, side * 0.16, -0.08],
            size=[0.012, 0, 0],
            mass=0.05,
            contype=0,
            conaffinity=0,
        )
        rov.add_geom(
            name=f"float_{side}",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[-0.10, side * 0.12, 0.09, 0.10, side * 0.12, 0.09],
            size=[0.035, 0, 0],
            mass=0.05,
            contype=0,
            conaffinity=0,
        )
        for x in (-0.12, 0.12):
            rov.add_geom(
                name=f"strut_{side}_{x}",
                type=mj.mjtGeom.mjGEOM_CAPSULE,
                fromto=[x, side * 0.16, -0.08, x, side * 0.12, 0.09],
                size=[0.009, 0, 0],
                mass=0.01,
                contype=0,
                conaffinity=0,
            )
    rov.add_site(name="wrench", size=[0.003, 0, 0])
    for i, name in enumerate(AXES):
        gear = np.zeros(6)
        gear[i] = 1
        spec.add_actuator(
            name=name,
            target="wrench",
            trntype=mj.mjtTrn.mjTRN_SITE,
            gear=gear,
            ctrllimited=True,
            ctrlrange=[-30, 30],
        ).set_to_motor()
    # Four small spinning propellers are visual; the six body-wrench inputs
    # below are an idealized thruster allocation, not propeller hydrodynamics.
    for i, (x, y) in enumerate(
        ((-0.15, -0.15), (-0.15, 0.15), (0.15, -0.15), (0.15, 0.15))
    ):
        rotor = rov.add_body(name=f"rotor_{i}", pos=[x, y, 0], gravcomp=1)
        rotor.add_joint(
            name=f"spin_{i}",
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[1, 0, 0],
            damping=[0.00002, 0, 0],
            armature=0.00002,
        )
        rotor.add_geom(
            name=f"rotor_hub_{i}",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[0.014, 0, 0],
            mass=0.004,
            contype=0,
            conaffinity=0,
        )
        rotor.add_geom(
            name=f"rotor_blade_{i}",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.003, 0.047, 0.008],
            mass=0.004,
            contype=0,
            conaffinity=0,
        )
        spec.add_actuator(
            name=f"spin_{i}", target=f"spin_{i}", trntype=mj.mjtTrn.mjTRN_JOINT
        ).set_to_velocity(kv=0.002)
        for segment in range(10):
            a = 2 * np.pi * segment / 10
            b = 2 * np.pi * (segment + 1) / 10
            rov.add_geom(
                name=f"duct_{i}_{segment}",
                type=mj.mjtGeom.mjGEOM_CAPSULE,
                fromto=[
                    x,
                    y + 0.057 * np.cos(a),
                    0.057 * np.sin(a),
                    x,
                    y + 0.057 * np.cos(b),
                    0.057 * np.sin(b),
                ],
                size=[0.004, 0, 0],
                mass=0.0002,
                contype=0,
                conaffinity=0,
            )
    model = spec.compile()
    apply_palette(
        model,
        ("rov_hull",),
        geom_colors={
            "guard_": GRAPHITE,
            "strut_": GRAPHITE,
            "float_": OFF_WHITE,
            "plant_": FLAME,
            "duct_": GRAPHITE,
            "rotor_blade_": OFF_WHITE,
            "rotor_hub_": FLAME,
        },
    )
    # A blue seabed gives the otherwise uniform, transparent medium a visual cue.
    model.geom("seabed").rgba[:] = [0.025, 0.075, 0.095, 1]
    model.vis.rgba.haze[:] = [0.015, 0.045, 0.065, 1]
    return model


def reset(model):
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return data


def target(t):
    return np.array(
        [
            0.75 * (1 - np.cos(0.25 * t)),
            0.55 * np.sin(0.25 * t),
            0.65 + 0.15 * np.sin(0.35 * t),
        ]
    )


def step(model, data):
    body_id = model.body("rov").id
    rotation = data.xmat[body_id].reshape(3, 3)
    velocity = np.empty(6)
    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
    force_world = 8 * (target(data.time) - data.xpos[body_id]) - 8 * velocity[3:]
    force_local = rotation.T @ force_world
    rotation_error = 0.5 * np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    torque = -1.5 * rotation_error - 0.4 * (rotation.T @ velocity[:3])
    data.ctrl[:6] = np.clip(np.r_[force_local, torque], -30, 30)
    for i in range(4):
        data.actuator(f"spin_{i}").ctrl[0] = 25 * (1 if i % 2 == 0 else -1)
    mj.mj_step(model, data)


def update_camera(model, data, camera):
    position = data.body("rov").xpos
    camera.lookat[:] = [position[0], position[1], max(0.15, position[2] - 0.12)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args()
    if args.duration is not None and (
        not np.isfinite(args.duration) or args.duration <= 0
    ):
        parser.error("--duration must be positive and finite")
    model = build_model()
    data = reset(model)
    if args.headless:
        while data.time < (args.duration if args.duration is not None else 10):
            step(model, data)
            if np.any(data.warning.number) or not np.isfinite(data.qpos).all():
                raise RuntimeError("Invalid underwater simulation")
        print(
            f"t={data.time:.1f} s, position={data.body('rov').xpos.round(2)}, target={target(data.time).round(2)}"
        )
        return
    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data, show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = CAMERA[0]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = CAMERA[1:]
        while viewer.is_running() and (
            args.duration is None or data.time < args.duration
        ):
            start = time.monotonic()
            with viewer.lock():
                for _ in range(round(0.016 / model.opt.timestep)):
                    step(model, data)
                update_camera(model, data, viewer.cam)
            viewer.sync()
            time.sleep(max(0, 0.016 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
