"""Four-rotor drone takes off and follows a circular flight path.

Each rotor is a site actuator applying thrust and reaction torque to a free
body. A small position/attitude controller mixes the four thrusts; the
propeller blades are separately animated. The flight is not kinematic.
"""

import argparse
import time

import mujoco as mj
import numpy as np
from physics.palette import FLAME, GRAPHITE, OFF_WHITE, apply_palette

ARM = 0.18
ROTOR_POS = ((ARM, ARM), (ARM, -ARM), (-ARM, ARM), (-ARM, -ARM))
SPIN = np.array([1, -1, -1, 1])
YAW_COEF = 0.012
CAMERA = ([0, 0, 0.65], 1.9, 125, -20)


def build_model():
    spec = mj.MjSpec()
    spec.modelname = "quadrotor_flight"
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.density = 1.2
    spec.option.viscosity = 0.000018
    spec.stat.center = [0, 0, 0.6]
    spec.stat.extent = 2
    world = spec.worldbody
    world.add_light(pos=[-1, -2, 4], dir=[0.2, 0.4, -1])
    world.add_geom(name="ground", type=mj.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.1])
    # Quiet landmarks provide depth and make flight visible in a small preview.
    for i, (x, y) in enumerate(((-1.1, -0.8), (-1.1, 0.8), (1.1, -0.8), (1.1, 0.8))):
        world.add_geom(
            name=f"landmark_{i}",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[x, y, 0.15],
            size=[0.025, 0.15, 0],
            contype=0,
            conaffinity=0,
        )
        world.add_geom(
            name=f"landmark_light_{i}",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            pos=[x, y, 0.31],
            size=[0.035, 0, 0],
            contype=0,
            conaffinity=0,
        )
    body = world.add_body(name="drone", pos=[0, 0, 0.16])
    body.add_freejoint(name="body_free")
    body.add_geom(
        name="fuselage", type=mj.mjtGeom.mjGEOM_BOX, size=[0.09, 0.07, 0.035], mass=0.62
    )
    body.add_geom(
        name="nose",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        pos=[0.095, 0, 0],
        size=[0.028, 0, 0],
        mass=0.015,
    )
    for i, (x, y) in enumerate(ROTOR_POS):
        body.add_geom(
            name=f"arm_{i}",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0, 0, 0, x, y, 0],
            size=[0.012, 0, 0],
            mass=0.025,
            contype=0,
            conaffinity=0,
        )
        body.add_site(name=f"thrust_{i}", pos=[x, y, 0.015], size=[0.003, 0, 0])
        spec.add_actuator(
            name=f"thrust_{i}",
            target=f"thrust_{i}",
            trntype=mj.mjtTrn.mjTRN_SITE,
            gear=[0, 0, 1, 0, 0, SPIN[i] * YAW_COEF],
            ctrllimited=True,
            ctrlrange=[0, 5],
        ).set_to_motor()
        rotor = body.add_body(name=f"rotor_{i}", pos=[x, y, 0.018])
        rotor.add_joint(
            name=f"spin_{i}",
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[0, 0, 1],
            damping=[0.00002, 0, 0],
            armature=0.00002,
        )
        rotor.add_geom(
            name=f"hub_{i}",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.022, 0.01, 0],
            mass=0.006,
            contype=0,
            conaffinity=0,
        )
        rotor.add_geom(
            name=f"blade_{i}",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.095, 0.012, 0.003],
            mass=0.004,
            contype=0,
            conaffinity=0,
        )
        spec.add_actuator(
            name=f"spin_{i}", target=f"spin_{i}", trntype=mj.mjtTrn.mjTRN_JOINT
        ).set_to_velocity(kv=0.001)
    model = spec.compile()
    apply_palette(
        model,
        ("nose", "landmark_light"),
        geom_colors={"arm_": GRAPHITE, "blade_": OFF_WHITE, "hub_": FLAME},
    )
    return model


def reset(model):
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return data


def target(t):
    # Smooth takeoff, then a slow circle. The path joins without a position jump.
    ramp = np.clip(t / 3.0, 0, 1)
    smooth = ramp * ramp * (3 - 2 * ramp)
    phase = max(0.0, t - 3.0) * 0.35
    return np.array(
        [0.6 * (1 - np.cos(phase)), 0.6 * np.sin(phase), 0.16 + 0.9 * smooth]
    )


def step(model, data):
    body_id = model.body("drone").id
    rotation = data.xmat[body_id].reshape(3, 3)
    velocity = np.empty(6)
    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
    desired_acc = 2.0 * (target(data.time) - data.xpos[body_id]) - 2.8 * velocity[3:]
    mass = model.body_subtreemass[body_id]
    force_world = mass * (desired_acc - model.opt.gravity)
    z_axis = force_world / np.linalg.norm(force_world)
    y_axis = np.cross(z_axis, [1, 0, 0])
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    desired_rotation = np.column_stack((x_axis, y_axis, z_axis))
    difference = desired_rotation.T @ rotation - rotation.T @ desired_rotation
    attitude_error = 0.5 * np.array(
        [difference[2, 1], difference[0, 2], difference[1, 0]]
    )
    local_omega = rotation.T @ velocity[:3]
    torque = (
        -np.array([0.55, 0.55, 0.25]) * attitude_error
        - np.array([0.08, 0.08, 0.05]) * local_omega
    )
    total_thrust = max(0.0, float(force_world @ rotation[:, 2]))
    mixing = np.array(
        [
            [1, 1, 1, 1],
            [y for _, y in ROTOR_POS],
            [-x for x, _ in ROTOR_POS],
            SPIN * YAW_COEF,
        ]
    )
    thrust = np.clip(np.linalg.solve(mixing, np.r_[total_thrust, torque]), 0, 5)
    for i in range(4):
        data.actuator(f"thrust_{i}").ctrl[0] = thrust[i]
        data.actuator(f"spin_{i}").ctrl[0] = 30 * SPIN[i]
    mj.mj_step(model, data)


def update_camera(model, data, camera):
    position = data.body("drone").xpos
    camera.lookat[:] = [position[0], position[1], max(0.1, position[2] - 0.15)]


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
                raise RuntimeError("Invalid quadrotor simulation")
        print(
            f"t={data.time:.1f} s, position={data.body('drone').xpos.round(2)}, target={target(data.time).round(2)}"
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
