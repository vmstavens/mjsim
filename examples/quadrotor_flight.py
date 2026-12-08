"""Four-rotor drone takes off and follows a circular flight path.

The Skydio X2 model from MuJoCo Menagerie has four thrust actuators. A small
position/attitude controller mixes them to follow a path in an outdoor scene.
The propeller blur is part of the original visual mesh, not a rotor simulation.
"""

import argparse
import time
from pathlib import Path

import mujoco as mj
import numpy as np

ROTOR_POS = ((-0.14, -0.18), (-0.14, 0.18), (0.14, 0.18), (0.14, -0.18))
ROTOR_HEIGHT = (0.05, 0.05, 0.08, 0.08)
SPIN = np.array([-1, 1, -1, 1])
YAW_COEF = 0.0201
MAX_THRUST = 13.0
START_HEIGHT = 0.01
POSITION_GAIN = 2.0
VELOCITY_GAIN = 2.8
ATTITUDE_GAIN = np.array([1.2, 1.2, 0.54])
ANGULAR_DAMPING = np.array([0.25, 0.25, 0.14])
CAMERA = ([0, 0, 0.55], 1.7, 125, -12)


def add_pine(spec, x, y, height, index):
    """Add a low-poly pine tree without collision geometry."""
    world = spec.worldbody
    world.add_geom(
        name=f"tree_trunk_{index}",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[x, y, height * 0.3],
        size=[0.035, height * 0.3],
        rgba=[0.29, 0.22, 0.16, 1],
        contype=0,
        conaffinity=0,
    )
    for layer, (base, radius, length) in enumerate(
        ((0.28, 0.22, 0.55), (0.53, 0.17, 0.48))
    ):
        # A closed cone mesh keeps the tree shapes lightweight and reusable.
        angles = np.arange(10) * 2 * np.pi / 10
        vertices = np.array(
            [
                [radius * height * np.cos(a), radius * height * np.sin(a), 0]
                for a in angles
            ]
            + [[0, 0, length * height], [0, 0, 0]]
        )
        triangles = [[j, (j + 1) % 10, 10] for j in range(10)]
        triangles += [[11, (j + 1) % 10, j] for j in range(10)]
        name = f"pine_{index}_{layer}"
        spec.add_mesh(
            name=name, uservert=vertices.ravel(), userface=np.ravel(triangles)
        )
        world.add_geom(
            name=name,
            type=mj.mjtGeom.mjGEOM_MESH,
            meshname=name,
            pos=[x, y, base * height],
            rgba=[0.12 + 0.015 * (index % 3), 0.27 + 0.02 * (index % 3), 0.18, 1],
            contype=0,
            conaffinity=0,
        )


def build_model():
    """Build the Skydio X2 and its surroundings with MjSpec."""
    from robot_descriptions import skydio_x2_mj_description

    assets = Path(skydio_x2_mj_description.PACKAGE_PATH) / "assets"
    spec = mj.MjSpec()
    spec.modelname = "Skydio X2 outdoor flight"
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.density = 1.225
    spec.option.viscosity = 0.000018
    spec.stat.center = [0.5, 0, 0.5]
    spec.stat.extent = 3
    spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.add_texture(
        name="sky",
        type=mj.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.35, 0.58, 0.72],
        rgb2=[0.75, 0.80, 0.78],
        width=256,
        height=1536,
    )
    world = spec.worldbody
    world.add_light(
        name="sun",
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[-3, -4, 6],
        dir=[0.4, 0.5, -1],
        diffuse=[0.55, 0.52, 0.47],
        ambient=[0.18, 0.2, 0.22],
        castshadow=0,
    )
    world.add_light(
        name="sun_shadow",
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[-3, -4, 6],
        dir=[0.4, 0.5, -1],
        diffuse=[0.25, 0.23, 0.19],
        ambient=[0, 0, 0],
    )
    world.add_geom(
        name="ground",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[20, 20, 0.1],
        rgba=[0.25, 0.34, 0.24, 1],
    )
    # A landing pad and tree line give the moving vehicle a sense of scale.
    world.add_geom(
        name="landing_pad",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, 0.002],
        size=[0.45, 0.002],
        rgba=[0.19, 0.21, 0.22, 1],
        contype=0,
        conaffinity=0,
    )
    for i, (x, y, sx, sy) in enumerate(
        ((-0.09, 0, 0.018, 0.12), (0.09, 0, 0.018, 0.12), (0, 0, 0.09, 0.018))
    ):
        world.add_geom(
            name=f"pad_mark_{i}",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[x, y, 0.005],
            size=[sx, sy, 0.001],
            rgba=[0.9, 0.89, 0.78, 1],
            contype=0,
            conaffinity=0,
        )
    for i, (x, y, height) in enumerate(
        (
            (-2.0, -1.6, 1.6),
            (-1.0, -2.0, 1.3),
            (0.2, -2.2, 1.7),
            (1.3, -2.0, 1.4),
            (2.5, -1.7, 1.8),
            (-2.0, 1.8, 1.5),
            (-0.8, 2.1, 1.7),
            (0.5, 2.2, 1.35),
            (1.7, 2.0, 1.6),
            (2.8, 1.8, 1.4),
        )
    ):
        add_pine(spec, x, y, height, i)

    # Distant hills and small foreground rocks keep the horizon from feeling empty.
    for i, x in enumerate((-3.5, -0.5, 2.5, 5.5)):
        world.add_geom(
            name=f"hill_{i}",
            type=mj.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[x, 5, -0.05],
            size=[2.0, 1.3, 1.25 + 0.15 * (i % 2)],
            rgba=[0.22, 0.32, 0.28, 1],
            contype=0,
            conaffinity=0,
        )
    for i, (x, y) in enumerate(
        ((-1.0, -0.7), (0.8, -1.0), (1.4, 0.9), (-0.8, 1.2), (1.9, -0.5), (-1.6, 0.6))
    ):
        world.add_geom(
            name=f"rock_{i}",
            type=mj.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[x, y, 0.035],
            size=[0.09, 0.07, 0.045],
            rgba=[0.34, 0.36, 0.32, 1],
            contype=0,
            conaffinity=0,
        )

    # Skydio X2 geometry, masses, rotor positions and thrust limits are from
    # MuJoCo Menagerie. The visual mesh contains the blurred propellers.
    spec.add_texture(
        name="x2_texture",
        type=mj.mjtTexture.mjTEXTURE_2D,
        file=str(assets / "X2_lowpoly_texture_SpinningProps_1024.png"),
    )
    spec.add_material(name="x2_material", textures=["", "x2_texture"])
    spec.add_mesh(
        name="x2_mesh",
        file=str(assets / "X2_lowpoly.obj"),
        scale=[0.01] * 3,
    )
    body = world.add_body(name="drone", pos=[0, 0, START_HEIGHT])
    body.add_freejoint(name="body_free")
    body.add_geom(
        name="x2_visual",
        type=mj.mjtGeom.mjGEOM_MESH,
        meshname="x2_mesh",
        material="x2_material",
        quat=[0, 0, 1, 1],
        mass=0,
        contype=0,
        conaffinity=0,
        group=2,
    )
    for i, (pos, size, quat) in enumerate(
        (
            ([0.04, 0, 0.02], [0.06, 0.027, 0.02], [1, 0, 0, 0]),
            ([0.04, 0, 0.06], [0.06, 0.027, 0.02], [1, 0, 0, 0]),
            ([-0.07, 0, 0.065], [0.05, 0.027, 0.02], [1, 0, 0, 0]),
            ([-0.137, 0.008, 0.065], [0.023, 0.017, 0.01], [1, 0, 0, 1]),
        )
    ):
        body.add_geom(
            name=f"body_collision_{i}",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            quat=quat,
            mass=0,
            rgba=[0, 0, 0, 0],
            group=3,
        )
    body.add_geom(
        name="body_mass",
        type=mj.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[0, 0, 0.02],
        size=[0.16, 0.04, 0.02],
        mass=0.325,
        rgba=[0, 0, 0, 0],
        contype=0,
        conaffinity=0,
        group=2,
    )
    for i, ((x, y), z) in enumerate(zip(ROTOR_POS, ROTOR_HEIGHT)):
        body.add_geom(
            name=f"rotor_collision_{i}",
            type=mj.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[x, y, z],
            size=[0.13, 0.13, 0.01],
            mass=0.25,
            rgba=[0, 0, 0, 0],
            group=3,
        )
        body.add_site(name=f"thrust_{i}", pos=[x, y, z], size=[0.002], group=5)
        spec.add_actuator(
            name=f"thrust_{i}",
            target=f"thrust_{i}",
            trntype=mj.mjtTrn.mjTRN_SITE,
            gear=[0, 0, 1, 0, 0, SPIN[i] * YAW_COEF],
            ctrllimited=True,
            ctrlrange=[0, MAX_THRUST],
        ).set_to_motor()
    body.add_site(name="imu", pos=[0, 0, 0.02], size=[0.002], group=5)
    for name, kind in (
        ("body_gyro", mj.mjtSensor.mjSENS_GYRO),
        ("body_acceleration", mj.mjtSensor.mjSENS_ACCELEROMETER),
    ):
        spec.add_sensor(
            name=name, type=kind, objtype=mj.mjtObj.mjOBJ_SITE, objname="imu"
        )
    spec.add_sensor(
        name="body_quaternion",
        type=mj.mjtSensor.mjSENS_FRAMEQUAT,
        objtype=mj.mjtObj.mjOBJ_SITE,
        objname="imu",
    )
    return spec.compile()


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
        [0.6 * (1 - np.cos(phase)), 0.6 * np.sin(phase), START_HEIGHT + 0.9 * smooth]
    )


def target_velocity(t):
    """Velocity of the takeoff and circular trajectory in metres per second."""
    if t < 3.0:
        ramp = np.clip(t / 3.0, 0, 1)
        return np.array([0.0, 0.0, 0.9 * (6 * ramp - 6 * ramp**2) / 3.0])
    phase = (t - 3.0) * 0.35
    return np.array([0.21 * np.sin(phase), 0.21 * np.cos(phase), 0.0])


def step(model, data):
    body_id = model.body("drone").id
    rotation = data.xmat[body_id].reshape(3, 3)
    velocity = np.empty(6)
    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
    desired_acc = POSITION_GAIN * (
        target(data.time) - data.xpos[body_id]
    ) + VELOCITY_GAIN * (target_velocity(data.time) - velocity[3:])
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
    torque = -ATTITUDE_GAIN * attitude_error - ANGULAR_DAMPING * local_omega
    total_thrust = max(0.0, float(force_world @ rotation[:, 2]))
    mixing = np.array(
        [
            [1, 1, 1, 1],
            [y for _, y in ROTOR_POS],
            [-x for x, _ in ROTOR_POS],
            SPIN * YAW_COEF,
        ]
    )
    thrust = np.clip(
        np.linalg.solve(mixing, np.r_[total_thrust, torque]), 0, MAX_THRUST
    )
    for i in range(4):
        data.actuator(f"thrust_{i}").ctrl[0] = thrust[i]
    mj.mj_step(model, data)


def update_camera(model, data, camera):
    position = data.body("drone").xpos
    camera.lookat[:] = [position[0], position[1], max(0.12, position[2] - 0.05)]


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
