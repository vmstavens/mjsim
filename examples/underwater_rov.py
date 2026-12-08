"""A neutrally buoyant ROV cruises over a rocky seabed.

Six ideal body-frame wrench actuators stand in for thrusters; the ROV follows
an automatic path using position and attitude feedback. MuJoCo supplies the
fluid drag for a uniform water-like medium. Gravity compensation approximates
constant fully submerged buoyancy; no free surface or water flow is simulated.
Use ``--camera front`` or ``--camera down`` for an onboard view. The camera
selector in the viewer can also switch views. ``data.sensor("altitude")``
measures the distance to the first surface below the ROV.
"""

import argparse
import time

import mujoco as mj
import numpy as np
from physics.palette import FLAME, GRAPHITE, OFF_WHITE, apply_palette

CAMERA = ([0, 0, 0.55], 1.6, 125, -23)
AXES = ("x", "y", "z", "roll", "pitch", "yaw")
SEAWEED_COLORS = ([0.06, 0.36, 0.24, 1], [0.10, 0.45, 0.30, 1])


def add_seaweed(world, x, y, cluster):
    """Add static, non-colliding fronds to the seabed."""
    for k in range(5):
        bx = x + (k - 2) * 0.045
        by = y + 0.025 * (k % 2)
        height = 0.28 + 0.07 * (k % 3)
        lean = (k - 2) * 0.05
        for segment in range(3):
            t0, t1 = segment / 3, (segment + 1) / 3
            world.add_geom(
                name=f"seaweed_{cluster}_{k}_{segment}",
                type=mj.mjtGeom.mjGEOM_CAPSULE,
                fromto=[
                    bx + lean * t0**2,
                    by,
                    height * t0,
                    bx + lean * t1**2,
                    by,
                    height * t1,
                ],
                size=[0.009 - 0.002 * segment, 0, 0],
                contype=0,
                conaffinity=0,
            )
        world.add_geom(
            name=f"seaweed_{cluster}_{k}_leaf",
            type=mj.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[bx + lean * 0.65, by, height * 0.75],
            euler=[0, (k - 2) * 0.22, 0],
            size=[0.018, 0.006, 0.055],
            contype=0,
            conaffinity=0,
        )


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
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480
    spec.visual.headlight.ambient = [0.12, 0.14, 0.17]
    spec.visual.headlight.diffuse = [0.25, 0.28, 0.32]
    spec.add_texture(
        name="deep_water",
        type=mj.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.02, 0.08, 0.16],
        rgb2=[0.005, 0.025, 0.07],
        width=256,
        height=1536,
    )
    world = spec.worldbody
    world.add_light(
        name="ambient_water",
        pos=[-1, -2, 4],
        dir=[0.2, 0.4, -1],
        diffuse=[0.3, 0.35, 0.4],
        ambient=[0.12, 0.15, 0.18],
        castshadow=0,
    )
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
        add_seaweed(world, x, y + 0.12, i)
    for i, (x, y) in enumerate(((-0.4, -0.3), (0.25, 0.34), (0.8, -0.4)), 6):
        add_seaweed(world, x, y, i)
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
    # Camera -Z is the viewing direction; both cameras move with the hull.
    rov.add_camera(
        name="front_camera",
        pos=[0.175, 0, 0],
        xyaxes=[0, -1, 0, 0.196, 0, 0.981],
        fovy=70,
    )
    rov.add_camera(
        name="down_camera",
        pos=[0.06, 0, -0.065],
        xyaxes=[1, 0, 0, 0, 1, 0],
        fovy=75,
    )
    rov.add_site(
        name="altimeter", pos=[0.06, 0, -0.065], zaxis=[0, 0, -1], size=[0.002]
    )
    spec.add_sensor(
        name="altitude",
        type=mj.mjtSensor.mjSENS_RANGEFINDER,
        objtype=mj.mjtObj.mjOBJ_SITE,
        objname="altimeter",
        intprm=[1 << int(mj.mjtRayDataField.mjRAYDATA_DIST), 0, 0],
    )
    spec.add_material(name="headlamp_lens", rgba=[0.9, 0.95, 1, 1], emission=1)
    for side in (-1, 1):
        # A visible lamp lens and a forward/downward spotlight mounted to the ROV.
        rov.add_geom(
            name=f"headlamp_{side}",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            pos=[0.15, side * 0.075, 0.035],
            size=[0.016],
            mass=0,
            contype=0,
            conaffinity=0,
        )
        rov.add_light(
            name=f"headlight_{side}",
            type=mj.mjtLightType.mjLIGHT_SPOT,
            pos=[0.17, side * 0.075, 0.035],
            dir=[1, 0, -0.30],
            cutoff=35,
            exponent=8,
            attenuation=[1, 0.1, 0.08],
            diffuse=[0.9, 0.95, 1],
            specular=[0.25, 0.25, 0.25],
            castshadow=0,
        )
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
    # The shared palette styles the vehicle; retain this scene's blue skybox.
    sky = model.tex_data.copy()
    apply_palette(
        model,
        ("rov_hull",),
        geom_colors={
            "guard_": GRAPHITE,
            "strut_": GRAPHITE,
            "float_": OFF_WHITE,
            "seaweed_": np.array(SEAWEED_COLORS[0]),
            "rock_": np.array([0.24, 0.29, 0.29, 1]),
            "duct_": GRAPHITE,
            "rotor_blade_": OFF_WHITE,
            "rotor_hub_": FLAME,
        },
    )
    model.tex_data[:] = sky
    for side in (-1, 1):
        model.geom_matid[model.geom(f"headlamp_{side}").id] = model.material(
            "headlamp_lens"
        ).id
    # Subtle variation in the seaweed helps the shapes read at a distance.
    for i in range(model.ngeom):
        name = model.geom(i).name
        if name.startswith("seaweed_"):
            cluster = int(name.split("_")[1])
            model.geom_rgba[i] = SEAWEED_COLORS[cluster % 2]
    model.geom("seabed").rgba[:] = [0.08, 0.16, 0.19, 1]
    model.vis.rgba.haze[:] = [0.01, 0.04, 0.08, 1]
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
    parser.add_argument(
        "--camera", choices=("front", "down"), help="start in an onboard camera view"
    )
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
        mj.mj_forward(model, data)
        print(
            f"t={data.time:.1f} s, position={data.body('rov').xpos.round(2)}, "
            f"target={target(data.time).round(2)}, "
            f"altitude={data.sensor('altitude').data[0]:.2f} m"
        )
        return
    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data, show_right_ui=False) as viewer:
        viewer.opt.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        viewer.cam.lookat[:] = CAMERA[0]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = CAMERA[1:]
        if args.camera:
            viewer.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = model.camera(f"{args.camera}_camera").id
        while viewer.is_running() and (
            args.duration is None or data.time < args.duration
        ):
            start = time.monotonic()
            with viewer.lock():
                for _ in range(round(0.016 / model.opt.timestep)):
                    step(model, data)
                if viewer.cam.type != mj.mjtCamera.mjCAMERA_FIXED:
                    update_camera(model, data, viewer.cam)
            viewer.sync()
            time.sleep(max(0, 0.016 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
