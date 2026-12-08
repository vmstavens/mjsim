"""A small twin-propeller boat cruises over gentle, travelling waves.

Four sample points estimate submerged hull volume and apply buoyancy and
righting forces. A prescribed wave-height field moves both the visual surface
and the waterline used by the buoyancy calculation. Simple drag and two native
site thrusters move a free body. This is not a fluid-particle or CFD simulation.
"""

import argparse
import time
from collections import deque

import mujoco as mj
import numpy as np
from physics.palette import GRAPHITE, OFF_WHITE, apply_palette

CAMERA = ([0, 0, 0.1], 1.65, 125, -25)
WATER_LEVEL = 0.0
HULL_HEIGHT = 0.16
DISPLACEMENT = 0.020
WATER_DENSITY = 1000.0
WAVE_AMPLITUDE = 0.025
WAVE_LENGTH = 1.5
WAVE_PERIOD = 4.0
WAVE_RAMP = 3.0
WATER_EXTENT = 6.0
WAVE_SEGMENTS = 128
WAVE_CRESTS = 8
CREST_MARKERS = 5
BUOY_POSITIONS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
BUOY_CENTER_HEIGHT = 0.04
PROBES = ((0.19, 0.10), (0.19, -0.10), (-0.19, 0.10), (-0.19, -0.10))


def build_model():
    spec = mj.MjSpec()
    spec.modelname = "surface_boat"
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.stat.center = [0, 0, 0.1]
    spec.stat.extent = 2
    spec.add_texture(
        name="sky",
        type=mj.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.32, 0.48, 0.57],
        rgb2=[0.72, 0.79, 0.78],
        width=128,
        height=128,
    )
    world = spec.worldbody
    world.add_light(pos=[-1, -2, 4], dir=[0.2, 0.4, -1])
    # Thin visual strips approximate the same prescribed water-height field
    # that the buoyancy probes sample. They have no collisions or mass.
    strip_width = 2 * WATER_EXTENT / WAVE_SEGMENTS
    for i in range(WAVE_SEGMENTS):
        x = -WATER_EXTENT + (i + 0.5) * strip_width
        strip = world.add_body(
            name=f"wave_strip_{i}", pos=[x, 0, WATER_LEVEL], mocap=True
        )
        strip.add_geom(
            name=f"wave_surface_{i}",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, -0.02],
            size=[strip_width * 0.51, WATER_EXTENT, 0.02],
            rgba=[0.12, 0.35, 0.5, 0.35],
            contype=0,
            conaffinity=0,
            castshadow=0,
        )
    # Subtle crest lines make the travelling wave direction easy to see.
    for i in range(WAVE_CRESTS):
        crest = world.add_body(name=f"wave_crest_{i}", pos=[0, 0, -0.1], mocap=True)
        for j, y in enumerate(np.linspace(-2.4, 2.4, CREST_MARKERS)):
            crest.add_geom(
                name=f"wave_crest_geom_{i}_{j}",
                type=mj.mjtGeom.mjGEOM_CAPSULE,
                fromto=[0, y - 0.24, 0, 0, y + 0.24, 0],
                size=[0.0025, 0, 0],
                rgba=[0.5, 0.72, 0.8, 0.35],
                contype=0,
                conaffinity=0,
                castshadow=0,
            )
    for i, (x, y) in enumerate(BUOY_POSITIONS):
        marker = world.add_body(
            name=f"buoy_body_{i}", pos=[x, y, BUOY_CENTER_HEIGHT], mocap=True
        )
        marker.add_geom(
            name=f"buoy_{i}",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[0.06, 0, 0],
            contype=0,
            conaffinity=0,
            castshadow=0,
        )
        marker.add_geom(
            name=f"buoy_band_{i}",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[0, 0, 0.025],
            size=[0.038, 0.012, 0],
            contype=0,
            conaffinity=0,
            castshadow=0,
        )
        marker.add_geom(
            name=f"buoy_mast_{i}",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0, 0, 0.04, 0, 0, 0.15],
            size=[0.006, 0, 0],
            contype=0,
            conaffinity=0,
            castshadow=0,
        )
    # A convex, pointed hull built directly in MjSpec. The lower outline is
    # narrower than the deck; it is still an intentionally simple hull.
    outline = [(-0.30, -0.14), (0.15, -0.14), (0.32, 0), (0.15, 0.14), (-0.30, 0.14)]
    hull_vertices = [(x, y, 0.08) for x, y in outline]
    hull_vertices += [(x * 0.92, y * 0.65, -0.08) for x, y in outline]
    spec.add_mesh(name="hull_mesh", uservert=np.asarray(hull_vertices).ravel())
    boat = world.add_body(
        name="boat", pos=[-0.8, 0, 0.05], quat=[2**-0.5, 0, 0, 2**-0.5]
    )
    boat.add_freejoint(name="boat_free")
    boat.add_geom(
        name="hull", type=mj.mjtGeom.mjGEOM_MESH, meshname="hull_mesh", mass=2.8
    )
    boat.add_geom(
        name="deck",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[-0.03, 0, 0.09],
        size=[0.21, 0.11, 0.01],
        mass=0.1,
        contype=0,
        conaffinity=0,
    )

    # Massless details keep the original vessel dynamics while making its
    # instruments, wheelhouse, safety equipment, and bow easy to recognize.
    def detail(name, geom_type, *, pos=None, size=None, fromto=None):
        kwargs = {
            "name": name,
            "type": geom_type,
            "mass": 0,
            "contype": 0,
            "conaffinity": 0,
        }
        if pos is not None:
            kwargs["pos"] = pos
        if size is not None:
            kwargs["size"] = size
        if fromto is not None:
            kwargs["fromto"] = fromto
        boat.add_geom(**kwargs)

    detail(
        "cabin_roof",
        mj.mjtGeom.mjGEOM_BOX,
        pos=[-0.05, 0, 0.194],
        size=[0.105, 0.09, 0.007],
    )
    detail(
        "window_front",
        mj.mjtGeom.mjGEOM_BOX,
        pos=[0.041, 0, 0.15],
        size=[0.002, 0.066, 0.026],
    )
    for label, y in (("port", 0.081), ("starboard", -0.081)):
        detail(
            f"window_{label}",
            mj.mjtGeom.mjGEOM_BOX,
            pos=[-0.05, y, 0.15],
            size=[0.065, 0.002, 0.026],
        )
        detail(
            f"rail_{label}",
            mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0.06, y * 1.5, 0.14, 0.24, y * 0.75, 0.14],
            size=[0.003, 0, 0],
        )
        for i, x in enumerate((0.07, 0.18)):
            detail(
                f"rail_post_{label}_{i}",
                mj.mjtGeom.mjGEOM_CAPSULE,
                fromto=[
                    x,
                    y * (1.45 if i == 0 else 1.0),
                    0.09,
                    x,
                    y * (1.45 if i == 0 else 1.0),
                    0.14,
                ],
                size=[0.003, 0, 0],
            )
        detail(
            f"nav_{label}",
            mj.mjtGeom.mjGEOM_SPHERE,
            pos=[0.09, y * 1.45, 0.11],
            size=[0.009, 0, 0],
        )
    detail(
        "mast",
        mj.mjtGeom.mjGEOM_CAPSULE,
        fromto=[-0.08, 0, 0.20, -0.08, 0, 0.31],
        size=[0.004, 0, 0],
    )
    detail(
        "gps_dome",
        mj.mjtGeom.mjGEOM_ELLIPSOID,
        pos=[-0.08, 0, 0.31],
        size=[0.025, 0.025, 0.011],
    )
    detail(
        "antenna",
        mj.mjtGeom.mjGEOM_CAPSULE,
        fromto=[-0.13, 0.055, 0.20, -0.13, 0.055, 0.32],
        size=[0.002, 0, 0],
    )
    detail(
        "bow_light",
        mj.mjtGeom.mjGEOM_SPHERE,
        pos=[0.27, 0, 0.10],
        size=[0.009, 0, 0],
    )
    for i in range(12):
        a, b = 2 * np.pi * i / 12, 2 * np.pi * (i + 1) / 12
        detail(
            f"lifering_{i % 2}_{i}",
            mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[
                -0.23 + 0.035 * np.cos(a),
                0.035 * np.sin(a),
                0.104,
                -0.23 + 0.035 * np.cos(b),
                0.035 * np.sin(b),
                0.104,
            ],
            size=[0.006, 0, 0],
        )
    boat.add_site(
        name="gps", pos=[-0.08, 0, 0.31], size=[0.001, 0, 0], rgba=[0, 0, 0, 0]
    )
    boat.add_site(
        name="imu", pos=[-0.05, 0, 0.14], size=[0.001, 0, 0], rgba=[0, 0, 0, 0]
    )
    for name, sensor_type, site in (
        ("gps_position", mj.mjtSensor.mjSENS_FRAMEPOS, "gps"),
        ("gps_velocity", mj.mjtSensor.mjSENS_FRAMELINVEL, "gps"),
        ("imu_orientation", mj.mjtSensor.mjSENS_FRAMEQUAT, "imu"),
        ("imu_gyro", mj.mjtSensor.mjSENS_GYRO, "imu"),
        ("imu_acceleration", mj.mjtSensor.mjSENS_ACCELEROMETER, "imu"),
    ):
        spec.add_sensor(
            name=name, type=sensor_type, objtype=mj.mjtObj.mjOBJ_SITE, objname=site
        )
    boat.add_geom(
        name="cabin",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[-0.05, 0, 0.145],
        size=[0.09, 0.08, 0.045],
        mass=0.2,
        contype=0,
        conaffinity=0,
    )
    boat.add_geom(
        name="bow_marker",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        pos=[0.27, 0, 0.10],
        size=[0.025, 0, 0],
        mass=0.01,
        contype=0,
        conaffinity=0,
        rgba=[1, 1, 1, 0],
    )
    for i, (x, y) in enumerate(PROBES):
        boat.add_site(
            name=f"float_{i}", pos=[x, y, -HULL_HEIGHT / 2], size=[0.002, 0, 0]
        )
    for name, y in (("port", 0.10), ("starboard", -0.10)):
        boat.add_site(name=f"thrust_{name}", pos=[-0.23, y, -0.03], size=[0.003, 0, 0])
        boat.add_geom(
            name=f"prop_{name}",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            pos=[-0.29, y, -0.03],
            size=[0.035, 0, 0],
            mass=0.01,
            contype=0,
            conaffinity=0,
        )
        spec.add_actuator(
            name=name,
            target=f"thrust_{name}",
            trntype=mj.mjtTrn.mjTRN_SITE,
            gear=[1, 0, 0, 0, 0, 0],
            ctrllimited=True,
            ctrlrange=[-5, 5],
        ).set_to_motor()
    # Center the buoyancy probes on the measured centre of mass, then start
    # the upright hull at its calm-water hydrostatic equilibrium.
    initial = spec.compile()
    body_id = initial.body("boat").id
    center = initial.body_ipos[body_id, :2].copy()
    for i in range(len(PROBES)):
        spec.site(f"float_{i}").pos[:2] += center
    mass = initial.body_subtreemass[body_id]
    boat.pos[2] = (
        WATER_LEVEL
        + HULL_HEIGHT / 2
        - HULL_HEIGHT * mass / (WATER_DENSITY * DISPLACEMENT)
    )
    model = spec.compile()
    sky_pixels = model.tex_data.copy()
    apply_palette(
        model,
        ("hull", "buoy_", "bow_light"),
        geom_colors={
            "hull": np.array([0.11, 0.21, 0.26, 1]),
            "deck": OFF_WHITE,
            "cabin": OFF_WHITE,
            "cabin_roof": np.array([0.89, 0.35, 0.13, 1]),
            "window_": np.array([0.10, 0.26, 0.31, 1]),
            "rail_": np.array([0.75, 0.79, 0.77, 1]),
            "mast": GRAPHITE,
            "gps_dome": OFF_WHITE,
            "antenna": GRAPHITE,
            "lifering_0": OFF_WHITE,
            "lifering_1": np.array([0.96, 0.33, 0.12, 1]),
            "nav_port": np.array([0.95, 0.12, 0.10, 1]),
            "nav_starboard": np.array([0.12, 0.80, 0.45, 1]),
            "buoy_band": OFF_WHITE,
            "buoy_mast": GRAPHITE,
            "prop_": GRAPHITE,
        },
    )
    # Keep the maritime sky instead of the gallery's dark neutral sky tint.
    model.tex_data[:] = sky_pixels
    for i in range(WAVE_SEGMENTS):
        model.geom(f"wave_surface_{i}").rgba[:] = [0.12, 0.35, 0.50, 1.0]
    for i in range(WAVE_CRESTS):
        for j in range(CREST_MARKERS):
            model.geom(f"wave_crest_geom_{i}_{j}").rgba[:] = [0.4, 0.7, 0.8, 0.35]
    return model


def reset(model):
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return data


def wave_height(x, time_seconds, waves=True):
    """Prescribed surface height: sinusoidal waves, smoothly introduced."""
    if not waves:
        return np.zeros_like(x, dtype=float) + WATER_LEVEL
    ramp = np.clip(time_seconds / WAVE_RAMP, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    phase = 2 * np.pi * (np.asarray(x) / WAVE_LENGTH - time_seconds / WAVE_PERIOD)
    return WATER_LEVEL + WAVE_AMPLITUDE * ramp * np.sin(phase)


def update_water(model, data, waves=True):
    """Move visual strips and buoys to the sampled water height."""
    strip_ids = [model.body(f"wave_strip_{i}").mocapid[0] for i in range(WAVE_SEGMENTS)]
    strip_pos = data.mocap_pos[strip_ids]
    data.mocap_pos[strip_ids, 2] = wave_height(strip_pos[:, 0], data.time, waves)
    ramp = np.clip(data.time / WAVE_RAMP, 0, 1) if waves else 0
    ramp = ramp * ramp * (3 - 2 * ramp)
    phase = 2 * np.pi * (strip_pos[:, 0] / WAVE_LENGTH - data.time / WAVE_PERIOD)
    slope = WAVE_AMPLITUDE * ramp * (2 * np.pi / WAVE_LENGTH) * np.cos(phase)
    half_angle = -0.5 * np.arctan(slope)
    data.mocap_quat[strip_ids] = np.column_stack(
        (
            np.cos(half_angle),
            np.zeros_like(half_angle),
            np.sin(half_angle),
            np.zeros_like(half_angle),
        )
    )
    crest_ids = [model.body(f"wave_crest_{i}").mocapid[0] for i in range(WAVE_CRESTS)]
    crest_x = (
        0.25 + data.time / WAVE_PERIOD + np.arange(WAVE_CRESTS) - 2
    ) * WAVE_LENGTH
    crest_x = (crest_x + WATER_EXTENT) % (2 * WATER_EXTENT) - WATER_EXTENT
    data.mocap_pos[crest_ids, 0] = crest_x
    # Hide the lines below the surface until the gentle waves have ramped in.
    data.mocap_pos[crest_ids, 2] = (
        wave_height(crest_x, data.time, waves) + 0.002 - 0.1 * (1 - ramp)
    )
    buoy_ids = [
        model.body(f"buoy_body_{i}").mocapid[0] for i in range(len(BUOY_POSITIONS))
    ]
    buoy_pos = data.mocap_pos[buoy_ids]
    data.mocap_pos[buoy_ids, 2] = (
        wave_height(buoy_pos[:, 0], data.time, waves) + BUOY_CENTER_HEIGHT
    )


def fluid_forces(model, data, waves=True):
    """Apply four buoyancy forces and immersion-scaled hull drag."""
    update_water(model, data, waves)
    # mj_step leaves derived positions and velocities at the start of the last
    # step. Refresh them from qpos/qvel before evaluating the external forces;
    # using the stale state adds energy to the buoyancy oscillation.
    mj.mj_forward(model, data)
    data.qfrc_applied[:] = 0
    body_id = model.body("boat").id
    fraction = []
    for i in range(len(PROBES)):
        site_id = model.site(f"float_{i}").id
        point = data.site_xpos[site_id]
        surface = wave_height(point[0], data.time, waves)
        immersed = float(np.clip((surface - point[2]) / HULL_HEIGHT, 0, 1))
        fraction.append(immersed)
        buoyancy = WATER_DENSITY * 9.81 * DISPLACEMENT * immersed / len(PROBES)
        mj.mj_applyFT(
            model,
            data,
            np.array([0.0, 0.0, buoyancy]),
            np.zeros(3),
            point,
            body_id,
            data.qfrc_applied,
        )
    # This approximation uses one body-level drag term scaled by immersion.
    velocity = np.empty(6)
    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
    wet = float(np.mean(fraction))
    drag_force = -wet * (8.0 * velocity[3:] + 6.0 * np.abs(velocity[3:]) * velocity[3:])
    drag_torque = -wet * 0.8 * velocity[:3]
    mj.mj_applyFT(
        model,
        data,
        drag_force,
        drag_torque,
        data.xipos[body_id],
        body_id,
        data.qfrc_applied,
    )
    return wet


def target(t):
    phase = 0.22 * (t + 1.5)
    return np.array([-0.8 * np.cos(phase), 0.8 * np.sin(phase)])


def step(model, data, waves=True):
    fluid_forces(model, data, waves)
    body_id = model.body("boat").id
    rotation = data.xmat[body_id].reshape(3, 3)
    velocity = np.empty(6)
    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
    pos = data.xpos[body_id]
    difference = target(data.time) - pos[:2]
    bearing = np.arctan2(difference[1], difference[0])
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    error = np.arctan2(np.sin(bearing - yaw), np.cos(bearing - yaw))
    forward_velocity = (rotation.T @ velocity[3:])[0]
    forward = np.clip(
        6 * np.linalg.norm(difference) * np.cos(error) - 3 * forward_velocity, -2, 4
    )
    yaw_torque = np.clip(0.7 * error - 0.3 * velocity[2], -0.6, 0.6)
    data.actuator("port").ctrl[0] = np.clip((forward - yaw_torque / 0.10) / 2, -5, 5)
    data.actuator("starboard").ctrl[0] = np.clip(
        (forward + yaw_torque / 0.10) / 2, -5, 5
    )
    mj.mj_step(model, data)


def update_camera(model, data, camera):
    position = data.body("boat").xpos
    camera.lookat[:] = [position[0], position[1], 0.08]


def read_instruments(model, data, waves=True):
    """Ideal GPS and IMU readings; +X is east and +Y is north.

    GPS antenna heave is relative to its starting height in calm water. Wave
    height is the prescribed surface at the antenna's horizontal position.
    """
    mj.mj_forward(model, data)
    position = data.sensor("gps_position").data.copy()
    velocity = data.sensor("gps_velocity").data.copy()
    quat = data.sensor("imu_orientation").data
    matrix = np.empty(9)
    mj.mju_quat2Mat(matrix, quat)
    rotation = matrix.reshape(3, 3)
    roll = np.arctan2(rotation[2, 1], rotation[2, 2])
    pitch = np.arcsin(np.clip(-rotation[2, 0], -1, 1))
    heading = np.degrees(np.arctan2(rotation[0, 0], rotation[1, 0])) % 360
    reference_height = (
        model.qpos0[model.jnt_qposadr[model.joint("boat_free").id] + 2]
        + model.site("gps").pos[2]
    )
    return {
        "position": position,
        "speed": float(np.linalg.norm(velocity[:2])),
        "heading": float(heading),
        "roll": float(np.degrees(roll)),
        "pitch": float(np.degrees(pitch)),
        "gyro": data.sensor("imu_gyro").data.copy(),
        "acceleration": data.sensor("imu_acceleration").data.copy(),
        "heave": float(position[2] - reference_height),
        "wave": float(wave_height(position[0], data.time, waves) - WATER_LEVEL),
    }


def instrument_plot(history):
    """Draw two six-second traces into an RGB image for the viewer overlay."""
    import cv2

    image = np.full((150, 620, 3), (17, 24, 29), dtype=np.uint8)
    text_color = (215, 225, 228)
    grid_color = (55, 74, 80)
    colors = ((255, 166, 87), (94, 204, 230))
    font = cv2.FONT_HERSHEY_SIMPLEX
    samples = np.asarray(history, dtype=float)
    for index, (title, names, limit, columns) in enumerate(
        (
            ("ATTITUDE  /  deg", ("Roll", "Pitch"), 12, (1, 2)),
            ("VERTICAL MOTION  /  cm", ("GPS", "Wave"), 8, (3, 4)),
        )
    ):
        left = index * 310
        x0, x1 = left + 35, left + 297
        y0, y1 = 43, 122
        cv2.putText(
            image, title, (left + 10, 17), font, 0.43, text_color, 1, cv2.LINE_AA
        )
        for line, name in enumerate(names):
            cv2.putText(
                image,
                name,
                (left + 175 + line * 62, 17),
                font,
                0.38,
                colors[line],
                1,
                cv2.LINE_AA,
            )
        for y, label in ((y0, str(limit)), ((y0 + y1) // 2, "0"), (y1, str(-limit))):
            cv2.line(image, (x0, y), (x1, y), grid_color, 1)
            cv2.putText(
                image, label, (left + 4, y + 4), font, 0.34, text_color, 1, cv2.LINE_AA
            )
        cv2.putText(image, "-6 s", (x0, 142), font, 0.34, text_color, 1, cv2.LINE_AA)
        cv2.putText(
            image, "now", (x1 - 22, 142), font, 0.34, text_color, 1, cv2.LINE_AA
        )
        if len(samples) >= 2:
            x = x1 + (samples[:, 0] - samples[-1, 0]) / 6 * (x1 - x0)
            for line, column in enumerate(columns):
                y = (y0 + y1) / 2 - samples[:, column] / limit * (y1 - y0) / 2
                points = np.column_stack(
                    (np.clip(x, x0, x1), np.clip(y, y0, y1))
                ).astype(np.int32)
                cv2.polylines(image, [points], False, colors[line], 2, cv2.LINE_AA)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--calm", action="store_true", help="disable travelling waves")
    parser.add_argument(
        "--no-overlay", action="store_true", help="hide the instruments and plots"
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
            step(model, data, waves=not args.calm)
            if np.any(data.warning.number) or not np.isfinite(data.qpos).all():
                raise RuntimeError("Invalid boat simulation")
        readings = read_instruments(model, data, waves=not args.calm)
        print(
            f"t={data.time:.1f} s, GPS={readings['position'].round(2)} m, "
            f"speed={readings['speed']:.2f} m/s, heading={readings['heading']:.0f} deg"
        )
        return
    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data, show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = CAMERA[0]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = CAMERA[1:]
        history = deque(maxlen=121)
        next_sample = 0.0
        while viewer.is_running() and (
            args.duration is None or data.time < args.duration
        ):
            start = time.monotonic()
            with viewer.lock():
                for _ in range(round(0.016 / model.opt.timestep)):
                    step(model, data, waves=not args.calm)
                update_camera(model, data, viewer.cam)
                if not args.no_overlay and data.time >= next_sample:
                    readings = read_instruments(model, data, waves=not args.calm)
                    now = data.time
                else:
                    readings = None
            if readings is not None:
                history.append(
                    (
                        now,
                        readings["roll"],
                        readings["pitch"],
                        100 * readings["heave"],
                        100 * readings["wave"],
                    )
                )
                position = readings["position"]
                viewer.set_texts(
                    (
                        mj.mjtFontScale.mjFONTSCALE_100,
                        mj.mjtGridPos.mjGRID_TOPLEFT,
                        (
                            f"GPS  E {position[0]:+.2f}  N {position[1]:+.2f} m\n"
                            f"Speed {readings['speed']:.2f} m/s   Heading {round(readings['heading']) % 360:03d} deg\n"
                            f"IMU  Roll {readings['roll']:+.1f}  Pitch {readings['pitch']:+.1f} deg\n"
                            f"Gyro Z {np.degrees(readings['gyro'][2]):+.1f} deg/s   "
                            f"Accel {np.linalg.norm(readings['acceleration']):.1f} m/s^2"
                        ),
                        "",
                    )
                )
                while next_sample <= now:
                    next_sample += 0.05
            if not args.no_overlay:
                viewport = viewer.viewport
                width = min(620, viewport.width - 20)
                if width >= 450 and viewport.height >= 300 and history:
                    import cv2

                    height = round(150 * width / 620)
                    plot = instrument_plot(history)
                    if width != 620:
                        plot = cv2.resize(
                            plot, (width, height), interpolation=cv2.INTER_AREA
                        )
                    left = viewport.left + viewport.width - width - 10
                    viewer.set_images(
                        (mj.MjrRect(left, viewport.bottom + 10, width, height), plot)
                    )
                else:
                    viewer.clear_images()
            viewer.sync()
            time.sleep(max(0, 0.016 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
