"""A sensor-equipped skid-steer rover in an outdoor-style MuJoCo scene.

Run ``python examples/outdoor_rover.py`` to follow the circular track, or
add ``--manual`` to drive with the Actuation sliders. Use ``--headless`` for a
non-graphical run. The sensor API is usable without the viewer; see
OutdoorRover.read_sensors and camera_image.
All sensor values are ideal simulation measurements in SI units.
"""

from __future__ import annotations

import argparse
import time

import mujoco as mj
import numpy as np

WHEELS = ("front_left", "rear_left", "front_right", "rear_right")
LIDAR_RAYS = 180
LIDAR_RANGE = 8.0
TRACK_CENTER = np.array([-3.0, 3.0])
TRACK_RADIUS = 3.0
TERRAIN_HALF_SIZE = 12.0
TERRAIN_RESOLUTION = 241
SECTION_NAMES = ("Easy", "Moderate", "Rough")
SECTION_COLORS = ([0.46, 0.38, 0.25, 1], [0.43, 0.32, 0.21, 1], [0.36, 0.24, 0.17, 1])
SECTION_START = -np.pi / 2
SECTION_LENGTH = 2 * np.pi / 3


def track_section(x, y):
    """Index of the current third of the track, starting at the rover."""
    progress = (
        np.arctan2(y - TRACK_CENTER[1], x - TRACK_CENTER[0]) - SECTION_START
    ) % (2 * np.pi)
    return min(int(progress / SECTION_LENGTH), 2)


def terrain_profile(x, y):
    """Low hills and three smoothly blended levels of track roughness."""
    x, y = np.asarray(x), np.asarray(y)
    dx, dy = x - TRACK_CENTER[0], y - TRACK_CENTER[1]
    radius = np.hypot(dx, dy)
    angle = np.arctan2(dy, dx)
    progress = (angle - SECTION_START) % (2 * np.pi)

    def smoothstep(value):
        value = np.clip(value, 0, 1)
        return value * value * (3 - 2 * value)

    transition = 0.30  # radians on either side of each boundary
    moderate = smoothstep((progress - SECTION_LENGTH + transition) / (2 * transition))
    rough = smoothstep((progress - 2 * SECTION_LENGTH + transition) / (2 * transition))
    finish = smoothstep((2 * np.pi - progress) / transition)
    amplitude = 0.004 + (0.023 * moderate + 0.035 * rough) * finish
    track_mask = np.exp(-(((radius - TRACK_RADIUS) / 0.95) ** 4))
    ripples = 0.75 * np.sin(17 * angle + 3 * (radius - TRACK_RADIUS)) + 0.25 * np.cos(
        11 * angle - 5 * (radius - TRACK_RADIUS)
    )
    hills = 0.025 * np.sin(0.75 * x + 0.4 * y) + 0.020 * np.cos(0.7 * y - 0.3 * x)
    return hills + track_mask * amplitude * ripples


def build_spec() -> mj.MjSpec:
    spec = mj.MjSpec()
    spec.modelname = "outdoor_rover"
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.stat.center[:] = [0, 0, 0]
    spec.stat.extent = 10
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480
    spec.visual.headlight.ambient[:] = [0.55, 0.55, 0.55]
    spec.visual.headlight.diffuse[:] = [0.6, 0.6, 0.6]
    spec.default.geom.friction[:] = [1, 0.015, 0.002]
    spec.default.geom.solref[:] = [0.015, 1]
    spec.add_texture(
        name="ground",
        type=mj.mjtTexture.mjTEXTURE_2D,
        builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.24, 0.32, 0.17],
        rgb2=[0.255, 0.34, 0.18],
        width=256,
        height=256,
    )
    spec.add_material(
        name="grass", textures=["", "ground"], texrepeat=[80, 80], reflectance=0
    )
    world = spec.worldbody
    world.add_light(
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, 0, 5], dir=[-0.3, -0.4, -1]
    )
    coordinates = np.linspace(-TERRAIN_HALF_SIZE, TERRAIN_HALF_SIZE, TERRAIN_RESOLUTION)
    grid_x, grid_y = np.meshgrid(coordinates, coordinates)
    heights = terrain_profile(grid_x, grid_y)
    minimum = float(heights.min())
    height_range = float(heights.max() - minimum)

    def ground_height(x, y):
        return terrain_profile(x, y) - minimum

    spec.add_hfield(
        name="terrain",
        size=[TERRAIN_HALF_SIZE, TERRAIN_HALF_SIZE, height_range, 0.1],
        nrow=TERRAIN_RESOLUTION,
        ncol=TERRAIN_RESOLUTION,
        userdata=heights.ravel().tolist(),
    )
    world.add_geom(
        name="ground",
        type=mj.mjtGeom.mjGEOM_HFIELD,
        hfieldname="terrain",
        material="grass",
    )
    rover = world.add_body(name="rover", pos=[-3, 0, 0.23 + ground_height(-3, 0)])
    rover.add_freejoint(name="base")
    rover.add_geom(
        name="chassis",
        type=mj.mjtGeom.mjGEOM_BOX,
        size=[0.32, 0.22, 0.085],
        mass=12,
        rgba=[0.14, 0.35, 0.42, 1],
        group=1,
    )
    rover.add_geom(
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0.08, 0, 0.1],
        size=[0.18, 0.17, 0.035],
        mass=1,
        rgba=[0.22, 0.48, 0.5, 1],
        group=1,
    )
    rover.add_geom(
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0.31, 0, 0.03],
        size=[0.02, 0.18, 0.035],
        mass=0.2,
        rgba=[0.9, 0.65, 0.12, 1],
        group=1,
    )
    rover.add_site(
        name="imu", pos=[0, 0, 0.1], size=[0.012, 0.005, 0.005], rgba=[1, 0.8, 0.1, 1]
    )
    rover.add_site(
        name="lidar",
        pos=[0, 0, 0.22],
        size=[0.025, 0.005, 0.005],
        rgba=[0.8, 0.1, 0.1, 1],
    )
    rover.add_geom(
        name="lidar_housing",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, 0.19],
        size=[0.055, 0.025, 0],
        mass=0.2,
        rgba=[0.1, 0.1, 0.12, 1],
        group=1,
    )
    rover.add_camera(
        name="front_camera", pos=[0.30, 0, 0.13], xyaxes=[0, -1, 0, 0, 0, 1], fovy=75
    )
    for name, sensor_type in (
        ("position", mj.mjtSensor.mjSENS_FRAMEPOS),
        ("orientation", mj.mjtSensor.mjSENS_FRAMEQUAT),
        ("velocity_body", mj.mjtSensor.mjSENS_VELOCIMETER),
        ("angular_velocity_body", mj.mjtSensor.mjSENS_GYRO),
        ("specific_force_body", mj.mjtSensor.mjSENS_ACCELEROMETER),
    ):
        spec.add_sensor(
            name=name, type=sensor_type, objtype=mj.mjtObj.mjOBJ_SITE, objname="imu"
        )
    # Three differently colored meshes follow the same physical height field.
    # The tessellated road is visual only; all wheel contact uses the terrain.
    segments, rings = 96, 19
    stride = segments + 1
    layer = rings * stride
    for section, color in enumerate(SECTION_COLORS):
        vertices: list[float] = []
        for offset in (0.006, 0.012):
            for radius in np.linspace(TRACK_RADIUS - 0.68, TRACK_RADIUS + 0.68, rings):
                for i in range(stride):
                    angle = SECTION_START + (section + i / segments) * SECTION_LENGTH
                    x, y = TRACK_CENTER + radius * np.array(
                        [np.cos(angle), np.sin(angle)]
                    )
                    vertices.extend((x, y, ground_height(x, y) + offset))
        faces: list[int] = []
        for ring in range(rings - 1):
            for i in range(segments):
                a, b = ring * stride + i, ring * stride + i + 1
                c, d = a + stride, b + stride
                faces.extend(
                    (
                        a,
                        d,
                        c,
                        a,
                        b,
                        d,
                        a + layer,
                        c + layer,
                        d + layer,
                        a + layer,
                        d + layer,
                        b + layer,
                    )
                )
        for ring in (0, rings - 1):
            for i in range(segments):
                a, b = ring * stride + i, ring * stride + i + 1
                if ring == 0:
                    faces.extend((a, a + layer, b + layer, a, b + layer, b))
                else:
                    faces.extend((a, b, b + layer, a, b + layer, a + layer))
        for ring in range(rings - 1):
            for i in (0, segments):
                a, b = ring * stride + i, (ring + 1) * stride + i
                if i == 0:
                    faces.extend((a, b, b + layer, a, b + layer, a + layer))
                else:
                    faces.extend((a, a + layer, b + layer, a, b + layer, b))
        mesh_name = f"dirt_track_mesh_{section}"
        spec.add_mesh(name=mesh_name, uservert=vertices, userface=faces)
        world.add_geom(
            name=f"dirt_track_{section}",
            type=mj.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            rgba=color,
            contype=0,
            conaffinity=0,
            group=2,
        )

    # Colored markers announce the start of each section, without blocking lidar.
    for section, color in enumerate(
        ((0.26, 0.75, 0.35, 1), (0.95, 0.69, 0.17, 1), (0.9, 0.26, 0.16, 1))
    ):
        angle = SECTION_START + section * SECTION_LENGTH
        x, y = TRACK_CENTER + (TRACK_RADIUS + 0.83) * np.array(
            [np.cos(angle), np.sin(angle)]
        )
        z = ground_height(x, y)
        world.add_geom(
            name=f"section_post_{section}",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[x, y, z, x, y, z + 0.38],
            size=[0.012, 0, 0],
            rgba=[0.8, 0.8, 0.75, 1],
            contype=0,
            conaffinity=0,
            group=2,
        )
        world.add_geom(
            name=f"section_marker_{section}",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            pos=[x, y, z + 0.38],
            size=[0.045, 0, 0],
            rgba=color,
            contype=0,
            conaffinity=0,
            group=2,
        )
    # Repeatable visual gravel and worn patches on the uneven road.
    rng = np.random.default_rng(104)
    for i in range(160):
        angle = rng.uniform(0, 2 * np.pi)
        radius = TRACK_RADIUS + rng.uniform(-0.56, 0.56)
        x, y = TRACK_CENTER + radius * np.array([np.cos(angle), np.sin(angle)])
        length, width = rng.uniform(0.025, 0.13), rng.uniform(0.012, 0.045)
        shade = rng.uniform(0.27, 0.48)
        world.add_geom(
            name=f"gravel_{i}",
            type=mj.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[x, y, ground_height(x, y) + 0.01],
            size=[length, width, 0.002],
            euler=[0.0, 0.0, angle],
            rgba=[shade, shade * 0.75, shade * 0.54, 1.0],
            contype=0,
            conaffinity=0,
            group=2,
        )
    # Short grass tufts, scattered stones and shrubs frame both verges.
    for i in range(900):
        angle = rng.uniform(0, 2 * np.pi)
        radius = float(rng.choice([rng.uniform(1.0, 2.22), rng.uniform(3.85, 5.3)]))
        x, y = TRACK_CENTER + radius * np.array([np.cos(angle), np.sin(angle)])
        height = rng.uniform(0.06, 0.22)
        color = rng.choice(
            ((0.23, 0.38, 0.12, 1), (0.34, 0.43, 0.15, 1), (0.41, 0.42, 0.19, 1))
        )
        world.add_geom(
            name=f"grass_{i}",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[
                x,
                y,
                ground_height(x, y) + 0.01,
                x + rng.uniform(-0.035, 0.035),
                y + rng.uniform(-0.035, 0.035),
                ground_height(x, y) + height,
            ],
            size=[rng.uniform(0.007, 0.014), 0, 0],
            rgba=color,
            contype=0,
            conaffinity=0,
            group=2,
        )
    for i in range(36):
        angle = rng.uniform(0, 2 * np.pi)
        radius = float(rng.choice([rng.uniform(0.7, 2.15), rng.uniform(3.95, 5.1)]))
        x, y = TRACK_CENTER + radius * np.array([np.cos(angle), np.sin(angle)])
        rock = rng.uniform(0.045, 0.13)
        world.add_geom(
            name=f"verge_stone_{i}",
            type=mj.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[x, y, ground_height(x, y) + rock * 0.35],
            size=[rock * 1.3, rock, rock * 0.55],
            rgba=[0.42, 0.41, 0.35, 1.0],
            contype=0,
            conaffinity=0,
            group=2,
        )
    for i in range(14):
        angle = 2 * np.pi * (i + 0.3) / 14
        radius = float(rng.choice([rng.uniform(1.1, 2.0), rng.uniform(4.1, 4.8)]))
        x, y = TRACK_CENTER + radius * np.array([np.cos(angle), np.sin(angle)])
        size = rng.uniform(0.13, 0.25)
        world.add_geom(
            name=f"shrub_{i}",
            type=mj.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[x, y, ground_height(x, y) + size * 0.65],
            size=[size * 1.25, size, size * 0.75],
            rgba=[0.18, 0.34, 0.12, 1.0],
            contype=0,
            conaffinity=0,
            group=2,
        )
    # Place a broken, varied tree line in two bands around the entire track.
    # Trunks are collidable and sensed by lidar. Branch and leaf volumes are
    # visual, so foliage never silently blocks the track or lidar scans.
    for i in range(64):
        angle = 2 * np.pi * (i + rng.uniform(-0.3, 0.3)) / 64
        radius = rng.uniform(4.65, 6.3) if i % 2 == 0 else rng.uniform(6.3, 8.1)
        x, y = TRACK_CENTER + radius * np.array([np.cos(angle), np.sin(angle)])
        height = rng.uniform(1.25, 2.5)
        trunk_radius = rng.uniform(0.07, 0.13)
        world.add_geom(
            name=f"forest_trunk_{i}",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[x, y, ground_height(x, y) + height * 0.36],
            size=[trunk_radius, height * 0.36, 0],
            rgba=[0.29, 0.2, 0.12, 1.0],
        )
        # Several offset, overlapping leaf clusters make irregular crowns.
        green = rng.uniform(0.19, 0.33)
        color = [green * 0.58, green, green * 0.42, 1]
        crown = rng.uniform(0.36, 0.56)
        for j in range(4):
            theta = 2 * np.pi * j / 4 + rng.uniform(-0.25, 0.25)
            offset = crown * (0.28 if j < 3 else 0.05)
            z = ground_height(x, y) + height * (0.72 + 0.10 * (j % 2))
            world.add_geom(
                name=f"forest_crown_{i}_{j}",
                type=mj.mjtGeom.mjGEOM_ELLIPSOID,
                pos=[x + offset * np.cos(theta), y + offset * np.sin(theta), z],
                size=[crown, crown * 0.8, crown * rng.uniform(0.65, 1.05)],
                rgba=color,
                contype=0,
                conaffinity=0,
                group=2,
            )

    # Low banks, logs, and wildflowers give the verges varied silhouettes.
    for i in range(42):
        angle = 2 * np.pi * (i + rng.uniform(-0.25, 0.25)) / 42
        radius = rng.uniform(4.1, 6.2) if i % 3 else rng.uniform(0.8, 2.05)
        x, y = TRACK_CENTER + radius * np.array([np.cos(angle), np.sin(angle)])
        length = rng.uniform(0.14, 0.38)
        world.add_geom(
            name=f"verge_mound_{i}",
            type=mj.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[x, y, ground_height(x, y) - 0.025],
            size=[length, length * 0.7, rng.uniform(0.06, 0.12)],
            rgba=[0.25, 0.34, 0.16, 1.0],
            contype=0,
            conaffinity=0,
            group=2,
        )
    for i in range(12):
        angle = 2 * np.pi * (i + 0.5) / 12
        radius = rng.uniform(4.2, 5.0)
        x, y = TRACK_CENTER + radius * np.array([np.cos(angle), np.sin(angle)])
        length = rng.uniform(0.28, 0.5)
        dx, dy = length * np.cos(angle + 0.6), length * np.sin(angle + 0.6)
        world.add_geom(
            name=f"fallen_branch_{i}",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[
                x - dx,
                y - dy,
                ground_height(x - dx, y - dy) + 0.06,
                x + dx,
                y + dy,
                ground_height(x + dx, y + dy) + 0.07,
            ],
            size=[0.045, 0, 0],
            rgba=[0.3, 0.21, 0.13, 1.0],
            contype=0,
            conaffinity=0,
            group=2,
        )
    for i in range(200):
        angle = rng.uniform(0, 2 * np.pi)
        radius = float(rng.choice([rng.uniform(0.7, 2.18), rng.uniform(3.9, 6.1)]))
        x, y = TRACK_CENTER + radius * np.array([np.cos(angle), np.sin(angle)])
        height = rng.uniform(0.06, 0.16)
        color = rng.choice(
            ((0.93, 0.77, 0.28, 1), (0.93, 0.88, 0.75, 1), (0.73, 0.43, 0.59, 1))
        )
        world.add_geom(
            name=f"flower_{i}",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            pos=[x, y, ground_height(x, y) + height],
            size=[0.018, 0, 0],
            rgba=color,
            contype=0,
            conaffinity=0,
            group=2,
        )
    # Trunks collide and are visible to the lidar; foliage is visual only.
    for i, (x, y, tree_height) in enumerate(
        (
            (-1, 2, 1.5),
            (1.5, 2.6, 1.8),
            (4, 2.1, 1.6),
            (-1.8, -2.4, 1.5),
            (1.0, -2.6, 1.7),
            (4.2, -2.5, 1.7),
            (6.0, 0.5, 1.6),
        )
    ):
        world.add_geom(
            name=f"trunk_{i}",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[x, y, ground_height(x, y) + tree_height / 2],
            size=[0.16, tree_height / 2, 0],
            rgba=[0.35, 0.22, 0.12, 1.0],
        )
        world.add_geom(
            name=f"foliage_{i}",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            pos=[x, y, ground_height(x, y) + tree_height],
            size=[0.65, 0, 0],
            rgba=[0.16, 0.34, 0.13, 1.0],
            contype=0,
            conaffinity=0,
            group=2,
        )
    for i, (x, y, r) in enumerate(
        ((-2.3, 2.3, 0.25), (2.5, -1.2, 0.3), (5, 1.0, 0.25), (-6.8, -1.1, 0.2))
    ):
        world.add_geom(
            name=f"rock_{i}",
            type=mj.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[x, y, ground_height(x, y) + r * 0.6],
            size=[r * 1.3, r, r * 0.6],
            rgba=[0.45, 0.43, 0.38, 1.0],
        )
    for name, x, y in (
        (WHEELS[0], 0.22, 0.25),
        (WHEELS[1], -0.22, 0.25),
        (WHEELS[2], 0.22, -0.25),
        (WHEELS[3], -0.22, -0.25),
    ):
        body = rover.add_body(name=name, pos=[x, y, -0.06])
        body.add_joint(
            name=f"{name}_joint",
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[0.0, 1.0, 0.0],
            damping=[0.06, 0, 0],
            armature=0.01,
        )
        body.add_geom(
            name=f"{name}_wheel",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.17, 0.045, 0],
            euler=[1.57079632679, 0.0, 0.0],
            mass=1.0,
            rgba=[0.08, 0.09, 0.1, 1.0],
            group=1,
        )
        actuator = spec.add_actuator(
            name=f"{name}_speed",
            trntype=mj.mjtTrn.mjTRN_JOINT,
            target=f"{name}_joint",
            ctrllimited=True,
            ctrlrange=[-8, 8],
            forcelimited=True,
            forcerange=[-12, 12],
        )
        actuator.set_to_velocity(3)
        for suffix, sensor_type in (
            ("angle", mj.mjtSensor.mjSENS_JOINTPOS),
            ("velocity", mj.mjtSensor.mjSENS_JOINTVEL),
        ):
            spec.add_sensor(
                name=f"{name}_{suffix}",
                type=sensor_type,
                objtype=mj.mjtObj.mjOBJ_JOINT,
                objname=f"{name}_joint",
            )
    return spec


def build_model() -> mj.MjModel:
    return build_spec().compile()


class OutdoorRover:
    def __init__(self):
        self.model = build_model()
        self.data = mj.MjData(self.model)
        self.lidar_angles = np.linspace(-np.pi, np.pi, LIDAR_RAYS, endpoint=False)
        self.lidar_site = self.model.site("lidar").id
        mj.mj_forward(self.model, self.data)

    def command(self, left, right):
        """Set left/right wheel angular speeds in rad/s (positive drives forward)."""
        if not np.isfinite([left, right]).all():
            raise ValueError("Wheel speeds must be finite")
        self.data.ctrl[:] = np.clip([left, left, right, right], -8, 8)

    def step(self, count=1):
        mj.mj_step(self.model, self.data, nstep=count)
        mj.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or np.any(self.data.warning.number):
            raise RuntimeError(
                "Simulation produced a non-finite state or MuJoCo warning"
            )

    def lidar(self):
        """Return planar ranges in metres, infinity for no hit within 8 m.

        Rays originate at the lidar site and rotate with the robot. Angles are
        measured in the lidar XY plane from local +X toward +Y. Geometry group 0
        is the environment; group 1 is the rover and group 2 is visual foliage.
        """
        rotation = self.data.site_xmat[self.lidar_site].reshape(3, 3)
        origin = self.data.site_xpos[self.lidar_site]
        groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        ranges = np.full(LIDAR_RAYS, np.inf)
        for i, angle in enumerate(self.lidar_angles):
            direction = rotation @ np.array([np.cos(angle), np.sin(angle), 0.0])
            distance = mj.mj_ray(
                self.model, self.data, origin, direction, groups, True, -1, None
            )
            if 0 <= distance <= LIDAR_RANGE:
                ranges[i] = distance
        return ranges

    def read_sensors(self):
        """Return ideal, time-aligned measurements; orientation uses w,x,y,z.

        Position is world-frame ground truth at the IMU, not GPS. Velocity,
        gyro and specific force are expressed in the IMU frame. Wheel angles
        are unwrapped radians. Lidar returns infinity for missing returns.
        """
        data = self.data
        result = {
            name: data.sensor(name).data.copy()
            for name in (
                "position",
                "orientation",
                "velocity_body",
                "angular_velocity_body",
                "specific_force_body",
            )
        }
        result.update(
            time=float(data.time),
            wheel_angles=np.array([data.sensor(f"{n}_angle").data[0] for n in WHEELS]),
            wheel_velocities=np.array(
                [data.sensor(f"{n}_velocity").data[0] for n in WHEELS]
            ),
            lidar_angles=self.lidar_angles.copy(),
            lidar_ranges=self.lidar(),
        )
        return result

    def camera_image(self, renderer):
        """Return an RGB image from the front camera using a caller-owned renderer."""
        renderer.update_scene(self.data, camera="front_camera")
        return renderer.render().copy()


def follow_track(sim):
    """Steer toward a point ahead on the ring using ground-truth pose."""
    position = sim.data.xpos[sim.model.body("rover").id, :2]
    rotation = sim.data.xmat[sim.model.body("rover").id].reshape(3, 3)
    angle = np.arctan2(*(position - TRACK_CENTER)[::-1])
    target = TRACK_CENTER + TRACK_RADIUS * np.array(
        [np.cos(angle + 0.32), np.sin(angle + 0.32)]
    )
    heading = np.arctan2(rotation[1, 0], rotation[0, 0])
    desired = np.arctan2(target[1] - position[1], target[0] - position[0])
    error = np.arctan2(np.sin(desired - heading), np.cos(desired - heading))
    turn = np.clip(7.0 * error + 1.5, -5.0, 5.0)
    sim.command(3.2 - turn, 3.2 + turn)


def lidar_image(angles, ranges, size=240):
    """Render current lidar returns in robot coordinates (+X is up)."""
    import cv2

    image = np.full((size, size, 3), (20, 28, 38), dtype=np.uint8)
    center = (size // 2, size // 2)
    radius = size // 2 - 16
    for fraction in (0.25, 0.5, 0.75, 1.0):
        cv2.circle(image, center, int(radius * fraction), (67, 82, 95), 1, cv2.LINE_AA)
    cv2.line(
        image,
        (center[0], center[1] - radius),
        (center[0], center[1] + radius),
        (67, 82, 95),
        1,
    )
    cv2.line(
        image,
        (center[0] - radius, center[1]),
        (center[0] + radius, center[1]),
        (67, 82, 95),
        1,
    )
    for angle, distance in zip(angles, ranges):
        if np.isfinite(distance):
            x = int(center[0] - radius * distance / LIDAR_RANGE * np.sin(angle))
            y = int(center[1] - radius * distance / LIDAR_RANGE * np.cos(angle))
            cv2.circle(image, (x, y), 2, (89, 228, 255), -1, cv2.LINE_AA)
    cv2.arrowedLine(
        image,
        (center[0], center[1] + 6),
        (center[0], center[1] - 12),
        (100, 245, 130),
        2,
        tipLength=0.45,
    )
    cv2.putText(
        image,
        "LIDAR  8 m",
        (8, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--duration",
        type=float,
        help="Optional simulation duration in seconds; default 10 in headless mode",
    )
    parser.add_argument(
        "--manual", action="store_true", help="Control wheels using the viewer sliders"
    )
    parser.add_argument(
        "--auto", action="store_true", help="Follow the circular track (default)"
    )
    args = parser.parse_args()
    if args.duration is not None and (
        not np.isfinite(args.duration) or args.duration <= 0
    ):
        parser.error("--duration must be finite and positive")
    if args.auto and args.manual:
        parser.error("--auto and --manual are mutually exclusive")
    sim = OutdoorRover()

    def advance(n):
        if not args.manual:
            follow_track(sim)
        sim.step(n)

    if args.headless:
        steps = int(np.ceil((args.duration or 10) / sim.model.opt.timestep))
        while steps:
            n = min(10, steps)
            advance(n)
            steps -= n
        s = sim.read_sensors()
        hits = s["lidar_ranges"][np.isfinite(s["lidar_ranges"])]
        section = SECTION_NAMES[track_section(*s["position"][:2])]
        print(
            f"time={s['time']:.2f}s position={s['position'].round(3)} m "
            f"section={section} lidar_hits={len(hits)}/{LIDAR_RAYS}"
        )
        return
    # Locally generated MuJoCo stubs omit the Python viewer module.
    from mujoco import viewer as mj_viewer  # ty: ignore[missing-module-member]

    print("Following the circular track. Use --manual for wheel-speed slider control.")
    with (
        mj.Renderer(sim.model, height=180, width=240) as renderer,
        mj_viewer.launch_passive(sim.model, sim.data, show_right_ui=True) as viewer,
    ):
        viewer.cam.lookat[:] = [-3, 3, 0]
        viewer.cam.distance = 7
        viewer.cam.azimuth = 130
        viewer.cam.elevation = -35
        next_update = 0.0
        while viewer.is_running() and (
            args.duration is None or sim.data.time < args.duration
        ):
            start = time.monotonic()
            with viewer.lock():
                advance(10)
                if sim.data.time >= next_update:
                    s = sim.read_sensors()
                    image = sim.camera_image(renderer)
                    next_update = sim.data.time + 0.1
                else:
                    s = image = None
            if s is not None:
                hits = s["lidar_ranges"][np.isfinite(s["lidar_ranges"])]
                distance = f"{hits.min():.2f} m" if len(hits) else "none"
                section = SECTION_NAMES[track_section(*s["position"][:2])]
                viewer.set_texts(
                    (
                        mj.mjtFontScale.mjFONTSCALE_100,
                        mj.mjtGridPos.mjGRID_TOPLEFT,
                        (
                            f"t={s['time']:.1f} s  |  speed={s['velocity_body'][0]:.2f} m/s  |  nearest lidar={distance}\n"
                            f"{'Manual slider control' if args.manual else 'Following circular track'}  |  Terrain: {section}\n"
                            "Section markers: green easy  |  yellow moderate  |  red rough"
                        ),
                        "",
                    )
                )
                viewport = viewer.viewport
                scan = lidar_image(s["lidar_angles"], s["lidar_ranges"])
                viewer.set_images(
                    [
                        (
                            mj.MjrRect(
                                viewport.left + 10, viewport.bottom + 10, 240, 180
                            ),
                            image,
                        ),
                        (
                            mj.MjrRect(
                                viewport.left + 260, viewport.bottom + 10, 240, 240
                            ),
                            scan,
                        ),
                    ]
                )
            viewer.sync()
            time.sleep(max(0, 0.02 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
