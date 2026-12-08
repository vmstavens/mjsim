"""Excavator with joint-controlled slew and three hydraulic slider-cranks.

Use the viewer's Actuation panel to operate the slew, boom, stick and bucket.
The terrain and linkage are illustrative rather than a calibrated machine.
"""

import mujoco as mj
from physics.palette import apply_palette


def build_scene() -> mj.MjSpec:
    """Build the excavator linkage and its hydraulic slider-crank actuators."""
    spec = mj.MjSpec()
    spec.modelname = "earth-digger"
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.visual.scale.slidercrank = 0.08
    spec.visual.rgba.slidercrank[:] = [0.16, 0.31, 0.72, 1]
    spec.visual.rgba.crankbroken[:] = [0.7, 0.1, 0.1, 1]
    spec.visual.global_.azimuth, spec.visual.global_.elevation = 135, -25
    default = spec.default
    default.geom.density = 350
    default.geom.friction[:] = [1.1, 0.03, 0.003]
    default.geom.solref[:] = [0.012, 1]
    default.geom.solimp[:3] = [0.9, 0.95, 0.001]
    default.geom.contype = default.geom.conaffinity = 0
    default.joint.damping[:] = [3, 0, 0]
    default.joint.armature = 0.03
    default.joint.frictionloss = 0.15
    world = spec.worldbody
    world.add_light(pos=[0, -1.6, 2.2], dir=[0, 1, -1])
    world.add_camera(
        name="overview", pos=[0.15, -2.2, 0.8], xyaxes=[1, 0, 0, 0, 0.35, 0.94]
    )

    def geom(body, name, kind, pos, size, rgba, *, mass=None, contact=False):
        return body.add_geom(
            name=name,
            type=kind,
            pos=pos,
            size=size,
            rgba=rgba,
            mass=mass,
            contype=int(contact),
            conaffinity=int(contact),
        )

    plane, box, ellipsoid = (
        mj.mjtGeom.mjGEOM_PLANE,
        mj.mjtGeom.mjGEOM_BOX,
        mj.mjtGeom.mjGEOM_ELLIPSOID,
    )
    geom(
        world,
        "ground",
        plane,
        [0, 0, 0],
        [1.8, 1.2, 0.02],
        [0.34, 0.27, 0.18, 1],
        contact=True,
    )
    geom(
        world,
        "trench",
        box,
        [0.55, 0, -0.02],
        [0.28, 0.28, 0.018],
        [0.17, 0.12, 0.08, 1],
        contact=True,
    )
    geom(
        world,
        "spoil_pile_1",
        ellipsoid,
        [0.18, -0.35, 0.045],
        [0.22, 0.11, 0.055],
        [0.46, 0.34, 0.20, 1],
        contact=True,
    )
    geom(
        world,
        "spoil_pile_2",
        ellipsoid,
        [0.55, 0.31, 0.035],
        [0.17, 0.09, 0.045],
        [0.41, 0.29, 0.17, 1],
        contact=True,
    )
    base = world.add_body(name="undercarriage", pos=[-0.42, 0, 0.075])
    for name, pos, size, mass, color in (
        ("left_track", [0, -0.13, 0], [0.31, 0.045, 0.045], 2.2, [0.07, 0.07, 0.07, 1]),
        ("right_track", [0, 0.13, 0], [0.31, 0.045, 0.045], 2.2, [0.07, 0.07, 0.07, 1]),
        ("track_frame", [0, 0, 0.035], [0.24, 0.16, 0.035], 1.4, [0.18, 0.19, 0.20, 1]),
    ):
        geom(base, name, box, pos, size, color, mass=mass)
    house = base.add_body(name="house", pos=[0.02, 0, 0.095])
    house.add_joint(
        name="slew",
        type=mj.mjtJoint.mjJNT_HINGE,
        axis=[0, 0, 1],
        range=[-0.9, 0.9],
        damping=[8],
        armature=0.08,
        frictionloss=0.8,
    )
    for name, kind, pos, size, mass, color in (
        (
            "turntable",
            mj.mjtGeom.mjGEOM_CYLINDER,
            [0, 0, 0],
            [0.15, 0.035, 0],
            2,
            [0.13, 0.14, 0.15, 1],
        ),
        (
            "cab",
            box,
            [-0.055, 0.045, 0.105],
            [0.085, 0.085, 0.085],
            0.7,
            [0.95, 0.67, 0.14, 1],
        ),
        (
            "cab_window",
            box,
            [-0.09, 0.048, 0.13],
            [0.007, 0.087, 0.038],
            None,
            [0.15, 0.28, 0.36, 0.75],
        ),
        (
            "counterweight",
            box,
            [-0.16, 0, 0.07],
            [0.075, 0.13, 0.065],
            3.5,
            [0.13, 0.13, 0.14, 1],
        ),
        (
            "engine_cover",
            box,
            [0.02, -0.02, 0.075],
            [0.12, 0.11, 0.055],
            1.4,
            [0.88, 0.55, 0.10, 1],
        ),
    ):
        geom(house, name, kind, pos, size, color, mass=mass)

    def cylinder_site(body, name, pos, axis):
        body.add_site(
            name=name,
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.012, 0.045, 0.005],
            rgba=[0.88, 0.91, 0.96, 1],
            pos=pos,
            zaxis=axis,
        )

    def rod_site(body, name, pos):
        body.add_site(
            name=name, size=[0.016, 0.005, 0.005], rgba=[0.06, 0.14, 0.30, 1], pos=pos
        )

    def joint(body, name, limits, damping, armature, friction):
        body.add_joint(
            name=name,
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[0, 1, 0],
            range=limits,
            damping=[damping],
            armature=armature,
            frictionloss=friction,
        )
        body.add_geom(
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.014, 0, 0],
            fromto=[0, -0.07, 0, 0, 0.07, 0],
            mass=0.06,
            rgba=[0.07, 0.07, 0.08, 1],
        )

    cylinder_site(house, "boom_cylinder_base", [-0.07, 0, 0.03], [1, 0, 0.35])
    boom = house.add_body(name="boom", pos=[0.10, 0, 0.11])
    joint(boom, "boom_hinge", [-0.95, 0.65], 5, 0.05, 0.25)
    for side, y in (("left", -0.035), ("right", 0.035)):
        boom.add_geom(
            name=f"boom_{side}",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            size=[0.026, 0, 0],
            fromto=[0, y, 0, 0.52, y, 0.22],
            mass=1.3,
            rgba=[0.93, 0.62, 0.12, 1],
        )
    rod_site(boom, "boom_cylinder_rod", [0.24, 0, 0.005])
    cylinder_site(boom, "stick_cylinder_base", [0.19, 0, 0.17], [0.8, 0, 0.45])
    stick = boom.add_body(name="stick", pos=[0.52, 0, 0.22])
    joint(stick, "stick_hinge", [-1.55, 0.45], 4, 0.04, 0.2)
    stick.add_geom(
        name="stick_link",
        type=mj.mjtGeom.mjGEOM_CAPSULE,
        size=[0.026, 0, 0],
        fromto=[0, 0, 0, 0.42, 0, -0.30],
        mass=1.5,
        rgba=[0.88, 0.54, 0.08, 1],
    )
    rod_site(stick, "stick_cylinder_rod", [0.18, 0, -0.075])
    cylinder_site(stick, "bucket_cylinder_base", [0.22, 0, -0.08], [0.5, 0, 1])
    bucket = stick.add_body(name="bucket", pos=[0.42, 0, -0.30])
    joint(bucket, "bucket_hinge", [-1.45, 0.65], 2.5, 0.02, 0.12)
    rod_site(bucket, "bucket_cylinder_rod", [-0.055, 0, 0.06])
    for name, pos, size, mass, gray in (
        ("bucket_back", [0.025, 0, -0.018], [0.065, 0.105, 0.018], 0.22, 0.17),
        ("bucket_lip", [0.105, 0, -0.065], [0.045, 0.11, 0.014], 0.18, 0.11),
        (
            "bucket_left_side",
            [0.047, -0.108, -0.035],
            [0.065, 0.010, 0.048],
            0.08,
            0.14,
        ),
        (
            "bucket_right_side",
            [0.047, 0.108, -0.035],
            [0.065, 0.010, 0.048],
            0.08,
            0.14,
        ),
        ("tooth_1", [0.155, -0.065, -0.082], [0.023, 0.013, 0.011], 0.025, 0.06),
        ("tooth_2", [0.158, 0, -0.083], [0.025, 0.013, 0.011], 0.025, 0.06),
        ("tooth_3", [0.155, 0.065, -0.082], [0.023, 0.013, 0.011], 0.025, 0.06),
    ):
        geom(
            bucket, name, box, pos, size, [gray, gray, gray, 1], mass=mass, contact=True
        )
    slew = spec.add_actuator(
        name="slew_position",
        target="slew",
        trntype=mj.mjtTrn.mjTRN_JOINT,
        ctrlrange=[-0.75, 0.75],
        forcerange=[-350, 350],
        forcelimited=1,
    )
    slew.set_to_position(kp=160, kv=35)
    for name, crank, slider, length, limits in (
        ("boom_lift", "boom_cylinder_base", "boom_cylinder_rod", 0.20, [-0.22, 0.13]),
        ("stick_curl", "stick_cylinder_rod", "stick_cylinder_base", 0.18, [0.28, 0.50]),
        (
            "bucket_curl",
            "bucket_cylinder_rod",
            "bucket_cylinder_base",
            0.12,
            [-0.18, -0.04],
        ),
    ):
        actuator = spec.add_actuator(
            name=name,
            trntype=mj.mjtTrn.mjTRN_SLIDERCRANK,
            target=crank,
            slidersite=slider,
            cranklength=length,
            ctrlrange=limits,
            forcerange=[-16000, 16000],
            forcelimited=1,
        )
        actuator.set_to_position(kp=8000, kv=500)
    return spec


class Sim:
    def __init__(self):
        self._model, self._data = self._init()

    def _init(self) -> tuple[mj.MjModel, mj.MjData]:

        scene = build_scene()

        m = scene.compile()
        apply_palette(m, ("boom", "stick_link", "cab", "engine_cover"))
        d = mj.MjData(m)

        d.qpos[m.joint("slew").qposadr[0]] = 0.0
        d.qpos[m.joint("boom_hinge").qposadr[0]] = 0.15
        d.qpos[m.joint("stick_hinge").qposadr[0]] = -0.95
        d.qpos[m.joint("bucket_hinge").qposadr[0]] = -0.55
        mj.mj_forward(m, d)
        d.ctrl[m.actuator("slew_position").id] = d.qpos[m.joint("slew").qposadr[0]]
        d.ctrl[m.actuator("boom_lift").id] = d.actuator_length[
            m.actuator("boom_lift").id
        ]
        d.ctrl[m.actuator("stick_curl").id] = d.actuator_length[
            m.actuator("stick_curl").id
        ]
        d.ctrl[m.actuator("bucket_curl").id] = d.actuator_length[
            m.actuator("bucket_curl").id
        ]

        return m, d

    @property
    def model(self):
        return self._model

    @property
    def data(self):
        return self._data


if __name__ == "__main__":
    print("Use the Actuation panel to move the slew, boom, stick, and bucket.")
    import mujoco.viewer

    sim = Sim()
    mujoco.viewer.launch(sim.model, sim.data)
