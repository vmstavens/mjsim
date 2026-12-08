"""Two position-controlled arms: immediate feedback vs delayed sensing and actuation.

The pale arm has immediate feedback. The orange arm has 80 ms sensor and
80 ms actuator delay. Both follow the same changing target using the same
controller. The terminal prints actual angles and the delayed reading.
"""

import mujoco as mj
import numpy as np
from feature_preview import BLUE, LivePlot, run
from physics.palette import FLAME, OFF_WHITE, apply_palette


def build_model():
    spec = mj.MjSpec()
    spec.option.timestep = 0.002
    spec.option.gravity = [0, 0, 0]
    spec.stat.center = [0, 0, 0.3]
    spec.stat.extent = 1.0
    spec.worldbody.add_light(pos=[0, -1, 2])
    for name, x in (("immediate", -0.35), ("delayed", 0.35)):
        body = spec.worldbody.add_body(name=name, pos=[x, 0, 0.3])
        body.add_joint(
            name=name,
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[0, 1, 0],
            damping=[0.03, 0, 0],
        )
        body.add_geom(
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0, 0, 0, 0, 0, 0.28],
            size=[0.025, 0, 0],
            mass=0.25,
            rgba=FLAME if name == "delayed" else [0.8, 0.8, 0.8, 1],
        )
        delay = 0.08 if name == "delayed" else 0
        spec.add_sensor(
            name=name,
            type=mj.mjtSensor.mjSENS_JOINTPOS,
            objtype=mj.mjtObj.mjOBJ_JOINT,
            objname=name,
            nsample=128 if delay else 0,
            delay=delay,
        )
        actuator = spec.add_actuator(
            name=name,
            trntype=mj.mjtTrn.mjTRN_JOINT,
            target=name,
            nsample=128 if delay else 0,
            delay=delay,
            ctrllimited=True,
            ctrlrange=[-2, 2],
        )
        actuator.set_to_motor()
    model = spec.compile()
    apply_palette(model, ("delayed",))
    return model


def target_angle(time):
    return 0.6 if np.sin(2 * np.pi * 0.35 * time) >= 0 else -0.6


def step(model, data):
    target = target_angle(data.time)
    for name in ("immediate", "delayed"):
        # The velocity term uses ground truth to isolate position and command delay.
        angle = data.sensor(name).data[0]
        speed = data.joint(name).qvel[0]
        data.actuator(name).ctrl[0] = 0.8 * (target - angle) - 0.12 * speed
    mj.mj_step(model, data)


def report(model, data):
    return (
        f"t={data.time:.1f}s target={target_angle(data.time):+.2f} rad  "
        f"immediate={data.joint('immediate').qpos[0]:+.2f}  delayed={data.joint('delayed').qpos[0]:+.2f}  "
        f"delayed sensor={data.sensor('delayed').data[0]:+.2f}"
    )


def measure(model, data):
    return [
        (
            target_angle(data.time),
            data.joint("immediate").qpos[0],
            data.joint("delayed").qpos[0],
        )
    ]


if __name__ == "__main__":
    run(
        build_model(),
        step,
        report,
        __doc__,
        plots=[
            LivePlot(
                "Arm angle (rad)",
                ("Target", "Immediate", "Delayed"),
                (BLUE, OFF_WHITE, FLAME),
                (-1.6, 1.6),
            )
        ],
        measure=measure,
        explanation="Blue: target | Pale: immediate | Orange: 80 ms sensor + 80 ms motor delay",
        camera=([0, 0, 0.10], 1.6, 90, -10),
    )
