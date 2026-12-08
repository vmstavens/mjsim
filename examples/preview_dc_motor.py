"""Compare a voltage-driven DC motor with an ideal constant-torque motor.

The orange rotor uses MuJoCo's DC motor, including back EMF and inductance;
the pale rotor receives the initial DC motor stall torque. Both commands reverse every 4 seconds. The terminal prints speed, current and torque.
"""

import mujoco as mj
from feature_preview import LivePlot, run
from physics.palette import FLAME, OFF_WHITE, apply_palette


def build_model():
    spec = mj.MjSpec()
    spec.option.timestep = 0.001
    spec.option.gravity = [0, 0, 0]
    spec.stat.center = [0, 0, 0.3]
    spec.stat.extent = 1.0
    spec.worldbody.add_light(pos=[0, -1, 2])
    for name, x in (("dc", -0.3), ("ideal", 0.3)):
        body = spec.worldbody.add_body(name=name, pos=[x, 0, 0.3])
        body.add_joint(
            name=name,
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[0, 1, 0],
            damping=[0.04, 0, 0],
        )
        body.add_geom(
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[-0.18, 0, 0, 0.18, 0, 0],
            size=[0.025, 0, 0],
            mass=0.25,
            rgba=FLAME if name == "dc" else [0.8, 0.8, 0.8, 1],
        )
        actuator = spec.add_actuator(
            name=name, trntype=mj.mjtTrn.mjTRN_JOINT, target=name
        )
        if name == "dc":
            actuator.set_to_dcmotor(
                motorconst=[0.12, 0.12], resistance=2, inductance=[0.2, 0]
            )
        else:
            actuator.set_to_motor()
    model = spec.compile()
    apply_palette(model, ("dc",))
    return model


def step(model, data):
    sign = 1 if int(data.time / 4) % 2 == 0 else -1
    data.ctrl[:] = [6 * sign, 0.36 * sign]
    mj.mj_step(model, data)


def report(model, data):
    return (
        f"t={data.time:.1f}s  DC speed={data.joint('dc').qvel[0]:+.2f} rad/s  "
        f"current={data.act[0]:+.2f} A  torque={data.actuator('dc').force[0]:+.3f} Nm  "
        f"ideal speed={data.joint('ideal').qvel[0]:+.2f} rad/s"
    )


def measure(model, data):
    return [
        (data.joint("dc").qvel[0], data.joint("ideal").qvel[0]),
        (data.act[model.actuator_actadr[model.actuator("dc").id]],),
    ]


if __name__ == "__main__":
    run(
        build_model(),
        step,
        report,
        __doc__,
        plots=[
            LivePlot(
                "Rotor speed (rad/s)",
                ("DC motor", "Ideal torque"),
                (FLAME, OFF_WHITE),
                (-11, 11),
            ),
            LivePlot("DC winding current (A)", ("Current",), (FLAME,), (-5, 5)),
        ],
        measure=measure,
        explanation="Orange: voltage-driven DC | Pale: constant torque | reverses every 4 s",
        camera=([0, 0, 0.10], 1.6, 90, -10),
    )
