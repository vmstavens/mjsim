"""Full Shadow Hand with sequential, tendon-driven finger joints.

Run: python examples/shadow_hand_tendon.py [--headless]
Use the flexion_FF/MF/RF/LF sliders for each finger's combined PIP + DIP
command (radians), and the other sliders for the wrist, thumb, and finger bases.
The ball is fixed in place and can be pressed against.
The tendon transmission and spring parameters are uncalibrated approximations.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

HAND = Path(__file__).parent / "assets" / "shadow_hand" / "hand.xml"
FINGERS = ("FF", "MF", "RF", "LF")
# Illustrative generalized torques: the fixed tendon has unit moment arms, so
# actuator force is numerically the joint torque in N m, not cable tension in N.
FLEXOR_KP = 3.0  # N m/rad
FLEXOR_KV = 0.1  # N m s/rad
FLEXOR_TIME_CONSTANT = 0.3  # s; native MuJoCo actuator target response
FLEXOR_TORQUE_LIMIT = 0.2  # N m per coupled joint
PIP_STIFFNESS = 0.02  # N m/rad
DIP_STIFFNESS = 0.024  # N m/rad; springref below provides extension preload
COUPLED_JOINT_DAMPING = 0.003  # N m s/rad


def build_spec():
    """Use the local hand geometry and replace each J1/J2 pair with a tendon.

    Equal assumed moment arms couple each pair to one pull-only position
    actuator. Passive springs return the joints; DIP's preloaded spring biases
    the finger towards bending PIP first and extending DIP first in free space.
    No kinematic equality or software mapping sets the joint angles.
    """
    spec = mj.MjSpec.from_file(str(HAND))
    spec.modelname = "shadow_hand_tendon"
    # Match the single-finger free-space prototype; gravity and tendon routing
    # must be calibrated before the model is used as a physical hand estimate.
    spec.option.gravity[:] = [0, 0, 0]
    spec.worldbody.add_light(pos=[0.1, -0.5, 0.6])
    mount = spec.body("rh_forearm_base")
    mount.pos[:] = [0, 0, 0]
    mount.quat[:] = [1, 0, 0, 0]
    spec.stat.center[:] = [0, 0, 0.25]
    spec.stat.extent = 0.55
    for finger in ("ff", "mf", "rf", "lf", "th"):
        for i in range(17):
            spec.site(f"rh_{finger}distal_{i}").rgba[:] = [0.7, 0.75, 0.76, 0]
    for finger in FINGERS:
        for joint_num, stiffness, springref in (
            (2, PIP_STIFFNESS, 0),
            (1, DIP_STIFFNESS, -2.0),
        ):
            joint_name = f"rh_{finger}J{joint_num}"
            spec.delete(spec.actuator(f"rh_A_{finger}J{joint_num}"))
            joint = spec.joint(joint_name)
            joint.range[:] = [0, np.pi / 2]
            joint.limited = True
            joint.stiffness[:] = [stiffness, 0, 0]
            joint.springref = springref
            joint.damping[:] = [COUPLED_JOINT_DAMPING, 0, 0]
            joint.frictionloss = 0
            joint.solref_limit[:] = [0.003, 1]
            joint.solimp_limit[:] = [0.99, 0.999, 0.001, 0.5, 2]
        tendon = spec.add_tendon(name=f"flexor_{finger}")
        tendon.wrap_joint(f"rh_{finger}J2", 1)
        tendon.wrap_joint(f"rh_{finger}J1", 1)
        actuator = spec.add_actuator(
            name=f"flexion_{finger}",
            trntype=mj.mjtTrn.mjTRN_TENDON,
            target=f"flexor_{finger}",
            ctrllimited=True,
            ctrlrange=[0, np.pi],
            forcelimited=True,
            forcerange=[0, FLEXOR_TORQUE_LIMIT],
        )
        actuator.set_to_position(
            kp=FLEXOR_KP, kv=FLEXOR_KV, timeconst=FLEXOR_TIME_CONSTANT
        )
    return spec


def build_model():
    spec = build_spec()
    add_environment(spec)
    return spec.compile()


def add_environment(spec):
    """Add gravity, a fixed ball on a pedestal, and a simple tabletop setting."""
    spec.option.gravity[:] = [0, 0, -9.81]
    for body in spec.bodies:
        if body.name.startswith("rh_"):
            body.gravcomp = 1
    spec.visual.headlight.ambient[:] = [0.55, 0.55, 0.55]
    spec.visual.headlight.diffuse[:] = [0.75, 0.75, 0.75]
    spec.add_texture(
        name="sky",
        type=mj.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.35, 0.42, 0.48],
        rgb2=[0.08, 0.10, 0.13],
        width=512,
        height=3072,
    )
    world = spec.worldbody
    world.add_light(name="fill", pos=[-0.4, 0.3, 0.7], diffuse=[0.35, 0.4, 0.45])
    world.add_geom(
        name="floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[1, 1, 0.01],
        rgba=[0.15, 0.18, 0.21, 1],
        friction=[1, 0.005, 0.0001],
    )
    world.add_geom(
        name="pedestal",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.078, 0, 0.151],
        size=[0.022, 0.151, 0],
        rgba=[0.25, 0.31, 0.34, 1],
    )
    world.add_geom(
        name="pedestal_trim",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.078, 0, 0.298],
        size=[0.026, 0.004, 0],
        rgba=[0.5, 0.61, 0.63, 1],
        contype=0,
        conaffinity=0,
    )
    ball = world.add_body(name="ball", pos=[0.078, 0, 0.337])
    ball.add_geom(
        name="ball_surface",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        size=[0.035, 0, 0],
        rgba=[0.95, 0.49, 0.18, 1],
        friction=[1.5, 0.01, 0.001],
        solref=[0.008, 1],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--headless", action="store_true", help="run an uncommanded scene smoke check"
    )
    args = parser.parse_args()
    model = build_model()
    data = mj.MjData(model)
    if args.headless:
        mj.mj_step(model, data, nstep=2000)
        print(f"t={data.time:.1f}s, {model.nu} actuators")
        return

    # The viewer's built-in Actuation panel exposes every joint and tendon.
    import mujoco.viewer

    print(__doc__)
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
