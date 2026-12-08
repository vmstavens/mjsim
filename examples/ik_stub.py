"""Minimal inverse kinematics example using the current Robot and Mink APIs.

The historical filename is retained, but the example now uses a tiny in-memory
MuJoCo model and the real solver. No model downloads or viewer are required.
"""

import mujoco as mj
import numpy as np
import spatialmath as sm

from mjsim.base.robot import Robot


def build_robot() -> Robot:
    spec = mj.MjSpec()
    body = spec.worldbody.add_body(name="arm/tool")
    for name, axis in zip(("x", "y", "z"), np.eye(3)):
        body.add_joint(
            name=f"arm/{name}", type=mj.mjtJoint.mjJNT_SLIDE, axis=axis, range=[-1, 1]
        )
    body.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0], mass=1)
    body.add_site(name="arm/ee")
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return Robot(model, data, "arm/")


def main() -> None:
    robot = build_robot()
    target = sm.SE3(0.3, 0.1, 0.2)
    q_sol = robot.ik(T_target=target, q0=np.zeros(3), site_names="arm/ee")
    np.testing.assert_allclose(q_sol, target.t, atol=1e-3)
    print("IK target:", target.t, "solution:", q_sol)


if __name__ == "__main__":
    main()
