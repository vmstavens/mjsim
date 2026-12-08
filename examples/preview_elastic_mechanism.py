"""A powered hinge swings a flexible cantilever against an identical stiff one.

The orange rod is flexible; the pale rod has a higher Young's modulus. Both
are native 1D flex rods clamped to hinges that follow the same motion.
"""

import mujoco as mj
import numpy as np
from feature_preview import LivePlot, run
from physics.palette import FLAME, OFF_WHITE, apply_palette


def build_model():
    spec = mj.MjSpec()
    spec.option.timestep = 0.001
    spec.option.gravity = [0, 0, 0]
    spec.option.integrator = mj.mjtIntegrator.mjINT_DISCRETE
    spec.option.solver = mj.mjtSolver.mjSOL_CG
    spec.stat.center = [0.2, 0, 0.3]
    spec.stat.extent = 1.0
    spec.worldbody.add_light(pos=[0, -1, 2])
    for name, y, young in (("soft", -0.2, 4e5), ("stiff", 0.2, 4e6)):
        base = spec.worldbody.add_body(name=f"{name}_base", pos=[0, y, 0.3])
        base.add_joint(
            name=name, type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], armature=0.005
        )
        base.add_geom(
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[0.025, 0, 0],
            mass=0.05,
            rgba=FLAME if name == "soft" else [0.8, 0.8, 0.8, 1],
        )
        rod = base.make_flex(
            name=name,
            type="grid",
            dim=1,
            count=[12, 1, 1],
            spacing=[0.4 / 11, 0.04, 0.04],
            pos=[0.2, 0, 0],
            radius=0.008,
            mass=0.1,
            equality=1,
        )
        rod.young = young
        rod.damping = 0.002
        # Fix the first edge to the driven base; the other vertices can move.
        for vertex in (0, 1):
            for joint in list(spec.body(f"{name}_{vertex}").joints):
                spec.delete(joint)
        spec.add_actuator(
            name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT
        ).set_to_position(kp=3, kv=0.15)
    model = spec.compile()
    apply_palette(model, ("soft_base",), flex_colors={"stiff": OFF_WHITE})
    return model


def step(model, data):
    data.ctrl[:] = 0.55 * np.sin(2 * np.pi * 0.5 * data.time)
    mj.mj_step(model, data)


def report(model, data):
    return f"t={data.time:.1f}s  drive angle={data.joint('soft').qpos[0]:+.2f} rad"


def measure(model, data):
    bends = []
    for name in ("soft", "stiff"):
        flex_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_FLEX, name)
        first = model.flex_vertadr[flex_id]
        last = first + model.flex_vertnum[flex_id] - 1
        relative = data.flexvert_xpos[last] - data.flexvert_xpos[first]
        base_rotation = data.body(f"{name}_base").xmat.reshape(3, 3)
        # Tip position perpendicular to the base's undeformed rod axis.
        bends.append((base_rotation.T @ relative)[2])
    return [tuple(bends)]


if __name__ == "__main__":
    run(
        build_model(),
        step,
        report,
        __doc__,
        plots=[
            LivePlot(
                "Tip deflection relative to base (m)",
                ("Soft rod", "Stiff rod"),
                (FLAME, OFF_WHITE),
                (-0.4, 0.4),
            )
        ],
        measure=measure,
        explanation="Orange: soft | Pale: stiff | both bases follow the same command",
        camera=([0.2, 0, 0.03], 1.35, 135, -10),
    )
