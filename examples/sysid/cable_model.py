"""20-link reconstruction of the November 21 insertion. All poses use Robot A base axes."""

from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

DATA = Path(__file__).with_name("insertion.npz")
DT = 0.0005
LENGTH = 0.61 / 20
RADIUS = 0.005
STIFFNESS = 200e6 * np.pi * RADIUS**4 / (4 * LENGTH)
JOINTS = [f"bend{i}" for i in range(1, 20)]
PIPE = [f"pipe:{i}" for i in range(320)]


def add_pipe(spec, mouth, entry_frame):
    # Five axial sections, each made of 64 convex wedges. Inner flats are
    # tangent to the circular bore. The large funnel faces the cable.
    slope = np.tan(np.deg2rad(40))
    straight = 0.04303092402777171
    z = np.cumsum([0, 0.004 / slope, straight, 0.01, straight, 0.011 / slope])
    inner = [0.01055, 0.00655, 0.00655, 0.0105, 0.0105, 0.0215]
    outer = [0.01155, 0.01155, 0.01155, 0.0225, 0.0225, 0.0225]
    rotation = entry_frame @ np.diag([1.0, -1.0, -1.0])
    pipe = spec.worldbody.add_body(
        name="pipe",
        pos=mouth - rotation[:, 2] * z[-1],
        quat=Rotation.from_matrix(rotation).as_quat(scalar_first=True),
    )
    for section in range(5):
        for i in range(64):
            angles = (np.array([i, i + 1]) - 0.5) * 2 * np.pi / 64
            vertices = [
                [
                    r * np.cos(a) / np.cos(np.pi / 64),
                    r * np.sin(a) / np.cos(np.pi / 64),
                    z[j],
                ]
                for j in (section, section + 1)
                for r in (inner[j], outer[j])
                for a in angles
            ]
            name = PIPE[section * 64 + i]
            spec.add_mesh(name=name, uservert=np.ravel(vertices))
            pipe.add_geom(
                name=name,
                type=mj.mjtGeom.mjGEOM_MESH,
                meshname=name,
                rgba=[0.22, 0.65, 0.38, 1],
                priority=1,
                contype=2,
                conaffinity=1,
                friction=[0.15, 0.005, 0.0001],
                solref=[0.01, 1.0],
                solimp=[0.5, 0.7, 0.005, 0.5, 2.0],
            )


def build(data):
    spec = mj.MjSpec()
    spec.option.timestep = DT
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.solver = mj.mjtSolver.mjSOL_NEWTON
    parent = spec.worldbody.add_body(name="root")
    parent.add_joint(name="free", type=mj.mjtJoint.mjJNT_FREE)
    for i in range(20):
        body = parent.add_body(name=f"link{i}", pos=[0, LENGTH if i else 0, 0])
        if i:
            body.add_joint(
                name=JOINTS[i - 1],
                type=mj.mjtJoint.mjJNT_BALL,
                pos=[0, -LENGTH / 2, 0],
                damping=0.01,
                armature=0.001,
                stiffness=STIFFNESS,
            )
        body.add_geom(
            name=f"cable:{i}",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[RADIUS, LENGTH / 2, 0],
            quat=[2**-0.5, -(2**-0.5), 0, 0],
            mass=0.3 / 20,
            friction=[0.15, 0.005, 0.0001],
            condim=4,
            solref=[0.00001, 3.0],
            rgba=[0.95, 0.73, 0.11, 1],
            contype=1,
            conaffinity=2,
        )
        if i == 12:
            body.add_site(name="grasp")
        parent = body
    spec.worldbody.add_body(name="target", mocap=True).add_site(name="target_site")
    spec.add_equality(
        name="weld",
        type=mj.mjtEq.mjEQ_WELD,
        objtype=mj.mjtObj.mjOBJ_SITE,
        name1="target_site",
        name2="grasp",
        solref=[0.004, 1.0],
        solimp=[0.99, 0.9999, 0.0001, 0.5, 2.0],
    )
    add_pipe(spec, data["pipe_mouth_base"], data["pipe_entry_rotation"])
    return spec


def force(model, d):
    # The only equality is the grasp weld. Exclude all contact rows.
    q = np.empty(model.nv)
    mj.mj_mulJacTVec(
        model, d, q, d.efc_force * (d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY)
    )
    return -q[:3]


def replay(model, data, poses):
    d = mj.MjData(model)
    d.qpos[:] = data["initial_loaded_qpos"]
    model.qpos_spring[:] = data["rest_qpos"]
    mj.mj_kinematics(model, d)
    grasp = model.site("grasp").id
    initial = d.site_xpos[grasp].copy()
    attitude = Rotation.from_matrix(d.site_xmat[grasp].reshape(3, 3))
    d.mocap_pos[0] = initial
    d.mocap_quat[0] = attitude.as_quat(scalar_first=True)
    damping = model.dof_damping.copy()
    model.dof_damping[6:] = 0.2
    mj.mj_step(model, d, nstep=round(10 / DT))
    model.dof_damping[:] = damping
    mj.mj_forward(model, d)
    reference = data["robotA_reference_pose"]
    targets = initial + poses[:, :3] - reference[:3]
    rotations = (
        Rotation.from_rotvec(poses[:, 3:])
        * Rotation.from_rotvec(reference[3:]).inv()
        * attitude
    ).as_quat(scalar_first=True)
    wrenches = []
    depths = []
    states = []
    for target, quat in zip(targets, rotations, strict=True):
        start = d.mocap_pos[0].copy()
        d.mocap_quat[0] = quat
        for xyz in np.linspace(start, target, 21)[1:]:
            d.mocap_pos[0] = xyz
            mj.mj_step(model, d)
        mj.mj_forward(model, d)
        states.append(d.qpos.copy())
        wrenches.append(force(model, d))
        depths.append(max(0.0, -d.contact.dist.min(initial=0.0)))
    if any(w.number for w in d.warning):
        raise RuntimeError("MuJoCo reported a warning during cable replay")
    return np.array(wrenches), np.array(depths), np.array(states)
