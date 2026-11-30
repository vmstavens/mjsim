"""Full Shadow Hand with sequential, tendon-driven finger joints.

Run: python examples/shadow_hand_tendon.py [--headless]
Use the flexion_FF/MF/RF/LF sliders for each finger's combined PIP + DIP
command (radians), and the other sliders for the wrist, thumb, and finger bases.
The inset shows all five fingertips; H hides or shows it and R resets the scene.
The ball is fixed in place and can be pressed against.
The tendon transmission and spring parameters are uncalibrated approximations.
"""

import argparse
import time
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


def tactile_image(model, data, tactile, finger):
    """Draw site forces projected into the distal body's x/z plane, in N."""
    import cv2

    image = np.full((300, 320, 3), (24, 31, 37), dtype=np.uint8)
    cv2.putText(
        image,
        f"{finger.upper()}  |  fingertip forces",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (235, 239, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "x/z arrows: capped at 2.14 N/axis",
        (14, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (175, 190, 195),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "dot: cyan +y, pink -y",
        (14, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (175, 190, 195),
        1,
        cv2.LINE_AA,
    )
    # Project the compiled fingertip mesh and taxel centers into distal x/z.
    # A convex hull shows the silhouette, not individual surface features.
    center_x, base_y, px_per_m = 160, 257, 4800
    body_id = model.body(f"rh_{finger}distal").id
    geom_start = model.body_geomadr[body_id]
    geom_end = geom_start + model.body_geomnum[body_id]
    geom_id = next(
        i
        for i in range(geom_start, geom_end)
        if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
    )
    mesh_id = model.geom_dataid[geom_id]
    vertex_start = model.mesh_vertadr[mesh_id]
    vertices = model.mesh_vert[
        vertex_start : vertex_start + model.mesh_vertnum[mesh_id]
    ]
    geom_rotation = np.empty(9)
    mj.mju_quat2Mat(geom_rotation, model.geom_quat[geom_id])
    vertices = vertices @ geom_rotation.reshape(3, 3).T + model.geom_pos[geom_id]
    points = np.column_stack(
        (center_x + px_per_m * vertices[:, 0], base_y - px_per_m * vertices[:, 2])
    )
    hull = cv2.convexHull(np.rint(points).astype(np.int32))
    cv2.fillConvexPoly(image, hull, (83, 91, 94), lineType=cv2.LINE_AA)
    cv2.polylines(image, [hull], True, (130, 145, 147), 1, cv2.LINE_AA)
    ids = tactile.site_ids[finger]
    rotation = data.body(f"rh_{finger}distal").xmat.reshape(3, 3)
    for site_id, force_local in zip(ids, tactile.forces[finger]):
        site_pos = model.site_pos[site_id]
        site_rot = data.site_xmat[site_id].reshape(3, 3)
        force = rotation.T @ site_rot @ force_local
        start = (
            int(center_x + px_per_m * site_pos[0]),
            int(base_y - px_per_m * site_pos[2]),
        )
        end = (
            int(start[0] + np.clip(force[0] * 35, -75, 75)),
            int(start[1] - np.clip(force[2] * 35, -75, 75)),
        )
        color = (
            (80, 220, 235)
            if force[1] > 0.01
            else (245, 110, 180)
            if force[1] < -0.01
            else (220, 220, 210)
        )
        cv2.circle(image, start, 3, color, -1, cv2.LINE_AA)
        if np.linalg.norm(force[[0, 2]]) > 0.01:
            cv2.arrowedLine(
                image, start, end, (255, 123, 80), 1, cv2.LINE_AA, tipLength=0.3
            )
    total = sum(np.linalg.norm(force) for force in tactile.forces[finger])
    cv2.putText(
        image,
        f"sum of magnitudes: {total:.2f} N",
        (14, 285),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (225, 228, 225),
        1,
        cv2.LINE_AA,
    )
    return image


def all_tactile_images(model, data, tactile):
    """Make one panel with the four fingers and thumb from the same sample."""
    image = np.full((300, 1600, 3), (24, 31, 37), dtype=np.uint8)
    for i, finger in enumerate(("ff", "mf", "rf", "lf", "th")):
        image[:, i * 320 : (i + 1) * 320] = tactile_image(model, data, tactile, finger)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--headless", action="store_true", help="run an uncommanded scene smoke check"
    )
    args = parser.parse_args()
    model = build_model()
    data = mj.MjData(model)
    from shadow_hand_tactile import FingertipTactile

    tactile = FingertipTactile(model, data)
    tactile.update()
    if args.headless:
        for _ in range(200):
            for _ in range(10):
                mj.mj_step(model, data)
            tactile.update()
        print(
            f"t={data.time:.1f}s, {model.nu} actuators, 85 tactile sites, ball at {data.body('ball').xpos.round(3)}"
        )
        return

    import glfw
    import mujoco.viewer

    pending = []
    show_inset = True
    next_image = 0.0
    print(__doc__)
    with mujoco.viewer.launch_passive(
        model, data, key_callback=pending.append
    ) as viewer:
        viewer.cam.lookat[:] = [0.035, 0, 0.29]
        viewer.cam.distance = 0.55
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -20
        viewer.opt.sitegroup[3] = 1
        while viewer.is_running():
            start = time.monotonic()
            clear_inset = False
            with viewer.lock():
                while pending:
                    key = pending.pop(0)
                    if key == glfw.KEY_R:
                        mj.mj_resetData(model, data)
                        tactile.reset()
                        next_image = 0.0
                    elif key == glfw.KEY_H:
                        show_inset = not show_inset
                        if not show_inset:
                            clear_inset = True
                        next_image = 0.0
                for _ in range(10):
                    mj.mj_step(model, data)
                tactile.update()
                if data.time >= next_image:
                    inset = (
                        all_tactile_images(model, data, tactile) if show_inset else None
                    )
                    next_image = data.time + 0.1
                else:
                    inset = None
            if clear_inset:
                viewer.clear_images()
            if inset is not None:
                import cv2

                viewport = viewer.viewport
                scale = min(
                    1.0,
                    max(1, viewport.width * 0.9 - 24) / 1600,
                    max(1, viewport.height * 0.4 - 24) / 300,
                )
                width, height = max(1, int(1600 * scale)), max(1, int(300 * scale))
                if (width, height) != (1600, 300):
                    inset = cv2.resize(inset, (width, height))
                viewer.set_images(
                    (
                        mj.MjrRect(
                            viewport.left + viewport.width - width - 12,
                            viewport.bottom + 12,
                            width,
                            height,
                        ),
                        inset,
                    )
                )
                viewer.set_texts(
                    (
                        mj.mjtFontScale.mjFONTSCALE_100,
                        mj.mjtGridPos.mjGRID_TOPLEFT,
                        "Manual sliders | H: force panel | R: reset",
                        "",
                    )
                )
            viewer.sync()
            time.sleep(max(0, 0.01 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
