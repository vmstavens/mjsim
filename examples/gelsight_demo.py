"""Press a sphere into a GelSight-style sensor and capture its images.

Use the viewer's ``indent`` actuator slider to see the live tactile image.
Close the viewer to save the images, or use ``--headless`` for a fixed indentation.
The gel is a separate soft-contact mesh; the tactile image estimates deformation
from camera depth rather than simulating a volumetric gel.
"""

import argparse
import time
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from physics.palette import apply_palette

import mjsim as ms
from mjsim.sensors.gelsight_mini import GelSightMini

ASSETS = Path(__file__).resolve().parent / "assets"
# Separate contact properties: these are illustrative, not hardware calibrated.
GEL_SOLREF = [0.06, 1]
GEL_SOLIMP = [0.85, 0.95, 0.001, 0.5, 2]
CASE_SOLREF = [0.01, 1]
CASE_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2]


def build_model() -> mj.MjModel:
    scene = ms.empty_scene(
        sim_name="gelsight_demo",
        gravity=[0, 0, -9.82],
        statistic_center=[0, 0, 0],
        statistic_extent=0.12,
    )
    # The original CAD remains the visual mesh. The contact meshes are convex
    # hulls of its separated case and curved gel components (see assets notes).
    shell = ms.mesh(
        ASSETS / "gsmini_shell.obj",
        model_name="gelsight_shell",
        scale=0.001,
        decimation_method="none",
        collision=False,
    )
    for name, filename in (
        ("case_mesh", "gsmini_case_collision.obj"),
        ("gel_mesh", "gsmini_gel_collision.obj"),
    ):
        scene.add_mesh(name=name, file=str(ASSETS / filename), scale=[0.001] * 3)
    sensor = scene.worldbody.add_body(name="gelsight", euler=[np.pi, 0, 0])
    scene.attach(shell, prefix="gelsight_shell/", frame=sensor.add_frame())
    sensor.add_geom(
        name="case",
        type=mj.mjtGeom.mjGEOM_MESH,
        meshname="case_mesh",
        rgba=[0, 0, 0, 0],
        group=3,
        priority=1,
        solref=CASE_SOLREF,
        solimp=CASE_SOLIMP,
    )
    sensor.add_geom(
        name="gel",
        type=mj.mjtGeom.mjGEOM_MESH,
        meshname="gel_mesh",
        rgba=[0, 0, 0, 0],
        group=4,
        priority=1,
        solref=GEL_SOLREF,
        solimp=GEL_SOLIMP,
    )
    sensor.add_camera(
        name="gelsight",
        fovy=70,
        targetbody="indenter",
        mode=mj.mjtCamLight.mjCAMLIGHT_TARGETBODY,
    )
    indenter = scene.worldbody.add_body(name="indenter", pos=[0, 0, 0.1])
    indenter.add_joint(name="indenter", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    indenter.add_geom(
        name="indenter",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        size=[0.008],
        rgba=[0.9, 0.15, 0.1, 1],
    )
    actuator = scene.add_actuator(
        name="indent",
        target="indenter",
        trntype=mj.mjtTrn.mjTRN_JOINT,
        ctrlrange=[-0.071, 0.02],
    )
    actuator.set_to_position(kp=100, kv=2)
    model = scene.compile()
    apply_palette(model, ("indenter",))
    return model


def make_sensor(model: mj.MjModel, data: mj.MjData) -> GelSightMini:
    """Align the optical gel depth with the mesh at the camera's centre ray."""
    mj.mj_forward(model, data)
    camera = model.camera("gelsight").id
    origin = data.cam_xpos[camera]
    direction = -data.cam_xmat[camera].reshape(3, 3)[:, 2]
    hit = np.array([-1], dtype=np.int32)
    groups = np.array([0, 0, 0, 0, 1, 0], dtype=np.uint8)
    gel_id = model.geom("gel").id
    alpha = model.geom_rgba[gel_id, 3]
    try:
        # MuJoCo ray queries skip fully transparent geoms.
        model.geom_rgba[gel_id, 3] = 1
        # Cast from above to find the outer face, rather than the underside
        # that the camera inside the housing encounters first.
        stand_off = 0.1
        distance = mj.mj_ray(
            model,
            data,
            origin + stand_off * direction,
            -direction,
            groups,
            True,
            -1,
            hit,
        )
        depth = stand_off - distance
    finally:
        model.geom_rgba[gel_id, 3] = alpha
    if hit[0] != gel_id or distance < 0 or depth <= 0:
        raise ValueError("The sensor camera's centre ray does not intersect the gel")
    return GelSightMini(model, data, cam_name="gelsight", surface_depth=depth)


def _without_visible_shell(model, read):
    """Hide the sensor housing while rendering; contacts remain active."""
    shell_ids = [
        i
        for i in range(model.ngeom)
        if model.geom(i).name.startswith("gelsight_shell/")
        or model.geom(i).name in ("case", "gel")
    ]
    alpha = model.geom_rgba[shell_ids, 3].copy()
    model.geom_rgba[shell_ids, 3] = 0
    try:
        return read()
    finally:
        model.geom_rgba[shell_ids, 3] = alpha


def capture_images(
    model: mj.MjModel, data: mj.MjData
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the camera and tactile images plus estimated gel depth in metres."""
    sensor = make_sensor(model, data)
    try:
        return _without_visible_shell(
            model,
            lambda: (sensor.image, sensor.tactile_image, sensor.tactile_depth_image),
        )
    finally:
        sensor.close()


def run_viewer(model: mj.MjModel, data: mj.MjData) -> None:
    """Show a live tactile image while the user moves the indenter slider."""
    import mujoco.viewer

    sensor = make_sensor(model, data)
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            next_frame = 0.0
            while viewer.is_running():
                start = time.monotonic()
                with viewer.lock():
                    mj.mj_step(model, data, nstep=10)
                    if data.time >= next_frame:
                        mj.mj_forward(model, data)
                        frame = _without_visible_shell(
                            model, lambda: sensor.tactile_image
                        )
                        next_frame = data.time + 0.1
                    else:
                        frame = None
                if frame is not None:
                    viewport = viewer.viewport
                    width = max(1, min(320, viewport.width // 3))
                    height = max(1, round(width * frame.shape[0] / frame.shape[1]))
                    frame = cv2.resize(frame, (width, height))
                    viewer.set_images(
                        (
                            mj.MjrRect(
                                viewport.left + viewport.width - width - 10,
                                viewport.bottom + 10,
                                width,
                                height,
                            ),
                            frame,
                        )
                    )
                viewer.sync()
                time.sleep(max(0, 0.01 - (time.monotonic() - start)))
    finally:
        sensor.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--headless", action="store_true", help="use a fixed indentation"
    )
    args = parser.parse_args()
    model = build_model()
    data = mj.MjData(model)
    if args.headless:
        data.actuator("indent").ctrl[0] = -0.07
        mj.mj_step(model, data, nstep=1500)
        mj.mj_forward(model, data)
        if np.any(data.warning.number) or not np.isfinite(data.qpos).all():
            raise RuntimeError(
                "GelSight simulation produced a warning or non-finite state"
            )
    else:
        print("Use the indent actuator slider; close the viewer to save the images.")
        run_viewer(model, data)
    rgb, tactile, depth = capture_images(model, data)
    output = Path("tmp/gelsight")
    output.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output / "camera.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output / "tactile.png"), cv2.cvtColor(tactile, cv2.COLOR_RGB2BGR))
    depth_view = depth - depth.min()
    if depth_view.max() > 0:
        depth_view = depth_view / depth_view.max()
    cv2.imwrite(str(output / "depth.png"), (255 * depth_view).astype(np.uint8))
    print(f"Saved camera, tactile, and depth images to {output}")


if __name__ == "__main__":
    main()
