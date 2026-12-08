"""Press a sphere into a GelSight-style sensor and capture its images.

Use the viewer's ``indent`` actuator slider to see the live tactile image.
Close the viewer to save the images, or use ``--headless`` for a fixed indentation.
The shell is rigid; the tactile image estimates gel deformation from depth.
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
GEL_SURFACE_HEIGHT = 0.03  # Matches the sensor camera's virtual gel plane.


def build_model() -> mj.MjModel:
    scene = ms.empty_scene(
        sim_name="gelsight_demo",
        gravity=[0, 0, -9.82],
        statistic_center=[0, 0, 0],
        statistic_extent=0.12,
    )
    shell = ms.mesh(
        ASSETS / "gsmini_shell.obj",
        model_name="gelsight_shell",
        scale=0.001,
        decimation_method="none",
        collision=True,
        solref=[0.01, 4],
    )
    sensor = scene.worldbody.add_body(name="gelsight", euler=[3.14, 0, 0])
    scene.attach(shell, prefix="gelsight_shell/", frame=sensor.add_frame())
    sensor.add_camera(
        name="gelsight",
        fovy=70,
        targetbody="indenter",
        mode=mj.mjtCamLight.mjCAMLIGHT_TARGETBODY,
    )
    # The sensor computes indentation against a virtual surface 30 mm from
    # its camera. Show that surface in the scene so the two views line up.
    # This is visual only: the housing below remains the rigid collider.
    scene.worldbody.add_geom(
        name="virtual_gel",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0, 0, GEL_SURFACE_HEIGHT - 0.0035],
        size=[0.014, 0.012, 0.0035],
        rgba=[0.55, 0.75, 0.9, 0.35],
        contype=0,
        conaffinity=0,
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


def _without_visible_shell(model, read):
    """Hide the housing and virtual gel only while rendering sensor images."""
    shell_ids = [
        i
        for i in range(model.ngeom)
        if model.geom(i).name.startswith("gelsight_shell/")
        or model.geom(i).name == "virtual_gel"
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
    sensor = GelSightMini(model, data, cam_name="gelsight")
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

    sensor = GelSightMini(model, data, cam_name="gelsight")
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
