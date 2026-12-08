"""Capture an RGB image from a fixed MuJoCo camera.

Run with ``uv run python examples/camera_capture.py``. On a headless Linux
machine, set ``MUJOCO_GL=egl`` before starting Python.
"""

from pathlib import Path

import cv2
import mujoco as mj

from mjsim.sensors.camera import Camera


def build_model() -> mj.MjModel:
    """Place a camera in front of a small box."""
    spec = mj.MjSpec()
    spec.modelname = "camera_demo"
    spec.visual.headlight.ambient[:] = [0.5, 0.5, 0.5]
    spec.worldbody.add_geom(
        type=mj.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01], rgba=[0.15, 0.17, 0.2, 1]
    )
    spec.worldbody.add_light(pos=[0, -0.5, 1], dir=[0, 0, -1])
    box = spec.worldbody.add_body(name="box")
    box.add_geom(
        name="box",
        type=mj.mjtGeom.mjGEOM_BOX,
        size=[0.05] * 3,
        pos=[0.2, 0, 0.05],
        rgba=[1, 0.42, 0.17, 1],
    )
    spec.worldbody.add_camera(
        name="front",
        pos=[0.6, 0, 0.3],
        fovy=45,
        targetbody="box",
        mode=mj.mjtCamLight.mjCAMLIGHT_TARGETBODY,
    )
    return spec.compile()


def main() -> None:
    model = build_model()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    camera = Camera(
        model, data, cam_name="front", width=640, height=480, save_dir="tmp/camera/"
    )
    try:
        image = camera.image  # RGB uint8 array, ready for use in another project.
    finally:
        camera.close()
    output = Path("tmp/front_camera.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not save {output}")
    print(f"Saved {image.shape} RGB image to {output}")


if __name__ == "__main__":
    main()
