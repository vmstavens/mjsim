"""Camera rangefinder: view distances, hit positions, and surface normals.

The viewer shows an orbiting ball above a floor. An inset shows the
rangefinder's distance image and its world-space normals. Black pixels are misses.
The rangefinder is a physics sensor, independent of the RGB renderer.
"""

import argparse
import time

import mujoco as mj
import numpy as np
from physics.palette import FLAME, apply_palette

WIDTH, HEIGHT = 48, 36
SAMPLE_PERIOD = 0.05


def build_model():
    spec = mj.MjSpec()
    spec.option.timestep = 0.002
    spec.option.gravity = [0, 0, 0]
    spec.stat.center = [0, 0, 0.4]
    spec.stat.extent = 1.5
    world = spec.worldbody
    world.add_light(pos=[0, -1, 2])
    world.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1])
    world.add_geom(
        name="box",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[-0.25, 0, 0.15],
        size=[0.14, 0.14, 0.15],
    )
    arm = world.add_body(name="arm", pos=[0.18, 0, 0.3])
    arm.add_joint(name="orbit", type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
    arm.add_geom(
        name="ball",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        pos=[0.2, 0, 0],
        size=[0.13, 0, 0],
        mass=0.1,
        rgba=FLAME,
    )
    camera_body = world.add_body(name="camera_mount", pos=[0, 0, 1.2])
    camera_body.add_camera(name="range_camera", resolution=[WIDTH, HEIGHT], fovy=55)
    # bitmask: distance, world-space hit point, world-space surface normal
    flags = sum(
        1 << int(field)
        for field in (
            mj.mjtRayDataField.mjRAYDATA_DIST,
            mj.mjtRayDataField.mjRAYDATA_POINT,
            mj.mjtRayDataField.mjRAYDATA_NORMAL,
        )
    )
    spec.add_sensor(
        name="scan",
        type=mj.mjtSensor.mjSENS_RANGEFINDER,
        objtype=mj.mjtObj.mjOBJ_CAMERA,
        objname="range_camera",
        intprm=[flags, 0, 0],
        nsample=1,
        interval=[SAMPLE_PERIOD, 0],
    )
    spec.add_actuator(
        name="orbit", trntype=mj.mjtTrn.mjTRN_JOINT, target="orbit"
    ).set_to_velocity(kv=0.1)
    model = spec.compile()
    apply_palette(model, ("ball",))
    return model


def read_scan(data):
    rays = data.sensor("scan").data.reshape(HEIGHT, WIDTH, 7)
    return rays[..., 0].copy(), rays[..., 1:4].copy(), rays[..., 4:7].copy()


def scan_image(distances, normals):
    """Return side-by-side RGB images: distance and world-space normals.

    Distance intensity uses a fixed 1.6 m scale (nearer is brighter), and
    normals map XYZ from [-1, 1] to RGB [0, 255]. Misses are black.
    """
    hits = distances >= 0
    intensity = np.clip((1.6 - distances) / 1.6, 0, 1)
    intensity[~hits] = 0
    # Keep hits distinguishable from black even beyond the displayed range.
    grayscale = (intensity * 255).astype(np.uint8)
    grayscale[hits] = np.maximum(grayscale[hits], 1)
    distance_image = np.repeat(grayscale[..., None], 3, axis=2)
    normal_image = np.clip((normals + 1) * 127.5, 0, 255).astype(np.uint8)
    normal_image[~hits] = 0
    return np.concatenate((distance_image, normal_image), axis=1)


def fit_inset(image, viewport):
    """Fit the image to the viewer, keeping its aspect ratio and pixel edges."""
    if viewport.width <= 24 or viewport.height <= 24:
        return None
    height, width = image.shape[:2]
    scale = min(6.0, (viewport.width - 24) / width, (viewport.height - 24) / height)
    out_width, out_height = max(1, int(width * scale)), max(1, int(height * scale))
    rows = np.arange(out_height) * height // out_height
    columns = np.arange(out_width) * width // out_width
    resized = np.ascontiguousarray(image[rows[:, None], columns])
    rect = mj.MjrRect(
        viewport.left + viewport.width - out_width - 12,
        viewport.bottom + 12,
        out_width,
        out_height,
    )
    return rect, resized


def step(model, data):
    data.ctrl[0] = 0.8
    mj.mj_step(model, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="simulation time in seconds (default: until closed; 8 s headless)",
    )
    args = parser.parse_args()
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")
    model = build_model()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    if args.headless:
        while data.time < (args.duration if args.duration is not None else 8):
            step(model, data)
        distances, points, normals = read_scan(data)
        hits = distances >= 0
        if (
            not hits.any()
            or not np.isfinite(points).all()
            or not np.isfinite(normals).all()
            or np.any(data.warning.number)
        ):
            raise RuntimeError("Invalid rangefinder output or MuJoCo warning")
        print(
            f"{hits.sum()}/{hits.size} rays hit; distance range {distances[hits].min():.3f}–{distances[hits].max():.3f} m; center normal {normals[HEIGHT // 2, WIDTH // 2].round(2)}"
        )
        return
    import mujoco.viewer

    print(__doc__, flush=True)
    with mujoco.viewer.launch_passive(model, data, show_right_ui=False) as viewer:
        next_image = 0.0
        while viewer.is_running() and (
            args.duration is None or data.time < args.duration
        ):
            start = time.monotonic()
            with viewer.lock():
                for _ in range(8):
                    step(model, data)
                distances, _, normals = read_scan(data)
            if data.time >= next_image:
                inset = fit_inset(scan_image(distances, normals), viewer.viewport)
                if inset is not None:
                    viewer.set_images(inset)
                else:
                    viewer.clear_images()
                while next_image <= data.time:
                    next_image += SAMPLE_PERIOD
            viewer.set_texts(
                (
                    mj.mjtFontScale.mjFONTSCALE_100,
                    mj.mjtGridPos.mjGRID_TOPLEFT,
                    (
                        "Inset: distance (left) | world normals RGB (right)\n"
                        "Nearer is brighter; black means no hit | 20 scans/s"
                    ),
                    "",
                )
            )
            viewer.sync()
            time.sleep(max(0, 0.016 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
