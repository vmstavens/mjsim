"""Combine the archived side camera with fresh MuJoCo renders and force traces."""

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as io
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from . import cable_model as cable

FPS = 10
SIDE = Path(__file__).with_name("side.mp4")
COLORS = [(34, 45, 63), (203, 72, 48), (0, 136, 104)]


def make_clip(source):
    """Match the nearest recorded host time, then crop to the workcell."""
    with (source / "dlo_events.jsonl").open() as stream:
        frames = [
            (e["elapsed_s"], source / e["data"]["path"])
            for e in map(json.loads, stream)
            if e["topic"] == "dlo/images/cam_side"
        ]
    with (
        np.load(cable.DATA) as data,
        io.get_writer(SIDE, fps=FPS, macro_block_size=1) as writer,
    ):
        for t in data["time_s"][::10]:
            timestamp, path = min(frames, key=lambda pair: abs(pair[0] - t))
            if abs(timestamp - t) > 0.25:
                raise ValueError(f"No nearby frame for {t}")
            image = io.imread(path)
            writer.append_data(
                cv2.resize(image[:480, :1104], (552, 240), interpolation=cv2.INTER_AREA)
            )


def camera_scene():
    # Calibrated side view, approximating the principal point by the image center.
    with np.load(cable.DATA) as archive:
        spec = cable.build(archive)
    axes = np.array(
        [
            [0.680788, -0.174771, 0.711325],
            [-0.732356, -0.180288, 0.656621],
            [0.013485, -0.967962, -0.250733],
        ]
    )
    spec.worldbody.add_camera(
        name="side",
        pos=[-0.034074, -0.988769, 0.470333],
        quat=Rotation.from_matrix(axes @ np.diag([1, -1, -1])).as_quat(
            scalar_first=True
        ),
        fovy=np.degrees(2 * np.arctan(540 / 1381.647)),
    )
    spec.worldbody.add_light(
        pos=[0, 0, 3], dir=[0, 0, -1], ambient=[0.4] * 3, diffuse=[0.8] * 3
    )
    return spec.compile()


def label(canvas, xy, text, color=COLORS[0], scale=0.65):
    cv2.putText(
        canvas, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA
    )


def chart(data):
    canvas = np.full((896, 1656, 3), 249, np.uint8)
    label(canvas, (22, 40), "Real insertion   /   Axia wrist sensor", COLORS[0], 0.77)
    for i, (title, key) in enumerate([("Initial", "before"), ("Fitted", "after")], 1):
        err = (data[key] - data["measured"])[data["time"] >= 14]
        rmse = np.sqrt(np.mean(np.sum(err**2, axis=1)))
        label(
            canvas,
            (552 * i + 22, 40),
            f"{title} simulation   /   {rmse:.3f} N RMSE",
            COLORS[i],
            0.77,
        )
    label(
        canvas,
        (34, 357),
        "Force change (N)    /    In-sample RMSE over 14-21 s",
        scale=0.89,
    )
    t = data["time"]
    x = np.linspace(135, 1600, len(t))
    for j, axis in enumerate("XYZ"):
        middle = 450 + 160 * j
        label(canvas, (28, middle + 7), axis)
        amp = max(
            np.max(np.abs(data[key][:, j])) for key in ("measured", "before", "after")
        )
        limit = np.ceil(amp * 10) / 10
        for sign in (-1, 0, 1):
            y = middle - sign * 63
            cv2.line(
                canvas,
                (135, y),
                (1600, y),
                (195, 201, 209) if sign == 0 else (225, 229, 233),
            )
            label(canvas, (65, y + 5), f"{sign * limit:.1f}", scale=0.5)
        for key, color in zip(("measured", "before", "after"), COLORS, strict=True):
            pts = (
                np.c_[x, middle - data[key][:, j] * 63 / limit].round().astype(np.int32)
            )
            cv2.polylines(canvas, [pts], False, color, 2, cv2.LINE_AA)
    for sec in range(4, 22, 2):
        pos = int(np.interp(sec, t, x))
        label(canvas, (pos - 11, 871), f"{sec}s", scale=0.55)
    return canvas, x


def render(path):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    model = camera_scene()
    d = mj.MjData(model)
    background, x = chart(data)
    with (
        mj.Renderer(model, height=360, width=640) as renderer,
        io.get_reader(SIDE) as frames,
        io.get_writer(
            path.with_suffix(".mp4"), fps=FPS, macro_block_size=1, quality=8
        ) as writer,
    ):
        for i, frame in zip(range(0, len(x), 10), frames, strict=True):
            canvas = background.copy()
            canvas[60:300, :552] = frame
            for col, key in enumerate(("initial_qpos", "fitted_qpos"), 1):
                d.qpos[:] = data[key][i]
                mj.mj_forward(model, d)
                renderer.update_scene(d, camera="side")
                canvas[60:300, col * 552 : (col + 1) * 552] = renderer.render()[
                    :240, :552
                ]
            cv2.line(canvas, (int(x[i]), 380), (int(x[i]), 837), (91, 114, 155), 2)
            label(
                canvas,
                (1160, 357),
                f"{path.stem} fit   /   {data['time'][i]:05.2f} s",
                scale=0.8,
            )
            writer.append_data(canvas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "states", type=Path, help="Fit output, e.g. tmp/sysid/stiffness.npz"
    )
    parser.add_argument(
        "--prepare-camera",
        type=Path,
        help="Regenerate side.mp4 from the original recording directory",
    )
    args = parser.parse_args()
    if args.prepare_camera:
        make_clip(args.prepare_camera)
    render(args.states)
