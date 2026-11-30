"""Render a scripted grasp for the README; the interactive scene stays manual.

Run from the repository root:
    MUJOCO_GL=egl uv run --with pillow python examples/render_shadow_hand_gif.py
The ball is fixed, as in the interactive scene. This records a simulated
approach, contact, and release; it is not a test of lifting a free object.
"""

from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from shadow_hand_tendon import FINGERS, build_model

OUT = Path(__file__).resolve().parent / "media" / "shadow_hand_tendon.gif"
FPS = 12
DURATION = 10
WIDTH, HEIGHT = 560, 420
# Joint targets for thumb J1..J5 in radians, selected for ball contact.
THUMB = (0.67, -0.23, -0.12, 1.12, 0.57)


def smooth(time, start, end):
    u = float(np.clip((time - start) / (end - start), 0, 1))
    return u * u * (3 - 2 * u)


def drive(data):
    """Apply a slow recording-only close, hold, and open trajectory."""
    close = smooth(data.time, 0.5, 3.5) * (1 - smooth(data.time, 5.2, 8.0))
    for finger in FINGERS:
        data.actuator(f"rh_A_{finger}J3").ctrl[0] = 1.25 * close
        data.actuator(f"flexion_{finger}").ctrl[0] = 0.65 * close
    for joint, target in enumerate(THUMB, 1):
        data.actuator(f"rh_A_THJ{joint}").ctrl[0] = target * close


def contact_fingers(model, data):
    """Names of distal bodies currently touching the fixed ball."""
    ball = model.geom("ball_surface").id
    names = set()
    for contact in data.contact:
        if ball == contact.geom1:
            other = contact.geom2
        elif ball == contact.geom2:
            other = contact.geom1
        else:
            continue
        names.add(model.body(model.geom_bodyid[other]).name)
    return names


def main():
    model = build_model()
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.lookat[:] = [0.045, 0, 0.365]
    camera.distance = 0.32
    camera.azimuth = 225
    camera.elevation = -15
    frames = []
    touching = set()
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for frame in range(FPS * DURATION):
            target = frame / FPS
            while data.time + 1e-10 < target:
                drive(data)
                mj.mj_step(model, data)
            mj.mj_forward(model, data)
            if 4.0 <= data.time <= 5.0:
                touching.update(contact_fingers(model, data))
            renderer.update_scene(data, camera=camera)
            frames.append(Image.fromarray(renderer.render()).quantize(colors=128))
    required = {f"rh_{f}distal" for f in ("ff", "mf", "rf", "lf", "th")}
    if not required.issubset(touching):
        raise RuntimeError(f"Grasp did not contact all fingertips: {sorted(touching)}")
    if np.any(data.warning.number):
        raise RuntimeError(f"MuJoCo warnings during recording: {data.warning.number}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        OUT,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / FPS),
        loop=0,
        optimize=False,
    )
    print(f"Saved {OUT} ({len(frames)} frames); ball contacts: {sorted(touching)}")


if __name__ == "__main__":
    main()
