"""Render real simulation rollouts as the README's animated GIF previews.

On a headless Linux host, set MUJOCO_GL=egl before running this script.
Pillow is only needed for this exporter, not for the gallery launcher.
"""

from __future__ import annotations

import argparse
import importlib
import math
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import numpy as np
from physics.catalog import (
    EXAMPLES,
    configure_camera,
    drive,
    load_example,
    track_camera,
)
from PIL import Image, ImageDraw

EXTRA_DURATIONS = {
    "bronchoscope": 28,
    "fracture_adhesion": 4,
    "adhesion_twist": 4,
    "breakable_bonds": 2,
    "quadrotor_flight": 12,
    "underwater_rov": 12,
    "surface_boat": 12,
    "conveyor_belt": 16,
    "mj_xml": 3,
    "particle_container": 7,
    "velux_sealing": 3,
    "mocap_gripper_control": 14,
}
PREVIEWS = (*EXAMPLES, *EXTRA_DURATIONS)
DIRECT_SCENES = frozenset(
    (
        "fracture_adhesion",
        "adhesion_twist",
        "breakable_bonds",
        "quadrotor_flight",
        "underwater_rov",
        "surface_boat",
    )
)


def render_gif(name: str, output: Path, duration: float, fps: int) -> None:
    camera = mj.MjvCamera()
    if name in EXTRA_DURATIONS:
        module = importlib.import_module(name)
        if name in DIRECT_SCENES:
            sim = None
        elif name == "bronchoscope":
            sim = module.BronchoscopeSim(module.default_airway())
        elif name == "particle_container":
            # A lighter 120-particle grid keeps README regeneration practical.
            sim = module.Sim(module.particle_grid(128))
        elif name == "mocap_gripper_control":
            sim = module.Sim(manual=False)
        else:
            sim = module.Sim()
        if name in DIRECT_SCENES:
            model = module.build_model()
            data = module.reset(model)
        else:
            model, data = (
                (sim.model, sim.data)
                if name in ("mj_xml", "bronchoscope")
                else (sim.m, sim.d)
            )
        if name == "conveyor_belt":
            sim.configure_camera(camera)
        else:
            if hasattr(module, "CAMERA"):
                lookat, distance, azimuth, elevation = module.CAMERA
            else:
                lookat, distance, azimuth, elevation = {
                    "mj_xml": ([0, 0, 0.4], 2.1, 125, -25),
                    "bronchoscope": ([0.04, 0, 0.17], 0.65, 105, -18),
                    "fracture_adhesion": ([0, -0.15, 0.65], 2.1, 125, -18),
                    "adhesion_twist": ([0, 0, 0.4], 2.0, 135, -18),
                    "breakable_bonds": ([0, 0, 0.7], 2.0, 125, -15),
                    "particle_container": ([0, 0, 0.11], 0.82, 135, -25),
                    "velux_sealing": ([0, 0.45, 0.22], 1.35, 125, -22),
                    "mocap_gripper_control": ([0, 0, 0.23], 0.9, 135, -20),
                }[name]
            camera.lookat[:] = lookat
            camera.distance = distance
            camera.azimuth = azimuth
            camera.elevation = elevation

        def step():
            if name in DIRECT_SCENES:
                module.step(model, data)
            elif name == "bronchoscope":
                sim.demo()
                sim.step(10)
            elif name == "mj_xml":
                mj.mj_step(model, data)
            else:
                sim.step()
    else:
        model, data = load_example(name)
        configure_camera(name, model, camera)

        def step():
            drive(name, model, data)
            mj.mj_step(model, data)

    mj.mj_forward(model, data)
    frames = []
    with ExitStack() as stack:
        renderer = stack.enter_context(mj.Renderer(model, height=270, width=360))
        tip_renderer = (
            stack.enter_context(mj.Renderer(model, height=90, width=120))
            if name == "bronchoscope"
            else None
        )
        for frame in range(math.ceil(duration * fps)):
            target_time = frame / fps
            while data.time < target_time:
                step()
                # MuJoCo can reset time after instability. Check immediately so
                # a reset cannot trap the exporter below the target timestamp.
                if any(warning.number for warning in data.warning):
                    raise RuntimeError(f"{name}: MuJoCo reported a runtime warning")
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise RuntimeError(f"{name}: non-finite simulation state")
            if any(warning.number for warning in data.warning):
                raise RuntimeError(f"{name}: MuJoCo reported a runtime warning")
            if name in EXAMPLES:
                track_camera(name, model, data, camera)
            elif name in EXTRA_DURATIONS and hasattr(module, "update_camera"):
                module.update_camera(model, data, camera)
            renderer.update_scene(data, camera=camera)
            rendered = Image.fromarray(renderer.render())
            if name == "breakable_bonds":
                draw = ImageDraw.Draw(rendered)
                broken = model.neq - int(data.eq_active.sum())
                draw.rectangle((4, 4, 148, 20), fill=(17, 18, 20))
                draw.text(
                    (8, 7), f"BROKEN BONDS: {broken}/{model.neq}", fill=(242, 242, 238)
                )
            if name == "adhesion_twist":
                draw = ImageDraw.Draw(rendered)
                draw.rectangle((4, 4, 260, 20), fill=(17, 18, 20))
                draw.text(
                    (8, 7), "ORANGE: ADHESION   |   PALE: NONE", fill=(242, 242, 238)
                )
            if tip_renderer is not None:
                # Match the interactive demo: external anatomy plus tip video.
                tip_image = Image.fromarray(sim.camera_image(tip_renderer))
                draw = ImageDraw.Draw(rendered)
                draw.rectangle(
                    (226, 156, 353, 263), fill=(17, 18, 20), outline=(173, 176, 181)
                )
                draw.text((231, 159), "Tip camera", fill=(242, 242, 238))
                rendered.paste(tip_image, (230, 170))
            frames.append(rendered)

    # Use one palette across the rollout to avoid color flicker between frames.
    samples = frames[:: max(1, len(frames) // 10)]
    strip = Image.new("RGB", (120 * len(samples), 90))
    for index, frame in enumerate(samples):
        strip.paste(frame.resize((120, 90)), (120 * index, 0))
    palette = strip.quantize(colors=256)
    frames = [
        frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // fps,
        loop=0,
        disposal=2,
        optimize=True,
    )
    print(
        f"{name}: {len(frames)} frames, {output.stat().st_size / 1024:.0f} KiB -> {output}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "examples", nargs="*", help="preview names; default: all documented previews"
    )
    parser.add_argument(
        "--duration",
        type=float,
        help="override simulation seconds; default: each preview's full sequence",
    )
    parser.add_argument("--fps", type=int, choices=(10, 20, 25, 50), default=20)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "media"
    )
    args = parser.parse_args()
    if args.duration is not None and (
        not math.isfinite(args.duration) or args.duration <= 0
    ):
        parser.error("--duration must be finite and greater than zero")
    names = args.examples or list(PREVIEWS)
    if unknown := set(names) - set(PREVIEWS):
        parser.error(f"unknown examples: {', '.join(sorted(unknown))}")
    for name in names:
        duration = (
            args.duration
            if args.duration is not None
            else EXTRA_DURATIONS[name]
            if name in EXTRA_DURATIONS
            else EXAMPLES[name].duration
        )
        render_gif(name, args.output_dir / f"{name}.gif", duration, args.fps)


if __name__ == "__main__":
    main()
