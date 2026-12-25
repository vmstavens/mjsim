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
    CONNECTOR_CLOSEUP,
    EXAMPLES,
    configure_camera,
    drive,
    load_example,
    track_camera,
)
from PIL import Image, ImageDraw

EXTRA_DURATIONS = {
    "bronchoscope": 28,
    "admittance_controller_gui": 8,
    "gelsight_demo": 6,
    "fracture_adhesion": 4,
    "adhesion_twist": 4,
    "breakable_bonds": 2,
    "quadrotor_flight": 12,
    "underwater_rov": 12,
    "surface_boat": 12,
    "conveyor_belt": 16,
    "mj_xml": 3,
    "particle_container": 7,
    "forearm_indentation": 13,
    "liquid_2d": 6,
    "granular_islands": 5,
    "granular_tumbler": 7,
    "velux_sealing": 3,
    "mocap_gripper_control": 14,
}
PREVIEWS = (*EXAMPLES, *EXTRA_DURATIONS)
# Keep established preview names and GIF paths while importing descriptive modules.
PREVIEW_MODULES = {
    "mj_xml": "cloth_and_bag",
    "mocap_gripper_control": "robotiq_gripper_control",
}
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


def draw_forearm_preview(image, sim, module):
    """Overlay tissue labels and the two recorded force plots on a GIF frame."""
    draw = ImageDraw.Draw(image)
    _, site, phase, depth, force = sim.history[-1]
    name = "TRANSFER" if site < 0 else sim.site_names[site].upper()
    draw.rectangle((4, 4, 222, 34), fill=(17, 18, 20))
    draw.text((8, 6), f"{name} | {phase.upper()}", fill=(242, 242, 238))
    draw.text(
        (8, 20),
        f"DEPTH {depth * 1000:.2f} mm  |  FORCE {force:.3f} N",
        fill=(242, 242, 238),
    )
    draw.rectangle((275, 4, 355, 62), fill=(17, 18, 20))
    for row, name in enumerate(("muscle", "fat", "skin", "bone")):
        color = tuple(int(255 * c) for c in module.CAP_COLORS[name][:3])
        y = 8 + row * 13
        draw.rectangle((279, y, 286, y + 7), fill=color)
        draw.text((290, y - 2), name.upper(), fill=(242, 242, 238))

    series = [module.site_series(sim.history, i) for i in range(2)]
    peak = max((float(rows[:, 2].max()) for rows in series if len(rows)), default=0)
    ymax = max(0.5, 1.15 * peak)
    for left, title, xcol, xmax, units in (
        (4, "FORCE [N] / TIME", 0, sim.duration, "s"),
        (183, "FORCE [N] / DEPTH", 1, sim.indentation * 1100, "mm"),
    ):
        draw.rectangle(
            (left, 183, left + 173, 265), fill=(17, 18, 20), outline=(85, 88, 93)
        )
        draw.text((left + 5, 185), title, fill=(242, 242, 238))
        x0, x1, y0, y1 = left + 27, left + 166, 207, 249
        draw.line((x0, y0, x0, y1, x1, y1), fill=(110, 115, 120))
        draw.text((left + 1, y0 - 4), f"{ymax:.1f}", fill=(173, 176, 181))
        draw.text((left + 8, y1 - 4), "0", fill=(173, 176, 181))
        draw.text((x0, 252), "0", fill=(173, 176, 181))
        draw.text((x1, 252), f"{xmax:g}{units}", fill=(173, 176, 181), anchor="ra")
        for i, rows in enumerate(series):
            if len(rows) < 2:
                continue
            coords = [
                (
                    x0 + (x1 - x0) * np.clip(row[xcol] / xmax, 0, 1),
                    y1 - (y1 - y0) * np.clip(row[2] / ymax, 0, 1),
                )
                for row in rows
            ]
            color = tuple(int(255 * c) for c in module.SITE_COLORS[i])
            draw.line(coords, fill=color, width=2)
    draw.text((8, 169), "RADIUS", fill=(255, 107, 43))
    draw.text((68, 169), "BETWEEN BONES", fill=(242, 242, 238))
    draw.text((254, 169), "ILLUSTRATIVE", fill=(173, 176, 181))


def render_gif(name: str, output: Path, duration: float, fps: int) -> None:
    camera = mj.MjvCamera()
    if name in EXTRA_DURATIONS:
        module = importlib.import_module(PREVIEW_MODULES.get(name, name))
        if name in DIRECT_SCENES or name == "gelsight_demo":
            sim = None
        elif name == "bronchoscope":
            sim = module.BronchoscopeSim(module.default_airway())
        elif name == "forearm_indentation":
            sim = module.ForearmSim()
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
        elif name == "gelsight_demo":
            model = module.build_model()
            data = mj.MjData(model)
            # Begin and end the loop at the same unpressed position.
            data.joint("indenter").qpos[0] = -0.067
            data.actuator("indent").ctrl[0] = -0.067
        else:
            model, data = (
                (sim.model, sim.data)
                if name
                in (
                    "mj_xml",
                    "bronchoscope",
                    "admittance_controller_gui",
                    "forearm_indentation",
                )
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
                    "gelsight_demo": ([0, 0, 0.03], 0.12, 135, -18),
                    "admittance_controller_gui": ([0, 0.35, 0.5], 1.8, 135, -22),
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
                # Steer gently after entering the airway, while keeping the
                # same slow insertion used by the interactive demo.
                data.actuator("pull_xp").ctrl[0] = 0.1 * np.clip(
                    (data.time - 15) / 5, 0, 1
                )
                sim.step(10)
            elif name == "mj_xml":
                mj.mj_step(model, data)
            elif name == "gelsight_demo":
                progress = np.clip((data.time - 1.0) / 2.0, 0, 1)
                release = np.clip((data.time - 4.0) / 1.5, 0, 1)
                data.actuator("indent").ctrl[0] = -0.067 - 0.004 * progress * (
                    1 - release
                )
                mj.mj_step(model, data)
            elif name == "admittance_controller_gui":
                sim.force_enabled = 1.0 <= data.time < 5.0
                sim.update_pusher_control()
                sim.step_admittance_controller()
                mj.mj_step(model, data)
            elif name == "liquid_2d":
                # Move the paddle after the initial dam break.
                data.actuator("paddle_position").ctrl[0] = -0.07 * np.sin(
                    np.pi * np.clip((data.time - 1.5) / 4, 0, 1)
                )
                sim.step()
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
    admittance_history = []
    with ExitStack() as stack:
        renderer = stack.enter_context(mj.Renderer(model, height=270, width=360))
        connector_renderer = (
            stack.enter_context(mj.Renderer(model, height=90, width=120))
            if name in CONNECTOR_CLOSEUP
            else None
        )
        if connector_renderer:
            close_camera = mj.MjvCamera()
            lookat, distance, azimuth, elevation = CONNECTOR_CLOSEUP[name]
            close_camera.lookat[:] = lookat
            close_camera.distance = distance
            close_camera.azimuth = azimuth
            close_camera.elevation = elevation
        tip_renderer = (
            stack.enter_context(mj.Renderer(model, height=90, width=120))
            if name == "bronchoscope"
            else None
        )
        rov_camera = (
            stack.enter_context(mj.Renderer(model, height=90, width=120))
            if name == "underwater_rov"
            else None
        )
        scene_options = (
            mj.MjvOption() if rov_camera or name == "granular_islands" else None
        )
        if rov_camera:
            scene_options.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = 0
        if name == "granular_islands":
            scene_options.flags[mj.mjtVisFlag.mjVIS_ISLAND] = 1
        tactile_sensor = None
        if name == "gelsight_demo":
            tactile_sensor = module.make_sensor(model, data)
            stack.callback(tactile_sensor.close)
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
            if (
                tactile_sensor is not None
                or rov_camera is not None
                or name == "quadrotor_flight"
            ):
                # Render the current positions, including any onboard view.
                mj.mj_forward(model, data)
            if name in EXAMPLES:
                track_camera(name, model, data, camera)
            elif name in EXTRA_DURATIONS and hasattr(module, "update_camera"):
                module.update_camera(model, data, camera)
            renderer.update_scene(data, camera=camera, scene_option=scene_options)
            rendered = Image.fromarray(renderer.render())
            if name == "forearm_indentation":
                draw_forearm_preview(rendered, sim, module)
            if name == "bronchoscope":
                draw = ImageDraw.Draw(rendered)
                draw.rectangle((4, 4, 203, 20), fill=(17, 18, 20))
                draw.text(
                    (8, 7),
                    f"SHAFT FRICTION | PULL {data.ctrl[2]:.2f} N",
                    fill=(242, 242, 238),
                )
            if connector_renderer:
                connector_renderer.update_scene(data, camera=close_camera)
                close_image = Image.fromarray(connector_renderer.render())
                draw = ImageDraw.Draw(rendered)
                draw.rectangle(
                    (226, 4, 355, 111), fill=(17, 18, 20), outline=(110, 115, 120)
                )
                draw.text((231, 7), "CONNECTOR DETAIL", fill=(242, 242, 238))
                rendered.paste(close_image, (230, 18))
            if name == "granular_tumbler":
                draw = ImageDraw.Draw(rendered)
                draw.text((120, 25), "SLIDING FRICTION", fill=(220, 224, 225))
                for x, friction in zip((57, 139, 221, 303), module.FRICTIONS):
                    draw.text((x, 70), str(friction), fill=(240, 216, 173), anchor="mm")
            if tactile_sensor is not None:
                image = module._without_visible_shell(
                    model, lambda: tactile_sensor.tactile_image
                )
                image = Image.fromarray(image).resize((120, 90))
                draw = ImageDraw.Draw(rendered)
                draw.rectangle(
                    (226, 156, 353, 263), fill=(17, 18, 20), outline=(173, 176, 181)
                )
                draw.text((231, 159), "Tactile image", fill=(242, 242, 238))
                rendered.paste(image, (230, 170))
            if rov_camera is not None:
                rov_camera.update_scene(
                    data, camera="front_camera", scene_option=scene_options
                )
                image = Image.fromarray(rov_camera.render())
                draw = ImageDraw.Draw(rendered)
                draw.rectangle(
                    (226, 156, 353, 263), fill=(17, 18, 20), outline=(173, 176, 181)
                )
                draw.text((231, 159), "Front camera", fill=(242, 242, 238))
                rendered.paste(image, (230, 170))
            if name == "admittance_controller_gui":
                mj.mj_forward(model, data)
                actual = data.site_xpos[sim.actual_site_id] - sim.home_target_pos
                admittance_history.append(
                    (
                        float(sim.force_world_frame()[2]),
                        float(sim.admittance_offset[2] * 1000),
                        float(actual[2] * 1000),
                    )
                )
                # Compact fixed-scale response traces, matching the live GUI's units.
                draw = ImageDraw.Draw(rendered)
                draw.rectangle(
                    (214, 4, 355, 113), fill=(17, 18, 20), outline=(110, 115, 120)
                )
                draw.text((219, 7), "FORCE Z [N]", fill=(242, 242, 238))
                draw.text((219, 61), "Z POSITION [mm]", fill=(242, 242, 238))
                for column, low, high, top, color in (
                    (0, -80, 80, 20, (255, 128, 69)),
                    (1, -40, 40, 74, (255, 128, 69)),
                    (2, -40, 40, 74, (242, 242, 238)),
                ):
                    points = []
                    for i, sample in enumerate(admittance_history):
                        x = 219 + round(130 * i / max(1, math.ceil(duration * fps) - 1))
                        y = top + round(
                            34
                            * (1 - np.clip((sample[column] - low) / (high - low), 0, 1))
                        )
                        points.append((x, y))
                    if len(points) > 1:
                        draw.line(points, fill=color, width=2)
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
