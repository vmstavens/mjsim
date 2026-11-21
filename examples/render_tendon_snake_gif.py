"""Render the tendon snake and its measurements for the README.

Run from the repository root:
    MUJOCO_GL=egl .venv/bin/python examples/render_tendon_snake_gif.py
The scripted commands are only for this recording; the interactive example
uses the MuJoCo actuation sliders.
"""

from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tendon_snake import SEGMENTS, SnakeSim, demo

OUT = Path(__file__).resolve().parent / "media" / "tendon_snake.gif"
FPS, DURATION = 12, 8
WIDTH, HEIGHT = 840, 630


def graph(draw, box, title, history, columns, colors, ymax, labels, font, small):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=10, fill="#17222e", outline="#455464", width=2)
    draw.text((x0 + 14, y0 + 8), title, font=font, fill="#f2f7fc")
    left, right, top, bottom = x0 + 52, x1 - 15, y0 + 51, y1 - 30
    for i in range(3):
        y = bottom - i * (bottom - top) / 2
        draw.line((left, y, right, y), fill="#43515f", width=1)
        draw.text((x0 + 5, y - 8), f"{ymax * i / 2:.1f}", font=small, fill="#b9c7d2")
    for i in range(5):
        x = left + i * (right - left) / 4
        draw.line((x, top, x, bottom), fill="#364450")
        draw.text((x - 6, bottom + 4), str(i * 2), font=small, fill="#b9c7d2")
    draw.text(
        ((left + right) / 2, bottom + 17),
        "time (s)",
        font=small,
        fill="#b9c7d2",
        anchor="ra",
    )
    if len(history) > 1:
        data = np.asarray(history)
        for col, color in zip(columns, colors):
            points = [
                (
                    left + row[0] / DURATION * (right - left),
                    bottom - min(row[col] / ymax, 1) * (bottom - top),
                )
                for row in data
            ]
            draw.line(points, fill=color, width=3, joint="curve")
    lx = left
    for label, color in zip(labels, colors):
        draw.line((lx, y0 + 39, lx + 14, y0 + 39), fill=color, width=3)
        draw.text((lx + 19, y0 + 31), label, font=small, fill="#e5edf2")
        lx += 80


def main():
    sim = SnakeSim()
    for i in range(SEGMENTS):
        sim.model.geom(f"link_geom_{i}").rgba[3] = 0.25
    option = mj.MjvOption()
    option.flags[mj.mjtVisFlag.mjVIS_TENDON] = True
    camera = mj.MjvCamera()
    camera.lookat[:] = (0.01, 0, 0.33)
    camera.distance = 0.68
    camera.azimuth = 105
    camera.elevation = -10
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 17)
    small = ImageFont.truetype(font_path, 12)
    frames, history = [], []
    sim.model.vis.global_.offheight = HEIGHT
    with mj.Renderer(sim.model, height=HEIGHT, width=500) as renderer:
        for frame in range(FPS * DURATION):
            target = frame / FPS
            while sim.data.time < target:
                demo(sim)
                sim.step()
            _, total, tip = sim.contact_forces()
            history.append(
                (sim.data.time, tip * 1000, total * 1000, *sim.data.actuator_force)
            )
            renderer.update_scene(sim.data, camera=camera, scene_option=option)
            image = Image.new("RGB", (WIDTH, HEIGHT), "#0d151e")
            image.paste(Image.fromarray(renderer.render()), (0, 0))
            draw = ImageDraw.Draw(image)
            draw.text((16, 15), "TENDON-DRIVEN SNAKE", font=font, fill="white")
            draw.text(
                (16, 40),
                "Translucent body reveals tendon paths",
                font=small,
                fill="#e1e9ef",
            )
            peak = max(1.0, max(row[2] for row in history) * 1.2)
            graph(
                draw,
                (500, 18, 830, 305),
                "Contact force  /  mN",
                history,
                (1, 2),
                ("#49c8ff", "#ffb14b"),
                peak,
                ("tip", "body"),
                font,
                small,
            )
            graph(
                draw,
                (500, 320, 830, 610),
                "Tendon tension  /  N",
                history,
                (3, 4, 5, 6),
                ("#49c8ff", "#ffb14b", "#7fe373", "#ee76ae"),
                0.5,
                ("xp", "xm", "yp", "ym"),
                font,
                small,
            )
            frames.append(image.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        OUT,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / FPS),
        loop=0,
        optimize=False,
    )
    print(f"Saved {OUT} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
