"""Render the outdoor rover's full loop as a sped-up README preview.

Run with MUJOCO_GL=egl on a headless Linux machine. Pillow is required.
"""

from pathlib import Path

import mujoco as mj
from outdoor_rover import OutdoorRover, follow_track
from PIL import Image


def main():
    fps = 10
    duration = 20
    speed = 2  # Show approximately one 40-second lap in the preview.
    sim = OutdoorRover()
    camera = mj.MjvCamera()
    camera.distance = 2.7
    camera.azimuth = 130
    camera.elevation = -35
    frames = []
    with mj.Renderer(sim.model, height=270, width=360) as renderer:
        for frame in range(duration * fps):
            target = frame * speed / fps
            while sim.data.time < target:
                follow_track(sim)
                sim.step(10)
            camera.lookat[:] = sim.data.body("rover").xpos
            renderer.update_scene(sim.data, camera=camera)
            frames.append(Image.fromarray(renderer.render()))

    samples = frames[::20]
    strip = Image.new("RGB", (120 * len(samples), 90))
    for index, frame in enumerate(samples):
        strip.paste(frame.resize((120, 90)), (120 * index, 0))
    palette = strip.quantize(colors=256)
    frames = [
        frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames
    ]
    output = Path(__file__).resolve().parent / "media" / "outdoor_rover.gif"
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // fps,
        loop=0,
        disposal=2,
        optimize=True,
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
