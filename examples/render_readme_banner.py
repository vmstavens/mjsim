"""Build the animated README wordmark from existing simulation previews.

Requires Pillow and an installed Inter Black font. Use --font to select a font
file explicitly, for example when it is not installed system-wide.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import (
    Image,
    ImageChops,
    ImageDraw,
    ImageEnhance,
    ImageFilter,
    ImageFont,
    ImageOps,
)

MEDIA = Path(__file__).resolve().parent / "media"
SIZE = (620, 190)
FRAMES = 60
FPS = 10
SOURCES = ("outdoor_rover.gif", "surface_boat.gif", "shadow_hand_tendon.gif")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--font", default="Inter-Black.otf", help="Inter Black font file"
    )
    parser.add_argument("--output", type=Path, default=MEDIA / "readme_banner.gif")
    args = parser.parse_args()

    font = ImageFont.truetype(args.font, 145)
    mask = Image.new("L", SIZE)
    draw = ImageDraw.Draw(mask)
    bounds = draw.textbbox((0, 0), "mjsim", font=font)
    x = (SIZE[0] - (bounds[2] - bounds[0])) // 2
    y = (155 - (bounds[3] - bounds[1])) // 2 - bounds[1] + 5
    draw.text((x, y), "mjsim", font=font, fill=255)
    outline = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(5)), mask)

    clips = []
    for name in SOURCES:
        image = Image.open(MEDIA / name)
        duration = image.info.get("duration", 100)
        clip = []
        for index in range(FRAMES):
            image.seek(int(index * (1000 / FPS) / duration) % image.n_frames)
            frame = ImageEnhance.Brightness(image.convert("RGB")).enhance(1.25)
            frame = ImageEnhance.Color(frame).enhance(1.12)
            clip.append(frame)
        clips.append(clip)

    frames = []
    for index in range(FRAMES):
        # Blend the end back toward the start to make the loop less abrupt.
        fade = max(0.0, (index - (FRAMES - 8)) / 8)
        footage = Image.new("RGB", SIZE, (17, 18, 22))
        for column, clip in enumerate(clips):
            frame = clip[index]
            if fade:
                frame = Image.blend(frame, clip[index - (FRAMES - 8)], fade)
            panel = ImageOps.fit(frame, (207, SIZE[1]), method=Image.Resampling.LANCZOS)
            footage.paste(panel, (column * 207, 0))
        banner = Image.new("RGB", SIZE, (17, 18, 22))
        banner.paste((255, 135, 76), (0, 0, *SIZE), outline)
        banner.paste(footage, (0, 0), mask)
        draw = ImageDraw.Draw(banner)
        draw.line((x, 176, SIZE[0] - x, 176), fill=(71, 66, 63), width=1)
        point = int(
            x + (SIZE[0] - 2 * x) * (1 - math.cos(index * 2 * math.pi / FRAMES)) / 2
        )
        draw.ellipse((point - 2, 174, point + 2, 178), fill=(255, 135, 76))
        frames.append(banner)

    # A shared palette keeps colors consistent and reduces GIF size.
    samples = Image.new("RGB", (124 * 10, 38))
    for index in range(10):
        samples.paste(frames[index * FRAMES // 10].resize((124, 38)), (124 * index, 0))
    palette = samples.quantize(colors=256)
    frames = [
        frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // FPS,
        loop=0,
        disposal=2,
        optimize=True,
    )
    print(f"{args.output}: {args.output.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
