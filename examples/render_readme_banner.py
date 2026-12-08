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
SIZE = (1240, 250)
FRAMES = 60
FPS = 10
SOURCES = ("outdoor_rover.gif", "surface_boat.gif", "shadow_hand_tendon.gif")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--font", default="Inter-Black.otf", help="Inter Black font file"
    )
    parser.add_argument("--output", type=Path, default=MEDIA / "readme_banner.webp")
    args = parser.parse_args()

    font = ImageFont.truetype(args.font, 210)
    mask = Image.new("L", SIZE)
    draw = ImageDraw.Draw(mask)
    bounds = draw.textbbox((0, 0), "mjsim", font=font)
    x = (SIZE[0] - (bounds[2] - bounds[0])) // 2
    y = (220 - (bounds[3] - bounds[1])) // 2 - bounds[1]
    draw.text((x, y), "mjsim", font=font, fill=255)
    outline = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(7)), mask)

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
            panel_width = math.ceil((bounds[2] - bounds[0]) / len(clips))
            panel = ImageOps.fit(
                frame, (panel_width, SIZE[1]), method=Image.Resampling.LANCZOS
            )
            footage.paste(panel, (x + column * panel_width, 0))
        banner = Image.new("RGB", SIZE, (17, 18, 22))
        banner.paste((255, 135, 76), (0, 0, *SIZE), outline)
        banner.paste(footage, (0, 0), mask)
        draw = ImageDraw.Draw(banner)
        draw.line((x, 234, SIZE[0] - x, 234), fill=(71, 66, 63), width=2)
        point = int(
            x + (SIZE[0] - 2 * x) * (1 - math.cos(index * 2 * math.pi / FRAMES)) / 2
        )
        draw.ellipse((point - 3, 231, point + 3, 237), fill=(255, 135, 76))
        frames.append(banner)

    # WebP keeps full-color frames and avoids GIF palette banding.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // FPS,
        loop=0,
        quality=92,
        method=4,
    )
    print(f"{args.output}: {args.output.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
