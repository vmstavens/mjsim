"""Export an insertion and gentle steering sequence using the real simulation.

Requires ffmpeg on PATH. For headless Linux rendering:
MUJOCO_GL=egl uv run python examples/render_bronchoscope_video.py

This separate exporter leaves the interactive viewer's manual controls unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from bronchoscope import CAMERA_NAME, BronchoscopeSim, default_airway
from physics.palette import CARBON, COOL_GRAY, FLAME, GRAPHITE, OFF_WHITE, rgb8

DURATION = 32.0
WIDTH, HEIGHT = 1280, 720


def smooth(time: float, start: float, end: float) -> float:
    u = np.clip((time - start) / (end - start), 0.0, 1.0)
    return float(u**3 * (10 + u * (-15 + 6 * u)))


def drive(sim: BronchoscopeSim) -> None:
    """Insert, establish a slight bend, then rotate while advancing farther."""
    time = sim.data.time
    depth = 0.060 * smooth(time, 1, 17) + 0.015 * smooth(time, 20, 29)
    rotation = 0.65 * smooth(time, 19, 28)
    tension = 0.20 * smooth(time, 15, 21)
    sim.command(-depth, rotation, (tension, 0, 0, 0))


def advance(sim: BronchoscopeSim, time: float, peaks: np.ndarray) -> None:
    """Keep physics at 1 kHz and update commands at least every 10 ms."""
    while sim.data.time < time - 1e-9:
        drive(sim)
        steps = min(
            10, math.ceil((time - sim.data.time - 1e-9) / sim.model.opt.timestep)
        )
        sim.step(max(1, steps))
        peaks[:] = np.maximum(peaks, sim.wall_contact_stats())


def text(frame: np.ndarray, label: str, x: int, y: int, scale=0.55, color=OFF_WHITE):
    # Frames stay RGB throughout; OpenCV drawing colors are channel values only.
    cv2.putText(
        frame,
        label,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        rgb8(color),
        1,
        cv2.LINE_AA,
    )


def compose(
    sim: BronchoscopeSim,
    overview: mj.Renderer,
    endoscope: mj.Renderer,
    camera: mj.MjvCamera,
) -> np.ndarray:
    frame = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[:] = rgb8(CARBON)
    text(frame, "BRONCHOSCOPE", 32, 38, 0.8)
    text(frame, "Insertion + tendon steering", 32, 66, color=COOL_GRAY)
    cv2.line(frame, (32, 82), (1248, 82), rgb8(GRAPHITE), 1)
    text(frame, "OUTSIDE VIEW / TRANSLUCENT AIRWAY", 32, 109, 0.47)
    text(frame, "TIP CAMERA", 656, 109, 0.47)

    # Only the overview scene becomes translucent: the physics surface and
    # opaque, textured endoscope scene keep their original properties.
    overview.update_scene(sim.data, camera=camera)
    overview.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    overview.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
    for geom in overview.scene.geoms[: overview.scene.ngeom]:
        if geom.objtype == mj.mjtObj.mjOBJ_GEOM and geom.objid == sim.airway_id:
            geom.rgba[3] = 0.17
    frame[124:664, 32:632] = overview.render()

    endoscope.update_scene(sim.data, camera=CAMERA_NAME)
    endoscope.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    endoscope.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
    frame[124:574, 656:1256] = endoscope.render()
    depth = max(0.0, -float(sim.data.joint("insertion").qpos[0]) * 1000)
    angle = np.degrees(float(sim.data.joint("rotation").qpos[0]))
    text(frame, f"ADVANCE  {depth:5.1f} mm", 656, 611, 0.60)
    text(frame, f"TURN  {angle:4.1f} deg", 979, 611, 0.60)
    text(frame, f"Tendon pull  {sim.data.ctrl[2]:.2f} N", 656, 642, color=COOL_GRAY)
    stage = (
        "Approach"
        if sim.data.time < 1
        else "Slow insertion"
        if sim.data.time < 15
        else "Apply gentle bend"
        if sim.data.time < 20
        else "Turn + advance"
        if sim.data.time < 29
        else "Hold position"
    )
    text(frame, stage, 32, 701, 0.55, FLAME)
    text(frame, "Wall collisions enabled", 656, 701, 0.48, COOL_GRAY)
    text(frame, f"{sim.data.time:04.1f} / {DURATION:.0f} s", 1130, 701, 0.48, COOL_GRAY)
    return frame


def overview_camera() -> mj.MjvCamera:
    camera = mj.MjvCamera()
    camera.azimuth = 105
    camera.elevation = -12
    camera.distance = 0.93
    camera.lookat[:] = [0, 0.025, 0.32]
    return camera


def render(output: Path, fps: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Install ffmpeg to encode the MP4 video")
    sim = BronchoscopeSim(default_airway())
    if sim.wall_id < 0:
        raise RuntimeError("The airway collision mesh is required for this recording")
    camera = overview_camera()
    peaks = np.zeros(3)
    frames = round(DURATION * fps)
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.stem + ".partial.mp4")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    try:
        with (
            mj.Renderer(sim.model, height=540, width=600) as overview,
            mj.Renderer(sim.model, height=450, width=600) as endoscope,
            tempfile.TemporaryFile() as errors,
        ):
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            try:
                for index in range(frames):
                    advance(sim, index / fps, peaks)
                    process.stdin.write(
                        compose(sim, overview, endoscope, camera).tobytes()
                    )
                    if index % (4 * fps) == 0:
                        print(
                            f"Rendered {index / fps:.0f}/{DURATION:.0f} seconds",
                            flush=True,
                        )
                process.stdin.close()
                if process.wait() != 0:
                    errors.seek(0)
                    raise RuntimeError(errors.read().decode(errors="replace"))
            except BaseException:
                process.kill()
                process.wait()
                raise
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)

    report = {
        "video": output.name,
        "duration_seconds": DURATION,
        "fps": fps,
        "frames": frames,
        "resolution": [WIDTH, HEIGHT],
        "final_advance_mm": -float(sim.data.joint("insertion").qpos[0]) * 1000,
        "final_rotation_degrees": float(np.degrees(sim.data.joint("rotation").qpos[0])),
        "final_tendon_pull_newtons": float(sim.data.ctrl[2]),
        "wall_collisions_enabled": sim.wall_id >= 0,
        "peak_wall_contacts": int(peaks[0]),
        "peak_wall_normal_force_newtons": float(peaks[1]),
        "peak_wall_penetration_mm": float(peaks[2] * 1000),
        "mujoco_warning_count": int(sim.data.warning.number.sum()),
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved {output} ({output.stat().st_size / 1024**2:.1f} MiB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "tmp"
        / "bronchoscope_insertion.mp4",
    )
    parser.add_argument("--fps", type=int, choices=(24, 30, 60), default=24)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must have an .mp4 extension")
    render(args.output, args.fps)


if __name__ == "__main__":
    main()
