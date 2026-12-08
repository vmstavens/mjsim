"""Render the snap-fit opening and a large force graph to an H.264 MP4.

MUJOCO_GL=egl uv run python examples/render_snap_fit.py
Requires ffmpeg on PATH. The opening sequence is specific to this video.
"""

import argparse
import csv
import shutil
import subprocess
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np
from physics.palette import CARBON, CHARCOAL, FLAME, GRAPHITE, OFF_WHITE, RAISED
from snap_fit import apply_theme, build_spec, finger_force


class OpeningPlan:
    """Press using the measured finger, then assist lifting with a bounded torque."""

    def __init__(self, model):
        self.model = model
        self.mocap = model.body("finger_mocap").mocapid[0]
        hinge = model.joint("lid_hinge")
        self.qpos = hinge.qposadr[0]
        self.dof = hinge.dofadr[0]
        self.pivot = model.body("lid").pos.copy()
        self.press_position = np.array([0.128, 0, 0.156])
        self.torque_limit = 0.045  # N m; separate from the plotted finger force.
        self.running = False
        self.phase = "Ready"

    def start(self, data):
        # Replay always starts from the same closed, unperturbed model.
        mj.mj_resetData(self.model, data)
        mj.mj_forward(self.model, data)
        self.start_position = data.mocap_pos[self.mocap].copy()
        self.running = True
        self.phase = "Settling"

    def stop(self, data):
        self.running = False
        self.phase = "Manual"
        data.qfrc_applied[self.dof] = 0

    @staticmethod
    def smooth(value):
        value = np.clip(value, 0, 1)
        return value * value * (3 - 2 * value)

    def update(self, data):
        if not self.running:
            return
        t = data.time
        angle = 0.0
        data.qfrc_applied[self.dof] = 0
        if t < 1:
            self.phase = "Settling"
            position = self.start_position
        elif t < 4:
            self.phase = "Pressing" if t < 3 else "Holding press"
            blend = self.smooth((t - 1) / 2)
            position = self.start_position + blend * (
                self.press_position - self.start_position
            )
        else:
            self.phase = "Opening" if t < 9 else "Open"
            target = 1.05 * self.smooth((t - 4) / 5)
            angle = float(data.qpos[self.qpos])
            torque = 0.4 * (target - angle) - 0.02 * data.qvel[self.dof]
            data.qfrc_applied[self.dof] = np.clip(torque, 0, self.torque_limit)
            # Follow the actual lid angle while retaining the inward squeeze.
            dx, dy, dz = self.press_position - self.pivot
            c, s = np.cos(angle), np.sin(angle)
            position = self.pivot + [c * dx - s * dz, dy, s * dx + c * dz]
        data.mocap_pos[self.mocap] = position
        data.mocap_quat[self.mocap] = [np.cos(angle / 2), 0, -np.sin(angle / 2), 0]


class ForcePlot:
    """Recent load-cell force; peak includes every physics step."""

    def __init__(self, window=5):
        self.window = window
        self.figure = mj.MjvFigure()
        mj.mjv_defaultFigure(self.figure)
        self.figure.xlabel = "Time (s)"
        self.figure.flg_legend = True
        self.figure.flg_extend = False
        self.figure.linewidth = 3
        self.figure.yformat = "%.2f"
        self.figure.linename[0] = "|F| (N)"
        self.figure.linename[1] = "Left press (N)"
        self.figure.linergb[0] = FLAME[:3]
        self.figure.linergb[1] = OFF_WHITE[:3]
        self.figure.figurergba = CARBON
        self.figure.panergba = CHARCOAL
        self.figure.legendrgba = RAISED
        self.figure.textrgb = OFF_WHITE[:3]
        self.figure.gridrgb = GRAPHITE[:3]
        self.history = deque(maxlen=1000)
        self.clear()

    def clear(self):
        self.history.clear()
        self.force = np.zeros(3)
        self.peak = 0.0
        self.figure.linepnt[:] = 0

    def observe(self, force):
        self.force = force
        self.peak = max(self.peak, float(np.linalg.norm(force)))

    def update(self, now, phase="Finger"):
        magnitude = float(np.linalg.norm(self.force))
        self.history.append((now, magnitude, max(0.0, -self.force[0])))
        while self.history and self.history[0][0] < now - self.window:
            self.history.popleft()
        rows = np.asarray(self.history)
        for line in range(2):
            self.figure.linepnt[line] = len(rows)
            self.figure.linedata[line, : 2 * len(rows)] = np.column_stack(
                [rows[:, 0] - now, rows[:, line + 1]]
            ).ravel()
        self.figure.range[0] = [-self.window, 0]
        self.figure.range[1] = [0, max(0.1, float(rows[:, 1:].max()) * 1.15)]
        self.figure.title = f"{phase}: {magnitude:.3f} N | peak {self.peak:.3f} N"


def render_video(output: Path, duration: float = 11, fps: int = 30):
    encoder = shutil.which("ffmpeg")
    if encoder is None:
        raise RuntimeError("ffmpeg is required to encode the video")
    width, height = 1280, 720
    spec = build_spec()
    spec.visual.global_.offwidth = width
    spec.visual.global_.offheight = height
    spec.visual.headlight.ambient = [0.5, 0.5, 0.5]
    model = spec.compile()
    apply_theme(model)
    data = mj.MjData(model)
    plan = OpeningPlan(model)
    plan.start(data)
    plot = ForcePlot(window=12)
    camera = mj.MjvCamera()
    camera.lookat[:] = [0.005, 0, 0.18]
    camera.distance = 0.53
    camera.azimuth = 90
    camera.elevation = -8
    scene = mj.MjvScene(model, maxgeom=2000)
    option = mj.MjvOption()
    full = mj.MjrRect(0, 0, width, height)
    view = mj.MjrRect(0, 0, 740, height)
    chart = mj.MjrRect(740, 175, 540, 425)
    panel = mj.MjrRect(755, 10, 510, 155)
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    history = []
    output.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        [
            encoder,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        stdin=subprocess.PIPE,
    )
    gl = mj.GLContext(width, height)
    gl.make_current()
    context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_200)
    mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, context)
    try:
        for frame in range(round(duration * fps)):
            target_step = round(frame / fps / model.opt.timestep)
            while data.time + model.opt.timestep / 2 < target_step * model.opt.timestep:
                plan.update(data)
                mj.mj_step(model, data)
                force = finger_force(model, data)
                plot.observe(force)
                history.append(
                    (data.time, *force, np.linalg.norm(force), data.qpos[plan.qpos])
                )
                if np.any(data.warning.number):
                    raise RuntimeError(f"Simulation warning at {data.time:.3f} s")
            plot.update(data.time, plan.phase)
            # Video uses elapsed time so the whole opening stays on the graph.
            for line in range(2):
                count = plot.figure.linepnt[line]
                plot.figure.linedata[line, : 2 * count : 2] += data.time
            plot.figure.range[0] = [0, duration]
            mj.mjv_updateScene(
                model, data, option, None, camera, mj.mjtCatBit.mjCAT_ALL, scene
            )
            mj.mjr_rectangle(full, *CARBON)
            mj.mjr_render(view, scene, context)
            mj.mjr_figure(chart, plot.figure, context)
            mj.mjr_overlay(
                mj.mjtFont.mjFONT_NORMAL,
                mj.mjtGridPos.mjGRID_TOPLEFT,
                view,
                f"Snap fit | {plan.phase}\nTime: {data.time:.2f} s",
                "",
                context,
            )
            mj.mjr_overlay(
                mj.mjtFont.mjFONT_NORMAL,
                mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                panel,
                f"Lid angle: {np.degrees(data.qpos[plan.qpos]):.1f} deg\n"
                "Measured finger load only\nHinge assist: max 0.045 Nm\n(not included in force graph)",
                "",
                context,
            )
            mj.mjr_readPixels(pixels, None, full, context)
            process.stdin.write(np.flipud(pixels).tobytes())
            if frame % fps == 0:
                print(f"Rendered {frame / fps:.0f}/{duration:.0f} s", flush=True)
    finally:
        process.stdin.close()
        returncode = process.wait()
        context.free()
        gl.free()
    if returncode:
        raise RuntimeError(f"ffmpeg exited with status {returncode}")
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "fx_N", "fy_N", "fz_N", "force_N", "lid_angle_rad"])
        writer.writerows(history)
    print(f"Saved {output} and {csv_path}; peak finger force {plot.peak:.3f} N")


def render_gif(video: Path):
    """Use the model view for a readable 4:3 README thumbnail."""
    output = video.with_name("snap_fit.gif")
    filters = (
        "fps=12,crop=740:720:0:0,"
        "scale=360:270:force_original_aspect_ratio=decrease,"
        "pad=360:270:(ow-iw)/2:(oh-ih)/2:color=0x111214,split[a][b];"
        "[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a"
    )
    subprocess.run(
        [
            shutil.which("ffmpeg"),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video),
            "-filter_complex",
            filters,
            "-loop",
            "0",
            str(output),
        ],
        check=True,
    )
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "media" / "snap_fit_opening.mp4",
    )
    args = parser.parse_args()
    render_video(args.output)
    render_gif(args.output)


if __name__ == "__main__":
    main()
