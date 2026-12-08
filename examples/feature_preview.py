"""Shared viewer loop and live plots for the small feature previews."""

import argparse
import time
from collections import deque

import mujoco as mj
import numpy as np
from physics.palette import CARBON, CHARCOAL, GRAPHITE, OFF_WHITE, RAISED

BLUE = (0.25, 0.75, 1.0)


class LivePlot:
    """Fixed-scale plot with a six-second rolling window, sampled at 20 Hz."""

    def __init__(self, title, labels, colors, limits):
        self.figure = mj.MjvFigure()
        mj.mjv_defaultFigure(self.figure)
        self.figure.title = title
        self.figure.xlabel = "Seconds ago"
        self.figure.flg_legend = False
        self.figure.flg_extend = False
        self.figure.range[0] = (-6, 0)
        self.figure.range[1] = limits
        self.figure.xformat = "%.0f"
        self.figure.yformat = "%.2f"
        self.figure.linewidth = 2.5
        self.figure.gridsize[:] = (6, 4)
        self.figure.figurergba[:] = CARBON
        self.figure.panergba[:] = CHARCOAL
        self.figure.legendrgba[:] = RAISED
        self.figure.textrgb[:] = OFF_WHITE[:3]
        self.figure.gridrgb[:] = GRAPHITE[:3]
        for i, (label, color) in enumerate(zip(labels, colors, strict=True)):
            self.figure.linename[i] = label
            self.figure.linergb[i] = color[:3]
        self.history = deque(maxlen=121)
        self.nlines = len(labels)

    def update(self, now, measurements):
        if len(measurements) != self.nlines:
            raise ValueError("A measurement is required for every plot line")
        self.history.append((now, *measurements))
        values = np.asarray(self.history)
        for line in range(self.nlines):
            count = len(values)
            self.figure.linepnt[line] = count
            self.figure.linedata[line, : 2 * count : 2] = values[:, 0] - now
            self.figure.linedata[line, 1 : 2 * count : 2] = values[:, line + 1]


def run(model, step, report, description, *, plots, measure, explanation, camera=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--headless", action="store_true", help="run without a viewer")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="simulation time in seconds (default: until closed; 8 s headless)",
    )
    args = parser.parse_args()
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    if args.headless:
        while data.time < (args.duration if args.duration is not None else 8):
            step(model, data)
        if np.any(data.warning.number) or not np.isfinite(data.qpos).all():
            raise RuntimeError("Simulation produced a warning or a non-finite state")
        print(report(model, data))
        return
    import mujoco.viewer

    print(description, flush=True)
    with mujoco.viewer.launch_passive(model, data, show_right_ui=False) as viewer:
        if camera is not None:
            viewer.cam.lookat[:] = camera[0]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = camera[1:]
        next_sample = 0.0
        while viewer.is_running() and (
            args.duration is None or data.time < args.duration
        ):
            start = time.monotonic()
            with viewer.lock():
                for _ in range(max(1, round(0.016 / model.opt.timestep))):
                    step(model, data)
                now = data.time
                if now >= next_sample:
                    samples = measure(model, data)
                    status = report(model, data)
                else:
                    samples = status = None
            if samples is not None:
                for plot, values in zip(plots, samples, strict=True):
                    plot.update(now, values)
                viewer.set_texts(
                    (
                        mj.mjtFontScale.mjFONTSCALE_100,
                        mj.mjtGridPos.mjGRID_TOPLEFT,
                        explanation + "\n" + status,
                        "",
                    )
                )
                while next_sample <= now:
                    next_sample += 0.05
            viewport = viewer.viewport
            # Keep the graphs below the mechanisms; arrange two plots side by side.
            nplots = len(plots)
            width = min(
                520 if nplots == 1 else 420,
                max(0, (viewport.width - 10 * (nplots + 1)) // nplots),
            )
            height = min(260, max(0, int(viewport.height * 0.42) - 10))
            if width >= 100 and height >= 80:
                left = viewport.left + viewport.width - nplots * width - 10 * nplots
                viewer.set_figures(
                    [
                        (
                            mj.MjrRect(
                                left + i * (width + 10),
                                viewport.bottom + 10,
                                width,
                                height,
                            ),
                            plot.figure,
                        )
                        for i, plot in enumerate(plots)
                    ]
                )
            else:
                viewer.clear_figures()
            viewer.sync()
            time.sleep(max(0, 0.016 - (time.monotonic() - start)))
