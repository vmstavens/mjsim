"""Tendon-driven flexible snake with simulated pose and force measurements.

Run: python examples/tendon_snake.py [--headless] [--duration 8] [--csv readings.csv]
The model is illustrative, not a calibrated physical robot. SI units throughout.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np

SEGMENTS = 16
LENGTH = 0.32
TENDONS = ("xp", "xm", "yp", "ym")


def build_spec() -> mj.MjSpec:
    spec = mj.MjSpec()
    spec.modelname = "tendon_snake"
    spec.compiler.degree = False
    spec.option.timestep = 0.001
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.stat.center[:] = [0, 0, 0.25]
    spec.stat.extent = 0.6
    spec.visual.headlight.ambient[:] = [0.5, 0.5, 0.5]
    spec.default.geom.friction[:] = [0.5, 0.01, 0.001]
    spec.default.geom.solref[:] = [0.008, 1]
    spec.default.site.size[:] = [0.001, 0.005, 0.005]
    spec.default.site.rgba[:] = [1, 0.7, 0.1, 0]
    world = spec.worldbody
    world.add_light(pos=[0, -0.5, 1])
    world.add_geom(
        name="floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[1, 1, 0.01],
        rgba=[0.25, 0.27, 0.3, 1],
        contype=2,
        conaffinity=1,
    )
    world.add_geom(
        name="obstacle",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        pos=[0.045, 0, 0.17],
        size=[0.025, 0, 0],
        rgba=[0.85, 0.35, 0.15, 1],
        contype=2,
        conaffinity=1,
    )
    parent = world.add_body(name="base", pos=[0, 0, 0.5])
    parent.add_geom(
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        size=[0.013, 0.015, 0],
        mass=0.05,
        rgba=[0.2, 0.2, 0.25, 1],
        contype=0,
        conaffinity=0,
    )
    segment = LENGTH / SEGMENTS
    for i in range(SEGMENTS):
        body = parent.add_body(
            name=f"link_{i}", pos=[0, 0, -segment if i else 0], gravcomp=1
        )
        body.add_joint(
            name=f"joint_{i}",
            type=mj.mjtJoint.mjJNT_BALL,
            stiffness=[0.025, 0, 0],
            damping=[0.001, 0, 0],
            armature=0.000001,
            limited=True,
            range=[0, 0.45],
        )
        body.add_geom(
            name=f"link_geom_{i}",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            size=[0.004, 0, 0],
            fromto=[0, 0, 0, 0, 0, -segment],
            density=1000,
            rgba=[0.2, 0.55, 0.8, 1],
            contype=1,
            conaffinity=2,
        )
        body.add_site(
            name=f"pose_{i}",
            pos=[0, 0, -segment],
            size=[0.002, 0.005, 0.005],
            rgba=[0.9, 0.9, 0.2, 1],
        )
        for name, x, y in (("xp", 1, 0), ("xm", -1, 0), ("yp", 0, 1), ("ym", 0, -1)):
            if i == 0:
                parent.add_site(name=f"guide_{name}_0", pos=[x * 0.003, y * 0.003, 0])
            body.add_site(
                name=f"guide_{name}_{i + 1}", pos=[x * 0.003, y * 0.003, -segment]
            )
        parent = body
    for i in range(SEGMENTS):
        for prefix, sensor_type in (
            ("position", mj.mjtSensor.mjSENS_FRAMEPOS),
            ("orientation", mj.mjtSensor.mjSENS_FRAMEQUAT),
        ):
            spec.add_sensor(
                name=f"{prefix}_{i}",
                type=sensor_type,
                objtype=mj.mjtObj.mjOBJ_SITE,
                objname=f"pose_{i}",
            )
    for name in TENDONS:
        tendon = spec.add_tendon(
            name=f"tendon_{name}", width=0.0004, rgba=[0.95, 0.65, 0.1, 1]
        )
        for i in range(SEGMENTS + 1):
            tendon.wrap_site(f"guide_{name}_{i}")
        actuator = spec.add_actuator(
            name=f"pull_{name}",
            trntype=mj.mjtTrn.mjTRN_TENDON,
            target=f"tendon_{name}",
            gear=[-1, 0, 0, 0, 0, 0],
            ctrllimited=True,
            ctrlrange=[0, 0.5],
        )
        actuator.set_to_motor()
        spec.add_sensor(
            name=f"length_{name}",
            type=mj.mjtSensor.mjSENS_TENDONPOS,
            objtype=mj.mjtObj.mjOBJ_TENDON,
            objname=f"tendon_{name}",
        )
        spec.add_sensor(
            name=f"tension_{name}",
            type=mj.mjtSensor.mjSENS_ACTUATORFRC,
            objtype=mj.mjtObj.mjOBJ_ACTUATOR,
            objname=f"pull_{name}",
        )
    return spec


def build_model() -> mj.MjModel:
    return build_spec().compile()


class SnakeSim:
    def __init__(self):
        self.model = build_model()
        self.data = mj.MjData(self.model)
        self.robot_geoms = {
            self.model.geom(f"link_geom_{i}").id for i in range(SEGMENTS)
        }
        mj.mj_forward(self.model, self.data)

    def command(self, tensions):
        values = np.asarray(tensions, dtype=float)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError("Expected four finite tendon tensions in newtons")
        self.data.ctrl[:] = np.clip(values, 0, 0.5)

    def step(self, count=1):
        mj.mj_step(self.model, self.data, nstep=count)
        mj.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or np.any(self.data.warning.number):
            raise RuntimeError("Non-finite state or MuJoCo warning")

    def contact_forces(self):
        """Count contacts and sum normal forces on the whole body and last link."""
        total = tip = 0.0
        count = 0
        wrench = np.zeros(6)
        tip_geom = self.model.geom(f"link_geom_{SEGMENTS - 1}").id
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 in self.robot_geoms) != (c.geom2 in self.robot_geoms):
                mj.mj_contactForce(self.model, self.data, i, wrench)
                force = max(0.0, float(wrench[0]))
                total += force
                if tip_geom in (c.geom1, c.geom2):
                    tip += force
                count += 1
        return count, total, tip

    def readings(self):
        """World-frame poses, drive forces and summed normal contact force in SI units.

        Contact force is a simulator-derived measurement, not a physical tip sensor.
        Quaternion order is w, x, y, z. Actuator force equals tendon pull for gear -1.
        """
        poses = [
            (
                self.data.sensor(f"position_{i}").data.copy(),
                self.data.sensor(f"orientation_{i}").data.copy(),
            )
            for i in range(SEGMENTS)
        ]
        tensions = np.array(
            [self.data.sensor(f"tension_{name}").data[0] for name in TENDONS]
        )
        lengths = np.array(
            [self.data.sensor(f"length_{name}").data[0] for name in TENDONS]
        )
        contacts, normal_force, _ = self.contact_forces()
        return poses, tensions, lengths, contacts, normal_force


def demo(sim):
    # Smoothly bend toward the obstacle, release, then bend in the other axis.
    t = sim.data.time
    x = 0.45 * max(0.0, np.sin(2 * np.pi * t / 8))
    y = 0.35 * max(0.0, -np.sin(2 * np.pi * t / 8))
    sim.command((x, 0, y, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional run duration in seconds (headless default: 8)",
    )
    parser.add_argument("--csv", type=Path, help="Write sampled readings to a CSV file")
    args = parser.parse_args()
    if args.duration is not None and (
        not np.isfinite(args.duration) or args.duration <= 0
    ):
        parser.error("--duration must be finite and positive")
    sim = SnakeSim()
    stream = args.csv.open("w", newline="") if args.csv else None
    writer = csv.writer(stream) if stream else None
    if writer:
        writer.writerow(
            [
                "time_s",
                "station",
                "x_m",
                "y_m",
                "z_m",
                "qw",
                "qx",
                "qy",
                "qz",
                *[f"tension_{n}_N" for n in TENDONS],
                *[f"length_{n}_m" for n in TENDONS],
                "contact_count",
                "normal_contact_force_N",
                "tip_normal_contact_force_N",
            ]
        )

    def sample():
        poses, tensions, lengths, contacts, force = sim.readings()
        if writer:
            for i, (position, quat) in enumerate(poses):
                writer.writerow(
                    [
                        sim.data.time,
                        i,
                        *position,
                        *quat,
                        *tensions,
                        *lengths,
                        contacts,
                        force,
                        sim.contact_forces()[2],
                    ]
                )
        return poses[-1][0], force

    try:
        if args.headless:
            steps = int(np.ceil((args.duration or 8.0) / sim.model.opt.timestep))
            peak = 0.0
            for i in range(steps):
                sim.step()
                if i % 100 == 0 or i == steps - 1:
                    tip, force = sample()
                    peak = max(peak, force)
            print(
                f"time={sim.data.time:.3f} s, tip={tip.round(4)} m, peak sampled normal contact force={peak:.4f} N"
            )
        else:
            # Locally generated MuJoCo stubs omit the Python viewer module.
            import mujoco.viewer  # ty: ignore[import-not-found]

            history = deque(maxlen=400)
            force_fig = mj.MjvFigure()
            tension_fig = mj.MjvFigure()
            for figure, title, names in (
                (force_fig, "Contact normal force (mN)", ("Tip link", "Whole body")),
                (tension_fig, "Tendon tension (N)", TENDONS),
            ):
                mj.mjv_defaultFigure(figure)
                figure.title = title
                figure.xlabel = "Seconds ago"
                figure.flg_extend = 0
                figure.range[0] = (-20, 0)
                figure.range[1] = (0, 1)
                figure.xformat = "%.0f"
                figure.yformat = "%.3f"
                figure.linewidth = 2.5
                figure.gridsize[:] = (5, 4)
                figure.figurergba[:] = (0.07, 0.09, 0.13, 0.95)
                figure.panergba[:] = (0.12, 0.15, 0.20, 1)
                figure.legendrgba[:] = (0.07, 0.09, 0.13, 0.8)
                figure.gridrgb[:] = (0.32, 0.36, 0.42)
                figure.textrgb[:] = (0.95, 0.95, 0.95)
                figure.linergb[:4] = (
                    (0.25, 0.8, 1.0),
                    (1.0, 0.65, 0.25),
                    (0.55, 0.9, 0.45),
                    (0.95, 0.45, 0.65),
                )
                for index, name in enumerate(names):
                    figure.linename[index] = name
            print(
                "Use the actuator sliders in the right-hand MuJoCo panel to pull the tendons."
            )
            with mujoco.viewer.launch_passive(
                sim.model, sim.data, show_right_ui=True
            ) as viewer:
                viewer.cam.lookat[:] = [0, 0, 0.3]
                viewer.cam.distance = 0.8
                viewer.cam.azimuth = 100
                viewer.cam.elevation = -15
                next_sample = 0.0
                while viewer.is_running() and (
                    args.duration is None or sim.data.time < args.duration
                ):
                    start = time.monotonic()
                    overlay = None
                    with viewer.lock():
                        sim.step(10)
                        if sim.data.time >= next_sample:
                            tip, force = sample()
                            tip_force = sim.contact_forces()[2]
                            history.append(
                                (
                                    sim.data.time,
                                    tip_force,
                                    force,
                                    *sim.data.actuator_force.copy(),
                                )
                            )
                            values = np.asarray(history)
                            # Display contact forces in mN and fit the current
                            # 20-second window, keeping a small nonzero range.
                            values[:, 1:3] *= 1000
                            force_fig.range[1] = (
                                0,
                                max(1.0, float(np.max(values[:, 1:3])) * 1.2),
                            )
                            tension_fig.range[1] = (0, 0.5)
                            for figure, columns in (
                                (force_fig, (1, 2)),
                                (tension_fig, (3, 4, 5, 6)),
                            ):
                                for line, column in enumerate(columns):
                                    figure.linepnt[line] = len(values)
                                    figure.linedata[line, : 2 * len(values) : 2] = (
                                        values[:, 0] - sim.data.time
                                    )
                                    figure.linedata[line, 1 : 2 * len(values) : 2] = (
                                        values[:, column]
                                    )
                            overlay = (
                                mj.mjtFontScale.mjFONTSCALE_100,
                                mj.mjtGridPos.mjGRID_TOPLEFT,
                                f"Use the Actuation sliders to steer\nTime: {sim.data.time:.1f} s | Tip: {tip.round(3)} m | Tip contact: {tip_force:.3f} N",
                                "",
                            )
                            next_sample = sim.data.time + 0.05
                    viewport = viewer.viewport
                    width = min(540, max(240, viewport.width // 2))
                    height = min(240, max(120, viewport.height // 3))
                    viewer.set_figures(
                        [
                            (
                                mj.MjrRect(
                                    viewport.left + viewport.width - width,
                                    viewport.bottom,
                                    width,
                                    height,
                                ),
                                force_fig,
                            ),
                            (
                                mj.MjrRect(
                                    viewport.left + viewport.width - width,
                                    viewport.bottom + height,
                                    width,
                                    height,
                                ),
                                tension_fig,
                            ),
                        ]
                    )
                    if overlay is not None:
                        viewer.set_texts(overlay)
                    viewer.sync()
                    time.sleep(max(0, 0.01 - (time.monotonic() - start)))
    finally:
        if stream:
            stream.close()


if __name__ == "__main__":
    main()
