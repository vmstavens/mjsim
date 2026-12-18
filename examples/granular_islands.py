"""Four piles of 2D grains: MuJoCo contacts, constraint islands and threads.

Run the viewer to watch the grains settle, or use --benchmark to compare the
same scene with island solving off, on, and on with MuJoCo worker threads.
Use --shared to remove the dividers and let the piles join. In the viewer,
--show-islands colors geoms by their current MuJoCo constraint island.

Each grain is a sphere constrained to a plane, with rotation about its y axis.
This is a simple granular-material demonstration, not calibrated sand.
"""

from __future__ import annotations

import argparse
import math
import time

import mujoco as mj
import mujoco.viewer
import numpy as np

TIMESTEP = 0.002
RADIUS = 0.009
COMPARTMENTS = 4
GRAINS_PER_PILE = 72
CAMERA = ([0, 0, 0.15], 0.96, 90, 0)


class Sim:
    """Native frictional grains in four separate piles or one shared container."""

    def __init__(self, *, islands: bool = True, threads: int = 0, shared: bool = False):
        spec = mj.MjSpec()
        spec.modelname = "granular_islands"
        spec.option.timestep = TIMESTEP
        spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.solver = mj.mjtSolver.mjSOL_CG
        spec.option.iterations = 30
        spec.option.tolerance = 1e-6
        # In MuJoCo 4.x island discovery is enabled unless this bit is set.
        if not islands:
            spec.option.disableflags |= mj.mjtDisableBit.mjDSBL_ISLAND
        spec.stat.center = [0, 0, 0.15]
        spec.stat.extent = 1.0
        spec.visual.global_.azimuth = CAMERA[2]
        spec.visual.global_.elevation = CAMERA[3]
        spec.worldbody.add_light(pos=[0, -1, 1], dir=[0, 0.5, -1], ambient=[0.35] * 3)

        # Static walls do not connect the grains into one constraint island.
        for name, pos, size in (
            ("floor", [0, 0, -0.015], [0.42, 0.03, 0.015]),
            ("left", [-0.4, 0, 0.18], [0.008, 0.03, 0.18]),
            ("right", [0.4, 0, 0.18], [0.008, 0.03, 0.18]),
        ):
            self.add_wall(spec, name, pos, size)
        if not shared:
            for i in range(1, COMPARTMENTS):
                self.add_wall(
                    spec, f"divider_{i}", [-0.4 + i * 0.2, 0, 0.18], [0.008, 0.03, 0.18]
                )

        rng = np.random.default_rng(42)
        for pile in range(COMPARTMENTS):
            for row in range(12):
                for col in range(6):
                    # Stagger the rows, with small offsets to break perfect symmetry.
                    x = -0.4 + pile * 0.2 + 0.026 + col * 0.019 + (row % 2) * 0.0095
                    z = 0.014 + row * 0.017
                    x, z = np.array([x, z]) + rng.uniform(-0.001, 0.001, 2)
                    body = spec.worldbody.add_body(
                        name=f"grain_{pile}_{row}_{col}", pos=[x, 0, z]
                    )
                    body.add_joint(
                        type=mj.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], damping=0.001
                    )
                    body.add_joint(
                        type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=0.001
                    )
                    body.add_joint(
                        type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=1e-7
                    )
                    shade = rng.uniform(0.85, 1.0)
                    body.add_geom(
                        type=mj.mjtGeom.mjGEOM_SPHERE,
                        size=[RADIUS],
                        mass=0.004,
                        rgba=[0.90 * shade, 0.66 * shade, 0.33 * shade, 1],
                        friction=[0.8, 0.005, 0.0001],
                        condim=3,
                        solref=[0.008, 1],
                    )
        self.m = spec.compile()
        self.d = mj.MjData(self.m)
        # The pool belongs to this MjData and is released with it. Zero means
        # no pool; it is distinct from a pool containing one worker thread.
        if threads:
            mj.mju_threadpool(self.d, threads)
        mj.mj_forward(self.m, self.d)

    @staticmethod
    def add_wall(spec: mj.MjSpec, name: str, pos: list, size: list) -> None:
        spec.worldbody.add_geom(
            name=name,
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            rgba=[0.35, 0.39, 0.43, 1],
            friction=[0.8, 0.005, 0.0001],
            condim=3,
            solref=[0.008, 1],
        )

    def step(self) -> None:
        mj.mj_step(self.m, self.d)

    def run_viewer(self, show_islands: bool) -> None:
        print("Use the viewer's 'Island' visualization to color connected contacts.")
        with mujoco.viewer.launch_passive(self.m, self.d) as viewer:
            viewer.cam.lookat[:] = CAMERA[0]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = CAMERA[1:]
            viewer.opt.flags[mj.mjtVisFlag.mjVIS_ISLAND] = show_islands
            while viewer.is_running():
                start = time.perf_counter()
                with viewer.lock():
                    for _ in range(8):
                        self.step()
                viewer.sync()
                time.sleep(max(0.0, 8 * TIMESTEP - (time.perf_counter() - start)))


def benchmark(duration: float, threads: int, shared: bool) -> None:
    """Time equal rollouts after warmup; report the actual discovered islands."""
    print(
        f"{COMPARTMENTS * GRAINS_PER_PILE} grains; "
        f"{'shared tank' if shared else 'separate compartments'}; "
        f"{duration:g} simulated seconds per run after 0.5 s warmup"
    )
    print(
        "mode                     wall time    sim/wall    mean islands    final island sizes (DOFs)"
    )
    for islands, workers in ((False, 0), (False, threads), (True, 0), (True, threads)):
        sim = Sim(islands=islands, threads=workers, shared=shared)
        for _ in range(round(0.5 / TIMESTEP)):
            sim.step()
        island_counts = []
        start = time.perf_counter()
        steps = math.ceil(duration / TIMESTEP)
        for i in range(steps):
            sim.step()
            if i % 20 == 0 and islands:
                island_counts.append(sim.d.nisland)
        elapsed = time.perf_counter() - start
        if any(warning.number for warning in sim.d.warning):
            raise RuntimeError("MuJoCo reported a runtime warning")
        if not np.isfinite(sim.d.qpos).all() or not np.isfinite(sim.d.qvel).all():
            raise RuntimeError("Non-finite simulation state")
        sizes = sorted(sim.d.island_nv[: sim.d.nisland], reverse=True)
        sizes_text = str([int(size) for size in sizes[:6]]) if islands else "—"
        mean_islands = f"{np.mean(island_counts):.1f}" if islands else "—"
        mode = f"islands {'on' if islands else 'off'}, workers {workers}"
        print(
            f"{mode:24} {elapsed:8.3f} s {steps * TIMESTEP / elapsed:8.2f}x "
            f"{mean_islands:>14}    {sizes_text}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Compare island and thread settings headlessly",
    )
    parser.add_argument(
        "--duration", type=float, default=3, help="Simulated seconds per benchmark run"
    )
    parser.add_argument(
        "--threads", type=int, default=4, help="MuJoCo worker threads (default: 4)"
    )
    parser.add_argument(
        "--shared", action="store_true", help="Remove the dividers between piles"
    )
    parser.add_argument(
        "--show-islands",
        action="store_true",
        help="Color by MuJoCo island in the viewer",
    )
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be a positive finite number")
    if args.threads < 0 or (args.benchmark and args.threads == 0):
        parser.error(
            "--threads must be positive for benchmarks, or non-negative for the viewer"
        )
    if args.benchmark:
        benchmark(args.duration, args.threads, args.shared)
    else:
        Sim(threads=args.threads, shared=args.shared).run_viewer(args.show_islands)


if __name__ == "__main__":
    main()
