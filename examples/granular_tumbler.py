"""Compare grain friction in four closed, rotating containers.

Each container starts with the same 2D arrangement of spheres. MuJoCo handles
all grain/grain and grain/wall contacts. The containers have independent hinges,
so their contact networks can form separate constraint islands. Friction here
is a sliding-friction coefficient, not liquid viscosity or calibrated sand.

Run normally for an automatic half-turn and return. With --manual, use the
viewer Actuation sliders instead. Use --headless to time the rotating scene;
--threads and --no-islands allow comparisons of MuJoCo's solver settings.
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
FRICTIONS = (0.3, 0.5, 0.8, 1.4)  # left to right, dimensionless sliding friction
CENTERS = (-0.54, -0.18, 0.18, 0.54)
CAMERA = ([0, 0, 0.24], 1.45, 90, 0)


def target_angle(time_seconds: float) -> float:
    """Settle for one second, turn 180 degrees, then return smoothly."""
    phase = max(0.0, time_seconds - 1.0) % 6.0
    return 0.5 * np.pi * (1.0 - np.cos(2.0 * np.pi * phase / 6.0))


class Sim:
    """Four independent tumblers, differing only in contact friction."""

    def __init__(self, *, islands: bool = True, threads: int = 0, manual: bool = False):
        self.manual = manual
        spec = mj.MjSpec()
        spec.modelname = "granular_tumbler"
        spec.option.timestep = TIMESTEP
        spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.solver = mj.mjtSolver.mjSOL_CG
        spec.option.iterations = 30
        spec.option.tolerance = 1e-6
        if not islands:
            spec.option.disableflags |= mj.mjtDisableBit.mjDSBL_ISLAND
        spec.stat.center = [0, 0, 0.24]
        spec.stat.extent = 1.7
        spec.visual.global_.azimuth = CAMERA[2]
        spec.visual.global_.elevation = CAMERA[3]
        spec.worldbody.add_light(pos=[0, -1, 1], dir=[0, 0.5, -1], ambient=[0.35] * 3)

        # Identical local positions in every container, including the small jitter.
        rng = np.random.default_rng(42)
        positions = []
        for row in range(12):
            for col in range(6):
                x = -0.07 + col * 0.019 + (row % 2) * 0.0095
                z = -0.10 + row * 0.017
                positions.append(np.array([x, z]) + rng.uniform(-0.001, 0.001, 2))

        for index, (center, friction) in enumerate(zip(CENTERS, FRICTIONS)):
            # Different collision bits keep independent containers independent.
            mask = 1 << index
            contact_friction = [friction, 0.005, 0.0001]
            container = spec.worldbody.add_body(
                name=f"container_{index}", pos=[center, 0, 0.24]
            )
            container.add_joint(
                name=f"hinge_{index}",
                type=mj.mjtJoint.mjJNT_HINGE,
                axis=[0, 1, 0],
                damping=0.1,
            )
            for name, pos, size in (
                ("bottom", [0, 0, -0.12], [0.1, 0.03, 0.008]),
                ("lid", [0, 0, 0.12], [0.1, 0.03, 0.008]),
                ("left", [-0.1, 0, 0], [0.008, 0.03, 0.12]),
                ("right", [0.1, 0, 0], [0.008, 0.03, 0.12]),
            ):
                container.add_geom(
                    name=f"{name}_{index}",
                    type=mj.mjtGeom.mjGEOM_BOX,
                    pos=pos,
                    size=size,
                    mass=0.1,
                    rgba=[0.43, 0.47, 0.50, 1],
                    contype=mask,
                    conaffinity=mask,
                    friction=contact_friction,
                    condim=3,
                    solref=[0.008, 1],
                )
            spec.add_actuator(
                name=f"turn_{index}",
                target=f"hinge_{index}",
                trntype=mj.mjtTrn.mjTRN_JOINT,
                ctrlrange=[0, np.pi],
                forcerange=[-50, 50],
            ).set_to_position(kp=60, kv=6)
            for grain, (x, z) in enumerate(positions):
                body = spec.worldbody.add_body(
                    name=f"grain_{index}_{grain}", pos=[center + x, 0, 0.24 + z]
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
                body.add_geom(
                    type=mj.mjtGeom.mjGEOM_SPHERE,
                    size=[RADIUS],
                    mass=0.004,
                    rgba=[0.86, 0.61, 0.30, 1],
                    contype=mask,
                    conaffinity=mask,
                    friction=contact_friction,
                    condim=3,
                    solref=[0.008, 1],
                )

        self.m = spec.compile()
        self.d = mj.MjData(self.m)
        if threads:
            mj.mju_threadpool(self.d, threads)
        mj.mj_forward(self.m, self.d)

    def step(self) -> None:
        if not self.manual:
            self.d.ctrl[:] = target_angle(self.d.time)
        mj.mj_step(self.m, self.d)

    def run_headless(self, duration: float) -> None:
        steps = math.ceil(duration / TIMESTEP)
        start = time.perf_counter()
        island_counts = []
        for i in range(steps):
            self.step()
            if i % 20 == 0:
                island_counts.append(self.d.nisland)
        elapsed = time.perf_counter() - start
        if any(warning.number for warning in self.d.warning):
            raise RuntimeError("MuJoCo reported a runtime warning")
        if not np.isfinite(self.d.qpos).all() or not np.isfinite(self.d.qvel).all():
            raise RuntimeError("Non-finite simulation state")
        print(f"288 grains, friction left to right: {FRICTIONS}")
        print(
            f"Simulated {self.d.time:.2f} s in {elapsed:.2f} s "
            f"({self.d.time / elapsed:.2f}x real time)"
        )
        if not self.m.opt.disableflags & mj.mjtDisableBit.mjDSBL_ISLAND:
            sizes = sorted(self.d.island_nv[: self.d.nisland], reverse=True)
            print(
                f"Mean constraint islands: {np.mean(island_counts):.1f}; "
                f"final sizes (DOFs): {[int(size) for size in sizes[:6]]}"
            )
        else:
            print("Constraint island discovery disabled")

    def run_viewer(self, show_islands: bool) -> None:
        print("Friction from left to right:", FRICTIONS)
        print(
            "Manual mode uses the turn_0 through turn_3 Actuation sliders."
            if self.manual
            else "The containers turn automatically. Use --manual for Actuation sliders."
        )
        with mujoco.viewer.launch_passive(self.m, self.d) as viewer:
            viewer.cam.lookat[:] = CAMERA[0]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = CAMERA[1:]
            viewer.opt.flags[mj.mjtVisFlag.mjVIS_ISLAND] = show_islands
            viewer.set_texts(
                (
                    mj.mjtFontScale.mjFONTSCALE_100,
                    mj.mjtGridPos.mjGRID_TOPLEFT,
                    "Sliding friction (left to right)",
                    "0.3   0.5   0.8   1.4",
                )
            )
            while viewer.is_running():
                start = time.perf_counter()
                with viewer.lock():
                    for _ in range(8):
                        self.step()
                viewer.sync()
                time.sleep(max(0.0, 8 * TIMESTEP - (time.perf_counter() - start)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manual", action="store_true", help="Use the viewer's actuator sliders"
    )
    parser.add_argument(
        "--show-islands", action="store_true", help="Color by MuJoCo constraint island"
    )
    parser.add_argument(
        "--headless", action="store_true", help="Run a timed rollout without a viewer"
    )
    parser.add_argument(
        "--duration", type=float, default=7, help="Headless duration in seconds"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="MuJoCo worker threads (0 disables the pool)",
    )
    parser.add_argument(
        "--no-islands", action="store_true", help="Disable constraint island discovery"
    )
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be a positive finite number")
    if args.threads < 0:
        parser.error("--threads must be non-negative")
    if args.headless and args.manual:
        parser.error("--manual requires the viewer")
    if args.show_islands and args.no_islands:
        parser.error("--show-islands requires island discovery")
    sim = Sim(islands=not args.no_islands, threads=args.threads, manual=args.manual)
    if args.headless:
        sim.run_headless(args.duration)
    else:
        sim.run_viewer(args.show_islands)


if __name__ == "__main__":
    main()
