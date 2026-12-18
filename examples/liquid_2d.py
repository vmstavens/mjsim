"""A 2D dam break with SPH forces and MuJoCo dynamics.

Run normally to watch the blue particles flow. In the viewer's Actuation panel,
move the paddle slider to push the liquid. Use --headless for a timed rollout.

This is a small, weakly compressible SPH demonstration, not calibrated water:
the particles represent a thin 2D slice, without surface tension or boundary
corrections. MuJoCo integrates every particle and handles contact with the
walls and paddle; the pressure and pairwise damping forces are computed below.
"""

from __future__ import annotations

import argparse
import math
import time

import mujoco as mj
import mujoco.viewer
import numpy as np
from scipy.spatial import cKDTree

# Positions and velocities are in the x-z plane. Density is mass per area.
SPACING = 0.018  # m
RADIUS = 0.0085  # m, only used for wall and paddle contact and visualization
SMOOTHING_LENGTH = 2.2 * SPACING
REST_DENSITY = 18.0  # kg/m²; equivalent to water in an 18 mm thick slice
SOUND_SPEED = 3.0  # m/s; lower values make the liquid more compressible
DAMPING = 12.0  # 1/s; pairwise velocity damping, not calibrated viscosity
TIMESTEP = 0.0015
CAMERA = ([0.0, 0.0, 0.16], 0.78, 90, 0)


def kernel(distance_squared: np.ndarray) -> np.ndarray:
    """2D poly6 density kernel, with compact support at SMOOTHING_LENGTH."""
    h = SMOOTHING_LENGTH
    return 4.0 / (np.pi * h**8) * np.maximum(h**2 - distance_squared, 0.0) ** 3


def particle_mass() -> float:
    """Choose mass so an undisturbed infinite grid has the target density."""
    offsets = np.arange(-3, 4) * SPACING
    x, z = np.meshgrid(offsets, offsets)
    return float(REST_DENSITY / kernel(x**2 + z**2).sum())


def fluid_forces(
    positions: np.ndarray, velocities: np.ndarray, mass: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D SPH density and force on each particle.

    A spatial tree finds nearby pairs. Each pair gets equal and opposite
    pressure and velocity-damping forces, so internal forces conserve momentum.
    The density and pressure are approximations, especially at free surfaces
    and walls where missing neighbors are not corrected for.
    """
    count = len(positions)
    density = np.full(count, mass * kernel(np.array(0.0)))  # self contribution
    forces = np.zeros_like(positions)
    pairs = cKDTree(positions).query_pairs(SMOOTHING_LENGTH, output_type="ndarray")
    if len(pairs) == 0:
        return density, forces

    i, j = pairs.T
    delta = positions[i] - positions[j]
    distance_squared = np.einsum("ij,ij->i", delta, delta)
    distance = np.sqrt(np.maximum(distance_squared, 1e-18))
    weights = kernel(distance_squared)
    np.add.at(density, i, mass * weights)
    np.add.at(density, j, mass * weights)

    # The clamped equation of state avoids tensile attraction at the surface.
    pressure = SOUND_SPEED**2 * np.maximum(density - REST_DENSITY, 0.0)
    h = SMOOTHING_LENGTH
    gradient = (-30.0 / (np.pi * h**5) * (h - distance) ** 2)[:, None]
    gradient = gradient * delta / distance[:, None]  # 2D spiky kernel gradient
    pressure_force = (
        -(mass**2)
        * (pressure[i] / density[i] ** 2 + pressure[j] / density[j] ** 2)[:, None]
        * gradient
    )

    # Symmetric damping reduces relative velocity without changing total momentum.
    damping_weight = (
        mass**2 * weights * (density[i] + density[j]) / (2.0 * density[i] * density[j])
    )
    damping_force = DAMPING * damping_weight[:, None] * (velocities[j] - velocities[i])
    pair_force = pressure_force + damping_force
    np.add.at(forces, i, pair_force)
    np.add.at(forces, j, -pair_force)
    return density, forces


class Sim:
    """A dam-break tank with 180 particles and one actuated paddle."""

    def __init__(self) -> None:
        x, z = np.meshgrid(np.arange(18), np.arange(10))
        self.initial_positions = np.column_stack(
            (-0.245 + x.ravel() * SPACING, 0.020 + z.ravel() * SPACING)
        )
        self.mass = particle_mass()
        self.m = self._build_model()
        self.d = mj.MjData(self.m)
        # Joint addresses keep the force calculation independent of body ordering.
        self.qpos_ids = np.array(
            [
                [self.m.joint(f"x_{i}").qposadr[0], self.m.joint(f"z_{i}").qposadr[0]]
                for i in range(len(self.initial_positions))
            ]
        )
        self.dof_ids = np.array(
            [
                [self.m.joint(f"x_{i}").dofadr[0], self.m.joint(f"z_{i}").dofadr[0]]
                for i in range(len(self.initial_positions))
            ]
        )
        mj.mj_forward(self.m, self.d)

    def _build_model(self) -> mj.MjModel:
        spec = mj.MjSpec()
        spec.modelname = "liquid_2d"
        spec.option.timestep = TIMESTEP
        spec.option.gravity = [0, 0, -9.81]
        spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.solver = mj.mjtSolver.mjSOL_CG
        spec.option.iterations = 30
        spec.option.tolerance = 1e-8
        spec.stat.center = [0, 0, 0.15]
        spec.stat.extent = 0.7
        spec.visual.global_.azimuth = CAMERA[2]
        spec.visual.global_.elevation = CAMERA[3]
        spec.worldbody.add_light(pos=[0, -1, 1], dir=[0, 0.5, -1], ambient=[0.35] * 3)

        # Collision masks allow particle/solid contact, but not particle/particle
        # contact: SPH pressure already supplies the particle interactions.
        for name, pos, size in (
            ("floor", [0, 0, -0.015], [0.30, 0.04, 0.015]),
            ("left_wall", [-0.285, 0, 0.18], [0.015, 0.04, 0.18]),
            ("right_wall", [0.285, 0, 0.18], [0.015, 0.04, 0.18]),
        ):
            spec.worldbody.add_geom(
                name=name,
                type=mj.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                rgba=[0.35, 0.39, 0.43, 1],
                contype=2,
                conaffinity=1,
                condim=1,
                solref=[0.008, 1],
            )

        paddle = spec.worldbody.add_body(name="paddle", pos=[0.16, 0, 0.085])
        paddle.add_joint(
            name="paddle_slide",
            type=mj.mjtJoint.mjJNT_SLIDE,
            axis=[1, 0, 0],
            range=[-0.12, 0.08],
            damping=2,
        )
        paddle.add_geom(
            name="paddle_geom",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.008, 0.03, 0.075],
            mass=0.3,
            rgba=[0.96, 0.35, 0.12, 1],
            contype=2,
            conaffinity=1,
            condim=1,
            solref=[0.008, 1],
        )
        spec.add_actuator(
            name="paddle_position",
            target="paddle_slide",
            trntype=mj.mjtTrn.mjTRN_JOINT,
            ctrlrange=[-0.12, 0.08],
            forcerange=[-15, 15],
        ).set_to_position(kp=100, kv=10)

        for i, (x, z) in enumerate(self.initial_positions):
            body = spec.worldbody.add_body(name=f"particle_{i}", pos=[x, 0, z])
            body.add_joint(name=f"x_{i}", type=mj.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
            body.add_joint(name=f"z_{i}", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
            body.add_geom(
                name=f"particle_geom_{i}",
                type=mj.mjtGeom.mjGEOM_SPHERE,
                size=[RADIUS],
                mass=self.mass,
                rgba=[0.08, 0.55, 0.9, 1],
                contype=1,
                conaffinity=2,
                condim=1,
                solref=[0.008, 1],
            )
        return spec.compile()

    def positions(self) -> np.ndarray:
        return self.initial_positions + self.d.qpos[self.qpos_ids]

    def step(self) -> None:
        _, forces = fluid_forces(self.positions(), self.d.qvel[self.dof_ids], self.mass)
        self.d.qfrc_applied[self.dof_ids] = forces
        mj.mj_step(self.m, self.d)

    def run_headless(self, duration: float) -> None:
        start = time.perf_counter()
        for _ in range(math.ceil(duration / TIMESTEP)):
            self.step()
        elapsed = time.perf_counter() - start
        density, _ = fluid_forces(
            self.positions(), self.d.qvel[self.dof_ids], self.mass
        )
        print(f"Particles: {len(self.initial_positions)}")
        print(
            f"Simulated {self.d.time:.2f} s in {elapsed:.2f} s "
            f"({self.d.time / elapsed:.1f}x real time, headless)"
        )
        print(
            f"Density / rest density (10th, 50th, 90th percentiles): "
            f"{np.quantile(density / REST_DENSITY, [0.1, 0.5, 0.9]).round(2)}"
        )
        print(
            f"Particle height range: {self.positions()[:, 1].min():.3f}–"
            f"{self.positions()[:, 1].max():.3f} m"
        )
        if any(warning.number for warning in self.d.warning):
            raise RuntimeError("MuJoCo reported a runtime warning")

    def run_viewer(self) -> None:
        print("2D liquid demo: use the Actuation panel to move paddle_position.")
        with mujoco.viewer.launch_passive(self.m, self.d) as viewer:
            viewer.cam.lookat[:] = CAMERA[0]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = CAMERA[1:]
            while viewer.is_running():
                start = time.perf_counter()
                with viewer.lock():
                    for _ in range(10):
                        self.step()
                viewer.sync()
                time.sleep(max(0.0, 10 * TIMESTEP - (time.perf_counter() - start)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run without a viewer")
    parser.add_argument(
        "--duration", type=float, default=6.0, help="Headless duration in seconds"
    )
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be a positive finite number")
    sim = Sim()
    if args.headless:
        sim.run_headless(args.duration)
    else:
        sim.run_viewer()


if __name__ == "__main__":
    main()
