"""Illustrative passive forearm: two rigid bones, muscle, fat, and skin.

Run: uv run python examples/forearm_indentation.py [--headless] [--csv PATH] [--plot PATH]
Geometry and elastic parameters are illustrative, not patient-specific.
See examples/README.md for sources, assumptions, and numerical checks.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue

import mujoco as mj
import numpy as np
from heterogeneous_cube import HeterogeneousCubeSim
from physics.palette import (
    CARBON,
    CHARCOAL,
    FLAME,
    GRAPHITE,
    OFF_WHITE,
    RAISED,
    style_plot,
)
from scipy.spatial import Delaunay


@dataclass(frozen=True)
class Tissue:
    density: float  # kg/m^3
    young: float  # Pa
    poisson: float
    rgba: tuple


# Density: COMSOL Bioheat Materials Library (IT'IS-derived values).
# Skin/fat modulus magnitudes: Iivarinen et al. (2011), PMID 21696992;
# transferred to StVK only as illustrative starting values, not a fitted model.
# Muscle modulus, Poisson ratios, and damping are explicit demo assumptions.
TISSUES = {
    "muscle": Tissue(1090, 30000, 0.40, (0.80, 0.24, 0.10, 0.40)),
    "fat": Tissue(911, 1900, 0.45, (1.00, 0.60, 0.25, 0.30)),
    "skin": Tissue(1109, 210000, 0.40, (0.90, 0.90, 0.88, 0.12)),
}
BONE_DENSITY = 1908.0
BONES = {"radius": (-0.012, 0.003, 0.006), "ulna": (0.012, -0.003, 0.005)}  # x,z,r
CAP_COLORS = {
    "muscle": (0.72, 0.24, 0.13, 1),
    "fat": (1.00, 0.65, 0.30, 1),
    "skin": (0.90, 0.90, 0.87, 1),
    "bone": (0.94, 0.92, 0.80, 1),
}
SITE_COLORS = (FLAME[:3], OFF_WHITE[:3])
CAMERA = ((0, 0, 0.060), 0.36, 120, -18)


def inside_polygon(points, polygon):
    edges = np.roll(polygon, -1, axis=0) - polygon
    delta = np.asarray(points)[:, None, :] - polygon[None, :, :]
    return np.all(
        edges[None, :, 0] * delta[:, :, 1] - edges[None, :, 1] * delta[:, :, 0]
        >= -1e-12,
        axis=1,
    )


def extrude(section, triangles, triangle_materials, longitudinal, center_z):
    """Conforming three-tetrahedron prism split, with a mild distal taper."""
    scales = 1 - 0.15 * (longitudinal - longitudinal[0]) / np.ptp(longitudinal)
    points = np.array(
        [
            [scale * x, y, center_z + scale * z]
            for y, scale in zip(longitudinal, scales)
            for x, z in section
        ]
    )
    n = len(section)
    elements, materials = [], []
    for k in range(len(longitudinal) - 1):
        for tri, material in zip(triangles, triangle_materials):
            a, b, c = np.sort(tri) + k * n
            for tet in (
                [a, b, c, c + n],
                [a, b, b + n, c + n],
                [a, a + n, b + n, c + n],
            ):
                p = points[tet]
                if np.linalg.det(p[1:] - p[0]) < 0:
                    tet[1], tet[2] = tet[2], tet[1]
                elements.append(tet)
                materials.append(material)
    return points, np.asarray(elements), np.asarray(materials)


class ForearmSim:
    timestep = 0.0002
    sectors = 24
    bone_sectors = 8
    center_z = 0.08
    # Refine near the indenter, keeping the full model affordable interactively.
    longitudinal = np.array([-0.10, -0.02, 0, 0.02, 0.10])
    outer_axes = np.array([0.035, 0.026])
    skin_thickness = 0.0015
    fat_thickness = 0.004
    probe_radius = 0.012
    gap = 0.003
    indentation = 0.001
    cycle_duration = 6.0
    transfer_duration = 1.0
    duration = 13.0
    sample_steps = 250
    site_names = ("Above radius", "Between bones")
    smoothstep = staticmethod(HeterogeneousCubeSim.smoothstep)

    def __init__(self):
        self.section, self.triangles, labels, self.section_owners = self._section_mesh()
        self.section_materials = labels
        self.points, self.tetrahedra, self.material_ids = extrude(
            self.section, self.triangles, labels, self.longitudinal, self.center_z
        )
        self.owners = np.tile(self.section_owners, len(self.longitudinal))
        self.rest_volumes = self.element_volumes(self.points)
        if np.any(self.rest_volumes <= 0):
            raise ValueError("Nonpositive rest element volume")
        densities = np.array([t.density for t in TISSUES.values()])[self.material_ids]
        self.vertex_masses = np.zeros(len(self.points))
        np.add.at(
            self.vertex_masses,
            self.tetrahedra.ravel(),
            np.repeat(self.rest_volumes * densities / 4, 4),
        )
        self.model = self._build_spec().compile()
        self.data = mj.MjData(self.model)
        self.body_ids = np.array(
            [self.model.body(f"node_{i}").id for i in range(len(self.points))]
        )
        self.probe_geom = self.model.geom("probe").id
        self.probe_mocap = int(self.model.body("probe_body").mocapid[0])
        # Bone and end-face vertices are fixed supports. All others deform.
        self.fixed = (self.owners >= 0) | np.isclose(np.abs(self.points[:, 1]), 0.10)
        self.site_x = np.array([BONES["radius"][0] * 0.925, 0.0])
        self.touch_z = np.array([self._find_touch_height(x) for x in self.site_x])
        self.reset()

    def _section_mesh(self):
        theta = np.arange(self.sectors) * 2 * np.pi / self.sectors
        unit = np.column_stack((np.cos(theta), np.sin(theta)))
        muscle_axes = self.outer_axes - self.skin_thickness - self.fat_thickness
        section = list(unit * muscle_axes)
        owners = [-1] * len(section)
        holes = []
        for owner, (x, z, radius) in enumerate(BONES.values()):
            a = np.arange(self.bone_sectors) * 2 * np.pi / self.bone_sectors
            polygon = np.column_stack((x + radius * np.cos(a), z + radius * np.sin(a)))
            holes.append(polygon)
            section.extend(polygon)
            owners.extend([owner] * len(polygon))
        for x in np.linspace(-0.022, 0.022, 5):
            for z in (-0.012, 0, 0.012):
                if (x / muscle_axes[0]) ** 2 + (z / muscle_axes[1]) ** 2 < 0.8 and all(
                    np.hypot(x - bx, z - bz) > radius + 0.002
                    for bx, bz, radius in BONES.values()
                ):
                    section.append((x, z))
                    owners.append(-1)
        section = np.asarray(section)
        triangles = Delaunay(section).simplices
        centers = section[triangles].mean(axis=1)
        keep = ~np.logical_or.reduce([inside_polygon(centers, hole) for hole in holes])
        triangles = triangles[keep].tolist()
        # Unconstrained Delaunay is safe here only if ALL prescribed boundary
        # segments survived. Reject a changed discretization if they did not.
        edges = {
            tuple(sorted(edge))
            for tri in triangles
            for edge in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))
        }
        for start, count in (
            (0, self.sectors),
            (self.sectors, self.bone_sectors),
            (self.sectors + self.bone_sectors, self.bone_sectors),
        ):
            for i in range(count):
                if tuple(sorted((start + i, start + (i + 1) % count))) not in edges:
                    raise ValueError(
                        "Triangulation failed to preserve a material boundary"
                    )
        materials = [0] * len(triangles)
        section = section.tolist()
        inner = 0
        for material, axes in (
            (1, self.outer_axes - self.skin_thickness),
            (2, self.outer_axes),
        ):
            outer = len(section)
            section.extend(unit * axes)
            owners.extend([-1] * self.sectors)
            for i in range(self.sectors):
                j = (i + 1) % self.sectors
                triangles.extend(
                    (
                        (inner + i, outer + i, outer + j),
                        (inner + i, outer + j, inner + j),
                    )
                )
                materials.extend((material, material))
            inner = outer
        return (
            np.asarray(section),
            np.asarray(triangles),
            np.asarray(materials),
            np.asarray(owners),
        )

    def element_volumes(self, points):
        p = points[self.tetrahedra]
        return np.linalg.det(p[:, 1:] - p[:, :1]) / 6

    def _build_spec(self):
        """Build bones, shared tissue vertices, and the indentation probe."""
        spec = mj.MjSpec()
        spec.modelname = "Illustrative forearm indentation"
        spec.option.timestep = self.timestep
        spec.option.gravity[:] = 0
        spec.option.integrator = mj.mjtIntegrator.mjINT_DISCRETE
        spec.option.solver = mj.mjtSolver.mjSOL_CG
        spec.option.iterations = 80
        spec.option.tolerance = 1e-8
        spec.memory = 128 * 1024 * 1024
        spec.stat.center[:] = [0, 0, 0.08]
        spec.stat.extent = 0.4
        world = spec.worldbody
        world.add_light(
            pos=[-0.3, -0.3, 0.5], dir=[0.3, 0.3, -0.4], ambient=[0.3] * 3, castshadow=0
        )
        world.add_light(pos=[0.3, 0.3, 0.5], dir=[-0.3, -0.3, -0.4], castshadow=0)
        world.add_geom(
            type=mj.mjtGeom.mjGEOM_PLANE,
            size=[0.5, 0.5, 0.01],
            rgba=CHARCOAL,
            contype=0,
            conaffinity=0,
        )
        bone_bodies = []
        self.bone_volumes = []
        for owner, name in enumerate(BONES):
            vertices = self.points[self.owners == owner]
            # The tapered convex hull matches the corresponding tissue hole.
            spec.add_mesh(name=name, uservert=vertices.ravel())
            body = world.add_body(name=name)
            polygon = self.section[self.section_owners == owner]
            area = (
                abs(
                    np.sum(
                        polygon[:, 0] * np.roll(polygon[:, 1], -1)
                        - polygon[:, 1] * np.roll(polygon[:, 0], -1)
                    )
                )
                / 2
            )
            self.bone_volumes.append(area * 0.20 * (1 + 0.85 + 0.85**2) / 3)
            body.add_geom(
                type=mj.mjtGeom.mjGEOM_MESH,
                meshname=name,
                density=BONE_DENSITY,
                rgba=[0.94, 0.92, 0.80, 1],
                contype=0,
                conaffinity=0,
                group=0,
            )
            bone_bodies.append(body)
        for i, (point, mass, owner) in enumerate(
            zip(self.points, self.vertex_masses, self.owners)
        ):
            parent = bone_bodies[owner] if owner >= 0 else world
            body = parent.add_body(
                name=f"node_{i}",
                pos=point,
                mass=mass,
                inertia=np.full(3, mass * 1e-5),
                explicitinertial=1,
                ipos=[0, 0, 0],
            )
            if owner < 0 and not np.isclose(abs(point[1]), 0.10):
                for axis in np.eye(3):
                    body.add_joint(type=mj.mjtJoint.mjJNT_SLIDE, axis=axis)
        self._add_cross_sections(spec)
        for y in (-0.106, 0.106):
            world.add_geom(
                name=f"cradle_{'near' if y < 0 else 'far'}",
                type=mj.mjtGeom.mjGEOM_BOX,
                pos=[0, y, self.center_z - 0.032],
                size=[0.039, 0.006, 0.005],
                rgba=GRAPHITE,
                contype=0,
                conaffinity=0,
            )
        probe = world.add_body(name="probe_body", mocap=1, pos=[0, 0, 0.14])
        probe.add_geom(
            name="probe",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[self.probe_radius, 0, 0],
            rgba=FLAME,
            contype=2,
            conaffinity=1,
            condim=1,
            solref=[0.005, 1],
            solimp=[0.95, 0.99, 0.0001, 0.5, 2],
        )
        probe.add_geom(
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[0, 0, 0.025],
            size=[0.003, 0.02, 0],
            rgba=[0.5, 0.55, 0.6, 1],
            contype=0,
            conaffinity=0,
        )
        for material, (name, tissue) in enumerate(TISSUES.items()):
            ids, elements = np.unique(
                self.tetrahedra[self.material_ids == material], return_inverse=True
            )
            spec.add_flex(
                name=name,
                dim=3,
                radius=0,
                vertbody=[f"node_{i}" for i in ids],
                elem=elements.ravel(),
                rgba=tissue.rgba,
                group=material,
                young=tissue.young,
                poisson=tissue.poisson,
                damping=0.0001,
                contype=int(name == "skin"),
                conaffinity=2 if name == "skin" else 0,
                condim=1,
                selfcollide=mj.mjtFlexSelf.mjFLEXSELF_NONE,
                solref=[0.005, 1],
                solimp=[0.95, 0.99, 0.0001, 0.5, 2],
            )
        return spec

    def _add_cross_sections(self, spec):
        """Show the actual fixed end faces, without adding collision geometry."""
        sections = [
            (name, self.triangles[self.section_materials == material])
            for material, name in enumerate(TISSUES)
        ]
        for owner, name in enumerate(BONES):
            vertices = np.flatnonzero(self.section_owners == owner)
            # The bone holes are convex eight-sided polygons, in perimeter order.
            faces = np.array(
                [
                    [vertices[0], vertices[i], vertices[i + 1]]
                    for i in range(1, len(vertices) - 1)
                ]
            )
            sections.append((name, faces))
        for end, scale in ((-1, 1.0), (1, 0.85)):
            y = end * 0.1001
            for name, triangles in sections:
                vertex_ids, faces = np.unique(triangles, return_inverse=True)
                faces = faces.reshape(-1, 3)
                points = np.array(
                    [
                        [scale * x, y + offset, self.center_z + scale * z]
                        for offset in (0, 0.0001)
                        for x, z in self.section[vertex_ids]
                    ]
                )
                n = len(vertex_ids)
                # Thin double-sided visual mesh; the supported end face is fixed.
                faces = np.concatenate((faces, faces[:, ::-1] + n))
                label = f"cut_{'near' if end < 0 else 'far'}_{name}"
                spec.add_mesh(
                    name=label,
                    uservert=points.ravel(),
                    userface=faces.ravel(),
                    inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL,
                )
                spec.worldbody.add_geom(
                    name=label,
                    type=mj.mjtGeom.mjGEOM_MESH,
                    meshname=label,
                    rgba=CAP_COLORS[name if name in TISSUES else "bone"],
                    contype=0,
                    conaffinity=0,
                    density=0,
                )

    def _find_touch_height(self, x):
        """Calibrate zero depth against actual faceted skin/probe collision."""
        low, high = self.center_z + 0.025, self.center_z + 0.06
        for _ in range(26):
            z = (low + high) / 2
            self.data.mocap_pos[self.probe_mocap] = [x, 0, z]
            mj.mj_forward(self.model, self.data)
            touching = any(
                c.geom1 == self.probe_geom or c.geom2 == self.probe_geom
                for c in self.data.contact
            )
            if touching:
                low = z
            else:
                high = z
        return high

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        self.data.mocap_pos[self.probe_mocap] = [
            self.site_x[0],
            0,
            self.touch_z[0] + self.gap,
        ]
        mj.mj_forward(self.model, self.data)
        self.steps = 0
        self.history = []
        self.minimum_volume_ratio = 1.0
        self.sample()

    def trial(self, t=None):
        t = self.data.time if t is None else t
        site = int(t >= self.cycle_duration + self.transfer_duration)
        local = t - site * (self.cycle_duration + self.transfer_duration)
        if self.cycle_duration <= t < self.cycle_duration + self.transfer_duration:
            return -1, "Move to next site", 0.0
        if local < 0.5:
            phase, fraction = "Ready", 0.0
        elif local < 2:
            phase, fraction = "Indent", self.smoothstep((local - 0.5) / 1.5)
        elif local < 3:
            phase, fraction = "Hold", 1.0
        elif local < 4.5:
            phase, fraction = "Release", 1 - self.smoothstep((local - 3) / 1.5)
        else:
            phase, fraction = "Recover", 0.0
        return site, phase, float(fraction)

    def step(self):
        t = (self.steps + 1) * self.timestep
        site, _, fraction = self.trial(t)
        if site < 0:
            u = self.smoothstep((t - self.cycle_duration) / self.transfer_duration)
            x = (1 - u) * self.site_x[0] + u * self.site_x[1]
            z = (1 - u) * self.touch_z[0] + u * self.touch_z[1] + self.gap
        else:
            x = self.site_x[site]
            z = self.touch_z[site] + self.gap - fraction * (self.gap + self.indentation)
        self.data.mocap_pos[self.probe_mocap] = [x, 0, z]
        mj.mj_step(self.model, self.data)
        mj.mj_kinematics(self.model, self.data)
        self.steps += 1
        if self.steps % self.sample_steps == 0:
            self.sample()

    def positions(self):
        return self.data.xpos[self.body_ids].copy()

    def probe_force(self):
        """Signed world-z reaction on the probe from actual solved contacts."""
        force = np.zeros(3)
        local = np.zeros(6)
        for i, contact in enumerate(self.data.contact):
            if contact.geom1 == self.probe_geom or contact.geom2 == self.probe_geom:
                mj.mj_contactForce(self.model, self.data, i, local)
                sign = 1 if contact.geom2 == self.probe_geom else -1
                force += sign * (contact.frame.reshape(3, 3).T @ local[:3])
        return float(force[2])

    def sample(self):
        # Refresh the contact solution at the same state as positions/depth.
        mj.mj_forward(self.model, self.data)
        if np.any(self.data.warning.number) or not np.isclose(
            self.data.time, self.steps * self.timestep, atol=1e-8, rtol=0
        ):
            raise RuntimeError("MuJoCo solver warning or unexpected simulation reset")
        site, phase, _ = self.trial()
        depth = (
            0
            if site < 0
            else max(0, self.touch_z[site] - self.data.mocap_pos[self.probe_mocap, 2])
        )
        force = self.probe_force()
        ratios = self.element_volumes(self.positions()) / self.rest_volumes
        if not np.isfinite(ratios).all() or np.min(ratios) <= 0:
            raise RuntimeError("Forearm element inversion or nonfinite volume")
        self.minimum_volume_ratio = min(
            self.minimum_volume_ratio, float(np.min(ratios))
        )
        self.history.append((float(self.data.time), site, phase, float(depth), force))

    def status(self):
        t, site, phase, depth, force = self.history[-1]
        location = "Transfer" if site < 0 else self.site_names[site]
        return (
            f"{t:.2f} s | {location} | {phase}\n"
            f"Indentation: {depth * 1000:.2f} mm | Upward probe force: {force:.3f} N\n"
            "Bonded tissue; rigid bones | illustrative passive model"
        )

    def tissue_masses(self):
        """Rest masses in kilograms from each region's own density and volume."""
        return {
            name: float(
                self.rest_volumes[self.material_ids == i].sum() * tissue.density
            )
            for i, (name, tissue) in enumerate(TISSUES.items())
        }

    def write_csv(self, path):
        with Path(path).open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(
                ("time_s", "site", "phase", "indentation_m", "probe_force_z_N")
            )
            for t, site, phase, depth, force in self.history:
                writer.writerow(
                    (
                        t,
                        "transfer" if site < 0 else self.site_names[site],
                        phase,
                        depth,
                        force,
                    )
                )


def site_series(history, site):
    """Return time [s], depth [mm], and measured probe force [N] for one site."""
    return np.asarray(
        [
            (t, 1000 * depth, force)
            for t, index, _, depth, force in history
            if index == site
        ],
        dtype=float,
    ).reshape(-1, 3)


class ForearmFigures:
    """Native viewer plots built from the same sampled measurements as CSV."""

    def __init__(self, sim):
        self.sim = sim
        self.force_time = self._figure("Probe reaction [N]", "Time [s]")
        self.force_depth = self._figure("Reaction vs indentation [N]", "Depth [mm]")
        self.update()

    @staticmethod
    def _figure(title, xlabel):
        fig = mj.MjvFigure()
        mj.mjv_defaultFigure(fig)
        fig.title, fig.xlabel = title, xlabel
        # A text legend above the scene avoids covering data in small plots.
        fig.flg_legend = False
        fig.flg_extend = False
        fig.linewidth = 2.5
        fig.gridsize[:] = (5, 4)
        fig.xformat, fig.yformat = "%.1f", "%.2f"
        fig.figurergba[:] = CARBON
        fig.panergba[:] = CHARCOAL
        fig.legendrgba[:] = RAISED
        fig.textrgb[:] = OFF_WHITE[:3]
        fig.gridrgb[:] = GRAPHITE[:3]
        for i, (name, color) in enumerate(
            zip(("Above radius", "Between bones"), SITE_COLORS)
        ):
            fig.linename[i] = name
            fig.linergb[i] = color
        return fig

    def update(self):
        series = [site_series(self.sim.history, i) for i in range(2)]
        peak = max((float(rows[:, 2].max()) for rows in series if len(rows)), default=0)
        for fig, xcol, xmax in (
            (self.force_time, 0, self.sim.duration),
            (self.force_depth, 1, self.sim.indentation * 1100),
        ):
            fig.range[0] = (0, xmax)
            fig.range[1] = (0, max(0.5, 1.15 * peak))
            for i, rows in enumerate(series):
                # MuJoCo allows 1001 points per line. This experiment samples 261.
                rows = rows[-1001:]
                count = len(rows)
                fig.linepnt[i] = count
                fig.linedata[i, : 2 * count : 2] = rows[:, xcol]
                fig.linedata[i, 1 : 2 * count : 2] = rows[:, 2]


def save_plot(sim, path):
    """Save the actual recorded force curves for comparison outside the viewer."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.5, 4.5), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for i, (label, color, line) in enumerate(
        zip(sim.site_names, SITE_COLORS, ("-", "--"))
    ):
        rows = site_series(sim.history, i)
        if len(rows):
            axes[0].plot(
                rows[:, 0], rows[:, 2], color=color, linestyle=line, label=label
            )
            axes[1].plot(
                rows[:, 1], rows[:, 2], color=color, linestyle=line, label=label
            )
    axes[0].set(
        xlabel="Time [s]",
        ylabel="Upward probe reaction [N]",
        title="Measured force over time",
    )
    axes[1].set(
        xlabel="Indentation depth [mm]",
        ylabel="Upward probe reaction [N]",
        title="Force–depth response",
    )
    axes[0].set_xlim(0, sim.duration)
    axes[1].set_xlim(0, sim.indentation * 1100)
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.legend()
    style_plot(fig, axes)
    fig.suptitle(
        "Forearm indentation | illustrative, not patient-specific", color=OFF_WHITE[:3]
    )
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())


def run_headless(sim):
    for _ in range(round(sim.duration / sim.timestep)):
        sim.step()
        if sim.steps % round(1 / sim.timestep) == 0:
            print(sim.status(), flush=True)
    forces = []
    for site in range(2):
        rows = [row for row in sim.history if row[1] == site and row[2] == "Hold"]
        forces.append(float(np.mean([row[4] for row in rows[-5:]])))
    recovery = float(np.max(np.linalg.norm(sim.positions() - sim.points, axis=1)))
    if (
        not np.isfinite(sim.data.qpos).all()
        or not np.isfinite(sim.data.qvel).all()
        or np.any(sim.data.warning.number)
        or not np.isclose(sim.data.time, sim.duration)
        or not all(np.isfinite(f) and f > 0.001 for f in forces)
        or recovery > 0.0002
        or abs(sim.probe_force()) > 0.001
    ):
        raise RuntimeError(
            f"Forearm validation failed: forces={forces}, recovery={recovery}"
        )
    print(
        f"Hold forces: above radius {forces[0]:.3f} N; between bones {forces[1]:.3f} N"
    )
    masses = sim.tissue_masses()
    print(
        "Tissue masses: "
        + ", ".join(f"{name} {mass * 1000:.1f} g" for name, mass in masses.items())
        + "; density sets mass, not stiffness."
    )
    print(
        f"Minimum sampled volume ratio: {sim.minimum_volume_ratio:.3f}; recovery: {recovery * 1000:.3f} mm"
    )
    return np.asarray(forces)


def run_viewer(sim):
    """Show the cutaway and live measured force/time and force/depth graphs."""
    import mujoco.viewer

    keys = SimpleQueue()
    figures = ForearmFigures(sim)
    paused = False
    last_samples = -1
    print("Orange: above radius; pale: between bones. Space pauses; R replays.")
    with mujoco.viewer.launch_passive(
        sim.model, sim.data, key_callback=keys.put
    ) as viewer:
        lookat, distance, azimuth, elevation = CAMERA
        viewer.cam.lookat[:] = lookat
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = (
            distance,
            azimuth,
            elevation,
        )
        while viewer.is_running():
            start = time.perf_counter()
            with viewer.lock():
                while True:
                    try:
                        key = keys.get_nowait()
                    except Empty:
                        break
                    if key == ord("R"):
                        sim.reset()
                        paused = False
                    elif key == 32:
                        paused = not paused
                if not paused:
                    for _ in range(round(1 / (60 * sim.timestep))):
                        if sim.data.time >= sim.duration:
                            break
                        sim.step()
                        if time.perf_counter() - start > 0.010:
                            break
                if len(sim.history) != last_samples:
                    figures.update()
                    last_samples = len(sim.history)
                status = sim.status()
            viewer.set_texts(
                [
                    (
                        mj.mjtFontScale.mjFONTSCALE_100,
                        mj.mjtGridPos.mjGRID_TOPLEFT,
                        status
                        + ("\nPAUSED" if paused else "")
                        + "\nOrange: radius | Pale: between bones"
                        + "\nSpace: pause | R: replay",
                        "",
                    ),
                    (
                        mj.mjtFontScale.mjFONTSCALE_100,
                        mj.mjtGridPos.mjGRID_TOPRIGHT,
                        "CUT FACE  |  density kg/m3  |  E kPa\nMuscle (rust)     1090 | 30\nFat (orange)       911 | 1.9\nSkin (pale)          1109 | 210\nBone (ivory)        1908 | rigid",
                        "",
                    ),
                ]
            )
            viewport = viewer.viewport
            width = min(420, max(0, (viewport.width - 30) // 2))
            height = min(250, max(0, int(viewport.height * 0.45)))
            if width >= 100 and height >= 80:
                viewer.set_figures(
                    [
                        (
                            mj.MjrRect(
                                viewport.left + 10, viewport.bottom + 10, width, height
                            ),
                            figures.force_time,
                        ),
                        (
                            mj.MjrRect(
                                viewport.left + 20 + width,
                                viewport.bottom + 10,
                                width,
                                height,
                            ),
                            figures.force_depth,
                        ),
                    ]
                )
            else:
                viewer.clear_figures()
            viewer.sync()
            time.sleep(max(0, 1 / 60 - (time.perf_counter() - start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--headless", action="store_true", help="validate both indentation sites"
    )
    parser.add_argument(
        "--csv", type=Path, help="save sampled force-depth history on exit"
    )
    parser.add_argument(
        "--plot",
        type=Path,
        help="save the measured time and force-depth graphs on exit",
    )
    args = parser.parse_args()
    sim = ForearmSim()
    print(sim.status(), flush=True)
    if args.headless:
        run_headless(sim)
    else:
        run_viewer(sim)
    if args.csv:
        sim.write_csv(args.csv)
        print(f"Saved {args.csv}")
    if args.plot:
        save_plot(sim, args.plot)
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
