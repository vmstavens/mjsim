import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import mujoco as mj
import numpy as np


def _to_xml_string(self) -> str:
    """Compatibility alias for MuJoCo's spec export API."""
    return self.to_xml()


def _ensure_to_xml_string(spec: mj.MjSpec) -> mj.MjSpec:
    try:
        type(spec).to_xml_string = _to_xml_string
    except (AttributeError, TypeError):
        # Older bindings may not permit adding a compatibility alias.
        pass
    return spec


def _parse_memory(value: int | str | None) -> int:
    if value is None:
        return -1
    if isinstance(value, int):
        return value
    if not isinstance(value, str):
        msg = f"memory must be an int, a size string, or None, got {type(value)}"
        raise TypeError(msg)

    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMG]?)(?:I?B)?\s*", value.upper())
    if match is None:
        msg = f"Invalid memory value {value!r}. Use bytes or strings like '10M'."
        raise ValueError(msg)

    amount = float(match.group(1))
    unit = match.group(2)
    multiplier = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3}[unit]
    return int(amount * multiplier)


def _enum_value(value: int | str, enum_type: Any, prefix: str, name: str) -> int:
    if not isinstance(value, str):
        return int(value)

    key = value.strip().upper()
    key = key.replace("-", "_")
    if key.startswith(f"{prefix}_") or key.startswith("MJ"):
        enum_name = key
    else:
        enum_name = f"{prefix}_{key}"

    if not hasattr(enum_type, enum_name):
        valid = sorted(attr for attr in dir(enum_type) if attr.startswith(prefix))
        msg = f"{name} must be one of {valid}, got {value!r}"
        raise ValueError(msg)
    return int(getattr(enum_type, enum_name))


def _set_attrs(target: Any, attrs: dict[str, Any] | None, target_name: str) -> None:
    if attrs is None:
        return
    for key, value in attrs.items():
        if not hasattr(target, key):
            msg = f"{target_name} has no attribute {key!r}"
            raise AttributeError(msg)
        setattr(target, key, value)


def _set_enable_flag(option: Any, flag: int, enabled: bool) -> None:
    if enabled:
        option.enableflags |= flag
    else:
        option.enableflags &= ~flag


def _set_disable_flag(option: Any, flag: int, disabled: bool) -> None:
    if disabled:
        option.disableflags |= flag
    else:
        option.disableflags &= ~flag


def _set_multiccd(option: Any, enabled: bool) -> None:
    if hasattr(mj.mjtEnableBit, "mjENBL_MULTICCD"):
        _set_enable_flag(
            option,
            int(mj.mjtEnableBit.mjENBL_MULTICCD),
            enabled=enabled,
        )
        return

    if hasattr(mj.mjtDisableBit, "mjDSBL_MULTICCD"):
        _set_disable_flag(
            option,
            int(mj.mjtDisableBit.mjDSBL_MULTICCD),
            disabled=not enabled,
        )
        return

    msg = "MuJoCo does not expose a multi-CCD option flag"
    raise AttributeError(msg)


def empty_scene(
    sim_name: str = "mj_sim",
    multiccd: bool = False,
    memory: int | str | None = "10M",
    solver: mj.mjtSolver | int | str = "Newton",
    integrator: mj.mjtIntegrator | int | str = "implicitfast",
    timestep: float = 0.002,
    tolerance: float | None = None,
    iterations: int | None = None,
    cone: mj.mjtCone | int | str = "elliptic",
    gravity: Sequence[float] = (0.0, 0.0, -9.82),
    sdf_iterations: int = 5,
    sdf_initpoints: int = 30,
    noslip_iterations: int = 2,
    enable_multiccd: bool = True,
    nativeccd: bool | None = None,
    compiler_angle: Literal["radian", "degree"] = "radian",
    autolimits: bool = True,
    statistic_center: Sequence[float] = (0.3, 0.0, 0.3),
    statistic_extent: float = 0.8,
    statistic_meansize: float = 0.08,
    offwidth: int = 2000,
    offheight: int = 2000,
    add_assets: bool = True,
    add_light: bool = True,
    add_floor: bool = True,
    floor_size: Sequence[float] = (0.0, 0.0, 0.5),
    floor_solimp: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 1.0),
    option_overrides: dict[str, Any] | None = None,
    compiler_overrides: dict[str, Any] | None = None,
    visual_overrides: dict[str, dict[str, Any]] | None = None,
    size_overrides: dict[str, int] | None = None,
    speculative: bool = False,
) -> mj.MjSpec:
    """
    Build a reusable base MuJoCo scene with the ``MjSpec`` API.

    Args:
        sim_name: Model name.
        multiccd: Backwards-compatible switch for native CCD. The scene keeps
            MuJoCo's multi-CCD flag enabled by default; when ``nativeccd`` is not
            passed, this value controls whether native CCD is enabled.
        memory: Compiler memory budget. Accepts bytes or strings like ``"10M"``.
        solver: Solver enum, int, or string such as ``"Newton"`` or ``"CG"``.
        integrator: Integrator enum, int, or string such as ``"implicitfast"``.
        timestep: Simulation timestep.
        tolerance: Optional solver tolerance.
        iterations: Optional solver iteration limit.
        cone: Cone enum, int, or string such as ``"elliptic"``.
        gravity: XYZ gravity vector.
        sdf_iterations: SDF collision iterations.
        sdf_initpoints: SDF collision initialization points.
        noslip_iterations: No-slip solver iterations.
        enable_multiccd: Enables MuJoCo's multi-CCD flag.
        speculative: Enable predictive contacts for fast convex rigid geoms.
            Also enables native CCD, which predictive contacts require.
        nativeccd: Enables native CCD when true and disables it when false. If
            omitted, ``multiccd`` is used for compatibility with the old API.
        compiler_angle: Angle unit for Euler values.
        autolimits: Compiler autolimits setting.
        statistic_center: Visualization statistic center.
        statistic_extent: Visualization statistic extent.
        statistic_meansize: Visualization statistic mean size.
        offwidth: Offscreen render width.
        offheight: Offscreen render height.
        add_assets: Add the default skybox, ground texture, and material.
        add_light: Add the default directional light.
        add_floor: Add the default ground plane.
        floor_size: Ground plane size.
        floor_solimp: Ground plane solver impedance.
        option_overrides: Extra attributes to set on ``spec.option``.
        compiler_overrides: Extra attributes to set on ``spec.compiler``.
        visual_overrides: Nested visual overrides, e.g.
            ``{"global_": {"azimuth": 90}}``.
        size_overrides: Extra integer attributes on the spec, such as
            ``{"nconmax": 2000}``.
    """
    spec = mj.MjSpec()
    spec.modelname = sim_name

    spec.compiler.degree = 1 if compiler_angle == "degree" else 0
    spec.compiler.autolimits = autolimits
    _set_attrs(spec.compiler, compiler_overrides, "spec.compiler")

    spec.option.timestep = float(timestep)
    spec.option.integrator = _enum_value(
        integrator, mj.mjtIntegrator, "mjINT", "integrator"
    )
    spec.option.solver = _enum_value(solver, mj.mjtSolver, "mjSOL", "solver")
    spec.option.cone = _enum_value(cone, mj.mjtCone, "mjCONE", "cone")
    spec.option.gravity = _vector(gravity, 3, "gravity")
    spec.option.sdf_iterations = int(sdf_iterations)
    spec.option.sdf_initpoints = int(sdf_initpoints)
    spec.option.noslip_iterations = int(noslip_iterations)
    if tolerance is not None:
        spec.option.tolerance = float(tolerance)
    if iterations is not None:
        spec.option.iterations = int(iterations)

    _set_multiccd(spec.option, enabled=enable_multiccd)
    if speculative and nativeccd is False:
        raise ValueError("speculative contacts require nativeccd=True")
    nativeccd_enabled = (multiccd or speculative) if nativeccd is None else nativeccd
    _set_disable_flag(
        spec.option,
        int(mj.mjtDisableBit.mjDSBL_NATIVECCD),
        disabled=not nativeccd_enabled,
    )
    _set_enable_flag(spec.option, int(mj.mjtEnableBit.mjENBL_SPECULATIVE), speculative)
    _set_attrs(spec.option, option_overrides, "spec.option")

    spec.memory = _parse_memory(memory)
    if size_overrides is not None:
        for key, value in size_overrides.items():
            if not hasattr(spec, key):
                msg = f"MjSpec has no size attribute {key!r}"
                raise AttributeError(msg)
            setattr(spec, key, int(value))

    spec.stat.center = _vector(statistic_center, 3, "statistic_center")
    spec.stat.extent = float(statistic_extent)
    spec.stat.meansize = float(statistic_meansize)

    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.ambient = [0.1, 0.1, 0.1]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.rgba.haze = [0.15, 0.25, 0.35, 1.0]
    spec.visual.global_.azimuth = 120
    spec.visual.global_.elevation = -20
    spec.visual.global_.offwidth = int(offwidth)
    spec.visual.global_.offheight = int(offheight)
    if visual_overrides is not None:
        for group, attrs in visual_overrides.items():
            target = getattr(spec.visual, group)
            _set_attrs(target, attrs, f"spec.visual.{group}")

    if add_assets:
        spec.add_texture(
            type=mj.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
            rgb1=[0.3, 0.5, 0.7],
            rgb2=[0.0, 0.0, 0.0],
            width=512,
            height=3072,
        )
        spec.add_texture(
            name="groundplane",
            type=mj.mjtTexture.mjTEXTURE_2D,
            builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER,
            mark=mj.mjtMark.mjMARK_EDGE,
            rgb1=[0.2, 0.3, 0.4],
            rgb2=[0.1, 0.2, 0.3],
            markrgb=[0.8, 0.8, 0.8],
            width=300,
            height=300,
        )
        spec.add_material(
            name="groundplane",
            textures=["", "groundplane"],
            texuniform=True,
            texrepeat=[5.0, 5.0],
            reflectance=0.2,
        )

    if add_light:
        spec.worldbody.add_light(
            pos=[0.0, 0.0, 1.5],
            dir=[0.0, 0.0, -1.0],
            type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        )

    if add_floor:
        floor_kwargs = {
            "name": "floor",
            "size": _vector(floor_size, 3, "floor_size"),
            "type": mj.mjtGeom.mjGEOM_PLANE,
            "solimp": _vector(floor_solimp, 5, "floor_solimp"),
        }
        if add_assets:
            floor_kwargs["material"] = "groundplane"
        spec.worldbody.add_geom(**floor_kwargs)

    return _ensure_to_xml_string(spec)


def _safe_mj_name(name: str) -> str:
    safe = re.sub(r"[^0-9A-Za-z_:/.-]+", "_", name).strip("_")
    return safe or "mesh"


def _vector(value: Sequence[float] | float, length: int, name: str) -> list[float]:
    if isinstance(value, (int, float)):
        return [float(value)] * length
    if isinstance(value, str):
        msg = f"{name} must be a number or a sequence of {length} numbers"
        raise TypeError(msg)

    values = [float(x) for x in value]
    if len(values) != length:
        msg = f"{name} must contain {length} values, got {len(values)}"
        raise ValueError(msg)
    return values


def _float_list(
    value: Sequence[float] | float | str | None,
    length: int,
    default: Sequence[float],
) -> list[float]:
    if value is None:
        values = [float(x) for x in default]
    elif isinstance(value, str):
        values = [float(x) for x in value.split()]
    elif isinstance(value, (int, float)):
        values = [float(value)]
    else:
        values = [float(x) for x in value]

    if not values:
        values = [float(x) for x in default]
    if len(values) < length:
        values.extend(float(x) for x in default[len(values) : length])
    if len(values) > length:
        values = values[:length]
    return values


def _optional_vector(
    value: Sequence[float] | None,
    length: int,
    name: str,
) -> list[float] | None:
    if value is None:
        return None
    return _vector(value, length, name)


def _geom_type(value: mj.mjtGeom | int | str, name: str) -> mj.mjtGeom | int:
    if not isinstance(value, str):
        return value

    key = value.strip().upper()
    if not key.startswith("MJGEOM_"):
        key = f"MJGEOM_{key}"
    key = key.replace("MJGEOM_", "mjGEOM_", 1)

    if not hasattr(mj.mjtGeom, key):
        msg = f"{name} must be a mujoco.mjtGeom value or valid geom type string"
        raise ValueError(msg)
    return getattr(mj.mjtGeom, key)


def _load_triangle_mesh(path: Path):
    import open3d as o3d

    loaded_mesh = o3d.io.read_triangle_mesh(str(path), enable_post_processing=True)
    if not loaded_mesh.has_vertices():
        msg = f"Mesh file {path} has no vertices"
        raise ValueError(msg)
    if not loaded_mesh.has_triangles():
        msg = f"Mesh file {path} has no triangles"
        raise ValueError(msg)
    return loaded_mesh


def _clean_triangle_mesh(triangle_mesh):
    triangle_mesh.remove_duplicated_vertices()
    triangle_mesh.remove_duplicated_triangles()
    triangle_mesh.remove_degenerate_triangles()
    triangle_mesh.remove_unreferenced_vertices()
    triangle_mesh.compute_vertex_normals()
    return triangle_mesh


def _decimate_triangle_mesh(
    triangle_mesh,
    decimation_ratio: float,
    decimation_method: Literal["quadric", "clustering", "none"],
    preserve_volume: bool,
    max_error: float | None,
    voxel_size: float | None,
):
    import numpy as np
    import open3d as o3d

    mesh_copy = o3d.geometry.TriangleMesh(triangle_mesh)
    if decimation_method == "none" or decimation_ratio >= 1.0:
        return _clean_triangle_mesh(mesh_copy)

    current_triangles = len(mesh_copy.triangles)
    target_triangles = max(4, int(current_triangles * decimation_ratio))

    if decimation_method == "quadric":
        decimated_mesh = mesh_copy.simplify_quadric_decimation(
            target_number_of_triangles=target_triangles,
            maximum_error=np.inf if max_error is None else max_error,
            boundary_weight=1.0 if preserve_volume else 0.0,
        )
    elif decimation_method == "clustering":
        if voxel_size is None:
            diagonal = float(
                np.linalg.norm(mesh_copy.get_max_bound() - mesh_copy.get_min_bound())
            )
            voxel_size = max(diagonal, 1.0) * 0.01 * np.sqrt(1.0 / decimation_ratio)
        decimated_mesh = mesh_copy.simplify_vertex_clustering(voxel_size=voxel_size)
    else:
        msg = "decimation_method must be 'quadric', 'clustering', or 'none'"
        raise ValueError(msg)

    return _clean_triangle_mesh(decimated_mesh)


def _mesh_arrays(triangle_mesh) -> tuple[list[float], list[int]]:
    import numpy as np

    vertices = np.asarray(triangle_mesh.vertices, dtype=np.float64).reshape(-1)
    triangles = np.asarray(triangle_mesh.triangles, dtype=np.int32).reshape(-1)
    return vertices.tolist(), triangles.tolist()


def _collision_cache_path(
    source_path: Path,
    cache_dir: Path,
    decimation_ratio: float,
    decimation_method: str,
    preserve_volume: bool,
    max_error: float | None,
    voxel_size: float | None,
) -> Path:
    stat = source_path.stat()
    cache_key = "|".join(
        [
            "mjsim-mesh-v1",
            str(source_path.resolve()),
            str(stat.st_size),
            str(stat.st_mtime_ns),
            str(decimation_ratio),
            decimation_method,
            str(preserve_volume),
            str(max_error),
            str(voxel_size),
        ]
    )
    digest = hashlib.sha256(cache_key.encode()).hexdigest()[:16]
    return cache_dir / f"{_safe_mj_name(source_path.stem)}_collision_{digest}.obj"


def _grid_points_elements_2d(
    count: tuple[int, int],
    spacing: tuple[float, float],
) -> tuple[np.ndarray, list[int]]:
    nx, ny = count
    sx, sy = spacing
    points = np.zeros((nx * ny, 3), dtype=float)

    index = 0
    for ix in range(nx):
        for iy in range(ny):
            points[index] = [
                sx * (ix - 0.5 * (nx - 1)),
                sy * (iy - 0.5 * (ny - 1)),
                0.0,
            ]
            index += 1

    elements: list[int] = []
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            v0 = ix * ny + iy
            v1 = (ix + 1) * ny + iy
            v2 = (ix + 1) * ny + (iy + 1)
            v3 = ix * ny + (iy + 1)
            elements.extend([v0, v1, v2, v0, v2, v3])

    return points, elements


def _grid_points_elements_3d(
    count: tuple[int, int, int],
    spacing: tuple[float, float, float],
) -> tuple[np.ndarray, list[int]]:
    nx, ny, nz = count
    sx, sy, sz = spacing
    points = np.zeros((nx * ny * nz, 3), dtype=float)

    index = 0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                points[index] = [
                    sx * (ix - 0.5 * (nx - 1)),
                    sy * (iy - 0.5 * (ny - 1)),
                    sz * (iz - 0.5 * (nz - 1)),
                ]
                index += 1

    cube_to_tets = [
        [0, 3, 1, 7],
        [0, 1, 4, 7],
        [1, 3, 2, 7],
        [1, 2, 6, 7],
        [1, 5, 4, 7],
        [1, 6, 5, 7],
    ]
    elements: list[int] = []
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            for iz in range(nz - 1):
                vertices = [
                    ix * ny * nz + iy * nz + iz,
                    (ix + 1) * ny * nz + iy * nz + iz,
                    (ix + 1) * ny * nz + (iy + 1) * nz + iz,
                    ix * ny * nz + (iy + 1) * nz + iz,
                    ix * ny * nz + iy * nz + (iz + 1),
                    (ix + 1) * ny * nz + iy * nz + (iz + 1),
                    (ix + 1) * ny * nz + (iy + 1) * nz + (iz + 1),
                    ix * ny * nz + (iy + 1) * nz + (iz + 1),
                ]
                for tet in cube_to_tets:
                    elements.extend([vertices[i] for i in tet])

    return points, elements


def _parse_flex_selfcollide(value: str | int) -> int:
    if isinstance(value, int):
        return value
    key = value.strip().lower()
    mapping = {
        "none": getattr(mj.mjtFlexSelf, "mjFLEXSELF_NONE", 0),
        "self": getattr(mj.mjtFlexSelf, "mjFLEXSELF_NARROW", 1),
        "all": getattr(mj.mjtFlexSelf, "mjFLEXSELF_BVH", 2),
    }
    if key not in mapping:
        msg = f"Unknown flex selfcollide setting: {value}"
        raise ValueError(msg)
    return mapping[key]


def _parse_flex_elastic2d(value: str | int) -> int:
    if isinstance(value, int):
        return value
    key = value.strip().lower()
    mapping = {
        "none": 0,
        "bend": 1,
        "stretch": 2,
        "both": 3,
    }
    if key not in mapping:
        msg = f"Unknown flex elastic2d setting: {value}"
        raise ValueError(msg)
    return mapping[key]


def _flex_grid_spec(
    *,
    model_name: str,
    name: str,
    count: Sequence[int],
    spacing: Sequence[float],
    dim: int,
    mass: float,
    rgba: Sequence[float],
    radius: float,
    inertiabox: float,
    friction: Sequence[float] | str | None,
    solref: Sequence[float] | str | None,
    solimp: Sequence[float] | str | None,
    condim: int | None,
    margin: float | None,
    gap: float | None,
    selfcollide: str | int | None,
    edge_equality: bool,
    edge_damping: float | None,
    edge_stiffness: float | None,
    damping: float | None,
    young: float | None,
    poisson: float | None,
    thickness: float | None,
    elastic2d: str | int | None,
) -> mj.MjSpec:
    if dim not in (1, 2, 3):
        msg = f"dim must be 1, 2, or 3, got {dim}"
        raise ValueError(msg)

    count_vec = [int(x) for x in count]
    if len(count_vec) != 3:
        msg = f"count must contain 3 integers, got {count}"
        raise ValueError(msg)
    if dim == 1:
        count_vec[1] = 1
        count_vec[2] = 1
        if count_vec[0] < 2:
            msg = f"1D flex objects require at least 2 points, got {count_vec}"
            raise ValueError(msg)
    elif dim == 2:
        count_vec[2] = 1
        if count_vec[0] < 2 or count_vec[1] < 2:
            msg = f"2D flex objects require at least 2x2 points, got {count_vec}"
            raise ValueError(msg)
    else:
        if any(value < 2 for value in count_vec):
            msg = f"3D flex objects require at least 2x2x2 points, got {count_vec}"
            raise ValueError(msg)

    spacing_vec = _float_list(spacing, 3, (0.1, 0.1, 0.1))

    spec = mj.MjSpec()
    spec.modelname = _safe_mj_name(model_name)
    flex_name = _safe_mj_name(name)
    root = spec.worldbody.add_body(name=f"{flex_name}_root")
    flex = root.make_flex(
        name=flex_name,
        type="grid",
        dim=dim,
        count=count_vec,
        spacing=spacing_vec,
        radius=float(radius),
        mass=float(mass),
        inertiabox=float(inertiabox),
        equality=int(bool(edge_equality)),
        flatskin=1 if dim == 3 else 0,
        elastic2d=_parse_flex_elastic2d(elastic2d) if elastic2d is not None else 0,
    )

    flex.rgba = _float_list(rgba, 4, (0.3, 0.5, 0.8, 0.7))
    flex.radius = float(radius)

    if condim is not None:
        flex.condim = int(condim)
    if friction is not None:
        flex.friction = _float_list(friction, 3, (0.3, 0.3, 0.3))
    if solref is not None:
        flex.solref = _float_list(solref, 2, (0.02, 1.0))
    if solimp is not None:
        flex.solimp = _float_list(solimp, 5, (0.95, 0.99, 0.001, 0.5, 2.0))
    if margin is not None:
        flex.margin = float(margin)
    if gap is not None:
        flex.gap = float(gap)
    if selfcollide is not None:
        flex.selfcollide = _parse_flex_selfcollide(selfcollide)

    if edge_damping is not None:
        flex.edgedamping = float(edge_damping)
    if dim == 1 and edge_stiffness is not None:
        flex.edgestiffness = float(edge_stiffness)
    if damping is not None:
        flex.damping = float(damping)
    if young is not None:
        flex.young = float(young)
    if poisson is not None:
        flex.poisson = float(poisson)
    if thickness is not None:
        flex.thickness = float(thickness)
    if dim == 3:
        flex.flatskin = 1
    if young is not None and young > 0:
        spec.option.integrator = mj.mjtIntegrator.mjINT_DISCRETE
        spec.option.solver = mj.mjtSolver.mjSOL_CG
    return _ensure_to_xml_string(spec)


def _warn_if_mesh_likely_millimeters(
    source_path: Path,
    triangle_mesh,
    scale: Sequence[float],
    threshold: float,
    function_call: str = "mjsim.mesh",
) -> None:
    extents = triangle_mesh.get_max_bound() - triangle_mesh.get_min_bound()
    scaled_extents = [float(extents[i]) * abs(scale[i]) for i in range(3)]
    max_scaled_extent = max(scaled_extents)
    if max_scaled_extent < threshold:
        return

    unscaled = " ".join(f"{float(value):.3g}" for value in extents)
    scaled = " ".join(f"{value:.3g}" for value in scaled_extents)
    print(
        "\033[33m"
        "Warning: "
        f"mesh '{source_path}' has extents [{unscaled}] before scaling "
        f"and [{scaled}] after scaling. This looks like a mesh exported in "
        "millimeters while MuJoCo expects meters. Fix: pass scale=0.001 "
        f"to {function_call}(...)."
        "\033[0m"
    )


def mesh(
    path: str | Path,
    model_name: str | None = None,
    name: str | None = None,
    scale: Sequence[float] | float = 1.0,
    pos: Sequence[float] | None = None,
    euler: Sequence[float] | None = None,
    quat: Sequence[float] | None = None,
    geom_pos: Sequence[float] | None = None,
    geom_euler: Sequence[float] | None = None,
    geom_quat: Sequence[float] | None = None,
    freejoint: bool = False,
    decimation_ratio: float = 0.05,
    decimation_method: Literal["quadric", "clustering", "none"] = "quadric",
    preserve_volume: bool = True,
    max_error: float | None = None,
    voxel_size: float | None = None,
    cache_dir: str | Path = ".cache",
    use_cache: bool = True,
    overwrite_cache: bool = False,
    visual: bool = True,
    collision: bool = True,
    visual_rgba: Sequence[float] = (0.9, 0.9, 0.95, 1.0),
    collision_rgba: Sequence[float] = (0.9, 0.0, 0.0, 0.3),
    collision_geom_type: mj.mjtGeom | int | str = mj.mjtGeom.mjGEOM_MESH,
    density: float = 1.0,
    friction: Sequence[float] = (0.1, 0.005, 0.0001),
    solref: Sequence[float] = (0.02, 1.0),
    solimp: Sequence[float] = (0.9, 0.95, 0.001, 0.5, 2.0),
    contype: int = 1,
    conaffinity: int = 1,
    visual_group: int = 2,
    collision_group: int = 3,
    warn_if_millimeters: bool = True,
    millimeter_warning_threshold: float = 10.0,
) -> mj.MjSpec:
    """
    Create an attachable MuJoCo mesh spec with separate visual and collision geoms.

    The source mesh is used for the visual geom. A simplified collision mesh is
    generated with Open3D and written to ``cache_dir`` so later runs can reuse it.

    Args:
        path: Mesh file to load. Any format supported by Open3D can be used.
        model_name: MuJoCo model name. Defaults to the sanitized file stem.
        name: Body and geom name stem. Defaults to ``model_name``.
        scale: Scalar or XYZ scale passed to both MuJoCo mesh assets.
        pos: Optional body position.
        euler: Optional body Euler rotation.
        quat: Optional body quaternion rotation.
        geom_pos: Optional local position for both visual and collision geoms.
        geom_euler: Optional local Euler rotation for both geoms.
        geom_quat: Optional local quaternion rotation for both geoms.
        freejoint: Add a free joint to the mesh body.
        decimation_ratio: Fraction of triangles to keep in the collision mesh.
        decimation_method: ``"quadric"``, ``"clustering"``, or ``"none"``.
        preserve_volume: Uses Open3D's boundary weight for quadric decimation.
        max_error: Optional quadric decimation error bound.
        voxel_size: Optional clustering voxel size.
        cache_dir: Directory for decimated collision OBJ files.
        use_cache: Reuse an existing collision cache file when available.
        overwrite_cache: Regenerate the collision cache even when it exists.
        visual: Add the high-resolution visual geom.
        collision: Add the simplified collision geom.
        visual_rgba: RGBA for the visual geom.
        collision_rgba: RGBA for the collision geom.
        collision_geom_type: MuJoCo geom type for collisions, e.g. ``"mesh"`` or
            ``"sdf"``.
        density: Density for the collision geom.
        friction: Collision geom friction.
        solref: Collision geom solver reference.
        solimp: Collision geom solver impedance.
        contype: Collision type bitmask.
        conaffinity: Collision affinity bitmask.
        visual_group: MuJoCo visualization group for the visual geom.
        collision_group: MuJoCo visualization group for the collision geom.
        warn_if_millimeters: Warn when scaled mesh extents look like millimeters.
        millimeter_warning_threshold: Largest scaled extent, in meters, above
            which the mesh is considered suspicious.

    Returns:
        An ``MjSpec`` containing a single body with mesh assets and geoms.
    """
    source_path = Path(path).expanduser()
    if not source_path.is_file():
        msg = f"Mesh file does not exist: {source_path}"
        raise FileNotFoundError(msg)
    if not 0.0 < decimation_ratio <= 1.0:
        msg = f"decimation_ratio must be in the interval (0, 1], got {decimation_ratio}"
        raise ValueError(msg)
    if euler is not None and quat is not None:
        msg = "Pass either euler or quat for the body rotation, not both"
        raise ValueError(msg)
    if geom_euler is not None and geom_quat is not None:
        msg = "Pass either geom_euler or geom_quat for the geom rotation, not both"
        raise ValueError(msg)
    if not visual and not collision:
        msg = "At least one of visual or collision must be enabled"
        raise ValueError(msg)

    mesh_name = _safe_mj_name(name or model_name or source_path.stem)
    spec = mj.MjSpec()
    spec.modelname = _safe_mj_name(model_name or mesh_name)

    visual_mesh = _clean_triangle_mesh(_load_triangle_mesh(source_path))
    scale_xyz = _vector(scale, 3, "scale")
    if warn_if_millimeters:
        _warn_if_mesh_likely_millimeters(
            source_path=source_path,
            triangle_mesh=visual_mesh,
            scale=scale_xyz,
            threshold=millimeter_warning_threshold,
        )

    cache_path = _collision_cache_path(
        source_path=source_path,
        cache_dir=Path(cache_dir).expanduser(),
        decimation_ratio=decimation_ratio,
        decimation_method=decimation_method,
        preserve_volume=preserve_volume,
        max_error=max_error,
        voxel_size=voxel_size,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if use_cache and cache_path.exists() and not overwrite_cache:
        collision_mesh = _load_triangle_mesh(cache_path)
    else:
        collision_mesh = _decimate_triangle_mesh(
            triangle_mesh=visual_mesh,
            decimation_ratio=decimation_ratio,
            decimation_method=decimation_method,
            preserve_volume=preserve_volume,
            max_error=max_error,
            voxel_size=voxel_size,
        )

        import open3d as o3d

        collision_mesh.triangle_normals = o3d.utility.Vector3dVector()
        if not o3d.io.write_triangle_mesh(
            str(cache_path),
            collision_mesh,
            write_ascii=True,
            write_vertex_normals=False,
            write_vertex_colors=False,
            write_triangle_uvs=False,
        ):
            msg = f"Failed to write collision mesh cache: {cache_path}"
            raise OSError(msg)
        print(f"Saved decimated collision mesh to: {cache_path}")

    body_kwargs = {"name": mesh_name}
    body_pos = _optional_vector(pos, 3, "pos")
    body_euler = _optional_vector(euler, 3, "euler")
    body_quat = _optional_vector(quat, 4, "quat")
    if body_pos is not None:
        body_kwargs["pos"] = body_pos
    if body_euler is not None:
        body_kwargs["euler"] = body_euler
    if body_quat is not None:
        body_kwargs["quat"] = body_quat

    body = spec.worldbody.add_body(**body_kwargs)
    if freejoint:
        body.add_freejoint()

    geom_kwargs = {}
    local_pos = _optional_vector(geom_pos, 3, "geom_pos")
    local_euler = _optional_vector(geom_euler, 3, "geom_euler")
    local_quat = _optional_vector(geom_quat, 4, "geom_quat")
    if local_pos is not None:
        geom_kwargs["pos"] = local_pos
    if local_euler is not None:
        geom_kwargs["euler"] = local_euler
    if local_quat is not None:
        geom_kwargs["quat"] = local_quat

    if visual:
        visual_vertices, visual_triangles = _mesh_arrays(visual_mesh)
        visual_asset_name = f"{mesh_name}_visual_mesh"
        spec.add_mesh(
            name=visual_asset_name,
            uservert=visual_vertices,
            userface=visual_triangles,
            scale=scale_xyz,
        )
        body.add_geom(
            name=f"{mesh_name}_visual",
            type=mj.mjtGeom.mjGEOM_MESH,
            meshname=visual_asset_name,
            rgba=_vector(visual_rgba, 4, "visual_rgba"),
            density=0.0,
            contype=0,
            conaffinity=0,
            group=visual_group,
            **geom_kwargs,
        )

    if collision:
        collision_vertices, collision_triangles = _mesh_arrays(collision_mesh)
        collision_asset_name = f"{mesh_name}_collision_mesh"
        spec.add_mesh(
            name=collision_asset_name,
            uservert=collision_vertices,
            userface=collision_triangles,
            scale=scale_xyz,
        )
        body.add_geom(
            name=f"{mesh_name}_collision",
            type=_geom_type(collision_geom_type, "collision_geom_type"),
            meshname=collision_asset_name,
            rgba=_vector(collision_rgba, 4, "collision_rgba"),
            density=density,
            friction=_vector(friction, 3, "friction"),
            solref=_vector(solref, 2, "solref"),
            solimp=_vector(solimp, 5, "solimp"),
            contype=contype,
            conaffinity=conaffinity,
            group=collision_group,
            **geom_kwargs,
        )

    try:
        spec._mesh_cache_path = str(cache_path)
    except Exception:
        pass

    return spec


def deformable_mesh(
    path: str | Path,
    model_name: str | None = None,
    name: str | None = None,
    scale: Sequence[float] | float = 1.0,
    pos: Sequence[float] | None = None,
    euler: Sequence[float] | None = None,
    quat: Sequence[float] | None = None,
    dim: int = 2,
    dof: str = "quadratic",
    mass: float = 0.05,
    radius: float = 0.001,
    rgba: Sequence[float] = (0.0, 0.7, 0.7, 1.0),
    young: float = 10.0,
    poisson: float = 0.1,
    damping: float = 0.001,
    thickness: float = 0.001,
    elastic2d: str | None = "stretch",
    selfcollide: str = "none",
    internal: bool | str = False,
    condim: int | None = None,
    solref: Sequence[float] | str | None = None,
    solimp: Sequence[float] | str | None = None,
    warn_if_millimeters: bool = True,
    millimeter_warning_threshold: float = 10.0,
) -> mj.MjSpec:
    """
    Create a deformable mesh using MuJoCo's ``flexcomp type="mesh"`` compiler.

    This is useful for OBJ surface meshes such as the Stanford bunny. The default
    parameters favor a soft, stable surface mesh that can be stepped directly
    with the default ``empty_scene`` timestep. When attaching to another spec,
    create the parent with
    ``empty_scene(integrator="discrete", solver="CG", noslip_iterations=0)``
    so it retains the integration settings required for elastic flexes.
    The removed ``internal`` contact option must be left disabled.
    """
    source_path = Path(path).expanduser()
    if not source_path.is_file():
        msg = f"Mesh file does not exist: {source_path}"
        raise FileNotFoundError(msg)
    if euler is not None and quat is not None:
        msg = "Pass either euler or quat for the flexcomp rotation, not both"
        raise ValueError(msg)
    if dim not in (2, 3):
        msg = f"dim must be 2 or 3, got {dim}"
        raise ValueError(msg)
    if mass <= 0:
        msg = f"mass must be positive, got {mass}"
        raise ValueError(msg)
    if radius < 0:
        msg = f"radius must be non-negative, got {radius}"
        raise ValueError(msg)
    if young <= 0:
        msg = f"young must be positive, got {young}"
        raise ValueError(msg)
    if damping < 0:
        msg = f"damping must be non-negative, got {damping}"
        raise ValueError(msg)
    if thickness <= 0:
        msg = f"thickness must be positive, got {thickness}"
        raise ValueError(msg)

    mesh_name = _safe_mj_name(name or model_name or source_path.stem)
    model_name = _safe_mj_name(model_name or mesh_name)
    scale_xyz = _vector(scale, 3, "scale")

    if warn_if_millimeters:
        _warn_if_mesh_likely_millimeters(
            source_path=source_path,
            triangle_mesh=_clean_triangle_mesh(_load_triangle_mesh(source_path)),
            scale=scale_xyz,
            threshold=millimeter_warning_threshold,
            function_call="mjsim.deformable_mesh",
        )

    if internal is not False and internal != "false":
        raise ValueError("MuJoCo no longer supports internal flex contacts")
    spec = mj.MjSpec()
    spec.modelname = model_name
    spec.compiler.degree = False
    spec.option.solver = mj.mjtSolver.mjSOL_CG
    spec.option.tolerance = 1e-6
    spec.option.timestep = 0.001
    spec.option.integrator = mj.mjtIntegrator.mjINT_DISCRETE
    spec.memory = 100 * 1024 * 1024
    flex_pos = _optional_vector(pos, 3, "pos")
    flex_euler = _optional_vector(euler, 3, "euler")
    flex_quat = _optional_vector(quat, 4, "quat")
    if flex_euler is not None:
        flex_quat = np.empty(4)
        mj.mju_euler2Quat(flex_quat, flex_euler, "xyz")
    flex = spec.worldbody.make_flex(
        name=mesh_name,
        type="mesh",
        file=str(source_path.resolve()),
        dim=dim,
        dof=dof,
        mass=mass,
        radius=radius,
        elastic2d=_parse_flex_elastic2d(elastic2d) if elastic2d is not None else 0,
        scale=scale_xyz,
        pos=flex_pos,
        quat=flex_quat,
    )
    flex.rgba[:] = _float_list(rgba, 4, (0.0, 0.7, 0.7, 1.0))
    flex.young, flex.poisson, flex.damping = young, poisson, damping
    if dim == 2:
        flex.thickness = thickness
    if elastic2d is not None:
        flex.elastic2d = _parse_flex_elastic2d(elastic2d)
    flex.selfcollide = _parse_flex_selfcollide(selfcollide)
    if condim is not None:
        flex.condim = condim
    if solref is not None:
        flex.solref[:] = _float_list(solref, 2, (0.01, 1.0))
    if solimp is not None:
        values = _float_list(solimp, 3, (0.95, 0.99, 0.0001))
        flex.solimp[:3] = values
    return _ensure_to_xml_string(spec)


def dlo(
    model_name: str = "rope",
    prefix: str | None = None,
    n_segments: int = 10,
    length: float = 1.0,
    spacing: Sequence[float] | float | None = None,
    mass: float = 0.2,
    radius: float = 0.002,
    rgba: Sequence[float] = (0.2, 0.2, 0.2, 1.0),
    condim: int = 3,
    friction: Sequence[float] | str | None = None,
    solref: Sequence[float] | str | None = None,
    solimp: Sequence[float] | str | None = None,
    selfcollide: str = "none",
    edge_damping: float = 0.0,
    edge_stiffness: float | None = None,
    damping: float | None = None,
) -> mj.MjSpec:
    """
    Create a deformable linear object using MuJoCo's ``make_flex`` grid API.

    This is a flexible string with edge constraints. For bending and torsional
    elasticity, use the native rod helper :func:`cable`.
    """
    assert n_segments > 1, f"n_segments should be above 1, got {n_segments=}"
    assert length > 0, f"length should be above 0, got {length=}"
    assert mass > 0, f"mass should be above 0, got {mass=}"
    assert radius >= 0, f"radius should be non-negative, got {radius=}"

    prefix = f"{model_name}:" if prefix is None else prefix
    name = _safe_mj_name(prefix.rstrip(":/"))

    if spacing is None:
        step = length / max(n_segments - 1, 1)
        spacing_vec = [step, step, step]
    elif isinstance(spacing, (int, float)):
        spacing_vec = [float(spacing)] * 3
    else:
        spacing_vec = _float_list(spacing, 3, (length, length, length))

    return _flex_grid_spec(
        model_name=model_name,
        name=name,
        count=(n_segments, 1, 1),
        spacing=spacing_vec,
        dim=1,
        mass=mass,
        rgba=rgba,
        radius=radius,
        inertiabox=max(radius, 0.001),
        friction=friction,
        solref=solref,
        solimp=solimp,
        condim=condim,
        margin=None,
        gap=None,
        selfcollide=selfcollide,
        edge_equality=True,
        edge_damping=edge_damping,
        edge_stiffness=edge_stiffness,
        damping=damping,
        young=None,
        poisson=None,
        thickness=None,
        elastic2d=None,
    )


def dqo(
    model_name: str,
    prefix: str,
    count: list[int],
    size: float,
    initial: str,
    stretch: float,
    bend: float,
    shear: float,
    segment_size: float,
    segment_geom_type: mj.mjtGeom,
    **kwargs,
) -> mj.MjSpec:
    """
    Create a deformable quadratic object using MuJoCo's ``make_flex`` grid API.

    This function generates a cloth-like deformable object composed of a grid of segments
    with configurable physical properties including stretch, bend, and shear stiffness.

    Additional contact/appearance arguments use geom_* prefixes.
    Set damping for Rayleigh elastic damping; joint_* options are unsupported.

    Args:
        model_name: Name of the model.
        prefix: Prefix for generated flex elements in the model.
        count: Number of points as [x_count, y_count, 1].
        size: Overall size of the DQO (width, height).
        initial: Initial condition specification ("flat", "ball", "none", "free").
        stretch: Stretch stiffness coefficient for the cloth.
        bend: Bending stiffness coefficient for the cloth.
        shear: Shear stiffness coefficient for the cloth.
        segment_size: Size parameter for each segment geometry (thickness for cloth).
        segment_geom_type: Geometry type for segments (from mj.mjtGeom enum).
        **kwargs: Additional geom_* contact/appearance parameters and flex
            elasticity parameters such as damping.

    Returns:
        mj.MjSpec: MuJoCo model specification object.

    Raises:
        AssertionError: If input validation fails for any parameter.

    Examples:
        >>> # Create a basic cloth with 10x10 segments
        >>> cloth_spec = dqo(
        ...     model_name="cloth",
        ...     prefix="cloth:",
        ...     count=[10, 10, 1],
        ...     size=1.0,
        ...     initial="flat",
        ...     stretch=10000.0,
        ...     bend=1000.0,
        ...     shear=5000.0,
        ...     segment_size=0.001,
        ...     segment_geom_type=mj.mjtGeom.mjGEOM_BOX
        ... )

        >>> # Create a cloth with additional geom and joint arguments
        >>> cloth_spec = dqo(
        ...     model_name="advanced_cloth",
        ...     prefix="cloth:",
        ...     count=[20, 20, 1],
        ...     size=2.0,
        ...     initial="ball",
        ...     stretch=15000.0,
        ...     bend=2000.0,
        ...     shear=8000.0,
        ...     segment_size=0.002,
        ...     segment_geom_type=mj.mjtGeom.mjGEOM_BOX,
        ...     geom_rgba=[0.2, 0.8, 0.2, 0.8],
        ...     geom_mass="0.005",
        ...     geom_friction="1.0 0.5 0.1",
        ...     geom_condim="4",
        ...     geom_solref="0.0001 0.9",
        ...     geom_solimp="0.8 0.9 0.001",
        ...     damping=0.002
        ... )
    """
    # Separate geom, joint, and flex arguments from kwargs
    geom_args = {}
    joint_args = {}
    flex_args = {}

    for key, value in kwargs.items():
        if key.startswith("geom_"):
            geom_args[key[5:]] = value  # Remove 'geom_' prefix
        elif key.startswith("joint_"):
            joint_args[key[6:]] = value  # Remove 'joint_' prefix
        else:
            flex_args[key] = value

    if joint_args:
        raise ValueError(
            "Elastic flexes do not support joint_* options; use damping for Rayleigh elastic damping"
        )

    # Extract geometry type string from enum
    geom_type = segment_geom_type.__str__().split("_")[-1].lower()

    # Input validation
    assert isinstance(model_name, str) and model_name, (
        f"model_name must be a non-empty string, got {model_name=}"
    )
    assert isinstance(prefix, str) and prefix, (
        f"prefix must be a non-empty string, got {prefix=}"
    )

    # Validate count - DQO is a 2D/quadratic grid. Use dlo() for 1D and dco()
    # for volumetric 3D objects.
    assert isinstance(count, list) and len(count) == 3, (
        f"count must be a list of 3 integers, got {count=}"
    )
    assert all(isinstance(x, int) and x > 0 for x in count), (
        f"All count values must be positive integers, got {count=}"
    )
    if count[0] < 2 or count[1] < 2 or count[2] != 1:
        msg = f"DQO requires a 2D count [nx, ny, 1]; use dlo() or dco() for {count=}"
        raise ValueError(msg)

    # Validate numeric parameters
    assert isinstance(size, (int, float)) and size > 0, (
        f"size must be positive, got {size=}"
    )
    assert isinstance(segment_size, (int, float)) and segment_size > 0, (
        f"segment_size must be positive, got {segment_size=}"
    )
    assert isinstance(stretch, (int, float)) and stretch >= 0, (
        f"stretch must be non-negative, got {stretch=}"
    )
    assert isinstance(bend, (int, float)) and bend >= 0, (
        f"bend must be non-negative, got {bend=}"
    )
    assert isinstance(shear, (int, float)) and shear >= 0, (
        f"shear must be non-negative, got {shear=}"
    )

    # Validate initial condition
    valid_initial_conditions = {"flat", "ball", "none", "free"}
    assert isinstance(initial, str), f"initial must be a string, got {initial=}"
    if initial not in valid_initial_conditions:
        print(
            f"Warning: {initial=} is not a common initial condition. "
            f"Common values are: {valid_initial_conditions}"
        )

    # Validate geometry type
    valid_geom_types = {"box", "sphere", "capsule", "cylinder", "ellipsoid", "mesh"}
    assert geom_type in valid_geom_types, (
        f"Invalid geometry type: {geom_type}. Must be one of {valid_geom_types}"
    )

    dim = 2
    spacing = flex_args.pop("spacing", None)
    if spacing is None:
        x_spacing = size / max(count[0] - 1, 1)
        y_spacing = size / max(count[1] - 1, 1)
        z_spacing = min(x_spacing, y_spacing)
        spacing = [
            x_spacing,
            y_spacing,
            z_spacing,
        ]
    else:
        spacing = _float_list(spacing, 3, (size, size, size))

    per_point_mass = float(geom_args.get("mass", 0.01))
    total_mass = float(flex_args.pop("mass", per_point_mass * np.prod(count)))
    rgba = _float_list(
        geom_args.get("rgba", [0.3, 0.5, 0.8, 0.7]),
        4,
        (0.3, 0.5, 0.8, 0.7),
    )

    return _flex_grid_spec(
        model_name=model_name,
        name=model_name if prefix is None else prefix.rstrip(":/"),
        count=count,
        spacing=spacing,
        dim=dim,
        mass=total_mass,
        rgba=rgba,
        radius=float(flex_args.pop("radius", segment_size)),
        inertiabox=float(flex_args.pop("inertiabox", max(segment_size, 0.001))),
        friction=geom_args.get("friction", "1.0 0.3 0.1"),
        solref=geom_args.get("solref", "0.0001 0.9"),
        solimp=geom_args.get("solimp", None),
        condim=int(geom_args.get("condim", 4)),
        margin=flex_args.pop("margin", None),
        gap=flex_args.pop("gap", None),
        selfcollide=flex_args.pop("selfcollide", "none"),
        edge_equality=bool(flex_args.pop("edge_equality", False)),
        edge_damping=flex_args.pop("edge_damping", 0.0),
        edge_stiffness=flex_args.pop("edge_stiffness", None),
        damping=flex_args.pop("damping", None),
        young=flex_args.pop("young", max(stretch, shear)),
        poisson=flex_args.pop("poisson", 0.2),
        thickness=flex_args.pop("thickness", segment_size if dim == 2 else None),
        elastic2d=flex_args.pop("elastic2d", "both" if dim == 2 else None),
    )


def dco(**kwargs) -> mj.MjSpec:
    """
    Convenience alias for a cubic/volumetric deformable object.

    Any keyword arguments are forwarded to :func:`jello`.
    """
    return jello(**kwargs)


def dmo(**kwargs) -> mj.MjSpec:
    """
    Convenience alias for a cloth-like deformable object.

    Any keyword arguments are forwarded to :func:`cloth`.
    """
    return cloth(**kwargs)


def cable(
    model_name: str = "cable",
    prefix: str | None = None,
    curve: str = "0 s 0",
    n_segments: int = 10,
    twist: float = 60000.0,
    bend: float = 10000000.0,
    vmax: float = 0,
    length: float = 1,
    segment_size: float = 0.002,
    mass: float = 0.2,
    initial: str = "free",
    *,
    points: Sequence[Sequence[float]] | None = None,
    damping: float = 0.002,
    **kw_args,
) -> mj.MjSpec:
    """Create a MuJoCo 4 native elastic rod with inextensible edges.

    ``n_segments`` is the number of vertices (at least three). ``bend`` and
    ``twist`` specify Young's and shear moduli in Pa. ``initial='none'`` clamps
    the first edge; ``'ball'`` pins the first vertex; ``'free'`` leaves it free.
    Straight axis curves such as ``'0 s 0'`` run from zero to ``length``.
    Supply an (N, 3) ``points`` array for a curved, stress-free reference shape.

    The flex is named ``prefix.rstrip(':/')``. Vertex bodies are ``<name>_<i>``;
    twist bodies/joints are ``<name>_twist_0`` through ``<name>_twist``.
    Endpoint sites retain ``<prefix>S_first`` and ``<prefix>S_last`` names.
    Sites follow vertex translation; use twist joints to apply rod torsion.
    Parent scenes must use ``integrator='discrete', noslip_iterations=0``.
    State snapshots must include ``mjSTATE_PLASTIC`` (or ``mjSTATE_INTEGRATION``).

    Legacy ``geom_rgba`` and contact attributes remain accepted.
    Use ``damping`` for Rayleigh elastic damping; nonzero ``joint_damping``
    is incompatible with native elastic flexes and is rejected.
    Plugin stress coloring (``vmax``) and other legacy joint/geom options are
    unsupported and rejected instead of silently changing their meaning.
    """
    if n_segments < 3 or length <= 0 or mass <= 0 or segment_size <= 0:
        raise ValueError(
            "cable requires n_segments >= 3 and positive length, mass, radius"
        )
    if bend <= 0 or twist < 0 or damping < 0:
        raise ValueError(
            "bend must be positive; twist and damping must be non-negative"
        )
    if vmax != 0:
        raise ValueError(
            "MuJoCo 4 native rods do not support plugin vmax stress coloring"
        )
    if initial not in {"free", "ball", "none"}:
        raise ValueError("initial must be 'free', 'ball', or 'none'")
    prefix = f"{model_name}:" if prefix is None else prefix
    name = _safe_mj_name(prefix.rstrip(":/"))
    if points is None:
        axes = curve.split()
        if (
            len(axes) != 3
            or axes.count("s") != 1
            or any(x not in {"0", "s"} for x in axes)
        ):
            raise ValueError(
                "Use points=(N, 3) for curved rods; curve supports straight axis curves"
            )
        xyz = np.zeros((n_segments, 3))
        xyz[:, axes.index("s")] = np.linspace(0, length, n_segments)
    else:
        xyz = np.asarray(points, dtype=float)
        if (
            xyz.ndim != 2
            or xyz.shape[1] != 3
            or len(xyz) < 3
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("points must be a finite (N, 3) array with N >= 3")
        if np.any(np.linalg.norm(np.diff(xyz, axis=0), axis=1) <= 0):
            raise ValueError("Adjacent rod points must be distinct")
    if float(kw_args.pop("joint_damping", 0.0)) != 0:
        raise ValueError(
            "Native elastic rods do not support joint_damping; use damping for Rayleigh elastic damping"
        )
    rgba = kw_args.pop("geom_rgba", (0.2, 0.2, 0.2, 1))
    contact = {}
    for key in (
        "friction",
        "condim",
        "solref",
        "solimp",
        "margin",
        "gap",
        "contype",
        "conaffinity",
        "priority",
        "solmix",
    ):
        value = kw_args.pop(f"geom_{key}", None)
        if value is not None:
            contact[key] = value
    if kw_args:
        raise TypeError(
            f"Unsupported native cable options: {', '.join(sorted(kw_args))}"
        )

    spec = mj.MjSpec()
    spec.modelname = model_name
    spec.option.integrator = mj.mjtIntegrator.mjINT_DISCRETE
    spec.option.solver = mj.mjtSolver.mjSOL_CG
    spec.option.noslip_iterations = 0
    pinned = 2 if initial == "none" else 1 if initial == "ball" else 0
    vertex_bodies = []
    vertex_offsets = np.zeros_like(xyz)
    vertex_mass = mass / len(xyz)
    for i, point in enumerate(xyz):
        if i < pinned:
            vertex_bodies.append("world")
            vertex_offsets[i] = point
            continue
        body_name = f"{name}_{i}"
        vertex_bodies.append(body_name)
        body = spec.worldbody.add_body(
            name=body_name,
            pos=point,
            mass=vertex_mass,
            inertia=[vertex_mass * 0.005**2 * 2 / 3] * 3,
            explicitinertial=1,
            ipos=[0, 0, 0],
        )
        for axis in np.eye(3):
            body.add_joint(type=mj.mjtJoint.mjJNT_SLIDE, axis=axis)
    # Native elastic rods have one material-frame twist DOF per edge.
    twist_inertia = mass / (len(xyz) - 1) * segment_size**2 / 2
    for i in range(len(xyz) - 1):
        if initial == "none" and i == 0:
            continue
        suffix = str(i) if i < len(xyz) - 2 else ""
        twist_name = f"{name}_twist_{suffix}" if suffix else f"{name}_twist"
        body = spec.worldbody.add_body(
            name=twist_name,
            mass=1e-9,
            inertia=[twist_inertia] * 3,
            explicitinertial=1,
            ipos=[0, 0, 0],
        )
        body.add_joint(name=twist_name, type=mj.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0])
    edges = np.column_stack((np.arange(len(xyz) - 1), np.arange(1, len(xyz)))).ravel()
    flex = spec.add_flex(
        name=name,
        dim=1,
        radius=segment_size,
        rgba=_float_list(rgba, 4, (0.2, 0.2, 0.2, 1)),
        vertbody=vertex_bodies,
        vert=vertex_offsets.ravel() if pinned else [],
        elem=edges,
        young=bend,
        shear=twist,
        damping=damping,
        selfcollide=mj.mjtFlexSelf.mjFLEXSELF_NONE,
    )
    for key, value in contact.items():
        if key in {"friction", "solref", "solimp"}:
            default = {
                "friction": (1, 0.005, 0.0001),
                "solref": (0.02, 1),
                "solimp": (0.9, 0.95, 0.001, 0.5, 2),
            }[key]
            parts = value.split() if isinstance(value, str) else np.atleast_1d(value)
            values = [float(v) for v in parts]
            if len(values) > len(default):
                raise ValueError(f"Too many {key} values")
            getattr(flex, key)[:] = values + list(default[len(values) :])
        else:
            setattr(
                flex,
                key,
                int(value)
                if key in {"condim", "contype", "conaffinity", "priority"}
                else float(value),
            )
    spec.add_equality(type=mj.mjtEq.mjEQ_FLEX, name1=name)
    for i, label in ((0, "first"), (len(xyz) - 1, "last")):
        body = spec.body(f"{name}_{i}")
        if body is None:  # Pinned vertices attach directly to world.
            body = spec.worldbody
            position = xyz[i]
        else:
            position = [0, 0, 0]
        body.add_site(
            name=f"{prefix}S_{label}",
            pos=position,
            size=[segment_size],
            rgba=[0, 0, 0, 0],
        )
    return _ensure_to_xml_string(spec)


def cloth(
    model_name: str = "cloth",
    prefix: str | None = None,
    width_segments: int = 5,
    height_segments: int = 5,
    width: float = 0.2,
    height: float = 0.2,
    stretch: float = 3.0e8,
    shear: float = 3.0e8,
    thickness: float = 0.1,
    mass: float = 1.0,
    pin_corner: bool = True,
    **kwargs,
) -> mj.MjSpec:
    """
    Create a cloth model using MuJoCo's ``MjsBody.make_flex`` grid API.

    Defaults to edge constraints without passive elasticity. For elastic cloth,
    set ``edge_equality=False`` and ``elastic2d="both"`` (or "bend"/"stretch").
    """
    # Input validation
    assert width_segments > 0, (
        f"width_segments should be above 0, got {width_segments=}"
    )
    assert height_segments > 0, (
        f"height_segments should be above 0, got {height_segments=}"
    )
    assert width > 0, f"width should be above 0, got {width=}"
    assert height > 0, f"height should be above 0, got {height=}"
    assert mass > 0, f"mass should be above 0, got {mass=}"
    assert thickness > 0, f"thickness should be above 0, got {thickness=}"

    prefix = f"{model_name}:" if prefix is None else prefix
    cloth_name = _safe_mj_name(prefix.rstrip(":/"))
    spacing = kwargs.pop(
        "spacing",
        [
            width / max(width_segments - 1, 1),
            height / max(height_segments - 1, 1),
            max(
                width / max(width_segments - 1, 1),
                height / max(height_segments - 1, 1),
            ),
        ],
    )
    spacing = _float_list(spacing, 3, (0.05, 0.05, 0.05))

    radius = float(kwargs.pop("radius", 0.001))
    edge_equality = bool(kwargs.pop("edge_equality", True))
    edge_damping = float(kwargs.pop("edge_damping", 0.0))
    # MuJoCo 3.14 disallows combining flex constraints with nonzero young.
    young = float(kwargs.pop("young", 0.0 if edge_equality else max(stretch, shear)))
    poisson = float(kwargs.pop("poisson", 0.1))
    elastic2d = kwargs.pop("elastic2d", "none")
    rgba = kwargs.pop("rgba", kwargs.pop("geom_rgba", (0.3, 0.5, 0.8, 0.7)))
    friction = kwargs.pop("friction", kwargs.pop("geom_friction", None))
    solref = kwargs.pop("solref", kwargs.pop("geom_solref", None))
    solimp = kwargs.pop("solimp", kwargs.pop("geom_solimp", None))
    condim = kwargs.pop("condim", kwargs.pop("geom_condim", None))
    selfcollide = kwargs.pop("selfcollide", "none")
    damping = kwargs.pop("damping", None)
    inertiabox = kwargs.pop("inertiabox", max(radius, 0.001))
    margin = kwargs.pop("margin", None)
    gap = kwargs.pop("gap", None)

    # Accepted by the old XML flexcomp path, but make_flex creates the flex
    # equality directly. Contact/elastic parameters remain configurable above.
    kwargs.pop("edge_solref", None)

    if kwargs:
        print(f"Warning: unused cloth kwargs: {list(kwargs.keys())}")

    spec = _flex_grid_spec(
        model_name=model_name,
        name=cloth_name,
        count=(width_segments, height_segments, 1),
        spacing=spacing,
        dim=2,
        mass=mass,
        rgba=rgba,
        radius=radius,
        inertiabox=float(inertiabox),
        friction=friction,
        solref=solref,
        solimp=solimp,
        condim=None if condim is None else int(condim),
        margin=margin,
        gap=gap,
        selfcollide=selfcollide,
        edge_equality=edge_equality,
        edge_damping=edge_damping,
        edge_stiffness=None,
        damping=damping,
        young=young,
        poisson=poisson,
        thickness=thickness,
        elastic2d=elastic2d,
    )

    if pin_corner:
        spec.add_equality(
            type=mj.mjtEq.mjEQ_CONNECT,
            objtype=mj.mjtObj.mjOBJ_BODY,
            name1=f"{cloth_name}_0",
            data=[0.0] * mj.mjNEQDATA,
        )
    return spec


def jello(
    model_name: str = "jello",
    prefix: str | None = None,
    count: Sequence[int] = (4, 4, 4),
    spacing: Sequence[float] | float = (0.1, 0.1, 0.1),
    mass: float = 25.0,
    radius: float = 0.0,
    rgba: Sequence[float] = (0.0, 0.7, 0.7, 1.0),
    condim: int = 3,
    solref: Sequence[float] | str = (0.01, 1.0),
    solimp: Sequence[float] | str = (0.95, 0.99, 0.0001),
    selfcollide: str = "none",
    young: float = 5.0e4,
    damping: float = 0.002,
    poisson: float = 0.2,
) -> mj.MjSpec:
    """
    Create a 3D jello-like deformable object using MuJoCo's ``make_flex`` API.
    """
    count_vec = [int(x) for x in count]
    if len(count_vec) != 3:
        msg = f"count must contain 3 integers, got {count}"
        raise ValueError(msg)
    if any(x < 2 for x in count_vec):
        msg = f"jello requires at least a 2x2x2 grid, got {count_vec}"
        raise ValueError(msg)
    assert mass > 0, f"mass should be above 0, got {mass=}"

    if isinstance(spacing, (int, float)):
        spacing_vec = [float(spacing)] * 3
    else:
        spacing_vec = _float_list(spacing, 3, (0.1, 0.1, 0.1))

    prefix = f"{model_name}:" if prefix is None else prefix
    jello_name = _safe_mj_name(prefix.rstrip(":/"))

    return _flex_grid_spec(
        model_name=model_name,
        name=jello_name,
        count=count_vec,
        spacing=spacing_vec,
        dim=3,
        mass=mass,
        rgba=rgba,
        radius=radius,
        inertiabox=max(radius, 0.005),
        friction=None,
        solref=solref,
        solimp=solimp,
        condim=condim,
        margin=None,
        gap=None,
        selfcollide=selfcollide,
        edge_equality=False,
        edge_damping=None,
        edge_stiffness=None,
        damping=damping,
        young=young,
        poisson=poisson,
        thickness=None,
        elastic2d=None,
    )


def sponge(**kwargs) -> mj.MjSpec:
    """
    Convenience alias for a volumetric jello-like deformable object.

    Any keyword arguments are forwarded to :func:`jello`.
    """
    return jello(**kwargs)


def deform_3d(
    model_name: str = "soft_block",
    prefix: str | None = None,
    resolution: int = 5,
    size: float = 0.25,
    mass: float = 0.2,
    stiffness: float = 2.0e4,
    shear: float = 1.0e4,
    bend: float = 2.0e3,
) -> mj.MjSpec:
    """
    Create a small volumetric deformable block.
    """
    prefix = f"{model_name}:" if prefix is None else prefix
    spacing = size / max(resolution - 1, 1)
    return dco(
        model_name=model_name,
        prefix=prefix,
        count=(resolution, resolution, resolution),
        spacing=(spacing, spacing, spacing),
        mass=mass,
        radius=size / (resolution * 2),
        young=stiffness,
    )


def deform_3d_custom(
    count: list[int],
    size: float,
    stretch: float,
    bend: float,
    shear: float,
    **kwargs,
) -> mj.MjSpec:
    """
    Flexible helper that forwards to the volumetric :func:`dco` helper.
    """
    radius = kwargs.pop("segment_size", size / max(count))
    spacing = kwargs.pop("spacing", size / max(max(count) - 1, 1))
    return dco(
        model_name=kwargs.pop("model_name", "custom_flex"),
        prefix=kwargs.pop("prefix", "flex:"),
        count=tuple(count),
        spacing=spacing,
        radius=radius,
        young=stretch,
        **kwargs,
    )


def replicate(
    model_name: str = "replicated",
    prefix: str = "replicate:",
    count: int = 1,
    sep: str = " ",
    euler: str = "0 0 0",
    pos: str = "0 0 0",
    geom_type: str = "box",
    geom_size: str = "0.01 0.01 0.01",
    geom_pos: str = "0 0 0",
    geom_friction: str = "0.2 0.2 0.2",
    geom_solref: str = "0.000000001 1",
    **kwargs,
) -> mj.MjSpec:
    """
    Create repeated geometries with MuJoCo specifications.

    This function generates multiple copies of a geometry with specified separation
    and transformation between each copy.

    Args:
        model_name: Name of the model.
        prefix: Prefix for generated geometry names.
        count: Number of replications.
        sep: XYZ offset between replications; a blank string means zero offset.
        euler: Euler angles for each replication (space-separated XYZ rotations in degrees).
        pos: Initial position of the replicated group.
        geom_type: Type of geometry ("box", "sphere", "capsule", "cylinder", "ellipsoid").
        geom_size: Size parameters for the geometry.
        geom_pos: Position offset for the geometry relative to its body.
        geom_friction: Friction coefficients (sliding, torsional, rolling).
        geom_solref: Solver reference parameters for constraint stabilization.
        **kwargs: Additional geom attributes (e.g., rgba, mass, condim).

    Returns:
        mj.MjSpec: MuJoCo model specification object.

    Examples:
        >>> # Create a simple chain of boxes
        >>> chain = replicate(
        ...     count=5,
        ...     sep="0.02 0 0",
        ...     geom_size="0.01 0.01 0.05"
        ... )

        >>> # Create a spiral pattern
        >>> spiral = replicate(
        ...     count=20,
        ...     sep="0 0 0.01",
        ...     euler="0 0 18",  # 18 degree rotation each step
        ...     geom_type="capsule",
        ...     geom_size="0.005 0.02",
        ...     geom_rgba="1 0 0 1"
        ... )
    """
    # Input validation
    assert count > 0, f"count must be positive, got {count=}"
    assert geom_type in {"box", "sphere", "capsule", "cylinder", "ellipsoid"}, (
        f"Invalid geom_type: {geom_type}"
    )

    # Accumulate each offset in the previous copy's rotated frame, matching
    # MuJoCo's replicate transform convention without constructing MJCF.
    spec = mj.MjSpec()
    spec.modelname = model_name
    body = spec.worldbody.add_body(pos=_float_list(pos, 3, (0, 0, 0)))
    step_euler = np.deg2rad(_float_list(euler, 3, (0, 0, 0)))
    offset = np.asarray(_float_list(sep, 3, (0, 0, 0)))
    position = np.zeros(3)
    orientation = np.array([1.0, 0, 0, 0])
    local_pos = np.asarray(_float_list(geom_pos, 3, (0, 0, 0)))
    options = {}
    vector_fields = {
        "rgba": 4,
        "friction": 3,
        "solref": 2,
        "solimp": 5,
        "fromto": 6,
        "pos": 3,
        "size": 3,
        "quat": 4,
        "euler": 3,
        "axisangle": 4,
        "xyaxes": 6,
        "zaxis": 3,
        "surfacevel": 6,
    }
    int_fields = {"condim", "contype", "conaffinity", "group", "priority"}
    for key, value in kwargs.items():
        key = key.removeprefix("geom_")
        if key in vector_fields:
            options[key] = _float_list(
                value, vector_fields[key], [0] * vector_fields[key]
            )
        elif key in int_fields:
            options[key] = int(value)
        elif key in {"material", "meshname", "hfieldname"}:
            options[key] = str(value)
        elif key == "type":
            options[key] = _geom_type(value, "geom_type")
        else:
            options[key] = float(value)
    for i in range(count):
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, orientation)
        rotation = rotation.reshape(3, 3)
        geom_options = {
            "name": f"{prefix}{i:0{len(str(count))}d}",
            "type": _geom_type(geom_type, "geom_type"),
            "pos": position + rotation @ local_pos,
            "quat": orientation,
            "size": _float_list(geom_size, 3, (0, 0, 0)),
            "friction": _float_list(geom_friction, 3, (0.2, 0.2, 0.2)),
            "solref": _float_list(geom_solref, 2, (0.000000001, 1)),
        }
        geom_options.update(options)
        body.add_geom(**geom_options)
        position += rotation @ offset
        mj.mju_euler2Quat(orientation, (i + 1) * step_euler, "xyz")
    return _ensure_to_xml_string(spec)


def pipe(
    length: float = 0.1,
    count: int = 30,
    segment_length: float = 0.1,
    radius: float = 0.004,
    thickness: float = 0.001,
    model_name: str = "pipe",
    **kwargs,
) -> mj.MjSpec:
    """
    Create a pipe-like structure using replicated box geometries.

    This is a specialized wrapper around replicate() that creates a pipe
    composed of multiple box segments arranged in a circular pattern.

    Args:
        length: Total length of the pipe segment.
        count: Number of segments in the pipe.
        segment_length: Length of each individual segment.
        radius: Radius of the pipe.
        thickness: Thickness of the pipe walls.
        model_name: Name of the pipe model.
        **kwargs: Additional arguments passed to replicate().

    Returns:
        mj.MjSpec: MuJoCo model specification object.

    Examples:
        >>> # Create a basic pipe
        >>> pipe_spec = pipe()

        >>> # Create a longer pipe with more segments
        >>> pipe_spec = pipe(
        ...     length=0.2,
        ...     count=50,
        ...     radius=0.01
        ... )

        >>> # Create a pipe with custom appearance
        >>> pipe_spec = pipe(
        ...     geom_rgba="0.8 0.2 0.2 1",
        ...     geom_friction="0.5 0.1 0.1"
        ... )
    """
    # Calculate geometry size for box segments
    geom_size = f"{radius} {thickness} {segment_length / 2}"

    # Use replicate to create the pipe structure
    return replicate(
        model_name=model_name,
        prefix="pipe:",
        count=count,
        sep="0 0 0",  # Rotate around the common center.
        euler=f"0 0 {360 / count}",
        pos="0 0 0",
        geom_type="box",
        geom_size=geom_size,
        geom_pos=f"0 -{radius + thickness / 2} 0",  # Position to form circle
        geom_friction=kwargs.pop("geom_friction", "0.2 0.2 0.2"),
        geom_solref=kwargs.pop("geom_solref", "0.000000001 1"),
        **kwargs,
    )


# def mesh()
