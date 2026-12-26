"""Scalar parameter bindings for MuJoCo specifications."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import mujoco as mj
import numpy as np

Bounds = tuple[float, float]


@dataclass(frozen=True)
class Parameter:
    """One bounded value. A callable initial value reads the reference spec."""

    name: str
    initial: float | Callable[[mj.MjSpec], float]
    bounds: Bounds
    apply: Callable[[mj.MjSpec, float], None]
    targets: tuple[tuple[str, str, str, int], ...] = ()

    def start(self, spec):
        value = float(self.initial(spec) if callable(self.initial) else self.initial)
        low, high = self.bounds
        if (
            not self.name
            or not np.isfinite([low, value, high]).all()
            or not (low < high and low <= value <= high)
        ):
            raise ValueError(
                f"{self.name}: need finite lower < upper with initial inside bounds"
            )
        return value


def _binding(name, kind, names, field, index, bounds):
    if (
        isinstance(names, str)
        or not names
        or not all(names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Provide a nonempty sequence of distinct target names")
    indices = (0, 1) if kind == "pair" and field == "friction" else (index,)
    targets = tuple((kind, n, field, i) for n in names for i in indices)

    def slots(spec):
        for _, n, _, i in targets:
            obj = getattr(spec, kind)(n)
            if obj is None:
                raise ValueError(f"Unknown {kind} {n!r}")
            yield getattr(obj, field), i

    def initial(spec):
        values = [a[i] for a, i in slots(spec)]
        if not all(x == values[0] for x in values):
            raise ValueError(f"{name}: shared targets need equal initial values")
        if field == "solref":
            for n in names:
                if np.any(getattr(spec, kind)(n).solref <= 0):
                    raise ValueError("Expected positive-format solref")
            if index == 0 and bounds[0] < 2 * spec.option.timestep:
                raise ValueError("timeconst lower bound must be at least two timesteps")
        return values[0]

    def apply(spec, value):
        for a, i in slots(spec):
            a[i] = value

    return Parameter(name, initial, bounds, apply, targets)


def _contact(geoms, pair, field, components, prefix):
    if (geoms is None) == (pair is None) or isinstance(geoms, str):
        raise ValueError("Choose either geoms or one explicit pair")
    kind, names = ("geom", tuple(geoms)) if geoms is not None else ("pair", (pair,))
    result = []
    for i, (label, bounds) in enumerate(components.items()):
        if bounds is None:
            continue
        low, high = bounds
        if low < 0 or (label in ("timeconst", "dampratio", "width") and low == 0):
            raise ValueError(f"Invalid lower bound for {label}")
        if label in ("dmin", "dmax", "midpoint") and (low == 0 or high >= 1):
            raise ValueError(f"{label} bounds must lie inside (0, 1)")
        if label == "power" and low < 1:
            raise ValueError("power must be at least 1")
        result.append(_binding(prefix + label, kind, names, field, i, bounds))
    if not result:
        raise ValueError("Select at least one component")
    return result


def ContactSolref(
    *,
    geoms: Sequence[str] | None = None,
    pair: str | None = None,
    timeconst: Bounds | None = None,
    dampratio: Bounds | None = None,
    prefix="",
):
    """Fit selected positive-format solref components in seconds and unitless ratio."""
    return _contact(
        geoms, pair, "solref", {"timeconst": timeconst, "dampratio": dampratio}, prefix
    )


def ContactSolimp(
    *,
    geoms: Sequence[str] | None = None,
    pair: str | None = None,
    dmin: Bounds | None = None,
    dmax: Bounds | None = None,
    width: Bounds | None = None,
    midpoint: Bounds | None = None,
    power: Bounds | None = None,
    prefix="",
):
    """Fit any subset of impedance components. Width uses the constraint's units."""
    return _contact(
        geoms,
        pair,
        "solimp",
        {
            "dmin": dmin,
            "dmax": dmax,
            "width": width,
            "midpoint": midpoint,
            "power": power,
        },
        prefix,
    )


def SlidingFriction(
    *,
    geoms: Sequence[str] | None = None,
    pair: str | None = None,
    bounds: Bounds,
    prefix="",
):
    """Isotropic sliding friction. Preserve torsion and rolling friction."""
    return _contact(geoms, pair, "friction", {"friction": bounds}, prefix)


def JointStiffness(*, joints: Sequence[str], bounds: Bounds, shared=True, prefix=""):
    """Fit the linear spring coefficient, preserving higher order terms."""
    if bounds[0] < 0 or isinstance(joints, str) or not joints:
        raise ValueError("Expected joint names and nonnegative stiffness")
    if shared:
        return [
            _binding(
                prefix + "stiffness", "joint", tuple(joints), "stiffness", 0, bounds
            )
        ]
    return [
        _binding(prefix + "stiffness." + j, "joint", (j,), "stiffness", 0, bounds)
        for j in joints
    ]
