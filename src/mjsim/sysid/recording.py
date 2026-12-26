"""Timestamped, named inputs and measurements on one common clock."""

from dataclasses import dataclass, field
from pathlib import Path

import mujoco as mj
import numpy as np

Signals = dict[str, np.ndarray]


@dataclass
class Recording:
    """SI samples on a shared grid. Inputs at i drive [t[i], t[i+1])."""

    time: np.ndarray
    measurements: Signals
    controls: Signals = field(default_factory=dict)
    qpos: np.ndarray | None = None
    qvel: np.ndarray | None = None
    weights: dict[str, float | np.ndarray] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    name: str = "trial"

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        time: str,
        measurements: dict[str, str | list[str]],
        controls: dict[str, str | list[str]] | None = None,
        **kwargs,
    ):
        """Map named CSV columns to channels. Lists group vector components in order."""
        rows = np.genfromtxt(path, delimiter=",", names=True, dtype=float, ndmin=1)

        def channels(mapping):
            return {
                key: rows[cols]
                if isinstance(cols, str)
                else np.column_stack([rows[c] for c in cols])
                for key, cols in mapping.items()
            }

        return cls(
            rows[time], channels(measurements), channels(controls or {}), **kwargs
        )

    def __post_init__(self):
        self.time = np.asarray(self.time, float)
        if (
            self.time.ndim != 1
            or len(self.time) < 2
            or not np.isfinite(self.time).all()
            or np.any(np.diff(self.time) <= 0)
        ):
            raise ValueError("Expected strictly increasing finite seconds")
        if not self.measurements or self.weights.keys() - self.measurements.keys():
            raise ValueError(
                "Specify measurements and weights only for measured channels"
            )
        self.controls = self._signals(self.controls)
        self.measurements = self._signals(self.measurements)
        self.weights = {
            k: np.broadcast_to(np.asarray(self.weights.get(k, 1.0), float), v.shape)
            for k, v in self.measurements.items()
        }
        if any(
            not np.isfinite(w).all() or np.any(w < 0) for w in self.weights.values()
        ) or not any(w.any() for w in self.weights.values()):
            raise ValueError(
                "Residual weights must be finite, nonnegative and not all zero"
            )

    def _signals(self, signals):
        result = {}
        for name, value in signals.items():
            a = np.asarray(value, float)
            if (
                a.ndim not in (1, 2)
                or not a.size
                or len(a) != len(self.time)
                or not np.isfinite(a).all()
            ):
                raise ValueError(f"{name}: expected finite (N,) or (N,D) samples")
            result[name] = a
        return result


def rollout(model: mj.MjModel, record: Recording) -> Signals:
    """Replay named scalar actuators and sample named sensors at grid points."""
    d = mj.MjData(model)
    d.time = record.time[0]
    for name in ("qpos", "qvel"):
        x = getattr(record, name)
        if x is not None:
            if np.shape(x) != getattr(d, name).shape or not np.isfinite(x).all():
                raise ValueError(f"Invalid initial {name}")
            getattr(d, name)[:] = x
    counts = np.diff(record.time) / model.opt.timestep
    if np.any(counts < 0.5) or not np.allclose(
        counts, counts.round(), rtol=0, atol=1e-7
    ):
        raise ValueError("Resample to integer physics steps or supply a custom rollout")
    controls = {model.actuator(k).id: v for k, v in record.controls.items()}
    if any(v.ndim != 1 for v in controls.values()):
        raise ValueError("Each actuator requires a scalar series")
    sensors = {k: d.sensor(k).data for k in record.measurements}
    result = {k: np.empty_like(v) for k, v in record.measurements.items()}
    for k, s in sensors.items():
        if s.size != record.measurements[k].reshape(len(record.time), -1).shape[1]:
            raise ValueError(f"{k}: sensor dimension mismatch")
    for i in range(len(record.time)):
        for idx, u in controls.items():
            d.ctrl[idx] = u[i]
        mj.mj_forward(model, d)
        for k, s in sensors.items():
            result[k][i] = s[0] if result[k].ndim == 1 else s
        if i < len(counts):
            mj.mj_step(model, d, nstep=round(counts[i]))
    if any(w.number for w in d.warning):
        raise RuntimeError("MuJoCo reported a warning during rollout")
    return result
