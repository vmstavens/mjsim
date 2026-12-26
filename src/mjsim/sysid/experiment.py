"""Fit an MjSpec to one or more measured trajectories with mujoco.sysid."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.optimize import OptimizeResult

from .parameters import Parameter
from .recording import Recording, Signals
from .recording import rollout as sensor_rollout

Rollout = Callable[[mj.MjModel, Recording], Signals]


@dataclass
class Comparison:
    recording: Recording
    before: Signals
    after: Signals

    def rmse(self, channel: str) -> tuple[float, float]:
        """Unweighted RMS vector errors over every sample, in channel units."""
        target = self.recording.measurements[channel]
        return tuple(
            float(np.sqrt(np.sum((p[channel] - target) ** 2) / len(target)))
            for p in (self.before, self.after)
        )

    def plot(self):
        """Overlay measurements and both predictions, with one axis per component."""
        import matplotlib.pyplot as plt

        r = self.recording
        n = len(r.time)
        count = sum(v.size // n for v in r.measurements.values())
        fig, axes = plt.subplots(
            count,
            1,
            squeeze=False,
            sharex=True,
            figsize=(10, 2.4 * count + 1),
            layout="constrained",
        )
        rows = iter(axes[:, 0])
        for k, y in r.measurements.items():
            for i in range(y.size // n):
                ax = next(rows)
                for source, label, color in (
                    (r.measurements, "Measured", "#202431"),
                    (self.before, "Initial", "#cb573a"),
                    (self.after, "Fitted", "#008878"),
                ):
                    ax.plot(
                        r.time,
                        source[k].reshape(n, -1)[:, i],
                        color=color,
                        label=label,
                        lw=1.3,
                    )
                ax.set_ylabel(
                    k + (f" [{i}]" if y.ndim == 2 else "") + " " + r.units.get(k, "")
                )
                ax.grid(alpha=0.2)
        axes[0, 0].legend(ncol=3)
        axes[-1, 0].set_xlabel("Time (s)")
        fig.suptitle(r.name)
        return fig


@dataclass
class Result:
    initial: dict[str, float]
    values: dict[str, float]
    optimizer: OptimizeResult
    training: list[Comparison]
    validation: list[Comparison]
    parameters: tuple[Parameter, ...]

    def apply(self, spec: mj.MjSpec):
        """Apply fitted parameters in place. Compile the spec after applying."""
        for p in self.parameters:
            p.apply(spec, self.values[p.name])

    def plot(self, index=0, *, validation=False):
        return (self.validation if validation else self.training)[index].plot()

    @property
    def sensitivity(self):
        """Local weighted Jacobian column norms scaled by the allowed ranges."""
        return {
            p.name: float(
                np.linalg.norm(self.optimizer.jac[:, i]) * (p.bounds[1] - p.bounds[0])
            )
            for i, p in enumerate(self.parameters)
        }


class Experiment:
    """Compile fresh specs for each parameter candidate and replay all training trials."""

    def __init__(
        self,
        spec: mj.MjSpec,
        recording: Recording | Sequence[Recording],
        *,
        rollout: Rollout = sensor_rollout,
    ):
        self.spec = spec.copy()
        self.records = (
            [recording] if isinstance(recording, Recording) else list(recording)
        )
        if not self.records:
            raise ValueError("Provide at least one recording")
        self.rollout = rollout
        self.parameters: list[Parameter] = []

    def add_parameter(self, parameter: Parameter | Sequence[Parameter]):
        additions = [parameter] if isinstance(parameter, Parameter) else list(parameter)
        params = self.parameters + additions
        targets = [t for p in params for t in p.targets]
        if len(set(targets)) != len(targets) or len({p.name for p in params}) != len(
            params
        ):
            raise ValueError("Duplicate parameter name or target component")
        for p in additions:
            p.start(self.spec)
        self.parameters = params
        return self

    def _predict(self, x, records):
        spec = self.spec.copy()
        for p, value in zip(self.parameters, x, strict=True):
            p.apply(spec, float(value))
        output = []
        for r in records:
            pred = self.rollout(spec.compile(), r)
            for k, y in r.measurements.items():
                if (
                    k not in pred
                    or np.shape(pred[k]) != y.shape
                    or not np.isfinite(pred[k]).all()
                ):
                    raise ValueError(f"{r.name}: invalid predicted signal {k}")
            output.append(pred)
        return output

    def fit(
        self,
        *,
        validation: Sequence[Recording] = (),
        max_iters=50,
        verbose=False,
        **options,
    ) -> Result:
        """Run bounded least squares. Extra options go to SysID's SciPy backend."""
        from mujoco import sysid

        if not hasattr(sysid, "optimize"):
            raise ImportError("Install mjsim[sysid] to fit experiments")
        if not self.parameters:
            raise ValueError("Add at least one parameter before fitting")
        initial = {p.name: p.start(self.spec) for p in self.parameters}
        params = sysid.ParameterDict(
            {
                p.name: sysid.Parameter(p.name, initial[p.name], *p.bounds)
                for p in self.parameters
            }
        )

        @lru_cache(maxsize=len(initial) + 2)
        def predict(x):
            return self._predict(x, self.records)

        def residual(x, _params):
            predictions = predict(tuple(x))
            errors = [
                ((pred[k] - y) * r.weights[k]).ravel()
                for r, pred in zip(self.records, predictions, strict=True)
                for k, y in r.measurements.items()
            ]
            return errors, predictions, [r.measurements for r in self.records]

        x0 = tuple(initial.values())
        before = predict(x0)
        options.setdefault("x_scale", "jac")
        _, info = sysid.optimize(
            params,
            residual,
            optimizer="scipy",
            verbose=verbose,
            max_iters=max_iters,
            **options,
        )
        after = predict(tuple(info.x))

        def compare(records, a, b):
            return [Comparison(*row) for row in zip(records, a, b, strict=True)]

        held = list(validation)
        return Result(
            initial,
            dict(zip(initial, map(float, info.x), strict=True)),
            info,
            compare(self.records, before, after),
            compare(held, self._predict(x0, held), self._predict(info.x, held))
            if held
            else [],
            tuple(self.parameters),
        )
