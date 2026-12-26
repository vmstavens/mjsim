# System identification

Use `mjsim.sysid` to estimate model parameters from recorded motion and sensor
measurements. Start with a synthetic experiment where the true answer is known.
Then replay an insertion measured in the lab and compare three choices of free
parameters on exactly the same data.

[![Recorded cable insertion, initial and fitted simulations and three force traces](insertion.png)](insertion.mp4)

[Watch the comparison (18 s)](insertion.mp4) · [See the measured fit errors](../../examples/sysid/README.md#reference-results)

## Run the six demos

Run from the checkout root. The optional `sysid` extra installs the dependencies
of [MuJoCo's system identification toolbox](https://github.com/google-deepmind/mujoco/blob/main/python/mujoco/sysid/README.md).
The `dev` extra includes them too. The recordings ship with the examples.
All fits run on CPU without a viewer, robot connection, JAX or mjxsim.

```bash
uv run --extra sysid python -m examples.sysid.synthetic all
uv run --extra sysid python -m examples.sysid.insertion all
```

Replace `all` with a single mode from the table. Synthetic runs take seconds.
Each real fit may take several minutes because each finite difference requires
a new gravity settle followed by a full physics replay.

| Mode | Experiment | Free parameters |
| --- | --- | --- |
| `bounce` | Drop a vertically guided sphere, then change the release height | Contact time constant |
| `indent` | Press the sphere under varying vertical load, then change amplitude and frequency | Time constant and impedance width |
| `slide` | Add a horizontal drive and vary normal load | Both contact parameters and sliding friction |
| `contact` | Replay measured gripper motion | Time constant and impedance width on 320 pipe geoms |
| `friction` | Same insertion | Add shared sliding friction |
| `stiffness` | Same insertion | Also fit the linear spring coefficient shared by 19 cable joints |

The [synthetic examples](../../examples/sysid/synthetic.py) generate ideal
measurements using 12 ms, 4 mm and 0.22 for the selected parameters. The fitter
starts from 15 ms, 3 mm and 0.28. Each example tests predictions on a separate
trajectory. Its PNG shows that held-out comparison. These noiseless tests check
parameter recovery under the assumed model.

The [insertion example](../../examples/sysid/insertion.py) writes a JSON report,
NumPy arrays and a force plot for each fit under `tmp/sysid/`. Running all
three also writes `comparison.csv`. Use `--output` to select another directory.
Files with the same names are replaced. Use `--max-iters 1` for an initial
evaluation with a finite-difference Jacobian. Check `success` and `message`
before interpreting the returned values.

To render a synchronized MP4 after the stiffness fit, run

```bash
uv run --extra sysid python -m examples.sysid.video tmp/sysid/stiffness.npz
```

On headless Linux with EGL, prefix the command with `MUJOCO_GL=egl`.
The camera clip is cropped and matched to host receive times. MuJoCo renders
the initial and fitted rollouts from their saved joint states. The three
traces show measured, initial and fitted force changes in the same axes.
See [the recording and results](../../examples/sysid/README.md) for the model
assumptions, units, numerical checks and interpretation.

## Fit a model

This complete example uses a synthetic recording. Replace the model and arrays
with your own to keep the same fitting workflow.

```python
from examples.sysid.synthetic import scene, trial
from mjsim import sysid

spec = scene("indent")
reference = spec.copy()
reference.geom("surface").solref[0] = 0.012
reference.geom("surface").solimp[2] = 0.004
model = reference.compile()
train = trial("indent", model)
test = trial("indent", model, held=True)

problem = sysid.Experiment(spec, train)
problem.add_parameter(sysid.ContactSolref(geoms=["surface"], timeconst=(0.005, 0.025)))
problem.add_parameter(sysid.ContactSolimp(geoms=["surface"], width=(0.001, 0.008)))
result = problem.fit(validation=[test], diff_step=0.001)
print(result.optimizer.success, result.optimizer.message)
print(result.initial, result.values, result.sensitivity)
print(result.validation[0].rmse("z"))
result.plot(validation=True).savefig("validation.png")
if result.optimizer.success:
    result.apply(spec)
    fitted_model = spec.compile()
```

An experiment copies its input spec. Built-in bindings read their initial values
from this copy. Set your starting guess before constructing the experiment.
The optimizer uses `mujoco.sysid.ParameterDict` and `mujoco.sysid.optimize`
with its bounded SciPy backend. Each trial receives a fresh compiled model.
A custom residual concatenates the weighted errors in sample order. Options
such as `loss="soft_l1"`, `diff_step` and `ftol` pass through to the backend.
`max_iters` sets its function evaluation budget, excluding finite differences.

Pass a list of recordings as the second argument to fit multiple trials with
one shared model. For sequential fitting, apply the first result to a spec
copy, create a new experiment from that copy and select the next group.
For example, fit normal contact on indentation data, then fit only friction on
sliding data. A final joint fit can release all three parameters. Keep a
separate trajectory for validation throughout. Passing it via `validation`
evaluates it only after optimization.

The following second stage reuses the contact fit above on the sliding
scene. Both scenes give their high-priority plane the name `surface`.
Only friction is free during this stage.

```python
from examples.sysid.synthetic import experiment

slide, slide_test = experiment("slide")
calibrated = slide.spec.copy()
result.apply(calibrated)
second = sysid.Experiment(calibrated, slide.records)
second.add_parameter(sysid.SlidingFriction(geoms=["surface"], bounds=(0.1, 0.5)))
friction_fit = second.fit(validation=[slide_test], diff_step=0.001)
print(friction_fit.values, friction_fit.validation[0].rmse("x"))
```

## Bring a recording

```python
record = sysid.Recording.from_csv(
    "press.csv",
    time="seconds",
    controls={"push_z": "drive_N"},
    measurements={"z": "position_m"},
    units={"push_z": "N", "z": "m"},
    qpos=[0.0], qvel=[0.0],
    name="press 01",
)
```

CSV files need a header and numeric samples. For vector sensors, map a name to
an ordered list of column names such as `{"force": ["fx", "fy", "fz"]}`.
For NumPy data use `Recording(time, measurements, controls, ...)` directly.
Channel names map to MuJoCo sensor and actuator names. A scalar signal is
`(N,)` and a vector is `(N, D)`. Units are descriptive labels. Convert to the
model's units and frames before fitting.

- Supply strictly increasing seconds on one common grid. The default rollout
  sets simulation time to the first timestamp, samples after `mj_forward` at
  each timestamp, and holds each scalar actuator command until the next sample.
  The final command can affect direct sensor readings but drives no interval.
  Unspecified controls keep their reset values. Each interval must span a
  positive integer number of physics steps.
- Default positions and velocities come from `MjData`. Override with full
  `qpos` and `qvel` arrays. For actuator state, history, settling, mocap
  trajectories or custom sensing, provide `rollout(model, recording)` to
  `Experiment`. Return a dictionary of finite arrays matching the measured
  names and shapes. Additional signals are retained for analysis. Treat the
  recording as read-only. The cable example uses this hook to calculate
  weld reaction and store simulated poses.
- Synchronize asynchronous signals explicitly. Preserve raw timestamps, check
  gaps and choose interpolation appropriate to each signal. Upsampling cannot
  recover missed peaks.
- `weights` maps measured names to nonnegative residual multipliers. Use a
  scalar, per-component vector, or a broadcastable array such as `(N, 1)`
  for a time mask on XYZ data. The default is one. Use zero to exclude
  finite samples and inverse sensor noise scales to balance units. Longer
  records contribute more residuals unless scaled accordingly.
- `result.training` and `result.validation` contain per-trial comparisons.
  `rmse(channel)` returns initial and fitted RMS Euclidean errors across the
  **entire** recording without weights. Access `before`, `after` and
  `recording.measurements` to score a particular interval.

## Choose parameters

Each helper returns scalar bindings. Supply bounds only for components to fit.
Other components keep their spec values. Bindings share one value across the
named targets and require equal starting values. Give separate groups distinct
`prefix` strings when fitting the same field on different objects.

| Helper | Selectable fields |
| --- | --- |
| `ContactSolref` | Positive-format `timeconst` (s) and `dampratio`. The time lower bound must be at least twice the physics step. |
| `ContactSolimp` | `dmin`, `dmax`, `width` (m for contact), `midpoint`, `power` |
| `SlidingFriction` | `bounds` for isotropic sliding friction. Preserves torsional and rolling terms. |
| `JointStiffness` | `joints` and `bounds` for the linear coefficient. Use `shared=False` for an independent value per joint. |

For contact, choose either `geoms=["surface"]` or `pair="named_pair"`.
An explicit pair supplies its own settings. For dynamically generated contacts
the higher-priority geom supplies the solver parameters. Equal priorities can
mix values, and global contact overrides can mask them. Check the actual
`data.contact` values during a rollout against the
[contact rules](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters).
The helpers preserve the model's priority and mixing settings.

To fit another scalar, provide a unique name, initial value, bounds and a
function that modifies the supplied spec. For example, with a named body and
explicit mass and inertia, a scale factor can update both together.

```python
mass = spec.body("payload").mass
inertia = spec.body("payload").inertia.copy()

def scale_payload(candidate, scale):
    body = candidate.body("payload")
    body.mass = mass * scale
    body.inertia = inertia * scale

problem.add_parameter(sysid.Parameter("payload_scale", 1.0, (0.5, 2.0), scale_payload))
```

Inspect the termination reason, residuals, active bounds and validation error.
`result.sensitivity` reports the norm of each final weighted Jacobian column
multiplied by its parameter range. A small value can indicate weak excitation.
Two large columns can still be nearly parallel. Inspect `result.optimizer.jac`
and repeat across starting points before drawing physical conclusions.
Contact switches can make finite differences noisy. A small optimizer step
alone says little about physical accuracy.

[Documentation](../README.md) · [Examples](../../examples/GUIDE.md)
