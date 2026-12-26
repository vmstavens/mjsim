# Calibrating a cable insertion from recorded wrist forces

The camera shows a robot pushing a cable into a pipe. We prescribe the
measured motion of the grasp in MuJoCo, let the cable move under gravity
and contact, and fit parameters using the force at the wrist. The three
experiments ask how much of the discrepancy can be explained by changing
contact response, friction and bending stiffness.

See the [SysID guide](../../docs/sysid/README.md) for the public API and the
three synthetic examples. From the repository root, run

```bash
uv run --extra sysid python -m examples.sysid.insertion all
uv run --extra sysid python -m examples.sysid.video tmp/sysid/stiffness.npz
```

The first command produces `tmp/sysid/comparison.csv`, one report per fit
and the states needed for rendering. The second writes `tmp/sysid/stiffness.mp4`.
Use `MUJOCO_GL=egl` for the renderer on headless Linux with EGL support.

## Experimental design

Each fit starts independently from the **same deliberately perturbed model**.
The historical reconstruction used contact time 10 ms, impedance width 5 mm
and a joint stiffness near 3.219 N m/rad. We changed these starting values to
make the exercise reproducible and show how the choice of free parameters
affects the solution. The geometry and rest shape already reflect earlier
work with this trial. The starting point is an example, not a blind prediction.

| Parameter | Start | Search interval | Free in |
| --- | ---: | ---: | --- |
| `solref[0]` time constant | 4 ms | 2–30 ms | all |
| `solimp[2]` width | 2 mm | 0.3–9 mm | all |
| Sliding friction | 0.15 | 0.08–0.45 | friction, stiffness |
| Joint stiffness | 4.5 N m/rad | 2.5–6 N m/rad | stiffness |

We keep the damping ratio at 1 and the other impedance components at
`[0.5, 0.7, width, 0.5, 2]`. The pipe's 320 convex sectors have higher
priority than the cable geoms. The grasp weld has separate, fixed settings.
There are 20 cylinders, 0.61 m total length, 10 mm diameter, 0.30 kg uniform
mass and an ideal grasp at link 12. About 229 mm extends toward the large end
of the pipe. Its nominal straight bore diameter is 21 mm.

The [model](cable_model.py) reconstructs the original ball-joint chain using
`MjSpec`. Its saved reference quaternions depend on this topology. The
MuJoCo 4 native flex rod in `mjsim.cable` uses different coordinates.
All 19 ball joints share an effective angular spring. The coefficient couples
twist and bending. It cannot establish an intrinsic Young's modulus.

The code initializes the loaded shape and spring reference, settles for 10 s
under gravity with temporary damping, then restores nominal damping. As in
the historical replay, each 10 ms target is reached over 20 physics steps.
Translation is linear within the interval and orientation uses the target
rotation. Only the six weld constraint rows contribute to the reaction.
A sensor at the wrist includes loads beyond cable-tip contact.

## What the fit measures

We subtract each trace's own 4–14 s mean and fit the three force components
over 14–21 s. No archived simulated force enters the residual. With
`e_i = ΔF_sim(i) − ΔF_measured(i)`, the reported error is
`sqrt(mean(dot(e_i, e_i)))` in newtons. A 20% relative finite-difference
step samples changes larger than tiny contact-switch fluctuations. This is
a local search. Inspect the returned parameters, optimizer status and traces
before using a result. The sensitivity values depend on that step and the
specified bounds.

- Absolute RMSE uses the provisionally compensated sensor force without
  subtracting the pre-contact mean. Gravity and compensation errors remain.
- Peak error is the largest sampled vector error in the fitting window.
- Onset error is simulated minus measured first sustained crossing of
  0.15 N in absolute Y force change, with 30 consecutive samples required.
  A missing crossing yields JSON null. This proxy depends on the force
  waveform and does not directly measure sensor latency.
- Maximum sampled penetration is the largest negative contact distance in
  magnitude at the 100 Hz output samples. Brief substep peaks can be larger.

## Reference results

In a Python 3.12 run with MuJoCo 4.2.0 the first two fits changed the
force-change error only slightly. Releasing the joint stiffness reduced it
by about 30% relative to the perturbed starting point. The largest sampled
overlap roughly doubled. Absolute force error remained substantially larger
than the force-change error.

| Model | Force-change RMSE (N) | Absolute RMSE (N) | Peak error (N) | Onset error (s) | Max sampled overlap (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 0.3330 | 0.8415 | 0.922 | +1.06 | 0.0093 |
| Contact | 0.3316 | 0.8407 | 0.925 | +0.72 | 0.0075 |
| Contact + friction | 0.3286 | 0.8366 | 0.921 | +1.09 | 0.0078 |
| Contact + friction + stiffness | 0.2316 | 0.7427 | 0.900 | +0.40 | 0.0192 |

The four-parameter fit stopped on step tolerance after 14 objective
evaluations. It returned 6.05 ms, 1.097 mm, sliding friction 0.333 and
joint stiffness 2.739 N m/rad. These are effective values for this one
trajectory. Results can vary with platform, initial guesses and finite
differences. Starting instead from the historical stiffness and using a
3% difference step in a separate diagnostic gave 0.2780 N before fitting
and 0.2749 N afterwards. Both the initialization and the step changed in
that diagnostic, so it cannot isolate the effect of either one.

[Watch the recorded and simulated trajectories](../../docs/sysid/insertion.mp4).

## Data provenance

`insertion.npz` contains 1,779 rows from session
`insertion_20261121_141205_934449`, 3.22–21.00 s on the recording clock.
Robot A was commanded to translate 80 mm at 5 mm/s. Its measured TCP trajectory
drives the replay. The pipe is stationary in the model. Robot, sensor and camera
streams share host timestamps and lack hardware synchronization.

| Array | Meaning |
| --- | --- |
| `time_s` | Host-relative seconds on the 10 ms replay grid |
| `robotA_tcp_pose_sampled`, `robotA_reference_pose` | Base-frame XYZ in metres and rotation vector in radians, plus the reference pose |
| `measured_force` | Axia XYZ force in Robot A base axes, N, with provisional unloaded-tool compensation and cable gravity retained |
| `archived_force` | Saved MuJoCo 3.11 grasp reaction in N, used only in the simulator regression test |
| `initial_loaded_qpos`, `rest_qpos` | Initial and spring-reference positions, with quaternion order wxyz |
| `pipe_mouth_base`, `pipe_entry_rotation` | Estimated mouth position in metres and entry-to-base rotation |

The source archive is `insertion_20261121_141205_calibration.tar.gz`.
[prepare_data.py](prepare_data.py) checks the source NPZ digest and extracts
the numerical subset. The included `side.mp4` uses the nearest side frame
by host time every 0.1 s, cropped and scaled to the workcell. Camera
calibration is approximate. Both assets suffice to run the examples. To
regenerate them from the original files, run

```bash
uv run --extra sysid python -m examples.sysid.prepare_data /path/to/insertion_replay.npz
uv run --extra sysid python -m examples.sysid.video tmp/sysid/stiffness.npz \
  --prepare-camera /path/to/insertion_20261121_141205_934449
```

These comparisons use one previously studied insertion. A better fit on this
trial does not demonstrate generalization. For a transfer test, record a
different motion with known pipe and grasp transforms, calibrate the sensor
in that session and hold out the entire trial. Compare contact timing,
force and penetration with the identified parameters frozen. Torque requires
a verified sensor origin and matching moment reference.
