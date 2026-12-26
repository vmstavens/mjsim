"""Known-parameter recovery and evaluation on a second excitation."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from mjsim import sysid

MODES = ("bounce", "indent", "slide")
TRUTH = {"timeconst": 0.012, "width": 0.004, "friction": 0.22}


def scene(mode):
    spec = mj.MjSpec()
    spec.option.timestep = 0.001
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.worldbody.add_geom(
        name="surface",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[1, 1, 0.05],
        priority=1,
        solref=[0.015, 0.65 if mode == "bounce" else 1.0],
        solimp=[0.3, 0.85, 0.003, 0.5, 2],
        friction=[0.28, 0.005, 0.0001],
    )
    probe = spec.worldbody.add_body(name="probe", pos=[0, 0, 0.03])
    probe.add_geom(
        name="ball", type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0], mass=0.2
    )
    for name, axis in [("z", [0, 0, 1]), ("x", [1, 0, 0])]:
        if name == "x" and mode != "slide":
            continue
        probe.add_joint(name=name, type=mj.mjtJoint.mjJNT_SLIDE, axis=axis)
        spec.add_sensor(
            name=name,
            type=mj.mjtSensor.mjSENS_JOINTPOS,
            objtype=mj.mjtObj.mjOBJ_JOINT,
            objname=name,
        )
        if mode != "bounce":
            spec.add_actuator(
                name="push_" + name, trntype=mj.mjtTrn.mjTRN_JOINT, target=name
            )
    return spec


def trial(mode, model, held=False):
    t = np.arange(501) * model.opt.timestep
    inputs = {}
    signals = {"z": np.zeros_like(t)}
    weights = {"z": 1000.0}
    qpos = model.qpos0.copy()
    if mode == "bounce":
        qpos[0] = 0.09 if held else 0.05
    else:
        phase = (3 if held else 2) * np.pi * t / t[-1]
        inputs["push_z"] = -(5 if held else 8) * np.sin(phase) ** 2
        if mode == "slide":
            inputs["push_z"] = -(2 if held else 3) * np.sin(phase / 2) ** 2
            inputs["push_x"] = np.full_like(t, 0.6 if held else 0.8)
            signals["x"] = np.zeros_like(t)
            weights["x"] = 3.0
    r = sysid.Recording(
        t,
        signals,
        inputs,
        qpos=qpos,
        qvel=np.array([0.0, 0.003]) if mode == "slide" else None,
        weights=weights,
        units={**dict.fromkeys(signals, "m"), **dict.fromkeys(inputs, "N")},
        name=mode + (" · validation" if held else " · fit"),
    )
    r.measurements = sysid.rollout(model, r)
    return r


def experiment(mode):
    spec = scene(mode)
    params = sysid.ContactSolref(geoms=["surface"], timeconst=(0.005, 0.025))
    if mode != "bounce":
        params += sysid.ContactSolimp(geoms=["surface"], width=(0.001, 0.008))
    if mode == "slide":
        params += sysid.SlidingFriction(geoms=["surface"], bounds=(0.1, 0.5))
    truth = spec.copy()
    for p in params:
        p.apply(truth, TRUTH[p.name])
    model = truth.compile()
    problem = sysid.Experiment(spec, trial(mode, model))
    problem.add_parameter(params)
    return problem, trial(mode, model, held=True)


def run(mode, output):
    problem, held = experiment(mode)
    result = problem.fit(validation=[held], gtol=1e-12, diff_step=0.001)
    print(mode, result.optimizer.message)
    for name, x in result.values.items():
        print(f"  {name}  {result.initial[name]:.6g} -> {x:.6g} (known {TRUTH[name]})")
    for name in held.measurements:
        print(f"  held-out {name} RMSE (m)", result.validation[0].rmse(name))
    output.mkdir(exist_ok=True, parents=True)
    result.plot(validation=True).savefig(output / f"{mode}.png", dpi=140)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, "all"))
    parser.add_argument("--output", type=Path, default=Path("tmp/sysid"))
    args = parser.parse_args()
    for mode in MODES if args.mode == "all" else [args.mode]:
        run(mode, args.output)
