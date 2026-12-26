"""Fit the recorded insertion with progressively more free parameters."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from mjsim import sysid

from . import cable_model as cable

MODES = ("contact", "friction", "stiffness")


def change(t, f):
    return f - f[(t >= 4) & (t <= 14)].mean(axis=0)


def experiment(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown insertion experiment {mode}")
    with np.load(cable.DATA, allow_pickle=False) as archive:
        data = dict(archive)
    t = data["time_s"]
    record = sysid.Recording(
        t,
        {"force": change(t, data["measured_force"])},
        controls={"tcp": data["robotA_tcp_pose_sampled"]},
        weights={"force": (t >= 14)[:, None]},
        units={"force": "N", "tcp": "m, rad"},
        name=f"Cable insertion — {mode} · force change in Robot A base",
    )

    def rollout(model, record):
        f, depth, qpos = cable.replay(model, data, record.controls["tcp"])
        return {
            "force": change(record.time, f),
            "absolute": f,
            "depth": depth,
            "qpos": qpos,
        }

    spec = cable.build(data)
    # All three fits start from the same deliberately perturbed model.
    for joint in cable.JOINTS:
        spec.joint(joint).stiffness[0] = 4.5
    for name in cable.PIPE:
        spec.geom(name).solref[0] = 0.004
        spec.geom(name).solimp[2] = 0.002
    fit = sysid.Experiment(spec, record, rollout=rollout)
    fit.add_parameter(sysid.ContactSolref(geoms=cable.PIPE, timeconst=(0.002, 0.03)))
    fit.add_parameter(sysid.ContactSolimp(geoms=cable.PIPE, width=(0.0003, 0.009)))
    if mode in ("friction", "stiffness"):
        fit.add_parameter(sysid.SlidingFriction(geoms=cable.PIPE, bounds=(0.08, 0.45)))
    if mode == "stiffness":
        fit.add_parameter(sysid.JointStiffness(joints=cable.JOINTS, bounds=(2.5, 6.0)))
    return fit


def metrics(t, measured, pred, absolute):
    window = t >= 14

    def onset(f):
        above = (np.abs(f[:, 1]) >= 0.15) & window
        indices = np.flatnonzero(np.convolve(above, np.ones(30), "valid") == 30)
        return t[indices[0]] if indices.size else None

    actual, sim = onset(measured), onset(pred["force"])
    err = np.linalg.norm((pred["force"] - measured)[window], axis=1)
    raw_err = np.linalg.norm((pred["absolute"] - absolute)[window], axis=1)
    return {
        "absolute_force_rmse_N": np.sqrt(np.mean(raw_err**2)),
        "force_change_rmse_N": np.sqrt(np.mean(err**2)),
        "peak_vector_error_N": err.max(),
        "onset_error_s": None if actual is None or sim is None else sim - actual,
        "max_sampled_penetration_mm": pred["depth"].max() * 1000,
    }


def run(mode, output, max_iters):
    problem = experiment(mode)
    result = problem.fit(max_iters=max_iters, diff_step=0.2, ftol=1e-4, xtol=1e-4)
    c = result.training[0]
    t = c.recording.time
    y = c.recording.measurements["force"]
    with np.load(cable.DATA) as archive:
        absolute = archive["measured_force"]
    report = {
        "mode": mode,
        "initial": result.initial,
        "fixed": {
            k: v
            for k, v in {
                "dampratio": 1.0,
                "dmin": 0.5,
                "dmax": 0.7,
                "midpoint": 0.5,
                "power": 2.0,
                "friction": 0.15,
                "stiffness": 4.5,
            }.items()
            if k not in result.values
        },
        "fitted": result.values,
        "bounds": {p.name: p.bounds for p in result.parameters},
        "success": bool(result.optimizer.success),
        "message": result.optimizer.message,
        "nfev": result.optimizer.nfev,
        "sensitivity": result.sensitivity,
        "before": metrics(t, y, c.before, absolute),
        "after": metrics(t, y, c.after, absolute),
    }
    print(json.dumps(report, indent=2))
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{mode}.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        output / f"{mode}.npz",
        time=t,
        measured=y,
        before=c.before["force"],
        after=c.after["force"],
        absolute_before=c.before["absolute"],
        absolute_after=c.after["absolute"],
        initial_qpos=c.before["qpos"],
        fitted_qpos=c.after["qpos"],
    )
    fig = result.plot()
    fig.savefig(output / f"{mode}.png", dpi=140)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, "all"))
    parser.add_argument("--output", type=Path, default=Path("tmp/sysid"))
    parser.add_argument("--max-iters", type=int, default=25)
    args = parser.parse_args()
    modes = MODES if args.mode == "all" else [args.mode]
    reports = [run(mode, args.output, args.max_iters) for mode in modes]
    if args.mode == "all":
        with (args.output / "comparison.csv").open("w", newline="") as file:
            table = csv.DictWriter(file, fieldnames=["model", *reports[0]["before"]])
            table.writeheader()
            table.writerow({"model": "initial", **reports[0]["before"]})
            for report in reports:
                table.writerow({"model": report["mode"], **report["after"]})
