"""Public API coverage including real MuJoCo optimization, no hardware or network."""

from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from mjsim import sysid


@pytest.mark.parametrize("mode", ["bounce", "indent", "slide"])
def test_recover_and_validate(mode, synthetic):
    problem, held = synthetic.experiment(mode)
    result = problem.fit(validation=[held], diff_step=0.001, gtol=1e-12)
    assert result.optimizer.success
    for name, value in result.values.items():
        assert value == pytest.approx(synthetic.TRUTH[name], rel=1e-4)
        assert result.sensitivity[name] > 0
    for k in held.measurements:
        before, after = result.validation[0].rmse(k)
        assert after < before * 1e-3
    assert problem.spec.geom("surface").solref[0] == 0.015
    copy = problem.spec.copy()
    result.apply(copy)
    assert copy.geom("surface").solref[0] == pytest.approx(0.012)
    np.testing.assert_allclose(
        sysid.rollout(copy.compile(), held)["z"], held.measurements["z"], atol=1e-7
    )


def test_custom_rollout_weights_and_holdout(synthetic):
    spec = synthetic.scene("indent")

    def record(target):
        return sysid.Recording(
            [0, 0.01, 0.03], {"y": [target, 999, target]}, weights={"y": [1, 0, 1]}
        )

    def predict(model, r):
        return {"y": np.full(len(r.time), model.opt.gravity[0])}

    def apply(s, x):
        s.option.gravity[0] = x

    problem = sysid.Experiment(spec, [record(1), record(3)], rollout=predict)
    problem.add_parameter(sysid.Parameter("gravity", 0.0, (-10.0, 10.0), apply))
    result = problem.fit(validation=[record(-9)])
    assert result.values["gravity"] == pytest.approx(2)
    assert len(result.training) == 2
    assert len(result.validation) == 1
    assert spec.option.gravity[0] == 0


def test_explicit_pair_and_geoms(synthetic):
    spec = synthetic.scene("indent")
    spec.add_pair(
        name="contact",
        geomname1="surface",
        geomname2="ball",
        friction=[0.25, 0.25, 0.01, 0.02, 0.02],
    )
    params = sysid.SlidingFriction(pair="contact", bounds=(0.05, 0.5))
    assert params[0].start(spec) == 0.25
    params[0].apply(spec, 0.4)
    np.testing.assert_allclose(
        spec.pair("contact").friction, [0.4, 0.4, 0.01, 0.02, 0.02]
    )
    assert spec.geom("surface").friction[0] == 0.28
    m = spec.compile()
    d = mj.MjData(m)
    d.qpos[0] = -0.0001
    mj.mj_forward(m, d)
    assert d.ncon == 1
    np.testing.assert_allclose(d.contact[0].friction[:2], [0.4, 0.4])
    with pytest.raises(ValueError):
        sysid.SlidingFriction(pair="contact", geoms=["surface"], bounds=(0.1, 0.5))


def test_joint_groups_and_impedance(synthetic):
    spec = synthetic.scene("slide")
    p = sysid.JointStiffness(joints=["x", "z"], bounds=(0.0, 20.0))[0]
    assert p.start(spec) == 0
    p.apply(spec, 3.0)
    np.testing.assert_allclose(spec.compile().jnt_stiffness, [3.0, 3.0])
    independent = sysid.JointStiffness(
        joints=["x", "z"], bounds=(0.0, 20.0), shared=False
    )
    independent[1].apply(spec, 5.0)
    with pytest.raises(ValueError, match="equal initial"):
        p.start(spec)
    group = sysid.ContactSolimp(geoms=["surface"], dmin=(0.1, 0.5), power=(1.0, 4.0))
    for p, value in zip(group, [0.2, 3.0], strict=True):
        p.apply(spec, value)
    np.testing.assert_allclose(
        spec.geom("surface").solimp, [0.2, 0.85, 0.003, 0.5, 3.0]
    )


def test_invalid_recordings_and_rollouts(synthetic):
    for t, y in (([0, 0], [1, 2]), ([0, 1], [1]), ([0, 1], [1, np.nan])):
        with pytest.raises(ValueError):
            sysid.Recording(t, {"z": y})
    r = sysid.Recording([0, 0.0015], {"z": [0, 1]})
    spec = synthetic.scene("bounce")
    with pytest.raises(ValueError, match="integer physics"):
        sysid.rollout(spec.compile(), r)
    problem = sysid.Experiment(spec, r, rollout=lambda m, r: {"z": np.zeros(1)})
    with pytest.raises(ValueError, match="Unknown geom"):
        problem.add_parameter(
            sysid.ContactSolimp(geoms=["missing"], width=(0.001, 0.008))
        )
    with pytest.raises(ValueError, match="timesteps"):
        problem.add_parameter(
            sysid.ContactSolref(geoms=["surface"], timeconst=(0.0001, 0.02))
        )
    param = sysid.ContactSolref(geoms=["surface"], timeconst=(0.002, 0.02))
    problem.add_parameter(param)
    with pytest.raises(ValueError, match="Duplicate"):
        problem.add_parameter(param)
    with pytest.raises(ValueError, match="invalid predicted"):
        problem.fit()


def test_archived_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.sysid import cable_model

    with np.load(cable_model.DATA, allow_pickle=False) as archive:
        data = dict(archive)
    model = cable_model.build(data).compile()
    assert model.nq == 83 and model.nmocap == 1
    f, p, q = cable_model.replay(model, data, data["robotA_tcp_pose_sampled"])
    assert q.shape == (1779, 83)
    assert 0 < p.max() < 0.0001
    # Simulator regression against archived 3.11 forces, not physical accuracy.
    assert np.sqrt(np.mean(np.sum((f - data["archived_force"]) ** 2, axis=1))) < 0.10


@pytest.fixture
def synthetic(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.sysid import synthetic

    return synthetic


def test_csv_mapping_and_grid(tmp_path, synthetic):
    log = tmp_path / "press.csv"
    log.write_text("seconds,force,z_m,x_m\n1.0,2,0,1\n1.002,3,0.2,2\n1.005,0,0.3,3\n")
    record = sysid.Recording.from_csv(
        log,
        time="seconds",
        measurements={"position": ["x_m", "z_m"]},
        controls={"push_z": "force"},
    )
    np.testing.assert_array_equal(
        record.measurements["position"], [[1, 0], [2, 0.2], [3, 0.3]]
    )
    model = synthetic.scene("indent").compile()
    record = sysid.Recording.from_csv(
        log, time="seconds", measurements={"z": "z_m"}, controls={"push_z": "force"}
    )
    y = sysid.rollout(model, record)["z"]
    # Independent constant-acceleration integration through the two intervals.
    data = mj.MjData(model)
    data.ctrl[0] = 2
    mj.mj_step(model, data, nstep=2)
    assert y[1] == pytest.approx(data.qpos[0])
    data.ctrl[0] = 3
    mj.mj_step(model, data, nstep=3)
    assert y[2] == pytest.approx(data.qpos[0])
