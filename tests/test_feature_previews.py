"""Check the live measurements and sampled rangefinder in the feature previews."""

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import feature_preview as viewer_helpers
import preview_dc_motor as dc
import preview_delays as delays
import preview_elastic_mechanism as elastic
import preview_rangefinder as rangefinder


def test_rangefinder_samples_periodically_and_reports_geometry():
    model = rangefinder.build_model()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    assert tuple(model.cam_resolution[model.camera("range_camera").id]) == (48, 36)
    assert model.sensor_interval[0, 0] == pytest.approx(0.05)
    for _ in range(2):
        rangefinder.step(model, data)
    first = data.sensordata.copy()
    for _ in range(20):
        rangefinder.step(model, data)
    np.testing.assert_array_equal(data.sensordata, first)
    for _ in range(10):
        rangefinder.step(model, data)
    assert not np.array_equal(data.sensordata, first)
    distances, points, normals = rangefinder.read_scan(data)
    hits = distances >= 0
    assert hits.any()
    np.testing.assert_allclose(np.linalg.norm(normals[hits], axis=1), 1, atol=1e-6)
    camera_pos = data.cam_xpos[model.camera("range_camera").id]
    np.testing.assert_allclose(
        np.linalg.norm(points[hits] - camera_pos, axis=1), distances[hits], atol=1e-6
    )


def test_elastic_measurement_and_dc_motor_comparison():
    model = elastic.build_model()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    for _ in range(500):
        elastic.step(model, data)
    soft, stiff = elastic.measure(model, data)[0]
    assert abs(soft) > abs(stiff) + 0.05
    assert not np.any(data.warning.number)

    model = dc.build_model()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    for _ in range(3000):
        dc.step(model, data)
    (dc_speed, ideal_speed), (current,) = dc.measure(model, data)
    assert ideal_speed > dc_speed > 0
    assert current > 0
    assert not np.any(data.warning.number)


def test_delayed_controller_has_larger_tracking_error():
    model = delays.build_model()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    squared_error = [[], []]
    for _ in range(4000):
        target, immediate, delayed = delays.measure(model, data)[0]
        squared_error[0].append((target - immediate) ** 2)
        squared_error[1].append((target - delayed) ** 2)
        delays.step(model, data)
    rms = np.sqrt(np.mean(squared_error, axis=1))
    assert rms[1] > 1.1 * rms[0]
    assert not np.any(data.warning.number)


@pytest.mark.parametrize("example", [delays, dc, elastic])
def test_viewer_updates_live_figure(example, monkeypatch):
    import mujoco.viewer

    class FakeViewer:
        def __init__(self):
            self.cam = SimpleNamespace(
                lookat=np.zeros(3), distance=0, azimuth=0, elevation=0
            )
            self.viewport = mj.MjrRect(0, 0, 800, 600)
            self.figures = []
            self.texts = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def lock(self):
            return nullcontext()

        def is_running(self):
            return True

        def set_texts(self, text):
            self.texts.append(text)

        def set_figures(self, figures):
            self.figures = figures

        def clear_figures(self):
            self.figures = []

        def sync(self):
            pass

    viewer = FakeViewer()
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda *a, **k: viewer)
    monkeypatch.setattr(viewer_helpers.time, "sleep", lambda _: None)
    monkeypatch.setattr(sys, "argv", ["preview", "--duration", "0.15"])
    plot = viewer_helpers.LivePlot("Test", ("A", "B", "C"), ((1, 0, 0),) * 3, (-2, 2))

    # Use the real example measurements; flatten or pad for this one plot.
    def measure(model, data):
        values = [value for group in example.measure(model, data) for value in group]
        return [tuple((values + [0, 0, 0])[:3])]

    viewer_helpers.run(
        example.build_model(),
        example.step,
        example.report,
        "Preview",
        plots=[plot],
        measure=measure,
        explanation="Comparison",
    )
    assert len(viewer.figures) == 1
    assert viewer.figures[0][1].linepnt[0] >= 2
    assert viewer.texts and "Comparison" in viewer.texts[-1][2]
