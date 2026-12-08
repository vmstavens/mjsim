"""Inspect the red fingertip hand with 85 STF-inspired 3D force taxels.

Run: python examples/shadow_hand_jar.py
Use --headless for a smoke check. The Actuation panel controls individual joints.
Add --ik for MINK fingertip tracking: double-click a target sphere, then use
Ctrl + right-drag to move it. Actuator sliders are available in manual mode.

"""

import argparse
import time
from pathlib import Path

import mujoco as mj
import numpy as np

SCENE = Path(__file__).parent / "assets" / "shadow_hand" / "scene.xml"


def build_model():
    model = mj.MjSpec.from_file(str(SCENE)).compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data


def readings(model, data, tactile=None):
    """Copy native sensors and, if supplied, the latest 100 Hz STF sample."""
    result = {
        model.sensor(i).name: data.sensor(i).data.copy() for i in range(model.nsensor)
    }
    if tactile is not None:
        result.update(tactile.readings())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--ik", action="store_true", help="Enable MINK fingertip targets"
    )
    args = parser.parse_args()
    model, data = build_model()
    from shadow_hand_tactile import FingertipTactile

    ik = None
    if args.ik:
        from shadow_hand_ik import HandIK

        ik = HandIK(model, data)
    tactile = FingertipTactile(model, data)
    tactile.update()
    ik_enabled = ik is not None
    if args.headless:
        for _ in range(100):
            if ik_enabled:
                ik.step(0.01)
            for _ in range(10):
                mj.mj_step(model, data)
            tactile.update()
        assert np.isfinite(data.qpos).all()
        print(
            f"Loaded {model.nu} actuators, {model.nsensor} native sensors, "
            f"85 three-axis taxels; t={data.time:.3f}s"
        )
        return

    import mujoco.viewer

    print(__doc__)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0, 0.02, 0.2]
        viewer.cam.distance = 0.65
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30
        viewer.opt.sitegroup[3] = 1
        viewer.opt.geomgroup[4] = int(ik_enabled)
        while viewer.is_running():
            start = time.monotonic()
            with viewer.lock():
                if ik_enabled:
                    ik.step(0.01)
                mj.mj_step(model, data, nstep=10)
                tactile.update()
                for finger, ids in tactile.site_ids.items():
                    for site, force in zip(ids, tactile.forces[finger]):
                        active = np.linalg.norm(force) > 0.001
                        model.site_rgba[site] = (
                            [0.4, 0.65, 0.5, 0.45]
                            if active
                            else [0.65, 0.67, 0.7, 0.15]
                        )
            viewer.sync()
            time.sleep(max(0, 0.01 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
