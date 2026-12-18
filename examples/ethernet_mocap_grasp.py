"""Insert an RJ45 plug by moving a mocap grasp welded to its flexible cable.

The upstream jack, flexible latch and short Cat 6 tail are the same as the
gallery model. The plunger and direct insertion actuator are removed. A soft
weld attaches the mocap marker to a cable vertex, 30 mm behind the boot; the
rod transmits the push to the plug. This idealized grasp has no finger contact
or grip-force limit. The plug stays aligned by the upstream slide fixture.

Run normally for automatic insertion and release, or use --manual for keyboard
control. --headless runs the automatic sequence without a window.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from queue import Empty, SimpleQueue

import mujoco as mj
import numpy as np
from physics.catalog import CONNECTOR_FLEX_COLORS, CONNECTOR_MATERIAL_COLORS
from physics.connector_cables import add_connector_cable
from physics.palette import FLAME, apply_palette

MODEL_PATH = Path(__file__).resolve().parent / "physics/models/connectors/rj45.xml"
GRASP_BODY = "cable_9"
GRASP_STROKE = 0.023  # m; includes compliance before the plug reaches its stop
RELEASE_TIME = 4.5
DURATION = 6.0
CAMERA = ((-0.055, 0, 0.012), 0.19, 130, -20)


def smoothstep(t: float, start: float, end: float) -> float:
    u = float(np.clip((t - start) / (end - start), 0, 1))
    return u * u * (3 - 2 * u)


def build_model() -> mj.MjModel:
    spec = mj.MjSpec.from_file(str(MODEL_PATH))
    add_connector_cable(spec, "rj45")
    # Remove the existing fixture actuator, thumb pad, and its visual bracket.
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for key in list(spec.keys):
        spec.delete(key)
    spec.delete(spec.flex("thumb_pad"))
    spec.delete(spec.body("thumb"))
    for geom in list(spec.body("pusher").geoms):
        if geom.material == "anodized":
            spec.delete(geom)

    # The cable node is a child of the sliding plug carrier; both positions
    # below are in metres and the mocap is initially coincident with the node.
    node = spec.body(GRASP_BODY)
    position = spec.body("pusher").pos + node.pos
    grip = spec.worldbody.add_body(name="cable_grasp", mocap=True, pos=position)
    grip.add_geom(
        name="grasp_marker",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        size=[0.004, 0, 0],
        rgba=[*FLAME[:3], 0.75],
        contype=0,
        conaffinity=0,
        mass=0,
    )
    spec.add_equality(
        name="cable_grasp_weld",
        type=mj.mjtEq.mjEQ_WELD,
        objtype=mj.mjtObj.mjOBJ_BODY,
        name1="cable_grasp",
        name2=GRASP_BODY,
        solref=[0.004, 1],
        solimp=[0.95, 0.99, 0.001, 0.5, 2],
    )
    for light in spec.lights:
        light.diffuse[:] *= 0.2
        light.specular[:] *= 0.2
    model = spec.compile()
    apply_palette(
        model,
        geom_colors={"grasp_marker": FLAME},
        geom_material_colors=CONNECTOR_MATERIAL_COLORS,
        flex_colors=CONNECTOR_FLEX_COLORS["rj45"],
    )
    return model


class Sim:
    def __init__(self, *, manual: bool = False):
        self.m = build_model()
        self.d = mj.MjData(self.m)
        self.manual = manual
        self.mocap_id = int(self.m.body("cable_grasp").mocapid[0])
        self.weld_id = self.m.equality("cable_grasp_weld").id
        self.node_id = self.m.body(GRASP_BODY).id
        self.clip_id = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_FLEX, "plug_clip")
        self.reset()

    def reset(self) -> None:
        mj.mj_resetData(self.m, self.d)
        mj.mj_forward(self.m, self.d)
        self.start = self.d.mocap_pos[self.mocap_id].copy()
        self.target = self.start.copy()
        self.peak_clip_multiplier = 0.0
        self.peak_grasp_error = 0.0

    def release(self) -> None:
        self.d.eq_active[self.weld_id] = 0

    def key(self, key: int) -> None:
        """Adjust the requested pose; step() moves the mocap smoothly toward it."""
        if key == ord("R"):
            self.reset()
        elif key == ord("G"):
            self.release()
        else:
            offsets = {
                ord("A"): (-0.001, 0, 0),
                ord("D"): (0.001, 0, 0),
                ord("W"): (0, 0, 0.001),
                ord("S"): (0, 0, -0.001),
            }
            if key in offsets:
                self.target += offsets[key]
                self.target[:] = np.clip(
                    self.target,
                    self.start + [-0.02, 0, -0.006],
                    self.start + [0.03, 0, 0.02],
                )

    def step(self) -> None:
        if self.manual:
            # Bound mocap velocity even when several keyboard events arrive at once.
            delta = self.target - self.d.mocap_pos[self.mocap_id]
            self.d.mocap_pos[self.mocap_id] += np.clip(
                delta, -0.01 * self.m.opt.timestep, 0.01 * self.m.opt.timestep
            )
        else:
            t = self.d.time
            self.d.mocap_pos[self.mocap_id] = self.start + [
                GRASP_STROKE * smoothstep(t, 0.5, 3.5),
                0,
                0.012 * smoothstep(t, RELEASE_TIME, 5.2),
            ]
            if t >= RELEASE_TIME:
                self.release()
        mj.mj_step(self.m, self.d)
        if (
            not np.isfinite(self.d.qpos).all()
            or not np.isfinite(self.d.qvel).all()
            or np.any(self.d.warning.number)
        ):
            raise RuntimeError(
                "Simulation produced a non-finite state or MuJoCo warning"
            )
        if self.d.eq_active[self.weld_id]:
            self.peak_grasp_error = max(
                self.peak_grasp_error,
                float(
                    np.linalg.norm(
                        self.d.body(GRASP_BODY).xpos - self.d.mocap_pos[self.mocap_id]
                    )
                ),
            )
        first = self.m.flex_vertadr[self.clip_id]
        last = first + self.m.flex_vertnum[self.clip_id]
        self.peak_clip_multiplier = max(
            self.peak_clip_multiplier,
            float(np.max(self.d.flexvert_lambda[first:last], initial=0)),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manual", action="store_true", help="control the mocap with A/D, W/S, G and R"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run the automatic sequence without a viewer",
    )
    parser.add_argument(
        "--duration", type=float, default=DURATION, help="headless duration in seconds"
    )
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive")
    if args.manual and args.headless:
        parser.error("--manual requires the viewer")
    sim = Sim(manual=args.manual)
    if args.headless:
        for _ in range(math.ceil(args.duration / sim.m.opt.timestep)):
            sim.step()
        print(
            f"Simulated {sim.d.time:.2f} s; insertion: {sim.d.joint('insert').qpos[0] * 1000:.2f} mm; "
            f"grasp {'attached' if sim.d.eq_active[sim.weld_id] else 'released'}; "
            f"maximum grasp tracking error: {sim.peak_grasp_error * 1000:.2f} mm; no warnings."
        )
        return

    import mujoco.viewer

    print(
        "Orange marker: mocap grasp welded to the cable. The plug has no direct insertion actuator."
    )
    if args.manual:
        print(
            "A/D move along the cable, W/S move vertically, G releases the grasp, R resets."
        )
    else:
        print("Automatic: insert through the cable, then release the grasp.")
    keys = SimpleQueue()
    with mujoco.viewer.launch_passive(
        sim.m, sim.d, key_callback=keys.put if args.manual else None
    ) as viewer:
        lookat, distance, azimuth, elevation = CAMERA
        viewer.cam.lookat[:] = lookat
        viewer.cam.distance = distance
        viewer.cam.azimuth = azimuth
        viewer.cam.elevation = elevation
        while viewer.is_running():
            start = time.monotonic()
            with viewer.lock():
                while True:
                    try:
                        sim.key(keys.get_nowait())
                    except Empty:
                        break
                for _ in range(round(1 / (60 * sim.m.opt.timestep))):
                    sim.step()
            viewer.sync()
            time.sleep(max(0, 1 / 60 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
