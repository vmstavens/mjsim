"""Measure tool force and torque on a UR10e with optional gripper and pusher."""

import argparse
import time

import mujoco as mj
import numpy as np
from physics.palette import apply_palette
from robot_descriptions import robotiq_2f85_mj_description, ur10e_mj_description

import mjsim as ms


class ForceTorqueSensor:
    def __init__(
        self,
        model: mj.MjModel,
        data: mj.MjData,
        site_name: str,
        force_sensor_name: str,
        torque_sensor_name: str,
    ):
        self.model = model
        self.data = data
        self.site_id = self.model.site(site_name).id
        self.force_adr = self.model.sensor(force_sensor_name).adr[0]
        self.torque_adr = self.model.sensor(torque_sensor_name).adr[0]

    def wrench(self, frame: str = "world") -> np.ndarray:
        if frame not in {"world", "site"}:
            raise ValueError("frame must be 'world' or 'site'")

        force = self.data.sensordata[self.force_adr : self.force_adr + 3].copy()
        torque = self.data.sensordata[self.torque_adr : self.torque_adr + 3].copy()

        if frame == "world":
            site_rot = self.data.site_xmat[self.site_id].reshape(3, 3)
            force = site_rot @ force
            torque = site_rot @ torque

        return np.concatenate([force, torque])


class Sim:
    def __init__(self, with_gripper: bool = True, with_poker: bool = True):
        self.with_gripper = with_gripper
        self.with_poker = with_poker
        self._model, self._data = self._init(
            with_gripper=with_gripper,
            with_poker=with_poker,
        )
        mj.mj_forward(self.model, self.data)

        self.ur = ms.Robot(self.model, self.data, "ur/")
        self.gripper = (
            ms.Robot(self.model, self.data, "ur/gripper/") if with_gripper else None
        )
        self.ft = ForceTorqueSensor(
            self.model,
            self.data,
            site_name="ur/tool_loadcell_site",
            force_sensor_name="ur/tool_force",
            torque_sensor_name="ur/tool_torque",
        )
        self.tool_loadcell_body_id = self.model.body("ur/tool_loadcell").id
        self.poker_actuator_id = (
            self.model.actuator("poker_position").id if with_poker else None
        )
        self.poker_joint_id = self.model.joint("poker_slide").id if with_poker else None
        self.step_count = 0

    def _init(
        self,
        with_gripper: bool,
        with_poker: bool,
    ) -> tuple[mj.MjModel, mj.MjData]:

        scene = ms.empty_scene()

        ur = mj.MjSpec.from_file(ur10e_mj_description.MJCF_PATH)

        bodies = ur.worldbody.find_all("body")
        wrist_3: mj.MjsBody = bodies[-1]
        s_attachment = ur.site("attachment_site")

        loadcell = wrist_3.add_body(name="tool_loadcell")
        loadcell.add_geom(
            name="tool_loadcell_geom",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            pos=s_attachment.pos,
            size=[0.01],
            mass=1e-6,
            contype=0,
            conaffinity=0,
            rgba=[0.2, 0.2, 1, 1],
        )
        s_loadcell = loadcell.add_site(
            name="tool_loadcell_site",
            pos=s_attachment.pos,
            quat=s_attachment.quat,
            size=[0.015],
            rgba=[0, 1, 0, 1],
        )
        ur.add_sensor(
            name="tool_force",
            type=mj.mjtSensor.mjSENS_FORCE,
            objtype=mj.mjtObj.mjOBJ_SITE,
            objname="tool_loadcell_site",
            dim=3,
        )
        ur.add_sensor(
            name="tool_torque",
            type=mj.mjtSensor.mjSENS_TORQUE,
            objtype=mj.mjtObj.mjOBJ_SITE,
            objname="tool_loadcell_site",
            dim=3,
        )

        if with_gripper:
            gripper = mj.MjSpec.from_file(robotiq_2f85_mj_description.MJCF_PATH)
            s_loadcell.attach_body(gripper.worldbody.first_body(), prefix="gripper/")

        f_ur = scene.worldbody.add_frame()

        scene.attach(ur, "ur/", frame=f_ur)

        if with_poker:
            self._add_poking_finger(scene)

        m = scene.compile()
        apply_palette(m, ("poker",))
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, m.keyframe("ur/home").id)
        return m, d

    def _add_poking_finger(self, scene: mj.MjSpec) -> None:
        poker = scene.worldbody.add_body(name="poker", pos=[-0.127, 0.691, 0.46])
        poker.add_joint(
            name="poker_slide",
            type=mj.mjtJoint.mjJNT_SLIDE,
            axis=[0, 0, 1],
            range=[0.0, 0.3],
            damping=2.0,
        )
        poker.add_geom(
            name="poker_finger",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.018, 0.018, 0.04],
            mass=0.05,
            rgba=[0.9, 0.15, 0.1, 1],
            friction=[1.0, 0.005, 0.0001],
            solref=[0.01, 1],
            solimp=[0.95, 0.99, 0.001, 0.5, 2],
        )
        scene.add_actuator(
            name="poker_position",
            target="poker_slide",
            trntype=mj.mjtTrn.mjTRN_JOINT,
            ctrlrange=[0.0, 0.30],
            forcerange=[-80, 80],
        ).set_to_position(kp=500, kv=50)

    @property
    def model(self):
        return self._model

    @property
    def data(self):
        return self._data

    @property
    def expected_sensor_weight(self) -> float:
        return (
            self.model.body_subtreemass[self.tool_loadcell_body_id]
            * -self.model.opt.gravity[2]
        )

    def poker_position(self) -> float:
        if self.poker_joint_id is None:
            return 0.0
        qpos_adr = self.model.joint(self.poker_joint_id).qposadr[0]
        return float(self.data.qpos[qpos_adr])

    def control_loop(self):
        self.step_count += 1
        if self.step_count % 100 != 0:
            return

        wrench = self.ft.wrench()
        print(
            "tool FT world [N, N*m]: "
            f"F=({wrench[0]: .4f}, {wrench[1]: .4f}, {wrench[2]: .4f}) | "
            f"T=({wrench[3]: .4f}, {wrench[4]: .4f}, {wrench[5]: .4f}) | "
            f"expected Fz from mounted mass ~= {self.expected_sensor_weight:.4f} | "
            f"poker q={self.poker_position(): .4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-gripper",
        action="store_true",
        help="Do not attach the Robotiq gripper; measure the load-cell-only baseline.",
    )
    parser.add_argument(
        "--no-poker",
        action="store_true",
        help="Do not add the actuated sliding box used to poke the gripper.",
    )
    args = parser.parse_args()

    sim = Sim(with_gripper=not args.no_gripper, with_poker=not args.no_poker)
    mode = "with gripper" if sim.with_gripper else "without gripper"
    print(f"Running UR FT sensor demo {mode}.")
    if sim.with_poker:
        print("Use the poker_position actuator slider to contact the gripper.")
    print(f"Expected sensor Fz from mounted mass ~= {sim.expected_sensor_weight:.6f} N")
    import mujoco.viewer

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        while viewer.is_running():
            start = time.monotonic()
            with viewer.lock():
                for _ in range(10):
                    sim.control_loop()
                    mj.mj_step(sim.model, sim.data)
            viewer.sync()
            time.sleep(max(0, 10 * sim.model.opt.timestep - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
