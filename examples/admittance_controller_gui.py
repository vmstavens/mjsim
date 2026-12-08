"""Explore a UR admittance controller and its force response in a browser GUI."""

import argparse
import sys
from collections import deque
from pathlib import Path
from threading import RLock

import mujoco as mj
import numpy as np
from physics.palette import FLAME, apply_palette, rgb8

import mjsim as ms
from mjsim.utils.math import rotvec_to_quat

EXAMPLES_DIR = Path(__file__).resolve().parent
removed_paths = [
    path for path in sys.path if Path(path or ".").resolve() == EXAMPLES_DIR
]
sys.path[:] = [path for path in sys.path if Path(path or ".").resolve() != EXAMPLES_DIR]
import viser
from mjviser import Viewer

sys.path[:0] = removed_paths


def use_motor_actuators(robot_spec: mj.MjSpec) -> None:
    """Make UR actuator control inputs equal commanded motor torques."""
    for actuator in robot_spec.actuators:
        torque_range = list(actuator.forcerange)
        actuator.set_to_motor()
        actuator.ctrllimited = True
        actuator.ctrlrange = torque_range
        actuator.forcelimited = True
        actuator.forcerange = torque_range


def add_wrist_load_cell(ur: mj.MjSpec) -> None:
    """Place the supplied UR wrist collision cylinder downstream of the sensor.

    The source robot's visible mesh stays on the wrist. Its collision cylinder is
    copied to a light sensor-mounted flange, so contact forces pass through the
    load cell instead of bypassing it.
    """
    wrist = ur.site("attachment_site").parent
    source = next(
        (
            geom
            for geom in wrist.geoms
            if geom.type == mj.mjtGeom.mjGEOM_CYLINDER
            and (geom.contype or geom.conaffinity)
        ),
        None,
    )
    if source is None:
        raise ValueError("The UR wrist has no cylindrical collision geometry")
    loadcell = wrist.add_body(name="load_cell", mass=1e-6)
    loadcell.add_site(name="loadcell", size=[0.01], rgba=[1, 1, 1, 0])
    flange = loadcell.add_body(name="flange")
    flange.add_geom(
        name="flange_geom",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=source.pos.copy(),
        quat=source.quat.copy(),
        size=source.size.copy(),
        friction=source.friction.copy(),
        solref=source.solref.copy(),
        solimp=source.solimp.copy(),
        condim=source.condim,
        contype=source.contype,
        conaffinity=source.conaffinity,
        mass=1e-4,
        rgba=[0.5, 0.5, 0.5, 0.45],
    )
    # Disable only the copied upstream collider; otherwise contact can skip the sensor.
    source.contype = 0
    source.conaffinity = 0
    flange.add_site(
        name="actual_frame",
        pos=source.pos.copy(),
        size=[0.008],
        rgba=[0.0, 1.0, 0.0, 1.0],
    )
    ur.add_sensor(
        name="force",
        type=mj.mjtSensor.mjSENS_FORCE,
        objtype=mj.mjtObj.mjOBJ_SITE,
        objname="loadcell",
        dim=3,
    )
    ur.add_sensor(
        name="torque",
        type=mj.mjtSensor.mjSENS_TORQUE,
        objtype=mj.mjtObj.mjOBJ_SITE,
        objname="actual_frame",
        dim=3,
    )


class Sim:
    def __init__(self):
        self._model, self._data = self._init()
        self.ur = ms.Robot(self.model, self.data, "ur/")

        self.force_enabled = False
        self.actual_site_id = self.model.site("ur/actual_frame").id
        self.target_body_id = self.model.body("target_frame").id
        self.target_mocap_id = self.model.body_mocapid[self.target_body_id]
        self.load_cell_site_id = self.model.site("ur/loadcell").id
        self.force_sensor_adr = self.model.sensor("ur/force").adr[0]
        self.torque_sensor_adr = self.model.sensor("ur/torque").adr[0]
        self.pusher_body_id = self.model.body("pusher").id
        self.pusher_mocap_id = self.model.body_mocapid[self.pusher_body_id]

        self.pusher_rest_pos = [-0.174, 0.691, 0.58]
        self.pusher_penetration_offset = 0.055
        self.admittance_mass = 8.0
        self.admittance_damping = 180.0
        self.admittance_stiffness = 2500.0
        self.admittance_rot_inertia = 0.4
        self.admittance_rot_damping = 8.0
        self.admittance_rot_stiffness = 35.0
        self.force_deadband = 3.0
        self.force_limit = 250.0
        self.torque_deadband = 0.05
        self.torque_limit = 8.0
        self.max_target_offset = 0.08
        self.max_target_rotvec = 0.35
        self.tracking_pos_gain = 140.0
        self.tracking_ori_gain = 80.0
        self.tracking_damping_ratio = 1.0
        self.tracking_dls_damping = 0.04
        self.torque_limit_scale = 1.0
        self.force_sign = -1.0
        self.torque_sign = -1.0

        self.admittance_offset = np.zeros(3)
        self.admittance_velocity = np.zeros(3)
        self.admittance_rotvec = np.zeros(3)
        self.admittance_angular_velocity = np.zeros(3)
        self.home_target_pos = self.data.site_xpos[self.actual_site_id].copy()
        self.home_target_quat = self.site_quat(self.actual_site_id)
        self.target_quat = self.home_target_quat.copy()
        self.torque = np.zeros(self.ur.info.n_actuators)
        self.raw_torque = np.zeros(self.ur.info.n_actuators)
        self.torque_limits = self.ur.info.actuator_limits
        self.update_target_frame()

    def _init(self) -> tuple[mj.MjModel, mj.MjData]:
        from robot_descriptions import ur10e_mj_description

        scene = ms.empty_scene()
        ur = mj.MjSpec.from_file(ur10e_mj_description.MJCF_PATH)
        use_motor_actuators(ur)

        add_wrist_load_cell(ur)

        scene.attach(ur, "ur/", frame=scene.worldbody.add_frame())
        self._add_target_frame(scene)
        self._add_pusher(scene)

        model = scene.compile()
        apply_palette(model, ("pusher",))
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, ur.key("home").id)
        data.ctrl[:] = 0.0
        mj.mj_forward(model, data)
        return model, data

    def _add_target_frame(self, scene: mj.MjSpec) -> None:
        target = scene.worldbody.add_body(name="target_frame", mocap=True)
        target.add_site(
            name="target_frame",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.022, 0.022, 0.022],
            rgba=[1.0, 0.0, 1.0, 1.0],
        )

    def _add_pusher(self, scene: mj.MjSpec) -> None:
        pusher = scene.worldbody.add_body(
            name="pusher",
            mocap=True,
            pos=[-0.174, 0.691, 0.58],
        )
        pusher.add_geom(
            name="pusher_tip",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[0.04],
            rgba=[0.1, 0.7, 0.9, 1.0],
            friction=[1.0, 0.005, 0.0001],
            solref=[0.01, 1],
            solimp=[0.95, 0.99, 0.001, 0.5, 2],
        )

    @property
    def model(self):
        return self._model

    @property
    def data(self):
        return self._data

    def pusher_target(self):
        if not self.force_enabled:
            return self.pusher_rest_pos

        target = self.home_target_pos.copy()
        target[2] -= self.pusher_penetration_offset
        return target

    def pusher_position(self) -> float:
        return float(self.data.mocap_pos[self.pusher_mocap_id, 2])

    def update_pusher_control(self) -> None:
        self.data.mocap_pos[self.pusher_mocap_id] = self.pusher_target()

    def site_quat(self, site_id: int) -> np.ndarray:
        quat = np.zeros(4)
        mj.mju_mat2Quat(quat, self.data.site_xmat[site_id])
        return quat

    @staticmethod
    def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        out = np.zeros(4)
        mj.mju_mulQuat(out, q1, q2)
        return out

    @staticmethod
    def quat_error_rotvec(
        target_quat: np.ndarray,
        actual_quat: np.ndarray,
    ) -> np.ndarray:
        actual_conj = np.zeros(4)
        error_quat = np.zeros(4)
        error_rotvec = np.zeros(3)
        mj.mju_negQuat(actual_conj, actual_quat)
        mj.mju_mulQuat(error_quat, target_quat, actual_conj)
        if error_quat[0] < 0.0:
            error_quat *= -1.0
        mj.mju_quat2Vel(error_rotvec, error_quat, 1.0)
        return error_rotvec

    def update_target_frame(self) -> None:
        delta_quat = rotvec_to_quat(self.admittance_rotvec)
        self.target_quat = self.quat_mul(delta_quat, self.home_target_quat)
        self.data.mocap_pos[self.target_mocap_id] = (
            self.home_target_pos + self.admittance_offset
        )
        self.data.mocap_quat[self.target_mocap_id] = self.target_quat

    def admittance_force(self) -> np.ndarray:
        force = self.force_sign * self.force_world_frame()
        force_norm = np.linalg.norm(force)
        if force_norm < self.force_deadband:
            return np.zeros(3)
        if force_norm > self.force_limit:
            force = force * (self.force_limit / force_norm)
        return force

    def admittance_torque(self) -> np.ndarray:
        torque = self.torque_sign * self.torque_world_frame()
        torque_norm = np.linalg.norm(torque)
        if torque_norm < self.torque_deadband:
            return np.zeros(3)
        if torque_norm > self.torque_limit:
            torque = torque * (self.torque_limit / torque_norm)
        return torque

    def update_admittance_target(self) -> None:

        # get timestep
        dt = self.model.opt.timestep
        # measure force and torque from sensor
        force = self.admittance_force()
        torque = self.admittance_torque()

        acceleration = (
            force
            - self.admittance_damping * self.admittance_velocity
            - self.admittance_stiffness * self.admittance_offset
        ) / self.admittance_mass
        angular_acceleration = (
            torque
            - self.admittance_rot_damping * self.admittance_angular_velocity
            - self.admittance_rot_stiffness * self.admittance_rotvec
        ) / self.admittance_rot_inertia

        self.admittance_velocity += acceleration * dt
        self.admittance_offset += self.admittance_velocity * dt
        self.admittance_angular_velocity += angular_acceleration * dt
        self.admittance_rotvec += self.admittance_angular_velocity * dt

        offset_norm = np.linalg.norm(self.admittance_offset)
        if offset_norm > self.max_target_offset:
            self.admittance_offset *= self.max_target_offset / offset_norm
            self.admittance_velocity[:] = 0.0

        rotvec_norm = np.linalg.norm(self.admittance_rotvec)
        if rotvec_norm > self.max_target_rotvec:
            self.admittance_rotvec *= self.max_target_rotvec / rotvec_norm
            self.admittance_angular_velocity[:] = 0.0

        self.update_target_frame()

    def desired_joint_acceleration(self) -> np.ndarray:
        position_error = (
            self.home_target_pos
            + self.admittance_offset
            - self.data.site_xpos[self.actual_site_id]
        )
        orientation_error = self.quat_error_rotvec(
            self.target_quat,
            self.site_quat(self.actual_site_id),
        )
        pose_error = np.concatenate((position_error, orientation_error))

        jac = self.ur.J(base_frame=0, site_frame=self.actual_site_id)
        site_velocity = jac @ self.ur.dq
        task_kp = np.array([self.tracking_pos_gain] * 3 + [self.tracking_ori_gain] * 3)
        task_kd = self.tracking_damping_ratio * 2.0 * np.sqrt(task_kp)
        task_acceleration = task_kp * pose_error - task_kd * site_velocity

        lhs = jac @ jac.T + self.tracking_dls_damping**2 * np.eye(6)
        return jac.T @ np.linalg.solve(lhs, task_acceleration)

    def inverse_dynamics_torque(self, qacc: np.ndarray) -> np.ndarray:
        saved_qacc = self.data.qacc.copy()
        self.data.qacc[:] = 0.0
        self.data.qacc[self.ur.robot_dof_indices] = qacc
        mj.mj_inverse(self.model, self.data)
        torque = self.data.qfrc_inverse[self.ur.robot_dof_indices].copy()
        self.data.qacc[:] = saved_qacc
        return torque

    def update_robot_control(self) -> None:
        qacc = self.desired_joint_acceleration()
        self.raw_torque = self.inverse_dynamics_torque(qacc)
        torque_min, torque_max = self.torque_limit_scale * self.torque_limits
        self.torque = np.clip(self.raw_torque, torque_min, torque_max)
        self.ur.set_ctrl(self.torque)

    def step_admittance_controller(self) -> None:
        self.update_admittance_target()
        self.update_robot_control()

    def force_site_frame(self):
        return self.data.sensordata[self.force_sensor_adr : self.force_sensor_adr + 3]

    def torque_site_frame(self):
        return self.data.sensordata[self.torque_sensor_adr : self.torque_sensor_adr + 3]

    def force_world_frame(self):
        site_rot = self.data.site_xmat[self.load_cell_site_id].reshape(3, 3)
        return site_rot @ self.force_site_frame()

    def torque_world_frame(self):
        site_rot = self.data.site_xmat[self.actual_site_id].reshape(3, 3)
        return site_rot @ self.torque_site_frame()


def reset_sim(sim: Sim) -> None:
    mj.mj_resetDataKeyframe(sim.model, sim.data, sim.model.keyframe("ur/home").id)
    sim.data.ctrl[:] = 0.0
    mj.mj_forward(sim.model, sim.data)

    sim.force_enabled = False
    sim.admittance_offset[:] = 0.0
    sim.admittance_velocity[:] = 0.0
    sim.admittance_rotvec[:] = 0.0
    sim.admittance_angular_velocity[:] = 0.0
    sim.home_target_pos = sim.data.site_xpos[sim.actual_site_id].copy()
    sim.home_target_quat = sim.site_quat(sim.actual_site_id)
    sim.target_quat = sim.home_target_quat.copy()
    sim.raw_torque[:] = 0.0
    sim.torque[:] = 0.0
    sim.ur.set_ctrl(sim.torque)
    sim.update_target_frame()
    sim.update_pusher_control()


class ResponseHistory:
    """Recent signed world-Z force and flange displacements."""

    def __init__(self, max_samples=200):
        self.samples = deque(maxlen=max_samples)

    def clear(self):
        self.samples.clear()

    def sample(self, sim):
        actual = sim.data.site_xpos[sim.actual_site_id] - sim.home_target_pos
        self.samples.append(
            (
                float(sim.data.time),
                float(sim.force_world_frame()[2]),
                float(sim.admittance_offset[2] * 1000),
                float(actual[2] * 1000),
            )
        )

    def arrays(self):
        # Two points let the chart initialize before the first physics sample.
        values = np.asarray(self.samples, dtype=float)
        if len(values) < 2:
            return (np.array([0.0, 0.001]), *(np.zeros(2) for _ in range(3)))
        return tuple(values[:, i] for i in range(4))


def add_float_control(server, sim, lock, label, attr, minimum, maximum, step):
    handle = server.gui.add_slider(
        label,
        min=minimum,
        max=maximum,
        step=step,
        initial_value=float(getattr(sim, attr)),
    )

    @handle.on_update
    def _(_event):
        with lock:
            setattr(sim, attr, float(handle.value))

    return handle


def add_gui(server, sim, lock, history):
    """Expose the translational admittance and a movable response overlay."""
    server.gui.configure_theme(dark_mode=True, brand_color=rgb8(FLAME))
    server.gui.set_panel_label("Admittance Controller")
    server.gui.add_markdown(
        "Tune the virtual mass, damping and stiffness while the simulation runs. "
        "The pale marker is the actual flange and the orange marker is its target."
    )
    pusher = server.gui.add_checkbox("Apply contact force", initial_value=False)

    @pusher.on_update
    def _(_event):
        with lock:
            sim.force_enabled = bool(pusher.value)
            sim.update_pusher_control()

    with server.gui.add_folder("Translational admittance", expand_by_default=True):
        mass = add_float_control(
            server, sim, lock, "Mass [kg]", "admittance_mass", 0.5, 30, 0.5
        )
        damping = add_float_control(
            server, sim, lock, "Damping [N s/m]", "admittance_damping", 10, 600, 5
        )
        stiffness = add_float_control(
            server, sim, lock, "Stiffness [N/m]", "admittance_stiffness", 100, 10000, 50
        )
    readout = server.gui.add_text("State", "", multiline=True, disabled=True)
    reset = server.gui.add_button("Reset simulation", color="gray")

    panel = server.gui.add_panel()
    with panel.add_tab("Response"):
        empty = history.arrays()
        axes = (
            {"stroke": "#d6dadd", "grid": {"stroke": "#3a3f45"}},
            {"stroke": "#d6dadd", "grid": {"stroke": "#3a3f45"}},
        )
        force_chart = server.gui.add_uplot(
            data=(empty[0], empty[1]),
            series=(
                {},
                {"label": "Measured world Z [N]", "stroke": "#ff8549", "width": 2},
            ),
            title="Force [N]",
            scales={"x": {"time": False}},
            axes=axes,
            height=145,
        )
        displacement_chart = server.gui.add_uplot(
            data=(empty[0], empty[2], empty[3]),
            series=(
                {},
                {"label": "Target", "stroke": "#ff8549", "width": 2},
                {"label": "Actual", "stroke": "#e4ecee", "width": 2},
            ),
            title="World Z displacement [mm]",
            scales={"x": {"time": False}},
            axes=axes,
            height=145,
        )
        server.gui.add_markdown(
            "Time: simulation seconds. Force is the signed sensor reading."
        )
    panel.float(x=-16, y=-16, width=420, height=390)

    @reset.on_click
    def _(_event):
        with lock:
            reset_sim(sim)
            history.clear()
            pusher.value = False
            empty = history.arrays()
            force_chart.data = (empty[0], empty[1])
            displacement_chart.data = (empty[0], empty[2], empty[3])

    return readout, force_chart, displacement_chart, (mass, damping, stiffness, pusher)


def format_readout(sim: Sim) -> str:
    force = sim.force_world_frame()
    torque = sim.torque_world_frame()
    motor_torque = sim.torque
    raw_torque = sim.raw_torque
    return (
        f"force_enabled: {sim.force_enabled}\n"
        f"|F_world|: {(force @ force) ** 0.5: .3f} N\n"
        f"|T_world|: {(torque @ torque) ** 0.5: .3f} N m\n"
        f"target_offset: {sim.admittance_offset}\n"
        f"target_rotvec: {sim.admittance_rotvec}\n"
        f"raw motor torque: {raw_torque}\n"
        f"limited motor torque: {motor_torque}\n"
        f"pusher_z: {sim.pusher_position(): .4f} m"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    sim = Sim()
    server = viser.ViserServer(port=args.port)
    lock = RLock()
    history = ResponseHistory()
    readout, force_chart, displacement_chart, controls = add_gui(
        server, sim, lock, history
    )
    step_count = 0

    def step(_model: mj.MjModel, _data: mj.MjData) -> None:
        nonlocal step_count
        with lock:
            sim.update_pusher_control()
            sim.step_admittance_controller()
            mj.mj_step(sim.model, sim.data)
            step_count += 1
            if step_count % 50 == 0:
                mj.mj_forward(sim.model, sim.data)
                history.sample(sim)
                times, force, target, actual = history.arrays()
                force_chart.data = (times, force)
                displacement_chart.data = (times, target, actual)
                readout.value = format_readout(sim)

    def reset(_model: mj.MjModel, _data: mj.MjData) -> None:
        nonlocal step_count
        with lock:
            reset_sim(sim)
            history.clear()
            step_count = 0
            controls[3].value = False
            times, force, target, actual = history.arrays()
            force_chart.data = (times, force)
            displacement_chart.data = (times, target, actual)

    print(f"Viser admittance controller GUI: http://localhost:{args.port}")
    viewer = Viewer(sim.model, sim.data, step_fn=step, reset_fn=reset, server=server)
    viewer.run()


if __name__ == "__main__":
    main()
