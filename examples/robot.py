"""Build a UR10e and gripper scene and inspect their Robot wrappers."""

import mujoco as mj
from physics.palette import apply_palette
from robot_descriptions import robotiq_2f85_mj_description, ur10e_mj_description

import mjsim as ms


class Sim:
    def __init__(self):
        self._model, self._data = self._init()

        self.ur = ms.Robot(self.model, self.data, "ur/")
        self.gripper = ms.Robot(self.model, self.data, "ur/gripper/")

    def _init(self) -> tuple[mj.MjModel, mj.MjData]:

        scene = ms.empty_scene()

        ur = mj.MjSpec.from_file(ur10e_mj_description.MJCF_PATH)

        gripper = mj.MjSpec.from_file(robotiq_2f85_mj_description.MJCF_PATH)

        s_attachment = ur.site("attachment_site")

        s_attachment.attach_body(gripper.worldbody.first_body(), prefix="gripper/")

        f_ur = scene.worldbody.add_frame()

        scene.attach(ur, "ur/", frame=f_ur)

        b_ball = scene.worldbody.add_body(name="ball", pos=[0, 0, 1])
        b_ball.add_geom(name="ball", size=[0.01])
        b_ball.add_freejoint()

        m = scene.compile()
        apply_palette(m, ("ball",))
        return m, mj.MjData(m)

    @property
    def model(self):
        return self._model

    @property
    def data(self):
        return self._data


if __name__ == "__main__":
    import mujoco.viewer

    sim = Sim()
    print(sim.ur.info)
    mujoco.viewer.launch(sim.model, sim.data)
