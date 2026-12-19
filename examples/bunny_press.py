"""A trilinear elastic bunny under a sliding press.

Use the MuJoCo viewer actuator slider named press to move the indenter.
"""

from pathlib import Path

import mujoco as mj
from physics.palette import apply_palette


class Sim:
    def __init__(self):
        self._model, self._data = self._init()

    def _init(self) -> tuple[mj.MjModel, mj.MjData]:
        assets = Path(__file__).resolve().parent / "assets"
        spec = mj.MjSpec.from_file(str(assets / "scene.xml"))
        spec.modelname = "Trilinear"
        spec.option.solver = mj.mjtSolver.mjSOL_CG
        spec.option.tolerance = 1e-6
        spec.option.integrator = mj.mjtIntegrator.mjINT_DISCRETE
        spec.memory = 10 * 1024 * 1024
        spec.visual.map.stiffness = 100
        press = spec.worldbody.add_body()
        press.add_joint(
            name="press", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=[500]
        )
        press.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX, size=[0.02, 0.2, 0.2], pos=[0, 0, 0.5]
        )
        bunny = spec.worldbody.make_flex(
            name="softbody",
            type="mesh",
            file=str(assets / "stanford-bunny.obj"),
            dim=2,
            quat=[2**-0.5, 2**-0.5, 0, 0],
            cellcount=[3, 3, 3],
            radius=0.001,
            mass=0.05,
            dof="trilinear",
            elastic2d=0,
        )
        bunny.rgba[:] = [0, 0.7, 0.7, 1]
        bunny.young, bunny.poisson, bunny.damping = 1e3, 0.1, 0.01
        bunny.selfcollide = mj.mjtFlexSelf.mjFLEXSELF_NONE
        actuator = spec.add_actuator(
            name="press",
            target="press",
            trntype=mj.mjtTrn.mjTRN_JOINT,
            gear=[-1, 0, 0, 0, 0, 0],
            ctrlrange=[-1, 1],
        )
        actuator.set_to_position(kp=1000)
        model = spec.compile()
        apply_palette(model, ())
        data = mj.MjData(model)
        return model, data

    @property
    def model(self):
        return self._model

    @property
    def data(self):
        return self._data


def main() -> None:
    print("Elastic bunny press demo: move the 'press' actuator slider in the viewer.")
    import mujoco.viewer

    sim = Sim()
    mujoco.viewer.launch(sim.model, sim.data)


if __name__ == "__main__":
    main()
