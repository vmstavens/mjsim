"""Build a cloth drape or a suspended bag and humanoid with MjSpec.

The historical filename is retained so existing commands and links keep working.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from physics.palette import FLAME, LIGHT_ORANGE, OFF_WHITE, apply_palette

ASSETS = Path(__file__).resolve().parent / "assets"
SCENES = ("drape", "bags")
# Vertices at the mesh opening are fixed to the bag container.
BAG_RIM_VERTICES = (
    *range(193, 217),
    *range(239, 261),
    *range(267, 273),
    *range(645, 669),
    *range(671, 674),
    675,
    *range(677, 680),
    682,
    *range(687, 691),
    *range(711, 731),
    755,
    756,
    758,
    761,
    762,
    764,
    766,
    770,
    772,
    773,
    *range(803, 807),
    813,
    815,
    *range(819, 823),
    1003,
    1005,
    1006,
    1009,
    1010,
    *range(1013, 1016),
    1017,
    1019,
    1021,
    1024,
    1025,
    1051,
    1052,
    1054,
    1056,
    1059,
    1061,
    1063,
    1065,
    1066,
    1069,
    1070,
)


def build_drape() -> mj.MjSpec:
    """Three elastic sheets settle onto a stationary sphere."""
    spec = mj.MjSpec.from_file(str(ASSETS / "scene.xml"))
    spec.modelname = "Drape"
    spec.option.timestep = 0.001
    spec.option.solver = mj.mjtSolver.mjSOL_CG
    spec.option.tolerance = 1e-6
    spec.option.iterations = 100
    spec.option.integrator = mj.mjtIntegrator.mjINT_DISCRETE
    spec.memory = 50 * 1024 * 1024
    spec.worldbody.add_geom(
        name="ball",
        type=mj.mjtGeom.mjGEOM_SPHERE,
        size=[0.3, 0, 0],
        pos=[0, 0, 0.3],
        rgba=[0.45, 0.45, 0.5, 1],
    )
    for name, pos, color in (
        ("cloth1", [0, 0, 0.68], [0.85, 0.35, 0.25, 1]),
        ("cloth2", [0.06, -0.04, 0.78], [0.25, 0.55, 0.8, 1]),
        ("cloth3", [-0.05, 0.05, 0.88], [0.95, 0.8, 0.3, 1]),
    ):
        flex = spec.worldbody.make_flex(
            name=name,
            type="grid",
            count=[13, 13, 1],
            spacing=[0.055] * 3,
            pos=pos,
            radius=0.004,
            mass=0.25,
            dim=2,
            elastic2d=3,
        )
        flex.rgba[:] = color
        flex.selfcollide = mj.mjtFlexSelf.mjFLEXSELF_AUTO
        flex.passive = 0
        flex.condim = 3
        flex.friction[:] = [1, 0.005, 0.0001]
        flex.solref[:] = [0.01, 1]
        flex.solimp[:3] = [0.95, 0.99, 0.0001]
        flex.young, flex.poisson, flex.thickness, flex.damping = 2e4, 0.2, 1e-3, 1e-2
    return spec


def build_bags() -> mj.MjSpec:
    """Hang a deformable bag by its rim and drop the bundled humanoid into it."""
    spec = mj.MjSpec.from_file(str(ASSETS / "scene.xml"))
    spec.modelname = "Bag"
    spec.compiler.degree = False
    spec.option.timestep = 0.0001
    spec.option.jacobian = mj.mjtJacobian.mjJAC_SPARSE
    spec.option.integrator = mj.mjtIntegrator.mjINT_DISCRETE
    spec.option.solver = mj.mjtSolver.mjSOL_CG
    spec.option.iterations, spec.option.tolerance = 2000, 1e-4
    spec.stat.extent = 2.5
    spec.stat.center[:] = [0, 0, 1]
    spec.visual.map.force, spec.visual.map.zfar = 0.1, 30
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 2560, 1440
    spec.visual.global_.elevation, spec.visual.global_.azimuth = -20, 120
    world = spec.worldbody
    # Directional lights avoid placing a light source inside the closed bag.
    for light in list(spec.lights):
        spec.delete(light)
    world.add_light(
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.7] * 3,
        specular=[0.1] * 3,
        pos=[0, 0, 4],
        dir=[0, 0, -1],
    )
    world.add_light(
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.4] * 3,
        specular=[0.1] * 3,
        pos=[3, -3, 4],
        dir=[-0.6, 0.6, -0.6],
    )
    container = world.add_body(
        name="bag_container", euler=[1.57, 0, 0], pos=[0, 0, 1.5]
    )
    bag = container.make_flex(
        name="bag",
        type="mesh",
        file=str(ASSETS / "bag.obj"),
        dim=2,
        scale=[3, 3.09, 3],
        radius=0.003,
        mass=5,
        elastic2d=2,
    )
    bag.rgba[:] = [0.6, 0.6, 0.62, 0.6]
    bag.young, bag.poisson, bag.thickness, bag.damping = 3e6, 0.3, 0.002, 0.005
    bag.selfcollide = mj.mjtFlexSelf.mjFLEXSELF_NONE
    bag.contype, bag.conaffinity, bag.priority = 1, 1, 1
    bag.solref[:] = [0.004, 1]
    bag.solimp[:3] = [0.99, 0.999, 0.001]
    # Replace rim vertex bodies with offsets on the fixed container.
    bodies = list(bag.vertbody)
    offsets = np.zeros((len(bodies), 3))
    pinned_bodies = []
    for vertex in BAG_RIM_VERTICES:
        body = spec.body(bodies[vertex])
        offsets[vertex] = body.pos
        bodies[vertex] = container.name
        pinned_bodies.append(body)
    bag.vertbody = bodies
    bag.vert = offsets.ravel()
    for body in pinned_bodies:
        spec.delete(body)
    humanoid = mj.MjSpec.from_file(str(ASSETS / "humanoid.xml"))
    humanoid.option.timestep = spec.option.timestep
    frame = world.add_frame(pos=[0, 0, 1.618])
    frame.attach_body(humanoid.body("torso"), prefix="humanoid_")
    return spec


class Sim:
    def __init__(self, scene_name: str = "drape"):
        self.scene_name = scene_name
        self._model, self._data = self._init()

    def _init(self) -> tuple[mj.MjModel, mj.MjData]:

        scene = {"drape": build_drape, "bags": build_bags}[self.scene_name]()
        m = scene.compile()
        apply_palette(
            m,
            (),
            flex_colors={"cloth1": FLAME, "cloth2": OFF_WHITE, "cloth3": LIGHT_ORANGE},
        )
        return m, mj.MjData(m)

    @property
    def model(self):
        return self._model

    @property
    def data(self):
        return self._data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cloth drape and suspended bag demos.")
    parser.add_argument("scene", nargs="?", choices=SCENES, default="drape")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=3.0)
    args = parser.parse_args()
    sim = Sim(args.scene)
    if not args.headless:
        print(
            "Drape: three elastic sheets settle on a sphere."
            if args.scene == "drape"
            else "Bag: the pinned rim supports a humanoid falling into the cloth."
        )
    if args.headless:
        for _ in range(round(args.duration / sim.model.opt.timestep)):
            mj.mj_step(sim.model, sim.data)
            if np.any(sim.data.warning.number):
                raise RuntimeError("MuJoCo reported a simulation warning")
        print(f"{args.scene}: simulated {sim.data.time:.3f} s without warnings")
    else:
        import mujoco.viewer

        mujoco.viewer.launch(sim.model, sim.data)
