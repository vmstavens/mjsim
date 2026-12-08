"""View a Unitree G1 scene in a local Viser browser viewer."""

import sys
from pathlib import Path

import mujoco

# This script is also named viser.py. Hide its directory while resolving the
# third-party package, then restore the example imports.
_example_dir = Path(__file__).resolve().parent
_original_paths = sys.path[:]
try:
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _example_dir]
    import viser
    from mjviser import Viewer
finally:
    sys.path[:] = _original_paths
from physics.palette import FLAME, apply_palette, rgb8

from mjsim.utils.mjs import empty_scene


def load_humanoid() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load a MuJoCo Menagerie humanoid into a small scene.

    ``robot_descriptions`` exposes cached MuJoCo Menagerie assets. The G1 model is
    a Unitree humanoid from Menagerie:

        robot_descriptions.g1_mj_description.MJCF_PATH

    The raw Menagerie robot XML does not include a ground plane. If it is loaded
    directly, the humanoid simply falls through empty space. This example attaches
    the robot into ``empty_scene()``, which adds the floor, light, skybox, and
    ground material used by the other examples in this repo.
    """
    from robot_descriptions import g1_mj_description

    scene = empty_scene(
        sim_name="g1_viser",
        memory="100M",
        statistic_center=[0, 0, 0.8],
        statistic_extent=2.0,
        floor_size=[5, 5, 0.05],
    )

    humanoid = mujoco.MjSpec.from_file(g1_mj_description.MJCF_PATH)
    scene.attach(humanoid, prefix="g1/", frame=scene.worldbody.add_frame())

    model = scene.compile()
    apply_palette(model, ())
    data = mujoco.MjData(model)

    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        data.qpos[:] = model.qpos0

    mujoco.mj_forward(model, data)
    return model, data


def main() -> None:
    model, data = load_humanoid()
    server = viser.ViserServer()
    server.gui.configure_theme(dark_mode=True, brand_color=rgb8(FLAME))

    def reset(model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        else:
            mujoco.mj_resetData(model, data)
            data.qpos[:] = model.qpos0
        mujoco.mj_forward(model, data)

    print("Loaded MuJoCo Menagerie G1 humanoid.")
    print("Viser server running at http://localhost:8080")

    viewer = Viewer(model, data, reset_fn=reset, server=server)
    viewer.run()


if __name__ == "__main__":
    main()
