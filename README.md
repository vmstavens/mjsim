<h1><img src="examples/media/readme_banner.webp" alt="mjsim — animated wordmark featuring gears, a soft gripper, and a breaking wall" width="100%"></h1>

Build robotics and deformable-object simulations with MuJoCo. mjsim brings
controllers, motion planners, sensors, and reusable scene builders together in Python.

- **Control robots:** operational-space impedance control and Cartesian movement primitives.
- **Plan motion:** joint-space and task-space planning with OMPL.
- **Work with soft materials:** cables, cloth, elastic solids, and mesh-based deformables.
- **See and feel:** RGB, depth, segmentation, point clouds, and GelSight tactile sensing.
- [**Fit simulations to recordings**](docs/sysid/README.md) with bounded contact, friction, and stiffness identification.

[Quick start](docs/quickstart/README.md) · [Examples](examples/GUIDE.md) · [Documentation](docs/README.md)

## Examples

<table width="100%">
  <tr>
    <td width="33%"><a href="examples/physics/models/extended/sleep/dominos.xml"><img src="examples/media/dominos.gif" alt="dominos" width="100%"></a><br>Dominoes</td>
    <td width="33%"><a href="examples/physics/models/replicate/newton_cradle.xml"><img src="examples/media/newton_cradle.gif" alt="newton_cradle" width="100%"></a><br>Newton’s cradle</td>
    <td width="33%"><a href="examples/physics/models/extended/car/car.xml"><img src="examples/media/car.gif" alt="car" width="100%"></a><br>Differential-drive car</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/physics/models/extended/plugin/sdf/gear.xml"><img src="examples/media/gears.gif" alt="gears" width="100%"></a><br>Meshing gears</td>
    <td width="33%"><a href="examples/physics/models/extended/plugin/sdf/nutbolt.xml"><img src="examples/media/nut_bolt.gif" alt="nut_bolt" width="100%"></a><br>Nut and bolt</td>
    <td width="33%"><a href="examples/physics/models/extended/cube/cube_3x3x3.xml"><img src="examples/media/twisty_cube.gif" alt="twisty_cube" width="100%"></a><br>Twisty cube</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/physics/models/extended/flex/flag.xml"><img src="examples/media/flag.gif" alt="flag" width="100%"></a><br>Flexible flag</td>
    <td width="33%"><a href="examples/physics/models/extended/flex/trampoline.xml"><img src="examples/media/trampoline.gif" alt="trampoline" width="100%"></a><br>Trampoline</td>
    <td width="33%"><a href="examples/physics/models/hammock/hammock.xml"><img src="examples/media/hammock.gif" alt="hammock" width="100%"></a><br>Hammock</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/physics/models/extended/flex/basket.xml"><img src="examples/media/basket.gif" alt="basket" width="100%"></a><br>Flexible basket</td>
    <td width="33%"><a href="examples/physics/models/flex/jelly.xml"><img src="examples/media/jelly.gif" alt="jelly" width="100%"></a><br>Elastic jelly</td>
    <td width="33%"><a href="examples/physics/models/extended/flex/gripper_trilinear.xml"><img src="examples/media/soft_gripper.gif" alt="soft_gripper" width="100%"></a><br>Soft gripper</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/physics/models/extended/flex/pulley.xml"><img src="examples/media/pulley.gif" alt="pulley" width="100%"></a><br>Flexible pulley</td>
    <td width="33%"><a href="examples/physics/models/extended/flex/coil.xml"><img src="examples/media/coil.gif" alt="coil" width="100%"></a><br>Elastic coils</td>
    <td width="33%"><a href="examples/physics/models/tendon_arm/arm26.xml"><img src="examples/media/muscle_arm.gif" alt="muscle_arm" width="100%"></a><br>Muscle-driven arm</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/physics/models/balloons/balloons.xml"><img src="examples/media/balloons.gif" alt="balloons" width="100%"></a><br>Buoyant balloons</td>
    <td width="33%"><a href="examples/physics/models/adhesion/active_adhesion.xml"><img src="examples/media/adhesion.gif" alt="adhesion" width="100%"></a><br>Adhesion</td>
    <td width="33%"><a href="examples/physics/models/extended/surfacevel/treadmill.xml"><img src="examples/media/treadmill.gif" alt="treadmill" width="100%"></a><br>Treadmill</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/conveyor_belt.py"><img src="examples/media/conveyor_belt.gif" alt="conveyor_belt" width="100%"></a><br>Luggage conveyor</td>
    <td width="33%"><a href="examples/particle_container.py"><img src="examples/media/particle_container.gif" alt="particle_container" width="100%"></a><br>Particle stirring</td>
    <td width="33%"><a href="examples/cloth_and_bag.py"><img src="examples/media/mj_xml.gif" alt="Cloth drape" width="100%"></a><br>Cloth drape</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/robotiq_gripper_control.py"><img src="examples/media/mocap_gripper_control.gif" alt="Robotiq gripper control" width="100%"></a><br>Gripper control</td>
    <td width="33%"><a href="examples/velux_sealing.py"><img src="examples/media/velux_sealing.gif" alt="velux_sealing" width="100%"></a><br>Flexible seal</td>
    <td width="33%"><a href="examples/physics/models/slider_crank/slider_crank.xml"><img src="examples/media/slider_crank.gif" alt="slider_crank" width="100%"></a><br>Slider-crank</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/bronchoscope.py"><img src="examples/media/bronchoscope.gif" alt="Bronchoscope insertion with tendon friction and tip-camera view" width="100%"></a><br>Bronchoscope</td>
    <td width="33%"><a href="examples/snap_fit.py"><img src="examples/media/snap_fit.gif" alt="Snap fit opening with a force-sensing finger" width="100%"></a><br>Snap fit</td>
    <td width="33%"><a href="examples/tendon_snake.py"><img src="examples/media/tendon_snake.gif" alt="Tendon-driven snake with contact force and tension graphs" width="100%"></a><br>Tendon-driven snake</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/shadow_hand_tendon.py"><img src="examples/media/shadow_hand_tendon.gif" alt="Tendon-coupled Shadow Hand grasping a fixed ball" width="100%"></a><br>Tendon-driven hand</td>
    <td width="33%"><a href="examples/surface_boat.py"><img src="examples/media/surface_boat.gif" alt="Twin-propeller boat navigating past buoys on waves" width="100%"></a><br>Surface boat</td>
    <td width="33%"><a href="examples/outdoor_rover.py"><img src="examples/media/outdoor_rover.gif" alt="Outdoor rover drives through progressively rough terrain" width="100%"></a><br>Outdoor rover</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/quadrotor_flight.py"><img src="examples/media/quadrotor_flight.gif" alt="Skydio X2 quadrotor takes off and flies over a forest clearing" width="100%"></a><br>Skydio X2 quadrotor</td>
    <td width="33%"><a href="examples/underwater_rov.py"><img src="examples/media/underwater_rov.gif" alt="Underwater ROV with headlights, seaweed, and a live front camera view" width="100%"></a><br>Underwater ROV</td>
    <td width="33%"><a href="examples/adhesion_twist.py"><img src="examples/media/adhesion_twist.gif" alt="Adhesive cubes twisted apart" width="100%"></a><br>Adhesive twist</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/physics/models/plastic/wire.xml"><img src="examples/media/plastic_wire.gif" alt="One-dimensional wires retain bends under falling loads" width="100%"></a><br>1D: plastic wire</td>
    <td width="33%"><a href="examples/physics/models/plastic/paper.xml"><img src="examples/media/plastic_paper.gif" alt="Two-dimensional paper and cloth pulled through rings" width="100%"></a><br>2D: plastic paper</td>
    <td width="33%"><a href="examples/physics/models/plastic/clay.xml"><img src="examples/media/plastic_clay.gif" alt="Three-dimensional clay stamped by a press" width="100%"></a><br>3D: plastic clay</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/physics/models/plastic/roller.xml"><img src="examples/media/plastic_roller.gif" alt="Roller stamps a plastic slab" width="100%"></a><br>Plastic roller</td>
    <td width="33%"><a href="examples/fracture_adhesion.py"><img src="examples/media/fracture_adhesion.gif" alt="Wrecking ball breaks through a wall" width="100%"></a><br>Breaking wall</td>
    <td width="33%"><a href="examples/breakable_bonds.py"><img src="examples/media/breakable_bonds.gif" alt="Ball breaks a beam joined by welds" width="100%"></a><br>Breakable bonds</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/admittance_controller_gui.py"><img src="examples/media/admittance_controller_gui.gif" alt="UR arm responding to contact with force and position graphs" width="100%"></a><br>Admittance controller</td>
    <td width="33%"><a href="examples/gelsight_demo.py"><img src="examples/media/gelsight_demo.gif" alt="A sphere indents a GelSight-style sensor, alongside its tactile image" width="100%"></a><br>GelSight tactile sensor</td>
    <td width="33%"><a href="examples/liquid_2d.py"><img src="examples/media/liquid_2d.gif" alt="2D liquid particles flow through a tank around a movable paddle" width="100%"></a><br>2D liquid</td>
  </tr>
  <tr>
    <td width="33%"><a href="examples/physics/models/connectors/rj45.xml"><img src="examples/media/rj45.gif" alt="Ethernet plug inserts into an RJ45 jack and releases" width="100%"></a><br>RJ45 Ethernet connector</td>
    <td width="33%"><a href="examples/physics/models/connectors/osfp.xml"><img src="examples/media/osfp.gif" alt="OSFP network transceiver inserts into a switch cage and releases" width="100%"></a><br>OSFP network transceiver</td>
    <td width="33%"><a href="examples/forearm_indentation.py"><img src="examples/media/forearm_indentation.gif" alt="Layered forearm cutaway indented at two sites, with measured force graphs" width="100%"></a><br>Forearm indentation</td>
  </tr>
  <tr><th colspan="3">More simulations (no GIF preview yet)</th></tr>
  <tr>
    <td><a href="examples/physics/models/plastic/foil.xml">Plastic foil</a></td>
    <td><a href="examples/physics/models/plastic/torsion.xml">Plastic torsion</a></td>
    <td><a href="examples/physics/models/speculative/newton.xml">Speculative Newton cradle</a></td>
  </tr>
  <tr>
    <td><a href="examples/physics/models/speculative/chain.xml">Speculative chain</a></td>
    <td><a href="examples/physics/models/speculative/flipper.xml">Speculative flipper</a></td>
    <td><a href="examples/batch_simulation.py">Batch simulation</a></td>
  </tr>
  <tr>
    <td><a href="examples/camera_capture.py">Camera capture</a></td>
    <td><a href="examples/cartesian_planning.py">Cartesian planning</a></td>
    <td><a href="examples/dlo-insert.py">Cable insertion</a></td>
  </tr>
  <tr>
    <td><a href="examples/dlo_knot.py">Cable knot</a></td>
    <td><a href="examples/dlo_tie_overhand.py">Overhand knot</a></td>
    <td><a href="examples/earth_digger.py">Earth digger</a></td>
  </tr>
  <tr>
    <td><a href="examples/heterogeneous_cube.py">Heterogeneous cube</a></td>
    <td><a href="examples/heterogeneous_cylinder.py">Heterogeneous cylinder</a></td>
    <td></td>
  </tr>
  <tr>
    <td><a href="examples/bunny_press.py">Bunny press</a></td>
    <td><a href="examples/mk_flex.py">Flex models</a></td>
    <td><a href="examples/mocap_rod_wall_force_plot.py">Rod wall force</a></td>
  </tr>
  <tr>
    <td><a href="examples/mocap_sensor.py">Mocap sensor</a></td>
    <td><a href="examples/mocap_sensor_api.py">Load cell API</a></td>
    <td><a href="examples/mocap_sensor_dlo.py">Cable load cell</a></td>
  </tr>
  <tr>
    <td><a href="examples/modelling.py">Robot and deformables</a></td>
    <td><a href="examples/preview_dc_motor.py">DC motor</a></td>
    <td><a href="examples/preview_delays.py">Sensor and actuator delays</a></td>
  </tr>
  <tr>
    <td><a href="examples/preview_elastic_mechanism.py">Elastic mechanism</a></td>
    <td><a href="examples/preview_rangefinder.py">Rangefinder</a></td>
    <td><a href="examples/robot.py">Robot wrapper</a></td>
  </tr>
  <tr>
    <td><a href="examples/robotis_hand_ik.py">Robotis hand IK</a></td>
    <td><a href="examples/robotis_hand_jar.py">Robotis hand jar</a></td>
    <td><a href="examples/rod_twist.py">Rod twist</a></td>
  </tr>
  <tr>
    <td><a href="examples/shadow_hand_ik.py">Shadow Hand IK</a></td>
    <td><a href="examples/shadow_hand_jar.py">Shadow Hand jar</a></td>
    <td><a href="examples/shadow_hand_tactile.py">Shadow Hand tactile</a></td>
  </tr>
  <tr>
    <td><a href="examples/sim.py">UR5e scene</a></td>
    <td><a href="examples/ur10e_dmp_cartesian.py">UR10e DMP</a></td>
    <td><a href="examples/ur10e_force_torque.py">UR10e tool sensor</a></td>
  </tr>
  <tr>
    <td><a href="examples/viser.py">G1 browser viewer</a></td>
    <td></td>
    <td></td>
  </tr>
</table>

[Usage](examples/GUIDE.md) · [Sources](examples/physics/models/UPSTREAM.md)

## Installation

Requires **MuJoCo 4.x** and **Python 3.11+**. This repository selects Python 3.12.
Install [Git LFS](https://git-lfs.com/) and [uv](https://docs.astral.sh/uv/),
then run from the repository root:

```bash
git lfs install
git lfs pull
uv sync --locked
uv run python examples/heterogeneous_cube.py
```

`uv run` uses the project's virtual environment and the local editable package.
For a simulation without a viewer, add `--headless`.
See the [MuJoCo guide](https://mujoco.readthedocs.io/) for graphics runtime requirements.

## Start exploring

```bash
uv run python examples/cloth_and_bag.py drape
uv run python examples/physics_gallery.py --list
uv run python examples/rod_twist.py
```

Follow the [Python quick start](docs/quickstart/README.md) to build your own scene,
or browse the [example guide](examples/GUIDE.md) for robot manipulation, tactile
sensing, plastic deformation, and speculative contacts.

Upgrading an existing project? See the [migration guide](docs/migration/README.md).
Testing and IDE setup are covered in the [development guide](docs/development/README.md).
