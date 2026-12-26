# Running the MuJoCo examples

Try [system identification](../docs/sysid/README.md) for three synthetic experiments and three fits to a recorded cable insertion.

Start with the **physics gallery** for self-contained physical systems. The gallery
only imports MuJoCo and NumPy, uses bundled XML assets, and works offline. The
remaining examples cover robotics, sensing, planning, and experimental modelling.
Existing script paths are retained so commands and external links keep working.
The legacy names `mj_tendon_finger.py`, `ur5e_control.py`,
`mocap_gripper_control.py`, and `mj_xml.py` forward to `bunny_press.py`,
`ur10e_force_torque.py`, `robotiq_gripper_control.py`, and
`cloth_and_bag.py`, respectively. The GIF exporter keeps its existing
`mj_xml` and `mocap_gripper_control` preview names and output paths.

Scenes are built and modified with `mujoco.MjSpec` in Python. The gallery and
robot examples load their existing bundled or external MJCF assets with
`MjSpec.from_file`, then use specs for any scene changes.

Run these commands from the repository root with the project environment:

```bash
uv run python examples/physics_gallery.py --list
uv run python examples/physics_gallery.py newton_cradle
uv run python examples/physics_gallery.py jelly --headless --duration 5
```

The gallery itself resolves assets relative to its source file and can also run
from another working directory. Most older examples expect the repository root.
Native viewer examples need a desktop display; headless gallery runs need no OpenGL
context. On macOS, use `uv run mjpython` in place of `uv run python` for the passive viewer.

## Physics gallery

Run `physics_gallery.py <name>` or pass `--list` for the physical systems.

| Name | Required MuJoCo |
| --- | --- |
| `newton_cradle` | 4.0.0+ |
| `balloons` | 4.0.0+ |
| `slider_crank` | 4.0.0+ |
| `muscle_arm` | 4.0.0+ |
| `adhesion` | 4.0.0+ |
| `hammock` | 4.0.0+ |
| `jelly` | 4.0.0+ |
| `car` | 4.0.0+ |
| `dominos` | 4.0.0+ |
| `flag` | 4.0.0+ |
| `trampoline` | 4.0.0+ |
| `soft_gripper` | 4.0.0+ |
| `pulley` | 4.0.0+ |
| `basket` | 4.0.0+ |
| `coil` | 4.0.0+ |
| `rj45` | 4.2.0+ |
| `osfp` | 4.2.0+ |
| `gears` | 4.0.0+ |
| `nut_bolt` | 4.0.0+ |
| `treadmill` | 4.0.0+ |
| `twisty_cube` | 4.0.0+ |

The original gallery models are pinned to MuJoCo 4.0.0; the connector models
are pinned to 4.2.0. Assets are bundled for
offline use. Sources and Apache 2.0 licensing are in
[UPSTREAM.md](physics/models/UPSTREAM.md).

Use `--manual` for viewer actuator controls, `--original-colors` to compare the
upstream appearance, and `--headless --duration 5` for a simulation-only rollout.
Close the native viewer to exit. Double-click and Ctrl-drag to perturb a body.

Both connector examples include a flexible, gravity-loaded cable segment clamped
to the moving plug. The free tail can bend and contact the table; it is a short
section of cable, not a complete cable assembly. The GIFs include a close-up of
the latch, while the viewer camera shows the cable and connector together.

| Model | Cable section | Diameter | Mass per metre | Effective Young's / shear modulus |
| --- | --- | --- | --- | --- |
| `rj45` | 120 mm | 6.2 mm | 0.040 kg/m | 10 MPa / 3 MPa |
| `osfp` | 180 mm | 9.5 mm | 0.100 kg/m (estimated) | 8 MPa / 2.4 MPa |

The Cat 6 diameter and mass per metre are from [Belden 7834A](https://catalog.belden.com/techdata/EN/7834A_techdata.pdf);
the 800G twinax diameter is a representative 30 AWG, 16-pair cable from
[Siemon's 800G OSFP datasheet](https://files.siemon.com/en/specsheet/siemon-passive-and-active-copper-cables-800g-pam4-osfp-straight-throughs-and-breakouts_spec-sheet.pdf).
The elastic moduli and OSFP mass are **unmeasured estimates**, not manufacturer
specifications. Each cable is an inextensible circular elastic rod: the above
moduli correspond to approximate bending rigidities of 0.00073 and 0.0032 N·m²,
respectively. Real cable stiffness depends on construction, bending history and
inter-wire friction, so measure the actual cable before using these values for
quantitative force predictions. A minimum bend radius does not determine bending
stiffness, and these models do not enforce a minimum bend radius.

The cable uses ordinary flex contact with the floor, while the connector latches
retain the upstream IPC contact. The two vertices nearest the plug are clamped
to it. Gravity is enabled for the tails; the connector fixture is gravity
compensated and its vertical support stiffened to keep the mating parts aligned.
Cable contact with the connector housing is excluded, and the short initial
straight cable is allowed to settle under gravity.

`rj45` shows an Ethernet plug with a flexible clip; `osfp` shows an OSFP-800G
transceiver, a high-speed network module that slots into a switch cage. Their
automated six-second sequence inserts the connector, holds it, actuates the
release, and withdraws it. The upstream models use interpolated flexible
latches and IPC contact with simplified, slide-only fixtures; they are mechanical
demonstrations, not simulations of electrical signals or complete cables. Use
`--manual` and the viewer actuator sliders to operate insertion and release.

## MuJoCo 4 features

```bash
uv run python examples/rod_twist.py
uv run python examples/rod_twist.py --headless
uv run python examples/batch_simulation.py --nsim 64 --steps 500 --threads 4
uv run python examples/physics_gallery.py plastic_wire --original-colors
uv run python examples/physics_gallery.py speculative_newton --headless --duration 2
```

`rod_twist.py` builds a clamped native rod, drives its terminal material-frame
hinge, and demonstrates exact state replay including `mjData.plastic`. The
headless mode asserts that the restored trajectory matches. `batch_simulation.py`
uses `mujoco.batch.Batch`, named joint views, and a thread pool to run independent
simulations; it compares each result to a scalar MuJoCo loop.

| Gallery entry | Feature to inspect |
| --- | --- |
| `plastic_wire` | Joint and tendon `springyield` shifts the spring reference permanently |
| `plastic_paper` | Bending yield preserves folds in an inextensible shell |
| `plastic_foil` | Separate stretching and bending yield thresholds leave impact dents |
| `plastic_clay` | Volumetric plastic strain keeps a stamped cross impression |
| `plastic_roller` | Interpolated flex cells retain roller impressions |
| `plastic_torsion` | Plastic torsion remains after the drive slips free |
| `speculative_newton` | Thin-plate impacts at a 4 ms timestep |
| `speculative_chain` | Fast interlocking links retain contact |
| `speculative_flipper` | Rotational collision sweeps at a 10 ms timestep |

Plastic comparisons use pale elastic references and orange deformable objects;
use `--original-colors` for the upstream materials. All entries accept `--headless --duration 2`. The clay
and shell examples have thousands of degrees of freedom and can run slower than
real time. To compare conventional contacts, remove the speculative enable bit
from a loaded model before stepping:

```python
model.opt.enableflags &= ~mujoco.mjtEnableBit.mjENBL_SPECULATIVE
```

New scenes can enable the feature with `empty_scene(speculative=True)`.
See the [package migration notes](../docs/migration/README.md) and
[official release notes](https://mujoco.readthedocs.io/en/4.0.0/changelog.html).

## Rendering the GIF grid

```bash
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py --fps 10
```

Pass names to render a subset, for example `car dominos gears`. Each model has a
preview duration; `--duration` overrides it. Pillow is only needed for GIF export.
The renderer uses the same model loader, inputs, palette, and cameras as the
interactive gallery. It stops on runtime warnings or non-finite states.
The older gripper example may download its robot description on first use.

## Experimental Ethernet cable grasp

```bash
uv run python examples/ethernet_mocap_grasp.py
uv run python examples/ethernet_mocap_grasp.py --manual
uv run python examples/ethernet_mocap_grasp.py --headless
```

The orange marker is a mocap body welded to a movable cable vertex, 30 mm behind
the plug's boot. The automatic sequence pushes the cable into the jack, then
releases the weld. In manual mode, use A/D to move the grasp along the cable,
W/S to move it vertically, G to release it, and R to reset and reattach it.
The mocap marker is an idealized grasp: it has no physical fingers, contact-based
grip, or force limit. The upstream slide fixture keeps the plug aligned with the
jack. The existing Cat 6 tail and flexible latch are reused; the separate thumb
plunger and the direct plug insertion actuator are removed. A seated plug after
release alone is not a measurement of latch retention strength.

## Bronchoscope tendon friction

[`bronchoscope.py`](bronchoscope.py) uses four tendons routed from the handle, through the shaft, to
the steering tip. MuJoCo 4.2's capstan friction reduces transmitted tension
as the tendon slides through a bent shaft; the actuator slider specifies the
handle-side pull in newtons. The tip's orange section still bends under the
transmitted pull. Choose the tip camera in the viewer for the camera view.

```bash
# Repeatable, airway-free straight versus curved comparison (no viewer).
uv run python examples/bronchoscope_friction.py --compare

# Inspect a 90-degree curved test shaft, with tendons visible through its shell.
uv run python examples/bronchoscope_friction.py --bench --bend-degrees 90 --show-routing

# Airway, manual actuator sliders and airway contact.
uv run python examples/bronchoscope.py
```

Use the Actuation panel to pull `pull_xp`, `pull_xm`, `pull_yp`, and `pull_ym`;
`base_height` and `base_rotation` control insertion and rotation. `--friction 0`
is a frictionless comparison, and `--friction 1` is the illustrative default.
For a scripted bench check, add `--headless --pull 0.5 --duration 3` to
`bronchoscope_friction.py` (pull is in N).
The comparison ramps a 0.5 N pull over one second and holds it for two; reported
tip angles are relative to the local shaft end, not the world. The bench's
`--bend-degrees` is a stress-free, distributed rest curve, not a reconstruction
of an airway-induced bend. Without `--bench`, the shaft starts straight and
can bend under forces and airway contact.

This is an experimental mechanical approximation, not a calibrated device
model. Each tendon uses eight discrete frictional guides along the shaft, the
MuJoCo per-tendon limit, so tight or reversing curves between guides are not
fully resolved. The tip guides are frictionless; tendon stretch, sheath
clearance, and other instrument losses are not modeled. Friction depends on
the direction and history of motion, not only the current shaft angle. The
comparison isolates routing friction and does not predict clinical performance.
The longer tendon routing can excite slow shaft oscillations after a command is
released. The separate `bronchoscope_friction.py` entry point retains the
airway-free comparison and curved bench options.

## Bronchoscope video

Render a 32-second insertion with a gentle tendon bend and base rotation:

```bash
MUJOCO_GL=egl uv run python examples/render_bronchoscope_video.py
```

Requires `ffmpeg` on PATH and the airway assets retrieved with Git LFS. The
1280x720 MP4 shows a translucent outside view alongside the opaque, textured tip
camera. The scope advances 75 mm and turns about 37 degrees with wall collisions
enabled. The interactive bronchoscope viewer still starts in manual mode.

The video and a simulation statistics JSON are saved in the ignored `tmp/`
directory. Use `--output path/to/video.mp4` or `--fps 30` to change export settings.

## Carbon and flame palette

Every visual example and the XML asset exporter use
[physics/palette.py](physics/palette.py). Most geometry stays
neutral, with orange reserved for selected bodies, tendons, and deformables.

| Color | Hex | Simulation role |
| --- | --- | --- |
| Carbon | `#111214` | Sky and haze |
| Charcoal | `#191b1e` | Ground planes |
| Raised charcoal | `#22252a` | Sky gradient |
| Off-white | `#f2f2ee` | Moving neutral bodies |
| Cool gray | `#adb0b5` | Fixed structures and markers |
| Light orange | `#ff8045` | Tendons, skins, and slider-crank visualizations |
| Flame orange | `#ff6b2b` | Selected bodies and flex objects |
| Graphite | `#36393e` | Available secondary structural tone |

`apply_palette(model, accents=("pusher",))` styles a compiled model before a renderer
or viewer opens. It retains transparency and detaches upstream geometry materials
so textures cannot tint the palette. The palette only changes rendering fields;
physical properties and collision settings are unchanged. Off-white and orange
keep start/goal and actual/target distinct; the admittance target is also box-shaped.
Layered cloth, live plots, browser overlays, and exported XML use the same palette.
The tactile sensor retains its diagnostic RGB response as sensor data.

## Luggage conveyor and carousel


The conveyor follows the [requested reference video](https://www.youtube.com/watch?v=PdSdrqhSiZA):
three feeder belts, an incline, a circular carousel, guardrails, and six luggage shapes.
Bags move through native `surfacevel` contact friction, with no bag actuators.
This example needs **MuJoCo 3.11+** and keeps the carbon-and-flame palette.

```bash
uv run python examples/conveyor_belt.py
uv run python examples/conveyor_belt.py --headless --steps 10000
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py conveyor_belt --duration 16 --fps 10
```

The preview is a 16-second rollout; `reverse()` can change surface direction
from Python. The upstream model is bundled and
[attributed here](physics/models/UPSTREAM.md).


## README wordmark

The animated WebP wordmark uses the gears, soft gripper, and breaking wall GIFs. To regenerate
it, install Pillow and the Inter Black font, then run:

```bash
uv run --with pillow python examples/render_readme_banner.py --font /path/to/Inter-Black.otf
```

## Existing animated examples

The cloth and sealing previews run for three seconds, stirring for seven, and the
gripper for fourteen. These GIFs use 10 fps. Regenerate just these previews with:

```bash
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py mj_xml particle_container velux_sealing mocap_gripper_control --fps 10
```

The bronchoscope preview shows the full 28-second automatic insertion with a
gentle tendon pull toward the end and a tip-camera inset. Regenerate it with:

```bash
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py bronchoscope --fps 10
```

The gripper uses `robot_descriptions` and may download its model on first use.

The drape preview uses ordinary frictional solver contacts, with elastic stiffness
handled by the `discrete` integrator. Passive flex contacts are frictionless and
will not hold sheets on a fixed sphere. Run either scene directly:

```bash
uv run python examples/cloth_and_bag.py drape
uv run python examples/cloth_and_bag.py bags --headless --duration 0.1
```

`bunny_press.py` shows the elastic bunny and sliding indenter; use the viewer's
`press` actuator slider. The numerical DMP example
integrates at 2 ms independently of its demonstration sampling interval.


## More physical systems and deformables

| Script | Simulation | Notes |
| --- | --- | --- |
| `conveyor_belt.py` | Three feeder belts deliver six bags to a circular luggage carousel using native surface-velocity contact friction | MuJoCo 3.11+; `--headless`. |
| `particle_container.py` | Damped particles stirred by a moving paddle | `--headless`; `--particles` selects approximate count. |
| `liquid_2d.py` | 2D SPH dam break with a movable paddle | Viewer Actuation panel controls the paddle; `--headless --duration 6` measures a rollout. |
| `granular_islands.py` | Sand-like grains using MuJoCo contacts and constraint islands | `--show-islands`; `--shared`; `--benchmark --threads 4`. |
| `granular_tumbler.py` | Four closed containers rotate grains with different friction | `--show-islands`; `--manual`; `--headless --threads 4`. |
| `mk_flex.py` | Rope, cloth, soft cube, custom mesh flex, and native elastic cable | `--headless`; uses the `make_flex` API and native rod elasticity (MuJoCo 4.x). |
| `velux_sealing.py` | Flexible sealing strip built from repeated mesh segments | `--headless`; bundled profile mesh. |
| `earth_digger.py` | Excavator linkage with slider-crank hydraulic transmissions | Use the viewer Actuation panel to operate the slew, boom, stick, and bucket. |
| `bunny_press.py` | Experimental deformable bunny under an actuated press | Native viewer; newer flex features. |
| `cloth_and_bag.py` | MjSpec-built bag and draped deformables | Select `drape` (default) or `bags`; `--headless --duration 3`. |
| `modelling.py` | Robotiq gripper, bunny, cable, cloth, jello, and free ball | Downloads robot descriptions when uncached. |
| `deformable_assets.py` | Generate cable and cloth specs and export XML | Utility example. |
| `dlo-insert.py` | Cable insertion into a pipe | Viser browser viewer. |

The liquid example uses MuJoCo to integrate the particles and resolve their
contacts with the tank and paddle. A short Python calculation supplies 2D SPH
pressure and pairwise velocity-damping forces; particle-particle MuJoCo contacts
are disabled to avoid counting the interaction twice. It is a visual, weakly
compressible approximation, without surface tension or corrections for density
near walls and free surfaces. It is not calibrated for quantitative fluid forces.

```bash
uv run python examples/liquid_2d.py
uv run python examples/liquid_2d.py --headless --duration 6
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py liquid_2d --fps 20
```

The granular example uses native MuJoCo contacts and friction between grains.
Each sphere is restricted to a plane, so this is a 2D granular approximation,
not calibrated sand. The four compartments keep the main contact networks
separate; without dividers the grains can form one large connected island.
Colors selected with `--show-islands` represent MuJoCo's current constraint
islands, which can change as contacts appear and disappear.

```bash
uv run python examples/granular_islands.py --show-islands
uv run python examples/granular_islands.py --benchmark --threads 4
uv run python examples/granular_islands.py --benchmark --threads 4 --shared
```

The benchmark runs the same initial conditions with islands and MuJoCo worker
threads independently enabled and disabled. A zero-worker run has no thread
pool; the thread pool belongs to `MjData`. It reports wall time and measured
island sizes in degrees of freedom after a warmup. Timing depends on hardware
and contact topology: a single connected pile leaves less island-level work to
parallelize. See [MuJoCo's threading documentation](https://mujoco.readthedocs.io/en/4.0.0/programming/simulation.html#multi-threading).
In the liquid example, SPH forces are calculated in Python and do
not connect particles into MuJoCo constraint islands; MuJoCo's worker pool does
not parallelize that calculation.

The rotating granular comparison starts all four containers with the same
particles. From left to right, the sliding-friction coefficients for both the
grains and their container walls are 0.3, 0.5, 0.8 and 1.4. The independent
hinges can be controlled together by the automatic motion or separately through
the viewer's Actuation panel. These are friction differences, not viscosity;
the spheres remain a simplified 2D model of granular material.

```bash
uv run python examples/granular_tumbler.py --show-islands
uv run python examples/granular_tumbler.py --manual
uv run python examples/granular_tumbler.py --headless --threads 0 --no-islands
uv run python examples/granular_tumbler.py --headless --threads 0
uv run python examples/granular_tumbler.py --headless --threads 4
```

The headless commands time rollouts with the same starting conditions and
commands using different solver settings. Independent containers use distinct collision masks and can form
separate contact islands; grains in free flight can also form smaller islands.

## Forearm indentation

Run `uv run python examples/forearm_indentation.py` to see a simplified forearm
cross-section and two successive indentation sites. The live graphs show actual
probe contact force versus time and indentation depth; orange is above the
radius and pale is between the bones. Space pauses or resumes, and R replays.

For a reproducible run and exportable measurements:

```bash
uv run --with matplotlib python examples/forearm_indentation.py --headless --csv /tmp/forearm.csv --plot /tmp/forearm.png
```

Muscle, fat, and skin have different densities and elastic moduli; density sets
their mass and is not a measure of stiffness. The near-static comparison can
produce almost overlapping curves. The cut faces show the actual fixed mesh
cross-section, while the translucent exterior and rigid bones show the model
in 3D. It is an illustrative passive model, not an anatomical or clinical
prediction. See the [forearm notes](README.md)
for geometry, material sources, and limitations.

## Robotics and control

Robot examples using `robot_descriptions` may download their model assets on first
run. Some advanced examples need newer MuJoCo APIs than the package minimum.

| Script | Demonstration |
| --- | --- |
| `sim.py` | Minimal UR5e and Robotiq gripper scene in a passive viewer. |
| `robot.py` | UR10e and gripper using the `mjsim.Robot` wrapper and native viewer. |
| `ur10e_force_torque.py` | UR10e tool force/torque sensor scene with optional gripper and poking finger. |
| `robotiq_gripper_control.py` | Actuated gripper base picks up, lifts, and rotates a box. Starts with manual controls; `--auto` or `--headless` runs the sequence. |
| `admittance_controller_gui.py` | UR admittance with live mass, damping, stiffness, and force/position plots; see [the controller report](report.md). |
| `gelsight_demo.py` | GelSight-style virtual gel from camera depth, with a live tactile inset. |
| `ur10e_dmp_cartesian.py` | Fit a Cartesian DMP to the bundled CSV demonstration and play it on a UR10e. |
| `controller_dmp.py` | Fit and sample a Cartesian/quaternion DMP without running a simulation. |
| `cartesian_planning.py` | UR10e Cartesian path playback around an obstacle. |
| `planner_rrt.py` | Minimal OMPL RRT-Connect in joint and task space. |
| `grasping_force_closure.py` | Toy grasp matrices and friction cones. |
| `ik_stub.py` | Minimal in-memory robot using the current Mink solver; no viewer or downloads. |

## Sensors and viewers

| Script | Demonstration |
| --- | --- |
| `camera_capture.py` | Capture one RGB image from a fixed camera and save it under `tmp/`. |
| `gelsight_demo.py` | GelSight-style tactile image and a slider-controlled spherical indenter; `--headless` captures a fixed indentation. |
| `mocap_sensor.py` | Welded free-body load: compare site force sensor readings with constraint wrenches. |
| `mocap_sensor_api.py` | Box welded to a mocap load cell through a reusable force/torque helper; `--headless`. |
| `mocap_sensor_dlo.py` | Hanging cable welded to a mocap load cell with force and torque readings. |
| `mocap_rod_wall_force_plot.py` | Welded rod pushed into a wall, measuring and optionally plotting force; `--headless`. |
| `viser.py` | Unitree G1 scene served by `mjviser` at `http://localhost:8080`. |

## Overlap and palette review

The [complete example review](REVIEW.md) covers all scripts, their overlapping
purposes, and current palette coverage. Some examples share load-cell helpers across the force demos. The DMP, planning,
and deformable examples also have related themes, but demonstrate distinct APIs
or physical systems.

All displayed scenes and exported deformable assets now use the shared palette.
The four numerical-only examples have no geometry to theme. The review records
marker roles and the intentional distinction between scene styling and diagnostic
sensor responses.

## Outdoor mobile rover

Run `uv run python examples/outdoor_rover.py` and drive using the four wheel
velocity sliders in MuJoCo's **Actuation** panel. Set the same speed on all
four wheels to drive forward; different left and right speeds turn the rover.
Add `--auto` to follow the circular track using ground-truth pose; this is not
a navigation or obstacle-avoidance system. For a non-graphical run, use
`--headless --auto --duration 10`.

`OutdoorRover.read_sensors()` returns ideal IMU-frame velocity, angular velocity
and specific force, wheel encoder angles and velocities, world-frame ground-truth
pose, and a planar 180-ray lidar scan. Angles are in radians; missing lidar hits
are infinity and the maximum range is 8 m. `camera_image(renderer)` supplies RGB
images from a caller-owned MuJoCo renderer. A procedural MuJoCo height field
provides a continuous contact surface with three sections of increasing
roughness: easy, moderate, and rough. Starting at the rover and travelling in
the automatic direction, green, yellow, and red markers indicate the sections;
the sections can also be queried from Python. The height field blends smoothly
between them, including the return to easy at the start of the next lap. The
dirt road and gravel are visual overlays; the difficulty comes from the
physical terrain shape, not a change in friction. Grass, shrubs, flowers,
fallen branches, and a tree line surround the track. Tree trunks and larger
rocks are collidable;
the small decorative stones and plants are visual only and excluded from lidar.
The simulated sensors do not include noise or sensor timing.

Regenerate the sped-up, one-lap README preview with:

```bash
MUJOCO_GL=egl uv run --with pillow python examples/render_rover_gif.py
```

## Surface boat

Run `uv run python examples/surface_boat.py` and use the actuator sliders to
control the propellers. Add `--auto` to follow the route around the buoys. Two site thrusters move the hull, and four sample points apply
approximate buoyancy and righting forces based on immersion, with a simple
drag law. A prescribed travelling wave changes both the sampled water height
and the visual surface; it ramps in over three seconds. Use `--calm` to disable
it. The wave is an approximation, without simulated fluid flow, wake, or two-way
coupling between the boat and water.

An ideal GPS at the antenna reports local position and speed over ground, while
an ideal IMU reports attitude, angular rate and specific force. Heading is
clockwise from north, with world +X east and +Y north. Call `read_instruments()`
from Python to read these values. Use `--headless --auto --duration 10` for a
simulation-only run. These are
noise-free simulation measurements, not GPS latitude/longitude or a measurement
of depth below the hull.

## Feature previews

These small, self-contained previews are candidates for the README gallery. They
build their scenes with `MjSpec`. The viewer runs until closed; use
`--duration 15` to stop after 15 simulated seconds, or `--headless` for an
eight-second numerical smoke run.

```bash
uv run python examples/preview_rangefinder.py
uv run python examples/preview_elastic_mechanism.py
uv run python examples/preview_delays.py
uv run python examples/preview_dc_motor.py
```

- **Rangefinder:** a camera senses an orbiting ball and a box. A viewer
  inset shows the distance image and surface normals in world coordinates;
  black pixels are misses. The sensor also reports world-space hit points
  through `read_scan()`. The sensor casts 48 × 36 rays at 20 Hz.
- **Elastic mechanism:** two driven cantilevers have different stiffnesses.
  The orange beam is softer than the pale beam; both are attached to powered
  hinges. The live plot shows each tip’s bending relative to its base.
- **Delays:** the orange arm has 80 ms of position-sensor delay and 80 ms of
  actuator delay; the pale arm has neither. Both follow the same alternating
  target with the same controller. The live plot compares the target and
  both arm angles. Velocity feedback is undelayed in both.
- **DC motor:** the orange rotor uses a voltage-driven DC motor with inductance
  and back EMF; the pale rotor gets constant torque equal to the DC motor's
  stall torque. The drive reverses every 4 seconds. Live plots show both
  speeds and the DC winding current; the overlay also reports torque.

These preview scripts require MuJoCo 4.0 or later. The rangefinder overlay
requires a desktop. A fisheye comparison needs MuJoCo 4.1 and a supporting
renderer: in 4.1 the classic renderer ignores lens
distortion and a rangefinder cannot be attached to a fisheye camera.

The README compares 1D plastic wire (joint and tendon springs), 2D paper, and
3D clay. Regenerate the wire preview with:

```bash
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py plastic_wire --duration 6 --fps 10
```

See the [gallery candidates](GALLERY_CANDIDATES.md) for details and regeneration
commands for the other adhesive breakaway and permanent-deformation previews.


## Flying and underwater vehicles

```bash
uv run python examples/quadrotor_flight.py
uv run python examples/underwater_rov.py
```

Both start their automatic path immediately, follow the vehicle with the
camera, and run until the viewer is closed. Use `--headless --duration 10` for
a simulation-only run. They are illustrative models rather than calibrated
vehicles.

- **Quadrotor:** a Skydio X2 model from MuJoCo Menagerie takes off from a
  landing pad and follows a circular route over a forest clearing. Four
  body-mounted site actuators apply thrust and reaction torque; a simple
  position and attitude controller mixes them. The original textured model
  depicts propeller blur, without independently simulated blades. The trees,
  hills and rocks are visual scenery. Model source and license are in the
  [MuJoCo Menagerie’s Skydio X2 model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/skydio_x2),
  provided by Skydio under the Apache 2.0 license. `robot_descriptions`
  downloads and caches the model on the first run, which requires network access.
- **Underwater ROV:** six ideal body-frame wrench inputs drive the vehicle
  through a uniform water-like medium with native MuJoCo drag. Gravity
  compensation approximates neutral buoyancy while fully submerged. The
  spinning propellers are visual; the example does not model propeller flow.
  The blue backdrop, rocks and static seaweed suggest a deep-water setting;
  the decorative rocks and seaweed are non-colliding. Two ROV-mounted
  spotlights illuminate the scene. The gallery preview includes the front
  camera view.

Use `--camera front` or `--camera down` to start the viewer in an onboard
camera, or select `front_camera` or `down_camera` using the viewer's camera
menu. To render a camera from Python, start `PYTHONPATH=examples uv run python`
from the repository root and run:

```python
import mujoco as mj
from underwater_rov import build_model, reset, step

model = build_model()
data = reset(model)
step(model, data)
mj.mj_forward(model, data)  # refresh camera pose after stepping
with mj.Renderer(model, height=240, width=320) as renderer:
    renderer.update_scene(data, camera="front_camera")
    rgb = renderer.render().copy()
```

The ideal downward `data.sensor("altitude").data[0]` rangefinder reports the
distance in metres to the first surface below, including visible decorative
objects; a miss is `-1`. The lights are spotlights, with no simulation of
underwater light scattering or currents.

Regenerate the README previews with:

```bash
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py quadrotor_flight underwater_rov surface_boat --duration 10 --fps 10
```
