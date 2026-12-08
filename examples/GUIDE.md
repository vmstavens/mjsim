# Running the MuJoCo examples

Start with the **physics gallery** for self-contained physical systems. The gallery
only imports MuJoCo and NumPy, uses bundled XML assets, and works offline. The
remaining examples cover robotics, sensing, planning, and experimental modelling.
Existing script paths are retained so commands and external links keep working.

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
| `gears` | 4.0.0+ |
| `nut_bolt` | 4.0.0+ |
| `treadmill` | 4.0.0+ |
| `twisty_cube` | 4.0.0+ |

All bundled gallery models are pinned to MuJoCo 4.0.0. Assets are bundled for
offline use. Sources and Apache 2.0 licensing are in
[UPSTREAM.md](physics/models/UPSTREAM.md).

Use `--manual` for viewer actuator controls, `--original-colors` to compare the
upstream appearance, and `--headless --duration 5` for a simulation-only rollout.
Close the native viewer to exit. Double-click and Ctrl-drag to perturb a body.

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

Space reverses all moving surfaces, P stops/starts them, and Backspace resets all
bags. The preview is a 16-second rollout. The upstream model is bundled and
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
tip-camera inset. Regenerate it with:

```bash
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py bronchoscope --fps 10
```

The gripper uses `robot_descriptions` and may download its model on first use.

The drape preview uses ordinary frictional solver contacts, with elastic stiffness
handled by the `discrete` integrator. Passive flex contacts are frictionless and
will not hold sheets on a fixed sphere. Run either embedded scene directly:

```bash
uv run python examples/mj_xml.py drape
uv run python examples/mj_xml.py bags --headless --duration 0.1
```

The legacy `mj_tendon_finger.py` filename now reports its actual bunny-press
scene; use the viewer's `press` actuator slider. The numerical DMP example
integrates at 2 ms independently of its demonstration sampling interval.


## More physical systems and deformables

| Script | Simulation | Notes |
| --- | --- | --- |
| `conveyor_belt.py` | Three feeder belts deliver six bags to a circular luggage carousel using native surface-velocity contact friction | MuJoCo 3.11+; Space reverses, P stops/starts surfaces, Backspace resets; `--headless`. |
| `particle_container.py` | Damped particles stirred by a moving paddle | `--headless`; `--particles` selects approximate count. |
| `mk_flex.py` | Rope, cloth, soft cube, custom mesh flex, and native elastic cable | `--headless`; uses the `make_flex` API and native rod elasticity (MuJoCo 4.x). |
| `velux_sealing.py` | Flexible sealing strip built from repeated mesh segments | `--headless`; bundled profile mesh. |
| `earth_digger.py` | Excavator linkage with slider-crank hydraulic transmissions | Native viewer. |
| `mj_tendon_finger.py` | Experimental deformable bunny under an actuated press | Native viewer; newer flex features. |
| `mj_xml.py` | Inline XML experiments for bags and draped deformables | Select `drape` (default) or `bags`; `--headless --duration 3`. |
| `modelling.py` | Robotiq gripper, bunny, cable, cloth, jello, and free ball | Downloads robot descriptions when uncached. |
| `deformable_assets.py` | Generate cable and cloth specs and export XML | Utility example. |
| `dlo-insert.py` | Cable insertion into a pipe | Viser browser viewer. |

## Robotics and control

Robot examples using `robot_descriptions` may download their model assets on first
run. Some advanced examples need newer MuJoCo APIs than the package minimum.

| Script | Demonstration |
| --- | --- |
| `sim.py` | Minimal UR5e and Robotiq gripper scene in a passive viewer. |
| `robot.py` | UR10e and gripper using the `mjsim.Robot` wrapper and keyboard callbacks. |
| `ur5e_control.py` | Despite its filename, a UR10e tool force/torque sensor scene with optional gripper and poking finger. |
| `mocap_gripper_control.py` | Actuated gripper base picks up, lifts, and rotates a box. Starts with manual controls; `--auto` or `--headless` runs the sequence. |
| `admittance_controller_gui.py` | UR admittance controller with a contact pusher and interactive controls; see [the controller report](report.md). |
| `admittance_controller.py` | Convenience entry point for the admittance demo. |
| `ur10e_dmp_cartesian.py` | Fit a Cartesian DMP to the bundled CSV demonstration and play it on a UR10e. |
| `controller_dmp.py` | Fit and sample a Cartesian/quaternion DMP without running a simulation. |
| `cartesian_planning.py` | UR10e Cartesian path playback around an obstacle. |
| `planner_rrt.py` | Minimal OMPL RRT-Connect in joint and task space. |
| `grasping_force_closure.py` | Toy grasp matrices and friction cones. |
| `ik_stub.py` | Minimal in-memory robot using the current Mink solver; no viewer or downloads. |

## Sensors and viewers

| Script | Demonstration |
| --- | --- |
| `camera_capture.py` | Fixed camera in a box scene; `C` displays a capture with OpenCV. |
| `gelsight_demo.py` | GelSight-style tactile sensor with a spherical indenter; `G` displays images. |
| `mocap_sensor.py` | Welded free-body load: compare site force sensor readings with constraint wrenches. |
| `mocap_sensor_api.py` | Box welded to a mocap load cell through a reusable force/torque helper; `--headless`. |
| `mocap_sensor_dlo.py` | Hanging cable welded to a mocap load cell with force and torque readings. |
| `mocap_rod_wall_force_plot.py` | Welded rod pushed into a wall, measuring and optionally plotting force; `--headless`. |
| `viser.py` | Unitree G1 scene served by `mjviser` at `http://localhost:8080`. |

`test.py` is a local scratch scene with UR10e, gripper, ball, and an optional
machine-specific Harting connector mesh. Start with a catalogued example above
for a reproducible demonstration.

## Overlap and palette review

The [complete example review](REVIEW.md) covers all scripts, their overlapping
purposes, and current palette coverage. The main cleanup candidates are the
near-duplicate `test.py` / `robot.py` pair, the convenience admittance wrapper,
and shared load-cell helpers spread across the force demos. The DMP, planning,
and deformable examples also have related themes, but demonstrate distinct APIs
or physical systems.

All displayed scenes and exported deformable assets now use the shared palette.
The four numerical-only examples have no geometry to theme. The review records
marker roles and the intentional distinction between scene styling and diagnostic
sensor responses.

## Outdoor mobile rover

Run `uv run python examples/outdoor_rover.py` to watch the rover follow a
circular dirt track. The viewer shows the forward camera and a live top-down
lidar scan: the green arrow points forward, cyan dots are returns, and the
outer ring is 8 m. The controller uses ground-truth pose to follow the track;
it is not a navigation or obstacle-avoidance system.

Add `--manual` to drive using the four wheel velocity sliders in MuJoCo's
**Actuation** panel. Set the same speed on all four wheels to drive forward;
different left and right speeds turn the rover. For a non-graphical run, use
`--headless --duration 10`.

`OutdoorRover.read_sensors()` returns ideal IMU-frame velocity, angular velocity
and specific force, wheel encoder angles and velocities, world-frame ground-truth
pose, and a planar 180-ray lidar scan. Angles are in radians; missing lidar hits
are infinity and the maximum range is 8 m. `camera_image(renderer)` supplies RGB
images from a caller-owned MuJoCo renderer. A procedural MuJoCo height field
provides a continuous contact surface with three sections of increasing
roughness: easy, moderate, and rough. Starting at the rover and travelling in
the automatic direction, green, yellow, and red markers indicate the sections;
the viewer also reports the current section. The height field blends smoothly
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

Run `uv run python examples/surface_boat.py` to follow the boat around the
buoys. Two site thrusters move the hull, and four sample points apply
approximate buoyancy and righting forces based on immersion, with a simple
drag law. A prescribed travelling wave changes both the sampled water height
and the visual surface; it ramps in over three seconds. Use `--calm` to disable
it. The wave is an approximation, without simulated fluid flow, wake, or two-way
coupling between the boat and water.

An ideal GPS at the antenna reports local position and speed over ground, while
an ideal IMU reports attitude, angular rate and specific force. Heading is
clockwise from north, with world +X east and +Y north. The viewer plots roll and
pitch, and GPS antenna height relative to its calm starting height alongside
the local prescribed wave height. Use `--no-overlay` to hide the instruments and
plots, or `--headless --duration 10` for a simulation-only run. These are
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

- **Quadrotor:** four body-mounted site actuators apply upward thrust and
  reaction torque. A position and attitude controller mixes the rotor forces.
  The separately animated blades do not calculate aerodynamic lift.
- **Underwater ROV:** six ideal body-frame wrench inputs drive the vehicle
  through a uniform water-like medium with native MuJoCo drag. Gravity
  compensation approximates neutral buoyancy while fully submerged. The
  spinning propellers are visual; the example does not model propeller flow.
Regenerate the README previews with:

```bash
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py quadrotor_flight underwater_rov surface_boat --duration 10 --fps 10
```
