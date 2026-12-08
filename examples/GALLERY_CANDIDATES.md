# Gallery candidates

These simulations are candidates for the README rather than additions to it.
Click a preview to inspect its model or script, or run the commands below to
watch the simulations in the viewer.

<table>
  <tr>
    <td><a href="adhesion_twist.py"><img src="media/adhesion_twist.gif" alt="A clamped block of adhesive cubes twisted apart beside an unbonded comparison" width="280" height="210"></a></td>
    <td><a href="physics/models/plastic/paper.xml"><img src="media/plastic_paper.gif" alt="Cloth and paper pulled through rings" width="280" height="210"></a></td>
    <td><a href="physics/models/plastic/roller.xml"><img src="media/plastic_roller.gif" alt="Roller making dents in a plastic slab" width="280" height="210"></a></td>
  </tr>
  <tr>
    <td><b>Adhesive twist:</b> the orange block holds together under gravity, then breaks when twisted. The pale, unbonded cubes fall apart.</td>
    <td><b>Paper and cloth:</b> the paper retains folds; the elastic cloth opens again.</td>
    <td><b>Stamping roller:</b> the orange plastic slab keeps the dents; the pale elastic slab rebounds.</td>
  </tr>
  <tr>
    <td><a href="fracture_adhesion.py"><img src="media/fracture_adhesion.gif" alt="A wrecking ball breaks through a wall" width="280" height="210"></a></td>
    <td><a href="physics/models/plastic/clay.xml"><img src="media/plastic_clay.gif" alt="A press stamping clay" width="280" height="210"></a></td>
    <td></td>
  </tr>
  <tr>
    <td><b>Breakaway wall:</b> contact adhesion holds pre-cut blocks together until the wrecking ball hits.</td>
    <td><b>Clay press:</b> a spring-loaded die leaves a cross-shaped impression.</td>
    <td></td>
  </tr>
  <tr>
    <td><a href="breakable_bonds.py"><img src="media/breakable_bonds.gif" alt="A ball breaks a beam made of pre-cut pieces joined by welds" width="280" height="210"></a></td>
    <td></td><td></td>
  </tr>
  <tr>
    <td><b>Breakable bonds:</b> the impact overloads welds between pre-cut pieces; broken bonds stay broken.</td>
    <td></td><td></td>
  </tr>
</table>

```bash
uv run python examples/breakable_bonds.py
uv run python examples/adhesion_twist.py
uv run python examples/fracture_adhesion.py
uv run python examples/physics_gallery.py plastic_paper
uv run python examples/physics_gallery.py plastic_roller
uv run python examples/physics_gallery.py plastic_clay
```

Both breakaway examples use native per-contact adhesion, not an adhesion
actuator. Restart the example to replay; use `--adhesion 0` to disable adhesion, or
`--headless --duration 3` for a run without a viewer. The twist example compares
identical specimens side by side, with adhesion enabled only in the orange one.
Its end layers are rigidly attached to clamps and the middle pieces are free.

The weld example uses a different approach: Python disables each weld when its
three translational solver-force components exceed a threshold. Try
`--strength 100` to keep the beam together under the same impact, or
`--no-impact` to hold the ball above the beam. Broken welds stay disabled until
reset. This threshold is a demonstration heuristic; it ignores weld torque and
is not calibrated fracture physics.

The cubes and blocks are separate rigid bodies from the start: no mesh is cut,
and contact adhesion can re-form when pieces touch again. The plasticity
examples are bundled upstream MuJoCo 4 models; paper and clay have thousands
of degrees of freedom and may run slower than real time. No artificial motion
or simulation state was added to the recordings.

To regenerate the previews:

```bash
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py breakable_bonds --duration 2 --fps 20
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py adhesion_twist --duration 4 --fps 20
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py fracture_adhesion --duration 3 --fps 20
MUJOCO_GL=egl uv run --with pillow python examples/render_physics_gifs.py plastic_paper plastic_roller plastic_clay --duration 4 --fps 10
```
