"""Short, flexible tails attached to the upstream connector mechanisms.

Stiffness values are effective estimates, not measured cable specifications.
See the examples guide for dimensions, assumptions, and source data.
"""

from dataclasses import dataclass

import mujoco as mj


@dataclass(frozen=True)
class Cable:
    body: str
    old_material: str
    anchor: tuple[float, float, float]
    length: float
    radius: float
    linear_density: float
    young: float
    shear: float


CABLES = {
    # Cat 6: 6.2 mm diameter and 0.040 kg/m (Belden 7834A).
    "rj45": Cable(
        "pusher", "boot_blue", (-0.035, 0, 0.0033), 0.12, 0.0031, 0.040, 1e7, 3e6
    ),
    # Representative 30 AWG, 16-pair 800G twinax, 9.5 mm OD (Siemon).
    # The mass per metre and the elastic moduli are engineering estimates.
    "osfp": Cable(
        "carrier", "boot_black", (-0.031, 0, -0.0036), 0.18, 0.00475, 0.100, 8e6, 2.4e6
    ),
}


def add_connector_cable(spec: mj.MjSpec, name: str) -> None:
    """Replace the decorative rigid stub with a clamped, inextensible 1D rod."""
    cable = CABLES[name]
    body = spec.body(cable.body)
    # Keep the molded boot; remove only the old decorative cable cylinder.
    stubs = [
        geom
        for geom in body.geoms
        if geom.material == cable.old_material
        and geom.type == mj.mjtGeom.mjGEOM_CYLINDER
    ]
    if len(stubs) != 1:
        raise ValueError(f"Expected one rigid cable stub for {name}, got {len(stubs)}")
    spec.delete(stubs[0])

    # Gravity lets the free tail sag onto the fixture's table. Collision bits
    # admit the floor but exclude the plug, latches, and their own boot.
    spec.option.gravity[:] = [0, 0, -9.81]
    # Upstream models assume gravity-free sliding fixtures. Compensate their
    # weight so gravity acts on the cable without pulling the plug out of line.
    body.gravcomp = 1
    spec.body("thumb" if name == "rj45" else "pull_tab").gravcomp = 1
    # Support the small weight of the attached tail while retaining a little
    # vertical compliance in the upstream insertion fixture.
    spec.joint("shift_z").stiffness[0] = 1500
    spec.joint("shift_z").damping[0] = 4
    spec.geom("ground").conaffinity |= 8
    count = 13
    rod = body.make_flex(
        name="cable",
        type="grid",
        dim=1,
        count=[count, 1, 1],
        spacing=[cable.length / (count - 1), 0.01, 0.01],
        pos=[cable.anchor[0] - cable.length / 2, cable.anchor[1], cable.anchor[2]],
        radius=cable.radius,
        mass=cable.linear_density * cable.length,
        equality=1,
    )
    rod.young = cable.young
    rod.shear = cable.shear
    rod.damping = 0.002
    rod.contype, rod.conaffinity = 8, 0
    # IPC does not allow free rod vertices under a moving parent. Standard
    # flex contacts can coexist with the connector's IPC latches in 4.2.
    rod.ipc = False
    rod.selfcollide = mj.mjtFlexSelf.mjFLEXSELF_NONE
    rod.friction[:] = [0.4, 0.005, 0.0001]
    for equality in spec.equalities:
        if equality.type == mj.mjtEq.mjEQ_FLEX and equality.name1 == "cable":
            equality.solref[:] = [0.006, 1]
            equality.solimp[:3] = [0.95, 0.99, 0.001]
    # The last two grid vertices sit on the moving connector, clamping the
    # first edge and matching the boot's tangent. Remaining vertices are free.
    for vertex in (count - 2, count - 1):
        for joint in list(spec.body(f"cable_{vertex}").joints):
            spec.delete(joint)
