"""Experimental bronchoscope with bend-dependent tendon friction.

Run with --compare for a repeatable straight/curved shaft comparison, or use
the native viewer's actuator sliders. The coefficient is illustrative, not
measured for a particular instrument. MuJoCo 4.2 or newer is required.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from bronchoscope import (
    DEFAULT_SHAFT_FRICTION,
    MAX_TENSION,
    BronchoscopeSim,
    default_airway,
    run_viewer,
)


def tip_angle(sim: BronchoscopeSim) -> float:
    """Signed X steering angle in degrees relative to the shaft's tip root."""
    root = sim.model.site("tip_root").id
    tip_body = sim.model.body("tip_7").id
    relative = sim.data.site_xmat[root].reshape(3, 3).T @ sim.data.xmat[
        tip_body
    ].reshape(3, 3)
    return float(np.degrees(np.arctan2(-relative[0, 2], relative[2, 2])))


def comparison(friction: float, tension: float) -> None:
    """Compare matched geometries, controls, and rollout times without an airway."""
    print("Shaft rest bend | friction coefficient | tip angle after 3 s")
    for bend in (0, 90):
        for coefficient in (0.0, friction):
            sim = BronchoscopeSim(
                None, shaft_friction=coefficient, shaft_bend=np.radians(bend)
            )
            # Ramp the force over one second, then hold for two seconds.
            for sample in range(300):
                sim.command(tensions=(tension * min(sample / 100, 1), 0, 0, 0))
                sim.step(10)
            print(
                f"{bend:>5} deg      | {coefficient:>8.3f}             | {tip_angle(sim):>7.2f} deg"
            )
    print("Angles are relative to the shaft tip, not to the world frame.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--friction",
        type=float,
        default=DEFAULT_SHAFT_FRICTION,
        help="dimensionless shaft guide friction coefficient (default: 1.0)",
    )
    parser.add_argument("--airway", type=Path, default=default_airway())
    parser.add_argument("--airway-scale", type=float, default=0.001)
    parser.add_argument(
        "--no-collision", action="store_true", help="disable airway wall contact"
    )
    parser.add_argument(
        "--show-collision",
        action="store_true",
        help="show the airway collision surface",
    )
    parser.add_argument(
        "--show-routing",
        action="store_true",
        help="make the scope translucent to show the tendon paths",
    )
    parser.add_argument(
        "--bench", action="store_true", help="remove the airway for an isolated test"
    )
    parser.add_argument(
        "--bend-degrees",
        type=float,
        default=0,
        help="stress-free shaft rest bend for the airway-free bench, from -180 to 180 degrees",
    )
    parser.add_argument(
        "--pull",
        type=float,
        default=None,
        help="initial +X handle tension in newtons (default: 0, or 0.5 with --compare)",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--duration", type=float, default=3, help="headless simulation time in seconds"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="compare straight and 90-degree shafts with zero and selected friction",
    )
    args = parser.parse_args()
    if not np.isfinite(args.friction) or args.friction < 0:
        parser.error("--friction must be finite and nonnegative")
    if not np.isfinite(args.bend_degrees) or abs(args.bend_degrees) > 180:
        parser.error("--bend-degrees must be finite and between -180 and 180")
    if args.bend_degrees and not args.bench:
        parser.error(
            "--bend-degrees requires --bench; the test shape is not fitted to the airway"
        )
    if args.pull is not None and (
        not np.isfinite(args.pull) or not 0 <= args.pull <= MAX_TENSION
    ):
        parser.error(f"--pull must be finite and between 0 and {MAX_TENSION}")
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive")
    if args.compare:
        comparison(args.friction, 0.5 if args.pull is None else args.pull)
        return

    sim = BronchoscopeSim(
        None if args.bench else args.airway,
        args.airway_scale,
        collisions=not args.no_collision,
        shaft_friction=args.friction,
        shaft_bend=np.radians(args.bend_degrees),
        show_routing=args.show_routing,
    )
    pull = 0.0 if args.pull is None else args.pull
    sim.command(tensions=(pull, 0, 0, 0))
    print(f"Shaft guide friction: {args.friction:g}; handle pull: {pull:g} N.")
    if args.headless:
        sim.step(int(np.ceil(args.duration / sim.model.opt.timestep)))
        print(
            f"Simulated {sim.data.time:.3f} s; relative X tip angle: {tip_angle(sim):.2f} deg; wall contacts/force/penetration: {sim.wall_contact_stats()}"
        )
    else:
        run_viewer(sim, show_collision=args.show_collision)


if __name__ == "__main__":
    main()
