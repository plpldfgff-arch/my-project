"""Character-to-object contact, solved by measurement instead of assumption.

The old office film failed because a hand was *assumed* to be on a keyboard: the
skeleton was posed, nobody measured the mesh against the prop, and the hand ended
up inside the computer. This module closes that loop:

1. aim the wrist above the surface the character wants to touch,
2. pose the rig, measure every hand joint against the prop's real geometry,
3. move the wrist target by the measured gap and pose again,
4. report the residual, so the test can assert it instead of trusting it.

The prop geometry is an oriented box; ``Prop.distance_to`` is signed, so a
negative number means a joint is inside the object and must be reported.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .studio_scene import Prop


@dataclass
class ContactReport:
    side: str
    prop: str
    time: float
    iterations: int
    wrist_error: float       # meters between the wrist and the requested point
    tip_gap: float           # signed distance of the nearest fingertip to the surface
    deepest: float           # signed distance of the deepest hand joint (neg = inside)
    reachable: bool
    frame: object = None

    def as_dict(self) -> dict:
        return {'side': self.side, 'prop': self.prop, 'time': self.time,
                'iterations': self.iterations, 'wrist_error': self.wrist_error,
                'tip_gap': self.tip_gap, 'deepest': self.deepest,
                'reachable': self.reachable}


def _hand_points(rig, frame, side: str) -> dict[str, np.ndarray]:
    prefix = side.capitalize()
    return {name: point for name, point in rig.hand_points_world(frame).items()
            if name.startswith(prefix)}


def reach_surface(rig, time: float, prop: Prop, side: str = 'left',
                  clearance: float = 0.06, curl: float = 0.2,
                  iterations: int = 4, tolerance: float = 0.0015,
                  margin: float = 0.06) -> ContactReport:
    """Pose the hand ON a prop surface and report the measured contact."""
    if not isfinite(time) or time < 0:
        raise ValueError('time must be finite and nonnegative')
    if tolerance <= 0:
        raise ValueError('tolerance must be positive')
    base = rig.evaluate(time)
    shoulder = np.asarray(base.joints[side.capitalize() + 'Arm'], dtype=float)
    surface = prop.near_point(tuple(shoulder), margin=margin)
    height = surface[2] + clearance
    tip_gap = 0.0
    deepest = 0.0
    wrist_error = 0.0
    reachable = False
    frame = base
    used = 0
    for used in range(1, max(1, iterations) + 1):
        target = (surface[0], surface[1], height)
        frame = rig.evaluate(time, hand_targets={side: target}, finger_curl={side: curl})
        result = frame.upper['hand_' + side]
        wrist_error = float(result['error'])
        reachable = bool(result['reachable'])
        points = _hand_points(rig, frame, side)
        tips = {name: point for name, point in points.items() if name.endswith('3')}
        if not tips:
            break
        tip_gap = min(prop.distance_to(point) for point in tips.values())
        deepest = min(prop.distance_to(point) for point in points.values())
        if abs(tip_gap) <= tolerance or not reachable:
            break
        # ``tip_gap`` is positive when the pad is above the surface and negative
        # when it is inside the prop, so the wrist moves *against* it: that is
        # what makes the loop converge onto the surface from either side.
        height -= tip_gap
    return ContactReport(side, prop.name, float(time), used, wrist_error, tip_gap,
                         deepest, reachable, frame)


def contact_sweep(rig, times, prop: Prop, side: str = 'left', **kwargs
                  ) -> list[ContactReport]:
    """Contact reports for a range of times (including between-frame samples)."""
    reports = []
    for time in times:
        report = reach_surface(rig, float(time), prop, side=side, **kwargs)
        if report.reachable:
            reports.append(report)
    return reports


def body_clearance(rig, frame, prop: Prop) -> dict[str, float]:
    """Signed distance of every skeleton joint to the prop (neg = penetrating)."""
    return {name: prop.distance_to(np.asarray(point, dtype=float))
            for name, point in frame.joints.items()}
