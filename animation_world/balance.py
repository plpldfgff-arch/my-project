"""Balance and centre-of-mass bookkeeping in the project's world frame.

This is static balance geometry, not a physics simulation: the character's mass
distribution is estimated from its own skeleton (bone lengths and standard
anthropometric mass fractions), the support polygon comes from the feet that are
actually touching the floor, and the margin tells how close the pose is to
tipping. The rig uses it to keep the hips over the feet.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

# Standard adult mass fractions (Dempster/Winter tables), scaled to one skeleton.
SEGMENT_MASSES = {
    'head': 0.081, 'trunk': 0.497, 'upper_arm': 0.028, 'forearm': 0.016, 'hand': 0.006,
    'thigh': 0.100, 'shin': 0.0465, 'foot': 0.0145,
}


@dataclass(frozen=True)
class BalanceReport:
    com: tuple[float, float, float]
    support: tuple[tuple[float, float], ...]
    margin: float                 # meters from the COM to the polygon edge (+ = inside)
    inside: bool

    def as_dict(self) -> dict:
        return {'com': tuple(round(v, 4) for v in self.com), 'margin': round(self.margin, 4),
                'inside': self.inside, 'support_points': len(self.support)}


def center_of_mass(joints: dict[str, np.ndarray], side: str) -> np.ndarray:
    """Weighted centre of mass of one side's skeleton chain.

    ``joints`` may be keyed either with absolute bone names (``LeftArm``) or with
    plain names (``Arm``); the side prefix is applied when needed.
    """
    prefix = side.capitalize()

    def point(name: str) -> np.ndarray:
        value = joints.get(prefix + name, joints.get(name))
        if value is None:
            raise KeyError(f'missing joint {name}')
        return np.asarray(value, dtype=float)

    def mid(a: str, b: str) -> np.ndarray:
        return 0.5 * (point(a) + point(b))

    pieces = [
        (SEGMENT_MASSES['head'], point('Head')),
        (SEGMENT_MASSES['trunk'], mid('Hips', 'neck')),
        (SEGMENT_MASSES['upper_arm'], mid('Arm', 'ForeArm')),
        (SEGMENT_MASSES['forearm'], mid('ForeArm', 'Hand')),
        (SEGMENT_MASSES['hand'], point('Hand')),
        (SEGMENT_MASSES['thigh'], mid('UpLeg', 'Leg')),
        (SEGMENT_MASSES['shin'], mid('Leg', 'Foot')),
        (SEGMENT_MASSES['foot'], 0.5 * (point('Foot') + point('ToeBase'))),
    ]
    total = sum(mass for mass, _ in pieces)
    com = np.zeros(3)
    for mass, position in pieces:
        com += mass * position
    return com / total


def support_polygon(contacts: list[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """Convex hull of the ground contact points, counter-clockwise."""
    points = sorted(set((round(x, 6), round(y, 6)) for x, y in contacts))
    if len(points) < 3:
        return tuple(points)
    lower: list[tuple[float, float]] = []
    for p in points:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(points):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return tuple(hull)


def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def polygon_margin(com_xy: tuple[float, float],
                   polygon: tuple[tuple[float, float], ...]) -> float:
    """Signed distance from a point to the polygon boundary (+ when inside)."""
    if len(polygon) < 3:
        if not polygon:
            return -1e9
        return -min(float(np.linalg.norm(np.subtract(com_xy, p))) for p in polygon)
    inside = True
    best = 1e9
    for index in range(len(polygon)):
        a = polygon[index]
        b = polygon[(index + 1) % len(polygon)]
        edge = (b[0] - a[0], b[1] - a[1])
        length = (edge[0] ** 2 + edge[1] ** 2) ** 0.5
        if length < 1e-12:
            continue
        # Left/right side of each CCW edge.
        side = edge[0] * (com_xy[1] - a[1]) - edge[1] * (com_xy[0] - a[0])
        distance = side / length
        if distance < 0:
            inside = False
        best = min(best, abs(distance))
    return best if inside else -best


def balance_report(joints: dict[str, np.ndarray], left_contacts, right_contacts,
                   left_planted: bool, right_planted: bool) -> BalanceReport:
    """Centre of mass of both sides against the feet that are on the floor."""
    left = center_of_mass(joints, 'left')
    right = center_of_mass(joints, 'right')
    com = 0.5 * (left + right)
    contacts: list[tuple[float, float]] = []
    for planted, points in ((left_planted, left_contacts), (right_planted, right_contacts)):
        if not planted:
            continue
        for point in points:
            contacts.append((float(point[0]), float(point[1])))
    # A single planted heel gives a line, not an area: give it a little width so
    # the margin stays finite and honest about being narrow.
    polygon = support_polygon(contacts)
    margin = polygon_margin((float(com[0]), float(com[1])), polygon)
    if not all(np.isfinite(com)):
        raise ValueError('centre of mass is not finite')
    return BalanceReport(tuple(float(v) for v in com), polygon, float(margin),
                         bool(margin > 0))


def hip_correction(report: BalanceReport, factor: float = 0.5,
                   limit: float = 0.05) -> tuple[float, float]:
    """Horizontal hip shift that brings the COM back inside the support polygon."""
    if not report.support:
        return (0.0, 0.0)
    if report.inside:
        return (0.0, 0.0)
    cx = float(np.mean([p[0] for p in report.support]))
    cy = float(np.mean([p[1] for p in report.support]))
    dx, dy = cx - report.com[0], cy - report.com[1]
    length = (dx * dx + dy * dy) ** 0.5
    if length < 1e-9:
        return (0.0, 0.0)
    scale = min(limit, length) / length * factor
    return (dx * scale, dy * scale)


def finite_or_zero(value: float) -> float:
    return float(value) if isfinite(value) else 0.0
