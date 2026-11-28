"""Measure the real foot from the pinned mesh instead of guessing its size.

The rolling-foot contact planner must know where the heel and the ball of the
foot actually are, and how far the ankle joint sits above the sole. Those numbers
are read from the skinned rest mesh (vertices dominated by Foot/ToeBase), in the
project's engine space (X forward, Y left, Z up), so a different character asset
with a different shoe is measured rather than assumed.

Engine space conversion is the same BASIS used by ``human_rig``: the glTF file is
Y-up, and ``engine = BASIS @ gltf``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

import numpy as np

from .gltf_asset import GLB
from .human_rig import BASIS


def _engine_points(points: np.ndarray) -> np.ndarray:
    """glTF (Y-up) rest positions -> engine (Z-up) positions."""
    return points @ BASIS.T


@dataclass(frozen=True)
class FootGeometry:
    """Rigid-foot description in the ankle frame of one side.

    All distances are meters. ``heel_back`` is positive when the heel contact is
    behind the ankle; ``ball_forward``/``toe_forward`` are positive ahead of it.
    ``ankle_height`` is the vertical distance from the sole to the ankle joint.
    """
    side: str
    ankle_height: float
    heel_back: float
    ball_forward: float
    toe_forward: float
    lateral: float
    vertices: int
    # Lowest sole sample per slice: (forward offset from ankle, z offset from ankle).
    sole_profile: tuple[tuple[float, float], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for name in ('ankle_height', 'heel_back', 'ball_forward', 'toe_forward', 'lateral'):
            value = getattr(self, name)
            if not isfinite(value):
                raise ValueError(f'{name} must be finite')
        if self.ankle_height <= 0:
            raise ValueError('ankle_height must be positive')
        if self.heel_back <= 0 or self.ball_forward <= 0:
            raise ValueError('heel and ball must be measurable from the ankle')
        if self.toe_forward <= self.ball_forward:
            raise ValueError('the toe tip must be ahead of the ball')
        for forward, up in self.sole_profile:
            if not (isfinite(forward) and isfinite(up)):
                raise ValueError('sole profile samples must be finite')
            if up > 0.01:
                raise ValueError('sole profile must be at or below the ankle')

    @property
    def ball_heel_span(self) -> float:
        """Distance between heel contact and ball contact along the foot."""
        return self.heel_back + self.ball_forward

    def as_dict(self) -> dict:
        return {'side': self.side, 'ankle_height': self.ankle_height,
                'heel_back': self.heel_back, 'ball_forward': self.ball_forward,
                'toe_forward': self.toe_forward, 'lateral': self.lateral,
                'vertices': self.vertices, 'sole_samples': len(self.sole_profile)}

    def sole_up(self, forward: float) -> float:
        """Lowest sole height (relative to the ankle) near a forward offset."""
        if not self.sole_profile:
            return -self.ankle_height
        best = min(self.sole_profile, key=lambda item: abs(item[0] - forward))
        return best[1]


def _skin_slot(asset: GLB, node: int) -> int:
    """Skin joints are stored by skin slot, not by node index."""
    return asset.joints.index(node)


def _dominant_joints(asset: GLB, joint_indices: tuple[int, int]) -> np.ndarray:
    """Vertices whose largest skin weight belongs to one of ``joint_indices``."""
    dominant = np.argmax(asset.weights, axis=1)
    primary = asset.vertex_joints[np.arange(len(dominant)), dominant]
    primary_weight = asset.weights[np.arange(len(dominant)), dominant]
    return np.isin(primary, joint_indices) & (primary_weight >= 0.5)


def measure_foot(asset: GLB, side: str, low_percentile: float = 1.0,
                 high_percentile: float = 99.0) -> FootGeometry:
    """Read heel/ball/sole from the mesh weighted to one foot's bones."""
    if side not in ('left', 'right'):
        raise ValueError("side must be 'left' or 'right'")
    name = side.capitalize()
    foot = asset.by_name[name + 'Foot']
    toe = asset.by_name[name + 'ToeBase']
    mask = _dominant_joints(asset, (_skin_slot(asset, foot), _skin_slot(asset, toe)))
    count = int(np.count_nonzero(mask))
    if count < 64:
        raise ValueError(f'too few vertices weighted to the {side} foot: {count}')
    points = _engine_points(np.asarray(asset.positions[mask], dtype=float))
    ankle_gltf = np.asarray(asset.rest_globals[foot], dtype=float)[:3, 3]
    ankle = _engine_points(ankle_gltf[None, :])[0]
    ball_gltf = np.asarray(asset.rest_globals[toe], dtype=float)[:3, 3]
    ball = _engine_points(ball_gltf[None, :])[0]
    # The sole is the lowest band of the shoe; percentiles reject stray weights.
    sole_band = points[points[:, 2] <= np.percentile(points[:, 2], 12.0)]
    heel_x = float(np.percentile(sole_band[:, 0], low_percentile))
    toe_x = float(np.percentile(sole_band[:, 0], high_percentile))
    sole_z = float(np.percentile(sole_band[:, 2], 50.0))
    lateral = float(np.median(points[:, 1]) - ankle[1])
    sole_profile = _sole_profile(points, ankle, heel_x, toe_x)
    return FootGeometry(side=side,
                        ankle_height=float(ankle[2] - sole_z),
                        heel_back=float(ankle[0] - heel_x),
                        ball_forward=float(ball[0] - ankle[0]),
                        toe_forward=float(toe_x - ankle[0]),
                        lateral=lateral,
                        vertices=count,
                        sole_profile=sole_profile)


def _sole_profile(points: np.ndarray, ankle: np.ndarray, heel_x: float, toe_x: float,
                  slices: int = 18) -> tuple[tuple[float, float], ...]:
    """Lowest sole point in thin slices along the foot, as ankle-relative offsets.

    A shoe sole is curved (toe spring, rounded heel), so a single flat plane
    cannot describe contact. These samples let the roll planner keep the *real*
    lowest geometry above the floor instead of trusting an idealised plane.
    """
    edges = np.linspace(heel_x, toe_x, slices + 1)
    samples: list[tuple[float, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = points[(points[:, 0] >= lo) & (points[:, 0] <= hi)]
        if len(band) == 0:
            continue
        low = np.percentile(band[:, 2], 2.0)
        samples.append((float(lo + hi) * 0.5 - float(ankle[0]), float(low - ankle[2])))
    if len(samples) < 4:
        raise ValueError('not enough sole slices to describe the foot')
    return tuple(samples)


def measure_feet(asset: GLB) -> dict[str, FootGeometry]:
    return {side: measure_foot(asset, side) for side in ('left', 'right')}
