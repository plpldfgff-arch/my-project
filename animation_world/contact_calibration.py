"""Calibrate foot contact against the *posed* mesh, for any character asset.

The rest-pose numbers measured by ``foot_geometry`` are a good starting point,
but a real skeleton blends each sole vertex between several bones and the rig may
carry a non-unit armature scale. The result is a small offset between the ideal
sole plane and the geometry that actually reaches the floor.

This module measures the contact geometry where it matters - in the posed mesh -
then rebuilds the gait and rig with those effective numbers. It is a measurement,
not a fudge factor: ``calibrate_contacts`` reports the residual it measured.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin
from typing import Iterable

import numpy as np

from .foot_geometry import FootGeometry
from .foot_roll import STATE_FLAT
from .advanced_rig import RigOptions, RollingHumanRig
from .gltf_asset import GLB
from .rolling_gait import RollingGait
from .root_motion import CubicPath, RootMotion


@dataclass(frozen=True)
class CalibrationResult:
    geometry: dict[str, FootGeometry]
    frames: int
    ankle_height_change: float
    sole_spread: float

    def as_dict(self) -> dict:
        return {'frames': self.frames,
                'ankle_height_change': self.ankle_height_change,
                'sole_spread': self.sole_spread,
                'feet': {side: geo.as_dict() for side, geo in self.geometry.items()}}


def foot_vertex_mask(asset: GLB, side: str, minimum_weight: float = 0.5) -> np.ndarray:
    name = side.capitalize()
    slots = [asset.joints.index(asset.by_name[name + 'Foot']),
             asset.joints.index(asset.by_name[name + 'ToeBase'])]
    dominant = np.argmax(asset.weights, axis=1)
    rows = np.arange(len(dominant))
    primary = asset.vertex_joints[rows, dominant]
    return np.isin(primary, slots) & (asset.weights[rows, dominant] >= minimum_weight)


def _toe_world(asset: GLB, frame, side: str) -> np.ndarray:
    """World position of the toe joint, from the posed skeleton (not skin weights)."""
    name = side.capitalize() + 'ToeBase'
    return np.asarray(frame.joints[name], dtype=float)


def calibrate_contacts(asset: GLB, rig: RollingHumanRig, frames_per_stride: int = 40,
                       slices: int = 18) -> CalibrationResult:
    """Measure the posed foot in its own ankle frame, then rebuild the geometry."""
    if frames_per_stride < 12:
        raise ValueError('need at least 12 samples per stride')
    gait = rig.rolling_walk
    stride_seconds = gait.stride_seconds()
    masks = {side: foot_vertex_mask(asset, side) for side in ('left', 'right')}
    pooled: dict[str, list[tuple[np.ndarray, float]]] = {'left': [], 'right': []}
    toe_offsets: dict[str, list[tuple[float, float]]] = {'left': [], 'right': []}
    for index in range(frames_per_stride):
        time = stride_seconds * index / frames_per_stride
        frame = rig.evaluate(time)
        for side in ('left', 'right'):
            sample = frame.roll[side]
            if sample.state != STATE_FLAT:
                continue
            points = rig.skinned_vertices(frame, masks[side])
            ankle = np.asarray(sample.ankle, dtype=float)
            forward = np.array([cos(sample.yaw), sin(sample.yaw), 0.0])
            local = points - ankle
            ahead = local @ forward
            up = local[:, 2]
            pooled[side].append((ahead, up))
            toe = np.asarray(_toe_world(asset, frame, side), dtype=float) - ankle
            toe_offsets[side].append((float(toe @ forward), float(toe[2])))
            # The foot is on the floor here; keep the flat ankle height for
            # reference so the profile can be expressed in world terms.
    geometry: dict[str, FootGeometry] = {}
    height_errors: list[float] = []
    profile_errors: list[float] = []
    base_geometry = gait.geometry
    for side in ('left', 'right'):
        if not pooled[side]:
            raise ValueError(f'no flat-stance frames captured for {side}')
        ahead = np.concatenate([item[0] for item in pooled[side]])
        up = np.concatenate([item[1] for item in pooled[side]])
        base = base_geometry[side]
        # Sole band: the lowest 12% of the posed foot, which is what touches down.
        band = up <= np.percentile(up, 12.0)
        sole_height = float(-np.percentile(up[band], 50.0))
        # Foot length comes from the whole shoe; the sole band only sets height,
        # because a shoe's toe tip springs upward and never touches the floor.
        heel_back = float(-np.percentile(ahead, 1.0))
        toe_forward = float(np.percentile(ahead, 99.0))
        toe_side = np.array(toe_offsets[side])
        ball_forward = float(np.median(toe_side[:, 0]))
        ball_up = float(np.median(toe_side[:, 1]))
        if not (heel_back > 0.01 and toe_forward > ball_forward > 0.01):
            raise ValueError(f'implausible calibrated foot for {side}: '
                             f'{heel_back:.3f}/{ball_forward:.3f}/{toe_forward:.3f}')
        profile = _profile(ahead, up, -heel_back, toe_forward, slices)
        # The ball of the foot is a joint: give it the measured sole height so the
        # profile of the toe region starts from the same plane.
        geometry[side] = FootGeometry(side=side, ankle_height=sole_height,
                                      heel_back=heel_back, ball_forward=ball_forward,
                                      toe_forward=toe_forward,
                                      lateral=base.lateral, vertices=base.vertices,
                                      sole_profile=profile)
        height_errors.append(abs(sole_height - base.ankle_height))
        profile_errors.append(float(np.median(np.abs(np.asarray([p[1] for p in profile])
                                                     + sole_height))))
    return CalibrationResult(geometry, frames_per_stride, max(height_errors),
                             max(profile_errors))


def _profile(ahead: np.ndarray, up: np.ndarray, heel_x: float, toe_x: float,
             slices: int) -> tuple[tuple[float, float], ...]:
    edges = np.linspace(heel_x, toe_x, slices + 1)
    samples: list[tuple[float, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = up[(ahead >= lo) & (ahead <= hi)]
        if len(band) < 8:
            continue
        samples.append((float((lo + hi) * 0.5), float(np.percentile(band, 2.0))))
    if len(samples) < 4:
        raise ValueError('not enough sole slices after calibration')
    return tuple(samples)


def build_calibrated_rig(asset: GLB, path: CubicPath | None = None, speed: float = 1.0,
                         ground_z: float = 0.013, stride_m: float = 0.88,
                         stance: float = 0.60, hip_height: float = 0.79,
                         upper: float = 0.363, lower: float = 0.386, lift_m: float = 0.07,
                         options: RigOptions | None = None, passes: int = 2,
                         speed_profile=None
                         ) -> tuple[RollingHumanRig, CalibrationResult]:
    """Measure, rebuild, and re-measure the foot contact until it settles."""
    path = path or CubicPath([(0., 0., 0.), (4., 0., 0.), (9., .4, 0.), (14., 1., 0.)])
    root = RootMotion(path, speed, speed_profile)
    from .foot_geometry import measure_feet
    geometry = measure_feet(asset)
    gait = RollingGait(root, geometry, stride_m=stride_m, stance=stance,
                       hip_height=hip_height, upper=upper, lower=lower, lift_m=lift_m,
                       ground_z=ground_z, clearance_m=0.0015)
    rig = RollingHumanRig(asset, gait, options)
    previous = calibrate_contacts(asset, rig)
    for _ in range(max(1, passes) - 1):
        gait = RollingGait(root, previous.geometry, stride_m=stride_m, stance=stance,
                           hip_height=hip_height, upper=upper, lower=lower, lift_m=lift_m,
                           ground_z=ground_z, clearance_m=0.0015)
        rig = RollingHumanRig(asset, gait, options)
        current = calibrate_contacts(asset, rig)
        change = max(abs(current.geometry[side].ankle_height
                         - previous.geometry[side].ankle_height)
                     for side in ('left', 'right'))
        previous = CalibrationResult(current.geometry, current.frames, change,
                                     current.sole_spread)
        result = current
    return rig, CalibrationResult(result.geometry, result.frames,
                                  previous.ankle_height_change, result.sole_spread)


def sole_clearance(points: Iterable[np.ndarray], ground_z: float) -> tuple[float, float]:
    """Lowest and highest sole contact height of skinned foot points."""
    lowest, highest = 1e9, -1e9
    for block in points:
        if len(block) == 0:
            continue
        lowest = min(lowest, float(block[:, 2].min()))
        contact = block[:, 2][block[:, 2] < ground_z + 0.01]
        if len(contact):
            highest = max(highest, float(contact.max()))
    return lowest, highest
