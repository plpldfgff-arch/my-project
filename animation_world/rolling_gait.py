"""Gait adapter that plants *rolling* feet instead of an ankle point.

``IKWalkAdapter`` remains untouched for the original film. ``RollingGait`` reuses
its path/anchor logic, then asks one :class:`FootRollPlanner` per side for the
ankle position and foot pitch, so a step reads as heel-strike -> flat -> toe-off.

Each side has its own geometry (left and right shoes are not identical) and its
own vertical offset, which is how a calibrated contact rig is expressed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import atan2, floor
from typing import Dict, Mapping

from أساس_التحريك_الواقعي import V3

from .foot_geometry import FootGeometry
from .foot_roll import FootRollPlanner, FootRollSample
from .locomotion import BodyPose, IKWalkAdapter
from .root_motion import RootMotion


@dataclass(frozen=True)
class GaitFrame:
    body: BodyPose
    roll: Dict[str, FootRollSample]
    stride_seconds: float

    def ankles(self) -> Dict[str, V3]:
        return {side: sample.ankle for side, sample in self.roll.items()}


def _as_dict(geometry: FootGeometry | Mapping[str, FootGeometry]) -> Dict[str, FootGeometry]:
    if isinstance(geometry, FootGeometry):
        return {'left': geometry, 'right': geometry}
    if set(geometry) != {'left', 'right'}:
        raise ValueError("geometry must be a FootGeometry or {'left','right'} mapping")
    return {'left': geometry['left'], 'right': geometry['right']}


class RollingGait(IKWalkAdapter):
    """IKWalkAdapter + rigid rolling-foot contact measured from the mesh."""

    def __init__(self, root: RootMotion, geometry: FootGeometry | Dict[str, FootGeometry],
                 stride_m: float = 0.88, stance: float = 0.60, hip_height: float = 0.79,
                 hip_half_width: float = 0.09, upper: float = 0.363, lower: float = 0.386,
                 lift_m: float = 0.07, ground_z: float = 0.0,
                 ankle_offsets: tuple[float, float] = (0.0, 0.0),
                 heel_strike_fraction: float = 0.18, heel_off_fraction: float = 0.70,
                 strike_angle: float = 0.22, toe_angle: float = 0.42,
                 clearance_m: float = 0.0015):
        if not 0.0 <= ground_z < 0.5:
            raise ValueError('ground_z must be a small nonnegative height')
        self.geometry = _as_dict(geometry)
        mean_ankle = .5 * (self.geometry['left'].ankle_height + self.geometry['right'].ankle_height)
        super().__init__(root, stride_m=stride_m, stance=stance, hip_height=hip_height,
                         hip_half_width=hip_half_width, ankle_height=mean_ankle,
                         upper=upper, lower=lower, lift_m=lift_m,
                         ankle_offsets=ankle_offsets)
        self.ground_z = float(ground_z)
        self.clearance = float(clearance_m)
        if self.clearance < 0:
            raise ValueError('clearance must be nonnegative')
        self.planners: Dict[str, FootRollPlanner] = {
            side: FootRollPlanner(geo, heel_strike_fraction=heel_strike_fraction,
                                  heel_off_fraction=heel_off_fraction,
                                  strike_angle=strike_angle, toe_angle=toe_angle,
                                  swing_lift_m=lift_m, ground_z=self.ground_z)
            for side, geo in self.geometry.items()}
        self.heel_strike_fraction = heel_strike_fraction
        self.heel_off_fraction = heel_off_fraction
        self.strike_angle = strike_angle
        self.toe_angle = toe_angle
        self._cache: dict[float, GaitFrame] = {}

    # -- anchors ----------------------------------------------------------
    def side_ground_offset(self, side: str) -> float:
        return self.ankle_offsets[0 if side == 'left' else 1]

    def _anchor(self, contact_s: float, side: int) -> V3:
        """Flat-foot ankle anchor on the ground plane for one stride."""
        name = 'left' if side == 1 else 'right'
        p, forward = self.root.path.sample(contact_s + .5 * self.stance * self.stride)
        left = (-forward[1], forward[0], 0.0)
        return (p[0] + left[0] * side * self.hip_half_width,
                p[1] + left[1] * side * self.hip_half_width,
                self.ground_z + self.geometry[name].ankle_height + self.side_ground_offset(name))

    def _planted_yaw(self, contact_s: float) -> float:
        _, forward = self.root.path.sample(contact_s + .5 * self.stance * self.stride)
        return atan2(forward[1], forward[0])

    def stride_seconds(self) -> float:
        speed = self.root.speed
        if self.root.speed_profile is not None:
            speed = max(1e-6, self.root.speed_profile.speed_at(0.0))
        return self.stride / max(1e-6, speed)

    def sample(self, time: float, name: str) -> FootRollSample:
        return self.frame(time).roll[name]

    def frame(self, time: float) -> GaitFrame:
        if time in self._cache:
            return self._cache[time]
        body = super().pose(time)
        state = body.root
        roll: Dict[str, FootRollSample] = {}
        duration = self.stride_seconds()
        for name, side, offset in (('left', 1, 0.0), ('right', -1, 0.5)):
            n = state.distance / self.stride + offset
            cycle = floor(n)
            phase = n - cycle
            begin = (cycle - offset) * self.stride
            flat = self._anchor(begin, side)
            finish = self._anchor(begin + self.stride, side)
            sample = self.planners[name].sample(flat, phase, self._planted_yaw(begin),
                                                self.stance, duration * self.stance,
                                                clearance=self.clearance,
                                                landing_flat=finish,
                                                landing_yaw=self._planted_yaw(begin + self.stride))
            roll[name] = sample
        local = dict(body.local)
        world = dict(body.world)
        for name, sample in roll.items():
            world[name + '_ankle'] = sample.ankle
            local[name + '_ankle'] = state.transform.inverse().point(sample.ankle)
        posed = replace(body, local=local, world=world,
                        planted={name: sample.planted for name, sample in roll.items()})
        result = GaitFrame(posed, roll, duration)
        if len(self._cache) > 4:
            self._cache.clear()
        self._cache[time] = result
        return result

    def pose(self, time: float) -> BodyPose:
        return self.frame(time).body
