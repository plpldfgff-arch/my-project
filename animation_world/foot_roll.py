"""Rolling foot contact: heel strike -> foot flat -> heel off -> toe off.

The original engine pinned the *ankle point* for the whole stance, so the foot
looked planted like a block. This module replaces that with a rigid-foot roll
about real contact pivots measured from the mesh:

* heel strike: the **heel** is the fixed pivot and the toes come down,
* flat: the whole sole is down and the ankle is fixed (no sliding),
* heel off: the **ball** is the fixed pivot, the heel lifts, and the toe joint
  counter-rotates so the toes stay flat on the floor instead of stabbing it.

Every stage rotates the rigid foot about a world-fixed pivot, so contact cannot
slide; the toe counter-rotation is what keeps the sole above the floor while the
heel lifts. ``test_foot_roll`` measures both on the real skinned mesh.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, isfinite, sin

import numpy as np

from أساس_التحريك_الواقعي import V3

from .foot_geometry import FootGeometry

STATE_SWING = 'swing'
STATE_HEEL = 'heel'
STATE_FLAT = 'flat'
STATE_HEEL_OFF = 'heel_off'


def smoothstep5(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (6 * t - 15) + 10)


def yaw_rotation(yaw: float) -> np.ndarray:
    c, s = cos(yaw), sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pitch_rotation(pitch: float) -> np.ndarray:
    """Local rotation about the left axis: +pitch lifts the toes."""
    c, s = cos(pitch), sin(pitch)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def rotation_about_lateral(yaw: float, pitch: float) -> np.ndarray:
    """World rotation: heading ``yaw`` then ``pitch`` about the body's left axis."""
    return yaw_rotation(yaw) @ pitch_rotation(pitch)


def foot_world_rotation(yaw: float, pitch: float, rest_engine: np.ndarray) -> np.ndarray:
    """World rotation of the foot for a heading, a roll pitch, and a rest pose."""
    return yaw_rotation(yaw) @ pitch_rotation(pitch) @ np.asarray(rest_engine, dtype=float)


def heading_of(forward: V3) -> float:
    return atan2(forward[1], forward[0])


@dataclass(frozen=True)
class FootRollSample:
    side: str
    state: str
    ankle: V3
    pitch: float                 # rad, + lifts the toes
    toe_pitch: float             # rad, extra rotation applied at the toe joint
    yaw: float
    pivot: V3 | None
    heel: V3
    ball: V3
    toe: V3
    ground_z: float
    stance_time: float
    roll_fraction: float

    @property
    def planted(self) -> bool:
        return self.state != STATE_SWING

    def contact_points(self) -> tuple[V3, ...]:
        if self.state == STATE_HEEL:
            return (self.heel,)
        if self.state == STATE_FLAT:
            return (self.heel, self.ball, self.toe)
        if self.state == STATE_HEEL_OFF:
            return (self.ball, self.toe)
        return ()

    def min_contact_z(self) -> float:
        return min(p[2] for p in (self.heel, self.ball, self.toe))

    def __post_init__(self) -> None:
        for name in ('pitch', 'toe_pitch', 'yaw', 'ground_z'):
            if not isfinite(getattr(self, name)):
                raise ValueError(f'{name} must be finite')


class FootRollPlanner:
    """Turns a planted flat-foot ankle into a rolling ankle target and pitch pair.

    ``heel_strike_fraction``/``heel_off_fraction`` are fractions of the stance
    phase (0..1); the defaults describe a human walk: ~18% of stance rolling from
    heel contact to flat, flat mid-stance, then the last ~30% rolling onto the
    ball with the toes kept flat by the toe joint.
    """

    def __init__(self, geometry: FootGeometry,
                 heel_strike_fraction: float = 0.18,
                 heel_off_fraction: float = 0.70,
                 strike_angle: float = 0.22,
                 toe_angle: float = 0.42,
                 toe_bend_limit: float = 0.60,
                 swing_lift_m: float = 0.07,
                 ground_z: float = 0.0):
        if not 0.0 < heel_strike_fraction < heel_off_fraction < 1.0:
            raise ValueError('roll fractions must satisfy 0 < strike < heel_off < 1')
        for name, value in (('strike_angle', strike_angle), ('toe_angle', toe_angle),
                            ('toe_bend_limit', toe_bend_limit)):
            if not isfinite(value) or not 0.0 <= value <= 1.2:
                raise ValueError(f'{name} must be within [0, 1.2] rad')
        if not isfinite(ground_z):
            raise ValueError('ground_z must be finite')
        self.geometry = geometry
        self.heel_strike_fraction = float(heel_strike_fraction)
        self.heel_off_fraction = float(heel_off_fraction)
        self.strike_angle = float(strike_angle)
        self.toe_angle = float(toe_angle)
        self.toe_bend_limit = float(toe_bend_limit)
        if not isfinite(swing_lift_m) or not 0.0 <= swing_lift_m <= 0.4:
            raise ValueError('swing_lift_m must be within [0, 0.4] m')
        self.swing_lift_m = float(swing_lift_m)
        self.ground_z = float(ground_z)

    # -- geometry helpers -------------------------------------------------
    @staticmethod
    def _offset(yaw: float, pitch: float, forward: float, up: float) -> V3:
        v = rotation_about_lateral(yaw, pitch) @ np.array([forward, 0.0, up])
        return (float(v[0]), float(v[1]), float(v[2]))

    def foot_points(self, ankle: V3, yaw: float, pitch: float,
                    toe_pitch: float = 0.0) -> tuple[V3, V3, V3]:
        """World heel, ball and toe-tip points for a rigid foot at ``ankle``."""
        g = self.geometry
        heel = self._offset(yaw, pitch, -g.heel_back, -g.ankle_height)
        ball = self._offset(yaw, pitch, g.ball_forward, -g.ankle_height)
        toe = self._offset(yaw, pitch + toe_pitch, g.toe_forward - g.ball_forward, 0.0)
        return (tuple(ankle[i] + heel[i] for i in range(3)),  # type: ignore[return-value]
                tuple(ankle[i] + ball[i] for i in range(3)),  # type: ignore[return-value]
                tuple(ankle[i] + ball[i] + toe[i] for i in range(3)))  # type: ignore[return-value]

    def ankle_from_pivot(self, pivot: V3, yaw: float, pitch: float, flat_ankle: V3) -> V3:
        """Rotate the ankle about a world-fixed pivot by ``pitch``."""
        offset = tuple(flat_ankle[i] - pivot[i] for i in range(3))
        f = (cos(yaw), sin(yaw), 0.0)
        a = offset[0] * f[0] + offset[1] * f[1]
        c = offset[2]
        moved = self._offset(yaw, pitch, a, c)
        return tuple(pivot[i] + moved[i] for i in range(3))  # type: ignore[return-value]

    def sole_height(self, pitch: float, toe_pitch: float) -> float:
        """Lowest sole point (relative to the ankle) for a rolled foot.

        Uses the measured sole profile, so a rounded shoe is handled by geometry
        instead of by an idealised flat plane.
        """
        if not self.geometry.sole_profile:
            return -self.geometry.ankle_height
        lowest = 1e9
        ball = self.geometry.ball_forward
        for forward, up in self.geometry.sole_profile:
            angle = pitch if forward <= ball else pitch + toe_pitch
            z = forward * sin(angle) + up * cos(angle)
            lowest = min(lowest, z)
        return lowest

    def clearance_lift(self, ankle: V3, pitch: float, toe_pitch: float,
                       clearance: float) -> float:
        """Vertical lift that keeps the real sole at or above the floor."""
        if clearance < 0:
            raise ValueError('clearance must be nonnegative')
        lowest = ankle[2] + self.sole_height(pitch, toe_pitch)
        return max(0.0, self.ground_z + clearance - lowest)

    def toe_counter_pitch(self, pitch: float) -> float:
        """Keep the toes level with the floor while the heel lifts."""
        if pitch >= 0.0:
            return 0.0
        return float(min(self.toe_bend_limit, -pitch))

    # -- main sampling ----------------------------------------------------
    def swing_pitch(self, u: float) -> float:
        """Toes leave the floor, clear it in mid-swing, then reach for the ground."""
        lift_out = smoothstep5(u / 0.35)
        base = -self.toe_angle * (1.0 - lift_out) + self.strike_angle * lift_out
        bump = 0.10 * sin(min(1.0, u / 0.85) * 3.141592653589793)
        return base + bump

    def swing(self, flat_ankle: V3, phase: float, yaw0: float, yaw1: float, stance: float,
              landing_flat: V3, clearance: float) -> FootRollSample:
        """Airborne foot: leaves from the toe-off pose, clears the floor, lands.

        The path is a quadratic Bezier from the exact toe-off ankle to the exact
        heel-strike ankle, lifted at the apex. Both ends coincide with the stance
        poses, so the ankle is continuous across toe-off and touch-down.
        """
        g = self.geometry
        u = (phase - stance) / (1.0 - stance)
        start = self.sample(flat_ankle, max(0.0, stance - 1e-6), yaw0, stance,
                            clearance=clearance)
        landing = self.sample(landing_flat, 0.0, yaw1, stance, clearance=clearance)
        apex = tuple(0.5 * (start.ankle[i] + landing.ankle[i]) for i in range(3))
        apex = (apex[0], apex[1], apex[2] + self.swing_lift_m)
        w0, w1, w2 = (1.0 - u) ** 2, 2.0 * u * (1.0 - u), u * u
        ankle = tuple(w0 * start.ankle[i] + w1 * apex[i] + w2 * landing.ankle[i]
                      for i in range(3))
        pitch = self.swing_pitch(u)
        delta = ((yaw1 - yaw0 + 3.141592653589793) % 6.283185307179586) - 3.141592653589793
        yaw = yaw0 + delta * smoothstep5(u)
        blend = smoothstep5((u - 0.85) / 0.15)
        pitch = pitch * (1.0 - blend) + landing.pitch * blend
        yaw = yaw * (1.0 - blend) + landing.yaw * blend
        # The toes keep extending during early swing, exactly as at toe-off, so
        # the foot does not stab the floor the instant it leaves.
        toe_pitch = self.toe_counter_pitch(pitch) * (1.0 - blend) + landing.toe_pitch * blend
        lift = self.clearance_lift(ankle, pitch, toe_pitch, clearance)
        ankle = (ankle[0], ankle[1], ankle[2] + lift)
        heel, ball, toe = self.foot_points(ankle, yaw, pitch, toe_pitch)
        return FootRollSample(g.side, STATE_SWING, ankle, pitch, toe_pitch, yaw, None,
                              heel, ball, toe, self.ground_z, 0.0, u)

    def sample(self, flat_ankle: V3, phase: float, yaw: float, stance: float,
               stance_seconds: float = 0.0, clearance: float = 0.0,
               landing_flat: V3 | None = None, landing_yaw: float | None = None) -> FootRollSample:
        """Rolling stance (or swing) sample. ``phase`` is the gait phase in [0, 1)."""
        if not 0.0 < stance < 1.0:
            raise ValueError('stance must be inside (0, 1)')
        if not isfinite(phase) or not 0.0 <= phase < 1.0:
            raise ValueError('phase must be finite and inside [0, 1)')
        g = self.geometry
        heel_flat, ball_flat, toe_flat = self.foot_points(flat_ankle, yaw, 0.0, 0.0)
        if phase >= stance:
            landing_flat = landing_flat if landing_flat is not None else flat_ankle
            landing_yaw = landing_yaw if landing_yaw is not None else yaw
            return self.swing(flat_ankle, phase, yaw, landing_yaw, stance, landing_flat,
                              clearance)
        u = phase / stance
        if phase < 0.0:  # pragma: no cover - guarded by the caller
            raise ValueError('negative phase')
        if u < self.heel_strike_fraction:
            w = u / self.heel_strike_fraction
            pitch = self.strike_angle * (1.0 - smoothstep5(w))
            ankle = self.ankle_from_pivot(heel_flat, yaw, pitch, flat_ankle)
            pivot, state, toe_pitch = heel_flat, STATE_HEEL, 0.0
        elif u < self.heel_off_fraction:
            pitch, ankle, pivot, state, toe_pitch = 0.0, flat_ankle, None, STATE_FLAT, 0.0
        else:
            w = (u - self.heel_off_fraction) / (1.0 - self.heel_off_fraction)
            pitch = -self.toe_angle * smoothstep5(w)
            toe_pitch = self.toe_counter_pitch(pitch)
            ankle = self.ankle_from_pivot(ball_flat, yaw, pitch, flat_ankle)
            pivot, state = ball_flat, STATE_HEEL_OFF
        lift = self.clearance_lift(ankle, pitch, toe_pitch, clearance)
        if lift:
            ankle = (ankle[0], ankle[1], ankle[2] + lift)
            if pivot is not None:
                # Only the height changes, so the contact patch cannot skate.
                pivot = (pivot[0], pivot[1], pivot[2])
        heel, ball, toe = self.foot_points(ankle, yaw, pitch, toe_pitch)
        return FootRollSample(g.side, state, ankle, pitch, toe_pitch, yaw, pivot, heel, ball,
                              toe, self.ground_z, stance_seconds * u, u)
