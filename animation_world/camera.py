"""Cinematic camera in the same right-handed, Z-up world as root_motion."""
from __future__ import annotations
from dataclasses import dataclass
from math import exp, isfinite
from typing import Literal

from أساس_التحريك_الواقعي import V3, add, mul, sub, unit
from .root_motion import RootState

CameraMode = Literal['follow','tracking','dolly','static']
_MODES = ('follow','tracking','dolly','static')


def smoothstep5(t: float) -> float:
    t=max(0.0,min(1.0,t))
    return t*t*t*(t*(6*t-15)+10)


def mix(a: V3,b: V3,t: float)->V3:
    return add(mul(a,1-t),mul(b,t))


@dataclass(frozen=True)
class CameraPose:
    position: V3
    look_at: V3


@dataclass(frozen=True)
class CameraConfig:
    follow_distance: float = 4.6
    follow_side: float = 3.5
    tracking_side: float = 6.0
    camera_height: float = 2.35
    target_height: float = 1.02
    lead_room_m: float = 0.65
    damping_rate: float = 5.0
    velocity_lookahead_seconds: float = 0.28
    max_lookahead_m: float = 1.10
    # A true static setup: both camera and target remain in world space.
    static_position: V3 = (4.0,-7.0,3.2)
    static_look_at: V3 = (6.0,0.0,1.0)


class Camera:
    """Smooth follow/tracking/dolly/static rig with cross-faded mode changes.

    Follow and tracking ride a path relative to the actor; dolly adjusts distance
    along a world-space actor-relative rail; static keeps its world pose. Targets
    are evaluated each update and a quintic blend moves between modes. Exponential
    damping uses alpha=1-exp(-rate*dt), which is exactly frame-rate independent
    for a constant target, and approximately so for moving sampled targets.
    """
    def __init__(self, subject: RootState, mode: CameraMode = 'follow',
                 config: CameraConfig = CameraConfig(), dolly_distance: float = 4.0):
        self._validate_mode(mode)
        if config.damping_rate <= 0 or config.velocity_lookahead_seconds < 0 or config.max_lookahead_m < 0 or min(config.follow_distance,config.follow_side,
                                          config.tracking_side,dolly_distance) <= 0:
            raise ValueError('Camera distances and damping rate must be positive')
        self.config = config
        self.mode: CameraMode = mode
        self._old_mode: CameraMode | None = None
        self._from_pose: CameraPose | None = None
        self._transition_duration = 0.0
        self._transition_elapsed = 0.0
        self.pose = self._desired(subject,mode,dolly_distance)

    @staticmethod
    def _validate_mode(mode: str) -> None:
        if mode not in _MODES:raise ValueError(f'Unknown camera mode: {mode}')

    def _desired(self, state: RootState, mode: CameraMode, dolly_distance: float) -> CameraPose:
        c=self.config
        forward=unit((state.forward[0],state.forward[1],0))
        left=(-forward[1],forward[0],0.0)
        speed=(state.velocity[0]**2+state.velocity[1]**2)**0.5
        lookahead=min(c.max_lookahead_m, speed*c.velocity_lookahead_seconds)
        target=add(add(state.position,mul(forward,c.lead_room_m+lookahead)),
                   (0,0,c.target_height))
        if mode=='static': return CameraPose(c.static_position,c.static_look_at)
        if mode=='follow':
            position=add(add(add(state.position,mul(forward,-c.follow_distance)),
                             mul(left,-c.follow_side)),(0,0,c.camera_height))
        elif mode=='tracking':
            position=add(add(state.position,mul(left,-c.tracking_side)),(0,0,c.camera_height))
        else:
            if not isfinite(dolly_distance) or dolly_distance <= 0:
                raise ValueError('dolly distance must be positive')
            position=add(add(add(state.position,mul(forward,-dolly_distance)),
                             mul(left,-c.follow_side*.86)),(0,0,c.camera_height*.96))
        return CameraPose(position,target)

    def set_mode(self, mode: CameraMode, transition_seconds: float = 1.2) -> None:
        self._validate_mode(mode)
        if not isfinite(transition_seconds) or transition_seconds < 0:
            raise ValueError('transition_seconds must be finite and nonnegative')
        if mode==self.mode: return
        # When interrupted, fade from the actual visible pose, not a stale rig.
        interrupted = self._old_mode is not None or self._from_pose is not None
        self._from_pose = self.pose if interrupted else None
        self._old_mode = None if interrupted else self.mode
        self.mode=mode
        self._transition_duration=transition_seconds
        self._transition_elapsed=0.0
        if transition_seconds == 0:
            self._old_mode=None; self._from_pose=None

    def update(self, state: RootState, dt: float, dolly_distance: float = 4.0) -> CameraPose:
        if not isfinite(dt) or dt < 0:raise ValueError('dt must be finite and nonnegative')
        target=self._desired(state,self.mode,dolly_distance)
        if self._old_mode is not None or self._from_pose is not None:
            self._transition_elapsed=min(self._transition_duration,self._transition_elapsed+dt)
            weight=smoothstep5(self._transition_elapsed/self._transition_duration)
            prior=(self._from_pose if self._from_pose is not None
                   else self._desired(state,self._old_mode,dolly_distance))
            assert prior is not None
            target=CameraPose(mix(prior.position,target.position,weight),
                              mix(prior.look_at,target.look_at,weight))
            if self._transition_elapsed>=self._transition_duration:
                self._old_mode=None; self._from_pose=None
        a=1-exp(-self.config.damping_rate*dt)
        self.pose=CameraPose(mix(self.pose.position,target.position,a),
                             mix(self.pose.look_at,target.look_at,a))
        # Avoid a singular view even if a caller supplies an invalid custom pose.
        unit(sub(self.pose.look_at,self.pose.position))
        return self.pose

    @property
    def position(self)->V3:return self.pose.position

    @property
    def look_at(self)->V3:return self.pose.look_at
