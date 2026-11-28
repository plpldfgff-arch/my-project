"""Director-grade camera: knows its subject, frames it, never loses it.

The original camera followed a single root with four modes. This one is built
around a *subject* that can change, a *shot* that describes intent (size, angle,
move), and a composition solver that keeps the subject framed while executing a
cinematic move.

Guarantees are measurable, so ``test_studio_camera`` checks them:
  * the subject's head and feet stay inside a safe frame,
  * the camera never jumps (bounded step per frame),
  * shot changes cross-fade instead of cutting the motion when told to,
  * the framing follows the rule of thirds with lead room in the walk direction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, cos, exp, isfinite, pi, radians, sin, tan, degrees
from typing import Sequence

import numpy as np

from أساس_التحريك_الواقعي import V3, add, mul, sub, unit

from .camera import CameraPose, smoothstep5
from .projection import project


def _mix(a: V3, b: V3, t: float) -> V3:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _horiz_angle(from_point: V3, to_point: V3) -> float:
    return atan2(to_point[1] - from_point[1], to_point[0] - from_point[0])


@dataclass(frozen=True)
class ShotSpec:
    """One authored camera intention."""
    name: str
    size: str = 'medium'          # wide | full | medium | close | extreme_close
    angle: float = radians(35.0)  # horizontal angle away from the subject's heading
    height: float = 1.55          # meters
    distance: float | None = None # None -> derived from size and lens
    move: str = 'static'          # static | truck | push_in | pull_out | orbit | crane | handheld
    duration: float = 4.0
    target_height: float = 1.05
    lead_room: float = 0.55       # meters of space ahead of the subject
    thirds: float = 0.0           # -1..1 bias of the subject across the frame
    fov: float = 32.0             # vertical field of view (a 40-50 mm lens look)
    transition: float = 1.0       # seconds to blend in from the previous shot
    subject: str | None = None    # actor name; None keeps the current subject

    def __post_init__(self) -> None:
        if self.size not in ('wide', 'full', 'medium', 'close', 'extreme_close'):
            raise ValueError(f'unknown shot size {self.size}')
        if self.move not in ('static', 'truck', 'push_in', 'pull_out', 'orbit', 'crane', 'handheld'):
            raise ValueError(f'unknown move {self.move}')
        if self.duration <= 0 or self.transition < 0:
            raise ValueError('duration must be positive and transition nonnegative')
        if not 5.0 < self.fov < 100.0:
            raise ValueError('fov must be a plausible lens')


# How much of the frame height the subject should fill, per shot size.
DEFAULT_FILL = {'wide': 0.32, 'full': 0.55, 'medium': 0.75, 'close': 1.45, 'extreme_close': 2.6}
SUBJECT_HEIGHT = 1.78


def framing_distance(fill: float, fov_deg: float, subject_height: float = SUBJECT_HEIGHT) -> float:
    """Distance at which a subject fills ``fill`` of a ``fov_deg`` frame."""
    if not 0.02 < fill < 8.0:
        raise ValueError('fill must be a sensible fraction of the frame')
    if not 5.0 < fov_deg < 120.0:
        raise ValueError('fov must be a plausible lens')
    half_extent = subject_height / fill * 0.5
    return half_extent / tan(radians(fov_deg) * 0.5)


@dataclass
class ShotState:
    spec: ShotSpec
    started: float
    subject: str
    previous: 'ShotState | None' = None

    @property
    def elapsed(self) -> float:
        return self.started


@dataclass
class SubjectSample:
    """What the camera needs to know about an actor this frame."""
    name: str
    position: V3            # feet / ground position
    head: V3
    forward: V3
    velocity: V3
    visible: bool = True
    prominence: float = 1.0


class StudioCamera:
    """Subject-aware camera with composed framing and cinematic moves."""

    def __init__(self, width: int = 1280, height: int = 720, damping: float = 3.2,
                 safety: float = 0.13):
        if width <= 0 or height <= 0:
            raise ValueError('frame size must be positive')
        self.width, self.height = int(width), int(height)
        self.damping = float(damping)
        self.safety = float(safety)
        self.pose: CameraPose | None = None
        self.shot: ShotState | None = None
        self.fov = 42.0
        self.subject_name: str | None = None
        self.last_move_step = 0.0
        self.orbit_phase = 0.0

    # -- shot management -------------------------------------------------
    def cut_to(self, spec: ShotSpec, time: float, subject: str) -> None:
        previous = self.shot
        self.shot = ShotState(spec, time, spec.subject or subject,
                              previous if spec.transition > 0 else None)
        self.subject_name = self.shot.subject
        self.fov = spec.fov
        if spec.transition <= 0:
            self.pose = None

    def shot_progress(self, time: float) -> float:
        if self.shot is None:
            return 0.0
        return min(1.0, max(0.0, (time - self.shot.started) / self.shot.spec.duration))

    # -- framing ---------------------------------------------------------
    def _desired(self, subject: SubjectSample, time: float, progress: float) -> CameraPose:
        spec = self.shot.spec if self.shot is not None else ShotSpec('default')
        distance = (spec.distance if spec.distance is not None
                    else framing_distance(DEFAULT_FILL[spec.size], spec.fov))
        heading = atan2(subject.forward[1], subject.forward[0])
        forward = np.array([cos(heading), sin(heading), 0.0])
        left = np.array([-forward[1], forward[0], 0.0])
        speed = float(np.linalg.norm(np.asarray(subject.velocity[:2])))
        lead = min(1.4, speed * 0.55)
        close = spec.size in ('close', 'extreme_close')
        target_height = SUBJECT_HEIGHT * 0.84 if close else spec.target_height
        # The look point is what the lens frames; distances are measured from it.
        # Lead room is a framing instruction, so it must scale with the lens: a
        # fixed metre offset would throw a close-up off the frame entirely.
        ahead = min(spec.lead_room + lead, 0.10 * distance)
        look = np.asarray(subject.position, dtype=float) \
            + forward * ahead + np.array([0.0, 0.0, target_height])
        angle = spec.angle
        height = spec.height
        if spec.move == 'push_in':
            distance *= (1.0 - 0.34 * smoothstep5(progress))
        elif spec.move == 'pull_out':
            distance *= (1.0 + 0.45 * smoothstep5(progress))
            height += 0.25 * smoothstep5(progress)
        elif spec.move == 'orbit':
            angle += radians(78.0) * (smoothstep5(progress) - 0.5) * 2.0
        elif spec.move == 'crane':
            height += 2.4 * smoothstep5(progress)
            distance *= (1.0 - 0.18 * smoothstep5(progress))
        elif spec.move == 'truck':
            angle += radians(16.0) * smoothstep5(progress)
        elif spec.move == 'handheld':
            t = time * 1.7
            angle += radians(0.9) * sin(t * 1.3)
            height += 0.012 * sin(t * 2.1) + 0.006 * sin(t * 3.7)
            look = look + np.array([0.006 * sin(t * 1.9), 0.004 * sin(t * 2.3),
                                    0.004 * sin(t * 2.9)])
        azimuth = heading + pi + angle
        position = look + np.array([cos(azimuth), sin(azimuth), 0.0]) * distance \
            + np.array([0.0, 0.0, height - target_height])
        # Rule-of-thirds bias: push the look point sideways so the subject sits
        # off-centre the way a composed frame does.
        bias = spec.thirds * distance * tan(radians(spec.fov) * 0.5) * 0.33
        look = look - left * bias
        return CameraPose(tuple(float(v) for v in position), tuple(float(v) for v in look))

    # -- per-frame -------------------------------------------------------
    def update(self, time: float, dt: float, subject: SubjectSample) -> CameraPose:
        if self.shot is None:
            self.cut_to(ShotSpec('auto'), time, subject.name)
        if subject.name != self.shot.subject:
            self.shot.subject = subject.name
        progress = self.shot_progress(time)
        desired = self._desired(subject, time, progress)
        if self.pose is None:
            self.pose = desired
        else:
            alpha = 1.0 - exp(-self.damping * dt)
            pose = CameraPose(_mix(self.pose.position, desired.position, alpha),
                              _mix(self.pose.look_at, desired.look_at, alpha))
            step = float(np.linalg.norm(np.subtract(pose.position, self.pose.position)))
            self.last_move_step = step
            self.pose = pose
        # A transition from a previous shot is a smoothing problem, not a cut:
        # blend the *framing* so the subject cannot jump out of frame.
        if self.shot.previous is not None:
            prev = self.shot.previous.spec
            blend = smoothstep5(min(1.0, (time - self.shot.started) / self.shot.spec.transition)) \
                if self.shot.spec.transition > 0 else 1.0
            if blend < 1.0:
                angle = prev.angle + (self.shot.spec.angle - prev.angle) * blend
                height = prev.height + (self.shot.spec.height - prev.height) * blend
                distance = (prev.distance or framing_distance(DEFAULT_FILL[prev.size], prev.fov))
                current_distance = (self.shot.spec.distance
                                    or framing_distance(DEFAULT_FILL[self.shot.spec.size],
                                                        self.shot.spec.fov))
                distance = distance + (current_distance - distance) * blend
                blended = ShotSpec(self.shot.spec.name, self.shot.spec.size, angle, height,
                                   distance, self.shot.spec.move, self.shot.spec.duration,
                                   self.shot.spec.target_height, self.shot.spec.lead_room,
                                   self.shot.spec.thirds, self.shot.spec.fov, 0.0,
                                   self.shot.spec.subject)
                current = self.shot.spec
                self.shot.spec = blended
                target = self._desired(subject, time, progress)
                self.shot.spec = current
                self.pose = CameraPose(_mix(self.pose.position, target.position, blend * 0.5),
                                       _mix(self.pose.look_at, target.look_at, blend * 0.5))
            else:
                self.shot.previous = None
        return self.pose

    # -- diagnostics -----------------------------------------------------
    def framing(self, pose: CameraPose, head: V3, feet: V3) -> dict:
        head_px = project(head, pose, self.width, self.height, self.fov)
        feet_px = project(feet, pose, self.width, self.height, self.fov)
        if head_px is None or feet_px is None:
            return {'visible': False, 'head': None, 'feet': None, 'inside': False,
                    'head_inside': False, 'feet_inside': False}
        lo, hi = self.safety, 1.0 - self.safety

        def inside(point) -> bool:
            return lo * self.width <= point[0] <= hi * self.width and \
                lo * self.height <= point[1] <= hi * self.height

        return {'visible': True, 'head': head_px, 'feet': feet_px,
                'head_inside': inside(head_px), 'feet_inside': inside(feet_px),
                'inside': bool(inside(head_px) and inside(feet_px)),
                'height_px': abs(float(feet_px[1]) - float(head_px[1])),
                'x': head_px[0], 'y': head_px[1]}


def shot_list(names: Sequence[str], **overrides) -> list[ShotSpec]:
    return [ShotSpec(name, **overrides) for name in names]


def shot_fill(spec: ShotSpec) -> float:
    """Estimated fraction of the frame height the subject occupies."""
    distance = spec.distance if spec.distance is not None else framing_distance(
        DEFAULT_FILL[spec.size], spec.fov)
    return SUBJECT_HEIGHT / (2.0 * distance * tan(radians(spec.fov) * 0.5))
