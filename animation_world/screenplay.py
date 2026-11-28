"""Scene and shot planning: beats, shots, and the continuity rules between them.

A shot is more than a camera move: it has a subject, a duration, and a place in a
sequence. The planner turns a list of beats into a shot list, then *validates* it,
which is what makes continuity a property of the code rather than a hope:

* screen direction - a subject walking right must keep walking right while the
  camera stays on one side of the action line (the 180 degree rule);
* every shot names the actor it follows, and that actor exists;
* no shot is shorter than the editing minimum, no shot overruns the film;
* a cut that changes the subject must also change the camera side or the shot
  size, otherwise the cut reads as a mistake (jump cut check).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, degrees, pi
from typing import Iterable, Sequence

import numpy as np

from أساس_التحريك_الواقعي import V3

from .studio_camera import ShotSpec


@dataclass(frozen=True)
class Beat:
    """One narrative intention, resolved into one shot."""
    name: str
    subject: str
    duration: float
    size: str = 'full'
    move: str = 'truck'
    angle_deg: float = 35.0
    height: float = 1.55
    target_height: float = 1.05
    thirds: float = 0.0
    transition: float = 0.9
    cross_axis: bool = False   # declared, intentional crossing of the action line
    distance: float | None = None   # explicit lens distance in metres
    note: str = ''

    def to_spec(self) -> ShotSpec:
        return ShotSpec(self.name, size=self.size, angle=np.radians(self.angle_deg),
                        height=self.height, move=self.move, duration=self.duration,
                        target_height=self.target_height, thirds=self.thirds,
                        transition=self.transition, subject=self.subject,
                        distance=self.distance)


@dataclass
class PlannedShot:
    beat: Beat
    spec: ShotSpec
    start: float
    end: float

    @property
    def name(self) -> str:
        return self.spec.name


def plan_shots(beats: Sequence[Beat], transition_floor: float = 0.6) -> list[PlannedShot]:
    """Assign start/end times and check the editing minimum."""
    shots = []
    time = 0.0
    for beat in beats:
        if beat.duration < transition_floor:
            raise ValueError(f'beat {beat.name!r} is shorter than the editing minimum')
        spec = beat.to_spec()
        shots.append(PlannedShot(beat, spec, time, time + beat.duration))
        time += beat.duration
    if not shots:
        raise ValueError('a film needs at least one shot')
    return shots


def action_line(actor_a: V3, actor_b: V3) -> tuple[V3, V3]:
    """The line between two actors: a point on it and its unit direction."""
    a = np.asarray(actor_a[:2], dtype=float)
    b = np.asarray(actor_b[:2], dtype=float)
    direction = b - a
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return (float(a[0]), float(a[1])), (0.0, 1.0)
    direction = direction / norm
    return (float(a[0]), float(a[1])), (float(direction[0]), float(direction[1]))


def line_bearing(line_dir: V3) -> float:
    return degrees(atan2(line_dir[1], line_dir[0]))


def camera_side(camera: V3, line_point: V3, line_dir: V3) -> int:
    """+1 or -1: which side of the action line the camera stands on."""
    rel = np.asarray(camera[:2], dtype=float) - np.asarray(line_point[:2], dtype=float)
    cross = line_dir[0] * rel[1] - line_dir[1] * rel[0]
    return 1 if cross >= 0 else -1


def screen_direction(subject_forward: V3, camera: V3, subject: V3) -> float:
    """+1 if the subject moves to frame right, -1 to frame left, 0 crossing."""
    forward = np.asarray(subject_forward[:2], dtype=float)
    norm = float(np.linalg.norm(forward))
    if norm < 1e-9:
        return 0.0
    forward /= norm
    to_camera = np.asarray(camera[:2], dtype=float) - np.asarray(subject[:2], dtype=float)
    to_camera /= max(1e-9, float(np.linalg.norm(to_camera)))
    # Screen right is the camera's right: rotate the view direction by -90 deg.
    view = -to_camera
    right = np.array([view[1], -view[0]])
    return float(np.dot(forward, right))


def check_continuity(shots: Sequence[PlannedShot], samples: dict[str, list[dict]],
                     actors: Iterable[str]) -> dict:
    """Validate the cut decisions against measured per-shot camera state.

    ``samples`` maps a shot name to a list of dicts with keys ``camera``,
    ``subject_forward``, ``subject`` and ``size``.
    """
    names = list(actors)
    report = {'shots': len(shots), 'problems': [], 'screen_direction': {}, 'sides': {}}
    for shot in shots:
        if shot.beat.subject not in names:
            report['problems'].append(f'{shot.name}: unknown subject {shot.beat.subject!r}')
        rows = samples.get(shot.name) or []
        if not rows:
            report['problems'].append(f'{shot.name}: no samples')
            continue
        directions_pointing = 0.0
        sides = set()
        for row in rows:
            value = screen_direction(row['subject_forward'], row['camera'], row['subject'])
            if abs(value) > 0.35:
                directions_pointing += 1 if value > 0 else -1
            sides.add(1 if row.get('side', 1) >= 0 else -1)
        report['screen_direction'][shot.name] = directions_pointing
        report['sides'][shot.name] = tuple(sorted(sides))
        if len(sides) > 1:
            if shot.beat.cross_axis:
                report.setdefault('declared_crossings', []).append(shot.name)
            else:
                report['problems'].append(
                    f'{shot.name}: camera crossed the action line mid-shot')
        if shot.end - shot.start < 0.6:
            report['problems'].append(f'{shot.name}: too short to read')
    # Between consecutive shots: a cut must change something meaningful.
    for previous, current in zip(shots, shots[1:]):
        same_subject = previous.beat.subject == current.beat.subject
        same_size = previous.beat.size == current.beat.size
        prev_side = report['sides'].get(previous.name, ())
        cur_side = report['sides'].get(current.name, ())
        moved_side = bool(prev_side) and bool(cur_side) and prev_side != cur_side
        if same_subject and same_size and not moved_side and \
                abs(previous.beat.angle_deg - current.beat.angle_deg) < 6.0:
            report['problems'].append(
                f'jump cut: {previous.name} -> {current.name} repeats framing')
        # Screen direction must stay consistent for the same subject.
        a = report['screen_direction'].get(previous.name, 0.0)
        b = report['screen_direction'].get(current.name, 0.0)
        if same_subject and a * b < 0 and abs(a) > 3 and abs(b) > 3:
            report['problems'].append(
                f'screen direction flips: {previous.name} -> {current.name}')
    report['ok'] = not report['problems']
    return report
