"""The studio scene: actors, camera, world and props evaluated together.

``StudioScene`` is the thing a renderer talks to. It steps forward in time, one
frame at a time, and owns every decision the film needs:

* which actor is on camera (from the planned shot list),
* where the camera stands, what it frames and how it avoids being blocked,
* what each actor is doing (path, speed, gaze, hands),
* the props an actor can touch, and whether the touch is actually a contact.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, cos, degrees, hypot, isfinite, pi, sin
from typing import Iterable, Sequence

import numpy as np

from أساس_التحريك_الواقعي import V3

from .actors import Actor, ActorFrame, ActorSet, ActorSpec
from .camera import CameraPose
from .environment import EnvironmentItem, WorldEnvironment
from .gltf_asset import GLB
from .screenplay import PlannedShot, action_line, camera_side, plan_shots, Beat
from .studio_camera import ShotSpec, StudioCamera, SubjectSample


@dataclass(frozen=True)
class Prop:
    """A solid, axis-aligned box on the ground that characters can act with."""
    name: str
    center: V3
    size: V3 = (0.9, 0.5, 0.72)
    kind: str = 'table'

    @property
    def top_z(self) -> float:
        return self.center[2] + self.size[2] * 0.5

    @property
    def top_center(self) -> V3:
        return (self.center[0], self.center[1], self.top_z)

    def contains(self, point: V3, tolerance: float = 0.0) -> bool:
        dx = abs(point[0] - self.center[0]) - self.size[0] * 0.5
        dy = abs(point[1] - self.center[1]) - self.size[1] * 0.5
        dz = abs(point[2] - self.center[2]) - self.size[2] * 0.5
        return dx <= tolerance and dy <= tolerance and dz <= tolerance

    def near_point(self, point: V3, margin: float = 0.0) -> V3:
        """Closest point on the top surface to ``point``, pulled inward by margin."""
        half_x = self.size[0] * 0.5 - margin
        half_y = self.size[1] * 0.5 - margin
        x = min(max(point[0], self.center[0] - half_x), self.center[0] + half_x)
        y = min(max(point[1], self.center[1] - half_y), self.center[1] + half_y)
        return (float(x), float(y), self.top_z)

    def distance_to(self, point: V3) -> float:
        """Distance from a point to the box surface (negative inside)."""
        d = np.abs(np.asarray(point, dtype=float) - np.asarray(self.center, dtype=float)) \
            - np.asarray(self.size, dtype=float) * 0.5
        outside = np.maximum(d, 0.0)
        return float(np.linalg.norm(outside) + min(0.0, float(np.max(d))))


@dataclass
class StudioFrame:
    time: float
    camera: CameraPose
    environment: tuple[EnvironmentItem, ...]
    lights: tuple
    humans: dict
    actors: dict
    subject: str
    shot_name: str
    framing: dict
    balance: dict
    props: tuple[Prop, ...] = ()
    telemetry: dict = field(default_factory=dict)


class StudioScene:
    """Multiple actors, a directed camera, props and a shot list."""

    def __init__(self, asset: GLB, specs: Sequence[ActorSpec], beats: Sequence[Beat],
                 seed: int = 2026, width: int = 1280, height: int = 720,
                 ground_z: float = 0.013, props: Sequence[Prop] = (),
                 occlusion_check: bool = True, corridor: float = 4.5):
        if not specs:
            raise ValueError('a scene needs at least one actor')
        if not beats:
            raise ValueError('a scene needs at least one shot')
        self.asset = asset
        self.width, self.height = int(width), int(height)
        self.ground_z = float(ground_z)
        self.actors = ActorSet([Actor(asset, spec, ground_z=ground_z) for spec in specs])
        self.shots: list[PlannedShot] = plan_shots(beats)
        self.duration = self.shots[-1].end
        self.camera = StudioCamera(width, height)
        self.world = WorldEnvironment(seed=seed, radius=40.0)
        self.props = tuple(props)
        self.occlusion_check = bool(occlusion_check)
        self.corridor = float(corridor)
        self._time = -1.0
        self._active: PlannedShot | None = None
        self._samples: dict[str, list[dict]] = {}
        self._telemetry = {'occlusion_swerves': 0, 'shots': 0}

    # -- shots -----------------------------------------------------------
    def shot_at(self, time: float) -> PlannedShot:
        for shot in self.shots:
            if time < shot.end - 1e-9:
                return shot
        return self.shots[-1]

    def _activate(self, shot: PlannedShot, time: float) -> None:
        if self._active is not shot:
            self.camera.cut_to(shot.spec, time, shot.beat.subject)
            self._active = shot
            self._telemetry['shots'] += 1

    # -- occlusion -------------------------------------------------------
    def _blockers(self, camera: V3, subject: V3) -> list[tuple[V3, float, float]]:
        """Trees that could stand between the lens and the subject."""
        blockers = []
        for item in self.world.visible(camera, subject):
            if item.kind != 'tree':
                continue
            base = item.position
            if hypot(base[0] - camera[0], base[1] - camera[1]) > 26.0:
                continue
            blockers.append((base, item.scale[0] * 0.16, item.scale[2]))
        return blockers

    def _clear_line(self, camera: V3, subject: V3) -> bool:
        if not self.occlusion_check:
            return True
        a = np.asarray(camera, dtype=float)
        b = np.asarray(subject, dtype=float)
        segment = b - a
        length = float(np.linalg.norm(segment))
        if length < 1e-6:
            return True
        direction = segment / length
        for base, radius, height in self._blockers(camera, subject):
            rel = np.asarray(base, dtype=float) - a
            along = float(np.dot(rel, direction))
            if not 0.5 < along < length - 0.5:
                continue
            closest = a + direction * along
            horizontal = hypot(closest[0] - base[0], closest[1] - base[1])
            if horizontal < radius and closest[2] < base[2] + height:
                return False
        return True

    def _keep_in_corridor(self, pose: CameraPose) -> tuple[CameraPose, bool]:
        """Do not shoot from inside the tree belt.

        Sliding the camera *along its own sight line* keeps the aim identical,
        so the subject stays framed; the shot simply gets closer.
        """
        position = np.asarray(pose.position, dtype=float)
        look = np.asarray(pose.look_at, dtype=float)
        if abs(position[1]) <= self.corridor:
            return pose, False
        offset = position - look
        if abs(offset[1]) < 1e-6:
            return pose, False
        limit = self.corridor if position[1] > 0 else -self.corridor
        ratio = (limit - look[1]) / offset[1]
        if not 0.25 < ratio < 1.0:
            return pose, False
        moved = look + offset * ratio
        return CameraPose(tuple(float(v) for v in moved), pose.look_at), True

    def _foreground_blocked(self, camera: V3, subject: V3) -> bool:
        """True when a bench, shrub or lamp sits between the lens and the subject.

        Close foreground clutter is what makes an otherwise correct shot look
        amateur: the camera moves a few degrees rather than shooting through it.
        """
        a = np.asarray(camera, dtype=float)
        b = np.asarray(subject, dtype=float)
        segment = b - a
        length = float(np.linalg.norm(segment))
        if length < 1e-6:
            return True
        direction = segment / length
        for item in self.world.visible(camera, subject):
            if item.kind not in ('bench', 'shrub', 'lamp', 'tree'):
                continue
            rel = np.asarray(item.position, dtype=float) - a
            along = float(np.dot(rel, direction))
            if not 0.4 < along < min(3.2, length - 1.0):
                continue
            closest = a + direction * along
            radius = 1.05 if item.kind == 'bench' else (0.55 if item.kind == 'shrub' else 0.35)
            if item.kind == 'tree':
                radius = 0.6
            if hypot(closest[0] - item.position[0], closest[1] - item.position[1]) < radius:
                return True
        return False

    # -- stepping --------------------------------------------------------
    def step(self, time: float, dt: float = 1 / 24) -> StudioFrame:
        if not isfinite(time) or time < self._time - 1e-9:
            raise ValueError('StudioScene must be stepped forward in time')
        self._time = time
        shot = self.shot_at(time)
        self._activate(shot, time)
        actor_frames = self.actors.evaluate(time)
        subject_name = shot.beat.subject
        if subject_name not in actor_frames:
            raise KeyError(f'shot {shot.name!r} follows unknown actor {subject_name!r}')
        subject = actor_frames[subject_name]
        sample = SubjectSample(subject.name, tuple(subject.human.body.root.position),
                               tuple(subject.head), tuple(subject.forward),
                               tuple(subject.human.body.root.velocity))
        # Framing first, then a check that nothing blocks the lens.
        previous_pose = self.camera.pose
        pose = self.camera.update(time, dt, sample)
        pose, clamped = self._keep_in_corridor(pose)
        trial_pose = None
        if clamped:
            self._telemetry['corridor_clamps'] = self._telemetry.get('corridor_clamps', 0) + 1
        if not self._clear_line(pose.position, subject.head) \
                or self._foreground_blocked(pose.position, subject.head):
            for offset in (8.0, -8.0, 16.0, -16.0, 24.0, -24.0):
                original = self.camera.shot.spec
                self.camera.shot.spec = ShotSpec(
                    original.name, original.size, original.angle + np.radians(offset),
                    original.height, original.distance, original.move, original.duration,
                    original.target_height, original.lead_room, original.thirds,
                    original.fov, original.transition, original.subject)
                trial = self.camera._desired(sample, time, self.camera.shot_progress(time))
                self.camera.shot.spec = original
                if self._clear_line(trial.position, subject.head) \
                        and not self._foreground_blocked(trial.position, subject.head):
                    pose = trial
                    trial_pose = trial
                    self._telemetry['occlusion_swerves'] += 1
                    break
        # The occlusion swerve and the corridor clamp both used to *teleport* the
        # camera (measured: 2.4 m in one frame, 142 deg of pan, inside a shot).
        # They propose a position; the limiter decides how fast the camera may
        # travel to it, so an obstacle becomes a pan instead of a jump.
        if previous_pose is not None:
            pose = self.camera._limit(previous_pose, pose, dt)
            # If the limit itself is what leaves the subject behind an obstacle,
            # this frame is allowed an escape rate (a camera operator whipping
            # round a pillar). A blocked subject reads worse than a fast move,
            # and the count of both is in the summary.
            if trial_pose is not None and (not self._clear_line(pose.position, subject.head)
                                           or self._foreground_blocked(pose.position,
                                                                       subject.head)):
                pose = self.camera._limit(previous_pose, trial_pose, dt,
                                          speed=self.camera.max_speed * 3.0)
                self._telemetry['escape_moves'] = self._telemetry.get('escape_moves', 0) + 1
            self.camera.pose = pose
        if previous_pose is not None:
            travelled = float(np.linalg.norm(np.subtract(pose.position,
                                                         previous_pose.position)))
            self._telemetry['camera_step_max'] = max(
                self._telemetry.get('camera_step_max', 0.0), travelled)
            if travelled > 0.080:
                self._telemetry['camera_snaps'] = self._telemetry.get('camera_snaps', 0) + 1
        blocked = (not self._clear_line(pose.position, subject.head)) or \
            self._foreground_blocked(pose.position, subject.head)
        self._telemetry['blocked_frames'] = self._telemetry.get('blocked_frames', 0) + (1 if blocked else 0)
        framing = self.camera.framing(pose, tuple(subject.head),
                                      (subject.human.body.root.position[0],
                                       subject.human.body.root.position[1], self.ground_z))
        line = action_line(np.asarray(subject.human.body.root.position),
                           np.asarray((actor_frames[sorted(actor_frames)[0]].human.body.root.position)))
        side = camera_side(pose.position, line[0], line[1])
        self._samples.setdefault(shot.name, []).append({
            'camera': pose.position, 'subject': subject.human.body.root.position,
            'subject_forward': subject.forward, 'side': side,
            'size': shot.beat.size, 'time': time, 'inside': framing['inside'],
            'head_inside': framing['head_inside']})
        environment = self.world.visible(pose.position, subject.human.body.root.position)
        if self.props:
            environment = environment + tuple(
                EnvironmentItem(f'{int(prop.center[0] // self.world.chunk_length)}:prop:{index}',
                                'block', prop.center, prop.size)
                for index, prop in enumerate(self.props)
                if abs(prop.center[0] - subject.human.body.root.position[0]) < 24.0)
        lights = self.world.light_positions(pose.position, subject.human.body.root.position)
        balance = {name: (frame.human.balance.as_dict() if frame.human.balance else None)
                   for name, frame in actor_frames.items()}
        return StudioFrame(time, pose, environment, lights,
                           {name: frame.human for name, frame in actor_frames.items()},
                           actor_frames, subject_name, shot.name, framing, balance,
                           self.props,
                           dict(self._telemetry, side=side, blocked=blocked,
                                framing_samples=len(self._samples[shot.name])))

    # -- reporting -------------------------------------------------------
    def continuity_samples(self) -> dict[str, list[dict]]:
        return {name: rows for name, rows in self._samples.items()}

    def summary(self) -> dict:
        keep = [frame for frame in self._samples.values() for frame in frame]
        inside = sum(1 for frame in keep if frame['inside'])
        head = sum(1 for frame in keep if frame.get('head_inside'))
        return {'frames': len(keep),
                'subject_in_frame': head / max(1, len(keep)),
                'full_body_in_frame': inside / max(1, len(keep)),
                'shots': len(self.shots), 'duration': self.duration,
                'actors': list(self.actors.actors), 'props': len(self.props),
                'occlusion_swerves': self._telemetry['occlusion_swerves'],
                'blocked_frames': self._telemetry.get('blocked_frames', 0),
                'blocked_ratio': self._telemetry.get('blocked_frames', 0) / max(1, len(keep)),
                'corridor_clamps': self._telemetry.get('corridor_clamps', 0),
                'escape_moves': self._telemetry.get('escape_moves', 0),
                'camera_step_max': self._telemetry.get('camera_step_max', 0.0),
                'camera_snaps': self._telemetry.get('camera_snaps', 0)}
