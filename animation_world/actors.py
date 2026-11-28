"""Multiple characters, each with its own path, timing and decisions.

Each actor owns a full rig (rolling-foot contact, calibrated) plus a small
decision layer: where to walk, when to slow down, where to look, when to raise a
hand. Two rules keep it honest:

* a stop is scheduled on a *double support* instant, so no foot ever freezes in
  mid-air - the actor takes his last step and then stands;
* the actors are checked against each other, so their paths never intersect.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, cos, floor, isfinite, pi, sin
from typing import Iterable, Sequence

import numpy as np

from أساس_التحريك_الواقعي import V3

from .advanced_rig import RigOptions, RollingHumanRig
from .contact_calibration import build_calibrated_rig
from .gltf_asset import GLB
from .root_motion import CubicPath, RootMotion, RootState, SpeedProfile


# ---------------------------------------------------------------------------
# stop timing
# ---------------------------------------------------------------------------
def double_support_window(stride: float, stance: float) -> tuple[float, float]:
    """The phase window (fractions of the stride) where both feet are planted."""
    if stride <= 0 or not 0.5 < stance < 1:
        raise ValueError('invalid gait geometry')
    return 0.5, stance


def double_support_distance(distance: float, stride: float, stance: float) -> float:
    """Distance at which both feet are planted, aimed at the middle of the window.

    Aiming at the middle matters: the window edge is a floating-point cliff, and a
    walker stopped a nanometre on the wrong side leaves one foot in mid-swing for
    the whole pause.
    """
    start, end = double_support_window(stride, stance)
    middle = (start + end) * 0.5
    cycle = floor(distance / stride)
    candidate = stride * (cycle + middle)
    if candidate < distance - 1e-9:
        candidate = stride * (cycle + 1 + middle)
    return candidate


def align_stop_time(keys: Sequence[tuple[float, float]], stride: float, stance: float,
                    iterations: int = 4) -> list[tuple[float, float]]:
    """Shift a stop (a key where speed reaches zero) onto double support.

    The whole deceleration block is translated in time, not stretched: a walker
    who is told to stop slightly further on simply starts slowing down later and
    takes one more step. That keeps the profile's shape and makes the fixed point
    converge, so no foot is ever left hanging in the air.
    """
    keys = [(float(t), float(v)) for t, v in keys]
    for _ in range(max(1, iterations)):
        profile = SpeedProfile(keys)
        moved = False
        for index in range(1, len(keys)):
            if keys[index][1] > 1e-6 or keys[index - 1][1] <= 1e-6:
                continue
            distance = profile.distance_at(keys[index][0])
            target = double_support_distance(distance, stride, stance)
            if abs(target - distance) < 2e-4:
                continue
            speed = max(0.05, keys[index - 1][1])
            delta = (target - distance) / speed
            earliest = keys[index - 2][0] + 0.06 if index >= 2 else 0.0
            if keys[index - 1][0] + delta <= earliest:
                continue
            keys = [(t + delta if position >= index - 1 else t, v)
                    for position, (t, v) in enumerate(keys)]
            moved = True
        if not moved:
            break
    return keys


class PlannedRoot(RootMotion):
    """RootMotion with guaranteed-stop timing."""

    def __init__(self, path: CubicPath, speed_mps: float, stride: float, stance: float,
                 keys: Sequence[tuple[float, float]] | None = None):
        self.stride, self.stance = float(stride), float(stance)
        profile = None
        if keys:
            aligned = align_stop_time(keys, self.stride, self.stance)
            self.aligned_keys = aligned
            profile = SpeedProfile(aligned)
        else:
            self.aligned_keys = None
        super().__init__(path, speed_mps, profile)

    def is_stopped(self, time: float) -> bool:
        if self.speed_profile is None:
            return False
        return self.speed_profile.speed_at(time) < 0.02

    def stopped(self, distance: float) -> bool:
        """True when both feet are planted at this travelled distance."""
        u = (distance / self.stride) % 1.0
        start, end = double_support_window(self.stride, self.stance)
        return start + 1e-4 <= u < end - 1e-4


# ---------------------------------------------------------------------------
# actors
# ---------------------------------------------------------------------------
@dataclass
class LookEvent:
    start: float
    end: float
    target: V3
    weight: float = 1.0


@dataclass
class HandEvent:
    start: float
    end: float
    side: str
    target_offset: V3 = (0.32, 0.05, -0.05)   # relative to the shoulder
    curl: float = 0.35


@dataclass
class PropEvent:
    """Reach for a prop surface; the wrist point is derived from its geometry."""
    start: float
    end: float
    prop: object            # studio_scene.Prop (duck-typed: near_point/top_z)
    side: str = 'left'
    height_m: float = 0.16  # wrist above the touched surface
    margin: float = 0.10
    curl: float = 0.25


@dataclass
class ActorSpec:
    name: str
    path_points: Sequence[V3]
    speed_mps: float = 1.0
    stride_m: float = 0.88
    stance: float = 0.60
    speed_keys: Sequence[tuple[float, float]] | None = None
    look_events: Sequence[LookEvent] = field(default_factory=tuple)
    hand_events: Sequence[HandEvent] = field(default_factory=tuple)
    prop_events: Sequence[PropEvent] = field(default_factory=tuple)
    role: str = 'walker'
    start_time: float = 0.0

    def __post_init__(self) -> None:
        if len(self.path_points) != 4:
            raise ValueError('a path needs four control points')
        if not isfinite(self.speed_mps) or self.speed_mps <= 0:
            raise ValueError('speed must be positive for an actor with a path')


@dataclass
class ActorFrame:
    name: str
    time: float
    human: object
    root: RootState
    head: V3
    feet: tuple[V3, V3]
    forward: V3
    velocity: V3
    look_at: V3 | None
    hand_targets: dict
    finger_curl: dict
    stopped: bool


class Actor:
    """One character: rig + path + decisions."""

    def __init__(self, asset: GLB, spec: ActorSpec, ground_z: float = 0.0,
                 options: RigOptions | None = None):
        self.spec = spec
        self.name = spec.name
        path = CubicPath(spec.path_points)
        self.root = PlannedRoot(path, spec.speed_mps, spec.stride_m, spec.stance,
                                spec.speed_keys)
        self.rig, self.calibration = build_calibrated_rig(
            asset, path=path, speed=spec.speed_mps, ground_z=ground_z,
            stride_m=spec.stride_m, stance=spec.stance, options=options,
            speed_profile=self.root.speed_profile)
        self.ground_z = ground_z

    # -- decisions -------------------------------------------------------
    def look_target(self, time: float) -> V3 | None:
        best = None
        best_weight = 0.0
        for event in self.spec.look_events:
            if event.start <= time <= event.end:
                fade = min(1.0, (time - event.start) / 0.4, (event.end - time) / 0.4)
                weight = event.weight * max(0.0, fade)
                if weight > best_weight:
                    best, best_weight = event.target, weight
        return best

    def hand_targets(self, time: float) -> dict:
        targets = {}
        for event in self.spec.prop_events:
            if not (event.start <= time <= event.end):
                continue
            fade = min(1.0, (time - event.start) / 0.6, (event.end - time) / 0.6)
            if fade <= 0:
                continue
            shoulder = np.asarray(self.rig.evaluate(max(0.0, time)).joints[
                event.side.capitalize() + 'Arm'])
            surface = event.prop.near_point(tuple(shoulder), margin=event.margin)
            level = surface[2] + event.height_m
            blend = 0.35 + 0.65 * fade
            rest = np.asarray(self.rig.evaluate(max(0.0, time)).joints[
                event.side.capitalize() + 'Hand'])
            targets[event.side] = tuple(rest + (np.array((surface[0], surface[1], level)) - rest)
                                        * blend)
        for event in self.spec.hand_events:
            if event.start <= time <= event.end:
                fade = min(1.0, (time - event.start) / 0.5, (event.end - time) / 0.5)
                if fade <= 0:
                    continue
                shoulder = np.asarray(self.rig.evaluate(max(0.0, time)).joints[
                    event.side.capitalize() + 'Arm'])
                targets[event.side] = tuple(shoulder + np.asarray(event.target_offset)
                                            * (0.35 + 0.65 * fade))
        return targets

    def finger_curl(self, time: float) -> dict:
        curls = {}
        for event in self.spec.prop_events:
            if event.start <= time <= event.end:
                fade = min(1.0, (time - event.start) / 0.6, (event.end - time) / 0.6)
                curls[event.side] = max(0.0, event.curl * fade)
        for event in self.spec.hand_events:
            if event.start <= time <= event.end:
                fade = min(1.0, (time - event.start) / 0.5, (event.end - time) / 0.5)
                curls[event.side] = max(0.0, event.curl * fade)
        return curls

    def evaluate(self, time: float) -> ActorFrame:
        look = self.look_target(time)
        hands = self.hand_targets(time)
        curls = self.finger_curl(time)
        human = self.rig.evaluate(time, look_at=look, hand_targets=hands, finger_curl=curls)
        joint = human.joints
        head = joint['Head']
        feet = (joint['LeftFoot'], joint['RightFoot'])
        return ActorFrame(self.name, time, human, human.body.root, head, feet,
                          human.body.root.forward, human.body.root.velocity, look,
                          hands, curls, human.body.root.distance)

    # -- diagnostics -----------------------------------------------------
    def sole_lowest(self, time: float, side: str) -> float:
        frame = self.rig.evaluate(time)
        from types import SimpleNamespace
        from .sole_contact import probe_min_z
        return probe_min_z(SimpleNamespace(skin=frame.skin, model=frame.model),
                           self.rig.probes[side])


class ActorSet:
    """Several actors evaluated together, with a separation check."""

    def __init__(self, actors: Iterable[Actor]):
        self.actors = {actor.name: actor for actor in actors}
        if not self.actors:
            raise ValueError('an ActorSet needs at least one actor')

    def evaluate(self, time: float) -> dict[str, ActorFrame]:
        return {name: actor.evaluate(time) for name, actor in self.actors.items()}

    def bodies(self, time: float) -> dict[str, V3]:
        return {name: actor.rig.evaluate(time).body.root.position
                for name, actor in self.actors.items()}

    def minimum_separation(self, times: Iterable[float]) -> tuple[float, str, str, float]:
        """Closest body-to-body distance over the given times."""
        best = (1e9, '', '', 0.0)
        for time in times:
            positions = self.bodies(float(time))
            names = list(positions)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a = np.asarray(positions[names[i]])
                    b = np.asarray(positions[names[j]])
                    distance = float(np.linalg.norm(a - b))
                    if distance < best[0]:
                        best = (distance, names[i], names[j], float(time))
        return best

    def walked_distances(self, time: float) -> dict[str, float]:
        return {name: actor.rig.evaluate(time).body.root.distance
                for name, actor in self.actors.items()}
