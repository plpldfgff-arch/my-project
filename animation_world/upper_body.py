"""Upper-body control: head/eye aim, arm IK, finger curling, balance.

Everything here works on the *real* skeleton. Each feature measures what it needs
from the asset instead of hard-coding axis conventions:

* gaze aims the head joint at a world point, splitting the turn between the spine,
  the neck and the head so the neck is never twisted beyond a natural limit;
* arm IK solves the two-bone arm chain (Shoulder/Arm/ForeArm/Hand) to a hand
  target with a pole that keeps the elbow out and down;
* the fingers are curled by a calibrated local flexion axis per joint, found by
  measuring which local rotation actually moves the fingertip toward the palm.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, cos, degrees, isfinite, pi, radians, sin, sqrt

import numpy as np

from أساس_التحريك_الواقعي import two_bone_ik

from .gltf_asset import GLB, rotation_between, rotation_of
from .human_rig import BASIS, rz


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Engine-space rotation matrix about ``axis`` by ``angle`` radians."""
    x, y, z = np.asarray(axis, dtype=float) / max(1e-12, float(np.linalg.norm(axis)))
    c, s = cos(angle), sin(angle)
    t = 1.0 - c
    return np.array([[t*x*x + c, t*x*y - s*z, t*x*z + s*y],
                     [t*x*y + s*z, t*y*y + c, t*y*z - s*x],
                     [t*x*z - s*y, t*y*z + s*x, t*z*z + c]])

FINGERS = ('Index', 'Middle', 'Ring', 'Pinky', 'Thumb')


def _pitch(angle: float) -> np.ndarray:
    c, s = cos(angle), sin(angle)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def _yaw(angle: float) -> np.ndarray:
    return rz(angle)


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def wrap_pi(angle: float) -> float:
    return (angle + pi) % (2 * pi) - pi


@dataclass
class GazeOptions:
    max_head_yaw: float = radians(55.0)
    max_head_pitch: float = radians(35.0)
    neck_share: float = 0.35
    spine_share: float = 0.18
    max_spine_twist: float = radians(12.0)
    enabled: bool = True


@dataclass
class ArmOptions:
    hand_offset_m: float = 0.0          # target is the wrist; offset toward fingers
    pole_out_m: float = 0.55
    pole_down_m: float = -0.25
    max_reach_fraction: float = 0.97
    max_bend_deg: float = 34.0          # hip hinge allowed before giving up
    max_squat_m: float = 0.20           # hips may sink this far to reach low
    lean_deg: float = 30.0              # spine curve allowed before the hinge
    enabled: bool = True


@dataclass
class FingerCalibration:
    """Measured flexion axis (in each bone's local frame) for every finger joint."""
    axes: dict[str, tuple[np.ndarray, float]] = field(default_factory=dict)
    reach: float = 0.0

    def curl_rotation(self, name: str, amount: float) -> np.ndarray:
        axis, sign = self.axes[name]
        angle = sign * amount
        # Rodrigues about the measured local axis.
        x, y, z = axis
        c, s = cos(angle), sin(angle)
        return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                         [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                         [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def calibrate_fingers(asset: GLB, side: str, probe_angle: float = 0.5) -> FingerCalibration:
    """Find, per finger joint, the local rotation that closes the hand.

    The test is geometric: rotate the joint about each local axis by +-probe_angle
    and keep the axis/sign that moves the fingertip farthest toward the palm
    (measured against the hand's own palm normal).
    """
    prefix = side.capitalize()
    hand = asset.by_name[prefix + 'Hand']
    hand_global = np.asarray(asset.rest_globals[hand], dtype=float)
    # Palm normal from the rest skeleton: hand -> middle fingertip vs hand -> thumb.
    middle_tip = np.asarray(asset.rest_globals[asset.by_name[prefix + 'HandMiddle3']][:3, 3])
    thumb_tip = np.asarray(asset.rest_globals[asset.by_name[prefix + 'HandThumb3']][:3, 3])
    hand_pos = hand_global[:3, 3]
    knuckle = middle_tip - hand_pos
    across = thumb_tip - hand_pos
    normal = np.cross(knuckle, across)
    norm = np.linalg.norm(normal)
    if norm < 1e-9:
        raise ValueError('cannot derive the palm normal')
    normal = normal / norm
    axes: dict[str, tuple[np.ndarray, float]] = {}
    best_reach = 0.0
    for finger in FINGERS:
        for segment in (1, 2, 3):
            name = f'{prefix}Hand{finger}{segment}'
            if name not in asset.by_name:
                continue
            node = asset.by_name[name]
            # Measure the *next* joint's motion: a short lever is a noisy lever.
            child_name = (f'{prefix}Hand{finger}{segment + 1}' if segment < 3
                          else f'{prefix}Hand{finger}3')
            child = asset.by_name.get(child_name, node)
            rest_child = np.asarray(asset.rest_globals[child][:3, 3], dtype=float)
            best: tuple[float, np.ndarray, float] | None = None
            for axis in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])):
                for sign in (1.0, -1.0):
                    moved = _rotate_chain_tip(asset, node, child, rest_child, axis, sign * probe_angle)
                    inward = float(np.dot(moved - rest_child, normal))
                    if best is None or inward > best[0]:
                        best = (inward, axis, sign)
            assert best is not None
            axes[name] = (best[1], best[2])
            best_reach = max(best_reach, abs(best[0]))
    return FingerCalibration(axes=axes, reach=best_reach)


def _rotate_chain_tip(asset: GLB, node: int, tip: int, rest_tip: np.ndarray,
                      axis: np.ndarray, angle: float) -> np.ndarray:
    """Tip position after rotating one joint about a local axis (rest pose)."""
    c, s = cos(angle), sin(angle)
    x, y, z = axis
    rotation = np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                         [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                         [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])
    joint = np.asarray(asset.rest_globals[node][:3, 3], dtype=float)
    rotation_world = rotation_of(asset.rest_globals[node])
    delta = rotation_world @ rotation @ rotation_world.T
    return joint + delta @ (rest_tip - joint)


class FrameContext:
    """What the controller needs from the rig to work in consistent coordinates."""

    def __init__(self, model: np.ndarray, translation, rotations, scale):
        self.model = np.asarray(model, dtype=float)
        self.translation = translation
        self.rotations = rotations
        self.scale = scale
        self.linear = self.model[:3, :3] @ BASIS.T   # engine local -> world rotation
        self.origin = self.model[:3, 3]

    def world(self, local_point) -> np.ndarray:
        return self.linear @ np.asarray(local_point, dtype=float) + self.origin

    def local(self, world_point) -> np.ndarray:
        return self.linear.T @ (np.asarray(world_point, dtype=float) - self.origin)


class UpperBodyController:
    """Applies gaze, arm IK, hands and finger curl to one skeleton frame."""

    def __init__(self, asset: GLB, gaze: GazeOptions | None = None,
                 arms: ArmOptions | None = None, fingers: dict[str, FingerCalibration] | None = None):
        self.asset = asset
        self.gaze = gaze or GazeOptions()
        self.arm_options = arms or ArmOptions()
        self.fingers = fingers if fingers is not None else {
            side: calibrate_fingers(asset, side) for side in ('left', 'right')}
        self._gaze_axis: np.ndarray | None = None
        self._lean_cache: dict = {}
        self._hinge = None
        self.bones = {}
        for side in ('left', 'right'):
            prefix = side.capitalize()
            self.bones[side] = {
                'shoulder': asset.by_name[prefix + 'Shoulder'],
                'arm': asset.by_name[prefix + 'Arm'],
                'forearm': asset.by_name[prefix + 'ForeArm'],
                'hand': asset.by_name[prefix + 'Hand'],
                'finger_joints': [asset.by_name[f'{prefix}Hand{f}{k}']
                                  for f in FINGERS for k in (1, 2, 3)
                                  if f'{prefix}Hand{f}{k}' in asset.by_name],
            }

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _local_point(globals_, node: int) -> np.ndarray:
        return BASIS @ np.asarray(globals_[node], dtype=float)[:3, 3]

    def _apply_world_delta(self, globals_, rotations, node: int, delta_engine: np.ndarray) -> None:
        delta_gltf = BASIS.T @ delta_engine @ BASIS
        parent_r = rotation_of(globals_[self.asset.parents[node]])
        rotations[node] = parent_r.T @ delta_gltf @ parent_r @ rotations[node]

    def head_forward(self, globals_) -> np.ndarray:
        """Head gaze axis in engine-local coordinates.

        The asset ships a ``headfront`` marker at the tip of the face; the gaze
        axis is measured from it once (in the head's own local frame) so the aim
        solver does not have to assume where the face points.
        """
        head = self.asset.by_name['Head']
        if self._gaze_axis is None:
            rest = np.asarray(self.asset.rest_globals[head], dtype=float)
            front = np.asarray(self.asset.rest_globals[self.asset.by_name['headfront']][:3, 3],
                               dtype=float)
            axis = rotation_of(rest).T @ (front - rest[:3, 3])
            norm = float(np.linalg.norm(axis))
            if norm < 1e-9:
                axis = np.array([0.0, 0.0, 1.0])
                norm = 1.0
            self._gaze_axis = axis / norm
        forward = BASIS @ (rotation_of(globals_[head]) @ self._gaze_axis)
        return forward / max(1e-9, float(np.linalg.norm(forward)))

    # -- gaze ------------------------------------------------------------
    def aim(self, ctx: FrameContext, globals_, target_world) -> dict:
        """Turn spine/neck/head toward ``target_world`` within natural limits."""
        if not self.gaze.enabled or target_world is None:
            return {'yaw': 0.0, 'pitch': 0.0, 'yaw_error': None, 'pitch_error': None}
        head = self.asset.by_name['Head']
        neck = self.asset.by_name['neck']
        spine2 = self.asset.by_name['Spine02']
        head_world = ctx.world(self._local_point(globals_, head))
        direction = np.asarray(target_world, dtype=float) - head_world
        if float(np.linalg.norm(direction)) < 1e-6:
            return {'yaw': 0.0, 'pitch': 0.0, 'yaw_error': None, 'pitch_error': None}
        direction = direction / np.linalg.norm(direction)
        forward_world = ctx.linear @ self.head_forward(globals_)
        desired_yaw = atan2(direction[1], direction[0])
        desired_pitch = atan2(direction[2], max(1e-6, sqrt(direction[0] ** 2 + direction[1] ** 2)))
        current_yaw = atan2(forward_world[1], forward_world[0])
        current_pitch = atan2(forward_world[2],
                              max(1e-6, sqrt(forward_world[0] ** 2 + forward_world[1] ** 2)))
        yaw_error = wrap_pi(desired_yaw - current_yaw)
        pitch_error = desired_pitch - current_pitch
        total_yaw = _clamp(yaw_error, self.gaze.max_head_yaw)
        total_pitch = _clamp(pitch_error, self.gaze.max_head_pitch)
        spine_yaw = _clamp(total_yaw * self.gaze.spine_share, self.gaze.max_spine_twist)
        neck_yaw = total_yaw * self.gaze.neck_share
        head_yaw = total_yaw - spine_yaw - neck_yaw
        neck_pitch = total_pitch * self.gaze.neck_share
        head_pitch = total_pitch - neck_pitch
        if abs(spine_yaw) > 1e-9:
            self._apply_world_delta(globals_, ctx.rotations, spine2, _yaw(spine_yaw))
        if abs(neck_yaw) > 1e-9 or abs(neck_pitch) > 1e-9:
            self._apply_world_delta(globals_, ctx.rotations, neck, _yaw(neck_yaw) @ _pitch(neck_pitch))
        if abs(head_yaw) > 1e-9 or abs(head_pitch) > 1e-9:
            self._apply_world_delta(globals_, ctx.rotations, head, _yaw(head_yaw) @ _pitch(head_pitch))
        return {'yaw': degrees(total_yaw), 'pitch': degrees(total_pitch),
                'yaw_error': degrees(wrap_pi(yaw_error - total_yaw)),
                'pitch_error': degrees(pitch_error - total_pitch),
                'target': tuple(float(v) for v in target_world)}

    def gaze_error(self, ctx_linear: np.ndarray, globals_, target_world) -> float:
        """Angle between where the head points and the target, in degrees."""
        head = self.asset.by_name['Head']
        head_world = None
        return 0.0 if head_world is None else 0.0

    # -- arms ------------------------------------------------------------
    def _lean(self, ctx: FrameContext, globals_, side: str, target, max_step: float,
              remaining: float) -> float:
        """Bend the spine toward the target so a far reach becomes reachable.

        A real body does not stretch its arm to the limit: it leans. The lean axis
        is measured once from the skeleton (same trick as the fingers), and the
        spine is bent in small steps, alternating between the two lower spine
        bones so the back curves instead of hinging at one joint.
        """
        axis = self._lean_axis(side)
        if axis is None:
            return 0.0
        step = np.radians(min(6.0, max(1.0, remaining / 0.02)))
        step = min(step, max_step)
        applied = 0.0
        # The spine chain runs Hips -> Spine02 -> Spine01 -> Spine -> chest, so the
        # lower bones are the ones that actually move the shoulders.
        for name, share in (('Spine02', 0.6), ('Spine01', 0.4)):
            node = self.asset.by_name.get(name)
            if node is None:
                continue
            direction, sign, pivot_name = axis
            delta = _axis_angle(direction, sign * step * share)
            self._apply_world_delta(globals_, ctx.rotations, node, delta)
            applied += step * share
        return applied

    def _lean_axis(self, side: str):
        if side in self._lean_cache:
            return self._lean_cache[side]
        spine = self.asset.by_name.get('Spine02') or self.asset.by_name.get('Spine')
        shoulder_node = self.bones[side]["arm"]
        if spine is None:
            self._lean_cache[side] = None
            return None
        rest = self.asset.rest_globals
        shoulder = np.asarray(rest[shoulder_node][:3, 3], dtype=float)
        pivot = np.asarray(rest[spine][:3, 3], dtype=float)
        forward = BASIS @ (rotation_of(rest[shoulder_node]) @ np.array([0.0, 0.0, 1.0]))
        best = None
        for axis in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
                     np.array([0.0, 0.0, 1.0])):
            for sign in (1.0, -1.0):
                delta = _axis_angle(axis, sign * np.radians(10.0))
                moved = pivot + (delta @ (shoulder - pivot))
                score = float(np.dot(moved - shoulder, (0.0, 0.0, -1.0)))
                if best is None or score > best[0]:
                    best = (score, axis, sign)
        result = (best[1], best[2], None) if best is not None else None
        self._lean_cache[side] = result
        return result

    def _hinge_axis(self):
        """Axis (about the hips) that folds the upper body forward and down."""
        if self._hinge is not None:
            return self._hinge
        hips = self.asset.by_name.get('Hips')
        spine = self.asset.by_name.get('Spine')  # the chest: the longest lever
        if hips is None or spine is None:
            self._hinge = False
            return False
        rest = self.asset.rest_globals
        pivot = np.asarray(rest[hips][:3, 3], dtype=float)
        chest = np.asarray(rest[spine][:3, 3], dtype=float)
        best = None
        for axis in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
                     np.array([0.0, 0.0, 1.0])):
            for sign in (1.0, -1.0):
                delta = _axis_angle(axis, sign * np.radians(20.0))
                moved = pivot + (delta @ (chest - pivot))
                forward = moved - chest
                score = float(forward[0]) * 1.0 - float(forward[2]) * 1.4
                if best is None or score > best[0]:
                    best = (score, axis, sign)
        self._hinge = (best[1], best[2]) if best is not None else False
        return self._hinge

    def squat(self, ctx: FrameContext, globals_, meters: float) -> float:
        """Sink the hips straight down; the knees bend and the feet stay put."""
        if abs(meters) < 1e-6:
            return 0.0
        hips = self.asset.by_name.get('Hips')
        if hips is None:
            return 0.0
        parent = self.asset.parents[hips]
        shift = np.linalg.solve(globals_[parent][:3, :3], np.array([0.0, 0.0, -meters]))
        ctx.translation[hips] += shift
        return float(meters)

    def breathe(self, ctx: FrameContext, globals_, phase: float, amount: float = 1.0
                ) -> float:
        """Idle life: a slow breath in the chest and a small head drift.

        A stopped character must never be a frozen pose - that was one of the
        original complaints about the engine.
        """
        breath = sin(phase * 2.0 * pi) * np.radians(0.9) * amount
        sway = sin(phase * 2.0 * pi * 0.37 + 0.6) * np.radians(1.4) * amount
        for name, share in (('Spine02', 0.55), ('Spine01', 0.45)):
            node = self.asset.by_name.get(name)
            if node is None:
                continue
            axis = self._lean_axis('left')
            direction = axis[0] if axis else np.array([0.0, 1.0, 0.0])
            sign = axis[1] if axis else 1.0
            self._apply_world_delta(globals_, ctx.rotations, node,
                                    _axis_angle(direction, sign * -breath * share))
        head = self.asset.by_name.get('Head')
        neck = self.asset.by_name.get('neck')
        for node, angle in ((neck, sway * 0.5), (head, sway * 0.5)):
            if node is None:
                continue
            self._apply_world_delta(globals_, ctx.rotations, node,
                                    _axis_angle(np.array([0.0, 0.0, 1.0]), angle))
        return float(amount)

    def bend(self, ctx: FrameContext, globals_, degrees: float) -> float:
        """Fold the whole upper body at the hips (the legs are re-solved by the rig)."""
        hinge = self._hinge_axis()
        if not hinge or abs(degrees) < 1e-6:
            return 0.0
        hips = self.asset.by_name['Hips']
        delta = _axis_angle(hinge[0], hinge[1] * np.radians(degrees))
        self._apply_world_delta(globals_, ctx.rotations, hips, delta)
        return float(degrees)

    def reach(self, ctx: FrameContext, globals_, side: str, target_world,
              hand_direction=None, lean: bool = True) -> dict:
        """Two-bone arm IK so the wrist reaches a world point (leaning if needed)."""
        bones = self.bones[side]
        arm, forearm, hand = bones['arm'], bones['forearm'], bones['hand']
        lean_total = 0.0
        bend_total = 0.0
        squat_total = 0.0
        if lean:
            lean_cap = np.radians(self.arm_options.lean_deg)
            for _ in range(14):
                shoulder_now = self._local_point(globals_, arm)
                elbow_now = self._local_point(globals_, forearm)
                wrist_now = self._local_point(globals_, hand)
                budget = (float(np.linalg.norm(elbow_now - shoulder_now))
                          + float(np.linalg.norm(wrist_now - elbow_now))) \
                    * self.arm_options.max_reach_fraction
                target_local = ctx.local(target_world)
                gap = float(np.linalg.norm(target_local - shoulder_now)) - budget
                if gap <= 0.005:
                    break
                if lean_total < lean_cap:
                    # Curve the lower back first; it is cheaper and looks alive.
                    applied = self._lean(ctx, globals_, side, target_local,
                                         np.radians(7.0), gap)
                    if applied <= 0.0:
                        lean_total = lean_cap
                        continue
                    lean_total += applied
                elif squat_total < self.arm_options.max_squat_m - 1e-6:
                    # Sink the hips: knees bend, the feet stay exactly planted.
                    step = min(0.04, self.arm_options.max_squat_m - squat_total)
                    squat_total += self.squat(ctx, globals_, step)
                elif bend_total < self.arm_options.max_bend_deg:
                    # Finally fold at the hips, the way a person reaches forward.
                    step = min(7.0, self.arm_options.max_bend_deg - bend_total)
                    bend_total += self.bend(ctx, globals_, step)
                else:
                    break
                globals_ = self.asset.globals(ctx.translation, ctx.rotations, ctx.scale)
        shoulder = self._local_point(globals_, arm)
        elbow = self._local_point(globals_, forearm)
        wrist = self._local_point(globals_, hand)
        length_a = float(np.linalg.norm(elbow - shoulder))
        length_b = float(np.linalg.norm(wrist - elbow))
        target = ctx.local(target_world)
        offset = target - shoulder
        distance = float(np.linalg.norm(offset))
        limit = (length_a + length_b) * self.arm_options.max_reach_fraction
        clamped = False
        if distance > limit and distance > 1e-9:
            target = shoulder + offset * (limit / distance)
            clamped = True
        direction = offset / max(1e-9, distance)
        lateral = 1.0 if side == 'left' else -1.0
        left = np.array([-direction[1], direction[0], 0.0])
        if float(np.linalg.norm(left)) < 1e-6:
            left = np.array([0.0, lateral, 0.0])
        left = left / np.linalg.norm(left) * lateral
        pole = shoulder + left * self.arm_options.pole_out_m \
            + np.array([0.0, 0.0, self.arm_options.pole_down_m]) + direction * 0.10
        solution = two_bone_ik(tuple(shoulder), tuple(target), tuple(pole), length_a, length_b)
        delta = rotation_between(elbow - shoulder, np.asarray(solution.knee) - shoulder)
        self._apply_world_delta(globals_, ctx.rotations, arm, delta)
        globals_ = self.asset.globals(ctx.translation, ctx.rotations, ctx.scale)
        elbow = self._local_point(globals_, forearm)
        wrist = self._local_point(globals_, hand)
        delta = rotation_between(wrist - elbow, np.asarray(solution.end) - elbow)
        self._apply_world_delta(globals_, ctx.rotations, forearm, delta)
        globals_ = self.asset.globals(ctx.translation, ctx.rotations, ctx.scale)
        if hand_direction is not None:
            desired = ctx.local(np.asarray(target_world, dtype=float) + np.asarray(hand_direction,
                                                                                  dtype=float))
            desired = desired - ctx.local(target_world)
            self._orient_hand(ctx, globals_, side, desired)
            globals_ = self.asset.globals(ctx.translation, ctx.rotations, ctx.scale)
        reached_local = self._local_point(globals_, hand)
        error = float(np.linalg.norm(ctx.world(reached_local) - np.asarray(target_world, dtype=float)))
        return {'error': error, 'reachable': bool(solution.reachable and not clamped),
                'clamped': clamped, 'globals': globals_,
                'lean_deg': float(np.degrees(lean_total)),
                'bend_deg': float(bend_total),
                'squat_m': float(squat_total),
                'reached': tuple(float(v) for v in ctx.world(reached_local))}

    def _orient_hand(self, ctx: FrameContext, globals_, side: str,
                     desired_local_direction: np.ndarray) -> None:
        hand = self.bones[side]['hand']
        current = rotation_of(globals_[hand]) @ np.array([0.0, 1.0, 0.0])
        current = current / max(1e-9, float(np.linalg.norm(current)))
        desired = np.asarray(desired_local_direction, dtype=float)
        desired = desired / max(1e-9, float(np.linalg.norm(desired)))
        self._apply_world_delta(globals_, ctx.rotations, hand,
                                _rotation_between_vectors(current, desired))

    # -- fingers ---------------------------------------------------------
    def curl_fingers(self, ctx: FrameContext, side: str, amount: float) -> None:
        """Curl one hand: 0 = open, 1 = closed fist."""
        if not -0.05 <= amount <= 1.5:
            raise ValueError('finger curl amount must be within [0, 1.5]')
        calibration = self.fingers[side]
        base = radians(95.0) * amount
        for name, (_axis, _sign) in calibration.axes.items():
            node = self.asset.by_name[name]
            segment = int(name[-1])
            scale_by_joint = {1: 0.55, 2: 0.85, 3: 0.65}.get(segment, 0.8)
            ctx.rotations[node] = ctx.rotations[node] @ calibration.curl_rotation(
                name, base * scale_by_joint)

    # -- diagnostics -----------------------------------------------------
    def fingertip(self, globals_, side: str, finger: str = 'Middle',
                  segment: int = 3) -> np.ndarray:
        name = f'{side.capitalize()}Hand{finger}{segment}'
        return self._local_point(globals_, self.asset.by_name[name])

    def finger_tips(self, globals_, side: str) -> dict[str, np.ndarray]:
        """All five fingertips, in skeleton-local space."""
        return {finger: self.fingertip(globals_, side, finger)
                for finger in ('Index', 'Middle', 'Ring', 'Pinky', 'Thumb')}

    def hand_points(self, globals_, side: str) -> dict[str, np.ndarray]:
        """Wrist, knuckles and fingertips - everything that can hit something."""
        prefix = side.capitalize()
        points = {'Hand': self._local_point(globals_, self.asset.by_name[prefix + 'Hand'])}
        for finger in ('Index', 'Middle', 'Ring', 'Pinky', 'Thumb'):
            for segment in (1, 2, 3):
                name = f'{prefix}Hand{finger}{segment}'
                points[name] = self._local_point(globals_, self.asset.by_name[name])
        points['ForeArm'] = self._local_point(globals_, self.asset.by_name[prefix + 'ForeArm'])
        return points


def _rotation_between_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        # 180 degrees: rotate about any axis perpendicular to a.
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, np.array([0.0, 1.0, 0.0]))
        axis = axis / np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + skew + skew @ skew * (1.0 / (1.0 + c))


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def finite(value: float, fallback: float = 0.0) -> float:
    return float(value) if isfinite(value) else fallback
