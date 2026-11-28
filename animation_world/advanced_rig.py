"""Rig that drives the real skeleton with rolling-foot contact.

``HumanIKRig`` pinned an ankle point; this rig uses ``RollingGait`` samples to
place the ankle, orients the foot (heading + heel-to-toe pitch), counter-rotates
the toe joint so the toes stay flat while the heel lifts, and finally closes the
contact gap measured on skinned sole probes.

The rest of the skeleton still comes from the authored clip. Later stages of this
module add head/eye aiming, arm IK and balance on top of the same frame assembly.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, exp, log, sqrt
from types import SimpleNamespace
from typing import Mapping

import numpy as np

from أساس_التحريك_الواقعي import V3, two_bone_ik

from .foot_roll import FootRollSample
from .gltf_asset import GLB, rotation_between, rotation_of
from .human_rig import BASIS, HumanFrame, HumanIKRig, rz
from .rolling_gait import RollingGait
from .balance import balance_report, support_polygon, polygon_margin
from .sole_contact import SoleProbes, build_all_probes, probe_min_z, subsample
from .upper_body import FrameContext, GazeOptions, ArmOptions, UpperBodyController


@dataclass
class RigOptions:
    """Contact and body-plasticity switches for one character."""
    rolling_feet: bool = True
    toe_articulation: bool = True
    contact_closure: bool = True
    contact_clearance: float = 0.0015
    contact_margin: float = 0.0
    pelvis_raise_m: float = 0.055
    pelvis_drop_m: float = 0.10
    reach_margin: float = 0.94
    upper_body: bool = True
    balance_shift: bool = True
    balance_margin_m: float = 0.02
    max_balance_shift_m: float = 0.03
    coarse_probes: int = 96
    idle_motion: bool = True
    # The source walk clip whips its arms: the hand peaks at 5.4 m/s in clip
    # time (measured), five times a plausible arm swing. The arms are therefore
    # rebuilt from the gait instead of copied from the clip.
    arm_swing: bool = True
    arm_swing_blend: float = 0.80        # how far to pull the clip arm toward rest
    arm_swing_gain: float = 1.05         # rad of arm swing per metre of leg swing
    arm_rest_blend: float = 1.0
    idle_rate_hz: float = 0.22
    lower_body_m: float = 0.02
    clip_phase_offset: float = 0.25
    max_foot_pitch: float = 0.55



def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation about a unit axis."""
    axis = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3)
    x, y, z = axis / norm
    c, s = np.cos(angle), np.sin(angle)
    k = 1.0 - c
    return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s],
                     [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
                     [z * x * k - y * s, z * y * k + x * s, c + z * z * k]])


def _slerp_rot(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Rotate ``a`` toward ``b`` by ``t`` along the shortest arc."""
    r = np.asarray(a).T @ np.asarray(b)
    angle = np.arccos(np.clip((np.trace(r) - 1.0) * 0.5, -1.0, 1.0))
    if angle < 1e-6:
        return np.asarray(b, dtype=float)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    axis /= max(1e-9, float(np.linalg.norm(axis)))
    return np.asarray(a, dtype=float) @ _axis_angle(axis, angle * t)


class RollingHumanRig(HumanIKRig):
    """Same skeleton and clip as the original rig, with rolling foot contact."""

    def __init__(self, asset: GLB, walk: RollingGait, options: RigOptions | None = None,
                 probes: dict[str, SoleProbes] | None = None):
        self.options = options or RigOptions()
        super().__init__(asset, walk, lower_body_m=self.options.lower_body_m,
                         clip_phase_offset=self.options.clip_phase_offset,
                         pelvis_raise_m=self.options.pelvis_raise_m)
        self.rolling_walk = walk
        self.ground_z = float(walk.ground_z)
        self.foot_rest_engine = {side: BASIS @ rest for side, rest in self.foot_rest.items()}
        self.probes = probes or (build_all_probes(asset) if self.options.contact_closure else {})
        # Iterating on 3275 probe vertices is what made this rig slow; the
        # correction loop only needs a representative subset.
        self.coarse = ({side: subsample(set_, self.options.coarse_probes)
                        for side, set_ in self.probes.items()} if self.probes else {})
        self._toe_rest_gltf = {side: rotation_of(asset.rest_globals[n[3]])
                               for side, n in self.bone.items()}
        self.upper = UpperBodyController(asset) if self.options.upper_body else None
        self.arm_bones = {side: (asset.by_name[side.capitalize() + 'Arm'],
                                 asset.by_name[side.capitalize() + 'ForeArm'])
                          for side in ('left', 'right')}
        # Local rest rotations (the rig stores *local* rotations per node).
        self._arm_rest = {}
        for pair in self.arm_bones.values():
            for node in pair:
                parent = asset.parents[node]
                self._arm_rest[node] = (rotation_of(asset.rest_globals[parent]).T
                                        @ rotation_of(asset.rest_globals[node]))

    def _rebuild_arms(self, globals_, rotations, translation, scale, gait, body):
        """Replace the clip's arm whip with a swing driven by the legs.

        Measured before this change: the hand peaked at 6.9 m/s once per stride
        (0.24 m in a single frame at 24 fps) because the source clip's arm swing
        peaks at 5.4 m/s and is played 1.19x faster than it was authored. A real
        walking arm peaks near 1.5-2 m/s. So the arm angle is now taken from the
        *opposite* leg's own target, which is already smooth and gait-locked;
        the clip keeps only its pose (blended toward rest), not its timing.
        """
        forward = np.asarray(body.root.forward, dtype=float)
        forward = forward / max(1e-9, float(np.linalg.norm(forward)))
        lateral = np.array([-forward[1], forward[0], 0.0])
        root = np.asarray(body.root.position, dtype=float)
        speed = float(np.linalg.norm(np.asarray(body.root.velocity, dtype=float)[:2]))
        # Only the *swing* fades out when the actor stops. The blend toward the
        # rest arm never fades: returning early here snapped the arm back to the
        # clip pose in one frame (measured: wrist teleport of 0.28 m, 16 m/s).
        scale_in = min(1.0, speed / 0.55)
        for side in ('left', 'right'):
            other = 'right' if side == 'left' else 'left'
            up, fore = self.arm_bones[side]
            w = self.options.arm_rest_blend
            for node in (up, fore):
                rotations[node] = _slerp_rot(rotation_of(rotations[node]),
                                            self._arm_rest[node], w)
            target = np.asarray(gait.roll[other].ankle, dtype=float)
            offset = float(np.dot(target[:2] - root[:2], forward[:2]))
            # Sign: the arm swings opposite its own leg, so use the other leg's
            # offset directly. The constant is calibrated by measurement.
            swing = -self.options.arm_swing_gain * offset * scale_in
            swing = float(np.clip(swing, -0.55, 0.55))
            flex = 0.16 + 0.55 * max(0.0, swing)
            for node, angle in ((up, swing), (fore, flex)):
                delta = _axis_angle(lateral, angle)
                delta = BASIS.T @ delta @ BASIS
                parent_r = rotation_of(globals_[self.asset.parents[node]])
                rotations[node] = parent_r.T @ delta @ parent_r @ rotations[node]
        return self.asset.globals(translation, rotations, scale)

    # -- foot orientation -------------------------------------------------
    def _foot_local_rotation(self, yaw: float, pitch: float, root_yaw: float,
                             rest_gltf: np.ndarray) -> np.ndarray:
        pitch = max(-self.options.max_foot_pitch, min(self.options.max_foot_pitch, pitch))
        return BASIS.T @ (rz(yaw - root_yaw) @ _pitch(pitch)) @ BASIS @ rest_gltf

    def _toe_local_rotation(self, side: str, yaw: float, pitch_total: float,
                            root_yaw: float) -> np.ndarray:
        pitch_total = max(-self.options.max_foot_pitch,
                          min(self.options.max_foot_pitch, pitch_total))
        return BASIS.T @ (rz(yaw - root_yaw) @ _pitch(pitch_total)) @ BASIS @ self._toe_rest_gltf[side]

    # -- one leg ----------------------------------------------------------
    def _solve_leg(self, globals_, rotations, translation, scale, body, root_yaw: float,
                   side: str, sample: FootRollSample, target_world: V3,
                   iterations: int = 3) -> dict:
        """Place the ankle on its target, then orient foot and toes.

        The leg is driven by minimal rotations, and the foot joint carries a small
        offset from the shin axis, so one pass can miss the target by a few
        millimetres (more during a steep toe-off). A short fixed-point loop
        corrects the residual by feeding the measured error back into the target.
        """
        asset = self.asset
        upper, knee, foot, toe = self.bone[side]
        # The model is drawn with a small downward drop; the skeleton's local frame
        # is not, so the target must be expressed in the skeleton frame instead.
        drop = self.options.lower_body_m
        desired = np.asarray(body.root.transform.inverse().point(target_world), dtype=float)
        desired = desired + np.array([0.0, 0.0, drop])
        correction = np.zeros(3)
        sol = None
        for _pass in range(max(1, iterations)):
            hip_p = self._as_local(globals_[upper], 0.0)
            knee_p = self._as_local(globals_[knee], 0.0)
            ankle_p = self._as_local(globals_[foot], 0.0)
            length_a = float(np.linalg.norm(knee_p - hip_p))
            length_b = float(np.linalg.norm(ankle_p - knee_p))
            pole = hip_p + np.array([.65, 0, .04])
            sol = two_bone_ik(tuple(hip_p), tuple(desired + correction), tuple(pole),
                              length_a, length_b)
            delta_local = rotation_between(knee_p - hip_p, np.asarray(sol.knee) - hip_p)
            delta_gltf = BASIS.T @ delta_local @ BASIS
            parent_r = rotation_of(globals_[asset.parents[upper]])
            rotations[upper] = parent_r.T @ delta_gltf @ parent_r @ rotations[upper]
            asset.update_subtree(globals_, translation, rotations, scale, upper)
            knee_p = self._as_local(globals_[knee], 0.0)
            ankle_p = self._as_local(globals_[foot], 0.0)
            delta_local = rotation_between(ankle_p - knee_p, np.asarray(sol.end) - knee_p)
            delta_gltf = BASIS.T @ delta_local @ BASIS
            parent_r = rotation_of(globals_[asset.parents[knee]])
            rotations[knee] = parent_r.T @ delta_gltf @ parent_r @ rotations[knee]
            asset.update_subtree(globals_, translation, rotations, scale, knee)
            achieved = self._as_local(globals_[foot], 0.0)
            residual = desired - achieved
            if float(np.linalg.norm(residual)) < 2e-4:
                break
            correction += residual
        pitch = sample.pitch if self.options.rolling_feet else 0.0
        target_rot_gltf = self._foot_local_rotation(sample.yaw, pitch, root_yaw,
                                                    self.foot_rest[side])
        parent_r = rotation_of(globals_[asset.parents[foot]])
        rotations[foot] = parent_r.T @ target_rot_gltf
        # The toe joint is a child of the foot: its parent rotation must be read
        # after the foot rotation has been written, or the toes swing wrongly.
        asset.update_subtree(globals_, translation, rotations, scale, foot)
        if self.options.toe_articulation:
            toe_pitch = sample.toe_pitch if self.options.rolling_feet else 0.0
            rotations[toe] = (rotation_of(globals_[foot]).T
                              @ self._toe_local_rotation(side, sample.yaw, pitch + toe_pitch, root_yaw))
        else:
            rotations[toe] = asset.rest_r[toe]
        asset.update_subtree(globals_, translation, rotations, scale, toe)
        actual_local = self._as_local(globals_[foot], 0.0)
        actual_world = tuple(np.asarray(body.root.transform.point(tuple(actual_local)))
                             - np.array([0.0, 0.0, drop]))
        return {'globals': globals_, 'ankle_world': actual_world,
                'error': float(np.linalg.norm(np.asarray(actual_world) - np.asarray(target_world))),
                'reachable': bool(sol.reachable) if sol is not None else False,
                'rotation': rz(root_yaw) @ BASIS @ rotation_of(globals_[foot]),
                'iterations': _pass + 1}

    # -- frame assembly ---------------------------------------------------
    def evaluate(self, time: float, look_at=None, hand_targets: dict | None = None,
                 finger_curl: dict | None = None) -> HumanFrame:  # type: ignore[override]
        asset = self.asset
        gait = self.rolling_walk.frame(time)
        body = gait.body
        phase = body.root.distance / self.walk.stride + self.clip_phase_offset
        translation, rotations, scale = asset.sample('walk', phase)
        globals_ = asset.globals(translation, rotations, scale)
        if self.pelvis_raise_m:
            limits = self._pelvis_limits(globals_, body)
            base = min(limits)
            softness = .004
            # The pelvis may also drop, so a character whose skeleton is slightly
            # too tall for the stride still reaches the ground with a bent knee.
            floor = -abs(self.options.pelvis_drop_m)
            lift = max(floor, base - softness * log(sum(exp((base - x) / softness) for x in limits)))
            hips = asset.by_name['Hips']
            parent = asset.parents[hips]
            shift = np.linalg.solve(globals_[parent][:3, :3], np.array([0., lift, 0.]))
            translation[hips] += shift
            globals_ = asset.globals(translation, rotations, scale)
        root_yaw = atan2(body.root.forward[1], body.root.forward[0])  # type: ignore[arg-type]
        balance = None
        if self.options.balance_shift:
            shift = self._balance_preshift(gait, globals_)
            if shift[0] or shift[1]:
                hips = asset.by_name['Hips']
                parent = asset.parents[hips]
                world_shift = rz(root_yaw) @ np.array([shift[0], shift[1], 0.0])
                translation[hips] += np.linalg.solve(globals_[parent][:3, :3], world_shift)
                globals_ = asset.globals(translation, rotations, scale)
        model = np.eye(4)
        model[:3, :3] = rz(root_yaw) @ BASIS
        model[:3, 3] = np.asarray(body.root.position) + np.array([0, 0, -self.lower_body_m])
        targets: dict[str, V3] = {side: gait.roll[side].ankle for side in ('left', 'right')}
        info: dict[str, dict] = {}
        contact: dict[str, dict] = {}
        ground = self.ground_z
        clearance = self.options.contact_clearance + self.options.contact_margin
        # Every attempt starts from the clip pose, never from a previous attempt's
        # rotations, otherwise the leg corrections would stack.
        base_rotations = np.array(rotations, copy=True)
        attempts = 6 if self.options.contact_closure and self.probes else 1
        for attempt in range(attempts):
            rotations = np.array(base_rotations, copy=True)
            # Recompute globals after resetting the pose: solving against the
            # previous attempt's globals silently corrupts the leg solve.
            globals_ = asset.globals(translation, rotations, scale)
            for side in ('left', 'right'):
                info[side] = self._solve_leg(globals_, rotations, translation, scale, body,
                                            root_yaw, side, gait.roll[side], targets[side])
                globals_ = info[side]['globals']
            if not (self.options.contact_closure and self.probes):
                break
            skin = asset.skin_matrices(globals_)
            probe_frame = SimpleNamespace(skin=skin, model=model)
            lifted = False
            for side in ('left', 'right'):
                lowest = probe_min_z(probe_frame, self.coarse[side])
                gap = ground + clearance - lowest
                contact[side] = {'sole_z': lowest, 'lift': max(0.0, gap)}
                planted = gait.roll[side].planted
                # A planted foot is corrected in both directions so it really
                # touches; a swinging foot may only be raised, never dropped.
                # Dropping is skipped when the leg is already at its reach limit,
                # because the extra extension cannot be achieved.
                reachable = info[side]['error'] < 2e-3
                # A planted foot may be lowered again as well as raised: without
                # that, one over-correction leaves the foot hovering for the rest
                # of the stance phase.
                low_limit = -0.02 if (planted and reachable) else 0.0
                if gap > 2e-4 or gap < low_limit:
                    adjust = min(0.02, max(gap, low_limit))
                    targets[side] = (targets[side][0], targets[side][1],
                                     targets[side][2] + adjust)
                    lifted = True
            if not lifted:
                break
        if self.options.contact_closure and self.probes:
            # The loop above used a subset; verify with every probe and, if the
            # subset missed the lowest vertex, correct once more (rigid motion of
            # the foot, so one pass is exact).
            verified = {side: probe_min_z(SimpleNamespace(skin=asset.skin_matrices(globals_),
                                                          model=model), self.probes[side])
                        for side in ('left', 'right')}
            for side in ('left', 'right'):
                deviation = verified[side] - (ground + clearance)
                planted = gait.roll[side].planted
                if (deviation < -0.0005) or (planted and deviation > 0.002):
                    targets[side] = (targets[side][0], targets[side][1],
                                     targets[side][2] - deviation)
                    rotations = np.array(base_rotations, copy=True)
                    globals_ = asset.globals(translation, rotations, scale)
                    for name in ('left', 'right'):
                        info[name] = self._solve_leg(globals_, rotations, translation, scale,
                                                     body, root_yaw, name, gait.roll[name],
                                                     targets[name])
                        globals_ = info[name]['globals']
            for side in ('left', 'right'):
                lowest = probe_min_z(SimpleNamespace(skin=asset.skin_matrices(globals_),
                                                     model=model), self.probes[side])
                contact[side] = {'sole_z': lowest,
                                 'lift': max(0.0, ground + clearance - lowest)}
        upper_report = {}
        # A stopped character still breathes: idle motion is driven by time, not by
        # the stride, so a pause never becomes a frozen frame.
        if (self.options.idle_motion and self.upper is not None
                and float(np.linalg.norm(np.asarray(body.root.velocity))) < 0.05):
            ctx0 = FrameContext(model, translation, rotations, scale)
            self.upper.breathe(ctx0, globals_, time * self.options.idle_rate_hz, 1.0)
            globals_ = asset.globals(translation, rotations, scale)
        if self.options.arm_swing and gait is not None:
            globals_ = self._rebuild_arms(globals_, rotations, translation, scale, gait, body)
        leg_nodes = [node for side in ('left', 'right') for node in self.bone[side]]
        leg_rotations = {node: rotations[node].copy() for node in leg_nodes}
        if self.upper is not None and (look_at is not None or hand_targets or finger_curl):
            ctx = FrameContext(model, translation, rotations, scale)
            if look_at is not None:
                upper_report['gaze'] = self.upper.aim(ctx, globals_, look_at)
                globals_ = asset.globals(translation, rotations, scale)
            for side in ('left', 'right'):
                target = (hand_targets or {}).get(side)
                if target is not None:
                    result = self.upper.reach(ctx, globals_, side, target)
                    globals_ = result.pop('globals')
                    upper_report['hand_' + side] = result
                curl = (finger_curl or {}).get(side)
                if curl is not None and self.upper is not None:
                    self.upper.curl_fingers(ctx, side, float(curl))
                    globals_ = asset.globals(translation, rotations, scale)
            # A hip hinge moves the whole body, so the legs are restored to their
            # solved state and re-solved against the same planted ankle targets.
            if any(result.get('bend_deg', 0.0) > 0.5 or result.get('squat_m', 0.0) > 0.002
                   for result in upper_report.values() if isinstance(result, dict)):
                for node, value in leg_rotations.items():
                    rotations[node] = value.copy()
                globals_ = asset.globals(translation, rotations, scale)
                base_after = np.array(rotations, copy=True)
                for attempt in range(6 if self.probes else 1):
                    rotations = np.array(base_after, copy=True)
                    globals_ = asset.globals(translation, rotations, scale)
                    for side in ('left', 'right'):
                        info[side] = self._solve_leg(globals_, rotations, translation, scale,
                                                    body, root_yaw, side, gait.roll[side],
                                                    targets[side])
                        globals_ = info[side]['globals']
                    if not self.probes:
                        break
                    posed = SimpleNamespace(skin=asset.skin_matrices(globals_), model=model)
                    adjusted = False
                    for side in ('left', 'right'):
                        lowest = probe_min_z(posed, self.probes[side])
                        gap = ground + clearance - lowest
                        contact[side] = {'sole_z': lowest, 'lift': max(0.0, gap)}
                        planted = gait.roll[side].planted
                        reachable = info[side]['error'] < 2e-3
                        low_limit = -0.006 if (planted and reachable) else 0.0
                        if attempt < 2 and (gap > 2e-4 or gap < low_limit):
                            adjust = max(gap, low_limit) if gap < low_limit else gap
                            targets[side] = (targets[side][0], targets[side][1],
                                             targets[side][2] + adjust)
                            adjusted = True
                    if not adjusted:
                        break
        skin = asset.skin_matrices(globals_)
        frame = HumanFrame(body, skin, model,
                           {side: info[side]['ankle_world'] for side in info},
                           targets,
                           {side: info[side]['error'] for side in info},
                           {side: info[side]['reachable'] for side in info},
                           {side: info[side]['rotation'] for side in info})
        frame.roll = gait.roll  # type: ignore[attr-defined]
        frame.time = time  # type: ignore[attr-defined]
        frame.stride_seconds = gait.stride_seconds  # type: ignore[attr-defined]
        frame.contact = contact  # type: ignore[attr-defined]
        frame.joints = {asset.nodes[index].get('name', ''): tuple((model @ globals_[index])[:3, 3])
                        for index in asset.joints}  # type: ignore[attr-defined]
        frame.globals = globals_  # type: ignore[attr-defined]
        frame.upper = upper_report  # type: ignore[attr-defined]
        frame.balance = self._balance_report(frame, gait)  # type: ignore[attr-defined]
        return frame

    def hand_points_world(self, frame) -> dict[str, np.ndarray]:
        """World positions of wrist, knuckles and fingertips for both hands."""
        if self.upper is None:
            return {}
        globals_ = frame.globals
        model = np.asarray(frame.model, dtype=float)
        out = {}
        for side in ('left', 'right'):
            prefix = side.capitalize()
            for name, point in self.upper.hand_points(globals_, side).items():
                # ``hand_points`` is engine-local (BASIS applied); the frame model
                # contains BASIS too, so undo it before transforming.
                key = name if name.startswith(prefix) else prefix + name
                out[key] = (model @ np.array([*(BASIS.T @ np.asarray(point)), 1.0]))[:3]
        return out

    # -- balance ---------------------------------------------------------
    def _planned_contacts(self, gait) -> tuple[list, list, bool, bool]:
        left = gait.roll['left']
        right = gait.roll['right']
        return (list(left.contact_points()), list(right.contact_points()),
                left.planted, right.planted)

    def _balance_preshift(self, gait, globals_) -> tuple[float, float]:
        """Move the hips toward the support centre when balance is marginal."""
        contacts_l, contacts_r, planted_l, planted_r = self._planned_contacts(gait)
        points = [(p[0], p[1]) for p in contacts_l] + [(p[0], p[1]) for p in contacts_r]
        polygon = support_polygon(points)
        if len(polygon) < 3:
            return (0.0, 0.0)
        hips = self._as_local(globals_[self.asset.by_name['Hips']], 0.0)
        com = (float(hips[0]), float(hips[1]))
        margin = polygon_margin(com, polygon)
        if margin >= self.options.balance_margin_m:
            return (0.0, 0.0)
        cx = float(np.mean([p[0] for p in polygon]))
        cy = float(np.mean([p[1] for p in polygon]))
        dx, dy = cx - com[0], cy - com[1]
        length = (dx * dx + dy * dy) ** 0.5
        if length < 1e-9:
            return (0.0, 0.0)
        scale = min(self.options.max_balance_shift_m, length) / length
        return (dx * scale, dy * scale)

    def _balance_report(self, frame, gait):
        joints_local = {}
        for name, position in frame.joints.items():
            joints_local[name] = np.asarray(position, dtype=float)
        contacts_l, contacts_r, planted_l, planted_r = self._planned_contacts(gait)
        try:
            return balance_report(joints_local, contacts_l, contacts_r, planted_l, planted_r)
        except KeyError:
            return None

    def _pelvis_limits(self, globals_, body) -> list[float]:
        """Raise a crouched clip only while both rolled targets stay reachable."""
        limits = [self.pelvis_raise_m]
        for side in ('left', 'right'):
            up, knee, foot, _ = self.bone[side]
            hip = self._as_local(globals_[up], 0.0)
            mid = self._as_local(globals_[knee], 0.0)
            ankle = self._as_local(globals_[foot], 0.0)
            target = np.asarray(body.root.transform.inverse().point(body.world[side + '_ankle']))
            target = target + np.array([0.0, 0.0, self.options.lower_body_m])
            # Keep a reserve of leg reach so contact corrections (and any slope or
            # step later) still have room; a leg at 100% extension cannot follow.
            reach = ((np.linalg.norm(mid - hip) + np.linalg.norm(ankle - mid))
                     * self.options.reach_margin)
            horizontal2 = float(np.sum((target[:2] - hip[:2]) ** 2))
            allowed = target[2] + sqrt(max(0.0, reach * reach - horizontal2)) - hip[2]
            limits.append(allowed)
        return limits

    # -- diagnostics ------------------------------------------------------
    def foot_contact_points(self, frame: HumanFrame) -> dict[str, tuple[V3, ...]]:
        roll: Mapping[str, FootRollSample] = getattr(frame, 'roll')
        return {side: sample.contact_points() for side, sample in roll.items()}

    def sole_height(self, frame: HumanFrame, side: str) -> float:
        frame_like = SimpleNamespace(skin=frame.skin, model=frame.model)
        return probe_min_z(frame_like, self.probes[side])


def _pitch(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
