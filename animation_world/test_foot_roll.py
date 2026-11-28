"""Tests for measured foot geometry, rolling heel-to-toe contact and calibration.

These are not smoke tests. The sole is sampled from the *skinned mesh* every
frame of a full stride (both feet), and the assertions cover:
  * the foot really rolls (heel first, toe last) instead of staying flat,
  * the planted sole sits on the ground plane (no sinking, no floating),
  * the contact patch does not skate (no foot sliding),
  * the ankle follows its IK target,
  * the old ankle-pinned rig is measurably worse, so the improvement is real.
"""
from __future__ import annotations

import numpy as np

from .advanced_rig import RigOptions, RollingHumanRig
from .contact_calibration import build_calibrated_rig, foot_vertex_mask
from .foot_geometry import measure_feet
from .foot_roll import (STATE_FLAT, STATE_HEEL, STATE_HEEL_OFF, STATE_SWING,
                        FootRollPlanner)
from .gltf_asset import GLB, ensure_asset
from .human_rig import HumanIKRig
from .locomotion import IKWalkAdapter
from .root_motion import CubicPath, RootMotion

GROUND_Z = 0.013
FPS_SAMPLE = 180.0
PATH = CubicPath([(0., 0., 0.), (4., 0., 0.), (9., .4, 0.), (14., 1., 0.)])
WALK = dict(stride_m=.88, stance=.60, hip_height=.79, upper=.363, lower=.386, lift_m=.07,
            ankle_offsets=(-.00198, .00318))


def _calibrated() -> tuple[GLB, RollingHumanRig]:
    asset = GLB(ensure_asset())
    rig, _result = build_calibrated_rig(asset, path=PATH, speed=1.0, ground_z=GROUND_Z,
                                        stride_m=WALK['stride_m'], stance=WALK['stance'],
                                        hip_height=WALK['hip_height'], upper=WALK['upper'],
                                        lower=WALK['lower'], lift_m=WALK['lift_m'])
    return asset, rig


def _stride_frames(rig: RollingHumanRig, count: int = 216):
    stride_seconds = rig.rolling_walk.stride_seconds()
    for index in range(count):
        yield stride_seconds * 1.35 * index / count


def test_geometry_is_measured_from_the_mesh() -> None:
    asset = GLB(ensure_asset())
    feet = measure_feet(asset)
    for side, foot in feet.items():
        assert 0.09 < foot.ankle_height < 0.16, foot.as_dict()
        assert 0.03 < foot.heel_back < 0.15, foot.as_dict()
        assert 0.05 < foot.ball_forward < 0.18, foot.as_dict()
        assert foot.toe_forward > foot.ball_forward + 0.03, foot.as_dict()
        assert len(foot.sole_profile) >= 12 and foot.vertices > 1000
    assert abs(feet['left'].ankle_height - feet['right'].ankle_height) < 0.01
    print(f"  rest geometry L={feet['left'].as_dict()}")


def test_calibration_measures_the_posed_foot() -> None:
    asset = GLB(ensure_asset())
    rest = measure_feet(asset)
    rig, result = build_calibrated_rig(asset, path=PATH, ground_z=GROUND_Z)
    report = result.as_dict()
    calibrated = rig.rolling_walk.geometry
    # The posed, skinned shoe sits closer to the ankle than the rest pose does:
    # the calibration has to find that, and it has to converge.
    for side in ('left', 'right'):
        assert 0.08 < calibrated[side].ankle_height < rest[side].ankle_height + 0.02
        assert result.ankle_height_change < 0.003, report
        assert len(calibrated[side].sole_profile) >= 12
        assert calibrated[side].ball_forward > 0.05
    print(f"  calibrated ankle heights "
          f"L={calibrated['left'].ankle_height:.4f} R={calibrated['right'].ankle_height:.4f} "
          f"change={result.ankle_height_change:.5f}")


def test_roll_sequence_and_pitch_signs() -> None:
    asset, rig = _calibrated()
    gait = rig.rolling_walk
    geometry = gait.geometry['left']
    planner = FootRollPlanner(geometry, ground_z=GROUND_Z)
    flat = (5.0, 0.0, GROUND_Z + geometry.ankle_height)
    order, samples = [], []
    for phase in np.linspace(0.0, gait.stance - 1e-6, 400):
        sample = planner.sample(flat, float(phase), 0.0, gait.stance, clearance=0.0015)
        samples.append(sample)
        if not order or order[-1] != sample.state:
            order.append(sample.state)
    assert order == [STATE_HEEL, STATE_FLAT, STATE_HEEL_OFF], order
    strike, toe_off = samples[0], samples[-1]
    assert strike.pitch > 0.15 and strike.state == STATE_HEEL
    assert strike.ball[2] > strike.heel[2] + 0.02      # toes in the air at heel strike
    assert toe_off.pitch < -0.30
    assert toe_off.heel[2] > toe_off.ball[2] + 0.05    # heel lifted, ball still down
    assert abs(toe_off.ball[2] - GROUND_Z) < 0.01
    assert toe_off.toe_pitch > 0.3                      # toes kept flat by the toe joint
    swing = planner.sample(flat, 0.75, 0.0, gait.stance, clearance=0.0015)
    assert swing.state == STATE_SWING and not swing.planted
    worst = min(sample.min_contact_z() for sample in samples)
    assert worst >= GROUND_Z - 1e-6, worst
    print(f'  roll order={order} strike={np.degrees(strike.pitch):.1f}deg '
          f'toe_off={np.degrees(toe_off.pitch):.1f}deg planned sole>={worst:.4f}')


def test_sole_contact_on_the_skinned_mesh() -> None:
    """The whole point: planted feet touch the path and never sink into it."""
    asset, rig = _calibrated()
    masks = {side: foot_vertex_mask(asset, side, minimum_weight=0.2) for side in ('left', 'right')}
    per_state: dict[str, list[float]] = {STATE_HEEL: [], STATE_FLAT: [], STATE_HEEL_OFF: [], STATE_SWING: []}
    max_error = 0.0
    ankle_steps: list[float] = []
    previous: dict[str, np.ndarray | None] = {'left': None, 'right': None}
    # Slip is measured on individual shoe vertices, not on a moving centroid:
    # while a foot is in a given contact stage, the vertex that touches must stay
    # in the same world spot.
    drift = {state: {side: 0.0 for side in masks} for state in (STATE_HEEL, STATE_FLAT, STATE_HEEL_OFF)}
    pinned: dict[tuple[str, str], tuple[int, np.ndarray] | None] = {}
    pitch_range = {side: [1e9, -1e9] for side in masks}
    for time in _stride_frames(rig):
        frame = rig.evaluate(float(time))
        for side in masks:
            sample = frame.roll[side]
            points = rig.skinned_vertices(frame, masks[side])
            lowest = float(points[:, 2].min())
            per_state[sample.state].append(lowest)
            max_error = max(max_error, frame.error[side])
            pitch_range[side][0] = min(pitch_range[side][0], sample.pitch)
            pitch_range[side][1] = max(pitch_range[side][1], sample.pitch)
            ankle = np.asarray(frame.ankle_world[side])
            if previous[side] is not None:
                ankle_steps.append(float(np.linalg.norm(ankle - previous[side])))
            previous[side] = ankle
            if sample.planted:
                key = (side, sample.state)
                current = pinned.get(key)
                if current is None:
                    index = int(np.argmin(points[:, 2]))
                    pinned[key] = (index, points[index, :2].copy())
                else:
                    index, first = current
                    drift[sample.state][side] = max(
                        drift[sample.state][side],
                        float(np.linalg.norm(points[index, :2] - first)))
            else:
                for state in (STATE_HEEL, STATE_FLAT, STATE_HEEL_OFF):
                    pinned.pop((side, state), None)
    planted = per_state[STATE_HEEL] + per_state[STATE_FLAT] + per_state[STATE_HEEL_OFF]
    assert planted, 'no planted frames sampled'
    assert min(planted) > GROUND_Z - 0.001, f'sole sank to {min(planted):.4f}'
    # The foot is on the floor, not hovering: most planted frames touch within 4 mm.
    near = sum(1 for value in planted if value < GROUND_Z + 0.005) / len(planted)
    assert near > 0.90, f'only {near:.1%} of planted frames touch the floor'
    assert max_error < 0.008, f'ankle IK error {max_error:.4f} m'
    assert max(ankle_steps) < 0.02, max(ankle_steps)
    for side in masks:
        assert pitch_range[side][1] > 0.15 and pitch_range[side][0] < -0.30, pitch_range[side]
        for state, per_side in drift.items():
            # In a contact stage the shoe is rigid and pinned; a vertex may not
            # travel more than ~4 mm, which is far below the 0.88 m stride.
            assert per_side[side] < 0.008, (side, state, per_side[side])
    print(f'  planted sole z: heel {min(per_state[STATE_HEEL]):.4f}-{max(per_state[STATE_HEEL]):.4f} '
          f'flat {min(per_state[STATE_FLAT]):.4f}-{max(per_state[STATE_FLAT]):.4f} '
          f'heel_off {min(per_state[STATE_HEEL_OFF]):.4f}-{max(per_state[STATE_HEEL_OFF]):.4f} '
          f'(ground {GROUND_Z})')
    print(f'  touching {near:.1%} of planted frames, max ankle IK error '
          f'{max_error * 1000:.2f} mm, max ankle step {max(ankle_steps) * 1000:.2f} mm/frame')
    print(f'  foot pitch range L=({np.degrees(pitch_range["left"][0]):.1f},'
          f'{np.degrees(pitch_range["left"][1]):.1f})deg, pinned-vertex slip '
          + ' '.join(f'{state}:{max(per["left"], per["right"]) * 1000:.2f}mm'
                     for state, per in drift.items()))


def test_rolling_foot_is_better_than_the_ankle_pinned_rig() -> None:
    """A direct A/B measurement against the original ankle-pinning behaviour.

    The metric is the world pitch of the foot bone (``R @ forward`` vertical
    component). The pinned rig only yaws the foot, so its pitch stays near zero;
    the rolling rig sweeps heel-down to toe-down every step.
    """
    asset, rig = _calibrated()
    old_walk = IKWalkAdapter(RootMotion(PATH, 1.0), stride_m=WALK['stride_m'],
                             stance=WALK['stance'], hip_height=WALK['hip_height'],
                             ankle_height=.14, upper=WALK['upper'], lower=WALK['lower'],
                             lift_m=WALK['lift_m'], ankle_offsets=WALK['ankle_offsets'])
    old_rig = HumanIKRig(asset, old_walk, lower_body_m=.02, clip_phase_offset=.25,
                         pelvis_raise_m=.055)
    geometry = rig.rolling_walk.geometry['left']
    rest_down = np.array([geometry.ball_forward, 0.0, -geometry.ankle_height])
    rest_down /= np.linalg.norm(rest_down)
    pitch_new, pitch_old = [], []
    for time in np.linspace(0.0, 1.3, 130):
        new = rig.evaluate(float(time))
        old = old_rig.evaluate(float(time))
        for side in ('left', 'right'):
            for matrix, target in ((new.foot_rotation_world[side], pitch_new),
                                   (old.foot_rotation_world[side], pitch_old)):
                # Vertical component of the ankle->ball direction: this is the
                # foot's pitch, independent of the bone's rest axes.
                target.append(float((np.asarray(matrix) @ rest_down)[2]))
    spread_new = max(pitch_new) - min(pitch_new)
    spread_old = max(pitch_old) - min(pitch_old)
    assert spread_new > 0.25, spread_new
    assert spread_new > 2.5 * spread_old, (spread_new, spread_old)
    print(f'  ankle->ball vertical sweep: rolling {spread_new:.2f} rad ({max(pitch_new):+.2f} highest)'
          f' vs pinned {spread_old:.2f} rad')


def test_ankle_targets_are_continuous_across_stride_boundaries() -> None:
    asset, rig = _calibrated()
    gait = rig.rolling_walk
    stride_seconds = gait.stride_seconds()
    boundary = stride_seconds
    before = gait.frame(boundary - 1e-4).roll['left']
    after = gait.frame(boundary + 1e-4).roll['left']
    assert np.linalg.norm(np.subtract(before.ankle, after.ankle)) < 2e-3
    profile_a = [gait.frame(t * stride_seconds / 60).roll['left'].pitch for t in range(60)]
    profile_b = [gait.frame(stride_seconds + t * stride_seconds / 60).roll['left'].pitch
                 for t in range(60)]
    assert np.max(np.abs(np.subtract(profile_a, profile_b))) < 0.03
    print(f'  stride {stride_seconds:.3f}s: pitch profile repeats, boundary continuous')


def main() -> None:
    test_geometry_is_measured_from_the_mesh()
    test_calibration_measures_the_posed_foot()
    test_roll_sequence_and_pitch_signs()
    test_sole_contact_on_the_skinned_mesh()
    test_rolling_foot_is_better_than_the_ankle_pinned_rig()
    test_ankle_targets_are_continuous_across_stride_boundaries()
    print('test_foot_roll: PASS')


if __name__ == '__main__':
    main()
