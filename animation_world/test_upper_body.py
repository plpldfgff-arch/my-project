"""Tests for gaze aiming, arm IK, finger curling and balance.

Every number here is measured on the real skeleton: the head's gaze axis comes
from the asset's own ``headfront`` marker, the hand target error is the world
distance between the wrist and the requested point, and the balance margin is the
signed distance from the centre of mass to the support polygon of the feet that
are actually touching the floor.
"""
from __future__ import annotations

from math import degrees

import numpy as np

from .balance import center_of_mass, polygon_margin, support_polygon
from .contact_calibration import build_calibrated_rig
from .gltf_asset import GLB, ensure_asset
from .upper_body import UpperBodyController, calibrate_fingers

GROUND_Z = 0.013


def _rig():
    asset = GLB(ensure_asset())
    rig, _cal = build_calibrated_rig(asset, ground_z=GROUND_Z)
    return asset, rig


def test_finger_axes_are_measured_and_curl_closes_the_hand() -> None:
    asset = GLB(ensure_asset())
    controller = UpperBodyController(asset)
    for side in ('left', 'right'):
        calibration = calibrate_fingers(asset, side)
        assert len(calibration.axes) == 15, len(calibration.axes)
        assert calibration.reach > 0.004, calibration.reach
    # Curling must move the fingertip toward the palm, and opening must undo it.
    from .upper_body import FrameContext
    rotations = asset.rest_r.copy()
    ctx = FrameContext(np.eye(4), asset.base_t, rotations, asset.base_s)
    globals_ = asset.globals(asset.base_t, rotations, asset.base_s)
    open_tip = controller.fingertip(globals_, 'left')
    controller.curl_fingers(ctx, 'left', 1.0)
    closed_tip = controller.fingertip(asset.globals(asset.base_t, rotations, asset.base_s), 'left')
    move = float(np.linalg.norm(closed_tip - open_tip))
    # Palm normal from the rest skeleton, same construction the calibration uses.
    hand = np.asarray(asset.rest_globals[asset.by_name['LeftHand']][:3, 3])
    middle = np.asarray(asset.rest_globals[asset.by_name['LeftHandMiddle3']][:3, 3])
    thumb = np.asarray(asset.rest_globals[asset.by_name['LeftHandThumb3']][:3, 3])
    normal = np.cross(middle - hand, thumb - hand)
    normal /= np.linalg.norm(normal)
    inward = float(np.dot(closed_tip - open_tip, normal))
    assert move > 0.02, move
    assert inward > 0.01, inward
    print(f'  finger curl: tip moves {move * 100:.1f} cm, {inward * 100:.1f} cm toward the palm')


def test_gaze_aims_the_head_and_respects_limits() -> None:
    asset, rig = _rig()
    frame = rig.evaluate(0.35)
    head = np.asarray(frame.joints['Head'])
    target = head + np.array([2.0, 0.9, 0.15])       # ahead and to the left
    aimed = rig.evaluate(0.35, look_at=tuple(target))
    gaze = aimed.upper['gaze']
    assert abs(gaze['yaw_error']) < 3.0, gaze
    direction = np.asarray(target) - np.asarray(aimed.joints['Head'])
    direction /= np.linalg.norm(direction)
    forward = np.asarray(aimed.head_forward) if hasattr(aimed, 'head_forward') else None
    # Recompute the gaze direction from the posed skeleton.
    from .human_rig import BASIS
    from .gltf_asset import rotation_of
    controller = rig.upper
    axis = controller._gaze_axis
    assert axis is not None
    forward_local = BASIS @ (rotation_of(aimed.globals[asset.by_name['Head']]) @ axis)
    forward_local /= np.linalg.norm(forward_local)
    world_forward = np.asarray(aimed.model)[:3, :3] @ np.matrix(BASIS).T.A @ forward_local
    world_forward /= np.linalg.norm(world_forward)
    angle = degrees(np.arccos(np.clip(float(np.dot(world_forward, direction)), -1.0, 1.0)))
    assert angle < 8.0, angle
    # A target behind the head must be clamped, not fully followed.
    behind = head + np.array([-2.0, 0.0, 0.0])
    clamped = rig.evaluate(0.35, look_at=tuple(behind))
    assert abs(clamped.upper['gaze']['yaw']) <= 55.5, clamped.upper['gaze']
    assert abs(clamped.upper['gaze']['yaw_error']) > 30.0, clamped.upper['gaze']
    print(f'  gaze: target {angle:.1f}deg error, clamped yaw '
          f"{clamped.upper['gaze']['yaw']:.1f}deg with "
          f"{clamped.upper['gaze']['yaw_error']:.1f}deg left over")


def test_arm_reaches_a_moving_target_without_breaking_foot_contact() -> None:
    asset, rig = _rig()
    errors = []
    sole = []
    for time in np.linspace(0.1, 1.2, 40):
        frame = rig.evaluate(float(time))
        shoulder = np.asarray(frame.joints['RightArm'])
        target = shoulder + np.array([0.32, 0.04, -0.12])
        reached = rig.evaluate(float(time), hand_targets={'right': tuple(target)})
        errors.append(reached.upper['hand_right']['error'])
        sole.append(reached.contact['right']['sole_z'])
    assert max(errors) < 0.02, max(errors)
    assert min(sole) > GROUND_Z - 0.002, min(sole)
    # An unreachable target is clamped and reported, never faked.
    frame = rig.evaluate(0.4)
    shoulder = np.asarray(frame.joints['RightArm'])
    far = rig.evaluate(0.4, hand_targets={'right': tuple(shoulder + np.array([2.0, 0.0, 0.0]))})
    assert far.upper['hand_right']['clamped'] and not far.upper['hand_right']['reachable']
    print(f'  arm IK: max wrist error {max(errors) * 1000:.2f} mm over 40 frames, '
          f'feet still touch (min sole {min(sole):.4f})')


def test_balance_margin_is_measured_from_real_geometry() -> None:
    asset, rig = _rig()
    margins = []
    for time in np.linspace(0.0, 1.6, 80):
        frame = rig.evaluate(float(time))
        assert frame.balance is not None
        margins.append(frame.balance.margin)
        com = center_of_mass(frame.joints, 'left')
        assert np.all(np.isfinite(com))
    assert max(margins) > 0.0, max(margins)
    assert min(margins) > -0.20, min(margins)   # never wildly off the feet
    polygon = support_polygon([(0.0, 0.0), (0.0, 0.2), (0.3, 0.2), (0.3, 0.0)])
    assert polygon_margin((0.15, 0.1), polygon) > 0
    assert polygon_margin((0.15, 0.3), polygon) < 0
    print(f'  balance: margin range {min(margins):+.3f}..{max(margins):+.3f} m '
          f'(negative while one foot is lifted is expected for walking)')


def test_gaze_and_hands_do_not_move_the_feet() -> None:
    asset, rig = _rig()
    for time in (0.2, 0.45, 0.8):
        plain = rig.evaluate(float(time))
        busy = rig.evaluate(float(time), look_at=(4.0, 1.0, 1.5),
                           hand_targets={'left': tuple(np.asarray(plain.joints['LeftArm'])
                                                       + np.array([0.3, 0.0, -0.1]))},
                           finger_curl={'left': 0.9})
        for side in ('left', 'right'):
            drift = float(np.linalg.norm(np.asarray(plain.ankle_world[side])
                                         - np.asarray(busy.ankle_world[side])))
            assert drift < 0.004, (time, side, drift)
    print('  upper-body control leaves the planted feet within 4 mm')


def main() -> None:
    test_finger_axes_are_measured_and_curl_closes_the_hand()
    test_gaze_aims_the_head_and_respects_limits()
    test_arm_reaches_a_moving_target_without_breaking_foot_contact()
    test_balance_margin_is_measured_from_real_geometry()
    test_gaze_and_hands_do_not_move_the_feet()
    print('test_upper_body: PASS')


if __name__ == '__main__':
    main()
