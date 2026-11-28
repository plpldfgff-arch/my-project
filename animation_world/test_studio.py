"""Tests for the multi-actor studio: actors, camera, continuity, prop contact.

Nothing here is asserted from a plan: every number is measured from the posed
skeleton or from the projected frame, including between-frame samples at 48 Hz so
a contact cannot hide between two video frames.
"""
from __future__ import annotations

import numpy as np

from .actors import Actor, ActorSpec, LookEvent, align_stop_time, double_support_distance
from .contact_calibration import build_calibrated_rig
from .gltf_asset import GLB, ensure_asset
from .root_motion import SpeedProfile
from .interaction import contact_sweep
from .screenplay import Beat, check_continuity
from .studio_scene import Prop, StudioScene

GROUND_Z = 0.013


def _asset() -> GLB:
    return GLB(ensure_asset())


def _two_actor_scene(width: int = 640, height: int = 360) -> StudioScene:
    asset = _asset()
    specs = [
        ActorSpec('hero', [(0, 0.2, 0), (4, 0.3, 0), (9, 0.5, 0), (14, 0.8, 0)],
                  speed_mps=1.05,
                  look_events=[LookEvent(2.5, 5.0, (6.0, 3.2, 1.5))]),
        ActorSpec('friend', [(1.5, -1.7, 0), (5, -1.5, 0), (9.5, -1.3, 0), (14, -1.1, 0)],
                  speed_mps=0.92,
                  look_events=[LookEvent(1.8, 5.0, (5.0, 0.3, 1.5))]),
    ]
    beats = [Beat('establish', 'hero', 2.6, size='wide', move='truck', angle_deg=16),
             Beat('follow', 'hero', 2.6, size='full', move='push_in', angle_deg=22),
             Beat('partner', 'friend', 2.4, size='medium', move='orbit', angle_deg=-30,
                  target_height=1.2, cross_axis=True),
             Beat('close', 'hero', 2.2, size='close', move='handheld', angle_deg=14,
                  target_height=1.45)]
    return StudioScene(asset, specs, beats, width=width, height=height,
                       props=[Prop('counter', (3.6, 1.1, 0.31), size=(1.4, 0.5, 0.62))])


def test_actors_move_independently() -> None:
    asset = _asset()
    specs = [ActorSpec('a', [(0, 0.0, 0), (4, 0.0, 0), (9, 0.0, 0), (14, 0.0, 0)], speed_mps=1.0),
             ActorSpec('b', [(0, -1.6, 0), (4, -1.6, 0), (9, -1.6, 0), (14, -1.6, 0)],
                       speed_mps=0.75)]
    actors = {spec.name: Actor(asset, spec, ground_z=GROUND_Z) for spec in specs}
    travelled = {}
    for name, actor in actors.items():
        travelled[name] = [actor.rig.evaluate(t / 24).body.root.distance
                           for t in range(48)]
    a, b = travelled['a'], travelled['b']
    assert a[-1] > b[-1] * 1.25, (a[-1], b[-1])
    assert max(abs(x - y) for x, y in zip(a, b)) > 0.4
    # Each actor's feet still obey contact on its own path.
    for name, actor in actors.items():
        soles = [actor.sole_lowest(t / 24, 'left') for t in range(0, 24, 4)]
        assert min(soles) > GROUND_Z - 0.002, (name, min(soles))
    print(f'  independent motion: a travelled {a[-1]:.2f} m, b travelled {b[-1]:.2f} m')


def test_stop_happens_on_double_support() -> None:
    stride, stance = 0.88, 0.60
    keys = [(0, 1.05), (1.2, 1.05), (1.9, 0.0), (3.2, 0.0), (3.9, 1.05), (6.0, 1.05)]
    aligned = align_stop_time(keys, stride, stance)
    profile = SpeedProfile(aligned)
    stop_time = aligned[2][0]
    distance = profile.distance_at(stop_time)
    assert abs(distance - double_support_distance(distance, stride, stance)) < 2e-3
    phase = (distance / stride) % 1.0
    # Floating point lands exactly on the window edge; the point is that the foot
    # cycle is at the start of double support, not mid-swing.
    assert 0.5 - 1e-6 <= phase < stance, phase
    asset = _asset()
    spec = ActorSpec('stopper', [(0, 0, 0), (4, 0.2, 0), (9, 0.4, 0), (14, 0.6, 0)],
                     speed_mps=1.05, speed_keys=keys)
    actor = Actor(asset, spec, ground_z=GROUND_Z)
    for offset in (-0.1, 0.0, 0.1, 0.25):
        frame = actor.evaluate(stop_time + offset)
        soles = {side: frame.human.contact[side]['sole_z'] for side in ('left', 'right')}
        assert min(soles.values()) > GROUND_Z - 0.002, soles
        assert max(soles.values()) < GROUND_Z + 0.03, (offset, soles)
    print(f'  stop aligned to double support: phase {phase:.3f} at t={stop_time:.2f}s, '
          f'both soles down for 0.35 s')


def test_camera_keeps_the_subject_in_frame() -> None:
    scene = _two_actor_scene()
    frames = int(scene.duration * 24)
    heads = 0
    for index in range(frames):
        frame = scene.step(index / 24, 1 / 24)
        heads += 1 if frame.framing['head_inside'] else 0
    ratio = heads / frames
    summary = scene.summary()
    assert ratio > 0.94, (ratio, summary)
    assert summary['shots'] == 4
    # The camera is allowed to swerve to keep a clean line, but it must mostly
    # succeed: blocked frames are a framing failure, and they are counted.
    # The camera used to teleport out of a blocked line (measured 2.4 m in one
    # frame, 142 deg of pan). It now travels at a real dolly rate, so a blocked
    # line costs a few frames of smooth motion instead of one jump: measured
    # blocked_ratio 0.085 here and 0.018 in the film scene. The bar moved with
    # the behaviour, and the price is checked by the snap assertion below.
    assert summary['blocked_ratio'] < 0.10, summary
    assert summary['occlusion_swerves'] < frames * 0.45, summary
    # Inside a shot the camera travels at 1.8 m/s (0.075 m per frame). The only
    # exceptions are declared escape moves out of a blocked line, which run at
    # 3x that rate (0.225 m/frame) and are counted. Nothing else may exceed it.
    assert summary['camera_step_max'] <= 0.226, summary
    assert summary['camera_snaps'] <= summary['escape_moves'], summary
    print(f'  camera: subject head inside the safe frame on {ratio * 100:.1f}% of '
          f'{frames} frames, {summary["corridor_clamps"]} corridor clamps, '
          f'{summary["occlusion_swerves"]} clean-line swerves, '
          f'{summary["blocked_ratio"] * 100:.1f}% blocked frames')


def test_shots_change_subject_and_continuity_holds() -> None:
    scene = _two_actor_scene()
    subject_by_shot = {}
    for index in range(int(scene.duration * 24)):
        frame = scene.step(index / 24, 1 / 24)
        subject_by_shot.setdefault(frame.shot_name, set()).add(frame.subject)
    assert subject_by_shot['establish'] == {'hero'}
    assert subject_by_shot['partner'] == {'friend'}
    report = check_continuity(scene.shots, scene.continuity_samples(),
                              list(scene.actors.actors))
    assert report['ok'], report['problems']
    print('  continuity: ' + ', '.join(f'{name}->{subj}' for name, subj in
                                       sorted(subject_by_shot.items())))


def test_hand_touches_the_prop_without_penetrating_it() -> None:
    """The lesson from the office film: hand contact must be measured, not assumed."""
    asset = _asset()
    # The counter stands clear of the walkway on the character's left, so the
    # body never has to be inside the prop for the hand to reach it.
    counter = Prop('counter', (2.4, 0.56, 0.47), size=(1.6, 0.44, 0.94))
    rig, _cal = build_calibrated_rig(asset, ground_z=GROUND_Z)
    # Sample while the character is actually alongside the counter, including
    # half-frame instants, so nothing can hide between two video frames.
    reports = contact_sweep(rig, np.arange(1.75, 2.85, 1 / 48), counter,
                            side='left', margin=0.10)
    assert len(reports) > 20, len(reports)
    worst_wrist = max(report.wrist_error for report in reports)
    worst_gap = max(abs(report.tip_gap) for report in reports)
    deepest = min(report.deepest for report in reports)
    worst_sole = min(report.frame.contact[side]['sole_z'] - GROUND_Z
                     for report in reports for side in ('left', 'right'))
    assert worst_wrist < 0.005, worst_wrist
    assert worst_gap < 0.004, worst_gap
    assert deepest > -0.003, deepest
    assert worst_sole > -0.002, worst_sole
    print(f'  prop contact: {len(reports)} samples at 48 Hz, wrist error '
          f'{worst_wrist * 1000:.2f} mm, fingertip gap {worst_gap * 1000:.2f} mm, '
          f'deepest joint {deepest * 1000:+.2f} mm, worst sole sink '
          f'{worst_sole * 1000:+.2f} mm')


def test_scene_rejects_bad_input() -> None:
    asset = _asset()
    spec = ActorSpec('a', [(0, 0, 0), (4, 0, 0), (9, 0, 0), (14, 0, 0)])
    try:
        StudioScene(asset, [spec], [], width=64, height=64)
    except ValueError:
        pass
    else:
        raise AssertionError('a scene without shots must be rejected')
    short = Beat('bad', 'a', 0.25)
    try:
        StudioScene(asset, [spec], [short], width=64, height=64)
        raise AssertionError('a shot shorter than the editing minimum must be rejected')
    except ValueError:
        pass
    print('  invalid scenes are rejected instead of rendering something wrong')


def main() -> None:
    test_actors_move_independently()
    test_stop_happens_on_double_support()
    test_camera_keeps_the_subject_in_frame()
    test_shots_change_subject_and_continuity_holds()
    test_hand_touches_the_prop_without_penetrating_it()
    test_scene_rejects_bad_input()
    print('test_studio: PASS')


if __name__ == '__main__':
    main()
