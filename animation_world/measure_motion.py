#!/usr/bin/env python3
"""Measured motion quality: suddenness, camera snaps, gaze snaps, skin stretch.

Every number here is computed from the same rig the film renders, so a claim in
the documentation ("motion is smoother now") has a number behind it:

  * camera  - per-frame translation and look-direction step; a snap is a step
              above the thresholds a person reads as a jump cut.
  * gaze    - head yaw/pitch per frame; a saccade is fine, a teleport is not.
  * hands   - third derivative (jerk) of the wrist path, which is what the eye
              reads as "sudden", plus the closest approach to the torso so an
              arm never swings through the body.
  * skin    - sampled edge stretch relative to the bind pose: the numeric form
              of "the mesh is distorted".
  * grammar - shot lengths, cut alignment with action, screen direction,
              jump cuts, lead room.
"""
from __future__ import annotations

import argparse
from math import ceil, degrees, hypot
import numpy as np

from .camera import CameraPose
from .gltf_asset import GLB, ensure_asset
from .render_studio import build_scene
from .projection import project

SNAP_METRES = 0.080       # 1.9 m/s at 24 fps: reads as a jump in a static shot
SNAP_DEGREES = 6.0        # 144 deg/s of look direction
GAZE_SNAP_DEG = 10.0      # per frame


def _poses(scene, fps: float):
    frames, poses = [], []
    prev = -1.0
    t = 0.0
    step = 1.0 / fps
    while t <= scene.duration + 1e-9:
        frame = scene.step(t, 0.0 if prev < 0 else step)
        frames.append(frame)
        poses.append(frame.camera)
        prev = t
        t += step
    return frames, poses


def camera_report(poses, cuts=None) -> dict:
    """Camera speed per frame, with the film's own cuts counted separately.

    A cut is supposed to move the camera infinitely fast; counting it as a
    "snap" hides the only number that matters, which is how fast the camera
    moves *inside* a shot. `cuts` is the set of frame indices that begin a shot.
    """
    if len(poses) < 3:
        return {}
    position_steps, angle_steps = [], []
    in_shot_steps, cut_steps = [], []
    cuts = set(cuts or ())
    for index, (a, b) in enumerate(zip(poses, poses[1:])):
        d = np.subtract(b.position, a.position)
        if index in cuts:
            cut_steps.append(float(np.linalg.norm(d)))
            continue
        position_steps.append(float(np.linalg.norm(d)))
        u = np.subtract(a.look_at, a.position)
        v = np.subtract(b.look_at, b.position)
        u /= max(1e-9, np.linalg.norm(u))
        v /= max(1e-9, np.linalg.norm(v))
        angle_steps.append(degrees(float(np.arccos(np.clip(float(u @ v), -1.0, 1.0)))))
    position_steps = np.array(position_steps)
    angle_steps = np.array(angle_steps)
    return {'position_max_m': float(position_steps.max()),
            'position_p95_m': float(np.percentile(position_steps, 95)),
            'position_mean_m': float(position_steps.mean()),
            'position_snaps': int((position_steps > SNAP_METRES).sum()),
            'angle_max_deg': float(angle_steps.max()),
            'angle_p95_deg': float(np.percentile(angle_steps, 95)),
            'angle_snaps': int((angle_steps > SNAP_DEGREES).sum()),
            'cuts': len(cut_steps),
            'frames': int(len(position_steps))}


def gaze_report(frames, fps: float) -> dict:
    yaws = {name: [] for name in frames[0].actors}
    for frame in frames:
        for name in yaws:
            gaze = frame.actors[name].human.upper.get('gaze', {})
            yaws[name].append((float(gaze.get('yaw', 0.0)), float(gaze.get('pitch', 0.0))))
    steps = []
    for name, series in yaws.items():
        series = np.asarray(series)
        if len(series) < 3:
            continue
        steps.extend(np.abs(np.diff(series, axis=0)).max(axis=1).tolist())
    steps = np.array(steps) if steps else np.zeros(1)
    return {'max_deg_per_frame': float(steps.max()),
            'p95_deg_per_frame': float(np.percentile(steps, 95)),
            'snaps': int((steps > GAZE_SNAP_DEG).sum()),
            'samples': int(steps.size)}


def _hand_points(rig, frame, side: str, mask) -> np.ndarray:
    points = rig.skinned_vertices(frame, mask)
    return points.mean(axis=0)


def hand_report(asset, scene, frames, fps: float, count: int = 40) -> dict:
    indices = [asset.joints.index(asset.by_name[n]) for n in asset.by_name
               if n.startswith('LeftHand') and not n.endswith(('1', '2', '3'))]
    mask = np.zeros(len(asset.positions), dtype=bool)
    for slot in range(4):
        mask |= np.isin(asset.vertex_joints[:, slot], indices) & (asset.weights[:, slot] > 0.4)
    path = []
    torso = []
    for frame in frames:
        actor = frame.actors['hero']
        rig = scene.actors.actors['hero'].rig
        path.append(_hand_points(rig, actor.human, 'left', mask))
        torso.append(np.asarray(actor.human.body.root.position, dtype=float))
    path = np.asarray(path)
    torso = np.asarray(torso)
    if len(path) < 8:
        return {}
    dt = 1.0 / fps
    vel = np.diff(path, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    jerk_mag = np.linalg.norm(jerk, axis=1)
    lateral = np.linalg.norm((path - torso)[:, :2], axis=1)
    return {'jerk_max': float(jerk_mag.max()),
            'jerk_p95': float(np.percentile(jerk_mag, 95)),
            'speed_max': float(np.linalg.norm(vel, axis=1).max()),
            'torso_clearance_min_m': float(lateral.min()),
            'samples': int(len(path))}


def skin_report(asset, scene, frames, count: int = 400) -> dict:
    rng = np.random.default_rng(7)
    tri = asset.indices.reshape(-1, 3)
    pick = rng.choice(len(tri), size=count, replace=False)
    edges = []
    for index in pick:
        a, b, c = tri[index]
        edges.append((int(a), int(b)))
        edges.append((int(b), int(c)))
    edges = np.asarray(edges)
    keep = np.zeros(len(asset.positions), dtype=bool)
    keep[edges.ravel()] = True
    bind = asset.positions.copy()
    worst, p99 = 0.0, []
    for frame in frames:
        actor = frame.actors['hero']
        rig = scene.actors.actors['hero'].rig
        points = rig.skinned_vertices(actor.human, keep)
        # map back: skinned_vertices returns rows in mask order
        lookup = -np.ones(len(asset.positions), dtype=int)
        lookup[np.flatnonzero(keep)] = np.arange(int(keep.sum()))
        a = lookup[edges[:, 0]]
        b = lookup[edges[:, 1]]
        current = np.linalg.norm(points[a] - points[b], axis=1)
        rest = np.linalg.norm(bind[edges[:, 0]] - bind[edges[:, 1]], axis=1)
        ok = rest > 1e-6
        ratio = current[ok] / rest[ok]
        worst = max(worst, float(ratio.max()))
        p99.append(float(np.percentile(ratio, 99)))
    return {'stretch_max': worst, 'stretch_p99': float(np.max(p99)),
            'edges': int(len(edges))}


def grammar_report(scene) -> dict:
    shots = scene.shots
    lengths = np.array([s.end - s.start for s in shots])
    jumps, directions, alignment, lead = [], [], [], []
    for previous, shot in zip(shots, shots[1:]):
        same_subject = shot.beat.subject == previous.beat.subject
        angle_delta = abs(degrees(shot.beat.angle_deg - previous.beat.angle_deg)) % 360.0
        angle_delta = min(angle_delta, 360.0 - angle_delta)
        if same_subject and angle_delta < 30.0 and shot.beat.size == previous.beat.size:
            jumps.append((previous.name, shot.name))
        directions.append(1 if shot.beat.angle_deg >= 0 else -1)
        # Cut-on-action: a cut lands on a planted foot (a beat the eye can
        # follow) far more comfortably than in the middle of a swing.
        actor_frame = scene.actors.evaluate(shot.start + 1e-4).get(shot.beat.subject)
        if actor_frame is not None:
            planted = sum(1 for side in ('left', 'right')
                          if actor_frame.human.body.planted[side])
            alignment.append(planted)
    flips = sum(1 for a, b in zip(directions, directions[1:]) if a != b)
    return {'shots': int(len(shots)),
            'mean_length_s': float(lengths.mean()),
            'min_length_s': float(lengths.min()),
            'max_length_s': float(lengths.max()),
            'jump_cuts': len(jumps),
            'screen_direction_flips': int(flips),
            'cut_on_action': f'{sum(1 for a in alignment if a >= 1)}/{len(alignment)}'}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--fps', type=float, default=24.0)
    args = parser.parse_args()
    asset = GLB(ensure_asset())
    scene = build_scene(asset, 854, 480)
    frames, poses = _poses(scene, args.fps)
    # The cut step is the one that *lands* on the shot's first frame.
    cuts = {ceil(shot.start * args.fps) - 1 for shot in scene.shots if shot.start > 0}
    print('frames', len(frames))
    for label, report in (('camera', camera_report(poses, cuts)),
                          ('gaze', gaze_report(frames, args.fps)),
                          ('hands', hand_report(asset, scene, frames, args.fps)),
                          ('skin', skin_report(asset, scene, frames)),
                          ('grammar', grammar_report(scene))):
        print(label, {key: (round(value, 4) if isinstance(value, float) else value)
                      for key, value in report.items()})


if __name__ == '__main__':
    main()
