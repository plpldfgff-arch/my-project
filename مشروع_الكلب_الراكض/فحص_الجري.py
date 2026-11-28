#!/usr/bin/env python3
"""Validate the local animated Labrador's skeleton, mesh and encoded video.

Numeric contact refers to the mathematical ground plane, not the photographic
background. This is not a biomechanical validation or guarantee of realism.
"""
from pathlib import Path
import importlib.util
import math
import subprocess
import numpy as np
import cv2
import imageio_ffmpeg

project = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('dog_gallop', project / 'تحريك_الجري.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = module.GLB(module.ASSET)
gait = module.Gallop(model)

# 1001 samples: reachability and invariance of the two link lengths.
measurements = {leg[0]: [] for leg in gait.legs}
maximum_error = 0.0
flights = []
for i in range(1001):
    _, info, _ = gait.calc_world(i / 1000)
    maximum_error = max(maximum_error, *(v['error'] for v in info.values()))
    flights.append(not any(v['contact'] for v in info.values()))
    for label, v in info.items():
        measurements[label].append(v['lengths'])
print('Maximum clipped-reach error:', maximum_error)
assert maximum_error < 1e-7
for label, values in measurements.items():
    values = np.array(values)
    deviation = float(np.ptp(values, axis=0).max())
    print(label, 'max link-length drift:', deviation)
    assert deviation < 1e-6

# Contact target should remain fixed in world coordinates while the camera tracks.
for label, _, _, _, start in gait.legs:
    world_z = []
    for delta in np.linspace(.005, .225, 100):
        _, info, _ = gait.calc_world((start + delta) % 1)
        world_z.append(info[label]['reached'][2] + gait.speed * delta * gait.period)
    error = float(np.ptp(world_z))
    print(label, 'contact target slide:', error)
    assert error < 1e-6

# Surface vertices: 120 phases. Also count visible-model edge strain at 32 phases.
pos_h = np.c_[model.pos, np.ones(len(model.pos))]
indices = model.jidx.astype(int)
triangles = model.faces.reshape(-1, 3)
edges = np.unique(np.sort(np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]],
                                     triangles[:, [2, 0]]]), axis=1), axis=0)
rest_length = np.linalg.norm(model.pos[edges[:, 0]] - model.pos[edges[:, 1]], axis=1)
keep = rest_length > .005
edges, rest_length = edges[keep], rest_length[keep]
minimum_y = float('inf')
worst_stretch = worst_squash = 0.0
for k in range(120):
    world, _, _ = gait.calc_world(k / 120)
    skin = model.skin(world)
    points = np.zeros((len(pos_h), 4))
    for j in range(4):
        points += model.w[:, j, None] * np.einsum('nij,nj->ni', skin[indices[:, j]], pos_h)
    minimum_y = min(minimum_y, float(points[:, 1].min()))
    # 30 equally spaced positions (the report also used a separate 32-position scan).
    if k % 4 == 0:
        length = np.linalg.norm(points[edges[:, 0], :3] - points[edges[:, 1], :3], axis=1)
        ratio = length / rest_length
        worst_stretch = max(worst_stretch, float(np.mean(ratio > 1.5)))
        worst_squash = max(worst_squash, float(np.mean(ratio < .5)))
print('Lowest mesh Y above mathematical ground:', minimum_y)
print('Worst tested edge proportions: >1.5x:', worst_stretch, ', <0.5x:', worst_squash)
assert minimum_y > -1e-4

# Decode every final frame, then independently ask ffmpeg to decode the video.
video = project.parent / 'ركض_الكلب.mp4'
still = project.parent / 'صورة_كلب_راكض.png'
cap = cv2.VideoCapture(str(video))
assert cap.isOpened(), f'Cannot open {video}'
width, height, fps = int(cap.get(3)), int(cap.get(4)), cap.get(cv2.CAP_PROP_FPS)
frames = 0
first = None
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if first is None:
        first = frame.copy()
    frames += 1
cap.release()
image = cv2.imread(str(still))
assert image is not None and first is not None and image.shape == first.shape
mae = float(np.abs(image.astype(np.float32) - first.astype(np.float32)).mean())
print('Video:', width, 'x', height, fps, 'fps;', frames, 'frames;', frames / fps, 'seconds')
print('Still versus first compressed video frame, mean absolute pixel error:', mae)
assert (width, height, frames) == (1280, 720, 192) and abs(fps - 30) < .001
assert mae < 5
ff = imageio_ffmpeg.get_ffmpeg_exe()
result = subprocess.run([ff, '-v', 'error', '-i', str(video), '-f', 'null', '-'], capture_output=True, text=True)
print('Full ffmpeg decode exit:', result.returncode)
assert result.returncode == 0, result.stderr
print('Checks passed. Surface deformation is not zero; this is approximate animation.')
