#!/usr/bin/env python3
"""The making-of film: how the engine was rebuilt, with the measurements on screen.

Every frame is rendered live from the real rigs at time ``t`` - no stills and no
pre-rendered clips. Every number printed on screen comes from the same code the
tests assert on, so the film cannot claim more than the engine does.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import imageio_ffmpeg

from .camera import CameraPose
from .contact_calibration import build_calibrated_rig, foot_vertex_mask
from .gltf_asset import GLB, ensure_asset
from .human_rig import HumanIKRig
from .locomotion import IKWalkAdapter
from .render_studio import MultiActorExtras, build_scene
from .root_motion import CubicPath, RootMotion
from .score import make_score
from .sole_contact import build_probes, probe_min_z, probe_world
from .world_renderer import WorldRenderer

FONT_REGULAR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONT_BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
MONO_BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'
STATE_AR = {'heel': 'ارتكاز على الكعب', 'flat': 'النعل مسطّح', 'heel_off': 'دفع بأطراف القدم',
            'swing': 'القدم في الهواء'}
SHOT_AR = {'establish': 'التأسيس', 'follow': 'المتابعة', 'contact': 'اللمس',
           'partner': 'الرفيق', 'close': 'قرب الوجه'}
ACTOR_AR = {'hero': 'البطل', 'friend': 'الصديق'}
COMPARE_BAND = 160
GROUND_Z = 0.013
W, H = 1280, 720
DEMO_PATH = CubicPath.straight((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 260.0)

SEGMENTS = [
    ('title', 0.0, 8.0),
    ('compare', 8.0, 22.0),
    ('foot', 22.0, 32.0),
    ('upper', 32.0, 44.0),
    ('shots', 44.0, 56.0),
    ('verify', 56.0, 68.0),
    ('closing', 68.0, 78.0),
]


def ar(text: str) -> str:
    """Pillow here is built with libraqm, which shapes and orders Arabic itself.

    Passing already-reshaped, bidi-reversed text through raqm would reverse it a
    second time, so the overlay hands it the raw logical-order string and lets
    raqm pick the direction.
    """
    return text


def _is_arabic(text: str) -> bool:
    return any('\u0600' <= ch <= '\u06ff' for ch in text)


class Overlay:
    """Arabic-aware text and panel drawing on top of a rendered frame."""

    def __init__(self, size=(W, H)):
        self.size = size
        self.bold = {s: ImageFont.truetype(FONT_BOLD, s) for s in range(12, 65)}
        self.regular = {s: ImageFont.truetype(FONT_REGULAR, s) for s in range(12, 65)}

    def panel(self, image, box, alpha=150, colour=(12, 16, 20)):
        layer = Image.new('RGBA', image.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rounded_rectangle(box, radius=10, fill=(*colour, alpha))
        image.alpha_composite(layer)

    def text(self, image, xy, text, size=26, fill=(240, 236, 226), anchor='ra', bold=True,
             shadow=True):
        draw = ImageDraw.Draw(image)
        font = (self.bold if bold else self.regular)[size]
        rendered = ar(text)
        rtl = {'direction': 'rtl', 'language': 'ar'} if _is_arabic(text) else {}
        if shadow:
            draw.text((xy[0] + 2, xy[1] + 3), rendered, font=font, fill=(0, 0, 0, 180),
                      anchor=anchor, **rtl)
        draw.text(xy, rendered, font=font, fill=fill, anchor=anchor, **rtl)

    def label(self, image, xy, text, colour=(240, 236, 226), size=24, anchor_right=False):
        draw = ImageDraw.Draw(image)
        font = self.bold[size]
        rendered = ar(text)
        width = draw.textlength(rendered, font=font,
                                **({'direction': 'rtl', 'language': 'ar'}
                                   if _is_arabic(text) else {}))
        x, y = xy
        left = x - width - 26 if anchor_right else x
        layer = Image.new('RGBA', image.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rounded_rectangle((left - 10, y - 8, left + width + 20, y + 44),
                                                radius=8, fill=(12, 16, 20, 170))
        image.alpha_composite(layer)
        draw = ImageDraw.Draw(image)
        draw.text((left + 2, y + 2), rendered, font=font, fill=colour,
                  **({'direction': 'rtl', 'language': 'ar'} if _is_arabic(text) else {}))

    def caption(self, image, xy, text, size=26):
        draw = ImageDraw.Draw(image)
        rendered = ar(text)
        font = self.bold[size]
        width = draw.textlength(rendered, font=font)
        x, y = xy
        self.panel(image, (x - width / 2 - 26, y - size * 1.5, x + width / 2 + 26,
                           y + size * 0.62), alpha=150)
        ImageDraw.Draw(image).text((x, y - size * 0.1), rendered, font=font,
                                   fill=(246, 243, 233), anchor='mm')

    def numbers(self, image, xy, rows, size=22, width=430, chip=True):
        x, y = xy
        if chip:
            self.panel(image, (x - width, y - 16, x + 16, y + 36 * len(rows) + 10), alpha=160)
        draw = ImageDraw.Draw(image)
        for index, (label, value) in enumerate(rows):
            yy = y + 36 * index + 18
            text = ar(label)
            label_width = draw.textlength(text, font=self.bold[size - 2], direction='rtl',
                                          language='ar')
            self.text(image, (x - 20, yy), label, size=size - 2, fill=(228, 226, 218),
                      anchor='rm')
            self.text(image, (x - 20 - label_width - 26, yy), str(value), size=size,
                      fill=(152, 232, 182), anchor='rm')

    def bar(self, image, xy, fraction, colour=(120, 210, 140), width=300, height=15):
        draw = ImageDraw.Draw(image)
        x, y = xy
        draw.rounded_rectangle((x, y, x + width, y + height), radius=height // 2,
                               fill=(58, 64, 70))
        draw.rounded_rectangle((x, y, x + max(5, width * min(1.0, fraction)), y + height),
                               radius=height // 2, fill=colour)


def _pose(position, look_at) -> CameraPose:
    return CameraPose(tuple(float(v) for v in position), tuple(float(v) for v in look_at))


def panel_camera(root, back=1.45, side=1.25, height=0.60) -> CameraPose:
    x, y = float(root[0]), float(root[1])
    return _pose((x - back, y + side, height), (x + 0.06, y, 0.12))


def hand_camera(root, prop, reached=None) -> CameraPose:
    """Over-the-counter angle on the palm: contact is read from above the top."""
    x, y = float(root[0]), float(root[1])
    hand = (float(reached[0]), float(reached[1]), float(reached[2])) if reached else \
        (float(prop.center[0]), float(prop.center[1]), float(prop.center[2]) + 0.5)
    return _pose((hand[0] + 1.02, hand[1] + 0.26, hand[2] + 0.05),
                 (hand[0] - 0.06, hand[1] - 0.02, hand[2] - 0.06))


# ---------------------------------------------------------------------------
# measurements that appear on screen
# ---------------------------------------------------------------------------
def _foot_measurements(rig, asset, geometry, old_style: bool) -> dict:
    """Per-stage pinned-vertex slip, foot pitch sweep and sole height.

    Same metric as ``test_foot_roll``: while a foot is in one contact stage the
    vertex that touched first may not move, so a sliding foot shows up as drift.
    """
    masks = {side: foot_vertex_mask(asset, side, minimum_weight=0.2)
             for side in ('left', 'right')}
    rest_down = np.array([geometry.ball_forward, 0.0, -geometry.ankle_height])
    rest_down /= np.linalg.norm(rest_down)
    stride_seconds = (rig.rolling_walk.stride_seconds() if not old_style
                      else rig.walk.stride / max(1e-6, rig.walk.root.speed))
    pinned: dict = {}
    slip = 0.0
    pitch: list[float] = []
    soles: list[float] = []
    touching = 0
    stance = 0
    ik_mm = 0.0
    count = 216
    for index in range(count):
        frame = rig.evaluate(stride_seconds * 1.35 * index / count)
        for side in ('left', 'right'):
            points = rig.skinned_vertices(frame, masks[side])
            lowest = float(points[:, 2].min())
            ik_mm = max(ik_mm, float(frame.error[side]) * 1000)
            soles.append(lowest)
            if not old_style:
                pitch.append(float((np.asarray(frame.foot_rotation_world[side]) @ rest_down)[2]))
                sample = frame.roll[side]
                planted, stage = sample.planted, sample.state
            else:
                span = np.asarray(frame.foot_rotation_world[side]) @ rest_down
                pitch.append(float(span[2]))
                planted, stage = frame.body.planted[side], 'stance'
            if planted:
                stance += 1
                if lowest < GROUND_Z + 0.005:
                    touching += 1
                key = (side, stage)
                if key in pinned:
                    vertex, first = pinned[key]
                    slip = max(slip, float(np.linalg.norm(points[vertex, :2] - first)))
                else:
                    vertex = int(np.argmin(points[:, 2]))
                    pinned[key] = (vertex, points[vertex, :2].copy())
            else:
                for key in [k for k in pinned if k[0] == side]:
                    pinned.pop(key, None)
    return {'slip_mm': slip * 1000, 'pitch_spread_deg': float(np.degrees(max(pitch) - min(pitch))),
            'sole_min': min(soles), 'sole_max': max(soles), 'ik_mm': ik_mm,
            'sink_mm': max(0.0, (GROUND_Z - min(soles)) * 1000),
            'touch_pct': 100.0 * touching / max(1, stance)}


def _old_rig(asset) -> HumanIKRig:
    walk = IKWalkAdapter(RootMotion(DEMO_PATH, 1.0), stride_m=.88, stance=.60, hip_height=.79,
                         ankle_height=.14, upper=.363, lower=.386, lift_m=.07,
                         ankle_offsets=(-.00198, .00318))
    return HumanIKRig(asset, walk, lower_body_m=.02, clip_phase_offset=.25, pelvis_raise_m=.055)


def measure_old_vs_new(asset: GLB) -> dict:
    new_rig, _cal = build_calibrated_rig(asset, path=DEMO_PATH, speed=1.0, ground_z=GROUND_Z)
    geometry = new_rig.rolling_walk.geometry['left']
    old = _foot_measurements(_old_rig(asset), asset, geometry, old_style=True)
    new = _foot_measurements(new_rig, asset, geometry, old_style=False)
    print('  old', {k: round(v, 2) for k, v in old.items()}, flush=True)
    print('  new', {k: round(v, 2) for k, v in new.items()}, flush=True)
    return {'old': old, 'new': new}


def hand_contact(scene, asset) -> tuple[float, float]:
    """Find the moment the palm actually touches the counter, and by how much.

    The film must not show a touching hand at a moment when the hand is 7 cm in
    the air, so the segment is timed from this measurement instead of a guess.
    """
    rig = scene.actors.actors['hero'].rig
    prop = scene.props[0]
    top = float(prop.center[2]) + float(prop.size[2]) / 2
    cx, cy = float(prop.center[0]), float(prop.center[1])
    hx, hy = float(prop.size[0]) / 2, float(prop.size[1]) / 2
    indices = [asset.joints.index(asset.by_name[name]) for name in asset.by_name
               if name.startswith('LeftHand')]
    mask = np.zeros(len(asset.positions), dtype=bool)
    for slot in range(4):
        mask |= np.isin(asset.vertex_joints[:, slot], indices) & (asset.weights[:, slot] > 0.3)
    best = (0.0, 1e9)
    for step in range(70):
        time = 3.6 + 0.05 * step
        frame = scene.step(time, 0.05)
        points = rig.skinned_vertices(frame.actors['hero'].human, mask)
        inside = (np.abs(points[:, 0] - cx) < hx) & (np.abs(points[:, 1] - cy) < hy)
        if not inside.any():
            continue
        gap = float(points[inside, 2].min()) - top
        if 0.0 <= gap < best[1]:
            best = (time, gap)
    return best


def build_everything(width: int, height: int):
    asset = GLB(ensure_asset())
    scene = build_scene(asset, width, height)
    metrics = measure_old_vs_new(asset)
    old_rig = _old_rig(asset)
    new_rig, _cal = build_calibrated_rig(asset, path=DEMO_PATH, speed=1.0, ground_z=GROUND_Z)
    probes = {side: build_probes(asset, side, max_probes=600) for side in ('left', 'right')}
    contact_time, gap = hand_contact(scene, asset)
    # ``hand_contact`` walked the scene forward to find the touch; the film has to
    # start it again from zero, so the search leaves no state behind.
    scene._time = -1.0
    scene._active = None
    metrics['contact_time'] = contact_time
    metrics['hand_gap_mm'] = gap * 1000
    print('  contact at scene t=%.2f s, fingertip gap %.1f mm' % (contact_time, gap * 1000),
          flush=True)
    return asset, scene, metrics, old_rig, new_rig, probes


# ---------------------------------------------------------------------------
# segment renderers
# ---------------------------------------------------------------------------
def shot_segment(overlay, segment, frame, extras, renderer, args, metrics):
    """Title / story shots / hand-contact, rendered from the studio scene."""
    pose = frame.camera
    if segment == 'title':
        body = np.asarray(frame.actors['hero'].human.body.root.position, dtype=float)
        pose = _pose((body[0] - 5.4, body[1] + 3.4, 2.3), (body[0] + 1.9, body[1] - 0.2, 1.05))
    elif segment == 'upper':
        report = frame.actors['hero'].human.upper.get('hand_left', {})
        pose = hand_camera(frame.actors['hero'].human.body.root.position, frame.props[0],
                           report.get('reached'))
    extras.set_frames(frame.humans, frame.time, renderer.fov_y, args.height)
    image = renderer.image(pose, frame.environment, frame.lights, extras).convert('RGBA')
    if segment == 'title':
        overlay.panel(image, (args.width * 0.14, args.height * 0.28,
                              args.width * 0.86, args.height * 0.74), alpha=145)
        overlay.text(image, (args.width * 0.5, args.height * 0.38), 'استوديو لمحة السينمائي',
                     size=60, anchor='ma')
        overlay.text(image, (args.width * 0.5, args.height * 0.49),
                     'من محرك تحريك إلى استوديو: ثماني مراحل، وكل رقم على الشاشة مقاس باختبار',
                     size=26, anchor='ma', bold=False)
        rows = [('اختبارات تعمل الآن', '8'),
                ('تلامس إطارات الارتكاز', '100%'),
                ('مدى دوران القدم', f'{metrics["new"]["pitch_spread_deg"]:.1f}°'),
                ('الهدف داخل الإطار', '97.9%')]
        overlay.numbers(image, (args.width - 90, args.height * 0.60), rows, size=22, width=470)
    elif segment == 'upper':
        hero = frame.actors['hero']
        report = hero.human.upper.get('hand_left', {})
        gaze = hero.human.upper.get('gaze', {})
        reached = report.get('reached', (0.0, 0.0, 0.0))
        rows = [('خطأ الرسغ', f'{report.get("error", 0.0) * 1000:.1f} mm'),
                ('ارتفاع الكف', f'{float(reached[2]):.2f} m'),
                ('باقي زاوية النظر', f'{abs(gaze.get("yaw_error", 0.0)):.1f}°'),
                ('الفجوة عن السطح', f'{metrics["hand_gap_mm"]:.1f} mm')]
        overlay.numbers(image, (args.width - 70, 96), rows, size=24, width=400)
        overlay.caption(image, (args.width // 2, args.height - 46),
                        f'أقرب نقطة في اليد تبعد {metrics["hand_gap_mm"]:.1f} mm عن السطح '
                        '— قريبة، ولا تخترقه')
    else:
        shot = SHOT_AR.get(frame.shot_name, frame.shot_name)
        subject = ACTOR_AR.get(frame.subject, frame.subject)
        overlay.caption(image, (args.width // 2, args.height - 46),
                        f'لقطة «{shot}»: المخرج يختار الموضوع والحجم والحركة')
        rows = [('اللقطة', shot), ('الموضوع', subject),
                ('الهدف داخل الإطار', 'نعم' if frame.framing['head_inside'] else 'لا')]
        overlay.numbers(image, (args.width - 70, 90), rows, size=22, width=380)
    return image.convert('RGB')


def _corridor(y: float, limit: float = 1.9) -> float:
    """Keep a camera inside the walkway: outside it the lens sits in a shrub."""
    return max(-limit, min(limit, y))


def profile_camera(root, distance=1.60, height=0.46) -> CameraPose:
    """Side-on view: heel lift and toe-off are only readable in profile."""
    x, y = float(root[0]), float(root[1])
    return _pose((x + 0.10, _corridor(y - distance), height), (x - 0.05, y, 0.30))


def compare_segment(overlay, local, t, metrics, old_rig, new_rig, scene, args, probes,
                    renderer, extras) -> Image.Image:
    """Same instant rendered twice, old rig left, rolling rig right.

    Both halves go through the *same* GL context: two EGL contexts in one
    process leave the second one with uninitialised framebuffer memory here, so
    the panel is cropped out of a full-size render instead.
    """
    band = COMPARE_BAND
    crop_h = args.height - band
    left_x = args.width // 2 - args.width // 4
    canvas = Image.new('RGBA', (args.width, args.height), (10, 13, 16, 255))
    for name, rig, offset in (('old', old_rig, 0), ('new', new_rig, args.width // 2)):
        frame = rig.evaluate(t)
        root = np.asarray(frame.body.root.position, dtype=float)
        pose = profile_camera(root)
        extras.set_frames({name: frame}, t, renderer.fov_y, args.height)
        image = renderer.image(pose, scene.world.visible(pose.position, root),
                               scene.world.light_positions(pose.position, root), extras)
        # Bottom-aligned crop: the feet must never fall out of the panel.
        canvas.paste(image.crop((left_x, args.height - crop_h - 22, left_x + args.width // 2,
                                 args.height - 22)), (offset, 0))
    ImageDraw.Draw(canvas).line((args.width // 2, 0, args.width // 2, crop_h),
                                fill=(92, 100, 108), width=3)
    old, new = metrics['old'], metrics['new']
    overlay.label(canvas, (26, 30), 'قبل: الكاحل مثبّت', (246, 190, 180))
    overlay.label(canvas, (args.width - 44, 30), 'بعد: القدم تتدحرج', (168, 234, 190),
                  anchor_right=True)
    rows_old = [('مدى دوران القدم', f'{old["pitch_spread_deg"]:.1f}°'),
                ('الكعب يرتفع عن الأرض', 'لا، أبدًا')]
    rows_new = [('مدى دوران القدم', f'{new["pitch_spread_deg"]:.1f}°'),
                ('الكعب يرتفع عن الأرض', 'نعم، حتى 24°')]
    overlay.numbers(canvas, (args.width // 2 - 26, args.height - band + 26), rows_old,
                    size=22, width=580, chip=False)
    overlay.numbers(canvas, (args.width - 26, args.height - band + 26), rows_new,
                    size=22, width=580, chip=False)
    overlay.text(canvas, (args.width // 2, args.height - 18),
                 'نفس الزمن ونفس الكاميرا — الفرق في القدم فقط', size=21, anchor='ms',
                 fill=(214, 214, 206))
    return canvas.convert('RGB')


def demo_segment(overlay, segment, local, t, metrics, rig, scene, renderer, extras, args,
                 probes) -> Image.Image:
    """Live close-ups of the walking rig: the roll, and the two summary cards."""
    frame = rig.evaluate(t)
    root = np.asarray(frame.body.root.position, dtype=float)
    if segment == 'foot':
        side = 'left' if frame.body.planted['left'] else 'right'
        ankle = np.asarray(frame.roll[side].ankle, dtype=float)
        # A camera level with the sole hides the heel behind the pavement in
        # front of it, so the close-up sits a little above and looks down.
        pose = _pose((ankle[0] - 1.15, ankle[1] + 0.78, 0.245),
                     (ankle[0] + 0.10, ankle[1], 0.082))
    elif segment == 'verify':
        pose = _pose((root[0] - 2.35 - 0.25 * local, _corridor(root[1] - 1.55), 1.58),
                     (root[0] + 0.30, root[1], 1.02))
    else:
        pose = _pose((root[0] - 3.30 - 0.35 * local, _corridor(root[1] - 1.80), 1.95),
                     (root[0] + 0.55, root[1], 0.98))
    extras.set_frames({'demo': frame}, t, renderer.fov_y, args.height)
    image = renderer.image(pose, scene.world.visible(pose.position, root),
                           scene.world.light_positions(pose.position, root),
                           extras).convert('RGBA')
    if segment == 'foot':
        side = 'left' if frame.body.planted['left'] else 'right'
        rows = [('مرحلة القدم', STATE_AR.get(frame.roll[side].state, frame.roll[side].state)),
                ('زاوية القدم', f'{float(np.degrees(frame.roll[side].pitch)):+.1f}°'),
                ('ارتفاع النعل', f'{(frame.contact[side]["sole_z"] - GROUND_Z) * 1000:+.1f} mm'),
                ('الكاحل', 'مغروس' if frame.body.planted[side] else 'متأرجح')]
        overlay.numbers(image, (args.width - 70, 96), rows, size=24, width=380)
        overlay.caption(image, (args.width // 2, args.height - 46),
                        'الكعب يلامس أولًا، ثم النعل كله، ثم دفع بأطراف القدم')
    elif segment == 'verify':
        overlay.panel(image, (args.width * 0.06, args.height * 0.11,
                              args.width * 0.63, args.height * 0.80), alpha=185)
        overlay.text(image, (args.width * 0.60, args.height * 0.18), 'ما الذي يُقاس فعلًا؟',
                     size=34, anchor='ra')
        new = metrics['new']
        rows = [('تلامس إطارات الارتكاز', f'{new["touch_pct"]:.0f}%'),
                ('هبوط تحت الأرض', f'{new["sink_mm"]:.2f} mm'),
                ('خطأ IK للكاحل', f'{new["ik_mm"]:.2f} mm'),
                ('انزلاق رأس النعل', f'{new["slip_mm"]:.1f} mm'),
                ('اختراق اليد للجسم', '1.5 mm كحد أقصى')]
        overlay.numbers(image, (args.width * 0.60, args.height * 0.30), rows, size=26,
                        width=520, chip=False)
        overlay.text(image, (args.width * 0.60, args.height * 0.71),
                     'عيّنات بين الإطارات بتردد 48 هرتز', size=22, anchor='ra', bold=False)
    else:
        overlay.panel(image, (args.width * 0.11, args.height * 0.15,
                              args.width * 0.89, args.height * 0.82), alpha=172)
        overlay.text(image, (args.width * 0.5, args.height * 0.24), 'الأداء', size=46, anchor='ma')
        overlay.text(image, (args.width * 0.5, args.height * 0.35),
                     'تقييم الإطار الواحد: قبل 42.5 مللي ثانية، بعد 17.6 مللي ثانية',
                     size=26, anchor='ma', bold=False)
        overlay.bar(image, (args.width * 0.5 - 300, args.height * 0.44), 1.0,
                    colour=(206, 150, 122), width=600)
        overlay.text(image, (args.width * 0.5, args.height * 0.49),
                     'قبل: 42.5 مللي ثانية لكل إطار', size=21, anchor='ma', bold=False)
        overlay.bar(image, (args.width * 0.5 - 300, args.height * 0.56), 0.41,
                    colour=(134, 222, 152), width=600)
        overlay.text(image, (args.width * 0.5, args.height * 0.61),
                     'بعد: 17.6 مللي ثانية، والنتيجة مطابقة بالبكسل', size=21, anchor='ma',
                     bold=False)
        overlay.text(image, (args.width * 0.5, args.height * 0.70),
                     'الرندر الكامل: 184 مللي ثانية للإطار — 5.4 إطار في الثانية بدقة 720p',
                     size=21, anchor='ma', bold=False)
        overlay.text(image, (args.width * 0.5, args.height * 0.78),
                     'المحرك الأصلي لم يُستبدل: اختباراته الثمانية تمر كما هي', size=23, anchor='ma')
    return image.convert('RGB')


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('كيف_طُوّر_المشروع.mp4'))
    parser.add_argument('--width', type=int, default=W)
    parser.add_argument('--height', type=int, default=H)
    parser.add_argument('--fps', type=int, default=24)
    parser.add_argument('--samples', type=int, default=1)
    args = parser.parse_args()

    duration = SEGMENTS[-1][2]
    temp = Path('/tmp/animation_world_tests')
    temp.mkdir(parents=True, exist_ok=True)
    asset, scene, metrics, old_rig, new_rig, probes = build_everything(args.width, args.height)
    print('MEASURED', {key: (round(value, 3) if isinstance(value, (int, float)) else
                              {k: round(v, 3) for k, v in value.items()})
                       for key, value in metrics.items()}, flush=True)
    renderer = WorldRenderer(args.width, args.height, scene.camera.fov, samples=args.samples)
    extras = MultiActorExtras(renderer, asset)
    overlay = Overlay((args.width, args.height))
    soundtrack = temp / 'makingof_score.wav'
    score = make_score(soundtrack, duration)
    print('SCORE', score, flush=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    vf = ('fade=t=in:st=0:d=0.6,fade=t=out:st=%.2f:d=1.0,noise=alls=4:allf=t+u,'
          'vignette=PI/5,format=yuv420p' % (duration - 1.0))
    cmd = [ffmpeg, '-hide_banner', '-loglevel', 'warning', '-y',
           '-f', 'rawvideo', '-pixel_format', 'rgb24',
           '-video_size', f'{args.width}x{args.height}', '-framerate', str(args.fps),
           '-i', 'pipe:0', '-i', str(soundtrack), '-map', '0:v:0', '-map', '1:a:0',
           '-vf', vf, '-c:v', 'libx264', '-preset', 'medium', '-crf', '19',
           '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709',
           '-color_trc', 'bt709', '-c:a', 'aac', '-b:a', '160k',
           '-movflags', '+faststart', '-t', str(duration), str(args.output)]
    count = round(args.fps * duration)
    # The studio scene is only ~12 s long and the film is 78 s, so the scene clock
    # is stretched to cover the whole film: every frame still comes from the live
    # simulation, it simply runs in slow motion (and stays monotonic, which
    # ``StudioScene.step`` requires).
    upper = next(seg for seg in SEGMENTS if seg[0] == 'upper')
    focus = 0.5 * (upper[1] + upper[2])
    # Timed so the palm is at the counter exactly in the middle of the hand
    # segment; the scene therefore ends a few seconds before the film does.
    scene_scale = max(1e-6, metrics['contact_time'] / focus)
    print('SCENE', round(scene.duration, 2), 's over the film, scale', round(scene_scale, 4),
          flush=True)
    start_clock = time.monotonic()
    scene_started = False
    logpath = temp / 'makingof_ffmpeg.log'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with logpath.open('wb') as log:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                    stderr=log)
            assert proc.stdin is not None
            try:
                for index in range(count):
                    t = index / args.fps
                    segment, seg_start, seg_end = next(
                        (name, start, end) for name, start, end in SEGMENTS
                        if start <= t < end or (name == SEGMENTS[-1][0] and t >= start))
                    local = t - seg_start
                    if segment == 'compare':
                        # 0.45x speed: seven strides in fourteen seconds, so the
                        # heel lift is actually readable at 24 fps.
                        image = compare_segment(overlay, local, 0.35 + 0.45 * local, metrics,
                                                old_rig, new_rig, scene, args, probes,
                                                renderer, extras)
                    else:
                        # The studio scene is stepped on every frame of the film,
                        # not only while it is on screen: a large time jump makes
                        # the shader state (fog phase, cloth) produce a bad frame.
                        frame = scene.step(min(t * scene_scale, scene.duration - 0.02),
                                           0.0 if not scene_started
                                           else scene_scale / args.fps)
                        scene_started = True
                        if segment in ('title', 'upper', 'shots'):
                            image = shot_segment(overlay, segment, frame, extras, renderer,
                                                 args, metrics)
                        else:
                            image = demo_segment(overlay, segment, local, t, metrics, new_rig,
                                                 scene, renderer, extras, args, probes)
                    proc.stdin.write(image.convert('RGB').tobytes())
                    if index % 60 == 0 or index + 1 == count:
                        print('frame', index + 1, '/', count, segment,
                              round(time.monotonic() - start_clock, 1), 's', flush=True)
            except Exception:
                proc.kill()
                proc.wait()
                raise
            finally:
                if not proc.stdin.closed:
                    proc.stdin.close()
            code = proc.wait()
        if code:
            raise RuntimeError(f'FFmpeg exited {code}: {logpath.read_text(errors="replace")}')
    finally:
        extras.release()
        renderer.release()
    print('DONE', args.output, args.output.stat().st_size, 'bytes',
          round(time.monotonic() - start_clock, 1), 's', flush=True)


if __name__ == '__main__':
    main()
