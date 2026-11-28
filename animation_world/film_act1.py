#!/usr/bin/env python3
"""الفصل الأول من فيلم «الرصيف» — القصة كاملة في ١٧٧.٨ ثانية.

الفكرة التي يحملها الفصل: **الأمانة في المكان العام**. رجل يترك حجرًا صغيرًا
على حاجز في حديقة الصباح ويمضي؛ عامِلٌ يكتسح يهمّ بإبعاده؛ شابٌّ ينتظر عند
مقعد يُوقفه بنظرة. الحجر يبقى لأن أحدًا لم يأخذه. لا حوار، ولا نصّ على
الشاشة: كل شيء يُقال بالمشي والتوقف والنظر والتلامس المقيس.

اللقطات مأخوذة من جدول الفيلم (`film_10min`) ومزمنة على حركة الممثلين:
كل رقم في هذا الملف مقيس على الخط الزمني نفسه الذي يُرندر، لا مقدَّر.

التشغيل:
    python3 -B -m animation_world.film_act1 --output الفصل_الأول.mp4
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess
import time

import imageio_ffmpeg

from .actors import ActorSpec, HandEvent, LookEvent, PropEvent
from .gltf_asset import GLB, ensure_asset
from .render_studio import MultiActorExtras
from .score import make_score
from .screenplay import Beat
from .studio_scene import Prop, StudioScene
from .world_renderer import WorldRenderer

PLINTH = (4.30, 0.90)          # مركز الحاجز في العالم
STONE_HEIGHT = 0.07            # ارتفاع الحجر الموضوع على سطحه


@dataclass
class Cut:
    """لقطة واحدة: مدتها وما يُرى فيها."""
    duration: float
    subject: str
    size: str
    angle: float
    height: float
    move: str
    note: str
    target_height: float = 1.15
    distance: float | None = None


def _fill(cuts: list[Cut], total: float) -> list[Cut]:
    """يضبط زمن اللقطة الأخيرة ليصبح مجموع التسلسل مطابقًا للميزانية."""
    used = sum(cut.duration for cut in cuts[:-1])
    cuts[-1].duration = round(total - used, 3)
    if not 3.0 <= cuts[-1].duration <= 6.0:
        raise SystemExit(f'اللقطة الأخيرة {cuts[-1].duration} s خارج المدى: أضف لقطة')
    return cuts


# ---------------------------------------------------------------------------
# اللقطات. الأزمنة التراكمية هي التي تُزمن عليها حركة الممثلين بعدها.
# ---------------------------------------------------------------------------
ACT_ONE: list[tuple[str, list[Cut]]] = [
    ('الرصيف الفارغ', _fill([
        Cut(4.5, 'hero', 'wide', 16, 1.55, 'truck', 'الحجر وحده على الحاجز، الممر فارغ'),
        Cut(4.0, 'hero', 'close', 180, 1.35, 'static', 'قاع الممر في الضوء الأول، لا أحد'),
        Cut(4.5, 'hero', 'wide', 26, 1.60, 'static', 'طائران يعبران خلف الحاجز'),
        Cut(4.5, 'hero', 'wide', 20, 1.55, 'truck', 'رجل يدخل من اليسار بخطوة بطيئة'),
        Cut(5.0, 'hero', 'medium', 200, 1.50, 'truck', 'يقترب، عينه على الحجر'),
        Cut(5.0, 'hero', 'medium', 175, 1.50, 'push_in', 'يقف بالحاجز'),
        Cut(4.5, 'hero', 'medium', 175, 1.45, 'static', 'اليد ترتفع ببطء'),
        Cut(5.0, 'hero', 'medium', 200, 1.45, 'static', 'اليد تستقر على الحجر: تلامس مقيس',
            target_height=1.05, distance=3.0),
        Cut(4.5, 'hero', 'close', 175, 1.55, 'handheld', 'نظرة أخيرة إلى الحجر', 1.42),
        Cut(4.5, 'hero', 'wide', 200, 1.55, 'static', 'يستدير ويبدأ المشي مبتعدًا'),
    ], 46.0)),
    ('المنتظر', _fill([
        Cut(5.0, 'reader', 'wide', 20, 1.55, 'truck', 'شاب يدخل من اليسار بخطوة أسرع'),
        Cut(5.0, 'reader', 'medium', 260, 1.50, 'truck', 'يمرّ بالحاجز، رأسه يميل نحو الحجر'),
        Cut(4.5, 'reader', 'medium', 200, 1.50, 'static', 'يتوقف بعد خطوة زائدة'),
        Cut(5.0, 'reader', 'close', 180, 1.25, 'static', 'ينظر إلى الحجر عن قرب', 1.05),
        Cut(5.0, 'reader', 'wide', 30, 1.55, 'truck', 'ينتقل إلى المقعد ويقف عنده'),
        Cut(5.0, 'reader', 'medium', 190, 1.50, 'static', 'يقف، يداه في جيبيه'),
        Cut(5.0, 'reader', 'close', 175, 1.55, 'handheld', 'نظره يرتفع إلى الحجر', 1.40),
        Cut(5.0, 'reader', 'close', 240, 1.30, 'static', 'الحجر في المقدمة، وهو في الخلف',
            target_height=1.00),
        Cut(5.0, 'reader', 'medium', 180, 1.50, 'static', 'ينتظر: لا شيء يحدث'),
        Cut(4.5, 'reader', 'wide', 16, 1.55, 'static', 'وقفة: الممر، الحاجز، الحجر'),
    ], 49.0)),
    ('المكتسح', _fill([
        Cut(5.0, 'keeper', 'wide', 26, 1.55, 'truck', 'عامل الحديقة يدخل بمكنسته'),
        Cut(5.0, 'keeper', 'close', 180, 1.30, 'truck', 'المكنسة تدفع الأوراق'),
        Cut(5.0, 'keeper', 'medium', 200, 1.50, 'truck', 'يقترب من الحاجز', 1.10),
        Cut(4.5, 'keeper', 'medium', 175, 1.50, 'static', 'المكنسة تضرب ساق الحاجز'),
        Cut(4.5, 'keeper', 'medium', 175, 1.45, 'push_in', 'يمدّ يده نحو الحجر'),
        Cut(5.0, 'reader', 'medium', 140, 1.50, 'static', 'المنتظر يرفع رأسه'),
        Cut(5.0, 'keeper', 'medium', 200, 1.50, 'static', 'يتوقف، يده معلّقة في الهواء'),
        Cut(4.5, 'keeper', 'close', 175, 1.55, 'handheld', 'ينظر إليها', 1.42),
        Cut(5.0, 'keeper', 'medium', 175, 1.50, 'truck', 'يسحب يده ويكمل الكنس'),
        Cut(5.0, 'reader', 'close', 175, 1.55, 'handheld', 'المنتظر يعيد نظره', 1.40),
        Cut(5.0, 'hero', 'close', 240, 1.30, 'static', 'الحجر وحده، الظل تحته',
            target_height=1.00),
        Cut(5.0, 'keeper', 'medium', 200, 1.50, 'static', 'يتراجع خطوة، يرفع كفّه'),
        Cut(5.0, 'reader', 'medium', 175, 1.50, 'static', 'يتابع المكنسة بعينيه'),
        Cut(4.5, 'hero', 'close', 175, 1.25, 'static', 'الحجر ثابت على سطح الحاجز', 1.05),
        Cut(4.8, 'hero', 'wide', 26, 1.55, 'truck', 'المكنسة تبتعد، الممر يهدأ'),
        Cut(5.0, 'hero', 'wide', 16, 1.55, 'static', 'المكنسة تبتعد إلى يمين الإطار'),
        Cut(5.0, 'hero', 'wide', 16, 1.55, 'static', 'الممر فارغ إلا من الحجر'),
    ], 82.8)),
]


MOVE_AR = {'truck': 'زحف', 'push_in': 'دفع', 'static': 'ثابتة', 'handheld': 'محمولة',
           'orbit': 'دوران'}


def shot_windows() -> list[tuple[float, float, Cut, str]]:
    """(البداية، النهاية، اللقطة، اسم التسلسل) — كلها بالثواني."""
    out, time = [], 0.0
    for name, cuts in ACT_ONE:
        for cut in cuts:
            out.append((time, time + cut.duration, cut, name))
            time += cut.duration
    return out


DURATION = round(sum(cut.duration for _, cuts in ACT_ONE for cut in cuts), 3)


def build_scene(width: int, height: int) -> StudioScene:
    counter = Prop('counter', (PLINTH[0], PLINTH[1], 0.47), size=(1.35, 0.44, 0.94))
    stone = Prop('stone', (PLINTH[0], PLINTH[1], 0.94 + STONE_HEIGHT / 2),
                 size=(0.13, 0.11, STONE_HEIGHT))
    stone_point = (PLINTH[0], PLINTH[1], 0.94 + STONE_HEIGHT)

    # الرجل: يدخل ١٣.٠ ث، يصل الحاجز ٣٣.٠ ث، يلمس الحجر، يمضي ٤١.٠ ث.
    hero = ActorSpec(
        'hero', [(-6.5, 0.30, 0), (0.0, 0.35, 0), (10.0, 0.60, 0), (26.0, 0.95, 0)],
        speed_mps=0.54,
        # يقف عند بداية الممر حتى ١٣.٠ ث ثم يدخل: بلا هذا البوّاب كان يبدأ
        # المشي من الإطار الأول فيظهر في لقطات لا تخصّه.
        speed_keys=[(0.0, 0.54), (19.0, 0.54), (20.0, 0.0), (29.0, 0.0),
                    (30.0, 0.54), (200.0, 0.54)],
        start_time=13.0,
        look_events=[LookEvent(0.5, 12.0, (7.0, 1.6, 1.45)),
                     LookEvent(12.0, 41.0, stone_point),
                     LookEvent(41.0, 60.0, (14.0, 1.2, 1.45))],
        prop_events=[PropEvent(32.0, 38.5, counter, side='left', height_m=0.19)],
        role='lead')

    # الشاب الذي ينتظر: يدخل ٤٨.٠، يصل ٦٠.٥، يقف وينظر، ثم ينتظر عند المقعد.
    reader = ActorSpec(
        'reader', [(-7.0, 0.02, 0), (0.0, 0.10, 0), (9.0, 0.20, 0), (26.0, 0.30, 0)],
        speed_mps=0.90,
        speed_keys=[(0.0, 0.90), (11.5, 0.90), (12.5, 0.0), (17.5, 0.0), (18.5, 0.62),
                    (27.0, 0.62), (28.0, 0.0), (400.0, 0.0)],
        start_time=48.0,
        look_events=[LookEvent(48.0, 57.0, (9.0, 1.1, 1.45)),
                     LookEvent(57.0, 74.0, stone_point),
                     LookEvent(74.0, 104.0, (11.0, 1.4, 1.40)),
                     LookEvent(104.0, 118.0, stone_point),
                     LookEvent(118.0, 132.0, (PLINTH[0] - 1.0, PLINTH[1], 1.55)),
                     LookEvent(132.0, 260.0, stone_point)],
        role='watcher')

    # العامل: يدخل ٩٦.٠، يصل ١١٦.٠، يرفع يده، تُوقفه نظرة، يمضي.
    keeper = ActorSpec(
        'keeper', [(-8.5, 0.18, 0), (0.0, 0.25, 0), (10.0, 0.45, 0), (26.0, 0.70, 0)],
        speed_mps=0.62,
        speed_keys=[(0.0, 0.62), (19.5, 0.62), (20.5, 0.0), (31.5, 0.0),
                    (32.5, 0.62), (400.0, 0.62)],
        start_time=96.0,
        look_events=[LookEvent(96.0, 110.0, (6.0, 0.6, 0.6)),
                     LookEvent(110.0, 116.0, stone_point),
                     LookEvent(116.0, 130.0, (PLINTH[0] - 1.2, PLINTH[1] - 0.2, 1.55)),
                     LookEvent(130.0, 300.0, (16.0, 1.0, 1.30))],
        # يمدّ يده فوق الحجر ولا يلمسه: اليد تبقى معلّقة ٠.٣٢ م فوق السطح.
        prop_events=[PropEvent(116.0, 122.0, counter, side='left', height_m=0.32)],
        role='sweeper')

    beats = []
    for start, end, cut, _ in shot_windows():
        beats.append(Beat(cut.note, cut.subject, round(cut.duration, 3), size=cut.size,
                          move=cut.move, angle_deg=cut.angle, height=cut.height,
                          target_height=cut.target_height, transition=0.0,
                          distance=cut.distance, note=cut.note))
    scene = StudioScene(asset_ref[0], [hero, reader, keeper], beats, width=width,
                        height=height, props=[counter, stone])
    return scene


asset_ref: list[GLB] = []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('الفصل_الأول.mp4'))
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--fps', type=int, default=24)
    parser.add_argument('--seconds', type=float, default=0.0,
                        help='ارندر جزءًا فقط (٠ = كل الفصل)')
    args = parser.parse_args()

    temp = Path('/tmp/animation_world_tests')
    temp.mkdir(parents=True, exist_ok=True)
    asset_ref.clear()
    asset_ref.append(GLB(ensure_asset()))
    scene = build_scene(args.width, args.height)
    duration = args.seconds or scene.duration
    soundtrack = temp / 'act1_score.wav'
    make_score(soundtrack, duration)
    renderer = WorldRenderer(args.width, args.height, scene.camera.fov, samples=1)
    extras = MultiActorExtras(renderer, asset_ref[0])
    print('RENDER', renderer.ctx.info.get('GL_RENDERER'), args.width, args.height,
          'duration', round(duration, 2), 'shots', len(scene.shots),
          'actors', list(scene.actors.actors), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # لا نصّ ولا ترجمة على الشاشة: صورة فقط. التصحيح اللوني دافئ خفيف يمنح
    # الفجر حرارته، والفينييت يُبقي العين في وسط الإطار.
    vf = ('eq=saturation=1.04:contrast=1.03:gamma=0.99,'
          'colorbalance=rs=0.035:gs=0.012:bs=-0.03:rm=0.02:bm=-0.02,'
          'vignette=PI/6,fade=t=in:st=0:d=1.2,'
          f'fade=t=out:st={max(0.0, duration - 2.0):.3f}:d=2.0,format=yuv420p')
    cmd = [ffmpeg, '-hide_banner', '-loglevel', 'warning', '-y',
           '-f', 'rawvideo', '-pixel_format', 'rgb24',
           '-video_size', f'{args.width}x{args.height}', '-framerate', str(args.fps),
           '-i', 'pipe:0', '-i', str(soundtrack),
           '-map', '0:v:0', '-map', '1:a:0', '-vf', vf,
           '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
           '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
           '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart',
           '-t', f'{duration:.3f}', str(args.output)]
    count = round(args.fps * duration)
    start = time.monotonic()
    logpath = temp / 'act1_ffmpeg.log'
    try:
        with logpath.open('wb') as log:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                    stderr=log)
            assert proc.stdin is not None
            try:
                for index in range(count):
                    time_s = index / args.fps
                    frame = scene.step(time_s, 0.0 if index == 0 else 1.0 / args.fps)
                    # من لم يدخل الإطار بعد لا يُرسم: قبل هذا السطر كان
                    # المنتظر والعامل يقفان عند بداية الممر فيظهران كأنهما
                    # نسختان من البطل (رُصد في الإطار ١٩٢ من النسخة الأولى).
                    visible = {name: human for name, human in frame.humans.items()
                               if scene.actors.actors[name].evaluated(time_s)}
                    extras.set_frames(visible, time_s, scene.camera.fov, args.height)
                    proc.stdin.write(renderer.render(frame.camera, frame.environment,
                                                     frame.lights, extras))
                    if index % 240 == 0 or index + 1 == count:
                        print('frame', index + 1, '/', count, 'shot', frame.shot_name,
                              'subject', frame.subject,
                              'elapsed', round(time.monotonic() - start, 1), 's', flush=True)
            except Exception:
                proc.kill()
                proc.wait()
                raise
            finally:
                if not proc.stdin.closed:
                    proc.stdin.close()
            code = proc.wait()
        if code:
            raise RuntimeError(f'FFmpeg {code}: {logpath.read_text(errors="replace")}')
    finally:
        extras.release()
        renderer.release()
    summary = scene.summary()
    print('SUMMARY', {key: (round(value, 4) if isinstance(value, float) else value)
                      for key, value in summary.items()})
    print('DONE', args.output, args.output.stat().st_size, 'bytes',
          'elapsed', round(time.monotonic() - start, 1), 's', flush=True)


if __name__ == '__main__':
    main()
