#!/usr/bin/env python3
"""Render the multi-actor studio scene to H.264 with an original score.

This is the studio pipeline: a planned shot list, several independently animated
characters, a directed camera, props with measured contact and the same world the
original film used. Frames are streamed straight into FFmpeg, so a long scene
never has to fit in memory.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import time

import imageio_ffmpeg

from .actors import ActorSpec, HandEvent, LookEvent, PropEvent
from .bird_renderer import BirdRenderer
from .gltf_asset import GLB, ensure_asset
from .human_renderer import HumanRenderer
from .render_movie import SceneExtras  # noqa: F401  (kept for API parity)
from .screenplay import Beat
from .score import make_score
from .studio_scene import Prop, StudioScene
from .world_renderer import WorldRenderer


class MultiActorExtras:
    """Draws every actor in the scene, plus the birds and their contact shadows.

    The character mesh is 167k vertices, which is the single most expensive thing
    on a software GL path, so actors that project to a handful of pixels are
    skipped instead of drawn for nothing.
    """

    def __init__(self, renderer, asset: GLB, min_pixels: float = 26.0):
        self.human = HumanRenderer(renderer.ctx, asset)
        self.bird = BirdRenderer(renderer.ctx)
        self.frames: dict = {}
        self.time = 0.0
        self.min_pixels = float(min_pixels)
        self.drawn = 0
        self.culled = 0
        self.human_fov = 32.0
        self.human_height = 480

    def set_frames(self, humans: dict, time: float = 0.0, fov: float = 32.0,
                   height: int = 480) -> None:
        self.frames = humans
        self.time = float(time)
        self.human_fov = float(fov)
        self.human_height = int(height)

    def draw(self, vp, pose) -> None:
        from .human_renderer import projected_height
        self.drawn = self.culled = 0
        for name in sorted(self.frames):
            frame = self.frames[name]
            point = frame.body.root.position
            size = projected_height(pose, point, self.human_fov, self.human_height)
            if size < self.min_pixels:
                self.culled += 1
                continue
            self.drawn += 1
            self.human.set_frame(frame)
            self.human.draw(vp, pose)
        self.bird.set_time(self.time)
        self.bird.draw(vp, pose)

    def draw_shadow(self, vp) -> None:
        for name in sorted(self.frames):
            self.human.set_frame(self.frames[name])
            self.human.draw_shadow(vp)

    def release(self) -> None:
        self.bird.release()
        self.human.release()


def build_scene(asset: GLB, width: int, height: int) -> StudioScene:
    # The counter stands on the walkway edge; the hero stops beside it, touches
    # the top, then walks on. The stop is aligned to double support by the rig.
    counter = Prop('counter', (4.30, 0.90, 0.47), size=(1.35, 0.44, 0.94))
    specs = [
        ActorSpec(
            'hero', [(0.0, 0.25, 0), (4.0, 0.35, 0), (9.0, 0.55, 0), (14.0, 0.85, 0)],
            speed_mps=1.05,
            speed_keys=[(0.0, 1.05), (3.05, 1.05), (3.85, 0.0), (6.35, 0.0),
                        (7.15, 1.05), (12.0, 1.05)],
            look_events=[LookEvent(0.6, 3.2, (5.6, 3.4, 1.55)),
                         LookEvent(4.0, 7.4, (4.35, 0.92, 0.98))],
            prop_events=[PropEvent(4.15, 6.15, counter, side='left', height_m=0.19)],
            role='lead'),
        ActorSpec(
            # The partner walks a lane further from the lens: at 1.15-1.75 m he
            # crossed the camera-to-hero line and blocked the shot for 0.9 s
            # (measured blocked_ratio 0.094, the cap below is 0.05).
            'friend', [(1.2, -2.35, 0), (4.6, -2.15, 0), (9.4, -1.95, 0), (14.0, -1.80, 0)],
            speed_mps=0.93,
            look_events=[LookEvent(0.8, 4.6, (4.6, 0.3, 1.55)),
                         LookEvent(4.6, 8.2, (3.9, 0.6, 1.3))],
            role='partner'),
    ]
    beats = [
        # Hard cuts, deliberately: the soft 1.2 s "transitions" were blending two
        # framings and the camera chased the blend, which is where the measured
        # 3.7 m-per-frame camera snaps came from. Cutting is what a film does.
        Beat('establish', 'hero', 2.2, size='wide', move='truck', angle_deg=16,
             transition=0.0, note='both walkers, the counter coming up on the left'),
        Beat('follow', 'hero', 2.4, size='full', move='push_in', angle_deg=26,
             transition=0.0, note='settle on the lead as he slows'),
        # 2.1 m from the plinth: the hand has to be big enough to read as a
        # hand touching a surface, which the default "medium" distance (4.1 m)
        # did not manage — the contact was 40 pixels tall.
        Beat('contact', 'hero', 2.6, size='medium', move='truck', angle_deg=200,
             height=1.60, target_height=1.10, transition=0.0, cross_axis=True,
             distance=3.0,
             note='three-quarter on the plinth: the hand, the stone and the partner behind'),
        Beat('partner', 'friend', 2.2, size='medium', move='orbit', angle_deg=18,
             target_height=1.22, cross_axis=True, transition=0.0,
             note='the partner watching'),
        Beat('close', 'hero', 2.4, size='close', move='handheld', angle_deg=175,
             target_height=1.44, transition=0.0, note='close on his face'),
    ]
    return StudioScene(asset, specs, beats, width=width, height=height, props=[counter])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('الاستوديو.mp4'))
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--fps', type=int, default=24)
    parser.add_argument('--samples', type=int, default=1)
    args = parser.parse_args()
    if args.width % 2 or args.height % 2 or args.fps <= 0:
        raise SystemExit('Use even image dimensions and a positive FPS')

    temp = Path('/tmp/animation_world_tests')
    temp.mkdir(parents=True, exist_ok=True)
    asset = GLB(ensure_asset())
    scene = build_scene(asset, args.width, args.height)
    soundtrack = temp / 'studio_score.wav'
    score = make_score(soundtrack, scene.duration)
    renderer = WorldRenderer(args.width, args.height, scene.camera.fov, samples=args.samples)
    extras = MultiActorExtras(renderer, asset)
    print('RENDER', renderer.ctx.info.get('GL_RENDERER'), args.width, args.height,
          'fps', args.fps, 'duration', scene.duration, 'shots', len(scene.shots),
          'actors', list(scene.actors.actors), 'score', score, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    fade_out = max(0.0, scene.duration - 0.8)
    vf = f'fade=t=in:st=0:d=0.5,fade=t=out:st={fade_out}:d=0.8,format=yuv420p'
    cmd = [ffmpeg, '-hide_banner', '-loglevel', 'warning', '-y',
           '-f', 'rawvideo', '-pixel_format', 'rgb24',
           '-video_size', f'{args.width}x{args.height}', '-framerate', str(args.fps),
           '-i', 'pipe:0', '-i', str(soundtrack),
           '-map', '0:v:0', '-map', '1:a:0', '-vf', vf,
           '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
           '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
           '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart',
           '-t', str(scene.duration), str(args.output)]
    count = round(args.fps * scene.duration)
    start = time.monotonic()
    logpath = temp / 'studio_ffmpeg.log'
    try:
        with logpath.open('wb') as log:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                    stderr=log)
            assert proc.stdin is not None
            try:
                for index in range(count):
                    time_s = index / args.fps
                    frame = scene.step(time_s, 0.0 if index == 0 else 1.0 / args.fps)
                    extras.set_frames(frame.humans, time_s, scene.camera.fov, args.height)
                    proc.stdin.write(renderer.render(frame.camera, frame.environment,
                                                     frame.lights, extras))
                    if index % 24 == 0 or index + 1 == count:
                        print('frame', index + 1, '/', count,
                              'shot', frame.shot_name, 'subject', frame.subject,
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
            raise RuntimeError(f'FFmpeg exited {code}; see {logpath.read_text(errors="replace")}')
    finally:
        extras.release()
        renderer.release()
    print('SUMMARY', scene.summary())
    print('DONE', args.output, 'bytes', args.output.stat().st_size,
          'elapsed', round(time.monotonic() - start, 1), 's', flush=True)


if __name__ == '__main__':
    main()
