#!/usr/bin/env python3
"""Render the 12-second film to H.264/AAC, without saving intermediate frames."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import time
import imageio_ffmpeg
from .bird_renderer import BirdRenderer,SceneExtras
from .film_scene import FilmScene
from .gltf_asset import GLB,ensure_asset
from .human_renderer import HumanRenderer
from .score import make_score
from .world_renderer import WorldRenderer


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=Path('خطوة_وجناح.mp4'))
    ap.add_argument('--width',type=int,default=1280)
    ap.add_argument('--height',type=int,default=720)
    ap.add_argument('--fps',type=int,default=24)
    ap.add_argument('--duration',type=float,default=12.)
    ap.add_argument('--samples',type=int,default=4)
    args=ap.parse_args()
    if args.width%2 or args.height%2 or args.fps<=0 or args.duration<2:
        raise SystemExit('Use even image dimensions, positive FPS, and duration >=2s')
    temp=Path('/tmp/animation_world_tests');temp.mkdir(parents=True,exist_ok=True)
    soundtrack=temp/'original_score.wav';score=make_score(soundtrack,args.duration)
    asset=GLB(ensure_asset());scene=FilmScene(asset)
    renderer=WorldRenderer(args.width,args.height,42,samples=args.samples)
    human=HumanRenderer(renderer.ctx,asset);bird=BirdRenderer(renderer.ctx);extras=SceneExtras(human,bird)
    print('RENDER',renderer.ctx.info.get('GL_RENDERER'),'resolution',args.width,args.height,
          'fps',args.fps,'duration',args.duration,'MSAA',args.samples,'score',score,flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    fade_out=max(0,args.duration-.85)
    vf=f'fade=t=in:st=0:d=0.65,fade=t=out:st={fade_out}:d=0.85,format=yuv420p'
    cmd=[ffmpeg,'-hide_banner','-loglevel','warning','-y',
         '-f','rawvideo','-pixel_format','rgb24','-video_size',f'{args.width}x{args.height}',
         '-framerate',str(args.fps),'-i','pipe:0','-i',str(soundtrack),
         '-map','0:v:0','-map','1:a:0','-vf',vf,
         '-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p',
         '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
         '-c:a','aac','-b:a','160k','-movflags','+faststart','-t',str(args.duration),str(args.output)]
    count=round(args.fps*args.duration);start=time.monotonic();logpath=temp/'ffmpeg_encode.log'
    try:
        with logpath.open('wb') as log:
            proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
            assert proc.stdin is not None
            try:
                for i in range(count):
                    t=i/args.fps
                    frame=scene.step(t,0 if i==0 else 1/args.fps)
                    human.set_frame(frame.human);bird.set_time(t)
                    proc.stdin.write(renderer.render(frame.camera,frame.environment,frame.lights,extras))
                    if i%48==0 or i+1==count:
                        print('frame',i+1,'/',count,'elapsed',round(time.monotonic()-start,1),'s',flush=True)
            except Exception:
                proc.kill();proc.wait();raise
            finally:
                if not proc.stdin.closed:proc.stdin.close()
            code=proc.wait()
        if code:raise RuntimeError(f'FFmpeg exited {code}; see {logpath.read_text(errors="replace")}')
    finally:
        bird.release();human.release();renderer.release()
    print('DONE',args.output,'bytes',args.output.stat().st_size,'elapsed',round(time.monotonic()-start,1),'s',flush=True)

if __name__=='__main__':main()
