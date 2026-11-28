#!/usr/bin/env python3
"""Decode the final video, inspect sampling and output temporary review sheet."""
from __future__ import annotations
from pathlib import Path
import argparse,subprocess
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw,ImageFont


def run(path:Path,out=Path('/tmp/animation_world_tests'),frames: int | None = None,
        width_expected: int = 1280, height_expected: int = 720, cut_times=()):
    out.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(path));assert cap.isOpened(),f'Cannot decode {path}'
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps=float(cap.get(cv2.CAP_PROP_FPS));reported=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # المدة صارت معاملًا: التحقق كان يفرض ٢٨٨ إطارًا (١٢ ثانية) فيفشل أي فيلم أطول.
    assert (width,height)==(width_expected,height_expected), (width, height)
    assert abs(fps-24)<1e-6, fps
    if frames is not None:
        assert reported==frames, (reported, frames)
    wanted=[.75,1.75,3.5,5.75,8.5,11.]
    indexes={round(t*fps):t for t in wanted};images={};diffs=[];prev=None;i=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        if prev is not None and .8*fps<i<11.15*fps:
            # Mean RGB difference is a coarse cut/sudden-change detector, not
            # an artistic judgement or a proof of continuous geometry.
            diff=float(np.mean(cv2.absdiff(frame,prev)))
            # القطع المقصود يُستثنى: مقياس «تغيّر مفاجئ» يخصّ داخل اللقطة،
            # وإلا صار كل قطع في الفيلم مخالفة (قياس ٤١.٦ عند ٤.٥ ث).
            if not any(abs(i/fps-c)<2.0/fps for c in cut_times):
                diffs.append((diff,i/fps))
        if i in indexes:
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            images[indexes[i]]=Image.fromarray(rgb).resize((640,360),Image.Resampling.LANCZOS)
        prev=frame;i+=1
    cap.release();assert i==reported and len(images)==len(wanted)
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    raw=subprocess.check_output([ff,'-v','error','-i',str(path),'-map','0:a:0',
                                 '-f','f32le','-ac','2','-ar','48000','-'])
    audio=np.frombuffer(raw,dtype='<f4');duration=len(audio)/2/48000
    rms=float(np.sqrt(np.mean(audio*audio)));peak=float(np.max(np.abs(audio)))
    # مدة الصوت تُقاس على الفيلم نفسه، لا على ١٢ ثانية ثابتة.
    expected_audio = (frames / 24.0) if frames else 12.0
    assert abs(duration-expected_audio)<.15, (duration, expected_audio)
    assert 0.01<rms<.4 and peak<.95, (rms, peak)
    assert max(d for d,t in diffs)<18,sorted(diffs,reverse=True)[:5]
    sheet=Image.new('RGB',(1920,760),(247,248,244));d=ImageDraw.Draw(sheet)
    try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
    except OSError:font=ImageFont.load_default()
    for j,t in enumerate(wanted):
        x=(j%3)*640;y=(j//3)*380
        d.text((x+10,y+3),f'ENCODED VIDEO   |   {t:.2f} seconds',font=font,fill=(40,58,49))
        sheet.paste(images[t],(x,y+20))
    review=out/'06_encoded_video_review.png';sheet.save(review)
    result={'width':width,'height':height,'fps':fps,'decoded_frames':i,
            'video_duration_s':i/fps,'audio_duration_s':duration,
            'audio_rms_dbfs':20*np.log10(rms),'audio_peak_dbfs':20*np.log10(peak),
            'median_adjacent_frame_absdiff':float(np.median([x for x,t in diffs])),
            'maximum_adjacent_frame_absdiff':max(diffs),'file_bytes':path.stat().st_size}
    print('FINAL VIDEO validation:',result);print('FINAL VIDEO visual review:',review)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('path',nargs='?',type=Path,default=Path('خطوة_وجناح.mp4'))
    run(parser.parse_args().path)
