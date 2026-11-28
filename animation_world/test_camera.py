#!/usr/bin/env python3
"""Stage 2: evaluate all camera modes and inspect actual perspective frames."""
from __future__ import annotations
from math import cos
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from أساس_التحريك_الواقعي import norm,sub
from .camera import Camera, CameraConfig
from .root_motion import CubicPath,RootMotion
from .locomotion import IKWalkAdapter
from .projection import project


def run(out=Path('/tmp/animation_world_tests')):
    out.mkdir(parents=True,exist_ok=True)
    root=RootMotion(CubicPath.straight((0,0,0),(1,0,0),14),1.0)
    walk=IKWalkAdapter(root)
    cam=Camera(root.state(0),config=CameraConfig(static_position=(8.0,-7.0,3),
                                                  static_look_at=(9.8,0,1)))
    fps=60; samples={}; prev=cam.position; maximum_step=0.
    schedule={2:'tracking',5:'dolly',8:'static'}
    wanted=[0,.9,2.9,4.9,5.9,7.9,8.9,10.8]
    wanted_frames={round(t*fps):t for t in wanted}
    for frame in range(int(10.8*fps)+1):
        t=frame/fps
        if t in schedule:cam.set_mode(schedule[t],transition_seconds=2.0)
        pose=cam.update(root.state(t),0 if frame==0 else 1/fps,dolly_distance=3.8-.25*cos(t))
        maximum_step=max(maximum_step,norm(sub(cam.position,prev)));prev=cam.position
        if frame in wanted_frames:samples[t]=(pose,walk.pose(t),cam.mode)
    assert len(samples)==len(wanted)
    # A stationary target must have identical exponential smoothing after 1 sec
    # at different frame rates, apart from roundoff.
    cfg=CameraConfig()
    ca,cb=Camera(root.state(0),config=cfg),Camera(root.state(0),config=cfg)
    fixed=root.state(1)
    for _ in range(24):ca.update(fixed,1/24)
    for _ in range(120):cb.update(fixed,1/120)
    damping_difference=norm(sub(ca.position,cb.position))
    assert damping_difference<1e-10
    assert maximum_step<.10, f'camera moved {maximum_step:.3f} m in one 60 fps step'
    pw,ph,S=430,300,2
    im=Image.new('RGB',(4*pw*S,2*ph*S),(245,246,242));d=ImageDraw.Draw(im)
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    try:f=ImageFont.truetype(font,12*S); small=ImageFont.truetype(font,9*S)
    except OSError:f=small=ImageFont.load_default()
    framing=[]
    for idx,t in enumerate(wanted):
        pose,body,mode=samples[t];ox=(idx%4)*pw;oy=(idx//4)*ph
        d.rectangle((ox*S,oy*S,(ox+pw-1)*S,(oy+ph-1)*S),fill=(250,250,247),outline=(210,218,212),width=2)
        def proj(pt):
            q=project(pt,pose,pw,ph,46)
            if q is None:return None
            return ((ox+q[0])*S,(oy+q[1])*S)
        def line(a,b,color,width=1):
            aa,bb=proj(a),proj(b)
            if aa and bb and all(-pw*S<q[0]<(ox+2*pw)*S and -ph*S<q[1]<(oy+2*ph)*S for q in (aa,bb)):
                # Crop at the panel so segments from nearby points can't spill.
                tmp=Image.new('RGBA',(pw*S,ph*S));td=ImageDraw.Draw(tmp)
                td.line([(aa[0]-ox*S,aa[1]-oy*S),(bb[0]-ox*S,bb[1]-oy*S)],fill=(*color,255),width=width*S)
                im.paste(tmp,(ox*S,oy*S),tmp)
        # Actual perspective ground plane, not a painted-moving background.
        for x in range(-3,20):line((x,-3,0),(x,3,0),(223,230,222))
        for y in range(-3,4):line((-3,y,0),(19,y,0),(223,230,222))
        for x in range(0,17,2):
            line((x,-.65,0),(x,-.65,.55),(164,184,167),3)
        w=body.world
        def limb(names,color,width):
            for a,b in zip(names,names[1:]):line(w[a],w[b],color,width)
        for side,color in [('right',(209,110,85)),('left',(34,142,126))]:
            limb([side+'_hip',side+'_knee',side+'_ankle',side+'_toe'],color,4)
            limb([side+'_shoulder',side+'_elbow',side+'_hand'],color,3)
        limb(['pelvis','spine','chest','neck','head'],(37,60,69),6)
        line(w['left_shoulder'],w['right_shoulder'],(37,60,69),3)
        h=proj(w['head'])
        if h:
            r=7*S;d.ellipse((h[0]-r,h[1]-r,h[0]+r,h[1]+r),fill=(37,60,69))
        q=project(w['pelvis'],pose,pw,ph,46)
        if q:framing.append((t,round(q[0]/pw,3),round(q[1]/ph,3)))
        # Place HUD on top after line drawing.
        d.rectangle((ox*S,oy*S,(ox+pw)*S,(oy+40)*S),fill=(245,247,243))
        d.text(((ox+10)*S,(oy+7)*S),f'{mode.upper()}    t={t:.2f}s',font=f,fill=(36,52,52))
        d.text(((ox+10)*S,(oy+23)*S),f'position ({pose.position[0]:.1f}, {pose.position[1]:.1f}, {pose.position[2]:.1f}) m',font=small,fill=(95,110,103))
    im=im.resize((pw*4,ph*2),Image.Resampling.LANCZOS)
    path=out/'02_camera_modes.png';im.save(path)
    assert all(.07<x<.93 and .08<y<.92 for _,x,y in framing),framing
    result={'max_camera_step_m_at_60fps':maximum_step,'fixed_target_24_vs_120fps_m':damping_difference,
            'pelvis_frame_xy_normalized':framing}
    print('CAMERA STAGE numeric results:',result)
    print('CAMERA STAGE visual diagnostic:',path)
    return result

if __name__=='__main__':run()
