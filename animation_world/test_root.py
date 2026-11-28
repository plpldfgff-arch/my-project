#!/usr/bin/env python3
"""Stage 1: numeric tests and a temporary, actual-position visual sheet.

Run from /home/user with: python -B -m animation_world.test_root
No camera/environment implementation is imported at this stage.
"""
from __future__ import annotations
from math import sqrt
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from أساس_التحريك_الواقعي import norm, sub
from .root_motion import CubicPath, RootMotion
from .locomotion import IKWalkAdapter


def run(out: Path = Path('/tmp/animation_world_tests')) -> dict:
    out.mkdir(parents=True,exist_ok=True)
    path = CubicPath.straight((0,0,0),(1,0,0),8)
    motion = RootMotion(path,1.05)
    walk = IKWalkAdapter(motion)
    peak_slip = peak_bone = peak_target = peak_reconstruction = 0.0
    unreachable = 0
    for i in range(2401):
        t=i/600
        p=walk.pose(t)
        peak_reconstruction=max(peak_reconstruction,
            norm(sub(p.root.transform.inverse().point(p.world['head']),p.local['head'])))
        for side in ('left','right'):
            hip,knee,ankle=(p.world[f'{side}_{a}'] for a in ('hip','knee','ankle'))
            peak_bone=max(peak_bone,abs(norm(sub(knee,hip))-walk.upper),
                          abs(norm(sub(ankle,knee))-walk.lower))
            peak_target=max(peak_target,p.ik_error[side])
            unreachable+=not p.reachable[side]
            if p.planted[side]:
                peak_slip=max(peak_slip,norm(sub(ankle,p.anchors[side])))
    assert unreachable == 0, f'{unreachable} IK poses beyond reach'
    assert peak_slip < 1e-8 and peak_bone < 1e-8 and peak_target < 1e-8
    assert abs(motion.world_position(3)[0]-3.15)<1e-8
    curve=IKWalkAdapter(RootMotion(CubicPath([(0,0,0),(3,0,0),(6,.7,0),(12,1.8,0)]),1.05))
    curved_slip=0.;curved_unreachable=0
    for i in range(3601):
        p=curve.pose(i/600)
        for side in ('left','right'):
            if p.planted[side]:curved_slip=max(curved_slip,norm(sub(p.world[side+'_ankle'],p.anchors[side])))
            curved_unreachable+=not p.reachable[side]
    assert curved_unreachable==0 and curved_slip<1e-8
    results={'sample_times':2401,'ik_solutions':4802,'unreachable':unreachable,
             'max_stance_anchor_error_m':peak_slip,'max_bone_length_error_m':peak_bone,
             'max_ik_target_error_m':peak_target,'max_inverse_error_m':peak_reconstruction,
             'curve_samples':3601,'curve_unreachable':curved_unreachable,'curve_stance_error_m':curved_slip}

    # Four same-camera panels show moving WORLD coordinates, not a local-in-place
    # cheat. Green/orange small disks are the expected world-locked stance ankles.
    S=2; pw,ph=650,275
    im=Image.new('RGB',(pw*2*S,ph*2*S),(237,240,236)); d=ImageDraw.Draw(im)
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    try: f=ImageFont.truetype(font,14*S); small=ImageFont.truetype(font,10*S)
    except OSError: f=small=ImageFont.load_default()
    def text(xy,s,fill=(31,42,45),font_=f): d.text((xy[0]*S,xy[1]*S),s,fill=fill,font=font_)
    def panel(idx,t):
        ox=(idx%2)*pw; oy=(idx//2)*ph
        d.rectangle((ox*S,oy*S,(ox+pw-1)*S,(oy+ph-1)*S),fill=(249,250,247),outline=(205,213,205),width=2)
        p=walk.pose(t)
        def proj(v):
            x,y,z=v
            return ((ox+70+x*105+y*38)*S,(oy+218-z*106+y*12)*S)
        def ln(a,b,fill,width=1):d.line([proj(a),proj(b)],fill=fill,width=width*S)
        for x in range(0,6):
            ln((x,-.4,0),(x,.4,0),(221,227,219),1)
            text((ox+64+x*105,oy+230),str(x),(113,127,115),small)
        for y in (-.4,0,.4):ln((0,y,0),(5.1,y,0),(220,226,218),1)
        text((ox+20,oy+13),f'WORLD / t = {t:.2f} s    root x = {p.root.position[0]:.2f} m')
        text((ox+20,oy+252),'same fixed view  |  floor marks: 1 m  |  dots: stance anchors',(101,117,108),small)
        world=p.world
        def limb(names,color,width):
            for a,b in zip(names,names[1:]): ln(world[a],world[b],color,width)
        # Draw far side first for legibility.
        for side,color in [('right',(211,114,89)),('left',(34,142,126))]:
            limb([f'{side}_hip',f'{side}_knee',f'{side}_ankle',f'{side}_toe'],color,5)
            limb([f'{side}_shoulder',f'{side}_elbow',f'{side}_hand'],color,4)
            if p.planted[side]:
                px,py=proj(p.anchors[side]); r=5*S
                d.ellipse((px-r,py-r,px+r,py+r),outline=color,width=2*S)
        limb(['pelvis','spine','chest','neck','head'],(42,62,70),7)
        ln(world['left_shoulder'],world['right_shoulder'],(42,62,70),4)
        ln(world['left_hip'],world['right_hip'],(42,62,70),4)
        hx,hy=proj(world['head']); r=9*S
        d.ellipse((hx-r,hy-r,hx+r,hy+r),fill=(42,62,70))
        px,py=proj(p.root.position); r=3*S
        d.ellipse((px-r,py-r,px+r,py+r),fill=(76,91,153))
    for i,t in enumerate((0.0,0.5,1.25,2.0)): panel(i,t)
    im=im.resize((pw*2,ph*2),Image.Resampling.LANCZOS)
    target=out/'01_root_ik.png';im.save(target)
    print('ROOT STAGE numeric results:',results)
    print('ROOT STAGE visual diagnostic:',target)
    return results

if __name__=='__main__':run()
