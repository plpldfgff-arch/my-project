#!/usr/bin/env python3
"""Integrated animation diagnostics, including real skinned sole samples."""
from __future__ import annotations
from pathlib import Path
from math import acos,degrees
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from .bird_renderer import BirdRenderer,SceneExtras,bird_position
from .film_scene import FilmScene
from .gltf_asset import GLB,ensure_asset
from .human_renderer import HumanRenderer
from .projection import project
from .world_renderer import WorldRenderer


def approximate_prop_bounds(item):
    """Conservative simple boxes for bench/lamp/trunk/shrub; not triangle CCD."""
    x,y,_=item.position
    if item.kind=='bench':return ((x-.725,y-.26,0),(x+.725,y+.26,1.05))
    if item.kind=='lamp':return ((x-.17,y-.17,0),(x+.17,y+.17,3.32))
    if item.kind=='tree':
        r=item.scale[0]*.05
        return ((x-r,y-r,0),(x+r,y+r,item.scale[0]*.64))  # trunk only
    if item.kind=='shrub':
        r=item.scale[0]*1.35
        return ((x-r,y-r,0),(x+r,y+r,1.5*r))
    return None


def run(out=Path('/tmp/animation_world_tests')):
    out.mkdir(parents=True,exist_ok=True)
    asset=GLB(ensure_asset());scene=FilmScene(asset)
    renderer=WorldRenderer(640,360,42);human=HumanRenderer(renderer.ctx,asset)
    bird=BirdRenderer(renderer.ctx);extras=SceneExtras(human,bird)
    frames={};wanted=[0.,.5,1.5,2.5,3.5,5.75,8.5,11.5]
    wanted_i={round(t*24):t for t in wanted}
    max_anchor=max_ik=0.;unreachable=0;min_sole=1e9;max_stance_sole=-1e9
    sole_samples=0;max_cam_step=0.;prev_cam=None;framing=[]
    max_stance_angle=0.;previous_foot={};stance_flex=[]
    min_hand_prop=1e9;min_hand_bird=1e9
    inverse_inverse_bind=np.linalg.inv(asset.inverse_bind)
    joint_ids={side:[asset.joints.index(asset.by_name[side.capitalize()+part])
                     for part in ('UpLeg','Leg','Foot')] for side in ('left','right')}
    hand_ids={side:asset.joints.index(asset.by_name[side.capitalize()+'Hand']) for side in ('left','right')}
    feet={side:(asset.positions[:,1]<.22)&((asset.positions[:,0]>.03) if side=='left' else (asset.positions[:,0]<-.03))
          for side in ('left','right')}
    for i in range(12*24):
        t=i/24;frame=scene.step(t,0 if i==0 else 1/24);f=frame.human
        if prev_cam is not None:max_cam_step=max(max_cam_step,np.linalg.norm(np.array(frame.camera.position)-prev_cam))
        prev_cam=np.array(frame.camera.position)
        for side in ('left','right'):
            max_ik=max(max_ik,f.error[side]);unreachable+=not f.reachable[side]
            hand_id=hand_ids[side]
            hand=(f.model@f.skin[hand_id]@inverse_inverse_bind[hand_id])[:3,3]
            min_hand_bird=min(min_hand_bird,float(np.linalg.norm(hand-bird_position(t))))
            for item in frame.environment:
                bounds=approximate_prop_bounds(item)
                if bounds is None:continue
                low,high=np.asarray(bounds[0]),np.asarray(bounds[1])
                difference=np.maximum(np.maximum(low-hand,0),hand-high)
                min_hand_prop=min(min_hand_prop,float(np.linalg.norm(difference)))
            if f.body.planted[side]:
                err=np.linalg.norm(np.asarray(f.ankle_world[side])-f.body.anchors[side])
                max_anchor=max(max_anchor,err)
                joint_positions=[]
                for joint in joint_ids[side]:
                    transform=f.model@f.skin[joint]@inverse_inverse_bind[joint]
                    joint_positions.append(transform[:3,3])
                upper=joint_positions[0]-joint_positions[1]
                lower=joint_positions[2]-joint_positions[1]
                cosine=np.dot(upper,lower)/(np.linalg.norm(upper)*np.linalg.norm(lower))
                stance_flex.append(180-degrees(acos(float(np.clip(cosine,-1,1)))))
                if side in previous_foot:
                    old_anchor,old_rotation=previous_foot[side]
                    if np.linalg.norm(np.asarray(f.body.anchors[side])-old_anchor)<1e-8:
                        relative=old_rotation.T@f.foot_rotation_world[side]
                        angle=degrees(acos(float(np.clip((np.trace(relative)-1)/2,-1,1))))
                        max_stance_angle=max(max_stance_angle,angle)
                previous_foot[side]=(np.asarray(f.body.anchors[side]),f.foot_rotation_world[side])
            else:
                previous_foot.pop(side,None)
            sole=scene.rig.skinned_vertices(f,feet[side]);minimum=float(sole[:,2].min())
            min_sole=min(min_sole,minimum);sole_samples+=len(sole)
            if f.body.planted[side]:max_stance_sole=max(max_stance_sole,minimum)
        if i in wanted_i:
            human.set_frame(f);bird.set_time(t)
            frames[t]=(renderer.image(frame.camera,frame.environment,frame.lights,extras),frame.camera_mode)
            rp=f.body.root.position
            head=project((rp[0],rp[1],1.78),frame.camera,640,360,42)
            foot=project((rp[0],rp[1],.02),frame.camera,640,360,42)
            assert head and foot
            framing.append((t,round(head[1]/360,3),round(foot[1]/360,3)))
    assert unreachable==0,(unreachable,max_ik)
    assert max_anchor<1e-5,(max_anchor,max_ik)
    assert max_stance_angle<.001,max_stance_angle
    # Broad phase concerns HAND JOINTS and rough boxes, not the whole hand mesh.
    assert min_hand_prop>.30 and min_hand_bird>.30,(min_hand_prop,min_hand_bird)
    # Sampled shoe/lower-leg vertices against planar path top; discrete test only.
    assert min_sole>.011,('sole went >2 mm below the .013 m path top',min_sole)
    assert max_stance_sole<.015,('stance sole floats >2 mm',max_stance_sole)
    assert all(.01<h<.91 and .09<f<.99 for _,h,f in framing),framing
    assert max_cam_step<.20,max_cam_step
    assert len(frames)==len(wanted)
    cellw,cellh=480,290
    sheet=Image.new('RGB',(cellw*4,cellh*2),(244,246,242));d=ImageDraw.Draw(sheet)
    try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
    except OSError:font=ImageFont.load_default()
    for i,t in enumerate(wanted):
        im,mode=frames[t];x=(i%4)*cellw;y=(i//4)*cellh
        sheet.paste(im.resize((480,270),Image.Resampling.LANCZOS),(x,y+20))
        d.text((x+7,y+3),f't={t:4.2f}s    {mode.upper()}    |    continuous 3D world',font=font,fill=(39,56,48))
    target=out/'04_integration_skin_camera.png';sheet.save(target)
    result={'frames':12*24,'ik_solutions':12*24*2,'unreachable':unreachable,
            'max_ankle_target_error_m':max_ik,'max_planted_ankle_slip_m':max_anchor,
            'max_stance_angular_step_deg':max_stance_angle,
            'mean_stance_knee_flex_deg':float(np.mean(stance_flex)),
            'max_stance_knee_flex_deg':float(max(stance_flex)),
            'repaired_shoe_influences':asset.repaired_shoe_weights,
            'min_hand_joint_to_rough_prop_box_m':min_hand_prop,
            'min_hand_joint_to_bird_center_m':min_hand_bird,
            'sampled_shoe_lower_leg_vertices':sole_samples,'min_sampled_shoe_z_m':min_sole,
            'max_planted_lowest_sole_z_m':max_stance_sole,'path_top_z_m':.013,
            'max_camera_step_m_at_24fps':float(max_cam_step),'framing_head_foot':framing,
            'bird_start':bird_position(0),'bird_final':bird_position(11.5)}
    print('INTEGRATION numeric results:',result)
    print('INTEGRATION visual diagnostic:',target)
    bird.release();human.release();renderer.release()
    return result

if __name__=='__main__':run()
