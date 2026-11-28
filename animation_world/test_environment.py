#!/usr/bin/env python3
"""Stage 3: deterministic streaming and three genuine perspective renders."""
from __future__ import annotations
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from .camera import CameraPose
from .environment import WorldEnvironment
from .geometry import environment_mesh
from .projection import project
import numpy as np
from .world_renderer import WorldRenderer


def run(out=Path('/tmp/animation_world_tests')):
    out.mkdir(parents=True,exist_ok=True)
    env=WorldEnvironment(seed=2026,radius=40)
    first=env.visible((0,-6,2.5),(0,0,0))
    state={it.id:it for it in first}
    env.visible((150,-6,2.5),(150,0,0))  # force eviction
    returned=env.visible((0,-6,2.5),(0,0,0))
    assert {it.id:it for it in returned}==state
    other=WorldEnvironment(seed=2026,radius=40)
    for index in (9,-5,2,0,-1,3):other.chunk(index)
    assert {it.id:it for it in other.visible((0,-6,2.5),(0,0,0))}==state
    vertices_a,indices_a=environment_mesh(env.chunk(2))
    vertices_b,indices_b=environment_mesh(other.chunk(2))
    assert np.array_equal(vertices_a,vertices_b) and np.array_equal(indices_a,indices_b)
    changed=WorldEnvironment(seed=2027,radius=40).chunk(0)
    assert changed!=env.chunk(0)
    ids=[it.id for it in first];assert len(ids)==len(set(ids))
    assert all(abs(it.position[1])>2.3 for it in first if it.kind in ('tree','bench','shrub','flower'))
    assert all(abs(it.position[1])>=2.0 for it in first if it.kind=='lamp')
    # Same orientation, translated camera: fixed nearby feature should move more
    # in screen space than a feature approximately on the same farther ray.
    a=CameraPose((0,-6,2.5),(4,0,1.2));b=CameraPose((1,-6,2.5),(5,0,1.2))
    near=(4,0,1.6);far=(8,6,1.6)
    def displacement(point):
        p=project(point,a,640,360);q=project(point,b,640,360)
        assert p and q
        return ((p[0]-q[0])**2+(p[1]-q[1])**2)**.5
    near_shift,far_shift=displacement(near),displacement(far)
    assert near_shift>far_shift>0,(near_shift,far_shift)
    renderer=WorldRenderer(640,360,46)
    frames=[]
    for step in (0,2,4):
        pose=CameraPose((step-3,-5.8,2.4),(step+4,0,1.15))
        items=env.visible(pose.position,(step,0,0));lights=env.light_positions(pose.position,(step,0,0))
        frames.append(renderer.image(pose,items,lights))
    sheet=Image.new('RGB',(640*3,390),(240,243,239));draw=ImageDraw.Draw(sheet)
    try:f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
    except OSError:f=ImageFont.load_default()
    for i,frame in enumerate(frames):
        sheet.paste(frame,(640*i,30))
        draw.text((640*i+10,8),f'SAME WORLD  |  camera x shift = {i*2} m  |  seed 2026',font=f,fill=(31,50,43))
    target=out/'03_environment_parallax.png';sheet.save(target)
    renderer.release()
    result={'items_in_initial_visible_chunks':len(first),'same_seed_evicted_reload_equal':True,
            'same_seed_different_load_order_equal':True,'mesh_identical_across_load_orders':True,
            'different_seed_changes':True,
            'near_pixel_shift':near_shift,'far_pixel_shift':far_shift}
    print('ENVIRONMENT STAGE numeric results:',result)
    print('ENVIRONMENT STAGE visual diagnostic:',target)
    return result

if __name__=='__main__':run()
