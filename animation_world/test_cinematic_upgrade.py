#!/usr/bin/env python3
"""Regression checks for smooth acceleration and camera lead."""
from animation_world.root_motion import CubicPath, RootMotion, SpeedProfile
from animation_world.camera import Camera, CameraConfig

def run():
    profile=SpeedProfile([(0,0),(1,1.2),(4,1.2),(5,0)])
    path=CubicPath.straight((0,0,0),(1,0,0),20)
    root=RootMotion(path,1.2,speed_profile=profile)
    a=root.state(.0);b=root.state(.5);c=root.state(1.0);d=root.state(4.5);e=root.state(5.0)
    assert a.velocity[0] == 0
    assert 0 < b.position[0] < c.position[0]
    assert d.position[0] > c.position[0]
    assert abs(e.velocity[0]) < 1e-9
    cam=Camera(root.state(2),'follow',CameraConfig())
    p=cam.update(root.state(2.1),1/24)
    assert p.look_at[0] > root.state(2.1).position[0]
    print('PASS: smooth speed envelope, integrated root distance, predictive camera lead')
if __name__=='__main__':run()
