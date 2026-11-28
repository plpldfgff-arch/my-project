"""Perspective projection utilities for diagnostics and the OpenGL renderer."""
from __future__ import annotations
from math import radians, tan
import numpy as np
from .camera import CameraPose


def normalize(v):
    a=np.asarray(v,dtype=np.float64); n=np.linalg.norm(a)
    if n<1e-12:raise ValueError('zero vector')
    return a/n


def view_matrix(pose: CameraPose):
    eye=np.asarray(pose.position,dtype=np.float64)
    forward=normalize(np.asarray(pose.look_at)-eye)
    right=normalize(np.cross(forward,(0,0,1)))
    up=np.cross(right,forward)
    m=np.eye(4,dtype=np.float64)
    m[0,:3]=right; m[1,:3]=up; m[2,:3]=-forward
    m[:3,3]=-m[:3,:3]@eye
    return m


def perspective(fov_y_deg: float, aspect: float, near=.08, far=100.0):
    if not 0<fov_y_deg<179 or aspect<=0 or not 0<near<far:raise ValueError('bad lens')
    f=1/tan(radians(fov_y_deg)/2)
    m=np.zeros((4,4),dtype=np.float64)
    m[0,0]=f/aspect;m[1,1]=f;m[2,2]=(far+near)/(near-far)
    m[2,3]=2*far*near/(near-far);m[3,2]=-1
    return m


def project(point,pose: CameraPose,width: int,height: int,fov_y_deg=45):
    vec=np.array([*point,1.0],dtype=np.float64)
    clip=perspective(fov_y_deg,width/height)@view_matrix(pose)@vec
    if clip[3]<=.001:return None
    ndc=clip[:3]/clip[3]
    return ((ndc[0]*.5+.5)*width,(.5-ndc[1]*.5)*height,float(ndc[2]))
