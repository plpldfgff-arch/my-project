"""Baked 3D geometry for the deterministic park; coordinates are world metres."""
from __future__ import annotations

import os
from math import cos, pi, sin
from hashlib import sha256
import numpy as np
from .environment import EnvironmentItem

# material ids used by fragment shader: grass=0, stone=1, leaves=2,
# emissive=3, wood/metal/body=4, flower=5.

class MeshBuilder:
    def __init__(self):
        self.vertices=[];self.indices=[];self.count=0

    def add(self,positions,normals,indices,color,material=4):
        p=np.asarray(positions,dtype=np.float32).reshape(-1,3)
        n=np.asarray(normals,dtype=np.float32).reshape(-1,3)
        if len(p)!=len(n):raise ValueError('normal count')
        c=np.broadcast_to(np.asarray(color,dtype=np.float32),(len(p),3))
        m=np.full((len(p),1),material,dtype=np.float32)
        self.vertices.append(np.concatenate([p,n,c,m],axis=1))
        self.indices.append(np.asarray(indices,dtype=np.uint32).reshape(-1)+self.count)
        self.count+=len(p)

    def box(self,center,size,color,material=4,yaw=0):
        cx,cy,cz=center; sx,sy,sz=(v/2 for v in size)
        c,s=cos(yaw),sin(yaw)
        def point(v):
            x,y,z=v;return (cx+c*x-s*y,cy+s*x+c*y,cz+z)
        def normal(v):
            x,y,z=v;return (c*x-s*y,s*x+c*y,z)
        faces=[((1,0,0),[(sx,-sy,-sz),(sx,sy,-sz),(sx,sy,sz),(sx,-sy,sz)]),
               ((-1,0,0),[(-sx,sy,-sz),(-sx,-sy,-sz),(-sx,-sy,sz),(-sx,sy,sz)]),
               ((0,1,0),[(sx,sy,-sz),(-sx,sy,-sz),(-sx,sy,sz),(sx,sy,sz)]),
               ((0,-1,0),[(-sx,-sy,-sz),(sx,-sy,-sz),(sx,-sy,sz),(-sx,-sy,sz)]),
               ((0,0,1),[(-sx,-sy,sz),(sx,-sy,sz),(sx,sy,sz),(-sx,sy,sz)]),
               ((0,0,-1),[(-sx,sy,-sz),(sx,sy,-sz),(sx,-sy,-sz),(-sx,-sy,-sz)])]
        pos=[];norm=[];idx=[]
        for k,(n,verts) in enumerate(faces):
            pos.extend(point(v) for v in verts);norm.extend([normal(n)]*4)
            i=4*k;idx.extend([i,i+1,i+2,i,i+2,i+3])
        self.add(pos,norm,idx,color,material)

    def tube(self,start,end,radius0,radius1,color,material=4,sides=8):
        a=np.array(start,dtype=float);b=np.array(end,dtype=float);v=b-a
        length=np.linalg.norm(v)
        if length<1e-8:return
        v/=length
        ref=np.array([0.,0.,1.]) if abs(v[2])<.9 else np.array([1.,0.,0.])
        u=np.cross(v,ref);u/=np.linalg.norm(u);w=np.cross(v,u)
        positions=[];normals=[];indices=[]
        for i in range(sides):
            angle=2*pi*i/sides;rad=u*cos(angle)+w*sin(angle)
            positions.extend([a+rad*radius0,b+rad*radius1]);normals.extend([rad,rad])
        for i in range(sides):
            j=(i+1)%sides;indices += [2*i,2*j,2*j+1,2*i,2*j+1,2*i+1]
        self.add(positions,normals,indices,color,material)

    def ellipsoid(self,center,radii,color,material=2,lat=6,lon=10):
        cx,cy,cz=center;rx,ry,rz=radii
        positions=[];normals=[];indices=[]
        for i in range(lat+1):
            theta=pi*i/lat
            for j in range(lon+1):
                phi=2*pi*j/lon
                u=(sin(theta)*cos(phi),sin(theta)*sin(phi),cos(theta))
                positions.append((cx+rx*u[0],cy+ry*u[1],cz+rz*u[2]))
                n=np.array([u[0]/rx,u[1]/ry,u[2]/rz]);n/=np.linalg.norm(n)
                normals.append(n)
        for i in range(lat):
            for j in range(lon):
                a=i*(lon+1)+j;b=a+lon+1
                indices += [a,b,a+1,a+1,b,b+1]
        self.add(positions,normals,indices,color,material)

    def foliage(self,center,radii,color,rng,count=145):
        """Tiny non-billboard leaf-shaped 3D facets on an ellipsoid surface."""
        directions=rng.normal(size=(count,3));directions/=np.linalg.norm(directions,axis=1)[:,None]
        radii=np.asarray(radii);centers=np.asarray(center)+directions*radii
        normals=directions/radii;normals/=np.linalg.norm(normals,axis=1)[:,None]
        helper=np.tile([0.,0.,1.],(count,1));helper[np.abs(normals[:,2])>.9]=[1.,0.,0.]
        u=np.cross(normals,helper);u/=np.linalg.norm(u,axis=1)[:,None]
        v=np.cross(normals,u);angle=rng.random(count)*2*pi
        along=u*np.cos(angle)[:,None]+v*np.sin(angle)[:,None]
        across=-u*np.sin(angle)[:,None]+v*np.cos(angle)[:,None]
        length=rng.uniform(.045,.13,count);width=length*rng.uniform(.28,.48,count)
        centers=centers+normals*.012
        points=np.stack([centers-along*length[:,None],centers-across*width[:,None],
                         centers+along*length[:,None],centers+across*width[:,None]],axis=1)
        shade=rng.uniform(.82,1.14,(count,1));leaf_colors=np.asarray(color)*shade
        leaf_colors=np.clip(leaf_colors,0,1)
        indices=np.arange(count,dtype=np.uint32)[:,None]*4+np.array([0,1,2,0,2,3],dtype=np.uint32)
        self.add(points.reshape(-1,3),np.repeat(normals,4,axis=0),indices.ravel(),
                 np.repeat(leaf_colors,4,axis=0),2)

    def build(self):
        if not self.vertices:return np.zeros((0,10),np.float32),np.zeros(0,np.uint32)
        return np.ascontiguousarray(np.concatenate(self.vertices)),np.ascontiguousarray(np.concatenate(self.indices))


# Leaf triangles per canopy blob. Rendering here is vertex-bound on software GL,
# so this constant is the single biggest lever on frame time; the default keeps
# silhouettes soft without paying for invisible detail.
FOLIAGE_DENSITY = float(os.environ.get('LAMHA_FOLIAGE', '0.42'))


def environment_mesh(items: tuple[EnvironmentItem,...]):
    m=MeshBuilder()
    greens=[(.21,.38,.23),(.27,.43,.24),(.25,.39,.19),(.31,.45,.23),(.19,.34,.22)]
    trunk=(.30,.235,.17);steel=(.20,.23,.22);wood=(.43,.29,.18)
    for item in items:
        x,y,z=item.position;s=item.scale
        if item.kind=='ground':
            m.box(item.position,s,(.43,.52,.32),0)
        elif item.kind=='path':
            m.box(item.position,s,(.68,.63,.53),1)
        elif item.kind=='curb':
            m.box(item.position,s,(.58,.58,.51),4)
        elif item.kind=='tree':
            h=s[0];v=item.variant
            m.tube((x,y,0),(x,y,h*.64),h*.045,h*.026,trunk,6,9)
            # Stable leaf geometry adds irregular silhouettes rather than a
            # camera-facing tree sprite; no order-dependent random state.
            key=f'{item.id}:{x:.5f}:{y:.5f}'.encode()
            rng=np.random.default_rng(int.from_bytes(sha256(key).digest()[:8],'big'))
            for k in range(4):
                a=item.yaw+2*pi*k/4
                bx=x+cos(a)*h*.14;by=y+sin(a)*h*.14
                m.tube((x,y,h*.45),(bx,by,h*.72),h*.018,h*.008,trunk,6,7)
                color=greens[(v+k)%len(greens)]
                center=(bx,by,h*(.71+.025*(k%2)));radii=(h*.185,h*.16,h*.19)
                m.ellipsoid(center,radii,color,2,8,12)
                m.foliage(center,radii,color,rng,int(145*FOLIAGE_DENSITY))
            center=(x,y,h*.82);radii=(h*.22,h*.20,h*.20);color=greens[v%len(greens)]
            m.ellipsoid(center,radii,color,2,9,14)
            m.foliage(center,radii,color,rng,int(190*FOLIAGE_DENSITY))
        elif item.kind=='shrub':
            size=s[0]
            m.ellipsoid((x,y,size*.48),(size,size*.75,size*.52),greens[item.variant%5],2,5,8)
            m.ellipsoid((x+size*.33,y,size*.62),(size*.55,size*.65,size*.55),greens[(item.variant+1)%5],2,5,8)
        elif item.kind=='flower':
            size=s[0]
            m.tube((x,y,0),(x,y,size*.9),.012,.008,(.25,.38,.18),4,5)
            colors=[(.91,.78,.57),(.78,.48,.38),(.84,.74,.53),(.70,.65,.78)]
            m.ellipsoid((x,y,size),(size*.38,size*.38,size*.25),colors[item.variant%4],5,4,7)
        elif item.kind=='bench':
            # A park bench faces the path; it never intersects the walking lane.
            for dx in (-.55,.55):
                for dy in (-.17,.17):m.box((x+dx,y+dy,.24),(.07,.07,.48),steel)
                m.box((x+dx,y+.22,.74),(.06,.06,.7),steel)
            for dy in (-.18,-.06,.06,.18):m.box((x,y+dy,.50),(1.45,.085,.055),wood)
            for zz in (.72,.86,1.0):m.box((x,y+.23,zz),(1.45,.06,.095),wood)
        elif item.kind=='block':
            # Solid prop: a plain stone slab/top characters can act against.
            m.box(item.position,item.scale,(.52,.50,.47),0)
            m.box((x,y,z+s[2]*.5+0.012),(s[0]*1.04,s[1]*1.04,.024),(.60,.57,.52),0)
        elif item.kind=='lamp':
            m.tube((x,y,0),(x,y,.20),.17,.10,steel,4,10)
            m.tube((x,y,.18),(x,y,2.85),.055,.04,steel,4,8)
            m.box((x,y,2.9),(.3,.3,.10),steel)
            m.box((x,y,3.09),(.22,.22,.30),(.95,.78,.46),3)
            for dx in (-.13,.13):
                for dy in (-.13,.13):m.box((x+dx,y+dy,3.08),(.025,.025,.35),steel)
            m.box((x,y,3.29),(.34,.34,.06),steel)
    return m.build()
