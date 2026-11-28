"""Seeded world chunks. All positions are absolute, continuous Z-up meters.

The world is a longitudinal park corridor, not an arbitrary infinite terrain or
an obstacle/navmesh solver. Chunk eviction is safe: id and appearance depend
only on (seed, integer chunk coordinate, slot), never camera/load order.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from math import floor, isfinite
from random import Random
from typing import Literal
from أساس_التحريك_الواقعي import V3

Kind = Literal['ground','path','curb','tree','bench','lamp','shrub','flower','block']


@dataclass(frozen=True)
class EnvironmentItem:
    id: str
    kind: Kind
    position: V3
    scale: V3
    yaw: float = 0.0
    variant: int = 0


class WorldEnvironment:
    """Stable per-chunk assets, streamed based on camera and subject positions."""
    def __init__(self, seed: int = 2026, chunk_length: float = 8.0, radius: float = 40.0):
        if chunk_length<=0 or radius<=0:raise ValueError('positive chunk_length/radius required')
        self.seed=int(seed);self.chunk_length=float(chunk_length);self.radius=float(radius)
        self._cache: dict[int,tuple[EnvironmentItem,...]]={}

    def _rng(self, chunk: int, slot: str)->Random:
        key=f'world-v1:{self.seed}:{chunk}:{slot}'.encode('utf-8')
        return Random(int.from_bytes(sha256(key).digest()[:16],'big'))

    def chunk(self, index: int) -> tuple[EnvironmentItem,...]:
        if index in self._cache:return self._cache[index]
        L=self.chunk_length; x0=index*L
        items=[]
        def put(kind: Kind,slot: str,p: V3,s: V3,yaw=0.0,variant=0):
            items.append(EnvironmentItem(f'{index}:{slot}',kind,p,s,yaw,variant))
        # Adjoining segments remain coplanar, with shared world x coordinates.
        put('ground','ground',(x0+L*.5,0,-.055),(L,38,.1))
        put('path','path',(x0+L*.5,0,.004),(L,4.0,.018))
        for side in (-1,1):
            put('curb',f'curb{side}',(x0+L*.5,side*2.02,.035),(L,.10,.09))
            # Trees are outside the walkway. The near side is farther from the
            # camera lane to avoid obscuring the subject by construction.
            for k in range(2):
                r=self._rng(index,f'tree:{side}:{k}')
                xx=x0+(k+.2+r.random()*.6)*L/2
                yy=side*(5.1+r.random()*2.4)
                height=3.3+r.random()*1.5
                put('tree',f'tree:{side}:{k}',(xx,yy,0),(height,height,height),r.random()*6.283185307,r.randrange(5))
            for k in range(3):
                r=self._rng(index,f'shrub:{side}:{k}')
                xx=x0+r.random()*L;yy=side*(2.65+r.random()*1.5)
                size=.35+r.random()*.35
                put('shrub',f'shrub:{side}:{k}',(xx,yy,0),(size,size,size),variant=r.randrange(5))
            for k in range(4):
                r=self._rng(index,f'flower:{side}:{k}')
                xx=x0+r.random()*L; yy=side*(2.3+r.random()*1.5)
                size=.10+r.random()*.13
                put('flower',f'flower:{side}:{k}',(xx,yy,0),(size,size,size),variant=r.randrange(4))
        if index % 3 == 0:
            r=self._rng(index,'bench')
            put('bench','bench',(x0+2.2+r.random()*2.5,2.75,0),(1,1,1),yaw=0,variant=r.randrange(3))
        if index % 2 == 0:
            r=self._rng(index,'lamp')
            put('lamp','lamp',(x0+1.0+r.random()*5,2.32,0),(1,1,1),variant=0)
        value=tuple(items);self._cache[index]=value
        return value

    def visible(self, camera: V3, subject: V3) -> tuple[EnvironmentItem,...]:
        if not all(isfinite(v) for v in (*camera,*subject)):
            raise ValueError('positions must be finite')
        first=floor((min(camera[0],subject[0])-self.radius)/self.chunk_length)
        last=floor((max(camera[0],subject[0])+self.radius)/self.chunk_length)
        needed=set(range(first,last+1))
        for key in tuple(self._cache):
            if key not in needed:del self._cache[key]
        return tuple(item for index in range(first,last+1) for item in self.chunk(index))

    def light_positions(self, camera: V3, subject: V3, count=4) -> tuple[V3,...]:
        lamps=[item for item in self.visible(camera,subject) if item.kind=='lamp']
        lamps.sort(key=lambda i:(i.position[0]-subject[0])**2+(i.position[1]-subject[1])**2)
        return tuple((i.position[0],i.position[1],3.15) for i in lamps[:count])
