"""Integrated scene state: local IK -> world root -> camera -> visible world."""
from __future__ import annotations
from dataclasses import dataclass
from .camera import Camera,CameraConfig,CameraPose
from .environment import EnvironmentItem,WorldEnvironment
from .gltf_asset import GLB
from .human_rig import HumanFrame,HumanIKRig
from .locomotion import IKWalkAdapter
from .root_motion import CubicPath,RootMotion


@dataclass
class SceneFrame:
    human: HumanFrame
    camera: CameraPose
    environment: tuple[EnvironmentItem,...]
    lights: tuple
    camera_mode: str


class FilmScene:
    """One continuous 12s park walk. Time must be stepped forward in order."""
    def __init__(self,asset: GLB,seed=2026):
        path=CubicPath([(0.,0.,0.),(4.,0.,0.),(9.,.4,0.),(14.,1.,0.)])
        self.root=RootMotion(path,1.0)
        # Stance ankle targets are calibrated to this model's left/right soles
        # and the path top at z=.013 m. Not a general-purpose contact rig.
        self.walk=IKWalkAdapter(self.root,stride_m=.88,stance=.60,hip_height=.79,
                      ankle_height=.14,upper=.363,lower=.386,lift_m=.07,
                      ankle_offsets=(-.00198,.00318))
        self.rig=HumanIKRig(asset,self.walk,lower_body_m=.02,clip_phase_offset=.25,
                            pelvis_raise_m=.055)
        cfg=CameraConfig(follow_distance=3.8,follow_side=3.1,tracking_side=4.4,
                         camera_height=2.15,target_height=1.0,lead_room_m=.75,
                         damping_rate=4.0,
                         static_position=(9.,-6.,2.7),static_look_at=(10.,.6,1.0))
        self.camera=Camera(self.root.state(0),'follow',cfg)
        self.world=WorldEnvironment(seed=seed,radius=40.)
        self._schedule=[(3.25,'tracking',2.5),(8.0,'dolly',2.8)]
        self._next=0;self._time=-1.0

    def step(self,time:float,dt:float)->SceneFrame:
        if time<self._time:raise ValueError('FilmScene must be stepped forward in time')
        self._time=time
        human=self.rig.evaluate(time)
        while self._next<len(self._schedule) and time>=self._schedule[self._next][0]:
            _,mode,duration=self._schedule[self._next]
            self.camera.set_mode(mode,duration)
            self._next+=1
        dolly_distance=3.8-.4*max(0.,min(1.,(time-8.)/4.))
        camera=self.camera.update(human.body.root,dt,dolly_distance)
        environment=self.world.visible(camera.position,human.body.root.position)
        lights=self.world.light_positions(camera.position,human.body.root.position)
        return SceneFrame(human,camera,environment,lights,self.camera.mode)
