"""Attach the existing analytic IK to a textured glTF human skeleton.

Clip supplies the torso/arms; each frame is sampled from scratch. IK replaces
both leg chains and foot orientation using world-planted ankle points. Sole
contact is an approximation and is measured, not assumed to be collision-free.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import atan2,cos,exp,floor,log,sin,sqrt
import numpy as np
from أساس_التحريك_الواقعي import two_bone_ik
from .gltf_asset import GLB,rotation_between,rotation_of
from .locomotion import IKWalkAdapter,BodyPose

# glTF: X left, Y up, Z forward. Project: X forward, Y left, Z up.
BASIS=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])


def rz(angle):
    c,s=cos(angle),sin(angle)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]],dtype=float)


@dataclass
class HumanFrame:
    body: BodyPose
    skin: np.ndarray
    model: np.ndarray
    ankle_world: dict
    target_world: dict
    error: dict
    reachable: dict
    foot_rotation_world: dict


class HumanIKRig:
    def __init__(self,asset: GLB,walk: IKWalkAdapter,lower_body_m=.10,
                 clip_phase_offset=.25,pelvis_raise_m=0.0):
        if lower_body_m<0 or pelvis_raise_m<0:raise ValueError('offsets must be nonnegative')
        self.asset=asset;self.walk=walk;self.lower_body_m=lower_body_m
        self.clip_phase_offset=clip_phase_offset;self.pelvis_raise_m=pelvis_raise_m
        self.bone={}
        for side in ('left','right'):
            prefix=side.capitalize()
            self.bone[side]=tuple(asset.by_name[prefix+part] for part in ('UpLeg','Leg','Foot','ToeBase'))
        self.foot_rest={s:rotation_of(asset.rest_globals[n[2]]) for s,n in self.bone.items()}

    @staticmethod
    def _as_local(global_matrix,drop):
        return BASIS@global_matrix[:3,3]+np.array([0.,0.,-drop])

    def _world_foot_heading(self,side,body):
        offset=0. if side=='left' else .5
        n=body.root.distance/self.walk.stride+offset
        begin=(floor(n)-offset)*self.walk.stride
        _,f0=self.walk.root.path.sample(begin+.5*self.walk.stance*self.walk.stride)
        yaw0=atan2(f0[1],f0[0])
        if body.planted[side]:return yaw0
        _,f1=self.walk.root.path.sample(begin+self.walk.stride+.5*self.walk.stance*self.walk.stride)
        yaw1=atan2(f1[1],f1[0])
        # Interpolate the shortest yaw through swing, not through stance.
        d=atan2(sin(yaw1-yaw0),cos(yaw1-yaw0))
        u=(body.phases[side]-self.walk.stance)/(1-self.walk.stance)
        smooth=u*u*u*(u*(6*u-15)+10)
        return yaw0+d*smooth

    def evaluate(self,time: float)->HumanFrame:
        asset=self.asset;body=self.walk.pose(time)
        phase=body.root.distance/self.walk.stride+self.clip_phase_offset
        translation,rotations,scale=asset.sample('walk',phase)
        globals_=asset.globals(translation,rotations,scale)
        if self.pelvis_raise_m:
            # Raise a crouched source pose only while both analytic targets stay
            # within reach. A smooth minimum avoids a hard switch when the
            # limiting leg changes. This is geometric, not balance dynamics.
            limits=[self.pelvis_raise_m]
            for side in ('left','right'):
                up,knee,foot,_=self.bone[side]
                hip=self._as_local(globals_[up],self.lower_body_m)
                mid=self._as_local(globals_[knee],self.lower_body_m)
                ankle=self._as_local(globals_[foot],self.lower_body_m)
                target=np.asarray(body.root.transform.inverse().point(body.world[side+'_ankle']))
                reach=np.linalg.norm(mid-hip)+np.linalg.norm(ankle-mid)-.015
                horizontal2=float(np.sum((target[:2]-hip[:2])**2))
                allowed=target[2]+sqrt(max(0.0,reach*reach-horizontal2))-hip[2]
                limits.append(allowed)
            base=min(limits);softness=.004
            lift=max(-.035,base-softness*log(sum(exp((base-x)/softness) for x in limits)))
            hips=asset.by_name['Hips'];parent=asset.parents[hips]
            # glTF vertical is Y and this parent's scale is non-unit.
            shift=np.linalg.solve(globals_[parent][:3,:3],np.array([0.,lift,0.]))
            translation[hips]+=shift
            globals_=asset.globals(translation,rotations,scale)
        root_yaw=atan2(body.root.forward[1],body.root.forward[0])
        model=np.eye(4);model[:3,:3]=rz(root_yaw)@BASIS
        model[:3,3]=np.asarray(body.root.position)+np.array([0,0,-self.lower_body_m])
        ankle_world={};target_world={};errors={};reaches={};footrot={}
        for side in ('left','right'):
            upper,knee,foot,toe=self.bone[side]
            hip_p=self._as_local(globals_[upper],self.lower_body_m)
            knee_p=self._as_local(globals_[knee],self.lower_body_m)
            ankle_p=self._as_local(globals_[foot],self.lower_body_m)
            length_a=float(np.linalg.norm(knee_p-hip_p));length_b=float(np.linalg.norm(ankle_p-knee_p))
            target_world[side]=body.world[side+'_ankle']
            target=np.asarray(body.root.transform.inverse().point(target_world[side]))
            pole=hip_p+np.array([.65,0,.04])
            sol=two_bone_ik(tuple(hip_p),tuple(target),tuple(pole),length_a,length_b)
            # Rotate hip around its parent while preserving local translation and
            # scale. Align its existing thigh vector with the analytic knee.
            delta_local=rotation_between(knee_p-hip_p,np.asarray(sol.knee)-hip_p)
            delta_gltf=BASIS.T@delta_local@BASIS
            parent=asset.parents[upper];parent_r=rotation_of(globals_[parent])
            rotations[upper]=parent_r.T@delta_gltf@parent_r@rotations[upper]
            globals_=asset.globals(translation,rotations,scale)
            knee_p=self._as_local(globals_[knee],self.lower_body_m)
            ankle_p=self._as_local(globals_[foot],self.lower_body_m)
            delta_local=rotation_between(ankle_p-knee_p,np.asarray(sol.end)-knee_p)
            delta_gltf=BASIS.T@delta_local@BASIS
            parent_r=rotation_of(globals_[asset.parents[knee]])
            rotations[knee]=parent_r.T@delta_gltf@parent_r@rotations[knee]
            globals_=asset.globals(translation,rotations,scale)
            # Keep a grounded rest-foot orientation fixed in WORLD space during
            # stance, rather than rotating it with the animated leg/root.
            desired_yaw=self._world_foot_heading(side,body)
            target_rot_gltf=BASIS.T@rz(desired_yaw-root_yaw)@BASIS@self.foot_rest[side]
            parent_r=rotation_of(globals_[asset.parents[foot]])
            rotations[foot]=parent_r.T@target_rot_gltf
            rotations[toe]=asset.rest_r[toe]
            globals_=asset.globals(translation,rotations,scale)
            actual_local=self._as_local(globals_[foot],self.lower_body_m)
            actual_world=body.root.transform.point(tuple(actual_local))
            ankle_world[side]=actual_world
            errors[side]=float(np.linalg.norm(np.asarray(actual_world)-np.asarray(target_world[side])))
            reaches[side]=bool(sol.reachable)
            footrot[side]=rz(root_yaw)@BASIS@rotation_of(globals_[foot])
        return HumanFrame(body,asset.skin_matrices(globals_),model,ankle_world,target_world,errors,reaches,footrot)

    def skinned_vertices(self,frame: HumanFrame,mask=None):
        """CPU sample of exact weighted mesh positions for contact diagnostics."""
        a=self.asset
        if mask is None:mask=np.ones(len(a.positions),dtype=bool)
        points=a.positions[mask];joints=a.vertex_joints[mask].astype(np.int32);weights=a.weights[mask]
        h=np.column_stack([points,np.ones(len(points))]);skinned=np.zeros((len(points),4))
        for k in range(4):
            transformed=np.einsum('nij,nj->ni',frame.skin[joints[:,k]],h,optimize=True)
            skinned+=transformed*weights[:,k,None]
        return (skinned@frame.model.T)[:,:3]
