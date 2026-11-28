"""Local two-bone IK plus world-space foot contact and root transform.

The skin/rig adapter can use these points; this module does not render, modify
an existing skeleton, or claim physically simulated forces. Only a level floor,
forward walking and fixed ankle-point contacts are modeled in this prototype.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import cos, floor, pi, sin

from أساس_التحريك_الواقعي import ContactAnchor, V3, add, mul, swing_point, two_bone_ik
from .root_motion import RootMotion, RootState


@dataclass(frozen=True)
class BodyPose:
    root: RootState
    local: dict[str, V3]
    world: dict[str, V3]
    planted: dict[str, bool]
    anchors: dict[str, V3]
    phases: dict[str, float]
    ik_error: dict[str, float]
    reachable: dict[str, bool]


class IKWalkAdapter:
    """Convert forward traveled distance to local poses and stable world anchors.

    One full stride belongs to the same foot, not one opposite-foot step. A
    planted ANKLE POINT is fixed; realistic heel-to-toe roll, terrain/slope,
    joint limits, hand contact and dynamic balance are not implemented.
    """
    def __init__(self, root: RootMotion, stride_m: float = 1.10,
                 stance: float = 0.60, hip_height: float = 0.82,
                 hip_half_width: float = 0.09, ankle_height: float = 0.07,
                 upper: float = 0.43, lower: float = 0.43, lift_m: float = 0.065,
                 ankle_offsets: tuple[float,float] = (0.0,0.0)):
        if stride_m <= 0 or not 0 < stance < 1 or min(upper,lower) <= 0:
            raise ValueError("Invalid stride, stance, or bone lengths")
        if hip_height <= ankle_height or lift_m < 0 or hip_half_width < 0:
            raise ValueError("Invalid body dimensions")
        if len(ankle_offsets)!=2 or min(ankle_height+v for v in ankle_offsets)<0:
            raise ValueError("Invalid left/right ankle offsets")
        self.root, self.stride, self.stance = root, float(stride_m), float(stance)
        self.hip_height, self.hip_half_width = hip_height, hip_half_width
        self.ankle_height, self.upper, self.lower, self.lift_m = ankle_height, upper, lower, lift_m
        self.ankle_offsets=tuple(float(v) for v in ankle_offsets)

    def _anchor(self, contact_s: float, side: int) -> V3:
        # In straight, constant-speed gait the planted foot begins ahead of the
        # hip and ends behind it. Curve sample prevents resetting at regions.
        p, forward = self.root.path.sample(contact_s + .5*self.stance*self.stride)
        left = (-forward[1], forward[0], 0.0)
        offset=self.ankle_offsets[0 if side==1 else 1]
        return add(add(p, mul(left, side*self.hip_half_width)), (0,0,self.ankle_height+offset))

    def pose(self, time: float) -> BodyPose:
        state = self.root.state(time)
        local: dict[str,V3] = {
            'pelvis': (0,0,self.hip_height+.045),
            'spine': (0,0,self.hip_height+.23),
            'chest': (0,0,self.hip_height+.52),
            'neck': (0,0,self.hip_height+.70),
            'head': (0,0,self.hip_height+.86),
        }
        planted, anchors, phases, ik_error, reachable = {}, {}, {}, {}, {}
        for name, side, offset in [('left',1,0.0), ('right',-1,0.5)]:
            n = state.distance / self.stride + offset
            cycle = floor(n)
            phase = n-cycle
            begin = (cycle-offset)*self.stride
            start = self._anchor(begin, side)
            finish = self._anchor(begin+self.stride, side)
            on_floor = phase < self.stance
            if on_floor:
                # The original IK library's surface-relative anchor is actually
                # used here; the surface is the stationary identity transform.
                target_local = ContactAnchor.acquire(start).in_root(state.transform)
            else:
                u = (phase-self.stance)/(1-self.stance)
                target_world = swing_point(start, finish, u, self.lift_m)
                target_local = state.transform.inverse().point(target_world)
            hip = (0.0,side*self.hip_half_width,self.hip_height)
            pole = (0.65,side*self.hip_half_width,self.hip_height)
            solution = two_bone_ik(hip, target_local, pole, self.upper, self.lower)
            local[f'{name}_hip'] = hip
            local[f'{name}_knee'] = solution.knee
            local[f'{name}_ankle'] = solution.end
            # A diagnostic toe/heel: no claim that the whole sole is pinned.
            diagnostic_drop=self.ankle_height+self.ankle_offsets[0 if side==1 else 1]
            local[f'{name}_toe'] = add(solution.end,(.14,0,-diagnostic_drop))
            local[f'{name}_heel'] = add(solution.end,(-.08,0,-diagnostic_drop))
            planted[name], anchors[name], phases[name] = on_floor, start, phase
            ik_error[name], reachable[name] = solution.target_error, solution.reachable

            # Non-IK arm pose for planning/diagnostics; the production character
            # may use its own authored upper-body motion, not these stick arms.
            arm = -.16*cos(2*pi*phase)
            shoulder = (0,side*.205,self.hip_height+.50)
            elbow = (arm*.56,side*.235,self.hip_height+.27)
            hand = (arm,side*.245,self.hip_height+.07)
            local[f'{name}_shoulder'] = shoulder
            local[f'{name}_elbow'] = elbow
            local[f'{name}_hand'] = hand
        world = {key: state.transform.point(value) for key,value in local.items()}
        return BodyPose(state,local,world,planted,anchors,phases,ik_error,reachable)
