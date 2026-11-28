"""World-space root trajectory. Z-up, meters, seconds; independent of IK."""
from __future__ import annotations
from bisect import bisect_right
from dataclasses import dataclass
from math import atan2, isfinite
from typing import Sequence

from أساس_التحريك_الواقعي import Rigid, V3, add, axis_angle, mul, norm, sub, unit


class CubicPath:
    """Cubic Bezier traversed approximately by arc length, not parameter time.

    Outside the endpoints, sample extends the endpoint tangents so a planted
    foot can be planned slightly before or after the actor's finite path.
    Sampling uses a deterministic arc-length table; it is not terrain collision.
    """
    def __init__(self, points: Sequence[V3], samples: int = 1024):
        if len(points) != 4 or samples < 32:
            raise ValueError("A path needs four 3D control points and >=32 samples")
        self.points = tuple(tuple(float(v) for v in p) for p in points)
        if any(len(p) != 3 or not all(isfinite(v) for v in p) for p in self.points):
            raise ValueError("Control points must contain finite coordinates")
        self.samples = samples
        self._lengths = [0.0]
        prev = self._point(0.0)
        for i in range(1, samples + 1):
            p = self._point(i / samples)
            self._lengths.append(self._lengths[-1] + norm(sub(p, prev)))
            prev = p
        self.length = self._lengths[-1]
        if self.length < 1e-9:
            raise ValueError("Path is too short")
        # Validate headings, which are horizontal because the character is Z-up.
        self._tangent(0.0)
        self._tangent(1.0)

    @classmethod
    def straight(cls, origin: V3, direction: V3, length: float) -> 'CubicPath':
        if not isfinite(length) or length <= 0:
            raise ValueError("length must be positive")
        horizontal = unit((direction[0], direction[1], 0.0))
        return cls([add(origin, mul(horizontal, length*i/3)) for i in range(4)])

    def _point(self, u: float) -> V3:
        a, b, c, d = self.points
        v = 1.0 - u
        return tuple(v*v*v*a[i] + 3*v*v*u*b[i] + 3*v*u*u*c[i] + u*u*u*d[i]
                     for i in range(3))  # type: ignore[return-value]

    def _tangent(self, u: float) -> V3:
        a, b, c, d = self.points
        v = 1.0-u
        der = tuple(3*v*v*(b[i]-a[i]) + 6*v*u*(c[i]-b[i]) + 3*u*u*(d[i]-c[i])
                    for i in range(3))
        return unit((der[0], der[1], 0.0))

    def sample(self, distance: float) -> tuple[V3, V3]:
        if not isfinite(distance):
            raise ValueError("distance must be finite")
        if distance <= 0:
            f = self._tangent(0.0)
            return add(self._point(0.0), mul(f, distance)), f
        if distance >= self.length:
            f = self._tangent(1.0)
            return add(self._point(1.0), mul(f, distance-self.length)), f
        i = min(self.samples-1, bisect_right(self._lengths, distance)-1)
        lo, hi = self._lengths[i], self._lengths[i+1]
        fraction = (distance-lo)/(hi-lo) if hi>lo else 0.0
        u = (i+fraction)/self.samples
        return self._point(u), self._tangent(u)


class SpeedProfile:
    """Smooth, deterministic speed envelope; distance is integrated at fixed resolution."""
    def __init__(self, keys: Sequence[tuple[float, float]], samples_per_second: int = 240):
        from math import isfinite
        if len(keys) < 2 or samples_per_second < 30:
            raise ValueError("SpeedProfile needs >=2 keys and >=30 samples/second")
        self.keys=tuple((float(t),float(v)) for t,v in keys)
        if self.keys[0][0] != 0 or any(not isfinite(t) or not isfinite(v) or v < 0 for t,v in self.keys):
            raise ValueError("Speed keys must start at zero and be finite/nonnegative")
        if any(b[0] <= a[0] for a,b in zip(self.keys,self.keys[1:])):
            raise ValueError("Speed key times must be strictly increasing")
        self.samples_per_second=int(samples_per_second);self.duration=self.keys[-1][0]
        self._times=[i/self.samples_per_second for i in range(int(self.duration*self.samples_per_second)+1)]
        if self._times[-1] < self.duration:self._times.append(self.duration)
        self._distances=[0.0];prev=self.speed_at(0.0)
        for a,b in zip(self._times,self._times[1:]):
            cur=self.speed_at(b);self._distances.append(self._distances[-1]+.5*(prev+cur)*(b-a));prev=cur

    def speed_at(self,time:float)->float:
        from bisect import bisect_right
        if not isfinite(time) or time<0:raise ValueError("time must be finite and nonnegative")
        if time>=self.duration:return self.keys[-1][1]
        ts=[k[0] for k in self.keys];i=max(0,bisect_right(ts,time)-1)
        t0,v0=self.keys[i];t1,v1=self.keys[i+1];u=(time-t0)/(t1-t0)
        u=u*u*u*(u*(u*6-15)+10)
        return v0+(v1-v0)*u

    def distance_at(self,time:float)->float:
        from bisect import bisect_right
        if not isfinite(time) or time<0:raise ValueError("time must be finite and nonnegative")
        if time>=self.duration:return self._distances[-1]+(time-self.duration)*self.keys[-1][1]
        i=max(0,bisect_right(self._times,time)-1);a,b=self._times[i],self._times[i+1]
        u=(time-a)/(b-a) if b>a else 0.0
        return self._distances[i]*(1-u)+self._distances[i+1]*u


@dataclass(frozen=True)
class RootState:
    time: float
    distance: float
    position: V3
    forward: V3
    transform: Rigid
    velocity: V3


class RootMotion:
    """Owns world translation/heading; the in-place skeleton must not also move it.

    Constant speed is intentional and explicit. At the path end the root is
    clamped and velocity becomes zero; graceful starts/stops require an authored
    speed/transition policy and are not implied here.
    """
    def __init__(self, path: CubicPath, speed_mps: float, speed_profile: SpeedProfile | None = None):
        if not isfinite(speed_mps) or speed_mps < 0:
            raise ValueError("speed must be finite and nonnegative")
        self.path, self.speed = path, float(speed_mps)
        self.speed_profile = speed_profile

    def state(self, time: float) -> RootState:
        if not isfinite(time) or time < 0:
            raise ValueError("time must be finite and nonnegative")
        travelled = self.speed_profile.distance_at(time) if self.speed_profile is not None else time*self.speed
        distance = min(self.path.length, travelled)
        position, forward = self.path.sample(distance)
        yaw = atan2(forward[1], forward[0])
        transform = Rigid(position, axis_angle((0,0,1), yaw))
        current_speed = (self.speed_profile.speed_at(time) if self.speed_profile is not None
                         else self.speed)
        velocity = mul(forward, current_speed if distance < self.path.length else 0.0)
        return RootState(time, distance, position, forward, transform, velocity)

    def world_position(self, time: float) -> V3:
        return self.state(time).position

    def local_to_world(self, time: float, point: V3) -> V3:
        return self.state(time).transform.point(point)
