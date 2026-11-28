#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""أدوات حسابية صغيرة للتحريك المستقبلي، لا ترسم ولا تنشئ وسائط.

الإحداثيات: يمينيّة، +Z للأعلى، الوحدات بالمتر. الدوران الرباعي (w,x,y,z).
التحويلات صلبة فقط: لا تدعم الحجم غير المتساوي أو القص. هذه ليست محاكاة
جسم بشري، ولا تمسك الجلد أو الأصابع أو تضمن الواقعية أو تمنع كل التصادمات.
يجب وصلها بهيكل ومراجع حركة ومراجعة بصرية قبل استخدامها في فيلم.
"""
from dataclasses import dataclass
from math import acos, cos, isfinite, sin, sqrt
from typing import Optional, Tuple

V3 = Tuple[float, float, float]
Q4 = Tuple[float, float, float, float]  # w, x, y, z
_EPS = 1e-12


def add(a: V3, b: V3) -> V3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: V3, b: V3) -> V3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(a: V3, s: float) -> V3:
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a: V3, b: V3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm(a: V3) -> float:
    return sqrt(dot(a, a))


def unit(a: V3) -> V3:
    n = norm(a)
    if not isfinite(n) or n < _EPS:
        raise ValueError("الاتجاه الصفري أو غير المنتهي غير صالح")
    return mul(a, 1.0 / n)


def qnorm(q: Q4) -> Q4:
    n = sqrt(sum(x * x for x in q))
    if not isfinite(n) or n < _EPS:
        raise ValueError("الدوران الصفري أو غير المنتهي غير صالح")
    return tuple(x / n for x in q)  # type: ignore[return-value]


def qmul(a: Q4, b: Q4) -> Q4:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw*bw-ax*bx-ay*by-az*bz,
            aw*bx+ax*bw+ay*bz-az*by,
            aw*by-ax*bz+ay*bw+az*bx,
            aw*bz+ax*by-ay*bx+az*bw)


def qconj(q: Q4) -> Q4:
    return (q[0], -q[1], -q[2], -q[3])


def axis_angle(axis: V3, angle_radians: float) -> Q4:
    if not isfinite(angle_radians):
        raise ValueError("الزاوية غير منتهية")
    x, y, z = unit(axis)
    s = sin(angle_radians * 0.5)
    return qnorm((cos(angle_radians * 0.5), x*s, y*s, z*s))


def rotate(q: Q4, v: V3) -> V3:
    """يدوّر متجهًا؛ لا يضيف انتقالًا."""
    q = qnorm(q)
    r = qmul(qmul(q, (0.0, *v)), qconj(q))
    return (r[1], r[2], r[3])


def slerp(a: Q4, b: Q4, t: float) -> Q4:
    """أقصر مسار بين وضعيتين؛ الدورات المتعددة تحتاج مفاتيح وسيطة."""
    if not isfinite(t) or not 0 <= t <= 1:
        raise ValueError("t يجب أن يكون بين صفر وواحد")
    a, b = qnorm(a), qnorm(b)
    c = sum(x*y for x, y in zip(a, b))
    if c < 0.0:
        b = tuple(-x for x in b)  # type: ignore[assignment]
        c = -c
    c = max(-1.0, min(1.0, c))
    if c > 0.9995:
        return qnorm(tuple(x + t*(y-x) for x, y in zip(a, b)))  # type: ignore[arg-type]
    theta = acos(c)
    den = sin(theta)
    return qnorm(tuple((sin((1-t)*theta)*x + sin(t*theta)*y) / den
                       for x, y in zip(a, b)))  # type: ignore[arg-type]


@dataclass(frozen=True)
class Rigid:
    """موضع واتجاه في إطار الأب؛ A.compose(B) يطبق B ثم A."""
    p: V3 = (0.0, 0.0, 0.0)
    q: Q4 = (1.0, 0.0, 0.0, 0.0)

    def __post_init__(self):
        if len(self.p) != 3 or not all(isfinite(x) for x in self.p):
            raise ValueError("الموضع يجب أن يحتوي ثلاثة أعداد منتهية")
        if len(self.q) != 4:
            raise ValueError("الدوران يجب أن يحتوي أربعة أعداد")
        object.__setattr__(self, "q", qnorm(self.q))

    def point(self, local_point: V3) -> V3:
        return add(self.p, rotate(self.q, local_point))

    def vector(self, local_vector: V3) -> V3:
        return rotate(self.q, local_vector)

    def inverse(self) -> "Rigid":
        inv_q = qconj(self.q)
        return Rigid(rotate(inv_q, mul(self.p, -1)), inv_q)

    def compose(self, child: "Rigid") -> "Rigid":
        return Rigid(self.point(child.p), qmul(self.q, child.q))


def local_keep_world(parent_world: Rigid, object_world: Rigid) -> Rigid:
    """تحويل الابن المحلي الذي يحفظ موضعه واتجاهه العالميين لحظة الربط."""
    return parent_world.inverse().compose(object_world)


@dataclass(frozen=True)
class ContactAnchor:
    """نقطة تماس ثابتة بالنسبة إلى سطح الدعم، لا قدم كاملة ثابتة بالضرورة."""
    support_local: V3

    @classmethod
    def acquire(cls, point_world: V3, support_world: Rigid = Rigid()) -> "ContactAnchor":
        return cls(support_world.inverse().point(point_world))

    def world(self, support_world: Rigid = Rigid()) -> V3:
        return support_world.point(self.support_local)

    def in_root(self, root_world: Rigid, support_world: Rigid = Rigid()) -> V3:
        return root_world.inverse().point(self.world(support_world))


@dataclass(frozen=True)
class IKResult:
    knee: V3
    end: V3
    reachable: bool
    target_error: float


def two_bone_ik(root: V3, target: V3, pole: V3, upper: float, lower: float) -> IKResult:
    """حل موضع طرف بعظمتين صلبتين واتجاه انثناء (pole)، دون حدود المفاصل.

    إذا تعذر الوصول تُقرَّب النهاية إلى أقرب مسافة ممكنة ويبلَّغ عن الخطأ.
    نقطة هدف مطابقة للجذر، أو pole على محور هدف غير منبسط، حالة ملتبسة فتُرفض.
    اقتراب الطرف من الاستقامة قد يجعل اتجاه الركبة غير مستقر، وليس هذا الحل
    بديلاً عن تنعيم التماس وقيود المفاصل وضبط الحوض أو حل الجسم الكامل.
    """
    if not all(isfinite(x) for x in (*root, *target, *pole, upper, lower)):
        raise ValueError("المدخلات يجب أن تكون منتهية")
    if upper <= _EPS or lower <= _EPS:
        raise ValueError("طول العظم يجب أن يكون موجبًا")
    delta = sub(target, root)
    d = norm(delta)
    if d <= _EPS:
        raise ValueError("الهدف عند الجذر: اتجاه السلسلة غير محدد")
    direction = mul(delta, 1.0 / d)
    dmin, dmax = abs(upper - lower), upper + lower
    dc = min(dmax, max(dmin, d))
    if dc <= _EPS:
        raise ValueError("المسافة المحلولة صفرية")
    along = (upper*upper - lower*lower + dc*dc) / (2*dc)
    height = sqrt(max(0.0, upper*upper - along*along))
    pole_vector = sub(pole, root)
    perpendicular = sub(pole_vector, mul(direction, dot(pole_vector, direction)))
    if height > 1e-10:
        if norm(perpendicular) < _EPS:
            raise ValueError("pole على محور الطرف؛ اختر اتجاهًا غير متوازٍ")
        perpendicular = unit(perpendicular)
    else:
        perpendicular = (0.0, 0.0, 0.0)
    knee = add(root, add(mul(direction, along), mul(perpendicular, height)))
    end = add(root, mul(direction, dc))
    return IKResult(knee, end, dmin <= d <= dmax, norm(sub(target, end)))


def advance_forward_phase(phase: float, traveled_m: float, stride_m: float) -> float:
    """طور قدم واحدة [0,1): دورة لطول stride للقدم نفسها، للمسير الأمامي فقط."""
    if not all(isfinite(x) for x in (phase, traveled_m, stride_m)):
        raise ValueError("الأعداد يجب أن تكون منتهية")
    if stride_m <= 0 or traveled_m < 0:
        raise ValueError("طول الدورة موجب والمسافة الأمامية غير سالبة")
    return (phase + traveled_m / stride_m) % 1.0


def stance_mask(phase: float, stance_fraction: float = 0.6) -> Tuple[bool, bool]:
    """تقريب لدورتين متناظرتين؛ طور القدم الثانية مزاح نصف دورة."""
    if not isfinite(phase) or not isfinite(stance_fraction) or not 0 < stance_fraction < 1:
        raise ValueError("نسبة الارتكاز يجب أن تقع بين صفر وواحد")
    return ((phase % 1.0) < stance_fraction,
            ((phase + 0.5) % 1.0) < stance_fraction)


def swing_point(start: V3, end: V3, u: float, lift_m: float,
                up: V3 = (0.0, 0.0, 1.0)) -> V3:
    """قوس توضيحي ناعم لقدم حرة؛ لا يفحص سطحًا أو عوائق أو اصطدامًا."""
    if not isfinite(u) or not isfinite(lift_m) or not 0 <= u <= 1 or lift_m < 0:
        raise ValueError("u بين صفر وواحد والارتفاع غير سالب")
    smooth = u*u*u*(10.0 + u*(-15.0 + 6.0*u))
    arch = 16.0*u*u*(1.0-u)*(1.0-u)
    return add(add(start, mul(sub(end, start), smooth)), mul(unit(up), lift_m*arch))


def swept_interval_hit_1d(x0: float, x1: float, radius: float,
                          wall_lo: float, wall_hi: float) -> Optional[float]:
    """زمن التماس لأول حركة خطية أحادية البعد مع جدار ساكن؛ مثال تعليمي فقط."""
    if not all(isfinite(x) for x in (x0, x1, radius, wall_lo, wall_hi)):
        raise ValueError("الأعداد يجب أن تكون منتهية")
    if radius < 0 or wall_lo > wall_hi:
        raise ValueError("نصف القطر أو حدود الجدار غير صالحة")
    lo, hi = wall_lo-radius, wall_hi+radius
    if lo <= x0 <= hi:
        return 0.0
    d = x1-x0
    if abs(d) <= _EPS:
        return None
    t0, t1 = (lo-x0)/d, (hi-x0)/d
    enter, leave = min(t0, t1), max(t0, t1)
    return max(0.0, enter) if max(0.0, enter) <= min(1.0, leave) else None
