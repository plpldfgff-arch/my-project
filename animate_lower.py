"""Hand lowers FAST with particle lifecycle (spawn/move/die/respawn),
motion-blur trail on hand, head sway, breathing, hair wind. Loopable 8s.
Uses hand_raised.png only - no new image generation."""
import cv2
import numpy as np
import subprocess
import imageio_ffmpeg

SRC = "/home/user/hand_raised.png"
OUT = "/home/user/animated_hand_lower.mp4"
W = H = 720
FPS = 30
DUR = 8.0
N = int(FPS * DUR)

img = cv2.imread(SRC)
assert img is not None
img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
base = img.astype(np.float32)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

def mask_range(lo, hi):
    return cv2.inRange(hsv, np.array(lo), np.array(hi)).astype(np.float32) / 255.0

skin_c = mask_range((4, 30, 105), (28, 175, 255))
hair_c = mask_range((6, 45, 20), (38, 255, 195)) * (1.0 - skin_c * 0.9)
teal_c = mask_range((78, 45, 20), (104, 255, 225))
gold_c = mask_range((12, 55, 70), (48, 255, 255))
dress_c = np.maximum(teal_c, gold_c)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

def ellipse_mask(cx, cy, ax, ay, angle=0, scale=1.0):
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (int(cx), int(cy)), (int(ax * scale), int(ay * scale)),
                angle, 0, 360, 255, -1)
    return m.astype(np.float32) / 255.0

face_oval = ellipse_mask(0.54 * W, 0.28 * H, 0.175 * W, 0.215 * H, angle=-8)
face_dil = ellipse_mask(0.54 * W, 0.28 * H, 0.175 * W, 0.215 * H, angle=-8, scale=1.18)
neck = np.zeros((H, W), np.float32)
neck[int(0.38 * H):int(0.54 * H), int(0.44 * W):int(0.62 * W)] = 1.0
upper_hair = hair_c * (yy < 0.52 * H)
head_unit = np.clip(np.maximum(face_oval, neck) + upper_hair * (1 - face_oval), 0, 1)
head_w = cv2.GaussianBlur(head_unit, (0, 0), 9)

hair_w = cv2.GaussianBlur(hair_c * (1 - face_dil) * (yy < 0.78 * H), (0, 0), 7)
dress_w = cv2.GaussianBlur(dress_c * (yy > 0.50 * H), (0, 0), 9)
chest_win = np.zeros((H, W), np.float32)
chest_win[int(0.40 * H):int(0.62 * H), int(0.28 * W):int(0.72 * W)] = 1.0
chest_w = cv2.GaussianBlur(skin_c * chest_win, (0, 0), 9)

# hand capsule: covers raised AND lowered positions + forearm
hand_geo = ellipse_mask(0.19 * W, 0.55 * H, 0.135 * W, 0.30 * H, angle=10)
fore_geo = ellipse_mask(0.10 * W, 0.78 * H, 0.105 * W, 0.17 * H, angle=18)
left_zone = (xx < 0.36 * W).astype(np.float32)
hand_skin = skin_c * left_zone * (yy > 0.24 * H) * (yy < 0.80 * H)
hand_unit = np.clip(np.maximum(hand_geo, fore_geo) * 0.85 + hand_skin * 0.6, 0, 1)
hand_w = cv2.GaussianBlur(hand_unit, (0, 0), 11)
hand_w = hand_w * (1 - face_dil * 0.9)

rng = np.random.default_rng(23)

def sample_points(m, count, thresh=0.6):
    ys, xs = np.where(m > thresh)
    if len(xs) == 0:
        return []
    idx = rng.choice(len(xs), size=min(count, len(xs)), replace=False)
    return [(int(xs[i]), int(ys[i])) for i in idx]

hair_sources = sample_points(hair_w, 400)
gold_low = gold_c * (yy > 0.52 * H)
gold_sources = sample_points(gold_low, 250)
hand_sources = sample_points(hand_w, 200)

# ---------- particle pool with lifecycle: spawn -> move -> die -> respawn ----------
class Particle:
    __slots__ = ("x", "y", "vx", "vy", "age", "life", "kind", "size")
    def __init__(self, kind):
        self.kind = kind
        self.respawn(initial=True)
    def respawn(self, initial=False):
        if self.kind == 0:  # hair wind particle
            sx, sy = hair_sources[rng.integers(len(hair_sources))]
            self.x, self.y = float(sx), float(sy)
            self.vx = float(rng.uniform(14, 30))
            self.vy = float(rng.uniform(-4, 4))
            self.life = float(rng.uniform(1.2, 2.6))
            self.size = float(rng.uniform(3, 7))
        elif self.kind == 1:  # embroidery glint
            sx, sy = gold_sources[rng.integers(len(gold_sources))]
            self.x, self.y = float(sx), float(sy)
            self.vx = float(rng.uniform(-3, 3))
            self.vy = float(rng.uniform(-2, 2))
            self.life = float(rng.uniform(0.8, 1.8))
            self.size = float(rng.uniform(2, 4))
        else:  # hand trail particle
            sx, sy = hand_sources[rng.integers(len(hand_sources))]
            self.x, self.y = float(sx), float(sy)
            self.vx = float(rng.uniform(-6, 10))
            self.vy = float(rng.uniform(8, 22))
            self.life = float(rng.uniform(0.5, 1.1))
            self.size = float(rng.uniform(2, 5))
        self.age = 0.0 if initial else float(rng.uniform(0, self.life * 0.5))

pool = [Particle(0) for _ in range(320)] + [Particle(1) for _ in range(160)]
trail = []  # hand-motion trail particles, spawned during fast lowering

# subtle gold sparkles
spark = []
ys, xs = np.where(gold_low > 0.5)
if len(xs):
    idx = rng.choice(len(xs), size=min(45, len(xs)), replace=False)
    for i in idx:
        spark.append((int(xs[i]), int(ys[i]), float(rng.uniform(0, 6.28)),
                      int(rng.choice([1, 2, 3])), float(rng.uniform(1.0, 1.8))))

def smoothstep(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)

def lower_amount(t):
    """Hand lowering timeline (px). Loopable over DUR."""
    if t < 2.0:
        return 0.0
    if t < 3.0:  # FAST lower, ease-out
        u = (t - 2.0) / 1.0
        return 150.0 * (1 - (1 - u) ** 3)
    if t < 5.0:
        return 150.0
    if t < 6.5:  # raise back, ease-in-out
        u = (t - 5.0) / 1.5
        return 150.0 * (1 - smoothstep(u))
    return 0.0

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
enc = subprocess.run([ffmpeg, "-hide_banner", "-encoders"],
                     capture_output=True, text=True).stdout
codec = "libx264" if "libx264" in enc else "mpeg4"
cmd = [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
       "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
       "-c:v", codec, "-pix_fmt", "yuv420p", "-crf", "18",
       "-preset", "medium", "-movflags", "+faststart", OUT]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

brightness = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
grain_sigma = (2.0 + 3.5 * (1.0 - brightness)).astype(np.float32)
light_mask = cv2.GaussianBlur(gold_low, (0, 0), 2)
px, py = 0.55 * W, 0.47 * H
wx, wy = 0.155 * W, 0.63 * H
prev_frame = None
dt = 1.0 / FPS

for f in range(N):
    t = f / FPS
    ph = 2 * np.pi * t / DUR
    gust = 0.55 + 0.45 * np.sin(ph - 0.6)
    L = lower_amount(t)
    L_next = lower_amount(t + dt)
    hand_speed = abs(L_next - L) / dt  # px/s
    fast_env = np.clip(hand_speed / 150.0, 0, 1)  # 1 during fast lowering

    a = 0.015 * np.sin(ph)
    dx_h = -(yy - py) * a + 2.2 * np.sin(ph + 0.5)
    dy_h = (xx - px) * a * 0.6 + 1.3 * np.sin(2 * ph)

    b = np.sin(ph)
    dy_b = -3.2 * b * dress_w - 1.4 * b * chest_w + (yy - 0.75 * H) * 0.007 * b * dress_w

    dx_w = 5.0 * gust * np.sin(2 * np.pi * yy / 150.0 - 2 * ph) * hair_w
    dy_w = 2.2 * gust * np.sin(2 * np.pi * xx / 220.0 - ph) * hair_w
    dx_d = 1.4 * np.sin(2 * ph) * dress_w

    # hand: wave while raised, then LOWER fast (content moves down = negative dy)
    wave_factor = 1.0 - L / 150.0
    ah = 0.05 * np.sin(2 * ph) * wave_factor
    dx_hand = -(yy - wy) * ah - 0.18 * L + 1.5 * np.sin(2 * ph + 0.4) * wave_factor
    dy_hand = (xx - wx) * ah * 0.5 - L + 2.0 * np.sin(2 * ph + 0.4) * wave_factor

    dx = dx_h * head_w + dx_w + dx_d + dx_hand * hand_w
    dy = dy_h * head_w + dy_w + dy_b + dy_hand * hand_w
    map_x = (xx + dx).astype(np.float32)
    map_y = (yy + dy).astype(np.float32)
    frame = cv2.remap(base, map_x, map_y, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT)

    # motion blur during fast movement (temporal blend with previous frame)
    if prev_frame is not None and fast_env > 0.02:
        k = 0.30 * fast_env
        frame = frame * (1 - k) + prev_frame * k
    prev_frame = frame.copy()

    pos = W * (0.5 - 0.5 * np.cos(ph))
    proj = (xx * 0.8 + yy * 0.6) / 1.4
    band = np.exp(-((proj - pos) ** 2) / (2 * 55.0 ** 2))
    frame += (band * light_mask * 20.0)[..., None]

    # spawn hand-trail particles while hand moves fast
    if hand_speed > 40:
        for _ in range(14):
            trail.append(Particle(2))
    # update + draw pool (respawn on death)
    layer = np.zeros((H, W, 3), np.float32)
    for p in pool:
        p.age += dt
        if p.age >= p.life:
            p.respawn()
        p.x += p.vx * dt * (0.6 + 0.4 * gust)
        p.y += p.vy * dt
        if p.x < -5 or p.x > W + 5 or p.y < -5 or p.y > H + 5:
            p.respawn()
            continue
        fade_in = min(1.0, p.age / 0.25)
        fade_out = min(1.0, (p.life - p.age) / 0.35)
        alpha = 0.30 * fade_in * fade_out
        col = (200, 175, 145) if p.kind == 0 else (250, 230, 175)
        c = tuple(float(v) * alpha for v in col)
        cv2.line(layer, (int(p.x - p.vx * 0.06), int(p.y)),
                 (int(p.x), int(p.y)), c, 1)
    # update + draw trail (dies, not respawned)
    alive = []
    for p in trail:
        p.age += dt
        if p.age >= p.life:
            continue
        p.x += p.vx * dt
        p.y += p.vy * dt
        fade = 1.0 - p.age / p.life
        alpha = 0.45 * fade
        c = tuple(float(v) * alpha for v in (255, 240, 200))
        cv2.circle(layer, (int(p.x), int(p.y)), 2, c, -1)
        alive.append(p)
    trail = alive
    layer = cv2.GaussianBlur(layer, (0, 0), 0.7)
    frame += layer

    sl = np.zeros((H, W), np.float32)
    for (sx, sy, phase, cyc, rad) in spark:
        inten = max(0.0, np.sin(2 * np.pi * cyc * t / DUR + phase)) ** 3
        if inten < 0.03:
            continue
        cv2.circle(sl, (sx, sy), max(1, int(round(rad))), float(170 * inten), -1)
    sl = cv2.GaussianBlur(sl, (0, 0), 1.0)
    frame += sl[..., None] * np.array([0.9, 0.95, 1.0], np.float32)

    noise = rng.normal(0, 1, (H, W)).astype(np.float32) * grain_sigma
    frame += noise[..., None]

    out = np.clip(frame, 0, 255).astype(np.uint8)
    proc.stdin.write(out.tobytes())
    if f % 40 == 0:
        print(f"frame {f}/{N} L={L:.0f} speed={hand_speed:.0f}", flush=True)

proc.stdin.close()
err = proc.stderr.read().decode()
proc.wait()
print("done:", OUT)
print(err[-800:])
