"""Hand-wave animation: AI-generated raised hand + wave motion
around wrist, head sway, breathing, hair wind, particles. Loopable 8s."""
import cv2
import numpy as np
import subprocess
import imageio_ffmpeg

SRC = "/home/user/hand_raised.png"
OUT = "/home/user/animated_hand_wave.mp4"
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

# hand + forearm: geometric ellipses refined by skin color in left region
hand_geo = ellipse_mask(0.175 * W, 0.44 * H, 0.125 * W, 0.185 * H, angle=12)
fore_geo = ellipse_mask(0.10 * W, 0.76 * H, 0.105 * W, 0.17 * H, angle=18)
left_zone = (xx < 0.34 * W).astype(np.float32)
hand_skin = skin_c * left_zone * (yy > 0.24 * H) * (yy < 0.72 * H)
hand_unit = np.clip(np.maximum(hand_geo, fore_geo) * 0.85 + hand_skin * 0.6, 0, 1)
hand_w = cv2.GaussianBlur(hand_unit, (0, 0), 11)
# keep hand mask off the face
hand_w = hand_w * (1 - face_dil * 0.9)

dbg = img.copy()
for m, col in [(head_w, (0, 0, 255)), (hair_w, (0, 255, 0)),
               (dress_w, (255, 0, 0)), (hand_w, (255, 255, 0))]:
    sel = m > 0.5
    dbg[sel] = (0.4 * dbg[sel] + 0.6 * np.array(col)).astype(np.uint8)
cv2.imwrite("/home/user/preview_frames/masks_hand.jpg", dbg)

rng = np.random.default_rng(11)
def sample_points(m, count, thresh=0.6):
    ys, xs = np.where(m > thresh)
    if len(xs) == 0:
        return []
    idx = rng.choice(len(xs), size=min(count, len(xs)), replace=False)
    return [(int(xs[i]), int(ys[i])) for i in idx]

particles = []
for (x, y) in sample_points(hair_w, 300):
    particles.append(dict(x=x, y=y, ph=float(rng.uniform(0, 6.28)),
                          A=float(rng.uniform(8, 15)), B=float(rng.uniform(2.5, 6)),
                          L=float(rng.uniform(3, 7)), kind=0))
gold_low = gold_c * (yy > 0.52 * H)
for (x, y) in sample_points(gold_low, 180):
    particles.append(dict(x=x, y=y, ph=float(rng.uniform(0, 6.28)),
                          A=float(rng.uniform(2.5, 6)), B=float(rng.uniform(1.5, 4)),
                          L=float(rng.uniform(2, 4)), kind=1))

spark = []
ys, xs = np.where(gold_low > 0.5)
if len(xs):
    idx = rng.choice(len(xs), size=min(45, len(xs)), replace=False)
    for i in idx:
        spark.append((int(xs[i]), int(ys[i]), float(rng.uniform(0, 6.28)),
                      int(rng.choice([1, 2, 3])), float(rng.uniform(1.0, 1.8))))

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
wx, wy = 0.155 * W, 0.63 * H  # wrist pivot

for f in range(N):
    t = f / FPS
    ph = 2 * np.pi * t / DUR
    gust = 0.55 + 0.45 * np.sin(ph - 0.6)

    a = 0.015 * np.sin(ph)
    dx_h = -(yy - py) * a + 2.2 * np.sin(ph + 0.5)
    dy_h = (xx - px) * a * 0.6 + 1.3 * np.sin(2 * ph)

    b = np.sin(ph)
    dy_b = -3.2 * b * dress_w - 1.4 * b * chest_w + (yy - 0.75 * H) * 0.007 * b * dress_w

    dx_w = 5.0 * gust * np.sin(2 * np.pi * yy / 150.0 - 2 * ph) * hair_w
    dy_w = 2.2 * gust * np.sin(2 * np.pi * xx / 220.0 - ph) * hair_w
    dx_d = 1.4 * np.sin(2 * ph) * dress_w

    # hand wave: rotation around wrist + bob
    ah = 0.055 * np.sin(2 * ph)
    dx_hand = -(yy - wy) * ah + 1.5 * np.sin(2 * ph + 0.4)
    dy_hand = (xx - wx) * ah * 0.5 + 2.0 * np.sin(2 * ph + 0.4)

    dx = dx_h * head_w + dx_w + dx_d + dx_hand * hand_w
    dy = dy_h * head_w + dy_w + dy_b + dy_hand * hand_w
    map_x = (xx + dx).astype(np.float32)
    map_y = (yy + dy).astype(np.float32)
    frame = cv2.remap(base, map_x, map_y, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT)

    pos = W * (0.5 - 0.5 * np.cos(ph))
    proj = (xx * 0.8 + yy * 0.6) / 1.4
    band = np.exp(-((proj - pos) ** 2) / (2 * 55.0 ** 2))
    frame += (band * light_mask * 20.0)[..., None]

    layer = np.zeros((H, W, 3), np.float32)
    for p in particles:
        ox = p["A"] * np.sin(ph + p["ph"])
        oy = p["B"] * np.sin(2 * ph + p["ph"] * 1.7)
        cx, cy = p["x"] + ox, p["y"] + oy
        if cx < 2 or cx > W - 3 or cy < 2 or cy > H - 3:
            continue
        alpha = 0.12 + 0.22 * (0.5 + 0.5 * np.sin(3 * ph + p["ph"] * 2))
        vx = p["L"] * (0.7 + 0.3 * np.sin(ph + p["ph"]))
        col = (200, 175, 145) if p["kind"] == 0 else (250, 230, 175)
        c = tuple(float(v) * alpha for v in col)
        cv2.line(layer, (int(cx - vx), int(cy)), (int(cx), int(cy)), c, 1)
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
        print(f"frame {f}/{N}", flush=True)

proc.stdin.close()
err = proc.stderr.read().decode()
proc.wait()
print("done:", OUT)
print(err[-800:])
