"""Pixel-light animation: sparkles on bright areas, light sweep,
hair sway, film grain, chromatic aberration. Loopable 6s video."""
import cv2
import numpy as np
import subprocess
import imageio_ffmpeg

SRC = "/home/user/uploads/waqCBNCfN2G2aZLpm3ysvhwwNfjFaNsmFbr2Nqpr_no.png"
OUT = "/home/user/animated_light_portrait.mp4"
W = H = 720
FPS = 30
DUR = 6.0
N = int(FPS * DUR)

img = cv2.imread(SRC)
assert img is not None, "cannot read source image"
img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
base = img.astype(np.float32)

# --- light mask: bright + gold embroidery areas ---
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
bright = ((hsv[:, :, 2] > 140) & (hsv[:, :, 1] > 45)).astype(np.float32)
gold = ((hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 48) &
        (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 90)).astype(np.float32)
light_mask = np.maximum(bright, gold)
light_mask = cv2.GaussianBlur(light_mask, (0, 0), 2)
light_mask = np.clip(light_mask, 0, 1)

# --- hair sway weight (left hair mass + right side, stronger at top) ---
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
left_hair = np.exp(-(((xx - 0.16 * W) / (0.26 * W)) ** 2))
right_hair = 0.6 * np.exp(-(((xx - 0.88 * W) / (0.16 * W)) ** 2))
vert = np.clip((0.72 * H - yy) / (0.72 * H), 0, 1)
hair_w = np.clip(left_hair + right_hair, 0, 1) * vert
hair_w = cv2.GaussianBlur(hair_w, (0, 0), 6)

# --- sparkle points sampled from bright areas ---
rng = np.random.default_rng(7)
ys, xs = np.where(light_mask > 0.45)
idx = rng.choice(len(xs), size=min(150, len(xs)), replace=False)
spark = []
for i in idx:
    spark.append((int(xs[i]), int(ys[i]),
                  float(rng.uniform(0, 2 * np.pi)),
                  int(rng.choice([1, 2, 3])),
                  float(rng.uniform(1.0, 2.6)),
                  float(rng.uniform(0.5, 1.0))))
# earring glints (approx position in frame)
spark.append((int(0.675 * W), int(0.385 * H), 0.0, 2, 3.0, 1.0))
spark.append((int(0.685 * W), int(0.400 * H), 1.3, 3, 2.2, 0.8))

# --- ffmpeg setup ---
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
enc = subprocess.run([ffmpeg, "-hide_banner", "-encoders"],
                     capture_output=True, text=True).stdout
codec = "libx264" if "libx264" in enc else "mpeg4"
print("codec:", codec)
cmd = [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
       "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
       "-c:v", codec, "-pix_fmt", "yuv420p", "-crf", "18",
       "-preset", "medium", "-movflags", "+faststart", OUT]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

brightness = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
grain_sigma = (2.5 + 5.0 * (1.0 - brightness)).astype(np.float32)
warm = np.array([0.9, 0.95, 1.0], np.float32)

for f in range(N):
    t = f / FPS
    ph = 2 * np.pi * t / DUR  # loop phase 0..2pi

    # hair wave + subtle breathing shift
    dx = 3.0 * np.sin(2 * np.pi * (yy / 170.0) - 2 * ph) * hair_w
    dy = 1.2 * np.sin(ph) + 1.0 * np.sin(2 * np.pi * (yy / 260.0) - ph) * hair_w
    map_x = (xx + dx).astype(np.float32)
    map_y = (yy + dy).astype(np.float32)
    frame = cv2.remap(base, map_x, map_y, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT)

    # chromatic aberration oscillation
    ca = int(round(1.2 * np.sin(ph)))
    if ca != 0:
        b, g, r = cv2.split(frame)
        M1 = np.float32([[1, 0, ca], [0, 1, 0]])
        M2 = np.float32([[1, 0, -ca], [0, 1, 0]])
        r = cv2.warpAffine(r, M1, (W, H), borderMode=cv2.BORDER_REFLECT)
        b = cv2.warpAffine(b, M2, (W, H), borderMode=cv2.BORDER_REFLECT)
        frame = cv2.merge([b, g, r])

    # diagonal light sweep across embroidery
    pos = W * (0.5 - 0.5 * np.cos(ph))
    proj = (xx * 0.8 + yy * 0.6) / 1.4
    band = np.exp(-((proj - pos) ** 2) / (2 * 55.0 ** 2))
    frame += (band * light_mask * 38.0)[..., None]

    # soft glow pulse on bright areas
    frame += (light_mask * (10.0 + 6.0 * np.sin(ph)))[..., None]

    # twinkling sparkles
    layer = np.zeros((H, W), np.float32)
    for (sx, sy, phase, cyc, rad, amp) in spark:
        inten = max(0.0, np.sin(2 * np.pi * cyc * t / DUR + phase)) ** 3
        if inten < 0.02:
            continue
        v = 255.0 * inten * amp
        cv2.circle(layer, (sx, sy), max(1, int(round(rad))), float(v), -1)
        L = int(rad * 3 * inten) + 1
        cv2.line(layer, (sx - L, sy), (sx + L, sy), float(v * 0.6), 1)
        cv2.line(layer, (sx, sy - L), (sx, sy + L), float(v * 0.6), 1)
    layer = cv2.GaussianBlur(layer, (0, 0), 1.2)
    frame += layer[..., None] * warm

    # animated film grain (stronger in dark background)
    noise = rng.normal(0, 1, (H, W)).astype(np.float32) * grain_sigma
    frame += noise[..., None]

    out = np.clip(frame, 0, 255).astype(np.uint8)
    proc.stdin.write(out.tobytes())
    if f % 30 == 0:
        print(f"frame {f}/{N}", flush=True)

proc.stdin.close()
err = proc.stderr.read().decode()
proc.wait()
print("done:", OUT)
print(err[-1500:])
