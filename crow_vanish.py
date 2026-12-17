#!/usr/bin/env python3
"""Crow Vanish: you dissolve into a flock of real crows, then the crows rebuild you.

CPU only (no OpenGL). Crows are photo sprites generated for this project; the
sounds are the Itachi soundtrack synthesised by the old engine.

Keys:
  SPACE  capture the empty background (step out of frame for 4 seconds)
  V      vanish
  R      reappear
  F      fullscreen toggle
  Q/ESC  quit
"""

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Bundled files (models, sounds, sprites) live next to the script, or inside the packaged app.
# Anything the app writes (saved background, contact sheets) goes to a writable folder.
if getattr(sys, "frozen", False):
    HERE = Path(sys._MEIPASS)
    DATA_DIR = Path.home() / "GokuCam"
else:
    HERE = Path(__file__).resolve().parent
    DATA_DIR = HERE
DATA_DIR.mkdir(parents=True, exist_ok=True)
CAMERA_BACKEND = (cv2.CAP_AVFOUNDATION if sys.platform == "darwin"
                  else cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
MODEL = HERE / "models" / "selfie_segmenter_landscape.tflite"
FACE_MODEL = HERE / "models" / "face_landmarker.task"
HAND_MODEL = HERE / "models" / "hand_landmarker.task"
FACE_MEMORY_MS = 1500     # fingers on the forehead hide the face; reuse the last face this long
PLATE_PATH = DATA_DIR / "background_plate.png"     # saved room background, reused on the next launch
MODES = ("crow", "sharingan", "amaterasu", "goku")
# Goku timing, ported from goku-vanish (MIT, itsahmedhere04/goku-vanish, goku_effect.py):
# 0.07 s of lines over the visible body, then the body cuts to background and its outline fades.
GOKU_LINES_S = 0.07          # lines on the visible body
GOKU_CUT = 0.45              # body gone, outline fully faded
GOKU_RE_CUT = 0.38           # reappear: outline fades in on background, body snaps back here
GOKU_RE_END = 0.45           # lines on the body, then done
GOKU_LINE_SEED = 4871
WHITE = (240, 240, 250)
FOREHEAD_HOLD_S = 0.4        # two fingers must touch the forehead this long
WAVE_WINDOW_S = 1.6          # bye-bye: swings counted over this window
WAVE_MIN_SWING = 0.04        # minimum swing, as a fraction of frame width
GESTURE_COOLDOWN_S = 1.2
SNAP_EVERY_S = 0.2
SNAP_MAX = 32
SHARINGAN_IGNITE_S = 0.7    # eyes turn red over this long after the vanish starts
FLAME_COLOR = np.array((28, 12, 34), np.float32)   # black-violet Amaterasu flame (BGR)
ASH_COLOR = (170, 170, 170)
CROW_DIR = HERE / "assets" / "crow"
SOUND_DIR = HERE / "assets" / "sound"
WINDOW = "Crow Vanish"

CALIBRATE_S = 4.0
SAMPLE_S = 0.6
# Timeline matched to the Itachi soundtrack (audio.py): TOTAL, BURST and the strobes.
BURST_AT = 0.86              # body bursts into crows (boom in the track)
DISSOLVE_END = 1.90          # body fully gone
STROBE_AT = (0.05, 0.60)     # red Tsukuyomi strobes (shing / boom in the track)
CONVERGE_AT = 1.28           # crows start flying back in (appear track: flutter)
RESTORE_START = 2.30         # body starts re-forming
RESTORE_END = 3.33           # body complete (appear track: boom)
CROWS_MAX = 240
FLASH_DECAY = 0.12
EMBER = (40, 40, 230)        # BGR glow on the dissolve edge
CROW_WIDTH = 150             # sprite width in pixels before per-crow scaling
FLAP_SEQUENCE = ("wings_down", "mid_flap", "wings_up", "mid_flap")

rng = np.random.default_rng(7)


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def load_sprites():
    """Returns {name: (sharp, blurred)} so far crows can be softer (depth of field)."""
    sprites = {}
    for name in ("wings_down", "wings_up", "mid_flap", "glide"):
        path = CROW_DIR / f"crow_{name}.png"
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None or img.shape[2] != 4:
            raise RuntimeError(f"Missing crow sprite: {path}")
        h, w = img.shape[:2]
        scale = CROW_WIDTH / w
        img = cv2.resize(img, (CROW_WIDTH, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        sharp = img.astype(np.float32) / 255.0
        blurred = sharp.copy()
        blurred[..., :3] = cv2.GaussianBlur(sharp[..., :3], (0, 0), 1.6)
        blurred[..., 3] = cv2.GaussianBlur(sharp[..., 3], (0, 0), 1.6)
        shadow = sharp.copy()
        shadow[..., :3] = 0.0
        shadow[..., 3] *= 0.35
        sprites[name] = (sharp, blurred, shadow)
    return sprites


def grade(img_f32, k):
    """Itachi look: desaturate, cool and darken the scene by k in [0, 1]."""
    gray = img_f32.mean(axis=2, keepdims=True)
    out = img_f32 * (1 - 0.6 * k) + gray * (0.6 * k)
    out *= (1 - 0.3 * k)
    out *= np.array((1.0 + 0.06 * k, 1.0, 1.0 - 0.02 * k), np.float32)   # slight blue cast
    return out


def blit_sprite(img, sprite, x, y, theta, scale, alpha):
    """Alpha-blend a rotated, scaled RGBA sprite centred on (x, y) into img (BGR uint8)."""
    if alpha <= 0.01:
        return
    h, w = sprite.shape[:2]
    R = int(math.hypot(w, h) * scale / 2) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -math.degrees(theta), scale)
    M[0, 2] += R - w / 2
    M[1, 2] += R - h / 2
    roi = cv2.warpAffine(sprite, M, (2 * R, 2 * R), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    H, W = img.shape[:2]
    x0, y0 = int(x) - R, int(y) - R
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x0 + 2 * R), min(H, y0 + 2 * R)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    part = roi[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    a = (part[..., 3:4] * alpha)
    dst = img[dy0:dy1, dx0:dx1].astype(np.float32)
    out = dst * (1 - a) + part[..., :3] * 255.0 * a
    img[dy0:dy1, dx0:dx1] = np.clip(out, 0, 255).astype(np.uint8)


class Segmenter:
    """Person mask from MediaPipe selfie segmentation (CPU) with temporal smoothing."""

    def __init__(self):
        opts = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(MODEL),
                delegate=mp_python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True)
        self.task = vision.ImageSegmenter.create_from_options(opts)
        self.last_ms = -1
        self.prev = None

    def __call__(self, frame_bgr, ms):
        ms = max(ms, self.last_ms + 1)
        self.last_ms = ms
        small = cv2.resize(frame_bgr, (256, 144), interpolation=cv2.INTER_AREA)
        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        result = self.task.segment_for_video(img, ms)
        if result.confidence_masks:
            m = np.squeeze(result.confidence_masks[0].numpy_view()).astype(np.float32)
        else:
            m = np.zeros((144, 256), np.float32)
        h, w = frame_bgr.shape[:2]
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        m = cv2.GaussianBlur(m, (0, 0), 2.0)
        m = np.clip((m - 0.35) / 0.35, 0.0, 1.0).astype(np.float32)
        if self.prev is not None:
            m = 0.5 * self.prev + 0.5 * m
        self.prev = m
        return m

    def close(self):
        self.task.close()


def tomoe_mask(xx, yy, cx, cy, r, a):
    """Comma-shaped tomoe: a round head at 0.6 r, with a tapering curved tail toward the pupil."""
    ux, uy = math.cos(a), math.sin(a)                 # outward direction
    head = np.array([cx + ux * 0.62 * r, cy + uy * 0.62 * r])
    bend = a + 0.9                                     # the tail curls sideways
    mid = np.array([cx + ux * 0.42 * r + math.cos(bend) * 0.07 * r,
                    cy + uy * 0.42 * r + math.sin(bend) * 0.07 * r])
    tail_end = np.array([cx + ux * 0.24 * r + math.cos(bend) * 0.05 * r,
                         cy + uy * 0.24 * r + math.sin(bend) * 0.05 * r])
    in_head = (np.hypot(xx - head[0], yy - head[1]) / r) < 0.15
    in_tail = np.zeros(xx.shape, bool)
    for p0, p1 in ((head, mid), (mid, tail_end)):
        d = p1 - p0
        dd = float(d @ d) or 1.0
        vx, vy = xx - p0[0], yy - p0[1]
        s = np.clip((vx * d[0] + vy * d[1]) / dd, 0, 1)
        dist = np.hypot(vx - s * d[0], vy - s * d[1]) / r
        thick = 0.13 * (1 - s) + 0.03 * s              # thick at the head, thin at the tail
        in_tail |= dist < thick
    return in_head | in_tail


def build_goku_layers(mask, H, W):
    """Goku instant-transmission layers, ported from goku-vanish (MIT, itsahmedhere04/goku-vanish):
    vertical speed lines over the body box (half white, half dark) and a white silhouette outline."""
    binary = (mask > 0.45).astype(np.uint8)
    if not np.any(binary):
        return None
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(binary))
    margin = int(round(w * 0.125))
    left, right = max(0, x - margin), min(W, x + w + margin)
    top, bottom = max(0, y), min(H, y + h)
    la = np.zeros((H, W), np.uint8)
    lv = np.zeros((H, W), np.uint8)
    rng = np.random.default_rng(GOKU_LINE_SEED)
    for _ in range(int(np.clip(w / 5, 40, 180))):
        x0 = int(rng.integers(left, right))
        length = int(h * rng.uniform(0.10, 0.40))
        y0 = int(rng.integers(top, max(top + 1, bottom - length)))
        thickness = int(rng.integers(1, 3))
        color = 255 if rng.random() < 0.55 else 0
        cv2.line(la, (x0, y0), (x0, y0 + length), 255, thickness, cv2.LINE_AA)
        cv2.line(lv, (x0, y0), (x0, y0 + length), color, thickness, cv2.LINE_AA)
    oa = np.zeros((H, W), np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.004 * W * H
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    cv2.drawContours(oa, contours, -1, 255, 2, cv2.LINE_AA)
    return {"lines_a": la.astype(np.float32) / 255.0,
            "lines_v": lv.astype(np.float32),
            "outline": oa.astype(np.float32) / 255.0}


def draw_sharingan(img, eyes, ignite, now, flare=0.0):
    """Sharingan: glowing red iris, comma tomoe, bloom, specular highlight and an ignition flare."""
    if ignite <= 0.01:
        return img
    whirl = 4.0 * (1.0 - (1.0 - ignite) ** 2)          # ease-out extra spin as the eyes ignite
    spin = now * 0.9 + 3.0 * flare + whirl             # tomoe whirl faster during the flare
    breath = 1.0 + 0.10 * math.sin(now * 2 * math.pi / 1.7)
    red = np.array((30, 22, 200), np.float32) * breath
    black = np.array((8, 6, 10), np.float32)
    white = np.array(WHITE, np.float32)
    H, W = img.shape[:2]
    for eye in eyes:
        cx, cy, r = eye[:3]
        lid = eye[3] if len(eye) > 3 else None     # eyelid outline, if known
        R = int(r * 2.6) + 3
        x0, y0 = max(0, int(cx) - R), max(0, int(cy) - R)
        x1, y1 = min(W, int(cx) + R), min(H, int(cy) + R)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d = np.hypot(xx - cx, yy - cy) / r                       # 0 centre, 1 iris rim
        col = red * (0.55 + 0.5 * np.clip(d, 0, 1))[..., None]   # brighter toward the rim
        col = np.where(((d > 0.80) & (d <= 1.0))[..., None], black, col)
        for i in range(3):                                       # three comma-shaped tomoe
            col = np.where(tomoe_mask(xx, yy, cx, cy, r, spin + i * 2 * math.pi / 3)[..., None], black, col)
        col = np.where((d < 0.16)[..., None], black, col)        # pupil
        # specular catch-light (upper left), like a lit eye
        sp = np.exp(-(np.hypot(xx - (cx - 0.32 * r), yy - (cy - 0.32 * r)) / (0.14 * r)) ** 2)[..., None]
        col = col * (1 - 0.7 * sp * ignite) + white * (0.7 * sp * ignite)
        lid_m = np.ones(xx.shape, np.float32)
        if lid is not None:                                       # clip to the eyelid opening
            lid_m[:] = 0.0
            cv2.fillPoly(lid_m, [np.round(lid - [x0, y0]).astype(np.int32)], 1.0)
            lid_m = cv2.GaussianBlur(lid_m, (3, 3), 0)
        lid_m = lid_m[..., None]
        inside = (np.clip((1.02 - d) / 0.05, 0, 1) * ignite)[..., None] * lid_m
        # bloom: light spilling out of the iris, plus a wide faint halo over the skin
        out_side = (d > 1.0).astype(np.float32)[..., None]
        edge = np.clip((R / r - d) / 0.6, 0, 1)[..., None]     # glow fades out before the ROI box edge
        bloom = out_side * (0.55 * np.exp(-((d - 1.0) / 0.55) ** 2)[..., None]
                            + 0.22 * np.exp(-((d - 1.0) / 1.5) ** 2)[..., None]) * ignite * edge
        flare_core = np.exp(-(d * d) / 0.4)[..., None] * flare
        roi = img[y0:y1, x0:x1]
        roi[:] = roi * (1 - inside) + col * inside
        roi[:] = roi + red * bloom * (1.0 + 2.0 * flare) + white * flare_core * 0.35
    return img


def make_flame_noise(shape, frames=6):
    """A few blurred noise frames; cycling them makes the flame front flicker."""
    out = []
    for _ in range(frames):
        n = cv2.GaussianBlur(rng.random(shape, dtype=np.float32), (0, 0), 5)
        out.append(((n - n.min()) / max(1e-6, float(n.max() - n.min()))).astype(np.float32))
    return out


class EyeTracker:
    """Face landmarks (CPU). Gives each eye's iris centre and radius, in pixels."""

    # MediaPipe face mesh indices: iris centres 468 / 473, iris rims 469-472 / 474-477
    IRIS = {"left": (468, (469, 470, 471, 472)), "right": (473, (474, 475, 476, 477))}
    # eyelid outlines, used to clip the Sharingan so it never spills past the lids
    LID = {"left": (133, 173, 157, 158, 159, 160, 161, 246, 144, 145, 153, 154, 155),
           "right": (362, 398, 384, 385, 386, 387, 388, 466, 390, 373, 374, 380, 381, 382)}

    def __init__(self):
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL),
                                               delegate=mp_python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO, num_faces=4)
        self.task = vision.FaceLandmarker.create_from_options(opts)
        self.last_ms = -1
        self.faces = []              # pixel landmarks, one array per face
        self.face_ws = []            # face width per face, pixels
        self.last_seen_ms = -10_000

    def __call__(self, frame_bgr, ms, out_w, out_h):
        ms = max(ms, self.last_ms + 1)
        self.last_ms = ms
        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        res = self.task.detect_for_video(img, ms)
        if not res.face_landmarks:
            # fingers on a forehead hide the face: keep the last known faces briefly
            if ms - self.last_seen_ms > FACE_MEMORY_MS:
                self.faces, self.face_ws = [], []
            return []
        self.last_seen_ms = ms
        self.faces, self.face_ws, eyes = [], [], []
        for lm in res.face_landmarks:
            if len(lm) <= 477:
                continue
            pts = np.array([(p.x * out_w, p.y * out_h) for p in lm], np.float32)
            self.faces.append(pts)
            self.face_ws.append(float(np.hypot(*(pts[454] - pts[234]))))
            for side, (centre, rim) in self.IRIS.items():
                cx, cy = lm[centre].x * out_w, lm[centre].y * out_h
                r = float(np.mean([math.hypot(lm[i].x * out_w - cx, lm[i].y * out_h - cy) for i in rim]))
                lid = np.array([(lm[i].x * out_w, lm[i].y * out_h) for i in self.LID[side]], np.float32)
                eyes.append((cx, cy, max(4.0, r), lid))
        return eyes

    def close(self):
        self.task.close()


class HandTracker:
    """Up to two hands, 21 landmarks each in pixels (CPU)."""

    def __init__(self):
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL),
                                               delegate=mp_python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.task = vision.HandLandmarker.create_from_options(opts)
        self.last_ms = -1

    def __call__(self, frame_bgr, ms, out_w, out_h):
        ms = max(ms, self.last_ms + 1)
        self.last_ms = ms
        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        res = self.task.detect_for_video(img, ms)
        return [np.array([(p.x * out_w, p.y * out_h) for p in hand], np.float32)
                for hand in res.hand_landmarks]

    def close(self):
        self.task.close()


def finger_extended(pts, tip, pip):
    """A finger is extended when its tip is farther from the wrist than its middle joint."""
    wrist = pts[0]
    return np.hypot(*(pts[tip] - wrist)) > 1.15 * np.hypot(*(pts[pip] - wrist))


def count_swings(samples, min_swing):
    """Count left-right reversals in (time, x) samples, ignoring swings below min_swing."""
    if len(samples) < 2:
        return 0
    direction, anchor, reversals = 0, samples[0][1], 0
    for _, x in samples[1:]:
        if direction == 0:
            if abs(x - anchor) >= min_swing:
                direction, anchor = (1 if x > anchor else -1), x
        elif direction == 1:
            if x > anchor:
                anchor = x
            elif anchor - x >= min_swing:
                reversals += 1
                direction, anchor = -1, x
        else:
            if x < anchor:
                anchor = x
            elif x - anchor >= min_swing:
                reversals += 1
                direction, anchor = 1, x
    return reversals


class Crow:
    __slots__ = ("start", "target", "t0", "life", "scale", "flap", "phase", "bow", "kind", "glide", "depth")

    def __init__(self, start, target, t0, life, scale, flap, phase, bow, kind, glide, depth):
        self.start, self.target = start, target
        self.t0, self.life = t0, life
        self.scale, self.flap, self.phase, self.bow = scale, flap, phase, bow
        self.kind, self.glide = kind, glide
        self.depth = depth           # 0 = near (sharp, big), 1 = far (soft, small, dimmer)

    def state(self, now):
        """(x, y, heading, alpha) or None when finished."""
        u = (now - self.t0) / self.life
        if u >= 1.0:
            return None
        sx, sy = self.start
        tx, ty = self.target
        dx, dy = tx - sx, ty - sy
        length = max(1.0, math.hypot(dx, dy))

        def pos(v):
            if self.kind == "out":
                e = 1 - (1 - v) ** 2
            else:
                e = smoothstep(v)
            b = self.bow * math.sin(math.pi * v)
            return sx + dx * e - dy * b / length, sy + dy * e + dx * b / length

        x, y = pos(u)
        x2, y2 = pos(min(1.0, u + 0.02))
        heading = math.atan2(y2 - y, x2 - x)
        if self.kind == "out":
            alpha = smoothstep(u / 0.08) * (1 - smoothstep((u - 0.75) / 0.25))
        else:
            alpha = smoothstep(u / 0.15) * (1 - smoothstep((u - 0.85) / 0.15))
        return x, y, heading, alpha


class CrowVanish:
    def __init__(self, width, height, camera_index, sound=True, mode="crow", gestures=True):
        self.W, self.H = width, height
        self.mode = mode
        self.cap = cv2.VideoCapture(camera_index, CAMERA_BACKEND)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.seg = Segmenter()
        self.face = EyeTracker()
        self.hand = HandTracker() if gestures else None
        self.gestures = gestures
        self.hold_t0 = None           # forehead gesture start time
        self.wave = []                # (time, wrist x) samples of an open hand
        self.gesture_cool_until = 0.0
        self.snaps = []               # contact-sheet frames
        self.last_snap = -1.0
        self.eyes = []
        self.flame_noise = make_flame_noise((height, width)) if mode == "amaterasu" else []
        self.ash = []
        self.sprites = load_sprites()
        self.sound = sound
        self.phase = "live"          # live -> calibrating -> ready -> vanishing -> vanished -> reappearing -> ready
        self.phase_t0 = 0.0
        self.samples = []
        self.plate = None
        if PLATE_PATH.is_file():                  # reuse the saved background: no capture needed on launch
            saved = cv2.imread(str(PLATE_PATH))
            if saved is not None and saved.shape[:2] == (height, width):
                self.plate = saved
                self.phase = "ready"
                print("[Crow] Using saved background. Press SPACE to capture a new one.")
        self.mask = None
        self.order = None
        self.pts = None
        self.p = 0.0
        self.n_done = 0
        self.crows = []
        self.flash_times = []        # absolute times of red strobes
        self.zone = None
        self.goku_layers = None
        self.mode_label_until = 0.0
        self.gesture_status = ""
        self.need_release = False
        self.center = (width / 2, height / 2)

    # ------------------------------------------------------------ sound
    def play(self, name):
        if not self.sound:
            return
        path = SOUND_DIR / ("teleport.wav" if name == "teleport" else f"crow_vanish_{name}.wav")
        if not path.is_file():
            return
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            subprocess.Popen(["afplay", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # ------------------------------------------------------------ setup
    def start_calibration(self, now):
        self.phase, self.phase_t0 = "calibrating", now
        self.samples.clear()
        self.crows.clear()
        print("[Crow] Step out of the frame for 4 seconds: capturing the background.")

    def build_dissolve(self, mask):
        """Order in which body pixels release: edges first, in clumps."""
        person = (mask > 0.5).astype(np.uint8)
        dist = cv2.distanceTransform(person, cv2.DIST_L2, 5)
        dist = dist / max(1e-6, float(dist.max()))
        coarse = cv2.GaussianBlur(rng.random(mask.shape, dtype=np.float32), (0, 0), 14)
        coarse = (coarse - coarse.min()) / max(1e-6, float(coarse.max() - coarse.min()))
        fine = rng.random(mask.shape, dtype=np.float32)
        noise = 0.8 * coarse + 0.2 * fine
        self.order = (0.6 * noise + 0.4 * dist).astype(np.float32)
        ys, xs = np.nonzero(person)
        idx = np.argsort(self.order[ys, xs])
        self.pts = (ys[idx], xs[idx])
        if len(idx):
            self.center = (float(xs.mean()), float(ys.mean()))
            self.body_R = max(40.0, math.sqrt(float(len(idx)) / math.pi) * 1.6)
        grown = cv2.dilate((mask > 0.3).astype(np.uint8), np.ones((71, 71), np.uint8))
        self.zone = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), 18)

    def timing(self):
        """(burst start, burst end, restore start, restore end) for this mode."""
        return BURST_AT, DISSOLVE_END, RESTORE_START, RESTORE_END

    def spawn(self, count, now, kind, lo, hi, arrive=None):
        if self.pts is None or hi <= lo or self.mode in ("amaterasu", "goku"):
            return
        cx, cy = self.center
        for _ in range(count):
            k = int(rng.integers(lo, hi))
            y, x = int(self.pts[0][k]), int(self.pts[1][k])
            depth = float(rng.uniform(0, 1))
            scale = (0.62 - 0.25 * depth) * float(rng.uniform(0.9, 1.1))
            flap = float(rng.uniform(2.5, 4.5))
            phase = float(rng.uniform(0, 4))
            glide = bool(rng.random() < 0.3)
            if kind == "out":
                dx, dy = x - cx, y - cy
                norm = math.hypot(dx, dy) or 1.0
                vx = dx / norm + rng.normal(0, 0.3) - 0.7     # wind: drift left
                vy = dy / norm + rng.normal(0, 0.3) - 0.5     # and up
                vn = math.hypot(vx, vy) or 1.0
                dist = float(rng.uniform(420, 820)) * (1.0 - 0.3 * depth)
                target = (x + vx / vn * dist, y + vy / vn * dist)
                life = float(rng.uniform(2.4, 3.4))
                bow = float(rng.uniform(-80, 80))
                start = (float(x), float(y))
            else:
                ang = float(rng.uniform(0, 2 * math.pi))
                start = (x + math.cos(ang) * 560, y + math.sin(ang) * 400)
                target = (float(x), float(y))
                life = max(0.5, (arrive or now + 1.0) + float(rng.uniform(-0.25, 0.1)) - now)
                bow = float(rng.uniform(-100, 100))
            self.crows.append(Crow(start, target, now, life, scale, flap, phase, bow, kind, glide, depth))
        if len(self.crows) > CROWS_MAX:
            self.crows = self.crows[-CROWS_MAX:]

    # ------------------------------------------------------------ actions
    def vanish(self, now):
        if self.phase != "ready" or self.mask is None:
            return
        self.build_dissolve(self.mask)
        self.phase, self.phase_t0 = "vanishing", now
        self.p, self.n_done = 0.0, 0
        self.flash_times = [] if self.mode == "goku" else [now + t for t in STROBE_AT]
        self.play("teleport" if self.mode == "goku" else "disappear")
        if self.mode == "goku":
            self.goku_layers = build_goku_layers(self.mask, self.H, self.W)
        print("[Crow] Vanish!")

    def reappear(self, now):
        if self.phase != "vanished" or self.mask is None:
            return
        self.build_dissolve(self.mask)
        self.phase, self.phase_t0 = "reappearing", now
        self.p = 1.0
        self.n_done = len(self.pts[0]) if self.pts is not None else 0
        self.flash_times = []
        self.play("teleport" if self.mode == "goku" else "appear")
        if self.mode == "goku" and self.goku_layers is None:
            self.goku_layers = build_goku_layers(self.mask, self.H, self.W)
        print("[Crow] Reappear!")

    # ------------------------------------------------------------ per frame
    def update_dissolve(self, now):
        total = len(self.pts[0]) if self.pts is not None else 0
        t = now - self.phase_t0
        burst, end, r_start, r_end = self.timing()
        if self.mode == "goku":
            # instant transmission: visible until the cut, then gone (and back in on reappear)
            if self.phase == "vanishing":
                self.p = 1.0 if t >= GOKU_LINES_S else 0.0
                if t >= GOKU_CUT:
                    self.phase, self.p = "vanished", 1.0
            elif self.phase == "reappearing":
                self.p = 0.0 if t >= GOKU_RE_CUT else 1.0
                if t >= GOKU_RE_END:
                    self.phase, self.p = "ready", 0.0
            return
        if self.phase == "vanishing":
            # hold the body until the burst, then tear it apart fast
            self.p = smoothstep((t - burst) / (end - burst))
            target_n = int(self.p * total)
            per_frame = target_n - self.n_done
            if per_frame > 0:
                self.spawn(min(6, 1 + per_frame // 30), now, "out", self.n_done, target_n)
            self.n_done = target_n
            if t >= end:
                self.phase, self.p = "vanished", 1.0
        elif self.phase == "reappearing":
            if t < r_start:
                # crows converge first while the body is still gone
                self.p = 1.0
                if t >= CONVERGE_AT and rng.random() < 0.35:
                    self.spawn(1, now, "in", 0, total, arrive=self.phase_t0 + r_end)
            else:
                self.p = 1.0 - smoothstep((t - r_start) / (r_end - r_start))
                target_n = int(self.p * total)          # pixels still hidden
                per_frame = self.n_done - target_n
                if per_frame > 0:
                    self.spawn(min(6, 1 + per_frame // 30), now, "in", target_n, self.n_done,
                               arrive=self.phase_t0 + r_end)
                self.n_done = target_n
            if t >= r_end:
                self.phase, self.p, self.n_done = "ready", 0.0, 0

    def body_alpha(self):
        if self.mode == "goku":
            return self.mask * (1.0 - self.p)
        if self.order is None or self.p <= 0.0:
            return self.mask
        vis = np.clip((self.order - self.p) / 0.03, 0.0, 1.0)
        return self.mask * vis

    def compose(self, frame, now):
        if self.phase in ("live", "calibrating", "ready") or self.plate is None:
            return frame
        # Scene grade ramps in with the effect and out as the body is restored.
        k = 0.0
        if self.phase == "vanishing":
            k = smoothstep((now - self.phase_t0) / 0.3)
        elif self.phase == "vanished":
            k = 1.0
        elif self.phase == "reappearing":
            k = 1.0 - smoothstep((now - self.phase_t0 - RESTORE_START) / 0.8)
        base = self.plate.astype(np.float32)
        if self.mask is not None and self.phase in ("vanishing", "reappearing"):
            body = frame.astype(np.float32)
            if self.mode == "sharingan" and self.phase == "vanishing" and self.eyes:
                ignite = smoothstep((now - self.phase_t0) / SHARINGAN_IGNITE_S)
                flare = math.exp(-(now - self.phase_t0) / 0.25)
                body = draw_sharingan(body, self.eyes, ignite, now, flare)
            A3 = self.body_alpha()[..., None]
            base = base * (1 - A3) + body * A3
            if self.mode == "amaterasu" and self.phase == "vanishing" and self.order is not None:
                base = self.draw_flame(base, now)
            elif self.mode != "goku" and self.order is not None and 0.0 < self.p < 1.0:
                ring = (np.clip(1 - np.abs(self.order - self.p) / 0.02, 0, 1) * self.mask)[..., None]
                base = base * (1 - ring * 0.9) + np.array(EMBER, np.float32) * ring * 0.9
        out = grade(base, k)
        # Tsukuyomi red strobes: short red pulses on the track's strobe beats
        pulse = 0.0
        for ft in self.flash_times:
            d = now - ft
            if 0 <= d < 0.6:
                pulse = max(pulse, math.exp(-d / FLASH_DECAY))
        if pulse > 0:
            flash_col = np.array(WHITE if self.mode == "goku" else (40, 30, 200), np.float32)
            out = out * (1 - 0.55 * pulse) + flash_col * 0.55 * pulse
        if self.mode == "goku" and self.phase in ("vanishing", "reappearing") and self.goku_layers is not None:
            out = self.draw_goku(out, now)
        out = np.clip(out, 0, 255).astype(np.uint8)
        return self.draw_crows(out, now)

    def check_gestures(self, frame, ms, now):
        """Any person's two fingers on their forehead -> toggle: vanish all, or make all visible."""
        hands = self.hand(frame, ms, self.W, self.H)
        faces = self.face.faces
        face_ws = self.face.face_ws
        if not hands:
            self.gesture_status = f"gesture: no hand seen (phase {self.phase})"
            self.hold_t0 = None
            self.need_release = False                  # no hand in frame counts as fingers lifted
            return
        near = False
        two_any = False
        best = None
        for hand in hands:
            # two fingers: index + middle extended, ring + pinky folded
            two = (finger_extended(hand, 8, 6) and finger_extended(hand, 12, 10)
                   and not finger_extended(hand, 16, 14) and not finger_extended(hand, 20, 18))
            if not two:
                continue
            two_any = True
            for face, fw in zip(faces, face_ws):
                forehead = face[10]
                d = min(float(np.hypot(*(hand[k] - forehead))) for k in (8, 12)) / max(1.0, fw)
                best = d if best is None else min(best, d)
                if d < 0.6:
                    near = True
        if two_any and not faces:
            seen = "face not seen"
        elif best is not None:
            seen = f"{best:.2f} face-widths from nearest forehead"
        else:
            seen = ""
        self.gesture_status = (f"gesture: hands={len(hands)} faces={len(faces)} two={two_any} "
                               f"phase={self.phase} {seen}")
        if now < self.gesture_cool_until:              # cooldown still records lifted fingers
            self.gesture_status = "gesture: cooldown"
            self.hold_t0 = None
            if not near:
                self.need_release = False
            return
        if near and self.phase in ("ready", "vanished"):
            if self.need_release:                      # after a toggle, fingers must come off first
                self.hold_t0 = None
                return
            if self.hold_t0 is None:
                self.hold_t0 = now
            elif now - self.hold_t0 >= FOREHEAD_HOLD_S:
                self.hold_t0 = None
                self.gesture_cool_until = now + GESTURE_COOLDOWN_S
                self.need_release = True
                if self.phase == "ready":
                    print("[Gesture] Forehead gesture: instant transmission (everyone vanishes)")
                    self.vanish(now)
                else:
                    print("[Gesture] Forehead gesture: everyone visible again")
                    self.reappear(now)
                return
        else:
            self.hold_t0 = None
            if self.need_release and not near:
                self.need_release = False

    def save_sheet(self):
        """Contact sheet of the effect frames, saved on quit."""
        if not self.snaps:
            return None
        out_dir = DATA_DIR / "sheets"
        out_dir.mkdir(exist_ok=True)
        cols, tw, th = 4, 320, 180
        tiles = []
        for label, img in self.snaps:
            tile = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (tw, 22), (0, 0, 0), -1)
            cv2.putText(tile, f"{self.mode}  {label}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (240, 240, 240), 1, cv2.LINE_AA)
            tiles.append(tile)
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        path = out_dir / f"{self.mode}_{time.strftime('%Y%m%d-%H%M%S')}.png"
        cv2.imwrite(str(path), np.vstack(rows))
        return path

    def draw_flame(self, base, now):
        # (flame + ash for Amaterasu mode)
        """Amaterasu: the body burns to black from the edges, with a flickering dark flame front."""
        burned = self.mask * np.clip((self.p - self.order) / 0.03, 0.0, 1.0)
        base = base * (1 - burned[..., None])
        front = self.mask * np.clip(1 - np.abs(self.order - self.p) / 0.035, 0, 1)
        if not self.flame_noise:                  # built on first use: M can switch into amaterasu mid-run
            self.flame_noise = make_flame_noise((self.H, self.W))
        noise = self.flame_noise[int(now * 14) % len(self.flame_noise)]
        flame = np.clip(front * (0.55 + 0.9 * (noise - 0.5)), 0, 1)[..., None]
        base = base * (1 - flame) + FLAME_COLOR * flame
        # ash: a few flakes rise from the burning area
        if self.pts is not None and self.p > 0.0:
            total = len(self.pts[0])
            hi = int(self.p * total)
            for _ in range(2):
                k = int(rng.integers(max(0, hi - 300), max(1, hi)))
                self.ash.append([float(self.pts[1][k]), float(self.pts[0][k]),
                                 float(rng.normal(-25, 12)), float(rng.normal(-60, 20)),
                                 now, float(rng.uniform(1.6, 2.8))])
        return base

    def draw_ash(self, img, now):
        alive = []
        for a in self.ash:
            x0, y0, vx, vy, t0, life = a[:6]
            u = (now - t0) / life
            if u >= 1.0:
                continue
            alive.append(a)
            t = now - t0
            x, y = x0 + vx * t, y0 + vy * t
            alpha = min(1.0, (1 - u) * 2.0)
            if 0 <= x < self.W and 0 <= y < self.H and alpha > 0.05:
                cv2.circle(img, (int(x), int(y)), 2, tuple(int(c * alpha) for c in ASH_COLOR), -1, cv2.LINE_AA)
        self.ash = alive
        return img

    def draw_goku(self, out, now):
        """goku-vanish timeline: lines on the visible body, then background + fading outline."""
        t = now - self.phase_t0
        lines = outline = 0.0
        if self.phase == "vanishing":
            if t < GOKU_LINES_S:
                lines, outline = 1.0, 1.0
            elif t < GOKU_CUT:
                outline = 1.0 - (t - GOKU_LINES_S) / (GOKU_CUT - GOKU_LINES_S)
        elif self.phase == "reappearing":
            if t < GOKU_RE_CUT:
                outline = t / GOKU_RE_CUT
            elif t < GOKU_RE_END:
                lines = 1.0
        if outline <= 0.0 and lines <= 0.0:
            return out
        L = self.goku_layers
        if outline > 0.0:
            O = (L["outline"] * outline)[..., None]
            out = out * (1 - O) + 255.0 * O
        if lines > 0.0:
            A = (L["lines_a"] * lines)[..., None]
            out = out * (1 - A) + L["lines_v"][..., None] * A
        return out

    def draw_crows(self, img, now):
        if self.mode == "amaterasu":
            return self.draw_ash(img, now)
        alive = []
        for c in self.crows:
            st = c.state(now)
            if st is None:
                continue
            alive.append(c)
            x, y, heading, alpha = st
            name = "glide" if c.glide else FLAP_SEQUENCE[int(now * c.flap * 4 + c.phase) % 4]
            sharp, soft, shadow = self.sprites[name]
            sprite = soft if c.depth > 0.6 else sharp
            fade = 1.0 - 0.35 * c.depth                  # far crows are dimmer
            if c.depth < 0.35:                           # soft shadow on the room
                blit_sprite(img, shadow, x + 14, y + 22, heading, c.scale * 1.05, alpha * fade)
            if c.depth < 0.5 and now - c.t0 > 0.1:       # motion trail: one ghost behind
                ghost = c.state(now - 0.06)
                if ghost is not None:
                    blit_sprite(img, sharp, ghost[0], ghost[1], ghost[2], c.scale, 0.3 * alpha * fade)
            blit_sprite(img, sprite, x, y, heading, c.scale, alpha * fade)
        self.crows = alive
        return img

    # ------------------------------------------------------------ main loop
    def run(self, fullscreen=False, virtualcam=False, clean_window=False):
        vcam = None
        if virtualcam:
            try:
                import pyvirtualcam
                vcam = pyvirtualcam.Camera(width=self.W, height=self.H, fps=30,
                                           fmt=pyvirtualcam.PixelFormat.BGR)
                print(f"[Crow] Virtual camera on: {vcam.device}")
            except Exception as exc:
                raise RuntimeError(f"Virtual camera failed ({exc}). Start OBS and click Start Virtual Camera.")
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        if not self.cap.isOpened():
            raise RuntimeError("Webcam not available. Check camera permission for Terminal.")
        print("[Crow] SPACE capture background | V vanish | R reappear | M next mode | F fullscreen | Q quit")
        t_start = time.perf_counter()
        self.mode_label_until = 2.0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError("Webcam stopped sending images.")
            frame = cv2.flip(frame, 1)
            if frame.shape[:2] != (self.H, self.W):
                frame = cv2.resize(frame, (self.W, self.H))
            now = time.perf_counter() - t_start
            ms = int(now * 1000)

            if self.phase == "calibrating":
                elapsed = now - self.phase_t0
                if elapsed >= CALIBRATE_S - SAMPLE_S:
                    self.samples.append(frame.copy())
                if elapsed >= CALIBRATE_S:
                    self.plate = np.median(np.stack(self.samples[-20:]), axis=0).astype(np.uint8)
                    cv2.imwrite(str(PLATE_PATH), self.plate)
                    self.samples.clear()
                    self.phase = "ready"
                    print("[Crow] Background ready. Step back in, then press V.")
            else:
                self.mask = self.seg(frame, ms)
                self.update_dissolve(now)
                sharingan_now = self.mode == "sharingan" and self.phase == "vanishing"
                if self.gestures or sharingan_now:
                    eyes = self.face(frame, ms, self.W, self.H)
                    if sharingan_now:
                        self.eyes = eyes
                if self.gestures:
                    self.check_gestures(frame, ms, now)

            out = self.compose(frame, now)
            if self.phase in ("vanishing", "vanished", "reappearing") and now - self.last_snap >= SNAP_EVERY_S \
                    and len(self.snaps) < SNAP_MAX:
                self.last_snap = now
                self.snaps.append((f"{self.phase} {now - self.phase_t0:.2f}s", out.copy()))

            # clean frame goes to the virtual camera; on-screen hints go only to the preview window
            view = out if clean_window else out.copy()     # clean_window: OBS captures this window
            if self.phase == "calibrating":
                remaining = max(0.0, CALIBRATE_S - (now - self.phase_t0))
                text = f"STEP OUT OF FRAME: capturing background {remaining:.0f}s"
            elif self.phase == "ready":
                text = "READY: two fingers to forehead = instant transmission | SPACE = new background"
            elif self.phase == "vanished":
                text = "INVISIBLE: two fingers to forehead = reappear"
            elif self.phase == "live":
                text = "press SPACE (step out of frame) to capture background"
            else:
                text = ""
            if text and not clean_window:
                cv2.putText(view, text, (24, self.H - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (235, 235, 235), 2, cv2.LINE_AA)
            if self.gestures and self.gesture_status and not clean_window:
                cv2.putText(view, self.gesture_status, (24, self.H - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (200, 255, 200), 1, cv2.LINE_AA)
            if now < self.mode_label_until and not clean_window:
                cv2.putText(view, f"MODE: {self.mode.upper()}  (press M to change)", (24, 44),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)

            cv2.imshow(WINDOW, view)
            if vcam is not None:
                vcam.send(out)
                vcam.sleep_until_next_frame()
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and self.phase in ("live", "ready"):
                self.start_calibration(now)
            elif key == ord("v"):
                self.vanish(now)
            elif key == ord("r"):
                self.reappear(now)
            elif key == ord("m") and self.phase in ("live", "ready"):
                # cycle modes only while the body is visible; switching mid-effect would break timing
                i = MODES.index(self.mode)
                self.mode = MODES[(i + 1) % len(MODES)]
                self.mode_label_until = now + 1.5
                print(f"[Crow] Mode: {self.mode}")
            elif key == ord("f"):
                fs = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN)
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_NORMAL if fs == cv2.WINDOW_FULLSCREEN else cv2.WINDOW_FULLSCREEN)

        if vcam is not None:
            vcam.close()
        self.cap.release()
        self.seg.close()
        self.face.close()
        if self.hand is not None:
            self.hand.close()
        cv2.destroyAllWindows()
        sheet = self.save_sheet()
        if sheet:
            print(f"[Crow] Contact sheet saved: {sheet}")


def main():
    ap = argparse.ArgumentParser(description="Crow Vanish: dissolve into crows and come back.")
    ap.add_argument("--mode", choices=MODES, default="goku",
                    help="goku (default), crow, sharingan (red eyes + crows), amaterasu (black flame, no crows)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--clean-window", action="store_true",
                    help="no text on the preview window, so OBS Window Capture gets only the effect")
    ap.add_argument("--virtualcam", action="store_true",
                    help="also send the output to the OBS virtual camera (for Google Meet, Zoom, etc.)")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--no-gestures", action="store_true",
                    help="disable the forehead and bye-bye gestures (keys only)")
    args = ap.parse_args()
    CrowVanish(args.width, args.height, args.camera, sound=not args.no_sound,
               mode=args.mode, gestures=not args.no_gestures).run(
        fullscreen=args.fullscreen, virtualcam=args.virtualcam, clean_window=args.clean_window)


if __name__ == "__main__":
    main()
