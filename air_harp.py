# AIR HARP - an AR virtual guitar-string instrument.
#
# Install:   pip install opencv-python "mediapipe<0.10.20" pygame numpy
# Run:       python air_harp.py
#
# Gestures
# * Pinch (thumb + index) with BOTH hands, hold briefly, release  -> new string
# * Pinch near a string end and drag                              -> move / resize it
# * Swipe an index fingertip across a string                      -> pluck
#
# Keys
# C / Space  clear all      Z  undo last string     T  next tuning
# G  next guitar voice      F  fullscreen           Q / Esc  quit
import math
import random
import sys
import threading
import time

import cv2
import numpy as np
import pygame

try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
except Exception:  # pragma: no cover
    print("This script needs the classic MediaPipe Hands API.\n"
          "Try:  pip install \"mediapipe<0.10.20\"")
    raise

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
FPS_TARGET = 60
SAMPLE_RATE = 44100
NEON = [(0, 240, 255), (57, 255, 20), (255, 238, 0), (255, 43, 214)]  # cyan, lime, yellow, magenta
PINCH_ON, PINCH_OFF = 0.30, 0.50      # thumb-index gap / palm size (hysteresis)
HOLD_TIME = 0.25                      # seconds both hands must pinch before a string counts
GRAB_RADIUS = 55                      # px to grab an endpoint
MIN_LEN = 70                          # px
COOLDOWN = 0.150                      # seconds per string
MIN_SWIPE = 5.0                       # px/result a fingertip must travel to pluck
MAX_MISSING = 5                       # tracking results a hand may vanish before state is dropped

HAND_CONNECTIONS = sorted(mp_hands.HAND_CONNECTIONS)

# Guitar tunings (MIDI, low string -> high string). Pitch pool = open strings + 12th fret.
def _guitar_pool(notes):
    return sorted(set(notes) | {n + 12 for n in notes})

def _scale_pool(pitch_classes, lo, hi):
    return [m for m in range(lo, hi + 1) if m % 12 in pitch_classes]

TUNINGS = [
    ("Hirajoshi  C D Eb G Ab (video)", _scale_pool({0, 2, 3, 7, 8}, 44, 84), [48, 50, 51, 55, 56, 60]),
    ("C Major Pentatonic", [48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 74, 76], [48, 52, 55, 60, 64, 67]),
    ("Standard  E A D G B E", _guitar_pool([40, 45, 50, 55, 59, 64]), [40, 45, 50, 55, 59, 64]),
    ("Drop D  D A D G B E", _guitar_pool([38, 45, 50, 55, 59, 64]), [38, 45, 50, 55, 59, 64]),
    ("Open G  D G D G B D", _guitar_pool([38, 43, 50, 55, 59, 62]), [38, 43, 50, 55, 59, 62]),
    ("DADGAD  (Celtic)", _guitar_pool([38, 45, 50, 55, 57, 62]), [38, 45, 50, 55, 57, 62]),
    ("Open E  E B E G# B E", _guitar_pool([40, 47, 52, 56, 59, 64]), [40, 47, 52, 56, 59, 64]),
    ("Half-step down  (Eb)", _guitar_pool([39, 44, 49, 54, 58, 63]), [39, 44, 49, 54, 58, 63]),
]

# Guitar voices. body = (freq Hz, decay 1/s, amplitude) resonant modes of the guitar body.
TONES = [
    dict(name="Steel acoustic", t60=3.2, hf=0.50, soft=0.25, pick=0.30, drive=0.0, bright=0.10,
         body_mix=0.55, body=[(98, 11, 1.0), (196, 16, 0.7), (410, 26, 0.4), (2600, 70, 0.25)]),
    dict(name="Nylon classical", t60=2.6, hf=0.50, soft=0.85, pick=0.12, drive=0.0, bright=0.0,
         body_mix=0.70, body=[(110, 10, 1.0), (240, 14, 0.7), (520, 30, 0.35)]),
    dict(name="Electric clean", t60=4.5, hf=0.50, soft=0.40, pick=0.22, drive=1.4, bright=0.18,
         body_mix=0.0, body=[]),
    dict(name="Electric overdrive", t60=6.0, hf=0.50, soft=0.40, pick=0.20, drive=14.0, bright=0.10,
         body_mix=0.0, body=[]),
]

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_hz(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def note_name(hz):
    m = int(round(69 + 12 * math.log2(hz / 440.0)))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


# --------------------------------------------------------------------------- #
# Audio
# --------------------------------------------------------------------------- #
class SoundEngine:
    # Procedural guitar: Karplus-Strong string + body resonance + pick click (+ amp drive).

    def __init__(self):
        pygame.mixer.set_num_channels(32)
        self.tuning_idx = 0
        self.tone_idx = 1          # nylon: soft, fundamental-heavy pluck like the video
        self._arrays = {}      # (tone, hz) -> int16 stereo array  (built in any thread)
        self._sounds = {}      # (tone, hz) -> pygame Sound        (built on main thread)
        self._lock = threading.Lock()
        self._ir = {}
        self.prewarm()

    # -- helpers ------------------------------------------------------------
    @property
    def tuning(self):
        return TUNINGS[self.tuning_idx]

    @property
    def tone(self):
        return TONES[self.tone_idx]

    def pool_hz(self):
        return [midi_to_hz(m) for m in self.tuning[1]]

    def freq_for_length(self, length, max_len):
        # Shorter string -> higher pitch, quantized to the current tuning's notes.
        t = 1.0 - min(1.0, max(0.0, (length - MIN_LEN) / max(1.0, max_len - MIN_LEN)))
        pool = self.pool_hz()
        return pool[int(round(t * (len(pool) - 1)))]

    def next_tuning(self):
        self.tuning_idx = (self.tuning_idx + 1) % len(TUNINGS)
        self.prewarm()

    def next_tone(self):
        self.tone_idx = (self.tone_idx + 1) % len(TONES)
        self.prewarm()

    def prewarm(self):
        tone_idx, pool = self.tone_idx, self.pool_hz()

        def work():
            for hz in pool:
                self._array(tone_idx, hz)
        threading.Thread(target=work, daemon=True).start()

    # -- synthesis ----------------------------------------------------------
    def _body_ir(self, tone_idx):
        if tone_idx not in self._ir:
            tone = TONES[tone_idx]
            t = np.arange(int(0.3 * SAMPLE_RATE)) / SAMPLE_RATE
            ir = np.zeros_like(t)
            for f, d, a in tone["body"]:
                ir += a * np.exp(-d * t) * np.sin(2 * np.pi * f * t)
            peak = np.max(np.abs(ir)) if len(ir) else 0
            self._ir[tone_idx] = ir / peak if peak > 0 else ir
        return self._ir[tone_idx]

    @staticmethod
    def _lowpass(x, fc):
        a = math.exp(-2 * math.pi * fc / SAMPLE_RATE)
        k = np.arange(max(8, int(10 / (1 - a))))
        h = (1 - a) * a ** k
        return np.convolve(x, h)[: len(x)]

    def _synth(self, tone_idx, hz):
        tone = TONES[tone_idx]
        sr = SAMPLE_RATE
        t60 = tone["t60"] * float(np.clip((hz / 110.0) ** -0.25, 0.6, 1.2))
        dur = min(3.4, t60 * 0.85)
        n = int(sr * dur)

        # delay-line length; averaging x[n-N] and x[n-N+1] gives an effective delay of N - 0.5 samples
        N = max(4, int(round(sr / hz + 0.5)))
        actual = sr / (N - 0.5)
        ratio = hz / actual                       # resample later for exact pitch
        n_in = int(math.ceil(n * ratio)) + 4

        rng = np.random.default_rng(int(hz * 100) & 0xFFFF)
        noise = rng.uniform(-1, 1, N)
        s = tone["soft"]
        ex = (noise + s * np.roll(noise, 1) + s * s * np.roll(noise, 2)) / (1 + s + s * s)
        pp = max(1, int(N * 0.18))                # pick position comb
        ex = ex - 0.85 * np.roll(ex, pp)
        ex -= ex.mean()
        ex /= np.max(np.abs(ex)) + 1e-9

        loss = 10 ** (-3.0 * (N / sr) / t60)      # per-cycle loss for the chosen T60
        hf = tone["hf"]
        blocks = int(math.ceil(n_in / N)) + 1
        out = np.empty(blocks * N)
        b = ex
        for k in range(blocks):
            out[k * N:(k + 1) * N] = b
            nb = np.empty(N)
            nb[:-1] = loss * (hf * b[:-1] + (1 - hf) * b[1:])
            nb[-1] = loss * (hf * b[-1] + (1 - hf) * nb[0])
            b = nb

        y = np.interp(np.arange(n) * ratio, np.arange(len(out)), out)

        if tone["body_mix"] > 0 and tone["body"]:
            ir = self._body_ir(tone_idx)
            m = 1 << int(math.ceil(math.log2(n + len(ir))))
            conv = np.fft.irfft(np.fft.rfft(y, m) * np.fft.rfft(ir, m), m)[:n]
            conv /= np.max(np.abs(conv)) + 1e-9
            y = y / (np.max(np.abs(y)) + 1e-9)
            y = y + tone["body_mix"] * conv
        if tone["bright"] > 0:
            y = y + tone["bright"] * (y - np.concatenate(([0.0], y[:-1])))

        # pick click
        cl = int(sr * 0.010)
        env = np.linspace(1, 0, cl) ** 2
        y[:cl] += rng.uniform(-1, 1, cl) * env * tone["pick"] * (np.max(np.abs(y)) + 1e-9)

        if tone["drive"] > 0:
            y = y / (np.max(np.abs(y)) + 1e-9)
            y = np.tanh(y * (1 + tone["drive"])) / math.tanh(1 + tone["drive"])
            y = self._lowpass(self._lowpass(y, 3800), 5200)

        y -= y.mean()
        y /= np.max(np.abs(y)) + 1e-9
        y *= 0.55
        fi, fo = int(sr * 0.0008), int(sr * 0.09)  # click-free edges
        y[:fi] *= np.linspace(0, 1, fi)
        y[-fo:] *= np.linspace(1, 0, fo)
        pcm = (y * 32767).astype(np.int16)
        return np.ascontiguousarray(np.column_stack((pcm, pcm)))

    def _array(self, tone_idx, hz):
        key = (tone_idx, round(hz, 2))
        arr = self._arrays.get(key)
        if arr is None:
            arr = self._synth(tone_idx, hz)
            with self._lock:
                self._arrays[key] = arr
        return arr

    def play(self, hz, volume=0.8):
        key = (self.tone_idx, round(hz, 2))
        snd = self._sounds.get(key)
        if snd is None:
            snd = pygame.sndarray.make_sound(self._array(self.tone_idx, hz))
            self._sounds[key] = snd
        ch = snd.play()
        if ch is not None:
            ch.set_volume(float(np.clip(volume, 0.2, 1.0)))


# --------------------------------------------------------------------------- #
# Visual objects
# --------------------------------------------------------------------------- #
class Particle:
    # Short white-ish streak spark that drifts and fades.

    def __init__(self, pos, color, slow=False):
        ang = random.uniform(0, 2 * math.pi)
        sp = random.uniform(20, 120) if slow else random.uniform(60, 300)
        self.x, self.y = float(pos[0]), float(pos[1])
        self.vx, self.vy = math.cos(ang) * sp, math.sin(ang) * sp - 25
        self.life = 1.0
        self.decay = random.uniform(0.6, 1.5)
        self.streak = random.uniform(0.02, 0.05)
        self.color = tuple(int(0.65 * 255 + 0.35 * c) for c in color)

    def update(self, dt):
        self.life -= self.decay * dt
        drag = 0.2 ** dt
        self.vx *= drag
        self.vy = self.vy * drag + 60 * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        return self.life > 0

    def draw(self, surf):
        a = max(0.0, min(1.0, self.life * 1.4))
        p0 = (int(self.x), int(self.y))
        p1 = (int(self.x - self.vx * self.streak), int(self.y - self.vy * self.streak))
        pygame.draw.line(surf, (*self.color, int(255 * a)), p0, p1, 2 if a > 0.5 else 1)


def mix(c, d, t):
    return tuple(int(c[i] * (1 - t) + d[i] * t) for i in range(3))


class VirtualString:
    # Thin ruler-style string. Idle = pale line with tick marks; plucked = rippling neon glow.

    DECAY = 2.6

    def __init__(self, a, b, color):
        self.a = np.array(a, dtype=float)
        self.b = np.array(b, dtype=float)
        self.color = color
        self.amp = 0.0
        self.omega = 2 * math.pi * 8.0
        self.t0 = -1e9
        self.u = 0.5
        self.last_pluck = -1e9
        self.label = ""

    def length(self):
        return float(np.linalg.norm(self.b - self.a))

    def endpoint(self, which):
        return self.a if which == "a" else self.b

    def trigger(self, now, u, speed, label=""):
        self.last_pluck = now
        self.t0 = now
        self.amp = float(np.clip(10 + speed * 0.45, 12, 46))
        self.u = float(np.clip(u, 0.1, 0.9))
        self.label = label

    def intensity(self, now):
        t = now - self.t0
        return math.exp(-self.DECAY * t) if t >= 0 else 0.0

    def points(self, now, segs=64):
        # Quadratic Bezier (fundamental) + a few decaying harmonics so the string ripples.
        d = self.b - self.a
        L = np.linalg.norm(d) or 1.0
        nrm = np.array([-d[1], d[0]]) / L
        t = now - self.t0
        s = np.linspace(0, 1, segs + 1)
        off1, ripple = 0.0, np.zeros_like(s)
        if t >= 0 and self.amp > 0:
            off1 = self.amp * math.exp(-self.DECAY * t) * math.cos(self.omega * t)
            for k in (2, 3, 4, 5, 6):
                c = math.sin(k * math.pi * self.u) / (k * k) * 3.0
                ripple += (self.amp * c * math.exp(-(self.DECAY + 1.1 * k) * t)
                           * math.cos(k * self.omega * t + k) * np.sin(k * math.pi * s))
        ctrl = self.a + d * self.u + nrm * off1 * 2.0
        ts = s[:, None]
        pts = (1 - ts) ** 2 * self.a + 2 * (1 - ts) * ts * ctrl + ts ** 2 * self.b
        pts = pts + nrm * ripple[:, None]
        return pts, nrm

    def draw(self, overlay, now):
        pts, nrm = self.points(now)
        ip = [(int(x), int(y)) for x, y in pts]
        inten = self.intensity(now)
        g = min(1.0, inten * 1.5)                      # 0 idle -> 1 just plucked
        col = self.color

        # glow (strong only while vibrating)
        for w, alpha in ((22, 34), (12, 70), (6, 130)):
            al = int(alpha * (0.10 + 0.90 * g))
            if al < 4:
                continue
            c = (*col, al)
            pygame.draw.lines(overlay, c, False, ip, w)
            for p in ip[::4] + [ip[-1]]:
                pygame.draw.circle(overlay, c, p, w // 2)
        # core: pale tinted line at rest, bright coloured + white when plucked
        pygame.draw.lines(overlay, (*mix(col, (255, 255, 255), 0.65 - 0.4 * g), 255), False, ip, 1 + (g > 0.08))
        if g > 0.08:
            pygame.draw.lines(overlay, (255, 255, 255, int(255 * min(1, g * 1.4))), False, ip, 1)

        # ruler ticks along the resting line
        d = self.b - self.a
        L = np.linalg.norm(d) or 1.0
        u = d / L
        tick_a = int(170 * (1 - g))
        if tick_a > 8:
            k = 0
            for dist in np.arange(18.0, L - 10, 24.0):
                ln = 9 if k % 4 == 0 else 5
                p = self.a + u * dist
                q0, q1 = p - nrm * ln / 2, p + nrm * ln / 2
                pygame.draw.line(overlay, (255, 255, 255, tick_a), (int(q0[0]), int(q0[1])), (int(q1[0]), int(q1[1])), 1)
                k += 1

        # end markers: circle with a cross tick
        for end in (self.a, self.b):
            c = (int(end[0]), int(end[1]))
            q0, q1 = end - nrm * 9, end + nrm * 9
            pygame.draw.line(overlay, (255, 255, 255, 235), (int(q0[0]), int(q0[1])), (int(q1[0]), int(q1[1])), 1)
            pygame.draw.circle(overlay, (*mix(col, (255, 255, 255), 0.3), 255), c, 5, 1)


def dashed_line(surf, p, q, color, w=2, dash=11, gap=8):
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.linalg.norm(q - p))
    if L < 1:
        return
    u = (q - p) / L
    pos = 0.0
    while pos < L:
        e = min(L, pos + dash)
        a, b = p + u * pos, p + u * e
        pygame.draw.line(surf, color, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), w)
        pos += dash + gap


# --------------------------------------------------------------------------- #
# Camera + hand tracking worker (keeps rendering at 60 FPS)
# --------------------------------------------------------------------------- #
class HandTracker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam 0.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = self.cap.read()
        if not ok or frame is None or frame.shape[1] < 1000:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Webcam opened but returned no frames.")
        self.h, self.w = frame.shape[:2]
        self.hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                    min_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.lock = threading.Lock()
        self.rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
        self.dets = []
        self.seq = 0
        self.running = True
        self.error = None

    def run(self):
        scale = np.array([self.w, self.h], dtype=float)
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.error = "Webcam stopped delivering frames."
                break
            rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = self.hands.process(rgb)
            dets = []
            for hl in (res.multi_hand_landmarks or []):
                dets.append(np.array([[p.x, p.y] for p in hl.landmark]) * scale)
            with self.lock:
                self.rgb, self.dets = rgb, dets
                self.seq += 1

    def snapshot(self):
        with self.lock:
            return self.rgb, self.dets, self.seq

    def stop(self):
        self.running = False
        self.join(timeout=1.0)
        self.hands.close()
        self.cap.release()


class HandSlot:
    # One tracked hand with stable identity, pinch hysteresis and smoothing.

    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.missing = 0
        self.pts = None
        self.pinch = False
        self.was_pinch = False
        self.pinch_pt = None
        self.tip = None
        self.prev_tip = None
        self.grab = None            # (VirtualString, "a"|"b")

    def update(self, pts):
        self.was_pinch = self.pinch
        self.prev_tip = None if (not self.active or self.tip is None) else self.tip.copy()
        self.active, self.missing, self.pts = True, 0, pts
        palm = max(20.0, float(np.linalg.norm(pts[0] - pts[9])))
        gap = float(np.linalg.norm(pts[4] - pts[8])) / palm
        self.pinch = gap < (PINCH_OFF if self.pinch else PINCH_ON)
        raw = (pts[4] + pts[8]) / 2
        self.pinch_pt = raw if self.pinch_pt is None or not self.was_pinch else 0.55 * raw + 0.45 * self.pinch_pt
        self.tip = pts[8].copy()

    def miss(self):
        if not self.active:
            return
        self.missing += 1
        if self.missing > MAX_MISSING:
            self.reset()


def assign_hands(slots, dets):
    if not dets:
        for s in slots:
            s.miss()
        return
    if len(dets) == 1:
        d = dets[0]
        act = [(float(np.linalg.norm(d[0] - s.pts[0])), i) for i, s in enumerate(slots) if s.active]
        free = [i for i, s in enumerate(slots) if not s.active]
        if act:
            dist, i = min(act)
            pick = i if (dist < 320 or not free) else free[0]
        else:
            pick = 0
        slots[pick].update(d)
        slots[1 - pick].miss()
        return
    a, b = sorted(dets[:2], key=lambda p: p[0][0])
    if slots[0].active and slots[1].active:
        straight = np.linalg.norm(a[0] - slots[0].pts[0]) + np.linalg.norm(b[0] - slots[1].pts[0])
        swapped = np.linalg.norm(b[0] - slots[0].pts[0]) + np.linalg.norm(a[0] - slots[1].pts[0])
        if swapped < straight:
            a, b = b, a
    slots[0].update(a)
    slots[1].update(b)


def seg_intersect(p1, p2, p3, p4):
    # Intersection of p1-p2 with p3-p4. Returns (point, u along p3-p4) or None.
    d1, d2 = p2 - p1, p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    w = p3 - p1
    t = (w[0] * d2[1] - w[1] * d2[0]) / den
    u = (w[0] * d1[1] - w[1] * d1[0]) / den
    if 0 <= t <= 1 and 0 <= u <= 1:
        return p1 + t * d1, u
    return None


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
class AirHarp:
    def __init__(self):
        self.tracker = HandTracker()
        self.W, self.H = self.tracker.w, self.tracker.h
        self.screen = pygame.display.set_mode((self.W, self.H), pygame.SCALED | pygame.RESIZABLE)
        pygame.display.set_caption("Air Harp")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas,menlo,dejavusansmono,couriernew", 14)
        self.big = pygame.font.SysFont("consolas,menlo,dejavusansmono,couriernew", 22, bold=True)
        self.video = pygame.Surface((self.W, self.H))
        self.dim = pygame.Surface((self.W, self.H))
        self.dim.set_alpha(70)
        self.dim.fill((0, 0, 10))
        self.overlay = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
        self.hud = pygame.Surface((self.W, 44), pygame.SRCALPHA)
        self.hud.fill((0, 0, 0, 100))
        self.audio = SoundEngine()
        self.slots = [HandSlot(), HandSlot()]
        self.strings, self.particles = [], []
        self.color_i, self.last_seq = 0, -1
        self.both_since, self.preview, self.preview_ok = None, None, False
        self.toast, self.toast_until, self.strum = "", 0.0, []
        self.max_len = math.hypot(self.W, self.H) * 0.8
        self.fullscreen = False
        self.show_hud = True

    # -- helpers ------------------------------------------------------------
    def say(self, text, secs=1.8):
        self.toast, self.toast_until = text, time.perf_counter() + secs

    def clear(self):
        self.strings.clear()
        self.particles.clear()
        for s in self.slots:
            s.grab = None

    def undo(self):
        if self.strings:
            gone = self.strings.pop()
            for s in self.slots:
                if s.grab and s.grab[0] is gone:
                    s.grab = None

    def clamp(self, p):
        return np.array([np.clip(p[0], 0, self.W - 1), np.clip(p[1], 0, self.H - 1)], dtype=float)

    def schedule_strum(self):
        now = time.perf_counter()
        self.strum = [(now + i * 0.09, midi_to_hz(m)) for i, m in enumerate(self.audio.tuning[2])]

    # -- per tracking result -----------------------------------------------
    def process(self, dets, now):
        assign_hands(self.slots, dets)

        # grab / drag endpoints
        for i, s in enumerate(self.slots):
            if not s.active or s.missing:
                continue
            if s.pinch and not s.was_pinch and s.grab is None:
                other = self.slots[1 - i].grab
                best, bd = None, GRAB_RADIUS
                for st in self.strings:
                    for which in ("a", "b"):
                        if other and other[0] is st and other[1] == which:
                            continue
                        d = float(np.linalg.norm(st.endpoint(which) - s.pinch_pt))
                        if d < bd:
                            best, bd = (st, which), d
                s.grab = best
            if not s.pinch:
                s.grab = None
            if s.grab:
                st, which = s.grab
                new = self.clamp(s.pinch_pt)
                far = st.b if which == "a" else st.a
                if np.linalg.norm(new - far) >= MIN_LEN:
                    st.endpoint(which)[:] = new

        # spawn preview / lock
        a, b = self.slots
        both = (a.active and b.active and not a.missing and not b.missing
                and a.pinch and b.pinch and a.grab is None and b.grab is None)
        if both:
            if self.both_since is None:
                self.both_since = now
            self.preview = (a.pinch_pt.copy(), b.pinch_pt.copy())
            self.preview_ok = (now - self.both_since) >= HOLD_TIME
        else:
            if self.preview is not None and self.preview_ok:
                p, q = self.preview
                if np.linalg.norm(p - q) >= MIN_LEN:
                    self.strings.append(VirtualString(self.clamp(p), self.clamp(q), NEON[self.color_i % 4]))
                    self.color_i += 1
            self.both_since, self.preview, self.preview_ok = None, None, False

        # plucking
        for s in self.slots:
            if not (s.active and not s.missing and s.prev_tip is not None):
                continue
            if s.pinch or s.was_pinch:
                continue
            speed = float(np.linalg.norm(s.tip - s.prev_tip))
            if speed < MIN_SWIPE:
                continue
            for st in self.strings:
                if now - st.last_pluck < COOLDOWN:
                    continue
                hit = seg_intersect(s.prev_tip, s.tip, st.a, st.b)
                if hit:
                    pt, u = hit
                    hz = self.audio.freq_for_length(st.length(), self.max_len)
                    st.trigger(now, u, speed)
                    self.audio.play(hz, 0.55 + min(0.4, speed / 120))
                    axis = (st.b - st.a) / max(1.0, st.length())
                    self.particles.extend(Particle(pt, st.color) for _ in range(18))
                    self.particles.extend(Particle(pt + axis * random.gauss(0, st.length() * 0.14), st.color, slow=True)
                                          for _ in range(16))

    # -- drawing -------------------------------------------------------------
    def draw_hands(self):
        for s in self.slots:
            if not s.active or s.missing:
                continue
            pts = s.pts
            for p, q in HAND_CONNECTIONS:
                pygame.draw.line(self.screen, (40, 200, 60), pts[p], pts[q], 2)
            for p in pts:
                pygame.draw.circle(self.screen, (210, 20, 30), (int(p[0]), int(p[1])), 3)
            for k in (4, 8):                              # thumb + index tips: orange double ring
                c = (int(pts[k][0]), int(pts[k][1]))
                pygame.draw.circle(self.screen, (255, 150, 20), c, 9, 2)
                pygame.draw.circle(self.screen, (255, 235, 200) if s.pinch else (255, 200, 90), c, 5, 1)

    def draw(self, now, fps, rgb):
        pygame.surfarray.blit_array(self.video, rgb.swapaxes(0, 1))
        self.screen.blit(self.video, (0, 0))

        self.overlay.fill((0, 0, 0, 0))
        for st in self.strings:
            st.draw(self.overlay, now)
        if self.preview is not None:                      # dashed white preview, like the original
            alpha = 255 if self.preview_ok else 150
            dashed_line(self.overlay, self.preview[0], self.preview[1], (255, 255, 255, alpha), 2)
            for p in self.preview:
                pygame.draw.circle(self.overlay, (255, 170, 40, 255), (int(p[0]), int(p[1])), 8, 2)
        for p in self.particles:
            p.draw(self.overlay)
        self.screen.blit(self.overlay, (0, 0))
        self.draw_hands()

        if self.show_hud:
            self.screen.blit(self.hud, (0, 0))
            info = (f"FPS {fps:4.0f}   Strings {len(self.strings)}   "
                    f"{self.audio.tuning[0]}   |   {self.audio.tone['name']}")
            keys = "Pinch both hands: New String | C: Clear | Z: Undo | T: Scale | G: Guitar | H: Hide | Q: Quit"
            self.screen.blit(self.font.render(info, True, (235, 255, 255)), (10, 5))
            self.screen.blit(self.font.render(keys, True, (180, 205, 215)), (10, 24))
        if now < self.toast_until:
            img = self.big.render(self.toast, True, (255, 255, 255))
            self.screen.blit(img, ((self.W - img.get_width()) // 2, 70))

    # -- main loop ------------------------------------------------------------
    def run(self):
        self.tracker.start()
        running = True
        while running:
            dt = min(0.05, self.clock.tick(FPS_TARGET) / 1000.0)
            now = time.perf_counter()
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN:
                    if e.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif e.key in (pygame.K_c, pygame.K_SPACE):
                        self.clear()
                    elif e.key == pygame.K_z:
                        self.undo()
                    elif e.key == pygame.K_t:
                        self.audio.next_tuning()
                        self.say("Tuning: " + self.audio.tuning[0])
                        self.schedule_strum()
                    elif e.key == pygame.K_g:
                        self.audio.next_tone()
                        self.say("Guitar: " + self.audio.tone["name"])
                        self.schedule_strum()
                    elif e.key == pygame.K_h:
                        self.show_hud = not self.show_hud
                    elif e.key == pygame.K_f:
                        pygame.display.toggle_fullscreen()

            if self.tracker.error:
                print(self.tracker.error)
                break

            rgb, dets, seq = self.tracker.snapshot()
            if seq != self.last_seq:          # only react to genuinely new tracking data
                self.last_seq = seq
                self.process(dets, now)

            while self.strum and self.strum[0][0] <= now:
                _, hz = self.strum.pop(0)
                self.audio.play(hz, 0.5)

            self.particles = [p for p in self.particles if p.update(dt)]
            self.draw(now, self.clock.get_fps(), rgb)
            pygame.display.flip()

    def shutdown(self):
        try:
            self.tracker.stop()
        except Exception:
            pass


def main():
    pygame.mixer.pre_init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
    pygame.init()
    app = None
    try:
        app = AirHarp()
        app.run()
    except RuntimeError as err:
        print("Error:", err)
    finally:
        if app:
            app.shutdown()
        pygame.quit()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
