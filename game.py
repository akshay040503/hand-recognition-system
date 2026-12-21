# STAR DEFENDER - gesture-controlled space shooter (OpenCV + MediaPipe + Pygame + NumPy)
#
# Install:  pip install opencv-python "mediapipe<0.10.20" pygame numpy
# Run:      python game.py
#
# HAND SIGNS (shown live in the top-right corner)
#   PINCH  (thumb + index touching) ... FIRE
#   OPEN PALM / POINT .................. MOVE the ship (your palm position steers it)
#   FIST ............................... SHIELD (uses energy, recharges when released)
#   Hold OPEN PALM for 1 second ........ START / PLAY AGAIN
#
# KEYS   Enter/R start or play again   P pause   M mute   F fullscreen   Q/Esc quit
# No webcam?  The game falls back to the mouse (left click = fire, right click = shield).

import math
import os
import random
import sys
import threading
import time

import numpy as np
import pygame

try:
    import cv2
    import mediapipe as mp
    HAVE_CV, CV_ERROR = True, ""
except Exception as _e:  # the game still runs in mouse mode
    HAVE_CV, CV_ERROR = False, str(_e)

# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
W, H = 1000, 700
PW, PH = 256, 192                       # camera preview size
FPS = 60
HOLD_SECS = 1.0                         # open-palm hold to start / restart
LOST_AFTER = 0.30                       # seconds without a hand before it counts as lost
PINCH_ON, PINCH_OFF = 0.33, 0.55        # thumb-index gap / palm length (hysteresis)
CAM_X = (0.12, 0.88)                    # part of the camera image that maps to the full screen width
CAM_Y = (0.15, 0.85)
SHIP_Y = (H * 0.52, H * 0.92)           # vertical range of the player's ship
MAX_LIVES = 3
CX = 400                                # centre of title / game-over text (keeps clear of the camera panel)
HS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "highscore.txt")

BG = (5, 6, 16)
WHITE, CYAN, RED, GREEN, YELLOW = (255, 255, 255), (0, 230, 255), (255, 70, 90), (70, 255, 140), (255, 225, 70)

HAND_LINES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def clamp(v, a, b):
    return a if v < a else b if v > b else v


# --------------------------------------------------------------------------- #
# Smoothing + gesture recognition
# --------------------------------------------------------------------------- #
class OneEuro:
    """One-Euro filter: heavy smoothing when the hand is slow, low lag when it moves fast."""

    def __init__(self, min_cutoff=1.2, beta=3.0, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x = None
        self.dx = 0.0
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.t, self.dx = x, t, 0.0
            return x
        dt = max(1e-3, t - self.t)
        self.t = t
        dx = (x - self.x) / dt
        self.dx += self._alpha(self.dc, dt) * (dx - self.dx)
        cutoff = self.mc + self.beta * abs(self.dx)
        self.x += self._alpha(cutoff, dt) * (x - self.x)
        return self.x


class GestureEngine:
    """Turns 21 hand landmarks into a steady gesture name + smoothed palm position."""

    def __init__(self):
        self.fx, self.fy = OneEuro(), OneEuro()
        self.present = False
        self.last_seen = -1e9
        self.pos = (0.5, 0.5)
        self.gesture, self.cand, self.cand_n = "NONE", "NONE", 0
        self.pinching = False
        self.fingers = [False] * 5

    def drop(self):
        self.present = False
        self.gesture = self.cand = "NONE"
        self.cand_n = 0
        self.pinching = False
        self.fingers = [False] * 5
        self.fx.reset()
        self.fy.reset()

    def tick(self, t):
        if self.present and t - self.last_seen > LOST_AFTER:
            self.drop()

    def feed(self, lm, t):
        if not self.present:
            self.fx.reset()
            self.fy.reset()
        self.present, self.last_seen = True, t

        def d(a, b):
            return float(np.hypot(lm[a][0] - lm[b][0], lm[a][1] - lm[b][1]))

        palm = max(1e-4, d(0, 9))
        ext = [d(4, 5) > 0.75 * palm and d(4, 17) > d(3, 17) * 1.02]
        ext += [d(tip, 0) > d(pip, 0) * 1.08 for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))]
        self.fingers = ext

        gap = d(4, 8) / palm
        index_out = d(8, 0) / palm > 0.95               # stops a closed fist counting as a pinch
        self.pinching = index_out and gap < (PINCH_OFF if self.pinching else PINCH_ON)
        n = sum(ext[1:])
        raw = "PINCH" if self.pinching else "FIST" if n == 0 else "OPEN" if n >= 3 else "POINT"

        if raw == self.gesture:
            self.cand, self.cand_n = raw, 0
        elif raw == self.cand:
            self.cand_n += 1
            if self.cand_n >= 2:                         # must hold for 2 camera frames
                self.gesture, self.cand_n = raw, 0
        else:
            self.cand, self.cand_n = raw, 1

        c = np.mean([lm[i] for i in (0, 5, 9, 13, 17)], axis=0)  # palm centre: steady even while pinching
        self.pos = (self.fx(float(c[0]), t), self.fy(float(c[1]), t))


class HandTracker(threading.Thread):
    """Camera + MediaPipe in a background thread so the game always renders at 60 FPS."""

    def __init__(self):
        super().__init__(daemon=True)
        self.ok, self.error = False, ""
        self.lock = threading.Lock()
        self.seq, self.lm, self.preview = 0, None, None
        self.running = True
        self.cap = self.hands = None
        if not HAVE_CV:
            self.error = "OpenCV/MediaPipe not available: " + CV_ERROR
            return
        try:
            self.hands = mp.solutions.hands.Hands(max_num_hands=1, model_complexity=1,
                                                  min_detection_confidence=0.7, min_tracking_confidence=0.6)
        except Exception as e:
            self.error = "MediaPipe hands unavailable (try: pip install \"mediapipe<0.10.20\"): " + str(e)
            return
        self.cap = self._open_camera()
        if self.cap is None:
            self.error = "No webcam found"
            return
        self.ok = True

    @staticmethod
    def _open_camera():
        for idx in (0, 1):
            for backend in ((cv2.CAP_DSHOW, None) if sys.platform.startswith("win") else (None,)):
                cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, _ = cap.read()
                if ok:
                    return cap
                cap.release()
        return None

    def run(self):
        fails = 0
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                fails += 1
                if fails > 60:
                    self.ok, self.error = False, "Webcam stopped working"
                    return
                time.sleep(0.01)
                continue
            fails = 0
            rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)   # mirror view
            rgb.flags.writeable = False
            res = self.hands.process(rgb)
            lm = None
            if res.multi_hand_landmarks:
                lm = np.array([[p.x, p.y] for p in res.multi_hand_landmarks[0].landmark])
            small = cv2.resize(rgb, (PW, PH), interpolation=cv2.INTER_AREA)
            with self.lock:
                self.lm, self.preview = lm, small
                self.seq += 1

    def latest(self):
        with self.lock:
            return self.seq, self.lm, self.preview

    def stop(self):
        self.running = False
        if self.is_alive():
            self.join(timeout=1.0)
        try:
            if self.hands:
                self.hands.close()
            if self.cap:
                self.cap.release()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Procedural audio (everything is pre-built, so playing a sound never stutters)
# --------------------------------------------------------------------------- #
SR = 44100


def _sound(mono, vol=1.0):
    mono = np.clip(mono, -1, 1) * vol
    pcm = (mono * 32767).astype(np.int16)
    chans = pygame.mixer.get_init()[2]
    arr = pcm if chans == 1 else np.ascontiguousarray(np.column_stack((pcm,) * chans))
    return pygame.sndarray.make_sound(arr)


def _sweep(f0, f1, dur, shape=2.0):
    t = np.linspace(0, dur, int(SR * dur), False)
    f = f1 + (f0 - f1) * np.exp(-t * shape / dur)
    return t, 2 * np.pi * np.cumsum(f) / SR


def _lp(x, k):
    return np.convolve(x, np.ones(k) / k, mode="same")


def _tones(freqs, step, dur):
    out = np.zeros(int(SR * (step * (len(freqs) - 1) + dur)))
    for i, f in enumerate(freqs):
        t = np.linspace(0, dur, int(SR * dur), False)
        w = (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)) * np.exp(-t * 6 / dur)
        s = int(i * step * SR)
        out[s:s + len(w)] += w
    return out / max(1e-6, np.abs(out).max())


class Sfx:
    def __init__(self):
        self.ok, self.muted, self.s, self.music = False, False, {}, None
        try:
            global SR
            SR = pygame.mixer.get_init()[0]
            rng = np.random.default_rng(3)
            fade = lambda n, a=0.004: np.minimum(1, np.arange(n) / (a * SR))

            t, ph = _sweep(1500, 280, 0.16, 5)
            laser = (np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.2 * np.sign(np.sin(ph * 0.5))) * np.exp(-t * 15)
            self.s["laser"] = _sound(laser * fade(len(t)), 0.30)

            def boom(dur, k, decay, thump_hz):
                n = int(SR * dur)
                tt = np.arange(n) / SR
                nz = rng.normal(size=n)
                body = _lp(nz, k) * 1.8 + _lp(nz, k // 4 + 1) * 0.7 + nz * 0.25 * np.exp(-tt * 40)
                w = (body + np.sin(2 * np.pi * thump_hz * tt) * 0.9) * np.exp(-tt * decay)
                return w / np.abs(w).max()

            self.s["boom"] = _sound(boom(0.5, 24, 7, 62), 0.55)
            self.s["bigboom"] = _sound(boom(1.5, 44, 3.0, 42), 0.75)
            n = int(SR * 0.05)
            self.s["tick"] = _sound(rng.normal(size=n) * np.exp(-np.arange(n) / SR * 90), 0.20)

            t, ph = _sweep(260, 55, 0.45, 3)
            hit = (np.sign(np.sin(ph)) * 0.5 + np.sin(ph)) * np.exp(-t * 6) + rng.normal(size=len(t)) * 0.4 * np.exp(-t * 18)
            self.s["hurt"] = _sound(hit / np.abs(hit).max(), 0.6)
            self.s["pickup"] = _sound(_tones([660, 880, 1320], 0.07, 0.22), 0.4)
            self.s["levelup"] = _sound(_tones([523, 659, 784, 1046], 0.09, 0.3), 0.4)
            self.s["start"] = _sound(_tones([392, 523, 659, 784], 0.08, 0.3), 0.4)
            self.s["gameover"] = _sound(_tones([440, 370, 311, 220], 0.28, 0.6), 0.5)
            t, ph = _sweep(250, 800, 0.25, 1)
            self.s["shield"] = _sound(np.sin(ph) * np.minimum(1, t * 30) * np.exp(-t * 6), 0.3)
            tt = np.arange(int(SR * 1.0)) / SR
            alarm = np.sign(np.sin(2 * np.pi * np.where(tt % 0.5 < 0.25, 440, 587) * tt)) * 0.5 * (0.6 + 0.4 * np.sin(2 * np.pi * 2 * tt))
            self.s["alarm"] = _sound(alarm, 0.25)

            L = 8
            tt = np.arange(SR * L) / SR
            lfo = 0.6 + 0.4 * np.sin(2 * np.pi * tt / 4)
            pad = (0.5 * np.sin(2 * np.pi * 55 * tt) + 0.35 * np.sin(2 * np.pi * 82.5 * tt + 1)
                   + 0.25 * np.sin(2 * np.pi * 110 * tt + 2) * lfo + 0.12 * np.sin(2 * np.pi * 165 * tt) * (1.2 - lfo))
            self.music = _sound(pad / np.abs(pad).max(), 0.20)
            pygame.mixer.set_num_channels(24)
            self.ok = True
        except Exception as e:  # no audio device etc.
            print("Audio disabled:", e)

    def play(self, name, vol=1.0):
        if self.ok and not self.muted and name in self.s:
            ch = self.s[name].play()
            if ch:
                ch.set_volume(vol)

    def start_music(self):
        if self.ok and self.music:
            self.music.play(loops=-1)

    def toggle_mute(self):
        self.muted = not self.muted
        if self.ok and self.music:
            self.music.set_volume(0.0 if self.muted else 1.0)


# --------------------------------------------------------------------------- #
# Art (all drawn in code, 3x supersampled for smooth edges)
# --------------------------------------------------------------------------- #
def _ss(w, h, fn, k=3):
    big = pygame.Surface((w * k, h * k), pygame.SRCALPHA)
    fn(big, k)
    return pygame.transform.smoothscale(big, (w, h))


def _poly(s, col, pts, k, outline=None, mirror=None):
    for flip in ((False, True) if mirror else (False,)):
        P = [(((mirror - x) if flip else x) * k, y * k) for x, y in pts]
        pygame.draw.polygon(s, col, P)
        if outline:
            pygame.draw.polygon(s, outline, P, max(1, int(k * 0.9)))


def _ell(s, col, rect, k):
    pygame.draw.ellipse(s, col, pygame.Rect(*[int(v * k) for v in rect]))


def _circ(s, col, c, r, k):
    pygame.draw.circle(s, col, (int(c[0] * k), int(c[1] * k)), int(r * k))


def sprite_player():
    def d(s, k):
        _poly(s, (60, 110, 215), [(27, 36), (3, 64), (5, 77), (28, 67)], k, (25, 55, 130), 70)
        _poly(s, (35, 70, 170), [(27, 56), (16, 76), (28, 72)], k, (25, 45, 110), 70)
        _poly(s, (0, 230, 255), [(3, 64), (5, 77), (12, 73)], k, None, 70)
        _poly(s, (228, 238, 255), [(35, 2), (43, 28), (44, 62), (35, 80), (26, 62), (27, 28)], k, (95, 125, 195))
        pygame.draw.line(s, (130, 160, 225), (35 * k, 32 * k), (35 * k, 62 * k), k)
        _ell(s, (25, 205, 255), (30, 20, 10, 24), k)
        _ell(s, (200, 252, 255), (32, 22, 3, 9), k)
        for x in (28, 37):
            pygame.draw.rect(s, (45, 55, 90), pygame.Rect(x * k, 72 * k, 5 * k, 8 * k))
    return _ss(70, 84, d)


def sprite_scout():
    def d(s, k):
        _poly(s, (150, 25, 55), [(26, 34), (4, 64), (10, 72), (27, 60)], k, (80, 10, 30), 64)
        _poly(s, (205, 50, 75), [(32, 2), (40, 30), (38, 66), (32, 74), (26, 66), (24, 30)], k, (110, 15, 40))
        _poly(s, (255, 210, 70), [(32, 12), (35, 30), (29, 30)], k)
        _ell(s, (255, 235, 130), (29, 32, 6, 12), k)
    return pygame.transform.flip(_ss(64, 78, d), False, True)


def sprite_fighter():
    def d(s, k):
        _poly(s, (88, 40, 150), [(30, 30), (4, 46), (2, 70), (16, 76), (30, 62)], k, (45, 15, 90), 84)
        _poly(s, (135, 65, 205), [(42, 4), (55, 24), (57, 62), (42, 78), (27, 62), (29, 24)], k, (70, 25, 125))
        for x in (6, 73):
            pygame.draw.rect(s, (255, 150, 60), pygame.Rect(x * k, 36 * k, 5 * k, 24 * k))
        _ell(s, (255, 90, 100), (36, 26, 12, 18), k)
        _ell(s, (255, 200, 200), (39, 28, 3, 7), k)
        pygame.draw.line(s, (200, 150, 255), (42 * k, 46 * k), (42 * k, 70 * k), k)
    return pygame.transform.flip(_ss(84, 82, d), False, True)


def sprite_drone():
    def d(s, k):
        _ell(s, (50, 135, 100), (4, 24, 76, 26), k)
        _ell(s, (90, 200, 150), (8, 22, 68, 18), k)
        _ell(s, (150, 255, 215), (26, 6, 32, 28), k)
        _ell(s, (220, 255, 240), (32, 10, 8, 10), k)
        for x in (16, 30, 42, 54, 68):
            _circ(s, (255, 230, 90), (x, 40), 2.2, k)
        pygame.draw.ellipse(s, (30, 90, 70), pygame.Rect(4 * k, 24 * k, 76 * k, 26 * k), max(1, k))
    return _ss(84, 56, d)


def sprite_boss():
    def d(s, k):
        _poly(s, (60, 52, 100), [(120, 6), (150, 30), (214, 54), (236, 100), (210, 150), (150, 138), (120, 164),
                                 (90, 138), (30, 150), (4, 100), (26, 54), (90, 30)], k, (150, 120, 225))
        _ell(s, (44, 38, 78), (12, 66, 40, 60), k)
        _ell(s, (44, 38, 78), (188, 66, 40, 60), k)
        _poly(s, (105, 88, 165), [(120, 20), (140, 44), (120, 62), (100, 44)], k, (180, 160, 240))
        _poly(s, (85, 72, 140), [(70, 60), (104, 70), (96, 110), (52, 100)], k, (170, 150, 235), 240)
        for x in (38, 66):
            pygame.draw.rect(s, (205, 85, 210), pygame.Rect(x * k, 134 * k, 10 * k, 30 * k))
            pygame.draw.rect(s, (205, 85, 210), pygame.Rect((240 - x - 10) * k, 134 * k, 10 * k, 30 * k))
        _circ(s, (255, 90, 60), (120, 92), 24, k)
        _circ(s, (255, 170, 90), (120, 92), 15, k)
        _circ(s, (255, 245, 200), (120, 92), 7, k)
        for x, y in ((36, 80), (22, 100), (50, 120), (88, 70), (88, 118)):
            _circ(s, (255, 70, 200), (x, y), 3, k)
            _circ(s, (255, 70, 200), (240 - x, y), 3, k)
    return pygame.transform.flip(_ss(240, 170, d), False, True)


def flash_version(s):
    f = s.copy()
    f.fill((120, 120, 120, 0), special_flags=pygame.BLEND_RGB_ADD)
    return f


_GLOW = {}


def glow(canvas, x, y, radius, color, intensity=1.0):
    """Additive soft glow. Radius/intensity are quantised so the surfaces are cached."""
    r = min((8, 12, 16, 24, 32, 48, 64, 96, 128), key=lambda v: abs(v - radius))
    i = max(1, min(6, int(round(intensity * 6))))
    key = (r, color, i)
    g = _GLOW.get(key)
    if g is None:
        yy, xx = np.mgrid[-r:r, -r:r] + 0.5
        f = np.clip(1 - np.sqrt(xx ** 2 + yy ** 2) / r, 0, 1) ** 2 * (i / 6)
        arr = np.clip(f[..., None] * np.array(color), 0, 255).astype(np.uint8)
        g = _GLOW[key] = pygame.surfarray.make_surface(np.ascontiguousarray(arr.swapaxes(0, 1)))
    canvas.blit(g, (int(x - r), int(y - r)), special_flags=pygame.BLEND_ADD)


def make_nebula(w, h):
    rng = np.random.default_rng(11)
    out = np.zeros((h, w, 3), float)
    layers = [((90, 40, 170), (3, 5), 0.55), ((30, 90, 190), (5, 8), 0.50),
              ((20, 150, 150), (4, 7), 0.30), ((170, 40, 110), (6, 9), 0.30)]
    for color, (cw, ch), amp in layers:
        field = rng.random((ch + 1, cw))
        field[-1] = field[0]                      # seamless vertical scrolling
        g = (field * 255).astype(np.uint8)[..., None].repeat(3, axis=2).swapaxes(0, 1)
        big = pygame.transform.smoothscale(pygame.surfarray.make_surface(np.ascontiguousarray(g)), (w, h))
        a = pygame.surfarray.array3d(big)[..., 0].T / 255.0
        a = np.clip((a - 0.42) * 2.4, 0, 1) ** 1.7
        out += a[..., None] * np.array(color) * amp
    return pygame.surfarray.make_surface(np.ascontiguousarray(np.clip(out, 0, 255).astype(np.uint8).swapaxes(0, 1)))


def make_planet(r, base, rng):
    n = r * 2
    yy, xx = np.mgrid[-r:r, -r:r] + 0.5
    d = np.sqrt(xx ** 2 + yy ** 2) / r
    nz = np.sqrt(np.clip(1 - d ** 2, 0, 1))
    light = np.clip((-0.5 * xx / r - 0.4 * yy / r + 0.75 * nz), 0, 1)
    bands = 0.88 + 0.12 * np.sin(yy / r * 11 + np.sin(xx / r * 3) * 1.2)
    col = np.array(base)[None, None, :] * (0.12 + 0.95 * light[..., None]) * bands[..., None]
    rim = (np.clip(d, 0, 1) ** 6)[..., None] * np.array((80, 140, 255)) * 0.55 * np.clip(light + 0.2, 0, 1)[..., None]
    rgb = np.clip(col + rim, 0, 255)
    alpha = np.clip((1 - d) * r * 1.2, 0, 1) * 255
    rgba = np.dstack((rgb, alpha)).astype(np.uint8)
    return pygame.image.frombuffer(rgba.tobytes(), (n, n), "RGBA").convert_alpha()


class Background:
    def __init__(self):
        self.neb = make_nebula(W, 1400)
        self.neb_y = 0.0
        rng = random.Random(5)
        self.rng = rng
        self.layers = []
        for count, (a, b), size, bright in ((70, (18, 30), 1, 110), (45, (45, 70), 2, 170), (22, (95, 140), 2, 235)):
            self.layers.append([[rng.uniform(0, W), rng.uniform(0, H), rng.uniform(a, b), rng.uniform(0, 6.28)]
                                for _ in range(count)] + [size, bright])
        self.planet = None
        self.planet_y = -400
        self.planet_x = 0
        self.respawn_planet(initial=True)

    def respawn_planet(self, initial=False):
        pal = [(190, 120, 70), (80, 140, 210), (150, 90, 170), (90, 170, 130)]
        r = self.rng.randint(70, 130)
        self.planet = make_planet(r, self.rng.choice(pal), self.rng)
        self.planet_x = self.rng.randint(80, W - 80)
        self.planet_y = self.rng.randint(80, 320) if initial else -2 * r

    def update(self, dt, speed=1.0):
        self.neb_y = (self.neb_y + 14 * dt * speed) % 1400
        self.planet_y += 9 * dt * speed
        if self.planet_y > H + self.planet.get_height():
            self.respawn_planet()
        for layer in self.layers:
            for s in layer[:-2]:
                s[1] += s[2] * dt * speed
                if s[1] > H + 4:
                    s[0], s[1] = self.rng.uniform(0, W), -4

    def draw(self, canvas, t):
        canvas.fill(BG)
        o = int(self.neb_y)
        canvas.blit(self.neb, (0, -o), special_flags=pygame.BLEND_ADD)
        canvas.blit(self.neb, (0, 1400 - o), special_flags=pygame.BLEND_ADD)
        pl = self.planet
        canvas.blit(pl, (self.planet_x - pl.get_width() // 2, int(self.planet_y) - pl.get_height() // 2))
        for layer in self.layers:
            size, bright = layer[-2], layer[-1]
            for x, y, spd, ph in layer[:-2]:
                b = int(bright * (0.72 + 0.28 * math.sin(t * 2.2 + ph)))
                c = (b, b, min(255, b + 25))
                if spd > 90:
                    pygame.draw.line(canvas, c, (x, y), (x, y - spd * 0.035), size)
                elif size == 1:
                    canvas.set_at((int(x), int(y)), c)
                else:
                    pygame.draw.circle(canvas, c, (int(x), int(y)), 1)


# --------------------------------------------------------------------------- #
# Game objects
# --------------------------------------------------------------------------- #
class Player:
    r = 15

    def __init__(self):
        self.x, self.y = W / 2, SHIP_Y[1] - 30
        self.vx = self.tilt = 0.0
        self.lives = MAX_LIVES
        self.invuln = 0.0
        self.energy = 100.0
        self.shield_on = False
        self.cool = 0.0
        self.alive = True
        self.dead_t = 0.0


class Bullet:
    r = 5

    def __init__(self, x, y, vx=0.0, vy=-760.0):
        self.x, self.y, self.vx, self.vy, self.dead = x, y, vx, vy, False


class EBullet:
    def __init__(self, x, y, vx, vy, color=(255, 110, 70), r=6):
        self.x, self.y, self.vx, self.vy, self.color, self.r, self.dead = x, y, vx, vy, color, r, False


KINDS = {
    "scout":   dict(hp=1, r=22, score=10, vy=(150, 205), amp=(30, 75), freq=(1.2, 2.2), shoot=None),
    "drone":   dict(hp=2, r=28, score=20, vy=(75, 110), amp=(60, 130), freq=(0.6, 1.1), shoot=(2.6, 4.0)),
    "fighter": dict(hp=3, r=30, score=30, vy=(95, 135), amp=(40, 100), freq=(0.8, 1.4), shoot=(1.4, 2.4)),
    "boss":    dict(hp=30, r=70, score=150, vy=(90, 90), amp=(215, 215), freq=(0.55, 0.55), shoot=(1.0, 1.0)),
}


class Enemy:
    def __init__(self, kind, level):
        k = KINDS[kind]
        self.kind, self.level = kind, level
        self.big = kind == "boss"
        self.r = k["r"]
        self.hp = self.max_hp = (30 + 6 * level) if self.big else k["hp"]
        self.score = k["score"] + (level * 20 if self.big else 0)
        speed = 1 + 0.05 * (level - 1)
        self.vy = random.uniform(*k["vy"]) * (1 if self.big else speed)
        self.x0 = CX - 40 if self.big else random.uniform(60, W - 60)   # boss stays left of the camera panel
        self.x, self.y = self.x0, -90 if self.big else -40
        self.amp = k["amp"][0] if self.big else min(random.uniform(*k["amp"]), self.x0 - 45, W - 45 - self.x0)
        self.freq, self.phase, self.t = random.uniform(*k["freq"]), random.uniform(0, 6.28), 0.0
        self.shoot = k["shoot"]
        self.fire_t = random.uniform(0.6, 1.6) if self.shoot else 99
        self.flash, self.dead, self.pat, self.entered = 0.0, False, 0, False

    def hit_test(self, x, y, r):
        if self.big:
            return ((x - self.x) / (105 + r)) ** 2 + ((y - self.y) / (62 + r)) ** 2 < 1
        return math.hypot(x - self.x, y - self.y) < self.r + r


class Pickup:
    r = 16

    def __init__(self, x, y):
        self.x, self.y, self.t, self.dead = x, y, 0.0, False


class Spark:
    def __init__(self, x, y, color, speed=(60, 320), life=(0.35, 0.9)):
        a, s = random.uniform(0, 6.283), random.uniform(*speed)
        self.x, self.y, self.vx, self.vy = x, y, math.cos(a) * s, math.sin(a) * s
        self.max = self.life = random.uniform(*life)
        mixw = 0.55 if random.random() < 0.4 else 0.0
        self.color = tuple(int(mixw * 255 + (1 - mixw) * c) for c in color)

    def update(self, dt):
        self.life -= dt
        d = 0.08 ** dt
        self.vx *= d
        self.vy = self.vy * d + 40 * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        return self.life > 0

    def draw(self, canvas):
        a = max(0.0, self.life / self.max)
        c = tuple(int(v * a) for v in self.color)
        pygame.draw.line(canvas, c, (self.x, self.y), (self.x - self.vx * 0.04, self.y - self.vy * 0.04), 2 if a > 0.5 else 1)


class Ring:
    def __init__(self, x, y, max_r, life, color):
        self.x, self.y, self.max_r, self.max, self.life, self.color = x, y, max_r, life, life, color

    def update(self, dt):
        self.life -= dt
        return self.life > 0

    def draw(self, canvas):
        p = 1 - self.life / self.max
        c = tuple(int(v * (1 - p)) for v in self.color)
        pygame.draw.circle(canvas, c, (int(self.x), int(self.y)), max(2, int(self.max_r * (0.15 + 0.85 * p))), 3)


class Flash:
    def __init__(self, x, y, radius, life, color=(255, 190, 110)):
        self.x, self.y, self.radius, self.max, self.life, self.color = x, y, radius, life, life, color

    def update(self, dt):
        self.life -= dt
        return self.life > 0

    def draw(self, canvas):
        p = self.life / self.max
        glow(canvas, self.x, self.y, self.radius * (0.6 + 0.4 * p), self.color, p)


# --------------------------------------------------------------------------- #
# The game
# --------------------------------------------------------------------------- #
class Game:
    def __init__(self, screen, tracker):
        self.screen, self.tracker = screen, tracker
        self.canvas = pygame.Surface((W, H))
        self.clock = pygame.time.Clock()
        names = "segoeui,arial,helvetica,dejavusans"
        self.f = {"s": pygame.font.SysFont(names, 15, bold=True), "m": pygame.font.SysFont(names, 21, bold=True),
                  "l": pygame.font.SysFont(names, 34, bold=True), "xl": pygame.font.SysFont(names, 72, bold=True)}
        self.bg = Background()
        self.sfx = Sfx()
        self.sp = {"player": sprite_player(), "scout": sprite_scout(), "fighter": sprite_fighter(),
                   "drone": sprite_drone(), "boss": sprite_boss()}
        self.sp_flash = {k: flash_version(v) for k, v in self.sp.items() if k != "player"}
        self.life_icon = pygame.transform.smoothscale(self.sp["player"], (26, 31))
        self.shield_img = self._make_shield()
        self.gesture = GestureEngine()
        self.last_seq, self.preview_surf = -1, None
        self.hiscore = self._load_hs()
        self.state, self.paused, self.t = "TITLE", False, 0.0
        self.hold, self.lock_until = 0.0, 0.0
        self.tx, self.ty = W / 2, SHIP_Y[1] - 30
        self.in_fire = self.in_shield = self.in_open = False
        self.shake = 0.0
        self.reset()

    # -- setup ---------------------------------------------------------------
    @staticmethod
    def _make_shield():
        k = 3
        s = pygame.Surface((110 * k, 110 * k), pygame.SRCALPHA)
        pygame.draw.circle(s, (70, 170, 255, 45), (55 * k, 55 * k), 50 * k)
        pygame.draw.circle(s, (150, 225, 255, 230), (55 * k, 55 * k), 50 * k, 3 * k)
        pygame.draw.circle(s, (110, 200, 255, 110), (55 * k, 55 * k), 44 * k, 2 * k)
        return pygame.transform.smoothscale(s, (110, 110))

    def _load_hs(self):
        try:
            with open(HS_FILE) as fh:
                return int(fh.read().strip())
        except Exception:
            return 0

    def _save_hs(self):
        try:
            with open(HS_FILE, "w") as fh:
                fh.write(str(self.hiscore))
        except Exception:
            pass

    def reset(self):
        self.player = Player()
        self.bullets, self.ebullets, self.enemies, self.pickups = [], [], [], []
        self.sparks, self.rings, self.flashes, self.texts, self.pending = [], [], [], [], []
        self.score, self.level = 0, 1
        self.spawn_t, self.boss_t, self.boss = 1.0, 28.0, None
        self.banner = None
        self.shake = 0.0

    # -- helpers ---------------------------------------------------------------
    def say(self, text, color=WHITE, secs=1.8):
        self.banner = [text, color, secs, secs]

    def pop_text(self, x, y, text, color):
        self.texts.append([x, y, text, color, 1.1])

    def explode(self, x, y, scale=1.0, colors=((255, 150, 60), (255, 220, 100), (255, 90, 60))):
        self.flashes.append(Flash(x, y, 55 * scale, 0.28))
        self.rings.append(Ring(x, y, 62 * scale, 0.45, colors[0]))
        for _ in range(int(14 * scale) + 6):
            self.sparks.append(Spark(x, y, random.choice(colors), (60, 150 + 120 * scale)))

    # -- input -------------------------------------------------------------------
    def read_input(self, now):
        keys, mouse = pygame.key.get_pressed(), pygame.mouse.get_pressed()
        if self.tracker.ok:
            seq, lm, prev = self.tracker.latest()
            if seq != self.last_seq:
                self.last_seq = seq
                if lm is not None:
                    self.gesture.feed(lm, now)
                self.preview_surf = self._make_preview(prev, lm)
            self.gesture.tick(now)
            g = self.gesture
            if g.present:
                self.in_fire, self.in_shield, self.in_open = g.gesture == "PINCH", g.gesture == "FIST", g.gesture == "OPEN"
                nx = clamp((g.pos[0] - CAM_X[0]) / (CAM_X[1] - CAM_X[0]), 0, 1)
                ny = clamp((g.pos[1] - CAM_Y[0]) / (CAM_Y[1] - CAM_Y[0]), 0, 1)
                self.tx = nx * W
                self.ty = SHIP_Y[0] + ny * (SHIP_Y[1] - SHIP_Y[0])
            else:
                self.in_fire = self.in_shield = self.in_open = False
        else:
            mx, my = pygame.mouse.get_pos()
            self.tx, self.ty = clamp(mx, 0, W), clamp(my, SHIP_Y[0], SHIP_Y[1])
            self.in_fire, self.in_shield, self.in_open = bool(mouse[0]), bool(mouse[2]), False
        if keys[pygame.K_SPACE]:
            self.in_fire = True

    def _make_preview(self, rgb, lm):
        if rgb is None:
            return None
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.swapaxes(0, 1)))
        if lm is not None:
            pts = [(int(x * PW), int(y * PH)) for x, y in lm]
            for a, b in HAND_LINES:
                pygame.draw.line(surf, (40, 220, 70), pts[a], pts[b], 2)
            for p in pts:
                pygame.draw.circle(surf, (220, 30, 40), p, 3)
            for k in (4, 8):
                pygame.draw.circle(surf, (255, 160, 30), pts[k], 8, 2)
        return surf

    # -- update ------------------------------------------------------------------
    def update(self, dt, now):
        self.t += dt
        self.shake = max(0.0, self.shake - dt * 1.6)
        if self.paused:
            return
        speed = 1.0 + 0.04 * self.level if self.state == "PLAYING" else 1.0
        self.bg.update(dt, speed)

        if self.state == "PLAYING":
            self.update_play(dt, now)
        else:
            self.hold = (min(1.0, self.hold + dt / HOLD_SECS) if self.in_open and now >= self.lock_until
                         else max(0.0, self.hold - dt * 2))
            if self.hold >= 1.0:
                self.start_game()
            if self.state == "GAMEOVER":
                self.update_effects(dt)

    def start_game(self):
        self.reset()
        self.state, self.hold = "PLAYING", 0.0
        self.sfx.play("start")

    def update_effects(self, dt):
        self.sparks = [s for s in self.sparks if s.update(dt)]
        self.rings = [r for r in self.rings if r.update(dt)]
        self.flashes = [f for f in self.flashes if f.update(dt)]
        for t in self.texts:
            t[1] -= 38 * dt
            t[4] -= dt
        self.texts = [t for t in self.texts if t[4] > 0]
        if self.banner:
            self.banner[2] -= dt
            if self.banner[2] <= 0:
                self.banner = None

    def update_play(self, dt, now):
        p = self.player
        self.update_effects(dt)
        for item in list(self.pending):                       # delayed boss explosions
            item[0] -= dt
            if item[0] <= 0:
                self.explode(item[1], item[2], item[3])
                self.sfx.play("boom", 0.7)
                self.pending.remove(item)

        if p.alive:
            ox = p.x
            k = 1 - math.exp(-13 * dt)                         # exponential smoothing = frame-rate independent
            p.x += (self.tx - p.x) * k
            p.y += (self.ty - p.y) * k
            p.vx = (p.x - ox) / max(dt, 1e-3)
            p.tilt += (clamp(p.vx / 45, -22, 22) - p.tilt) * (1 - math.exp(-12 * dt))
            p.invuln = max(0.0, p.invuln - dt)

            want = self.in_shield
            if p.shield_on and (not want or p.energy <= 0):
                p.shield_on = False
            elif not p.shield_on and want and p.energy >= 25:
                p.shield_on = True
                self.sfx.play("shield")
            p.energy = max(0.0, p.energy - 35 * dt) if p.shield_on else min(100.0, p.energy + 16 * dt)

            p.cool -= dt
            if self.in_fire and not p.shield_on and p.cool <= 0:
                self.fire()
                p.cool = 0.17
        else:
            p.dead_t -= dt
            if p.dead_t <= 0:
                self.end_game()
                return

        # level & spawning
        lvl = min(12, 1 + self.score // 150)
        if lvl > self.level and p.alive:
            self.level = lvl
            self.say(f"LEVEL {lvl}", YELLOW, 1.6)
            self.sfx.play("levelup")
        self.spawn_t -= dt
        if self.spawn_t <= 0:
            self.spawn_enemy()
            base = max(0.38, 1.25 - 0.07 * self.level) * (1.7 if self.boss else 1.0)
            self.spawn_t = base * random.uniform(0.8, 1.2)
        self.boss_t -= dt
        if not self.boss and self.boss_t <= 0:
            self.spawn_boss()

        # move things
        for b in self.bullets:
            b.x += b.vx * dt
            b.y += b.vy * dt
            b.dead = b.dead or b.y < -30
        for b in self.ebullets:
            b.x += b.vx * dt
            b.y += b.vy * dt
            b.dead = b.dead or b.y > H + 30 or b.y < -60 or b.x < -40 or b.x > W + 40
        for e in self.enemies:
            self.update_enemy(e, dt)
        for pk in self.pickups:
            pk.t += dt
            pk.y += 85 * dt
            pk.dead = pk.dead or pk.y > H + 30

        if p.alive:
            self.collide(p)
        self.bullets = [b for b in self.bullets if not b.dead]
        self.ebullets = [b for b in self.ebullets if not b.dead]
        self.enemies = [e for e in self.enemies if not e.dead and e.y < H + 80]
        self.pickups = [k for k in self.pickups if not k.dead]
        if self.boss and self.boss.dead:
            self.boss = None

    def fire(self):
        p = self.player
        offs = [0] if self.level < 3 else [-9, 9] if self.level < 7 else [-14, 0, 14]
        for o in offs:
            self.bullets.append(Bullet(p.x + o, p.y - 30))
        self.flashes.append(Flash(p.x, p.y - 32, 20, 0.08, (120, 255, 200)))
        self.sfx.play("laser")

    def spawn_enemy(self):
        lv = self.level
        kinds, weights = (("scout", "drone"), (0.7, 0.3)) if lv < 2 else \
                         (("scout", "drone", "fighter"), (0.5, 0.25, 0.25)) if lv < 4 else \
                         (("scout", "drone", "fighter"), (0.35, 0.2, 0.45))
        self.enemies.append(Enemy(random.choices(kinds, weights)[0], lv))

    def spawn_boss(self):
        self.boss = Enemy("boss", self.level)
        self.enemies.append(self.boss)
        self.say("WARNING - BIG ENEMY INCOMING!", RED, 2.4)
        self.sfx.play("alarm")

    def update_enemy(self, e, dt):
        e.t += dt
        e.flash = max(0.0, e.flash - dt)
        if e.big:
            if not e.entered:
                e.y += e.vy * dt
                e.entered = e.y >= 115
            e.x = e.x0 + math.sin(e.t * e.freq) * e.amp
        else:
            e.y += e.vy * dt
            e.x = e.x0 + math.sin(e.t * e.freq + e.phase) * e.amp
        if not e.shoot or e.y < 10 or e.y > H - 150 or (e.big and not e.entered):
            return
        if e.kind == "drone" and self.level < 3:
            return
        e.fire_t -= dt
        if e.fire_t > 0 or len(self.ebullets) > 70 or not self.player.alive:
            return
        sp = min(380, 250 + 8 * self.level)
        if e.big:
            self.boss_pattern(e, sp)
            e.fire_t = max(0.7, 1.35 - 0.05 * self.level)
        else:
            self.aimed_shot(e.x, e.y + 20, sp, 0.07, (255, 110, 70))
            e.fire_t = random.uniform(*e.shoot) / (1 + 0.04 * self.level)

    def aimed_shot(self, x, y, speed, jitter=0.0, color=(255, 110, 70), spread=0.0, r=6):
        p = self.player
        a = math.atan2(p.y - y, p.x - x) + random.uniform(-jitter, jitter) + spread
        self.ebullets.append(EBullet(x, y, math.cos(a) * speed, math.sin(a) * speed, color, r))

    def boss_pattern(self, e, sp):
        pat = e.pat % 3
        e.pat += 1
        col = (255, 80, 220)
        if pat == 0:
            for s in (-0.28, 0, 0.28):
                self.aimed_shot(e.x, e.y + 60, sp, 0, col, s, 7)
        elif pat == 1:
            for i in range(7):
                a = math.pi / 2 + (i - 3) * 0.3
                self.ebullets.append(EBullet(e.x, e.y + 60, math.cos(a) * sp * 0.85, math.sin(a) * sp * 0.85, col, 7))
        else:
            for i in range(11):
                a = math.radians(15 + i * 15)
                self.ebullets.append(EBullet(e.x, e.y + 50, math.cos(a) * sp * 0.8, math.sin(a) * sp * 0.8, (255, 150, 90), 7))
        self.shake = max(self.shake, 0.12)

    # -- collisions -----------------------------------------------------------------
    def collide(self, p):
        for b in self.bullets:
            for e in self.enemies:
                if not e.dead and not b.dead and e.hit_test(b.x, b.y, b.r):
                    b.dead = True
                    e.hp -= 1
                    e.flash = 0.07
                    for _ in range(3):
                        self.sparks.append(Spark(b.x, b.y, (255, 230, 160), (60, 200), (0.2, 0.4)))
                    self.sfx.play("tick")
                    if e.hp <= 0:
                        self.kill(e)
        sr = 46
        for b in self.ebullets:
            if p.shield_on and math.hypot(b.x - p.x, b.y - p.y) < sr + b.r:
                b.dead = True
                for _ in range(4):
                    self.sparks.append(Spark(b.x, b.y, (120, 200, 255), (60, 200), (0.2, 0.4)))
            elif not b.dead and math.hypot(b.x - p.x, b.y - p.y) < p.r + b.r:
                b.dead = True
                self.hurt()
        for e in self.enemies:
            if e.dead:
                continue
            if p.shield_on and e.hit_test(p.x, p.y, sr):
                if e.big:
                    p.energy = max(0.0, p.energy - 60 * (1 / FPS))
                else:
                    self.kill(e, score_mult=0.5)
            elif e.hit_test(p.x, p.y, p.r) and p.invuln <= 0:
                if self.hurt() and not e.big:
                    self.kill(e, score_mult=0)
        for k in self.pickups:
            if not k.dead and math.hypot(k.x - p.x, k.y - p.y) < k.r + 26:
                k.dead = True
                self.sfx.play("pickup")
                if p.lives < MAX_LIVES:
                    p.lives += 1
                    self.pop_text(k.x, k.y, "+1 LIFE", GREEN)
                else:
                    self.score += 50
                    self.pop_text(k.x, k.y, "+50", YELLOW)

    def kill(self, e, score_mult=1.0):
        if e.dead:
            return
        e.dead = True
        pts = int(e.score * score_mult)
        self.score += pts
        if e.big:
            self.explode(e.x, e.y, 2.2)
            for i in range(6):
                self.pending.append([0.12 * (i + 1), e.x + random.uniform(-90, 90), e.y + random.uniform(-45, 45), 1.2])
            self.sfx.play("bigboom")
            self.shake = 0.9
            self.boss_t = 30.0
            self.pickups.append(Pickup(e.x, e.y))
            self.say(f"BIG ENEMY DESTROYED  +{pts}", GREEN, 2.2)
            for b in self.ebullets:
                b.dead = True
        else:
            self.explode(e.x, e.y, 1.0 if e.kind != "fighter" else 1.3)
            self.sfx.play("boom", 0.8)
            if score_mult and random.random() < (0.07 if e.kind == "fighter" else 0.03):
                self.pickups.append(Pickup(e.x, e.y))
        if pts:
            self.pop_text(e.x, e.y - 20, f"+{pts}", YELLOW)

    def hurt(self):
        p = self.player
        if p.invuln > 0 or p.shield_on or not p.alive:
            return False
        p.lives -= 1
        p.invuln = 2.2
        self.shake = 0.7
        self.explode(p.x, p.y, 0.9, ((120, 200, 255), (255, 255, 255), (80, 160, 255)))
        if p.lives <= 0:
            p.alive = False
            p.dead_t = 1.5
            self.explode(p.x, p.y, 2.0)
            self.sfx.play("bigboom")
            self.sfx.play("gameover")
        else:
            self.sfx.play("hurt")
        return True

    def end_game(self):
        self.state = "GAMEOVER"
        self.enemies.clear()
        self.ebullets.clear()
        self.bullets.clear()
        self.pickups.clear()
        self.boss = None
        self.hold, self.lock_until = 0.0, time.perf_counter() + 1.5
        if self.score > self.hiscore:
            self.hiscore = self.score
            self._save_hs()

    # -- drawing ---------------------------------------------------------------------
    def text(self, surf, font, txt, color, pos, anchor="topleft", alpha=255):
        img = font.render(txt, True, color)
        sh = font.render(txt, True, (0, 0, 0))
        if alpha < 255:
            img.set_alpha(alpha)
            sh.set_alpha(alpha // 2)
        r = img.get_rect(**{anchor: pos})
        surf.blit(sh, r.move(2, 2))
        surf.blit(img, r)
        return r

    def draw_world(self):
        c = self.canvas
        self.bg.draw(c, self.t)
        for k in self.pickups:
            pulse = 0.7 + 0.3 * math.sin(k.t * 6)
            glow(c, k.x, k.y, 36, (60, 255, 120), pulse)
            pygame.draw.circle(c, (180, 255, 210), (int(k.x), int(k.y)), 13, 2)
            pygame.draw.rect(c, WHITE, (k.x - 2, k.y - 8, 4, 16))
            pygame.draw.rect(c, WHITE, (k.x - 8, k.y - 2, 16, 4))
        for e in self.enemies:
            img = (self.sp_flash if e.flash > 0 else self.sp)[e.kind]
            if e.big:
                glow(c, e.x, e.y + 4, 40 + 6 * math.sin(self.t * 5), (255, 90, 50), 0.7)
            c.blit(img, img.get_rect(center=(e.x, e.y)))
        for b in self.bullets:
            glow(c, b.x, b.y, 16, (80, 255, 190), 0.9)
            pygame.draw.line(c, (150, 255, 210), (b.x, b.y - 13), (b.x, b.y + 11), 4)
            pygame.draw.line(c, WHITE, (b.x, b.y - 11), (b.x, b.y + 9), 2)
        for b in self.ebullets:
            glow(c, b.x, b.y, 22, b.color, 0.9)
            pygame.draw.circle(c, b.color, (int(b.x), int(b.y)), b.r)
            pygame.draw.circle(c, WHITE, (int(b.x), int(b.y)), max(2, b.r - 3))
        if self.state != "TITLE":
            self.draw_player()
        for r in self.rings:
            r.draw(c)
        for f in self.flashes:
            f.draw(c)
        for s in self.sparks:
            s.draw(c)

    def draw_player(self):
        p, c = self.player, self.canvas
        if not p.alive:
            return
        fl = 0.8 + 0.2 * math.sin(self.t * 55) + random.uniform(-0.07, 0.07)
        for dx in (-4.5, 4.5):
            ex, ey = p.x + dx, p.y + 37
            glow(c, ex, ey + 8, 26, (255, 140, 40), 0.7 * fl)
            pygame.draw.polygon(c, (255, 170, 60), [(ex - 3.5, ey), (ex + 3.5, ey), (ex, ey + 20 * fl)])
            pygame.draw.polygon(c, (255, 250, 210), [(ex - 1.8, ey), (ex + 1.8, ey), (ex, ey + 11 * fl)])
        img = pygame.transform.rotozoom(self.sp["player"], -p.tilt, 1.0)
        if p.invuln > 0:
            img.set_alpha(110 if int(p.invuln * 12) % 2 == 0 else 230)
        c.blit(img, img.get_rect(center=(p.x, p.y)))
        if p.shield_on:
            pulse = 1.0 + 0.04 * math.sin(self.t * 14)
            sh = pygame.transform.smoothscale(self.shield_img, (int(110 * pulse), int(110 * pulse)))
            c.blit(sh, sh.get_rect(center=(p.x, p.y)))
            glow(c, p.x, p.y, 64, (60, 140, 255), 0.35)

    def hold_ring(self, cx, cy, r, progress):
        pygame.draw.circle(self.screen, (40, 60, 95), (cx, cy), r, 5)
        if progress > 0:
            rect = pygame.Rect(cx - r, cy - r, 2 * r, 2 * r)
            pygame.draw.arc(self.screen, (90, 255, 180), rect, math.pi / 2 - progress * 2 * math.pi, math.pi / 2, 7)

    def draw_hud(self):
        s, p = self.screen, self.player
        self.text(s, self.f["l"], f"SCORE {self.score:06d}", WHITE, (22, 14))
        self.text(s, self.f["s"], f"HIGH {self.hiscore:06d}", (170, 190, 230), (24, 52))
        self.text(s, self.f["m"], f"LEVEL {self.level}", YELLOW, (24, 74))
        for i in range(MAX_LIVES):
            icon = self.life_icon.copy()
            if i >= p.lives:
                icon.set_alpha(55)
            s.blit(icon, (24 + i * 34, 106))
        # shield energy
        self.text(s, self.f["s"], "SHIELD  (FIST)", (150, 200, 255), (24, H - 50))
        pygame.draw.rect(s, (30, 45, 80), (24, H - 28, 170, 11), border_radius=5)
        w = int(170 * p.energy / 100)
        if w > 0:
            pygame.draw.rect(s, (90, 190, 255) if p.energy >= 25 else (255, 120, 90), (24, H - 28, w, 11), border_radius=5)
        # boss bar
        if self.boss and not self.boss.dead and self.boss.entered:
            bw = 340
            x0 = 340
            self.text(s, self.f["s"], "BIG ENEMY", (255, 140, 200), (x0, 14))
            pygame.draw.rect(s, (60, 20, 50), (x0, 36, bw, 12), border_radius=6)
            pygame.draw.rect(s, (255, 70, 180), (x0, 36, int(bw * max(0, self.boss.hp) / self.boss.max_hp), 12), border_radius=6)
        if self.banner:
            txt, col, left, total = self.banner
            a = int(255 * min(1.0, left / 0.4, (total - left) / 0.2 + 0.2))
            self.text(s, self.f["l"], txt, col, (CX, 190), "center", a)
        for x, y, txt, col, life in self.texts:
            self.text(s, self.f["s"], txt, col, (x, y), "center", int(255 * min(1, life * 2)))

    def draw_hand_panel(self):
        s = self.screen
        x0, y0 = W - PW - 16, 14
        panel = pygame.Surface((PW + 12, PH + 118), pygame.SRCALPHA)
        pygame.draw.rect(panel, (8, 12, 28, 150), panel.get_rect(), border_radius=12)
        s.blit(panel, (x0 - 6, y0 - 6))
        g = self.gesture
        if not self.tracker.ok:
            self.text(s, self.f["m"], "MOUSE MODE", YELLOW, (x0 + PW // 2, y0 + 40), "center")
            self.text(s, self.f["s"], "left click = FIRE", WHITE, (x0 + PW // 2, y0 + 80), "center")
            self.text(s, self.f["s"], "right click = SHIELD", WHITE, (x0 + PW // 2, y0 + 102), "center")
            self.text(s, self.f["s"], (self.tracker.error[:34] or "no camera"), (255, 130, 120), (x0 + PW // 2, y0 + 140), "center")
            return
        if self.preview_surf is not None:
            self.preview_surf.set_alpha(225)
            s.blit(self.preview_surf, (x0, y0))
        pygame.draw.rect(s, (70, 255, 150) if g.present else (120, 120, 140), (x0, y0, PW, PH), 2, border_radius=4)
        label = {"PINCH": "PINCH - FIRE", "FIST": "FIST - SHIELD", "OPEN": "OPEN PALM - MOVE",
                 "POINT": "POINT - MOVE", "NONE": "SHOW YOUR HAND"}[g.gesture if g.present else "NONE"]
        self.text(s, self.f["m"], label, (120, 255, 190) if g.present else (255, 190, 120), (x0 + PW // 2, y0 + PH + 18), "center")
        # sign chips
        chips = [("PINCH", "FIRE"), ("OPEN", "MOVE"), ("FIST", "SHIELD")]
        cw = (PW - 12) // 3
        for i, (name, what) in enumerate(chips):
            rect = pygame.Rect(x0 + i * (cw + 6), y0 + PH + 38, cw, 46)
            active = g.present and (g.gesture == name or (name == "OPEN" and g.gesture == "POINT"))
            pygame.draw.rect(s, (30, 120, 90) if active else (22, 30, 56), rect, border_radius=8)
            pygame.draw.rect(s, (110, 255, 190) if active else (60, 75, 115), rect, 2, border_radius=8)
            self.draw_sign_icon(name, rect.centerx, rect.y + 15, active)
            self.text(s, self.f["s"], what, WHITE if active else (160, 175, 210), (rect.centerx, rect.bottom - 11), "center")
        # finger dots T I M R P
        for i, (lab, on) in enumerate(zip("TIMRP", g.fingers if g.present else [False] * 5)):
            cx = x0 + 38 + i * 45
            pygame.draw.circle(s, (110, 255, 190) if on else (45, 55, 85), (cx, y0 + PH + 100), 7)
            self.text(s, self.f["s"], lab, (170, 185, 215), (cx + 12, y0 + PH + 99), "midleft")

    def draw_sign_icon(self, name, cx, cy, active):
        s, col = self.screen, (255, 255, 255) if active else (150, 165, 205)
        if name == "PINCH":
            pygame.draw.circle(s, col, (cx - 5, cy + 2), 5, 2)
            pygame.draw.circle(s, col, (cx + 5, cy - 2), 5, 2)
        elif name == "OPEN":
            for i in range(-2, 3):
                pygame.draw.line(s, col, (cx + i * 4, cy + 8), (cx + i * 6, cy - 8), 2)
        else:
            pygame.draw.rect(s, col, (cx - 8, cy - 7, 16, 15), border_radius=5)

    def draw_title(self, now):
        s = self.screen
        self.text(s, self.f["xl"], "STAR DEFENDER", (160, 235, 255), (CX, 120), "center")
        self.text(s, self.f["m"], "gesture-controlled space defense", (170, 190, 235), (CX, 172), "center")
        img = self.sp["player"]
        bob = math.sin(self.t * 2) * 8
        s.blit(img, img.get_rect(center=(CX, 285 + bob)))
        lines = [("PINCH  (thumb + index)", "FIRE your lasers"), ("OPEN PALM / POINT", "MOVE your ship"),
                 ("FIST", "SHIELD (uses energy)"), ("3 LIVES", "destroy ships, beat the BIG ones!")]
        for i, (a, b) in enumerate(lines):
            y = 365 + i * 34
            self.text(s, self.f["m"], a, YELLOW, (CX - 20, y), "midright")
            self.text(s, self.f["m"], b, WHITE, (CX + 10, y), "midleft")
        self.start_prompt(now, "START", 590)

    def start_prompt(self, now, verb, y):
        self.hold_ring(CX, y, 34, self.hold)
        waiting = now < self.lock_until
        self.text(self.screen, self.f["m"],
                  f"Hold OPEN PALM for 1 second to {verb}" if not waiting else "...", (120, 255, 190), (CX, y + 56), "center")
        self.text(self.screen, self.f["s"], "or press ENTER", (150, 165, 205), (CX, y + 82), "center")

    def draw_gameover(self, now):
        ov = pygame.Surface((W, H), pygame.SRCALPHA)
        ov.fill((0, 0, 10, 150))
        self.screen.blit(ov, (0, 0))
        s = self.screen
        self.text(s, self.f["xl"], "GAME OVER", RED, (CX, 190), "center")
        self.text(s, self.f["l"], f"Score {self.score}", WHITE, (CX, 268), "center")
        new = self.score >= self.hiscore and self.score > 0
        self.text(s, self.f["m"], "NEW HIGH SCORE!" if new else f"High score {self.hiscore}",
                  YELLOW, (CX, 312), "center")
        self.start_prompt(now, "PLAY AGAIN", 430)

    def draw(self, now):
        self.draw_world()
        sx = sy = 0
        if self.shake > 0:
            m = self.shake * 14
            sx, sy = int(random.uniform(-m, m)), int(random.uniform(-m, m))
            self.screen.fill(BG)
        self.screen.blit(self.canvas, (sx, sy))
        if self.state == "TITLE":
            self.draw_title(now)
        else:
            self.draw_hud()
            if self.state == "GAMEOVER":
                self.draw_gameover(now)
        self.draw_hand_panel()
        if self.paused:
            self.text(self.screen, self.f["xl"], "PAUSED", WHITE, (CX, H // 2), "center")
        self.text(self.screen, self.f["s"], f"{self.clock.get_fps():3.0f} FPS", (110, 125, 165), (W - 14, H - 14), "bottomright")

    # -- main loop ----------------------------------------------------------------------
    def run(self):
        self.sfx.start_music()
        while True:
            dt = min(0.033, self.clock.tick(FPS) / 1000.0)
            now = time.perf_counter()
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    return
                if e.type == pygame.KEYDOWN:
                    if e.key in (pygame.K_q, pygame.K_ESCAPE):
                        return
                    if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_r) and self.state != "PLAYING":
                        self.start_game()
                    elif e.key == pygame.K_p and self.state == "PLAYING":
                        self.paused = not self.paused
                    elif e.key == pygame.K_m:
                        self.sfx.toggle_mute()
                    elif e.key == pygame.K_f:
                        pygame.display.toggle_fullscreen()
            self.read_input(now)
            self.update(dt, now)
            self.draw(now)
            pygame.display.flip()


def main():
    try:
        pygame.mixer.pre_init(44100, -16, 2, 512)
    except Exception:
        pass
    pygame.init()
    try:
        pygame.mixer.init(44100, -16, 2, 512)
    except Exception as e:
        print("Audio unavailable:", e)
    screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
    pygame.display.set_caption("Star Defender - Gesture Laser Defense")
    tracker = HandTracker()
    if tracker.ok:
        tracker.start()
    else:
        print("Camera/hand tracking is off:", tracker.error, "-> using mouse controls")
    try:
        Game(screen, tracker).run()
    finally:
        tracker.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
