# AIR MOUSE PRO - single standalone file (air_mouse_v2 has been merged in; no other file needed)
#
# Install:  pip install opencv-python "mediapipe<0.10.20" pyautogui numpy sounddevice
#           pip install SpeechRecognition     (for the "open chrome" voice command; needs internet)
#           (sounddevice is optional - only needed for clap-by-sound and voice)
# Run:      python air_mouse_pro.py              (real control)
#           python air_mouse_pro.py --dry-run    (practice: nothing is opened, no sleep, mouse untouched)
#
# HAND CONTROLS
#   Move your hand ............ the cursor follows
#   Thumb + INDEX tap ......... left click (hold + move = drag, two taps = double click)
#   Thumb + MIDDLE tap ........ right click
#   Thumb + RING (hold) ....... scroll: move your hand up / down (further = faster)
#   FIST ...................... freeze the cursor (rest)
#   Optional  --extras :  two-hand pinch + spread = zoom,  open-palm swipe = browser back / forward
#
# PRO EXTRAS
#   CLAP once  ........ opens Google Chrome   (clap with your HANDS in front of the camera, or clap SOUNDS)
#   CLAP again ........ puts the computer to SLEEP after a 3-second warning (clap again or press C to cancel)
#   BOTH FISTS 1 sec / THUMB+PINKY 1 sec / key O ... opens / closes the real on-screen keyboard
#   Key 1 = test clap
#   VOICE: say "open chrome"  ->  opens Chrome.   WAVE one open hand left-right  ->  minimizes all windows.
#
# Notes
#   * --clap-mode hands | sound | both (default).  --clap-sensitivity 1.5 / 0.7 if the mic is too deaf / jumpy.
#   * The second clap must come within --clap-window seconds (default 60) of the first.
#   * Windows: if hibernation is enabled, "sleep" may hibernate. For true sleep run once as admin: powercfg -h off
#   * Keys in the window: Q/Esc quit, P pause, O keyboard, C cancel sleep, 1 test clap, D practice mode.

import argparse
import collections
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser

import cv2
import numpy as np

try:
    import mediapipe as mp
except Exception as e:  # pragma: no cover
    print("MediaPipe is missing:", e)
    sys.exit(1)

try:
    import sounddevice as sd
except Exception:  # the mouse part still works without a microphone library
    sd = None

try:
    import speech_recognition as sr
except Exception:  # voice command is optional
    sr = None


# --------------------------------------------------------------------------- #
# Tunables
# --------------------------------------------------------------------------- #
PINCH_ON, PINCH_OFF = 0.30, 0.50     # thumb-to-finger gap / palm length (two values = no flicker)
DEAD_PX = 14                         # tiny dead-zone so a click never becomes an accidental drag
LATCH_S = 0.12                       # clicks land where the cursor was this long before the pinch
GLIDE = 28.0                         # how quickly the real cursor glides to its target (higher = snappier)
HOLD_KB = 1.0                        # seconds of pinky pinch to toggle the keyboard
ZOOM_ON = 0.38
HAND_LINES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def clamp(v, a, b):
    return a if v < a else b if v > b else v


class OneEuro:
    """Calm when your hand rests, quick when it moves."""

    def __init__(self, min_cutoff=1.5, beta=8.0, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.x = self.t = None
        self.dx = 0.0

    @staticmethod
    def _a(cut, dt):
        return 1.0 / (1.0 + (1.0 / (2 * math.pi * cut)) / dt)

    def __call__(self, x, t):
        if self.x is None or t - self.t > 0.5:
            self.x, self.t, self.dx = x, t, 0.0
            return x
        dt = max(1e-3, t - self.t)
        self.t = t
        self.dx += self._a(self.dc, dt) * ((x - self.x) / dt - self.dx)
        self.x += self._a(self.mc + self.beta * abs(self.dx), dt) * (x - self.x)
        return self.x


# --------------------------------------------------------------------------- #
# Hand analysis (deliberately tiny: pinch gaps + fist)
# --------------------------------------------------------------------------- #
class Hand:
    def __init__(self, lm, label="Right"):
        self.lm, self.label = lm, label


def analyze(lm):
    def d(a, b):
        return float(np.hypot(lm[a][0] - lm[b][0], lm[a][1] - lm[b][1]))

    palm = max(1e-4, d(0, 9))
    reach = {t: d(t, 0) / palm for t in (8, 12, 16, 20)}         # how stretched each fingertip is
    gaps = {k: (d(4, t) / palm if reach[t] > 0.85 else 9.0)
            for k, t in (("L", 8), ("R", 12), ("M", 16), ("V", 20))}
    return dict(gaps=gaps, fist=max(reach.values()) < 1.2, open=min(reach.values()) > 1.5)


# --------------------------------------------------------------------------- #
# Mouse back-ends
# --------------------------------------------------------------------------- #
class SystemMouse:
    def __init__(self):
        if sys.platform.startswith("win"):
            try:
                import ctypes
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                pass
        import pyautogui
        pyautogui.PAUSE, pyautogui.MINIMUM_DURATION, pyautogui.FAILSAFE = 0, 0, False
        self.g = pyautogui
        self.w, self.h = pyautogui.size()

    def move(self, x, y):
        self.g.moveTo(int(clamp(x, 0, self.w - 1)), int(clamp(y, 0, self.h - 1)), _pause=False)

    def down(self, b):
        self.g.mouseDown(button=b, _pause=False)

    def up(self, b):
        self.g.mouseUp(button=b, _pause=False)

    def click(self, b):
        self.g.click(button=b, _pause=False)

    def scroll(self, n):
        self.g.scroll(int(n), _pause=False)

    def press(self, key):
        self.g.press(key, _pause=False)

    def hotkey(self, *keys):
        self.g.hotkey(*keys, interval=0, _pause=False)

    def zoom(self, n):
        self.g.keyDown("ctrl", _pause=False)
        self.g.scroll(int(n), _pause=False)
        self.g.keyUp("ctrl", _pause=False)


class DryMouse:
    def __init__(self, w=1920, h=1080):
        self.w, self.h, self.events = w, h, []

    def move(self, x, y):
        self.events.append(("move", round(x), round(y)))

    def down(self, b):
        self.events.append(("down", b))

    def up(self, b):
        self.events.append(("up", b))

    def click(self, b):
        self.events.append(("click", b))

    def scroll(self, n):
        self.events.append(("scroll", n))

    def press(self, key):
        self.events.append(("key", key))

    def hotkey(self, *keys):
        self.events.append(("hotkey",) + keys)

    def zoom(self, n):
        self.events.append(("zoom", n))


class Cursor:
    """Glides the real cursor toward a target ~200x/second, so motion looks fluid even at 30 camera FPS."""

    def __init__(self, mouse):
        self.m = mouse
        self.x = self.tx = mouse.w / 2
        self.y = self.ty = mouse.h / 2
        self.sent = (None, None)
        self.lock = threading.Lock()
        self.running = True

    def set_target(self, x, y):
        with self.lock:
            self.tx, self.ty = clamp(x, 0, self.m.w - 1), clamp(y, 0, self.m.h - 1)

    def snap(self, x, y):
        with self.lock:
            self.x = self.tx = clamp(x, 0, self.m.w - 1)
            self.y = self.ty = clamp(y, 0, self.m.h - 1)
            self.m.move(self.x, self.y)
            self.sent = (round(self.x), round(self.y))

    def step(self, dt):
        with self.lock:
            k = 1 - math.exp(-dt * GLIDE)
            self.x += (self.tx - self.x) * k
            self.y += (self.ty - self.y) * k
            now = (round(self.x), round(self.y))
            if now != self.sent:
                self.m.move(*now)
                self.sent = now

    def run(self):
        last = time.perf_counter()
        while self.running:
            time.sleep(0.004)
            now = time.perf_counter()
            self.step(min(0.05, now - last))
            last = now


# --------------------------------------------------------------------------- #
# On-screen keyboard layout (drawn in the preview window)
# --------------------------------------------------------------------------- #
def build_keyboard():
    rows = [list("1234567890") + ["BKSP"], list("QWERTYUIOP"), list("ASDFGHJKL") + ["ENTER"],
            list("ZXCVBNM") + [",", ".", "SHIFT"], ["SPACE", "EXIT"]]
    wide = {"BKSP": 1.7, "ENTER": 1.7, "SHIFT": 1.7, "SPACE": 6.0, "EXIT": 2.0}
    x0, x1, y0, y1 = 0.04, 0.96, 0.30, 0.90
    rh, keys = (y1 - y0) / len(rows), []
    for r, row in enumerate(rows):
        total = sum(wide.get(k, 1.0) for k in row)
        x = x0
        for k in row:
            w = (x1 - x0) * wide.get(k, 1.0) / total
            keys.append((k, x + 0.004, y0 + r * rh + 0.006, x + w - 0.004, y0 + (r + 1) * rh - 0.006))
            x += w
    return keys


KB_KEYS = build_keyboard()
KB_SPECIAL = {"BKSP": "backspace", "ENTER": "enter", "SPACE": "space"}


def key_at(nx, ny):
    for k, ax, ay, bx, by in KB_KEYS:
        if ax <= nx <= bx and ay <= ny <= by:
            return k
    return None


# --------------------------------------------------------------------------- #
# The brain
# --------------------------------------------------------------------------- #
class AirMouse:
    def __init__(self, cursor, mouse, margin=0.2, hand="Right", smooth=1.5, extras=False):
        self.cur, self.m, self.margin, self.pref, self.extras = cursor, mouse, margin, hand, extras
        self.fx, self.fy = OneEuro(smooth), OneEuro(smooth)
        self.kx, self.ky = OneEuro(2.5, 6.0), OneEuro(2.5, 6.0)      # fingertip filter for the keyboard
        self.hist = collections.deque(maxlen=60)
        self.off = (0.0, 0.0)                                         # catch-up offset after a click
        self.pinch, self._pc, self._pn = None, None, 0
        self.down, self.press = False, None
        self.fist_n, self.paused = 0, False
        self.scroll_ref, self.scroll_acc = 0.0, 0.0
        self.last_t = self.last_seen = 0.0
        self.v_t0, self.v_done = 0.0, True
        self.kb_on, self.kb_hover, self.kb_hist = False, None, collections.deque(maxlen=40)
        self.kb_flash, self.shift, self.typed = (None, 0.0), False, ""
        self.zoom_prev, self.zoom_acc = None, 0.0
        self.sw, self.sw_cd, self.flash = collections.deque(), 0.0, ("", 0.0)
        self.status, self.gaps, self.target, self.kb_progress = "NO HAND", {}, (0, 0), 0.0

    # -- helpers ---------------------------------------------------------------
    def _release(self):
        if self.down:
            self.m.up("left")
            self.down = False
        self.press, self.pinch, self._pc, self._pn = None, None, None, 0

    def _latched(self, t):
        best = None
        for ht, hx, hy in self.hist:
            if ht <= t - LATCH_S:
                best = (hx, hy)
        return best or ((self.hist[0][1], self.hist[0][2]) if self.hist else (self.cur.tx, self.cur.ty))

    def toggle_kb(self):
        self.kb_on = not self.kb_on
        self._release()

    def toggle_pause(self):
        self.paused = not self.paused
        self._release()

    def _hover_at(self, t):
        best = self.kb_hover
        for ht, k in self.kb_hist:
            if ht <= t - LATCH_S:
                best = k
        return best

    def _type(self, label, t):
        if not label:
            return
        self.kb_flash = (label, t + 0.25)
        if label == "SHIFT":
            self.shift = not self.shift
            return
        if label == "EXIT":
            self.kb_on = False
            return
        key = KB_SPECIAL.get(label, label.lower())
        if self.shift and len(label) == 1 and label.isalpha():
            self.m.hotkey("shift", key)
        else:
            self.m.press(key)
        if label == "BKSP":
            self.typed = self.typed[:-1]
        elif label == "SPACE":
            self.typed += " "
        elif label == "ENTER":
            self.typed = ""
        else:
            self.typed += label if self.shift else label.lower()
        self.typed, self.shift = self.typed[-40:], False

    # -- per camera frame ---------------------------------------------------------
    def update(self, hands, t):
        self._update(hands, t)
        if self.flash[1] > t:
            self.status = self.flash[0]
        self.last_t = t

    def _update(self, hands, t):
        dt = max(1e-3, min(0.2, t - self.last_t)) if self.last_t else 1 / 30
        if self.paused:
            self.status = "PAUSED"
            return
        if not hands:
            self.status = "NO HAND"
            self.sw.clear()
            self.zoom_prev = None
            if t - self.last_seen > 0.4:
                self._release()
            return
        self.last_seen = t
        infos = [analyze(h.lm) for h in hands]

        if self.extras and len(hands) == 2 and all(i["gaps"]["L"] < ZOOM_ON for i in infos):
            self._zoom(hands)
            return
        self.zoom_prev, self.zoom_acc = None, 0.0

        idx = 0
        if len(hands) == 2 and hands[1].label == self.pref and hands[0].label != self.pref:
            idx = 1
        lm, a = hands[idx].lm, infos[idx]
        self.gaps = a["gaps"]

        # steady pointer: halfway between knuckle and fingertip (pinching barely disturbs it)
        ax = lm[5][0] + 0.5 * (lm[8][0] - lm[5][0])
        ay = lm[5][1] + 0.5 * (lm[8][1] - lm[5][1])
        nx, ny = self.fx(float(ax), t), self.fy(float(ay), t)
        m = self.margin
        tx = clamp((nx - m) / (1 - 2 * m), 0, 1) * self.m.w
        ty = clamp((ny - m) / (1 - 2 * m), 0, 1) * self.m.h
        decay = math.exp(-dt / 0.35)
        self.off = (self.off[0] * decay, self.off[1] * decay)
        self.target = (tx, ty)
        self.kb_hover = key_at(self.kx(float(lm[8][0]), t), self.ky(float(lm[8][1]), t))
        if self.kb_on:
            self.kb_hist.append((t, self.kb_hover))

        # pinch (thumb + a finger) with hysteresis and a 2-frame confirmation
        g = a["gaps"]
        if self.pinch:
            if g[self.pinch] > PINCH_OFF:
                self._end_pinch(tx, ty)
        else:
            k = min(g, key=g.get)
            if g[k] < PINCH_ON and not a["fist"]:
                self._pn = self._pn + 1 if self._pc == k else 1
                self._pc = k
                if self._pn >= 2:
                    self._begin_pinch(k, t, ny)
            else:
                self._pc, self._pn = None, 0

        if self.pinch:
            self._while_pinched(t, dt, tx, ty, ny)
        elif self.kb_on:
            self.status = "KEYBOARD"
        elif a["fist"]:
            self.fist_n += 1
            self.status = "REST (fist)" if self.fist_n >= 2 else "MOVE"
            if self.fist_n == 2:                   # undo the drift caused by curling your fingers
                self.cur.set_target(*self._latched(t))
        else:
            if self.fist_n >= 2:                   # leaving a fist: glide back to the hand, no jump
                self.off = (self.cur.tx - tx, self.cur.ty - ty)
            self.fist_n = 0
            self.cur.set_target(tx + self.off[0], ty + self.off[1])
            self.status = "MOVE"
            if self.extras and a["open"]:
                self._swipe(lm[9], t)
            else:
                self.sw.clear()
        self.hist.append((t, self.cur.tx, self.cur.ty))

    # -- pinches -------------------------------------------------------------------
    def _begin_pinch(self, k, t, ny):
        self.pinch = k
        if k == "V":                               # pinky: hold to toggle the keyboard
            self.v_t0, self.v_done = t, False
            return
        if self.kb_on:
            if k == "L":
                self._type(self._hover_at(t), t)
            return
        px, py = self._latched(t)
        self.cur.snap(px, py)                      # the click lands exactly where you were aiming
        if k == "L":
            self.m.down("left")
            self.down, self.press = True, dict(pos=(px, py), t=t, ref=None)
        elif k == "R":
            self.m.click("right")
        else:
            self.scroll_ref, self.scroll_acc = ny, 0.0

    def _end_pinch(self, tx, ty):
        if self.down:
            self.m.up("left")
            self.down = False
        if not self.kb_on and self.pinch != "V":    # glide back to the hand without a visible jump
            self.off = (self.cur.tx - tx, self.cur.ty - ty)
        self.pinch, self.press, self._pc, self._pn = None, None, None, 0

    def _while_pinched(self, t, dt, tx, ty, ny):
        k = self.pinch
        if k == "V":
            self.kb_progress = min(1.0, (t - self.v_t0) / HOLD_KB)
            self.status = "HOLD for keyboard"
            if self.kb_progress >= 1.0 and not self.v_done:
                self.v_done = True
                self.toggle_kb()
                self.pinch = "V"
            return
        self.kb_progress = 0.0
        if self.kb_on:
            self.status = "TYPE"
        elif k == "L":
            self.status = "CLICK / DRAG"
            pr = self.press
            if pr and pr["ref"] is None and t - pr["t"] >= 0.08:
                pr["ref"] = (tx, ty)               # pinch has settled: moves from here on are a drag
            elif pr and pr["ref"]:
                dx, dy = tx - pr["ref"][0], ty - pr["ref"][1]
                dist = math.hypot(dx, dy)
                if dist > DEAD_PX:
                    f = (dist - DEAD_PX) / dist
                    self.cur.set_target(pr["pos"][0] + dx * f, pr["pos"][1] + dy * f)
                else:
                    self.cur.set_target(*pr["pos"])
        elif k == "R":
            self.status = "RIGHT CLICK"
        else:                                       # ring finger: joystick-style scroll
            off = self.scroll_ref - ny
            rate = 0.0 if abs(off) < 0.03 else math.copysign((abs(off) - 0.03) * 260, off)
            self.scroll_acc += rate * dt
            n = int(self.scroll_acc)
            if n:
                self.m.scroll(n)
                self.scroll_acc -= n
            self.status = "SCROLL"

    # -- extras ----------------------------------------------------------------------
    def _zoom(self, hands):
        self._release()
        mids = [(h.lm[4] + h.lm[8]) / 2 for h in hands]
        dist = float(np.hypot(*(mids[0] - mids[1])))
        if self.zoom_prev is not None:
            self.zoom_acc += (dist - self.zoom_prev) * 30
            n = int(self.zoom_acc)
            if n:
                self.m.zoom(n)
                self.zoom_acc -= n
        self.zoom_prev, self.status = dist, "ZOOM"

    def _swipe(self, p, t):
        self.sw.append((t, float(p[0]), float(p[1])))
        while self.sw and t - self.sw[0][0] > 0.35:
            self.sw.popleft()
        if t < self.sw_cd or len(self.sw) < 4 or t - self.sw[0][0] < 0.12:
            return
        dx, dy = self.sw[-1][1] - self.sw[0][1], self.sw[-1][2] - self.sw[0][2]
        if abs(dx) > 0.32 and abs(dy) < 0.6 * abs(dx):
            fwd = dx > 0
            self.m.hotkey("alt", "right" if fwd else "left")
            self.flash = ("FORWARD >" if fwd else "< BACK", t + 0.7)
            self.sw_cd = t + 1.0
            self.sw.clear()


# --------------------------------------------------------------------------- #
# Camera + preview window
# --------------------------------------------------------------------------- #
class FrameGrabber(threading.Thread):
    def __init__(self, index):
        super().__init__(daemon=True)
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else 0
        self.cap = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open the webcam (try --camera 1).")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.seq, self.running = None, 0, True
        self.lock = threading.Lock()

    def run(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.seq = f, self.seq + 1
            else:
                time.sleep(0.01)

    def latest(self, last_seq):
        with self.lock:
            return (None, last_seq) if self.seq == last_seq else (self.frame.copy(), self.seq)

    def stop(self):
        self.running = False
        self.join(timeout=1.0)
        self.cap.release()


COLORS = {"MOVE": (90, 220, 90), "CLICK / DRAG": (70, 70, 255), "RIGHT CLICK": (255, 130, 50), "SCROLL": (255, 200, 60),
          "REST (fist)": (200, 200, 200), "NO HAND": (130, 130, 130), "PAUSED": (90, 90, 220), "KEYBOARD": (255, 220, 80),
          "TYPE": (90, 255, 160), "ZOOM": (255, 80, 220), "HOLD for keyboard": (255, 220, 80)}


def draw_ui(img, hands, ctl, fps, dry):
    h, w = img.shape[:2]
    mg = ctl.margin
    now = time.perf_counter()
    cv2.rectangle(img, (int(mg * w), int(mg * h)), (int((1 - mg) * w), int((1 - mg) * h)), (255, 255, 255), 1)
    if ctl.kb_on:
        kb = img.copy()
        for k, ax, ay, bx, by in KB_KEYS:
            hot, fl = k == ctl.kb_hover, ctl.kb_flash[0] == k and ctl.kb_flash[1] > now
            c = (90, 220, 120) if fl else (60, 200, 255) if hot else (170, 170, 190) if (k == "SHIFT" and ctl.shift) else (60, 60, 80)
            cv2.rectangle(kb, (int(ax * w), int(ay * h)), (int(bx * w), int(by * h)), c, -1)
        cv2.addWeighted(kb, 0.6, img, 0.4, 0, img)
        for k, ax, ay, bx, by in KB_KEYS:
            sz = 0.45 if len(k) > 1 else 0.7
            (tw, th), _ = cv2.getTextSize(k, cv2.FONT_HERSHEY_SIMPLEX, sz, 2)
            cv2.rectangle(img, (int(ax * w), int(ay * h)), (int(bx * w), int(by * h)), (200, 200, 220), 1)
            cv2.putText(img, k, (int((ax + bx) * w / 2 - tw / 2), int((ay + by) * h / 2 + th / 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, sz, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "typed: " + ctl.typed, (12, int(0.27 * h)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 200), 2, cv2.LINE_AA)
    for hd in hands:
        pts = [(int(x * w), int(y * h)) for x, y in hd.lm]
        for a, b in HAND_LINES:
            cv2.line(img, pts[a], pts[b], (60, 220, 60), 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 3, (30, 30, 230), -1, cv2.LINE_AA)
        for k in (4, 8, 12, 16):
            cv2.circle(img, pts[k], 9, (0, 170, 255), 2, cv2.LINE_AA)
    col = COLORS.get(ctl.status, (255, 255, 255))
    over = img.copy()
    cv2.rectangle(over, (0, 0), (w, 44), (20, 20, 30), -1)
    cv2.rectangle(over, (0, h - 44), (w, h), (20, 20, 30), -1)
    cv2.addWeighted(over, 0.65, img, 0.35, 0, img)
    cv2.circle(img, (24, 22), 10, col, -1, cv2.LINE_AA)
    cv2.putText(img, ctl.status, (44, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)
    cv2.putText(img, f"{fps:2.0f} FPS" + ("  PRACTICE" if dry else ""), (w - 170, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    # pinch meters: fill up as your thumb nears a finger; the click happens when the bar is full
    for i, (key, name) in enumerate((("L", "click"), ("R", "right"), ("M", "scroll"))):
        g = ctl.gaps.get(key, 9.0)
        fill = clamp(1 - (g - PINCH_ON) / (1.0 - PINCH_ON), 0, 1)
        x0 = 150 + i * 130
        cv2.rectangle(img, (x0, 12), (x0 + 70, 26), (70, 70, 90), 1)
        cv2.rectangle(img, (x0, 12), (x0 + int(70 * fill), 26), (255, 200, 60) if fill < 1 else (90, 255, 140), -1)
        cv2.putText(img, name, (x0 + 76 - 0, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 210), 1, cv2.LINE_AA)
    cv2.putText(img, "move=hand  tap thumb+index=click  +middle=right  hold +ring=scroll  fist=rest  Q=quit", (8, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 220), 1, cv2.LINE_AA)
    if ctl.kb_progress > 0:
        cv2.ellipse(img, (w // 2, h // 2), (46, 46), -90, 0, 360 * ctl.kb_progress, (255, 220, 80), 6, cv2.LINE_AA)
    if hands and not ctl.kb_on and not ctl.paused:
        tx, ty = ctl.target
        cv2.circle(img, (int(tx / ctl.m.w * (1 - 2 * mg) * w + mg * w), int(ty / ctl.m.h * (1 - 2 * mg) * h + mg * h)), 12, col, 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Clap detection
# --------------------------------------------------------------------------- #
class ClapDetector:
    """Finds sharp, bright, short sounds (claps) and ignores speech, music and low thumps."""

    def __init__(self, rate=16000, sensitivity=1.0):
        self.rate, self.sens = rate, max(0.2, sensitivity)
        self.floor, self.prev_rms, self.pending, self.cool, self.level = 0.01, 0.0, None, 0.0, 0.0

    @property
    def threshold(self):
        return max(0.04, 6.0 * self.floor) / self.sens

    def _bright(self, x):
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        freqs = np.fft.rfftfreq(len(x), 1.0 / self.rate)
        return spec[freqs > 1500].sum() / (spec.sum() + 1e-12) > 0.12

    def feed(self, block, t):
        """Give it one audio block (mono float). Returns True when a clap just happened."""
        x = np.asarray(block, dtype=np.float32).ravel()
        if x.size < 64:
            return False
        rms, peak = float(np.sqrt(np.mean(x * x))), float(np.max(np.abs(x)))
        self.level = max(rms * 5, self.level * 0.92)
        thr = self.threshold
        fired = False
        if self.pending is not None:                       # the block after a loud onset must be quiet again
            onset_rms, self.pending = self.pending, None
            if rms < 0.6 * onset_rms and t >= self.cool:
                fired, self.cool = True, t + 0.7
            else:
                self.cool = max(self.cool, t + 0.3)
        elif t >= self.cool and peak > thr and self.prev_rms < 0.5 * rms and self._bright(x):
            self.pending = rms
        if self.pending is None and peak < thr:
            self.floor = 0.98 * self.floor + 0.02 * rms    # learns the room's background noise
        self.prev_rms = rms
        return fired


class HandClapDetector:
    """Camera clap: two hands far apart quickly come together (or merge into one)."""

    def __init__(self):
        self.hist, self.cool = collections.deque(maxlen=40), 0.0

    def _apart(self, t):
        return any(d > 3.0 for tt, d in self.hist if t - tt <= 0.5)

    def update(self, hands, t):
        fired = False
        if len(hands) == 2:
            a, b = hands[0].lm, hands[1].lm
            palm = max(1e-4, 0.5 * (np.hypot(*(a[0] - a[9])) + np.hypot(*(b[0] - b[9]))))
            dist = float(np.hypot(*(a[9] - b[9])) / palm)
            self.hist.append((t, dist))
            fired = dist < 1.3 and self._apart(t)
        elif self.hist and t - self.hist[-1][0] <= 0.2:    # hands merged into one blob while clapping
            fired = self.hist[-1][1] < 2.2 and self._apart(t)
        if fired and t >= self.cool:
            self.hist.clear()
            self.cool = t + 1.5
            return True
        return False


class ProMouse(AirMouse):
    """Same air mouse, but the small preview keyboard is never shown: thumb+pinky / K open the REAL keyboard."""

    def __init__(self, *args, on_keyboard=None, **kw):
        super().__init__(*args, **kw)
        self.on_keyboard = on_keyboard

    def toggle_kb(self):
        self.kb_on = False
        if self.on_keyboard:
            self.on_keyboard()

    def _end_pinch(self, tx, ty):
        pr = self.press                      # hold the button down a little so the on-screen keyboard registers the click
        if self.down and pr:
            wait = 0.08 - (time.perf_counter() - pr["t"])
            if wait > 0:
                time.sleep(wait)
        super()._end_pinch(tx, ty)


class ClapListener:
    def __init__(self, sensitivity=1.0, device=None):
        self.q, self.det, self.stream, self.error = queue.Queue(), ClapDetector(16000, sensitivity), None, ""
        if sd is None:
            self.error = "sounddevice not installed (pip install sounddevice) - clap control is off"
            return
        try:
            self.stream = sd.InputStream(samplerate=16000, channels=1, blocksize=512, device=device,
                                         dtype="float32", callback=self._cb)
            self.stream.start()
        except Exception as e:
            self.stream, self.error = None, f"microphone unavailable ({e}) - clap control is off"

    def _cb(self, data, frames, info, status):
        if self.det.feed(data[:, 0], time.perf_counter()):
            self.q.put(time.perf_counter())

    @property
    def level(self):
        return min(1.0, self.det.level)

    @property
    def name(self):
        try:
            return sd.query_devices(self.stream.device)["name"][:28]
        except Exception:
            return "microphone"

    def claps(self):
        out = []
        while not self.q.empty():
            out.append(self.q.get())
        return out

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()


# --------------------------------------------------------------------------- #
# Things the claps / gestures do
# --------------------------------------------------------------------------- #
MINIMIZE_KEYS = ("f11",) if sys.platform == "darwin" else ("win", "d")     # "show desktop"


class WaveDetector:
    """One open hand waving left-right (3+ quick swings) -> True."""

    def __init__(self, swing=0.07):
        self.hist, self.cool, self.swing = collections.deque(), 0.0, swing

    def update(self, lm, t):
        if lm is None:
            self.hist.clear()
            return False
        self.hist.append((t, float(lm[9][0])))
        while self.hist and t - self.hist[0][0] > 1.2:
            self.hist.popleft()
        if t < self.cool or len(self.hist) < 6:
            return False
        xs = [x for _, x in self.hist]
        ref, d, swings = xs[0], 0, 0
        for x in xs[1:]:
            if d == 0:
                if abs(x - ref) >= self.swing:
                    d, ref = (1 if x > ref else -1), x
            elif d > 0:
                if x > ref:
                    ref = x
                elif ref - x >= self.swing:
                    d, ref, swings = -1, x, swings + 1
            else:
                if x < ref:
                    ref = x
                elif x - ref >= self.swing:
                    d, ref, swings = 1, x, swings + 1
        if swings >= 3:
            self.hist.clear()
            self.cool = t + 2.5
            return True
        return False


class VoiceListener:
    """Listens to the mic, sends each spoken phrase to Google speech recognition (needs internet)."""

    def __init__(self, device=None):
        self.q, self.out, self.error, self.stream, self.running = queue.Queue(), queue.Queue(), "", None, True
        if sd is None or sr is None:
            self.error = "voice command off (pip install SpeechRecognition sounddevice)"
            return
        try:
            self.stream = sd.InputStream(samplerate=16000, channels=1, blocksize=1600, device=device,
                                         dtype="int16", callback=lambda d, f, i, s: self.q.put(d[:, 0].copy()))
            self.stream.start()
        except Exception as e:
            self.stream, self.error = None, f"voice microphone unavailable ({e})"
            return
        self.rec = sr.Recognizer()
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        floor, buf, quiet, speaking, pre = 0.01, [], 0, False, collections.deque(maxlen=3)
        while self.running:
            try:
                blk = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            rms = float(np.sqrt(np.mean((blk.astype(np.float32) / 32768.0) ** 2)))
            if not speaking:
                pre.append(blk)
                if rms > max(0.02, 3.0 * floor):
                    speaking, quiet, buf = True, 0, list(pre)
                else:
                    floor = 0.97 * floor + 0.03 * rms
                continue
            buf.append(blk)
            quiet = quiet + 1 if rms <= max(0.02, 3.0 * floor) else 0
            if quiet >= 7 or len(buf) >= 50:                 # 0.7 s of silence, or 5 s max
                pcm, buf, speaking = np.concatenate(buf).tobytes(), [], False
                try:
                    self.out.put(self.rec.recognize_google(sr.AudioData(pcm, 16000, 2)).lower())
                except sr.UnknownValueError:
                    pass
                except Exception as e:
                    print("Voice recognition error:", e)

    def phrases(self):
        res = []
        while not self.out.empty():
            res.append(self.out.get())
        return res

    def stop(self):
        self.running = False
        if self.stream:
            self.stream.stop()
            self.stream.close()


def find_chrome(platform=sys.platform):
    if platform.startswith("win"):
        for var in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            base = os.environ.get(var)
            if base:
                p = os.path.join(base, "Google", "Chrome", "Application", "chrome.exe")
                if os.path.exists(p):
                    return [p]
        return None
    if platform == "darwin":
        return ["open", "-a", "Google Chrome"]
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if shutil.which(name):
            return [name]
    return None


# --------------------------------------------------------------------------- #
# Voice commands: apps (open ...) and keyboard shortcuts (minimize, close tab, volume up ...)
# --------------------------------------------------------------------------- #
MAC = sys.platform == "darwin"
MOD = "command" if MAC else "ctrl"
# (spoken names, Windows start-target, macOS app name, Linux command)
APPS = [
    (("chrome", "google chrome"), "chrome", "Google Chrome", "google-chrome"),
    (("brave",), "brave", "Brave Browser", "brave-browser"),
    (("vs code", "vscode", "bs code", "visual studio code", "code"), "code", "Visual Studio Code", "code"),
    (("edge", "microsoft edge"), "msedge", "Microsoft Edge", "microsoft-edge"),
    (("firefox",), "firefox", "Firefox", "firefox"),
    (("notepad", "text editor"), "notepad", "TextEdit", "gedit"),
    (("calculator",), "calc", "Calculator", "gnome-calculator"),
    (("file explorer", "explorer", "files"), "explorer", "Finder", "nautilus"),
    (("terminal", "command prompt", "cmd"), "cmd", "Terminal", "gnome-terminal"),
    (("task manager",), "taskmgr", "Activity Monitor", "gnome-system-monitor"),
    (("settings",), "ms-settings:", "System Settings", "gnome-control-center"),
    (("spotify",), "spotify", "Spotify", "spotify"),
    (("word",), "winword", "Microsoft Word", "libreoffice --writer"),
    (("excel",), "excel", "Microsoft Excel", "libreoffice --calc"),
    (("powerpoint",), "powerpnt", "Microsoft PowerPoint", "libreoffice --impress"),
    (("paint",), "mspaint", "Preview", "pinta"),
]
URLS = (("youtube", "https://www.youtube.com"), ("gmail", "https://mail.google.com"),
        ("whatsapp", "https://web.whatsapp.com"), ("google", "https://www.google.com"))
# (spoken phrases, keys, repeat)   keys: ("scroll", n) | one key | a hotkey combo
VOICE_KEYS = [
    (("minimize", "minimise", "show desktop", "hide everything"), MINIMIZE_KEYS, 1),
    (("maximize", "maximise"), ("win", "up"), 1),
    (("close window", "close this window", "close app"), ("command", "w") if MAC else ("alt", "f4"), 1),
    (("close tab", "close this tab"), (MOD, "w"), 1),
    (("new tab",), (MOD, "t"), 1),
    (("next tab",), ("ctrl", "tab"), 1),
    (("previous tab", "last tab"), ("ctrl", "shift", "tab"), 1),
    (("switch window", "switch app", "next window"), ("command", "tab") if MAC else ("alt", "tab"), 1),
    (("screenshot", "take a screenshot"), ("command", "shift", "4") if MAC else ("win", "shift", "s"), 1),
    (("lock computer", "lock screen", "lock the computer"), ("ctrl", "command", "q") if MAC else ("win", "l"), 1),
    (("refresh", "reload"), ("f5",), 1),
    (("full screen", "fullscreen"), ("f11",), 1),
    (("go back",), ("alt", "left"), 1),
    (("go forward",), ("alt", "right"), 1),
    (("scroll down",), ("scroll", -15), 1),
    (("scroll up",), ("scroll", 15), 1),
    (("volume up", "louder"), ("volumeup",), 5),
    (("volume down", "quieter"), ("volumedown",), 5),
    (("mute", "unmute"), ("volumemute",), 1),
    (("next song", "next track"), ("nexttrack",), 1),
    (("previous song", "previous track"), ("prevtrack",), 1),
    (("play", "pause", "resume"), ("playpause",), 1),
    (("select all",), (MOD, "a"), 1),
    (("copy",), (MOD, "c"), 1),
    (("paste",), (MOD, "v"), 1),
    (("undo",), (MOD, "z"), 1),
    (("save",), (MOD, "s"), 1),
]


class Actions:
    def __init__(self, dry=False, window=60.0, platform=sys.platform, launch=None):
        self.dry, self.window, self.platform = dry, window, platform
        self.launch = launch or (lambda cmd: subprocess.Popen(cmd))
        self.stage, self.stage_t, self.sleep_at = 0, 0.0, None
        self.msg, self.msg_until = "", 0.0
        self.osk, self.osk_on = None, False
        self.log = []
        self.heard_until, self.osk_last = 0.0, -99.0

    def say(self, text, t, secs=4.0):
        self.msg, self.msg_until = text, t + secs

    def _run(self, cmd):
        self.log.append(cmd)
        if self.dry:
            print("[practice mode] would run:", cmd)
            return True
        try:
            self.launch(cmd)
            return True
        except Exception as e:
            print("Could not run", cmd, "->", e)
            return False

    # -- claps -----------------------------------------------------------------
    def on_clap(self, t, how="clap"):
        self.heard_until = t + 1.2
        if self.sleep_at is not None:                    # a clap during the warning cancels the sleep
            self.sleep_at, self.stage = None, 0
            self.say("Sleep cancelled", t)
            return
        if self.stage == 1 and t - self.stage_t > self.window:
            self.stage = 0                               # too long ago: start over
        if self.stage == 0:
            self.open_chrome(t)
            self.stage, self.stage_t = 1, t
        else:
            self.sleep_at, self.stage = t + 3.0, 0
            self.say("Going to sleep in 3 s - clap or press C to cancel", t, 3.5)

    def on_voice(self, text, t, mouse=None):
        text = text.lower().strip()
        print("Heard:", text)
        self.say(f'Heard: "{text}"', t)
        if len(text.split()) > 7:                        # long sentences are conversation, not commands
            return
        has = lambda p: re.search(r"\b" + re.escape(p) + r"\b", text) is not None
        q = re.match(r"^search (?:for )?(.+)", text)
        if q:
            self._url("https://www.google.com/search?q=" + urllib.parse.quote_plus(q.group(1)), t, "search: " + q.group(1))
            return
        if any(has(v) for v in ("open", "start", "launch", "run")):
            for names, win, mac, lin in APPS:
                if any(has(n) for n in names):
                    if names[0] == "chrome":
                        self.open_chrome(t, voice=True)
                    else:
                        self.open_app(names[0], win, mac, lin, t)
                    return
            for name, url in URLS:
                if has(name):
                    self._url(url, t, name)
                    return
        for phrases, keys, rep in VOICE_KEYS:
            if mouse is not None and any(has(p) for p in phrases):
                for _ in range(rep):
                    if keys[0] == "scroll":
                        mouse.scroll(keys[1])
                    elif len(keys) == 1:
                        mouse.press(keys[0])
                    else:
                        mouse.hotkey(*keys)
                self.say("Voice: " + phrases[0], t)
                return

    def _url(self, url, t, label):
        if self.dry:
            print("[practice mode] would open:", url)
        else:
            webbrowser.open(url)
        self.say("Voice: opening " + label, t)

    def open_app(self, name, win, mac, lin, t):
        if self.platform.startswith("win"):
            cmd = ["cmd", "/c", "start", "", win]
        elif self.platform == "darwin":
            cmd = ["open", "-a", mac]
        else:
            cmd = lin.split()
        self.say(f"Voice: opening {name}" if self._run(cmd) else f"Could not open {name}", t)

    def open_chrome(self, t, voice=False):
        cmd = find_chrome(self.platform)
        if cmd is None and self.platform.startswith("win"):
            cmd = ["cmd", "/c", "start", "", "chrome"]            # Windows finds Chrome by its registered name
        if cmd and self._run(cmd):
            self.say("Voice: Chrome opened" if voice else "Clap 1: Chrome opened  -  clap again = sleep", t)
        else:
            if not self.dry:
                webbrowser.open("https://www.google.com")
            self.say("Browser opened (Chrome not found)", t)

    def cancel_sleep(self, t):
        if self.sleep_at is not None:
            self.sleep_at = None
            self.say("Sleep cancelled", t)

    def tick(self, t):
        if self.sleep_at is not None and t >= self.sleep_at:
            self.sleep_at = None
            self.sleep_now()
        if self.stage == 1 and t - self.stage_t > self.window:
            self.stage = 0

    def sleep_now(self):
        if self.platform.startswith("win"):
            cmd = ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"]
        elif self.platform == "darwin":
            cmd = ["pmset", "sleepnow"]
        else:
            cmd = ["systemctl", "suspend"]
        self._run(cmd)

    # -- real on-screen keyboard -----------------------------------------------------
    def toggle_osk(self, t):
        if t - self.osk_last < 1.5:                      # several gestures at once = still just one keyboard
            return
        self.osk_last = t
        if self.osk_on:
            if self.platform.startswith("win"):
                self._run(["taskkill", "/IM", "osk.exe", "/F"])
            elif self.platform == "darwin":
                self._run(["pkill", "-f", "KeyboardViewer"])
            elif self.osk is not None:
                try:
                    self.osk.terminate()
                except Exception:
                    pass
            self.osk_on, self.osk = False, None
            self.say("On-screen keyboard closed", t)
            return
        if self.platform.startswith("win"):
            cmd = ["osk.exe"]
        elif self.platform == "darwin":
            cmd = ["open", "/System/Library/Input Methods/KeyboardViewer.app"]
        else:
            cmd = [next((c for c in ("onboard", "florence", "xvkbd") if shutil.which(c)), "onboard")]
        if self.dry:
            self._run(cmd)
        else:
            try:
                self.osk = subprocess.Popen(cmd, shell=self.platform.startswith("win"))
            except Exception as e:
                self.say(f"Could not open the keyboard: {e}", t)
                return
        self.osk_on = True
        self.say("On-screen keyboard opened - click keys with your air mouse", t)


# --------------------------------------------------------------------------- #
# Extra HUD drawn on top of the original preview
# --------------------------------------------------------------------------- #
def _panel(img, y0, y1, alpha=0.62):
    over = img.copy()
    cv2.rectangle(over, (0, y0), (img.shape[1], y1), (15, 15, 25), -1)
    cv2.addWeighted(over, alpha, img, 1 - alpha, 0, img)


def _line(img, text, y, color=(225, 225, 235), x=12, size=0.5):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def draw_extra(img, act, listener, mic_msg, both_fists, now, dry, hand_clap_mode, sound_mode, ctl, fps):
    """Everything is drawn on the enlarged preview: instructions at the TOP and BOTTOM, plus live status."""
    h, w = img.shape[:2]
    # ---- status bar (redrawn here at the bigger size so nothing overlaps) ----
    cv2.rectangle(img, (0, 0), (w, 66), (22, 22, 34), -1)
    col = COLORS.get(ctl.status, (255, 255, 255))
    cv2.circle(img, (34, 33), 13, col, -1, cv2.LINE_AA)
    cv2.putText(img, ctl.status, (60, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.95, col, 2, cv2.LINE_AA)
    cv2.putText(img, f"{fps:2.0f} FPS" + ("  PRACTICE" if dry else ""), (w - 215, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (200, 200, 200), 1, cv2.LINE_AA)
    for i, (key, name) in enumerate((("L", "click"), ("R", "right click"), ("M", "scroll"))):
        fill = clamp(1 - (ctl.gaps.get(key, 9.0) - PINCH_ON) / (1.0 - PINCH_ON), 0, 1)
        x0 = 290 + i * 150
        cv2.rectangle(img, (x0, 18), (x0 + 110, 38), (90, 90, 110), 1)
        cv2.rectangle(img, (x0, 18), (x0 + int(110 * fill), 38), (255, 200, 60) if fill < 1 else (90, 255, 140), -1)
        cv2.putText(img, name, (x0, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 210), 1, cv2.LINE_AA)
    # ---- instructions, top ----
    _panel(img, 68, 150)
    _line(img, "HAND:  move your hand = cursor   |   tap THUMB+INDEX = click (hold = drag, 2 taps = double)", 92)
    _line(img, "THUMB+MIDDLE = right click   |   hold THUMB+RING and move hand up/down = scroll   |   FIST = rest", 114)
    _line(img, "CLAP once = open CHROME   |   CLAP again = SLEEP (3 s warning, clap or press C to cancel)", 138, (255, 225, 140))
    # ---- instructions, bottom (covers the small v2 line) ----
    _panel(img, h - 136, h, 1.0)
    _line(img, "VOICE: 'open chrome / brave / vs code', 'minimize', 'close tab', 'search ...', 'volume up'   |   WAVE = minimize", h - 112, (255, 190, 255))
    _line(img, "KEYBOARD:  hold BOTH FISTS 1 s   or   THUMB+PINKY 1 s   or   key O   =  screen keyboard ON / OFF", h - 86, (140, 255, 210))
    how = ("hands together in the camera" if hand_clap_mode else "") + (" + " if hand_clap_mode and sound_mode else "") + \
          ("clap sound" if sound_mode else "")
    _line(img, f"CLAP detected by:  {how}", h - 62, (255, 225, 140))
    _line(img, "KEYS:  Q quit  |  P pause  |  O keyboard  |  C cancel sleep  |  1 test clap  |  D practice mode", h - 38)
    _line(img, mic_msg, h - 14, (150, 200, 255), size=0.45)
    # ---- live status ----
    if listener is not None and listener.stream is not None:
        x0, y0 = w - 260, 80 + 66
        cv2.putText(img, "mic", (x0 - 34, y0 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 210), 1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0), (x0 + 240, y0 + 14), (70, 70, 90), 1)
        cv2.rectangle(img, (x0, y0), (x0 + int(240 * listener.level), y0 + 14), (90, 220, 255), -1)
        tx = x0 + int(240 * min(1.0, listener.det.threshold * 5))
        cv2.line(img, (tx, y0 - 3), (tx, y0 + 17), (80, 80, 255), 2)       # a clap must push the bar past the red line
    stage = "next clap: CHROME" if act.stage == 0 else "next clap: SLEEP"
    cv2.putText(img, stage, (w - 260, 80 + 104), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 120), 1, cv2.LINE_AA)
    if act.heard_until > now:
        cv2.putText(img, "CLAP!", (w // 2 - 70, h // 2 - 80), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (90, 255, 255), 4, cv2.LINE_AA)
    if act.osk_on:
        cv2.putText(img, "SCREEN KEYBOARD: ON", (12, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 200), 2, cv2.LINE_AA)
    if both_fists > 0:
        cv2.ellipse(img, (w // 2, h // 2), (70, 70), -90, 0, 360 * both_fists, (255, 220, 80), 7, cv2.LINE_AA)
    if act.sleep_at is not None:
        left = max(0.0, act.sleep_at - now)
        cv2.rectangle(img, (0, h // 2 - 40), (w, h // 2 + 40), (30, 20, 130), -1)
        cv2.putText(img, f"SLEEP IN {left:.0f}  -  clap or press C to cancel", (w // 2 - 300, h // 2 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    elif act.msg and act.msg_until > now:
        cv2.putText(img, act.msg, (12, h - 146), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 255, 200), 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="Air Mouse v2 + clap control + screen keyboard")
    ap.add_argument("--dry-run", action="store_true", help="practice mode: no mouse control, nothing opened, no sleep")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--hand", choices=("Right", "Left"), default="Right")
    ap.add_argument("--smooth", type=float, default=1.5)
    ap.add_argument("--extras", action="store_true", help="two-hand zoom + palm swipe back/forward")
    ap.add_argument("--accurate", action="store_true")
    ap.add_argument("--no-clap", action="store_true", help="turn clap control off")
    ap.add_argument("--clap-mode", choices=("both", "hands", "sound"), default="both",
                    help="hands = camera clap only, sound = microphone only")
    ap.add_argument("--list-mics", action="store_true", help="show microphone numbers and exit")
    ap.add_argument("--clap-sensitivity", type=float, default=1.0, help=">1 hears quieter claps, <1 needs louder ones")
    ap.add_argument("--clap-window", type=float, default=60.0, help="seconds allowed between clap 1 and clap 2")
    ap.add_argument("--mic", type=int, default=None, help="microphone device number")
    ap.add_argument("--no-voice", action="store_true", help="turn the \"open chrome\" voice command off")
    args = ap.parse_args()
    if args.list_mics:
        print(sd.query_devices() if sd else "sounddevice not installed: pip install sounddevice")
        return

    dry = args.dry_run
    try:
        real = None if dry else SystemMouse()
    except Exception as e:
        print("pyautogui is needed for real control (pip install pyautogui):", e, "\nUsing practice mode.")
        real, dry = None, True
    mouse = real
    if dry:
        try:
            mouse = DryMouse(*SystemMouse().g.size())
        except Exception:
            mouse = DryMouse()
    cursor = Cursor(mouse)
    act = Actions(dry=dry, window=args.clap_window)
    ctl = ProMouse(cursor, mouse, args.margin, args.hand, args.smooth, args.extras,
                   on_keyboard=lambda: act.toggle_osk(time.perf_counter()))
    threading.Thread(target=cursor.run, daemon=True).start()

    use_sound = not args.no_clap and args.clap_mode in ("both", "sound")
    use_hands = not args.no_clap and args.clap_mode in ("both", "hands")
    listener, mic_msg = None, "microphone: off"
    if use_sound:
        listener = ClapListener(args.clap_sensitivity, args.mic)
        if listener.error:
            print(listener.error)
            mic_msg = "MIC OFF: " + listener.error[:60] + "  (hand-clap still works)"
            listener = None
        else:
            mic_msg = f"mic: {listener.name}   (a clap must push the bar past the red line)"
    hand_clap = HandClapDetector()
    voice = None if args.no_voice else VoiceListener(args.mic)
    if voice is not None and voice.error:
        print(voice.error)
        voice = None
    wave, osk_seen = WaveDetector(), False

    grab = FrameGrabber(args.camera)
    grab.start()
    model = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=1 if args.accurate else 0,
                                        min_detection_confidence=0.6, min_tracking_confidence=0.5)
    win = "Air Mouse Pro"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass
    seq, fps, last = 0, 0.0, time.perf_counter()
    fists_t0, fists_latched = None, False
    print("Air Mouse Pro running" + (" (PRACTICE mode)" if dry else "") +
          ". Clap = Chrome, clap again = sleep, both fists = screen keyboard. Q in the window quits.")
    print(mic_msg)
    try:
        while True:
            frame, seq2 = grab.latest(seq)
            if frame is None:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                time.sleep(0.002)
                continue
            seq = seq2
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            res = model.process(rgb)
            hands = [Hand(np.array([[p.x, p.y] for p in hl.landmark]), res.multi_handedness[i].classification[0].label)
                     for i, hl in enumerate(res.multi_hand_landmarks or [])]
            now = time.perf_counter()
            ctl.update(hands, now)

            # both fists held for 1 second -> real on-screen keyboard
            both = len(hands) == 2 and all(analyze(h.lm)["fist"] for h in hands)
            progress = 0.0
            if both:
                fists_t0 = fists_t0 or now
                progress = min(1.0, (now - fists_t0) / 1.0)
                if progress >= 1.0 and not fists_latched:
                    fists_latched = True
                    act.toggle_osk(now)
            else:
                fists_t0, fists_latched = None, False

            if listener:
                for _ in listener.claps():
                    act.on_clap(now, "sound")
            if use_hands and hand_clap.update(hands, now):
                act.on_clap(now, "hands")
            if voice:
                for text in voice.phrases():
                    act.on_voice(text, now, ctl.m)
            one_open = len(hands) == 1 and ctl.pinch is None and not ctl.paused and analyze(hands[0].lm)["open"]
            if wave.update(hands[0].lm if one_open else None, now):
                ctl.m.hotkey(*MINIMIZE_KEYS)
                act.say("Wave: all windows minimized", now)
            if act.osk_on != osk_seen:                  # keep the preview from covering the real keyboard
                osk_seen = act.osk_on
                try:
                    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 0 if osk_seen else 1)
                except Exception:
                    pass
            act.tick(now)

            fps = 0.9 * fps + 0.1 / max(1e-3, now - last)
            last = now
            draw_ui(frame, hands, ctl, fps, dry)
            big = cv2.resize(frame, (960, 720), interpolation=cv2.INTER_LINEAR)     # bigger window = readable text
            draw_extra(big, act, listener, mic_msg, progress, now, dry, use_hands, listener is not None, ctl, fps)
            cv2.imshow(win, big)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("p"):
                ctl.toggle_pause()
            if k == ord("k"):
                ctl.toggle_kb()
            if k == ord("1"):
                act.on_clap(now, "test")
            if k == ord("o"):
                act.toggle_osk(now)
            if k == ord("c"):
                act.cancel_sleep(now)
            if k == ord("d"):
                try:
                    real = real or SystemMouse()
                    dry = not dry
                    act.dry = dry
                    ctl._release()
                    mouse = DryMouse(real.w, real.h) if dry else real
                    ctl.m = cursor.m = mouse
                except Exception as e:
                    print("Cannot enable real control:", e)
    except KeyboardInterrupt:
        pass
    finally:
        ctl._release()
        cursor.running = False
        if listener:
            listener.stop()
        if voice:
            voice.stop()
        grab.stop()
        model.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
