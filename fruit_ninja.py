import collections
import json
import math
import os
import random
import tempfile
import threading
import time
import wave
import cv2
import numpy as np
mp = None
MP_HANDS = None
MP_ERR = ''
try:
    import mediapipe as mp
    try:
        MP_HANDS = mp.solutions.hands
    except Exception:
        from mediapipe.python.solutions import hands as MP_HANDS
except Exception as _e:
    MP_HANDS = None
    MP_ERR = repr(_e)
try:
    import pygame
except Exception:
    pygame = None
try:
    import winsound
except Exception:
    winsound = None
CAM_INDEX = 0
(GW, GH) = (1024, 576)
(CAM_W, CAM_H) = (640, 480)
(DW, DH) = (640, 480)
(PW, PH) = (320, 260)
START_FULLSCREEN = True
CAM_BOX_FRAC = 0.17
TARGET_FPS = 60
PREVIEW_HZ = 20
SLICE_MIN_SPEED = 0.8
TRAIL_MAX_AGE = 0.45
TRAIL_MAXLEN = 40
TRAIL_GAP = 0.25
MAX_JUMP = 900
SMOOTHING = 0.65
ACTIVE_X = (0.15, 0.85)
ACTIVE_Y = (0.15, 0.85)
OE_MINCUT = 1.5
OE_BETA = 0.015
OE_DCUT = 1.0
STRICT_INDEX_ONLY = False
INDEX_EXT_RATIO = 1.05
INDEX_DOMINANCE = 1.08
MOTION_THRESH = 18
MIN_HAND_AREA = 320
LIVES_START = 3
GRAVITY = 0.55
MAX_FRUITS = 10
SLICE_GRACE = 0.35
BURST_PERIOD = 10.0
DWELL = 0.8
K = GH / 720.0 * 1.2
DEBUG = False
LEVELS = [{'name': 'LEVEL 1', 'target': 25, 'theme': 0}, {'name': 'LEVEL 2', 'target': 40, 'theme': 1}, {'name': 'LEVEL 3', 'target': 55, 'theme': 2}]
DIFFICULTY = {'easy': dict(label='EASY', speed=0.78, bomb=0.05, interval=1.3, burst=(6, 8), desc='Slow fruits, fewer bombs'), 'medium': dict(label='MEDIUM', speed=1.0, bomb=0.12, interval=1.0, burst=(8, 11), desc='Normal speed, some bombs'), 'hard': dict(label='HARD', speed=1.25, bomb=0.22, interval=0.78, burst=(11, 14), desc='Fast fruits, lots of bombs')}
IMPOSSIBLE = dict(label='IMPOSSIBLE', target=100, speed=1.15, bomb=0.25, interval=0.85, burst=(16, 22), burst_bomb=0.08, spawn=[2, 2, 3, 3], max_fruits=15, floor=0.35)
(WIN_CX, WIN_CY) = (GW // 2, GH // 2 - 80)
try:
    SAVE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fruit_ninja_save.json')
except Exception:
    SAVE_FILE = 'fruit_ninja_save.json'
SKIN = {'watermelon': ((50, 140, 40), (60, 60, 225), (200, 240, 200)), 'orange': ((20, 140, 250), (40, 175, 255), (130, 205, 255)), 'apple': ((40, 40, 215), (190, 225, 235), (200, 235, 245)), 'lemon': ((30, 225, 245), (150, 240, 250), (190, 250, 255)), 'kiwi': ((45, 95, 120), (60, 190, 110), (210, 240, 220))}
KINDS = list(SKIN.keys())
AA = cv2.LINE_AA
BLADE_COLOR = (255, 230, 150)
BLADE_CORE = (255, 255, 255)
CAM_BG = (28, 22, 18)
CAM_BORDER = (180, 150, 90)
CAM_TITLE = (240, 230, 210)
CAM_ACCENT = (120, 220, 255)
(IMG_PAD, IMG_TOP) = (10, 50)
(IMG_W, IMG_H) = (PW - 2 * IMG_PAD, PH - IMG_TOP - IMG_PAD)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
(CARD_W, CARD_H, CARD_GAP, CARD_Y, CARD_TH) = (210, 250, 24, 150, 140)
(SW_X, SW_LEN, SW_Y) = (232, 570, 425)
(SW_BX, SW_TX) = (SW_X + 120, SW_X + SW_LEN)
DEFAULT_SAVE = {'done': 0, 'difficulty': 'medium', 'volume': 0.7, 'muted': False, 'best_arcade': 0, 'imp_won': False}

def load_save():
    d = dict(DEFAULT_SAVE)
    try:
        with open(SAVE_FILE, 'r', encoding='utf-8') as f:
            d.update(json.load(f))
    except Exception:
        pass
    try:
        d['done'] = int(min(max(d['done'], 0), len(LEVELS)))
        d['volume'] = float(min(max(d['volume'], 0.0), 1.0))
        d['best_arcade'] = int(d['best_arcade'])
        d['muted'] = bool(d['muted'])
        d['imp_won'] = bool(d.get('imp_won', False))
    except Exception:
        d = dict(DEFAULT_SAVE)
    if d['difficulty'] not in DIFFICULTY:
        d['difficulty'] = 'medium'
    return d

def write_save(d):
    try:
        with open(SAVE_FILE, 'w', encoding='utf-8') as f:
            json.dump(d, f)
    except Exception:
        pass
SR = 44100
_rng = np.random.default_rng(11)

def _t(d):
    return np.arange(int(SR * d)) / SR

def _norm(x, peak=0.9):
    return x / (np.max(np.abs(x)) + 1e-09) * peak

def _noise(n):
    return _rng.standard_normal(n)

def _fft_filter(sig, bands):
    spec = np.fft.rfft(sig)
    fr = np.fft.rfftfreq(len(sig), 1.0 / SR)
    resp = np.zeros_like(fr)
    for (c, w, g) in bands:
        resp += g * np.exp(-0.5 * ((fr - c) / w) ** 2)
    return np.fft.irfft(spec * resp, len(sig))

def _lowpass(sig, fc):
    spec = np.fft.rfft(sig)
    fr = np.fft.rfftfreq(len(sig), 1.0 / SR)
    return np.fft.irfft(spec / (1 + (fr / fc) ** 4), len(sig))

def _mix(total, parts):
    out = np.zeros(int(SR * total))
    for (off, arr) in parts:
        i = int(SR * off)
        j = min(len(out), i + len(arr))
        if j > i:
            out[i:j] += arr[:j - i]
    return out

def _taiko(d=0.5, f0=140.0, f1=48.0):
    t = _t(d)
    f = f1 + (f0 - f1) * np.exp(-t * 22)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)
    hit = _lowpass(_noise(len(t)), 900) * np.exp(-t * 45)
    return _norm(body) + 0.5 * _norm(hit)

def _voice(d, f0a, f0b, formants, decay=7.0):
    t = _t(d)
    f0 = np.linspace(f0a, f0b, len(t))
    src = 2 * (np.cumsum(f0) / SR % 1.0) - 1
    v = _fft_filter(src, formants)
    breath = _fft_filter(_noise(len(t)), [(3000, 1500, 1.0)]) * np.exp(-t * 60)
    env = (1 - np.exp(-t * 220)) * np.exp(-t * decay)
    return _norm(v * env) + 0.35 * _norm(breath)

def _pluck(f, d=0.8, decay=5.0):
    t = _t(d)
    s = sum((a * np.sin(2 * np.pi * f * k * t) for (k, a) in ((1, 1.0), (2, 0.45), (3, 0.25), (4, 0.12))))
    return s * np.exp(-t * decay) * (1 - np.exp(-t * 800))

def _ring(freqs, d, decay):
    t = _t(d)
    s = sum((a * np.sin(2 * np.pi * f * t) for (f, a) in freqs))
    return s * np.exp(-t * decay) * (1 - np.exp(-t * 900))

def _snare(d=0.18):
    t = _t(d)
    n = _fft_filter(_noise(len(t)), [(2800, 1600, 1.0)]) * np.exp(-t * 28)
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30)
    return _norm(n) * 0.8 + _norm(tone) * 0.4

def _hat(d=0.05):
    t = _t(d)
    return _norm(_fft_filter(_noise(len(t)), [(8500, 3000, 1.0)])) * np.exp(-t * 80)

def _synth(f, d, decay, cutoff):
    t = _t(d)
    saw = 2 * (f * t % 1.0) - 1
    saw = saw + 0.5 * (2 * (f * 1.005 * t % 1.0) - 1)
    env = (1 - np.exp(-t * 500)) * np.exp(-t * decay)
    return _lowpass(saw, cutoff) * env

def _brass(f, d, decay=2.5):
    t = _t(d)
    s = sum((a * np.sin(2 * np.pi * f * k * t) for (k, a) in ((1, 1.0), (2, 0.7), (3, 0.5), (4, 0.35), (5, 0.2))))
    fade = np.clip((d - t) / 0.04, 0, 1)
    return s * (1 - np.exp(-t * 70)) * np.exp(-t * decay) * fade

def build_music():
    bpm = 160.0
    beat = 60.0 / bpm
    bars = 8
    total = bars * 4 * beat
    chords = [(110.0, (440.0, 523.25, 659.25)), (87.31, (349.23, 440.0, 523.25)), (130.81, (523.25, 659.25, 783.99)), (98.0, (392.0, 493.88, 587.33))]
    cache = {}

    def note(f, d, decay, cutoff):
        key = (round(f, 2), round(d, 4), decay, cutoff)
        if key not in cache:
            cache[key] = _synth(f, d, decay, cutoff)
        return cache[key]
    kick = _taiko(0.28, 170, 44)
    snare = _snare()
    hat = _hat()
    tc = _t(0.9)
    crash = _norm(_fft_filter(_noise(len(tc)), [(7000, 3000, 1.0)])) * np.exp(-tc * 4)
    parts = []
    for bar in range(bars):
        (root, arp) = chords[bar // 2 % 4]
        b0 = bar * 4 * beat
        if bar % 4 == 0:
            parts.append((b0, crash * 0.35))
        for b in range(4):
            tb = b0 + b * beat
            parts.append((tb, kick * 0.9))
            if b in (1, 3):
                parts.append((tb, snare * 0.8))
            parts.append((tb + beat / 2, hat * 0.5))
            parts.append((tb + beat / 4, hat * 0.22))
            parts.append((tb + beat * 3 / 4, hat * 0.22))
        for e in range(8):
            f = root * (2 if e % 4 == 3 else 1)
            parts.append((b0 + e * beat / 2, note(f, beat / 2 * 0.95, 5.0, 500.0) * 0.5))
        for s in range(16):
            f = arp[(0, 1, 2, 1)[s % 4]]
            if bar % 2 == 1 and s % 4 == 3:
                f *= 2
            parts.append((b0 + s * beat / 4, note(f, beat / 4 * 1.6, 9.0, 4000.0) * 0.18))
    m = np.tanh(_mix(total, parts) * 1.4)
    return _norm(m, 0.85)

def build_celebrate():
    parts = []
    tc = _t(2.4)
    parts.append((0.0, _norm(_fft_filter(_noise(len(tc)), [(7000, 3000, 1.0)]) * np.exp(-tc * 2.5)) * 0.5))
    fan = [(0.0, 392.0, 0.16), (0.18, 392.0, 0.16), (0.36, 392.0, 0.16), (0.54, 523.25, 0.55), (1.12, 659.25, 0.2), (1.34, 587.33, 0.2), (1.56, 659.25, 0.2)]
    for (off, f, d) in fan:
        parts.append((off, _norm(_brass(f, d, 2.0)) * 0.6))
        parts.append((off, _norm(_brass(f / 2, d, 2.0)) * 0.35))
    for f in (523.25, 659.25, 783.99, 1046.5):
        parts.append((1.8, _norm(_brass(f, 1.6, 1.6)) * 0.45))
    parts.append((1.8, _taiko(0.6, 120, 42) * 0.8))
    tw = _t(2.6)
    crowd = _fft_filter(_noise(len(tw)), [(1400, 900, 1.0), (3200, 1200, 0.5)])
    am = 0.65 + 0.35 * np.sin(2 * np.pi * 9 * tw)
    envc = np.clip(tw / 0.5, 0, 1) * np.exp(-np.maximum(tw - 1.2, 0) * 1.6)
    parts.append((1.7, _norm(crowd * am * envc) * 0.45))
    for _ in range(14):
        f = float(_rng.uniform(1600, 3800))
        parts.append((float(_rng.uniform(0.1, 3.0)), _ring([(f, 1.0), (f * 2.01, 0.35)], 0.45, 9) * 0.12))
    return _norm(_mix(4.4, parts), 0.9)

def build_sounds():
    S = {}
    t = _t(0.3)
    n = _noise(len(t))
    hi = _fft_filter(n, [(5500, 2500, 1.0)])
    mid = _fft_filter(n, [(2200, 900, 1.0)])
    cf = np.clip(t / 0.12, 0, 1)
    swish = _norm(hi * (1 - cf) + mid * cf) * (1 - np.exp(-t * 600)) * np.exp(-t * 13)
    ring = _ring([(3100, 1.0), (4650, 0.6), (6900, 0.35)], 0.3, 20) * 0.25
    S['slice'] = _norm(swish * 0.9 + ring, 0.85)
    S['select'] = _norm(_mix(0.6, [(0.0, _taiko(0.5, 150, 50) * 0.9), (0.06, _voice(0.32, 330, 230, [(850, 160, 1.0), (1300, 200, 0.8), (2700, 300, 0.3)], 9.0))]))
    t = _t(0.45)
    env = np.clip(t / 0.4, 0, 1) ** 2 * np.exp(-np.maximum(t - 0.4, 0) * 30)
    unsheath = _norm(_fft_filter(_noise(len(t)), [(4500, 2200, 1.0)])) * env * 0.7
    S['start'] = _norm(_mix(1.25, [(0.0, _taiko(0.6, 120, 42)), (0.0, unsheath), (0.36, _ring([(3300, 1.0), (4800, 0.6)], 0.5, 10) * 0.35), (0.42, _taiko(0.6, 140, 45) * 0.9), (0.44, _voice(0.65, 150, 112, [(500, 110, 1.0), (900, 160, 0.7), (2300, 300, 0.2)], 4.5))]))
    t = _t(0.9)
    boom = _lowpass(_noise(len(t)), 500) * np.exp(-t * 5)
    thump = np.sin(2 * np.pi * np.cumsum(40 + 80 * np.exp(-t * 14)) / SR) * np.exp(-t * 6)
    crackle = _fft_filter(_noise(len(t)), [(2500, 1500, 1.0)]) * np.exp(-t * 18)
    S['bomb'] = _norm(_norm(boom) + _norm(thump) * 0.9 + _norm(crackle) * 0.35)
    t = _t(1.0)
    gong = sum((a * np.sin(2 * np.pi * f * t) * np.exp(-t * k) for (f, a, k) in ((196, 1.0, 3.0), (294, 0.7, 3.6), (395, 0.6, 4.2), (588, 0.4, 5.0))))
    wh = _fft_filter(_noise(len(t)), [(1800, 900, 1.0)]) * np.clip(t / 0.35, 0, 1) * np.exp(-np.maximum(t - 0.35, 0) * 7)
    S['burst'] = _norm(_norm(gong) * 0.8 + _norm(wh) * 0.6)
    notes = [523.25, 587.33, 659.25, 783.99, 880.0, 1046.5]
    S['win'] = _norm(_mix(1.6, [(0.11 * i, _pluck(f, 0.9, 4.0)) for (i, f) in enumerate(notes)] + [(0.7, _pluck(1046.5, 0.9, 3.5) * 0.8)]))
    notes = [392.0, 349.23, 311.13, 261.63]
    S['lose'] = _norm(_mix(1.8, [(0.26 * i, _pluck(f, 0.9, 3.5)) for (i, f) in enumerate(notes)] + [(0.0, _taiko(0.6, 90, 40) * 0.8)]))
    t = _t(0.09)
    S['click'] = _norm((np.sin(2 * np.pi * 1100 * t) + 0.6 * np.sin(2 * np.pi * 1700 * t)) * np.exp(-t * 55), 0.7)
    t = _t(0.25)
    d1 = np.sin(2 * np.pi * 210 * t) * np.exp(-t * 40)
    S['locked'] = _norm(_mix(0.25, [(0.0, d1[:int(SR * 0.1)]), (0.11, d1[:int(SR * 0.1)] * 0.9)]), 0.7)
    S['celebrate'] = build_celebrate()
    S['music'] = build_music()
    return {k: v.astype(np.float32) for (k, v) in S.items()}

class Audio:

    def __init__(self, volume, muted):
        self.volume = volume
        self.muted = muted
        self.backend = None
        self.sounds = {}
        self.raw = build_sounds()
        self._ws_cache = {}
        self.music_chan = None
        self.music_paused = False
        if pygame is not None:
            try:
                try:
                    pygame.mixer.pre_init(SR, -16, 1, 512)
                    pygame.mixer.init(SR, -16, 1, 512, allowedchanges=0)
                except Exception:
                    pygame.mixer.init()
                ch = pygame.mixer.get_init()[2]
                pygame.mixer.set_num_channels(24)
                for (name, arr) in self.raw.items():
                    pcm = (arr * 32767).astype(np.int16)
                    if ch >= 2:
                        pcm = np.repeat(pcm[:, None], ch, axis=1).copy()
                    self.sounds[name] = pygame.mixer.Sound(buffer=pcm.tobytes())
                self.backend = 'pygame'
            except Exception:
                self.backend = None
        if self.backend is None and winsound is not None:
            self.backend = 'winsound'
        if self.backend is None:
            print('No audio backend. Install pygame:  pip install pygame')
        elif self.backend == 'winsound':
            print('Note: the in-game MUSIC needs pygame (pip install pygame). Sound effects still work.')

    def _eff(self):
        return max(0.0, min(1.0, self.volume)) ** 1.5

    def play(self, name):
        if self.muted or self.backend is None or self.volume <= 0.01:
            return
        eff = self._eff()
        try:
            if self.backend == 'pygame':
                chn = self.sounds[name].play()
                if chn is not None:
                    chn.set_volume(eff)
            else:
                step = max(1, int(round(eff * 10)))
                key = (name, step)
                path = self._ws_cache.get(key)
                if path is None:
                    path = os.path.join(tempfile.gettempdir(), f'fn_{name}_{step}.wav')
                    data = (self.raw[name] * (step / 10.0) * 32767).astype(np.int16)
                    with wave.open(path, 'wb') as w:
                        w.setnchannels(1)
                        w.setsampwidth(2)
                        w.setframerate(SR)
                        w.writeframes(data.tobytes())
                    self._ws_cache[key] = path
                winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception:
            pass

    def music_vol(self):
        if self.music_chan is not None:
            try:
                self.music_chan.set_volume(0.0 if self.muted else self._eff() * 0.45)
            except Exception:
                pass

    def music_start(self):
        if self.backend != 'pygame' or 'music' not in self.sounds:
            return
        try:
            if self.music_chan is not None and self.music_chan.get_busy():
                if self.music_paused:
                    self.music_chan.unpause()
                    self.music_paused = False
            else:
                self.music_chan = self.sounds['music'].play(loops=-1)
                self.music_paused = False
            self.music_vol()
        except Exception:
            pass

    def music_pause(self):
        if self.music_chan is not None and (not self.music_paused):
            try:
                self.music_chan.pause()
                self.music_paused = True
            except Exception:
                pass

    def music_stop(self):
        if self.music_chan is not None:
            try:
                self.music_chan.stop()
            except Exception:
                pass
            self.music_chan = None
            self.music_paused = False

def get_screen_size():
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass
        u = ctypes.windll.user32
        (w, h) = (int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1)))
        if w > 0 and h > 0:
            return (w, h)
    except Exception:
        pass
    try:
        import tkinter
        r = tkinter.Tk()
        r.withdraw()
        (w, h) = (int(r.winfo_screenwidth()), int(r.winfo_screenheight()))
        r.destroy()
        if w > 0 and h > 0:
            return (w, h)
    except Exception:
        pass
    return (1920, 1080)

def wrap_text_lines(text, scale, thick, maxw):
    (words, lines, cur) = (text.split(), [], '')
    for w in words:
        t = (cur + ' ' + w).strip()
        if cur and cv2.getTextSize(t, cv2.FONT_HERSHEY_DUPLEX, scale, thick)[0][0] > maxw:
            lines.append(cur)
            cur = w
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines

def rounded_rect(img, x, y, w, h, r, color, thickness):
    cv2.line(img, (x + r, y), (x + w - r, y), color, thickness, AA)
    cv2.line(img, (x + r, y + h), (x + w - r, y + h), color, thickness, AA)
    cv2.line(img, (x, y + r), (x, y + h - r), color, thickness, AA)
    cv2.line(img, (x + w, y + r), (x + w, y + h - r), color, thickness, AA)
    cv2.ellipse(img, (x + r, y + r), (r, r), 180, 0, 90, color, thickness, AA)
    cv2.ellipse(img, (x + w - r, y + r), (r, r), 270, 0, 90, color, thickness, AA)
    cv2.ellipse(img, (x + r, y + h - r), (r, r), 90, 0, 90, color, thickness, AA)
    cv2.ellipse(img, (x + w - r, y + h - r), (r, r), 0, 0, 90, color, thickness, AA)

def fill_round(img, x, y, w, h, r, color):
    cv2.rectangle(img, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(img, (x, y + r), (x + w, y + h - r), color, -1)
    for (cx, cy) in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
        cv2.circle(img, (cx, cy), r, color, -1, AA)

def build_preview_static():
    canvas = np.full((PH, PW, 3), CAM_BG, np.uint8)
    grad = np.linspace(0, 1, PH, dtype=np.float32)[:, None, None]
    canvas = (canvas.astype(np.float32) * (0.85 + 0.15 * (1 - grad))).astype(np.uint8)
    cv2.putText(canvas, 'CAMERA', (14, 22), cv2.FONT_HERSHEY_DUPLEX, 0.55, CAM_TITLE, 1, AA)
    cv2.putText(canvas, 'point with your index finger', (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 150, 135), 1, AA)
    return canvas
PREVIEW_STATIC = build_preview_static()
PREVIEW_WARM = np.full((IMG_H, IMG_W, 3), (30, 25, 20), np.uint8)

def starting_preview(msg='Starting camera...', sub=''):
    c = PREVIEW_STATIC.copy()
    cv2.putText(c, msg, (PW // 2 - 100, PH // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, CAM_TITLE, 1, AA)
    if sub:
        cv2.putText(c, sub, (PW // 2 - 100, PH // 2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 180, 255), 1, AA)
    return c

def render_preview(thumb, ntip, active):
    canvas = PREVIEW_STATIC.copy()
    thumb = cv2.GaussianBlur(thumb, (3, 3), 0)
    thumb = cv2.addWeighted(thumb, 0.97, PREVIEW_WARM, 0.03, 0)
    canvas[IMG_TOP:IMG_TOP + IMG_H, IMG_PAD:IMG_PAD + IMG_W] = thumb
    ax0 = int(IMG_PAD + ACTIVE_X[0] * IMG_W)
    ax1 = int(IMG_PAD + ACTIVE_X[1] * IMG_W)
    ay0 = int(IMG_TOP + ACTIVE_Y[0] * IMG_H)
    ay1 = int(IMG_TOP + ACTIVE_Y[1] * IMG_H)
    cv2.rectangle(canvas, (ax0, ay0), (ax1, ay1), (90, 200, 120), 1, AA)
    rounded_rect(canvas, IMG_PAD, IMG_TOP, IMG_W, IMG_H, 14, CAM_BORDER, 2)
    if ntip is not None:
        px = int(IMG_PAD + ntip[0] * IMG_W)
        py = int(IMG_TOP + ntip[1] * IMG_H)
        cv2.circle(canvas, (px, py), 11, CAM_ACCENT, 2, AA)
        cv2.circle(canvas, (px, py), 4, (255, 255, 255), -1, AA)
    dot = (PW - 22, 26)
    if active:
        cv2.circle(canvas, dot, 7, (40, 90, 60), -1, AA)
        cv2.circle(canvas, dot, 4, (60, 240, 120), -1, AA)
    else:
        cv2.circle(canvas, dot, 5, (70, 70, 80), -1, AA)
    return canvas

def _is_gray(fr):
    if fr is None or fr.ndim != 3 or fr.shape[2] < 3:
        return True
    a = fr[::8, ::8].astype(np.int16)
    return float(np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()) < 2.0

def _good_frame(cap, tries=40):
    (best, last) = (0.0, None)
    for _ in range(tries):
        (ok, fr) = cap.read()
        if ok and fr is not None and (getattr(fr, 'size', 0) > 0):
            last = fr
            best = max(best, float(fr.mean()))
            if best > 12.0:
                return (True, best, _is_gray(fr))
        time.sleep(0.04)
    return (False, best, _is_gray(last) if last is not None else False)

def open_camera(index):
    if os.name == 'nt':
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]
    order = [index] + [i for i in range(5) if i != index]
    gray_cam = None
    dark_cam = None
    for idx in order:
        for be in backends:
            for tweak in (True, False):
                try:
                    cap = cv2.VideoCapture(idx, be)
                except Exception:
                    continue
                if cap is None or not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    break
                if tweak:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                (ok, level, gray) = _good_frame(cap)
                kind = 'GRAY(IR)' if gray else 'color'
                print(f'  try camera index={idx} backend={be} tweak={tweak}: brightness={level:.1f} {kind}')
                if ok and (not gray):
                    print(f'Camera opened: index={idx} (color)')
                    for c in (gray_cam, dark_cam):
                        if c is not None:
                            c[0].release()
                    return (cap, idx)
                if ok and gray and (gray_cam is None):
                    gray_cam = (cap, idx)
                elif not ok and dark_cam is None:
                    dark_cam = (cap, idx)
                else:
                    cap.release()
    if gray_cam is not None:
        print('WARNING: only a GRAY (infrared) camera was found. Try CAM_INDEX = 1 or 2 for the color camera.')
        if dark_cam is not None:
            dark_cam[0].release()
        return gray_cam
    if dark_cam is not None:
        print('WARNING: camera opens but the image is BLACK')
        return dark_cam
    return (None, index)
_LUT_CACHE = {}

def auto_brighten(img, target=115.0):
    m = float(img[::8, ::8].mean())
    if m >= target or m < 1.0:
        return img
    g = math.log(m / 255.0) / math.log(target / 255.0)
    g = round(min(3.0, max(1.0, g)), 1)
    lut = _LUT_CACHE.get(g)
    if lut is None:
        lut = (255.0 * (np.arange(256) / 255.0) ** (1.0 / g)).astype(np.uint8)
        _LUT_CACHE[g] = lut
    return cv2.LUT(img, lut)

class OneEuro:

    def __init__(self, mincut=OE_MINCUT, beta=OE_BETA, dcut=OE_DCUT):
        (self.mincut, self.beta, self.dcut) = (mincut, beta, dcut)
        self.x = self.dx = self.t = None

    @staticmethod
    def _a(cut, dt):
        r = 2 * math.pi * cut * dt
        return r / (r + 1)

    def __call__(self, x, t):
        if self.x is None:
            (self.x, self.dx, self.t) = (x, 0.0, t)
            return x
        dt = max(t - self.t, 0.001)
        self.t = t
        d = (x - self.x) / dt
        self.dx += self._a(self.dcut, dt) * (d - self.dx)
        self.x += self._a(self.mincut + self.beta * abs(self.dx), dt) * (x - self.x)
        return self.x

class Tracker:

    def __init__(self, index):
        (self.cap, self.cam_index) = open_camera(index)
        self.lock = threading.Lock()
        self.fid = 0
        self.tip = None
        self.tip_t = 0.0
        self.active = False
        self.preview = None
        self.preview_id = 0
        self.ready = False
        self.err = ''
        self.black = False
        self._warm = 8
        (self._fx, self._fy) = (OneEuro(), OneEuro())
        self._prev = None
        self._last_preview = 0.0
        self.hands = None
        self.mode = 'skin'
        self.mp_err = MP_ERR
        if MP_HANDS is not None:
            try:
                self.hands = MP_HANDS.Hands(static_image_mode=False, max_num_hands=1, model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
                self.mode = 'mediapipe'
            except Exception as e:
                self.hands = None
                self.mode = 'skin'
                self.mp_err = repr(e)
        self._cands = [(i, b) for i in range(5) for b in (cv2.CAP_DSHOW, cv2.CAP_MSMF)] if os.name == 'nt' else [(i, cv2.CAP_ANY) for i in range(5)]
        self._slot = next((k for (k, (i, _)) in enumerate(self._cands) if i == self.cam_index), 0)
        self.running = self.cap is not None
        self.thread = None
        if self.running:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def switch_camera(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        old = self.cap
        n = len(self._cands)
        for k in range(1, n + 1):
            slot = (self._slot + k) % n
            (i, be) = self._cands[slot]
            try:
                cap = cv2.VideoCapture(i, be)
            except Exception:
                continue
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            (ok, level, gray) = _good_frame(cap, 25)
            if not ok:
                cap.release()
                continue
            (self._slot, self.cap, self.cam_index) = (slot, cap, i)
            self.reset()
            self.err = ''
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            if old is not None and old is not cap:
                threading.Thread(target=old.release, daemon=True).start()
            msg = f"Camera index {i} ({('GRAY/IR' if gray else 'color')})"
            print('Switched to:', msg)
            return msg
        self.running = old is not None
        if self.running:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
        print('No other camera found')
        return 'No other camera found'

    def reset(self):
        (self._fx, self._fy) = (OneEuro(), OneEuro())
        self._prev = None
        self._warm = 8
        self.ready = False

    def _mp_tip(self, small):
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        try:
            res = self.hands.process(rgb)
        except Exception as e:
            self.err = repr(e)
            return None
        if res is None or not res.multi_hand_landmarks:
            return None
        lm = res.multi_hand_landmarks[0].landmark

        def d(i):
            return math.hypot((lm[i].x - lm[0].x) * DW, (lm[i].y - lm[0].y) * DH)
        if STRICT_INDEX_ONLY:
            if d(8) < INDEX_EXT_RATIO * d(6):
                return None
            if d(8) < INDEX_DOMINANCE * max(d(12), d(16), d(20)):
                return None
        tip = lm[8]
        return (min(max(tip.x, 0.0), 1.0), min(max(tip.y, 0.0), 1.0))

    def _skin_tip(self, small):
        blur = cv2.GaussianBlur(small, (5, 5), 0)
        ycc = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycc, (0, 135, 85), (255, 175, 130))
        gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
        if self._prev is None:
            self._prev = gray
            return None
        diff = cv2.absdiff(gray, self._prev)
        self._prev = gray
        (_, motion) = cv2.threshold(diff, MOTION_THRESH, 255, cv2.THRESH_BINARY)
        if cv2.countNonZero(motion) > 0.4 * motion.size:
            return None
        motion = cv2.dilate(motion, None, iterations=3)
        mask = cv2.bitwise_and(skin, motion)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        (best, best_area) = (None, MIN_HAND_AREA)
        for c in cnts:
            a = cv2.contourArea(c)
            if a > best_area:
                (best, best_area) = (c, a)
        if best is None:
            return None
        pts = best[:, 0, :]
        top = pts[np.argmin(pts[:, 1])]
        return (float(top[0]) / DW, float(top[1]) / DH)

    def _process(self, frame, t, interval):
        self.black = float(frame[::16, ::16].mean()) < 6.0
        if frame.shape[1] != DW or frame.shape[0] != DH:
            frame = cv2.resize(frame, (DW, DH), interpolation=cv2.INTER_AREA)
        small = auto_brighten(cv2.flip(frame, 1))
        if self.hands is not None:
            raw = self._mp_tip(small)
        else:
            raw = self._skin_tip(small)
        (tip, ntip) = (None, None)
        if raw is not None:
            ntip = raw
            gx = (raw[0] - ACTIVE_X[0]) / (ACTIVE_X[1] - ACTIVE_X[0])
            gy = (raw[1] - ACTIVE_Y[0]) / (ACTIVE_Y[1] - ACTIVE_Y[0])
            gx = min(max(gx, 0.0), 1.0) * GW
            gy = min(max(gy, 0.0), 1.0) * GH
            tip = (self._fx(gx, t), self._fy(gy, t))
        else:
            (self._fx, self._fy) = (OneEuro(), OneEuro())
        if self._warm > 0:
            self._warm -= 1
            (tip, ntip) = (None, None)
            if self._warm == 0:
                self.ready = True
        active = tip is not None
        preview = None
        if t - self._last_preview >= interval:
            self._last_preview = t
            thumb = cv2.resize(small, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
            preview = render_preview(thumb, ntip, active)
        with self.lock:
            self.fid += 1
            self.tip = tip
            self.tip_t = t
            self.active = active
            if preview is not None:
                self.preview = preview
                self.preview_id += 1

    def _loop(self):
        interval = 1.0 / PREVIEW_HZ
        fails = 0
        while self.running:
            try:
                (ok, frame) = self.cap.read()
            except Exception as e:
                (ok, frame) = (False, None)
                self.err = repr(e)
            if not ok or frame is None:
                fails += 1
                if fails > 150:
                    self.err = 'no frames from camera'
                time.sleep(0.01)
                continue
            fails = 0
            try:
                self._process(frame, time.time(), interval)
                if self.err and self.err == 'no frames from camera':
                    self.err = ''
            except Exception as e:
                if self.err != repr(e):
                    print('Camera thread error:', repr(e))
                self.err = repr(e)
                time.sleep(0.01)

    def snapshot(self):
        with self.lock:
            return (self.fid, self.tip, self.tip_t, self.preview, self.preview_id)

    def stop(self):
        self.running = False

        def _close():
            try:
                if self.hands is not None:
                    self.hands.close()
            except Exception:
                pass
            try:
                if self.cap is not None:
                    self.cap.release()
            except Exception:
                pass
        t = threading.Thread(target=_close, daemon=True)
        t.start()
        t.join(timeout=1.0)

def gradient(top, mid, low, split=0.55):
    t = np.linspace(0, 1, GH)
    col = np.zeros((GH, 3), np.float32)
    for ch in range(3):
        col[:, ch] = np.interp(t, [0, split, 1], [top[ch], mid[ch], low[ch]])
    return np.repeat(col[:, None, :], GW, axis=1).astype(np.uint8)

def vignette(bg, k=0.6):
    (yy, xx) = np.ogrid[:GH, :GW]
    d = np.sqrt(((xx - GW / 2) / (GW / 2)) ** 2 + ((yy - GH / 2) / (GH / 2)) ** 2)
    v = 1.0 - k * np.clip(d - 0.45, 0, 1) ** 1.4
    return (bg * v[..., None]).astype(np.uint8)

def blend_color(bg, alpha, color):
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    out = bg.astype(np.float32) * (1 - a) + np.array(color, np.float32) * a
    return out.astype(np.uint8)

def ridge(base, amp, freqs, phase, step=8):
    xs = np.arange(0, GW + step, step)
    r = sum((a * np.sin(xs * f + phase * (i + 1)) for (i, (f, a)) in enumerate(freqs)))
    ys = GH * base - amp * GH * (0.5 + 0.5 * r)
    pts = np.array([[x, y] for (x, y) in zip(xs, ys)] + [[GW, GH], [0, GH]], np.int32)
    return (pts, np.array([[x, y] for (x, y) in zip(xs, ys)], np.int32))

def build_bg_sunset():
    (H, W) = (GH, GW)
    t = np.linspace(0, 1, H)
    stops = [0, 0.55, 1]
    (top, mid, low) = ((85, 20, 50), (125, 70, 215), (125, 175, 255))
    sky = np.zeros((H, 3), np.float32)
    for ch in range(3):
        sky[:, ch] = np.interp(t, stops, [top[ch], mid[ch], low[ch]])
    bg = np.repeat(sky[:, None, :], W, axis=1).astype(np.uint8)
    for _ in range(80):
        (x, y) = (random.randint(0, W - 1), random.randint(0, int(H * 0.4)))
        cv2.circle(bg, (x, y), random.choice([1, 1, 2]), (255, 255, 255), -1, AA)
    (sx, sy, sr) = (int(W * 0.72), int(H * 0.5), int(H * 0.13))
    glow = np.zeros_like(bg)
    cv2.circle(glow, (sx, sy), int(sr * 1.7), (70, 150, 255), -1, AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 45)
    bg = cv2.add(bg, glow)
    cv2.circle(bg, (sx, sy), sr, (175, 238, 255), -1, AA)
    layers = [((120, 70, 125), 0.6, 0.13), ((85, 45, 90), 0.7, 0.11), ((52, 28, 60), 0.82, 0.09)]
    xs = np.arange(0, W + 8, 8)
    for (i, (col, base, amp)) in enumerate(layers):
        ph = random.uniform(0, 6)
        rd = np.sin(xs * 0.006 + ph) * 0.6 + np.sin(xs * 0.017 + ph * 2) * 0.3 + np.sin(xs * 0.043 + ph * 3) * 0.1
        ys = H * base - amp * H * (0.5 + 0.5 * rd)
        pts = np.array([[x, y] for (x, y) in zip(xs, ys)] + [[W, H], [0, H]], np.int32)
        cv2.fillPoly(bg, [pts], col, AA)

    def bamboo(x, w, col):
        cv2.rectangle(bg, (x, 0), (x + w, H), col, -1)
        cv2.rectangle(bg, (x + w // 4, 0), (x + w // 4 + 3, H), tuple((min(255, c + 35) for c in col)), -1)
        y = random.randint(30, 80)
        while y < H:
            cv2.line(bg, (x - 2, y), (x + w + 2, y), tuple((max(0, c - 25) for c in col)), 4, AA)
            y += random.randint(70, 120)
    for x in (22, 66, 112):
        bamboo(x, random.randint(14, 20), (45, 105, 50))
    for x in (W - 134, W - 88, W - 40):
        bamboo(x, random.randint(14, 20), (45, 105, 50))
    for _ in range(14):
        side = random.choice([0, 1])
        x = random.randint(60, 190) if side == 0 else random.randint(W - 190, W - 60)
        y = random.randint(40, int(H * 0.8))
        ang = random.randint(-50, 50) + (0 if side == 0 else 180)
        cv2.ellipse(bg, (x, y), (38, 8), ang, 0, 360, (40, 120, 55), -1, AA)
    return vignette(bg, 0.6)

def _torii(bg, cx, gy, s, col):
    g = int(95 * s)
    pw = int(14 * s)
    ph = int(150 * s)
    for sx in (cx - g, cx + g):
        cv2.rectangle(bg, (sx - pw // 2, gy - ph), (sx + pw // 2, gy), col, -1)
    cv2.rectangle(bg, (cx - g - pw, gy - ph + int(38 * s)), (cx + g + pw, gy - ph + int(38 * s) + int(10 * s)), col, -1)
    top = np.array([[cx - g - int(45 * s), gy - ph - int(8 * s)], [cx - g - int(25 * s), gy - ph - int(24 * s)], [cx + g + int(25 * s), gy - ph - int(24 * s)], [cx + g + int(45 * s), gy - ph - int(8 * s)], [cx + g + int(30 * s), gy - ph + int(8 * s)], [cx - g - int(30 * s), gy - ph + int(8 * s)]], np.int32)
    cv2.fillPoly(bg, [top], col, AA)
    cv2.rectangle(bg, (cx - int(8 * s), gy - ph + int(8 * s)), (cx + int(8 * s), gy - ph + int(38 * s)), col, -1)

def _pine(bg, x, base, h, col):
    for i in range(4):
        w = int(h * (0.34 - i * 0.055))
        y0 = base - int(h * (0.25 * i))
        pts = np.array([[x - w, y0], [x + w, y0], [x, y0 - int(h * 0.42)]], np.int32)
        cv2.fillPoly(bg, [pts], col, AA)
    cv2.rectangle(bg, (x - 3, base), (x + 3, base + int(h * 0.12)), col, -1)

def build_bg_night():
    (H, W) = (GH, GW)
    bg = gradient((55, 18, 8), (110, 60, 28), (165, 115, 70), 0.6)
    for _ in range(170):
        (x, y) = (random.randint(0, W - 1), random.randint(0, int(H * 0.55)))
        b = random.randint(150, 255)
        cv2.circle(bg, (x, y), random.choice([1, 1, 1, 2]), (b, b, b), -1, AA)
    for _ in range(10):
        (x, y) = (random.randint(0, W - 1), random.randint(0, int(H * 0.4)))
        cv2.line(bg, (x - 5, y), (x + 5, y), (255, 255, 255), 1, AA)
        cv2.line(bg, (x, y - 5), (x, y + 5), (255, 255, 255), 1, AA)
    (mx, my, mr) = (int(W * 0.27), int(H * 0.3), int(H * 0.12))
    glow = np.zeros_like(bg)
    cv2.circle(glow, (mx, my), int(mr * 2.0), (190, 150, 90), -1, AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 50)
    bg = cv2.add(bg, glow)
    cv2.circle(bg, (mx, my), mr, (232, 244, 250), -1, AA)
    for (dx, dy, rr) in ((-0.35, -0.2, 0.2), (0.3, 0.1, 0.15), (-0.05, 0.4, 0.12), (0.4, -0.4, 0.1)):
        cv2.circle(bg, (mx + int(dx * mr), my + int(dy * mr)), int(rr * mr), (205, 226, 238), -1, AA)
    layers = [((125, 85, 55), 0.6, 0.17), ((88, 55, 35), 0.69, 0.13), ((58, 34, 24), 0.77, 0.1)]
    for (i, (col, base, amp)) in enumerate(layers):
        ph = random.uniform(0, 6)
        (poly, edge) = ridge(base, amp, [(0.007, 0.6), (0.019, 0.3), (0.05, 0.1)], ph)
        cv2.fillPoly(bg, [poly], col, AA)
        if i < 2:
            cv2.polylines(bg, [edge], False, (240, 230, 220) if i == 0 else (200, 190, 180), 2, AA)
    gy = int(H * 0.8)
    lake = bg[gy:]
    lake[:] = (lake * 0.35 + np.array((60, 34, 16), np.float32) * 0.65).astype(np.uint8)
    for i in range(14):
        yy = gy + 6 + i * 11
        if yy >= H:
            break
        wdt = int(60 - i * 3) + random.randint(-8, 8)
        if wdt > 6:
            cv2.line(bg, (mx - wdt, yy), (mx + wdt, yy), (225, 235, 240), 2, AA)
    for _ in range(40):
        (x, y) = (random.randint(0, W), random.randint(gy + 4, H - 2))
        cv2.line(bg, (x, y), (x + random.randint(10, 40), y), (140, 100, 70), 1, AA)
    _torii(bg, int(W * 0.75), gy + 2, 1.0, (35, 35, 170))
    for (x, h) in ((40, 190), (95, 150), (150, 120)):
        _pine(bg, x, gy, h, (22, 30, 18))
    for (x, h) in ((W - 40, 170), (W - 100, 130)):
        _pine(bg, x, gy, h, (22, 30, 18))
    return vignette(bg, 0.65)

def build_bg_volcano():
    (H, W) = (GH, GW)
    bg = gradient((28, 14, 38), (40, 45, 150), (25, 110, 245), 0.62)
    glow = np.zeros_like(bg)
    cv2.circle(glow, (int(W * 0.5), int(H * 0.6)), int(H * 0.55), (0, 110, 255), -1, AA)
    bg = cv2.add(bg, cv2.GaussianBlur(glow, (0, 0), 70))
    for _ in range(60):
        cv2.circle(bg, (random.randint(0, W - 1), random.randint(0, int(H * 0.3))), 1, (180, 180, 220), -1, AA)
    for (col, base, amp) in (((30, 25, 90), 0.62, 0.15), ((22, 18, 55), 0.72, 0.12)):
        (poly, _) = ridge(base, amp, [(0.008, 0.6), (0.022, 0.3), (0.06, 0.1)], random.uniform(0, 6))
        cv2.fillPoly(bg, [poly], col, AA)
    cx = int(W * 0.5)
    crater_y = int(H * 0.34)
    volc = np.array([[int(W * 0.14), H], [int(W * 0.33), int(H * 0.52)], [int(W * 0.42), int(H * 0.4)], [cx - int(W * 0.05), crater_y], [cx + int(W * 0.05), crater_y], [int(W * 0.58), int(H * 0.4)], [int(W * 0.67), int(H * 0.52)], [int(W * 0.86), H]], np.int32)
    cv2.fillPoly(bg, [volc], (22, 16, 30), AA)
    lava_layer = np.zeros_like(bg)
    cv2.ellipse(lava_layer, (cx, crater_y), (int(W * 0.05), int(H * 0.018)), 0, 0, 360, (40, 170, 255), -1, AA)
    streams = []
    for sx in (-0.03, 0.0, 0.03):
        pts = [(cx + int(sx * W), crater_y)]
        (x, y) = pts[0]
        for _ in range(7):
            x += random.randint(-18, 18) + int(sx * 250 / 7)
            y += random.randint(25, 45)
            pts.append((x, y))
        streams.append(np.array(pts, np.int32))
    for s in streams:
        cv2.polylines(lava_layer, [s], False, (30, 140, 255), 5, AA)
    for _ in range(26):
        (x, y) = (random.randint(0, W), random.randint(int(H * 0.88), H - 4))
        pts = [(x, y)]
        for _ in range(5):
            x += random.randint(-30, 30)
            y += random.randint(-4, 6)
            pts.append((x, min(H - 1, max(int(H * 0.86), y))))
        cv2.polylines(lava_layer, [np.array(pts, np.int32)], False, (20, 130, 255), 2, AA)
    g = cv2.GaussianBlur(lava_layer, (0, 0), 9)
    bg = cv2.add(bg, g)
    mask = lava_layer.any(axis=2)
    bg[mask] = lava_layer[mask]
    for s in streams:
        cv2.polylines(bg, [s], False, (150, 230, 255), 1, AA)
    alpha = np.zeros((H, W), np.uint8)
    for _ in range(16):
        x = int(W * 0.5) + random.randint(-170, 170)
        y = random.randint(0, int(H * 0.32))
        cv2.ellipse(alpha, (x, y), (random.randint(70, 170), random.randint(18, 42)), random.randint(-8, 8), 0, 360, 255, -1, AA)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 22)
    bg = blend_color(bg, (alpha * 0.75).astype(np.uint8), (30, 22, 42))
    rock = [[0, H]]
    x = 0
    while x <= W + 40:
        rock.append([x, int(H * 0.93) - random.randint(0, 38)])
        x += random.randint(25, 60)
    rock += [[W, H]]
    cv2.fillPoly(bg, [np.array(rock, np.int32)], (14, 10, 18), AA)
    return vignette(bg, 0.65)

def build_bg_arcade():
    (H, W) = (GH, GW)
    bg = gradient((190, 150, 40), (215, 205, 110), (180, 235, 255), 0.5)
    (sx, sy, sr) = (int(W * 0.5), int(H * 0.5), int(H * 0.11))
    glow = np.zeros_like(bg)
    cv2.circle(glow, (sx, sy), int(sr * 2.2), (120, 220, 255), -1, AA)
    bg = cv2.add(bg, cv2.GaussianBlur(glow, (0, 0), 45))
    cv2.circle(bg, (sx, sy), sr, (200, 245, 255), -1, AA)
    alpha = np.zeros((H, W), np.uint8)
    for _ in range(7):
        (cx, cy) = (random.randint(60, W - 60), random.randint(30, int(H * 0.4)))
        for k in range(4):
            cv2.ellipse(alpha, (cx + k * 34 - 50, cy + random.randint(-6, 6)), (random.randint(34, 58), random.randint(12, 22)), 0, 0, 360, 255, -1, AA)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 5)
    bg = blend_color(bg, (alpha * 0.85).astype(np.uint8), (255, 255, 255))
    for _ in range(6):
        (x, y) = (random.randint(80, W - 80), random.randint(40, int(H * 0.35)))
        cv2.line(bg, (x - 8, y - 4), (x, y), (60, 50, 40), 2, AA)
        cv2.line(bg, (x, y), (x + 8, y - 4), (60, 50, 40), 2, AA)
    for (col, base, amp) in (((120, 185, 85), 0.68, 0.1), ((85, 150, 55), 0.77, 0.09), ((55, 112, 38), 0.87, 0.08)):
        (poly, _) = ridge(base, amp, [(0.006, 0.6), (0.016, 0.3), (0.04, 0.1)], random.uniform(0, 6))
        cv2.fillPoly(bg, [poly], col, AA)
    return vignette(bg, 0.5)

def build_bg_impossible():
    (H, W) = (GH, GW)
    bg = gradient((15, 5, 38), (22, 22, 150), (28, 55, 235), 0.6)
    (mx, my, mr) = (int(W * 0.5), int(H * 0.36), int(H * 0.22))
    glow = np.zeros_like(bg)
    cv2.circle(glow, (mx, my), int(mr * 1.9), (20, 30, 235), -1, AA)
    bg = cv2.add(bg, cv2.GaussianBlur(glow, (0, 0), 55))
    layer = bg.copy()
    draw_evil_face(layer, mx, my + 15, mr, 0.0)
    bg = cv2.addWeighted(bg, 0.62, layer, 0.38, 0)
    for _ in range(40):
        cv2.circle(bg, (random.randint(0, W - 1), random.randint(0, int(H * 0.3))), 1, (170, 170, 230), -1, AA)
    for (col, base, amp) in (((25, 10, 75), 0.66, 0.15), ((14, 6, 42), 0.78, 0.12)):
        (poly, _) = ridge(base, amp, [(0.008, 0.6), (0.022, 0.3), (0.06, 0.1)], random.uniform(0, 6))
        cv2.fillPoly(bg, [poly], col, AA)
    for _ in range(9):
        (ex, ey) = (random.randint(30, W - 60), random.randint(int(H * 0.7), int(H * 0.86)))
        cv2.ellipse(bg, (ex, ey), (6, 3), 20, 0, 360, (0, 230, 255), -1, AA)
        cv2.ellipse(bg, (ex + 18, ey), (6, 3), -20, 0, 360, (0, 230, 255), -1, AA)
    lava = np.zeros_like(bg)
    for _ in range(24):
        (x, y) = (random.randint(0, W), random.randint(int(H * 0.88), H - 4))
        pts = [(x, y)]
        for _ in range(5):
            x += random.randint(-30, 30)
            y += random.randint(-4, 6)
            pts.append((x, min(H - 1, max(int(H * 0.86), y))))
        cv2.polylines(lava, [np.array(pts, np.int32)], False, (20, 120, 255), 2, AA)
    bg = cv2.add(bg, cv2.GaussianBlur(lava, (0, 0), 7))
    mask = lava.any(axis=2)
    bg[mask] = lava[mask]
    x = -20
    while x < W + 40:
        (wdt, hgt) = (random.randint(40, 70), random.randint(45, 95))
        cv2.fillPoly(bg, [np.array([[x, H], [x + wdt // 2, H - hgt], [x + wdt, H]], np.int32)], (8, 4, 14), AA)
        x += wdt - 6
    return vignette(bg, 0.7)

def segment_circle_intersect(x1, y1, x2, y2, cx, cy, r):
    (dx, dy) = (x2 - x1, y2 - y1)
    (fx, fy) = (x1 - cx, y1 - cy)
    a = dx * dx + dy * dy
    if a < 1e-06:
        return (x1 - cx) ** 2 + (y1 - cy) ** 2 <= r * r
    b = 2 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4 * a * c
    if disc < 0:
        return False
    disc = math.sqrt(disc)
    t1 = (-b - disc) / (2 * a)
    t2 = (-b + disc) / (2 * a)
    return 0.0 <= t1 <= 1.0 or 0.0 <= t2 <= 1.0 or (t1 < 0 and t2 > 1)

class Fruit:

    def __init__(self, bomb_chance, x=None, burst=False):
        self.bomb = random.random() < bomb_chance
        self.kind = 'bomb' if self.bomb else random.choice(KINDS)
        self.r = int(random.randint(40, 54) * K)
        self.x = x if x is not None else random.randint(int(GW * 0.18), int(GW * 0.82))
        self.y = GH + self.r
        self.vx = random.uniform(-3, 3) * K
        if self.x < GW * 0.3:
            self.vx = abs(self.vx)
        elif self.x > GW * 0.7:
            self.vx = -abs(self.vx)
        self.vy = -(random.uniform(19.5, 24) if burst else random.uniform(19, 23)) * K
        self.angle = random.uniform(0, 360)
        self.spin = random.uniform(-4, 4)
        self.age = 0.0

    def update(self, step):
        self.vy += GRAVITY * K * step
        self.x += self.vx * step
        self.y += self.vy * step
        self.angle += self.spin * step
        self.age += step

    def draw(self, img):
        c = (int(self.x), int(self.y))
        r = self.r
        if self.bomb:
            cv2.circle(img, c, r, (30, 30, 30), -1, AA)
            cv2.circle(img, (c[0] - r // 3, c[1] - r // 3), r // 4, (85, 85, 85), -1, AA)
            cv2.circle(img, c, r, (120, 120, 120), 2, AA)
            (fx, fy) = (c[0] + r // 2, c[1] - r + 4)
            cv2.line(img, (c[0] + r // 4, c[1] - r + 6), (fx + 8, fy - 16), (60, 100, 140), 4, AA)
            cv2.circle(img, (fx + 8, fy - 18), random.randint(5, 9), (0, 200, 255), -1, AA)
            cv2.circle(img, (fx + 8, fy - 18), 3, (255, 255, 255), -1, AA)
            return
        (skin, flesh, rim) = SKIN[self.kind]
        a = math.radians(self.angle) - math.pi / 2
        (ux, uy) = (math.cos(a), math.sin(a))
        if self.kind == 'lemon':
            cv2.ellipse(img, c, (r, int(r * 0.82)), self.angle, 0, 360, skin, -1, AA)
            cv2.ellipse(img, c, (r, int(r * 0.82)), self.angle, 0, 360, rim, 2, AA)
        else:
            cv2.circle(img, c, r, skin, -1, AA)
            if self.kind == 'watermelon':
                for i in range(3):
                    cv2.ellipse(img, c, (r, int(r * 0.5)), self.angle + i * 60, 0, 360, (30, 95, 22), 3, AA)
            cv2.circle(img, c, r, rim, 2, AA)
            if self.kind == 'apple':
                p0 = (int(c[0] + ux * r * 0.6), int(c[1] + uy * r * 0.6))
                p1 = (int(c[0] + ux * r * 1.18), int(c[1] + uy * r * 1.18))
                cv2.line(img, p0, p1, (30, 60, 90), 4, AA)
                cv2.ellipse(img, (p1[0] + 8, p1[1] + 2), (13, 6), self.angle, 0, 360, (50, 170, 60), -1, AA)
            elif self.kind == 'orange':
                p = (int(c[0] + ux * r * 0.9), int(c[1] + uy * r * 0.9))
                cv2.circle(img, p, max(3, r // 8), (40, 140, 40), -1, AA)
        cv2.ellipse(img, (c[0] - r // 3, c[1] - r // 3), (r // 5, r // 8), 40, 0, 360, (255, 255, 255), -1, AA)

class Half:

    def __init__(self, f, side, ang):
        (self.x, self.y, self.r, self.kind) = (f.x, f.y, f.r, f.kind)
        self.angle = ang + (0 if side == 1 else 180)
        (nx, ny) = (-math.sin(math.radians(ang)), math.cos(math.radians(ang)))
        self.vx = f.vx + nx * 4.5 * side * K
        self.vy = f.vy * 0.3 + ny * 4.5 * side * K
        self.spin = 5 * side
        self.life = 1.0

    def update(self, step):
        self.vy += GRAVITY * K * step
        self.x += self.vx * step
        self.y += self.vy * step
        self.angle += self.spin * step
        self.life -= 0.01 * step

    def draw(self, img):
        c = (int(self.x), int(self.y))
        r = self.r
        (skin, flesh, rim) = SKIN[self.kind]
        cv2.ellipse(img, c, (r, r), self.angle, 0, 180, skin, -1, AA)
        r2 = int(r * 0.86)
        cv2.ellipse(img, c, (r2, r2), self.angle, 0, 180, rim, -1, AA)
        r3 = int(r * 0.76)
        cv2.ellipse(img, c, (r3, r3), self.angle, 0, 180, flesh, -1, AA)
        (ca, sa) = (math.cos(math.radians(self.angle)), math.sin(math.radians(self.angle)))

        def rot(dx, dy):
            return (int(c[0] + dx * ca - dy * sa), int(c[1] + dx * sa + dy * ca))
        if self.kind == 'watermelon':
            for (dx, dy) in [(-0.4, 0.3), (0.0, 0.55), (0.4, 0.3), (-0.2, 0.15), (0.2, 0.15)]:
                cv2.ellipse(img, rot(dx * r, dy * r), (4, 2), self.angle + 70, 0, 360, (25, 25, 25), -1, AA)
        elif self.kind in ('orange', 'lemon'):
            for deg in range(20, 180, 28):
                e = math.radians(deg)
                cv2.line(img, c, rot(math.cos(e) * r3, math.sin(e) * r3), rim, 2, AA)
        elif self.kind == 'kiwi':
            cv2.ellipse(img, c, (r // 5, r // 5), self.angle, 0, 180, (230, 245, 235), -1, AA)
            for deg in range(15, 180, 25):
                e = math.radians(deg)
                cv2.circle(img, rot(math.cos(e) * r * 0.45, math.sin(e) * r * 0.45), 2, (20, 20, 20), -1, AA)
        elif self.kind == 'apple':
            cv2.ellipse(img, rot(0, r * 0.3), (r // 5, r // 4), self.angle, 0, 360, (120, 170, 200), -1, AA)
            cv2.circle(img, rot(-r * 0.06, r * 0.3), 2, (20, 40, 60), -1, AA)
            cv2.circle(img, rot(r * 0.06, r * 0.3), 2, (20, 40, 60), -1, AA)

class Splash:

    def __init__(self, x, y, color):
        self.p = []
        for _ in range(16):
            a = random.uniform(0, math.tau)
            s = random.uniform(3, 11) * K
            self.p.append([x, y, math.cos(a) * s, math.sin(a) * s])
        self.color = color
        self.life = 1.0

    def update(self, step):
        for q in self.p:
            q[0] += q[2] * step
            q[1] += q[3] * step
            q[3] += 0.35 * step
        self.life -= 0.035 * step

    def draw(self, img):
        for q in self.p:
            cv2.circle(img, (int(q[0]), int(q[1])), max(1, int(6 * self.life)), self.color, -1, AA)

class Flash:

    def __init__(self, x, y, ang, r):
        e = math.radians(ang)
        d = r * 1.8
        self.a = (int(x - math.cos(e) * d), int(y - math.sin(e) * d))
        self.b = (int(x + math.cos(e) * d), int(y + math.sin(e) * d))
        self.life = 1.0

    def update(self, step):
        self.life -= 0.12 * step

    def draw(self, img):
        t = max(1, int(10 * self.life))
        cv2.line(img, self.a, self.b, (255, 255, 255), t, AA)
        cv2.line(img, self.a, self.b, (255, 220, 120), max(1, t // 2), AA)

class Confetti:
    COLS = [(0, 215, 255), (60, 60, 235), (80, 210, 90), (240, 150, 60), (210, 90, 220), (255, 255, 255), (0, 160, 255)]

    def __init__(self):
        self.reset(True)

    def reset(self, first=False):
        self.x = random.uniform(0, GW)
        self.y = random.uniform(-GH, 0) if first else random.uniform(-40, -5)
        self.vx = random.uniform(-1.0, 1.0)
        self.vy = random.uniform(2.5, 6.0)
        self.w = random.uniform(5, 10)
        self.h = random.uniform(3, 7)
        self.rot = random.uniform(0, 360)
        self.spin = random.uniform(-6, 6)
        self.phase = random.uniform(0, 6.28)
        self.color = random.choice(self.COLS)

    def update(self, step):
        self.y += self.vy * step
        self.x += (self.vx + 0.8 * math.sin(self.phase)) * step
        self.phase += 0.12 * step
        self.rot += self.spin * step
        if self.y > GH + 20:
            self.reset()

    def draw(self, img):
        (c, s) = (math.cos(math.radians(self.rot)), math.sin(math.radians(self.rot)))
        hh = self.h * abs(math.cos(self.phase)) + 1.0
        pts = []
        for (dx, dy) in ((-self.w, -hh), (self.w, -hh), (self.w, hh), (-self.w, hh)):
            pts.append([int(self.x + dx * c - dy * s), int(self.y + dx * s + dy * c)])
        cv2.fillConvexPoly(img, np.array(pts, np.int32), self.color, AA)

class Particles:
    CFG = {'petal': dict(n=22, col=[(205, 170, 255), (190, 150, 250)], vy=(0.3, 0.9), up=False, size=(3, 6), flat=True, sway=0.5, vx=(-0.5, -0.1)), 'snow': dict(n=70, col=[(255, 255, 255), (235, 225, 215)], vy=(0.4, 1.2), up=False, size=(1.5, 3.5), flat=False, sway=0.6, vx=(-0.3, 0.1)), 'ember': dict(n=50, col=[(0, 140, 255), (40, 190, 255), (0, 90, 230)], vy=(0.7, 2.0), up=True, size=(1.5, 3.5), flat=False, sway=0.5, vx=(-0.2, 0.4)), 'leaf': dict(n=16, col=[(90, 210, 110), (60, 170, 90)], vy=(0.4, 1.0), up=False, size=(4, 7), flat=True, sway=0.7, vx=(-0.6, -0.1)), 'hell': dict(n=85, col=[(30, 40, 255), (0, 0, 220), (40, 90, 255)], vy=(1.0, 2.8), up=True, size=(1.5, 4.0), flat=False, sway=0.5, vx=(-0.3, 0.5))}

    def __init__(self, kind):
        self.cfg = self.CFG[kind]
        self.p = [self._new(True) for _ in range(self.cfg['n'])]

    def _new(self, anywhere=False):
        c = self.cfg
        y = random.uniform(0, GH) if anywhere else GH + 10 if c['up'] else -10
        return [random.uniform(0, GW), y, random.uniform(*c['vx']), random.uniform(*c['vy']), random.uniform(*c['size']), random.uniform(0, 6), random.choice(c['col'])]

    def update_draw(self, img, step):
        c = self.cfg
        for q in self.p:
            q[5] += 0.05 * step
            q[0] += (q[2] + math.sin(q[5]) * c['sway']) * step
            q[1] += (-q[3] if c['up'] else q[3]) * step
            if q[1] > GH + 12 or q[1] < -12 or q[0] < -12 or (q[0] > GW + 12):
                q[:] = self._new()
            pos = (int(q[0]), int(q[1]))
            if c['flat']:
                cv2.ellipse(img, pos, (int(q[4]), max(1, int(q[4] * 0.55))), math.degrees(q[5]), 0, 360, q[6], -1, AA)
            else:
                cv2.circle(img, pos, max(1, int(q[4])), q[6], -1, AA)
HEART = np.array([[16 * math.sin(t) ** 3, -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))] for t in np.linspace(0, math.tau, 30)], np.float32) / 17.0

def draw_heart(img, cx, cy, s, color):
    pts = (HEART * s + np.array([cx, cy])).astype(np.int32)
    cv2.fillPoly(img, [pts], color, AA)
    cv2.polylines(img, [pts], True, (255, 255, 255), 2, AA)

def put_text(img, text, org, scale=1.0, color=(255, 255, 255), thick=2, center=False):
    font = cv2.FONT_HERSHEY_DUPLEX
    if center:
        ((tw, th), _) = cv2.getTextSize(text, font, scale, thick)
        org = (org[0] - tw // 2, org[1] + th // 2)
    cv2.putText(img, text, (org[0] + 2, org[1] + 2), font, scale, (0, 0, 0), thick + 3, AA)
    cv2.putText(img, text, org, font, scale, color, thick, AA)

def text_w(text, scale, thick):
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)[0][0]

def draw_infinity(img, cx, cy, a, color, th=4):
    t = np.linspace(0, math.tau, 90)
    d = 1 + np.sin(t) ** 2
    pts = np.stack([cx + a * np.cos(t) / d, cy + a * 0.9 * np.sin(t) * np.cos(t) / d], 1).astype(np.int32)
    cv2.polylines(img, [pts + 2], True, (0, 0, 0), th + 2, AA)
    cv2.polylines(img, [pts], True, color, th, AA)

def draw_lock(img, cx, cy, s=1.0):
    (w, h) = (int(34 * s), int(26 * s))
    col = (225, 225, 235)
    cv2.ellipse(img, (cx, cy), (int(w * 0.32), int(h * 0.95)), 0, 180, 360, col, max(2, int(5 * s)), AA)
    cv2.rectangle(img, (cx - w // 2, cy), (cx + w // 2, cy + h), col, -1)
    cv2.circle(img, (cx, cy + h // 2), max(2, int(4 * s)), (70, 55, 70), -1, AA)

def draw_check(img, cx, cy, r):
    cv2.circle(img, (cx, cy), r, (70, 200, 110), -1, AA)
    cv2.circle(img, (cx, cy), r, (255, 255, 255), 2, AA)
    pts = np.array([[cx - r * 0.45, cy + r * 0.0], [cx - r * 0.1, cy + r * 0.38], [cx + r * 0.5, cy - r * 0.35]], np.int32)
    cv2.polylines(img, [pts], False, (255, 255, 255), 3, AA)

def draw_gear(img, cx, cy, r, color=(255, 255, 255)):
    for k in range(8):
        a = k * math.pi / 4
        p1 = (int(cx + math.cos(a) * r * 0.62), int(cy + math.sin(a) * r * 0.62))
        p2 = (int(cx + math.cos(a) * r * 1.05), int(cy + math.sin(a) * r * 1.05))
        cv2.line(img, p1, p2, color, max(3, int(r * 0.34)), AA)
    cv2.circle(img, (cx, cy), int(r * 0.74), color, max(2, int(r * 0.3)), AA)
    cv2.circle(img, (cx, cy), max(2, int(r * 0.26)), color, -1, AA)

def draw_sword(img, vol, muted):
    (x, y, bx, tx) = (SW_X, SW_Y, SW_BX, SW_TX)
    blade = np.array([[bx, y - 9], [tx - 55, y - 9], [tx, y - 5], [tx - 48, y + 9], [bx, y + 9]], np.int32)
    cv2.fillPoly(img, [blade], (115, 105, 100), AA)
    vx = int(bx + vol * (tx - bx))
    if vol > 0.005 and (not muted):
        layer = img[y - 16:y + 16].copy()
        sh = np.array([[px, py - (y - 16)] for (px, py) in blade], np.int32)
        cv2.fillPoly(layer, [sh], (250, 242, 228), AA)
        cv2.line(layer, (bx, 10), (tx - 60, 10), (255, 255, 255), 2, AA)
        cv2.line(layer, (bx, 19), (tx - 50, 19), (215, 200, 170), 1, AA)
        cv2.line(layer, (bx, 7), (tx - 55, 7), (120, 220, 255), 1, AA)
        img[y - 16:y + 16, bx:vx] = layer[:, bx:vx]
    cv2.polylines(img, [blade], True, (60, 55, 55), 1, AA)
    cv2.rectangle(img, (x + 10, y - 10), (x + 105, y + 10), (30, 48, 95), -1)
    for k in range(x + 16, x + 100, 14):
        cv2.line(img, (k, y - 10), (k + 8, y + 10), (90, 130, 200), 2, AA)
        cv2.line(img, (k + 8, y - 10), (k, y + 10), (70, 105, 170), 1, AA)
    cv2.circle(img, (x + 6, y), 12, (60, 190, 230), -1, AA)
    cv2.circle(img, (x + 6, y), 12, (20, 90, 140), 2, AA)
    cv2.rectangle(img, (x + 117, y - 10), (bx + 4, y + 10), (60, 190, 230), -1)
    cv2.ellipse(img, (x + 111, y), (9, 28), 0, 0, 360, (45, 160, 215), -1, AA)
    cv2.ellipse(img, (x + 111, y), (9, 28), 0, 0, 360, (20, 90, 140), 2, AA)
    col = (110, 110, 120) if muted else (60, 60, 235)
    cv2.circle(img, (vx, y), 11, col, -1, AA)
    cv2.circle(img, (vx, y), 11, (255, 255, 255), 2, AA)
    if muted:
        cv2.line(img, (x - 10, y - 34), (tx + 6, y + 34), (60, 60, 255), 5, AA)

def draw_evil_face(img, cx, cy, r, t=0.0):
    (cx, cy, r) = (int(cx), int(cy), int(r))
    for s in (-1, 1):
        horn = np.array([[cx + s * 0.3 * r, cy - 0.85 * r], [cx + s * 0.98 * r, cy - 1.45 * r], [cx + s * 0.85 * r, cy - 0.4 * r]], np.int32)
        cv2.fillPoly(img, [horn], (20, 15, 90), AA)
        cv2.polylines(img, [horn], True, (5, 5, 40), 2, AA)
    for i in range(10):
        k = i / 9.0
        col = (int(10 + 40 * k), int(10 + 40 * k), int(110 + 135 * k))
        cv2.circle(img, (cx - int(0.18 * r * k), cy - int(0.18 * r * k)), int(r * (1 - 0.7 * k)), col, -1, AA)
    cv2.circle(img, (cx, cy), r, (5, 5, 60), 3, AA)
    for s in (-1, 1):
        (ex, ey) = (cx + s * int(0.38 * r), cy - int(0.1 * r))
        ang = -25 * s
        cv2.ellipse(img, (ex, ey), (int(0.25 * r), int(0.13 * r)), ang, 0, 360, (0, 235, 255), -1, AA)
        cv2.ellipse(img, (ex, ey), (int(0.25 * r), int(0.13 * r)), ang, 0, 360, (0, 0, 0), 2, AA)
        cv2.ellipse(img, (ex, ey), (max(1, int(0.035 * r)), int(0.11 * r)), ang, 0, 360, (0, 0, 0), -1, AA)
        cv2.line(img, (cx + s * int(0.72 * r), cy - int(0.5 * r)), (cx + s * int(0.1 * r), cy - int(0.22 * r)), (10, 5, 30), max(3, int(0.09 * r)), AA)
    m = 1.0 + 0.15 * math.sin(t * 13)
    my = cy + int(0.2 * r)
    (mw, mh) = (int(0.66 * r), int(0.52 * r * m))
    cv2.ellipse(img, (cx, my), (mw, mh), 0, 0, 180, (10, 0, 25), -1, AA)
    cv2.ellipse(img, (cx, my + int(0.34 * mh)), (int(0.3 * r), max(2, int(0.14 * mh))), 0, 0, 360, (90, 70, 220), -1, AA)
    for i in range(7):
        x = cx + int((-0.85 + 1.7 * i / 6.0) * mw)
        hw = max(2, int(0.135 * mw))
        th = int(r * (0.22 - 0.03 * abs(i - 3)))
        cv2.fillConvexPoly(img, np.array([[x - hw, my], [x + hw, my], [x, my + th]], np.int32), (240, 240, 245), AA)
    for i in range(4):
        x = cx + int((-0.6 + 1.2 * i / 3.0) * mw)
        by = my + int(mh * math.sqrt(max(0.0, 1 - ((x - cx) / float(mw)) ** 2)))
        hw = max(2, int(0.09 * mw))
        cv2.fillConvexPoly(img, np.array([[x - hw, by], [x + hw, by], [x, by - int(0.12 * r)]], np.int32), (235, 235, 240), AA)
    cv2.ellipse(img, (cx, my), (mw, mh), 0, 0, 180, (5, 0, 15), 3, AA)
    cv2.line(img, (cx - mw, my), (cx + mw, my), (5, 0, 15), 3, AA)
    for s in (-1, 1):
        dy = int(0.1 * r * (t * 2.0 % 1.0))
        cv2.circle(img, (cx + s * int(0.64 * r), cy + int(0.04 * r) + dy), max(2, int(0.05 * r)), (255, 230, 120), -1, AA)

def draw_star(img, cx, cy, r, color, ang=0.0):
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.45
        a = ang - math.pi / 2 + i * math.pi / 5
        pts.append((int(cx + rr * math.cos(a)), int(cy + rr * math.sin(a))))
    p = np.array(pts, np.int32)
    cv2.fillPoly(img, [p], color, AA)
    cv2.polylines(img, [p], True, (255, 255, 255), 1, AA)

def draw_glint(img, cx, cy, s):
    cv2.line(img, (cx - s, cy), (cx + s, cy), (255, 255, 255), 2, AA)
    cv2.line(img, (cx, cy - s), (cx, cy + s), (255, 255, 255), 2, AA)
    d = int(s * 0.5)
    cv2.line(img, (cx - d, cy - d), (cx + d, cy + d), (200, 240, 255), 1, AA)
    cv2.line(img, (cx - d, cy + d), (cx + d, cy - d), (200, 240, 255), 1, AA)

def draw_gold_text(img, text, cx, cy, scale, thick):
    font = cv2.FONT_HERSHEY_DUPLEX
    ((tw, th), _) = cv2.getTextSize(text, font, scale, thick)
    org = (cx - tw // 2, cy + th // 2)
    cv2.putText(img, text, (org[0] + 5, org[1] + 6), font, scale, (5, 25, 50), thick + 8, AA)
    cv2.putText(img, text, org, font, scale, (10, 90, 160), thick + 6, AA)
    cv2.putText(img, text, org, font, scale, (0, 175, 235), thick, AA)
    cv2.putText(img, text, (org[0] - 3, org[1] - 4), font, scale, (70, 220, 255), max(1, thick - 6), AA)

def draw_bunting(img, now):
    cols = [(60, 60, 235), (0, 200, 255), (80, 200, 90), (230, 130, 40), (200, 80, 200)]
    n = 22
    pts = [(int(i * GW / n), int(8 + 30 * math.sin(math.pi * i / n))) for i in range(n + 1)]
    cv2.polylines(img, [np.array(pts, np.int32)], False, (210, 210, 210), 2, AA)
    for i in range(n):
        (x1, y1) = pts[i]
        (x2, y2) = pts[i + 1]
        (mx_, my_) = ((x1 + x2) // 2, (y1 + y2) // 2 + 30 + int(3 * math.sin(now * 4 + i)))
        cv2.fillConvexPoly(img, np.array([[x1, y1], [x2, y2], [mx_, my_]], np.int32), cols[i % 5], AA)

class Btn:
    __slots__ = ('key', 'x', 'y', 'w', 'h', 'label', 'kind')

    def __init__(self, key, x, y, w, h, label='', kind='btn'):
        (self.key, self.x, self.y, self.w, self.h, self.label, self.kind) = (key, x, y, w, h, label, kind)

def in_rect(p, x, y, w, h):
    return x <= p[0] <= x + w and y <= p[1] <= y + h

def draw_button(img, b, hover, selected=False, frac=0.0, label=None, danger=False):
    (x, y, w, h) = (b.x, b.y, b.w, b.h)
    roi = img[y:y + h, x:x + w]
    panel = roi.copy()
    if selected:
        (fill, border) = ((40, 150, 235), (90, 230, 255))
    elif danger:
        (fill, border) = ((50, 40, 120), (120, 120, 255))
    elif hover:
        (fill, border) = ((115, 85, 45), (255, 230, 150))
    else:
        (fill, border) = ((60, 42, 32), (180, 150, 90))
    fill_round(panel, 0, 0, w - 1, h - 1, 12, fill)
    cv2.addWeighted(panel, 0.78, roi, 0.22, 0, dst=roi)
    rounded_rect(img, x, y, w, h, 12, border, 3 if hover or selected else 2)
    put_text(img, label if label is not None else b.label, (x + w // 2, y + h // 2), 0.85, (255, 255, 255), 2, center=True)
    if frac > 0:
        cv2.rectangle(img, (x + 10, y + h - 9), (x + 10 + int((w - 20) * frac), y + h - 5), (120, 255, 160), -1)

def draw_arrow_btn(img, b, hover, frac=0.0):
    (cx, cy) = (b.x + b.w // 2, b.y + b.h // 2)
    rad = min(b.w, b.h) // 2
    cv2.circle(img, (cx, cy), rad, (60, 60, 255) if hover else (35, 35, 190), -1, AA)
    cv2.circle(img, (cx, cy), rad, (210, 210, 255) if hover else (110, 110, 235), 2, AA)
    pts = np.array([[cx - 5, cy - 10], [cx + 6, cy], [cx - 5, cy + 10]], np.int32)
    cv2.polylines(img, [pts], False, (255, 255, 255), 4, AA)
    if frac > 0:
        cv2.ellipse(img, (cx, cy), (rad + 6, rad + 6), -90, 0, int(360 * frac), (120, 255, 160), 3, AA)

class Game:

    def __init__(self):
        self.save = load_save()
        self.audio = Audio(self.save['volume'], self.save['muted'])
        self.cam = Tracker(CAM_INDEX)
        self.gwin = 'Fruit Ninja'
        self.fullscreen = START_FULLSCREEN
        (self.SW, self.SH) = (GW, GH)
        self.vx = self.vy = 0
        self.vs = 1.0
        (self.vw, self.vh) = (GW, GH)
        self.cx = self.cy = 0
        (self.cw, self.ch) = (160, 130)
        self.show_cam = True
        self.canvas_bg = np.zeros((GH, GW, 3), np.uint8)
        if self.cam.running:
            self.cam_img = starting_preview()
        else:
            self.cam_img = starting_preview('Camera not found', 'use the mouse to play')
        self.bgs = [build_bg_sunset(), build_bg_night(), build_bg_volcano(), build_bg_arcade(), build_bg_impossible()]
        self.menu_bg = (cv2.GaussianBlur(self.bgs[0], (0, 0), 5).astype(np.float32) * 0.6).astype(np.uint8)
        self.imp_menu_bg = (cv2.GaussianBlur(self.bgs[4], (0, 0), 4).astype(np.float32) * 0.6).astype(np.uint8)
        self.fx = [Particles('petal'), Particles('snow'), Particles('ember'), Particles('leaf'), Particles('hell')]
        self.menu_fx = Particles('petal')
        self.imp_fx = Particles('hell')
        (self.card_thumbs, self.card_thumbs_lock) = ([], [])
        for b in self.bgs[:4]:
            th = cv2.resize(b, (CARD_W, CARD_TH), interpolation=cv2.INTER_AREA)
            self.card_thumbs.append(th)
            g = cv2.cvtColor(th, cv2.COLOR_BGR2GRAY)
            self.card_thumbs_lock.append((cv2.cvtColor(g, cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.35).astype(np.uint8))
        self.red = np.full((GH, GW, 3), (0, 0, 220), np.uint8)
        (gy, gx) = np.mgrid[0:GH, 0:GW]
        dist = np.hypot(gx - WIN_CX, gy - WIN_CY).astype(np.float32)
        self.ray_fall = (np.clip(1.0 - dist / (0.8 * GW), 0, 1) ** 1.2)[..., None].astype(np.float32)
        self.win_glow = (np.exp(-(dist / 260.0) ** 2)[..., None] * np.array((0, 185, 255), np.float32) * 0.5).astype(np.uint8)
        self.win_stars = [(random.uniform(0, math.tau), random.uniform(300, 400), random.choice([-1, 1]) * random.uniform(0.5, 1.2), random.randint(10, 20)) for _ in range(10)]
        self.confetti = []
        self.state = 'menu'
        self.mode = None
        self.level_idx = 0
        (self.fruits, self.halves, self.splashes, self.flashes) = ([], [], [], [])
        self.trail = collections.deque(maxlen=TRAIL_MAXLEN)
        self.pts = []
        (self.score, self.lives) = (0, LIVES_START)
        self.state_t = time.time()
        (self.combo_text, self.combo_until) = ('', 0.0)
        (self.banner_text, self.banner_until) = ('', 0.0)
        self.hit_until = 0.0
        self.toast = ('', 0.0)
        self.next_spawn = 0.0
        self.burst_left = BURST_PERIOD
        self.burst_queue = []
        self.new_unlock = False
        (self.last_fid, self.last_preview_id) = (-1, 0)
        self.fps = float(TARGET_FPS)
        self.mouse = None
        self.mouse_t = 0.0
        self.last_mouse_t = 0.0
        self.clicks = []
        self.drag = False
        self.hover = None
        (self.dwell_key, self.dwell_start) = (None, 0.0)
        self.ui_lock_until = 0.0
        self.slider_dwell = None
        self.last_tick = 0.0
        self.reset_armed_until = 0.0
        self.pause_prev = 'play'
        (self.combo_n, self.combo_t) = (0, 0.0)
        self.pause_t = 0.0

    def setup_layout(self, sw, sh):
        (self.SW, self.SH) = (sw, sh)
        s = min(sw / float(GW), sh / float(GH))
        self.vs = s
        (self.vw, self.vh) = (int(GW * s), int(GH * s))
        self.vx = (sw - self.vw) // 2
        self.vy = (sh - self.vh) // 2
        self.canvas_bg = np.zeros((sh, sw, 3), np.uint8)
        self.cw = max(160, int(self.vw * CAM_BOX_FRAC))
        self.ch = int(self.cw * PH / float(PW))
        m = max(8, int(self.vw * 0.012))
        self.cx = self.vx + self.vw - self.cw - m
        self.cy = self.vy + self.vh - self.ch - m

    def compose(self, game_img):
        c = self.canvas_bg.copy()
        interp = cv2.INTER_LINEAR if self.vs >= 1.0 else cv2.INTER_AREA
        g = cv2.resize(game_img, (self.vw, self.vh), interpolation=interp)
        c[self.vy:self.vy + self.vh, self.vx:self.vx + self.vw] = g
        if self.show_cam:
            cam = cv2.resize(self.cam_img, (self.cw, self.ch), interpolation=cv2.INTER_LINEAR)
            c[self.cy:self.cy + self.ch, self.cx:self.cx + self.cw] = cam
            cv2.rectangle(c, (self.cx - 2, self.cy - 2), (self.cx + self.cw + 1, self.cy + self.ch + 1), CAM_BORDER, 2, AA)
        return c

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        try:
            if self.fullscreen:
                cv2.setWindowProperty(self.gwin, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.setWindowProperty(self.gwin, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.gwin, int(self.SW * 0.8), int(self.SH * 0.8))
                cv2.moveWindow(self.gwin, int(self.SW * 0.1), int(self.SH * 0.1))
        except Exception:
            pass

    def theme(self):
        if self.mode == 'arcade':
            return 3
        if self.mode == 'impossible':
            return 4
        return LEVELS[self.level_idx]['theme']

    def diff(self):
        if self.mode == 'impossible':
            return IMPOSSIBLE
        return DIFFICULTY[self.save['difficulty']]

    def target(self):
        if self.mode == 'impossible':
            return IMPOSSIBLE['target']
        return LEVELS[self.level_idx]['target']

    def finger_pos(self, now):
        (fid, tip, tip_t, _, _) = self.cam.snapshot()
        if tip is not None and now - tip_t < 0.25:
            return tip
        return None

    def cam_warning(self):
        if not self.cam.running:
            return 'Camera not found - move the mouse to slice (try CAM_INDEX = 1)'
        if self.cam.black:
            return 'Camera image is BLACK - open the camera shutter / close Zoom, Teams, browser'
        if self.cam.err:
            return 'Camera error: ' + self.cam.err[:70]
        if self.cam.mode != 'mediapipe':
            return 'MediaPipe not loaded - weak tracking, mouse also works (see console)'
        if not self.cam.active:
            return "No hand detected - show your hand to the camera (good light, arm's length)"
        return 'Hand tracked OK'

    def reset_dwell(self, now):
        self.dwell_key = None
        self.ui_lock_until = now + 0.6

    def on_mouse(self, event, x, y, flags, param):
        x = int((x - self.vx) / self.vs)
        y = int((y - self.vy) / self.vs)
        self.mouse = (x, y)
        self.mouse_t = time.time()
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.state == 'settings' and in_rect((x, y), SW_BX - 14, SW_Y - 32, SW_TX - SW_BX + 28, 64):
                self.drag = True
                self.set_volume_x(x, time.time())
            else:
                self.clicks.append((x, y))
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.set_volume_x(x, time.time())
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            self.drag = False
            self.audio.play('click')
            write_save(self.save)

    def set_volume_x(self, x, now):
        v = (x - SW_BX) / float(SW_TX - SW_BX)
        v = round(min(max(v, 0.0), 1.0), 2)
        changed = abs(v - self.audio.volume) > 1e-06
        self.audio.volume = v
        self.save['volume'] = v
        self.audio.music_vol()
        if changed and now - self.last_tick > 0.2:
            self.last_tick = now
            self.audio.play('click')

    def toggle_mute(self):
        self.audio.muted = not self.audio.muted
        self.save['muted'] = self.audio.muted
        write_save(self.save)
        self.audio.music_vol()
        if not self.audio.muted:
            self.audio.play('click')

    def sync_music(self):
        imp = self.mode == 'impossible'
        if imp and self.state == 'play':
            self.audio.music_start()
        elif imp and self.state == 'pause' and (self.pause_prev == 'play'):
            self.audio.music_pause()
        else:
            self.audio.music_stop()

    def start_game(self, mode, idx, now):
        (self.mode, self.level_idx) = (mode, idx)
        self.fruits.clear()
        self.halves.clear()
        self.splashes.clear()
        self.flashes.clear()
        self.confetti = []
        self.trail.clear()
        self.pts = []
        (self.score, self.lives) = (0, LIVES_START)
        (self.state, self.state_t) = ('countdown', now)
        self.burst_left = BURST_PERIOD
        self.burst_queue = []
        (self.combo_n, self.combo_t) = (0, 0.0)
        self.banner_until = self.combo_until = self.hit_until = 0.0
        self.next_spawn = 0.0
        self.cam.reset()
        self.reset_dwell(now)

    def pause_game(self, now):
        if self.state not in ('countdown', 'play'):
            return
        self.pause_prev = self.state
        self.pause_t = now
        self.state = 'pause'
        self.reset_dwell(now)

    def resume_game(self, now):
        if self.state != 'pause':
            return
        d = now - self.pause_t
        self.state_t += d
        self.next_spawn += d
        self.banner_until += d
        self.combo_until += d
        self.hit_until += d
        self.burst_queue = [(t + d, x) for (t, x) in self.burst_queue]
        self.trail.clear()
        self.pts = []
        self.state = self.pause_prev
        self.reset_dwell(now)

    def finish_win(self, now):
        if self.mode == 'impossible':
            self.save['imp_won'] = True
            self.new_unlock = False
            write_save(self.save)
            self.confetti = [Confetti() for _ in range(160)]
            (self.state, self.state_t) = ('win', now)
            self.reset_dwell(now)
            self.audio.play('celebrate')
            return
        old = self.save['done']
        self.save['done'] = max(old, self.level_idx + 1)
        self.new_unlock = self.save['done'] > old and self.level_idx + 1 < len(LEVELS)
        write_save(self.save)
        (self.state, self.state_t) = ('win', now)
        self.reset_dwell(now)
        self.audio.play('win')

    def finish_over(self, now):
        if self.mode == 'arcade' and self.score > self.save['best_arcade']:
            self.save['best_arcade'] = self.score
            write_save(self.save)
        (self.state, self.state_t) = ('over', now)
        self.reset_dwell(now)
        self.audio.play('lose')

    def buttons(self):
        s = self.state
        if s in ('countdown', 'play'):
            return [Btn('pause', GW // 2 - 24, 10, 48, 44, '')]
        if s == 'pause':
            return [Btn('resume', GW // 2 - 120, GH // 2 - 40, 240, 56, 'RESUME'), Btn('mute', GW // 2 - 120, GH // 2 + 30, 240, 56, ''), Btn('menu', GW // 2 - 120, GH // 2 + 100, 240, 56, 'MENU')]
        if s == 'menu':
            x0 = (GW - (4 * CARD_W + 3 * CARD_GAP)) // 2
            b = [Btn(k, x0 + i * (CARD_W + CARD_GAP), CARD_Y, CARD_W, CARD_H, kind='card') for (i, k) in enumerate(['lvl0', 'lvl1', 'lvl2', 'arcade'])]
            b.append(Btn('settings', GW // 2 - 120, 462, 240, 56, 'SETTINGS'))
            b.append(Btn('imp', 36, 466, 48, 48, kind='arrow'))
            return b
        if s == 'imp':
            return [Btn('impplay', GW // 2 - 150, 100, 300, 350, kind='impcard'), Btn('back', GW // 2 - 100, 484, 200, 54, 'BACK')]
        if s == 'settings':
            x0 = (GW - 3 * 200 - 2 * 20) // 2
            b = [Btn(k, x0 + i * 220, 150, 200, 58, DIFFICULTY[k]['label']) for (i, k) in enumerate(DIFFICULTY)]
            b.append(Btn('mute', GW // 2 - 120, 305, 240, 50, ''))
            b.append(Btn('back', GW // 2 - 100, 495, 200, 54, 'BACK'))
            b.append(Btn('reset', 24, GH - 66, 260, 44, ''))
            return b
        if s == 'over':
            return [Btn('retry', GW // 2 - 215, GH // 2 + 90, 200, 58, 'RETRY'), Btn('menu', GW // 2 + 15, GH // 2 + 90, 200, 58, 'MENU')]
        if s == 'win':
            if self.mode == 'level' and self.level_idx < len(LEVELS) - 1:
                x0 = GW // 2 - 300
                return [Btn('next', x0, GH // 2 + 100, 190, 58, 'NEXT'), Btn('retry', x0 + 205, GH // 2 + 100, 190, 58, 'REPLAY'), Btn('menu', x0 + 410, GH // 2 + 100, 190, 58, 'MENU')]
            return [Btn('retry', GW // 2 - 215, GH // 2 + 100, 200, 58, 'REPLAY'), Btn('menu', GW // 2 + 15, GH // 2 + 100, 200, 58, 'MENU')]
        return []

    @staticmethod
    def hit(btns, p):
        if p is None:
            return None
        for b in btns:
            if in_rect(p, b.x, b.y, b.w, b.h):
                return b.key
        return None

    def activate(self, key, now):
        self.reset_dwell(now)
        if key.startswith('lvl'):
            i = int(key[3:])
            if i <= self.save['done']:
                self.audio.play('select')
                self.start_game('level', i, now)
            else:
                self.audio.play('locked')
                self.toast = (f'Finish LEVEL {i} first to unlock LEVEL {i + 1}', now + 2.2)
        elif key == 'arcade':
            self.audio.play('select')
            self.start_game('arcade', 0, now)
        elif key == 'imp':
            self.audio.play('click')
            self.state = 'imp'
        elif key == 'impplay':
            self.audio.play('select')
            self.start_game('impossible', 0, now)
        elif key == 'settings':
            self.audio.play('click')
            self.state = 'settings'
        elif key == 'pause':
            self.audio.play('click')
            self.pause_game(now)
        elif key == 'resume':
            self.audio.play('click')
            self.resume_game(now)
        elif key in DIFFICULTY:
            self.audio.play('click')
            self.save['difficulty'] = key
            write_save(self.save)
        elif key == 'mute':
            self.toggle_mute()
        elif key == 'reset':
            self.audio.play('click')
            if now < self.reset_armed_until:
                (self.save['done'], self.save['best_arcade'], self.save['imp_won']) = (0, 0, False)
                write_save(self.save)
                self.reset_armed_until = 0.0
                self.toast = ('Progress reset', now + 2.0)
            else:
                self.reset_armed_until = now + 4.0
        elif key == 'back':
            self.audio.play('click')
            write_save(self.save)
            self.state = 'menu'
        elif key == 'retry':
            self.audio.play('select')
            self.start_game(self.mode, self.level_idx, now)
        elif key == 'next':
            self.audio.play('select')
            self.start_game('level', self.level_idx + 1, now)
        elif key == 'menu':
            self.audio.play('click')
            self.state = 'menu'

    def handle_ui(self, now):
        if self.state not in ('menu', 'settings', 'imp', 'over', 'win', 'pause', 'countdown', 'play'):
            self.clicks.clear()
            self.hover = None
            self.dwell_key = None
            return
        btns = self.buttons()
        fp = self.finger_pos(now)
        fhover = self.hit(btns, fp)
        mh = self.hit(btns, self.mouse) if self.mouse and now - self.mouse_t < 2.5 else None
        self.hover = fhover or mh
        for c in self.clicks:
            k = self.hit(btns, c)
            if k:
                self.clicks.clear()
                self.activate(k, now)
                return
        self.clicks.clear()
        if self.state == 'settings':
            if fp is not None and in_rect(fp, SW_BX - 14, SW_Y - 32, SW_TX - SW_BX + 28, 64):
                if self.slider_dwell is None:
                    self.slider_dwell = now
                elif now - self.slider_dwell > 0.35:
                    self.set_volume_x(fp[0], now)
            else:
                if self.slider_dwell is not None and now - self.slider_dwell > 0.35:
                    write_save(self.save)
                self.slider_dwell = None
        if fhover and now >= self.ui_lock_until:
            if fhover != self.dwell_key:
                (self.dwell_key, self.dwell_start) = (fhover, now)
            elif now - self.dwell_start >= DWELL:
                self.activate(fhover, now)
        else:
            self.dwell_key = None

    def push_point(self, x, y, t):
        if self.trail:
            gap = t - self.trail[-1][2]
            jump = math.hypot(x - self.trail[-1][0], y - self.trail[-1][1])
            if gap > TRAIL_GAP or jump > MAX_JUMP:
                self.trail.clear()
        self.trail.append((x, y, t))

    def poll_camera(self, now):
        (fid, tip, tip_t, preview, preview_id) = self.cam.snapshot()
        cam_has = tip is not None and now - tip_t < 0.25
        if fid != self.last_fid:
            self.last_fid = fid
            if tip is not None:
                self.push_point(tip[0], tip[1], tip_t)
        if not cam_has and self.mouse is not None and (self.mouse_t != self.last_mouse_t) and (now - self.mouse_t < 0.25):
            self.last_mouse_t = self.mouse_t
            self.push_point(float(self.mouse[0]), float(self.mouse[1]), self.mouse_t)
        if preview is not None and preview_id != self.last_preview_id:
            if self.last_preview_id == 0:
                print('Camera preview is live (first frame shown)')
            self.last_preview_id = preview_id
            self.cam_img = preview
        self.pts = [(x, y) for (x, y, t) in self.trail if now - t < TRAIL_MAX_AGE]

    def update_play(self, now, raw_dt, step):
        d = self.diff()
        fstep = step * d['speed']
        self.burst_left -= raw_dt
        if self.burst_left <= 0:
            n = random.randint(*d['burst'])
            xs = list(np.linspace(0.12, 0.88, n) * GW)
            random.shuffle(xs)
            self.burst_queue = [(now + i * 0.07, float(xs[i])) for i in range(n)]
            self.burst_left = BURST_PERIOD
            (self.banner_text, self.banner_until) = ('FRUIT RAIN!', now + 1.5)
            self.audio.play('burst')
        while self.burst_queue and self.burst_queue[0][0] <= now:
            (_, x) = self.burst_queue.pop(0)
            self.fruits.append(Fruit(d.get('burst_bomb', d['bomb'] * 0.5), x=x, burst=True))
        if not self.burst_queue and now >= self.next_spawn and (len(self.fruits) < d.get('max_fruits', MAX_FRUITS)):
            for _ in range(random.choice(d.get('spawn', [1, 1, 2, 2, 3]))):
                self.fruits.append(Fruit(d['bomb']))
            self.next_spawn = now + max(d.get('floor', 0.5), random.uniform(0.95, 1.6) * d['interval'] - self.score * 0.006)
        segs = []
        pts = self.pts
        min_sq = SLICE_MIN_SPEED ** 2
        for i in range(1, len(pts)):
            (x1, y1) = pts[i - 1]
            (x2, y2) = pts[i]
            (dx, dy) = (x2 - x1, y2 - y1)
            if dx * dx + dy * dy >= min_sq:
                segs.append((x1, y1, x2, y2, dx, dy))
        sliced_now = 0
        for f in self.fruits[:]:
            f.update(fstep)
            if f.age < SLICE_GRACE:
                continue
            hit_angle = None
            rr = f.r * 1.15
            for (x1, y1, x2, y2, dx, dy) in segs:
                if max(x1, x2) < f.x - rr or min(x1, x2) > f.x + rr or max(y1, y2) < f.y - rr or (min(y1, y2) > f.y + rr):
                    continue
                if segment_circle_intersect(x1, y1, x2, y2, f.x, f.y, rr):
                    hit_angle = math.degrees(math.atan2(dy, dx))
                    break
            if hit_angle is not None:
                self.fruits.remove(f)
                self.flashes.append(Flash(f.x, f.y, hit_angle, f.r))
                if f.bomb:
                    self.lives -= 1
                    self.splashes.append(Splash(f.x, f.y, (0, 140, 255)))
                    self.splashes.append(Splash(f.x, f.y, (40, 40, 40)))
                    self.hit_until = now + 0.4
                    self.combo_n = 0
                    self.audio.play('bomb')
                else:
                    self.score += 1
                    sliced_now += 1
                    if self.mode == 'impossible':
                        self.combo_n = self.combo_n + 1 if now - self.combo_t <= 0.35 else 1
                        self.combo_t = now
                        if self.combo_n >= 2:
                            self.score += 1
                            (self.combo_text, self.combo_until) = (f'COMBO x{self.combo_n}!', now + 1.2)
                    self.halves.append(Half(f, 1, hit_angle))
                    self.halves.append(Half(f, -1, hit_angle))
                    self.splashes.append(Splash(f.x, f.y, SKIN[f.kind][1]))
                    self.audio.play('slice')
                continue
            if f.y > GH + f.r + 40 and f.vy > 0:
                self.fruits.remove(f)
        if sliced_now >= 2 and self.mode != 'impossible':
            if self.mode == 'arcade':
                self.score += sliced_now
            (self.combo_text, self.combo_until) = (f'COMBO x{sliced_now}!', now + 1.2)
        if self.lives <= 0:
            self.finish_over(now)
        elif self.mode in ('level', 'impossible') and self.score >= self.target():
            self.finish_win(now)

    def update(self, now, raw_dt, dt, step):
        st = self.state
        if st == 'pause':
            return
        if st == 'countdown':
            waited = now - self.state_t
            if waited >= 3.0 and (self.cam.ready or waited >= 5.0):
                self.state = 'play'
                self.next_spawn = now + 0.3
                self.audio.play('start')
        elif st == 'play':
            self.update_play(now, raw_dt, step)
        if self.state != 'play':
            fstep = step * self.diff()['speed']
            for f in self.fruits:
                f.update(fstep)
            self.fruits[:] = [f for f in self.fruits if f.y < GH + 200]
        for lst in (self.halves, self.splashes, self.flashes):
            for o in lst[:]:
                o.update(step)
                if o.life <= 0:
                    lst.remove(o)
        self.halves[:] = [h for h in self.halves if h.y < GH + 150]

    def draw_trail(self, img):
        ipts = [(int(x), int(y)) for (x, y) in self.pts]
        for i in range(1, len(ipts)):
            th = int(2 + 11 * i / len(ipts))
            cv2.line(img, ipts[i - 1], ipts[i], BLADE_COLOR, th + 4, AA)
            cv2.line(img, ipts[i - 1], ipts[i], BLADE_CORE, th, AA)
        if ipts:
            cv2.circle(img, ipts[-1], 9, BLADE_CORE, -1, AA)
            cv2.circle(img, ipts[-1], 9, BLADE_COLOR, 2, AA)
        return ipts

    def draw_cursor(self, img, now):
        fp = self.finger_pos(now)
        if fp is None:
            return
        c = (int(fp[0]), int(fp[1]))
        cv2.circle(img, c, 9, BLADE_CORE, -1, AA)
        cv2.circle(img, c, 9, BLADE_COLOR, 2, AA)
        if self.dwell_key and now >= self.ui_lock_until:
            frac = min(1.0, (now - self.dwell_start) / DWELL)
            cv2.ellipse(img, c, (24, 24), -90, 0, int(360 * frac), (120, 255, 160), 4, AA)

    def dwell_frac(self, key, now):
        if self.dwell_key == key and now >= self.ui_lock_until:
            return min(1.0, (now - self.dwell_start) / DWELL)
        return 0.0

    def draw_hud(self, img, now):
        st = self.state
        if st == 'play':
            left = self.burst_left
            urgent = left <= 3.0
            col = (90, 90, 255) if urgent and int(now * 4) % 2 == 0 else (255, 255, 255)
            cv2.circle(img, (26, 24), 10, col, 2, AA)
            cv2.line(img, (26, 24), (26, 17), col, 2, AA)
            cv2.line(img, (26, 24), (31, 27), col, 2, AA)
            put_text(img, f'{int(math.ceil(left))}s', (44, 30), 0.6, col, 1)
            cv2.rectangle(img, (14, 40), (104, 45), (0, 0, 0), -1)
            cv2.rectangle(img, (14, 40), (14 + int(90 * max(0.0, left) / BURST_PERIOD), 45), (0, 220, 255), -1)
        if self.mode in ('level', 'impossible'):
            imp = self.mode == 'impossible'
            tgt = self.target()
            put_text(img, f'{self.score}/{tgt}', (24, 100), 1.8, (255, 255, 255), 3)
            cv2.rectangle(img, (24, 114), (224, 124), (0, 0, 0), -1)
            cv2.rectangle(img, (24, 114), (24 + int(200 * min(1.0, self.score / tgt)), 124), (60, 60, 255) if imp else (80, 220, 120), -1)
            if imp:
                put_text(img, 'IMPOSSIBLE', (24, 148), 0.6, (90, 90, 255), 1)
            else:
                put_text(img, LEVELS[self.level_idx]['name'], (24, 148), 0.6, (210, 200, 255), 1)
        elif self.mode == 'arcade':
            s1 = f'{self.score} /'
            put_text(img, s1, (24, 100), 1.8, (255, 255, 255), 3)
            draw_infinity(img, 24 + text_w(s1, 1.8, 3) + 46, 88, 30, (120, 230, 255), 4)
            put_text(img, f"ARCADE   BEST {max(self.save['best_arcade'], self.score)}", (24, 134), 0.6, (210, 200, 255), 1)
        for i in range(LIVES_START):
            colr = (60, 60, 235) if i < self.lives else (70, 60, 80)
            draw_heart(img, GW - 40 - i * 50, 45, 20, colr)
        if now < self.banner_until:
            pulse = 1.6 + 0.15 * math.sin(now * 14)
            put_text(img, self.banner_text, (GW // 2, 160), pulse, (60, 210, 255), 3, center=True)
        if now < self.combo_until:
            put_text(img, self.combo_text, (GW // 2, 90), 1.6, (0, 240, 255), 3, center=True)
        if st in ('countdown', 'play'):
            for b in self.buttons():
                hov = self.hover == b.key
                draw_button(img, b, hov, frac=self.dwell_frac(b.key, now), label='')
                draw_gear(img, b.x + b.w // 2, b.y + b.h // 2 - 1, 13, (255, 255, 255))

    def render_menu(self, img, now, step):
        self.menu_fx.update_draw(img, step)
        put_text(img, 'FRUIT NINJA', (GW // 2, 72), 2.4, (255, 255, 255), 4, center=True)
        put_text(img, 'CHOOSE YOUR LEVEL', (GW // 2, 118), 0.9, (200, 240, 255), 1, center=True)
        for b in self.buttons():
            if b.kind == 'card':
                self.draw_card(img, b, now)
            elif b.kind == 'arrow':
                draw_arrow_btn(img, b, self.hover == b.key, frac=self.dwell_frac(b.key, now))
                put_text(img, 'IMPOSSIBLE', (b.x + b.w // 2, b.y + b.h + 22), 0.45, (80, 80, 255), 1, center=True)
                if self.save.get('imp_won'):
                    draw_star(img, b.x + b.w - 2, b.y + 2, 9, (0, 215, 255))
            else:
                draw_button(img, b, self.hover == b.key, frac=self.dwell_frac(b.key, now))
        put_text(img, 'Hold your index finger on a card (or click)  |  C switch camera  |  Q quit', (GW // 2, 540), 0.6, (215, 215, 215), 1, center=True)
        warn = self.cam_warning()
        if warn:
            put_text(img, warn, (GW // 2, 563), 0.5, (110, 150, 255), 1, center=True)

    def draw_card(self, img, b, now):
        hov = self.hover == b.key
        lift = 8 if hov else 0
        (x, y, w, h) = (b.x, b.y - lift, b.w, b.h)
        key = b.key
        if key == 'arcade':
            (locked, done, ti) = (False, False, 3)
            (title, sub) = ('ARCADE', 'No limit')
            status = f"Best: {self.save['best_arcade']}"
        else:
            idx = int(key[3:])
            (locked, done, ti) = (idx > self.save['done'], idx < self.save['done'], LEVELS[idx]['theme'])
            (title, sub) = (LEVELS[idx]['name'], f"Slice {LEVELS[idx]['target']} fruits")
            status = 'LOCKED' if locked else 'COMPLETED' if done else 'READY'
        roi = img[y:y + h, x:x + w]
        panel = np.empty_like(roi)
        panel[:] = (34, 24, 38)
        roi[:] = cv2.addWeighted(roi, 0.3, panel, 0.7, 0)
        roi[:CARD_TH] = self.card_thumbs_lock[ti] if locked else self.card_thumbs[ti]
        (cx, cy) = (x + w // 2, y + CARD_TH // 2)
        if locked:
            draw_lock(img, cx, cy - 12, 1.5)
        elif key == 'arcade':
            draw_infinity(img, cx, cy, 50, (255, 255, 255), 7)
        else:
            put_text(img, str(int(key[3:]) + 1), (cx, cy), 2.8, (255, 255, 255), 5, center=True)
        if done:
            draw_check(img, x + w - 26, y + 26, 16)
        put_text(img, title, (cx, y + CARD_TH + 28), 0.85, (255, 255, 255), 2, center=True)
        put_text(img, sub, (cx, y + CARD_TH + 60), 0.55, (200, 230, 255), 1, center=True)
        sc = (140, 140, 150) if locked else (120, 240, 150) if done else (120, 220, 255)
        put_text(img, status, (cx, y + CARD_TH + 88), 0.55, sc, 1, center=True)
        border = (255, 230, 150) if hov else (110, 100, 110) if locked else (180, 150, 90)
        rounded_rect(img, x, y, w, h, 12, border, 4 if hov else 2)
        fr = self.dwell_frac(key, now)
        if fr > 0:
            cv2.rectangle(img, (x + 8, y + h - 10), (x + 8 + int((w - 16) * fr), y + h - 5), (120, 255, 160), -1)

    def draw_imp_card(self, img, b, now):
        hov = self.hover == b.key
        lift = 8 if hov else 0
        (x, y, w, h) = (b.x, b.y - lift, b.w, b.h)
        roi = img[y:y + h, x:x + w]
        panel = np.empty_like(roi)
        panel[:] = (22, 12, 40)
        roi[:] = cv2.addWeighted(roi, 0.25, panel, 0.75, 0)
        cx = x + w // 2
        draw_evil_face(img, cx, y + 140, 82, now)
        put_text(img, 'IMPOSSIBLE', (cx, y + 252), 1.0, (70, 70, 255), 2, center=True)
        put_text(img, f"Score {IMPOSSIBLE['target']} to win", (cx, y + 286), 0.6, (200, 230, 255), 1, center=True)
        put_text(img, 'Bombs everywhere!', (cx, y + 310), 0.6, (80, 150, 255), 1, center=True)
        if self.save.get('imp_won'):
            put_text(img, 'BEATEN!', (cx, y + 337), 0.6, (0, 215, 255), 1, center=True)
            draw_star(img, x + w - 28, y + 28, 16, (0, 215, 255), now)
        else:
            put_text(img, 'NO MERCY', (cx, y + 337), 0.6, (90, 90, 255), 1, center=True)
        rounded_rect(img, x, y, w, h, 12, (120, 120, 255) if hov else (40, 40, 220), 4 if hov else 3)
        fr = self.dwell_frac(b.key, now)
        if fr > 0:
            cv2.rectangle(img, (x + 8, y + h - 10), (x + 8 + int((w - 16) * fr), y + h - 5), (120, 255, 160), -1)

    def render_imp(self, img, now, step):
        self.imp_fx.update_draw(img, step)
        put_text(img, 'ARE YOU BRAVE ENOUGH?', (GW // 2, 52), 1.2, (70, 70, 255), 2, center=True)
        txt = 'HA HA' if int(now * 3) % 2 else 'HA HA HA'
        for sx in (-1, 1):
            sc = 1.0 + 0.12 * math.sin(now * 12 + sx)
            put_text(img, txt, (GW // 2 + sx * 250, 235 + int(6 * math.sin(now * 10))), sc, (60, 60, 255), 3, center=True)
        for b in self.buttons():
            if b.kind == 'impcard':
                self.draw_imp_card(img, b, now)
            else:
                draw_button(img, b, self.hover == b.key, frac=self.dwell_frac(b.key, now))
        put_text(img, 'Hold your finger on the card (or click) to start', (GW // 2, 565), 0.55, (215, 215, 215), 1, center=True)

    def render_settings(self, img, now, step):
        self.menu_fx.update_draw(img, step)
        put_text(img, 'SETTINGS', (GW // 2, 62), 1.9, (255, 255, 255), 3, center=True)
        put_text(img, 'DIFFICULTY', (GW // 2, 122), 0.8, (200, 240, 255), 1, center=True)
        cur = self.save['difficulty']
        for b in self.buttons():
            fr = self.dwell_frac(b.key, now)
            hov = self.hover == b.key
            if b.key in DIFFICULTY:
                draw_button(img, b, hov, selected=b.key == cur, frac=fr)
            elif b.key == 'mute':
                draw_button(img, b, hov, frac=fr, label='SOUND: MUTED' if self.audio.muted else 'SOUND: ON', danger=self.audio.muted)
            elif b.key == 'reset':
                armed = now < self.reset_armed_until
                draw_button(img, b, hov, frac=fr, label='SURE? DO IT AGAIN' if armed else 'RESET PROGRESS', danger=armed)
            else:
                draw_button(img, b, hov, frac=fr)
        put_text(img, DIFFICULTY[cur]['desc'], (GW // 2, 238), 0.65, (255, 240, 200), 1, center=True)
        put_text(img, 'SOUND', (GW // 2, 285), 0.8, (200, 240, 255), 1, center=True)
        vol_txt = 'MUTED' if self.audio.muted else f'VOLUME {int(round(self.audio.volume * 100))}%'
        put_text(img, vol_txt, (GW // 2, 372), 0.75, (255, 255, 255), 1, center=True)
        draw_sword(img, self.audio.volume, self.audio.muted)
        put_text(img, 'Slide along the sword blade (mouse drag, or hold your finger on it)', (GW // 2, 470), 0.5, (210, 210, 210), 1, center=True)

    def draw_rays(self, img, now):
        ov = np.zeros_like(img)
        base = now * 0.35
        n = 16
        for k in range(n):
            a = base + k * (math.tau / n)
            w = math.tau / n * 0.28
            p = np.array([[WIN_CX, WIN_CY], [WIN_CX + GW * math.cos(a - w), WIN_CY + GW * math.sin(a - w)], [WIN_CX + GW * math.cos(a + w), WIN_CY + GW * math.sin(a + w)]], np.int32)
            cv2.fillConvexPoly(ov, p, (0, 205, 255), AA)
        ov = (ov * self.ray_fall * 0.38).astype(np.uint8)
        glow = (self.win_glow * (0.85 + 0.15 * math.sin(now * 4))).astype(np.uint8)
        img = cv2.add(img, ov)
        return cv2.add(img, glow)

    def draw_winner(self, img, now, step):
        img = self.draw_rays(img, now)
        draw_bunting(img, now)
        for (i, (a0, dist, sp, r)) in enumerate(self.win_stars):
            a = a0 + now * 0.4 * sp
            sx = int(WIN_CX + math.cos(a) * dist)
            sy = int(WIN_CY + math.sin(a) * dist * 0.42)
            draw_star(img, sx, sy, int(r * (0.85 + 0.15 * math.sin(now * 5 + i))), (0, 215, 255), now * sp)
        for c in self.confetti:
            c.update(step)
            c.draw(img)
        t = now - self.state_t
        k = min(1.0, t / 0.7)
        ease = 1 - (1 - k) ** 3
        if k < 1.0:
            ease *= 1 + 0.15 * math.sin(k * math.pi)
        scale = 4.2 * ease * (1 + 0.025 * math.sin(now * 6))
        if scale > 0.4:
            draw_gold_text(img, 'WINNER', WIN_CX, WIN_CY, scale, max(2, int(9 * ease)))
            if k >= 1.0:
                xs = (-230, -150, -60, 40, 130, 220, 280)
                ys = (-35, 30, -45, 35, -30, 40, -20)
                for i in range(7):
                    s = int(math.sin((now * 1.1 + i * 0.29) % 1.0 * math.pi) * 20)
                    if s > 2:
                        draw_glint(img, WIN_CX + xs[i], WIN_CY + ys[i], s)
        if t > 0.6:
            put_text(img, f"SCORE {IMPOSSIBLE['target']} - YOU BEAT THE IMPOSSIBLE!", (GW // 2, WIN_CY + 95), 0.95, (80, 220, 255), 2, center=True)
            put_text(img, 'You are a LEGEND!', (GW // 2, WIN_CY + 140), 0.8, (255, 255, 255), 1, center=True)
        return img

    def render_game(self, img, now, step):
        th = self.theme()
        if self.state != 'pause':
            self.fx[th].update_draw(img, step)
        for f in self.fruits:
            f.draw(img)
        for h in self.halves:
            h.draw(img)
        for s in self.splashes:
            s.draw(img)
        for fl in self.flashes:
            fl.draw(img)
        ipts = self.draw_trail(img)
        if DEBUG:
            for (x, y) in ipts:
                cv2.circle(img, (x, y), 3, (0, 255, 0), -1, AA)
            for f in self.fruits:
                cv2.circle(img, (int(f.x), int(f.y)), f.r, (0, 255, 255), 1, AA)
            put_text(img, f'fps={self.fps:.0f} trail={len(ipts)} fruits={len(self.fruits)} mode={self.cam.mode}', (20, GH - 20), 0.6, (0, 255, 0), 1)
        self.draw_hud(img, now)
        st = self.state
        if st == 'countdown':
            rem = max(0.0, 3.0 - (now - self.state_t))
            tcol = (255, 255, 255)
            if self.mode == 'level':
                title = LEVELS[self.level_idx]['name']
                sub = f"Slice {LEVELS[self.level_idx]['target']} fruits"
            elif self.mode == 'impossible':
                title = 'IMPOSSIBLE'
                sub = f"Slice {IMPOSSIBLE['target']} fruits - bombs everywhere!"
                tcol = (70, 70, 255)
            else:
                (title, sub) = ('ARCADE', 'Slice as many as you can')
            put_text(img, title, (GW // 2, GH // 2 - 110), 1.9, tcol, 3, center=True)
            put_text(img, sub, (GW // 2, GH // 2 - 60), 1.0, (200, 240, 255), 2, center=True)
            put_text(img, str(max(1, int(math.ceil(rem)))), (GW // 2, GH // 2 + 30), 4.0, (120, 230, 255), 6, center=True)
            put_text(img, f"{self.diff()['label']}  |  Bombs cost a heart!  |  Fruit rain every 10s", (GW // 2, GH // 2 + 110), 0.65, (230, 230, 230), 1, center=True)
            warn = self.cam_warning()
            if warn:
                put_text(img, warn, (GW // 2, GH // 2 + 150), 0.55, (110, 150, 255), 1, center=True)
        elif st == 'pause':
            img = cv2.convertScaleAbs(img, alpha=0.45)
            put_text(img, 'PAUSED', (GW // 2, GH // 2 - 100), 2.2, (120, 230, 255), 4, center=True)
        elif st == 'over':
            img = cv2.convertScaleAbs(img, alpha=0.45)
            put_text(img, 'GAME OVER', (GW // 2, GH // 2 - 70), 2.4, (70, 70, 255), 5, center=True)
            if self.mode in ('level', 'impossible'):
                msg = f'Sliced {self.score} / {self.target()}'
            else:
                msg = f"Score {self.score}    Best {self.save['best_arcade']}"
            put_text(img, msg, (GW // 2, GH // 2 + 5), 1.2, (255, 255, 255), 2, center=True)
        elif st == 'win':
            if self.mode == 'impossible':
                img = cv2.convertScaleAbs(img, alpha=0.22)
                img = self.draw_winner(img, now, step)
            else:
                img = cv2.convertScaleAbs(img, alpha=0.45)
                put_text(img, 'LEVEL COMPLETE!', (GW // 2, GH // 2 - 80), 2.2, (80, 230, 255), 4, center=True)
                if self.level_idx == len(LEVELS) - 1:
                    msg = 'ALL LEVELS CLEARED - you are a Fruit Ninja master!'
                elif self.new_unlock:
                    msg = f'LEVEL {self.level_idx + 2} unlocked!'
                else:
                    msg = f'Sliced {self.score} fruits'
                put_text(img, msg, (GW // 2, GH // 2 - 10), 1.0, (255, 255, 255), 2, center=True)
        if now < self.hit_until:
            a = (self.hit_until - now) / 0.4
            img = cv2.addWeighted(img, 1 - 0.45 * a, self.red, 0.45 * a, 0)
            if self.state == 'play':
                sx = int(random.uniform(-8, 8) * a)
                sy = int(random.uniform(-8, 8) * a)
                m = np.float32([[1, 0, sx], [0, 1, sy]])
                img = cv2.warpAffine(img, m, (GW, GH), borderMode=cv2.BORDER_REPLICATE)
        if st in ('over', 'win', 'pause'):
            for b in self.buttons():
                if b.key == 'mute':
                    draw_button(img, b, self.hover == b.key, frac=self.dwell_frac(b.key, now), label='SOUND: MUTED' if self.audio.muted else 'SOUND: ON', danger=self.audio.muted)
                else:
                    draw_button(img, b, self.hover == b.key, frac=self.dwell_frac(b.key, now))
        return img

    def render(self, now, step):
        st = self.state
        if st in ('menu', 'settings', 'imp'):
            img = (self.imp_menu_bg if st == 'imp' else self.menu_bg).copy()
            if st == 'menu':
                self.render_menu(img, now, step)
            elif st == 'imp':
                self.render_imp(img, now, step)
            else:
                self.render_settings(img, now, step)
            self.draw_trail(img)
            if now < self.toast[1]:
                put_text(img, self.toast[0], (GW // 2, 436), 0.8, (120, 200, 255), 2, center=True)
        else:
            img = self.bgs[self.theme()].copy()
            img = self.render_game(img, now, step)
        if st in ('menu', 'settings', 'imp', 'over', 'win', 'pause'):
            self.draw_cursor(img, now)
        return img

    def on_escape(self, now):
        if self.state == 'menu':
            return True
        if self.state == 'settings':
            write_save(self.save)
        self.state = 'menu'
        self.reset_dwell(now)
        return False

    def run(self):
        global DEBUG
        if not self.cam.running:
            print('=' * 60)
            print('Cannot open the camera (tried indexes 0-3).')
            print('  - اقفل أي برنامج تاني بيستخدم الكاميرا (Zoom / Teams / Browser)')
            print('  - تأكد إن الكاميرا شغالة من Settings > Privacy > Camera في ويندوز')
            print('  - جرب تغيّر CAM_INDEX فوق في الملف لـ 1 أو 2')
            print('Game will still run: use the MOUSE to slice.')
            print('=' * 60)
        if self.cam.mode == 'mediapipe':
            print('Tracking mode: MediaPipe (index fingertip only)')
        else:
            print('Tracking mode: OpenCV fallback (weak: topmost point of moving hand)')
            if MP_HANDS is None:
                print(f"MediaPipe could not be loaded: {self.cam.mp_err or MP_ERR or 'mp.solutions missing'}")
            else:
                print(f'MediaPipe failed to start: {self.cam.mp_err}')
            print('Fix:  pip install mediapipe==0.10.14   (Python 3.9 - 3.12)')
        (sw, sh) = get_screen_size()
        self.setup_layout(sw, sh)
        print(f'Screen: {sw}x{sh}  |  game scale: {self.vs:.2f}')
        gwin = self.gwin
        cv2.namedWindow(gwin, cv2.WINDOW_NORMAL)
        cv2.imshow(gwin, self.canvas_bg)
        if self.fullscreen:
            try:
                cv2.setWindowProperty(gwin, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            except Exception:
                pass
        else:
            cv2.resizeWindow(gwin, int(sw * 0.8), int(sh * 0.8))
        cv2.waitKey(1)
        cv2.setMouseCallback(gwin, self.on_mouse)
        frame_budget = 1.0 / TARGET_FPS
        last_t = time.time()
        try:
            while True:
                now = time.time()
                raw_dt = now - last_t
                dt = min(max(raw_dt, 0.001), 0.05)
                last_t = now
                step = dt * 60
                self.fps += (1.0 / dt - self.fps) * 0.1
                self.poll_camera(now)
                self.handle_ui(now)
                self.update(now, min(raw_dt, 0.1), dt, step)
                self.sync_music()
                img = self.render(now, step)
                cv2.imshow(gwin, self.compose(img))
                spent = time.time() - now
                key = cv2.waitKey(max(1, int((frame_budget - spent) * 1000))) & 255
                tnow = time.time()
                if key in (ord('q'), ord('Q')):
                    break
                try:
                    if cv2.getWindowProperty(gwin, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    break
                if key == 27 and self.on_escape(tnow):
                    break
                if key == ord('d'):
                    DEBUG = not DEBUG
                elif key in (ord('v'), ord('V')):
                    self.show_cam = not self.show_cam
                elif key in (ord('f'), ord('F')):
                    self.toggle_fullscreen()
                elif key in (ord('c'), ord('C')):
                    msg = self.cam.switch_camera()
                    self.toast = (msg, time.time() + 3.0)
                    (self.banner_text, self.banner_until) = (msg, time.time() + 2.5)
                elif key == ord('m'):
                    self.toggle_mute()
                elif key == ord('p'):
                    if self.state in ('countdown', 'play'):
                        self.pause_game(tnow)
                    elif self.state == 'pause':
                        self.resume_game(tnow)
                elif key == ord('r') and self.mode and (self.state in ('countdown', 'play', 'pause', 'over', 'win')):
                    self.audio.play('select')
                    self.start_game(self.mode, self.level_idx, tnow)
                elif self.state == 'menu':
                    if key in (ord('1'), ord('2'), ord('3')):
                        self.activate(f"lvl{key - ord('1')}", tnow)
                    elif key == ord('a'):
                        self.activate('arcade', tnow)
                    elif key == ord('i'):
                        self.activate('imp', tnow)
                    elif key == ord('s'):
                        self.activate('settings', tnow)
        except KeyboardInterrupt:
            pass
        finally:
            write_save(self.save)
            try:
                self.audio.music_stop()
                self.cam.stop()
                cv2.destroyAllWindows()
            except Exception:
                pass
            os._exit(0)

def main():
    Game().run()
if __name__ == '__main__':
    main()
