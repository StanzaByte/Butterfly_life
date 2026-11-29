#!/usr/bin/env python3
"""
THE WHOLE LIFE OF A BUTTERFLY — Luminous Particle & Glow 3D-in-2D Simulation
    she lays eggs > hatch > caterpillar > hanging chrysalis > emerge > fly away

    python butterfly_life.py            720x672 full-res live window (needs numpy + pygame)
    python butterfly_life.py --video    no window, writes butterfly.mp4 (needs ffmpeg)
    python butterfly_life.py --fast     half-resolution rendering for slow devices

Live controls:
    Mouse drag / Arrow keys : orbit 3D camera around the plant
    Space                   : pause / resume
    R                       : reset camera angle
    ESC / Q                 : quit

Uses the luminous bilinear particle-splat & multi-scale bloom glow engine
from floraspan_fixed.py at full 720x672 resolution.
"""
import os
import sys
import math
import time
import subprocess
import numpy as np

VIDEO = "--video" in sys.argv or (
    sys.platform.startswith("linux")
    and not os.environ.get("DISPLAY")
    and not os.environ.get("WAYLAND_DISPLAY")
)
if VIDEO:
    os.environ["SDL_VIDEODRIVER"] = "dummy"

try:
    import pygame
except ImportError:
    pygame = None

W, H = 720, 672
Q = 2 if "--fast" in sys.argv else 1
FPS = 30
RNG = np.random.default_rng(7)


def C3(*a):
    return np.array(a, dtype=np.float32)


def ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def smooth(x, edge, width=0.12):
    return ease((x - edge) / width)


def mix(a, b, k):
    return a + (b - a) * k


def win(x, a, b, fa=0.4, fb=0.4):
    return float(ease((x - a) / fa) * (1.0 - ease((x - b) / fb)))


def popback(x):
    x = float(np.clip(x, 0.0, 1.0))
    return 1.0 + 2.9 * (x - 1.0) ** 3 + 1.9 * (x - 1.0) ** 2


def norm3(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / (n + 1e-9)


# ================================================================== TIMELINE
_D = [
    ("fade", 1.0),
    ("arrive", 2.6),
    ("lay", 3.6),
    ("leave", 2.4),
    ("eggs", 3.2),
    ("hatch", 1.6),
    ("larva", 12.0),
    ("climb", 3.0),
    ("pupate", 1.6),
    ("pupa", 6.5),
    ("emerge", 2.0),
    ("expand", 4.5),
    ("dry", 2.5),
    ("fly", 5.5),
    ("end", 1.5),
]
T0, TD, _c = {}, {}, 0.0
for _n, _d in _D:
    T0[_n], TD[_n], _c = _c, _d, _c + _d
LIFE_SECONDS = _c


def ph(name, sec):
    return float(np.clip((sec - T0[name]) / TD[name], 0.0, 1.0))


def day(sec):
    return float(
        np.interp(
            sec,
            [T0["lay"], T0["hatch"], T0["pupate"], T0["emerge"]],
            [1.0, 5.0, 20.0, 31.0],
        )
    )


def fade(sec):
    return float(ease(sec / 1.0) * (1.0 - ease((sec - (LIFE_SECONDS - 1.5)) / 1.4)))


# ================================================================== FLORASPAN PARTICLE-LIGHT ENGINE
_nz = {}


def noise(n):
    if n not in _nz:
        _nz[n] = RNG.normal(size=(n, 2)).astype(np.float32)
    return _nz[n]


class Canvas:
    """Collects luminous 2D particle batches (direct + soft bloom) for bilinear splatting."""

    def __init__(self):
        self.fill()

    def fill(self):
        self.batches = []
        self.soft = []

    def add(self, x, y, col, w=1.0, jit=0.0, soft=False):
        x = np.ravel(x).astype(np.float32)
        y = np.ravel(y).astype(np.float32)
        if x.size == 0:
            return
        if jit > 0.2:
            nz = noise(x.size)
            x = x + nz[:, 0] * jit
            y = y + nz[:, 1] * jit - np.abs(nz[:, 0]) * jit * 0.35
        w_arr = np.broadcast_to(np.asarray(w, dtype=np.float32), x.shape)
        c = np.broadcast_to(np.asarray(col, dtype=np.float32), (x.size, 3)) * w_arr[:, None]
        (self.soft if soft else self.batches).append((x, y, c))


screen = Canvas()


def splat(batches, w, h, q):
    if not batches:
        return np.zeros((h, w, 3), np.float32)
    x = np.concatenate([b[0] for b in batches]) / q
    y = np.concatenate([b[1] for b in batches]) / q
    c = np.concatenate([b[2] for b in batches])
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx, fy = x - x0, y - y0
    idx, val = [], []
    q2 = float(q * q)
    for dx, dy, k in (
        (0, 0, (1.0 - fx) * (1.0 - fy)),
        (1, 0, fx * (1.0 - fy)),
        (0, 1, (1.0 - fx) * fy),
        (1, 1, fx * fy),
    ):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        idx.append(np.clip(yi, 0, h - 1) * w + np.clip(xi, 0, w - 1))
        val.append(c * ((k * ok) / q2)[:, None])
    idx = np.concatenate(idx)
    val = np.concatenate(val)
    return np.stack([np.bincount(idx, val[:, i], w * h) for i in range(3)], 1).reshape(h, w, 3).astype(np.float32)


def pool(a, k):
    if k <= 1:
        return a
    h, w, c = a.shape
    return a.reshape(h // k, k, w // k, k, c).mean(axis=(1, 3))


def box(a, r, axis):
    n = a.shape[axis]
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad), axis=axis)
    return (np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis) - np.take(c, np.arange(n), axis)) / (2 * r + 1)


def blur(a, r=2, passes=3):
    for _ in range(passes):
        a = box(box(a, r, 0), r, 1)
    return a


def resize(a, h, w):
    for axis, n in ((0, h), (1, w)):
        m = a.shape[axis]
        pos = (np.arange(n) + 0.5) * m / n - 0.5
        i0 = np.floor(pos).astype(int)
        f = (pos - i0).astype(np.float32).reshape([n if i == axis else 1 for i in range(a.ndim)])
        a = np.take(a, np.clip(i0, 0, m - 1), axis) * (1.0 - f) + np.take(a, np.clip(i0 + 1, 0, m - 1), axis) * f
    return a


GLOW = (0.9, 1.0, 1.1)


def develop(acc, soft, bg_tint):
    h, w, _ = acc.shape
    s1 = pool(acc, max(1, 4 // Q)) * 0.58 + soft
    s2 = pool(s1, 2)
    s3 = pool(s2, 2)
    hh, ww = s1.shape[:2]
    g = blur(s1) * GLOW[0] + resize(blur(s2), hh, ww) * GLOW[1] + resize(blur(s3), hh, ww) * GLOW[2]
    x = resize(g, h, w)
    x *= 2.35
    x += acc * 1.55
    np.negative(x, out=x)
    np.exp(x, out=x)
    x *= -247.35
    x += (bg_tint * 255.0 + 247.35 + 0.5)
    return np.clip(x, 0, 255, out=x).astype(np.uint8)


# ================================================================== 3D CAMERA & LIGHTING
CAM_TARGET = np.array([1.6, 22.0, 0.0], dtype=np.float32)
CAM_DIST = 76.0
CAM_FOV = 38.0


class Camera3D:
    def __init__(self, w, h):
        self.w = w
        self.h = h
        self.focal = (0.5 * h) / math.tan(math.radians(CAM_FOV * 0.5))
        self.user_yaw = 0.0
        self.user_pitch = 0.0
        self.user_zoom = 1.0
        self.pos = np.array([0.0, 26.0, 76.0], dtype=np.float32)
        self.right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    def update(self, sec):
        auto_yaw = math.radians(6.5 * math.sin(sec * 0.14) - 3.5)
        auto_pitch = math.radians(13.0 + 1.5 * math.sin(sec * 0.11 + 0.8))
        yaw = auto_yaw + self.user_yaw
        pitch = float(np.clip(auto_pitch + self.user_pitch, math.radians(-8), math.radians(46)))
        dist = CAM_DIST / max(self.user_zoom, 0.1)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        offset = np.array([dist * cp * sy, dist * sp, dist * cp * cy], dtype=np.float32)
        self.pos = CAM_TARGET + offset
        f = CAM_TARGET - self.pos
        f /= np.linalg.norm(f) + 1e-9
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        r = np.cross(f, world_up)
        r /= np.linalg.norm(r) + 1e-9
        u = np.cross(r, f)
        self.fwd, self.right, self.up = f, r, u

    def project(self, P3):
        d = P3 - self.pos
        xc = d[..., 0] * self.right[0] + d[..., 1] * self.right[1] + d[..., 2] * self.right[2]
        yc = d[..., 0] * self.up[0] + d[..., 1] * self.up[1] + d[..., 2] * self.up[2]
        zc = d[..., 0] * self.fwd[0] + d[..., 1] * self.fwd[1] + d[..., 2] * self.fwd[2]
        zc_safe = np.maximum(zc, 0.5)
        invz = self.focal / zc_safe
        sx = self.w * 0.5 + xc * invz
        sy = self.h * 0.5 - yc * invz
        return sx.astype(np.float32), sy.astype(np.float32), zc.astype(np.float32)


def lighting_state(sec):
    """Daylight while mother arrives, lays eggs & leaves; gentle day/night cycle afterward."""
    cycle_w = win(sec, T0["eggs"] + 0.6, T0["emerge"] - 0.5, 1.2, 1.2)
    p = (day(sec) * 0.55) % 1.0
    sun_el = math.sin(2.0 * math.pi * p)
    day_k = float(np.clip(0.52 + 0.52 * sun_el * 1.35, 0.0, 1.0))
    day_k = mix(0.94, day_k, cycle_w)
    sunset_k = float(math.exp(-((day_k - 0.38) / 0.16) ** 2)) * cycle_w

    ang = mix(0.65, p * 2.0 * math.pi, cycle_w * 0.35)
    lx = -0.52 * math.cos(ang * 0.4) - 0.25
    ly = 0.72 + 0.16 * day_k
    lz = 0.54
    L = np.array([lx, ly, lz], dtype=np.float32)
    L /= np.linalg.norm(L) + 1e-9

    light_col = mix(C3(0.62, 0.74, 1.0), C3(1.06, 1.01, 0.90), day_k)
    light_col = mix(light_col, C3(1.18, 0.74, 0.40), sunset_k * 0.60)
    bg_tint = mix(C3(0.008, 0.008, 0.036), C3(0.022, 0.036, 0.048), day_k)
    bg_tint = mix(bg_tint, C3(0.042, 0.022, 0.026), sunset_k * 0.6)

    return dict(L=L, light_col=light_col, day_k=day_k, sunset_k=sunset_k, cycle_w=cycle_w, p=p, bg_tint=bg_tint)


def emit_3d(cam, light, P3, N3, albedo, weight=0.45, jit=0.18, two_sided=True, sss=0.25, soft=False):
    sx, sy, z = cam.project(P3)
    ok = (z > 2.0) & (sx >= -12) & (sx < W + 12) & (sy >= -12) & (sy < H + 12)
    if not np.any(ok):
        return
    P = P3[ok]
    N = N3[ok]
    al = np.broadcast_to(np.asarray(albedo, dtype=np.float32), (P3.shape[0], 3))[ok]

    V = norm3(cam.pos[None, :] - P)
    ndv = np.sum(N * V, axis=-1, keepdims=True)
    if two_sided:
        N = N * np.where(ndv < 0.0, -1.0, 1.0)
        ndv = np.abs(ndv)

    L = light["L"][None, :]
    ndl = np.sum(N * L, axis=-1, keepdims=True)
    wrap = np.clip((ndl + 0.35) / 1.35, 0.0, 1.0)
    rim = ((1.0 - np.clip(ndv, 0.0, 1.0)) ** 2.4) * 0.45
    lit = al * (0.48 + 0.72 * wrap * light["light_col"][None, :] + rim + sss * np.clip(-ndl, 0.0, 1.0))
    w_arr = np.broadcast_to(np.asarray(weight, dtype=np.float32), (P3.shape[0],))[ok]
    screen.add(sx[ok], sy[ok], lit, w=w_arr, jit=jit, soft=soft)


def emit_points_3d(cam, P3, col, weight=0.6, jit=0.15, soft=False):
    sx, sy, z = cam.project(P3)
    ok = (z > 2.0) & (sx >= -12) & (sx < W + 12) & (sy >= -12) & (sy < H + 12)
    if not np.any(ok):
        return
    c = np.broadcast_to(np.asarray(col, dtype=np.float32), (P3.shape[0], 3))[ok]
    w_arr = np.broadcast_to(np.asarray(weight, dtype=np.float32), (P3.shape[0],))[ok]
    screen.add(sx[ok], sy[ok], c, w=w_arr, jit=jit, soft=soft)


# ================================================================== LUMINOUS GROUND, STARS & MOTES
def _build_env_particles():
    gn = 5200
    ga = RNG.uniform(0, 2 * math.pi, gn)
    gr = np.sqrt(RNG.uniform(0, 1, gn)) * 18.5
    gx, gz = gr * np.cos(ga), gr * np.sin(ga)
    gy = 1.65 * np.exp(-(gr * gr) / 140.0) - 0.35 * np.clip(gr * gr / 600.0, 0.0, 1.5)
    gp = np.stack([gx, gy, gz], -1).astype(np.float32)
    gb = (RNG.uniform(0.25, 1.0, gn) ** 1.6).astype(np.float32)
    gph = RNG.uniform(0, 6.28, gn).astype(np.float32)
    gmoss = np.exp(-((gr - 5.5) / 5.5) ** 2).astype(np.float32)
    gcol = mix(C3(0.45, 0.30, 0.16), C3(0.28, 0.78, 0.24), gmoss[:, None] * 0.72)

    n_peb = 18
    pr = RNG.uniform(2.8, 14.5, n_peb)
    pa = RNG.uniform(0, 2 * math.pi, n_peb)
    px, pz = pr * np.cos(pa), pr * np.sin(pa)
    py = 1.65 * np.exp(-(pr * pr) / 140.0) - 0.35 * np.clip(pr * pr / 600.0, 0.0, 1.5) + 0.14
    ps = RNG.uniform(0.32, 0.75, n_peb).astype(np.float32)
    pcol = mix(C3(0.42, 0.36, 0.30), C3(0.65, 0.56, 0.44), RNG.uniform(0, 1, (n_peb, 1))).astype(np.float32)

    n_gr = 40
    gr_r = RNG.uniform(1.8, 14.0, n_gr)
    gr_a = RNG.uniform(0, 2 * math.pi, n_gr)
    grx, grz = gr_r * np.cos(gr_a), gr_r * np.sin(gr_a)
    gry = 1.65 * np.exp(-(gr_r * gr_r) / 140.0) - 0.35 * np.clip(gr_r * gr_r / 600.0, 0.0, 1.5)
    g_len = RNG.uniform(4.2, 9.8, n_gr) * (1.0 - 0.25 * (gr_r / 15.0))
    g_lean = RNG.uniform(0.28, 0.70, n_gr)
    g_dir = gr_a + RNG.uniform(-0.6, 0.6, n_gr)
    g_hue = RNG.uniform(0.0, 1.0, n_gr)

    n_st = 95
    stx = RNG.uniform(20, W - 20, n_st).astype(np.float32)
    sty = RNG.uniform(20, H * 0.52, n_st).astype(np.float32)
    stph = RNG.uniform(0, 6.28, n_st).astype(np.float32)

    n_dm = 160
    dmx = RNG.uniform(0, W, n_dm).astype(np.float32)
    dmy = RNG.uniform(0, 460, n_dm).astype(np.float32)
    dmv = RNG.uniform(3.0, 10.0, n_dm).astype(np.float32)
    dmph = RNG.uniform(0, 6.28, n_dm).astype(np.float32)

    return (gp, gb, gph, gcol), (px, py, pz, ps, pcol), (grx, gry, grz, g_len, g_lean, g_dir, g_hue), (stx, sty, stph), (dmx, dmy, dmv, dmph)


GROUND_PTS, PEBBLES, GRASS, STARS, MOTES = _build_env_particles()


def add_sphere_3d(cam, light, center, radius, albedo, squash=(1.0, 1.0, 1.0), n_pts=180, weight=0.45):
    idx = np.arange(n_pts, dtype=np.float32)
    y = 1.0 - 2.0 * (idx + 0.5) / n_pts
    rr = np.sqrt(np.clip(1.0 - y * y, 0.0, 1.0))
    th = idx * 2.3999632
    d = np.stack([rr * np.cos(th), y, rr * np.sin(th)], -1)
    sq = np.asarray(squash, dtype=np.float32)
    P = np.asarray(center, dtype=np.float32)[None, :] + d * (radius * sq)[None, :]
    N = norm3(d / sq[None, :])
    emit_3d(cam, light, P, N, albedo, weight=weight, jit=0.15)


def _build_celestial_disc(r_px=15.0, n_pts=240):
    idx = np.arange(n_pts, dtype=np.float32)
    rr = np.sqrt((idx + 0.5) / n_pts) * r_px
    th = idx * 2.3999632
    return (rr * np.cos(th)).astype(np.float32), (rr * np.sin(th)).astype(np.float32), (1.0 - (rr / r_px) ** 1.6).astype(np.float32)


SUN_DX, SUN_DY, SUN_W = _build_celestial_disc(15.0, 260)
MOON_DX, MOON_DY, MOON_W = _build_celestial_disc(12.5, 220)
_RAY_ANG = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False, dtype=np.float32)
_RAY_R = np.linspace(16.0, 44.0, 12, dtype=np.float32)


def render_env_particles(cam, light, sec):
    # Visible luminous Sun (daytime) & Moon (nighttime) with corona & rays
    cw = light["cycle_w"]
    p = light["p"]
    day_k = light["day_k"]

    sun_vis = max(1.0 - cw, cw * float(np.clip(day_k * 1.35, 0.0, 1.0)))
    if sun_vis > 0.02:
        if sec < T0["eggs"] + 1.2:
            drift = sec / (T0["eggs"] + 1.2)
            base_u = 0.14 + 0.10 * drift
            base_v = 0.24 - 0.05 * math.sin(math.pi * 0.5 * drift)
        else:
            drift = (sec - T0["emerge"]) / max(LIFE_SECONDS - T0["emerge"], 1.0)
            drift = float(np.clip(drift, 0.0, 1.0))
            base_u = 0.72 + 0.14 * drift
            base_v = 0.20 - 0.04 * drift
        q_sun = (p * 2.0) % 1.0 if p < 0.5 else (1.0 if p < 0.75 else 0.0)
        sx0 = mix(base_u, 0.14 + 0.72 * q_sun, cw) * W
        sy0 = mix(base_v, 0.28 - 0.13 * math.sin(math.pi * q_sun), cw) * H
        s_col = mix(C3(1.0, 0.58, 0.22), C3(1.0, 0.96, 0.78), day_k)
        screen.add(np.array([sx0]), np.array([sy0]), s_col, w=np.array([42.0 * sun_vis]), soft=True)
        screen.add(sx0 + SUN_DX, sy0 + SUN_DY, s_col, w=(0.55 + 0.75 * SUN_W) * sun_vis, jit=0.15)
        ang_r = _RAY_ANG + sec * 0.12
        rx = sx0 + np.cos(ang_r)[:, None] * _RAY_R[None, :]
        ry = sy0 + np.sin(ang_r)[:, None] * _RAY_R[None, :]
        rw = (0.38 * (1.0 - (_RAY_R - 16.0) / 30.0))[None, :] * sun_vis
        screen.add(rx.ravel(), ry.ravel(), s_col, w=np.broadcast_to(rw, rx.shape).ravel(), jit=0.25)

    moon_vis = cw * max(0.0, 1.0 - day_k * 1.45)
    if moon_vis > 0.02:
        q_moon = ((p - 0.5) * 2.0) % 1.0
        mx0 = (0.14 + 0.72 * q_moon) * W
        my0 = (0.28 - 0.13 * math.sin(math.pi * q_moon)) * H
        m_col = C3(0.76, 0.88, 1.0)
        screen.add(np.array([mx0]), np.array([my0]), C3(0.45, 0.65, 1.0), w=np.array([34.0 * moon_vis]), soft=True)
        cresc = np.clip((MOON_DX + 4.0) / 14.0 + 0.55, 0.28, 1.0)
        screen.add(mx0 + MOON_DX, my0 + MOON_DY, m_col, w=(0.45 + 0.65 * MOON_W) * cresc * moon_vis, jit=0.10)

    night_k = max(0.0, 1.0 - day_k * 1.8)
    if night_k > 0.02:
        stx, sty, stph = STARS
        sw = (0.35 + 0.45 * np.sin(sec * 2.4 + stph)) * night_k
        screen.add(stx, sty, C3(0.85, 0.92, 1.0), w=sw, jit=0.1)

    dmx, dmy, dmv, dmph = MOTES
    mw = 0.18 + 0.18 * np.sin(dmph * 3.0 + 2.0 * sec)
    screen.add(dmx + 14.0 * np.sin(dmph + 0.4 * sec), 80.0 + (dmy - dmv * sec) % 460.0, C3(0.72, 0.86, 1.0), w=mw, jit=0.2)

    gp, gb, gph, gcol = GROUND_PTS
    gw = gb * (0.35 + 0.28 * np.sin(0.9 * sec + gph)) * (0.65 + 0.35 * light["day_k"])
    emit_points_3d(cam, gp, gcol, weight=gw, jit=0.35)

    px, py, pz, ps, pcol = PEBBLES
    for i in range(len(px)):
        add_sphere_3d(cam, light, (px[i], py[i], pz[i]), ps[i], pcol[i], squash=(1.15, 0.52, 0.92), n_pts=48, weight=0.38)

    grx, gry, grz, g_len, g_lean, g_dir, g_hue = GRASS
    u = np.linspace(0.0, 1.0, 26, dtype=np.float32)
    v = np.array([-0.45, 0.0, 0.45], dtype=np.float32)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    uu_f, vv_f = uu.ravel(), vv.ravel()
    pts_list, col_list = [], []
    for i in range(len(grx)):
        sway = 0.48 * math.sin(sec * 1.45 + i * 0.9) * (uu_f ** 1.6)
        dx, dz = math.cos(g_dir[i]), math.sin(g_dir[i])
        L = g_len[i]
        reach = L * g_lean[i] * (uu_f ** 1.55) + sway
        h_y = L * (uu_f - 0.25 * g_lean[i] * (uu_f ** 2.3))
        bw = 0.28 * (1.0 - 0.85 * uu_f)
        P = np.stack([grx[i] + dx * reach - dz * bw * vv_f, gry[i] + h_y, grz[i] + dz * reach + dx * bw * vv_f], -1)
        c_base = mix(C3(0.08, 0.52, 0.12), C3(0.14, 0.72, 0.16), g_hue[i])
        c_tip = mix(C3(0.38, 0.95, 0.24), C3(0.62, 1.0, 0.30), g_hue[i])
        pts_list.append(P)
        col_list.append(mix(c_base, c_tip, uu_f[:, None]))
    emit_points_3d(cam, np.vstack(pts_list), np.vstack(col_list), weight=0.32, jit=0.22)


# ================================================================== LUMINOUS 3D BOTANICAL PLANT
LEAVES_3D = [
    (8.0, 145.0, 11.5, 22.0, 0.34, 0.24),
    (11.8, -55.0, 11.2, 18.0, 0.33, 0.22),
    (19.0, 12.0, 20.2, 18.0, 0.31, 0.20),    # HERO LEAF
    (15.5, 188.0, 14.5, 25.0, 0.33, 0.24),
    (24.0, -125.0, 12.8, 28.0, 0.32, 0.22),
    (28.5, 158.0, 11.8, 34.0, 0.32, 0.20),
    (31.8, 48.0, 11.4, 36.0, 0.32, 0.20),     # PUPA LEAF (matches upper-leaf phyllotaxis, chrysalis hangs below)
    (33.2, -105.0, 10.8, 38.0, 0.31, 0.18),
    (36.2, -32.0, 9.6, 46.0, 0.31, 0.16),
    (39.0, 140.0, 7.6, 56.0, 0.30, 0.14),
    (39.8, -15.0, 7.0, 60.0, 0.30, 0.13),
]
HERO_IDX = 2
HERO_H = LEAVES_3D[HERO_IDX][0]
SITE_H = 31.8
EXT_ARC = 10.0


def stem_pt3(h, sec):
    h = np.asarray(h, dtype=np.float32)
    sway = (h / 42.0) ** 1.4
    x = 0.65 * np.sin(h * 0.12) + 0.50 * sway * np.sin(1.05 * sec + h * 0.08)
    z = 0.45 * np.cos(h * 0.10 + 0.5) - 0.45 + 0.30 * sway * np.cos(0.85 * sec + h * 0.07)
    y = h + 1.4
    return np.stack([x, y, z], -1).astype(np.float32)


def leaf_frame(i, sec):
    h, az_deg, L, lift_deg, wf, droop = LEAVES_3D[i]
    base = stem_pt3(h, sec)
    az = math.radians(az_deg + 2.0 * math.sin(0.8 * sec + i * 1.1))
    lift = math.radians(lift_deg + 2.2 * math.sin(0.95 * sec + i * 0.7))
    rad_dir = np.array([math.cos(az), 0.0, math.sin(az)], dtype=np.float32)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    fwd = rad_dir * math.cos(lift) + world_up * math.sin(lift)
    fwd /= np.linalg.norm(fwd) + 1e-9
    side = np.cross(world_up, rad_dir)
    side /= np.linalg.norm(side) + 1e-9
    up = np.cross(rad_dir, side)
    if i == HERO_IDX:
        tilt = math.radians(-24.0)
        ct, st = math.cos(tilt), math.sin(tilt)
        up, side = up * ct + side * st, -up * st + side * ct
    return base, fwd, up, side, L, wf, droop


def leaf_eval3(i, sec, u, v):
    base, fwd, up, side, L, wf, droop = leaf_frame(i, sec)
    u = np.asarray(u, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    p0 = base + fwd * (0.11 * L)
    u_cl = np.clip(u, 0.0, 1.0)
    hw = wf * L * (np.maximum(0.0, np.sin(math.pi * (u_cl ** 0.72))) ** 0.88)
    arch_f = L * (u_cl - 0.14 * droop * (u_cl ** 2.6))
    arch_u = L * (-droop * 1.15 * (u_cl ** 2.15) + 0.12 * np.sin(math.pi * u_cl))
    av = np.abs(v)
    cup = hw * (0.18 * av - 0.10 * (av ** 2.4))
    P = p0 + arch_f[..., None] * fwd + (arch_u + cup)[..., None] * up + (v * hw)[..., None] * side
    N = np.broadcast_to(up, P.shape).astype(np.float32)
    return P.astype(np.float32), N


def add_tube_3d(cam, light, P_spine, rad, col_fn, n_theta=16, weight=0.45):
    M = len(P_spine)
    tg = norm3(np.gradient(P_spine, axis=0))
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    b1 = np.cross(tg, ref[None, :])
    small = np.linalg.norm(b1, axis=-1) < 0.15
    if np.any(small):
        b1[small] = np.cross(tg[small], np.array([1.0, 0.0, 0.0], dtype=np.float32))
    b1 = norm3(b1)
    b2 = norm3(np.cross(tg, b1))

    s_vals = np.linspace(0.0, 1.0, M, dtype=np.float32)
    th_vals = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float32)
    S, TH = np.meshgrid(s_vals, th_vals, indexing="ij")
    N = b1[:, None, :] * np.cos(TH)[:, :, None] + b2[:, None, :] * np.sin(TH)[:, :, None]
    P = P_spine[:, None, :] + N * rad[:, None, None]
    albedo = col_fn(S.ravel(), TH.ravel())
    emit_3d(cam, light, P.reshape(-1, 3), norm3(N.reshape(-1, 3)), albedo, weight=weight, jit=0.16)


# ================================================================== HERO PATH (3D CATERPILLAR ROAD)
LP_UV = np.array(
    [
        (0.60, 0.20),
        (0.66, 0.34),
        (0.70, 0.42),
        (0.58, 0.38),
        (0.44, 0.35),
        (0.30, 0.31),
        (0.17, 0.22),
        (0.06, 0.10),
        (0.0, 0.0),
    ],
    dtype=np.float32,
)
MOLT_F, MOLT_W = (0.22, 0.42, 0.62, 0.82), 0.07


def prog_larva(g):
    pause = sum(float(np.clip((g - m) / MOLT_W, 0.0, 1.0)) * MOLT_W for m in MOLT_F)
    return (g - pause) / (1.0 - len(MOLT_F) * MOLT_W)


def hero_state(sec):
    seg = np.hypot(*np.diff(LP_UV, axis=0).T)
    tt = np.concatenate([[0.0], np.cumsum(seg)])
    tt /= tt[-1]
    f = np.linspace(0.0, 1.0, 72, dtype=np.float32)
    u = np.interp(f, tt, LP_UV[:, 0]).astype(np.float32)
    v = np.interp(f, tt, LP_UV[:, 1]).astype(np.float32)
    lp3, ln3 = leaf_eval3(HERO_IDX, sec, u, v)

    hs = np.linspace(HERO_H, SITE_H, 36, dtype=np.float32)[1:]
    sp3 = stem_pt3(hs, sec)
    sn3 = np.tile(np.array([0.75, 0.0, 0.66], dtype=np.float32), (len(sp3), 1))
    sp3 = sp3 + sn3 * 0.45

    # Crawl right onto the pupa leaf's petiole (bota) where the chrysalis will form
    pupa_base = stem_pt3(SITE_H, sec)
    bt = np.linspace(0.0, 1.0, 8, dtype=np.float32)[1:]
    pet_path = pupa_base[None, :] + bt[:, None] * np.array([0.85, 0.05, 0.45], dtype=np.float32)[None, :]
    pet_nrm = np.tile(np.array([0.35, 0.88, 0.32], dtype=np.float32), (len(pet_path), 1))

    path3 = np.vstack([lp3, sp3, pet_path])
    nrm3 = np.vstack([ln3, sn3, pet_nrm])
    uu = np.concatenate([u, np.zeros(len(sp3) + len(pet_path), dtype=np.float32)])

    d0 = path3[1] - path3[0]
    d0 /= np.linalg.norm(d0) + 1e-9
    path3 = np.vstack([path3[0] - d0 * EXT_ARC, path3])
    nrm3 = np.vstack([nrm3[0], nrm3])
    uu = np.concatenate([[u[0]], uu])

    dseg = np.linalg.norm(np.diff(path3, axis=0), axis=-1)
    cum = np.concatenate([[0.0], np.cumsum(dseg)]).astype(np.float32)
    return dict(
        path=path3,
        nrm=nrm3,
        cum=cum,
        u=uu,
        Aleaf=float(cum[len(lp3)]),
        Aend=float(cum[-1]),
        Am=float(cum[1 + int(round(tt[2] * 71))]),
    )


def head_arc(sec, HS):
    g = (sec - T0["larva"]) / TD["larva"]
    if g <= 0.0:
        return EXT_ARC
    if g <= 1.0:
        return EXT_ARC + (HS["Aleaf"] - EXT_ARC) * prog_larva(g)
    return HS["Aleaf"] + (HS["Aend"] - HS["Aleaf"]) * float(ease(ph("climb", sec)))


_LEAF_CACHE = {}


def _get_leaf_particles(i):
    if i not in _LEAF_CACHE:
        n_edge = 260 if i == HERO_IDX else 160
        n_mid = 120 if i == HERO_IDX else 80
        n_fill = 900 if i == HERO_IDX else 450

        ue = np.concatenate([np.linspace(0.005, 0.98, n_edge), np.linspace(0.005, 0.98, n_edge)])
        ve = np.concatenate([np.full(n_edge, 0.98), np.full(n_edge, -0.98)])
        we = np.full(2 * n_edge, 0.85, dtype=np.float32)

        um = np.linspace(0.005, 0.96, n_mid)
        vm = np.zeros(n_mid)
        wm = np.full(n_mid, 0.90, dtype=np.float32)

        uf_in = RNG.uniform(0.03, 0.97, n_fill).astype(np.float32)
        vf_in = RNG.uniform(-0.96, 0.96, n_fill).astype(np.float32)
        wf_in = np.full(n_fill, 0.34, dtype=np.float32)

        uf = np.concatenate([ue, um, uf_in]).astype(np.float32)
        vf = np.concatenate([ve, vm, vf_in]).astype(np.float32)
        wt = np.concatenate([we, wm, wf_in]).astype(np.float32)

        av = np.abs(vf)
        young = ease((LEAVES_3D[i][0] - 18.0) / 24.0)
        c_deep = mix(C3(0.08, 0.52, 0.14), C3(0.18, 0.78, 0.18), young)
        c_mid = mix(C3(0.22, 0.86, 0.24), C3(0.42, 0.98, 0.30), young)
        col = mix(c_deep, c_mid, (0.35 + 0.65 * (1.0 - av ** 1.4))[:, None])
        is_vein = (av < 0.04) | (av > 0.94)
        col[is_vein] = mix(col[is_vein], C3(0.65, 1.0, 0.42), 0.65)
        _LEAF_CACHE[i] = (uf, vf, wt, col.astype(np.float32))
    return _LEAF_CACHE[i]


def render_plant(cam, light, sec, HS):
    hs = np.linspace(0.0, 41.2, 220, dtype=np.float32)
    sp = stem_pt3(hs, sec)
    rad = np.linspace(0.74, 0.24, len(hs), dtype=np.float32)
    for lh, *_ in LEAVES_3D:
        rad += 0.10 * np.exp(-((hs - lh) / 0.65) ** 2)

    def stem_col(s, th):
        c_stem = mix(C3(0.14, 0.62, 0.16), C3(0.38, 0.94, 0.26), s[:, None])
        return c_stem.astype(np.float32)

    add_tube_3d(cam, light, sp, rad, stem_col, n_theta=14, weight=0.40)
    add_sphere_3d(cam, light, stem_pt3(41.5, sec), 0.56, C3(0.55, 0.98, 0.30), squash=(0.65, 1.75, 0.65), n_pts=72, weight=0.55)

    uh = float(np.interp(head_arc(sec, HS), HS["cum"], HS["u"]))
    eat = head_arc(sec, HS) > HS["Am"]

    for i in range(len(LEAVES_3D)):
        base, fwd, up, side, L, wf, droop = leaf_frame(i, sec)
        tp = np.linspace(0.0, 1.0, 22, dtype=np.float32)
        # Seamless petiole joint curving & tapering into the leaf blade midrib
        pet_pts = base[None, :] + (tp * 0.145 * L)[:, None] * fwd[None, :] + (0.0075 * L * tp ** 1.2)[:, None] * up[None, :]
        add_tube_3d(
            cam, light, pet_pts, np.linspace(0.19, 0.035, 22, dtype=np.float32),
            lambda s, th: mix(C3(0.22, 0.72, 0.18), C3(0.45, 0.94, 0.30), s[:, None]),
            n_theta=8, weight=0.40,
        )

        uf, vf, wt, base_col = _get_leaf_particles(i)
        keep = np.ones_like(uf, dtype=bool)
        bitten_edge = np.zeros_like(uf, dtype=bool)
        if i == HERO_IDX and eat:
            notch = 0.46 + 0.15 * np.abs(np.sin(uf * 30.0)) + 0.05 * np.sin(uf * 17.0)
            in_span = (uf > min(uh, 0.72) - 0.025) & (uf < 0.72)
            bite = (vf > notch) & in_span
            bitten_edge = (vf > notch - 0.06) & (~bite) & in_span
            keep = ~bite

        uf, vf = uf[keep], vf[keep]
        bitten_edge = bitten_edge[keep]
        P, N = leaf_eval3(i, sec, uf, vf)
        col = base_col[keep].copy()
        w_l = wt[keep]
        if np.any(bitten_edge):
            col[bitten_edge] = C3(0.95, 0.65, 0.25)
        emit_3d(cam, light, P, N, col, weight=w_l, jit=0.22)


# ================================================================== LUMINOUS EGGS & HATCHLINGS
EGG_UV = [(0.60, 0.20), (0.50, -0.24), (0.70, -0.10), (0.43, 0.28)]
TE = [T0["lay"] + 0.7 + 0.9 * i for i in range(4)]
TH = T0["hatch"] + 0.45 * TD["hatch"]


def egg_pos3(sec, i):
    u, v = EGG_UV[i]
    P, N = leaf_eval3(HERO_IDX, sec, np.array([u], dtype=np.float32), np.array([v], dtype=np.float32))
    return P[0], N[0]


def render_eggs(cam, light, sec):
    hat = sec - TH
    for i in range(4):
        a = sec - TE[i]
        if a < 0.0:
            continue
        p0, n0 = egg_pos3(sec, i)
        pop = popback(a / 0.45)
        dev = float(np.clip(a / (TH - TE[i]), 0.0, 1.0))
        shell = 1.0 - 0.58 * float(ease((hat - 0.3) / 3.0))
        re = 0.62 * pop * (0.62 + 0.38 * shell)
        wob = np.zeros(3, dtype=np.float32)
        if -0.55 < hat < 0.25:
            wob[0] = 0.08 * math.sin(sec * 65.0)
        center = p0 + n0 * (re * 0.80) + wob

        n_pts = 110
        idx = np.arange(n_pts, dtype=np.float32)
        y = 1.0 - 2.0 * (idx + 0.5) / n_pts
        rr = np.sqrt(np.clip(1.0 - y * y, 0.0, 1.0))
        th = idx * 2.3999632
        d = np.stack([rr * np.cos(th), y, rr * np.sin(th)], -1)
        P = center[None, :] + d * re * np.array([1.0, 1.08, 1.0], dtype=np.float32)
        N = norm3(d)

        col = mix(C3(1.0, 0.92, 0.45), C3(0.95, 0.65, 0.25), float(smooth(dev, 0.40, 0.50)))
        col = np.broadcast_to(col, (n_pts, 3)).copy()
        if hat > 0.0:
            col = mix(col, C3(0.92, 0.92, 0.88), float(ease(hat / 1.5)) * 0.75)
            keep = y < (0.68 - 0.18 * float(ease(hat / 0.5)))
            P, N, col = P[keep], N[keep], col[keep]
        emit_3d(cam, light, P, N, col, weight=0.72, jit=0.14)

    for i in (1, 2, 3):
        p = (sec - TH - 0.3) / 2.4
        if p <= 0.0 or p >= 1.0:
            continue
        e = float(ease(p))
        u0, v0 = EGG_UV[i]
        ts = np.linspace(max(0.0, e - 0.08), e, 16, dtype=np.float32)
        P_sp, N_sp = leaf_eval3(HERO_IDX, sec, u0 + 0.08 * (i - 2) * ts, v0 + (-1.05 - v0) * ts)
        P_sp = P_sp + N_sp * 0.24
        rad = np.linspace(0.16, 0.23, 16, dtype=np.float32)
        add_tube_3d(cam, light, P_sp, rad, lambda s, th: np.broadcast_to(C3(0.90, 0.35, 0.15), (len(s), 3)), n_theta=10, weight=0.60)


# ================================================================== LUMINOUS CATERPILLAR
HI = [0.28, 0.40, 0.58, 0.82]
NS_CAT = 72


def cat_size(sec):
    g = (sec - T0["larva"]) / TD["larva"]
    if g <= 0.0:
        return 0.20
    b = [0.0, *MOLT_F, 1.0]
    lo = [0.20, 0.30, 0.44, 0.64, 0.88]
    hi = [*HI, 1.0]
    g = min(g, 1.0)
    i = max(j for j in range(5) if g >= b[j])
    if i > 0 and g < b[i] + MOLT_W:
        return float(mix(hi[i - 1], lo[i], ease((g - b[i]) / MOLT_W)))
    s0 = b[i] + (MOLT_W if i else 0.0)
    return float(mix(lo[i], hi[i], (g - s0) / (b[i + 1] - s0)))


def cat_dims(size):
    return 1.3 + 7.0 * size, 0.26 + 0.96 * size


def cat_geom3(sec, HS, size):
    a_h = head_arc(sec, HS)
    Lc, Rc = cat_dims(size)
    s = np.linspace(0.0, 1.0, NS_CAT, dtype=np.float32)
    a = np.maximum(a_h - Lc * s, 0.0)
    P = np.stack([np.interp(a, HS["cum"], HS["path"][:, k]) for k in range(3)], -1).astype(np.float32)
    Ns = norm3(np.stack([np.interp(a, HS["cum"], HS["nrm"][:, k]) for k in range(3)], -1)).astype(np.float32)
    cap = np.sqrt(np.clip(1.0 - np.abs(2.0 * s - 1.0) ** 8, 0.0, 1.0))
    thorax = 1.0 + 0.18 * np.exp(-((s - 0.18) / 0.11) ** 2)
    rad = Rc * thorax * (1.0 - 0.30 * s) * (0.28 + 0.72 * cap) * (1.0 + 0.09 * np.cos(2.0 * math.pi * s * 11.0))
    crawl_wave = np.maximum(0.0, np.sin(2.0 * math.pi * s * 1.4 - 5.5 * sec)) * 0.22 * Rc * (1.0 - np.abs(2.0 * s - 1.0))
    P = P + Ns * (rad * 0.85 + crawl_wave)[:, None]
    return P, rad.astype(np.float32), Ns, s


def cat_color_realistic(s, th, g):
    gk = float(smooth(g, 0.28, 0.24))
    seg_wave = (0.5 + 0.5 * np.cos(2.0 * math.pi * s * 11.0))[:, None]
    c_early = mix(C3(0.65, 0.22, 0.10), C3(0.95, 0.35, 0.15), seg_wave)
    c_late = mix(C3(0.28, 0.88, 0.18), C3(0.55, 1.0, 0.25), seg_wave)
    sad = ease((s - 0.34) / 0.06) * (1.0 - ease((s - 0.62) / 0.06))
    col = mix(c_early, c_late, gk)
    col = mix(col, C3(1.0, 0.96, 0.80), (sad * (0.88 - 0.62 * gk))[:, None])
    eg = float(smooth(gk, 0.38, 0.28))
    if eg > 0.01:
        side_ang = np.abs(np.cos(th))
        d2 = ((s - 0.20) / 0.058) ** 2 + ((side_ang - 0.82) / 0.28) ** 2
        ring = ((d2 >= 0.92) & (d2 < 1.95)) * eg
        col = mix(col, C3(1.0, 0.88, 0.15), ring[:, None])
    return col.astype(np.float32)


def render_caterpillar(cam, light, sec, HS):
    g = (sec - T0["larva"]) / TD["larva"]
    hk = float(ease((sec - TH) / 0.9))
    if hk <= 0.01:
        return
    size = cat_size(sec) * (0.45 + 0.55 * hk)
    P, rad, Ns, _ = cat_geom3(sec, HS, size)
    gk = float(smooth(g, 0.28, 0.24))
    add_tube_3d(cam, light, P, rad, lambda s, th: cat_color_realistic(s, th, g), n_theta=18, weight=0.58)
    Rc = cat_dims(size)[1]
    add_sphere_3d(cam, light, P[0], 0.78 * Rc, mix(C3(0.55, 0.20, 0.10), C3(0.45, 0.88, 0.22), gk), n_pts=72, weight=0.65)


# ================================================================== LUMINOUS HANGING SILK & CHRYSALIS
def shell_geom3(sec):
    # Hang right beside the main stem under the pupa leaf's petiole (almost touching the stem!)
    anchor = stem_pt3(SITE_H, sec) + np.array([0.85, 0.05, 0.45], dtype=np.float32)
    s = np.linspace(0.0, 1.0, NS_CAT, dtype=np.float32)
    ang = math.radians(8.0)
    sway = 0.16 * math.sin(1.1 * sec) * (1.0 - s)
    x = anchor[0] + (1.0 - s) * 7.0 * math.sin(ang) + sway + 0.42 * np.sin(math.pi * s)
    y = anchor[1] - (1.0 - s) * 7.0 * math.cos(ang)
    z = anchor[2] + (1.0 - s) * 1.2 * math.sin(ang) + 0.22 * np.sin(math.pi * s)
    P = np.stack([x, y, z], -1).astype(np.float32)
    rad = (1.36 * (np.maximum(0.0, np.sin(math.pi * (s ** 0.72))) ** 0.82) + 0.10).astype(np.float32)
    return P, rad


def render_silk(cam, light, sec):
    sk = float(smooth(sec, T0["climb"] + 1.8, 1.5))
    if sk <= 0.01:
        return
    Ps, rs = shell_geom3(sec)
    silk_white = C3(0.95, 0.97, 1.0)
    add_sphere_3d(cam, light, Ps[-1], 0.38 * sk, silk_white, n_pts=40, weight=0.75)
    mid_i = int(0.62 * (NS_CAT - 1))
    bx = Ps[mid_i]
    st_pt = stem_pt3(bx[1] - 1.2, sec) + np.array([0.28, 0.0, 0.18], dtype=np.float32)
    t = np.linspace(0.0, 1.0, 26, dtype=np.float32) * sk
    for sign in (-1.0, 1.0):
        off = np.array([0.0, sign * 0.14, sign * 0.42], dtype=np.float32)
        p_end = bx + np.array([rs[mid_i] * 0.55, 0.0, sign * rs[mid_i] * 0.45], dtype=np.float32)
        pts = st_pt[None, :] + (p_end - st_pt)[None, :] * t[:, None] + off[None, :] * np.sin(math.pi * t)[:, None] * 0.40
        emit_points_3d(cam, pts, silk_white, weight=0.65, jit=0.08)


def render_pupa(cam, light, sec, HS):
    p, q = ph("pupate", sec), ph("pupa", sec)
    Pc, rc, _, _ = cat_geom3(sec, HS, 1.0)
    Ps, rs = shell_geom3(sec)
    # Reverse shell spine/radius so s=0 (head/top) aligns with Pc[0] and s=1 (tail/bottom) with Pc[-1]
    Ps, rs = Ps[::-1], rs[::-1]
    m = float(ease((p - 0.12) / 0.75))
    P = mix(Pc, Ps, m)
    rad = mix(rc, rs, m)
    if T0["emerge"] - 0.8 < sec < T0["emerge"] + 0.6:
        P = P + np.array([0.09 * math.sin(sec * 45.0), 0.0, 0.04 * math.cos(sec * 45.0)], dtype=np.float32)
    rv = float(smooth(q, 0.58, 0.38))
    husk = float(smooth(sec, T0["emerge"] + 0.25, 2.2))
    # Progressive head-to-tail white silk wrap during pupate (s=0 at head/top down to s=1 at tail/bottom)
    wrap_front = 1.14 * float(ease(p / 0.88))

    def pupa_col(s, th):
        cc = cat_color_realistic(s, th, 1.0)
        sc = mix(C3(0.32, 0.88, 0.28), C3(0.88, 0.78, 0.30), float(smooth(q, 0.18, 0.32)))
        sc = mix(sc, C3(0.75, 0.58, 0.28), float(smooth(q, 0.52, 0.30)))
        if rv > 0.01:
            in_wing = (((s - 0.42) / 0.24) ** 2 + ((np.cos(th) - 0.2) / 0.75) ** 2) < 1.0
            sc = mix(sc, C3(0.10, 0.75, 1.0), (in_wing * rv * 0.85)[:, None])
        if husk > 0.01:
            sc = mix(sc, C3(0.85, 0.80, 0.68), husk * 0.65)
        col = mix(cc, sc, m)
        if q < 0.25:
            silk_cov = ease((wrap_front - s) / 0.14) * (1.0 - float(ease(q / 0.25)))
            col = mix(col, C3(0.95, 0.97, 1.0), silk_cov[:, None] * 0.88)
        return col.astype(np.float32)

    add_tube_3d(cam, light, P, rad, pupa_col, n_theta=20, weight=0.62)


# ================================================================== LUMINOUS SWALLOWTAIL BUTTERFLY (floraspan_fixed.py shape!)
def _bez(start, curves, n=24):
    p = np.array(start, float)
    pts = [p]
    t = np.linspace(0, 1, n, endpoint=False)[1:, None]
    for c1, c2, e in curves:
        c1, c2, e = (np.array(q, float) for q in (c1, c2, e))
        pts.extend((1 - t) ** 3 * p + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * e)
        pts.append(e)
        p = e
    return np.array(pts, dtype=np.float32)


FORE_POLY = _bez(
    (0.14, 0.34),
    [
        ((2.38, 2.66), (5.74, 5.18), (8.46, 5.94)),
        ((8.82, 5.99), (8.90, 5.66), (8.68, 5.10)),
        ((7.98, 3.22), (6.78, 0.98), (5.38, -0.50)),
        ((3.78, -0.98), (1.54, -0.70), (0.14, -0.22)),
    ],
)
HIND_POLY = _bez(
    (0.14, -0.14),
    [
        ((2.10, -0.34), (4.62, -0.78), (6.22, -1.34)),
        ((6.50, -1.74), (6.44, -2.18), (6.22, -2.46)),
        ((6.50, -2.86), (6.38, -3.30), (6.10, -3.58)),
        ((6.27, -3.98), (6.05, -4.42), (5.71, -4.65)),
        ((5.99, -5.66), (6.22, -6.58), (6.02, -6.89)),
        ((5.82, -7.11), (5.49, -6.89), (5.38, -6.50)),
        ((5.21, -5.82), (5.10, -5.21), (4.98, -4.93)),
        ((4.54, -5.38), (4.03, -5.49), (3.70, -5.21)),
        ((3.25, -5.66), (2.69, -5.71), (2.35, -5.38)),
        ((1.90, -5.66), (1.34, -5.49), (1.06, -4.98)),
        ((0.50, -3.98), (0.22, -2.10), (0.11, -0.50)),
    ],
)


def _inside(poly, x, y):
    ins = np.zeros(x.shape, dtype=bool)
    for p, q in zip(poly, np.roll(poly, -1, 0)):
        ins ^= ((p[1] > y) != (q[1] > y)) & (x < p[0] + (y - p[1]) * (q[0] - p[0]) / (q[1] - p[1] + 1e-12))
    return ins


def _build_wing_mesh(poly, hind, n_fill=1500, n_edge=260):
    lo, hi = poly.min(0), poly.max(0)
    pts = []
    while sum(len(b) for b in pts) < n_fill:
        cand = RNG.uniform(lo, hi, size=(n_fill * 2, 2)).astype(np.float32)
        pts.append(cand[_inside(poly, cand[:, 0], cand[:, 1])])
    fill = np.concatenate(pts, 0)[:n_fill]
    ei = RNG.integers(0, len(poly), n_edge)
    et = RNG.random(n_edge).astype(np.float32)[:, None]
    edge = poly[ei] * (1.0 - et) + poly[(ei + 1) % len(poly)] * et
    xy = np.vstack([fill, edge])
    wt = np.concatenate([np.full(n_fill, 0.55, np.float32), np.full(n_edge, 1.05, np.float32)])
    x, y = xy[:, 0], xy[:, 1]

    d = np.min(np.hypot(x[:, None] - poly[None, ::2, 0], y[:, None] - poly[None, ::2, 1]), axis=1)
    a0, b0 = 0.3, (0.5 if not hind else -1.1)
    rad = np.hypot(x - a0, y - b0)
    ang = np.arctan2(y - b0, x - a0)

    irid_k = ease((rad / 8.5 - 0.04) / 0.62)
    c_irid = mix(C3(0.08, 0.90, 1.00), C3(0.12, 0.42, 1.00), irid_k[:, None])
    c_irid = mix(c_irid, C3(0.10, 0.98, 0.80), np.exp(-((rad / 2.6) ** 2))[:, None] * 0.45)

    border = (1.0 - ease((d - 0.22) / 1.15)) * ease((x - 1.3) / 0.85)
    tail_dark = ease((-y - 4.8) / 1.0) if hind else np.zeros_like(x)
    veins = np.exp(-(((((ang / 0.165) + 0.5) % 1.0) - 0.5) / 0.055) ** 2) * ease((rad - 1.2) / 0.8)
    black_k = np.clip(border + tail_dark + veins * 0.55, 0.0, 1.0)
    dorsal = mix(c_irid, C3(0.08, 0.12, 0.24), black_k[:, None])

    orange = C3(1.00, 0.52, 0.14)
    cream = C3(1.00, 0.95, 0.82)
    spots = (
        [(8.2, 4.8, 0.26, cream), (7.8, 3.6, 0.26, cream), (7.2, 2.4, 0.26, cream), (6.5, 1.2, 0.26, cream), (5.7, 0.2, 0.26, cream)]
        if not hind
        else [
            (5.4, -1.8, 0.34, orange),
            (5.5, -2.7, 0.34, orange),
            (5.3, -3.6, 0.34, orange),
            (4.7, -4.2, 0.30, orange),
            (5.9, -2.0, 0.20, cream),
            (6.0, -3.1, 0.20, cream),
            (5.6, -4.1, 0.20, cream),
        ]
    )
    for cx, cy, r, c in spots:
        mk = (x - cx) ** 2 + (y - cy) ** 2 < r * r
        dorsal[mk] = c
        wt[mk] = 1.15
    return x, y, dorsal.astype(np.float32), wt


_WF = _build_wing_mesh(FORE_POLY, False)
_WH = _build_wing_mesh(HIND_POLY, True)
WA = np.concatenate([_WF[0], _WH[0]])
WB = np.concatenate([_WF[1], _WH[1]])
W_DORSAL = np.concatenate([_WF[2], _WH[2]])
W_WT = np.concatenate([_WF[3], _WH[3]])
W_NOISE = RNG.normal(size=(len(WA), 3)).astype(np.float32)

BX = np.array([1.1, 0.9, 0.5, 0.0, -0.5, -1.0, -1.8, -2.8, -3.7, -4.4], dtype=np.float32)
BRr = np.array([0.14, 0.42, 0.54, 0.54, 0.42, 0.36, 0.34, 0.28, 0.18, 0.07], dtype=np.float32)
B_SCALE = 1.06


def body_spine3(B, curl, kb):
    f, u, _ = B
    t = np.linspace(0.0, 1.0, 32, dtype=np.float32)
    t10 = np.linspace(0.0, 1.0, 10, dtype=np.float32)
    xs = np.interp(t, t10, BX)
    rs = np.interp(t, t10, BRr) * kb
    pts = (f[None, :] * xs[:, None] + u[None, :] * (-curl * 1.65 * (t ** 2.2))[:, None]) * kb
    return pts.astype(np.float32), rs.astype(np.float32)


def tail_off3(B, curl, kb=1.0):
    return body_spine3(B, curl, kb * B_SCALE)[0][-1]


def basis_from_dir(fwd, bank=0.0):
    f = np.asarray(fwd, dtype=np.float32)
    f /= np.linalg.norm(f) + 1e-9
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(f @ world_up)) > 0.96:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    r = np.cross(f, world_up)
    r /= np.linalg.norm(r) + 1e-9
    u = np.cross(r, f)
    cb, sb = math.cos(bank), math.sin(bank)
    return f, u * cb + r * sb, -u * sb + r * cb


def lerp_basis(B1, B2, k):
    f = mix(B1[0], B2[0], k)
    f /= np.linalg.norm(f) + 1e-9
    u = mix(B1[1], B2[1], k)
    u = u - f * float(u @ f)
    u /= np.linalg.norm(u) + 1e-9
    return f, u, np.cross(f, u)


def render_butterfly(cam, light, C3_pos, B, flap=0.0, sweep=0.0, k=1.0, crumple=0.0, curl=0.0, alpha=1.0, kb=1.0):
    if alpha <= 0.02:
        return
    f, u, r = B
    k, kb = k * B_SCALE, kb * B_SCALE
    C = np.asarray(C3_pos, dtype=np.float32)

    S3, rs = body_spine3(B, curl, kb)
    add_tube_3d(cam, light, C[None, :] + S3, rs, lambda s, th: np.broadcast_to(C3(0.28, 0.38, 0.56), (len(s), 3)), n_theta=12, weight=0.65 * alpha)
    hp = C + (f * 1.38 + u * 0.14) * kb
    add_sphere_3d(cam, light, hp, 0.42 * kb, C3(0.35, 0.45, 0.65), n_pts=48, weight=0.70 * alpha)

    tt = np.linspace(0.0, 1.0, 18, dtype=np.float32)[:, None]
    for sg in (-1.0, 1.0):
        ant = C[None, :] + (f[None, :] * (1.5 + 2.7 * tt) + u[None, :] * (0.2 + 0.9 * tt - 0.5 * tt ** 2) + r[None, :] * sg * (0.16 + 1.05 * tt)) * kb
        emit_points_3d(cam, ant, C3(0.75, 0.85, 1.0), weight=0.65 * alpha, jit=0.08)

    cp_, sp_ = math.cos(sweep), math.sin(sweep)
    cf, sf = math.cos(flap), math.sin(flap)
    hinge = C + (0.20 * f + 0.34 * u) * kb

    for sg in (1.0, -1.0):
        wd = cf * (sg * r) + sf * u
        span = -sp_ * f + cp_ * wd
        chord = cp_ * f + sp_ * wd
        wnrm = sg * np.cross(span, chord)
        wnrm /= np.linalg.norm(wnrm) + 1e-9
        camber = 0.65 * k * math.sin(flap) * ((WA / 8.6) ** 2)
        pts = hinge[None, :] + (WA * k)[:, None] * span[None, :] + (WB * k)[:, None] * chord[None, :] + camber[:, None] * wnrm[None, :]
        if crumple > 0.01:
            pts = pts + W_NOISE * (crumple * (0.28 + 0.55 * k))
        emit_points_3d(cam, pts, W_DORSAL, weight=W_WT * alpha, jit=0.18)


# ================================================================== 3D FLIGHT CHOREOGRAPHY
def catmull3(pts, x):
    pts = np.asarray(pts, dtype=np.float32)
    n = len(pts) - 1
    x = min(max(float(x), 0.0), 1.0) * n
    i = min(int(x), n - 1)
    w = x - i
    p0 = pts[i - 1] if i > 0 else 2.0 * pts[0] - pts[1]
    p1, p2 = pts[i], pts[i + 1]
    p3 = pts[i + 2] if i + 2 <= n else 2.0 * pts[n] - pts[n - 1]
    return 0.5 * (2.0 * p1 + (-p0 + p2) * w + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (w ** 2) + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (w ** 3))


def tangent3(pts, x):
    d = catmull3(pts, min(x + 0.02, 1.0)) - catmull3(pts, max(x - 0.02, 0.0))
    return d / (np.linalg.norm(d) + 1e-9)


def wingbeat(sec, hz, mid, amp):
    return math.radians(mid + amp * math.sin(2.0 * math.pi * hz * sec))


B_HOVER = basis_from_dir(np.array([-0.68, 0.58, 0.44], dtype=np.float32), bank=math.radians(-26.0))
ARR_3D = [(28.0, 46.0, -14.0), (16.0, 41.0, -18.0), (2.0, 43.0, -16.0), (-12.0, 38.0, -6.0), (-16.0, 30.0, 8.0), (-6.0, 24.5, 14.0), (4.0, 24.0, 10.0)]


def hover_pos3(sec):
    off = tail_off3(B_HOVER, 1.0)
    Hs = [egg_pos3(sec, i)[0] + egg_pos3(sec, i)[1] * 0.45 - off for i in range(4)]
    times = [T0["lay"], TE[0], TE[0] + 0.4, TE[1] - 0.2, TE[1], TE[1] + 0.4, TE[2] - 0.2, TE[2], TE[2] + 0.4, TE[3] - 0.2, TE[3], T0["leave"]]
    idx = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    return np.array([np.interp(sec, times, [Hs[j][k] for j in idx]) for k in range(3)], dtype=np.float32)


def render_mother_flight(cam, light, sec):
    if sec < T0["arrive"] or sec >= T0["eggs"]:
        return
    if sec < T0["lay"]:
        u = ph("arrive", sec)
        pts = ARR_3D + [tuple(hover_pos3(T0["lay"]))]
        x = 1.0 - (1.0 - u) ** 1.5
        k = float(smooth(u, 0.72, 0.28))
        B = lerp_basis(basis_from_dir(tangent3(pts, x)), B_HOVER, k)
        render_butterfly(cam, light, catmull3(pts, x), B, flap=mix(wingbeat(sec, 3.4, 8, 52), wingbeat(sec, 4.8, 16, 36), k), curl=0.5 * k)
    elif sec < T0["leave"]:
        co = max(math.exp(-((sec - te) / 0.22) ** 2) for te in TE)
        bob = np.array([0.25 * math.sin(8.2 * sec), 0.35 * math.sin(11.9 * sec), 0.20 * math.cos(7.1 * sec)], dtype=np.float32) * (1.0 - co)
        render_butterfly(cam, light, hover_pos3(sec) + bob, B_HOVER, flap=wingbeat(sec, 4.8, 16, 36), curl=0.35 + 0.65 * co)
    else:
        u = ph("leave", sec)
        c0 = hover_pos3(T0["leave"])
        pts = [
            tuple(c0),
            (c0[0] + 3.0, c0[1] + 2.6, c0[2] + 4.8),
            (15.0, 35.5, 12.5),
            (11.0, 41.0, 14.0),
            (1.0, 47.0, 6.0),
            (-12.0, 54.5, -9.0),
            (-28.0, 64.0, -28.0),
        ]
        x = u ** 1.25
        k = float(smooth(u, 0.0, 0.28))
        bank = math.radians(-28.0 * math.sin(math.pi * u))
        flutter = np.array([0.0, 0.20 * math.sin(2.0 * math.pi * 3.6 * sec), 0.0], dtype=np.float32) * k
        al = 1.0 - float(smooth(u, 0.76, 0.24))
        render_butterfly(cam, light, catmull3(pts, x) + flutter, lerp_basis(B_HOVER, basis_from_dir(tangent3(pts, x), bank=bank), k), flap=mix(wingbeat(sec, 4.8, 16, 36), wingbeat(sec, 3.6, 10, 50), k), curl=0.5 * (1.0 - k), alpha=al)


B_PERCH = (
    np.array([0.12, 0.98, 0.14], dtype=np.float32),
    np.array([0.38, -0.18, 0.91], dtype=np.float32),
    np.array([0.92, -0.05, -0.39], dtype=np.float32),
)


def render_new_butterfly(cam, light, sec):
    if sec < T0["emerge"] + 0.30 * TD["emerge"]:
        return
    Ps, _ = shell_geom3(sec)
    cp = Ps[int(0.25 * (NS_CAT - 1))] + np.array([1.35, 0.50, 1.65], dtype=np.float32)
    e, xp, dr, fl = ph("emerge", sec), ph("expand", sec), ph("dry", sec), ph("fly", sec)

    if sec < T0["expand"]:
        q = float(ease((e - 0.30) / 0.70))
        render_butterfly(cam, light, mix(Ps[NS_CAT // 2], cp, q), B_PERCH, flap=0.0, sweep=math.radians(82), k=0.16 + 0.03 * q, crumple=1.0, alpha=float(ease((e - 0.30) / 0.30)), kb=0.92 + 0.08 * q)
    elif sec < T0["dry"]:
        render_butterfly(cam, light, cp, B_PERCH, flap=math.radians(3.5 * math.sin(sec * 3.0)), sweep=math.radians(82), k=0.19 + 0.81 * float(ease(xp)), crumple=1.0 - float(smooth(xp, 0.0, 0.90)), kb=1.0 + 0.03 * math.sin(sec * 5.0))
    elif sec < T0["fly"]:
        render_butterfly(cam, light, cp, B_PERCH, flap=math.radians(10.0 * math.sin(dr * 9.0)), sweep=math.radians(mix(82.0, 6.0, float(ease(dr)))))
    else:
        pts = [
            tuple(cp),
            (cp[0] + 2.5, cp[1] + 1.5, cp[2] + 5.0),
            (11.0, 32.0, 13.0),
            (13.0, 38.0, 6.0),
            (2.0, 41.0, -2.0),
            (-10.0, 37.0, 6.0),
            (-16.0, 39.0, 12.0),
            (-28.0, 44.0, -15.0),
            (-52.0, 55.0, -75.0),
            (-86.0, 72.0, -165.0),
        ]
        bask = 0.14
        if fl < bask:
            render_butterfly(cam, light, cp, B_PERCH, flap=wingbeat(sec, 3.2, 10, 14), sweep=math.radians(6))
        else:
            lf = (fl - bask) / (1.0 - bask)
            x = lf ** 1.18
            tk = float(smooth(lf, 0.0, 0.20))
            bank = math.radians(-32.0 * math.sin(math.pi * lf * 1.15))
            glide = math.exp(-((lf - 0.56) / 0.11) ** 2)
            flap_ang = mix(wingbeat(sec, 3.4, 10, 14 + 42 * float(ease(lf * 4.0))), math.radians(14.0), 0.70 * glide)
            flutter = np.array([0.0, 0.22 * math.sin(2.0 * math.pi * 3.4 * sec), 0.0], dtype=np.float32) * tk * (1.0 - 0.7 * glide)
            al = 1.0 - float(smooth(lf, 0.84, 0.16))
            render_butterfly(cam, light, catmull3(pts, x) + flutter, lerp_basis(B_PERCH, basis_from_dir(tangent3(pts, x), bank=bank), tk), flap=flap_ang, sweep=math.radians(6.0 * (1.0 - tk)), alpha=al)


# ================================================================== MASTER FRAME RENDERER
_CAM = Camera3D(W, H)


def render(sec, yaw_offset=0.0, pitch_offset=0.0, zoom=1.0):
    _CAM.user_yaw = yaw_offset
    _CAM.user_pitch = pitch_offset
    _CAM.user_zoom = zoom
    _CAM.update(sec)

    light = lighting_state(sec)
    screen.fill()
    HS = hero_state(sec)

    render_env_particles(_CAM, light, sec)
    render_plant(_CAM, light, sec, HS)
    render_silk(_CAM, light, sec)
    render_eggs(_CAM, light, sec)
    if sec < T0["pupate"]:
        render_caterpillar(_CAM, light, sec, HS)
    else:
        render_pupa(_CAM, light, sec, HS)
    render_mother_flight(_CAM, light, sec)
    render_new_butterfly(_CAM, light, sec)

    acc = splat(screen.batches, W // Q, H // Q, Q)
    soft = splat(screen.soft, W // 4, H // 4, 4)
    img = develop(acc, soft, light["bg_tint"])
    g = fade(sec)
    if g < 0.999:
        img = (img.astype(np.float32) * g).astype(np.uint8)
    return img


# ================================================================== HUD, LIVE WINDOW & VIDEO EXPORT
CAPTIONS = [
    (T0["arrive"], "a butterfly arrives"),
    (T0["lay"] + 0.4, "she lays her eggs on a leaf"),
    (T0["leave"], "and flies away"),
    (T0["eggs"], "the eggs wait..."),
    (T0["hatch"], "tiny caterpillars hatch"),
    (T0["larva"], "it eats, grows and sheds its skin"),
    (T0["climb"], "it climbs the stem and spins silk"),
    (T0["pupate"], "the caterpillar becomes a chrysalis"),
    (T0["pupa"] + 0.5, "inside, its body is rebuilt"),
    (T0["emerge"], "a butterfly breaks free"),
    (T0["expand"], "its wings unfold"),
    (T0["dry"], "and dry in the air"),
    (T0["fly"] + 0.3, "a new butterfly flies away"),
]
STEPS = [
    ("MOTHER", T0["fade"]),
    ("EGG", T0["eggs"]),
    ("LARVA", T0["hatch"]),
    ("PUPA", T0["pupate"]),
    ("BUTTERFLY", T0["emerge"]),
]


def hud(surf, sec, F):
    a = fade(sec)
    if a <= 0.01:
        return

    def put(txt, font, col, cx, cy, al=1.0, align="c"):
        im = font.render(txt, True, col)
        im.set_alpha(int(255 * a * al))
        r = im.get_rect()
        setattr(r, {"l": "midleft", "c": "center", "r": "midright"}[align], (int(cx), int(cy)))
        surf.blit(im, r)

    title_a = 1.0 - float(ease((sec - 3.0) / 1.2))
    if title_a > 0.01:
        put("THE WHOLE LIFE OF A BUTTERFLY", F[0], (252, 250, 244), W / 2, 28, al=title_a)
    cap = [c for t_, c in CAPTIONS if sec >= t_]
    if cap:
        put(cap[-1], F[1], (238, 248, 232), W / 2, 58)

    bar = pygame.Surface((W, 74), pygame.SRCALPHA)
    bar.fill((10, 14, 18, int(130 * a)))
    surf.blit(bar, (0, H - 74))

    cur = max(i for i, (_, t_) in enumerate(STEPS) if sec >= t_)
    cur_name = STEPS[cur][0]
    day_num = max(1, int(day(sec))) if sec >= T0["lay"] else 1
    put("DAY %02d" % day_num, F[1], (250, 250, 255), 36, H - 56, align="l")
    put(cur_name, F[1], (165, 240, 195), W - 36, H - 56, align="r")

    x0, x1, ly = 44, W - 44, H - 30
    prog = float(np.clip(sec / LIFE_SECONDS, 0.0, 1.0))
    px = int(x0 + (x1 - x0) * prog)
    pygame.draw.line(surf, (42, 46, 56), (x0, ly), (x1, ly), 3)
    pygame.draw.line(surf, (125, 225, 175), (x0, ly), (px, ly), 3)

    for i, (name, t_) in enumerate(STEPS):
        sx = int(x0 + (x1 - x0) * (t_ / LIFE_SECONDS))
        done = sec >= t_
        col = (255, 255, 255) if i == cur else (165, 232, 180) if done else (140, 150, 155)
        pygame.draw.circle(surf, tuple(int(c * a) for c in col), (sx, ly), 5 if i == cur else 4)
        lx = sx - 12 if name == "EGG" else (sx + 14 if name == "LARVA" else sx)
        put(name, F[2], col, lx, H - 13, 1.0 if i == cur else 0.70, align="l" if i == 0 else "c")
    pygame.draw.circle(surf, (255, 255, 255), (px, ly), 7)


def compose(sec, F, yaw_offset=0.0, pitch_offset=0.0, zoom=1.0):
    img = render(sec, yaw_offset=yaw_offset, pitch_offset=pitch_offset, zoom=zoom)
    surf = pygame.image.frombuffer(img.tobytes(), (W // Q, H // Q), "RGB")
    if Q > 1:
        surf = pygame.transform.smoothscale(surf, (W, H))
    else:
        surf = surf.convert() if pygame.display.get_surface() else surf
    hud(surf, sec, F)
    return surf


def main():
    if pygame is None:
        sys.exit("pygame is required to run the live window or video export (pip install pygame).")
    pygame.init()
    pygame.font.init()
    F = (pygame.font.Font(None, 34), pygame.font.Font(None, 26), pygame.font.Font(None, 22))
    if VIDEO:
        n = int(LIFE_SECONDS * FPS)
        try:
            proc = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-", "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "veryfast",
                    "butterfly.mp4",
                ],
                stdin=subprocess.PIPE,
            )
        except FileNotFoundError:
            sys.exit("ffmpeg not found - install it or run this on a machine with a display.")
        t0 = time.time()
        for i in range(n):
            surf = compose(i / FPS, F)
            proc.stdin.write(np.ascontiguousarray(pygame.surfarray.array3d(surf).swapaxes(0, 1)).tobytes())
            if i % 15 == 0:
                print("\rframe %d/%d  (%.0fs)" % (i, n, time.time() - t0), end="", flush=True)
        proc.stdin.close()
        proc.wait()
        print("\nwrote butterfly.mp4")
        return

    pygame.display.set_mode((W, H), pygame.RESIZABLE)
    pygame.display.set_caption("The whole life of a butterfly (Luminous Particle View)")
    clock = pygame.time.Clock()
    sim_t, last_t = 0.0, time.time()
    paused = False
    yaw_off, pitch_off, zoom = 0.0, 0.0, 1.0
    dragging = False
    running = True
    while running:
        now = time.time()
        dt = min(now - last_t, 0.1)
        last_t = now
        if not paused:
            sim_t = (sim_t + dt) % LIFE_SECONDS
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key in (pygame.K_ESCAPE, pygame.K_q)):
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_r:
                    yaw_off, pitch_off, zoom = 0.0, 0.0, 1.0
            elif ev.type == pygame.MOUSEWHEEL:
                zoom = float(np.clip(zoom * (1.12 ** ev.y), 0.45, 3.0))
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                dragging = True
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                dragging = False
            elif ev.type == pygame.MOUSEMOTION and dragging:
                yaw_off -= ev.rel[0] * 0.008
                pitch_off += ev.rel[1] * 0.006

        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            yaw_off -= 1.4 * dt
        if keys[pygame.K_RIGHT]:
            yaw_off += 1.4 * dt
        if keys[pygame.K_UP]:
            pitch_off += 1.1 * dt
        if keys[pygame.K_DOWN]:
            pitch_off -= 1.1 * dt
        if keys[pygame.K_EQUALS] or keys[pygame.K_PLUS] or keys[pygame.K_KP_PLUS]:
            zoom = float(np.clip(zoom * (1.8 ** dt), 0.45, 3.0))
        if keys[pygame.K_MINUS] or keys[pygame.K_KP_MINUS]:
            zoom = float(np.clip(zoom / (1.8 ** dt), 0.45, 3.0))

        surf = compose(sim_t, F, yaw_offset=yaw_off, pitch_offset=pitch_off, zoom=zoom)
        win_ = pygame.display.get_surface()
        ww, wh = win_.get_size()
        sc = min(ww / W, wh / H)
        size = (max(1, int(W * sc)), max(1, int(H * sc)))
        win_.fill((0, 0, 0))
        win_.blit(
            pygame.transform.smoothscale(surf, size) if size != (W, H) else surf,
            ((ww - size[0]) // 2, (wh - size[1]) // 2),
        )
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()
