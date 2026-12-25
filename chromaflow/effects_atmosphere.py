"""Atmospheric generators: mist, sunbeams, bokeh, snow, caustics, storm clouds, dust, heat, fireflies, eclipse.

Every generator is a closed-form function of ``(coords, t, params, palette)``: particles follow
analytic paths (sums of incommensurate sines, wrapped with a modulo), so previews, tests and several
devices always agree and nothing depends on frame history. Particle fields are evaluated as
``(pixels, particles)`` matrices in cache-sized blocks, so there is no per-pixel Python.

Coordinates are clipped to a few units around the 0..1 volume and phases are wrapped, which keeps
every intermediate finite for far-away fixtures and for engine clocks that have run for weeks.
Flat 2D effects read the two coordinates of their plane; particle effects work in the X/Y plane and
shift by depth (``z``) for parallax, so they are alive on a wall panel and still three-dimensional
in a room.
"""

from __future__ import annotations

import math

import numpy as np

from .effects import (
    _AXIS_OPTIONS,
    _TWO_PI,
    Ctx,
    Generator,
    P_int,
    P_number,
    P_select,
    P_vec3,
    _axis_split,
    _hash01,
    _lattice_hash,
    _register,
    _scaled,
    _smooth01,
    fbm,
    sample_palette,
    value_noise,
)

_CLIP = 4.0


def _pts(coords: np.ndarray) -> np.ndarray:
    return np.clip(coords, -_CLIP, _CLIP + 1.0)


def _tone(x: np.ndarray, k: float = 1.0) -> np.ndarray:
    """Soft shoulder 1 - exp(-kx): keeps overlapping lights from clipping into flat white."""
    return 1.0 - np.exp(-np.clip(x * k, 0.0, 40.0))


def _hk(k: np.ndarray, salt: int, seed: int) -> np.ndarray:
    """Per-particle hash in 0..1 for integer ids ``k``."""
    k = np.asarray(k, dtype=float)
    return _lattice_hash(k, np.zeros_like(k), np.full_like(k, float(salt)), int(seed))


def _ph(rate: np.ndarray | float, t: float, phi: np.ndarray | float) -> np.ndarray:
    """Wrapped phase in turns; stays accurate after weeks of engine time."""
    return (np.asarray(rate) * t + phi) % 1.0


def _sin(rate: np.ndarray | float, t: float, phi: np.ndarray | float) -> np.ndarray:
    return np.sin(_TWO_PI * _ph(rate, t, phi))


def _stk(*cols) -> np.ndarray:
    """Stack columns (arrays or scalars) into (N,3) points."""
    n = max(len(c) for c in cols if np.ndim(c))
    return np.stack([np.broadcast_to(np.asarray(c, dtype=float), (n,)) for c in cols], axis=1)


_F = np.float32


def _kern(d2: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Compact bell (1 - d^2/R^2)^3 with R = 2.6 sigma; cheaper than exp and exactly zero outside."""
    q = 1.0 - d2 * (1.0 / (6.76 * np.square(sigma)))[None, :].astype(_F)
    np.maximum(q, 0.0, out=q)
    return q * q * q


def _blocks(n: int, m: int):
    step = max(64, 262144 // max(m, 1))
    for i in range(0, n, step):
        yield slice(i, min(i + step, n))


def _ids(counts: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """(layer index, unique id) per particle for per-layer particle counts."""
    lay = np.concatenate([np.full(c, i, dtype=float) for i, c in enumerate(counts)] or [np.zeros(0)])
    ids = np.concatenate([np.arange(c, dtype=float) + 1000.0 * i for i, c in enumerate(counts)]
                         or [np.zeros(0)])
    return lay, ids


def _wrap(v: np.ndarray, margin: float) -> np.ndarray:
    period = 1.0 + 2.0 * margin
    return v % period - margin


def _pal_rows(palette, pos: np.ndarray) -> np.ndarray:
    return sample_palette(palette, np.clip(pos, 0.0, 1.0))


# --------------------------------------------------------------------------- 1. fog bank


def _g_fog_bank(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    layers = int(p["layers"])
    h, u, _w = _axis_split(_pts(ctx.coords), p["axis"])
    sc0, soft, dens, glow, bil = p["scale"], p["softness"], p["density"], p["glow"], p["billow"]
    width = 0.22 + 0.30 * soft
    thr = 0.50 - 0.30 * (dens - 0.5)
    out = np.zeros((n, 3))
    dsum = np.zeros(n)
    for i in range(layers):
        zf = i / (layers - 1) if layers > 1 else 0.5  # 0 far/low .. 1 near/high
        hc = 0.16 + 0.24 * i
        tt = (p["speed"] * (0.4 + 1.1 * zf) * ctx.t) % 1.0e4
        sc = sc0 * (1.05 - 0.2 * zf)
        env_full = np.exp(-np.square((h - hc) / (0.22 + 0.05 * i)))
        m = env_full > 0.08  # skip pixels this bank cannot reach (they would contribute nothing)
        if not m.any():
            continue
        uu, hh, env = u[m], h[m], env_full[m]
        zz = np.full(len(uu), 0.31 * i)
        kb = 1.1 * bil / 0.65
        q = np.stack([uu * 1.3 - tt * 1.1, hh * 1.3 + 2.9 * i, zz], axis=1)
        c1 = (value_noise(q, seed + 11 * i) - 0.5) * kb
        c2 = (value_noise(q + 5.1, seed + 11 * i + 7) - 0.5) * kb
        pts = np.stack([uu * sc - tt + c1, hh * sc * 0.9 + 2.3 * i + c2, zz], axis=1)
        v = fbm(pts, seed + 31 * i, 3)
        d2 = fbm(pts * 2.3 + 3.1, seed + 17 + 7 * i, 2)
        ridge = 1.0 - np.abs(2.0 * d2 - 1.0)
        lump = 0.6 * v + 0.4 * ridge
        pup = pts.copy()
        pup[:, 1] += 0.055 * sc * 0.9
        vup = fbm(pup, seed + 31 * i, 3)
        lit = np.clip((v - vup) * 10.0 + 0.4, 0.0, 1.0)
        density = _smooth01((lump - thr) / width) * env
        val = 0.35 + 0.65 * (0.35 + 0.65 * lit) * density + 0.18 * (ridge - 0.5)
        alpha = density * (0.5 + 0.5 * zf) * 0.95
        pos = np.clip(0.35 + 0.15 * zf + glow * (0.4 * density * (0.5 + 0.5 * lit) + 0.18 * ridge), 0.0, 1.0)
        col = _pal_rows(ctx.palette, pos)
        out[m] = out[m] * (1.0 - 0.65 * alpha)[:, None] + col * (alpha * np.clip(val, 0.0, 1.2) * 1.25)[:, None]
        dsum[m] += density
    # faint scattering haze, slightly stronger where the banks are dense
    out += _pal_rows(ctx.palette, np.full(n, 0.22)) * (0.015 + 0.03 * dens + p["base"]
                                                      + 0.02 * np.clip(dsum, 0.0, 1.0))[:, None]
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- 2. god rays


def _g_god_rays(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    o = np.clip(np.asarray(p["origin"], dtype=float), -_CLIP, _CLIP + 1.0)
    ia, ib = {"xy": (0, 1), "xz": (0, 2), "zy": (2, 1)}[p["plane"]]
    c = _pts(ctx.coords)
    ra, rb = c[:, ia] - o[ia], c[:, ib] - o[ib]
    dist = np.hypot(ra, rb)
    theta = np.arctan2(ra, rb) / _TWO_PI
    aa, ab = 0.5 - o[ia], 0.5 - o[ib]
    aim = math.atan2(aa, ab) / _TWO_PI if math.hypot(aa, ab) > 0.05 else 0.5
    spread = p["spread"] / 360.0
    wid = p["width"] / 360.0
    rays = int(p["rays"])
    spd = p["speed"]
    t = ctx.t
    sway = 0.012 * math.sin(_TWO_PI * ((spd * t * 0.5) % 1.0))
    shafts = np.zeros(n)
    for k in range(rays):
        frac = (k + 0.5) / rays - 0.5 + (_hash01(seed, k, 1) - 0.5) * 0.9 / rays
        wob = 0.004 * math.sin(_TWO_PI * ((spd * t * (0.6 + _hash01(seed, k, 4)) + _hash01(seed, k, 5)) % 1.0))
        centre = aim + spread * frac + sway + wob
        delta = (theta - centre + 0.5) % 1.0 - 0.5
        wk = wid * (0.55 + 1.3 * _hash01(seed, k, 2))
        amp = 0.35 + 0.65 * _hash01(seed, k, 3)
        breathe = 1.0 - p["flicker"] * (0.5 + 0.5 * math.sin(
            _TWO_PI * ((spd * t * (0.8 + _hash01(seed, k, 6)) + _hash01(seed, k, 7)) % 1.0)))
        shafts += amp * breathe * np.exp(-np.square(delta / max(wk, 1e-4)))
    d_aim = (theta - aim + 0.5) % 1.0 - 0.5
    if spread < 0.999:
        fan = np.exp(-np.square(d_aim / max(spread * 0.6, 1e-3)))
    else:
        fan = np.ones(n)
    ca, sa = np.cos(_TWO_PI * theta), np.sin(_TWO_PI * theta)
    tt = (spd * t) % 4096.0
    ang = value_noise(np.stack([ca * 3.3, sa * 3.3, dist * 1.4 - tt * 0.35], axis=1), seed + 3)
    shafts = shafts * (0.45 + 0.9 * ang)
    hz = fbm(_stk(ra * 2.4 - tt * 0.12, rb * 2.4 + tt * 0.07, 0.03 * (t % 1000.0)), seed + 9, 3)
    haze = (1.0 - p["haze"]) + p["haze"] * _smooth01(hz * 2.0 - 0.35) * 1.5
    fade = np.exp(-np.clip(dist * p["falloff"], 0.0, 40.0))
    light = (shafts * 0.8 + 0.05 * fan) * 1.4 * haze * fade * fan ** 0.3
    # dust glints: hashed sub-cell centres, sparse, soft round specks, only visible inside the rays
    tq = t % 4096.0
    gx, gy = ra * 22.0 + 0.15 * tq, rb * 22.0 - 0.35 * tq
    fx, fy = np.floor(gx), np.floor(gy)
    ids = np.stack([fx, fy, np.zeros(n)], axis=1)
    hh = _lattice_hash(ids[:, 0], ids[:, 1], np.full(n, 1.0), seed + 41)
    hx = _lattice_hash(ids[:, 0], ids[:, 1], np.full(n, 2.0), seed + 41)
    hy = _lattice_hash(ids[:, 0], ids[:, 1], np.full(n, 3.0), seed + 41)
    hp = _lattice_hash(ids[:, 0], ids[:, 1], np.full(n, 4.0), seed + 41)
    px = 0.2 + 0.6 * hx
    py = 0.2 + 0.6 * hy
    d2 = np.square(gx - fx - px) + np.square(gy - fy - py)
    present = (hh < 0.26).astype(float)
    big = 1.0 + 1.6 * (hh < 0.04)
    twk = 0.5 + 0.5 * np.sin(_TWO_PI * ((0.12 * tq * (0.6 + hp) + hp * 7.0) % 1.0))
    glint = present * big * np.exp(-d2 / (2.0 * 0.11 ** 2)) * twk ** 2
    dust = glint * np.clip(light * 2.2, 0.0, 1.0) * 1.1
    dd = dist / 0.045
    core = np.exp(-np.square(dd)) + 0.45 * np.exp(-np.square(dist / 0.14))
    total = light + dust
    tone = _tone(total, 1.7)
    out = _scaled(_pal_rows(ctx.palette, 0.3 + 0.7 * tone), tone)
    bt = _tone(core * 1.3, 1.5)
    out += _scaled(_pal_rows(ctx.palette, np.full(n, 0.98)), bt * 0.9)
    out += 0.3 * bt[:, None] * _pal_rows(ctx.palette, np.full(n, 1.0))
    out += p["base"] * _pal_rows(ctx.palette, np.full(n, 0.05)) * (0.4 + 0.6 * fan)[:, None]
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- 3. bokeh

_BK_SIZE = np.array([0.5, 1.0, 1.9])
_BK_SPEED = np.array([0.45, 1.0, 1.7])
_BK_BRIGHT = np.array([0.6, 0.85, 1.0])


def _g_bokeh(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed, t = int(p["seed"]), ctx.t
    c = _pts(ctx.coords)
    x, y, z = c[:, 0], c[:, 1], c[:, 2]
    d = int(p["density"])
    lay, ids = _ids([d, max(1, round(0.7 * d)), max(1, round(0.4 * d))])
    li = lay.astype(int)
    dep = p["depth"]
    sf = 1.0 + dep * (_BK_SIZE[li] - 1.0)
    sp = 1.0 + dep * (_BK_SPEED[li] - 1.0)
    h = lambda s: _hk(ids, s, seed)  # noqa: E731
    r = np.maximum(p["size"] * sf * (0.6 + 0.8 * h(1)), 0.004)
    margin = float(r.max()) * 1.2 + 0.05
    cx = -0.1 + 1.2 * h(2) + p["sway"] * 0.05 * sf * _sin(0.05 + 0.07 * h(3), t, h(4))
    cy = _wrap(h(5) * (1.0 + 2.0 * margin) - margin + p["drift"] * sp * t, margin)
    bright = _BK_BRIGHT[li] * (0.45 + 0.55 * h(6))
    tw = 1.0 - p["twinkle"] * (0.5 + 0.5 * _sin(0.08 + 0.25 * h(7), t, h(8)))
    amp = bright * tw
    pk = 0.3 * dep * (lay - 1.0)
    defn = np.clip(p["definition"] * (1.0 - 0.25 * lay / 2.0), 0.0, 1.0)
    edge = 0.03 + 0.5 * (1.0 - defn)
    cols = _pal_rows(ctx.palette, 0.3 + 0.7 * h(9))
    out = np.zeros((n, 3))
    for sl in _blocks(n, len(r)):
        dx = (x[sl, None] + (z[sl, None] - 0.5) * pk[None, :] - cx[None, :]).astype(_F)
        dy = (y[sl, None] - cy[None, :]).astype(_F)
        u = np.sqrt(dx * dx + dy * dy) / r[None, :].astype(_F)
        body = _smooth01((1.0 - u) / edge[None, :])
        rim = defn[None, :] * 1.3 * np.exp(-np.square((u - 0.93) / 0.07)) * (u < 1.04)
        halo = 0.22 * np.exp(-np.square(np.maximum(u - 0.9, 0.0) / 0.45))
        wgt = (0.95 * body + rim + halo) * amp[None, :]
        out[sl] = wgt @ cols.astype(_F)
    out = _tone(out, 1.6)
    out += p["base"] * _pal_rows(ctx.palette, np.full(n, 0.05))
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- 4. snowfall

_SN_SIZE = np.array([0.4, 0.9, 1.75])
_SN_SPEED = np.array([0.45, 0.85, 1.4])


def _g_snowfall(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed, t = int(p["seed"]), ctx.t
    c = _pts(ctx.coords)
    x, y, z = c[:, 0], c[:, 1], c[:, 2]
    d = int(p["density"])
    lay, ids = _ids([d, max(1, round(0.6 * d)), max(1, round(0.35 * d))])
    li = lay.astype(int)
    dep = p["depth"]
    sf = 1.0 + dep * (_SN_SIZE[li] - 1.0)
    fall = p["speed"] * (1.0 + dep * (_SN_SPEED[li] / 0.85 - 1.0))
    h = lambda s: _hk(ids, s, seed)  # noqa: E731
    r = np.maximum(p["size"] * sf * (0.7 + 0.6 * h(1)), 0.004)
    margin = float(r.max()) * 2.0 + 0.05
    swayamp = p["sway"] * 0.035 * sf
    sx = (_sin(0.06 + 0.1 * h(3), t, h(4)) + 0.4 * _sin(0.17 + 0.2 * h(5), t, h(6))) * swayamp
    cx = _wrap(h(2) * (1.0 + 2 * margin) - margin + p["wind"] * 0.05 * t * (0.5 + sf * 0.5) + sx, margin)
    cy = _wrap(h(7) * (1.0 + 2 * margin) - margin - fall * t, margin)
    # near flakes are defocused: wide, low peak; far flakes are small points
    sig = r * (0.5 + 0.2 * (lay / 2.0))
    peak = (0.45 + 0.55 * h(8)) * (0.55 + 0.45 * (lay / 2.0)) / (0.6 + 0.4 * sf)
    tumble = 0.78 + 0.22 * _sin(0.2 + 0.5 * h(9), t, h(10))
    shimmer = 1.0 + 0.2 * _sin(1.1 + 1.5 * h(11), t, h(12))
    amp = peak * tumble * shimmer
    pk = 0.25 * dep * (lay - 1.0)
    cols = _pal_rows(ctx.palette, 0.78 + 0.22 * (0.4 * h(13) + 0.6 * lay / 2.0))
    out = np.zeros((n, 3))
    for sl in _blocks(n, len(r)):
        dx = (x[sl, None] + (z[sl, None] - 0.5) * pk[None, :] - cx[None, :]).astype(_F)
        dy = (y[sl, None] - cy[None, :]).astype(_F)
        d2 = dx * dx + dy * dy
        wgt = _kern(d2, sig) + _F(p["glow"] * 0.1) * _kern(d2, sig * 2.2)
        out[sl] = (wgt * amp[None, :].astype(_F)) @ cols.astype(_F)
    out = _tone(out, 1.5)
    out += p["base"] * _pal_rows(ctx.palette, np.full(n, 0.1))
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- 5. caustics


def _g_caustics(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    h, u, w = _axis_split(_pts(ctx.coords), p["axis"])
    warp = p["warp"]
    ts = (p["speed"] * ctx.t) % 1.0e5
    tw = ctx.t % 1.0e5
    sd = int(p["seed"])
    u = u + 0.61 * _hash01(sd, 0, 11)
    w = w + 0.61 * _hash01(sd, 0, 12)
    ts = ts + 3.0 * _hash01(sd, 0, 13)
    if warp > 0.0:
        u = u + warp * 0.05 * np.sin(_TWO_PI * ((w * 0.8 + 0.03 * tw) % 1.0))
        w = w + warp * 0.05 * np.sin(_TWO_PI * ((u * 0.7 - 0.02 * tw) % 1.0))
    sc = p["scale"]
    px = (u * _TWO_PI * sc) % _TWO_PI - 250.0
    py = (w * _TWO_PI * sc) % _TWO_PI - 250.0
    ix, iy = px.copy(), py.copy()
    acc = np.ones(n)
    count = max(1, int(p["complexity"]))
    for k in range(count):
        tt = ts * (1.0 - 3.5 / (k + 1.0))
        nx = px + np.cos(tt - ix) + np.sin(tt + iy)
        ny = py + np.sin(tt - iy) + np.cos(tt + ix)
        ix, iy = nx, ny
        dx = px / (np.sin(ix + tt) / 0.005 + 1e-9)
        dy = py / (np.cos(iy + tt) / 0.005 + 1e-9)
        acc += 1.0 / np.sqrt(dx * dx + dy * dy + 1e-9)
    acc /= count
    acc = 1.17 - np.maximum(acc, 0.0) ** 1.4
    ridge = np.clip(np.abs(acc) ** (p["sharpness"] * 5.0), 0.0, 1.0)
    ridge = np.nan_to_num(ridge, nan=0.0)
    lit = np.clip(ridge * p["intensity"], 0.0, 1.0)
    pos = 0.18 + 0.82 * lit
    out = _scaled(_pal_rows(ctx.palette, pos), 0.05 + 0.95 * lit)
    out += 0.04 * _pal_rows(ctx.palette, np.full(n, 0.1))
    out += p["base"] * _pal_rows(ctx.palette, np.full(n, 0.05))
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- 6. storm ceiling

_FLASH_SLOT = 2.0


def _flash(seed: int, t: float, rate: float) -> tuple[float, float, float]:
    """Sheet-lightning level (0..1+) and its centre on the ceiling; a pure function of the clock."""
    if rate <= 0.0:
        return 0.0, 0.5, 0.5
    k = int(math.floor(t / _FLASH_SLOT))
    if _hash01(seed, k, 11) > min(1.0, rate * _FLASH_SLOT / 60.0):
        return 0.0, 0.5, 0.5
    s = t - k * _FLASH_SLOT - _hash01(seed, k, 12) * (_FLASH_SLOT - 1.2)
    f = 0.0
    if s >= 0.0:
        for off, amp, dec in ((0.0, 1.0, 0.09), (0.11, 0.55 + 0.4 * _hash01(seed, k, 13), 0.07),
                              (0.3, 0.6 * _hash01(seed, k, 14), 0.22)):
            if s >= off:
                f += amp * math.exp(-(s - off) / dec)
    return f, 0.15 + 0.7 * _hash01(seed, k, 15), 0.15 + 0.7 * _hash01(seed, k, 16)


def _g_storm_ceiling(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    _h, u, w = _axis_split(_pts(ctx.coords), p["axis"])
    sc, swirl = p["scale"], p["swirl"]
    tt = (p["speed"] * ctx.t) % 1.0e4
    zz = np.full(n, tt * 0.15)
    k = 1.2 * swirl / 0.8
    q = np.stack([u * sc * 0.7 - tt * 0.25, w * sc * 0.7, zz], axis=1)
    q1 = fbm(q, seed + 3, 2) - 0.5
    q2 = fbm(q + 7.3, seed + 5, 2) - 0.5
    pts = np.stack([u * sc + k * q1 - tt * 0.5, w * sc + k * q2, zz + 0.05], axis=1)
    v = fbm(pts, seed, 4)
    d2 = fbm(pts * 2.4 + 3.1, seed + 17, 3)
    ridge = 1.0 - np.abs(2.0 * d2 - 1.0)
    lump = 0.62 * v + 0.38 * ridge
    pu = pts.copy()
    pu[:, 0] += 0.04 * sc
    v2 = fbm(pu, seed, 4)
    lit = np.clip((v - v2) * 9.0 + 0.35, 0.0, 1.0)
    thr = 0.5 - 0.35 * (p["coverage"] - 0.5)
    density = _smooth01((lump - thr) / 0.38)
    val = 0.10 + 0.62 * density * (0.35 + 0.65 * lit) + 0.30 * (ridge - 0.5) * density + 0.16 * density
    pos = 0.18 + 0.75 * density * (0.55 + 0.45 * lit) + 0.2 * (ridge - 0.5)
    flash, fu, fw = _flash(seed, ctx.t, p["flash_rate"])
    f = flash * p["flash_strength"]
    if f > 0.0:
        g = 0.4 + 0.6 * np.exp(-((u - fu) ** 2 + (w - fw) ** 2) / (2.0 * 0.35 ** 2))
        val = val + f * g * (0.16 + 0.55 * density * (0.45 + 0.55 * ridge))
        pos = pos + 0.18 * f * g * density
    val = 1.0 - np.exp(-np.maximum(val, 0.0))
    out = _pal_rows(ctx.palette, pos) * val[:, None]
    if f > 0.0:
        out = out + _pal_rows(ctx.palette, np.full(n, 0.95)) * (f * g * 0.28 * density * (0.4 + 0.6 * lump))[:, None]
    out += (0.5 * p["base"]) * _pal_rows(ctx.palette, np.full(n, 0.06))
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- 7. dust motes

_DM_SIZE = np.array([0.6, 1.0, 1.5])
_DM_SPEED = np.array([0.5, 1.0, 1.6])
_BEAM_ANGLE = 0.5


def _beam_light(a: np.ndarray, b: np.ndarray, t: float, width: float, seed: int) -> np.ndarray:
    """Three wide slanted shafts across the X/Y plane, 0..1."""
    ca, sa = math.cos(_BEAM_ANGLE), math.sin(_BEAM_ANGLE)
    s = a * ca + b * sa
    along = -a * sa + b * ca
    out = np.zeros(len(a))
    for j in range(3):
        centre = 0.15 + 0.5 * j / 2.0 * 1.35 + 0.07 * math.sin(_TWO_PI * ((0.021 * t * (1 + j * 0.37)
                                                                           + _hash01(seed, j, 1)) % 1.0))
        wj = width * (0.6 + 0.8 * _hash01(seed, j, 2))
        shaft = np.exp(-np.square((s - centre) / max(wj, 1e-3)) * 1.25)
        mod = 0.65 + 0.35 * np.sin(_TWO_PI * ((along * 0.9 - 0.03 * t + _hash01(seed, j, 3)) % 1.0))
        breathe = 0.75 + 0.25 * math.sin(_TWO_PI * ((0.04 * t + _hash01(seed, j, 4)) % 1.0))
        out += shaft * mod * breathe
    return np.clip(out, 0.0, 1.0)


def _g_dust_motes(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed, t = int(p["seed"]), ctx.t
    c = _pts(ctx.coords)
    x, y, z = c[:, 0], c[:, 1], c[:, 2]
    per = int(round(p["amount"] * 24.0))
    out = np.zeros((n, 3))
    bw = p["beam_width"]
    beams = _beam_light(x, y, t, bw, seed)
    out += 0.13 * p["beam_strength"] * beams[:, None] * _pal_rows(ctx.palette, np.full(n, 0.35))
    if per > 0:
        lay, ids = _ids([per, per, max(1, per // 2)])
        li = lay.astype(int)
        h = lambda s: _hk(ids, s, seed)  # noqa: E731
        sp = _DM_SPEED[li]
        wa = 0.05 * sp
        wx = (np.sin(_TWO_PI * _ph(0.031 + 0.02 * h(3), t, h(4))) + 0.6 * np.sin(
            _TWO_PI * _ph(0.073 + 0.04 * h(5), t, h(6))) + 0.3 * np.sin(
            _TWO_PI * _ph(0.131 + 0.05 * h(7), t, h(8)))) * wa
        wy = (np.sin(_TWO_PI * _ph(0.027 + 0.02 * h(9), t, h(10))) + 0.6 * np.sin(
            _TWO_PI * _ph(0.081 + 0.04 * h(11), t, h(12))) + 0.3 * np.sin(
            _TWO_PI * _ph(0.149 + 0.05 * h(13), t, h(14)))) * wa
        cx = _wrap(h(1) * 1.3 - 0.15 + 0.4 * p["drift"] * sp * t + wx, 0.15)
        cy = _wrap(h(2) * 1.3 - 0.15 + p["drift"] * sp * t * 0.6 + wy, 0.15)
        lit = _beam_light(cx, cy, t, bw, seed)
        r = np.maximum(p["size"] * _DM_SIZE[li] * (0.7 + 0.6 * h(15)), 0.004)
        sparkle = 1.0 - p["shimmer"] * 0.6 * (0.5 + 0.5 * _sin(0.4 + 1.4 * h(16), t, h(17)))
        glint = 1.0 + p["shimmer"] * 2.5 * np.maximum(_sin(0.13 + 0.2 * h(18), t, h(19)), 0.0) ** 24
        amp = (0.001 + 2.6 * p["beam_strength"] * lit ** 1.5) * sparkle * glint * (0.5 + 0.5 * (li / 2.0))
        cols = _pal_rows(ctx.palette, 0.4 + 0.6 * np.clip(lit, 0.0, 1.0) * (0.6 + 0.4 * h(21)))
        pk = 0.2 * (lay - 1.0)
        acc = np.zeros((n, 3))
        for sl in _blocks(n, len(r)):
            dx = x[sl, None] + (z[sl, None] - 0.5) * pk[None, :] - cx[None, :]
            dy = y[sl, None] - cy[None, :]
            d2 = (dx * dx + dy * dy).astype(_F)
            wgt = (_kern(d2, r * 0.6) + _F(0.04) * _kern(d2, r * 1.6)) * amp[None, :].astype(_F)
            acc[sl] = wgt @ cols.astype(_F)
        out += acc
    out = _tone(out, 1.4)
    out += p["base"] * _pal_rows(ctx.palette, np.full(n, 0.05))
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- 8. heat haze


def _g_heat_haze(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    h, u, w = _axis_split(_pts(ctx.coords), p["axis"])
    sc, hz = p["scale"], p["horizon"]
    tt = (p["speed"] * ctx.t) % 1.0e5
    rise = p["rise"]
    sh = p["shimmer"]
    pts = np.stack([u * sc * 1.6 + 0.3 * w * sc, h * sc * 0.55 - rise * tt * 0.9, w * sc * 0.5 + 0.08 * tt], axis=1)
    n1 = fbm(pts, seed, 4)
    n2 = value_noise(pts + 11.3, seed + 7)
    # high-frequency vertical ripples rising upward
    rip = value_noise(_stk(u * sc * 5.5, h * sc * 3.2 - rise * tt * 1.8, 0.2 * tt), seed + 13)
    above = np.clip(h - hz + 0.1, 0.0, 6.0)
    env = _smooth01(above * 4.0) * np.exp(-above * 0.9)
    h2 = h + sh * env * (0.12 * (n1 - 0.5) + 0.07 * (rip - 0.5))
    u2 = u + sh * env * (0.12 * (n2 - 0.5) + 0.05 * (rip - 0.5))
    a = h2 - hz
    a = a + sh * 0.012 * (value_noise(_stk(u * sc * 3.0, 0.0 * u, tt * 0.8), seed + 17) - 0.5)
    width = 0.06 + 0.5 * p["glow"]
    up = np.exp(-np.clip(a, 0.0, 8.0) / width)
    down = 0.6 * np.exp(-np.clip(-a, 0.0, 8.0) / 0.6)
    band = np.where(a >= 0.0, up, down)
    cm = 0.6 + 0.4 * value_noise(_stk(u * sc * 1.8 + tt * 0.3, 0.0 * u + 2.0, 0.1 * tt), seed + 19)
    core = np.exp(-np.square(a / 0.03)) * cm
    pil = value_noise(_stk(u2 * sc * 4.2, h * sc * 0.45 - rise * tt * 0.6, 0.3 * tt), seed + 5)
    pil2 = value_noise(_stk(u2 * sc * 9.0 + 3.0, h * sc * 1.3 - rise * tt * 1.1, 0.5 * tt), seed + 6)
    rid = (1.0 - np.abs(2.0 * (0.65 * pil + 0.35 * pil2) - 1.0)) ** 5.0
    ph = np.clip(h - hz, 0.0, 8.0)
    pillars = rid * _smooth01((pil2 - 0.25) / 0.5) * np.exp(-ph * 1.7) * _smooth01((h - hz) * 6.0 + 0.2)
    wave = 0.85 + 0.15 * np.sin(_TWO_PI * ((h * 2.4 - rise * tt * 0.5 + n1 * 0.8) % 1.0))
    inten = (0.7 * band * p["glow"] ** 0.3 + 0.28 * core + 0.95 * pillars * (0.4 + p["glow"])) * wave
    inten = np.clip(inten, 0.0, 1.2)
    pos = 0.06 + 0.94 * np.clip(inten, 0.0, 1.0) ** 0.95
    out = _scaled(_pal_rows(ctx.palette, pos), np.clip(inten * 1.1, 0.0, 1.0))
    out += p["base"] * _pal_rows(ctx.palette, np.full(n, 0.1))
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- 9. fireflies


def _g_fireflies(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed, t = int(p["seed"]), ctx.t
    c = _pts(ctx.coords)
    x, y, z = c[:, 0], c[:, 1], c[:, 2]
    m = max(1, int(round(p["amount"] * 16.0))) if p["amount"] > 0 else 0
    out = np.zeros((n, 3))
    if m:
        ids = np.arange(m, dtype=float)
        h = lambda s: _hk(ids, s, seed)  # noqa: E731
        zf = 0.3 + 0.7 * (1.0 - h(30))  # 1 = near the viewer
        period = (1.8 + 3.2 * h(1)) / max(p["pulse_speed"], 1e-3)
        phi = h(2)
        duty = 0.3 + 0.25 * h(3)
        size = p["size"] * (0.6 + 0.6 * zf)
        cols = _pal_rows(ctx.palette, 0.82 + 0.18 * h(4))
        halo_cols = _pal_rows(ctx.palette, 0.62 + 0.12 * h(4))
        steps = (0.0, 0.6, 1.2) if p["trail"] > 0.0 else (0.0,)
        core = np.zeros((n, m), dtype=_F)
        halo = np.zeros((n, m), dtype=_F)
        for s_i, back in enumerate(steps):
            tt = t - back
            wa = p["wander"]
            px = (np.sin(_TWO_PI * _ph(0.05 + 0.1 * h(5), tt, h(6))) + 0.5 * np.sin(
                _TWO_PI * _ph(0.13 + 0.1 * h(7), tt, h(8)))) * wa
            py = (np.sin(_TWO_PI * _ph(0.04 + 0.1 * h(9), tt, h(10))) + 0.5 * np.sin(
                _TWO_PI * _ph(0.11 + 0.1 * h(11), tt, h(12)))) * wa * 0.8
            cx = _wrap(h(13) * 1.3 - 0.15 + 0.6 * p["drift"] * tt + px, 0.15)
            cy = _wrap(h(14) * 1.3 - 0.15 + 0.35 * p["drift"] * tt + py, 0.15)
            ph = ((tt / period + phi) % 1.0)
            pulse = np.sin(np.pi * np.clip(ph / duty, 0.0, 1.0)) ** 1.6
            amp = (0.04 + 0.96 * pulse) * (0.5 + 0.5 * zf) * (1.0 if s_i == 0 else p["trail"] * 0.3 / s_i)
            pk = 0.2 * (zf - 0.5)
            for sl in _blocks(n, m):
                dx = (x[sl, None] + (z[sl, None] - 0.5) * pk[None, :] - cx[None, :]).astype(_F)
                dy = (y[sl, None] - cy[None, :]).astype(_F)
                d2 = dx * dx + dy * dy
                if s_i == 0:
                    core[sl] += _kern(d2, size * 0.5) * amp[None, :]
                    halo[sl] += _kern(d2, size * 1.35) * amp[None, :]
                else:
                    halo[sl] += _kern(d2, size * 1.2) * amp[None, :]
        out = ((core * _F(1.2)) @ cols.astype(_F) + (halo * _F(p["glow"] * 0.55)) @ halo_cols.astype(_F)).astype(float)
    out = _tone(out, 1.3)
    out += p["base"] * _pal_rows(ctx.palette, np.full(n, 0.08))
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- 10. eclipse corona


def _g_eclipse_corona(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    h, u, w = _axis_split(_pts(ctx.coords), p["axis"])
    cen = np.clip(np.asarray(p["center"], dtype=float), -_CLIP, _CLIP + 1.0)
    ia, ib = {"x": (1, 2), "y": (0, 2), "z": (0, 1)}[p["axis"]]
    du, dw = u - cen[ia], w - cen[ib]
    r = np.hypot(du, dw)
    rad = p["radius"]
    rho = np.maximum(r / rad, 1.0)
    tt = (p["speed"] * ctx.t) % 1.0e5
    th = np.arctan2(dw, du) + 0.05 * math.sin(_TWO_PI * ((tt * 0.05) % 1.0))
    cs, sn = np.cos(th), np.sin(th)
    nz = value_noise(_stk(cs * 1.7, sn * 1.7, tt * 0.6), seed)
    thw = th + 0.45 * (nz - 0.5)
    swell = 0.85 + 0.15 * math.sin(_TWO_PI * ((tt * 0.07) % 1.0))
    count = int(p["streamers"])
    st = np.zeros(len(h))
    taper = 1.0 + 0.8 * (rho - 1.0)
    for k in range(count):
        thk = _TWO_PI * ((k + 0.5 + 0.7 * (_hash01(seed, k, 1) - 0.5)) / count)
        wk = (0.45 + 0.6 * _hash01(seed, k, 2)) * math.pi / count
        ln = 0.3 + 1.3 * _hash01(seed, k, 3) ** 1.5
        curl = (_hash01(seed, k, 4) - 0.5) * 0.5 * np.minimum(rho - 1.0, 3.0)
        dlt = (thw - thk - curl + math.pi) % _TWO_PI - math.pi
        st += (0.5 + 0.8 * _hash01(seed, k, 5)) * np.exp(-np.square(dlt * taper / wk)) * np.exp(
            -(rho - 1.0) / (p["stretch"] * ln * 0.9 + 1e-3))
    fib = value_noise(np.stack([cs * 8.5, sn * 8.5, rho * 0.9 - 0.25 * tt], axis=1), seed + 4)
    inner = rho ** -3.2 * (0.85 + 0.3 * nz)
    limb = 0.8 * np.exp(-(rho - 1.0) / 0.05)
    halo = 0.18 * rho ** -1.4
    raw = p["glow"] * (1.5 * inner + limb + 1.3 * swell * st * (0.35 + 1.3 * fib) + halo)
    tone = _tone(raw, 1.0)
    mask = _smooth01((r - rad) / 0.012 + 0.5)
    col = _pal_rows(ctx.palette, 0.45 + 0.55 * tone ** 0.8)
    chromo = np.exp(-(rho - 1.0) / 0.035) * mask
    fringe = (0.65 * _pal_rows(ctx.palette, np.full(len(h), 0.85)) + 0.35 * np.array([1.0, 0.12, 0.28]))
    out = (col * tone[:, None] + fringe * (0.35 * chromo)[:, None]
           + p["base"] * _pal_rows(ctx.palette, np.full(len(h), 0.06)))
    return np.clip(out * mask[:, None], 0.0, 1.0)


# --------------------------------------------------------------------------- registry

_PLANES = [
    {"value": "xy", "label": "Front (X/Y)"},
    {"value": "xz", "label": "Floor / ceiling (X/Z)"},
    {"value": "zy", "label": "Side (Z/Y)"},
]

_register(Generator(
    "fog_bank", "Rolling Mist",
    "Layered billowing fog banks: curl-warped, ridge-detailed mist drifting sideways in parallax, "
    "with lit upper edges and soft translucent gaps.",
    [
        P_select("axis", "Height axis", "y", _AXIS_OPTIONS),
        P_int("layers", "Layers", 4, 1, 5),
        P_number("scale", "Scale", 2.2, 0.5, 8.0, 0.1),
        P_number("speed", "Drift speed", 0.16, 0.0, 1.5, 0.01),
        P_number("density", "Density", 0.6, 0.0, 1.0, 0.01),
        P_number("softness", "Softness", 0.5, 0.05, 1.0, 0.01),
        P_number("glow", "Ridge glow", 0.9, 0.0, 1.0, 0.01),
        P_number("billow", "Billow", 0.65, 0.0, 1.0, 0.01),
        P_number("base", "Base glow", 0.02, 0.0, 0.5, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_fog_bank, palette_default="midnight",
    keyframe_params=("speed", "density", "softness", "glow", "billow", "base"),
))
_register(Generator(
    "god_rays", "God Rays",
    "Crepuscular sunbeams fanning from an origin through drifting haze, with a bright core bloom, "
    "slowly breathing shafts and shimmering dust.",
    [
        P_select("plane", "Ray plane", "xy", _PLANES),
        P_vec3("origin", "Sun origin", [0.5, 1.2, 0.5]),
        P_int("rays", "Shafts", 9, 2, 24),
        P_number("spread", "Fan spread", 100.0, 10.0, 360.0, 1.0, "°"),
        P_number("width", "Shaft width", 3.5, 0.5, 15.0, 0.1, "°"),
        P_number("speed", "Breathing speed", 0.08, 0.0, 1.0, 0.01),
        P_number("flicker", "Breathing depth", 0.35, 0.0, 1.0, 0.01),
        P_number("haze", "Haze", 0.25, 0.0, 1.0, 0.01),
        P_number("falloff", "Distance falloff", 0.6, 0.0, 4.0, 0.05),
        P_number("base", "Base glow", 0.02, 0.0, 0.5, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_god_rays, palette_default="gold",
    keyframe_params=("speed", "flicker", "haze", "falloff", "base"),
))
_register(Generator(
    "bokeh", "Bokeh Drift",
    "Slow out-of-focus light discs with a brighter rim in three depth layers, drifting upward and "
    "swaying over a dark base.",
    [
        P_number("size", "Disc size", 0.07, 0.02, 0.25, 0.005),
        P_int("density", "Discs per layer", 9, 2, 16),
        P_number("drift", "Drift speed", 0.03, 0.0, 0.5, 0.005),
        P_number("sway", "Sway", 0.6, 0.0, 2.0, 0.01),
        P_number("definition", "Edge definition", 0.6, 0.0, 1.0, 0.01),
        P_number("depth", "Depth separation", 0.8, 0.0, 1.0, 0.01),
        P_number("twinkle", "Twinkle", 0.3, 0.0, 1.0, 0.01),
        P_number("base", "Base glow", 0.002, 0.0, 0.5, 0.001),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_bokeh, palette_default="aurora",
    keyframe_params=("size", "drift", "sway", "definition", "twinkle", "base"),
))
_register(Generator(
    "snowfall", "Drifting Snow",
    "Layered parallax snowfall: soft defocused flakes in three depths that sway and tumble as they "
    "fall.",
    [
        P_int("density", "Flakes per layer", 36, 4, 60),
        P_number("speed", "Fall speed", 0.12, 0.0, 1.0, 0.005),
        P_number("sway", "Sway", 0.8, 0.0, 2.0, 0.01),
        P_number("size", "Flake size", 0.012, 0.005, 0.06, 0.001),
        P_number("depth", "Depth separation", 0.8, 0.0, 1.0, 0.01),
        P_number("glow", "Halo glow", 0.25, 0.0, 1.0, 0.01),
        P_number("wind", "Wind", 0.3, -2.0, 2.0, 0.01),
        P_number("base", "Base glow", 0.02, 0.0, 0.5, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_snowfall, palette_default="ice",
    keyframe_params=("speed", "sway", "glow", "wind", "base"),
))
_register(Generator(
    "caustics", "Water Caustics",
    "Animated underwater caustic web: branching bright filaments from an iterated sine-warp "
    "refraction, over dark tinted water.",
    [
        P_select("axis", "View axis", "z", _AXIS_OPTIONS),
        P_number("scale", "Scale", 1.25, 0.3, 4.0, 0.05),
        P_number("speed", "Speed", 0.6, 0.0, 3.0, 0.01),
        P_number("warp", "Warp", 0.5, 0.0, 2.0, 0.01),
        P_int("complexity", "Iterations", 5, 2, 8),
        P_number("sharpness", "Sharpness", 1.6, 0.4, 3.0, 0.05),
        P_number("intensity", "Intensity", 1.0, 0.0, 2.0, 0.01),
        P_number("base", "Base glow", 0.03, 0.0, 0.5, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_caustics, palette_default="ocean",
    keyframe_params=("speed", "warp", "sharpness", "intensity", "base"),
))
_register(Generator(
    "storm_ceiling", "Storm Ceiling",
    "Slow rolling storm clouds seen from below: dark bases, edges lit from within and occasional "
    "sheet lightning that floods the cloud interior.",
    [
        P_select("axis", "View axis", "z", _AXIS_OPTIONS),
        P_number("scale", "Scale", 2.0, 0.5, 8.0, 0.1),
        P_number("speed", "Roll speed", 0.15, 0.0, 1.5, 0.01),
        P_number("swirl", "Swirl", 0.8, 0.0, 2.0, 0.01),
        P_number("coverage", "Coverage", 0.85, 0.0, 1.0, 0.01),
        P_number("flash_rate", "Flashes per minute", 8.0, 0.0, 30.0, 0.5, "/min"),
        P_number("flash_strength", "Flash strength", 0.9, 0.0, 1.0, 0.01),
        P_number("base", "Base glow", 0.02, 0.0, 0.5, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_storm_ceiling, palette_default="storm",
    keyframe_params=("speed", "swirl", "coverage", "flash_rate", "flash_strength", "base"),
))
_register(Generator(
    "dust_motes", "Sunlit Dust",
    "Sparse tiny dust motes wandering lazily in three depths, glowing only while they pass through "
    "soft moving shafts of light.",
    [
        P_number("amount", "Amount", 0.75, 0.0, 1.0, 0.01),
        P_number("size", "Mote size", 0.015, 0.005, 0.06, 0.001),
        P_number("drift", "Drift", 0.01, 0.0, 0.2, 0.002),
        P_number("shimmer", "Shimmer", 0.6, 0.0, 1.0, 0.01),
        P_number("beam_width", "Beam width", 0.13, 0.05, 0.6, 0.01),
        P_number("beam_strength", "Beam strength", 0.9, 0.0, 1.0, 0.01),
        P_number("base", "Base glow", 0.01, 0.0, 0.5, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_dust_motes, palette_default="warm_white",
    keyframe_params=("amount", "drift", "shimmer", "beam_width", "beam_strength", "base"),
))
_register(Generator(
    "heat_haze", "Heat Shimmer",
    "A glowing horizon whose light is refracted by rising turbulent thermals, with soft light pillars "
    "and slow waves of intensity.",
    [
        P_select("axis", "Height axis", "y", _AXIS_OPTIONS),
        P_number("horizon", "Horizon height", 0.28, 0.0, 0.9, 0.01),
        P_number("scale", "Scale", 2.2, 0.5, 8.0, 0.1),
        P_number("speed", "Speed", 0.7, 0.0, 3.0, 0.01),
        P_number("shimmer", "Shimmer", 1.6, 0.0, 2.0, 0.01),
        P_number("glow", "Glow", 0.6, 0.0, 1.0, 0.01),
        P_number("rise", "Thermal rise", 1.0, 0.0, 3.0, 0.01),
        P_number("base", "Base glow", 0.02, 0.0, 0.5, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_heat_haze, palette_default="ember",
    keyframe_params=("speed", "shimmer", "glow", "horizon", "base"),
))
_register(Generator(
    "fireflies", "Fireflies",
    "Warm points wandering through dark night air, each blinking on its own rhythm with a soft halo "
    "and faint trail.",
    [
        P_number("amount", "Amount", 0.9, 0.0, 1.0, 0.01),
        P_number("size", "Size", 0.014, 0.006, 0.06, 0.001),
        P_number("drift", "Drift", 0.015, 0.0, 0.2, 0.002),
        P_number("pulse_speed", "Pulse speed", 1.0, 0.1, 4.0, 0.05),
        P_number("glow", "Halo glow", 0.35, 0.0, 1.0, 0.01),
        P_number("wander", "Wander", 0.12, 0.0, 0.4, 0.005),
        P_number("trail", "Trails", 0.4, 0.0, 1.0, 0.01),
        P_number("base", "Base glow", 0.01, 0.0, 0.5, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_fireflies, palette_default="firefly",
    keyframe_params=("amount", "drift", "glow", "trail", "base"),
))
_register(Generator(
    "eclipse_corona", "Eclipse Corona",
    "A dark moon disc ringed by pearly streamers: limb brightening, angular-noise coronal rays that "
    "stretch and shimmer, and a faint chromosphere fringe.",
    [
        P_select("axis", "View axis", "z", _AXIS_OPTIONS),
        P_vec3("center", "Center", [0.5, 0.5, 0.5]),
        P_number("radius", "Moon radius", 0.16, 0.03, 0.4, 0.005),
        P_int("streamers", "Streamers", 10, 3, 24),
        P_number("stretch", "Stretch", 1.2, 0.2, 3.0, 0.05),
        P_number("speed", "Shimmer speed", 0.25, 0.0, 2.0, 0.01),
        P_number("glow", "Glow", 1.0, 0.1, 2.0, 0.01),
        P_number("base", "Sky glow", 0.01, 0.0, 0.3, 0.005),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_eclipse_corona, palette_default="pearl",
    keyframe_params=("radius", "stretch", "speed", "glow", "base"),
))
