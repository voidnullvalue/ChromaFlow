"""Kinetic ("normal") generators: motion, distortion and timing effects.

These cover the non-reactive side of LedFx's effect families - melt, twirl, scroll, wobble,
bounce, crawler, strobe, fade (trails), pulse and glitch - re-expressed spatially: they run
over the effect's normalised 3D coordinates rather than a 1D pixel index, so a drip falls
through the real room, a twirl rotates around a chosen axis and a bouncing packet reflects off
the walls of the group / room bounds.

``strobe``, ``pulse`` and ``glitch`` can optionally lock to the audio beat (``sync`` /
``trigger`` = ``beat``); with the default ``time`` mode they are fully audio independent.
Everything is deterministic in ``(coords, t, params, audio)`` and vectorised over pixels.
"""

from __future__ import annotations

import math

import numpy as np

from .audio import BEAT_NEVER
from .effects import (
    _AXIS_INDEX,
    _AXIS_OPTIONS,
    _DIRECTION_PARAMS,
    _TWO_PI,
    DIRECTION_OPTIONS,
    Ctx,
    Generator,
    P_bool,
    P_int,
    P_number,
    P_select,
    P_vec3,
    _dir_projection,
    _gauss,
    _hash01,
    _lattice_hash,
    _perp_basis,
    _register,
    _scaled,
    _smooth01,
    direction_vector,
    fbm,
    sample_palette,
    value_noise,
)


def _empty(ctx: Ctx) -> np.ndarray | None:
    return np.zeros((0, 3)) if len(ctx.coords) == 0 else None


def _pal(ctx: Ctx, pos: np.ndarray | float) -> np.ndarray:
    return sample_palette(ctx.palette, np.clip(pos, 0.0, 1.0))


def _palw(ctx: Ctx, pos: np.ndarray | float) -> np.ndarray:
    """Palette lookup that wraps (for cyclic palettes)."""
    return sample_palette(ctx.palette, np.asarray(pos, dtype=float) % 1.0)


def _tri(x: np.ndarray | float) -> np.ndarray:
    """Triangle wave 0..1 with period 2 - a perfectly reflecting 'bounce' of a linear motion."""
    return 1.0 - np.abs(np.mod(x, 2.0) - 1.0)


# --------------------------------------------------------------------------- generators


def _g_melt(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    ai, ui, wi = _AXIS_INDEX[p["axis"]]
    fall = ctx.coords[:, ai]
    pos = fall if p["reverse"] else 1.0 - fall  # distance travelled in the falling direction
    cols = float(p["columns"])
    u = ctx.coords[:, ui] * cols + ctx.coords[:, wi] * cols * 0.7
    cu = np.floor(u)
    zero = np.zeros(n)
    seed = int(p["seed"])
    h1 = _lattice_hash(cu, zero, zero, seed)
    h2 = _lattice_hash(cu, zero, zero, seed + 11)
    ragged = value_noise(np.stack([u * 0.45, zero, zero + ctx.t * 0.05], axis=1), seed + 3)
    phase = (pos * p["bands"] - ctx.t * p["speed"] * (0.6 + 0.8 * h1) * p["bands"]
             + p["viscosity"] * (ragged - 0.5) * 3.0)
    frac = phase % 1.0
    head = frac ** p["sharpness"]
    lane = u - cu
    mask = 0.55 + 0.45 * _smooth01((0.5 - np.abs(lane - 0.5)) / 0.22)
    gloss = 0.4 * _gauss(frac - 0.985, 0.025)
    b = np.clip(p["base"] + (1.0 - p["base"]) * head * mask + gloss * mask, 0.0, 1.0)
    cpos = (h2 * 0.35 + frac * 0.65 * p["palette_span"] + p["palette_offset"]) % 1.0
    return _scaled(_pal(ctx, cpos), b)


def _g_twirl(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    ai, ui, wi = _AXIS_INDEX[p["axis"]]
    c = np.asarray(p["center"], dtype=float)
    du, dw = ctx.coords[:, ui] - c[ui], ctx.coords[:, wi] - c[wi]
    r = np.hypot(du, dw)
    ang = np.arctan2(dw, du) / _TWO_PI
    h = ctx.coords[:, ai] - c[ai]
    phase = p["arms"] * ang + p["twist"] * r + p["pitch"] * h - p["speed"] * ctx.t
    spiral = (0.5 + 0.5 * np.cos(_TWO_PI * phase)) ** p["sharpness"]
    fade = 1.0 - p["falloff"] * _smooth01(r / max(p["radius"], 1e-3))
    eye = np.exp(-np.square(r / 0.06)) * 0.4
    b = np.clip(((1.0 - p["contrast"]) + p["contrast"] * spiral) * fade + eye, 0.0, 1.0)
    pos = (phase * p["palette_span"] + p["palette_offset"]) % 1.0
    return _scaled(_palw(ctx, pos), b)


def _g_scroll(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    d = direction_vector(p)
    s, s_min, span = _dir_projection(ctx.coords, p)
    q = (s - s_min) / span * p["repeat"] - p["speed"] * ctx.t
    mode = p["mode"]
    if mode == "noise":
        pts = ctx.coords * p["scale"] - d[None, :] * (p["speed"] * ctx.t * p["scale"] / max(p["repeat"], 1e-3))
        v = fbm(pts, int(p["seed"]), 3)
        return _pal(ctx, (v - 0.5) * p["contrast"] + 0.5)
    if mode == "bands":
        frac = q % 1.0
        edge = max(p["softness"], 1e-3)
        on = _smooth01((p["duty"] - frac) / edge) * _smooth01(frac / edge)
        idx = np.floor(q)
        cpos = (idx * 0.137 + p["palette_offset"]) % 1.0
        return _scaled(_palw(ctx, cpos), np.clip(p["base"] + (1.0 - p["base"]) * on, 0.0, 1.0))
    return _palw(ctx, q + p["palette_offset"])


def _g_wobble(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    x, y, z = ctx.coords.T
    amp, f, sp = p["amplitude"], p["frequency"], p["speed"]
    t = ctx.t
    disp = np.stack([
        amp * np.sin(_TWO_PI * (f * y + sp * t)),
        amp * np.sin(_TWO_PI * (f * 1.1 * z + sp * t * 1.3 + 0.25)),
        amp * np.sin(_TWO_PI * (f * 0.9 * x + sp * t * 0.7 + 0.5)),
    ], axis=1)
    q = ctx.coords + disp
    cnt = p["count"]
    if p["pattern"] == "rings":
        c = np.asarray(p["center"], dtype=float)
        coord = np.linalg.norm(q - c, axis=1)
        v = 0.5 + 0.5 * np.cos(_TWO_PI * cnt * coord)
    elif p["pattern"] == "grid":
        vx = 0.5 + 0.5 * np.cos(_TWO_PI * cnt * q[:, 0])
        vy = 0.5 + 0.5 * np.cos(_TWO_PI * cnt * q[:, 1])
        coord = (q[:, 0] + q[:, 1]) * 0.5
        v = np.maximum(vx ** p["sharpness"], vy ** p["sharpness"]) ** (1.0 / max(p["sharpness"], 1e-3))
    else:
        coord = q[:, _AXIS_INDEX[p["axis"]][0]]
        v = 0.5 + 0.5 * np.cos(_TWO_PI * cnt * coord)
    v = v ** p["sharpness"]
    b = np.clip(p["base"] + (1.0 - p["base"]) * v, 0.0, 1.0)
    pos = (p["palette_offset"] + p["palette_span"] * (0.6 * v + 0.4 * coord)) % 1.0
    return _scaled(_palw(ctx, pos), b)


def _g_bounce(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    balls = int(p["balls"])
    steps = int(p["trail_steps"])
    dt = p["trail"] / max(steps, 1)
    ai = _AXIS_INDEX[p["axis"]][0]
    sigma = p["size"]
    out = np.zeros((n, 3))
    for i in range(balls):
        start = np.array([_hash01(seed, i, 1), _hash01(seed, i, 2), _hash01(seed, i, 3)])
        direction = np.array([_hash01(seed, i, 4), _hash01(seed, i, 5), _hash01(seed, i, 6)]) * 2.0 - 1.0
        if p["mode"] == "line":
            direction = np.array([1.0, 1.0, 1.0]) * (1.0 if _hash01(seed, i, 7) > 0.35 else -1.0)
        norm = float(np.linalg.norm(direction))
        direction = direction / norm if norm > 1e-6 else np.array([0.0, 1.0, 0.0])
        vel = direction * p["speed"] * (0.6 + 0.8 * _hash01(seed, i, 8))
        col = _pal(ctx, np.array([(i + 0.5) / balls]))[0]
        glow = np.zeros(n)
        for k in range(steps + 1):
            pos = _tri(start + vel * (ctx.t - k * dt))
            if p["mode"] == "line":
                d2 = np.square(ctx.coords[:, ai] - pos[ai])
            else:
                d2 = np.sum(np.square(ctx.coords - pos), axis=1)
            glow += np.exp(-d2 / (2.0 * sigma * sigma)) * (p["trail_decay"] ** k)
        out += _scaled(np.tile(col, (n, 1)), glow)
    base = _scaled(_pal(ctx, np.full(n, 0.0)), np.full(n, p["base"]))
    return np.clip(out + base, 0.0, 1.0)


def _g_crawler(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    d = direction_vector(p)
    s, s_min, span = _dir_projection(ctx.coords, p)
    q = (s - s_min) / span
    e1, e2 = _perp_basis(d)
    a, b2 = ctx.coords @ e1, ctx.coords @ e2
    a = (a - a.min()) / max(float(np.ptp(a)), 1e-6) if np.ptp(a) > 1e-9 else np.full(n, 0.5)
    b2 = (b2 - b2.min()) / max(float(np.ptp(b2)), 1e-6) if np.ptp(b2) > 1e-9 else np.full(n, 0.5)
    seed = int(p["seed"])
    heads = int(p["heads"])
    out = np.zeros((n, 3))
    taillen = max(p["tail"], 1e-3)
    for k in range(heads):
        rate = p["speed"] * (1.0 + p["variation"] * (2.0 * _hash01(seed, k, 1) - 1.0))
        if p["alternate"] and k % 2 == 1:
            rate = -rate
        hk = k / heads + rate * ctx.t
        if p["loop"] == "wrap":
            head = hk % 1.0
            behind = (head - q) % 1.0 if rate >= 0 else (q - head) % 1.0
        else:
            head = float(_tri(hk * 2.0))
            moving_up = (hk * 2.0) % 2.0 < 1.0
            behind = (head - q) if moving_up else (q - head)
        tail = np.where(behind >= 0.0, np.exp(-np.maximum(behind, 0.0) / taillen), 0.0)
        tip = _gauss(behind, p["head_size"])
        w = np.ones(n)
        if p["lane_width"] < 2.0:
            la, lb = _hash01(seed, k, 2), _hash01(seed, k, 3)
            w = np.exp(-(np.square(a - la) + np.square(b2 - lb)) / (2.0 * p["lane_width"] ** 2))
        col = _pal(ctx, np.full(n, (k + 0.5) / heads))
        out += _scaled(col, np.clip((0.85 * tail + tip) * w, 0.0, 1.0))
    base = _scaled(_pal(ctx, q), np.full(n, p["base"]))
    return np.clip(out + base, 0.0, 1.0)


def _spread_pos(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    if p["spread_mode"] == "radial":
        return np.clip(np.linalg.norm(ctx.coords - np.asarray(p["origin"], dtype=float), axis=1) / 0.9, 0.0, 1.0)
    return ctx.coords[:, _AXIS_INDEX[p["axis"]][0]]


def _g_strobe(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    pos = _spread_pos(ctx)
    rate = p["rate"]
    sync = p["sync"]
    if sync == "beat":
        delay = p["spread"] * pos * 0.25
        since = a.since_beat - delay
        env = np.where((since >= 0.0) & (a.since_beat < BEAT_NEVER),
                       a.beat_strength * np.exp(-np.maximum(since, 0.0) / max(p["beat_decay"], 1e-3)), 0.0)
        flash_id = np.full(n, float(a.beat_count))
    else:
        t_px = ctx.t - p["spread"] * pos / max(rate, 1e-3)
        burst = int(p["burst_count"])
        gate = np.ones(n)
        if burst > 0:
            cycle = burst / rate + p["burst_gap"]
            tc = np.mod(t_px, cycle)
            gate = (tc < burst / rate).astype(float)
            t_use = tc
        else:
            t_use = t_px
        ph = t_use * rate
        idx = np.floor(ph)
        frac = ph - idx
        duty = p["duty"]
        env = (frac < duty) * ((1.0 - p["decay"]) + p["decay"] * np.exp(-frac / (0.35 * duty))) * gate
        flash_id = np.floor(t_px * rate)
        if sync == "level":
            env = env * float(np.clip(a.level * 1.4, 0.0, 1.0))
    zero = np.zeros(n)
    hue = _lattice_hash(flash_id, zero, zero, int(p["seed"]))
    cpos = (p["palette_offset"] + p["color_variation"] * hue) % 1.0
    b = np.clip(p["base"] + (1.0 - p["base"]) * env * p["intensity"], 0.0, 1.0)
    return _scaled(_palw(ctx, cpos), b)


def _g_fade(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    steps = int(p["trail_steps"])
    dt = p["trail"] / max(steps, 1)
    orbiters = int(p["orbiters"])
    out = np.zeros((n, 3))
    sigma = p["size"]
    r = p["orbit"]
    for i in range(orbiters):
        fx_, fy_, fz_ = (p["speed"] * (0.6 + 0.8 * _hash01(seed, i, m)) for m in (1, 2, 3))
        ph = [_hash01(seed, i, m) for m in (4, 5, 6)]
        glow = np.zeros(n)
        for k in range(steps + 1):
            tk = ctx.t - k * dt
            pos = 0.5 + r * np.array([
                math.sin(_TWO_PI * (fx_ * tk + ph[0])),
                math.sin(_TWO_PI * (fy_ * tk * 1.31 + ph[1])),
                math.sin(_TWO_PI * (fz_ * tk * 0.77 + ph[2])),
            ])
            w = np.exp(-np.sum(np.square(ctx.coords - pos), axis=1) / (2.0 * sigma * sigma)) * (p["decay"] ** k)
            glow += w
        cycle = max(p["fade_seconds"], 1e-3)
        cpos = (i / orbiters + ctx.t / cycle + p["palette_offset"]) % 1.0
        out += _scaled(_palw(ctx, np.full(n, cpos)), glow)
    base = _scaled(_palw(ctx, np.full(n, (ctx.t / max(p["fade_seconds"], 1e-3)) % 1.0)),
                   np.full(n, p["base"]))
    return np.clip(out + base, 0.0, 1.0)


def _g_pulse(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    pos = _spread_pos(ctx)
    sync = p["sync"]
    if sync == "beat":
        delay = p["spread"] * pos * p["period"] * 0.5
        since = a.since_beat - delay
        env = np.where((since >= 0.0) & (a.since_beat < BEAT_NEVER),
                       a.beat_strength * np.exp(-np.maximum(since, 0.0) / max(p["period"] * 0.25, 1e-3)), 0.0)
        pulse_id = np.full(n, float(a.beat_count))
    else:
        ph = ctx.t / p["period"] - p["spread"] * pos
        frac = ph % 1.0
        shape = p["shape"]
        if shape == "saw":
            env = 1.0 - frac
        elif shape == "decay":
            env = np.exp(-frac * 5.0)
        elif shape == "square":
            env = (frac < 0.5).astype(float)
        else:
            env = 0.5 - 0.5 * np.cos(_TWO_PI * frac)
        pulse_id = np.floor(ph)
        if sync == "level":
            env = env * float(np.clip(a.level * 1.4, 0.0, 1.0))
    cpos = (p["palette_offset"] + pulse_id * p["color_step"] + pos * p["palette_span"]) % 1.0
    b = np.clip(p["floor"] + (1.0 - p["floor"]) * env, 0.0, 1.0)
    return _scaled(_palw(ctx, cpos), b)


def _g_glitch(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    q = np.clip(ctx.coords[:, _AXIS_INDEX[p["axis"]][0]], 0.0, 1.0 - 1e-9)
    blocks = int(p["blocks"])
    blk = np.floor(q * blocks)
    zero = np.zeros(n)
    if p["trigger"] == "beat":
        slot = float(a.beat_count)
        active = a.since_beat < p["burst_len"] and a.since_beat < BEAT_NEVER and a.beat_count > 0
        sub = math.floor(a.since_beat * p["rate"]) if active else 0.0
        slot = slot * 17.0 + sub
    else:
        slot = math.floor(ctx.t * p["rate"])
        active = _hash01(seed, int(slot), 1) < p["amount"]
    base_pos = (q * p["span"] + ctx.t * p["base_speed"] + p["palette_offset"]) % 1.0
    out = _scaled(_palw(ctx, base_pos), np.full(n, 0.82))
    if not active:
        return out
    sl = np.full(n, slot)
    h_blk = _lattice_hash(blk, sl, zero, seed + 2)
    hit = h_blk < p["density"]
    shift = (_lattice_hash(blk, sl, zero, seed + 3) * 2.0 - 1.0) * p["shift"]
    kind = _lattice_hash(blk, sl, zero, seed + 4)
    shifted = _palw(ctx, (base_pos + shift * 0.5) % 1.0) * 0.9
    recolor = _palw(ctx, _lattice_hash(blk, sl, zero, seed + 5))
    black = np.zeros((n, 3))
    glitch_col = np.where((kind < 0.5)[:, None], shifted, np.where((kind < 0.8)[:, None], recolor, black))
    px = np.floor(ctx.coords * 40.0).astype(np.int64)
    static = _lattice_hash(px[:, 0] + px[:, 2], px[:, 1], sl, seed + 6)
    glitch_col = glitch_col * (1.0 - p["noise"] * static)[:, None]
    return np.where(hit[:, None], glitch_col, out)


# --------------------------------------------------------------------------- registry

_PAL_SPAN = P_number("palette_span", "Palette span", 1.0, -3.0, 3.0, 0.05)
_PAL_OFFSET = P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01)
_SPREAD_PARAMS = [
    P_select("spread_mode", "Spread phase by", "axis", [{"value": "axis", "label": "Axis position"},
                                                         {"value": "radial", "label": "Distance from origin"}]),
    P_select("axis", "Axis", "x", _AXIS_OPTIONS),
    P_vec3("origin", "Origin", [0.5, 0.5, 0.5]),
]

_register(Generator(
    "melt", "Melt",
    "Downward-dripping distortion: lanes of palette colour slide along the fall axis with sharp "
    "leading edges, glossy heads and ragged, viscous timing between neighbouring lanes.",
    [
        P_select("axis", "Fall axis", "y", _AXIS_OPTIONS),
        P_bool("reverse", "Rise instead of fall", False),
        P_int("columns", "Drip lanes", 14, 2, 64),
        P_number("bands", "Drips per lane", 2.0, 0.5, 8.0, 0.1),
        P_number("speed", "Fall speed", 0.25, 0.0, 2.0, 0.01, "cycles/s"),
        P_number("viscosity", "Viscosity (raggedness)", 0.5, 0.0, 1.0, 0.01),
        P_number("sharpness", "Tail sharpness", 2.2, 0.5, 8.0, 0.1),
        P_number("base", "Base glow", 0.04, 0.0, 0.5, 0.01),
        P_number("palette_span", "Palette span", 1.0, 0.0, 2.0, 0.05),
        _PAL_OFFSET,
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_melt, palette_default="lava",
    keyframe_params=("bands", "speed", "viscosity", "sharpness", "base"),
))
_register(Generator(
    "twirl", "Twirl",
    "A full-colour spiral that twists around a chosen axis and centre: arms, twist per unit radius "
    "and pitch along the axis give swirls, whirlpools and barber-pole stripes.",
    [
        P_select("axis", "Spin axis", "y", _AXIS_OPTIONS),
        P_vec3("center", "Center", [0.5, 0.5, 0.5]),
        P_int("arms", "Arms", 3, 1, 12),
        P_number("twist", "Twist", 3.0, -10.0, 10.0, 0.1, "turns/unit"),
        P_number("pitch", "Pitch along axis", 0.0, -6.0, 6.0, 0.1, "turns/unit"),
        P_number("speed", "Spin speed", 0.2, -3.0, 3.0, 0.01, "rev/s"),
        P_number("sharpness", "Arm sharpness", 1.3, 0.2, 6.0, 0.1),
        P_number("contrast", "Arm contrast", 0.75, 0.0, 1.0, 0.01),
        P_number("falloff", "Edge falloff", 0.35, 0.0, 1.0, 0.01),
        P_number("radius", "Falloff radius", 0.9, 0.1, 3.0, 0.05, "norm"),
        _PAL_SPAN, _PAL_OFFSET,
    ],
    _g_twirl, palette_default="rainbow",
    keyframe_params=("arms", "twist", "pitch", "speed", "sharpness", "contrast"),
))
_register(Generator(
    "scroll", "Scroll",
    "Cyclic scrolling palette: a seamless gradient, hard colour bands or drifting fractal noise "
    "travelling along any direction through the space.",
    [
        P_select("direction", "Direction", "right", DIRECTION_OPTIONS),
        P_vec3("custom_dir", "Custom direction vector", [1.0, 0.0, 0.0]),
        P_select("mode", "Mode", "gradient", [{"value": "gradient", "label": "Gradient"},
                                              {"value": "bands", "label": "Bands"},
                                              {"value": "noise", "label": "Noise"}]),
        P_number("speed", "Speed", 0.2, -3.0, 3.0, 0.01, "cycles/s"),
        P_number("repeat", "Repeats across target", 1.0, 0.1, 12.0, 0.05),
        P_number("duty", "Band width", 0.5, 0.05, 0.95, 0.01),
        P_number("softness", "Band softness", 0.12, 0.01, 0.5, 0.01),
        P_number("scale", "Noise scale", 2.0, 0.2, 10.0, 0.1),
        P_number("contrast", "Noise contrast", 1.6, 0.3, 4.0, 0.05),
        P_number("base", "Band floor", 0.05, 0.0, 1.0, 0.01),
        _PAL_OFFSET,
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_scroll, palette_default="rainbow",
    keyframe_params=("speed", "repeat", "duty", "softness", "scale", "contrast"),
))
_register(Generator(
    "wobble", "Wobble",
    "Sinusoidal spatial displacement: stripes, rings or a grid whose coordinates are wobbled "
    "in all three axes, making the pattern ripple like jelly.",
    [
        P_select("pattern", "Pattern", "stripes", [{"value": "stripes", "label": "Stripes"},
                                                   {"value": "rings", "label": "Rings"},
                                                   {"value": "grid", "label": "Grid"}]),
        P_select("axis", "Stripe axis", "x", _AXIS_OPTIONS),
        P_vec3("center", "Ring center", [0.5, 0.5, 0.5]),
        P_number("count", "Pattern count", 4.0, 0.5, 20.0, 0.1),
        P_number("amplitude", "Wobble amount", 0.12, 0.0, 0.6, 0.005, "norm"),
        P_number("frequency", "Wobble frequency", 1.5, 0.2, 8.0, 0.05),
        P_number("speed", "Wobble speed", 0.4, -3.0, 3.0, 0.01, "Hz"),
        P_number("sharpness", "Sharpness", 1.4, 0.3, 6.0, 0.1),
        P_number("base", "Base glow", 0.04, 0.0, 0.6, 0.01),
        _PAL_SPAN, _PAL_OFFSET,
    ],
    _g_wobble, palette_default="ocean",
    keyframe_params=("count", "amplitude", "frequency", "speed", "sharpness"),
))
_register(Generator(
    "bounce", "Bouncing Packets",
    "Glowing packets that bounce off the walls of the target's bounds (in 3D, or along one "
    "axis) with fading motion trails; each packet takes its own palette colour.",
    [
        P_select("mode", "Space", "room", [{"value": "room", "label": "3D room"},
                                           {"value": "line", "label": "Along an axis"}]),
        P_select("axis", "Line axis", "x", _AXIS_OPTIONS),
        P_int("balls", "Packets", 4, 1, 12),
        P_number("speed", "Speed", 0.45, 0.02, 3.0, 0.01, "norm/s"),
        P_number("size", "Packet size", 0.14, 0.02, 0.5, 0.005),
        P_number("trail", "Trail length", 0.6, 0.0, 2.0, 0.01, "s"),
        P_int("trail_steps", "Trail samples", 6, 1, 10),
        P_number("trail_decay", "Trail fade", 0.65, 0.1, 0.95, 0.01),
        P_number("base", "Base glow", 0.05, 0.0, 0.5, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_bounce, palette_default="candy",
    keyframe_params=("speed", "size", "trail", "trail_decay", "base"),
))
_register(Generator(
    "crawler", "Crawler",
    "Several bright heads crawl along a direction (wrapping or ping-ponging) with long fading "
    "tails; heads can run at different speeds, alternate direction or keep to their own lanes.",
    _DIRECTION_PARAMS + [
        P_int("heads", "Heads", 4, 1, 12),
        P_number("speed", "Speed", 0.3, 0.02, 3.0, 0.01, "cycles/s"),
        P_number("variation", "Speed variation", 0.3, 0.0, 0.9, 0.01),
        P_number("tail", "Tail length", 0.18, 0.02, 1.0, 0.01),
        P_number("head_size", "Head size", 0.025, 0.005, 0.2, 0.005),
        P_select("loop", "Path", "wrap", [{"value": "wrap", "label": "Wrap around"},
                                          {"value": "pingpong", "label": "Ping-pong"}]),
        P_bool("alternate", "Alternate directions", False),
        P_number("lane_width", "Lane width (2 = whole room)", 2.0, 0.05, 2.0, 0.05),
        P_number("base", "Base glow", 0.04, 0.0, 0.5, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_crawler, palette_default="rainbow",
    keyframe_params=("speed", "variation", "tail", "head_size", "lane_width", "base"),
))
_register(Generator(
    "strobe", "Strobe",
    "Timed flashes (rate, duty, decay and bursts) that can sweep across the space, or lock to "
    "the detected audio beat. Rate is capped at 20 Hz; use low rates around people with "
    "photosensitivity.",
    [
        P_select("sync", "Sync", "time", [{"value": "time", "label": "Free-running"},
                                          {"value": "beat", "label": "Audio beat"},
                                          {"value": "level", "label": "Free-running x audio level"}]),
        P_number("rate", "Flash rate", 3.0, 0.2, 20.0, 0.1, "Hz"),
        P_number("duty", "Duty (flash length)", 0.18, 0.02, 0.9, 0.01),
        P_number("decay", "Decay shape", 0.4, 0.0, 1.0, 0.01),
        P_int("burst_count", "Flashes per burst (0 = steady)", 0, 0, 16),
        P_number("burst_gap", "Gap between bursts", 1.0, 0.0, 8.0, 0.05, "s"),
        P_number("beat_decay", "Beat flash decay", 0.12, 0.02, 0.6, 0.01, "s"),
        P_number("spread", "Spatial sweep", 0.0, 0.0, 2.0, 0.01),
        *_SPREAD_PARAMS,
        P_number("intensity", "Intensity", 1.0, 0.0, 1.0, 0.01),
        P_number("base", "Base glow", 0.0, 0.0, 0.6, 0.01),
        P_number("color_variation", "Colour change per flash", 0.0, 0.0, 1.0, 0.01),
        _PAL_OFFSET,
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_strobe, palette_default="white",
    keyframe_params=("rate", "duty", "decay", "spread", "intensity", "base"),
))
_register(Generator(
    "fade", "Fade Trails",
    "Soft orbiting blobs smeared into long fading trails (temporal smear approximation) while the "
    "palette slowly cross-fades over time.",
    [
        P_int("orbiters", "Orbiters", 3, 1, 6),
        P_number("orbit", "Orbit radius", 0.38, 0.05, 0.5, 0.01),
        P_number("speed", "Orbit speed", 0.12, 0.0, 1.5, 0.01, "Hz"),
        P_number("size", "Blob size", 0.16, 0.03, 0.5, 0.005),
        P_number("trail", "Trail length", 1.8, 0.1, 6.0, 0.05, "s"),
        P_int("trail_steps", "Trail samples", 8, 2, 12),
        P_number("decay", "Trail fade", 0.78, 0.2, 0.97, 0.01),
        P_number("fade_seconds", "Colour fade cycle", 24.0, 2.0, 300.0, 1.0, "s"),
        P_number("base", "Base glow", 0.06, 0.0, 0.5, 0.01),
        _PAL_OFFSET,
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_fade, palette_default="sunset",
    keyframe_params=("orbit", "speed", "size", "trail", "decay", "base"),
))
_register(Generator(
    "pulse", "Pulse",
    "Whole-target pulsing with sine, saw, decay or square shapes, an optional phase sweep "
    "across the space, a colour step per pulse, and optional beat or level sync.",
    [
        P_select("sync", "Sync", "time", [{"value": "time", "label": "Free-running"},
                                          {"value": "beat", "label": "Audio beat"},
                                          {"value": "level", "label": "Free-running x audio level"}]),
        P_select("shape", "Shape", "sine", [{"value": "sine", "label": "Sine"},
                                            {"value": "saw", "label": "Saw (ramp down)"},
                                            {"value": "decay", "label": "Punch (fast decay)"},
                                            {"value": "square", "label": "Square"}]),
        P_number("period", "Period", 1.6, 0.1, 30.0, 0.05, "s"),
        P_number("floor", "Minimum brightness", 0.05, 0.0, 1.0, 0.01),
        P_number("spread", "Phase sweep", 0.35, 0.0, 3.0, 0.01),
        *_SPREAD_PARAMS,
        P_number("color_step", "Colour step per pulse", 0.12, 0.0, 1.0, 0.01),
        P_number("palette_span", "Palette span across space", 0.25, -2.0, 2.0, 0.05),
        _PAL_OFFSET,
    ],
    _g_pulse, palette_default="aurora",
    keyframe_params=("period", "floor", "spread", "color_step", "palette_span"),
))
_register(Generator(
    "glitch", "Glitch",
    "Digital glitch: a scrolling palette base is intermittently shredded into blocks that "
    "jump, recolour, black out or fill with static - on a timer or on every audio beat.",
    [
        P_select("axis", "Block axis", "x", _AXIS_OPTIONS),
        P_select("trigger", "Trigger", "time", [{"value": "time", "label": "Timer"},
                                                {"value": "beat", "label": "Audio beat"}]),
        P_int("blocks", "Blocks", 16, 3, 64),
        P_number("rate", "Glitch rate", 6.0, 1.0, 30.0, 0.5, "Hz"),
        P_number("amount", "Glitch chance (timer)", 0.4, 0.0, 1.0, 0.01),
        P_number("burst_len", "Beat glitch length", 0.25, 0.05, 1.0, 0.01, "s"),
        P_number("density", "Block density", 0.35, 0.02, 1.0, 0.01),
        P_number("shift", "Colour jump", 0.6, 0.0, 1.0, 0.01),
        P_number("noise", "Static", 0.5, 0.0, 1.0, 0.01),
        P_number("base_speed", "Base scroll speed", 0.05, -1.0, 1.0, 0.01),
        P_number("span", "Base palette span", 1.0, 0.0, 3.0, 0.05),
        _PAL_OFFSET,
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_glitch, palette_default="laser",
    keyframe_params=("rate", "amount", "density", "shift", "noise", "base_speed"),
))
