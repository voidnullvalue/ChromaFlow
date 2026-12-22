"""Spatial effect engine: generators, palettes, keyframes, layers and blending.

An effect layer is a generator ``RGB(coords, t, params)``. Coordinates are
normalized 0..1 (in the effect's coordinate mode) and time is seconds on a
monotonic engine clock. Generators produce linear-light RGB floats in 0..1.
Layers are composited in linear light; conversion to sRGB happens in the
compositor / device encoder.

This module has no I/O and is fully deterministic for a given (effect, coords,
t): identical inputs always produce identical colors.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .models import ValidationError

# --------------------------------------------------------------------------- color


def hex_to_srgb(value: str) -> np.ndarray:
    v = value.lstrip("#")
    return np.array([int(v[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=float)


def srgb_to_linear(c: np.ndarray | float) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray | float) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0.0) ** (1.0 / 2.4) - 0.055)


def linear_to_u8(rgb_linear: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(linear_to_srgb(rgb_linear) * 255.0), 0, 255).astype(np.uint8)


def hex_to_linear(value: str) -> np.ndarray:
    return srgb_to_linear(hex_to_srgb(value))


def rgb_to_hex(rgb_srgb: np.ndarray) -> str:
    v = np.clip(np.rint(np.asarray(rgb_srgb) * 255.0), 0, 255).astype(int)
    return f"#{v[0]:02x}{v[1]:02x}{v[2]:02x}"


def _stops(palette: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    stops = sorted(palette, key=lambda s: s["pos"])
    pos = np.array([float(s["pos"]) for s in stops], dtype=float)
    cols = np.array([hex_to_linear(s["color"]) for s in stops], dtype=float)
    return pos, cols


def sample_palette(palette: list[dict[str, Any]], pos: np.ndarray | float) -> np.ndarray:
    """Interpolate a palette in linear light. Returns (N,3) linear RGB."""
    if not palette:
        raise ValidationError("palette must contain at least one color stop")
    pos = np.asarray(pos, dtype=float)
    stops_pos, stops_col = _stops(palette)
    flat = pos.ravel()
    if len(stops_pos) == 1:
        out = np.tile(stops_col[0], (len(flat), 1))
    else:
        out = np.stack([np.interp(flat, stops_pos, stops_col[:, c]) for c in range(3)], axis=1)
    return out.reshape(pos.shape + (3,))


def _p(hexcolors: list[tuple[float, str]]) -> list[dict[str, Any]]:
    return [{"pos": p, "color": c} for p, c in hexcolors]


PALETTES: dict[str, dict[str, Any]] = {
    "rainbow": {"name": "Rainbow", "stops": _p([(0.0, "#ff0000"), (0.17, "#ffff00"), (0.33, "#00ff00"),
                                                (0.5, "#00ffff"), (0.67, "#0000ff"), (0.83, "#ff00ff"),
                                                (1.0, "#ff0000")])},
    "ocean": {"name": "Deep Ocean", "stops": _p([(0.0, "#001233"), (0.25, "#003566"), (0.5, "#0077b6"),
                                                  (0.75, "#00b4d8"), (1.0, "#caf0f8")])},
    "fire": {"name": "Fire", "stops": _p([(0.0, "#000000"), (0.25, "#7a1000"), (0.5, "#ff4500"),
                                           (0.75, "#ffb300"), (0.92, "#ffe680"), (1.0, "#ffffff")])},
    "sunset": {"name": "Sunset", "stops": _p([(0.0, "#1a0033"), (0.35, "#8e2f8e"), (0.65, "#ff6b4a"),
                                               (0.85, "#ffb347"), (1.0, "#fff1a8")])},
    "forest": {"name": "Forest", "stops": _p([(0.0, "#041b0f"), (0.4, "#1f6f3f"), (0.75, "#7bd389"),
                                               (1.0, "#e9ffd9")])},
    "warm_white": {"name": "Warm White", "stops": _p([(0.0, "#ffb46b"), (1.0, "#fff1d6")])},
    "white": {"name": "White", "stops": _p([(0.0, "#ffffff"), (1.0, "#ffffff")])},
    "red_white": {"name": "Red / White", "stops": _p([(0.0, "#ffffff"), (1.0, "#ff2a1a")])},
    "storm": {"name": "Storm", "stops": _p([(0.0, "#040814"), (0.4, "#1b3a6b"), (0.75, "#9fc8ff"),
                                             (1.0, "#ffffff")])},
    "aurora": {"name": "Aurora", "stops": _p([(0.0, "#00ffb3"), (0.35, "#00a6ff"), (0.65, "#7a5cff"),
                                               (1.0, "#ff4fd8")])},
}


def default_palette(name: str) -> list[dict[str, Any]]:
    return [dict(s) for s in PALETTES[name]["stops"]]


# --------------------------------------------------------------------------- directions

DIRECTION_VECTORS: dict[str, tuple[float, float, float]] = {
    "up": (0.0, 1.0, 0.0),
    "down": (0.0, -1.0, 0.0),
    "left": (-1.0, 0.0, 0.0),
    "right": (1.0, 0.0, 0.0),
    "front": (0.0, 0.0, -1.0),
    "back": (0.0, 0.0, 1.0),
}
DIRECTION_LABELS = {
    "up": "Bottom → top",
    "down": "Top → bottom",
    "left": "Right → left",
    "right": "Left → right",
    "front": "Back → front",
    "back": "Front → back",
}
DIRECTION_OPTIONS = [{"value": k, "label": DIRECTION_LABELS[k]} for k in DIRECTION_VECTORS] + [
    {"value": "custom", "label": "Custom vector"}
]


def direction_vector(params: dict[str, Any]) -> np.ndarray:
    d = params.get("direction", "down")
    if d == "custom":
        v = np.asarray(params.get("custom_dir", [0.0, -1.0, 0.0]), dtype=float)
        if v.shape != (3,) or not np.all(np.isfinite(v)):
            raise ValidationError("custom_dir must be a finite [x, y, z] vector")
    else:
        if d not in DIRECTION_VECTORS:
            raise ValidationError(f"unknown direction {d!r}")
        v = np.asarray(DIRECTION_VECTORS[d], dtype=float)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-9:
        raise ValidationError("direction vector must be non-zero")
    return v / norm


# --------------------------------------------------------------------------- noise


def _hash_u32(n: np.ndarray) -> np.ndarray:
    n = n.astype(np.uint64) & np.uint64(0xFFFFFFFF)
    n = (n ^ (n >> np.uint64(16))) * np.uint64(0x45D9F3B)
    n = n & np.uint64(0xFFFFFFFF)
    n = (n ^ (n >> np.uint64(16))) * np.uint64(0x45D9F3B)
    n = n & np.uint64(0xFFFFFFFF)
    n = n ^ (n >> np.uint64(16))
    return (n & np.uint64(0xFFFFFFFF)).astype(float) / 4294967295.0


def _lattice_hash(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    n = (
        ix.astype(np.int64) * 374761393
        + iy.astype(np.int64) * 668265263
        + iz.astype(np.int64) * 1274126177
        + int(seed) * 2246822519
    ).astype(np.uint64)
    return _hash_u32(n)


def value_noise(points: np.ndarray, seed: int = 1) -> np.ndarray:
    """Deterministic 3D lattice value noise in 0..1 for points shape (N,3)."""
    pts = np.asarray(points, dtype=float)
    if len(pts) == 0:
        return np.zeros(0, dtype=float)
    f = np.floor(pts)
    i = f.astype(np.int64)
    frac = pts - f
    u = frac * frac * (3.0 - 2.0 * frac)
    ix, iy, iz = i[:, 0], i[:, 1], i[:, 2]
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]

    def corner(dx: int, dy: int, dz: int) -> np.ndarray:
        return _lattice_hash(ix + dx, iy + dy, iz + dz, seed)

    c000, c100 = corner(0, 0, 0), corner(1, 0, 0)
    c010, c110 = corner(0, 1, 0), corner(1, 1, 0)
    c001, c101 = corner(0, 0, 1), corner(1, 0, 1)
    c011, c111 = corner(0, 1, 1), corner(1, 1, 1)
    x00 = c000 + (c100 - c000) * ux
    x10 = c010 + (c110 - c010) * ux
    x01 = c001 + (c101 - c001) * ux
    x11 = c011 + (c111 - c011) * ux
    y0 = x00 + (x10 - x00) * uy
    y1 = x01 + (x11 - x01) * uy
    return y0 + (y1 - y0) * uz


def fbm(points: np.ndarray, seed: int, octaves: int = 3, scale: float = 1.0,
        lacunarity: float = 2.0, gain: float = 0.5) -> np.ndarray:
    pts = np.asarray(points, dtype=float) * scale
    total = np.zeros(len(pts), dtype=float)
    amp = 1.0
    norm = 0.0
    freq = 1.0
    for o in range(max(1, octaves)):
        total += amp * value_noise(pts * freq + o * 17.31, seed + o * 101)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / max(norm, 1e-9)


def _hash01(seed: int, k: int, salt: int) -> float:
    n = (int(seed) * 2246822519 + int(k) * 374761393 + int(salt) * 668265263) & 0xFFFFFFFF
    n = (n ^ (n >> 16)) * 0x45D9F3B & 0xFFFFFFFF
    n = (n ^ (n >> 16)) * 0x45D9F3B & 0xFFFFFFFF
    n = (n ^ (n >> 16)) & 0xFFFFFFFF
    return n / 4294967295.0


# --------------------------------------------------------------------------- parameter schemas


def P_number(name: str, label: str, default: float, lo: float, hi: float, step: float = 0.05,
             unit: str = "") -> dict[str, Any]:
    return {"name": name, "label": label, "type": "number", "default": default,
            "min": lo, "max": hi, "step": step, "unit": unit}


def P_int(name: str, label: str, default: int, lo: int, hi: int, unit: str = "") -> dict[str, Any]:
    return {"name": name, "label": label, "type": "int", "default": default,
            "min": lo, "max": hi, "step": 1, "unit": unit}


def P_select(name: str, label: str, default: str, options: list[dict[str, str]]) -> dict[str, Any]:
    return {"name": name, "label": label, "type": "select", "default": default, "options": options}


def P_bool(name: str, label: str, default: bool) -> dict[str, Any]:
    return {"name": name, "label": label, "type": "bool", "default": default}


def P_color(name: str, label: str, default: str) -> dict[str, Any]:
    return {"name": name, "label": label, "type": "color", "default": default}


def P_vec3(name: str, label: str, default: list[float]) -> dict[str, Any]:
    return {"name": name, "label": label, "type": "vec3", "default": list(default)}


def P_palette(name: str, label: str, default_name: str) -> dict[str, Any]:
    return {"name": name, "label": label, "type": "palette", "default": default_name}


@dataclass
class Ctx:
    coords: np.ndarray  # (N,3) normalized, or world-normalized depending on mode
    t: float
    p: dict[str, Any]
    palette: list[dict[str, Any]]


@dataclass
class Generator:
    type: str
    label: str
    description: str
    params: list[dict[str, Any]]
    fn: Callable[[Ctx], np.ndarray]
    palette_default: str | None = None
    keyframe_params: tuple[str, ...] = ()


# --------------------------------------------------------------------------- generators


def _g_solid(ctx: Ctx) -> np.ndarray:
    col = hex_to_linear(ctx.p["color"])
    return np.tile(col, (len(ctx.coords), 1))


def _g_palette_cycle(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    x, y, z = ctx.coords.T if len(ctx.coords) else (np.zeros(0),) * 3
    axis = p["axis"]
    if axis == "x":
        s = x
    elif axis == "y":
        s = y
    elif axis == "z":
        s = z
    elif axis == "diag":
        s = (x + y + z) / 3.0
    else:
        s = np.zeros(len(ctx.coords))
    pos = (ctx.t / p["cycle_seconds"] + p["offset"] + s * p["span"]) % 1.0
    return sample_palette(ctx.palette, pos)


def _hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    h = h % 1.0
    i = np.floor(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i = i.astype(int) % 6
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    srgb = np.stack([r, g, b], axis=1)
    return srgb_to_linear(srgb)


def _g_hsv_cycle(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    axis = p["axis"]
    if axis == "x":
        s = ctx.coords[:, 0]
    elif axis == "y":
        s = ctx.coords[:, 1]
    elif axis == "z":
        s = ctx.coords[:, 2]
    elif axis == "diag":
        s = ctx.coords.sum(axis=1) / 3.0
    else:
        s = np.zeros(n)
    hue = (p["hue_start"] + ctx.t * p["hue_speed"] + s * p["hue_span"]) % 1.0
    return _hsv_to_rgb(hue, np.full(n, p["saturation"]), np.full(n, p["value"]))


def _g_gradient(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    axis = p["axis"]
    if axis == "x":
        q = ctx.coords[:, 0]
    elif axis == "y":
        q = ctx.coords[:, 1]
    elif axis == "z":
        q = ctx.coords[:, 2]
    elif axis == "diag":
        q = ctx.coords.sum(axis=1) / 3.0
    else:  # radial from center
        c = np.asarray(p["center"], dtype=float)
        d = np.linalg.norm(ctx.coords - c, axis=1) / (math.sqrt(3.0) / 2.0)
        q = np.clip(d, 0.0, 1.0)
    if p["reverse"]:
        q = 1.0 - q
    return sample_palette(ctx.palette, np.clip(q, 0.0, 1.0))


def _dir_projection(coords: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, float, float]:
    d = direction_vector(params)
    s = coords @ d
    if len(s) == 0:
        return s, 0.0, 1.0
    return s, float(s.min()), max(float(s.max() - s.min()), 1e-6)


def _spatial_palette_pos(s: np.ndarray, s_min: float, span: float, p: dict[str, Any],
                         t: float) -> np.ndarray:
    pos = (s - s_min) / span * p["palette_span"] + p["palette_offset"]
    cyc = p.get("palette_cycle_seconds", 0.0)
    if cyc and cyc > 0:
        pos = pos + t / cyc
    return pos % 1.0


def _g_wave(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    s, s_min, span = _dir_projection(ctx.coords, p)
    phase_pos = (s - s_min) / p["wavelength"] - p["speed"] * ctx.t + p["phase"]
    wave = (0.5 + 0.5 * np.cos(2.0 * math.pi * phase_pos)) ** p["sharpness"]
    b = np.clip(p["base"] + p["amplitude"] * wave, 0.0, 1.0)
    pos = _spatial_palette_pos(s, s_min, span, p, ctx.t)
    col = sample_palette(ctx.palette, pos)
    return col * b[:, None]


def _g_wipe(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    s, s_min, span = _dir_projection(ctx.coords, p)
    q = (s - s_min) / span
    progress = (p["speed"] * ctx.t + p["phase"]) % 1.0
    width = max(p["width"], 1e-3)
    raw = np.clip((progress - q) / width, 0.0, 1.0)
    intensity = raw * raw * (3.0 - 2.0 * raw)
    b = np.clip(p["base"] + p["amplitude"] * intensity, 0.0, 1.0)
    pos = _spatial_palette_pos(s, s_min, span, p, ctx.t)
    return sample_palette(ctx.palette, pos) * b[:, None]


def _g_chase(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    s, s_min, span = _dir_projection(ctx.coords, p)
    q = (s - s_min) / span
    cells = p["count"]
    cell_pos = (q * cells - p["speed"] * cells * ctx.t) % 1.0
    duty = max(p["duty"], 0.02)
    pulse = np.where(cell_pos < duty, 0.5 - 0.5 * np.cos(2.0 * math.pi * cell_pos / duty), 0.0)
    b = np.clip(p["base"] + p["amplitude"] * pulse, 0.0, 1.0)
    pos = _spatial_palette_pos(s, s_min, span, p, ctx.t)
    return sample_palette(ctx.palette, pos) * b[:, None]


def _g_radial_pulse(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    origin = np.asarray(p["origin"], dtype=float)
    dist = np.linalg.norm(ctx.coords - origin, axis=1)
    d_min = float(dist.min())
    span = max(float(dist.max() - d_min), 1e-6)
    phase_pos = (dist - d_min) / p["wavelength"] - p["speed"] * ctx.t + p["phase"]
    ring = (0.5 + 0.5 * np.cos(2.0 * math.pi * phase_pos)) ** p["sharpness"]
    b = np.clip(p["base"] + p["amplitude"] * ring, 0.0, 1.0)
    pos = (dist - d_min) / span * p["palette_span"] + p["palette_offset"]
    cyc = p.get("palette_cycle_seconds", 0.0)
    if cyc and cyc > 0:
        pos = pos + ctx.t / cyc
    return sample_palette(ctx.palette, pos % 1.0) * b[:, None]


def _g_breathe(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    wave = 0.5 - 0.5 * math.cos(2.0 * math.pi * (ctx.t / p["period"] + p["phase"]))
    level = float(p["min_brightness"] + (p["max_brightness"] - p["min_brightness"]) * wave)
    axis = p["axis"]
    if axis == "x":
        q = ctx.coords[:, 0]
    elif axis == "y":
        q = ctx.coords[:, 1]
    elif axis == "z":
        q = ctx.coords[:, 2]
    elif axis == "diag":
        q = ctx.coords.sum(axis=1) / 3.0
    else:
        q = np.zeros(n)
    pos = (p["palette_offset"] + q * p["palette_span"]) % 1.0
    cyc = p.get("palette_cycle_seconds", 0.0)
    if cyc and cyc > 0:
        pos = (pos + ctx.t / cyc) % 1.0
    return sample_palette(ctx.palette, pos) * np.full(n, level)[:, None]


def _g_plasma(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    x, y, z = ctx.coords.T
    s, t, o = p["scale"], ctx.t * p["speed"], p["offset"]
    v = (
        np.sin(2.0 * math.pi * (x * s + t + o))
        + np.sin(2.0 * math.pi * (y * s * 1.3 - t * 0.7 + o * 1.7))
        + np.sin(2.0 * math.pi * (z * s * 0.8 + t * 0.4 + o * 0.3))
        + np.sin(2.0 * math.pi * ((x + y + z) * s * 0.6 + t * 1.1))
    )
    v = (v + 4.0) / 8.0
    v = np.clip(0.5 + (v - 0.5) * p["contrast"], 0.0, 1.0)
    return sample_palette(ctx.palette, v)


def _g_ocean(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    x, y, z = ctx.coords.T
    s, t = p["scale"], ctx.t * p["speed"]
    v = (
        0.5
        + 0.25 * np.sin(2.0 * math.pi * (s * (x * 0.8 + z * 0.6) + t))
        + 0.15 * np.sin(2.0 * math.pi * (s * 1.7 * (x * 0.3 - z * 0.9) + t * 1.6))
        + 0.10 * np.sin(2.0 * math.pi * (s * 2.6 * (x + y * 0.2) - t * 2.3))
    )
    noise = value_noise(
        np.stack([x * s * 2.0, y * s * 2.0 - t * 2.0, z * s * 2.0], axis=1), int(p["seed"])
    )
    v = v + (noise - 0.5) * p["churn"] * 0.6 + (y - 0.5) * 0.12
    v = np.clip(v, 0.0, 1.0)
    col = sample_palette(ctx.palette, v)
    foam = p["foam"]
    if foam > 0:
        edge_lo = 1.0 - foam * 0.35 - 0.04
        edge_hi = 1.0 - foam * 0.35 + 0.06
        raw = np.clip((v - edge_lo) / max(edge_hi - edge_lo, 1e-6), 0.0, 1.0)
        mask = raw * raw * (3.0 - 2.0 * raw) * 0.85
        col = col + (np.array([0.92, 0.97, 1.0]) - col) * mask[:, None]
    return np.clip(col, 0.0, 1.0)


def _g_fire(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    x, y, z = ctx.coords.T
    s, t = p["scale"], ctx.t * p["speed"]
    n1 = value_noise(
        np.stack([x * s * 1.6, z * s * 1.6, y * s * 1.6 - t * 3.0], axis=1), int(p["seed"])
    )
    n2 = value_noise(
        np.stack([x * s * 3.2 + 5.1, z * s * 3.2, y * s * 3.2 - t * 5.0], axis=1), int(p["seed"]) + 7
    )
    # Fire burns from the bottom (low y) upward.
    base = (1.28 - 1.32 * y) * p["intensity"]
    turb = (n1 - 0.5) * 0.9 + (n2 - 0.5) * 0.45
    heat = base + turb * (0.45 + 0.55 * (1.0 - y)) * p["turbulence"]
    return sample_palette(ctx.palette, np.clip(heat, 0.0, 1.0))


def _g_lightning(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    x, y, z = ctx.coords.T
    rate = p["rate"]
    decay = p["decay"]
    seed = int(p["seed"])
    radius = max(p["radius"], 1e-3)
    brightness = np.full(n, p["base"], dtype=float)
    k = int(math.floor(ctx.t * rate))
    lookback = int(math.ceil(decay * 6.0 * rate)) + 2
    for j in range(k - lookback, k + 1):
        start = (j + _hash01(seed, j, 1)) / rate
        dt = ctx.t - start
        if dt < 0 or dt > decay * 6.0:
            continue
        amp = 0.45 + 0.55 * _hash01(seed, j, 2)
        hx = _hash01(seed, j, 3)
        hz = _hash01(seed, j, 4)
        # occasional secondary restrike
        flicker = 0.65 + 0.35 * math.cos(dt * 55.0 + _hash01(seed, j, 5) * 6.28)
        env = amp * math.exp(-dt / decay) * flicker
        d2 = (x - hx) ** 2 + (z - hz) ** 2 + ((y - 0.75) * 0.45) ** 2
        bolt = np.exp(-d2 / (2.0 * radius * radius)) + 0.35 * np.exp(-d2 / (2.0 * (radius * 2.6) ** 2))
        brightness += env * bolt * p["amplitude"]
    brightness = np.clip(brightness, 0.0, 1.0)
    return sample_palette(ctx.palette, brightness)


def _g_rotate(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    c = np.asarray(p["center"], dtype=float)
    rel = ctx.coords - c
    axis = p["axis"]
    if axis == "y":
        a = np.arctan2(rel[:, 2], rel[:, 0])
    elif axis == "x":
        a = np.arctan2(rel[:, 2], rel[:, 1])
    else:
        a = np.arctan2(rel[:, 1], rel[:, 0])
    ang = a / (2.0 * math.pi) + 0.5  # 0..1
    beams = p["count"]
    phase = ang * beams - p["speed"] * beams * ctx.t
    beam = (0.5 + 0.5 * np.cos(2.0 * math.pi * phase)) ** p["sharpness"]
    # `width` shapes the beam: 1.0 keeps the whole profile, smaller values keep only the core.
    beam = np.clip((beam - (1.0 - p["width"])) / max(p["width"], 1e-3), 0.0, 1.0)
    beam = beam * beam * (3.0 - 2.0 * beam)
    b = np.clip(p["base"] + p["amplitude"] * beam, 0.0, 1.0)
    pos = (ang * p["palette_span"] + p["palette_offset"]) % 1.0
    return sample_palette(ctx.palette, pos) * b[:, None]


def _g_noise(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    pts = ctx.coords.copy()
    pts[:, 1] = pts[:, 1] - ctx.t * p["speed"]
    pts[:, 0] = pts[:, 0] + ctx.t * p["speed"] * 0.37
    v = fbm(pts + p["offset"], int(p["seed"]), int(p["octaves"]), p["scale"])
    return sample_palette(ctx.palette, np.clip(v, 0.0, 1.0))


def _g_sparkle(ctx: Ctx) -> np.ndarray:
    """Twinkling points seeded per coordinate cell; deterministic in time."""
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    cell = np.floor(ctx.coords * p["density"]).astype(np.int64)
    cell_hash = _lattice_hash(cell[:, 0], cell[:, 1], cell[:, 2], int(p["seed"]))
    rate = p["rate"]
    local = cell_hash * 97.0
    phase = (ctx.t * rate * (0.6 + 0.8 * cell_hash) + local) % 1.0
    tw = np.clip(1.0 - np.abs(phase - 0.5) * 2.0, 0.0, 1.0) ** p["sharpness"]
    active = _lattice_hash(cell[:, 0], cell[:, 1], cell[:, 2], int(p["seed"]) + 13) < p["density_ratio"]
    b = np.clip(p["base"] + p["amplitude"] * tw * active, 0.0, 1.0)
    pos = (cell_hash * p["palette_span"] + p["palette_offset"]) % 1.0
    return sample_palette(ctx.palette, pos) * b[:, None]


# --------------------------------------------------------------------------- registry

GENERATORS: dict[str, Generator] = {}


def _register(gen: Generator) -> None:
    GENERATORS[gen.type] = gen


_register(Generator(
    "solid", "Solid Color", "Fill the target with one constant color.",
    [P_color("color", "Color", "#ffffff")],
    _g_solid,
))
_register(Generator(
    "palette_cycle", "Palette Cycle", "Slowly cycle a palette over time (optionally across space).",
    [
        P_number("cycle_seconds", "Cycle duration", 30.0, 1.0, 600.0, 1.0, "s"),
        P_select("axis", "Spatial axis", "none", [
            {"value": "none", "label": "Time only"},
            {"value": "x", "label": "X (left → right)"},
            {"value": "y", "label": "Y (bottom → top)"},
            {"value": "z", "label": "Z (front → back)"},
            {"value": "diag", "label": "Diagonal"},
        ]),
        P_number("span", "Spatial span", 1.0, -4.0, 4.0, 0.1, "cycles"),
        P_number("offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
    ],
    _g_palette_cycle, palette_default="rainbow",
))
_register(Generator(
    "hsv_cycle", "HSV Color Cycle", "Rotate hue continuously with optional spatial hue shift.",
    [
        P_number("hue_start", "Hue start", 0.0, 0.0, 1.0, 0.01),
        P_number("hue_speed", "Hue speed", 0.05, -2.0, 2.0, 0.01, "cycles/s"),
        P_number("hue_span", "Spatial hue shift", 0.0, -4.0, 4.0, 0.1, "cycles"),
        P_select("axis", "Spatial axis", "x", [
            {"value": "none", "label": "Time only"},
            {"value": "x", "label": "X"}, {"value": "y", "label": "Y"},
            {"value": "z", "label": "Z"}, {"value": "diag", "label": "Diagonal"},
        ]),
        P_number("saturation", "Saturation", 1.0, 0.0, 1.0, 0.01),
        P_number("value", "Value", 1.0, 0.0, 1.0, 0.01),
    ],
    _g_hsv_cycle,
))
_register(Generator(
    "gradient", "Spatial Gradient", "Map a palette linearly across the target's coordinates.",
    [
        P_select("axis", "Axis", "x", [
            {"value": "x", "label": "X (left → right)"},
            {"value": "y", "label": "Y (bottom → top)"},
            {"value": "z", "label": "Z (front → back)"},
            {"value": "diag", "label": "Diagonal"},
            {"value": "radial", "label": "Radial from center"},
        ]),
        P_bool("reverse", "Reverse", False),
        P_vec3("center", "Radial center", [0.5, 0.5, 0.5]),
    ],
    _g_gradient, palette_default="sunset",
))
_COMMON_WAVE = [
    P_select("direction", "Direction", "down", DIRECTION_OPTIONS),
    P_vec3("custom_dir", "Custom direction vector", [0.0, -1.0, 0.0]),
    P_number("phase", "Phase", 0.0, 0.0, 1.0, 0.01, "cycles"),
    P_number("base", "Base brightness", 0.02, 0.0, 1.0, 0.01),
    P_number("amplitude", "Amplitude", 0.98, 0.0, 1.0, 0.01),
    P_number("palette_span", "Palette span", 0.5, -4.0, 4.0, 0.1),
    P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
    P_number("palette_cycle_seconds", "Palette cycle (0=off)", 0.0, 0.0, 600.0, 1.0, "s"),
]
_register(Generator(
    "wave", "Directional Wave", "Soft spatial wave travelling along a direction (world/group/fixture).",
    [
        P_number("wavelength", "Wavelength", 0.75, 0.05, 4.0, 0.01, "norm"),
        P_number("speed", "Speed", 0.15, 0.0, 5.0, 0.01, "cycles/s"),
        P_number("sharpness", "Sharpness", 1.0, 0.1, 8.0, 0.1),
    ] + _COMMON_WAVE,
    _g_wave, palette_default="aurora",
    keyframe_params=("phase", "speed", "wavelength", "amplitude", "base"),
))
_register(Generator(
    "wipe", "Directional Wipe", "Fill progressing from the upstream edge along a direction.",
    [
        P_number("speed", "Sweep speed", 0.15, 0.0, 5.0, 0.01, "sweeps/s"),
        P_number("width", "Edge softness", 0.15, 0.005, 1.0, 0.005),
    ] + _COMMON_WAVE,
    _g_wipe, palette_default="rainbow",
    keyframe_params=("phase", "speed", "width", "amplitude", "base"),
))
_register(Generator(
    "chase", "Chase", "Repeating smooth pulses travelling along a direction.",
    [
        P_number("speed", "Speed", 0.5, 0.0, 10.0, 0.05, "cells/s"),
        P_int("count", "Cells across target", 4, 1, 100),
        P_number("duty", "Duty", 0.35, 0.02, 1.0, 0.01),
    ] + _COMMON_WAVE,
    _g_chase, palette_default="warm_white",
    keyframe_params=("phase", "speed", "duty", "amplitude", "base"),
))
_register(Generator(
    "radial_pulse", "Radial Pulse", "Rings expanding from an origin point in normalized coordinates.",
    [
        P_vec3("origin", "Origin", [0.5, 0.5, 0.5]),
        P_number("wavelength", "Ring spacing", 0.35, 0.02, 4.0, 0.01, "norm"),
        P_number("speed", "Speed", 0.25, 0.0, 5.0, 0.01, "cycles/s"),
        P_number("sharpness", "Sharpness", 1.0, 0.1, 8.0, 0.1),
        P_number("phase", "Phase", 0.0, 0.0, 1.0, 0.01, "cycles"),
        P_number("base", "Base brightness", 0.0, 0.0, 1.0, 0.01),
        P_number("amplitude", "Amplitude", 1.0, 0.0, 1.0, 0.01),
        P_number("palette_span", "Palette span", 1.0, -4.0, 4.0, 0.1),
        P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
        P_number("palette_cycle_seconds", "Palette cycle (0=off)", 0.0, 0.0, 600.0, 1.0, "s"),
    ],
    _g_radial_pulse, palette_default="aurora",
    keyframe_params=("phase", "speed", "wavelength", "amplitude", "base"),
))
_register(Generator(
    "breathe", "Breathe", "Smooth global brightness modulation (optional spatial palette).",
    [
        P_number("period", "Period", 4.0, 0.5, 120.0, 0.1, "s"),
        P_number("min_brightness", "Minimum", 0.05, 0.0, 1.0, 0.01),
        P_number("max_brightness", "Maximum", 1.0, 0.0, 1.0, 0.01),
        P_number("phase", "Phase", 0.0, 0.0, 1.0, 0.01, "cycles"),
        P_select("axis", "Spatial axis", "none", [
            {"value": "none", "label": "Uniform"},
            {"value": "x", "label": "X"}, {"value": "y", "label": "Y"},
            {"value": "z", "label": "Z"}, {"value": "diag", "label": "Diagonal"},
        ]),
        P_number("palette_span", "Palette span", 0.0, -4.0, 4.0, 0.1),
        P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
        P_number("palette_cycle_seconds", "Palette cycle (0=off)", 0.0, 0.0, 600.0, 1.0, "s"),
    ],
    _g_breathe, palette_default="white",
    keyframe_params=("period", "min_brightness", "max_brightness", "phase"),
))
_register(Generator(
    "plasma", "Plasma", "Interfering sine fields in 3D with animated palette.",
    [
        P_number("scale", "Scale", 1.5, 0.1, 10.0, 0.1),
        P_number("speed", "Speed", 0.2, 0.0, 5.0, 0.01),
        P_number("offset", "Offset", 0.0, 0.0, 1.0, 0.01),
        P_number("contrast", "Contrast", 1.2, 0.2, 4.0, 0.05),
    ],
    _g_plasma, palette_default="aurora",
))
_register(Generator(
    "ocean", "Ocean Water", "Layered swells, churn noise and foam highlights.",
    [
        P_number("scale", "Scale", 2.5, 0.2, 12.0, 0.1),
        P_number("speed", "Speed", 0.15, 0.0, 2.0, 0.01),
        P_number("foam", "Foam", 0.3, 0.0, 1.0, 0.01),
        P_number("churn", "Churn", 1.0, 0.0, 3.0, 0.05),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_ocean, palette_default="ocean",
))
_register(Generator(
    "fire", "Fire", "Procedural flame heat noise mapped through a fire palette.",
    [
        P_number("scale", "Scale", 2.2, 0.2, 12.0, 0.1),
        P_number("speed", "Speed", 0.8, 0.0, 5.0, 0.05),
        P_number("intensity", "Intensity", 1.0, 0.1, 2.0, 0.05),
        P_number("turbulence", "Turbulence", 1.0, 0.0, 2.0, 0.05),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_fire, palette_default="fire",
))
_register(Generator(
    "lightning", "Lightning", "Seeded deterministic flashes with decaying spatial glow.",
    [
        P_number("rate", "Flash rate", 0.4, 0.02, 5.0, 0.02, "flashes/s"),
        P_number("decay", "Decay", 0.12, 0.02, 1.0, 0.01, "s"),
        P_number("radius", "Glow radius", 0.28, 0.01, 1.5, 0.01),
        P_number("base", "Base brightness", 0.02, 0.0, 1.0, 0.01),
        P_number("amplitude", "Amplitude", 1.0, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 999999),
    ],
    _g_lightning, palette_default="storm",
))
_register(Generator(
    "rotate", "Rotating Beams", "Radial beams spinning around an axis.",
    [
        P_select("axis", "Axis", "y", [
            {"value": "y", "label": "Y (vertical axis)"},
            {"value": "x", "label": "X"}, {"value": "z", "label": "Z"},
        ]),
        P_int("count", "Beam count", 3, 1, 24),
        P_number("speed", "Speed", -0.2, -5.0, 5.0, 0.01, "rev/s"),
        P_number("width", "Beam width", 0.5, 0.01, 1.0, 0.01),
        P_number("sharpness", "Sharpness", 1.5, 0.1, 8.0, 0.1),
        P_vec3("center", "Center", [0.5, 0.5, 0.5]),
        P_number("base", "Base brightness", 0.0, 0.0, 1.0, 0.01),
        P_number("amplitude", "Amplitude", 1.0, 0.0, 1.0, 0.01),
        P_number("palette_span", "Palette span", 1.0, -4.0, 4.0, 0.1),
        P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
    ],
    _g_rotate, palette_default="sunset",
))
_register(Generator(
    "noise", "Drifting Noise", "Fractal value noise clouds drifting through the space.",
    [
        P_number("scale", "Scale", 2.0, 0.1, 12.0, 0.1),
        P_number("speed", "Drift speed", 0.1, -3.0, 3.0, 0.01),
        P_int("octaves", "Octaves", 3, 1, 5),
        P_vec3("offset", "Offset", [0.0, 0.0, 0.0]),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_noise, palette_default="forest",
))
_register(Generator(
    "sparkle", "Sparkle", "Twinkling points in a seeded density grid.",
    [
        P_number("density", "Grid density", 12.0, 1.0, 120.0, 1.0),
        P_number("density_ratio", "Active fraction", 0.35, 0.0, 1.0, 0.01),
        P_number("rate", "Twinkle rate", 0.8, 0.05, 10.0, 0.05, "Hz"),
        P_number("sharpness", "Sharpness", 2.0, 0.2, 8.0, 0.1),
        P_number("base", "Base brightness", 0.02, 0.0, 1.0, 0.01),
        P_number("amplitude", "Amplitude", 0.98, 0.0, 1.0, 0.01),
        P_number("palette_span", "Palette span", 0.0, -4.0, 4.0, 0.1),
        P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_sparkle, palette_default="white",
))

# Fix palette defaults referencing non-existent names.
GENERATORS["radial_pulse"].palette_default = "aurora"

BLEND_MODES = [
    {"value": "normal", "label": "Normal (replace)"},
    {"value": "add", "label": "Add"},
    {"value": "multiply", "label": "Multiply"},
    {"value": "screen", "label": "Screen"},
    {"value": "mix", "label": "Mix 50%"},
]


# --------------------------------------------------------------------------- validation


def _coerce_param(spec: dict[str, Any], value: Any, name: str) -> Any:
    t = spec["type"]
    if t in ("number", "int"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(f"parameter {name} must be a number")
        v = float(value)
        if not math.isfinite(v):
            raise ValidationError(f"parameter {name} must be finite")
        if v < spec["min"] - 1e-9 or v > spec["max"] + 1e-9:
            raise ValidationError(f"parameter {name} must be between {spec['min']} and {spec['max']}")
        return int(round(v)) if t == "int" else v
    if t == "bool":
        if not isinstance(value, bool):
            raise ValidationError(f"parameter {name} must be true or false")
        return value
    if t == "select":
        allowed = [o["value"] for o in spec["options"]]
        if value not in allowed:
            raise ValidationError(f"parameter {name} must be one of {allowed}")
        return value
    if t == "color":
        if not isinstance(value, str) or len(value) != 7 or not value.startswith("#"):
            raise ValidationError(f"parameter {name} must be a #rrggbb color")
        try:
            int(value[1:], 16)
        except ValueError as exc:
            raise ValidationError(f"parameter {name} must be a #rrggbb color") from exc
        return value.lower()
    if t == "vec3":
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValidationError(f"parameter {name} must be [x, y, z]")
        out = []
        for c in value:
            if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(float(c)):
                raise ValidationError(f"parameter {name} must contain finite numbers")
            out.append(float(c))
        return out
    if t == "palette":
        if not isinstance(value, str):
            raise ValidationError(f"parameter {name} must be a palette name")
        return value
    raise ValidationError(f"unsupported parameter type for {name}")


def validate_params(gen_type: str, params: dict[str, Any] | None) -> dict[str, Any]:
    """Fill defaults for a generator and validate bounds/types. Unknown keys rejected."""
    if gen_type not in GENERATORS:
        raise ValidationError(f"unknown generator type {gen_type!r}")
    gen = GENERATORS[gen_type]
    specs = {s["name"]: s for s in gen.params}
    params = params or {}
    if not isinstance(params, dict):
        raise ValidationError("layer params must be an object")
    unknown = set(params) - set(specs)
    if unknown:
        raise ValidationError(f"unknown parameter(s) for {gen_type}: {sorted(unknown)}")
    out: dict[str, Any] = {}
    for name, spec in specs.items():
        out[name] = _coerce_param(spec, params.get(name, spec["default"]), name)
    # Prohibited combinations
    if gen_type in ("wave", "wipe", "chase") and out.get("direction") == "custom":
        v = out.get("custom_dir")
        if not v or (abs(v[0]) + abs(v[1]) + abs(v[2])) <= 1e-9:
            raise ValidationError("custom_dir must be a non-zero vector when direction is custom")
    if gen_type in ("wave", "wipe") and out.get("direction") != "custom":
        pass
    return out


def validate_layer(layer: dict[str, Any], loop_duration: float) -> None:
    gen = GENERATORS.get(layer["type"])
    if gen is None:
        raise ValidationError(f"unknown generator type {layer['type']!r}")
    params = validate_params(layer["type"], layer.get("params", {}))
    if layer.get("palette") is not None:
        if len(layer["palette"]) == 0:
            raise ValidationError("layer palette must contain at least one color stop")
        # also validate palette type param consistency
    numeric = {s["name"] for s in gen.params if s["type"] in ("number", "int")}
    for pname, kfs in (layer.get("keyframes") or {}).items():
        if pname not in numeric:
            raise ValidationError(
                f"keyframes target {pname!r} must be a numeric parameter of {layer['type']} "
                f"({sorted(numeric)})"
            )
        if not kfs:
            raise ValidationError(f"keyframes for {pname} must not be empty")
        for kf in kfs:
            if kf["t"] > loop_duration + 1e-9:
                raise ValidationError(
                    f"keyframe time {kf['t']} exceeds effect loop_duration {loop_duration}"
                )
            # Keyframed values are bounded by the parameter range.
            spec = next(s for s in gen.params if s["name"] == pname)
            _coerce_param(spec, kf["value"], pname)
    _ = params


def validate_effect(effect: dict[str, Any]) -> dict[str, Any]:
    """Validate layer types, params, palettes and keyframes for an Effect dict."""
    loop = float(effect.get("loop_duration", 10.0))
    for i, layer in enumerate(effect.get("layers", [])):
        try:
            validate_layer(layer, loop)
        except ValidationError as exc:
            raise ValidationError(f"layer {i}: {exc}") from exc
    return effect


def generator_catalog() -> list[dict[str, Any]]:
    """Schema catalog for the GUI parameter builder."""
    out = []
    for gen in GENERATORS.values():
        out.append({
            "type": gen.type,
            "label": gen.label,
            "description": gen.description,
            "params": gen.params,
            "palette_default": gen.palette_default,
            "keyframe_params": list(gen.keyframe_params or ()),
        })
    return out


# --------------------------------------------------------------------------- keyframes & render


def eval_keyframes(kfs: list[dict[str, Any]], t: float, loop_duration: float) -> float:
    """Evaluate keyframes cyclically in [0, loop_duration) with smooth wraparound."""
    if not kfs:
        raise ValidationError("empty keyframe list")
    loop = max(float(loop_duration), 1e-6)
    tt = float(t) % loop
    ks = sorted(kfs, key=lambda k: k["t"])
    if len(ks) == 1:
        return float(ks[0]["value"])
    if tt <= ks[0]["t"]:
        prev, nxt = ks[-1], ks[0]
        prev_t, next_t = prev["t"] - loop, nxt["t"]
    elif tt >= ks[-1]["t"]:
        prev, nxt = ks[-1], ks[0]
        prev_t, next_t = prev["t"], nxt["t"] + loop
    else:
        prev, nxt = ks[0], ks[-1]
        for i in range(len(ks) - 1):
            if ks[i]["t"] <= tt <= ks[i + 1]["t"]:
                prev, nxt = ks[i], ks[i + 1]
                break
        prev_t, next_t = prev["t"], nxt["t"]
    span = next_t - prev_t
    u = 0.0 if span <= 1e-9 else (tt - prev_t) / span
    easing = prev.get("easing", "linear")
    if easing == "step":
        u = 0.0
    elif easing == "ease_in_out":
        u = u * u * (3.0 - 2.0 * u)
    return float(prev["value"] + (nxt["value"] - prev["value"]) * u)


def _blend(acc: np.ndarray, layer: np.ndarray, mode: str, opacity: float) -> np.ndarray:
    a = float(np.clip(opacity, 0.0, 1.0))
    if a <= 0.0:
        return acc
    if mode == "normal":
        return acc * (1.0 - a) + layer * a
    if mode == "add":
        return acc + layer * a
    if mode == "multiply":
        return acc * (1.0 - a + layer * a)
    if mode == "screen":
        return 1.0 - (1.0 - acc) * (1.0 - layer * a)
    if mode == "mix":
        return acc + ((acc + layer) * 0.5 - acc) * a
    raise ValidationError(f"unknown blend mode {mode!r}")


def render_effect(effect: dict[str, Any], coords: np.ndarray, t: float,
                  overrides: dict[str, dict[str, float]] | None = None) -> np.ndarray:
    """Render an effect to linear RGB (N,3) at time t for normalized coords (N,3)."""
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValidationError("coords must be Nx3")
    n = len(coords)
    acc = np.zeros((n, 3), dtype=float)
    if n == 0:
        return acc
    loop = float(effect.get("loop_duration", 10.0))
    for idx, layer in enumerate(effect.get("layers", [])):
        if not layer.get("enabled", True):
            continue
        gen = GENERATORS.get(layer["type"])
        if gen is None:
            raise ValidationError(f"unknown generator type {layer['type']!r}")
        params = validate_params(layer["type"], layer.get("params", {}))
        # Per-assignment layer parameter overrides (keyed by layer index string)
        if overrides:
            ov = overrides.get(str(idx), {})
            if ov:
                for k, v in ov.items():
                    if k not in params:
                        raise ValidationError(f"override for unknown parameter {k!r} on layer {idx}")
                    spec = next(s for s in gen.params if s["name"] == k)
                    params[k] = _coerce_param(spec, v, k)
        # keyframes
        for pname, kfs in (layer.get("keyframes") or {}).items():
            if kfs:
                params[pname] = eval_keyframes(kfs, t, loop)
        # palette
        palette = layer.get("palette")
        if palette is None:
            pname = None
            for s in gen.params:
                if s["type"] == "palette":
                    pname = s["name"]
                    break
            if pname is not None and isinstance(params.get(pname), str) and params[pname] in PALETTES:
                palette = default_palette(params[pname])
            elif gen.palette_default:
                palette = default_palette(gen.palette_default)
            else:
                palette = default_palette("white")
        if not palette:
            raise ValidationError("palette must contain at least one color stop")
        ctx = Ctx(coords=coords, t=float(t), p=params, palette=palette)
        layer_rgb = np.clip(gen.fn(ctx), 0.0, 1.0)
        acc = _blend(acc, layer_rgb, layer.get("blend_mode", "normal"), float(layer.get("opacity", 1.0)))
        acc = np.clip(acc, 0.0, 1.0)
    return acc


# --------------------------------------------------------------------------- presets


def _layer(ltype: str, palette: str | None = None, blend: str = "normal", opacity: float = 1.0,
           enabled: bool = True, **params: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"type": ltype, "params": params, "blend_mode": blend,
                           "opacity": opacity, "enabled": enabled}
    if palette is not None:
        out["palette"] = default_palette(palette)
    return out


def preset_effects() -> list[dict[str, Any]]:
    """Built-in reusable effects, seeded into a fresh database."""
    presets: list[dict[str, Any]] = [
        {
            "id": "preset-deep-ocean", "name": "Deep Ocean",
            "description": "120 s palette cycle, downward 20 s spatial wave and 15 s slow breathing. "
                           "Target any water lights, ambient fixtures or a whole room.",
            "coordinate_mode": "group", "loop_duration": 120.0,
            "layers": [
                _layer("palette_cycle", "ocean", cycle_seconds=120.0, axis="none", span=0.0, offset=0.05),
                _layer("wave", "ocean", blend="screen", opacity=0.5, direction="down",
                       wavelength=0.9, speed=0.05, phase=0.0, sharpness=1.2, base=0.0,
                       amplitude=0.9, palette_span=0.5, palette_cycle_seconds=60.0),
                _layer("breathe", "white", blend="multiply", period=15.0, min_brightness=0.5,
                       max_brightness=1.0, phase=0.0, axis="none", palette_span=0.0,
                       palette_offset=0.0, palette_cycle_seconds=0.0),
            ],
        },
        {
            "id": "preset-ocean-waves", "name": "Ocean Water",
            "description": "Procedural layered water swells with foam highlights.",
            "coordinate_mode": "group", "loop_duration": 60.0,
            "layers": [_layer("ocean", "ocean", scale=2.5, speed=0.15, foam=0.3, churn=1.0, seed=1)],
        },
        {
            "id": "preset-fireplace", "name": "Fireplace",
            "description": "Procedural fire, hotter at the bottom, flickering upward.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [_layer("fire", "fire", scale=2.2, speed=0.8, intensity=1.0, turbulence=1.0, seed=1)],
        },
        {
            "id": "preset-rainbow-flow", "name": "Rainbow Flow",
            "description": "Slow rainbow palette cycle with a diagonal spatial sweep.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [_layer("palette_cycle", "rainbow", cycle_seconds=30.0, axis="diag", span=1.0, offset=0.0)],
        },
        {
            "id": "preset-breathing-warm", "name": "Breathing Warm White",
            "description": "Gentle 4-second warm white breathing.",
            "coordinate_mode": "fixture", "loop_duration": 4.0,
            "layers": [_layer("breathe", "warm_white", period=4.0, min_brightness=0.12, max_brightness=1.0,
                              phase=0.0, axis="none", palette_span=0.0, palette_offset=0.0,
                              palette_cycle_seconds=0.0)],
        },
        {
            "id": "preset-aurora-wave", "name": "Aurora Wave",
            "description": "Directional aurora wave moving left to right with a cycling color layer.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("wave", "aurora", direction="right", wavelength=1.1, speed=0.12, phase=0.0,
                       sharpness=1.6, base=0.03, amplitude=0.97, palette_span=0.8,
                       palette_cycle_seconds=40.0),
                _layer("palette_cycle", "aurora", blend="screen", opacity=0.25, cycle_seconds=40.0,
                       axis="none", span=0.0, offset=0.2),
            ],
        },
        {
            "id": "preset-top-down-sweep", "name": "Top → Bottom Sweep",
            "description": "A soft rainbow wipe falling from ceiling to floor.",
            "coordinate_mode": "group", "loop_duration": 8.0,
            "layers": [_layer("wipe", "rainbow", direction="down", speed=0.125, width=0.25, phase=0.0,
                              base=0.0, amplitude=1.0, palette_span=1.0, palette_cycle_seconds=0.0)],
        },
        {
            "id": "preset-warm-chase", "name": "Warm Chase",
            "description": "Warm white pulses chasing left to right.",
            "coordinate_mode": "group", "loop_duration": 10.0,
            "layers": [_layer("chase", "warm_white", direction="right", speed=0.5, count=4, duty=0.35,
                              phase=0.0, base=0.01, amplitude=0.99, palette_span=0.0,
                              palette_cycle_seconds=0.0)],
        },
        {
            "id": "preset-lightning-storm", "name": "Lightning Storm",
            "description": "Seeded lightning flashes with cool decaying glow.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [_layer("lightning", "storm", rate=0.4, decay=0.12, radius=0.28, seed=1,
                              base=0.02, amplitude=1.0)],
        },
        {
            "id": "preset-plasma-dream", "name": "Plasma Dream",
            "description": "Interfering sine fields drifting through the room.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [_layer("plasma", "aurora", scale=1.5, speed=0.2, offset=0.0, contrast=1.2)],
        },
        {
            "id": "preset-radial-pulse", "name": "Radial Pulse",
            "description": "Rings expanding from the middle of the target.",
            "coordinate_mode": "group", "loop_duration": 20.0,
            "layers": [_layer("radial_pulse", "aurora", origin=[0.5, 0.5, 0.5], wavelength=0.35,
                              speed=0.25, phase=0.0, sharpness=1.0, base=0.02, amplitude=0.98,
                              palette_span=1.0, palette_offset=0.0, palette_cycle_seconds=20.0)],
        },
        {
            "id": "preset-spinning-beams", "name": "Spinning Beams",
            "description": "Colored beams rotating around the vertical axis.",
            "coordinate_mode": "group", "loop_duration": 20.0,
            "layers": [_layer("rotate", "sunset", axis="y", count=3, speed=-0.2, width=0.5, sharpness=1.5,
                              center=[0.5, 0.5, 0.5], base=0.0, amplitude=1.0, palette_span=1.0,
                              palette_offset=0.0)],
        },
        {
            "id": "preset-gradient-sunset", "name": "Sunset Gradient",
            "description": "Static spatial sunset gradient left to right.",
            "coordinate_mode": "group", "loop_duration": 10.0,
            "layers": [_layer("gradient", "sunset", axis="x", reverse=False, center=[0.5, 0.5, 0.5])],
        },
        {
            "id": "preset-hsv-cycle", "name": "HSV Sweep",
            "description": "Continuous hue rotation with a gentle spatial hue offset.",
            "coordinate_mode": "group", "loop_duration": 60.0,
            "layers": [_layer("hsv_cycle", hue_start=0.0, hue_speed=0.05, hue_span=0.5, axis="x",
                              saturation=1.0, value=1.0)],
        },
        {
            "id": "preset-starlight", "name": "Starlight",
            "description": "Cool twinkling sparkles over a deep blue base.",
            "coordinate_mode": "group", "loop_duration": 20.0,
            "layers": [
                _layer("solid", color="#061226", opacity=1.0),
                _layer("sparkle", "white", blend="add", density=14.0, density_ratio=0.3, rate=0.7,
                       sharpness=2.0, base=0.0, amplitude=0.8, palette_span=0.0, palette_offset=0.0, seed=3),
            ],
        },
        {
            "id": "preset-solid-warm", "name": "Solid Warm White",
            "description": "Static warm white fill.",
            "coordinate_mode": "fixture", "loop_duration": 10.0,
            "layers": [_layer("solid", color="#ffd9a0")],
        },
    ]
    for e in presets:
        validate_effect(e)
    return presets
