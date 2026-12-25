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
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from . import color as _color
from .audio import SILENT, AudioSnapshot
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


def _sample_stops_oklch(stops_pos: np.ndarray, stops_col: np.ndarray, pos: np.ndarray,
                        key: tuple) -> np.ndarray:
    """Perceptually interpolate linear RGB stops, caching the stop conversion in OKLCH."""
    # Look the cached array up by the hashable stops key; pass the array only to build on miss.
    lch = _oklch_stops_cached_lookup(key, stops_col)
    return _color.interpolate_oklch_cached(stops_pos, lch, stops_col, pos)


_OKLCH_CACHE: dict[tuple, np.ndarray] = {}


def _oklch_stops_cached_lookup(key: tuple, stops_col: np.ndarray) -> np.ndarray:
    lch = _OKLCH_CACHE.get(key)
    if lch is None:
        lch = _color.linear_to_oklch(stops_col)
        lch.setflags(write=False)
        if len(_OKLCH_CACHE) >= 512:
            _OKLCH_CACHE.clear()
        _OKLCH_CACHE[key] = lch
    return lch


@lru_cache(maxsize=512)
def _stops_cached(key: tuple[tuple[float, str], ...]) -> tuple[np.ndarray, np.ndarray]:
    stops = sorted(key, key=lambda s: s[0])
    pos = np.array([s[0] for s in stops], dtype=float)
    cols = np.array([hex_to_linear(s[1]) for s in stops], dtype=float)
    pos.setflags(write=False)
    cols.setflags(write=False)
    return pos, cols


def _stops(palette: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    return _stops_cached(tuple((float(s["pos"]), s["color"]) for s in palette))


def sample_palette(palette: list[dict[str, Any]], pos: np.ndarray | float) -> np.ndarray:
    """Interpolate a palette perceptually (OKLCH). Returns (N,3) linear RGB.

    Lightness and chroma are interpolated linearly and hue along the shortest arc; achromatic
    endpoints interpolate a/b in OKLab so grays stay neutral. Exact stop positions return the
    stop colour.
    """
    if not palette:
        raise ValidationError("palette must contain at least one color stop")
    pos = np.asarray(pos, dtype=float)
    key = tuple((float(s["pos"]), s["color"]) for s in palette)
    stops_pos, stops_col = _stops_cached(key)
    return _sample_stops_oklch(stops_pos, stops_col, pos, ("linear", key))


# Fraction of the cycle used to blend a palette's last color back into its first.
_CYCLE_SEAM = 0.1


@lru_cache(maxsize=512)
def _cyclic_stops_cached(key: tuple[tuple[float, str], ...]) -> tuple[np.ndarray, np.ndarray]:
    pos, cols = _stops_cached(key)
    if np.allclose(cols[0], cols[-1]):
        return pos, cols
    return np.append(pos * (1.0 - _CYCLE_SEAM), 1.0), np.vstack([cols, cols[:1]])


def sample_palette_cyclic(palette: list[dict[str, Any]], pos: np.ndarray | float) -> np.ndarray:
    """Sample a palette as a closed loop (any real ``pos``, period 1). Returns (N,3) linear RGB.

    Interpolation is perceptual (OKLCH) like :func:`sample_palette`. Palettes that already end on
    their first color are unchanged. Others blend back over the last ``_CYCLE_SEAM`` of the cycle;
    otherwise a slowly cycling room would flash at every wrap.
    """
    if not palette:
        raise ValidationError("palette must contain at least one color stop")
    pos = np.asarray(pos, dtype=float) % 1.0
    key = tuple((float(s["pos"]), s["color"]) for s in palette)
    stops_pos, stops_col = _cyclic_stops_cached(key)
    if len(stops_pos) == 1:
        return np.tile(stops_col[0], pos.shape + (1,))
    return _sample_stops_oklch(stops_pos, stops_col, pos, ("cyclic", key))


# --------------------------------------------------------------------------- tone mapping

# Highlight compression knee and a soft exponential shoulder up to 1.0. Applied after compositing
# in linear light, scaling RGB by f(max)/max so hue ratios are preserved (no hue shift to white).
HIGHLIGHT_KNEE = 0.78


def compress_highlights(rgb: np.ndarray, knee: float = HIGHLIGHT_KNEE) -> np.ndarray:
    """Hue/saturation-preserving highlight shoulder on linear RGB (..., 3).

    In-range frames (max channel <= 1) are returned untouched so exact solid colours and
    full-scale whites stay exact. When HDR layer stacking overshoots 1.0, the peak channel is
    mapped through a soft shoulder ``knee + (1 - knee) * (1 - exp(-(m - knee) / (1 - knee)))``
    and the pixel is scaled by ``f(m) / m``, preserving channel ratios (hue and saturation)
    instead of hard-clipping channels independently. Deterministic; non-finite input -> 0.
    """
    arr = np.asarray(rgb, dtype=float)
    if arr.size == 0:
        return arr
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, None)
    knee = float(knee)
    if not (0.0 < knee < 1.0):
        return np.clip(arr, 0.0, 1.0)
    m = np.max(arr, axis=-1)
    over = m > 1.0
    if not np.any(over):
        # In-range frames are untouched: solid colours and full-scale whites stay exact.
        return np.clip(arr, 0.0, 1.0)
    out = arr.copy()
    width = 1.0 - knee
    mm = np.maximum(m, knee)
    fm = knee + width * (1.0 - np.exp(-(mm - knee) / width))
    scale = np.where(m > 1e-12, fm / mm, 1.0)
    out = out * scale[..., None]
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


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
    "neon": {"name": "Neon", "stops": _p([(0.0, "#05010f"), (0.25, "#ff2bd6"), (0.5, "#7a2bff"),
                                           (0.75, "#00e5ff"), (1.0, "#f2fdff")])},
    "matrix": {"name": "Matrix", "stops": _p([(0.0, "#000a02"), (0.3, "#006b1f"), (0.65, "#00ff55"),
                                               (0.9, "#b8ffcc"), (1.0, "#ffffff")])},
    "ember": {"name": "Ember", "stops": _p([(0.0, "#050100"), (0.3, "#5a0a00"), (0.55, "#d92b00"),
                                             (0.8, "#ff8a1f"), (1.0, "#ffe9a3")])},
    "nebula": {"name": "Nebula", "stops": _p([(0.0, "#02000a"), (0.3, "#2a0a6b"), (0.55, "#b0239e"),
                                              (0.8, "#2fb8d8"), (1.0, "#ffd9f2")])},
    "ice": {"name": "Ice", "stops": _p([(0.0, "#02060f"), (0.3, "#12385f"), (0.6, "#4aa8e0"),
                                          (0.85, "#bfeaff"), (1.0, "#ffffff")])},
    "candy": {"name": "Candy", "stops": _p([(0.0, "#ff5fa2"), (0.22, "#ffb86b"), (0.45, "#fff27a"),
                                             (0.65, "#6bf0c2"), (0.85, "#7aa8ff"), (1.0, "#ff5fa2")])},
    "midnight": {"name": "Midnight", "stops": _p([(0.0, "#010208"), (0.45, "#0b1647"),
                                                   (0.8, "#3a4fa8"), (1.0, "#c9d6ff")])},
    "enchanted": {"name": "Enchanted", "stops": _p([(0.0, "#020a06"), (0.3, "#0d4a35"),
                                                     (0.6, "#2fd1a0"), (0.85, "#b49bff"),
                                                     (1.0, "#ffe6a8")])},
    "laser": {"name": "Laser", "stops": _p([(0.0, "#ff0030"), (0.2, "#00ff40"), (0.4, "#0050ff"),
                                             (0.6, "#ff00ff"), (0.75, "#00ffff"), (0.9, "#ffff00"),
                                             (1.0, "#ff0030")])},
    "party": {"name": "Party", "stops": _p([(0.0, "#ff3b3b"), (0.17, "#ffb300"), (0.33, "#ffe94d"),
                                             (0.5, "#37f26b"), (0.67, "#2bb8ff"), (0.83, "#b04dff"),
                                             (1.0, "#ff3b3b")])},
    "lava": {"name": "Lava", "stops": _p([(0.0, "#1a0000"), (0.3, "#8a0f00"), (0.55, "#ff3c00"),
                                           (0.8, "#ff9a00"), (1.0, "#fff0b0")])},
    "vu": {"name": "VU Meter", "stops": _p([(0.0, "#00c853"), (0.55, "#b2ff2e"), (0.72, "#ffe81a"),
                                             (0.88, "#ff8a00"), (1.0, "#ff1744")])},
    "spectrum": {"name": "Spectrum", "stops": _p([(0.0, "#ff2a55"), (0.2, "#ff9f1a"), (0.4, "#ffe81a"),
                                                   (0.6, "#2bff88"), (0.8, "#1ab8ff"),
                                                   (1.0, "#b04dff")])},
    "gold": {"name": "Gold", "stops": _p([(0.0, "#1a0e00"), (0.4, "#a86b00"), (0.75, "#ffc83d"),
                                          (1.0, "#fff6d6")])},
    "smoke": {"name": "Smoke", "stops": _p([(0.0, "#05060a"), (0.35, "#3a4252"), (0.7, "#97a3b8"),
                                            (1.0, "#f4f1ea")])},
    "firefly": {"name": "Firefly", "stops": _p([(0.0, "#010a04"), (0.35, "#0a3d16"), (0.62, "#4fbf2a"),
                                                 (0.82, "#c6f24a"), (1.0, "#fff7c4")])},
    "pearl": {"name": "Pearl", "stops": _p([(0.0, "#05070c"), (0.35, "#202838"), (0.68, "#8e99ab"),
                                             (0.88, "#dddcd6"), (1.0, "#fffdf4")])},
}


def default_palette(name: str) -> list[dict[str, Any]]:
    return [dict(s) for s in PALETTES[name]["stops"]]


def custom_palette_map(docs: Any) -> dict[str, list[dict[str, Any]]]:
    """id -> gradient stops for stored custom palette documents (an iterable of dicts or id->dict)."""
    from .models import palette_stops

    items = docs.values() if hasattr(docs, "values") else docs
    return {d["id"]: palette_stops(d) for d in items}


def resolve_palette(name: Any, custom: Any = None) -> list[dict[str, Any]] | None:
    """Stops for a built-in palette id or a custom palette id; ``None`` when the name is unknown.

    Built-in ids win (custom palette ids may not shadow them, which storage enforces). ``custom`` is
    the mapping from :func:`custom_palette_map`.
    """
    if not isinstance(name, str):
        return None
    if name in PALETTES:
        return default_palette(name)
    if custom and name in custom:
        return [dict(s) for s in custom[name]]
    return None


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


_U = np.uint32
_HK = (_U(374761393), _U(668265263), _U(1274126177))  # per-axis lattice multipliers
_HM = _U(0x45D9F3B)


def _low32(v: np.ndarray) -> np.ndarray:
    """Low 32 bits of integer-valued coordinates (negative values wrap)."""
    return v.astype(np.int64).astype(_U)


def _mix_u32(n: np.ndarray) -> np.ndarray:
    """Finalise 32-bit hashes to floats in 0..1. Overwrites ``n``; uint32 math wraps by design."""
    n ^= n >> _U(16)
    n *= _HM
    n ^= n >> _U(16)
    n *= _HM
    n ^= n >> _U(16)
    return n / 4294967295.0


def _seed_u32(seed: int) -> np.uint32:
    return _U((int(seed) * 2246822519) & 0xFFFFFFFF)


def _lattice_hash(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    return _mix_u32(_low32(ix) * _HK[0] + _low32(iy) * _HK[1] + _low32(iz) * _HK[2] + _seed_u32(seed))


def value_noise(points: np.ndarray, seed: int = 1) -> np.ndarray:
    """Deterministic 3D lattice value noise in 0..1 for points shape (N,3)."""
    pts = np.asarray(points, dtype=float)
    if len(pts) == 0:
        return np.zeros(0, dtype=float)
    f = np.floor(pts)
    frac = pts - f
    u = frac * frac * (3.0 - 2.0 * frac)
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    # The 8 corners share their per-axis hash terms: moving one cell adds that axis' multiplier.
    ix, iy, iz = _low32(f[:, 0]), _low32(f[:, 1]), _low32(f[:, 2])
    hx0 = ix * _HK[0] + _seed_u32(seed)
    hx1 = hx0 + _HK[0]
    hy0 = iy * _HK[1]
    hz0 = iz * _HK[2]
    planes = []
    for hz in (hz0, hz0 + _HK[2]):
        rows = []
        for hy in (hy0 + hz, hy0 + _HK[1] + hz):
            a = _mix_u32(hx0 + hy)
            b = _mix_u32(hx1 + hy)
            b -= a
            b *= ux
            b += a
            rows.append(b)
        rows[1] -= rows[0]
        rows[1] *= uy
        rows[1] += rows[0]
        planes.append(rows[1])
    planes[1] -= planes[0]
    planes[1] *= uz
    planes[1] += planes[0]
    return planes[1]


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


def P_text(name: str, label: str, default: str, max_length: int = 64) -> dict[str, Any]:
    return {"name": name, "label": label, "type": "text", "default": default, "max_length": max_length}


@dataclass
class Ctx:
    coords: np.ndarray  # (N,3) normalized, or world-normalized depending on mode
    t: float
    p: dict[str, Any]
    palette: list[dict[str, Any]]
    # Immutable audio analysis shared by every layer of a frame. Defaults to deterministic
    # silence (zero levels, no beat) so non-audio callers and tests need not supply it.
    audio: AudioSnapshot = SILENT
    # Instantaneous values of keyframed rate parameters (``p`` holds their running average, see
    # Generator.rates). Only event generators that convert phase back to seconds need these.
    now: dict[str, float] = field(default_factory=dict)
    # The media library (uploaded images / GIFs) for generators that read assets; ``None`` when the
    # caller has none, in which case only built-in assets resolve. See chromaflow.media.
    media: Any = None


# Parameters that multiply time (rates) or divide it (periods). Animating one of these must advance
# the motion by its integral: evaluating speed(t) * t directly makes the pattern lurch by speed'(t) * t,
# i.e. ever more violently the longer the engine has been running.
_RATE_NAMES = frozenset({"speed", "hue_speed", "rotation", "rate", "drift", "fall", "base_speed"})
_PERIOD_NAMES = frozenset({"period", "cycle_seconds", "palette_cycle_seconds", "fade_seconds", "step_seconds"})


@dataclass
class Generator:
    type: str
    label: str
    description: str
    params: list[dict[str, Any]]
    fn: Callable[[Ctx], np.ndarray]
    palette_default: str | None = None
    keyframe_params: tuple[str, ...] = ()
    audio: bool = False  # reacts to the audio snapshot (shown with an AUDIO badge in the GUI)
    # Parameters integrated over time when keyframed; None = every parameter in _RATE_NAMES.
    rates: tuple[str, ...] | None = None
    # Optional cross-parameter validation of the coerced parameters; raises ValidationError.
    check: Callable[[dict[str, Any]], None] | None = None

    def __post_init__(self) -> None:
        if self.rates is None:
            self.rates = tuple(s["name"] for s in self.params if s["name"] in _RATE_NAMES)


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
    return sample_palette_cyclic(ctx.palette, ctx.t / p["cycle_seconds"] + p["offset"] + s * p["span"])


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


def _palette_travel(ctx: Ctx, pos: np.ndarray) -> np.ndarray:
    """Palette color for a spatial position, optionally cycling over time (palette_cycle_seconds)."""
    cyc = ctx.p.get("palette_cycle_seconds", 0.0)
    if cyc and cyc > 0:
        return sample_palette_cyclic(ctx.palette, pos + ctx.t / cyc)
    # Static: only positions beyond the palette wrap, so a full span ends on the last color
    # instead of showing the first one on the final pixel.
    return sample_palette(ctx.palette, np.where((pos < 0.0) | (pos > 1.0), pos % 1.0, pos))


def _spatial_palette(ctx: Ctx, s: np.ndarray, s_min: float, span: float) -> np.ndarray:
    return _palette_travel(ctx, (s - s_min) / span * ctx.p["palette_span"] + ctx.p["palette_offset"])


def _g_wave(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    s, s_min, span = _dir_projection(ctx.coords, p)
    phase_pos = (s - s_min) / p["wavelength"] - p["speed"] * ctx.t + p["phase"]
    wave = (0.5 + 0.5 * np.cos(2.0 * math.pi * phase_pos)) ** p["sharpness"]
    b = np.clip(p["base"] + p["amplitude"] * wave, 0.0, 1.0)
    return _spatial_palette(ctx, s, s_min, span) * b[:, None]


def _g_wipe(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    s, s_min, span = _dir_projection(ctx.coords, p)
    q = (s - s_min) / span
    width = max(p["width"], 1e-3)
    # Travel one edge width past the end so the fill completes before the next sweep starts.
    progress = ((p["speed"] * ctx.t + p["phase"]) % 1.0) * (1.0 + width)
    raw = np.clip((progress - q) / width, 0.0, 1.0)
    intensity = raw * raw * (3.0 - 2.0 * raw)
    b = np.clip(p["base"] + p["amplitude"] * intensity, 0.0, 1.0)
    return _spatial_palette(ctx, s, s_min, span) * b[:, None]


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
    return _spatial_palette(ctx, s, s_min, span) * b[:, None]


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
    return _spatial_palette(ctx, dist, d_min, span) * b[:, None]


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
    return _palette_travel(ctx, p["palette_offset"] + q * p["palette_span"]) * level


def _g_plasma(ctx: Ctx) -> np.ndarray:
    """Domain-warped multi-octave plasma with vein detail and slow organic morphing."""
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    x, y, z = ctx.coords.T
    s = p["scale"]
    ph = p["offset"] * _TWO_PI
    tt = ctx.t * p["speed"]
    seed = 11
    # Slow drift: the flow field slides gently through the room and morphs by folding time into
    # the noise coordinates (so it never slides rigidly or lurches).
    drift = np.array([tt * 0.42, tt * 0.20, tt * 0.34])
    tm = tt * 0.85
    q = np.stack([x * s * 2.3, y * s * 2.3, z * s * 2.3], axis=1) + drift
    # Two-stage domain warp: organic folds instead of concentric sine interference.
    w1 = fbm(q * 0.9 + np.array([3.1 + tm, 0.0, tm * 0.6]), seed + 2, 2) - 0.5
    w2 = fbm(q * 0.9 + np.array([-1.7 - tm * 0.7, 2.3 + tm, -4.1]), seed + 7, 2) - 0.5
    amp = 0.55
    qq = np.stack([q[:, 0] + amp * w1, q[:, 1] + amp * w2, q[:, 2] + amp * w1], axis=1)
    # Difference-of-fbm flow: zero-mean, wide spread, several octaves of detail.
    body = fbm(qq + np.array([0.0, 0.0, tm * 0.9]), seed + 5, 3) - fbm(
        qq + np.array([17.3, 9.1 + tm * 0.4, 4.4]), seed + 17, 3)
    swirl = fbm(qq * 1.9 + np.array([2.4 + tm * 0.8, 0.0, 1.3 + tm * 0.5]), seed + 29, 2) - 0.5
    flow = body + swirl * 0.45
    # Ridge / vein detail: thin bright filaments following the flow.
    r = fbm(qq * 1.55 + np.array([7.3 + tm * 0.6, 7.3, 7.3 - tm * 0.4]), seed + 43, 2)
    veins = (1.0 - np.abs(2.0 * r - 1.0)) ** 3.0 - 0.42
    r2 = fbm(qq * 2.6 + np.array([-3.1, 5.0 - tm * 0.5, 0.4 + tm * 0.7]), seed + 61, 2)
    veins2 = (1.0 - np.abs(2.0 * r2 - 1.0)) ** 2.5 - 0.55
    # Combine, expand around mid-grey with the contrast control, then softly compress extremes.
    v = flow + 0.42 * veins + 0.16 * veins2
    v = 0.5 + v * 1.09 * p["contrast"]
    v = 0.5 + 0.5 * np.tanh((v - 0.5) * 2.3)       # smooth S-curve, no hard saturation
    v = v + 0.015 * np.sin(ph + _TWO_PI * (0.05 * tt + 0.4 * qq[:, 2]))
    v = np.clip(v, 0.0, 1.0)
    # Depth: slightly deeper tone in the lower layer of the flow for parallax-like depth.
    depth = value_noise(q * 0.55 + np.array([1.1, 0.0, tm * 0.2]), seed + 71)
    v = np.clip(v * (0.86 + 0.28 * (depth - 0.35)), 0.0, 1.0)
    pos = np.clip(0.06 + 0.88 * v, 0.0, 1.0)
    # Leave headroom below full scale so the palette's bright stops never hard-clip channels.
    return sample_palette(ctx.palette, pos) * 0.84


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
    """Irregular firelight: rising convective tongues, hot cores, dark smoke at the top."""
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    x, y, z = ctx.coords.T
    yc = np.clip(y, 0.0, 1.0)   # coordinates may lie outside 0..1 in world/group modes
    s = p["scale"]
    t = ctx.t * p["speed"]
    seed = int(p["seed"])
    turb = p["turbulence"]
    draft_amt = p["draft"]
    rise = t * 1.15
    # Irregular, non-periodic draft: incommensurate sines + noise; licks waver more with height.
    draft = (0.55 * np.sin(_TWO_PI * (0.137 * t + 0.4 * z + 0.3))
             + 0.30 * np.sin(_TWO_PI * (0.311 * t + 1.7 * x - 0.2))
             + 0.15 * np.sin(_TWO_PI * (0.577 * t + 2.3 * x + 0.9)))
    height_sway = 0.25 + 0.75 * _smooth01(yc * 1.15)
    sway = draft_amt * draft * height_sway
    # Rising advection: sample noise at a height that moves down as time advances, so structures rise.
    wx = x * s * 1.3 + 0.35 * sway * turb
    wz = z * s * 1.3 + 0.28 * seed
    wy = y * s * 1.25 - rise
    n_lo = value_noise(np.stack([wx, wz, wy], axis=1), seed + 3)
    n_hi = value_noise(np.stack([wx * 2.3 + 5.0, wz * 2.3, wy * 2.6 - rise * 0.7 + 1.3], axis=1), seed + 17)
    # Fast flicker noise at fixed positions (non-periodic, unlike a single pulse).
    flick = value_noise(np.stack([x * s * 0.9 + 0.7, z * s * 0.9 + 0.3, np.full(n, t * 2.7)], axis=1), seed + 29)
    flick2 = value_noise(np.stack([np.full(n, t * 4.3), y * s * 0.8, np.full(n, 2.1)], axis=1), seed + 41)
    # Convective tongues: noise displaces the sample upward -> elongated rising licks.
    warp_amt = turb * 0.55 * (0.3 + 0.7 * (1.0 - yc))
    u_tongue = wx + warp_amt * (n_lo - 0.5) * 2.0
    v_tongue = wy + 0.35 * turb * (n_hi - 0.5) * (0.4 + 0.6 * yc)
    body = value_noise(np.stack([u_tongue, wz + 0.4 * (n_hi - 0.5) * turb, v_tongue * 1.35], axis=1), seed + 7)
    body2 = value_noise(np.stack([u_tongue * 2.1 + 3.1, wz * 2.1, v_tongue * 2.9 + 0.5], axis=1), seed + 23)
    # Localized hot cores near the base (low-frequency seeded field).
    core_field = value_noise(
        np.stack([x * s * 0.55 + 1.3, z * s * 0.55 + 0.2, np.full(n, t * 0.45)], axis=1), seed + 51)
    cores = _smooth01((core_field - 0.38) / 0.45)
    base = (1.0 - yc) ** 1.45
    heat = base * (0.35 + 0.9 * body) * (0.55 + 0.75 * cores)
    tongue = np.maximum(body - 0.52, 0.0) * 2.4 * (1.0 - 0.65 * yc) ** 0.7
    heat = heat + warp_amt * 0.9 * tongue
    heat += 0.11 * (body2 - 0.5) * (0.3 + 0.7 * (1.0 - yc))
    # Irregular flicker from incommensurate sines plus hash noise (never a pure pulse or beat).
    flicker = (0.82 + 0.12 * np.sin(_TWO_PI * (0.53 * t + 3.1 * x))
               + 0.08 * np.sin(_TWO_PI * (0.89 * t + 1.3))
               + 0.16 * (flick - 0.5) + 0.08 * (flick2 - 0.5))
    heat = heat * flicker * p["intensity"]
    # Dark smoke at the top: a wavy ceiling leaves negative space above the flames.
    smoke_edge = 0.80 + 0.16 * (n_lo - 0.5) * (0.4 + 0.6 * turb) + 0.05 * draft_amt * draft
    top_cut = 1.0 - _smooth01((yc - (smoke_edge - 0.22)) / 0.34)
    heat = np.clip(heat * top_cut, 0.0, 1.0)
    # Warm red->orange->amber->yellow-white: stay inside the palette (fire palette by default).
    return sample_palette(ctx.palette, np.clip(0.09 + 0.86 * heat ** 0.92, 0.0, 1.0))


def _g_lightning(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    x, y, z = ctx.coords.T
    rate = p["rate"]
    rate_now = ctx.now.get("rate", rate)
    decay = p["decay"]
    seed = int(p["seed"])
    radius = max(p["radius"], 1e-3)
    brightness = np.full(n, p["base"], dtype=float)
    k = int(math.floor(ctx.t * rate))
    lookback = int(math.ceil(decay * 6.0 * rate_now)) + 2
    for j in range(k - lookback, k + 1):
        dt = (ctx.t * rate - (j + _hash01(seed, j, 1))) / rate_now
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
    return sample_palette_cyclic(ctx.palette, ang * p["palette_span"] + p["palette_offset"]) * b[:, None]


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


# --------------------------------------------------------------------------- shared helpers (v2 generators)

_AXIS_OPTIONS = [
    {"value": "y", "label": "Y (vertical)"},
    {"value": "x", "label": "X (left → right)"},
    {"value": "z", "label": "Z (front → back)"},
]
# axis -> (index along the axis, first transverse index, second transverse index)
_AXIS_INDEX = {"x": (0, 1, 2), "y": (1, 0, 2), "z": (2, 0, 1)}
_DIRECTION_PARAMS = [
    P_select("direction", "Direction", "down", DIRECTION_OPTIONS),
    P_vec3("custom_dir", "Custom direction vector", [0.0, -1.0, 0.0]),
]
_TWO_PI = 2.0 * math.pi


def _axis_split(coords: np.ndarray, axis: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, u, w = _AXIS_INDEX[axis]
    return coords[:, a], coords[:, u], coords[:, w]


def _smooth01(x: np.ndarray | float) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _gauss(d: np.ndarray, width: float) -> np.ndarray:
    """exp(-(d/width)^2): 1 at d=0, ~0.37 at |d|=width."""
    return np.exp(-np.square(d / max(float(width), 1e-6)))


def _noise3(a: np.ndarray | float, b: np.ndarray | float, c: np.ndarray | float, seed: int,
            n: int) -> np.ndarray:
    cols = [np.broadcast_to(np.asarray(v, dtype=float), (n,)) for v in (a, b, c)]
    return value_noise(np.stack(cols, axis=1), seed)


def _perp_basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(d, ref)
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-9)
    e2 = np.cross(d, e1)
    return e1, e2


def _scaled(col: np.ndarray, b: np.ndarray) -> np.ndarray:
    return col * b[:, None]


def _lanes(c: np.ndarray, count: float) -> np.ndarray:
    """Coordinate in lane units (``count`` lanes across 0..1).

    An axis without extent is snapped to the middle of its lane. Flat panels and strips normalise
    their missing axes to exactly 0.5, which for an even lane count is the dark gap between two
    lanes: without this, rain or meteors on a wall panel are nearly or completely black.
    """
    scaled = c * count
    if len(c) and float(np.ptp(c)) < 1e-9:
        return np.full(len(c), math.floor(float(scaled[0])) + 0.5)
    return scaled


def splat(coords: np.ndarray, centers: np.ndarray, sigma: float, colors: np.ndarray) -> np.ndarray:
    """Sum of gaussian blobs: (N,D) points, (K,D) centers, (K,3) colors -> (N,3)."""
    # |a-b|^2 expanded into matrix products, in cache-sized blocks: large (N,K) temporaries cost more in
    # page faults and BLAS thread hand-offs than the arithmetic itself.
    k2 = np.einsum("ij,ij->i", centers, centers)
    twice = -2.0 * centers.T
    out = np.empty((len(coords), 3))
    for i in range(0, len(coords), 512):
        block = coords[i:i + 512]
        d2 = block @ twice
        d2 += np.einsum("ij,ij->i", block, block)[:, None]
        d2 += k2
        np.maximum(d2, 0.0, out=d2)  # rounding can dip just below zero
        d2 *= -0.5 / (sigma * sigma)
        out[i:i + 512] = np.exp(d2, out=d2) @ colors
    return out


def _streak_field(coords: np.ndarray, d: np.ndarray, t: float, lanes: int, speed: float,
                  tail: float, density: float, jitter: float, seed: int) -> dict[str, np.ndarray]:
    """Seeded streaks travelling along ``d`` in a lattice of lanes.

    Returns arrays: ``sn`` normalized travel position (0..1), ``behind`` distance behind the
    streak head (negative ahead of it), ``hash`` per-lane hash, ``r2`` squared offset from the
    lane axis (lane units), ``on`` active-lane mask and ``head`` the head position.
    """
    n = len(coords)
    lo = float(np.minimum(d, 0.0).sum())
    hi = float(np.maximum(d, 0.0).sum())
    sn = (coords @ d - lo) / max(hi - lo, 1e-6)
    e1, e2 = _perp_basis(d)
    ca = _lanes(coords @ e1, lanes)
    cb = _lanes(coords @ e2, lanes)
    ia, ib = np.floor(ca), np.floor(cb)
    zero = np.zeros(n)
    h_phase = _lattice_hash(ia, ib, zero, seed)
    h_speed = _lattice_hash(ia, ib, zero, seed + 57)
    h_on = _lattice_hash(ia, ib, zero, seed + 31)
    threshold = density
    if density > 0.0 and (np.ptp(ia) == 0 or np.ptp(ib) == 0):
        # A panel or strip only crosses one row of lanes: too few for "hash < density" to be a fair
        # draw (an unlucky seed leaves them all dark), so light exactly that share of them.
        present = np.unique(h_on)
        threshold = float(present[math.ceil(density * len(present)) - 1]) + 1e-12
    cyc = (t * speed * (1.0 + jitter * (2.0 * h_speed - 1.0)) + h_phase) % 1.0
    head = cyc * (1.0 + tail)
    behind = head - sn
    fa, fb = ca - ia - 0.5, cb - ib - 0.5
    return {"sn": sn, "behind": behind, "hash": h_phase, "r2": fa * fa + fb * fb,
            "on": h_on < threshold, "head": head}


# --------------------------------------------------------------------------- generators (v2)


def _g_aurora_curtains(ctx: Ctx) -> np.ndarray:
    """Slanted northern-lights ribbons: crisp lower hem, soft upper fade, vertical ray striations."""
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    x, y, z = ctx.coords.T
    u = x * 0.86 + z * 0.48
    seed = int(p["seed"])
    count = int(p["curtains"])
    t = ctx.t * p["speed"]
    thick = p["thickness"]
    out = np.zeros((n, 3))
    for k in range(count):
        # Slow undulating horizontal drift: the fold pattern slides along u with time.
        u_d = u * p["fold"] + 0.65 * t * (1.0 + 0.17 * k) + k * 3.1
        sway = value_noise(np.stack([u_d, np.full(n, t * 0.55 + k * 1.7), np.full(n, 0.5 + k)], axis=1), seed + k)
        sway2 = value_noise(np.stack([u_d * 2.4 + 4.1, np.full(n, t * 0.8 + k), np.full(n, 2.0 + k)], axis=1),
                            seed + 13 + k)
        # Lower hem: wavy, slanted along the curtain (leaning with height via the ray shear).
        base_level = p["altitude"] + (k - (count - 1) / 2.0) * 0.075
        lower = base_level + (sway - 0.5) * p["ripple"] * 1.35 + (sway2 - 0.5) * p["ripple"] * 0.35
        dy = y - lower
        shear = 0.16 * (0.5 + 0.5 * np.sin(_TWO_PI * (0.11 * t + k * 0.27 + 0.6 * u)))
        y_frac = np.clip(dy / max(thick, 1e-3), 0.0, 1.6)
        u_s = u + shear * y_frac * 0.55 + 0.05 * (k - (count - 1) / 2.0) * y_frac
        # Ribbon body: crisp lower boundary, long soft upper fade (no flat horizontal banding).
        edge_soft = max(thick * 0.085, 0.012)
        rise = _smooth01((dy + edge_soft * 0.35) / edge_soft)
        upper = np.exp(-np.power(np.maximum(dy, 0.0) / (thick * 0.72), 2.0))
        body = rise * upper
        rim = np.exp(-np.square((dy - edge_soft * 0.9) / (edge_soft * 1.5)))  # bright hem line
        # Fine vertical ray striations: high frequency along u, stretched down the ribbon.
        ray_f = p["rays"] * 0.55
        ray_u = u_s * ray_f + k * 11.0 + 0.25 * t
        r1 = value_noise(np.stack([ray_u, np.full(n, 0.37 + k * 1.3), np.full(n, 0.0)], axis=1), seed + 50 + k)
        r2 = value_noise(np.stack([ray_u * 2.3 + 2.2, np.full(n, 1.1 + k * 0.7), np.full(n, 1.5)], axis=1),
                         seed + 71 + k)
        rays = np.clip(0.62 * r1 + 0.5 * r2, 0.0, 1.0)
        rays = 0.05 + 0.95 * (rays ** 1.75)
        # Slow brightness breathing per curtain.
        level = (0.62 + 0.38 * _hash01(seed, k, 9)) * (0.82 + 0.18 * np.sin(_TWO_PI * (0.045 * t + k * 0.31)))
        b = np.clip((body * rays * 1.55 + rim * rays * 0.55) * level, 0.0, 1.0)
        # Palette: fresh green/cyan at the hem, shifting to blue and violet up the veil.
        pos = np.clip(0.04 + 0.10 * k + 0.62 * _smooth01(dy / (thick * 0.95)), 0.0, 1.0)
        out += _scaled(sample_palette(ctx.palette, pos), b)
    # Faint upper-sky veil so the top is dark but not dead.
    sky = 0.018 * _smooth01(y * 0.9) * (0.6 + 0.4 * value_noise(
        np.stack([u * 2.0 + 0.3 * t, np.full(n, 0.5), np.full(n, t * 0.2)], axis=1), seed + 91))
    out += _scaled(sample_palette(ctx.palette, np.full(n, 0.6)), sky)
    return np.clip(out, 0.0, 1.0)


def _g_fireworks(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    x, y, z = ctx.coords.T
    rate, seed = p["rate"], int(p["seed"])
    rate_now = ctx.now.get("rate", rate)
    rise, fade, radius = p["rise"], p["fade"], p["radius"]
    life = rise + fade * 4.0
    sparks = int(p["sparks"])
    k = int(math.floor(ctx.t * rate))
    out = np.zeros((n, 3))
    for j in range(k - int(math.ceil(life * rate_now)) - 2, k + 1):
        dt = (ctx.t * rate - (j + 0.8 * _hash01(seed, j, 1))) / rate_now
        if dt < 0.0 or dt > life:
            continue
        hx = 0.15 + 0.7 * _hash01(seed, j, 3)
        hz = 0.15 + 0.7 * _hash01(seed, j, 4)
        hy = 0.5 + 0.4 * _hash01(seed, j, 6)
        hue = _hash01(seed, j, 5)
        c1 = sample_palette(ctx.palette, np.array([hue]))[0]
        c2 = sample_palette(ctx.palette, np.array([(hue + 0.3) % 1.0]))[0]
        if dt < rise:  # rocket climbing with a short trail
            frac = dt / rise
            ry = hy * frac ** 1.6
            lat2 = (x - hx) ** 2 + (z - hz) ** 2
            head = np.exp(-(lat2 + (y - ry) ** 2) / (2.0 * 0.035 ** 2))
            trail = (y <= ry) * np.exp(-np.maximum(ry - y, 0.0) / 0.12) * np.exp(-lat2 / (2.0 * 0.025 ** 2))
            glow = np.clip(head + 0.45 * trail, 0.0, 1.0) * (0.5 + 0.5 * frac)
            warm = 0.5 * c1 + 0.5 * np.array([1.0, 0.75, 0.4])
            out += _scaled(np.tile(warm, (n, 1)), glow)
            continue
        e = dt - rise
        rel = ctx.coords - np.array([hx, hy, hz])
        d = np.linalg.norm(rel, axis=1)
        front = radius * (1.0 - math.exp(-e * 3.2))
        width = 0.045 + 0.05 * e
        shell = _gauss(d - front, width)
        inner = np.where(d < front, 0.18 * (1.0 - d / max(front, 1e-6)), 0.0)
        unit = rel / np.maximum(d, 1e-6)[:, None]
        grain = value_noise(unit * (sparks * 0.5), seed + 7 * (j % 997))
        spark = _smooth01((grain - 0.35) / 0.45)
        twinkle = 1.0 - p["glitter"] * (0.5 + 0.5 * np.sin(_TWO_PI * (e * 7.0 + grain * 13.0)))
        env = math.exp(-e / fade)
        core = np.exp(-(d * d) / (2.0 * (0.12 * radius) ** 2)) * math.exp(-e * 9.0)
        b = np.clip(env * (shell * (0.3 + 0.7 * spark * twinkle) + inner * spark) + 1.2 * core, 0.0, 1.0)
        mixv = np.clip(d / max(front, 1e-6), 0.0, 1.0)[:, None]
        out += (c1 * (1.0 - mixv) + c2 * mixv) * b[:, None]
    return np.clip(out, 0.0, 1.0)


def _g_meteors(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    if len(ctx.coords) == 0:
        return np.zeros((0, 3))
    d = direction_vector(p)
    tail = p["tail"]
    sf = _streak_field(ctx.coords, d, ctx.t, int(p["lanes"]), p["speed"], tail, p["density"],
                       p["chaos"], int(p["seed"]))
    behind, h = sf["behind"], sf["hash"]
    cross = np.exp(-sf["r2"] / 0.1) * sf["on"]
    body = np.where(behind >= 0.0, np.exp(-np.maximum(behind, 0.0) / (tail * 0.33)), 0.0)
    core = _gauss(behind, 0.025 + 0.02 * tail)
    b = np.clip((body * 0.9 + core * 0.6) * cross, 0.0, 1.0)
    pos = 1.0 - 0.8 * np.clip(behind / tail, 0.0, 1.0) + 0.08 * (h - 0.5)
    return _scaled(sample_palette(ctx.palette, np.clip(pos, 0.0, 1.0)), b)


def _g_rain(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    if len(ctx.coords) == 0:
        return np.zeros((0, 3))
    d = direction_vector(p)
    tail = p["tail"]
    sf = _streak_field(ctx.coords, d, ctx.t, int(p["lanes"]), p["speed"], tail, p["density"],
                       0.12, int(p["seed"]))
    behind, sn, head = sf["behind"], sf["sn"], sf["head"]
    cross = np.exp(-sf["r2"] / 0.085) * sf["on"]
    drop = np.where(behind >= 0.0, np.exp(-np.maximum(behind, 0.0) / (tail * 0.4)), 0.0)
    tip = _gauss(behind, 0.012)
    # splash: a soft flash on the far end where a drop lands
    landed = (head >= 1.0) * np.exp(-(head - 1.0) / max(tail * 0.8, 1e-3))
    near_end = _gauss(1.0 - sn, 0.05)
    splash = p["splash"] * landed * near_end * sf["on"] * np.exp(-sf["r2"] / 0.25)
    b = np.clip((drop * 0.75 + tip * 0.5) * cross + splash * 0.9, 0.0, 1.0)
    pos = 0.35 + 0.65 * (1.0 - np.clip(behind / tail, 0.0, 1.0)) * (behind >= 0.0) + splash * 0.2
    return _scaled(sample_palette(ctx.palette, np.clip(pos, 0.0, 1.0)), b)


def _g_vortex(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    ai, ui, wi = _AXIS_INDEX[p["axis"]]
    c = np.asarray(p["center"], dtype=float)
    hgt = ctx.coords[:, ai]
    du, dw = ctx.coords[:, ui] - c[ui], ctx.coords[:, wi] - c[wi]
    r = np.hypot(du, dw)
    ang = np.arctan2(dw, du) / _TWO_PI
    arms = int(round(p["arms"]))
    big_r = 0.14 + p["funnel"] * 0.45 * np.clip(hgt, 0.0, 1.0)
    jitter = (_noise3(du * 4.0, dw * 4.0, hgt * 3.0 - ctx.t * 0.5, seed, n) - 0.5) * p["turbulence"]
    phase = arms * ang + p["twist"] * hgt - p["speed"] * ctx.t + jitter
    arm = (0.5 + 0.5 * np.cos(_TWO_PI * phase)) ** 2.2
    envelope = np.exp(-np.square(r / (big_r * 1.1)))
    core = np.exp(-np.square(r / (big_r * 0.3))) * 0.5
    debris = _noise3(du * 9.0, dw * 9.0, hgt * 6.0 - ctx.t * 1.5, seed + 3, n)
    b = np.clip(envelope * (arm * (0.55 + 0.45 * debris) + core), 0.0, 1.0)
    pos = 0.2 + 0.8 * np.clip(1.0 - r / (big_r * 1.4), 0.0, 1.0) * (0.5 + 0.5 * arm)
    return _scaled(sample_palette(ctx.palette, np.clip(pos, 0.0, 1.0)), b)


def _g_nebula(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    x, y, z = ctx.coords.T
    rx, ry = x - 0.5, y - 0.5
    r = np.hypot(rx, ry)
    a = p["swirl"] * (0.6 - r) + ctx.t * p["speed"] * 0.5
    ca, sa = np.cos(a), np.sin(a)
    sx, sy = 0.5 + rx * ca - ry * sa, 0.5 + rx * sa + ry * ca
    sc = p["scale"]
    drift = ctx.t * p["speed"]
    pts = np.stack([sx * sc + drift, sy * sc, z * sc * 0.7 + drift * 0.4], axis=1)
    q1 = fbm(pts, seed, 2)
    q2 = fbm(pts + 7.7, seed + 11, 2)
    warped = pts + p["warp"] * np.stack([q1 - 0.5, q2 - 0.5, q1 - q2], axis=1) * 2.0
    v = fbm(warped, seed + 23, 3)
    cloud = _smooth01((v - (1.0 - p["coverage"]) * 0.75) / 0.35)
    dust = fbm(pts * 1.7 + 3.3, seed + 41, 2)
    cloud = cloud * (1.0 - 0.7 * _smooth01((dust - 0.55) / 0.2))
    col = sample_palette(ctx.palette, np.clip(0.1 + 0.9 * v + 0.25 * (q1 - 0.5), 0.0, 1.0))
    out = _scaled(col, 0.08 + 0.92 * cloud * cloud ** 0.5)
    cell = np.floor(ctx.coords * 28.0).astype(np.int64)
    ch = _lattice_hash(cell[:, 0], cell[:, 1], cell[:, 2], seed + 77)
    star = (_lattice_hash(cell[:, 0], cell[:, 1], cell[:, 2], seed + 78) < p["stars"] * 0.12) * (
        0.55 + 0.45 * np.sin(_TWO_PI * (ctx.t * (0.15 + 0.4 * ch) + ch * 20.0)))
    star_col = sample_palette(ctx.palette, np.clip(0.85 + 0.15 * ch, 0.0, 1.0))
    return np.clip(out + _scaled(star_col, star * (1.0 - 0.6 * cloud)), 0.0, 1.0)


def _g_matrix_rain(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    cols, rows = int(p["columns"]), int(p["rows"])
    x, y, z = ctx.coords.T
    q = y if p["reverse"] else 1.0 - y
    cx, cz = _lanes(x, cols), _lanes(z, cols)
    ix, iz = np.floor(cx), np.floor(cz)
    h1 = _lattice_hash(ix, iz, np.zeros(n), seed)
    h2 = _lattice_hash(ix, iz, np.zeros(n), seed + 11)
    h3 = _lattice_hash(ix, iz, np.zeros(n), seed + 23)
    speed_k = p["speed"] * (0.55 + 0.9 * h2)
    tail_k = p["tail"] * (0.6 + 0.8 * h3)
    head = ((ctx.t * speed_k + h1) % 1.0) * (1.0 + tail_k)
    behind = head - q
    row = np.floor(q * rows)
    step = np.floor(ctx.t * p["flicker"] * (0.5 + h2))
    glyph = 0.3 + 0.7 * _lattice_hash(row, ix + iz * 131.0, step, seed + 5)
    in_tail = behind >= 0.0
    trail = np.where(in_tail, np.exp(-np.maximum(behind, 0.0) / (tail_k * 0.4)), 0.0)
    lead = in_tail & (behind < 1.2 / rows)
    colmask = _smooth01((0.42 - np.abs(cx - ix - 0.5)) / 0.12)
    body = trail * glyph * colmask
    tip = lead * colmask * p["head_glow"]
    out = _scaled(sample_palette(ctx.palette, np.clip(0.12 + 0.55 * trail, 0.0, 1.0)), body)
    out += _scaled(sample_palette(ctx.palette, np.ones(n)), tip)
    return np.clip(out, 0.0, 1.0)


def _g_laser_fan(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    o = np.asarray(p["origin"], dtype=float)
    ia, ib = {"xy": (0, 1), "xz": (0, 2), "zy": (2, 1)}[p["plane"]]
    ra, rb = ctx.coords[:, ia] - o[ia], ctx.coords[:, ib] - o[ib]
    theta = np.arctan2(ra, rb) / _TWO_PI  # turns, 0 = along +second axis
    dist = np.hypot(ra, rb)
    fade = 1.0 / (1.0 + 1.4 * dist)
    beams = int(p["beams"])
    width, haze = p["width"], p["haze"]
    out = np.zeros((n, 3))
    for i in range(beams):
        centre = (p["fan"] * ((i + 0.5) / beams - 0.5)
                  + p["sweep"] * math.sin(_TWO_PI * (p["speed"] * ctx.t + i / beams)))
        delta = (theta - centre + 0.5) % 1.0 - 0.5
        b = _gauss(delta, width) + 0.35 * haze * _gauss(delta, width * 7.0)
        col = sample_palette(ctx.palette, np.array([(i + 0.5) / beams]))[0]
        out += _scaled(np.tile(col, (n, 1)), b * fade)
    return np.clip(out, 0.0, 1.0)


def _g_embers(ctx: Ctx) -> np.ndarray:
    """Independent rising embers: hashed lifecycles, buoyant drift, varied sizes and sparks."""
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    x, y, z = ctx.coords.T
    out = np.zeros((n, 3))
    height = np.clip(y, 0.0, 1.0)
    zero = np.zeros(n)

    def layer(dens_mul: float, spd_mul: float, size_mul: float, amt_mul: float, s0: int) -> np.ndarray:
        # Denser internal grid -> many independent particles rather than visible cells/rows.
        dens = max(p["density"] * 2.4 * dens_mul, 2.0)
        cx = _lanes(x, dens)
        cz = _lanes(z, dens)
        ci_x = np.floor(cx).astype(np.int64)
        ci_z = np.floor(cz).astype(np.int64)
        fxx = cx - ci_x
        fzz = cz - ci_z
        h1 = _lattice_hash(ci_x, ci_z, zero, s0 + 1)
        h2 = _lattice_hash(ci_x, ci_z, zero, s0 + 2)
        h3 = _lattice_hash(ci_x, ci_z, zero, s0 + 3)
        h4 = _lattice_hash(ci_x, ci_z, zero, s0 + 4)
        h5 = _lattice_hash(ci_x, ci_z, zero, s0 + 5)
        h6 = _lattice_hash(ci_x, ci_z, zero, s0 + 6)
        h7 = _lattice_hash(ci_x, ci_z, zero, s0 + 7)
        # Per-particle speed and phase: independent lifecycles, not locked rows.
        speed_i = p["speed"] * spd_mul * (0.45 + 1.1 * h1)
        phase = h2 + ctx.t * speed_i * 0.40
        u = phase % 1.0                      # 0 = birth below, 1 = death above
        # Buoyant rise with lateral drift and sway turbulence (sweeps across the lane so thin
        # strips and single-column fixtures still see every particle pass by).
        drift_x = (h3 - 0.5) * 0.8
        drift_z = (h4 - 0.5) * 0.7
        pos_x = 0.5 + 0.12 * (2.0 * h5 - 1.0) + drift_x * (u - 0.5) * 0.42
        pos_z = 0.5 + 0.12 * (2.0 * h6 - 1.0) + drift_z * (u - 0.5) * 0.42
        sway_amp = p["sway"] * 0.16 * (0.5 + 0.9 * h7)
        pos_x = pos_x + sway_amp * np.sin(_TWO_PI * (ctx.t * (0.14 + 0.3 * h3) + h2 * 5.3 + u * 1.7))
        pos_z = pos_z + sway_amp * np.cos(_TWO_PI * (ctx.t * (0.11 + 0.25 * h4) + h1 * 4.1 + u * 1.4))
        # Distances in normalised units (cell fractions divided by density).
        dx = (fxx - pos_x) / dens
        dz = (fzz - pos_z) / dens
        ship_y = u * 1.16 - 0.08             # rises from below the bottom edge to above the top
        dy = y - ship_y
        size_i = p["size"] * size_mul * (0.5 + 0.95 * h6)
        sigma = np.maximum(size_i * 0.15, 0.004)
        d2 = (dx * dx + dz * dz) / (sigma * sigma) + (dy * dy) / (sigma * 1.45) ** 2
        glow = np.exp(-0.5 * d2)
        # Fade in at the bottom, fade out at the top: no popping at the edges. ``amount`` gives
        # each particle a share of its cycle it is visible for, so every particle (including the
        # one in the single lane of a thin strip) appears in turn instead of an unlucky hash
        # leaving a whole column dark.
        env = _smooth01(u / 0.10) * _smooth01((1.0 - u) / 0.30)
        start = h3 * 0.75
        span = max(p["amount"] * amt_mul, 1e-3)
        duty = _smooth01((u - start) / 0.06) * _smooth01((start + span - u) / 0.08)
        flicker = 1.0 - p["flicker"] * (0.5 + 0.5 * np.sin(_TWO_PI * (ctx.t * (1.2 + 2.6 * h7) + h1 * 9.0)))
        spark = np.where(h4 > 0.88, 1.8, 1.0) * (0.65 + 0.55 * h5)   # occasional brighter sparks
        b = np.clip(glow * flicker * spark * env * duty * 1.5, 0.0, 1.0)
        heat = np.clip(0.94 - 0.72 * u + 0.07 * flicker, 0.0, 1.0)   # cool yellow-white -> red
        return _scaled(sample_palette(ctx.palette, heat), b)

    # Two depths: large near embers and smaller, slower far embers (different densities, sizes
    # and speeds) keep the layout lively without paying for a third palette evaluation.
    out += layer(0.95, 1.0, 1.0, 1.0, seed)
    out += layer(0.55, 0.72, 1.55, 0.8, seed + 101)
    # Warm base glow at the bottom, fading up into the dark room. A single-emitter fixture
    # samples one coordinate, so the glow is boosted a little to read as a warm ember flicker
    # rather than going dark.
    if p["glow"] > 0:
        boost = 4.5 if n == 1 else 1.0
        haze = boost * p["glow"] * (0.12 + 0.88 * (1.0 - height) ** 2.6) * (
            0.55 + 0.45 * value_noise(
                np.stack([x * 3.0, z * 3.0, np.full(n, ctx.t * 0.5)], axis=1), seed + 9))
        out += _scaled(sample_palette(ctx.palette, np.full(n, 0.64)), haze * 0.42)
    return np.clip(out, 0.0, 1.0)


def _g_kaleidoscope(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    ai, ui, wi = _AXIS_INDEX[p["axis"]]
    c = np.asarray(p["center"], dtype=float)
    du, dw = ctx.coords[:, ui] - c[ui], ctx.coords[:, wi] - c[wi]
    r = np.hypot(du, dw)
    seg = int(p["segments"])
    wedge = 1.0 / seg
    ang = np.arctan2(dw, du) / _TWO_PI + p["rotation"] * ctx.t
    f = (ang % wedge) / wedge
    phi = np.abs(2.0 * f - 1.0) * 0.5 * wedge * _TWO_PI  # mirrored fold into one wedge
    px, py = r * np.cos(phi), r * np.sin(phi)
    s, tt = p["scale"], ctx.t * p["speed"]
    hgt = ctx.coords[:, ai]
    v = (np.sin(_TWO_PI * (px * s + tt)) + np.sin(_TWO_PI * (py * s * 1.3 - tt * 0.8))
         + np.sin(_TWO_PI * ((px + py) * s * 0.7 + tt * 0.5))
         + 2.0 * (_noise3(px * s * 2.0, py * s * 2.0, tt * 0.6 + hgt * 0.5, int(p["seed"]), n) - 0.5))
    v = np.clip(v / 6.0 + 0.5, 0.0, 1.0)
    v = np.clip(0.5 + (v - 0.5) * p["contrast"], 0.0, 1.0)
    return _scaled(sample_palette(ctx.palette, v), 0.25 + 0.75 * v)


def _g_helix(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    along, u, _w = _axis_split(ctx.coords, p["axis"])
    strands = int(p["strands"])
    radius, thick = p["radius"], p["thickness"]
    phase = p["turns"] * along - p["speed"] * ctx.t
    out = np.zeros((n, 3))
    for k in range(strands):
        th = _TWO_PI * (phase + k / strands)
        pu = 0.5 + radius * np.cos(th)
        depth = np.sin(th)
        dist = u - pu
        b = _gauss(dist, thick) + p["glow"] * 0.4 * _gauss(dist, thick * 3.5)
        b = b * (0.6 + 0.4 * depth)
        pos = np.clip(0.25 + 0.5 * k / strands + 0.3 * along + 0.1 * depth, 0.0, 1.0)
        out += _scaled(sample_palette(ctx.palette, pos), np.clip(b, 0.0, 1.0))
    rungs = int(p["rungs"])
    if rungs > 0:
        cell = np.floor(along * rungs)
        centre_along = (cell + 0.5) / rungs
        th_r = _TWO_PI * (p["turns"] * centre_along - p["speed"] * ctx.t)
        span = radius * np.abs(np.cos(th_r))
        frac = along * rungs - cell - 0.5
        line = _gauss(frac, float(np.clip(thick * rungs * 0.35, 0.06, 0.4)))
        inside = _smooth01((span - np.abs(u - 0.5)) / max(thick, 1e-3) + 0.5)
        rung = line * inside * (0.35 + 0.65 * span / max(radius, 1e-3))
        out += _scaled(sample_palette(ctx.palette, np.full(n, 0.5)), np.clip(rung * 0.6, 0.0, 1.0))
    return np.clip(out, 0.0, 1.0)


def _g_confetti(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    dens = p["density"]
    x, y, z = ctx.coords.T
    flutter = p["flutter"] * 0.05 * np.sin(_TWO_PI * (0.6 * ctx.t + y * 2.5 + z))
    q = np.stack([_lanes(x + flutter, dens), (y + p["fall"] * ctx.t) * dens, _lanes(z, dens)], axis=1)
    cell = np.floor(q)
    frac = q - cell
    ix, iy, iz = cell[:, 0], cell[:, 1], cell[:, 2]
    h0 = _lattice_hash(ix, iy, iz, seed)
    phase = ctx.t * p["rate"] * (0.7 + 0.6 * h0) + h0 * 31.0
    k = np.floor(phase)
    age = phase - k
    zk = iz + k * 97.0
    on = _lattice_hash(ix, iy, zk, seed + 1) < p["amount"]
    hue = _lattice_hash(ix, iy, zk, seed + 2)
    cx = 0.5 + 0.25 * (2.0 * _lattice_hash(ix, iy, zk, seed + 3) - 1.0)
    cy = 0.5 + 0.25 * (2.0 * _lattice_hash(ix, iy, zk, seed + 4) - 1.0)
    cz = 0.5 + 0.25 * (2.0 * _lattice_hash(ix, iy, zk, seed + 5) - 1.0)
    d2 = (frac[:, 0] - cx) ** 2 + (frac[:, 1] - cy) ** 2 + (0.4 * (frac[:, 2] - cz)) ** 2
    dot = _smooth01(1.0 - np.sqrt(d2) / p["size"])
    env = np.where(age < 0.08, age / 0.08, np.exp(-(age - 0.08) * 4.5))
    glint = 0.75 + 0.25 * np.cos(_TWO_PI * (ctx.t * 3.0 + h0 * 9.0))
    b = np.clip(on * env * dot * glint * 1.4, 0.0, 1.0)
    return _scaled(sample_palette(ctx.palette, hue), b)


def _g_interference(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    count = int(p["sources"])
    total = np.zeros(n)
    weight = 0.0
    for i in range(count):
        h1, h2 = _hash01(seed, i, 1), _hash01(seed, i, 2)
        a = _TWO_PI * (i / count + 0.15 * h1 + p["drift"] * ctx.t * (1.0 if i % 2 == 0 else -0.7))
        rad = p["spread"] * (0.55 + 0.45 * h2)
        src = np.array([0.5 + rad * math.cos(a) * 0.5, 0.5 + rad * math.sin(a) * 0.5,
                        0.5 + rad * math.sin(a * 1.7 + h1 * 6.0) * 0.4])
        dist = np.linalg.norm(ctx.coords - src, axis=1)
        total += np.cos(_TWO_PI * (dist / p["wavelength"] - p["speed"] * ctx.t + h2)) * np.exp(
            -dist * p["falloff"])
        weight += math.exp(-0.25 * p["falloff"])
    v = np.clip(0.5 + 0.5 * total / max(weight, 1e-6) * 1.6, 0.0, 1.0)
    v = v ** p["sharpness"]
    return _scaled(sample_palette(ctx.palette, v), 0.12 + 0.88 * v)


def _g_silk(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    d = direction_vector(p)
    e1, e2 = _perp_basis(d)
    s = ctx.coords @ d
    a = ctx.coords @ e1
    b = ctx.coords @ e2
    warp = (_noise3(a * 1.6 + 2.0, b * 1.6, s * 1.1 - ctx.t * 0.08, int(p["seed"]), n) - 0.5) * 2.0 * p["warp"]
    phase = p["folds"] * (a * 0.9 + b * 0.45 + warp * 0.35) + 0.6 * s - p["speed"] * ctx.t
    fold = np.sin(_TWO_PI * phase)
    slope = np.cos(_TWO_PI * (phase + 0.07 * np.sin(_TWO_PI * (s * 2.0 - ctx.t * 0.2))))
    shade = (0.5 + 0.5 * slope) ** 1.3
    sheen = np.maximum(slope, 0.0) ** (3.0 + 14.0 * p["gloss"]) * p["gloss"]
    col = _scaled(sample_palette(ctx.palette, 0.5 + 0.5 * fold * 0.9), 0.2 + 0.8 * shade)
    col += _scaled(sample_palette(ctx.palette, np.ones(n)), sheen * 0.6)
    return np.clip(col, 0.0, 1.0)


def _g_tunnel(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    _ai, ui, wi = _AXIS_INDEX[p["axis"]]
    c = np.asarray(p["center"], dtype=float)
    du, dw = ctx.coords[:, ui] - c[ui], ctx.coords[:, wi] - c[wi]
    r = np.hypot(du, dw)
    ang = np.arctan2(dw, du) / _TWO_PI
    rho = p["rings"] * 0.2 / (r + 0.06) - p["speed"] * ctx.t
    frac = rho % 1.0
    ring = _gauss(np.minimum(frac, 1.0 - frac), p["glow"] * 0.5)
    spokes = int(p["spokes"])
    spoke = np.zeros(n)
    if spokes > 0:
        sp = ang * spokes + p["twist"] * (ctx.t + 0.3 * rho)
        ds = np.abs(sp - np.round(sp))
        spoke = _gauss(ds, p["glow"] * 0.4) * np.clip(r * 3.0, 0.0, 1.0)
    vanish = np.clip(r / 0.14, 0.0, 1.0)
    b = np.clip(np.maximum(ring * 0.95, spoke * 0.8) * (0.25 + 0.75 * vanish), 0.0, 1.0)
    pos = 0.2 + 0.8 * ((np.floor(rho + 0.5) * 0.137) % 1.0)
    out = _scaled(sample_palette(ctx.palette, pos), b)
    out += _scaled(sample_palette(ctx.palette, np.ones(n)), np.exp(-np.square(r / 0.05)) * 0.55)
    return np.clip(out, 0.0, 1.0)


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
    "plasma", "Plasma",
    "Domain-warped multi-octave plasma: slowly morphing flow with bright ridge filaments and "
    "layered depth in a rich palette.",
    [
        P_number("scale", "Scale", 1.5, 0.1, 10.0, 0.1),
        P_number("speed", "Speed", 0.15, 0.0, 5.0, 0.01),
        P_number("offset", "Offset", 0.0, 0.0, 1.0, 0.01),
        P_number("contrast", "Contrast", 1.2, 0.2, 4.0, 0.05),
    ],
    _g_plasma, palette_default="nebula",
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
    "fire", "Fire",
    "Firelight: irregular non-periodic flicker, localized hot cores and rising convective "
    "tongues under a wavy ceiling of dark smoke. Warm palette by default.",
    [
        P_number("scale", "Scale", 2.2, 0.2, 12.0, 0.1),
        P_number("speed", "Speed", 0.8, 0.0, 5.0, 0.05),
        P_number("intensity", "Intensity", 1.0, 0.1, 2.0, 0.05),
        P_number("turbulence", "Turbulence", 1.0, 0.0, 2.0, 0.05),
        P_number("draft", "Draft/sway", 0.45, 0.0, 1.0, 0.05),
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

_register(Generator(
    "aurora_curtains", "Aurora Curtains",
    "Layered northern-lights curtains: slanted vertical ribbons with a crisp glowing lower hem, "
    "long soft upper veils and fine ray striations that fold and drift horizontally.",
    [
        P_int("curtains", "Curtain layers", 3, 1, 6),
        P_number("altitude", "Altitude", 0.55, 0.1, 1.0, 0.01),
        P_number("thickness", "Veil height", 0.34, 0.05, 0.8, 0.01),
        P_number("fold", "Fold frequency", 2.6, 0.3, 8.0, 0.1),
        P_number("ripple", "Fold depth", 1.0, 0.0, 1.5, 0.01),
        P_number("rays", "Ray density", 26.0, 1.0, 40.0, 0.5),
        P_number("speed", "Drift speed", 0.25, 0.0, 3.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_aurora_curtains, palette_default="aurora",
    keyframe_params=("altitude", "thickness", "ripple", "speed", "fold"),
))
_register(Generator(
    "fireworks", "Fireworks",
    "Seeded rockets that climb, burst into expanding spark shells with a flash, then fade. "
    "Each burst picks its own palette color.",
    [
        P_number("rate", "Launch rate", 0.6, 0.05, 3.0, 0.05, "bursts/s"),
        P_number("radius", "Burst radius", 0.45, 0.1, 1.2, 0.01),
        P_number("fade", "Fade time", 1.0, 0.2, 3.0, 0.05, "s"),
        P_number("rise", "Rocket rise time", 0.5, 0.1, 1.5, 0.05, "s"),
        P_int("sparks", "Spark grain", 14, 3, 40),
        P_number("glitter", "Glitter", 0.6, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 999999),
    ],
    _g_fireworks, palette_default="party",
    keyframe_params=("rate", "radius", "fade", "glitter"),
))
_register(Generator(
    "meteors", "Meteor Shower",
    "Long comet streaks with bright heads and fading tails, falling in seeded lanes "
    "at varied speeds along any direction.",
    _DIRECTION_PARAMS + [
        P_int("lanes", "Lane count", 12, 2, 40),
        P_number("speed", "Speed", 0.35, 0.02, 3.0, 0.01, "cycles/s"),
        P_number("tail", "Tail length", 0.45, 0.05, 1.5, 0.01),
        P_number("density", "Active lanes", 0.4, 0.0, 1.0, 0.01),
        P_number("chaos", "Speed variation", 0.5, 0.0, 0.9, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_meteors, palette_default="storm",
    keyframe_params=("speed", "tail", "density", "chaos"),
))
_register(Generator(
    "rain", "Rain Streaks",
    "Dense, fast, short raindrop streaks with soft splashes where drops land.",
    _DIRECTION_PARAMS + [
        P_int("lanes", "Lane count", 20, 4, 80),
        P_number("speed", "Fall speed", 1.6, 0.2, 6.0, 0.05, "cycles/s"),
        P_number("tail", "Streak length", 0.2, 0.02, 0.6, 0.01),
        P_number("density", "Rain density", 0.6, 0.0, 1.0, 0.01),
        P_number("splash", "Splash", 0.5, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_rain, palette_default="ice",
    keyframe_params=("speed", "tail", "density", "splash"),
))
_register(Generator(
    "vortex", "Vortex Twister",
    "Spiral arms winding up a funnel-shaped column, with a glowing core and turbulent debris.",
    [
        P_select("axis", "Column axis", "y", _AXIS_OPTIONS),
        P_vec3("center", "Center", [0.5, 0.5, 0.5]),
        P_int("arms", "Spiral arms", 4, 1, 8),
        P_number("twist", "Twist", 2.5, -6.0, 6.0, 0.1, "turns"),
        P_number("speed", "Spin speed", 0.5, -3.0, 3.0, 0.01, "rev/s"),
        P_number("funnel", "Funnel flare", 0.8, 0.0, 1.5, 0.01),
        P_number("turbulence", "Turbulence", 0.35, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_vortex, palette_default="storm",
    keyframe_params=("arms", "twist", "speed", "funnel", "turbulence"),
))
_register(Generator(
    "nebula", "Galaxy Nebula",
    "Domain-warped, swirling gas clouds with dark dust lanes and a field of twinkling stars.",
    [
        P_number("scale", "Cloud scale", 1.8, 0.3, 8.0, 0.1),
        P_number("speed", "Drift & swirl speed", 0.04, 0.0, 1.0, 0.005),
        P_number("swirl", "Swirl", 1.2, 0.0, 4.0, 0.05),
        P_number("warp", "Warp", 1.0, 0.0, 2.0, 0.05),
        P_number("coverage", "Cloud coverage", 0.6, 0.1, 1.0, 0.01),
        P_number("stars", "Star density", 0.35, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_nebula, palette_default="nebula",
    keyframe_params=("scale", "speed", "swirl", "warp", "coverage", "stars"),
))
_register(Generator(
    "matrix_rain", "Matrix Rain",
    "Columns of falling glyph-like cells with bright heads, flickering characters and fading tails.",
    [
        P_int("columns", "Columns", 14, 2, 64),
        P_int("rows", "Glyph rows", 18, 4, 64),
        P_number("speed", "Fall speed", 0.4, 0.05, 3.0, 0.01, "cycles/s"),
        P_number("tail", "Tail length", 0.6, 0.1, 2.0, 0.01),
        P_number("flicker", "Glyph flicker", 6.0, 0.0, 30.0, 0.5, "Hz"),
        P_number("head_glow", "Head glow", 0.9, 0.0, 1.0, 0.01),
        P_bool("reverse", "Rise instead of fall", False),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_matrix_rain, palette_default="matrix", rates=("speed", "flicker"),
    keyframe_params=("speed", "tail", "flicker", "head_glow"),
))
_register(Generator(
    "laser_fan", "Laser Fan",
    "A fan of thin laser beams radiating from an origin, sweeping back and forth with a soft haze.",
    [
        P_select("plane", "Beam plane", "xy", [
            {"value": "xy", "label": "Front (X/Y)"},
            {"value": "xz", "label": "Floor / ceiling (X/Z)"},
            {"value": "zy", "label": "Side (Z/Y)"},
        ]),
        P_vec3("origin", "Origin", [0.5, 0.0, 0.5]),
        P_int("beams", "Beams", 6, 1, 16),
        P_number("fan", "Fan spread", 0.35, 0.02, 1.0, 0.01, "turns"),
        P_number("sweep", "Sweep amount", 0.12, 0.0, 0.5, 0.005, "turns"),
        P_number("speed", "Sweep speed", 0.35, 0.0, 4.0, 0.01, "Hz"),
        P_number("width", "Beam width", 0.012, 0.002, 0.08, 0.001, "turns"),
        P_number("haze", "Haze", 0.25, 0.0, 1.0, 0.01),
    ],
    _g_laser_fan, palette_default="laser",
    keyframe_params=("fan", "sweep", "speed", "width", "haze"),
))
_register(Generator(
    "embers", "Rising Embers",
    "Many independent rising embers, each with its own hashed speed, sway, size and brightness "
    "envelope: they fade in below, cool from yellow-white to red as they drift upward and fade "
    "out above a warm base glow, with occasional brighter sparks.",
    [
        P_number("density", "Grid density", 10.0, 2.0, 40.0, 0.5),
        P_number("speed", "Rise speed", 0.25, 0.0, 2.0, 0.01),
        P_number("size", "Ember size", 0.08, 0.04, 0.3, 0.01),
        P_number("amount", "Active fraction", 0.45, 0.0, 1.0, 0.01),
        P_number("flicker", "Flicker", 0.5, 0.0, 1.0, 0.01),
        P_number("sway", "Sway", 0.6, 0.0, 1.0, 0.01),
        P_number("glow", "Base glow", 0.25, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_embers, palette_default="ember",
    keyframe_params=("speed", "amount", "flicker", "sway", "glow"),
))
_register(Generator(
    "kaleidoscope", "Kaleidoscope",
    "Mirror-folds an animated sine/noise pattern into radial wedges around a center.",
    [
        P_select("axis", "View axis", "z", _AXIS_OPTIONS),
        P_vec3("center", "Center", [0.5, 0.5, 0.5]),
        P_int("segments", "Mirror segments", 6, 2, 16),
        P_number("rotation", "Rotation", 0.05, -1.0, 1.0, 0.005, "rev/s"),
        P_number("scale", "Pattern scale", 2.5, 0.5, 8.0, 0.1),
        P_number("speed", "Pattern speed", 0.3, 0.0, 2.0, 0.01),
        P_number("contrast", "Contrast", 1.5, 0.3, 3.0, 0.05),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_kaleidoscope, palette_default="candy",
    keyframe_params=("rotation", "scale", "speed", "contrast"),
))
_register(Generator(
    "helix", "DNA Helix",
    "Twisting double (or triple/quad) helix strands with depth shading and rotating base-pair rungs.",
    [
        P_select("axis", "Helix axis", "y", _AXIS_OPTIONS),
        P_int("strands", "Strands", 2, 2, 4),
        P_number("turns", "Turns along axis", 2.5, 0.5, 8.0, 0.1),
        P_number("speed", "Spin speed", 0.35, -2.0, 2.0, 0.01, "rev/s"),
        P_number("radius", "Helix radius", 0.28, 0.05, 0.5, 0.01),
        P_number("thickness", "Strand thickness", 0.05, 0.01, 0.3, 0.005),
        P_int("rungs", "Rungs", 12, 0, 32),
        P_number("glow", "Glow", 0.5, 0.0, 1.0, 0.01),
    ],
    _g_helix, palette_default="neon",
    keyframe_params=("turns", "speed", "radius", "thickness", "glow"),
))
_register(Generator(
    "confetti", "Confetti Pops",
    "Falling, fluttering flakes that pop into existence in random palette colors and fade away.",
    [
        P_number("density", "Grid density", 8.0, 3.0, 40.0, 0.5),
        P_number("rate", "Pop rate", 0.8, 0.1, 5.0, 0.05, "Hz"),
        P_number("amount", "Active fraction", 0.4, 0.0, 1.0, 0.01),
        P_number("size", "Flake size", 0.28, 0.06, 0.3, 0.01),
        P_number("fall", "Fall speed", 0.25, 0.0, 2.0, 0.01),
        P_number("flutter", "Flutter", 0.5, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_confetti, palette_default="party",
    keyframe_params=("rate", "amount", "size", "fall", "flutter"),
))
_register(Generator(
    "interference", "Ripple Interference",
    "Several drifting point sources emit circular waves whose interference makes moiré ripples.",
    [
        P_int("sources", "Wave sources", 3, 1, 8),
        P_number("wavelength", "Wavelength", 0.22, 0.03, 1.0, 0.01),
        P_number("speed", "Wave speed", 0.2, 0.0, 2.0, 0.01, "cycles/s"),
        P_number("sharpness", "Sharpness", 2.0, 0.3, 6.0, 0.1),
        P_number("spread", "Source spread", 0.55, 0.0, 1.0, 0.01),
        P_number("drift", "Source drift", 0.03, -1.0, 1.0, 0.005, "rev/s"),
        P_number("falloff", "Distance falloff", 0.8, 0.0, 4.0, 0.05),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_interference, palette_default="ocean",
    keyframe_params=("wavelength", "speed", "sharpness", "spread", "drift", "falloff"),
))
_register(Generator(
    "silk", "Silk Curtains",
    "Flowing folded fabric: warped sine pleats with shaded slopes and glossy highlights; "
    "with a fire palette it reads as a flame curtain.",
    _DIRECTION_PARAMS + [
        P_number("folds", "Folds", 5.0, 1.0, 16.0, 0.1),
        P_number("speed", "Flow speed", 0.12, -2.0, 2.0, 0.01),
        P_number("warp", "Warp", 0.8, 0.0, 2.0, 0.01),
        P_number("gloss", "Gloss", 0.5, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_silk, palette_default="lava",
    keyframe_params=("folds", "speed", "warp", "gloss"),
))
_register(Generator(
    "tunnel", "Cyber Tunnel",
    "Perspective tunnel of glowing rings and spokes rushing toward a bright vanishing point.",
    [
        P_select("axis", "View axis", "z", _AXIS_OPTIONS),
        P_vec3("center", "Vanishing point", [0.5, 0.5, 0.5]),
        P_int("rings", "Rings", 6, 1, 24),
        P_int("spokes", "Spokes", 8, 0, 24),
        P_number("speed", "Fly speed", 0.6, -3.0, 3.0, 0.01, "rings/s"),
        P_number("twist", "Twist", 0.15, -2.0, 2.0, 0.01),
        P_number("glow", "Line glow", 0.25, 0.03, 1.0, 0.01),
    ],
    _g_tunnel, palette_default="neon", rates=("speed", "twist"),
    keyframe_params=("rings", "speed", "twist", "glow"),
))

# Audio-reactive, kinetic and further spatial generator families register themselves into GENERATORS. They are
# imported here (after the shared helpers and the registry exist) to avoid a circular import.
from . import (  # noqa: E402,F401
    effects_atmosphere,
    effects_audio,
    effects_kinetic,
    effects_ledfx,
    effects_media,
    effects_spatial,
)

BLEND_MODES = [
    {"value": "normal", "label": "Normal (replace)"},
    {"value": "add", "label": "Add"},
    {"value": "multiply", "label": "Multiply"},
    {"value": "screen", "label": "Screen"},
    {"value": "mix", "label": "Mix 50%"},
    {"value": "overlay", "label": "Overlay (contrast)"},
    {"value": "soft_light", "label": "Soft light"},
    {"value": "lighten", "label": "Lighten (max)"},
    {"value": "darken", "label": "Darken (min)"},
    {"value": "difference", "label": "Difference"},
]
BLEND_MODE_NAMES = frozenset(m["value"] for m in BLEND_MODES)


# --------------------------------------------------------------------------- validation


VEC3_LIMIT = 1.0e4


def _coerce_param(spec: dict[str, Any], value: Any, name: str) -> Any:
    t = spec["type"]
    if t in ("number", "int"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(f"parameter {name} must be a number")
        try:
            v = float(value)
        except OverflowError as exc:  # JSON integers are unbounded
            raise ValidationError(f"parameter {name} must be finite") from exc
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
            if isinstance(c, bool) or not isinstance(c, (int, float)):
                raise ValidationError(f"parameter {name} must contain finite numbers")
            if isinstance(c, float) and not math.isfinite(c):
                raise ValidationError(f"parameter {name} must contain finite numbers")
            # Points live around the 0..1 volume; clamping keeps squared distances finite.
            out.append(float(max(-VEC3_LIMIT, min(VEC3_LIMIT, c))))
        return out
    if t == "palette":
        if not isinstance(value, str):
            raise ValidationError(f"parameter {name} must be a palette name")
        return value
    if t == "text":
        if not isinstance(value, str):
            raise ValidationError(f"parameter {name} must be text")
        if len(value) > spec.get("max_length", 64):
            raise ValidationError(f"parameter {name} must be at most {spec.get('max_length', 64)} characters")
        if any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise ValidationError(f"parameter {name} must not contain control characters")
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
    if "custom_dir" in specs and out.get("direction") == "custom":
        v = out.get("custom_dir")
        if not v or (abs(v[0]) + abs(v[1]) + abs(v[2])) <= 1e-9:
            raise ValidationError("custom_dir must be a non-zero vector when direction is custom")
    if "axis" in specs and "up" in specs and out["axis"] == out["up"]:
        raise ValidationError(f"{gen_type}: axis and up must be different axes")
    if gen.check is not None:
        gen.check(out)
    return out


def validate_layer(layer: dict[str, Any], loop_duration: float,
                   custom_palettes: Any = None) -> None:
    """Validate one layer. ``custom_palettes`` (ids of stored custom palettes) enables palette-name checks."""
    gen = GENERATORS.get(layer["type"])
    if gen is None:
        raise ValidationError(f"unknown generator type {layer['type']!r}")
    params = validate_params(layer["type"], layer.get("params", {}))
    if layer.get("palette") is not None and layer.get("palette_ref") is not None:
        raise ValidationError("a layer may use either palette stops or palette_ref, not both")
    if custom_palettes is not None:
        names = [layer.get("palette_ref")] + [
            params[s["name"]] for s in gen.params if s["type"] == "palette"]
        for nm in names:
            if nm is not None and nm not in PALETTES and nm not in custom_palettes:
                raise ValidationError(f"unknown palette {nm!r}: not a built-in or custom palette")
    mode = layer.get("blend_mode", "normal")
    if mode not in BLEND_MODE_NAMES:
        raise ValidationError(f"unknown blend mode {mode!r}; expected one of {sorted(BLEND_MODE_NAMES)}")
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


def validate_effect(effect: dict[str, Any], custom_palettes: Any = None) -> dict[str, Any]:
    """Validate layer types, params, palettes and keyframes for an Effect dict.

    Pass ``custom_palettes`` (a collection of stored custom palette ids) to also verify that named
    palettes (``palette_ref`` / palette-type parameters) exist; without it names are not checked.
    """
    loop = float(effect.get("loop_duration", 10.0))
    for i, layer in enumerate(effect.get("layers", [])):
        try:
            validate_layer(layer, loop, custom_palettes)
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
            "audio": bool(gen.audio),
        })
    return out


# --------------------------------------------------------------------------- keyframes & render


def _sorted_keyframes(kfs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not kfs:
        raise ValidationError("empty keyframe list")
    return sorted(kfs, key=lambda k: k["t"])


def eval_keyframes(kfs: list[dict[str, Any]], t: float, loop_duration: float) -> float:
    """Evaluate keyframes cyclically in [0, loop_duration) with smooth wraparound.

    A keyframe takes effect exactly at its own time; of several at one time the last wins.
    """
    ks = _sorted_keyframes(kfs)
    loop = max(float(loop_duration), 1e-6)
    tt = float(t) % loop
    i = bisect_right([k["t"] for k in ks], tt) - 1  # -1: before the first one, i.e. wrapping
    prev, nxt = ks[i], ks[(i + 1) % len(ks)]
    prev_t = prev["t"] - loop if i < 0 else prev["t"]
    next_t = nxt["t"] + loop if i == len(ks) - 1 else nxt["t"]
    span = next_t - prev_t
    u = 0.0 if span <= 1e-9 else (tt - prev_t) / span
    easing = prev.get("easing", "linear")
    if easing == "step":
        u = 0.0
    elif easing == "ease_in_out":
        u = u * u * (3.0 - 2.0 * u)
    return float(prev["value"] + (nxt["value"] - prev["value"]) * u)


_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(12)


def _integrate(f: Callable[[float], float], bounds: list[float]) -> float:
    """Gauss-Legendre per smooth piece: exact for the eased polynomials, ample for reciprocals."""
    total = 0.0
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        half = 0.5 * (b - a)
        if half > 0.0:
            total += half * sum(w * f(a + half * (1.0 + x)) for x, w in zip(_GAUSS_X, _GAUSS_W, strict=True))
    return total


@lru_cache(maxsize=512)
def _loop_integral(key: tuple[tuple[float, float, str], ...], loop: float, reciprocal: bool) -> float:
    return integrate_keyframes([{"t": t, "value": v, "easing": e} for t, v, e in key], loop, loop,
                               reciprocal=reciprocal, _whole=True)


def integrate_keyframes(kfs: list[dict[str, Any]], t: float, loop_duration: float, *,
                        reciprocal: bool = False, _whole: bool = False) -> float:
    """Integral over [0, t] of the looping keyframed value, or of 1/value (0 where value is 0)."""
    ks = _sorted_keyframes(kfs)
    loop = max(float(loop_duration), 1e-6)

    def f(x: float) -> float:
        v = eval_keyframes(ks, x, loop)
        if reciprocal:
            return 1.0 / v if v > 1e-9 else 0.0
        return v

    if _whole:
        cycles, rest = 0.0, loop
    else:
        cycles, rest = divmod(float(t), loop)
    inner = [k["t"] for k in ks if 0.0 < k["t"] < rest]
    total = _integrate(f, [0.0, *inner, rest])
    if cycles:
        key = tuple((float(k["t"]), float(k["value"]), k.get("easing", "linear")) for k in ks)
        total += cycles * _loop_integral(key, loop, reciprocal)
    return total


def _keyframed_param(gen: Generator, name: str, kfs: list[dict[str, Any]], t: float,
                     loop: float) -> tuple[float, float]:
    """(value for ``p``, instantaneous value) of a keyframed parameter at time ``t``.

    For rates and periods the first is the running average, chosen so the generator's own
    ``t * rate`` / ``t / period`` equals the true accumulated phase.
    """
    value = eval_keyframes(kfs, t, loop)
    if abs(t) > 1e-6:
        if name in gen.rates:
            return integrate_keyframes(kfs, t, loop) / t, value
        if name in _PERIOD_NAMES:
            phase = integrate_keyframes(kfs, t, loop, reciprocal=True)
            return (t / phase if abs(phase) > 1e-9 else 0.0), value
    return value, value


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
    # The remaining modes compute a fully-opaque result and lerp towards it by opacity.
    if mode == "overlay":
        result = np.where(acc < 0.5, 2.0 * acc * layer, 1.0 - 2.0 * (1.0 - acc) * (1.0 - layer))
    elif mode == "soft_light":  # Pegtop soft light: smooth, no branches
        result = (1.0 - 2.0 * layer) * acc * acc + 2.0 * layer * acc
    elif mode == "lighten":
        result = np.maximum(acc, layer)
    elif mode == "darken":
        result = np.minimum(acc, layer)
    elif mode == "difference":
        result = np.abs(acc - layer)
    else:
        raise ValidationError(f"unknown blend mode {mode!r}")
    return acc + (result - acc) * a


def transform_coords(coords: np.ndarray, tf: dict[str, Any] | None, t: float) -> np.ndarray:
    """Remap normalised coordinates before a layer's generator samples them.

    Because generators are pure functions of position, this flips, rotates, mirrors or wraps *any*
    of them. Steps, in order, all about the centre of the volume:

    1. ``rotate`` degrees plus ``spin`` turns/s around ``rotate_axis``
    2. ``flip_x`` / ``flip_y`` / ``flip_z``
    3. ``radial`` around an axis: X becomes the distance from it, Y the angle, Z the position along it
    4. ``mirror`` along an axis: 0 at the centre, 1 at both ends
    """
    if not tf:
        return coords
    out = np.array(coords, dtype=float)
    angle = math.radians(float(tf.get("rotate", 0.0))) + _TWO_PI * ((float(tf.get("spin", 0.0)) * t) % 1.0)
    if angle % _TWO_PI:
        _, u, w = _AXIS_INDEX[tf.get("rotate_axis", "z")]
        c, s = math.cos(angle), math.sin(angle)
        du, dw = out[:, u] - 0.5, out[:, w] - 0.5
        # Sampling at the inversely rotated position turns the picture by +angle.
        out[:, u], out[:, w] = 0.5 + c * du + s * dw, 0.5 - s * du + c * dw
    for i, axis in enumerate("xyz"):
        if tf.get(f"flip_{axis}"):
            out[:, i] = 1.0 - out[:, i]
    radial = tf.get("radial", "none")
    if radial != "none":
        a, u, w = _AXIS_INDEX[radial]
        du, dw = out[:, u] - 0.5, out[:, w] - 0.5
        out = np.stack([np.hypot(du, dw) / math.sqrt(0.5), (np.arctan2(dw, du) / _TWO_PI) % 1.0, out[:, a]], axis=1)
    mirror = tf.get("mirror", "none")
    if mirror != "none":
        i = "xyz".index(mirror)
        out[:, i] = np.abs(2.0 * out[:, i] - 1.0)
    return out


def render_effect(effect: dict[str, Any], coords: np.ndarray, t: float,
                  overrides: dict[str, dict[str, float]] | None = None,
                  audio: AudioSnapshot | None = None,
                  palettes: dict[str, list[dict[str, Any]]] | None = None,
                  media: Any = None) -> np.ndarray:
    """Render an effect to linear RGB (N,3) at time t for normalized coords (N,3).

    ``audio`` is the frame's shared analysis snapshot; ``None`` means silence, so audio-reactive
    generators render their deterministic idle state. ``overrides`` (layer index -> {param: value})
    replace stored values *and* keyframes, so an explicit override is never silently ignored.
    ``palettes`` maps custom palette ids to stops (see :func:`custom_palette_map`) for layers that
    reference one; an unknown name falls back to the generator's default palette. ``media`` is the
    :class:`chromaflow.media.MediaLibrary` that ``image`` layers read assets from (``None``: only built-in
    assets resolve and anything else renders the idle pattern).
    """
    audio = audio if audio is not None else SILENT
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
        now: dict[str, float] = {}
        layer_overrides = (overrides or {}).get(str(idx)) or {}
        for pname, kfs in (layer.get("keyframes") or {}).items():
            if kfs and pname not in layer_overrides:
                params[pname], now[pname] = _keyframed_param(gen, pname, kfs, float(t), loop)
        for k, v in layer_overrides.items():
            if k not in params:
                raise ValidationError(f"override for unknown parameter {k!r} on layer {idx}")
            params[k] = _coerce_param(next(s for s in gen.params if s["name"] == k), v, k)
        # palette
        palette = layer.get("palette")
        if palette is None:
            palette = resolve_palette(layer.get("palette_ref"), palettes)
        if palette is None:
            pname = None
            for s in gen.params:
                if s["type"] == "palette":
                    pname = s["name"]
                    break
            if pname is not None and (named := resolve_palette(params.get(pname), palettes)) is not None:
                palette = named
            elif gen.palette_default:
                palette = default_palette(gen.palette_default)
            else:
                palette = default_palette("white")
        if not palette:
            raise ValidationError("palette must contain at least one color stop")
        layer_coords = transform_coords(coords, layer.get("transform"), float(t))
        ctx = Ctx(coords=layer_coords, t=float(t), p=params, palette=palette, audio=audio, now=now, media=media)
        layer_rgb = gen.fn(ctx)
        if not np.isfinite(layer_rgb).all():  # NaN survives clipping and would poison later layers
            layer_rgb = np.nan_to_num(layer_rgb, nan=0.0, posinf=1.0, neginf=0.0)
        layer_rgb = np.clip(layer_rgb, 0.0, 1.0)
        acc = _blend(acc, layer_rgb, layer.get("blend_mode", "normal"), float(layer.get("opacity", 1.0)))
    # Hue-preserving highlight shoulder after all layers are composited (HDR overshoot only).
    return compress_highlights(acc)


# --------------------------------------------------------------------------- presets


def _layer(ltype: str, palette: str | None = None, blend: str = "normal", opacity: float = 1.0,
           enabled: bool = True, keyframes: dict[str, list[dict[str, Any]]] | None = None,
           **params: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"type": ltype, "params": params, "blend_mode": blend,
                           "opacity": opacity, "enabled": enabled}
    if palette is not None:
        out["palette"] = default_palette(palette)
    if keyframes:
        out["keyframes"] = keyframes
    return out


def _kf(*points: tuple[float, float], easing: str = "ease_in_out") -> list[dict[str, Any]]:
    """Cyclic keyframes from (time, value) pairs; the loop wraps from the last back to the first."""
    return [{"t": float(t), "value": float(v), "easing": easing} for t, v in points]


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
    new_presets: list[dict[str, Any]] = [
        {
            "id": "preset-midnight-aurora", "name": "Midnight Aurora",
            "description": "Slow northern lights curtains rising and falling over a deep blue night sky "
                           "with faint nebula haze and distant twinkling stars. 60 s loop.",
            "coordinate_mode": "group", "loop_duration": 60.0,
            "layers": [
                _layer("solid", color="#02030c"),
                _layer("nebula", "midnight", blend="screen", opacity=0.55, scale=1.4, speed=0.02,
                       swirl=0.6, warp=0.8, coverage=0.5, stars=0.3, seed=11),
                _layer("aurora_curtains", "aurora", blend="add", opacity=0.95, curtains=3,
                       altitude=0.62, thickness=0.3, fold=2.0, ripple=0.6, rays=9.0, speed=0.2, seed=4,
                       keyframes={
                           "altitude": _kf((0, 0.55), (30, 0.72), (60, 0.55)),
                           "ripple": _kf((0, 0.45), (20, 0.9), (40, 0.5), (60, 0.45)),
                       }),
                _layer("sparkle", "white", blend="add", opacity=0.35, density=48.0, density_ratio=0.07,
                       rate=0.35, sharpness=3.0, base=0.0, amplitude=0.8, palette_span=0.0,
                       palette_offset=0.0, seed=21),
            ],
        },
        {
            "id": "preset-fireworks-finale", "name": "Fireworks Finale",
            "description": "Two overlapping firework shows - party colors and gold - that ramp up to a "
                           "rapid-fire finale each loop over a night sky. 30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                _layer("solid", color="#01010a"),
                _layer("fireworks", "party", blend="add", radius=0.5, fade=1.1, rise=0.55, sparks=14,
                       glitter=0.7, seed=3,
                       keyframes={"rate": _kf((0, 0.35), (20, 0.5), (26, 1.8), (30, 0.35))}),
                _layer("fireworks", "gold", blend="add", opacity=0.8, rate=0.3, radius=0.35, fade=0.8,
                       rise=0.4, sparks=20, glitter=0.9, seed=17,
                       keyframes={"rate": _kf((0, 0.2), (20, 0.3), (26, 1.4), (30, 0.2))}),
                _layer("sparkle", "white", blend="add", opacity=0.2, density=48.0, density_ratio=0.07,
                       rate=0.5, sharpness=3.0, base=0.0, amplitude=0.8, palette_span=0.0,
                       palette_offset=0.0, seed=8),
            ],
        },
        {
            "id": "preset-rainy-neon", "name": "Rainy Neon",
            "description": "A night street in the rain: magenta-to-cyan neon wash, cold rain streaks "
                           "with splashes, neon-colored drops and distant lightning. 40 s loop.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("solid", color="#050414"),
                _layer("gradient", "neon", blend="screen", opacity=0.04, axis="y", reverse=True,
                       center=[0.5, 0.5, 0.5]),
                _layer("rain", "ice", blend="add", direction="down", lanes=20, speed=1.6,
                       tail=0.24, density=0.7, splash=0.6, seed=2,
                       keyframes={"density": _kf((0, 0.45), (20, 0.8), (40, 0.45))}),
                _layer("rain", "neon", blend="add", opacity=0.55, direction="custom",
                       custom_dir=[0.15, -1.0, 0.0], lanes=14, speed=1.1, tail=0.28, density=0.35,
                       splash=0.3, seed=9),
                _layer("lightning", "storm", blend="screen", opacity=0.25, rate=0.12, decay=0.2,
                       radius=0.4, base=0.0, amplitude=1.0, seed=6),
            ],
        },
        {
            "id": "preset-ember-storm", "name": "Ember Storm",
            "description": "A roaring fire swept by two layers of rising embers, with smoky lava "
                           "texture soft-lit over the top. 40 s loop.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("fire", "fire", opacity=0.4, scale=2.0, speed=1.0, intensity=0.55,
                       turbulence=1.2, seed=5),
                _layer("embers", "ember", blend="add", density=7.0, speed=0.3, size=0.14, amount=0.5,
                       flicker=0.6, sway=0.7, glow=0.5, seed=2,
                       keyframes={"speed": _kf((0, 0.2), (20, 0.5), (40, 0.2))}),
                _layer("embers", "ember", blend="add", opacity=0.8, density=11.0, speed=0.5, size=0.1,
                       amount=0.35, flicker=0.8, sway=1.0, glow=0.0, seed=14),
                _layer("noise", "lava", blend="soft_light", opacity=0.3, scale=2.4, speed=0.3,
                       octaves=3, offset=[0.0, 0.0, 0.0], seed=7),
            ],
        },
        {
            "id": "preset-deep-space", "name": "Deep Space",
            "description": "Slowly swirling galactic gas clouds in two depths, dust lanes, thousands "
                           "of stars and the occasional streaking meteor. 120 s loop.",
            "coordinate_mode": "group", "loop_duration": 120.0,
            "layers": [
                _layer("nebula", "nebula", scale=1.8, speed=0.03, swirl=1.6, warp=1.1, coverage=0.42,
                       stars=0.5, seed=3,
                       keyframes={"swirl": _kf((0, 1.2), (60, 2.4), (120, 1.2))}),
                _layer("nebula", "ice", blend="screen", opacity=0.2, scale=3.2, speed=0.05,
                       swirl=0.8, warp=1.4, coverage=0.3, stars=0.0, seed=19),
                _layer("meteors", "storm", blend="add", opacity=0.9, direction="custom",
                       custom_dir=[-0.5, -1.0, 0.0], lanes=14, speed=0.18, tail=0.6, density=0.15,
                       chaos=0.6, seed=12),
                _layer("sparkle", "white", blend="add", opacity=0.3, density=48.0, density_ratio=0.07,
                       rate=0.25, sharpness=3.0, base=0.0, amplitude=0.9, palette_span=0.0,
                       palette_offset=0.0, seed=33),
            ],
        },
        {
            "id": "preset-laser-club", "name": "Laser Club",
            "description": "Crossing laser fans from the floor and ceiling over a pulsing beat, with a "
                           "slowly rotating color wash and haze. 16 s loop.",
            "coordinate_mode": "group", "loop_duration": 16.0,
            "layers": [
                _layer("solid", color="#02000a"),
                _layer("laser_fan", "laser", blend="add", plane="xy", origin=[0.5, 0.0, 0.5], beams=8,
                       fan=0.4, sweep=0.12, speed=0.25, width=0.012, haze=0.35,
                       keyframes={
                           "sweep": _kf((0, 0.08), (8, 0.22), (16, 0.08)),
                           "fan": _kf((0, 0.3), (8, 0.55), (16, 0.3)),
                       }),
                _layer("laser_fan", "laser", blend="add", opacity=0.8, plane="zy", origin=[0.5, 1.0, 0.5],
                       beams=5, fan=0.3, sweep=0.15, speed=0.4, width=0.015, haze=0.2),
                _layer("hsv_cycle", blend="overlay", opacity=0.3, hue_start=0.0, hue_speed=0.0625,
                       hue_span=0.5, axis="x", saturation=1.0, value=1.0),
                _layer("breathe", "white", blend="multiply", opacity=0.5, period=0.5, min_brightness=0.55,
                       max_brightness=1.0, phase=0.0, axis="none", palette_span=0.0,
                       palette_offset=0.0, palette_cycle_seconds=0.0),
            ],
        },
        {
            "id": "preset-enchanted-forest", "name": "Enchanted Forest",
            "description": "Mossy emerald canopy drifting with faint aurora veils, golden fireflies "
                           "and pinpoint magic dust. 90 s loop.",
            "coordinate_mode": "group", "loop_duration": 90.0,
            "layers": [
                _layer("nebula", "enchanted", scale=2.4, speed=0.03, swirl=0.4, warp=0.9, coverage=0.55,
                       stars=0.0, seed=5),
                _layer("aurora_curtains", "enchanted", blend="screen", opacity=0.4, curtains=2,
                       altitude=0.7, thickness=0.35, fold=1.6, ripple=0.5, rays=6.0, speed=0.12, seed=8),
                _layer("embers", "gold", blend="add", opacity=0.9, density=6.0, speed=0.05, size=0.12,
                       amount=0.3, flicker=0.9, sway=1.0, glow=0.0, seed=31,
                       keyframes={"amount": _kf((0, 0.2), (45, 0.45), (90, 0.2))}),
                _layer("sparkle", "gold", blend="add", opacity=0.45, density=48.0, density_ratio=0.07,
                       rate=0.4, sharpness=3.0, base=0.0, amplitude=0.9, palette_span=0.0,
                       palette_offset=0.0, seed=15),
            ],
        },
        {
            "id": "preset-cyber-tunnel", "name": "Cyber Tunnel",
            "description": "Fly through a neon wireframe tunnel with falling code in the walls and a "
                           "cycling neon color wash. 20 s loop.",
            "coordinate_mode": "group", "loop_duration": 20.0,
            "layers": [
                _layer("solid", color="#02000a"),
                _layer("tunnel", "neon", blend="add", axis="z", center=[0.5, 0.5, 0.5], rings=7,
                       spokes=10, twist=0.15, glow=0.25,
                       keyframes={"speed": _kf((0, 0.5), (10, 1.6), (20, 0.5))}),
                _layer("matrix_rain", "matrix", blend="add", opacity=0.35, columns=16, rows=20, speed=0.5,
                       tail=0.5, flicker=8.0, head_glow=0.8, reverse=False, seed=6),
                _layer("palette_cycle", "rainbow", blend="overlay", opacity=0.3, cycle_seconds=20.0,
                       axis="diag", span=1.0, offset=0.0),
            ],
        },
        {
            "id": "preset-matrix-code", "name": "Matrix Code",
            "description": "Two depths of falling green code over a faint noise haze; tails lengthen "
                           "and shrink across the loop. 30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                _layer("noise", "matrix", scale=1.8, speed=0.08, octaves=2, offset=[0.0, 0.0, 0.0],
                       seed=2, opacity=0.1),
                _layer("matrix_rain", "matrix", blend="add", columns=22, rows=24, speed=0.45,
                       flicker=7.0, head_glow=1.0, reverse=False, seed=1,
                       keyframes={"tail": _kf((0, 0.45), (15, 1.0), (30, 0.45))}),
                _layer("matrix_rain", "matrix", blend="add", opacity=0.55, columns=40, rows=36,
                       speed=0.25, tail=0.8, flicker=4.0, head_glow=0.5, reverse=False, seed=9),
            ],
        },
        {
            "id": "preset-meteor-night", "name": "Meteor Night",
            "description": "A clear midnight gradient crossed by slanted meteors, with a cool second "
                           "shower in the distance and faint stars. 60 s loop.",
            "coordinate_mode": "group", "loop_duration": 60.0,
            "layers": [
                _layer("gradient", "midnight", opacity=0.22, axis="y", reverse=True,
                       center=[0.5, 0.5, 0.5]),
                _layer("meteors", "storm", blend="add", direction="custom", custom_dir=[-0.5, -1.0, 0.0],
                       lanes=12, speed=0.35, tail=0.5, density=0.35, chaos=0.5, seed=1,
                       keyframes={"density": _kf((0, 0.2), (30, 0.55), (60, 0.2))}),
                _layer("meteors", "ice", blend="add", opacity=0.6, direction="custom",
                       custom_dir=[-0.35, -1.0, 0.1], lanes=20, speed=0.2, tail=0.8, density=0.2,
                       chaos=0.7, seed=9),
                _layer("sparkle", "white", blend="add", opacity=0.3, density=48.0, density_ratio=0.07,
                       rate=0.3, sharpness=3.0, base=0.0, amplitude=0.9, palette_span=0.0,
                       palette_offset=0.0, seed=44),
            ],
        },
        {
            "id": "preset-galactic-vortex", "name": "Galactic Vortex",
            "description": "A glowing spiral twister cutting through a swirling nebula, with a "
                           "spin that accelerates and relaxes. 40 s loop.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("nebula", "nebula", scale=2.0, speed=0.05, swirl=2.4, warp=1.2, coverage=0.4,
                       stars=0.4, seed=23),
                _layer("vortex", "neon", blend="add", opacity=0.85, axis="y", center=[0.5, 0.5, 0.5],
                       arms=4, twist=2.5, funnel=0.9, turbulence=0.45, seed=3,
                       keyframes={"speed": _kf((0, 0.3), (20, 1.2), (40, 0.3))}),
                _layer("sparkle", "white", blend="add", opacity=0.25, density=48.0, density_ratio=0.07,
                       rate=0.4, sharpness=3.0, base=0.0, amplitude=0.9, palette_span=0.0,
                       palette_offset=0.0, seed=51),
            ],
        },
        {
            "id": "preset-dna-lab", "name": "DNA Lab",
            "description": "Counter-rotating ice-blue and neon helixes with glowing rungs over a cold "
                           "lab backdrop and subtle interference ripples. 30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                _layer("solid", color="#020812"),
                _layer("helix", "ice", blend="add", axis="y", strands=2, turns=2.5, speed=0.3,
                       radius=0.28, thickness=0.05, rungs=12, glow=0.6,
                       keyframes={"turns": _kf((0, 2.0), (15, 3.5), (30, 2.0))}),
                _layer("helix", "neon", blend="add", opacity=0.6, axis="y", strands=2, turns=4.0,
                       speed=-0.2, radius=0.18, thickness=0.035, rungs=0, glow=0.5),
                _layer("interference", "ice", blend="soft_light", opacity=0.5, sources=3,
                       wavelength=0.25, speed=0.12, sharpness=1.5, spread=0.6, drift=0.02,
                       falloff=0.6, seed=4),
            ],
        },
        {
            "id": "preset-confetti-party", "name": "Confetti Party",
            "description": "A drifting candy-colored wash with two depths of falling, fluttering "
                           "confetti pops. 20 s loop.",
            "coordinate_mode": "group", "loop_duration": 20.0,
            "layers": [
                _layer("solid", color="#0a0612"),
                _layer("palette_cycle", "candy", blend="screen", opacity=0.06, cycle_seconds=20.0,
                       axis="diag", span=1.0, offset=0.0),
                _layer("confetti", "party", blend="add", density=6.0, rate=0.9, amount=0.45, size=0.28,
                       fall=0.3, flutter=0.6, seed=3,
                       keyframes={"rate": _kf((0, 0.6), (10, 1.6), (20, 0.6))}),
                _layer("confetti", "candy", blend="add", opacity=0.8, density=4.0, rate=0.6, amount=0.4,
                       size=0.3, fall=0.5, flutter=0.9, seed=27),
            ],
        },
        {
            "id": "preset-ripple-pond", "name": "Ripple Pond",
            "description": "Moonlit pond water with interfering ripples spreading from several "
                           "points and a light sprinkle of raindrops. 40 s loop.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("ocean", "midnight", scale=2.0, speed=0.08, foam=0.1, churn=0.6, seed=3),
                _layer("interference", "ice", blend="screen", opacity=0.65, sources=4, wavelength=0.2,
                       speed=0.18, sharpness=2.2, spread=0.7, drift=0.025, falloff=0.7, seed=6,
                       keyframes={"wavelength": _kf((0, 0.2), (20, 0.32), (40, 0.2))}),
                _layer("rain", "ice", blend="add", opacity=0.4, direction="down", lanes=16, speed=1.4,
                       tail=0.15, density=0.2, splash=0.9, seed=13),
            ],
        },
        {
            "id": "preset-flame-curtains", "name": "Flame Curtains",
            "description": "Glossy, folding curtains of molten color lit from within by real flames "
                           "and rising sparks. 30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                _layer("silk", "lava", direction="right", folds=5.0, speed=0.15, warp=0.9, gloss=0.6,
                       seed=2, keyframes={"folds": _kf((0, 4.0), (15, 7.0), (30, 4.0))}),
                _layer("fire", "fire", blend="overlay", opacity=0.55, scale=2.2, speed=0.9,
                       intensity=1.0, turbulence=1.0, seed=9),
                _layer("embers", "ember", blend="add", opacity=0.8, density=8.0, speed=0.35, size=0.12,
                       amount=0.4, flicker=0.7, sway=0.8, glow=0.0, seed=22),
            ],
        },
        {
            "id": "preset-kaleidoscope-bloom", "name": "Kaleidoscope Bloom",
            "description": "A mirror-folded candy kaleidoscope whose segment count and rotation "
                           "evolve, with expanding rings and a rainbow soft-light wash. 30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                _layer("kaleidoscope", "candy", axis="z", center=[0.5, 0.5, 0.5], segments=6, rotation=0.04,
                       scale=2.5, speed=0.3, contrast=1.6, seed=5,
                       keyframes={"segments": _kf((0, 4), (10, 8), (20, 12), (30, 4), easing="step"),
                                  "rotation": _kf((0, 0.03), (15, -0.06), (30, 0.03))}),
                _layer("radial_pulse", "aurora", blend="overlay", opacity=0.4, origin=[0.5, 0.5, 0.5],
                       wavelength=0.3, speed=0.2, phase=0.0, sharpness=1.5, base=0.1, amplitude=0.9,
                       palette_span=1.0, palette_offset=0.0, palette_cycle_seconds=30.0),
                _layer("palette_cycle", "rainbow", blend="soft_light", opacity=0.45, cycle_seconds=30.0,
                       axis="x", span=1.0, offset=0.0),
            ],
        },
        {
            "id": "preset-storm-front", "name": "Storm Front",
            "description": "Churning storm clouds, slanted heavy rain with splashes and forking "
                           "lightning flashes. 40 s loop.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("noise", "storm", scale=2.2, speed=0.18, octaves=4, offset=[0.0, 0.0, 0.0], seed=4,
                       opacity=0.75),
                _layer("rain", "ice", blend="add", direction="custom",
                       custom_dir=[0.25, -1.0, 0.0], lanes=24, speed=2.2, tail=0.25, density=0.8,
                       splash=0.5, seed=5),
                _layer("lightning", "storm", blend="screen", rate=0.35, decay=0.14, radius=0.35,
                       base=0.0, amplitude=1.0, seed=8,
                       keyframes={"rate": _kf((0, 0.15), (20, 0.8), (40, 0.15))}),
            ],
        },
    ]
    presets.extend(new_presets)
    presets.extend(_audio_kinetic_presets())
    presets.extend(_ledfx_gap_presets())
    presets.extend(_media_presets())
    presets.extend(_reference_presets())
    for e in presets:
        validate_effect(e)
    return presets


def _reference_presets() -> list[dict[str, Any]]:
    """Curated reference looks for the redesigned flagship generators: 2-3 composed layers each,
    an ambient foundation plus a primary movement plus an optional accent/transient, with keyframed
    motion and tuned palettes. All idle visibly without audio and stay well below full-scale clip."""
    return [
        {
            "id": "preset-ref-firelight", "name": "Reference: Firelight",
            "description": "Reference Firelight: irregular, non-periodic flame flicker with rising "
                           "convective tongues and hot cores under a wavy ceiling of dark smoke, "
                           "warm drifting embers and a faint smoky haze. 40 s loop.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("fire", "fire", scale=2.0, speed=0.8, intensity=0.9, turbulence=1.1, draft=0.5,
                       seed=3,
                       keyframes={"intensity": _kf((0, 0.82), (20, 0.98), (40, 0.82)),
                                  "speed": _kf((0, 0.7), (20, 1.0), (40, 0.7))}),
                _layer("embers", "ember", blend="add", opacity=0.7, density=6.5, speed=0.28,
                       size=0.11, amount=0.42, flicker=0.6, sway=0.8, glow=0.18, seed=5),
                _layer("noise", "smoke", blend="soft_light", opacity=0.3, scale=1.6, speed=0.12,
                       octaves=3, offset=[0.0, 0.0, 0.0], seed=7),
            ],
        },
        {
            "id": "preset-ref-thunderstorm", "name": "Reference: Thunderstorm",
            "description": "Reference Thunderstorm: brooding storm clouds roll over the ceiling, "
                           "slanted rain sweeps the room and seeded lightning flashes cut through "
                           "the dark with decaying glow. 40 s loop.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("storm_ceiling", "storm", scale=2.0, speed=0.15, swirl=0.8, coverage=0.8,
                       flash_rate=6.0, flash_strength=0.8, base=0.03, seed=2),
                _layer("rain", "ice", blend="add", opacity=0.55, direction="custom",
                       custom_dir=[0.25, -1.0, 0.0], lanes=22, speed=1.8, tail=0.22, density=0.6,
                       splash=0.4, seed=5),
                _layer("lightning", "storm", blend="screen", opacity=0.8, rate=0.3, decay=0.12,
                       radius=0.3, base=0.0, amplitude=0.9, seed=8,
                       keyframes={"rate": _kf((0, 0.15), (20, 0.55), (40, 0.15))}),
            ],
        },
        {
            "id": "preset-ref-underwater", "name": "Reference: Underwater",
            "description": "Reference Underwater: deep ocean swells with foam and churning water "
                           "lit from above by slow, wavering caustic ribbons, drifting to the rhythm "
                           "of a slow tide. 60 s loop.",
            "coordinate_mode": "group", "loop_duration": 60.0,
            "layers": [
                _layer("ocean", "ocean", scale=2.2, speed=0.1, foam=0.22, churn=0.9, seed=4),
                _layer("caustics", "ocean", blend="screen", opacity=0.5, axis="z", scale=1.1,
                       speed=0.45, warp=0.7, complexity=5, sharpness=1.5, intensity=0.9, base=0.0,
                       seed=9, keyframes={"warp": _kf((0, 0.4), (30, 0.95), (60, 0.4))}),
                _layer("gradient", "midnight", blend="multiply", opacity=0.55, axis="y",
                       reverse=False, center=[0.5, 0.5, 0.5]),
            ],
        },
        {
            "id": "preset-ref-aurora", "name": "Reference: Aurora",
            "description": "Reference Aurora: slanted northern-lights ribbons with crisp glowing "
                           "hems, soft violet veils and fine vertical rays drifting slowly over a "
                           "dark night sky with faint stars. 60 s loop.",
            "coordinate_mode": "group", "loop_duration": 60.0,
            "layers": [
                _layer("solid", color="#02040c"),
                _layer("aurora_curtains", "aurora", blend="add", curtains=3, altitude=0.62,
                       thickness=0.28, fold=2.0, ripple=0.6, rays=9.0, speed=0.22, seed=4,
                       keyframes={"altitude": _kf((0, 0.56), (30, 0.7), (60, 0.56)),
                                  "ripple": _kf((0, 0.45), (20, 0.8), (40, 0.5), (60, 0.45))}),
                _layer("sparkle", "white", blend="add", opacity=0.3, density=48.0, density_ratio=0.06,
                       rate=0.3, sharpness=3.0, base=0.0, amplitude=0.8, palette_span=0.0,
                       palette_offset=0.0, seed=21),
            ],
        },
        {
            "id": "preset-ref-ambient-flow", "name": "Reference: Ambient Flow",
            "description": "Reference Ambient Flow: a gentle, slowly evolving pearl-and-mist wash "
                           "for quiet rooms - breathing palette over the room, a slow spatial wave "
                           "and drifting fog, calm enough to leave on. 90 s loop.",
            "coordinate_mode": "group", "loop_duration": 90.0,
            "layers": [
                _layer("breathe", "pearl", period=18.0, min_brightness=0.28, max_brightness=1.0,
                       phase=0.0, axis="x", palette_span=0.7, palette_offset=0.1,
                       palette_cycle_seconds=90.0,
                       keyframes={"palette_offset": _kf((0, 0.0), (45, 0.35), (90, 0.0))}),
                _layer("wave", "midnight", blend="add", opacity=0.55, direction="right",
                       wavelength=1.1, speed=0.16, sharpness=1.4, phase=0.0, base=0.04, amplitude=0.8,
                       palette_span=0.6, palette_cycle_seconds=90.0,
                       keyframes={"speed": _kf((0, 0.12), (45, 0.22), (90, 0.12))}),
                _layer("fog_bank", "midnight", blend="screen", opacity=0.35, layers=3, scale=2.0,
                       speed=0.12, density=0.45, softness=0.8, glow=0.5, base=0.02, seed=6),
            ],
        },
        {
            "id": "preset-ref-spatial-chase", "name": "Reference: Spatial Chase",
            "description": "Reference Spatial Chase: crisp warm-white light packets chase down the "
                           "room along one axis over a soft deep-blue afterglow, with a second, "
                           "slower aurora sweep rising back through the space. 12 s loop.",
            "coordinate_mode": "group", "loop_duration": 12.0,
            "layers": [
                _layer("solid", color="#040914"),
                _layer("chase", "warm_white", blend="add", direction="right", speed=0.5, count=4,
                       duty=0.3, phase=0.0, base=0.0, amplitude=0.95, palette_span=0.0,
                       palette_cycle_seconds=0.0,
                       keyframes={"speed": _kf((0, 0.42), (6, 0.58), (12, 0.42))}),
                _layer("wipe", "aurora", blend="soft_light", opacity=0.6, direction="up", speed=0.35,
                       width=0.35, phase=0.0, base=0.1, amplitude=0.9, palette_span=0.7,
                       palette_cycle_seconds=12.0,
                       keyframes={"width": _kf((0, 0.25), (6, 0.45), (12, 0.25))}),
            ],
        },
        {
            "id": "preset-ref-embers", "name": "Reference: Embers",
            "description": "Reference Embers: many independent embers drift upward at their own "
                           "speeds, cooling from yellow-white to deep red over a dark room with a "
                           "warm low glow and an occasional brighter spark. 50 s loop.",
            "coordinate_mode": "group", "loop_duration": 50.0,
            "layers": [
                _layer("solid", color="#050200"),
                _layer("embers", "ember", blend="add", density=7.5, speed=0.24, size=0.14,
                       amount=0.5, flicker=0.6, sway=0.75, glow=0.45, seed=11,
                       keyframes={"speed": _kf((0, 0.18), (25, 0.32), (50, 0.18))}),
                _layer("fireflies", "gold", blend="add", opacity=0.35, amount=0.14, size=0.01,
                       drift=0.012, pulse_speed=0.7, glow=0.3, wander=0.15, trail=0.35, base=0.0,
                       seed=14),
            ],
        },
        {
            "id": "preset-ref-spectrum", "name": "Reference: Spectrum",
            "description": "Reference Spectrum: audio-reactive spectrum analyzer - frequency-banded "
                           "bars rise in spectrum colours over a softly scrolling waterfall, with "
                           "a gentle brightness breathing even in silence. 24 s loop.",
            "coordinate_mode": "group", "loop_duration": 24.0,
            "layers": [
                _layer("eq2d", "ice", mode="waterfall", axis="x", up="y", flow="up", history_s=2.6,
                       reactivity=1.4, contrast=1.0, base=0.06),
                _layer("spectrum_bars", "spectrum", blend="add", opacity=0.9, axis="x", up="y",
                       bars=32, gap=0.2, contrast=1.1, stub=0.07, reactivity=1.25, base=0.0,
                       keyframes={"gap": _kf((0, 0.12), (12, 0.3), (24, 0.12))}),
                _layer("breathe", "white", blend="multiply", opacity=0.25, period=6.0,
                       min_brightness=0.8, max_brightness=1.0, phase=0.0, axis="none",
                       palette_span=0.0, palette_offset=0.0, palette_cycle_seconds=0.0),
            ],
        },
        {
            "id": "preset-ref-bass-impact", "name": "Reference: Bass Impact",
            "description": "Reference Bass Impact: audio-reactive low-end punch - bass energy blooms "
                           "from the floor centre in warm ember colours, beat rings ripple outward "
                           "and a soft deep glow keeps the room alive between hits. 20 s loop.",
            "coordinate_mode": "world", "loop_duration": 20.0,
            "layers": [
                _layer("gradient", "midnight", opacity=0.3, axis="y", reverse=False,
                       center=[0.5, 0.5, 0.5]),
                _layer("audio_energy", "ember", blend="add", source="bass", origin=[0.5, 0.0, 0.5],
                       radius=1.25, softness=0.7, beat_boost=0.4, reactivity=0.9, punch=3.0, base=0.12,
                       palette_span=1.0, palette_offset=0.15,
                       keyframes={"radius": _kf((0, 1.05), (10, 1.45), (20, 1.05))}),
                _layer("bass_ripple", "ember", blend="screen", opacity=0.9, origin=[0.5, 0.1, 0.5],
                       radius=1.15, speed=0.8, width=0.1, rings=3, life=1.5, bass_gain=0.6, punch=3.0,
                       base=0.05),
            ],
        },
        {
            "id": "preset-ref-musical-choreography", "name": "Reference: Musical Choreography",
            "description": "Reference Musical Choreography: audio-reactive choreography in depth - "
                           "stereo field washes the left and right edges, beat-locked pings hop over "
                           "a dim grid of keys and a slow wave pulses with the mix. 16 s loop.",
            "coordinate_mode": "group", "loop_duration": 16.0,
            "layers": [
                _layer("solid", color="#04060e"),
                _layer("stereo_field", "candy", blend="add", axis="x", spread=0.5, marker=0.7,
                       reactivity=0.9, punch=2.5, base=0.12, palette_span=1.0),
                _layer("bleep", "aurora", blend="screen", opacity=0.85, shape="cell", axes="xy",
                       pings=2, grid=8, decay=0.25, echo=2, echo_decay=0.5, intensity=0.95,
                       idle_bpm=96.0, base=0.04, seed=5,
                       keyframes={"grid": _kf((0, 6), (8, 10), (16, 6), easing="step")}),
            ],
        },
        {
            "id": "preset-ref-organic-plasma", "name": "Reference: Organic Plasma",
            "description": "Reference Organic Plasma: domain-warped multi-octave plasma in a deep "
                           "nebula palette, with bright flow filaments and slow hypnotic morphing "
                           "layered over a drifting silk sheen. 70 s loop.",
            "coordinate_mode": "group", "loop_duration": 70.0,
            "layers": [
                _layer("plasma", "nebula", scale=1.45, speed=0.14, offset=0.0, contrast=1.25,
                       opacity=0.9,
                       keyframes={"scale": _kf((0, 1.35), (35, 1.65), (70, 1.35)),
                                  "contrast": _kf((0, 1.1), (35, 1.4), (70, 1.1))}),
                _layer("silk", "nebula", blend="screen", opacity=0.22, direction="right", folds=3.0,
                       speed=0.06, warp=0.9, gloss=0.4, seed=12),
            ],
        },
        {
            "id": "preset-ref-cinematic-ambience", "name": "Reference: Cinematic Ambience",
            "description": "Reference Cinematic Ambience: a wide cinematic opening - slow pearl "
                           "caustics ripple over a deep midnight gradient, faint light rays sweep "
                           "across the room and the horizon glows softly. 90 s loop.",
            "coordinate_mode": "group", "loop_duration": 90.0,
            "layers": [
                _layer("gradient", "midnight", axis="y", reverse=False, center=[0.5, 0.5, 0.5],
                       opacity=0.8),
                _layer("caustics", "pearl", blend="screen", opacity=0.4, axis="x", scale=1.0,
                       speed=0.3, warp=0.6, complexity=4, sharpness=1.4, intensity=0.8, base=0.02,
                       seed=5, keyframes={"speed": _kf((0, 0.3), (45, 0.55), (90, 0.3))}),
                _layer("god_rays", "pearl", blend="soft_light", opacity=0.35, plane="xy",
                       origin=[0.35, 1.2, 0.5], rays=7, spread=70.0, width=2.6, speed=0.08,
                       flicker=0.45, haze=0.35, falloff=0.7, base=0.0, seed=4),
            ],
        },
    ]


def _media_presets() -> list[dict[str, Any]]:
    """Spatial picture / GIF and cellular-automaton showcases. They use built-in assets, so they render
    on a fresh install without Pillow or any uploaded file."""
    return [
        {
            "id": "preset-neon-sign", "name": "Neon Sign",
            "description": "A glowing neon sign picture (built-in image) letterboxed on the front wall, with "
                           "a slowly breathing second copy recoloured by the palette as its halo and a gentle "
                           "tube flicker. Swap the asset for your own logo in the Media library. 20 s loop.",
            "coordinate_mode": "group", "loop_duration": 20.0,
            "layers": [
                _layer("solid", color="#030208"),
                _layer("image", asset="builtin:neon-sign", plane="auto", fit="fit", aspect=2.0,
                       sampling="bilinear",
                       keyframes={"brightness": _kf((0, 1.0), (6, 0.88), (6.4, 1.1), (7, 0.9), (12, 1.05),
                                                    (20, 1.0), easing="linear")}),
                _layer("image", "neon", blend="screen", opacity=0.22, asset="builtin:neon-sign", plane="auto",
                       fit="fit", aspect=2.0, palette_mode="palette", brightness=1.2,
                       keyframes={"zoom": _kf((0, 1.0), (10, 1.18), (20, 1.0))}),
            ],
        },
        {
            "id": "preset-gif-wall", "name": "GIF Wall",
            "description": "An animated GIF-style loop (built-in plasma) plays across the plane like a video "
                           "wall, with a hue-remapped, flipped and rotated copy scrolling over it. Upload your "
                           "own GIF and set the asset to play it. 24 s loop.",
            "coordinate_mode": "group", "loop_duration": 24.0,
            "layers": [
                _layer("image", asset="builtin:plasma-loop", plane="auto", fit="fill", aspect=1.0,
                       keyframes={"speed": _kf((0, 0.8), (12, 1.6), (24, 0.8))}),
                _layer("image", "aurora", blend="overlay", opacity=0.55, asset="builtin:plasma-loop",
                       plane="auto", fit="fill", palette_mode="hue", flip_h=True, rotation="90", wrap=True,
                       scroll_x=0.06, speed=0.5, saturation=1.2, sampling="nearest",
                       keyframes={"scroll_y": _kf((0, -0.04), (12, 0.06), (24, -0.04))}),
            ],
        },
        {
            "id": "preset-pixel-marquee", "name": "Pixel Marquee",
            "description": "Crisp pixel-art sprites (built-in strip) scroll endlessly across the plane with a "
                           "speed that ebbs and flows, over a dark backdrop and sparse sparkles. Strips and "
                           "single lights read a row of the picture. 30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                _layer("solid", color="#04030c"),
                _layer("image", asset="builtin:pixel-sprites", plane="auto", fit="fill", aspect=2.0,
                       sampling="nearest", wrap=True, scroll_x=0.12, brightness=1.1, saturation=1.1,
                       keyframes={"scroll_x": _kf((0, 0.08), (15, 0.2), (30, 0.08))}),
                _layer("sparkle", "white", blend="add", opacity=0.25, density=40.0, density_ratio=0.1,
                       rate=0.5, sharpness=3.0, base=0.0, amplitude=0.8, palette_span=0.0,
                       palette_offset=0.0, seed=11),
            ],
        },
        {
            "id": "preset-retro-life", "name": "Retro Life",
            "description": "Conway's Game of Life in green phosphor on a dark board with fading trails and "
                           "pixel gaps, restarting from a fresh seeded board every 240 generations, under a "
                           "faint CRT hum. Seeded and deterministic. 30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                _layer("game_of_life", grid_w=40, grid_h=24, seed=7, rule="conway", step_seconds=0.25,
                       density=0.32, restart_after=240, wrap=True, plane="auto", color_mode="colors",
                       alive_color="#62ff7c", dead_color="#020a05", background="#000000", trail=0.72,
                       gap=0.5,
                       keyframes={"trail": _kf((0, 0.6), (15, 0.82), (30, 0.6))}),
                _layer("breathe", "white", blend="multiply", period=5.0, min_brightness=0.82,
                       max_brightness=1.0, phase=0.0, axis="none", palette_span=0.0, palette_offset=0.0,
                       palette_cycle_seconds=0.0),
            ],
        },
        {
            "id": "preset-life-bloom", "name": "Life Bloom",
            "description": "HighLife blooms coloured by cell age (newborn to veteran through the palette) "
                           "with long glowing trails, plus a slower Seeds layer in warm embers added on "
                           "top. Wraps around the edges; restarts regularly. 40 s loop.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("game_of_life", "aurora", grid_w=36, grid_h=24, seed=21, rule="highlife",
                       step_seconds=0.4, density=0.27, restart_after=200, wrap=True, plane="auto",
                       color_mode="age", dead_color="#010208", trail=0.86, gap=0.0,
                       keyframes={"brightness": _kf((0, 0.75), (20, 1.0), (40, 0.75))}),
                _layer("game_of_life", "ember", blend="add", opacity=0.45, grid_w=24, grid_h=16, seed=5,
                       rule="seeds", step_seconds=0.6, density=0.08, restart_after=60, wrap=True,
                       plane="auto", color_mode="position", dead_color="#000000", trail=0.5, gap=0.0),
            ],
        },
    ]


def _ledfx_gap_presets() -> list[dict[str, Any]]:
    """Showcases for the number / filter / magnitude / multi_bar / bar / bleep generators."""
    return [
        {
            "id": "preset-matrix-clock", "name": "Matrix Clock",
            "description": "Pixel-font clock (HH:MM, blinking colon) on the front wall over a slow neon "
                           "glow. Set the layer's Start (seconds since midnight) to the time you want and "
                           "Target width/height to your matrix's aspect. Effect time, not the wall clock. "
                           "60 s loop.",
            "coordinate_mode": "group", "loop_duration": 60.0,
            "layers": [
                _layer("palette_cycle", "midnight", cycle_seconds=60.0, axis="diag", span=0.8, offset=0.0,
                       opacity=0.6),
                _layer("number", "neon", mode="clock", plane="xy", aspect=2.0, height=0.7, fit_width=0.9,
                       spacing=1, start=43200.0, count_rate=1.0, blink=True, seconds=False, softness=0.3,
                       base=0.0, palette_span=0.6, palette_offset=0.2, blend="add",
                       keyframes={"palette_offset": _kf((0, 0.1), (30, 0.6), (60, 0.1))}),
            ],
        },
        {
            "id": "preset-marquee-ticker", "name": "Marquee Ticker",
            "description": "Rainbow marquee text scrolling across the front wall; edit the text on the "
                           "layer. 40 s loop.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("solid", color="#04030c"),
                _layer("number", "rainbow", mode="text", text="CHROMAFLOW", plane="xy", aspect=2.0,
                       height=0.55, fit_width=0.0, spacing=1, scroll_speed=7.0, softness=0.2, base=0.0,
                       palette_span=1.0, palette_offset=0.0, blend="add"),
                _layer("sparkle", "white", blend="add", opacity=0.25, density=40.0, density_ratio=0.1,
                       rate=0.5, sharpness=3.0, base=0.0, amplitude=0.8, palette_span=0.0,
                       palette_offset=0.0, seed=5),
            ],
        },
        {
            "id": "preset-magnitude-glow", "name": "Magnitude Glow",
            "description": "Audio-reactive. The spectrum's magnitude as a smooth heat strip along the room "
                           "with a peak-hold ghost, radial band sectors around the centre and a beat flash. "
                           "Idles as a slow shimmer. 30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                _layer("magnitude", "spectrum", axis="x", bands=24, smooth=0.75, floor=0.04, contrast=1.0,
                       ghost=0.55, hold_s=1.5, fade_axis="y", fade_origin=0.0, depth_fade=0.45,
                       color_mode="position", reactivity=1.4, base=0.16, palette_span=1.0,
                       keyframes={"smooth": _kf((0, 0.5), (15, 0.9), (30, 0.5))}),
                _layer("multi_bar", "neon", blend="add", opacity=0.55, layout="radial", plane="xz",
                       origin=[0.5, 0.5, 0.5], radius=0.55, bars=10, source_mode="spectrum", gap=0.2,
                       cap=True, track=0.04, idle_level=0.4, reactivity=1.2, punch=2.0),
            ],
        },
        {
            "id": "preset-keybeat-club", "name": "Keybeat Club",
            "description": "Audio-reactive. A beat-hopping bar sweeps the room, grid cells light like "
                           "pressed keys on every beat with fading echoes, and five band meters stand "
                           "under it. Free-runs at ~100 BPM when silent. Contains flashing. 24 s loop.",
            "coordinate_mode": "group", "loop_duration": 24.0,
            "layers": [
                _layer("solid", color="#05020d"),
                _layer("multi_bar", "spectrum", blend="add", opacity=0.6, layout="axis", axis="x", up="y",
                       bars=5, source_mode="bands", gap=0.18, segments=12, cap=True, track=0.05,
                       idle_level=0.35, reactivity=1.3, punch=2.5),
                _layer("bleep", "candy", blend="add", shape="cell", axes="xy", pings=2, grid=8,
                       decay=0.25, echo=2, echo_decay=0.5, intensity=1.0, idle_bpm=100.0, base=0.03, seed=7,
                       keyframes={"grid": _kf((0, 6), (12, 10), (24, 6), easing="step")}),
                _layer("bar", "party", blend="screen", opacity=0.7, shape="slab", axis="x", motion="glide",
                       step=0.19, pingpong=True, size=0.1, size_from_level=0.6, flash=1.0, hold=0.25,
                       idle_bpm=100.0, base=0.0),
            ],
        },
        {
            "id": "preset-sunrise-grade", "name": "Sunrise Grade",
            "description": "A sunset gradient colour-graded in real time: the filter layer rotates hue, "
                           "breathes saturation and contrast and tints the whole picture. 60 s loop.",
            "coordinate_mode": "group", "loop_duration": 60.0,
            "layers": [
                _layer("gradient", "sunset", axis="y", reverse=False, center=[0.5, 0.5, 0.5]),
                _layer("filter", "aurora", blend="overlay", opacity=0.55, source="palette", axis="diag",
                       palette_span=1.2, palette_offset=0.0, palette_cycle_seconds=45.0, hue_shift=0.0,
                       hue_speed=6.0, saturation=1.2, brightness=1.0, contrast=1.15, gamma=1.0,
                       tint_amount=0.0, invert=False, posterize=0,
                       keyframes={"saturation": _kf((0, 0.7), (30, 1.6), (60, 0.7)),
                                  "tint_amount": _kf((0, 0.0), (30, 0.5), (60, 0.0))}),
                _layer("sparkle", "warm_white", blend="add", opacity=0.3, density=30.0, density_ratio=0.15,
                       rate=0.4, sharpness=3.0, base=0.0, amplitude=0.8, palette_span=0.0,
                       palette_offset=0.0, seed=2),
            ],
        },
    ]


def _audio_kinetic_presets() -> list[dict[str, Any]]:
    """Audio-reactive, kinetic and spatial showcases. Each renders a lit idle state without audio."""
    return [
        {
            "id": "preset-lava-lamp", "name": "Lava Lamp",
            "description": "Slow wax blobs rising, merging and sinking in warm liquid. Best on panels, "
                           "walls or a whole room. 60 s loop.",
            "coordinate_mode": "group", "loop_duration": 60.0,
            "layers": [
                _layer("lava_lamp", "lava", axis="y", blobs=7, size=0.16, speed=0.05, spread=0.85,
                       softness=0.5, glow=0.35, seed=3,
                       keyframes={"size": _kf((0, 0.14), (30, 0.19), (60, 0.14))}),
            ],
        },
        {
            "id": "preset-smoke-machine", "name": "Smoke Machine",
            "description": "Grey plumes curl up from the floor while colored moving-head beams cut "
                           "through the haze. 40 s loop.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("smoke", "smoke", opacity=0.5, scale=2.6, speed=0.3, curl=0.6, density=0.75,
                       dissipate=0.4, glow=0.15, seed=4),
                _layer("searchlights", "laser", blend="add", beams=4, origin=[0.5, 1.0, 0.5], spacing=0.8,
                       width=18.0, speed=0.12, softness=0.6, haze=0.35, base=0.0, seed=2,
                       keyframes={"sweep": _kf((0, 0.25), (20, 0.6), (40, 0.25))}),
            ],
        },
        {
            "id": "preset-soap-bubble", "name": "Soap Bubble",
            "description": "Iridescent thin-film colors swirling and draining like the skin of a bubble. "
                           "60 s loop.",
            "coordinate_mode": "group", "loop_duration": 60.0,
            "layers": [
                _layer("soap", color_mode="film", scale=1.6, speed=0.12, swirl=0.8, bands=1.8, drain=0.5,
                       sheen=0.4, seed=5,
                       keyframes={"bands": _kf((0, 1.4), (30, 2.6), (60, 1.4))}),
            ],
        },
        {
            "id": "preset-hypno-rings", "name": "Hypno Rings",
            "description": "Petalled rings streaming out of the center in party colors, breathing between "
                           "circles and flowers. 24 s loop.",
            "coordinate_mode": "group", "loop_duration": 24.0,
            "layers": [
                _layer("concentric", "party", shape="circle", axis="z", center=[0.5, 0.5, 0.5], rings=3.5,
                       speed=0.6, sharpness=1.4, petals=6, color_step=0.13, base=0.02,
                       keyframes={"petal_depth": _kf((0, 0.0), (12, 0.35), (24, 0.0))}),
            ],
        },
        {
            "id": "preset-ring-of-fire", "name": "Ring of Fire",
            "description": "Glowing heat streams outward from the center of a wall or panel under "
                           "slowly spinning embers. 30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                # Radial maps the distance from the center onto X, so "right" flows outward. Y is the
                # angle; mirroring it hides the seam where it wraps.
                {**_layer("scroll", "ember", mode="noise", direction="right", speed=0.45, scale=3.0,
                          contrast=2.2, seed=6), "transform": {"radial": "z", "mirror": "y"}},
                {**_layer("gradient", "fire", blend="multiply", axis="x", reverse=True,
                          center=[0.5, 0.5, 0.5]), "transform": {"radial": "z"}},
                {**_layer("embers", "gold", blend="add", opacity=0.8, density=9.0, speed=0.2, size=0.14,
                          amount=0.4, flicker=0.7, sway=0.8, glow=0.0, seed=12),
                 "transform": {"rotate_axis": "z", "spin": 0.03}},
            ],
        },
        {
            "id": "preset-mist-valley", "name": "Mist Valley",
            "description": "Cold mist banks roll through a moonlit valley while a few bokeh lights drift "
                           "above them. 90 s loop.",
            "coordinate_mode": "group", "loop_duration": 90.0,
            "layers": [
                _layer("fog_bank", "midnight", axis="y", layers=4, scale=2.2, speed=0.1, density=0.65,
                       softness=0.5, glow=0.7, base=0.02, seed=7,
                       keyframes={"density": _kf((0, 0.55), (45, 0.8), (90, 0.55))}),
                _layer("bokeh", "ice", blend="screen", opacity=0.45, size=0.06, density=5, drift=0.02,
                       sway=0.5, definition=0.5, depth=0.8, twinkle=0.35, base=0.0, seed=3),
            ],
        },
        {
            "id": "preset-god-rays-cathedral", "name": "God Rays Cathedral",
            "description": "Golden sunbeams pour through cathedral haze, with dust motes glittering where "
                           "they cross the shafts. 60 s loop.",
            "coordinate_mode": "group", "loop_duration": 60.0,
            "layers": [
                _layer("god_rays", "gold", plane="xy", origin=[0.3, 1.25, 0.5], rays=10, spread=85.0,
                       width=3.2, speed=0.07, flicker=0.4, haze=0.35, falloff=0.7, base=0.02, seed=4,
                       keyframes={"haze": _kf((0, 0.25), (30, 0.5), (60, 0.25))}),
                _layer("dust_motes", "warm_white", blend="add", opacity=0.8, amount=0.55, size=0.02,
                       drift=0.01, shimmer=0.7, beam_width=0.18, beam_strength=0.9, base=0.0, seed=5),
            ],
        },
        {
            "id": "preset-snowfall-quiet", "name": "Quiet Snowfall",
            "description": "Soft parallax snow drifting through a still blue night under a faint icy "
                           "mist. 60 s loop.",
            "coordinate_mode": "group", "loop_duration": 60.0,
            "layers": [
                _layer("fog_bank", "midnight", layers=2, scale=1.6, speed=0.04, density=0.35, softness=0.9,
                       glow=0.4, base=0.03, seed=11),
                _layer("snowfall", "ice", blend="add", density=28, speed=0.1, sway=0.9, size=0.013,
                       depth=0.85, glow=0.25, wind=0.25, base=0.0, seed=2,
                       keyframes={"wind": _kf((0, 0.1), (30, 0.5), (60, 0.1))}),
            ],
        },
        {
            "id": "preset-caustic-lagoon", "name": "Caustic Lagoon",
            "description": "Sunlight rippling on a lagoon floor, with a slow warm shimmer on the horizon "
                           "above. 80 s loop.",
            "coordinate_mode": "group", "loop_duration": 80.0,
            "layers": [
                _layer("caustics", "ocean", axis="z", scale=1.25, speed=0.6, warp=0.5, complexity=5,
                       sharpness=1.6, intensity=1.0, base=0.03, seed=9,
                       keyframes={"warp": _kf((0, 0.5), (40, 1.0), (80, 0.5))}),
                _layer("heat_haze", "sunset", blend="screen", opacity=0.3, horizon=0.12, scale=2.0,
                       speed=0.25, shimmer=0.6, glow=0.5, rise=0.8, base=0.0, seed=2),
            ],
        },
        {
            "id": "preset-bass-cathedral", "name": "Bass Cathedral",
            "description": "Audio-reactive. Bass blooms up from the floor centre like organ pipes while beat "
                           "rings roll outward through the room and a spectrum ring crowns the ceiling. "
                           "Idles as a slow violet glow. 24 s loop.",
            "coordinate_mode": "world", "loop_duration": 24.0,
            "layers": [
                _layer("solid", color="#0b0420"),
                _layer("audio_energy", "nebula", blend="add", source="bass", origin=[0.5, 0.0, 0.5],
                       radius=1.3, softness=0.7, beat_boost=0.4, reactivity=0.9, punch=3.0, base=0.16,
                       palette_span=1.0, palette_offset=0.15,
                       keyframes={"radius": _kf((0, 1.1), (12, 1.5), (24, 1.1))}),
                _layer("bass_ripple", "neon", blend="screen", opacity=0.9, origin=[0.5, 0.1, 0.5],
                       radius=1.1, speed=0.8, width=0.1, rings=3, life=1.5, bass_gain=0.6, punch=3.0, base=0.06),
                _layer("spectrum_bars", "spectrum", blend="add", opacity=0.45, layout="ring", plane="xz",
                       origin=[0.5, 0.5, 0.5], radius=0.55, bars=32, gap=0.15, stub=0.1, base=0.0),
            ],
        },
        {
            "id": "preset-spectrum-wall", "name": "Spectrum Wall",
            "description": "Audio-reactive. A full-wall spectrum analyzer - frequency left to right, height "
                           "up the wall - over a scrolling spectrogram waterfall. 20 s loop.",
            "coordinate_mode": "group", "loop_duration": 20.0,
            "layers": [
                _layer("eq2d", "ice", mode="waterfall", axis="x", up="y", flow="up", history_s=2.5,
                       reactivity=1.5, contrast=1.0, base=0.06),
                _layer("spectrum_bars", "spectrum", blend="add", axis="x", up="y", bars=32, gap=0.18,
                       stub=0.08, reactivity=1.3, base=0.0,
                       keyframes={"gap": _kf((0, 0.12), (10, 0.3), (20, 0.12))}),
                _layer("breathe", "white", blend="multiply", opacity=0.3, period=4.0, min_brightness=0.7,
                       max_brightness=1.0, phase=0.0, axis="none", palette_span=0.0, palette_offset=0.0,
                       palette_cycle_seconds=0.0),
            ],
        },
        {
            "id": "preset-beat-riot", "name": "Beat Riot",
            "description": "Audio-reactive. Every beat fires a sweeping strobe, a colour-stepping pulse, "
                           "expanding rings and a burst of sparks. Free-running pulse keeps it alive in "
                           "silence. Contains strobing; use with care. 16 s loop.",
            "coordinate_mode": "group", "loop_duration": 16.0,
            "layers": [
                _layer("pulse", "party", sync="beat", shape="decay", period=0.6, floor=0.06, spread=0.5,
                       color_step=0.17, palette_span=0.3),
                _layer("bass_ripple", "laser", blend="add", opacity=0.8, origin=[0.5, 0.5, 0.5], radius=1.0,
                       speed=1.1, width=0.08, rings=4, life=1.0, bass_gain=0.8, punch=3.0, base=0.0),
                _layer("onset_sparks", "party", blend="add", opacity=0.9, sparks=18, speed=2.0, size=0.06,
                       life=0.9, flash=0.15, base=0.12, seed=4),
                _layer("strobe", "white", blend="add", opacity=0.35, sync="beat", beat_decay=0.08,
                       spread=1.0, intensity=0.9, base=0.0),
            ],
        },
        {
            "id": "preset-stereo-horizon", "name": "Stereo Horizon",
            "description": "Audio-reactive. A dusk horizon whose left and right edges glow with each "
                           "channel, a balance marker slides between them and sound ripples out across "
                           "the room. 30 s loop.",
            "coordinate_mode": "world", "loop_duration": 30.0,
            "layers": [
                _layer("gradient", "midnight", axis="y", reverse=True, center=[0.5, 0.5, 0.5]),
                _layer("stereo_field", "candy", blend="add", axis="x", spread=0.5, marker=0.9,
                       reactivity=0.9, punch=3.5, base=0.14, palette_span=1.0),
                _layer("audio_wave", "aurora", blend="screen", opacity=0.55, propagation="axis", axis="x",
                       origin=[0.5, 0.5, 0.5], radius=0.7, speed=0.9, cycles=2.0, drift=0.2,
                       reactivity=1.2, base=0.05,
                       keyframes={"cycles": _kf((0, 1.5), (15, 3.0), (30, 1.5))}),
            ],
        },
        {
            "id": "preset-vu-pillars", "name": "VU Pillars",
            "description": "Audio-reactive. Frequency bands spread along the room as pillars; each pillar "
                           "is filled floor-to-ceiling like an LED VU meter with a peak-hold marker. "
                           "20 s loop.",
            "coordinate_mode": "group", "loop_duration": 20.0,
            "layers": [
                _layer("audio_power", "spectrum", layout="axis", axis="x", reverse=False, spread=0.6,
                       contrast=1.0, reactivity=1.4, base=0.4),
                _layer("vu_meter", "vu", blend="multiply", source="level", axis="y", segments=18,
                       segment_gap=0.25, softness=0.05, peak_marker=True, track=0.3, reactivity=1.1, punch=3.0),
                _layer("vu_meter", "vu", blend="add", opacity=0.45, source="bass", axis="y", mirror=True,
                       center=0.5, segments=0, softness=0.08, peak_marker=False, track=0.0, reactivity=0.9, punch=4.0),
            ],
        },
        {
            "id": "preset-onset-sparks", "name": "Onset Sparks",
            "description": "Audio-reactive. Each detected onset throws a shower of sparks from the middle "
                           "of the room in party colours, with a gold second shower and a soft beat pulse. "
                           "Twinkles gently when silent. 20 s loop.",
            "coordinate_mode": "group", "loop_duration": 20.0,
            "layers": [
                _layer("solid", color="#07040f"),
                _layer("onset_sparks", "party", blend="add", sparks=16, speed=1.5, size=0.07, life=1.1,
                       scatter=0.2, gravity=0.3, flash=0.18, base=0.16, seed=2),
                _layer("onset_sparks", "gold", blend="add", opacity=0.7, origin=[0.5, 0.0, 0.5], sparks=10,
                       speed=2.1, size=0.05, life=1.3, scatter=0.5, gravity=0.6, flash=0.0, base=0.0, seed=7),
                _layer("pulse", "aurora", blend="screen", opacity=0.25, sync="beat", shape="decay",
                       period=0.8, floor=0.0, spread=0.6, color_step=0.1, palette_span=0.5),
            ],
        },
        {
            "id": "preset-neon-melt", "name": "Neon Melt",
            "description": "Kinetic. Neon paint drips down every surface at ragged speeds over a drifting "
                           "noise wash, with a slow colour pulse rolling through the room. 30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                _layer("scroll", "nebula", mode="noise", direction="up", speed=0.08, scale=1.8, contrast=1.8, seed=3),
                _layer("melt", "neon", blend="add", axis="y", columns=18, bands=2.0, speed=0.22,
                       viscosity=0.6, sharpness=2.4, base=0.03, palette_span=1.0,
                       keyframes={"speed": _kf((0, 0.15), (15, 0.35), (30, 0.15))}),
                _layer("pulse", "candy", blend="soft_light", opacity=0.4, shape="sine", period=6.0,
                       floor=0.3, spread=0.8, color_step=0.0, palette_span=0.5),
            ],
        },
        {
            "id": "preset-twirl-tunnel", "name": "Twirl Tunnel",
            "description": "Kinetic with an audio bloom. A rainbow spiral twists down the room's Z axis "
                           "through a wobbling ring tunnel while loud passages bloom from the centre. "
                           "30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                _layer("twirl", "rainbow", axis="z", center=[0.5, 0.5, 0.5], arms=3, twist=4.0, pitch=1.5,
                       speed=0.18, sharpness=1.4, contrast=0.8, falloff=0.3, radius=1.0, palette_span=1.0,
                       keyframes={"twist": _kf((0, 2.5), (15, 6.0), (30, 2.5))}),
                _layer("wobble", "neon", blend="overlay", opacity=0.55, pattern="rings", center=[0.5, 0.5, 0.5],
                       count=5.0, amplitude=0.1, frequency=1.6, speed=0.5, sharpness=1.5, base=0.1),
                _layer("audio_energy", "aurora", blend="screen", opacity=0.6, source="level",
                       origin=[0.5, 0.5, 0.5], radius=0.8, reactivity=1.0, punch=3.0, beat_boost=0.4, base=0.0),
            ],
        },
        {
            "id": "preset-wobble-room", "name": "Wobble Room",
            "description": "Kinetic. Jelly-like stripes and rings wobble through all three axes with "
                           "orbiting, smeared light blobs gliding over the top. 40 s loop.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("wobble", "ocean", pattern="stripes", axis="x", count=4.0, amplitude=0.14,
                       frequency=1.4, speed=0.35, sharpness=1.5, base=0.05,
                       keyframes={"amplitude": _kf((0, 0.08), (20, 0.22), (40, 0.08))}),
                _layer("wobble", "aurora", blend="screen", opacity=0.5, pattern="grid", count=3.0,
                       amplitude=0.1, frequency=2.2, speed=-0.3, sharpness=2.0, base=0.0),
                _layer("fade", "sunset", blend="add", opacity=0.7, orbiters=3, orbit=0.38, speed=0.12,
                       size=0.16, trail=1.8, decay=0.8, fade_seconds=20.0, base=0.0, seed=5),
            ],
        },
        {
            "id": "preset-glitch-storm", "name": "Glitch Storm",
            "description": "Kinetic with beat triggers. A scrolling laser palette is shredded into jumping, "
                           "blacked-out and static-filled blocks - on a timer when silent, on every beat "
                           "when music plays - with storm lightning. Contains flashing. 24 s loop.",
            "coordinate_mode": "group", "loop_duration": 24.0,
            "layers": [
                _layer("glitch", "laser", axis="x", trigger="time", blocks=18, rate=7.0, amount=0.5,
                       density=0.4, shift=0.7, noise=0.5, base_speed=0.06, span=1.0, seed=3,
                       keyframes={"density": _kf((0, 0.25), (12, 0.6), (24, 0.25))}),
                _layer("glitch", "neon", blend="add", opacity=0.55, axis="y", trigger="beat", blocks=12,
                       rate=14.0, burst_len=0.3, density=0.5, shift=0.9, noise=0.6, base_speed=0.0,
                       span=0.5, seed=9),
                _layer("lightning", "storm", blend="screen", opacity=0.3, rate=0.3, decay=0.1, radius=0.35,
                       base=0.0, amplitude=1.0, seed=2),
            ],
        },
        {
            "id": "preset-pitch-aurora", "name": "Pitch Aurora",
            "description": "Audio-reactive. Aurora curtains drift overhead while a pitch tracker paints "
                           "the dominant note's colour and harmonics along the room, with the stereo "
                           "image tinting each side. 40 s loop.",
            "coordinate_mode": "group", "loop_duration": 40.0,
            "layers": [
                _layer("aurora_curtains", "aurora", curtains=3, altitude=0.62, thickness=0.3, fold=2.0,
                       ripple=0.6, rays=9.0, speed=0.18, seed=6, opacity=0.8),
                _layer("audio_pitch", "rainbow", blend="add", axis="x", color_mode="pitch_class", width=0.07,
                       harmonics=3, reactivity=1.8, base=0.1, palette_span=1.0),
                _layer("stereo_field", "ice", blend="screen", opacity=0.35, axis="x", spread=0.4, marker=0.4,
                       reactivity=1.2, base=0.05),
            ],
        },
        {
            "id": "preset-crawler-highway", "name": "Crawler Highway",
            "description": "Kinetic with a beat-lit road. Light packets crawl and ping-pong along the "
                           "room in lanes with long tails, bouncing packets ricochet in 3D and the road "
                           "markings scroll underneath. 30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                _layer("scroll", "midnight", mode="bands", direction="right", speed=0.25, repeat=6.0,
                       duty=0.35, softness=0.1, base=0.12, palette_offset=0.2),
                _layer("crawler", "laser", blend="add", direction="right", heads=6, speed=0.28, variation=0.4,
                       tail=0.2, head_size=0.02, loop="wrap", alternate=True, lane_width=0.5, base=0.0, seed=4),
                _layer("bounce", "candy", blend="add", opacity=0.6, mode="room", balls=3, speed=0.5,
                       size=0.12, trail=0.5, trail_steps=6, trail_decay=0.6, base=0.0, seed=8),
            ],
        },
        {
            "id": "preset-waterfall-room", "name": "Waterfall Room",
            "description": "Audio-reactive. The spectrogram waterfall flows away along the room's depth "
                           "axis (frequency on X) under bass-driven rings from the floor. 30 s loop.",
            "coordinate_mode": "group", "loop_duration": 30.0,
            "layers": [
                _layer("eq2d", "spectrum", mode="waterfall", axis="x", up="z", flow="up", history_s=2.8,
                       reactivity=1.5, contrast=0.9, base=0.14),
                _layer("bass_ripple", "ice", blend="screen", opacity=0.6, origin=[0.5, 0.0, 0.5], radius=1.0,
                       speed=0.9, width=0.1, rings=3, life=1.3, bass_gain=0.6, punch=3.0, base=0.0),
            ],
        },
    ]
