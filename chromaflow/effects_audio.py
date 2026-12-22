"""Audio-reactive, spatially aware generators.

Every generator here reads ``ctx.audio`` (an immutable :class:`~chromaflow.audio.AudioSnapshot`)
and lays its response out in the *normalised effect coordinate space* (``ctx.coords``):
frequency bands are spread along an axis or radius, ripples and sparks radiate from a
normalised ``origin``, level meters fill along an axis, and so on. Targets can therefore be a
single strip, a whole group or the whole room (world mode) and the audio response adapts to
the real fixture placement.

All generators are pure functions of ``(coords, t, params, palette, audio)``: no hidden state,
vectorised over pixels (loops only run over a handful of bands/rings/sparks). With silence
(``audio=None`` / disabled) each one renders a deterministic *idle* state (base glow, ambient
motion) so a scene never goes black or produces NaNs just because no audio is flowing.
"""

from __future__ import annotations

import math

import numpy as np

from .audio import BAND_NAMES, BEAT_NEVER, HISTORY_RATE_HZ, HISTORY_ROWS, SPECTRUM_BINS, AudioSnapshot
from .effects import (
    _AXIS_INDEX,
    _AXIS_OPTIONS,
    _TWO_PI,
    Ctx,
    Generator,
    P_bool,
    P_int,
    P_number,
    P_select,
    P_vec3,
    _gauss,
    _hash01,
    _lattice_hash,
    _register,
    _scaled,
    _smooth01,
    sample_palette,
    splat,
)

_SOURCE_OPTIONS = [
    {"value": "level", "label": "Overall level"},
    {"value": "peak", "label": "Peak"},
    {"value": "bass", "label": "Bass"},
    {"value": "low_mid", "label": "Low mid"},
    {"value": "mid", "label": "Mid"},
    {"value": "high_mid", "label": "High mid"},
    {"value": "treble", "label": "Treble"},
    {"value": "left", "label": "Left channel"},
    {"value": "right", "label": "Right channel"},
]
_PLANE_OPTIONS = [
    {"value": "xz", "label": "Floor / ceiling (X/Z)"},
    {"value": "xy", "label": "Front wall (X/Y)"},
    {"value": "zy", "label": "Side wall (Z/Y)"},
]
_PLANE_AXES = {"xz": (0, 2), "xy": (0, 1), "zy": (2, 1)}
_SQRT3 = math.sqrt(3.0)


def _source(a: AudioSnapshot, name: str) -> float:
    if name == "level":
        return a.level
    if name == "peak":
        return a.peak
    if name == "left":
        return a.left
    if name == "right":
        return a.right
    return a.band(name)


def _drive(a: AudioSnapshot, p: dict, name: str) -> float:
    """Source level with its dynamics expanded by ``punch``.

    Levels are dB-scaled, so ordinary music hovers in the top third of 0..1; used directly, meters
    and washes sit near full scale and barely move. 1 is neutral, 2-4 suits most music.
    """
    return float(np.clip(_source(a, name), 0.0, 1.0)) ** p["punch"]


def _punch_param() -> dict:
    return P_number("punch", "Punch (dynamics)", 1.0, 0.5, 5.0, 0.1)


def _origin(p: dict) -> np.ndarray:
    return np.asarray(p["origin"], dtype=float)


def _dist(coords: np.ndarray, origin: np.ndarray) -> np.ndarray:
    return np.linalg.norm(coords - origin, axis=1)


def _coord(coords: np.ndarray, axis: str, reverse: bool = False) -> np.ndarray:
    c = coords[:, _AXIS_INDEX[axis][0]]
    return 1.0 - c if reverse else c


def _empty(ctx: Ctx) -> np.ndarray | None:
    return np.zeros((0, 3)) if len(ctx.coords) == 0 else None


def _pal(ctx: Ctx, pos: np.ndarray | float) -> np.ndarray:
    return sample_palette(ctx.palette, np.clip(pos, 0.0, 1.0))


def _common_audio_params(base: float = 0.1, reactivity: float = 1.5) -> list[dict]:
    return [
        P_number("reactivity", "Reactivity", reactivity, 0.1, 4.0, 0.05),
        P_number("base", "Idle glow", base, 0.0, 1.0, 0.01),
    ]


# --------------------------------------------------------------------------- generators


def _g_audio_energy(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    if (z := _empty(ctx)) is not None:
        return z
    e = _drive(a, p, p["source"]) + p["beat_boost"] * a.beat_envelope(0.18)
    drive = float(np.clip(e * p["reactivity"], 0.0, 1.5))
    dn = _dist(ctx.coords, _origin(p)) / max(p["radius"], 1e-3)
    fall = (1.0 - _smooth01(dn)) ** (0.4 + 2.2 * (1.0 - p["softness"]))
    b = np.clip(p["base"] * (0.4 + 0.6 * fall) + drive * fall, 0.0, 1.0)
    pos = p["palette_offset"] + p["palette_span"] * (0.35 * np.clip(dn, 0.0, 1.0) + 0.65 * min(e, 1.0))
    return _scaled(_pal(ctx, pos), b)


def _g_audio_power(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    if (z := _empty(ctx)) is not None:
        return z
    if p["layout"] == "radial":
        pos = np.clip(_dist(ctx.coords, _origin(p)) / max(p["radius"], 1e-3), 0.0, 1.0)
    else:
        pos = _coord(ctx.coords, p["axis"], p["reverse"])
    nb = len(BAND_NAMES)
    centers = (np.arange(nb) + 0.5) / nb
    width = max(p["spread"], 0.05) * (1.0 / nb)
    w = np.exp(-np.square((pos[:, None] - centers[None, :]) / width))  # (N, bands)
    wsum = np.maximum(w.sum(axis=1), 1e-9)
    energy = np.array([a.band(n) for n in BAND_NAMES]) ** p["contrast"]
    drive = (w @ energy) / wsum
    b = np.clip(p["base"] + p["reactivity"] * drive * (1.0 - p["base"]), 0.0, 1.0)
    cpos = (w @ centers) / wsum
    return _scaled(_pal(ctx, cpos), b)


def _bar_profile(f: np.ndarray, bars: int, gap: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-pixel (column index, centre position 0..1, cell mask) for ``bars`` equal columns."""
    cell = np.clip(f, 0.0, 1.0 - 1e-9) * bars
    col = np.floor(cell).astype(int)
    frac = cell - col
    edge = 0.5 - np.abs(frac - 0.5)
    mask = _smooth01((edge - 0.5 * gap) / 0.05) if gap > 0 else np.ones(len(f))
    return col, (col + 0.5) / bars, mask


def _g_spectrum_bars(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    if (z := _empty(ctx)) is not None:
        return z
    bars = int(p["bars"])
    if p["layout"] == "ring":
        ia, ib = _PLANE_AXES[p["plane"]]
        o = _origin(p)
        ra, rb = ctx.coords[:, ia] - o[ia], ctx.coords[:, ib] - o[ib]
        f = (np.arctan2(rb, ra) / _TWO_PI) % 1.0
        v = np.hypot(ra, rb) / max(p["radius"], 1e-3)
    else:
        f = _coord(ctx.coords, p["axis"], p["reverse"])
        v = _coord(ctx.coords, p["up"])
    col, centers, mask = _bar_profile(f, bars, p["gap"])
    bar_pos = (np.arange(bars) + 0.5) / bars
    bar_pos = np.abs(2.0 * bar_pos - 1.0) if p["mirror"] else bar_pos
    amps = np.clip(a.sample_spectrum(bar_pos) * p["reactivity"], 0.0, 1.0) ** p["contrast"]
    amp = np.maximum(amps[col], p["stub"])
    lit = _smooth01((amp - v) / 0.05)
    shade = 0.55 + 0.45 * np.clip(v / np.maximum(amp, 1e-3), 0.0, 1.0)
    pos = p["palette_offset"] + p["palette_span"] * (np.abs(2.0 * centers - 1.0) if p["mirror"] else centers)
    col_rgb = _pal(ctx, pos)
    bg = p["base"] * np.ones(len(f))
    b = np.maximum(lit * mask * shade, bg)
    return _scaled(col_rgb, np.clip(b, 0.0, 1.0))


def _sample_history(hist: np.ndarray, row: np.ndarray, colf: np.ndarray) -> np.ndarray:
    """Bilinear lookup in the (rows, bins) spectrum history, vectorised."""
    rows, bins = hist.shape
    r = np.clip(row, 0.0, rows - 1.0)
    c = np.clip(colf, 0.0, 1.0) * (bins - 1)
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    r1, c1 = np.minimum(r0 + 1, rows - 1), np.minimum(c0 + 1, bins - 1)
    fr, fc = r - r0, c - c0
    top = hist[r0, c0] * (1 - fc) + hist[r0, c1] * fc
    bot = hist[r1, c0] * (1 - fc) + hist[r1, c1] * fc
    return top * (1 - fr) + bot * fr


def _g_eq2d(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    if (z := _empty(ctx)) is not None:
        return z
    f = _coord(ctx.coords, p["axis"], p["reverse"])
    v = _coord(ctx.coords, p["up"], p["flow"] == "down")
    bg = _scaled(_pal(ctx, f * p["palette_span"] + p["palette_offset"]), np.full(len(f), p["base"]))
    if p["mode"] == "waterfall":
        row = v * (p["history_s"] * HISTORY_RATE_HZ)
        val = _sample_history(a.history, np.minimum(row, HISTORY_ROWS - 1.0), f)
        val = np.clip(val * p["reactivity"], 0.0, 1.0) ** p["contrast"]
        fade = np.clip(1.0 - (row - (HISTORY_ROWS - 1.0)) / 3.0, 0.0, 1.0)
        val = val * fade
        col = _pal(ctx, p["palette_offset"] + p["palette_span"] * val)
        out = _scaled(col, val * (0.35 + 0.65 * val))
    else:
        amp = np.clip(a.sample_spectrum(f) * p["reactivity"], 0.0, 1.0) ** p["contrast"]
        lit = _smooth01((amp - v) / max(p["softness"], 1e-3))
        col = _pal(ctx, p["palette_offset"] + p["palette_span"] * v)
        out = _scaled(col, lit * (0.4 + 0.6 * np.clip(v / np.maximum(amp, 1e-3), 0.0, 1.0)))
    return np.clip(out + bg, 0.0, 1.0)


def _g_vu_meter(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    if (z := _empty(ctx)) is not None:
        return z
    pos = _coord(ctx.coords, p["axis"], p["reverse"])
    if p["mirror"]:
        c = p["center"]
        pos = np.abs(pos - c) / max(c, 1.0 - c, 1e-3)
    segs = int(p["segments"])
    if segs > 0:
        cell = np.clip(pos, 0.0, 1.0 - 1e-9) * segs
        idx = np.floor(cell)
        frac = cell - idx
        pos_cmp = (idx + 0.5) / segs
        gap = (frac < (1.0 - p["segment_gap"])).astype(float)
    else:
        pos_cmp = pos
        gap = np.ones(len(pos))
    level = float(np.clip(_drive(a, p, p["source"]) * p["reactivity"], 0.0, 1.0))
    soft = max(p["softness"], 1e-3)
    fill = _smooth01((level * (1.0 + soft) - pos_cmp) / soft)  # level 1.0 lights the very top
    col = _pal(ctx, pos_cmp)
    track = p["track"]
    b = np.maximum(fill * gap, track * (0.5 + 0.5 * gap))
    out = _scaled(col, np.clip(b, 0.0, 1.0))
    if p["peak_marker"]:
        peak = float(np.clip(_drive(a, p, "peak") * p["reactivity"], 0.0, 1.0))
        marker = _gauss(pos - peak, 0.025) * (1.0 if peak > 0.02 else 0.0)
        out = out + _scaled(_pal(ctx, np.ones(len(pos))), marker * 0.9)
    return np.clip(out, 0.0, 1.0)


def _g_audio_wave(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    if (z := _empty(ctx)) is not None:
        return z
    o = _origin(p)
    if p["propagation"] == "axis":
        ai = _AXIS_INDEX[p["axis"]][0]
        d = np.abs(ctx.coords[:, ai] - o[ai])
    else:
        d = _dist(ctx.coords, o)
    reach = np.clip(d / max(p["radius"], 1e-3), 0.0, 4.0)
    delay = d / max(p["speed"], 1e-3)
    times = np.concatenate([[0.0], (np.arange(HISTORY_ROWS) + 1.0) / HISTORY_RATE_HZ])
    series = np.concatenate([[a.level], a.history.mean(axis=1)])
    env = np.interp(delay, times, series)
    env = env * np.clip(1.0 - (delay - times[-1]) / 0.5, 0.0, 1.0)
    ph = (reach * p["cycles"] - p["drift"] * ctx.t) % 1.0
    wv = a.sample_waveform(1.0 - np.abs(2.0 * ph - 1.0))
    shape = 0.5 + 0.5 * np.clip(wv * p["reactivity"] * 2.0, -1.0, 1.0)
    idle = p["idle_motion"] * 0.12 * (0.5 + 0.5 * np.cos(_TWO_PI * (reach * p["cycles"] - 0.2 * ctx.t)))
    fall = 1.0 - 0.5 * _smooth01(reach)
    b = np.clip(p["base"] * fall + idle * fall + p["reactivity"] * np.clip(env, 0.0, 1.0) * shape * fall,
                0.0, 1.0)
    pos = p["palette_offset"] + p["palette_span"] * (0.3 * np.clip(reach, 0.0, 1.0) + 0.7 * shape)
    return _scaled(_pal(ctx, pos), b)


def _g_bass_ripple(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    if (z := _empty(ctx)) is not None:
        return z
    d = _dist(ctx.coords, _origin(p))
    dn = np.clip(d / max(p["radius"], 1e-3), 0.0, 1.0)
    out = np.zeros(len(d))
    if a.last_beat_at is not None and a.since_beat < BEAT_NEVER:
        period = float(np.clip(60.0 / a.bpm, 0.25, 1.5)) if a.bpm > 20.0 else 0.5
        for k in range(int(p["rings"])):
            age = a.since_beat + k * period
            amp = a.beat_strength * (p["ring_decay"] ** k) * math.exp(-age / p["life"])
            if amp < 1e-3:
                continue
            out += amp * _gauss(d - p["speed"] * age, p["width"] * (1.0 + 0.6 * age))
    bass = _drive(a, p, "bass")
    core = _gauss(d, 0.12 + 0.25 * p["radius"] * bass) * bass * p["bass_gain"]
    idle = p["idle_ripple"] * 0.35 * (0.5 + 0.5 * np.cos(_TWO_PI * (d / 0.45 - 0.12 * ctx.t))) ** 4
    b = np.clip(p["base"] * (1.0 - 0.5 * dn) + out + core + idle, 0.0, 1.0)
    pos = p["palette_offset"] + p["palette_span"] * (0.25 * dn + 0.5 * np.clip(out, 0.0, 1.0)
                                                   + 0.25 * bass)
    return _scaled(_pal(ctx, pos), b)


def _g_stereo_field(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    if (z := _empty(ctx)) is not None:
        return z
    x = _coord(ctx.coords, p["axis"], p["reverse"])  # 0 = left speaker side, 1 = right
    w = max(p["spread"], 0.05)
    left = np.clip(_drive(a, p, "left") * p["reactivity"], 0.0, 1.0)
    right = np.clip(_drive(a, p, "right") * p["reactivity"], 0.0, 1.0)
    glow_l = left * np.exp(-np.square(x / w))
    glow_r = right * np.exp(-np.square((1.0 - x) / w))
    spot_x = 0.5 + 0.5 * a.balance
    energy = np.clip(_drive(a, p, "level") * p["reactivity"], 0.0, 1.0)
    spot = p["marker"] * energy * _gauss(x - spot_x, 0.08 + 0.1 * w)
    idle = p["base"] * (0.5 + 0.5 * np.cos(_TWO_PI * 0.5 * (x - 0.5)))
    base_col = _pal(ctx, x * p["palette_span"] + p["palette_offset"])
    out = _scaled(base_col, np.clip(idle + glow_l + glow_r, 0.0, 1.0))
    out = out + _scaled(_pal(ctx, np.full(len(x), 0.5)), np.clip(spot, 0.0, 1.0))
    return np.clip(out, 0.0, 1.0)


def _g_onset_sparks(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    out = np.zeros((n, 3))
    seed = int(p["seed"])
    o = _origin(p)
    if a.last_beat_at is not None and a.since_beat < BEAT_NEVER and a.beat_count > 0:
        period = float(np.clip(60.0 / a.bpm, 0.25, 1.5)) if a.bpm > 20.0 else 0.5
        for j in range(2):
            bc = a.beat_count - j
            age = a.since_beat + j * period
            if bc <= 0 or age > p["life"]:
                continue
            fade = math.exp(-age / (0.45 * p["life"])) * (a.beat_strength if j == 0 else 0.6 * a.beat_strength)
            sigma = p["size"] * (1.0 + 0.8 * age)
            sparks = int(p["sparks"])
            h = np.array([[_hash01(seed, bc * 131 + k, m) for m in range(1, 8)] for k in range(sparks)])
            z = 2.0 * h[:, 0] - 1.0
            phi = _TWO_PI * h[:, 1]
            r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
            direction = np.stack([r * np.cos(phi), z, r * np.sin(phi)], axis=1)
            speed = p["speed"] * (0.4 + 0.9 * h[:, 2])
            pos = o + (h[:, 3:6] - 0.5) * p["scatter"] + direction * (speed * age)[:, None]
            pos[:, 1] -= p["gravity"] * age * age
            out += splat(ctx.coords, pos, sigma, fade * _pal(ctx, (h[:, 6] * 0.7 + p["palette_offset"]) % 1.0))
    flash = p["flash"] * a.beat_envelope(0.07)
    if flash > 1e-4:
        out += _scaled(_pal(ctx, np.full(n, 0.6)), np.full(n, flash))
    cell = np.floor(ctx.coords * 9.0).astype(np.int64)
    ch = _lattice_hash(cell[:, 0], cell[:, 1], cell[:, 2], seed + 5)
    tw = np.clip(1.0 - np.abs(((ctx.t * 0.35 * (0.6 + ch) + ch * 17.0) % 1.0) - 0.5) * 2.0, 0.0, 1.0) ** 3
    twinkle = tw * (_lattice_hash(cell[:, 0], cell[:, 1], cell[:, 2], seed + 9) < 0.35)
    out += _scaled(_pal(ctx, ch), p["base"] * (0.35 + 0.65 * twinkle))
    return np.clip(out, 0.0, 1.0)


def _g_audio_pitch(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    if (z := _empty(ctx)) is not None:
        return z
    spec = np.asarray(a.spectrum)
    peak_i = int(np.argmax(spec))
    peak_v = float(spec[peak_i])
    if 0 < peak_i < SPECTRUM_BINS - 1 and peak_v > 0.0:  # parabolic peak interpolation
        lo_v, hi_v = spec[peak_i - 1], spec[peak_i + 1]
        denom = lo_v - 2.0 * peak_v + hi_v
        shift = 0.5 * (lo_v - hi_v) / denom if abs(denom) > 1e-9 else 0.0
        peak_i_f = peak_i + float(np.clip(shift, -0.5, 0.5))
    else:
        peak_i_f = float(peak_i)
    active = peak_v > 0.05
    fpos = peak_i_f / (SPECTRUM_BINS - 1) if active else 0.5
    clarity = float(np.clip((peak_v - float(spec.mean())) / max(peak_v, 1e-3), 0.0, 1.0)) if active else 0.0
    x = _coord(ctx.coords, p["axis"], p["reverse"])
    width = p["width"] * (1.6 - 0.9 * clarity)
    octave_span = math.log2(16000.0 / 30.0)
    out = np.zeros(len(x))
    for h in range(0, int(p["harmonics"]) + 1):
        hp = fpos + math.log2(h + 1.0) / octave_span
        if hp > 1.0:
            break
        out += _gauss(x - hp, width) * (1.0 / (h + 1.0)) ** 0.8
    intensity = clarity * peak_v * p["reactivity"] if active else 0.0
    freq = 30.0 * (16000.0 / 30.0) ** fpos
    if p["color_mode"] == "pitch_class":
        cpos = (math.log2(freq / 16.3516) % 1.0)
    else:
        cpos = fpos
    spot_col = _pal(ctx, np.full(len(x), (cpos + p["palette_offset"]) % 1.0))
    idle = p["base"] * (0.55 + 0.45 * np.cos(_TWO_PI * (x - 0.5)))
    bg = _scaled(_pal(ctx, x * p["palette_span"] + p["palette_offset"]), idle)
    return np.clip(bg + _scaled(spot_col, np.clip(out * intensity, 0.0, 1.0)), 0.0, 1.0)


# --------------------------------------------------------------------------- registry


def _palette_params(span: float = 1.0) -> list[dict]:
    return [
        P_number("palette_span", "Palette span", span, -2.0, 2.0, 0.05),
        P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
    ]


def _origin_param() -> dict:
    return P_vec3("origin", "Origin", [0.5, 0.5, 0.5])

_register(Generator(
    "audio_energy", "Audio Energy",
    "Audio-driven colour wash that blooms from an origin point: loudness (or a chosen band) sets "
    "brightness and palette position, and the glow falls off with distance from the origin.",
    [
        P_select("source", "Energy source", "level", _SOURCE_OPTIONS),
        _origin_param(),
        P_number("radius", "Falloff radius", 1.0, 0.1, 3.0, 0.05, "norm"),
        P_number("softness", "Falloff softness", 0.6, 0.0, 1.0, 0.01),
        P_number("beat_boost", "Beat boost", 0.35, 0.0, 1.0, 0.01),
        _punch_param(),
        *_common_audio_params(0.14, 1.4),
        *_palette_params(1.0),
    ],
    _g_audio_energy, palette_default="aurora",
    keyframe_params=("radius", "softness", "beat_boost", "reactivity", "base"), audio=True,
))
_register(Generator(
    "audio_power", "Audio Power Bands",
    "Spreads bass, low-mid, mid, high-mid and treble across the room - along an axis or "
    "outward from an origin - so each region of the space lights with its own frequency band.",
    [
        P_select("layout", "Layout", "axis", [{"value": "axis", "label": "Along an axis"},
                                              {"value": "radial", "label": "Radial from origin"}]),
        P_select("axis", "Axis", "x", _AXIS_OPTIONS),
        P_bool("reverse", "Reverse (treble first)", False),
        _origin_param(),
        P_number("radius", "Radial reach", 0.9, 0.1, 3.0, 0.05, "norm"),
        P_number("spread", "Band overlap", 1.0, 0.2, 3.0, 0.05),
        P_number("contrast", "Punch", 1.0, 0.4, 3.0, 0.05),
        *_common_audio_params(0.16, 1.5),
    ],
    _g_audio_power, palette_default="spectrum",
    keyframe_params=("spread", "contrast", "reactivity", "base", "radius"), audio=True,
))
_register(Generator(
    "spectrum_bars", "Spectrum Bars",
    "A spatial spectrum analyzer: frequency runs along an axis (or around a ring) and each bar "
    "rises along the up axis (or outward) with its band's energy.",
    [
        P_select("layout", "Layout", "bars", [{"value": "bars", "label": "Bars along an axis"},
                                              {"value": "ring", "label": "Ring around origin"}]),
        P_select("axis", "Frequency axis", "x", _AXIS_OPTIONS),
        P_select("up", "Height axis", "y", _AXIS_OPTIONS),
        P_bool("reverse", "Reverse frequency", False),
        P_bool("mirror", "Mirror (lows in the middle)", False),
        P_select("plane", "Ring plane", "xz", _PLANE_OPTIONS),
        _origin_param(),
        P_number("radius", "Ring reach", 0.5, 0.1, 2.0, 0.05, "norm"),
        P_int("bars", "Bars", 24, 4, 64),
        P_number("gap", "Bar gap", 0.2, 0.0, 0.8, 0.01),
        P_number("contrast", "Contrast", 1.0, 0.4, 3.0, 0.05),
        P_number("stub", "Idle bar height", 0.1, 0.0, 0.4, 0.01),
        *_common_audio_params(0.08, 1.3),
        *_palette_params(1.0),
    ],
    _g_spectrum_bars, palette_default="spectrum",
    keyframe_params=("bars", "gap", "contrast", "reactivity", "stub", "radius"), audio=True,
))
_register(Generator(
    "eq2d", "2D Equalizer",
    "Two-dimensional spatial equalizer: frequency across one axis and either a scrolling "
    "spectrogram waterfall or an amplitude contour along the other axis.",
    [
        P_select("mode", "Mode", "waterfall", [{"value": "waterfall", "label": "Waterfall (history)"},
                                               {"value": "amplitude", "label": "Amplitude contour"}]),
        P_select("axis", "Frequency axis", "x", _AXIS_OPTIONS),
        P_select("up", "Time / amplitude axis", "y", _AXIS_OPTIONS),
        P_bool("reverse", "Reverse frequency", False),
        P_select("flow", "Newest / zero at", "up", [{"value": "up", "label": "Low end of axis"},
                                                    {"value": "down", "label": "High end of axis"}]),
        P_number("history_s", "Waterfall length", 2.5, 0.5, 3.0, 0.05, "s"),
        P_number("softness", "Contour softness", 0.06, 0.01, 0.4, 0.01),
        P_number("contrast", "Contrast", 1.0, 0.4, 3.0, 0.05),
        *_common_audio_params(0.08, 1.4),
        *_palette_params(1.0),
    ],
    _g_eq2d, palette_default="spectrum",
    keyframe_params=("history_s", "softness", "contrast", "reactivity", "base"), audio=True,
))
_register(Generator(
    "vu_meter", "VU Meter",
    "Level meter that fills along an axis (floor-to-ceiling by default) or outward from a "
    "centre line, with optional LED segments, a dim unlit track and a peak-hold marker.",
    [
        P_select("source", "Meter source", "level", _SOURCE_OPTIONS),
        P_select("axis", "Fill axis", "y", _AXIS_OPTIONS),
        P_bool("reverse", "Reverse (fill downward)", False),
        P_bool("mirror", "Mirror (fill from centre)", False),
        P_number("center", "Mirror centre", 0.5, 0.0, 1.0, 0.01),
        P_int("segments", "LED segments (0 = smooth)", 0, 0, 48),
        P_number("segment_gap", "Segment gap", 0.25, 0.0, 0.8, 0.01),
        P_number("softness", "Edge softness", 0.04, 0.005, 0.4, 0.005),
        P_bool("peak_marker", "Peak-hold marker", True),
        P_number("track", "Unlit track glow", 0.08, 0.0, 0.5, 0.01),
        _punch_param(),
        P_number("reactivity", "Reactivity", 1.2, 0.1, 4.0, 0.05),
    ],
    _g_vu_meter, palette_default="vu",
    keyframe_params=("center", "segments", "softness", "track", "reactivity"), audio=True,
))
_register(Generator(
    "audio_wave", "Audio Wave",
    "Propagates the live waveform and loudness history outward through the room from an origin "
    "(radially or along an axis), so sound appears to travel across the space.",
    [
        P_select("propagation", "Propagation", "radial", [{"value": "radial", "label": "Radial from origin"},
                                                          {"value": "axis", "label": "Along an axis"}]),
        P_select("axis", "Axis", "x", _AXIS_OPTIONS),
        _origin_param(),
        P_number("radius", "Wave reach", 0.8, 0.1, 3.0, 0.05, "norm"),
        P_number("speed", "Travel speed", 0.9, 0.1, 6.0, 0.05, "norm/s"),
        P_number("cycles", "Waveform cycles", 2.0, 0.25, 12.0, 0.05),
        P_number("drift", "Pattern drift", 0.2, -2.0, 2.0, 0.01, "cycles/s"),
        P_number("idle_motion", "Idle motion", 0.5, 0.0, 1.0, 0.01),
        *_common_audio_params(0.1, 1.3),
        *_palette_params(1.0),
    ],
    _g_audio_wave, palette_default="aurora", rates=("drift",),
    keyframe_params=("radius", "speed", "cycles", "drift", "reactivity", "base"), audio=True,
))
_register(Generator(
    "bass_ripple", "Bass Ripple",
    "Beat-driven rings that expand from an origin each time the beat lands, with a bass-pumped "
    "core and a slow idle ripple when the music is quiet.",
    [
        _origin_param(),
        P_number("radius", "Reach", 1.0, 0.1, 3.0, 0.05, "norm"),
        P_number("speed", "Ring speed", 0.8, 0.1, 4.0, 0.05, "norm/s"),
        P_number("width", "Ring width", 0.09, 0.02, 0.5, 0.005),
        P_int("rings", "Trailing rings", 3, 1, 6),
        P_number("ring_decay", "Older ring fade", 0.65, 0.1, 1.0, 0.01),
        P_number("life", "Ring life", 1.4, 0.3, 4.0, 0.05, "s"),
        P_number("bass_gain", "Bass core", 0.9, 0.0, 3.0, 0.05),
        _punch_param(),
        P_number("idle_ripple", "Idle ripple", 0.5, 0.0, 1.0, 0.01),
        P_number("base", "Idle glow", 0.1, 0.0, 1.0, 0.01),
        *_palette_params(1.0),
    ],
    _g_bass_ripple, palette_default="neon", rates=(),
    keyframe_params=("radius", "speed", "width", "life", "bass_gain", "base"), audio=True,
))
_register(Generator(
    "stereo_field", "Stereo Field",
    "Maps the stereo image across an axis: left-channel energy glows from the left edge, "
    "right-channel energy from the right, and a spot tracks the left/right balance.",
    [
        P_select("axis", "Pan axis", "x", _AXIS_OPTIONS),
        P_bool("reverse", "Swap sides", False),
        P_number("spread", "Edge spread", 0.45, 0.05, 1.5, 0.01),
        P_number("marker", "Balance marker", 0.8, 0.0, 1.0, 0.01),
        _punch_param(),
        *_common_audio_params(0.12, 1.3),
        *_palette_params(1.0),
    ],
    _g_stereo_field, palette_default="candy",
    keyframe_params=("spread", "marker", "reactivity", "base"), audio=True,
))
_register(Generator(
    "onset_sparks", "Onset Sparks",
    "Every detected onset launches a burst of sparks from an origin that fly outward, spread "
    "and fade; a short whole-room flash punctuates the beat over a faint idle twinkle.",
    [
        _origin_param(),
        P_int("sparks", "Sparks per beat", 14, 3, 32),
        P_number("speed", "Spark speed", 1.6, 0.2, 5.0, 0.05, "norm/s"),
        P_number("size", "Spark size", 0.07, 0.02, 0.3, 0.005),
        P_number("life", "Spark life", 1.0, 0.2, 3.0, 0.05, "s"),
        P_number("scatter", "Origin scatter", 0.15, 0.0, 1.0, 0.01),
        P_number("gravity", "Gravity", 0.2, -1.0, 2.0, 0.01),
        P_number("flash", "Beat flash", 0.25, 0.0, 1.0, 0.01),
        P_number("base", "Idle twinkle", 0.14, 0.0, 1.0, 0.01),
        P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_onset_sparks, palette_default="party", rates=(),
    keyframe_params=("speed", "size", "life", "scatter", "flash", "base"), audio=True,
))
_register(Generator(
    "audio_pitch", "Pitch Tracker",
    "Tracks the dominant frequency: a glowing spot (plus harmonic echoes) slides along an axis "
    "to the pitch position and takes its colour from the pitch class or frequency position.",
    [
        P_select("axis", "Pitch axis", "x", _AXIS_OPTIONS),
        P_bool("reverse", "Reverse", False),
        P_select("color_mode", "Colour from", "pitch_class", [{"value": "pitch_class", "label": "Pitch class"},
                                                            {"value": "position", "label": "Frequency position"}]),
        P_number("width", "Spot width", 0.07, 0.01, 0.4, 0.005),
        P_int("harmonics", "Harmonic echoes", 2, 0, 4),
        *_common_audio_params(0.12, 1.6),
        *_palette_params(1.0),
    ],
    _g_audio_pitch, palette_default="rainbow",
    keyframe_params=("width", "harmonics", "reactivity", "base"), audio=True,
))
