"""Generators closing the remaining LedFx effect gaps, adapted to space.

``number`` (matrix text / clock / counter), ``filter`` (colour grade), ``magnitude`` (spectrum magnitude
heat strip), ``multi_bar`` (band bar meters, axis-aligned or radial), ``bar`` (a beat-hopping bar) and
``bleep`` (beat-locked pings on a grid, like LedFx's keybeat/bleep family).

Same rules as the other generator modules: pure functions of ``(coords, t, params, palette, audio)``,
vectorised over pixels, no hidden state. ``number`` reads time only through ``t`` (a stopwatch,
countdown or *simulated* clock starting at ``start``), never the wall clock, so previews and tests agree.
Audio generators render a deterministic idle state when there is no audio.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .audio import BAND_NAMES, BEAT_NEVER, HISTORY_RATE_HZ, HISTORY_ROWS, SPECTRUM_BINS, AudioSnapshot
from .effects import (
    _AXIS_OPTIONS,
    _TWO_PI,
    Ctx,
    Generator,
    P_bool,
    P_int,
    P_number,
    P_select,
    P_text,
    _gauss,
    _hash01,
    _hsv_to_rgb,
    _register,
    _scaled,
    _smooth01,
    hex_to_srgb,
    linear_to_srgb,
    sample_palette,
    sample_palette_cyclic,
    srgb_to_linear,
)
from .effects_audio import (
    _PLANE_AXES,
    _PLANE_OPTIONS,
    _SOURCE_OPTIONS,
    _bar_profile,
    _coord,
    _empty,
    _origin,
    _origin_param,
    _pal,
    _palette_params,
    _punch_param,
    _source,
)

# --------------------------------------------------------------------------- pixel font (5x7)


def _glyph(*rows: str) -> tuple[str, ...]:
    assert len(rows) == 7 and len({len(r) for r in rows}) == 1, rows
    return rows


_FONT: dict[str, tuple[str, ...]] = {
    " ": _glyph("...", "...", "...", "...", "...", "...", "..."),
    "\x01": _glyph(".", ".", ".", ".", ".", ".", "."),  # blank the width of a colon (blinking colon)
    "0": _glyph(".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."),
    "1": _glyph("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": _glyph(".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    "3": _glyph("#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."),
    "4": _glyph("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "5": _glyph("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": _glyph("..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."),
    "7": _glyph("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."),
    "8": _glyph(".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": _glyph(".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."),
    "A": _glyph(".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": _glyph("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": _glyph(".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."),
    "D": _glyph("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    "E": _glyph("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "F": _glyph("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    "G": _glyph(".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".####"),
    "H": _glyph("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": _glyph(".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "J": _glyph("..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."),
    "K": _glyph("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "L": _glyph("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": _glyph("#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"),
    "N": _glyph("#...#", "#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#"),
    "O": _glyph(".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": _glyph("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "Q": _glyph(".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    "R": _glyph("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": _glyph(".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": _glyph("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "U": _glyph("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "V": _glyph("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": _glyph("#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"),
    "X": _glyph("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "Y": _glyph("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "Z": _glyph("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
    ":": _glyph(".", "#", "#", ".", "#", "#", "."),
    ".": _glyph(".", ".", ".", ".", ".", ".", "#"),
    ",": _glyph("..", "..", "..", "..", "..", ".#", "#."),
    "-": _glyph("....", "....", "....", "####", "....", "....", "...."),
    "+": _glyph(".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."),
    "/": _glyph("....#", "....#", "...#.", "..#..", ".#...", "#....", "#...."),
    "%": _glyph("##..#", "##..#", "...#.", "..#..", ".#...", "#..##", "#..##"),
    "!": _glyph("#", "#", "#", "#", "#", ".", "#"),
    "?": _glyph(".###.", "#...#", "....#", "...#.", "..#..", ".....", "..#.."),
    "=": _glyph(".....", ".....", "#####", ".....", "#####", ".....", "....."),
    "_": _glyph(".....", ".....", ".....", ".....", ".....", ".....", "#####"),
    "*": _glyph(".....", "#.#.#", ".###.", "#####", ".###.", "#.#.#", "....."),
    "'": _glyph("#", "#", ".", ".", ".", ".", "."),
    "(": _glyph(".#", "#.", "#.", "#.", "#.", "#.", ".#"),
    ")": _glyph("#.", ".#", ".#", ".#", ".#", ".#", "#."),
    "#": _glyph(".#.#.", "#####", ".#.#.", ".#.#.", ".#.#.", "#####", ".#.#."),
    "<": _glyph("...#", "..#.", ".#..", "#...", ".#..", "..#.", "...#"),
    ">": _glyph("#...", ".#..", "..#.", "...#", "..#.", ".#..", "#..."),
}
GLYPH_ROWS = 7
FONT_CHARS = "".join(sorted(c for c in _FONT if c not in " \x01"))


@lru_cache(maxsize=256)
def _text_bitmap(text: str, spacing: int) -> np.ndarray:
    """(7, width) float bitmap of ``text`` (upper-cased; unknown characters render as ``?``)."""
    parts: list[np.ndarray] = []
    for i, ch in enumerate(text):
        rows = _FONT.get(ch) or _FONT.get(ch.upper()) or _FONT["?"]
        if i and spacing:
            parts.append(np.zeros((GLYPH_ROWS, spacing)))
        parts.append(np.array([[c == "#" for c in r] for r in rows], dtype=float))
    if not parts:
        return np.zeros((GLYPH_ROWS, 0))
    out = np.concatenate(parts, axis=1)
    out.setflags(write=False)
    return out


def render_text_bitmap(text: str, spacing: int = 1) -> list[str]:
    """ASCII art of ``text`` in the built-in font (``#`` lit); used by tests and documentation."""
    bmp = _text_bitmap(text, int(spacing))
    return ["".join("#" if v else "." for v in row) for row in bmp]


def display_text(p: dict, t: float) -> str:
    """The string ``number`` shows at time ``t`` for its mode (deterministic, no wall clock)."""
    mode = p["mode"]
    if mode == "text":
        return p["text"]
    raw = float(p["start"]) + float(p["count_rate"]) * float(t)
    if mode == "counter":
        n = int(math.floor(raw))
        digits = int(p["digits"])
        if digits > 0:
            body = f"{abs(n) % 10 ** digits:0{digits}d}"
        else:
            body = f"{abs(n)}"
        return ("-" if n < 0 else "") + body[-16:]
    if mode == "countdown":
        secs = max(0.0, float(p["start"]) - float(p["count_rate"]) * float(t))
    elif mode == "stopwatch":
        secs = max(0.0, raw)
    else:  # clock
        secs = raw % 86400.0
    whole = int(math.floor(secs))
    colon = ":" if (not p["blink"] or whole % 2 == 0) else "\x01"
    if mode == "clock":
        h, m, s = whole // 3600, whole % 3600 // 60, whole % 60
        return f"{h:02d}{colon}{m:02d}" + (f"{colon}{s:02d}" if p["seconds"] else "")
    m, s = (whole // 60) % 100, whole % 60
    return f"{m:02d}{colon}{s:02d}"


def _g_number(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    text = display_text(p, ctx.t)
    bmp = _text_bitmap(text, int(p["spacing"]))
    width = bmp.shape[1]
    ia, ib = _PLANE_AXES[p["plane"]]
    o = _origin(p)
    # Coordinates are normalised per axis, so a cell is ``aspect`` times narrower than tall; the target's
    # real width/height ratio keeps glyphs from being stretched.
    aspect = max(p["aspect"], 1e-3)
    cell = max(p["height"], 1e-3) / GLYPH_ROWS  # cell height in normalised units
    if p["fit_width"] > 0.0 and p["scroll_speed"] == 0.0 and width > 0:
        cell = min(cell, p["fit_width"] * aspect / width)
    u = ctx.coords[:, ia] - o[ia]
    if p["reverse"]:
        u = -u
    v = ctx.coords[:, ib] - o[ib]
    cx = u * aspect / cell + width / 2.0
    cy = GLYPH_ROWS / 2.0 - v / cell  # row coordinate, row 0 at the top
    if p["scroll_speed"] != 0.0 and width > 0:
        period = width + 6.0  # blank gap between marquee repeats
        cx = (cx - p["scroll_speed"] * ctx.t) % period
    if width == 0:
        value = np.zeros(n)
    else:
        padded = np.pad(bmp, 1)
        # nearest cell
        ci, cj = np.floor(cx).astype(int), np.floor(cy).astype(int)
        inside = (ci >= 0) & (ci < width) & (cj >= 0) & (cj < GLYPH_ROWS)
        near = np.where(inside, bmp[np.clip(cj, 0, GLYPH_ROWS - 1), np.clip(ci, 0, width - 1)], 0.0)
        # bilinear between cell centres, for soft edges
        fx_, fy_ = cx - 0.5, cy - 0.5
        i0, j0 = np.floor(fx_).astype(int), np.floor(fy_).astype(int)
        di, dj = fx_ - i0, fy_ - j0
        i0p, j0p = np.clip(i0 + 1, 0, width + 1), np.clip(j0 + 1, 0, GLYPH_ROWS + 1)
        i1p, j1p = np.clip(i0 + 2, 0, width + 1), np.clip(j0 + 2, 0, GLYPH_ROWS + 1)
        soft = ((padded[j0p, i0p] * (1 - di) + padded[j0p, i1p] * di) * (1 - dj)
                + (padded[j1p, i0p] * (1 - di) + padded[j1p, i1p] * di) * dj)
        s = p["softness"]
        value = (1.0 - s) * near + s * soft
    pos = (cx / max(width, 1)) * p["palette_span"] + p["palette_offset"]
    glow = np.maximum(value, p["base"])
    return _scaled(_pal(ctx, np.clip(pos, 0.0, 1.0)), np.clip(glow, 0.0, 1.0))


# --------------------------------------------------------------------------- colour grade


def _rgb_to_hsv(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    mx, mn = c.max(axis=1), c.min(axis=1)
    d = mx - mn
    dd = np.maximum(d, 1e-9)
    h = np.where(mx == r, ((g - b) / dd) % 6.0, np.where(mx == g, (b - r) / dd + 2.0, (r - g) / dd + 4.0)) / 6.0
    h = np.where(d < 1e-9, 0.0, h)
    s = np.where(mx > 1e-9, d / np.maximum(mx, 1e-9), 0.0)
    return h, s, mx


def grade_srgb(c: np.ndarray, p: dict, t: float) -> np.ndarray:
    """Apply the ``filter`` grade to (N,3) sRGB colours and return graded sRGB (clipped)."""
    c = np.clip(c, 0.0, 1.0)
    shift = (p["hue_shift"] + p["hue_speed"] * t) / 360.0
    if shift % 1.0 or p["saturation"] != 1.0:
        h, s, v = _rgb_to_hsv(c)
        h = (h + shift) % 1.0
        s = np.clip(s * p["saturation"], 0.0, 1.0)
        c = np.clip(linear_to_srgb(_hsv_to_rgb(h, s, v)), 0.0, 1.0)
    c = c * p["brightness"]
    if p["contrast"] != 1.0:
        c = (c - 0.5) * p["contrast"] + 0.5
    c = np.clip(c, 0.0, 1.0)
    if p["gamma"] != 1.0:
        c = c ** (1.0 / p["gamma"])
    if p["tint_amount"] > 0.0:
        luma = c @ np.array([0.2126, 0.7152, 0.0722])
        tint = hex_to_srgb(p["tint"])
        tint = tint / max(float(tint.max()), 1e-6)
        c = c + (luma[:, None] * tint[None, :] - c) * p["tint_amount"]
    if p["invert"]:
        c = 1.0 - c
    if p["posterize"] >= 2:
        levels = float(p["posterize"] - 1)
        c = np.floor(np.clip(c, 0.0, 1.0) * levels + 0.5) / levels
    return np.clip(c, 0.0, 1.0)


def _g_filter(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    if p["source"] == "solid":
        base = np.tile(srgb_to_linear(hex_to_srgb(p["color"])), (n, 1))
    else:
        x, y, z = ctx.coords.T
        axis = p["axis"]
        s = {"x": x, "y": y, "z": z, "diag": (x + y + z) / 3.0}.get(axis, np.zeros(n))
        pos = s * p["palette_span"] + p["palette_offset"]
        cyc = p["palette_cycle_seconds"]
        base = (sample_palette_cyclic(ctx.palette, pos + ctx.t / cyc) if cyc > 0
                else sample_palette(ctx.palette, np.clip(pos, 0.0, 1.0)))
    graded = grade_srgb(linear_to_srgb(base), p, ctx.t)
    return srgb_to_linear(graded)


# --------------------------------------------------------------------------- audio helpers


def _beat_state(ctx: Ctx, idle_bpm: float, use_audio: bool = True) -> tuple[int, float, float, float]:
    """(beat index, seconds since it, strength, period) from the audio, else a free-running metronome."""
    a: AudioSnapshot = ctx.audio
    if use_audio and a.last_beat_at is not None and a.since_beat < BEAT_NEVER and a.beat_count > 0:
        period = float(np.clip(60.0 / a.bpm, 0.25, 1.5)) if a.bpm > 20.0 else 0.5
        return a.beat_count, a.since_beat, a.beat_strength, period
    if idle_bpm > 0.0:
        period = 60.0 / idle_bpm
        k = math.floor(ctx.t / period)
        return k + 1, ctx.t - k * period, 0.7, period
    return 0, BEAT_NEVER, 0.0, 0.5


def _band_levels(a: AudioSnapshot, bars: int, mode: str, p: dict) -> np.ndarray:
    """One 0..1 level per bar from the five bands, spectrum slices or the stereo channels."""
    if mode == "spectrum":
        centers = (np.arange(bars) + 0.5) / bars
        raw = a.sample_spectrum(centers)
    elif mode == "stereo":
        chans = np.array([a.left, a.level, a.right])
        raw = np.interp((np.arange(bars) + 0.5) / bars, [1 / 6, 0.5, 5 / 6], chans)
    else:
        vals = np.array([a.band(n) for n in BAND_NAMES])
        nb = len(BAND_NAMES)
        raw = np.interp((np.arange(bars) + 0.5) / bars, (np.arange(nb) + 0.5) / nb, vals)
    return np.clip(raw, 0.0, 1.0) ** p["punch"] * p["reactivity"]


# --------------------------------------------------------------------------- magnitude


def _g_magnitude(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    if (z := _empty(ctx)) is not None:
        return z
    f = _coord(ctx.coords, p["axis"], p["reverse"])
    if p["mirror"]:
        f = np.abs(2.0 * f - 1.0)
    bands = int(p["bands"])
    stepped = (np.floor(np.clip(f, 0.0, 1.0 - 1e-9) * bands) + 0.5) / bands
    smooth = p["smooth"]
    amp = smooth * a.sample_spectrum(f) + (1.0 - smooth) * a.sample_spectrum(stepped)
    amp = np.clip(amp * p["reactivity"], 0.0, 1.0) ** p["contrast"]
    gate = _smooth01((amp - p["floor"]) / 0.08) if p["floor"] > 0.0 else np.ones_like(amp)
    lit = amp * gate
    hold = int(max(1, min(HISTORY_ROWS, round(p["hold_s"] * HISTORY_RATE_HZ))))
    ghost_amp = np.interp(f * (SPECTRUM_BINS - 1), np.arange(SPECTRUM_BINS), a.history[:hold].max(axis=0))
    ghost = np.clip(ghost_amp * p["reactivity"], 0.0, 1.0) ** p["contrast"] * p["ghost"]
    out = np.maximum(lit, ghost * 0.6)
    if p["fade_axis"] != "none":
        d = _coord(ctx.coords, p["fade_axis"])
        out = out * (1.0 - p["depth_fade"] * np.abs(d - p["fade_origin"]) / max(p["fade_origin"], 1.0 - p["fade_origin"], 1e-3))
    idle = p["base"] * (0.6 + 0.4 * np.cos(_TWO_PI * (f - 0.08 * ctx.t)))
    b = np.clip(np.maximum(out, idle), 0.0, 1.0)
    pos = f if p["color_mode"] == "position" else amp
    return _scaled(_pal(ctx, pos * p["palette_span"] + p["palette_offset"]), b)


# --------------------------------------------------------------------------- multi bar


def _g_multi_bar(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    if (z := _empty(ctx)) is not None:
        return z
    bars = int(p["bars"])
    levels = _band_levels(a, bars, p["source_mode"], p)
    if not a.active and not np.any(levels):  # idle: the bars bob gently so a silent room is not dead
        k = np.arange(bars)
        levels = p["idle_level"] * (0.55 + 0.45 * np.sin(_TWO_PI * (0.17 * ctx.t) + 1.7 * k))
    levels = np.clip(levels + p["beat_flash"] * a.beat_envelope(0.12), 0.0, 1.0)
    # peak hold: strongest recent slice mean from the spectrogram history
    hold = int(max(1, min(HISTORY_ROWS, round(p["hold_s"] * HISTORY_RATE_HZ))))
    edges = np.linspace(0, SPECTRUM_BINS, bars + 1).astype(int)
    peaks = np.array([a.history[:hold, edges[i]:max(edges[i + 1], edges[i] + 1)].mean(axis=1).max()
                      for i in range(bars)])
    peaks = np.clip(peaks * p["reactivity"], 0.0, 1.0) ** p["punch"]
    if p["layout"] == "radial":
        ia, ib = _PLANE_AXES[p["plane"]]
        o = _origin(p)
        ra, rb = ctx.coords[:, ia] - o[ia], ctx.coords[:, ib] - o[ib]
        f = (np.arctan2(rb, ra) / _TWO_PI) % 1.0
        v = np.hypot(ra, rb) / max(p["radius"], 1e-3)
    else:
        f = _coord(ctx.coords, p["axis"], p["reverse"])
        v = _coord(ctx.coords, p["up"])
    if p["from_center"]:
        v = np.abs(2.0 * v - 1.0) if p["layout"] == "axis" else v
    col, centers, mask = _bar_profile(f, bars, p["gap"])
    lvl = levels[col]
    soft = max(p["softness"], 1e-3)
    fill = _smooth01((lvl * (1.0 + soft) - v) / soft)  # level 1.0 lights the very top
    if int(p["segments"]) > 0:
        segs = int(p["segments"])
        cell = np.clip(v, 0.0, 1.0 - 1e-9) * segs
        frac = cell - np.floor(cell)
        fill = fill * (frac < (1.0 - p["segment_gap"]))
    cap = np.zeros(len(f))
    if p["cap"]:
        cap = _gauss(v - peaks[col], 0.025 + 0.4 * soft) * (peaks[col] > 0.03)
    track = p["track"] * np.ones(len(f))
    b = np.maximum(np.maximum(fill, cap), track * (0.5 + 0.5 * mask)) * np.maximum(mask, 0.0)
    bar_pos = np.where(p["color_by"] == "level", np.clip(lvl, 0.0, 1.0), centers)
    pos = bar_pos * p["palette_span"] + p["palette_offset"]
    return _scaled(_pal(ctx, pos), np.clip(b, 0.0, 1.0))


# --------------------------------------------------------------------------- bar (beat-hopping)


def _g_bar(ctx: Ctx) -> np.ndarray:
    p, a = ctx.p, ctx.audio
    if (z := _empty(ctx)) is not None:
        return z
    count, since, strength, period = _beat_state(ctx, p["idle_bpm"])
    seed = int(p["seed"])
    if p["motion"] == "random":
        center = _hash01(seed, count, 3)
        prev = _hash01(seed, count - 1, 3)
    else:
        raw = (count * p["step"]) % (2.0 if p["pingpong"] else 1.0)
        center = 1.0 - abs(raw - 1.0) if p["pingpong"] else raw
        raw_p = ((count - 1) * p["step"]) % (2.0 if p["pingpong"] else 1.0)
        prev = 1.0 - abs(raw_p - 1.0) if p["pingpong"] else raw_p
    if p["motion"] == "glide":
        glide = _smooth01(min(since / max(p["glide_s"], 1e-3), 1.0))
        center = prev + (center - prev) * glide
    level = float(np.clip(_source(a, p["source"]), 0.0, 1.0)) if a.active else 0.4
    half = 0.5 * np.clip(p["size"] * (1.0 + p["size_from_level"] * 2.0 * level), 0.01, 1.0)
    env = math.exp(-since / max(p["decay"], 1e-3)) if since < BEAT_NEVER else 0.0
    flash = p["flash"] * strength * env
    if p["shape"] == "ring":
        d = np.linalg.norm(ctx.coords - _origin(p), axis=1) / max(p["radius"], 1e-3)
        pos = d
    else:
        pos = _coord(ctx.coords, p["axis"], p["reverse"])
    soft = max(p["softness"], 1e-3) * half * 2.0
    body = _smooth01((half - np.abs(pos - center)) / max(soft, 1e-3))
    b = np.clip(p["base"] + (p["hold"] + (1.0 - p["hold"]) * flash) * body, 0.0, 1.0)
    cpos = (count * p["color_step"] + p["palette_offset"]) % 1.0
    rgb = _pal(ctx, np.full(len(pos), cpos) + p["palette_span"] * (pos - center))
    return _scaled(rgb, b)


# --------------------------------------------------------------------------- bleep


_PLANES_3D = {"xyz": (0, 1, 2), "xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}


def _g_bleep(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    count, since, strength, period = _beat_state(ctx, p["idle_bpm"], use_audio=p["sync"] == "beat")
    axes = list(_PLANES_3D[p["axes"]])
    pts = ctx.coords[:, axes]
    seed = int(p["seed"])
    grid = int(p["grid"])
    out = np.zeros((n, 3))
    if count > 0 and since < BEAT_NEVER:
        for j in range(int(p["echo"]) + 1):
            bc = count - j
            age = since + j * period
            if bc <= 0:
                break
            amp = strength * (p["echo_decay"] ** j) * math.exp(-age / max(p["decay"], 1e-3))
            if amp < 2e-3:
                continue
            for i in range(int(p["pings"])):
                h = np.array([_hash01(seed, bc * 23 + i, m) for m in (1, 2, 3, 4)])
                center = h[: len(axes)].copy()
                if grid > 0:
                    center = (np.floor(center * grid) + 0.5) / grid
                d = pts - center
                if p["shape"] == "cell":
                    half = 0.5 / max(grid, 1) if grid > 0 else p["size"]
                    edge = 0.15 * half + 1e-3
                    shape = np.prod(_smooth01((half - np.abs(d)) / edge), axis=1)
                elif p["shape"] == "ring":
                    r = np.linalg.norm(d, axis=1)
                    shape = _gauss(r - p["spread"] * age, p["size"])
                else:  # dot
                    shape = _gauss(np.linalg.norm(d, axis=1), p["size"])
                col = sample_palette(ctx.palette, np.array([(h[3] * p["palette_span"] + p["palette_offset"]) % 1.0]))[0]
                out += np.clip(shape * amp * p["intensity"], 0.0, 1.0)[:, None] * col
    idle = p["base"] * (0.5 + 0.5 * np.cos(_TWO_PI * (pts.mean(axis=1) * 1.0 - 0.1 * ctx.t)))
    out += _scaled(_pal(ctx, np.full(n, 0.35)), idle)
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- registry

_PLANE_LABELS = [{"value": "xy", "label": "Front wall (X/Y)"},
                 {"value": "xz", "label": "Floor / ceiling (X/Z)"},
                 {"value": "zy", "label": "Side wall (Z/Y)"}]
assert {o["value"] for o in _PLANE_LABELS} == {o["value"] for o in _PLANE_OPTIONS}

_register(Generator(
    "number", "Number / Text",
    "Pixel-font text on a spatial matrix: static text, a counter, a stopwatch, a countdown or a simulated "
    "24 h clock (driven by effect time, not the wall clock). Optional marquee scroll, soft edges and a "
    "palette that runs along the text. Characters 0-9, A-Z and common punctuation; others show as ?.",
    [
        P_select("mode", "Mode", "text", [
            {"value": "text", "label": "Text"}, {"value": "counter", "label": "Counter"},
            {"value": "stopwatch", "label": "Stopwatch (MM:SS)"}, {"value": "countdown", "label": "Countdown (MM:SS)"},
            {"value": "clock", "label": "Clock (HH:MM)"}]),
        P_text("text", "Text", "LED", 48),
        P_select("plane", "Text plane", "xy", _PLANE_LABELS),
        _origin_param(),
        P_number("height", "Text height", 0.5, 0.05, 2.0, 0.01, "norm"),
        P_number("aspect", "Target width / height", 1.0, 0.1, 10.0, 0.05),
        P_number("fit_width", "Shrink to fit width (0 = off)", 0.9, 0.0, 1.0, 0.01),
        P_int("spacing", "Letter spacing", 1, 0, 4, "cells"),
        P_bool("reverse", "Mirror (read from behind)", False),
        P_number("scroll_speed", "Marquee scroll", 0.0, -30.0, 30.0, 0.5, "cells/s"),
        P_number("start", "Start value / time", 0.0, 0.0, 86400.0, 1.0, "count | s"),
        P_number("count_rate", "Count rate / time speed", 1.0, -1000.0, 1000.0, 0.1, "per s"),
        P_int("digits", "Counter digits (0 = natural)", 3, 0, 8),
        P_bool("blink", "Blink the colon", True),
        P_bool("seconds", "Clock shows seconds", False),
        P_number("softness", "Edge softness", 0.25, 0.0, 1.0, 0.01),
        P_number("base", "Background glow", 0.0, 0.0, 0.5, 0.01),
        P_number("palette_span", "Palette span along text", 0.6, -2.0, 2.0, 0.05),
        P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
    ],
    _g_number, palette_default="neon", rates=("scroll_speed", "count_rate"),
    keyframe_params=("height", "aspect", "fit_width", "scroll_speed", "softness", "base", "palette_span", "palette_offset"),
))
_register(Generator(
    "filter", "Colour Filter",
    "A colour-graded source: a palette sweep (optionally cycling) or a solid colour passed through hue "
    "shift/rotation, saturation, brightness, contrast, gamma, tint, invert and posterize. Stack it with "
    "multiply/overlay/screen blends to tint the layers beneath.",
    [
        P_select("source", "Source", "palette", [{"value": "palette", "label": "Palette sweep"},
                                                 {"value": "solid", "label": "Solid colour"}]),
        {"name": "color", "label": "Solid colour", "type": "color", "default": "#ff6a2a"},
        P_select("axis", "Sweep axis", "x", [{"value": "none", "label": "Uniform"}, {"value": "x", "label": "X"},
                                             {"value": "y", "label": "Y"}, {"value": "z", "label": "Z"},
                                             {"value": "diag", "label": "Diagonal"}]),
        P_number("palette_span", "Palette span", 1.0, -4.0, 4.0, 0.05),
        P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
        P_number("palette_cycle_seconds", "Palette cycle (0=off)", 0.0, 0.0, 600.0, 1.0, "s"),
        P_number("hue_shift", "Hue shift", 0.0, -180.0, 180.0, 1.0, "°"),
        P_number("hue_speed", "Hue rotation", 0.0, -360.0, 360.0, 1.0, "°/s"),
        P_number("saturation", "Saturation", 1.0, 0.0, 3.0, 0.01),
        P_number("brightness", "Brightness", 1.0, 0.0, 2.0, 0.01),
        P_number("contrast", "Contrast", 1.0, 0.2, 3.0, 0.01),
        P_number("gamma", "Gamma", 1.0, 0.3, 3.0, 0.01),
        {"name": "tint", "label": "Tint colour", "type": "color", "default": "#ffb060"},
        P_number("tint_amount", "Tint amount", 0.0, 0.0, 1.0, 0.01),
        P_bool("invert", "Invert", False),
        P_int("posterize", "Posterize levels (0 = off)", 0, 0, 16),
    ],
    _g_filter, palette_default="rainbow", rates=("hue_speed",),
    keyframe_params=("palette_span", "palette_offset", "hue_shift", "hue_speed", "saturation", "brightness",
                     "contrast", "gamma", "tint_amount"),
))
_register(Generator(
    "magnitude", "Spectrum Magnitude",
    "The spectrum magnitude as a heat strip: frequency runs along an axis and every pixel across the "
    "cross-section glows with its band's magnitude, with a peak-hold ghost, a noise gate and optional "
    "depth fade. Not bars - a smooth colour field.",
    [
        P_select("axis", "Frequency axis", "x", _AXIS_OPTIONS),
        P_bool("reverse", "Reverse frequency", False),
        P_bool("mirror", "Mirror (lows in the middle)", False),
        P_int("bands", "Bands (stepped)", 24, 4, 64),
        P_number("smooth", "Smoothness", 0.7, 0.0, 1.0, 0.01),
        P_number("floor", "Noise gate", 0.05, 0.0, 0.8, 0.01),
        P_number("contrast", "Contrast", 1.0, 0.4, 3.0, 0.05),
        P_number("ghost", "Peak-hold ghost", 0.5, 0.0, 1.0, 0.01),
        P_number("hold_s", "Ghost hold", 1.5, 0.1, 3.0, 0.05, "s"),
        P_select("fade_axis", "Depth-fade axis", "none", [{"value": "none", "label": "Off"}, *_AXIS_OPTIONS]),
        P_number("fade_origin", "Fade origin", 0.0, 0.0, 1.0, 0.01),
        P_number("depth_fade", "Depth fade", 0.5, 0.0, 1.0, 0.01),
        P_select("color_mode", "Colour from", "position", [{"value": "position", "label": "Frequency position"},
                                                           {"value": "magnitude", "label": "Magnitude"}]),
        P_number("reactivity", "Reactivity", 1.4, 0.1, 4.0, 0.05),
        P_number("base", "Idle glow", 0.1, 0.0, 1.0, 0.01),
        *_palette_params(1.0),
    ],
    _g_magnitude, palette_default="spectrum",
    keyframe_params=("smooth", "floor", "contrast", "ghost", "depth_fade", "reactivity", "base"), audio=True,
))
_register(Generator(
    "multi_bar", "Multi Bar Meter",
    "A few thick bar meters, one per frequency band (or spectrum slice / stereo channel): standing bars "
    "side by side along an axis, or angular sectors filling outward from an origin, with LED segments, "
    "peak-hold caps and a beat flash. Bars bob gently when there is no audio.",
    [
        P_select("layout", "Layout", "axis", [{"value": "axis", "label": "Bars along an axis"},
                                              {"value": "radial", "label": "Sectors around origin"}]),
        P_select("axis", "Bar axis", "x", _AXIS_OPTIONS),
        P_select("up", "Fill axis", "y", _AXIS_OPTIONS),
        P_bool("reverse", "Reverse bar order", False),
        P_bool("from_center", "Fill from the centre", False),
        P_select("plane", "Radial plane", "xz", _PLANE_OPTIONS),
        _origin_param(),
        P_number("radius", "Radial reach", 0.5, 0.1, 2.0, 0.05, "norm"),
        P_int("bars", "Bars", 5, 1, 16),
        P_select("source_mode", "Level source", "bands", [{"value": "bands", "label": "Frequency bands"},
                                                          {"value": "spectrum", "label": "Spectrum slices"},
                                                          {"value": "stereo", "label": "Left / level / right"}]),
        P_number("gap", "Bar gap", 0.15, 0.0, 0.8, 0.01),
        P_int("segments", "LED segments (0 = smooth)", 0, 0, 40),
        P_number("segment_gap", "Segment gap", 0.25, 0.0, 0.8, 0.01),
        P_number("softness", "Edge softness", 0.05, 0.005, 0.4, 0.005),
        P_bool("cap", "Peak-hold caps", True),
        P_number("hold_s", "Peak hold", 1.2, 0.1, 3.0, 0.05, "s"),
        P_number("beat_flash", "Beat flash", 0.15, 0.0, 0.6, 0.01),
        P_number("track", "Unlit track glow", 0.06, 0.0, 0.5, 0.01),
        P_number("idle_level", "Idle bob level", 0.35, 0.0, 1.0, 0.01),
        P_select("color_by", "Colour from", "bar", [{"value": "bar", "label": "Bar position"},
                                                    {"value": "level", "label": "Bar level"}]),
        _punch_param(),
        P_number("reactivity", "Reactivity", 1.3, 0.1, 4.0, 0.05),
        *_palette_params(1.0),
    ],
    _g_multi_bar, palette_default="spectrum",
    keyframe_params=("gap", "segments", "softness", "hold_s", "beat_flash", "track", "reactivity", "radius"),
    audio=True,
))
_register(Generator(
    "bar", "Beat Bar",
    "A single bar that hops to a new position on every beat - stepped, gliding or random, optionally "
    "ping-ponging - flashing and widening with the volume. A slab across an axis or an expanding shell "
    "around an origin. Without audio it keeps a free-running metronome.",
    [
        P_select("shape", "Shape", "slab", [{"value": "slab", "label": "Slab across an axis"},
                                            {"value": "ring", "label": "Shell around origin"}]),
        P_select("axis", "Axis", "x", _AXIS_OPTIONS),
        P_bool("reverse", "Reverse", False),
        _origin_param(),
        P_number("radius", "Shell reach", 0.7, 0.1, 2.0, 0.05, "norm"),
        P_select("motion", "Motion", "step", [{"value": "step", "label": "Step"}, {"value": "glide", "label": "Glide"},
                                              {"value": "random", "label": "Random"}]),
        P_number("step", "Step per beat", 0.17, 0.01, 1.0, 0.01),
        P_bool("pingpong", "Ping-pong", True),
        P_number("glide_s", "Glide time", 0.15, 0.02, 1.0, 0.01, "s"),
        P_number("size", "Bar size", 0.14, 0.02, 0.8, 0.01),
        P_number("size_from_level", "Widen with volume", 0.5, 0.0, 1.0, 0.01),
        P_number("softness", "Edge softness", 0.35, 0.02, 1.0, 0.01),
        P_select("source", "Volume source", "level", _SOURCE_OPTIONS),
        P_number("flash", "Beat flash", 1.0, 0.0, 1.0, 0.01),
        P_number("hold", "Resting brightness", 0.3, 0.0, 1.0, 0.01),
        P_number("decay", "Flash decay", 0.28, 0.03, 2.0, 0.01, "s"),
        P_number("idle_bpm", "Idle tempo (0 = still)", 90.0, 0.0, 240.0, 1.0, "BPM"),
        P_number("color_step", "Colour step per beat", 0.13, 0.0, 1.0, 0.01),
        P_number("palette_span", "Palette spread", 0.2, -2.0, 2.0, 0.05),
        P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
        P_number("base", "Background glow", 0.03, 0.0, 0.5, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_bar, palette_default="party", rates=(),
    keyframe_params=("step", "size", "size_from_level", "softness", "flash", "hold", "decay", "base"),
    audio=True,
))
_register(Generator(
    "bleep", "Bleep / Keybeat",
    "Sharp pings on every beat: lit grid cells like pressed keys, dots or expanding rings at hash-chosen "
    "positions, with a few fading echoes of earlier beats. Restrict the pings to a plane for walls and "
    "panels. Distinct from Onset Sparks: pings do not fly, they blink. Free-runs when silent.",
    [
        P_select("sync", "Triggered by", "beat", [{"value": "beat", "label": "Audio beat (idle metronome if silent)"},
                                                   {"value": "time", "label": "Idle tempo only"}]),
        P_select("shape", "Shape", "cell", [{"value": "cell", "label": "Grid cell"}, {"value": "dot", "label": "Dot"},
                                            {"value": "ring", "label": "Expanding ring"}]),
        P_select("axes", "Ping space", "xyz", [{"value": "xyz", "label": "3D volume"},
                                               {"value": "xy", "label": "Front wall (X/Y)"},
                                               {"value": "xz", "label": "Floor (X/Z)"},
                                               {"value": "yz", "label": "Side wall (Y/Z)"}]),
        P_int("pings", "Pings per beat", 2, 1, 6),
        P_int("grid", "Grid cells per axis (0 = free)", 6, 0, 16),
        P_number("size", "Dot / ring size", 0.08, 0.02, 0.5, 0.005),
        P_number("spread", "Ring speed", 1.2, 0.1, 5.0, 0.05, "norm/s"),
        P_number("decay", "Ping decay", 0.22, 0.03, 2.0, 0.01, "s"),
        P_int("echo", "Echoes of earlier beats", 2, 0, 4),
        P_number("echo_decay", "Echo fade", 0.55, 0.1, 1.0, 0.01),
        P_number("intensity", "Intensity", 1.0, 0.1, 1.5, 0.01),
        P_number("idle_bpm", "Idle tempo (0 = silent)", 100.0, 0.0, 240.0, 1.0, "BPM"),
        P_number("base", "Idle shimmer", 0.04, 0.0, 0.5, 0.01),
        P_number("palette_span", "Palette spread", 1.0, 0.0, 2.0, 0.05),
        P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_bleep, palette_default="candy", rates=(),
    keyframe_params=("size", "spread", "decay", "echo_decay", "intensity", "base"), audio=True,
))
