"""Spatial media and simulation generators: ``image`` (pictures and GIFs) and ``game_of_life``.

Both map a 2-D picture onto a plane of the effect volume. ``image`` samples an uploaded (or built-in)
image/GIF there; ``game_of_life`` samples a seeded cellular automaton. Same rules as every other
generator: pure functions of ``(coords, t, params, palette)``, vectorised over pixels, deterministic at a
fixed ``t``. The only "state" is a cache of decoded images / evolved grids, keyed by content and seed, so
repeated or out-of-order renders always agree.
"""

from __future__ import annotations

import math

import numpy as np

from . import media as media_lib
from .effects import (
    _TWO_PI,
    Ctx,
    Generator,
    P_bool,
    P_color,
    P_int,
    P_number,
    P_palette,
    P_select,
    P_text,
    P_vec3,
    _register,
    _smooth01,
    hex_to_linear,
    linear_to_srgb,
    sample_palette,
    sample_palette_cyclic,
    srgb_to_linear,
)
from .effects_ledfx import _rgb_to_hsv
from .models import ValidationError
from .simulation import LIFE_CACHE, MAX_GRID, MIN_GRID, NEVER, RULES, SimKey, rule_masks

PLANE_OPTIONS = [
    {"value": "auto", "label": "Auto (the target's two widest axes)"},
    {"value": "xy", "label": "Front wall (X across, Y up)"},
    {"value": "xz", "label": "Floor / ceiling (X across, Z deep)"},
    {"value": "yz", "label": "Side wall (Z across, Y up)"},
]
_PLANES = {"xy": (0, 1), "xz": (0, 2), "yz": (2, 1)}
_AXIS_PAIR_TO_PLANE = {frozenset((0, 1)): "xy", frozenset((0, 2)): "xz", frozenset((1, 2)): "yz"}


def plane_axes(plane: str, coords: np.ndarray) -> tuple[int, int]:
    """(horizontal, vertical) coordinate columns of ``plane``; ``auto`` picks the target's two widest axes.

    A strip (one wide axis) therefore samples a row or column of the picture, and a single point samples
    one spot. Ties go to x, then y, then z, so the choice is deterministic.
    """
    if plane in _PLANES:
        return _PLANES[plane]
    if len(coords) == 0:
        return _PLANES["xy"]
    extent = np.ptp(coords, axis=0)
    order = sorted(range(3), key=lambda i: (-round(float(extent[i]), 6), i))[:2]
    return _PLANES[_AXIS_PAIR_TO_PLANE[frozenset(order)]]


_SRGB_LUT = srgb_to_linear(np.arange(256) / 255.0).astype(np.float32)


# --------------------------------------------------------------------------- image


def _idle(a: np.ndarray, b: np.ndarray, t: float, bg: np.ndarray) -> np.ndarray:
    """What a layer shows without a usable asset: a slow, dim diagonal shimmer (deterministic)."""
    wave = 0.5 + 0.5 * np.sin(_TWO_PI * (a + b - 0.15 * t))
    return bg + np.array([0.35, 0.45, 0.6]) * (0.03 + 0.06 * wave)[:, None]


def _sample(frame: np.ndarray, u: np.ndarray, v: np.ndarray, wrap: bool, bilinear: bool
            ) -> tuple[np.ndarray, np.ndarray]:
    """Premultiplied linear RGB (n,3) and alpha (n,) of ``frame`` (h,w,4 uint8) at picture coords u, v."""
    h, w = frame.shape[:2]

    def fetch(ix: np.ndarray, iy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        px = frame[iy, ix]
        al = px[:, 3].astype(np.float32) * np.float32(1.0 / 255.0)
        return _SRGB_LUT[px[:, :3]] * al[:, None], al

    if not bilinear:
        ix, iy = np.floor(u * w).astype(np.int64), np.floor(v * h).astype(np.int64)
        if wrap:
            ix, iy = ix % w, iy % h
        else:
            ix, iy = np.clip(ix, 0, w - 1), np.clip(iy, 0, h - 1)
        rgb, al = fetch(ix, iy)
        return rgb.astype(float), al.astype(float)
    fx, fy = u * w - 0.5, v * h - 0.5
    x0, y0 = np.floor(fx), np.floor(fy)
    tx, ty = (fx - x0)[:, None], (fy - y0)[:, None]
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    if wrap:
        xs, ys = (x0 % w, (x0 + 1) % w), (y0 % h, (y0 + 1) % h)
    else:
        xs, ys = (np.clip(x0, 0, w - 1), np.clip(x0 + 1, 0, w - 1)), (np.clip(y0, 0, h - 1), np.clip(y0 + 1, 0, h - 1))
    c00, a00 = fetch(xs[0], ys[0])
    c10, a10 = fetch(xs[1], ys[0])
    c01, a01 = fetch(xs[0], ys[1])
    c11, a11 = fetch(xs[1], ys[1])
    rgb = (c00 * (1 - tx) + c10 * tx) * (1 - ty) + (c01 * (1 - tx) + c11 * tx) * ty
    al = (a00 * (1 - tx[:, 0]) + a10 * tx[:, 0]) * (1 - ty[:, 0]) + (a01 * (1 - tx[:, 0]) + a11 * tx[:, 0]) * ty[:, 0]
    return rgb.astype(float), al.astype(float)


def _grade(rgb: np.ndarray, p: dict, palette: list) -> np.ndarray:
    """Brightness / saturation / contrast, palette recolouring and tint of straight linear colours."""
    mode = p["palette_mode"]
    if p["saturation"] != 1.0 or p["contrast"] != 1.0 or p["brightness"] != 1.0:
        s = linear_to_srgb(rgb)
        luma = s @ np.array([0.2126, 0.7152, 0.0722])
        s = luma[:, None] + (s - luma[:, None]) * p["saturation"]
        s = (s - 0.5) * p["contrast"] + 0.5
        rgb = srgb_to_linear(np.clip(s * p["brightness"], 0.0, 1.0))
    if mode != "none":
        s = linear_to_srgb(rgb)
        if mode == "palette":  # brightness picks the palette colour
            pos = np.clip(s @ np.array([0.2126, 0.7152, 0.0722]), 0.0, 1.0)
            rgb = sample_palette(palette, pos)
        else:  # "hue": the picture's hue picks the colour, its value the brightness
            h, sat, val = _rgb_to_hsv(s)
            rgb = sample_palette_cyclic(palette, h) * srgb_to_linear(val)[:, None]
            grey = srgb_to_linear(val)[:, None]
            rgb = grey + (rgb - grey) * sat[:, None]
    if p["tint_strength"] > 0.0:
        luma = rgb @ np.array([0.2126, 0.7152, 0.0722])
        tint = hex_to_linear(p["tint"])
        tint = tint / max(float(tint.max()), 1e-6)
        rgb = rgb + (luma[:, None] * tint[None, :] - rgb) * p["tint_strength"]
    return rgb


def _resolve(library: media_lib.MediaLibrary | None, name: str) -> media_lib.Decoded | None:
    """Decoded pixels for an asset name, or ``None`` (no asset, missing, unreadable, no Pillow)."""
    if media_lib.is_builtin(name):
        return media_lib.builtin_decoded(name)
    if library is None or not name:
        return None
    return library.load(name)[0]


def _g_image(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    bg = hex_to_linear(p["background"])
    ia, ib = plane_axes(p["plane"], ctx.coords)
    a, b = ctx.coords[:, ia], ctx.coords[:, ib]
    dec = _resolve(ctx.media, p["asset"])
    if dec is None:
        return np.broadcast_to(_idle(a, b, ctx.t, bg), (n, 3)).copy()
    # which frame (the animation clock integrates ``speed``, so keyframed speeds never lurch)
    frame = dec.frames[dec.frame_index(p["speed"] * ctx.t, p["loop"])]
    rot = int(p["rotation"]) // 90 % 4
    if rot:
        frame = np.rot90(frame, -rot, axes=(0, 1))  # clockwise
    ih, iw = frame.shape[:2]
    img_aspect = iw / ih
    # Target centred, x right, y DOWN; physical units: width = aspect, height = 1 (so pixels stay square).
    x = a - 0.5
    y = 0.5 - b
    if p["flip_h"]:
        x = -x
    if p["flip_v"]:
        y = -y
    aspect = p["aspect"]
    fit = p["fit"]
    if fit == "stretch":
        wd, hd = aspect, 1.0
    elif fit == "fit":
        wd = min(aspect, img_aspect)
        hd = wd / img_aspect
    elif fit == "fill":
        wd = max(aspect, img_aspect)
        hd = wd / img_aspect
    else:  # tile
        wd = aspect / p["tiles"]
        hd = wd / img_aspect
    wd, hd = wd * p["zoom"], hd * p["zoom"]
    u = x * aspect / wd + 0.5 - p["offset_x"] - p["scroll_x"] * ctx.t
    v = y / hd + 0.5 - p["offset_y"] + p["scroll_y"] * ctx.t  # +scroll_y moves the picture up
    wrap = bool(p["wrap"]) or fit == "tile"
    if wrap:
        u, v = u % 1.0, v % 1.0
        cover = np.ones(n)
    else:
        eps = 1e-9
        cover = ((u >= -eps) & (u <= 1.0 + eps) & (v >= -eps) & (v <= 1.0 + eps)).astype(float)
        u, v = np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)
    rgb_pm, alpha = _sample(frame, u, v, wrap, p["sampling"] == "bilinear")
    straight = rgb_pm / np.maximum(alpha, 1e-6)[:, None]
    straight = _grade(np.clip(straight, 0.0, 1.0), p, ctx.palette)
    cover_alpha = alpha * cover * p["opacity"]
    return bg + (straight - bg) * cover_alpha[:, None]


def _check_image(p: dict) -> None:
    name = p["asset"]
    if name and not media_lib.is_builtin(name) and not media_lib.valid_name(name):
        raise ValidationError(
            f"image: asset {name!r} is not a valid media asset name (see the Media library; "
            f"built-ins: {', '.join(media_lib.BUILTINS)})")


_FIT_OPTIONS = [{"value": "stretch", "label": "Stretch to the plane"},
                {"value": "fit", "label": "Fit (whole picture, letterboxed)"},
                {"value": "fill", "label": "Fill (cover, crop the excess)"},
                {"value": "tile", "label": "Tile (repeat)"}]

_register(Generator(
    "image", "Image / GIF",
    "Pictures and animated GIFs on a spatial plane: a wall, floor or side wall of the room samples the "
    "image like a screen, and strips or single lights read the matching row, column or pixel. Fit modes, "
    "flip, rotation, scroll, brightness/saturation/contrast, tint and palette recolouring. Upload files in "
    "the Media library (needs Pillow: pip install 'chromaflow[media]') or use a built-in picture; a missing "
    "or unreadable asset renders a dim idle shimmer instead of failing.",
    [
        P_text("asset", "Asset", "builtin:color-bars", 64),
        P_select("plane", "Plane", "auto", PLANE_OPTIONS),
        P_select("fit", "Fit mode", "stretch", _FIT_OPTIONS),
        P_number("aspect", "Target width / height", 1.0, 0.1, 10.0, 0.05),
        P_number("zoom", "Zoom", 1.0, 0.1, 16.0, 0.05),
        P_int("tiles", "Tiles across (tile mode)", 3, 1, 32),
        P_bool("flip_h", "Flip horizontally", False),
        P_bool("flip_v", "Flip vertically", False),
        P_select("rotation", "Rotation", "0", [{"value": v, "label": f"{v}°"} for v in ("0", "90", "180", "270")]),
        P_select("sampling", "Sampling", "bilinear", [{"value": "bilinear", "label": "Smooth (bilinear)"},
                                                      {"value": "nearest", "label": "Crisp pixels (nearest)"}]),
        P_number("scroll_x", "Scroll right", 0.0, -2.0, 2.0, 0.01, "pictures/s"),
        P_number("scroll_y", "Scroll up", 0.0, -2.0, 2.0, 0.01, "pictures/s"),
        P_number("offset_x", "Offset X", 0.0, -2.0, 2.0, 0.01, "pictures"),
        P_number("offset_y", "Offset Y", 0.0, -2.0, 2.0, 0.01, "pictures"),
        P_bool("wrap", "Repeat when scrolled / zoomed out", False),
        P_number("brightness", "Brightness", 1.0, 0.0, 2.0, 0.01),
        P_number("saturation", "Saturation", 1.0, 0.0, 2.0, 0.01),
        P_number("contrast", "Contrast", 1.0, 0.0, 3.0, 0.01),
        P_color("tint", "Tint colour", "#ff9a3c"),
        P_number("tint_strength", "Tint strength", 0.0, 0.0, 1.0, 0.01),
        P_select("palette_mode", "Palette recolour", "none", [
            {"value": "none", "label": "Off (original colours)"},
            {"value": "palette", "label": "Brightness → palette"},
            {"value": "hue", "label": "Hue → palette"}]),
        P_palette("palette", "Palette", "neon"),
        P_number("speed", "Animation speed", 1.0, -8.0, 8.0, 0.01, "x"),
        P_bool("loop", "Loop animation", True),
        P_color("background", "Background colour", "#000000"),
        P_number("opacity", "Picture opacity", 1.0, 0.0, 1.0, 0.01),
    ],
    _g_image, palette_default="neon", check=_check_image,
    keyframe_params=("zoom", "scroll_x", "scroll_y", "offset_x", "offset_y", "brightness", "saturation",
                     "contrast", "tint_strength", "speed", "opacity"),
    rates=("speed", "scroll_x", "scroll_y"),
))


# --------------------------------------------------------------------------- game of life

_RULE_OPTIONS = [{"value": k, "label": v[0]} for k, v in RULES.items()] + [
    {"value": "custom", "label": "Custom (birth / survive digits below)"}]


def _life_rule(p: dict) -> tuple[int, int]:
    if p["rule"] == "custom":
        return rule_masks(p["birth"], p["survive"])
    _, b, s = RULES[p["rule"]]
    return rule_masks(b, s)


def _check_life(p: dict) -> None:
    try:
        rule_masks(p["birth"], p["survive"])
    except ValueError as exc:
        raise ValidationError(f"game_of_life: {exc}") from exc


def _life_seed(seed: int, epoch: int) -> int:
    """Seed of one restart period (epoch 0 included): a fixed integer mix, stable across runs."""
    return (int(seed) * 0x9E3779B1 + int(epoch) * 0x85EBCA6B + 0x1B873593) & 0xFFFFFFFF


def _g_life(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    bg = hex_to_linear(p["background"])
    dead_c, alive_c = hex_to_linear(p["dead_color"]), hex_to_linear(p["alive_color"])
    gw, gh = int(p["grid_w"]), int(p["grid_h"])
    ia, ib = plane_axes(p["plane"], ctx.coords)
    a, b = ctx.coords[:, ia], ctx.coords[:, ib]
    center = np.asarray(p["center"], dtype=float)
    # Grid footprint in plane units: ``scale`` of the plane wide; square cells keep the target's aspect.
    wd = p["scale"]
    hd = wd * p["aspect"] * gh / gw if p["square_cells"] else wd
    gx = ((a - center[ia]) / wd + 0.5) * gw
    gy = (0.5 - (b - center[ib]) / hd) * gh  # row 0 at the top
    eps = 1e-9  # the far edge (coordinate exactly 1.0) belongs to the last cell
    inside = (gx >= -eps) & (gx <= gw + eps) & (gy >= -eps) & (gy <= gh + eps)
    # generation: whole steps of ``step_seconds`` since t = 0, restarting every ``restart_after``
    steps_f = max(ctx.t, 0.0) / p["step_seconds"] if math.isfinite(ctx.t) else 0.0
    steps = int(min(steps_f, 2.0 ** 62))
    frac = steps_f - steps if steps_f < 2.0 ** 62 else 0.0
    epoch, k = divmod(steps, int(p["restart_after"]))
    birth, survive = _life_rule(p)
    key = SimKey(birth, survive, _life_seed(p["seed"], epoch), gw, gh, bool(p["wrap"]),
                 int(round(p["density"] * 1000)))
    state = LIFE_CACHE.state_at(key, k)
    ix = np.clip(np.floor(gx).astype(np.int64), 0, gw - 1)
    iy = np.clip(np.floor(gy).astype(np.int64), 0, gh - 1)
    alive = state.alive[iy, ix]
    # trail: a cell that died d generations ago glows trail**(d + fraction of the current step)
    dead_for = state.dead[iy, ix].astype(float)
    glow = np.where(alive, 1.0, np.where(dead_for >= NEVER, 0.0, p["trail"] ** (dead_for + frac)))
    if p["gap"] > 0.0:
        # Soft seams: dim samples near a cell's border by ``gap`` (never a hard cut, so a pixel that sits
        # exactly on a border, as grid-aligned pixels often do, is dimmed instead of lost).
        fu, fv = gx - np.floor(gx), gy - np.floor(gy)
        border = np.minimum(np.minimum(fu, 1.0 - fu), np.minimum(fv, 1.0 - fv))
        glow = glow * (1.0 - p["gap"] * (1.0 - _smooth01(border / 0.25)))
    mode = p["color_mode"]
    if mode == "age":  # newborn cells take the start of the palette, veterans the end
        pos = np.minimum(state.age[iy, ix].astype(float), 32.0) / 32.0
        lit = sample_palette(ctx.palette, pos)
    elif mode == "position":
        lit = sample_palette_cyclic(ctx.palette, (gx + gy) / (gw + gh))
    else:
        lit = np.broadcast_to(alive_c, (n, 3))
    cell = dead_c + (lit - dead_c) * (glow * p["brightness"])[:, None]
    return np.where(inside[:, None], cell, bg)


_register(Generator(
    "game_of_life", "Game of Life",
    "A seeded cellular automaton (Conway's Life, HighLife, Seeds, Day & Night or your own birth/survive "
    "rule) shown on a spatial plane: cells light up as a wall, floor or side wall, advancing every step. "
    "Deterministic from the seed, restarting from a fresh seeded board every N generations, with fading "
    "trails, optional wrap-around edges and palette colouring by cell age or position. Outside the board "
    "the plane shows the background colour.",
    [
        P_int("grid_w", "Grid width", 32, MIN_GRID, MAX_GRID, "cells"),
        P_int("grid_h", "Grid height", 20, MIN_GRID, MAX_GRID, "cells"),
        P_int("seed", "Seed", 1, 0, 9999),
        P_select("rule", "Rule", "conway", _RULE_OPTIONS),
        P_text("birth", "Custom birth counts", "3", 12),
        P_text("survive", "Custom survive counts", "23", 12),
        P_number("step_seconds", "Seconds per generation", 0.35, 0.05, 30.0, 0.01, "s"),
        P_number("density", "Initial density", 0.3, 0.02, 0.9, 0.01),
        P_int("restart_after", "Restart after", 300, 20, 5000, "generations"),
        P_bool("wrap", "Wrap around the edges", True),
        P_select("plane", "Plane", "auto", PLANE_OPTIONS),
        P_vec3("center", "Board centre", [0.5, 0.5, 0.5]),
        P_number("scale", "Board size", 1.0, 0.1, 4.0, 0.01, "plane"),
        P_bool("square_cells", "Square cells (use target aspect)", False),
        P_number("aspect", "Target width / height", 1.0, 0.1, 10.0, 0.05),
        P_select("color_mode", "Cell colour", "colors", [
            {"value": "colors", "label": "Alive colour"},
            {"value": "age", "label": "Palette by cell age"},
            {"value": "position", "label": "Palette by position"}]),
        P_palette("palette", "Palette", "neon"),
        P_color("alive_color", "Alive colour", "#7dff6a"),
        P_color("dead_color", "Dead cell colour", "#04070c"),
        P_color("background", "Outside the board", "#000000"),
        P_number("trail", "Trail (fade of dead cells)", 0.6, 0.0, 0.98, 0.01),
        P_number("gap", "Cell separation (dim borders)", 0.0, 0.0, 0.8, 0.01),
        P_number("brightness", "Brightness", 1.0, 0.0, 1.0, 0.01),
    ],
    _g_life, palette_default="neon", check=_check_life,
    keyframe_params=("step_seconds", "trail", "gap", "scale", "brightness"),
))
