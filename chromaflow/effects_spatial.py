"""Further spatial classics from LedFx's 2D families, evaluated over the 3D effect volume.

``concentric``, ``smoke``, ``soap``, ``lava_lamp`` and ``searchlights``. LedFx implements smoke, soap
and similar looks by feeding the previous frame back into the next one. Here each is a closed-form
function of ``(coords, t, params)`` instead, so previews, tests and several devices always agree and
nothing depends on the frame rate or pixel order.
"""

from __future__ import annotations

import math

import numpy as np

from .effects import (
    _AXIS_INDEX,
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
    _register,
    _scaled,
    _smooth01,
    fbm,
    sample_palette,
    sample_palette_cyclic,
    value_noise,
)


def _g_concentric(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    if len(ctx.coords) == 0:
        return np.zeros((0, 3))
    rel = ctx.coords - np.asarray(p["center"], dtype=float)
    _, u, w = _AXIS_INDEX[p["axis"]]
    du, dw = rel[:, u], rel[:, w]
    shape = p["shape"]
    if shape == "sphere":
        r = np.linalg.norm(rel, axis=1)
    elif shape == "square":
        r = np.maximum(np.abs(du), np.abs(dw))
    elif shape == "diamond":
        r = (np.abs(du) + np.abs(dw)) * math.sqrt(0.5)
    else:
        r = np.hypot(du, dw)
    if p["petal_depth"] > 0.0:
        r = r * (1.0 + p["petal_depth"] * np.cos(int(p["petals"]) * np.arctan2(dw, du)))
    phase = 2.0 * r * p["rings"] - p["speed"] * ctx.t
    ring = np.floor(phase)
    frac = phase - ring
    band = (0.5 - 0.5 * np.cos(_TWO_PI * frac)) ** p["sharpness"]
    b = p["base"] + (1.0 - p["base"]) * band
    return _scaled(sample_palette_cyclic(
        ctx.palette, ring * p["color_step"] + frac * p["palette_span"] + p["palette_offset"]), b)


def _g_smoke(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    if len(ctx.coords) == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    h, u, w = _axis_split(ctx.coords, p["axis"])
    if p["flow"] == "down":
        h = 1.0 - h
    sc = p["scale"]
    rise = p["speed"] * ctx.t
    # Columns are stretched along the flow; a slower, larger field curls them sideways as they rise.
    slow = np.stack([u * sc * 0.7, h * sc * 0.6 - rise * 0.6, w * sc * 0.7], axis=1)
    curl_u = value_noise(slow, seed) - 0.5
    curl_w = value_noise(slow + 19.7, seed + 7) - 0.5
    spread = p["curl"] * (0.5 + h)
    pts = np.stack([(u + curl_u * spread) * sc, h * sc * 0.55 - rise, (w + curl_w * spread) * sc], axis=1)
    v = fbm(pts, seed + 31, 3, 1.4)
    threshold = 0.66 - 0.5 * p["density"]
    d = _smooth01((v - threshold) / 0.34)
    d = d * (1.0 - p["dissipate"] * _smooth01(h)) + p["glow"] * (1.0 - _smooth01(h * 2.2))
    d = np.clip(d, 0.0, 1.0)
    return _scaled(sample_palette(ctx.palette, d), 0.1 * d + 0.9 * d ** 1.3)


# Reflection of a soap film: I = sin^2(2 pi n d / lambda) per primary, n = 1.33.
_FILM_WAVELENGTHS_NM = np.array([640.0, 535.0, 450.0])


def _g_soap(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    if len(ctx.coords) == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    h, u, w = _axis_split(ctx.coords, p["axis"])
    t = p["speed"] * ctx.t
    pts = np.stack([u, h, w], axis=1) * p["scale"]
    q1 = fbm(pts + np.array([0.0, t * 0.7, t * 0.2]), seed, 2)
    q2 = fbm(pts + np.array([5.2 - t * 0.3, 1.3, t * 0.25]), seed + 13, 2)
    swirl = p["swirl"]
    flow = fbm(pts * 0.8 + swirl * 3.0 * np.stack([q1 - 0.5, q2 - 0.5, q1 - q2], axis=1), seed + 29, 2)
    # Films drain: thicker (more, finer color bands) towards the bottom.
    film = np.clip(0.5 + (flow - 0.5) * 1.8 + (0.5 - h) * p["drain"], 0.0, None)
    if p["color_mode"] == "palette":
        rgb = sample_palette_cyclic(ctx.palette, film * p["bands"] * 0.5)
    else:
        thickness = 90.0 + 420.0 * film * p["bands"] * 0.5
        rgb = np.sin(_TWO_PI * 1.33 * thickness[:, None] / _FILM_WAVELENGTHS_NM) ** 2
        rgb = rgb ** 1.6  # deepen: overlapping primaries would otherwise wash out to white
    sheen = _smooth01((q2 - 0.6) / 0.2) * p["sheen"]
    return np.clip(rgb * (0.55 + 0.45 * _smooth01(q1 * 1.6 - 0.2))[:, None] + 0.45 * sheen[:, None], 0.0, 1.0)


def _g_lava_lamp(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    if len(ctx.coords) == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    h, u, w = _axis_split(ctx.coords, p["axis"])
    size = p["size"]
    field = np.zeros(len(h))
    for i in range(int(p["blobs"])):
        rate = p["speed"] * (0.55 + 0.9 * _hash01(seed, i, 1))
        cyc = _TWO_PI * (rate * ctx.t + _hash01(seed, i, 2))
        # The second harmonic makes blobs linger at the top and bottom, like cooling wax.
        ch = 0.5 + 0.56 * math.sin(cyc + 0.35 * math.sin(2.0 * cyc))
        cu = 0.5 + p["spread"] * (_hash01(seed, i, 3) - 0.5) + 0.06 * math.sin(0.7 * cyc + 6.0 * i)
        # Half the depth spread, so a wall panel (one depth slice) still catches most blobs.
        cw = 0.5 + 0.5 * p["spread"] * (_hash01(seed, i, 4) - 0.5) + 0.06 * math.cos(0.6 * cyc + 4.0 * i)
        r = size * (0.7 + 0.6 * _hash01(seed, i, 5))
        stretch = 1.0 + 0.35 * math.cos(cyc)  # elongated while travelling
        d2 = (u - cu) ** 2 + (w - cw) ** 2 + ((h - ch) / stretch) ** 2
        field += r * r / (d2 + 0.12 * r * r)
    # Wax pooled at the heater keeps the bottom alive when every blob is up.
    field += 0.9 * np.exp(-np.square(h / (0.5 * size + 0.02)))
    wax = _smooth01((field - 1.0) / max(p["softness"], 1e-3) + 0.5)
    core = np.clip((field - 1.0) / 4.0, 0.0, 1.0)
    pos = 0.45 + 0.35 * (1.0 - np.clip(h, 0.0, 1.0)) + 0.2 * core
    liquid = p["glow"] * (0.35 + 0.65 * (1.0 - np.clip(h, 0.0, 1.0)))
    out = _scaled(sample_palette(ctx.palette, np.clip(pos, 0.0, 1.0)), wax)
    return np.clip(out + _scaled(sample_palette(ctx.palette, np.full(len(h), 0.3)), liquid * (1.0 - wax)), 0.0, 1.0)


def _g_searchlights(ctx: Ctx) -> np.ndarray:
    p = ctx.p
    n = len(ctx.coords)
    if n == 0:
        return np.zeros((0, 3))
    seed = int(p["seed"])
    beams = int(p["beams"])
    origin = np.asarray(p["origin"], dtype=float)
    aim = -1.0 if origin[1] >= 0.5 else 1.0  # from the ceiling shine down, from the floor up
    tan = math.tan(math.radians(p["width"]) * 0.5)
    out = np.zeros((n, 3))
    for i in range(beams):
        lane = (i + 0.5) / beams - 0.5
        o = origin + np.array([lane * p["spacing"], 0.0, 0.0])
        ph = _hash01(seed, i, 1)
        rate = p["speed"] * (0.75 + 0.5 * _hash01(seed, i, 2))
        ax = p["sweep"] * math.sin(_TWO_PI * (rate * ctx.t + ph))
        az = 0.4 * p["sweep"] * math.sin(_TWO_PI * (rate * 0.73 * ctx.t + ph * 3.7))
        d = np.array([math.tan(ax * 1.1), aim, math.tan(az * 1.1)])
        d /= np.linalg.norm(d)
        rel = ctx.coords - o
        along = rel @ d
        perp = np.sqrt(np.maximum(np.einsum("ij,ij->i", rel, rel) - along * along, 0.0))
        radius = np.maximum(along, 0.0) * tan + 0.012
        edge = _smooth01((1.0 - perp / radius) / max(p["softness"], 1e-3))
        halo = p["haze"] * 0.3 * np.exp(-perp / (radius * 1.8))
        b = np.where(along > 0.0, (edge + halo) / (1.0 + p["falloff"] * np.maximum(along, 0.0)), 0.0)
        out += b[:, None] * sample_palette(ctx.palette, (i + 0.5) / beams)
    out += p["base"] * sample_palette(ctx.palette, 0.5)
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- registry

_register(Generator(
    "concentric", "Concentric Shapes",
    "Nested circles, squares, diamonds, petals or spheres flowing out of (or into) a center, each "
    "ring taking the next palette color.",
    [
        P_select("shape", "Shape", "circle", [
            {"value": "circle", "label": "Circles"}, {"value": "square", "label": "Squares"},
            {"value": "diamond", "label": "Diamonds"}, {"value": "sphere", "label": "Spheres (3D)"}]),
        P_select("axis", "View axis", "z", _AXIS_OPTIONS),
        P_vec3("center", "Center", [0.5, 0.5, 0.5]),
        P_number("rings", "Rings", 4.0, 0.5, 20.0, 0.1),
        P_number("speed", "Flow speed", 0.5, -5.0, 5.0, 0.01, "rings/s"),
        P_number("sharpness", "Ring sharpness", 1.2, 0.1, 8.0, 0.1),
        P_int("petals", "Petals", 5, 2, 12),
        P_number("petal_depth", "Petal depth", 0.0, 0.0, 0.6, 0.01),
        P_number("color_step", "Colour step per ring", 0.13, 0.0, 1.0, 0.01),
        P_number("palette_span", "Palette span in ring", 0.1, 0.0, 1.0, 0.01),
        P_number("palette_offset", "Palette offset", 0.0, 0.0, 1.0, 0.01),
        P_number("base", "Base glow", 0.03, 0.0, 1.0, 0.01),
    ],
    _g_concentric, palette_default="party",
    keyframe_params=("rings", "speed", "sharpness", "petal_depth", "base"),
))
_register(Generator(
    "smoke", "Rising Smoke",
    "Soft plumes that rise, curl and thin out, lit from the source. Works as haze, steam or - with a "
    "colored palette - ink in water.",
    [
        P_select("axis", "Flow axis", "y", _AXIS_OPTIONS),
        P_select("flow", "Flow", "up", [{"value": "up", "label": "Rise"}, {"value": "down", "label": "Sink"}]),
        P_number("scale", "Scale", 2.6, 0.3, 10.0, 0.1),
        P_number("speed", "Flow speed", 0.35, 0.0, 3.0, 0.01),
        P_number("curl", "Curl", 0.5, 0.0, 2.0, 0.01),
        P_number("density", "Density", 0.6, 0.0, 1.0, 0.01),
        P_number("dissipate", "Thin out", 0.55, 0.0, 1.0, 0.01),
        P_number("glow", "Source glow", 0.2, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_smoke, palette_default="smoke",
    keyframe_params=("speed", "curl", "density", "dissipate", "glow"),
))
_register(Generator(
    "soap", "Soap Film",
    "Swirling iridescent film: interference colors computed from a draining, folding layer of varying "
    "thickness, or the same flow through any palette.",
    [
        P_select("color_mode", "Colours", "film", [{"value": "film", "label": "Thin-film interference"},
                                                   {"value": "palette", "label": "Palette"}]),
        P_select("axis", "Drain axis", "y", _AXIS_OPTIONS),
        P_number("scale", "Scale", 1.8, 0.2, 8.0, 0.1),
        P_number("speed", "Flow speed", 0.15, 0.0, 2.0, 0.01),
        P_number("swirl", "Swirl", 0.8, 0.0, 2.0, 0.01),
        P_number("bands", "Colour bands", 2.0, 0.2, 8.0, 0.1),
        P_number("drain", "Drain", 0.4, 0.0, 2.0, 0.01),
        P_number("sheen", "Sheen", 0.4, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_soap, palette_default="candy",
    keyframe_params=("speed", "swirl", "bands", "drain", "sheen"),
))
_register(Generator(
    "lava_lamp", "Lava Lamp",
    "Wax blobs that rise, stretch, merge and sink in a warm glowing liquid.",
    [
        P_select("axis", "Vertical axis", "y", _AXIS_OPTIONS),
        P_int("blobs", "Blobs", 6, 1, 12),
        P_number("size", "Blob size", 0.16, 0.03, 0.4, 0.005),
        P_number("speed", "Speed", 0.06, 0.0, 1.0, 0.005, "cycles/s"),
        P_number("spread", "Horizontal spread", 0.8, 0.0, 1.0, 0.01),
        P_number("softness", "Edge softness", 0.5, 0.05, 2.0, 0.01),
        P_number("glow", "Liquid glow", 0.3, 0.0, 1.0, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_lava_lamp, palette_default="lava",
    keyframe_params=("size", "speed", "spread", "softness", "glow"),
))
_register(Generator(
    "searchlights", "Searchlights",
    "Moving-head style light cones sweeping through the volume from the ceiling (or floor), each with "
    "its own palette color, soft edge and haze.",
    [
        P_int("beams", "Beams", 4, 1, 12),
        P_vec3("origin", "Truss center", [0.5, 1.0, 0.5]),
        P_number("spacing", "Beam spacing", 0.8, 0.0, 2.0, 0.01, "norm"),
        P_number("width", "Beam angle", 20.0, 2.0, 80.0, 1.0, "°"),
        P_number("sweep", "Sweep", 0.45, 0.0, 1.2, 0.01),
        P_number("speed", "Sweep speed", 0.15, 0.0, 3.0, 0.01, "Hz"),
        P_number("softness", "Edge softness", 0.5, 0.02, 1.0, 0.01),
        P_number("falloff", "Distance falloff", 0.3, 0.0, 4.0, 0.05),
        P_number("haze", "Haze", 0.25, 0.0, 1.0, 0.01),
        P_number("base", "Base glow", 0.02, 0.0, 0.5, 0.01),
        P_int("seed", "Seed", 1, 0, 9999),
    ],
    _g_searchlights, palette_default="party",
    keyframe_params=("spacing", "width", "sweep", "speed", "haze", "base"),
))
