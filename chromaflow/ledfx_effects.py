"""LedFx effect/colour/gradient translation used by the LedFx importer.

Pure functions, no I/O and no store access. LedFx names and option names are written from public
documentation and shifted between versions, so every mapping is *best effort*: parameters that are
translated approximately are listed in ``notes`` and settings that have no ChromaFlow counterpart are
listed in ``ignored``; nothing is dropped silently, and effect types without a spatial equivalent raise
:class:`Unmapped` with a reason instead of being replaced by a lookalike.
"""

from __future__ import annotations

import colorsys
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from . import effects as fx
from . import media as media_lib

# --------------------------------------------------------------------------- colours

LEDFX_COLORS = {  # LedFx's built-in named colours (approximate values)
    "red": "#ff0000", "orange": "#ff2800", "yellow": "#ffff00", "green": "#00ff00",
    "lightblue": "#0080ff", "light-blue": "#0080ff", "blue": "#0000ff", "purple": "#800080",
    "pink": "#ff0080", "cyan": "#00ffff", "magenta": "#ff00ff", "white": "#ffffff", "black": "#000000",
}
_CSS_COLORS = {
    "aqua": "#00ffff", "brown": "#a52a2a", "gold": "#ffd700", "gray": "#808080", "grey": "#808080",
    "lime": "#00ff00", "navy": "#000080", "teal": "#008080", "violet": "#ee82ee", "indigo": "#4b0082",
    "silver": "#c0c0c0", "maroon": "#800000", "olive": "#808000", "coral": "#ff7f50", "salmon": "#fa8072",
    "turquoise": "#40e0d0", "crimson": "#dc143c", "fuchsia": "#ff00ff", "transparent": "#000000",
}
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)"


def _clamp8(v: float) -> int:
    return max(0, min(255, int(round(v))))


def _component(token: str, scale: float = 255.0) -> float:
    token = token.strip()
    if token.endswith("%"):
        return float(token[:-1]) / 100.0 * scale
    return float(token)


def parse_color(value: Any) -> str | None:
    """Any LedFx colour spelling -> ``#rrggbb`` (alpha is dropped); ``None`` when unrecognised."""
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            return "#{:02x}{:02x}{:02x}".format(*(_clamp8(float(c)) for c in value[:3]))
        except (TypeError, ValueError):
            return None
    if not isinstance(value, str):
        return None
    v = value.strip().lower()
    if not v:
        return None
    if v in LEDFX_COLORS:
        return LEDFX_COLORS[v]
    if v in _CSS_COLORS:
        return _CSS_COLORS[v]
    m = re.fullmatch(r"#([0-9a-f]{3,8})", v)
    if m:
        h = m.group(1)
        if len(h) in (3, 4):
            return "#" + "".join(c * 2 for c in h[:3])
        if len(h) in (6, 8):
            return "#" + h[:6]
        return None
    m = re.fullmatch(r"rgba?\((.*)\)", v)
    if m:
        parts = [p for p in re.split(r"[\s,/]+", m.group(1).strip()) if p]
        try:
            if len(parts) >= 3:
                return "#{:02x}{:02x}{:02x}".format(*(_clamp8(_component(p)) for p in parts[:3]))
        except ValueError:
            return None
        return None
    m = re.fullmatch(r"hsla?\((.*)\)", v)
    if m:
        parts = [p for p in re.split(r"[\s,/]+", m.group(1).strip()) if p]
        try:
            if len(parts) >= 3:
                h = float(parts[0].replace("deg", "")) / 360.0
                s = _component(parts[1], 1.0)
                lum = _component(parts[2], 1.0)
                r, g, b = colorsys.hls_to_rgb(h % 1.0, max(0.0, min(1.0, lum)), max(0.0, min(1.0, s)))
                return f"#{_clamp8(r * 255):02x}{_clamp8(g * 255):02x}{_clamp8(b * 255):02x}"
        except ValueError:
            return None
    return None


# --------------------------------------------------------------------------- CSS gradients


def _split_top_level(text: str, sep: str) -> list[str]:
    out: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if depth == 0 and ((sep == "," and ch == ",") or (sep == " " and ch.isspace())):
            if cur:
                out.append("".join(cur))
                cur = []
            continue
        cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


MAX_PALETTE_COLORS = 64
_GRADIENT_RE = re.compile(r"^\s*(?:repeating-)?(?:linear|radial|conic)-gradient\s*\((.*)\)\s*;?\s*$", re.I | re.S)


def parse_css_gradient(text: str) -> tuple[list[str], list[float] | None]:
    """Parse a CSS ``linear-gradient(...)`` (as LedFx stores gradients) into ``(colors, positions)``.

    The angle/direction argument is ignored (a palette is one-dimensional). Stops without a position
    are spread like CSS does; ``positions`` is ``None`` when the result is evenly spaced. A bare,
    comma-separated list of colours is accepted too. Raises :class:`ValueError` for anything else.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("gradient must be a non-empty string")
    m = _GRADIENT_RE.match(text)
    body = m.group(1) if m else text
    args = [a.strip() for a in _split_top_level(body, ",") if a.strip()]
    stops: list[tuple[str, float | None]] = []
    for arg in args:
        tokens = _split_top_level(arg, " ")
        color = parse_color(tokens[0]) if tokens else None
        if color is None:
            if not stops and not _looks_like_color(arg):  # leading angle / "to right"
                continue
            raise ValueError(f"unrecognised gradient colour {tokens[0] if tokens else arg!r}")
        positions: list[float] = []
        for tok in tokens[1:]:
            mm = re.fullmatch(rf"({_NUM})%", tok)
            if not mm:
                raise ValueError(f"unsupported gradient stop position {tok!r} (only percentages)")
            positions.append(max(0.0, min(1.0, float(mm.group(1)) / 100.0)))
        if not positions:
            stops.append((color, None))
        else:
            for pos in positions[:2]:
                stops.append((color, pos))
    if not stops:
        raise ValueError("gradient has no colour stops")
    if len(stops) > MAX_PALETTE_COLORS:
        raise ValueError(f"gradient has {len(stops)} stops; at most {MAX_PALETTE_COLORS} are supported")
    n = len(stops)
    pos: list[float | None] = [s[1] for s in stops]
    if pos[0] is None:
        pos[0] = 0.0
    if pos[-1] is None:
        pos[-1] = 1.0 if n > 1 else 0.0
    last = 0
    for i in range(1, n):
        if pos[i] is not None:
            pos[i] = max(float(pos[i]), float(pos[last]))  # CSS: positions never decrease
            for j in range(last + 1, i):
                pos[j] = float(pos[last]) + (float(pos[i]) - float(pos[last])) * (j - last) / (i - last)
            last = i
    final = [float(x) for x in pos]  # type: ignore[arg-type]
    colors = [s[0] for s in stops]
    if n == 1 or all(abs(final[i] - i / (n - 1)) < 1e-6 for i in range(n)):
        return colors, None
    return colors, [round(x, 6) for x in final]


def _looks_like_color(arg: str) -> bool:
    return bool(re.match(r"\s*(#|rgb|hsl|[a-z]+\s*$)", arg, re.I)) and not re.search(
        r"\b(deg|turn|rad|grad|to|at|circle|ellipse|closest|farthest)\b", arg, re.I)


# --------------------------------------------------------------------------- LedFx built-in gradients

# LedFx ships named gradients; their exact stops differ between versions, so each is approximated by a
# ChromaFlow built-in palette id or a short list of hex colours. Using one is always reported.
BUILTIN_GRADIENTS: dict[str, Any] = {
    "rainbow": "rainbow", "dancefloor": "party", "plasma": "neon", "ocean": "ocean", "sunset": "sunset",
    "borealis": "aurora", "frost": "ice", "winter": "ice", "jungle": "forest", "rust": "ember",
    "spring": "candy", "winamp": "vu",
    "viridis": ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"],
    "christmas": ["#ff0000", "#00aa00", "#ff0000", "#00aa00"],
}


# --------------------------------------------------------------------------- palette resolution


@dataclass
class PaletteSpec:
    """A layer palette: literal ``stops``, a ``ref`` to a built-in/custom palette id, or neither."""

    stops: list[dict[str, Any]] | None = None
    ref: str | None = None
    note: str | None = None

    def apply(self, layer: dict[str, Any]) -> None:
        if self.stops is not None:
            layer["palette"] = self.stops
        elif self.ref is not None:
            layer["palette_ref"] = self.ref


def stops_from(colors: list[str], positions: list[float] | None = None) -> list[dict[str, Any]]:
    n = len(colors)
    if positions is None:
        positions = [0.0, 1.0] if n == 1 else [i / (n - 1) for i in range(n)]
        if n == 1:
            colors = [colors[0], colors[0]]
    return [{"pos": float(p), "color": c} for p, c in zip(positions, colors, strict=True)]


@dataclass
class PaletteResolver:
    """Resolves the many ways LedFx names a gradient/colour into a :class:`PaletteSpec`."""

    gradient_ids: dict[str, str] = field(default_factory=dict)  # user gradient name -> palette id
    color_ids: dict[str, str] = field(default_factory=dict)  # user colour name -> palette id

    def gradient(self, value: Any) -> PaletteSpec | None:
        if not isinstance(value, str) or not value.strip():
            return None
        v = value.strip()
        for table in (self.gradient_ids, self.color_ids):
            if v in table:
                return PaletteSpec(ref=table[v])
            for name, pid in table.items():
                if name.lower() == v.lower():
                    return PaletteSpec(ref=pid)
        if re.match(r"^\s*(?:repeating-)?(?:linear|radial|conic)-gradient", v, re.I):
            try:
                colors, pos = parse_css_gradient(v)
            except ValueError as exc:
                return PaletteSpec(note=f"gradient could not be parsed ({exc}); generator default palette used")
            return PaletteSpec(stops=stops_from(colors, pos))
        key = v.lower().replace(" ", "")
        if key in BUILTIN_GRADIENTS:
            tgt = BUILTIN_GRADIENTS[key]
            if isinstance(tgt, str):
                return PaletteSpec(ref=tgt, note=f"LedFx gradient {v!r} approximated by palette {tgt!r}")
            return PaletteSpec(stops=stops_from(tgt), note=f"LedFx gradient {v!r} approximated")
        color = parse_color(v)
        if color:
            return PaletteSpec(stops=stops_from([color]))
        return PaletteSpec(note=f"unknown gradient {v!r}; generator default palette used")

    def color(self, value: Any, default: str | None = None) -> str | None:
        if isinstance(value, str) and value in self.color_ids:
            return None
        return parse_color(value) or default


# --------------------------------------------------------------------------- mapping machinery


class Unmapped(Exception):
    """The LedFx effect type has no ChromaFlow equivalent (``args[0]`` is the reason)."""


@dataclass
class Mapped:
    type: str  # normalised LedFx type
    label: str
    layers: list[dict[str, Any]]
    brightness: float = 1.0
    notes: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)
    generators: list[str] = field(default_factory=list)


class _Cfg:
    """A read-tracking view of an effect config so unconsumed settings can be reported."""

    def __init__(self, raw: Any):
        self.raw: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
        self.used: set[str] = set()

    def get(self, key: str, default: Any = None) -> Any:
        self.used.add(key)
        return self.raw.get(key, default)

    def num(self, key: str, default: float) -> float:
        v = self.get(key)
        if v is None or isinstance(v, bool):
            return float(default)
        try:
            f = float(v)
        except (TypeError, ValueError):
            return float(default)
        return f if math.isfinite(f) else float(default)

    def flag(self, key: str, default: bool = False) -> bool:
        v = self.get(key)
        return default if v is None else bool(v)

    def has(self, key: str) -> bool:
        return key in self.raw

    def unused(self) -> list[str]:
        return sorted(k for k in self.raw if k not in self.used)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class _Builder:
    def __init__(self, cfg: _Cfg, resolver: PaletteResolver, media: Iterable[str] = ()):
        self.cfg = cfg
        self.resolver = resolver
        self.ledfx_type: Any = None
        self.media = list(media)  # uploaded ChromaFlow media asset names (built-ins are always known)
        self.layers: list[dict[str, Any]] = []
        self.notes: list[str] = []
        self.generators: list[str] = []

    def note(self, text: str) -> None:
        if text and text not in self.notes:
            self.notes.append(text)

    def palette(self, key: str = "gradient", fallback: str | None = None) -> PaletteSpec | None:
        spec = self.resolver.gradient(self.cfg.get(key))
        if spec is not None and spec.note:
            self.note(spec.note)
        if spec is None or (spec.stops is None and spec.ref is None):
            if fallback:
                return PaletteSpec(ref=fallback)
            return None
        return spec

    def three_colors(self, keys: tuple[str, str, str], defaults: tuple[str, str, str]) -> PaletteSpec:
        cols = []
        for k, d in zip(keys, defaults, strict=True):
            raw = self.cfg.get(k)
            c = parse_color(raw) if raw is not None else None
            if c is None and raw is not None:
                self.note(f"colour {raw!r} for {k} not understood; default used")
            cols.append(c or parse_color(d) or "#ffffff")
        return PaletteSpec(stops=stops_from(cols, [0.0, 0.5, 1.0]))

    def add(self, gtype: str, params: dict[str, Any], palette: PaletteSpec | None = None,
            **extra: Any) -> dict[str, Any]:
        gen = fx.GENERATORS[gtype]
        specs = {s["name"]: s for s in gen.params}
        out: dict[str, Any] = {}
        for k, v in params.items():
            spec = specs[k]  # KeyError = a bug in this table
            if spec["type"] in ("number", "int"):
                v = float(v)
                clamped = _clamp(v, spec["min"], spec["max"])
                if abs(clamped - v) > 1e-9:
                    self.note(f"{gtype}.{k} {v:g} clamped to {clamped:g}")
                v = int(round(clamped)) if spec["type"] == "int" else round(clamped, 4)
            out[k] = v
        layer: dict[str, Any] = {"type": gtype, "params": out, "blend_mode": "normal", "opacity": 1.0,
                                 "enabled": True, "keyframes": {}}
        if palette is not None:
            palette.apply(layer)
        layer.update(extra)
        self.layers.append(layer)
        self.generators.append(gtype)
        return layer


# --------------------------------------------------------------------------- per-effect mappers


def _speed(v: float, per_unit: float) -> float:
    return v * per_unit


def _m_single_color(b: _Builder) -> None:
    raw = b.cfg.get("color")
    color = parse_color(raw) or "#ffffff"
    if raw is not None and parse_color(raw) is None:
        b.note(f"colour {raw!r} not understood; white used")
    b.add("solid", {"color": color})


def _m_gradient(b: _Builder) -> None:
    pal = b.palette(fallback="rainbow")
    roll = b.cfg.num("gradient_roll", 0.0)
    if roll > 0:
        b.note("gradient_roll converted to a palette cycle (approximate speed)")
        b.add("palette_cycle", {"cycle_seconds": 60.0 / max(roll, 0.1), "axis": "x", "span": 1.0, "offset": 0.0}, pal)
    else:
        b.add("gradient", {"axis": "x", "reverse": False}, pal)


def _m_rainbow(b: _Builder) -> None:
    speed = max(b.cfg.num("speed", 1.0), 0.05)
    freq = b.cfg.num("frequency", 1.0)
    b.add("palette_cycle", {"cycle_seconds": 30.0 / speed, "axis": "x", "span": _clamp(freq, 0.1, 4.0), "offset": 0.0},
          PaletteSpec(ref="rainbow"))


def _m_fade(b: _Builder) -> None:
    pal = b.palette(fallback="rainbow")
    speed = max(b.cfg.num("speed", 1.0), 0.05)
    b.add("palette_cycle", {"cycle_seconds": 30.0 / speed, "axis": "none", "span": 0.0, "offset": 0.0}, pal)


def _m_twinkle(b: _Builder) -> None:
    pal = b.palette(fallback="white")
    speed = b.cfg.num("speed", 1.0)
    b.add("sparkle", {"rate": 0.8 * max(speed, 0.1), "density": _clamp(b.cfg.num("density", 12.0), 1.0, 120.0),
                      "palette_span": 1.0}, pal)


def _m_melt(b: _Builder) -> None:
    b.add("melt", {"speed": _speed(b.cfg.num("speed", 5.0), 0.05)}, b.palette(fallback="lava"))
    b.note("LedFx melt is audio reactive; ChromaFlow's melt is a kinetic effect (add an audio layer for reactivity)")


def _m_twirl(b: _Builder) -> None:
    b.add("twirl", {"speed": _speed(b.cfg.num("speed", 1.0), 0.2)}, b.palette(fallback="rainbow"))


def _m_scroll(b: _Builder) -> None:
    count = b.cfg.num("count", 4.0)
    b.add("scroll", {"mode": "bands", "direction": "right", "speed": _speed(b.cfg.num("speed", 3.0), 0.07),
                     "repeat": _clamp(count, 0.1, 12.0)}, b.palette(fallback="rainbow"))


def _m_wobble(b: _Builder) -> None:
    b.add("wobble", {"speed": _speed(b.cfg.num("speed", 1.0), 0.4)}, b.palette(fallback="ocean"))


def _m_bounce(b: _Builder) -> None:
    balls = b.cfg.num("number_of_balls", b.cfg.num("count", 4.0))
    b.add("bounce", {"balls": balls, "speed": _speed(b.cfg.num("speed", 1.0), 0.45)}, b.palette(fallback="candy"))


def _m_crawler(b: _Builder) -> None:
    b.add("crawler", {"heads": b.cfg.num("count", 4.0), "speed": _speed(b.cfg.num("speed", 1.0), 0.3)},
          b.palette(fallback="rainbow"))


def _m_strobe(b: _Builder) -> None:
    pal = b.palette(fallback="white")
    b.add("strobe", {"sync": "beat", "intensity": 1.0}, pal)
    b.note("strobe is locked to the detected beat; set Sync to Time for a fixed rate")


def _m_real_strobe(b: _Builder) -> None:
    freq = b.cfg.num("strobe_frequency", b.cfg.num("frequency", 3.0))
    b.add("strobe", {"sync": "time", "rate": freq}, b.palette(fallback="white"))


def _energy_palette(b: _Builder) -> PaletteSpec:
    if b.cfg.has("color_lows") or b.cfg.has("color_mids") or b.cfg.has("color_high"):
        return b.three_colors(("color_lows", "color_mids", "color_high"), ("red", "green", "blue"))
    return b.palette(fallback="aurora") or PaletteSpec(ref="aurora")


def _sens(b: _Builder, default: float = 0.5) -> float:
    return _clamp(0.4 + 2.6 * b.cfg.num("sensitivity", default), 0.1, 4.0)


def _m_energy(b: _Builder) -> None:
    b.cfg.get("mixing_mode")
    b.cfg.get("frequency_range")  # both are reported in the note below instead of as "ignored"
    b.add("audio_energy", {"reactivity": _sens(b), "source": "level"}, _energy_palette(b))
    b.note("LedFx's frequency_range/mixing_mode are not used; energy follows overall level")


def _m_power(b: _Builder) -> None:
    b.add("audio_power", {"reactivity": _sens(b)}, _energy_palette(b))


def _m_spectrum(b: _Builder) -> None:
    b.add("spectrum_bars", {"layout": "bars", "bars": b.cfg.num("bands", b.cfg.num("bars", 24)),
                            "reactivity": _sens(b)}, b.palette(fallback="spectrum"))


def _m_equalizer2d(b: _Builder) -> None:
    b.add("spectrum_bars", {"layout": "bars", "bars": b.cfg.num("bands", 16), "stub": 0.05,
                            "reactivity": _sens(b)}, b.palette(fallback="spectrum"))


def _m_waterfall(b: _Builder) -> None:
    b.add("eq2d", {"mode": "waterfall", "reactivity": _sens(b)}, b.palette(fallback="spectrum"))


def _m_wavelength(b: _Builder) -> None:
    b.add("audio_wave", {"reactivity": _sens(b)}, b.palette(fallback="aurora"))


def _m_pitch(b: _Builder) -> None:
    b.add("audio_pitch", {"reactivity": _sens(b)}, b.palette(fallback="rainbow"))


def _m_magnitude(b: _Builder) -> None:
    b.add("magnitude", {"reactivity": _sens(b)}, b.palette(fallback="spectrum"))


def _m_bar(b: _Builder) -> None:
    b.add("bar", {"size": _clamp(b.cfg.num("bar_width", 0.14), 0.02, 0.8)}, b.palette(fallback="party"))


def _m_multibar(b: _Builder) -> None:
    b.add("multi_bar", {"bars": b.cfg.num("bars", b.cfg.num("count", 5)), "reactivity": _sens(b)},
          b.palette(fallback="spectrum"))


def _m_blocks(b: _Builder) -> None:
    b.add("bleep", {"shape": "cell", "pings": b.cfg.num("block_count", 2)}, b.palette(fallback="candy"))
    b.note("LedFx blocks approximated by beat-lit grid cells (bleep)")


def _m_concentric(b: _Builder) -> None:
    b.add("concentric", {"speed": _speed(b.cfg.num("speed", 1.0), 0.5), "rings": b.cfg.num("rings", 4.0)},
          b.palette(fallback="party"))


def _m_digitalrain(b: _Builder) -> None:
    b.add("matrix_rain", {"speed": _speed(b.cfg.num("speed", 1.0), 0.4)}, b.palette(fallback="matrix"))


def _m_flame(b: _Builder) -> None:
    b.add("fire", {"speed": _speed(b.cfg.num("speed", 1.0), 0.8), "intensity": b.cfg.num("intensity", 1.0)},
          b.palette(fallback="fire"))


def _m_noise(b: _Builder) -> None:
    b.add("noise", {"speed": _speed(b.cfg.num("speed", 1.0), 0.1), "scale": b.cfg.num("zoom", 2.0)},
          b.palette(fallback="forest"))


def _m_plasma(b: _Builder) -> None:
    b.add("plasma", {"speed": _speed(b.cfg.num("speed", 1.0), 0.2)}, b.palette(fallback="aurora"))


def _m_soap(b: _Builder) -> None:
    b.add("soap", {"speed": _speed(b.cfg.num("speed", 1.0), 0.15)})


def _m_lava(b: _Builder) -> None:
    b.add("lava_lamp", {"speed": _speed(b.cfg.num("speed", 1.0), 0.06)}, b.palette(fallback="lava"))


def _m_rain(b: _Builder) -> None:
    b.add("rain", {"speed": _speed(b.cfg.num("speed", 1.0), 1.6)}, b.palette(fallback="ice"))


def _m_number(b: _Builder) -> None:
    text = b.cfg.get("text") or b.cfg.get("number") or b.cfg.get("value") or "0"
    text = str(text)[:48]
    pal = b.palette(fallback="neon")
    b.add("number", {"text": text, "mode": "text"}, pal)
    b.note("number text is static; use the counter/clock modes on the layer for live values")


def _m_filter(b: _Builder) -> None:
    hue = b.cfg.num("hue", 0.0)
    hue_deg = hue * 360.0 if abs(hue) <= 1.0 else hue
    b.add("filter", {"hue_shift": _clamp(hue_deg, -180.0, 180.0), "saturation": b.cfg.num("saturation", 1.0),
                     "brightness": b.cfg.num("value", 1.0), "contrast": b.cfg.num("contrast", 1.0)},
          b.palette(fallback="rainbow"))
    b.note("LedFx filter grades another virtual; ChromaFlow's filter grades its own palette source. "
           "Stack it over other layers with an overlay/multiply blend instead")


def _m_bleep(b: _Builder) -> None:
    b.add("bleep", {}, b.palette(fallback="candy"))


def _m_scan(b: _Builder) -> None:
    b.add("wipe", {"speed": _speed(b.cfg.num("speed", 1.0), 0.15), "width": _clamp(b.cfg.num("width", 0.12), 0.01, 1.0),
                   "direction": "right"}, b.palette(fallback="party"))
    b.note("LedFx scan (beat-driven bar) approximated by a continuously sweeping wipe bar")


def _m_marching(b: _Builder) -> None:
    b.add("scroll", {"mode": "bands", "direction": "right", "speed": _speed(b.cfg.num("speed", 1.0), 0.1),
                     "repeat": _clamp(b.cfg.num("count", 4.0), 0.1, 12.0)}, b.palette(fallback="rainbow"))


def _m_radial(b: _Builder) -> None:
    b.add("radial_pulse", {"speed": _speed(b.cfg.num("speed", 1.0), 0.25)}, b.palette(fallback="aurora"))


def _m_pulse(b: _Builder) -> None:
    b.add("pulse", {"sync": "beat"}, b.palette(fallback="party"))


def _m_fire(b: _Builder) -> None:
    b.add("fire", {"speed": _speed(b.cfg.num("speed", 1.0), 0.8)}, b.palette(fallback="fire"))


# --- media effects ------------------------------------------------------------------------------------

_ASSET_KEYS = ("image_location", "image_source", "image_path", "image", "image_url", "gif_location", "gif_path",
               "gif", "file", "filename", "path", "url", "source", "asset")
_FIT_MAP = {"fill": "fill", "cover": "fill", "crop": "fill", "fit": "fit", "contain": "fit", "stretch": "stretch",
            "resize": "stretch", "tile": "tile"}


def _asset_basename(raw: str) -> str:
    text = raw.strip().replace("\\", "/")
    text = re.split(r"[?#]", text, maxsplit=1)[0] if re.match(r"^[a-z]+://", text, re.I) else text
    return text.rstrip("/").rsplit("/", 1)[-1].strip()


def resolve_media_asset(raw: str, uploaded: Iterable[str] = ()) -> tuple[str, str] | None:
    """Match a LedFx image reference (file name, path or URL) to a ChromaFlow asset.

    Returns ``(asset_name, how)`` or ``None``. Built-in pictures match by their short name
    (``neon-sign``, ``neon_sign.gif``, ``builtin:neon-sign``); uploaded assets match by file name,
    case-insensitively, also after the same sanitising an upload applies to a client file name.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    base = _asset_basename(raw)
    if not base:
        return None
    if raw.strip().lower() in media_lib.BUILTINS:
        return raw.strip().lower(), "built-in picture"
    stem = base.rpartition(".")[0] if base.rpartition(".")[2].lower() in media_lib.EXTENSIONS else base
    norm = re.sub(r"[\s_]+", "-", stem.strip().lower())
    for name in media_lib.BUILTINS:
        if norm == name[len(media_lib.BUILTIN_PREFIX):]:
            return name, "built-in picture"
    names = list(uploaded)
    for cand in (base, media_lib.sanitize_name(base)):
        if not cand:
            continue
        for name in names:
            if name.lower() == cand.lower():
                return name, "uploaded media asset"
    return None


def _media_common(b: _Builder) -> tuple[str, dict[str, Any]]:
    ref = next((b.cfg.raw[k] for k in _ASSET_KEYS if isinstance(b.cfg.raw.get(k), str) and b.cfg.raw[k].strip()), None)
    b.cfg.used.update(_ASSET_KEYS)
    if not isinstance(ref, str):
        raise Unmapped(f"LedFx effect {b.ledfx_type!r} has no image reference (file name or URL) in its config; "
                       "upload the picture in Media and add an image layer by hand")
    hit = resolve_media_asset(ref, b.media)
    if hit is None:
        raise Unmapped(
            f"LedFx effect {b.ledfx_type!r} uses {ref!r}, which matches no ChromaFlow media asset (built-ins: "
            f"{', '.join(media_lib.BUILTINS)}); upload the file in Media under the same file name and import again")
    asset, how = hit
    b.note(f"image {ref!r} matched {how} {asset!r}")
    params: dict[str, Any] = {"asset": asset}
    fit = b.cfg.get("resize_method") or b.cfg.get("fit") or b.cfg.get("resize")
    if isinstance(fit, str):
        mapped = _FIT_MAP.get(fit.strip().lower())
        if mapped:
            params["fit"] = mapped
        else:
            b.note(f"resize method {fit!r} not understood; stretch used")
    return asset, params


def _m_gifplayer(b: _Builder) -> None:
    _, params = _media_common(b)
    params.setdefault("fit", "fill")
    params["loop"] = True
    if b.cfg.flag("ping_pong"):
        b.note("ping_pong playback is not supported; the animation loops forward")
    for k in ("gif_fps", "fps", "frame_rate"):
        b.cfg.get(k)  # frame timing comes from the file itself
    bg = parse_color(b.cfg.get("bg_color")) if b.cfg.has("bg_color") else None
    if bg:
        params["background"] = bg
    b.add("image", params)
    b.note("frame timing is taken from the file, not from LedFx's fps setting")


def _m_imagespin(b: _Builder) -> None:
    _, params = _media_common(b)
    params.setdefault("fit", "fill")
    spin = b.cfg.num("speed", b.cfg.num("spin", 0.0)) if (b.cfg.has("speed") or b.cfg.has("spin")) else 0.0
    if spin:
        b.note("LedFx image spin is not translated (ChromaFlow rotates in 90 degree steps); the picture is shown unrotated")
    b.add("image", params)


# --- Game of Life -------------------------------------------------------------------------------------

def _rule_tables() -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    from .simulation import RULES

    names = {re.sub(r"[^a-z0-9]", "", k): k for k in RULES}
    names.update({"life": "conway", "dayandnight": "day_night"})
    return names, {(b, s): k for k, (_, b, s) in RULES.items()}


def _m_game_of_life(b: _Builder) -> None:
    c = b.cfg
    params: dict[str, Any] = {}
    # grid size: LedFx effects typically take it from the matrix; accept explicit hints when present
    gw = c.get("grid_w") or c.get("width") or c.get("cells_x")
    gh = c.get("grid_h") or c.get("height") or c.get("cells_y")
    if isinstance(gw, (int, float)) and not isinstance(gw, bool) and gw > 0:
        params["grid_w"] = int(gw)
    if isinstance(gh, (int, float)) and not isinstance(gh, bool) and gh > 0:
        params["grid_h"] = int(gh)
    # rule: "B3/S23" notation, a named rule, or separate birth/survive digits
    rule = c.get("rule")
    if isinstance(rule, str) and rule.strip():
        names, by_digits = _rule_tables()
        key = re.sub(r"[^a-z0-9/&]", "", rule.lower().replace("&", "and"))
        m = re.fullmatch(r"b(\d*)/s(\d*)", key)
        if key in names:
            params["rule"] = names[key]
        elif m:
            named = by_digits.get((m.group(1), m.group(2)))
            if named:
                params["rule"] = named
            else:
                params.update(rule="custom", birth=re.sub(r"[^0-8]", "", m.group(1)),
                              survive=re.sub(r"[^0-8]", "", m.group(2)))
        else:
            b.note(f"rule {rule!r} not understood; Conway's rule used")
    elif c.has("birth") or c.has("survive"):
        params.update(rule="custom", birth=re.sub(r"[^0-8]", "", str(c.get("birth") or "")),
                      survive=re.sub(r"[^0-8]", "", str(c.get("survive") or "")))
    seed = c.get("seed") if c.has("seed") else c.get("random_seed")
    if isinstance(seed, (int, float)) and not isinstance(seed, bool):
        params["seed"] = int(abs(seed)) % 10000
    dens = c.get("density") if c.has("density") else (c.get("initial_density") if c.has("initial_density") else c.get("fill"))
    if isinstance(dens, (int, float)) and not isinstance(dens, bool):
        params["density"] = dens / 100.0 if dens > 1.0 else dens
    for k in ("wrap", "wrap_around", "torus"):
        if c.has(k):
            params["wrap"] = c.flag(k)
    # speed: fps-like keys are generations per second; a bare ``speed`` multiplies the default pace
    for k in ("fps", "steps_per_second", "speed"):
        if c.has(k):
            v = c.num(k, 0.0)
            if v > 0:
                params["step_seconds"] = (0.35 if k == "speed" else 1.0) / v
            break
    trail = c.num("trail", c.num("fade", c.num("decay", -1.0)))
    if trail >= 0:
        params["trail"] = _clamp(trail, 0.0, 0.98)
    alive = parse_color(c.get("alive_color") or c.get("color")) if (c.has("alive_color") or c.has("color")) else None
    if alive:
        params["alive_color"] = alive
    dead = parse_color(c.get("dead_color")) if c.has("dead_color") else None
    if dead:
        params["dead_color"] = dead
    pal = b.palette(fallback=None) if c.has("gradient") else None
    if pal is not None:
        params["color_mode"] = "age"
    b.add("game_of_life", params, pal)
    b.note("LedFx's Game of Life board is mapped onto a seeded ChromaFlow board; the exact cell pattern differs")


# normalised LedFx type -> (label, mapper, approximate?)
_TABLE: dict[str, tuple[str, Any, bool]] = {
    "singlecolor": ("Single Color", _m_single_color, False),
    "color": ("Single Color", _m_single_color, False),
    "gradient": ("Gradient", _m_gradient, False),
    "rainbow": ("Rainbow", _m_rainbow, True),
    "fade": ("Fade", _m_fade, True),
    "twinkle": ("Twinkle", _m_twinkle, True),
    "sparkle": ("Sparkle", _m_twinkle, True),
    "melt": ("Melt", _m_melt, True),
    "twirl": ("Twirl", _m_twirl, True),
    "scroll": ("Scroll", _m_scroll, True),
    "wobble": ("Wobble", _m_wobble, True),
    "bounce": ("Bounce", _m_bounce, True),
    "crawler": ("Crawler", _m_crawler, True),
    "strobe": ("Strobe", _m_strobe, True),
    "realstrobe": ("Real Strobe", _m_real_strobe, True),
    "energy": ("Energy", _m_energy, True),
    "power": ("Power", _m_power, True),
    "bladepower": ("Blade Power", _m_power, True),
    "bands": ("Bands", _m_power, True),
    "spectrum": ("Spectrum", _m_spectrum, True),
    "equalizer": ("Equalizer", _m_spectrum, True),
    "equalizer2d": ("Equalizer 2D", _m_equalizer2d, True),
    "waterfall": ("Waterfall", _m_waterfall, True),
    "waterfall2d": ("Waterfall 2D", _m_waterfall, True),
    "wavelength": ("Wavelength", _m_wavelength, True),
    "pitchspectrum": ("Pitch Spectrum", _m_pitch, True),
    "magnitude": ("Magnitude", _m_magnitude, True),
    "bar": ("Bar", _m_bar, True),
    "multibar": ("Multi Bar", _m_multibar, True),
    "blocks": ("Blocks", _m_blocks, True),
    "concentric": ("Concentric", _m_concentric, True),
    "digitalrain2d": ("Digital Rain", _m_digitalrain, True),
    "digitalrain": ("Digital Rain", _m_digitalrain, True),
    "flame2d": ("Flame", _m_flame, True),
    "flame": ("Flame", _m_flame, True),
    "noise2d": ("Noise", _m_noise, True),
    "plasma2d": ("Plasma", _m_plasma, True),
    "soap": ("Soap", _m_soap, True),
    "lavalamp": ("Lava Lamp", _m_lava, True),
    "rain": ("Rain", _m_rain, True),
    "number": ("Number", _m_number, True),
    "texter2d": ("Texter", _m_number, True),
    "filter": ("Filter", _m_filter, True),
    "bleep": ("Bleep", _m_bleep, True),
    "keybeat2d": ("Keybeat", _m_bleep, True),
    "keybeat": ("Keybeat", _m_bleep, True),
    "scan": ("Scan", _m_scan, True),
    "marching": ("Marching", _m_marching, True),
    "radial": ("Radial", _m_radial, True),
    "pulse": ("Pulse", _m_pulse, True),
    "bandsmatrix": ("Bands Matrix", _m_equalizer2d, True),
    "audiobar": ("Audio Bar", _m_bar, True),
    "noise": ("Noise", _m_noise, True),
    "plasma": ("Plasma", _m_plasma, True),
    "fire": ("Fire", _m_fire, True),
    "raindrop": ("Raindrop", _m_rain, True),
    "gameoflife": ("Game of Life", _m_game_of_life, True),
    "gameoflife2d": ("Game of Life", _m_game_of_life, True),
    "life": ("Game of Life", _m_game_of_life, True),
    "life2d": ("Game of Life", _m_game_of_life, True),
    "gifplayer": ("GIF Player", _m_gifplayer, True),
    "gif": ("GIF Player", _m_gifplayer, True),
    "imagespin": ("Image Spin", _m_imagespin, True),
    "image": ("Image", _m_imagespin, True),
    "imageplayer": ("Image", _m_imagespin, True),
}

_UNSUPPORTED_RE = [
    (re.compile(r"gif|image|video|webcam|camera|screen"),
     "this image/video-like effect has no ChromaFlow equivalent (supported: gifplayer, imagespin/image); video, webcam and screen-capture effects are not implemented"),
    (re.compile(r"sentry"),
     "this stateful simulation effect has no ChromaFlow equivalent (only game_of_life is translated)"),
    (re.compile(r"blender|clone|mask|copy"),
     "composite effects that reference other virtuals have no equivalent; rebuild them with layers and blend modes"),
]


def normalize_type(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def known_types() -> list[str]:
    return sorted(_TABLE)


def map_effect(ledfx_type: Any, config: Any, resolver: PaletteResolver,
               media: Iterable[str] = ()) -> Mapped:
    """Translate one LedFx effect (type + config) into ChromaFlow layers. Raises :class:`Unmapped`."""
    key = normalize_type(ledfx_type)
    if not key:
        raise Unmapped("effect type is missing")
    entry = _TABLE.get(key)
    if entry is None:
        for rx, reason in _UNSUPPORTED_RE:
            if rx.search(key):
                raise Unmapped(f"LedFx effect {ledfx_type!r}: {reason}")
        raise Unmapped(f"LedFx effect {ledfx_type!r} has no ChromaFlow equivalent")
    label, mapper, approx = entry
    cfg = _Cfg(config)
    b = _Builder(cfg, resolver, media)
    b.ledfx_type = ledfx_type
    mapper(b)
    # --- settings shared by every LedFx effect
    brightness = _clamp(cfg.num("brightness", 1.0), 0.0, 1.0)
    bg = parse_color(cfg.get("background_color")) if cfg.has("background_color") else None
    bg_b = _clamp(cfg.num("background_brightness", 1.0), 0.0, 1.0)
    if bg and bg != "#000000" and bg_b > 0.0:
        b.layers.insert(0, {"type": "solid", "params": {"color": _scale_hex(bg, bg_b)}, "blend_mode": "normal",
                            "opacity": 1.0, "enabled": True, "keyframes": {}})
        b.generators.insert(0, "solid")
        for layer in b.layers[1:]:  # the effect now sits on top of its background
            if layer["type"] != "solid":
                layer["blend_mode"] = "add"
                break
    transform: dict[str, Any] = {}
    if cfg.flag("mirror"):
        transform["mirror"] = "x"
    if cfg.flag("flip"):
        transform["flip_x"] = True
    if transform:
        for layer in b.layers:
            if layer["type"] != "solid" or len(b.layers) == 1:
                layer["transform"] = dict(transform)
    blur = cfg.num("blur", 0.0)
    if blur > 0:
        b.note(f"blur {blur:g} dropped: ChromaFlow has no generic blur (pixels have no neighbour topology)")
    ignored = [k for k in cfg.unused()]
    notes = list(b.notes)
    if approx:
        notes.insert(0, f"LedFx {label!r} approximated by ChromaFlow generator(s) {sorted(set(b.generators))}")
    return Mapped(type=key, label=label, layers=b.layers, brightness=brightness, notes=notes, ignored=ignored,
                  generators=list(b.generators))


def _scale_hex(color: str, factor: float) -> str:
    v = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#{:02x}{:02x}{:02x}".format(*(_clamp8(c * factor) for c in v))
