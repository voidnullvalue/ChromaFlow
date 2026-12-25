"""Pydantic domain models and validation for ChromaFlow.

All persisted entities are plain JSON documents validated through these models.
The coordinate convention is right-handed, meters: +X right, +Y up, +Z front to back.
"""

from __future__ import annotations

import ipaddress
import math
import re
import secrets
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic import ValidationError as PydanticValidationError

HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
HOST_RE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9\-\.]{0,253}[A-Za-z0-9])?$")


class ValidationError(ValueError):
    """Domain validation failed. Carries a human readable message."""


def new_id(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(4)}"


def describe_error(exc: Exception) -> str:
    """Readable validation message without echoing input values (they may contain credentials)."""
    if not isinstance(exc, PydanticValidationError):
        return str(exc)
    parts = []
    for err in exc.errors(include_url=False, include_context=False, include_input=False):
        loc = ".".join(str(x) for x in err["loc"])
        parts.append(f"{loc}: {err['msg']}" if loc else err["msg"])
    return "; ".join(parts)


class StrictModel(BaseModel):
    # NaN/Infinity are valid to Python's JSON parser but poison every downstream frame.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# --------------------------------------------------------------------------- devices

# Built-in fixture profiles. Custom wiring must be verified per receiver firmware;
# ChromaFlow ships only profiles whose channel layout is unambiguous RGB/RGBW.
PROFILES: dict[str, dict[str, Any]] = {
    "pixel-rgb": {
        "name": "Addressable RGB pixel array",
        "channels": "RGB",
        "single_emitter": False,
        "description": "Generic 3-channel-per-pixel stream (WS281x, SK6812 RGB, DDP/sACN pixel streams).",
    },
    "pixel-rgbw": {
        "name": "Addressable RGBW pixel array",
        "channels": "RGBW",
        "single_emitter": False,
        "description": "Generic 4-channel-per-pixel stream. Verify receiver white handling before use.",
    },
    "point-rgb": {
        "name": "Single RGB emitter (wash/par)",
        "channels": "RGB",
        "single_emitter": True,
        "description": "One independently controllable color point built from one RGB pixel.",
    },
    "point-rgbw": {
        "name": "Single RGBW emitter (wash/par)",
        "channels": "RGBW",
        "single_emitter": True,
        "description": "One independently controllable color point built from one RGBW pixel.",
    },
    "custom-rgb": {
        "name": "Custom RGB fixture",
        "channels": "RGB",
        "single_emitter": False,
        "description": "Explicit custom fixture; channel layout must match verified receiver wiring.",
    },
    "custom-rgbw": {
        "name": "Custom RGBW fixture",
        "channels": "RGBW",
        "single_emitter": False,
        "description": "Explicit custom RGBW fixture; channel layout and white handling must be verified.",
    },
}


def _validate_host(host: str) -> str:
    host = host.strip()
    if not host or len(host) > 253:
        raise ValueError("host must be a non-empty hostname or IP address")
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    if not HOST_RE.match(host) or ".." in host:
        raise ValueError("host must be a valid hostname or IP address")
    return host


class Device(StrictModel):
    """A physical network endpoint. Fixtures are logical outputs patched within it."""

    id: str = ""
    name: str = Field(min_length=1, max_length=120)
    protocol: Literal["ddp", "sacn"]
    host: str
    port: int | None = Field(default=None, ge=1, le=65535)
    channels: Literal["RGB", "RGBW"] = "RGB"
    pixel_count: int = Field(default=1, ge=1, le=60000)
    output_enabled: bool = True
    tags: list[str] = Field(default_factory=list)

    # DDP
    offset_pixels: int = Field(default=0, ge=0)
    payload_pixels: int = Field(default=0, ge=0, le=480)  # 0 = auto (480 RGB / 360 RGBW)
    destination_id: int = Field(default=1, ge=1, le=255)
    push: bool = True

    # E1.31 / sACN
    universe: int = Field(default=1, ge=1, le=63999)
    universe_size: int = Field(default=510, ge=1, le=512)
    channel_offset: int = Field(default=0, ge=0, le=511)
    priority: int = Field(default=100, ge=0, le=200)
    multicast: bool = True
    source_name: str = Field(default="ChromaFlow", max_length=63)
    termination: Literal["release", "terminate"] = "terminate"

    # Calibration and release behaviour
    gamma: float = Field(default=1.0, ge=0.1, le=4.0)
    brightness_limit: float = Field(default=1.0, ge=0.0, le=1.0)
    # Per-channel linear-light trim (0..2, 1.0 = unity) for matching LED/lens response.
    rgb_gains: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    # Fraction of the RGB minimum moved into the white channel in RGBW extract mode.
    rgbw_extract: float = Field(default=1.0, ge=0.0, le=1.0)
    channel_order: str = "RGB"
    rgbw_mode: Literal["none", "extract"] = "extract"
    release_mode: Literal["release", "black", "terminate"] = "release"
    max_fps: float = Field(default=0.0, ge=0.0, le=240.0)

    @field_validator("host")
    @classmethod
    def _host(cls, v: str) -> str:
        return _validate_host(v)

    @field_validator("channel_order")
    @classmethod
    def _order(cls, v: str) -> str:
        v = v.upper()
        if sorted(v) != ["B", "G", "R"]:
            raise ValueError("channel_order must be a permutation of RGB (e.g. RGB or GRB)")
        return v

    @field_validator("rgb_gains")
    @classmethod
    def _gains(cls, v: list[float]) -> list[float]:
        if not isinstance(v, list) or len(v) != 3:
            raise ValueError("rgb_gains must be a list of three numbers [r, g, b]")
        out: list[float] = []
        for g in v:
            if isinstance(g, bool) or g is None or not isinstance(g, (int, float)):
                raise ValueError("rgb_gains entries must be numbers")
            g = float(g)
            if not math.isfinite(g) or g < 0.0 or g > 2.0:
                raise ValueError("rgb_gains entries must be finite and between 0 and 2")
            out.append(g)
        return out

    @field_validator("source_name")
    @classmethod
    def _source(cls, v: str) -> str:
        v = v.strip() or "ChromaFlow"
        if any(ord(c) < 32 for c in v):
            raise ValueError("source_name must not contain control characters")
        return v

    @model_validator(mode="after")
    def _protocol(self) -> Device:
        if self.port is None:
            self.port = 4048 if self.protocol == "ddp" else 5568
        if self.protocol == "ddp":
            if self.payload_pixels == 0:
                self.payload_pixels = 1440 // len(self.channels)
            # DDP offsets are byte offsets in a 32-bit space.
            if (self.offset_pixels + self.pixel_count) * len(self.channels) > 2**32 - 1:
                raise ValueError("DDP offset exceeds 32-bit byte range")
            if self.payload_pixels * len(self.channels) > 1440:
                raise ValueError(
                    f"DDP payload_pixels={self.payload_pixels} with {self.channels} exceeds "
                    f"1440-byte payload limit (max {1440 // len(self.channels)} pixels)"
                )
        else:
            if self.channel_offset + self.universe_size > 512:
                raise ValueError(
                    "sACN channel_offset + universe_size must not exceed 512 DMX slots"
                )
            bpp = len(self.channels)
            total = self.pixel_count * bpp
            first_room = self.universe_size - self.channel_offset
            if first_room <= 0:
                raise ValueError("sACN first universe has no room after channel_offset")
            universes = 1 + max(0, total - first_room + self.universe_size - 1) // self.universe_size
            if self.universe + universes - 1 > 63999:
                raise ValueError(
                    f"sACN stream needs {universes} universes, exceeding maximum universe 63999"
                )
        return self

    def universes_needed(self) -> list[int]:
        """Ordered universe numbers spanned by this device's pixel stream."""
        if self.protocol != "sacn":
            return []
        bpp = len(self.channels)
        total = self.pixel_count * bpp
        first_room = self.universe_size - self.channel_offset
        n = 1 + max(0, total - first_room + self.universe_size - 1) // self.universe_size
        return list(range(self.universe, self.universe + n))


FIXTURE_ROLES: tuple[str, ...] = (
    "auto", "addressable", "matrix", "emitter", "wash", "projector", "accent", "decorative",
)


class Fixture(StrictModel):
    """An independently controllable logical output patched inside a Device."""

    id: str = ""
    name: str = Field(min_length=1, max_length=120)
    device_id: str
    profile: str = "pixel-rgb"
    pixel_count: int = Field(default=1, ge=1, le=60000)
    start_pixel: int = Field(default=0, ge=0)
    reverse: bool = False
    notes: str = ""
    # Semantic role of the fixture; ``auto`` derives it from profile + placement (see capabilities.py).
    role: Literal["auto", "addressable", "matrix", "emitter", "wash", "projector", "accent",
                  "decorative"] = "auto"

    @model_validator(mode="after")
    def _profile(self) -> Fixture:
        if self.profile not in PROFILES:
            raise ValueError(f"unknown fixture profile: {self.profile}")
        return self


# --------------------------------------------------------------------------- spatial

Vec3 = list[float]


class Space(StrictModel):
    """A room volume in meters. Placements are expressed in room coordinates.

    Rectangular rooms use width/height/depth. Complex room shapes can define a
    polygon footprint (local X/Z vertices in the 0..width / 0..depth box); the
    height extrudes the footprint into a room volume.
    """

    id: str = ""
    name: str = Field(min_length=1, max_length=120)
    width: float = Field(default=5.0, gt=0, le=500)
    height: float = Field(default=3.0, gt=0, le=500)
    depth: float = Field(default=4.0, gt=0, le=500)
    origin: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    yaw: float = 0.0  # degrees around +Y, applied about the space origin
    grid_size: float = Field(default=0.25, gt=0, le=10)
    snap: bool = True
    shape: Literal["box", "polygon"] = "box"
    footprint: list[list[float]] = Field(default_factory=list)

    @field_validator("origin")
    @classmethod
    def _origin(cls, v: Vec3) -> Vec3:
        if len(v) != 3:
            raise ValueError("origin must be [x, y, z]")
        return [float(c) for c in v]

    @field_validator("footprint")
    @classmethod
    def _footprint(cls, v: Any) -> list[list[float]]:
        if not isinstance(v, list):
            raise ValueError("footprint must be a list of [x, z] points")
        out: list[list[float]] = []
        for p in v:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise ValueError("footprint vertices must be [x, z]")
            try:
                x, z = float(p[0]), float(p[1])
            except (TypeError, ValueError) as exc:
                raise ValueError("footprint vertices must be numbers") from exc
            if not (math.isfinite(x) and math.isfinite(z)):
                raise ValueError("footprint vertices must be finite")
            out.append([x, z])
        if len(out) == 1 or len(out) == 2:
            raise ValueError("footprint needs at least 3 vertices")
        if len(out) >= 3:
            # remove a repeated closing vertex, drop consecutive duplicates
            if out[0] == out[-1]:
                out = out[:-1]
            cleaned: list[list[float]] = []
            for p in out:
                if not cleaned or cleaned[-1] != p:
                    cleaned.append(p)
            if len(cleaned) >= 2 and cleaned[0] == cleaned[-1]:
                cleaned = cleaned[:-1]
            if len(cleaned) < 3:
                raise ValueError("footprint needs at least 3 distinct vertices")
            # signed area (shoelace) must be non-zero
            area2 = 0.0
            for i in range(len(cleaned)):
                x1, z1 = cleaned[i]
                x2, z2 = cleaned[(i + 1) % len(cleaned)]
                area2 += x1 * z2 - x2 * z1
            if abs(area2) < 1e-9:
                raise ValueError("footprint polygon has zero area")
            # reject self-intersecting outlines (non-adjacent edge intersections)
            def _seg_intersect(a, b, c, d) -> bool:
                def orient(p, q, r):
                    val = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
                    return 1 if val > 1e-12 else (-1 if val < -1e-12 else 0)
                def on_seg(p, q, r):
                    return (min(p[0], q[0]) - 1e-12 <= r[0] <= max(p[0], q[0]) + 1e-12
                            and min(p[1], q[1]) - 1e-12 <= r[1] <= max(p[1], q[1]) + 1e-12)
                o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
                if o1 != o2 and o3 != o4:
                    return True
                if o1 == 0 and on_seg(a, b, c):
                    return True
                if o2 == 0 and on_seg(a, b, d):
                    return True
                if o3 == 0 and on_seg(c, d, a):
                    return True
                if o4 == 0 and on_seg(c, d, b):
                    return True
                return False
            n = len(cleaned)
            for i in range(n):
                a, b = cleaned[i], cleaned[(i + 1) % n]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    c, d = cleaned[j], cleaned[(j + 1) % n]
                    if _seg_intersect(a, b, c, d):
                        raise ValueError("footprint polygon edges must not intersect")
            out = cleaned
        return out

    @model_validator(mode="after")
    def _shape(self) -> Space:
        if self.shape == "polygon":
            if len(self.footprint) < 3:
                raise ValueError("polygon room requires a footprint with at least 3 vertices")
            for x, z in self.footprint:
                if x < -1e-9 or z < -1e-9 or x > self.width + 1e-9 or z > self.depth + 1e-9:
                    raise ValueError(
                        "footprint vertices must lie within the room width/depth box "
                        "(0..width, 0..depth)"
                    )
        return self


class Coverage(StrictModel):
    """Approximate projected coverage of a single-emitter fixture (e.g. a projector)."""

    center: Vec3
    size: Vec3
    sampling: Literal["center", "area"] = "center"

    @field_validator("center")
    @classmethod
    def _c(cls, v: Vec3) -> Vec3:
        if len(v) != 3:
            raise ValueError("coverage.center must be [x, y, z]")
        return [float(x) for x in v]

    @field_validator("size")
    @classmethod
    def _s(cls, v: Vec3) -> Vec3:
        if len(v) != 3:
            raise ValueError("coverage.size must be [w, h, d]")
        if any(x < 0 for x in v):
            raise ValueError("coverage.size components must be non-negative")
        return [float(x) for x in v]


class Placement(StrictModel):
    id: str = ""
    fixture_id: str
    space_id: str
    position: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    geometry: dict[str, Any] = Field(default_factory=lambda: {"type": "strip", "length": 1.0})
    coverage: Coverage | None = None
    visible: bool = True

    @field_validator("position", "rotation")
    @classmethod
    def _vec(cls, v: Vec3) -> Vec3:
        if len(v) != 3:
            raise ValueError("position/rotation must be [x, y, z]")
        return [float(x) for x in v]


# --------------------------------------------------------------------------- groups


class GroupMember(StrictModel):
    fixture_id: str
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)  # exclusive

    @model_validator(mode="after")
    def _range(self) -> GroupMember:
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError("group member end must be greater than start")
        return self


class Group(StrictModel):
    id: str = ""
    name: str = Field(min_length=1, max_length=120)
    members: list[GroupMember] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- effects


class PaletteStop(StrictModel):
    pos: float = Field(ge=0.0, le=1.0)
    color: str

    @field_validator("color")
    @classmethod
    def _hex(cls, v: str) -> str:
        if not HEX_RE.match(v):
            raise ValueError("palette color must be #rrggbb")
        return v.lower()


class Keyframe(StrictModel):
    t: float = Field(ge=0.0, le=86400.0)
    value: float
    easing: Literal["linear", "ease_in_out", "step"] = "linear"


class LayerTransform(StrictModel):
    """Coordinate remap applied before the generator; see ``effects.transform_coords``."""

    rotate_axis: Literal["x", "y", "z"] = "z"
    rotate: float = Field(default=0.0, ge=-360.0, le=360.0)  # degrees
    spin: float = Field(default=0.0, ge=-5.0, le=5.0)  # turns per second
    flip_x: bool = False
    flip_y: bool = False
    flip_z: bool = False
    radial: Literal["none", "x", "y", "z"] = "none"
    mirror: Literal["none", "x", "y", "z"] = "none"


class Layer(StrictModel):
    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    palette: list[PaletteStop] | None = None
    # Reference to a built-in palette id or a stored custom palette (entity kind ``palettes``).
    # Mutually exclusive with ``palette`` (literal stops); resolved when the layer renders.
    palette_ref: str | None = Field(default=None, min_length=1, max_length=120)
    blend_mode: Literal[
        "normal", "add", "multiply", "screen", "mix",
        "overlay", "soft_light", "lighten", "darken", "difference",
    ] = "normal"
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    enabled: bool = True
    keyframes: dict[str, list[Keyframe]] = Field(default_factory=dict)
    transform: LayerTransform | None = None

    @model_validator(mode="after")
    def _palette_choice(self) -> Layer:
        if self.palette is not None and self.palette_ref is not None:
            raise ValueError("a layer may use either palette stops or palette_ref, not both")
        return self


class Palette(StrictModel):
    """A named, user-defined color palette usable by effect layers (``Layer.palette_ref``).

    ``colors`` are sRGB hex strings. ``positions`` (0..1, non-decreasing, one per color) are optional;
    without them the colors are spread evenly, so a plain list of hex colors is a complete palette.
    """

    id: str = ""
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    version: Literal[1] = 1
    colors: list[str] = Field(min_length=1, max_length=64)
    positions: list[float] | None = None

    @field_validator("colors")
    @classmethod
    def _colors(cls, v: list[str]) -> list[str]:
        for c in v:
            if not isinstance(c, str) or not HEX_RE.match(c):
                raise ValueError("palette colors must be #rrggbb")
        return [c.lower() for c in v]

    @model_validator(mode="after")
    def _positions(self) -> Palette:
        if self.positions is not None:
            if len(self.positions) != len(self.colors):
                raise ValueError("positions must have one value per color")
            prev = 0.0
            for p in self.positions:
                if not 0.0 <= p <= 1.0:
                    raise ValueError("positions must be between 0 and 1")
                if p < prev - 1e-12:
                    raise ValueError("positions must be in ascending order")
                prev = p
        return self

    def stops(self) -> list[dict[str, Any]]:
        return palette_stops(self.model_dump())


def palette_stops(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Gradient stops ``[{pos, color}]`` for a palette document (evenly spread when no positions)."""
    colors = list(doc["colors"])
    pos = doc.get("positions")
    if pos is None:
        n = len(colors)
        if n == 1:
            return [{"pos": 0.0, "color": colors[0]}, {"pos": 1.0, "color": colors[0]}]
        pos = [i / (n - 1) for i in range(n)]
    return [{"pos": float(p), "color": c} for p, c in zip(pos, colors, strict=True)]


class Effect(StrictModel):
    id: str = ""
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    version: Literal[1] = 1
    coordinate_mode: Literal["world", "group", "fixture"] = "group"
    loop_duration: float = Field(default=10.0, gt=0, le=3600)
    layers: list[Layer] = Field(min_length=1)

    @field_validator("layers")
    @classmethod
    def _layers(cls, v: list[Layer]) -> list[Layer]:
        if not any(layer.enabled for layer in v):
            raise ValueError("an effect needs at least one enabled layer")
        return v


# --------------------------------------------------------------------------- scenes


class SceneAssignment(StrictModel):
    group_id: str
    effect_id: str
    priority: int = Field(default=0, ge=-100, le=100)
    brightness: float = Field(default=1.0, ge=0.0, le=1.0)
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)


class Transition(StrictModel):
    type: Literal["none", "fade", "crossfade", "dissolve", "wipe"] = "none"
    duration: float = Field(default=0.5, ge=0.0, le=60.0)


class Scene(StrictModel):
    id: str = ""
    name: str = Field(min_length=1, max_length=120)
    assignments: list[SceneAssignment] = Field(default_factory=list)
    master_brightness: float = Field(default=1.0, ge=0.0, le=1.0)
    transition: Transition = Field(default_factory=Transition)


class PlaylistItem(StrictModel):
    scene_id: str
    duration_s: float = Field(default=10.0, ge=0.1, le=86400)


class Playlist(StrictModel):
    id: str = ""
    name: str = Field(min_length=1, max_length=120)
    items: list[PlaylistItem] = Field(default_factory=list)
    loop: bool = True
    # "shuffle" plays every item once per cycle in a random order (a fresh order each cycle).
    mode: Literal["sequential", "shuffle"] = "sequential"
    # Each item runs for duration_s * uniform(1 - jitter, 1 + jitter); 0 = exact durations (never < 0.1 s).
    jitter: float = Field(default=0.0, ge=0.0, le=1.0)
    # Optional RNG seed: the same seed replays the same shuffle/jitter. None = random per engine session.
    seed: int | None = Field(default=None, ge=0, le=4294967295)


class Schedule(StrictModel):
    id: str = ""
    name: str = Field(min_length=1, max_length=120)
    enabled: bool = False
    scene_id: str
    times: list[str] = Field(default_factory=list)  # "HH:MM" local time
    days: list[int] = Field(default_factory=list)  # 0=Monday .. 6=Sunday, empty = every day
    timezone: str = ""  # empty = engine default timezone

    @field_validator("times")
    @classmethod
    def _times(cls, v: list[str]) -> list[str]:
        out = []
        for t in v:
            m = re.match(r"^([01]\d|2[0-3]):([0-5]\d)$", t)
            if not m:
                raise ValueError("schedule times must be HH:MM (24 hour)")
            out.append(t)
        return sorted(set(out))

    @field_validator("days")
    @classmethod
    def _days(cls, v: list[int]) -> list[int]:
        for d in v:
            if not 0 <= d <= 6:
                raise ValueError("schedule days must be 0 (Monday) .. 6 (Sunday)")
        return sorted(set(v))


# --------------------------------------------------------------------------- settings


class MqttSettings(StrictModel):
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=1883, ge=1, le=65535)
    username: str = ""
    password: str = ""
    topic_prefix: str = Field(default="chromaflow", min_length=1, max_length=64)
    client_id: str = "chromaflow"
    publish_hz: float = Field(default=1.0, ge=0.1, le=10.0)
    # Opt-in Home Assistant MQTT discovery: retained config messages for master brightness, blackout,
    # pause, scene selection and a release button. Removed again (empty retained payloads) when switched off.
    ha_discovery: bool = False
    ha_discovery_prefix: str = Field(default="homeassistant", min_length=1, max_length=64)

    @field_validator("topic_prefix", "ha_discovery_prefix")
    @classmethod
    def _prefix(cls, v: str) -> str:
        v = v.strip("/")
        if not v or any(ch in v for ch in "+# ") or "\n" in v or "\t" in v:
            raise ValueError("topic prefixes must be non-empty MQTT topic prefixes without wildcards")
        return v


AUDIO_SOURCES = ("synthetic", "file", "device")
SYNTH_PATTERNS = ("music", "pulse", "tone", "sweep")


_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9_](?:[A-Za-z0-9_.-]*[A-Za-z0-9_])?$")


class AudioSettings(StrictModel):
    """Audio input / analysis configuration (disabled by default; nothing is captured until enabled)."""

    enabled: bool = False
    source: Literal["synthetic", "file", "device", "snapclient"] = "synthetic"
    device: str | None = Field(default=None, max_length=256)
    file_path: str | None = Field(default=None, max_length=1024)
    file_loop: bool = True
    gain: float = Field(default=1.0, ge=0.1, le=10.0)
    offset: float = Field(default=0.0, ge=-0.5, le=0.5)
    sensitivity: float = Field(default=0.5, ge=0.0, le=1.0)
    decay: float = Field(default=0.5, ge=0.0, le=1.0)
    beat_sensitivity: float = Field(default=0.5, ge=0.0, le=1.0)
    agc: bool = True
    synthetic_pattern: Literal["music", "pulse", "tone", "sweep"] = "music"
    synthetic_bpm: float = Field(default=120.0, ge=40.0, le=220.0)
    synthetic_tone_hz: float = Field(default=440.0, ge=20.0, le=16000.0)
    # Snapcast: ChromaFlow runs its own `snapclient` child that writes decoded raw PCM to stdout.
    snapcast_host: str = Field(default="127.0.0.1", max_length=255)
    snapcast_port: int = Field(default=1704, ge=1, le=65535)
    snapcast_instance: int = Field(default=1, ge=1, le=255)
    snapcast_sample_rate: int = Field(default=48000, ge=8000, le=192000)
    snapcast_bits: Literal[16, 24, 32] = 16
    snapcast_channels: Literal[1, 2] = 2
    snapcast_binary: str | None = Field(default="snapclient", max_length=512)

    @field_validator("device", "file_path", "snapcast_binary")
    @classmethod
    def _clean(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        if "\x00" in v:
            raise ValueError("value must not contain NUL characters")
        return v or None

    @field_validator("snapcast_host")
    @classmethod
    def _clean_host(cls, v: str) -> str:
        v = v.strip()
        if "\x00" in v:
            raise ValueError("snapcast_host must not contain NUL characters")
        if not v:
            return v  # only an error when the snapclient source is actually enabled
        if v.startswith("[") and v.endswith("]"):
            v = v[1:-1]
        if ":" in v:
            try:
                ipaddress.IPv6Address(v.split("%", 1)[0])
            except ValueError as exc:
                raise ValueError("snapcast_host must be a hostname or IP address") from exc
            return v
        if not _HOSTNAME_RE.match(v):
            raise ValueError("snapcast_host must be a hostname or IP address")
        return v

    @model_validator(mode="after")
    def _source_ready(self) -> AudioSettings:
        if self.enabled and self.source == "file" and not self.file_path:
            raise ValueError("file_path is required when the audio source is 'file'")
        if self.enabled and self.source == "snapclient" and not self.snapcast_host:
            raise ValueError("snapcast_host is required when the audio source is 'snapclient'")
        return self


class EngineSettings(StrictModel):
    id: str = "settings"
    target_fps: float = Field(default=30.0, ge=1.0, le=120.0)
    keepalive_hz: float = Field(default=1.0, ge=0.0, le=10.0)
    master_brightness: float = Field(default=1.0, ge=0.0, le=1.0)
    timezone: str = "UTC"
    autoplay_scene_id: str | None = None
    mqtt: MqttSettings = Field(default_factory=MqttSettings)
    audio: AudioSettings = Field(default_factory=AudioSettings)
    api_token: str = ""

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        from zoneinfo import ZoneInfo

        try:
            ZoneInfo(v)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"unknown timezone: {v}") from exc
        return v


ENTITY_MODELS: dict[str, type[BaseModel]] = {
    "devices": Device,
    "fixtures": Fixture,
    "spaces": Space,
    "placements": Placement,
    "groups": Group,
    "palettes": Palette,
    "effects": Effect,
    "scenes": Scene,
    "playlists": Playlist,
    "schedules": Schedule,
}


def validate_model(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Validate one entity document and return its normalised dict form."""
    model = ENTITY_MODELS.get(kind)
    if model is None:
        raise ValidationError(f"unknown entity kind: {kind}")
    try:
        obj = model.model_validate(payload)
    except Exception as exc:  # pydantic.ValidationError
        raise ValidationError(f"{kind}: {describe_error(exc)}") from exc
    data = obj.model_dump()
    if not data.get("id"):
        data["id"] = new_id(kind[:-1])
    return data
