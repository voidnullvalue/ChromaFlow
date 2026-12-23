"""Media assets (images / GIFs) for the spatial ``image`` generator.

Uploaded files live under ``<data-dir>/media/``. Pillow is an *optional* dependency
(``pip install 'chromaflow[media]'``): without it, uploads are refused with a clear 503, stored files
can still be listed/served/deleted, and ``image`` layers render their deterministic idle pattern. A few
procedural **built-in** assets (``builtin:*``) need no Pillow and no files, so presets that use them work
on a fresh install.

Security: asset names are a strict allow-list (no separators, no leading dot, no ``..``, a known image
extension), every path is checked to be a plain regular file directly inside the media directory,
uploads are size/pixel/frame/count limited, validated by actually decoding them, and written
atomically (temp file + ``os.replace``).
"""

from __future__ import annotations

import io
import os
import re
import struct
import threading
import unicodedata
import uuid
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- limits

MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # raw file size
MAX_PIXELS = 16_000_000  # width * height of the source
MAX_FRAMES = 300  # animation frames
MAX_NAME_LENGTH = 64
MAX_ASSETS = 128
MAX_TOTAL_BYTES = 256 * 1024 * 1024
MAX_DECODE_SIDE = 512  # decoded copies are downscaled so the longest side is at most this
DECODE_BUDGET_BYTES = 48 * 1024 * 1024  # decoded RGBA bytes of one asset (all frames)
MIN_FRAME_SECONDS = 0.02
DEFAULT_FRAME_SECONDS = 0.1  # GIFs with 0/1 cs delays play at 10 fps in browsers
CACHE_MAX_BYTES = 128 * 1024 * 1024
CACHE_MAX_ENTRIES = 24

EXTENSIONS = {"png": "PNG", "jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP", "gif": "GIF"}
FORMAT_MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp", "GIF": "image/gif"}
_FORMAT_ALIASES = {"MPO": "JPEG"}  # multi-picture JPEGs from phones
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]*$")
BUILTIN_PREFIX = "builtin:"


class MediaError(Exception):
    """A media problem with an HTTP-ish status (400 invalid, 404 missing, 413 too big, 415 type, 503 no Pillow)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------- Pillow (optional)

PILLOW_HINT = "Pillow is not installed; install it with: pip install 'chromaflow[media]'"


def _import_pillow() -> Any | None:
    """The ``PIL.Image`` module, or ``None`` when Pillow is not installed. Tests replace this."""
    try:
        from PIL import Image
    except Exception:  # noqa: BLE001 - a broken install counts as missing
        return None
    return Image


def pillow_available() -> bool:
    return _import_pillow() is not None


def pillow_version() -> str | None:
    if not pillow_available():
        return None
    try:
        import PIL

        return str(PIL.__version__)
    except Exception:  # noqa: BLE001
        return None


def _require_pillow() -> Any:
    image = _import_pillow()
    if image is None:
        raise MediaError(PILLOW_HINT, 503)
    return image


# --------------------------------------------------------------------------- names


def is_builtin(name: Any) -> bool:
    return isinstance(name, str) and name in BUILTINS


def valid_name(name: Any) -> bool:
    """True for a safe uploaded-asset name: ``stem.ext`` with a known image extension."""
    if not isinstance(name, str) or not (3 <= len(name) <= MAX_NAME_LENGTH):
        return False
    if not _NAME_RE.fullmatch(name) or ".." in name or name != name.strip():
        return False
    stem, dot, ext = name.rpartition(".")
    return bool(dot) and bool(stem) and not stem.endswith((" ", ".")) and ext.lower() in EXTENSIONS


def check_name(name: Any) -> str:
    if not valid_name(name):
        raise MediaError(
            f"invalid asset name {name!r}: use letters, digits, space, '_', '-', '.' (max {MAX_NAME_LENGTH}), "
            f"starting with a letter or digit and ending in {', '.join('.' + e for e in EXTENSIONS)}", 400)
    return name


def sanitize_name(raw: str) -> str:
    """Turn a client file name into a valid asset name ('' when nothing usable is left)."""
    base = str(raw).replace("\\", "/").rsplit("/", 1)[-1]
    base = unicodedata.normalize("NFKD", base).encode("ascii", "ignore").decode("ascii")
    stem, dot, ext = base.rpartition(".")
    ext = ext.lower()
    if not dot or ext not in EXTENSIONS:
        return ""
    stem = re.sub(r"[^A-Za-z0-9 _.\-]+", "_", stem)
    stem = re.sub(r"\.{2,}", ".", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" ._-")
    stem = stem[: MAX_NAME_LENGTH - len(ext) - 1].rstrip(" ._-")
    name = f"{stem}.{ext}" if stem else ""
    return name if valid_name(name) else ""


def sniff_format(data: bytes) -> str | None:
    """Image format from the magic bytes alone (no Pillow): PNG / JPEG / GIF / WEBP, else ``None``."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def _normalise_format(fmt: str | None) -> str:
    fmt = (fmt or "").upper()
    return _FORMAT_ALIASES.get(fmt, fmt)


# --------------------------------------------------------------------------- decoded data


@dataclass(frozen=True)
class Decoded:
    """Renderable pixels: ``frames`` is (F, H, W, 4) uint8 sRGB with straight alpha."""

    frames: np.ndarray
    ends: np.ndarray  # cumulative end time (s) of each frame; empty for a still image
    width: int  # source dimensions (frames may be downscaled)
    height: int
    format: str = ""
    nbytes: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "nbytes", int(self.frames.nbytes))

    @property
    def count(self) -> int:
        return int(self.frames.shape[0])

    @property
    def duration(self) -> float:
        return float(self.ends[-1]) if len(self.ends) else 0.0

    @property
    def animated(self) -> bool:
        return self.count > 1

    def frame_index(self, seconds: float, loop: bool = True) -> int:
        """Frame shown ``seconds`` into playback (a still image or a zero-length clip is always frame 0)."""
        if self.count <= 1 or self.duration <= 0.0 or not np.isfinite(seconds):
            return 0
        s = seconds % self.duration if loop else min(max(seconds, 0.0), self.duration * (1.0 - 1e-9))
        return int(min(np.searchsorted(self.ends, s, side="right"), self.count - 1))


def _frame_seconds(ms: Any) -> float:
    try:
        v = float(ms) / 1000.0
    except (TypeError, ValueError):
        return DEFAULT_FRAME_SECONDS
    if not np.isfinite(v) or v <= 0.011:
        return DEFAULT_FRAME_SECONDS
    return max(v, MIN_FRAME_SECONDS)


def _check_image_header(im: Any) -> tuple[str, int, int, int]:
    fmt = _normalise_format(getattr(im, "format", None))
    if fmt not in FORMAT_MIME:
        raise MediaError(f"unsupported image format {getattr(im, 'format', None)!r}; use PNG, JPEG, WebP or GIF", 415)
    w, h = im.size
    if w < 1 or h < 1:
        raise MediaError("image has no pixels", 400)
    if w * h > MAX_PIXELS:
        raise MediaError(f"image is too large ({w}x{h}); at most {MAX_PIXELS // 1_000_000} megapixels", 413)
    frames = int(getattr(im, "n_frames", 1) or 1)
    if frames > MAX_FRAMES:
        raise MediaError(f"animation has too many frames ({frames}); at most {MAX_FRAMES}", 413)
    return fmt, w, h, frames


def _open(image: Any, source: Any) -> Any:
    try:
        return image.open(source)
    except image.DecompressionBombError as exc:
        raise MediaError("image is too large (decompression bomb protection)", 413) from exc
    except (image.UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise MediaError("not a readable PNG, JPEG, WebP or GIF image", 415) from exc


def decode(source: Any) -> Decoded:
    """Decode a path or file object into :class:`Decoded`. Raises :class:`MediaError`."""
    image = _require_pillow()
    try:
        with _open(image, source) as im:
            fmt, w, h, nframes = _check_image_header(im)
            scale = min(1.0, MAX_DECODE_SIDE / max(w, h))
            if nframes > 1:  # keep the whole clip inside the byte budget
                scale = min(scale, (DECODE_BUDGET_BYTES / (nframes * w * h * 4)) ** 0.5)
            frames: list[np.ndarray] = []
            secs: list[float] = []
            for i in range(nframes):
                if nframes > 1:
                    im.seek(i)
                fr = im
                if fmt == "JPEG":
                    try:
                        from PIL import ImageOps

                        fr = ImageOps.exif_transpose(im) or im
                    except Exception:  # noqa: BLE001 - orientation is best effort
                        fr = im
                rgba = fr.convert("RGBA")
                if i == 0:
                    w, h = rgba.size
                if scale < 1.0:
                    rgba = rgba.resize((max(1, round(rgba.width * scale)), max(1, round(rgba.height * scale))),
                                       image.Resampling.LANCZOS)
                frames.append(np.array(rgba, dtype=np.uint8))
                secs.append(_frame_seconds(im.info.get("duration")) if nframes > 1 else 0.0)
            data = np.stack(frames)
    except MediaError:
        raise
    except (OSError, SyntaxError, ValueError, EOFError, MemoryError) as exc:
        raise MediaError(f"image could not be decoded: {exc}", 400) from exc
    ends = np.cumsum(secs) if nframes > 1 else np.zeros(0)
    return Decoded(frames=data, ends=ends, width=w, height=h, format=fmt)


# --------------------------------------------------------------------------- built-in procedural assets


def _hsv(h: np.ndarray, s: float, v: np.ndarray) -> np.ndarray:
    i = np.floor(h * 6.0).astype(int) % 6
    f = h * 6.0 - np.floor(h * 6.0)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    return np.stack([np.choose(i, [v, q, p, p, t, v]), np.choose(i, [t, v, v, q, p, p]),
                     np.choose(i, [p, p, t, v, v, q])], axis=-1)


def _rgba(rgb: np.ndarray) -> np.ndarray:
    out = np.empty(rgb.shape[:-1] + (4,), dtype=np.uint8)
    out[..., :3] = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    out[..., 3] = 255
    return out


def _builtin_neon_sign() -> Decoded:
    w, h = 64, 32
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    x, y = (xx + 0.5) / w * 2.0 - 1.0, (yy + 0.5) / h * 2.0 - 1.0
    # A rounded sign outline (pink) with a lightning bolt (cyan), each with a soft halo on a dark wall.
    qx, qy = np.abs(x) - 0.84, np.abs(y) - 0.62
    box = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - 0.1
    ring = np.exp(-np.square(box / 0.07)) + 0.35 * np.exp(-np.square(box / 0.3))
    pts = np.array([[-0.2, -0.45], [0.12, -0.02], [-0.06, -0.02], [0.18, 0.45]])
    bolt = np.zeros_like(x)
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:], strict=True):
        dx, dy = (bx - ax), (by - ay)
        tt = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        d = np.hypot((x - (ax + tt * dx)) * 0.5, y - (ay + tt * dy))
        bolt = np.maximum(bolt, np.exp(-np.square(d / 0.05)) + 0.3 * np.exp(-np.square(d / 0.22)))
    rgb = (ring[..., None] * np.array([1.0, 0.1, 0.65]) + bolt[..., None] * np.array([0.1, 0.9, 1.0])
           + np.array([0.012, 0.005, 0.03]))
    return Decoded(_rgba(np.clip(rgb, 0, 1))[None], np.zeros(0), w, h, "BUILTIN")


_SPRITES = [
    ["00100000100", "00010001000", "00111111100", "01101110110", "11111111111", "10111111101",
     "10100000101", "00011011000"],  # invader
    ["01100110", "11111111", "11111111", "11111111", "01111110", "00111100", "00011000", "00000000"],  # heart
    ["00010000", "00010000", "00111000", "11111110", "00111000", "01101100", "01000100", "00000000"],  # star
    ["00111100", "01111110", "11011011", "11111111", "11111111", "11111111", "11011011", "10000001"],  # ghost
]


def _builtin_pixel_sprites() -> Decoded:
    w, h = 56, 12
    img = np.zeros((h, w, 3))
    colors = [(0.2, 1.0, 0.3), (1.0, 0.15, 0.35), (1.0, 0.85, 0.1), (0.2, 0.6, 1.0)]
    x0 = 2
    for sprite, col in zip(_SPRITES, colors, strict=True):
        bits = np.array([[c == "1" for c in row] for row in sprite])
        sh, sw = bits.shape
        y0 = (h - sh) // 2
        img[y0:y0 + sh, x0:x0 + sw][bits] = col
        x0 += sw + 4
    return Decoded(_rgba(img)[None], np.zeros(0), w, h, "BUILTIN")


def _builtin_color_bars() -> Decoded:
    w, h = 64, 36
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    hue = (xx + 0.5) / w
    val = 1.0 - 0.85 * (yy + 0.5) / h
    return Decoded(_rgba(_hsv(hue, 1.0, val))[None], np.zeros(0), w, h, "BUILTIN")


def _builtin_plasma_loop() -> Decoded:
    w, h, n = 32, 32, 16
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    x, y = (xx + 0.5) / w, (yy + 0.5) / h
    frames = []
    for k in range(n):
        ph = 2.0 * np.pi * k / n  # whole-number phase harmonics => a seamless loop
        v = (np.sin(2 * np.pi * x * 2 + ph) + np.sin(2 * np.pi * y * 3 - ph)
             + np.sin(2 * np.pi * (x + y) * 2 + 2 * ph) + np.sin(np.hypot(x - 0.5, y - 0.5) * 18.0 - 2 * ph))
        hue = (v / 8.0 + 0.5) % 1.0
        frames.append(_rgba(_hsv(hue, 0.95, 0.35 + 0.65 * (0.5 + 0.5 * np.sin(v * 1.2)))))
    return Decoded(np.stack(frames), np.cumsum(np.full(n, 0.08)), w, h, "BUILTIN")


BUILTINS: dict[str, dict[str, Any]] = {
    "builtin:neon-sign": {"label": "Neon sign (pink frame, cyan bolt)", "make": _builtin_neon_sign},
    "builtin:pixel-sprites": {"label": "Pixel sprites strip (invader, heart, star, ghost)",
                              "make": _builtin_pixel_sprites},
    "builtin:color-bars": {"label": "Rainbow colour bars", "make": _builtin_color_bars},
    "builtin:plasma-loop": {"label": "Plasma loop (animated, 1.3 s)", "make": _builtin_plasma_loop},
}
_BUILTIN_CACHE: dict[str, Decoded] = {}
_BUILTIN_LOCK = threading.Lock()


def builtin_decoded(name: str) -> Decoded:
    with _BUILTIN_LOCK:
        if name not in _BUILTIN_CACHE:
            _BUILTIN_CACHE[name] = BUILTINS[name]["make"]()
        return _BUILTIN_CACHE[name]


def encode_png(rgba: np.ndarray) -> bytes:
    """Minimal PNG writer (no Pillow): used for built-in previews."""
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w = arr.shape[:2]
    raw = b"".join(b"\x00" + arr[r].tobytes() for r in range(h))

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def builtin_png(name: str) -> bytes:
    """PNG preview of a built-in asset (first frame)."""
    return encode_png(builtin_decoded(name).frames[0])


# --------------------------------------------------------------------------- decoded-data cache (bounded)


class _DecodeCache:
    """LRU of decoded assets keyed by (path, mtime_ns, size); failures are cached too (and expire on change)."""

    def __init__(self, max_bytes: int = CACHE_MAX_BYTES, max_entries: int = CACHE_MAX_ENTRIES):
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self._items: OrderedDict[tuple, Decoded | str] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    @staticmethod
    def _size(v: Decoded | str) -> int:
        return v.nbytes if isinstance(v, Decoded) else 256

    def get(self, key: tuple) -> Decoded | str | None:
        with self._lock:
            v = self._items.get(key)
            if v is not None:
                self._items.move_to_end(key)
            return v

    def put(self, key: tuple, value: Decoded | str) -> None:
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= self._size(old)
            # An older revision (same path, other mtime/size) of this file is stale.
            for k in [k for k in self._items if k[0] == key[0]]:
                self._bytes -= self._size(self._items.pop(k))
            self._items[key] = value
            self._bytes += self._size(value)
            while len(self._items) > 1 and (self._bytes > self.max_bytes or len(self._items) > self.max_entries):
                _, v = self._items.popitem(last=False)
                self._bytes -= self._size(v)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"entries": len(self._items), "bytes": self._bytes}


DECODE_CACHE = _DecodeCache()

_NO_META = {"format": None, "width": None, "height": None, "frames": None, "duration": None}


# --------------------------------------------------------------------------- library


class MediaLibrary:
    """The media directory of one ChromaFlow data dir (``<data-dir>/media``)."""

    def __init__(self, directory: str | os.PathLike[str]):
        self.directory = Path(directory)
        self._meta: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    # -- paths

    def path_for(self, name: str) -> Path:
        """Path of an existing plain file for ``name``; never a symlink, never outside the directory."""
        check_name(name)
        path = self.directory / name
        try:
            st = os.lstat(path)
        except OSError:
            raise MediaError(f"media asset {name!r} not found", 404) from None
        if st.st_mode & 0o170000 != 0o100000:  # regular file only (rejects symlinks and directories)
            raise MediaError(f"media asset {name!r} not found", 404)
        return path

    # -- metadata

    def _file_meta(self, name: str, path: Path, st: os.stat_result) -> dict[str, Any]:
        key = (str(path), st.st_mtime_ns, st.st_size)
        with self._lock:
            cached = self._meta.get(key)
            if cached is not None:
                self._meta.move_to_end(key)
        if cached is None:
            cached = self._probe(path)
            with self._lock:
                self._meta[key] = cached
                while len(self._meta) > 512:
                    self._meta.popitem(last=False)
        mime = FORMAT_MIME[EXTENSIONS[name.rpartition(".")[2].lower()]]
        return {"name": name, "builtin": False, **cached, "size": st.st_size, "mtime": st.st_mtime, "mime": mime}

    @staticmethod
    def _probe(path: Path) -> dict[str, Any]:
        """Cheap header read (no full decode): dimensions, frame count, duration."""
        image = _import_pillow()
        if image is None:
            return {"kind": "unknown", **_NO_META, "error": PILLOW_HINT}
        try:
            with _open(image, path) as im:
                fmt, w, h, frames = _check_image_header(im)
                duration = 0.0
                if frames > 1:
                    for i in range(frames):
                        im.seek(i)
                        duration += _frame_seconds(im.info.get("duration"))
                return {"kind": "animation" if frames > 1 else "image", "format": fmt, "width": w, "height": h,
                        "frames": frames, "duration": round(duration, 3), "error": None}
        except MediaError as exc:
            return {"kind": "invalid", **_NO_META, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - a corrupt file must not break listing
            return {"kind": "invalid", **_NO_META, "error": f"unreadable: {exc}"}

    def _scan(self) -> list[tuple[str, Path, os.stat_result]]:
        out = []
        try:
            entries = sorted(os.scandir(self.directory), key=lambda e: e.name.lower())
        except OSError:
            return out
        for e in entries:
            if not valid_name(e.name) or not e.is_file(follow_symlinks=False):
                continue
            out.append((e.name, Path(e.path), e.stat(follow_symlinks=False)))
        return out

    @staticmethod
    def builtin_meta(name: str) -> dict[str, Any]:
        dec = builtin_decoded(name)
        return {"name": name, "builtin": True, "kind": "animation" if dec.animated else "image",
                "format": "BUILTIN", "width": dec.width, "height": dec.height, "frames": dec.count,
                "duration": round(dec.duration, 3), "size": 0, "mtime": 0.0, "mime": "image/png",
                "label": BUILTINS[name]["label"], "error": None}

    def list_assets(self, include_builtin: bool = True) -> list[dict[str, Any]]:
        items = [self._file_meta(n, p, st) for n, p, st in self._scan()]
        if include_builtin:
            items = [self.builtin_meta(n) for n in BUILTINS] + items
        return items

    def meta(self, name: str) -> dict[str, Any]:
        if is_builtin(name):
            return self.builtin_meta(name)
        path = self.path_for(name)
        return self._file_meta(name, path, os.lstat(path))

    def files(self) -> list[tuple[str, Path, int]]:
        """(name, path, size) of every uploaded asset (plain files only), sorted case-insensitively."""
        return [(n, p, st.st_size) for n, p, st in self._scan()]

    def names(self) -> list[str]:
        """Names of the uploaded (non built-in) assets, sorted case-insensitively."""
        return [n for n, _, _ in self._scan()]

    def usage(self) -> dict[str, int]:
        files = self._scan()
        return {"assets": len(files), "bytes": sum(st.st_size for _, _, st in files)}

    def status(self) -> dict[str, Any]:
        ok = pillow_available()
        return {"pillow": ok, "pillow_version": pillow_version(), "error": None if ok else PILLOW_HINT,
                "formats": sorted(set(FORMAT_MIME)), "extensions": sorted(EXTENSIONS),
                "limits": {"max_upload_bytes": MAX_UPLOAD_BYTES, "max_pixels": MAX_PIXELS,
                           "max_frames": MAX_FRAMES, "max_assets": MAX_ASSETS,
                           "max_total_bytes": MAX_TOTAL_BYTES, "max_name_length": MAX_NAME_LENGTH},
                "usage": self.usage(), "builtin": [self.builtin_meta(n) for n in BUILTINS]}

    # -- rendering access

    def load(self, name: str) -> tuple[Decoded | None, str | None]:
        """Decoded pixels for rendering as ``(decoded, problem)``; never raises. Empty name => (None, None)."""
        if not name:
            return None, None
        if is_builtin(name):
            return builtin_decoded(name), None
        try:
            path = self.path_for(name)
            st = os.lstat(path)
        except (MediaError, OSError) as exc:
            return None, str(exc)
        key = (str(path), st.st_mtime_ns, st.st_size)
        hit = DECODE_CACHE.get(key)
        if isinstance(hit, Decoded):
            return hit, None
        if isinstance(hit, str):
            return None, hit
        try:
            dec = decode(path)
        except MediaError as exc:
            DECODE_CACHE.put(key, str(exc))
            return None, str(exc)
        except Exception as exc:  # noqa: BLE001 - rendering must never crash on a bad file
            DECODE_CACHE.put(key, f"unreadable: {exc}")
            return None, f"unreadable: {exc}"
        DECODE_CACHE.put(key, dec)
        return dec, None

    # -- mutation

    def save(self, name: str, data: bytes, content_type: str | None = None) -> dict[str, Any]:
        """Validate and atomically store an upload; returns its metadata. Raises :class:`MediaError`."""
        check_name(name)
        if len(data) == 0:
            raise MediaError("empty upload", 400)
        if len(data) > MAX_UPLOAD_BYTES:
            raise MediaError(f"file too large; at most {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB", 413)
        ctype = (content_type or "").split(";")[0].strip().lower()
        if ctype and ctype not in ("application/octet-stream", "binary/octet-stream") and ctype not in FORMAT_MIME.values():
            raise MediaError(f"unsupported content type {ctype!r}", 415)
        dec = decode(io.BytesIO(data))  # also raises 503 without Pillow
        want = EXTENSIONS[name.rpartition(".")[2].lower()]
        if dec.format != want:
            raise MediaError(f"file extension says {want} but the content is {dec.format}", 415)
        if ctype in FORMAT_MIME.values() and ctype != FORMAT_MIME[dec.format]:
            raise MediaError(f"content type {ctype} does not match the {dec.format} content", 415)
        existing = {n: st.st_size for n, _, st in self._scan()}
        if name not in existing and len(existing) >= MAX_ASSETS:
            raise MediaError(f"media library is full ({MAX_ASSETS} assets); delete some first", 413)
        if sum(existing.values()) - existing.get(name, 0) + len(data) > MAX_TOTAL_BYTES:
            raise MediaError("media library is full (total size limit); delete some assets first", 413)
        self._write_atomic(name, data)
        return self.meta(name)

    def _write_atomic(self, name: str, data: bytes) -> None:
        """Temp file + ``os.replace`` into the media directory; refuses to replace links/directories."""
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / name
        if os.path.lexists(target) and (os.path.islink(target) or not os.path.isfile(target)):
            raise MediaError(f"cannot replace {name!r}", 400)
        tmp = self.directory / f".upload-{uuid.uuid4().hex}.tmp"
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        except OSError as exc:
            raise MediaError(f"could not store {name!r}: {exc.strerror}", 500) from exc
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass

    # -- archive import (backup / export bundles)

    def check_import(self, name: str, data: bytes) -> str:
        """Validate one asset taken from an archive without storing it; returns its format.

        Same name/size/format rules as an upload. With Pillow the file is fully decoded; without it the
        magic bytes must match the extension, so a backup can still be restored on a Pillow-less host.
        """
        check_name(name)
        if len(data) == 0:
            raise MediaError(f"{name}: empty file", 400)
        if len(data) > MAX_UPLOAD_BYTES:
            raise MediaError(f"{name}: file too large; at most {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB", 413)
        want = EXTENSIONS[name.rpartition(".")[2].lower()]
        if pillow_available():
            try:
                got = decode(io.BytesIO(data)).format
            except MediaError as exc:
                raise MediaError(f"{name}: {exc}", exc.status) from exc
        else:
            got = sniff_format(data)
        if got != want:
            raise MediaError(f"{name}: extension says {want} but the content is {got or 'not a known image'}", 415)
        return want

    def import_asset(self, name: str, data: bytes) -> str:
        """Store an asset that passed :meth:`check_import`: ``"new"``, ``"replaced"`` or ``"unchanged"``."""
        target = self.directory / name
        if os.path.lexists(target):
            if os.path.islink(target) or not os.path.isfile(target):
                raise MediaError(f"cannot replace {name!r}", 400)
            try:
                if target.read_bytes() == data:
                    return "unchanged"
            except OSError:
                pass
            self._write_atomic(name, data)
            return "replaced"
        self._write_atomic(name, data)
        return "new"

    def delete(self, name: str) -> None:
        if is_builtin(name):
            raise MediaError("built-in assets cannot be deleted", 400)
        path = self.path_for(name)
        try:
            os.unlink(path)
        except FileNotFoundError:
            raise MediaError(f"media asset {name!r} not found", 404) from None
        except OSError as exc:
            raise MediaError(f"could not delete {name!r}: {exc.strerror}", 500) from exc
