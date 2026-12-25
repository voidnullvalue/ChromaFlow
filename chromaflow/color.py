"""Color science helpers: sRGB transfer functions and OKLab / OKLCH conversion.

sRGB<->linear lives here and in ``effects`` (kept consistent) to avoid import cycles. OKLab is
the perceptual space used for palette interpolation: interpolating lightness and chroma linearly
and hue along the shortest arc avoids muddy midpoints and keeps saturation between stops.
All conversions operate on float NumPy arrays with linear RGB in 0..1 (values outside are clipped
when converting back from OKLab, since displays cannot reproduce them).
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- sRGB transfer


def srgb_to_linear(c: np.ndarray | float) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray | float) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0.0) ** (1.0 / 2.4) - 0.055)


# --------------------------------------------------------------------------- OKLab / OKLCH
# Björn Ottosson's OKLab matrices (https://bottosson.github.io/posts/oklab/).

_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=float,
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=float,
)
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


def linear_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Linear RGB (..., 3) in 0..1 -> OKLab (..., 3)."""
    rgb = np.asarray(rgb, dtype=float)
    lms = np.clip(rgb, 0.0, None) @ _M1.T
    lms_c = np.cbrt(lms)
    return lms_c @ _M2.T


def oklab_to_linear(lab: np.ndarray) -> np.ndarray:
    """OKLab (..., 3) -> clipped linear RGB (..., 3) in 0..1."""
    lab = np.asarray(lab, dtype=float)
    lms_c = lab @ _M2_INV.T
    lms = lms_c * lms_c * lms_c
    rgb = lms @ _M1_INV.T
    return np.clip(rgb, 0.0, 1.0)


def oklab_to_oklch(lab: np.ndarray) -> np.ndarray:
    """OKLab (..., 3) -> OKLCH (..., 3) with hue in radians (-pi..pi)."""
    lab = np.asarray(lab, dtype=float)
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    C = np.hypot(a, b)
    h = np.arctan2(b, a)
    return np.stack([L, C, h], axis=-1)


def oklch_to_oklab(lch: np.ndarray) -> np.ndarray:
    """OKLCH (..., 3) -> OKLab (..., 3). Hue is in radians."""
    lch = np.asarray(lch, dtype=float)
    L = lch[..., 0]
    C = lch[..., 1]
    h = lch[..., 2]
    return np.stack([L, C * np.cos(h), C * np.sin(h)], axis=-1)


def linear_to_oklch(rgb: np.ndarray) -> np.ndarray:
    return oklab_to_oklch(linear_to_oklab(rgb))


def oklch_to_linear(lch: np.ndarray) -> np.ndarray:
    return oklab_to_linear(oklch_to_oklab(lch))


# Below this chroma an endpoint is treated as achromatic: interpolate a/b (OKLab) instead of
# extrapolating a meaningless hue, so gradients into grays/black/white stay neutral.
_ACHROMATIC_CHROMA = 1e-4


def _shortest_arc(h0: np.ndarray, h1: np.ndarray) -> np.ndarray:
    """Signed shortest angular difference from ``h0`` to ``h1`` in radians, in [-pi, pi]."""
    return (h1 - h0 + np.pi) % (2.0 * np.pi) - np.pi


def interpolate_oklch_linear(stops_pos: np.ndarray, stops_lin: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Interpolate linear-RGB stops at normalised positions ``x`` perceptually.

    Endpoints are converted to OKLCH once. Between stops it interpolates lightness and chroma
    linearly and hue along the shortest arc; when either endpoint is nearly achromatic it
    interpolates a/b in OKLab so grays do not swing through arbitrary hue. Exact stop positions
    return the original stop colour (no round trip through OKLCH can reintroduce clipping error).
    """
    cols = np.asarray(stops_lin, dtype=float)
    return interpolate_oklch_cached(np.asarray(stops_pos, dtype=float), linear_to_oklch(cols), cols, x)


def interpolate_oklch_cached(stops_pos: np.ndarray, stops_lch: np.ndarray, stops_lin: np.ndarray,
                             x: np.ndarray) -> np.ndarray:
    """Like :func:`interpolate_oklch_linear` with precomputed OKLCH stop colours."""
    x = np.asarray(x, dtype=float)
    pos = np.asarray(stops_pos, dtype=float)
    cols = np.asarray(stops_lin, dtype=float)
    if len(pos) == 1:
        return np.tile(cols[0], x.shape + (1,))
    flat = x.ravel()
    n = len(pos)
    if len(flat) == 0:
        return np.zeros(x.shape + (3,))
    # Fast path: every sample falls in the same stop segment (e.g. np.full(n, constant)).
    lo_x = float(flat.min())
    hi_x = float(flat.max())
    i_lo = int(np.clip(np.searchsorted(pos, lo_x, side="right") - 1, 0, n - 2))
    i_hi = int(np.clip(np.searchsorted(pos, hi_x, side="right") - 1, 0, n - 2))
    if i_lo == i_hi:
        p0, p1 = float(pos[i_lo]), float(pos[i_lo + 1])
        span = p1 - p0
        if lo_x == hi_x and np.isfinite(lo_x):
            tval = 1.0 if span <= 1e-12 else min(max((lo_x - p0) / span, 0.0), 1.0)
            l0, l1 = stops_lch[i_lo], stops_lch[i_lo + 1]
            L = l0[0] + (l1[0] - l0[0]) * tval
            if l0[1] < _ACHROMATIC_CHROMA or l1[1] < _ACHROMATIC_CHROMA:
                a = l0[1] * np.cos(l0[2]) + (l1[1] * np.cos(l1[2]) - l0[1] * np.cos(l0[2])) * tval
                b = l0[1] * np.sin(l0[2]) + (l1[1] * np.sin(l1[2]) - l0[1] * np.sin(l0[2])) * tval
            else:
                h = l0[2] + _shortest_arc(l0[2], l1[2]) * tval
                C = l0[1] + (l1[1] - l0[1]) * tval
                a, b = C * np.cos(h), C * np.sin(h)
            rgb = oklab_to_linear(np.array([[L, a, b]]))[0]
            if abs(lo_x - p0) <= 1e-12:
                rgb = cols[i_lo]
            elif abs(lo_x - p1) <= 1e-12:
                rgb = cols[i_lo + 1]
            return np.tile(rgb, x.shape + (1,))

    idx = np.searchsorted(pos, flat, side="right") - 1
    idx = np.clip(idx, 0, n - 2)
    x0 = pos[idx]
    x1 = pos[idx + 1]
    span = x1 - x0
    zero_span = span <= 1e-12
    safe_span = np.where(zero_span, 1.0, span)
    t = np.clip((flat - x0) / safe_span, 0.0, 1.0)
    # Hard stop (two stops at one position): pick the later stop, matching np.interp.
    t = np.where(zero_span, 1.0, t)

    lch0 = stops_lch[idx]
    lch1 = stops_lch[idx + 1]
    L = lch0[:, 0] + (lch1[:, 0] - lch0[:, 0]) * t
    C0, C1 = lch0[:, 1], lch1[:, 1]
    h0, h1 = lch0[:, 2], lch1[:, 2]
    gray = (C0 < _ACHROMATIC_CHROMA) | (C1 < _ACHROMATIC_CHROMA)

    # Chromatic pair: linear L/C and shortest-arc hue.
    dh = _shortest_arc(h0, h1)
    h = h0 + dh * t
    C = C0 + (C1 - C0) * t
    lab_chroma = np.stack([L, C * np.cos(h), C * np.sin(h)], axis=-1)

    # Achromatic pair: linear a/b in OKLab (C shrinks smoothly to 0 for grays).
    a = lch0[:, 1] * np.cos(h0) + (lch1[:, 1] * np.cos(h1) - lch0[:, 1] * np.cos(h0)) * t
    b = lch0[:, 1] * np.sin(h0) + (lch1[:, 1] * np.sin(h1) - lch0[:, 1] * np.sin(h0)) * t
    lab_gray = np.stack([L, a, b], axis=-1)

    lab = np.where(gray[:, None], lab_gray, lab_chroma)
    out = oklab_to_linear(lab)

    # Exact stop positions return the stop colour itself (guarantees endpoints but-for-float).
    exact = (np.abs(flat - pos[idx]) <= 1e-12)
    if np.any(exact):
        out[exact] = cols[idx[exact]]
    exact_hi = np.abs(flat - pos[idx + 1]) <= 1e-12
    if np.any(exact_hi):
        out[exact_hi] = cols[idx[exact_hi] + 1]
    return out.reshape(x.shape + (3,))
