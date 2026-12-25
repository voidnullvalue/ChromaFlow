"""Geometry templates, transforms and normalized coordinate sampling.

Coordinate convention: right-handed, meters. +X right, +Y up, +Z front to back.
Bounds are axis aligned in world space.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

GEOMETRY_TYPES = ("point", "strip", "matrix", "ring", "sphere", "polyline", "points")
MATRIX_CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")

DEFAULT_GEOMETRY: dict[str, Any] = {"type": "strip", "length": 1.0}


class GeometryError(ValueError):
    pass


def _num(params: dict[str, Any], key: str, default: float, *, positive: bool = False,
         ge: float | None = None) -> float:
    val = params.get(key, default)
    try:
        val = float(val)
    except (TypeError, ValueError) as exc:
        raise GeometryError(f"{key} must be a number") from exc
    if not math.isfinite(val):
        raise GeometryError(f"{key} must be finite")
    if positive and val <= 0:
        raise GeometryError(f"{key} must be > 0")
    if ge is not None and val < ge:
        raise GeometryError(f"{key} must be >= {ge}")
    return val


def _int(params: dict[str, Any], key: str, default: int, *, minimum: int = 1) -> int:
    val = params.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise GeometryError(f"{key} must be an integer")
    ival = int(val)
    if ival != val:
        raise GeometryError(f"{key} must be an integer")
    if ival < minimum:
        raise GeometryError(f"{key} must be >= {minimum}")
    return ival


def _vec3(val: Any, label: str) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise GeometryError(f"{label} must be [x, y, z]")
    try:
        out = [float(c) for c in val]
    except (TypeError, ValueError) as exc:
        raise GeometryError(f"{label} must contain numbers") from exc
    if not all(math.isfinite(c) for c in out):
        raise GeometryError(f"{label} must be finite")
    return out


def resample_polyline(points: np.ndarray, count: int) -> np.ndarray:
    """Uniform arc-length resampling of a polyline to `count` points."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise GeometryError("polyline needs at least two 3D points")
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 1e-9:
        raise GeometryError("polyline has zero length (degenerate path)")
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if count == 1:
        targets = np.array([0.0])
    else:
        targets = np.linspace(0.0, total, count)
    out = np.empty((count, 3), dtype=float)
    for k, target in enumerate(targets):
        idx = int(np.searchsorted(cum, target, side="right") - 1)
        idx = min(max(idx, 0), len(seg) - 1)
        if seg[idx] <= 1e-12:
            frac = 0.0
        else:
            frac = (target - cum[idx]) / seg[idx]
        out[k] = pts[idx] + (pts[idx + 1] - pts[idx]) * min(max(frac, 0.0), 1.0)
    return out


def validate_geometry(geometry: dict[str, Any] | None, pixel_count: int) -> dict[str, Any]:
    """Validate a geometry template for a fixture with `pixel_count` pixels.

    Returns a normalized copy with defaults filled in. Raises GeometryError.
    """
    if geometry is None:
        geometry = dict(DEFAULT_GEOMETRY)
    if not isinstance(geometry, dict):
        raise GeometryError("geometry must be an object")
    gtype = geometry.get("type", "strip")
    if gtype not in GEOMETRY_TYPES:
        raise GeometryError(f"unknown geometry type {gtype!r}; expected one of {GEOMETRY_TYPES}")

    if gtype == "point":
        if pixel_count != 1:
            raise GeometryError(
                "point geometry requires a fixture with exactly 1 pixel; "
                "use strip/matrix/ring/etc. for addressable fixtures"
            )
        return {"type": "point"}

    if gtype == "strip":
        length = _num(geometry, "length", 1.0, positive=True)
        return {"type": "strip", "length": length}

    if gtype == "matrix":
        rows = _int(geometry, "rows", 1)
        cols = _int(geometry, "cols", pixel_count)
        if rows * cols != pixel_count:
            raise GeometryError(
                f"matrix rows*cols ({rows}*{cols}={rows * cols}) must equal "
                f"fixture pixel count ({pixel_count})"
            )
        width = _num(geometry, "width", 1.0, positive=True)
        height = _num(geometry, "height", 1.0, positive=True)
        corner = geometry.get("start_corner", "top-left")
        if corner not in MATRIX_CORNERS:
            raise GeometryError(f"matrix start_corner must be one of {MATRIX_CORNERS}")
        order = geometry.get("order", "row")
        if order not in ("row", "column"):
            raise GeometryError("matrix order must be 'row' or 'column'")
        serpentine = bool(geometry.get("serpentine", False))
        shape = geometry.get("shape", "plane")
        if shape not in ("plane", "cylinder"):
            raise GeometryError("matrix shape must be 'plane' or 'cylinder'")
        out = {
            "type": "matrix",
            "rows": rows,
            "cols": cols,
            "width": width,
            "height": height,
            "start_corner": corner,
            "order": order,
            "serpentine": serpentine,
            "shape": shape,
        }
        if shape == "cylinder":
            out["radius"] = _num(geometry, "radius", 0.5, positive=True)
            arc = _num(geometry, "arc", 360.0)
            if arc <= 0 or arc > 360:
                raise GeometryError("matrix cylinder arc must be > 0 and <= 360 degrees")
            out["arc"] = arc
        return out

    if gtype == "ring":
        radius = _num(geometry, "radius", 0.5, positive=True)
        axis = geometry.get("axis", "y")
        if axis not in ("x", "y", "z"):
            raise GeometryError("ring axis must be 'x', 'y' or 'z'")
        start_angle = _num(geometry, "start_angle", 0.0)
        clockwise = bool(geometry.get("clockwise", False))
        return {
            "type": "ring",
            "radius": radius,
            "axis": axis,
            "start_angle": start_angle,
            "clockwise": clockwise,
        }

    if gtype == "sphere":
        radius = _num(geometry, "radius", 0.5, positive=True)
        return {"type": "sphere", "radius": radius}

    if gtype == "polyline":
        raw = geometry.get("points")
        if not isinstance(raw, list) or len(raw) < 2:
            raise GeometryError("polyline needs a points list with at least two [x,y,z] points")
        pts = [_vec3(p, "polyline point") for p in raw]
        resample_polyline(np.array(pts), max(pixel_count, 1))
        out = {"type": "polyline", "points": pts}
        raw_counts = geometry.get("counts")
        if raw_counts is not None:
            if not isinstance(raw_counts, list) or len(raw_counts) != len(pts) - 1:
                raise GeometryError(
                    f"polyline counts must have one entry per segment ({len(pts) - 1})"
                )
            counts: list[int] = []
            for c in raw_counts:
                if isinstance(c, bool) or not isinstance(c, (int, float)) or int(c) != c or int(c) < 1:
                    raise GeometryError("polyline counts must be positive integers")
                counts.append(int(c))
            if sum(counts) != pixel_count:
                raise GeometryError(
                    f"polyline counts sum ({sum(counts)}) must equal fixture pixel count ({pixel_count})"
                )
            out["counts"] = counts
        return out

    if gtype == "points":
        raw = geometry.get("points")
        if not isinstance(raw, list) or len(raw) != pixel_count:
            raise GeometryError(
                f"points geometry needs exactly {pixel_count} [x,y,z] points"
            )
        pts = [_vec3(p, "point") for p in raw]
        return {"type": "points", "points": pts}

    raise GeometryError(f"unsupported geometry type {gtype!r}")


def generate_geometry(geometry: dict[str, Any] | None, pixel_count: int) -> np.ndarray:
    """Generate local-space coordinates in physical order, shape (pixel_count, 3)."""
    geom = validate_geometry(geometry, pixel_count)
    gtype = geom["type"]
    n = pixel_count

    if gtype == "point":
        return np.zeros((1, 3), dtype=float)

    if gtype == "strip":
        if n == 1:
            return np.zeros((1, 3), dtype=float)
        xs = np.linspace(-geom["length"] / 2.0, geom["length"] / 2.0, n)
        return np.stack([xs, np.zeros(n), np.zeros(n)], axis=1)

    if gtype == "matrix":
        rows, cols = geom["rows"], geom["cols"]
        width, height = geom["width"], geom["height"]
        corner = geom["start_corner"]
        order = geom["order"]
        serpentine = geom["serpentine"]
        shape = geom.get("shape", "plane")
        x_left = corner.endswith("left")
        y_top = corner.startswith("top")
        xs = np.linspace(-width / 2.0, width / 2.0, cols)
        ys = np.linspace(-height / 2.0, height / 2.0, rows)
        if not x_left:
            xs = xs[::-1]
        if y_top:
            ys = ys[::-1]  # top row first (highest y)
        radius = geom.get("radius", 0.5)
        arc_rad = math.radians(geom.get("arc", 360.0))
        full_turn = abs(math.degrees(arc_rad) - 360.0) < 1e-9

        def pixel_xyz(r: int, c: int) -> list[float]:
            if shape != "cylinder":
                return [float(xs[c]), float(ys[r]), 0.0]
            if cols == 1:
                theta = 0.0
            elif full_turn:
                # Evenly spaced around a full circle; seam sits at the back (-Z).
                u = (c + 0.5) / cols if x_left else 1.0 - (c + 0.5) / cols
                theta = -math.pi + u * 2.0 * math.pi
            else:
                # Partial wrap is centered on the front (+Z); columns span the arc.
                u = c / (cols - 1) if x_left else 1.0 - c / (cols - 1)
                theta = (u - 0.5) * arc_rad
            return [float(radius * math.sin(theta)), float(ys[r]), float(radius * math.cos(theta))]

        # xs[0] is the start-corner column (plane), ys[0] the start-corner row.
        pts: list[list[float]] = []
        if order == "row":
            for r in range(rows):
                col_order = range(cols)
                if serpentine and r % 2 == 1:
                    col_order = reversed(col_order)
                for c in col_order:
                    pts.append(pixel_xyz(r, c))
        else:
            for c in range(cols):
                row_order = range(rows)
                if serpentine and c % 2 == 1:
                    row_order = reversed(row_order)
                for r in row_order:
                    pts.append(pixel_xyz(r, c))
        return np.array(pts, dtype=float)

    if gtype == "ring":
        radius = geom["radius"]
        axis = geom["axis"]
        a0 = math.radians(geom["start_angle"])
        direction = -1.0 if geom["clockwise"] else 1.0
        angles = a0 + direction * (2.0 * math.pi * np.arange(n) / max(n, 1))
        if axis == "y":
            return np.stack([radius * np.cos(angles), np.zeros(n), radius * np.sin(angles)], axis=1)
        if axis == "x":
            return np.stack([np.zeros(n), radius * np.cos(angles), radius * np.sin(angles)], axis=1)
        return np.stack([radius * np.cos(angles), radius * np.sin(angles), np.zeros(n)], axis=1)

    if gtype == "sphere":
        # Fibonacci sphere, starting at the top pole.
        if n == 1:
            return np.array([[0.0, geom["radius"], 0.0]])
        idx = np.arange(n, dtype=float)
        if n == 2:
            y = np.array([1.0, -1.0])
        else:
            y = 1.0 - 2.0 * idx / (n - 1)
        r = np.sqrt(np.clip(1.0 - y * y, 0.0, 1.0))
        golden = math.pi * (3.0 - math.sqrt(5.0))
        theta = golden * idx
        return np.stack(
            [geom["radius"] * r * np.cos(theta), geom["radius"] * y, geom["radius"] * r * np.sin(theta)],
            axis=1,
        )

    if gtype == "polyline":
        pts = np.array(geom["points"], dtype=float)
        counts = geom.get("counts")
        if counts:
            chunks: list[np.ndarray] = []
            for i, count in enumerate(counts):
                a, b = pts[i], pts[i + 1]
                if i == 0:
                    ts = np.linspace(0.0, 1.0, count) if count > 1 else np.array([0.0])
                else:
                    ts = np.arange(1, count + 1, dtype=float) / float(count)
                chunks.append(a + (b - a) * ts[:, None])
            return np.vstack(chunks)
        return resample_polyline(pts, n)

    if gtype == "points":
        return np.array(geom["points"], dtype=float)

    raise GeometryError(f"unsupported geometry type {gtype!r}")


def euler_matrix(rotation_deg: list[float] | np.ndarray) -> np.ndarray:
    """Rotation matrix Rz(z) @ Ry(y) @ Rx(x), angles in degrees."""
    rx, ry, rz = (math.radians(float(a)) for a in rotation_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)
    return mz @ my @ mx


def placement_local_to_room(points: np.ndarray, position: list[float],
                            rotation: list[float]) -> np.ndarray:
    """Transform local template points into room coordinates (meters)."""
    pts = np.asarray(points, dtype=float)
    return pts @ euler_matrix(rotation).T + np.asarray(position, dtype=float)


def room_to_world(points: np.ndarray, space: dict[str, Any]) -> np.ndarray:
    """Apply the space placement transform (origin + yaw around +Y) to room points."""
    pts = np.asarray(points, dtype=float)
    origin = np.asarray(space.get("origin", [0.0, 0.0, 0.0]), dtype=float)
    yaw = math.radians(float(space.get("yaw", 0.0)))
    c, s = math.cos(yaw), math.sin(yaw)
    # Yaw rotation around +Y: x' = c*x + s*z ; z' = -s*x + c*z
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)
    return pts @ rot.T + origin


def world_to_room_norm(points: np.ndarray, space: dict[str, Any]) -> np.ndarray:
    """Normalize world points into the 0..1 coordinate box of their space."""
    pts = np.asarray(points, dtype=float)
    origin = np.asarray(space.get("origin", [0.0, 0.0, 0.0]), dtype=float)
    yaw = math.radians(float(space.get("yaw", 0.0)))
    c, s = math.cos(yaw), math.sin(yaw)
    rel = pts - origin
    # Inverse yaw: x = c*x' - s*z' ; z = s*x' + c*z'
    local = np.stack([c * rel[:, 0] - s * rel[:, 2], rel[:, 1], s * rel[:, 0] + c * rel[:, 2]], axis=1)
    dims = np.array([space["width"], space["height"], space["depth"]], dtype=float)
    return local / dims


def placement_world_points(placement: dict[str, Any], pixel_count: int,
                           space: dict[str, Any], reverse_wire: bool = False) -> np.ndarray:
    """World-space points ordered by wire pixel index.

    Geometry templates define physical order; if the fixture wiring is reversed,
    wire index i corresponds to physical geometry index N-1-i.
    """
    local = generate_geometry(placement.get("geometry"), pixel_count)
    room = placement_local_to_room(local, placement.get("position", [0, 0, 0]),
                                   placement.get("rotation", [0, 0, 0]))
    world = room_to_world(room, space)
    if reverse_wire and len(world) > 1:
        world = world[::-1].copy()
    return world


def unplaced_world_points(pixel_count: int) -> np.ndarray:
    """Fallback coordinates for unplaced fixtures: a unit strip along +X at the origin."""
    n = max(pixel_count, 1)
    xs = np.linspace(0.0, 1.0, n) if n > 1 else np.array([0.0])
    return np.stack([xs, np.zeros(n), np.zeros(n)], axis=1)


def coverage_sample_points(placement: dict[str, Any], space: dict[str, Any],
                           grid: int = 3) -> np.ndarray:
    """World-space sample grid across a placement's projected coverage box."""
    cov = placement.get("coverage")
    if not cov:
        return np.zeros((0, 3), dtype=float)
    center = np.asarray(cov["center"], dtype=float)
    size = np.asarray(cov["size"], dtype=float)
    axes = []
    for d in range(3):
        if size[d] > 1e-9:
            axes.append(np.linspace(center[d] - size[d] / 2.0, center[d] + size[d] / 2.0, grid))
        else:
            axes.append(np.array([center[d]]))
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    room = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    return room_to_world(room, space)


def coverage_center_world(placement: dict[str, Any], space: dict[str, Any]) -> np.ndarray:
    cov = placement.get("coverage")
    if not cov:
        return np.zeros((0, 3), dtype=float)
    room = np.array([cov["center"]], dtype=float)
    return room_to_world(room, space)


def normalize_coords(points: np.ndarray, bounds: tuple[np.ndarray, np.ndarray] | None = None
                     ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Normalize Nx3 coordinates to 0..1 using bounds (or the points' own bounds).

    Degenerate axes (zero extent) map to 0.5 deterministically.
    """
    pts = np.asarray(points, dtype=float)
    if bounds is None:
        if len(pts) == 0:
            bounds = (np.zeros(3), np.ones(3))
        else:
            bounds = (pts.min(axis=0), pts.max(axis=0))
    lo, hi = np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float)
    extent = hi - lo
    safe = np.where(extent > 1e-9, extent, 1.0)
    out = (pts - lo) / safe
    degenerate = extent <= 1e-9
    if np.any(degenerate):
        out[:, degenerate] = 0.5
    return out, (lo, hi)


def normalize_coords_uniform(points: np.ndarray, bounds: tuple[np.ndarray, np.ndarray] | None = None
                             ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Normalize Nx3 coordinates with one uniform physical scale, preserving aspect ratio.

    A single ``span = max(extent)`` is used for every axis so the centre maps to 0.5 and the
    shorter axes occupy a centred sub-range (0.5 ± extent/2/span). Degenerate axes (zero extent)
    become 0.5. The result stays inside 0..1 and is independent of per-axis stretching.
    """
    pts = np.asarray(points, dtype=float)
    if bounds is None:
        if len(pts) == 0:
            bounds = (np.zeros(3), np.ones(3))
        else:
            bounds = (pts.min(axis=0), pts.max(axis=0))
    lo, hi = np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float)
    extent = hi - lo
    span = float(np.max(extent)) if extent.size else 0.0
    center = 0.5 * (lo + hi)
    if not math.isfinite(span) or span <= 1e-9:
        out = np.full_like(pts, 0.5, dtype=float)
        return out, (lo, hi)
    out = 0.5 + (pts - center) / span
    degenerate = extent <= 1e-9
    if np.any(degenerate):
        out[:, degenerate] = 0.5
    return out, (lo, hi)


def points_bounds(points_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    nonempty = [np.asarray(p, dtype=float) for p in points_list if len(p) > 0]
    if not nonempty:
        return np.zeros(3), np.ones(3)
    allp = np.concatenate(nonempty, axis=0)
    return allp.min(axis=0), allp.max(axis=0)


def space_floor_polygon(space: dict[str, Any]) -> np.ndarray:
    """Room-local floor polygon (N,2) in X/Z. Rectangle unless shape=polygon."""
    fp = space.get("footprint") or []
    if space.get("shape") == "polygon" and len(fp) >= 3:
        return np.asarray(fp, dtype=float)
    w, d = float(space["width"]), float(space["depth"])
    return np.array([[0.0, 0.0], [w, 0.0], [w, d], [0.0, d]], dtype=float)


def space_outline_world(space: dict[str, Any]) -> np.ndarray:
    """World-space floor outline polygon (N,3) with y at room floor level."""
    poly = space_floor_polygon(space)
    pts = np.column_stack([poly[:, 0], np.zeros(len(poly)), poly[:, 1]])
    return room_to_world(pts, space)


def space_room_corners(space: dict[str, Any]) -> np.ndarray:
    """World-space outline of the room at floor and ceiling height.

    For box rooms this is the 8 box corners (same ordering as before). For
    polygon rooms it is the floor outline followed by the ceiling outline.
    """
    outline = space_outline_world(space)
    top = outline.copy()
    top[:, 1] += float(space["height"])
    if space.get("shape") == "polygon" and len(space.get("footprint") or []) >= 3:
        return np.vstack([outline, top])
    # box: preserve the historical 8-corner ordering (x, y, z loops)
    corners = np.array(
        [[x, y, z] for x in (0.0, space["width"]) for y in (0.0, space["height"])
         for z in (0.0, space["depth"])],
        dtype=float,
    )
    return room_to_world(corners, space)


def space_world_bounds(space: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    world = space_room_corners(space)
    return world.min(axis=0), world.max(axis=0)


def world_bounds(spaces: dict[str, dict[str, Any]] | list[dict[str, Any]]
                 ) -> tuple[np.ndarray, np.ndarray] | None:
    """Union world bounds across all supplied rooms; None when there are no rooms."""
    items = spaces.values() if isinstance(spaces, dict) else spaces
    lowers: list[np.ndarray] = []
    uppers: list[np.ndarray] = []
    for sp in items:
        lo, hi = space_world_bounds(sp)
        lowers.append(lo)
        uppers.append(hi)
    if not lowers:
        return None
    return np.min(np.vstack(lowers), axis=0), np.max(np.vstack(uppers), axis=0)
