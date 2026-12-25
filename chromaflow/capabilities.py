"""Derived fixture capabilities: resolve a fixture's semantic role and physical traits.

A fixture carries an explicit ``role`` (default ``"auto"``). When it is ``"auto"`` the role is
derived from the profile, the pixel count and (if placed) the placement geometry/coverage:

* single-pixel profiles (``point-rgb`` / ``point-rgbw``) -> ``emitter``, or ``wash`` when a
  projected coverage area is sampled as an average (``coverage.sampling == "area"``)
* placement geometry ``matrix`` (plane or cylinder) -> ``matrix``
* placement geometry ``strip`` / ``polyline`` / ``ring`` -> ``addressable``
* coverage on a non-matrix fixture -> ``wash``
* otherwise ``decorative`` for spatial fixtures (>= 2 pixels) and ``emitter`` for a single pixel

The returned dictionary is plain data so it can be serialised into API responses and cached.
"""

from __future__ import annotations

from typing import Any

from .models import PROFILES, Fixture, Placement

# Roles that intentionally sample a projected coverage area as an average zone. Every other role
# evaluates the effect at a single point (the coverage centre) so spatial effects keep their color.
AREA_AVERAGE_ROLES: frozenset[str] = frozenset({"wash", "projector"})

_GEOMETRY_KIND: dict[str, str] = {
    "point": "point",
    "strip": "strip",
    "ring": "ring",
    "matrix": "matrix",
    "polyline": "polyline",
    "sphere": "area",
    "points": "area",
}


def _as_dict(fixture: Fixture | dict[str, Any]) -> dict[str, Any]:
    if isinstance(fixture, Fixture):
        return fixture.model_dump()
    return dict(fixture)


def _placement_dict(placement: Placement | dict[str, Any] | None) -> dict[str, Any] | None:
    if placement is None:
        return None
    if isinstance(placement, dict):
        return placement
    if hasattr(placement, "model_dump"):
        return placement.model_dump()
    return dict(placement)


def _geometry_type(placement: dict[str, Any] | None) -> str:
    if not placement:
        return ""
    geom = placement.get("geometry") or {}
    if not isinstance(geom, dict):
        return ""
    return str(geom.get("type", ""))


def _coverage_area(placement: dict[str, Any] | None) -> bool:
    if not placement:
        return False
    cov = placement.get("coverage")
    return bool(cov) and cov.get("sampling", "center") == "area"


def resolve_role(fixture: Fixture | dict[str, Any], placement: Placement | dict[str, Any] | None = None) -> str:
    """Resolve the effective role for ``fixture`` in the context of ``placement``."""
    fix = _as_dict(fixture)
    pl = _placement_dict(placement)
    explicit = fix.get("role") or "auto"
    if explicit != "auto":
        return str(explicit)

    profile = PROFILES.get(fix.get("profile", ""), {})
    pixel_count = int(fix.get("pixel_count", 1))
    single_profile = bool(profile.get("single_emitter")) and pixel_count == 1
    gtype = _geometry_type(pl)
    has_cov = bool(pl and pl.get("coverage"))

    if single_profile:
        if has_cov and _coverage_area(pl):
            return "wash"
        return "emitter"
    if gtype == "matrix":
        return "matrix"
    if gtype in ("strip", "polyline", "ring"):
        return "addressable"
    if has_cov and gtype != "matrix":
        return "wash"
    return "decorative" if pixel_count >= 2 else "emitter"


def fixture_capabilities(fixture: Fixture | dict[str, Any],
                         placement: Placement | dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve a fixture's semantic role and derived physical capabilities."""
    fix = _as_dict(fixture)
    pl = _placement_dict(placement)
    profile = PROFILES.get(fix.get("profile", ""), {})
    pixel_count = int(fix.get("pixel_count", 1))
    role = resolve_role(fix, pl)
    gtype = _geometry_type(pl)
    kind = _GEOMETRY_KIND.get(gtype, "unknown")
    single = bool(profile.get("single_emitter")) and pixel_count == 1
    return {
        "role": role,
        "kind": kind,
        "single_emitter": single,
        "spatial": pixel_count >= 2,
        "channels": profile.get("channels", "RGB"),
        "pixels": pixel_count,
        # Whether this fixture may sample a projected coverage box as an averaged zone.
        "area_average": role in AREA_AVERAGE_ROLES,
    }


def is_single_emitter(fixture: Fixture | dict[str, Any],
                      placement: Placement | dict[str, Any] | None = None) -> bool:
    return bool(fixture_capabilities(fixture, placement)["single_emitter"])
