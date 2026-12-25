"""Migrate an existing database to the current built-in preset pack.

Built-in presets are seeded only into a *fresh* database (see :class:`chromaflow.storage.Store`),
so an installation created before a preset was added or refined never sees the new versions.
This module provides a safe, explicit migration path that never touches user-created data:

* :func:`plan` is a dry run: it reports which built-in preset ids are missing from the store and,
  with ``refresh=True``, which stored built-in ids differ from the current
  :func:`chromaflow.effects.preset_effects` definition. It changes nothing.
* :func:`apply` writes the plan: it adds missing built-in presets and, **only** with
  ``refresh=True``, replaces built-in presets whose stored content differs from the current
  definition. Built-in ids are always preserved; effects that are not built-in presets (user
  effects, imported LedFx effects, ...), scenes, groups, spaces, playlists, schedules, palettes,
  devices, fixtures and placements are never modified.

Built-in presets are the ids returned by :func:`chromaflow.effects.preset_effects`. A stored
preset counts as *stale* when its normalised document (after model validation) differs from the
normalised current built-in document.

CLI::

    python -m chromaflow.preset_migration --db PATH            # dry run (plan only)
    python -m chromaflow.preset_migration --db PATH --apply     # add missing built-in presets
    python -m chromaflow.preset_migration --db PATH --apply --refresh   # add + update stale ones

API::

    from chromaflow.preset_migration import plan, apply

    report = plan(store)                       # -> {"missing": [...], "stale": [], ...}
    result = apply(store, refresh=False)       # add missing only (idempotent)
    result = apply(store, refresh=True)        # also replace stale built-in presets
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import effects as fx
from .models import ValidationError, validate_model
from .storage import Store

DEFAULT_DB_RELATIVE = ("chromaflow", "chromaflow.db")


def _default_db_path() -> Path:
    base = Path(os.environ.get("CHROMAFLOW_DATA_DIR") or (Path.home() / ".local" / "share"))
    return base / DEFAULT_DB_RELATIVE[0] / DEFAULT_DB_RELATIVE[1]


def builtin_presets() -> dict[str, dict[str, Any]]:
    """Current built-in presets by id, normalised through the effect model for comparison/writing."""
    out: dict[str, dict[str, Any]] = {}
    for preset in fx.preset_effects():
        out[preset["id"]] = validate_model("effects", preset)
    return out


def _stored_effects(store: Store) -> dict[str, dict[str, Any]]:
    return {doc["id"]: doc for doc in store.list_entities("effects")}


def _normalise_stored(doc: dict[str, Any]) -> dict[str, Any]:
    """Normalise a stored effect the same way as a built-in document, or return it unchanged.

    A stored document was validated when written; re-validating makes both sides comparable
    even if defaults were added by a different version. If it no longer validates, keep the raw
    document (it will then be reported as differing, which is accurate).
    """
    try:
        return validate_model("effects", doc)
    except ValidationError:
        return doc


def plan(store: Store, *, refresh: bool = False) -> dict[str, Any]:
    """Report what :func:`apply` would do, without modifying the store.

    ``missing`` lists built-in preset ids absent from the store. With ``refresh=True``, ``stale``
    lists stored built-in ids whose content differs from the current built-in definition. The
    returned ``add`` / ``update`` lists are exactly what :func:`apply` would write.
    """
    builtins = builtin_presets()
    stored = _stored_effects(store)
    missing: list[str] = []
    stale: list[str] = []
    present: list[str] = []
    unchanged = 0
    for pid, current in builtins.items():
        existing = stored.get(pid)
        if existing is None:
            missing.append(pid)
            continue
        present.append(pid)
        if _normalise_stored(existing) != current:
            stale.append(pid)
        else:
            unchanged += 1
    update = list(stale) if refresh else []
    changes = [{"id": pid, "action": "add"} for pid in missing] + [
        {"id": pid, "action": "update"} for pid in update
    ]
    return {
        "refresh": bool(refresh),
        "builtin": len(builtins),
        "present": present,
        "missing": missing,
        "stale": stale if refresh else [],
        "stale_available": stale,
        "add": list(missing),
        "update": update,
        "changes": changes,
        "unchanged": unchanged,
    }


def _open(store_or_db_path: Store | str | os.PathLike[str]) -> tuple[Store, bool]:
    if isinstance(store_or_db_path, Store):
        return store_or_db_path, False
    return Store(store_or_db_path, seed_presets=False), True


def apply(store_or_db_path: Store | str | os.PathLike[str], *, refresh: bool = False) -> dict[str, Any]:
    """Add missing built-in presets (and optionally refresh stale ones) in one transaction.

    Safe and idempotent in the default ``refresh=False`` mode: a second run reports no changes.
    Returns a report with the plan plus ``applied`` (ids written) and ``changed`` (bool). Never
    touches non-built-in effects or any other entity kind.
    """
    store, owned = _open(store_or_db_path)
    try:
        p = plan(store, refresh=refresh)
        builtins = builtin_presets()
        ids = p["add"] + p["update"]
        applied: list[str] = []
        if ids:
            # Validate + write all preset documents together (all-or-nothing).
            items = [("effects", builtins[pid]) for pid in ids]
            store.put_many(items)
            applied = list(ids)
        return {
            **p,
            "applied": applied,
            "added": [pid for pid in p["add"] if pid in applied],
            "updated": [pid for pid in p["update"] if pid in applied],
            "changed": bool(applied),
        }
    finally:
        if owned:
            store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m chromaflow.preset_migration",
        description="Add missing built-in presets to an existing ChromaFlow database "
                    "(dry run by default; never touches user effects, scenes, groups or fixtures).")
    parser.add_argument("--db", default=None, help="path to chromaflow.db "
                        "(default: <CHROMAFLOW_DATA_DIR or ~/.local/share>/chromaflow/chromaflow.db)")
    parser.add_argument("--apply", action="store_true",
                        help="write the changes (default is a dry-run plan)")
    parser.add_argument("--refresh", action="store_true",
                        help="also replace stored built-in presets that differ from the current definition")
    args = parser.parse_args(argv)

    db_path = Path(args.db) if args.db else _default_db_path()
    if not db_path.exists():
        print(f"error: database not found: {db_path}", file=sys.stderr)
        return 1
    store = Store(db_path, seed_presets=False)
    try:
        report = apply(store, refresh=args.refresh) if args.apply else plan(store, refresh=args.refresh)
    except ValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
