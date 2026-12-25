"""Migration of built-in presets: plan is a dry run, apply adds missing ones, refresh is opt-in."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

from chromaflow import effects as fx
from chromaflow import preset_migration as pm
from chromaflow.storage import Store


def _store(tmp_path: Path, *, seed: bool = True) -> Store:
    return Store(tmp_path / "chromaflow.db", seed_presets=seed)


def _user_effect() -> dict:
    return {
        "id": "my-custom-look", "name": "My Custom Look", "coordinate_mode": "group",
        "loop_duration": 10.0,
        "layers": [{"type": "gradient", "params": {"axis": "x", "reverse": False,
                                                   "center": [0.5, 0.5, 0.5]}}],
    }


def _user_scene() -> dict:
    return {
        "id": "my-scene", "name": "My Scene", "master_brightness": 1.0,
        "assignments": [{"group_id": "my-group", "effect_id": "my-custom-look", "priority": 0,
                         "brightness": 1.0, "overrides": {}}],
    }


def _add_user_data(store: Store) -> None:
    """A small installation with user effects, a group, a scene, a room and a fixture."""
    store.put("devices", {"id": "d1", "name": "Dev 1", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 4048, "pixel_count": 4, "output_enabled": False})
    store.put("spaces", {"id": "r1", "name": "Room 1", "width": 4, "height": 3, "depth": 4})
    store.put("fixtures", {"id": "f1", "name": "Strip 1", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 4})
    store.put("placements", {"id": "p1", "fixture_id": "f1", "space_id": "r1",
                             "position": [2, 1.5, 2], "geometry": {"type": "strip", "length": 2}})
    store.put("groups", {"id": "my-group", "name": "My Group", "members": [{"fixture_id": "f1"}]})
    store.put("effects", _user_effect())
    store.put("scenes", _user_scene())


def _snapshot(store: Store, skip_builtin_effects: bool = False) -> dict:
    snap = store.view()
    if skip_builtin_effects:
        builtin_ids = {p["id"] for p in fx.preset_effects()}
        snap = copy.deepcopy(snap)
        snap["effects"] = {k: v for k, v in snap["effects"].items() if k not in builtin_ids}
    else:
        snap = copy.deepcopy(snap)
    return snap


def test_fresh_store_is_already_complete_and_plan_is_idempotent(tmp_path):
    store = _store(tmp_path)
    try:
        p = pm.plan(store)
        assert p["missing"] == [] and p["add"] == [] and p["update"] == []
        assert p["builtin"] == len(fx.preset_effects())
        assert p["unchanged"] == p["builtin"]
        report = pm.apply(store)
        assert report["changed"] is False and report["applied"] == []
        # a second apply does nothing either
        assert pm.apply(store)["changed"] is False
    finally:
        store.close()


def test_plan_reports_missing_builtin_presets_without_changing_anything(tmp_path):
    store = _store(tmp_path)
    try:
        _add_user_data(store)
        # Simulate an older installation: a few built-in presets were never seeded.
        builtin_ids = [p["id"] for p in fx.preset_effects()]
        removed = builtin_ids[:3]
        for pid in removed:
            store.delete("effects", pid)
        before = _snapshot(store)
        p = pm.plan(store)
        assert p["missing"] == removed and p["add"] == removed
        assert p["changes"] == [{"id": pid, "action": "add"} for pid in removed]
        assert _snapshot(store) == before  # dry run changed nothing
    finally:
        store.close()


def test_apply_adds_missing_presets_and_leaves_user_data_untouched(tmp_path):
    store = _store(tmp_path)
    try:
        _add_user_data(store)
        builtin_ids = [p["id"] for p in fx.preset_effects()]
        removed = builtin_ids[:4]
        for pid in removed:
            store.delete("effects", pid)
        user_before = _snapshot(store, skip_builtin_effects=True)
        report = pm.apply(store)
        assert report["changed"] is True
        assert report["added"] == removed and report["applied"] == removed
        snap = store.view()
        # the missing built-ins are back, exact and unchanged relative to the current definition
        current = pm.builtin_presets()
        for pid in removed:
            assert snap["effects"][pid] == current[pid]
        # every other entity kind and every user effect is byte-for-byte identical
        assert _snapshot(store, skip_builtin_effects=True) == user_before
        # repeating is safe and idempotent
        again = pm.apply(store)
        assert again["changed"] is False and again["missing"] == []
    finally:
        store.close()


def test_refresh_updates_only_stale_builtin_presets_and_only_when_requested(tmp_path):
    store = _store(tmp_path)
    try:
        _add_user_data(store)
        pid = "preset-deep-ocean"
        stale = copy.deepcopy(store.get("effects", pid))
        stale["name"] = "Deep Ocean (old)"
        stale["layers"][0]["params"]["cycle_seconds"] = 300.0
        store.put("effects", stale)
        user_before = _snapshot(store, skip_builtin_effects=True)

        # default plan/apply never touches the stale built-in
        p = pm.plan(store)
        assert p["missing"] == [] and p["update"] == [] and p["stale"] == []
        assert pid in p["stale_available"]
        assert pm.apply(store)["changed"] is False
        assert store.get("effects", pid)["name"] == "Deep Ocean (old)"

        # refresh=True plans it as an update, but plan still changes nothing
        before = _snapshot(store)
        pr = pm.plan(store, refresh=True)
        assert pr["stale"] == [pid] and pr["update"] == [pid]
        assert pr["changes"] == [{"id": pid, "action": "update"}]
        assert _snapshot(store) == before

        # applying with refresh updates the stale built-in to the current definition
        result = pm.apply(store, refresh=True)
        assert result["changed"] is True and result["updated"] == [pid]
        restored = store.get("effects", pid)
        assert restored == pm.builtin_presets()[pid]
        assert restored["name"] == "Deep Ocean"
        # user effects, scenes, groups, spaces and fixtures untouched
        assert _snapshot(store, skip_builtin_effects=True) == user_before
        # nothing left to do
        assert pm.plan(store, refresh=True)["stale"] == []
        assert pm.apply(store, refresh=True)["changed"] is False
    finally:
        store.close()


def test_apply_accepts_a_database_path(tmp_path):
    # An "old" database without presets at all.
    db = tmp_path / "old.db"
    store = Store(db, seed_presets=False)
    try:
        _add_user_data(store)
    finally:
        store.close()
    report = pm.apply(db)
    assert report["changed"] is True
    assert len(report["added"]) == len(fx.preset_effects()) == report["builtin"]
    store = Store(db, seed_presets=False)
    try:
        assert set(pm.builtin_presets()) <= set(store.view()["effects"])
        assert "my-custom-look" in store.view()["effects"]
        assert store.view()["scenes"]["my-scene"]["assignments"][0]["effect_id"] == "my-custom-look"
        assert pm.apply(db)["changed"] is False
    finally:
        store.close()


def test_cli_dry_run_apply_and_refresh(tmp_path):
    db = tmp_path / "cli.db"
    store = Store(db)
    removed = [p["id"] for p in fx.preset_effects()][:2]
    for pid in removed:
        store.delete("effects", pid)
    stale = copy.deepcopy(store.get("effects", "preset-fireplace"))
    stale["name"] = "Old Fireplace"
    store.put("effects", stale)
    store.put("effects", _user_effect())
    store.close()

    def run(*args: str) -> dict:
        res = subprocess.run(
            [sys.executable, "-m", "chromaflow.preset_migration", "--db", str(db), *args],
            capture_output=True, text=True, timeout=120,
            cwd=str(Path(__file__).resolve().parents[1]))
        assert res.returncode == 0, res.stderr
        return json.loads(res.stdout)

    dry = run()
    assert dry["missing"] == removed and dry["update"] == []
    assert dry["add"] == removed and "applied" not in dry
    # still a dry run: the two presets are still missing
    still = Store(db, seed_presets=False)
    try:
        assert all(pid not in still.view()["effects"] for pid in removed)
        assert still.get("effects", "preset-fireplace")["name"] == "Old Fireplace"
    finally:
        still.close()

    applied = run("--apply")
    assert applied["changed"] is True and applied["added"] == removed
    store = Store(db, seed_presets=False)
    try:
        assert all(pid in store.view()["effects"] for pid in removed)
        assert store.get("effects", "preset-fireplace")["name"] == "Old Fireplace"  # not refreshed
        assert "my-custom-look" in store.view()["effects"]
    finally:
        store.close()

    refreshed = run("--apply", "--refresh")
    assert "preset-fireplace" in refreshed["updated"]
    store = Store(db, seed_presets=False)
    try:
        assert store.get("effects", "preset-fireplace")["name"] != "Old Fireplace"
    finally:
        store.close()
