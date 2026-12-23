"""LedFx import phase 2: scenes, playlists, gradients/colours, presets, audio; idempotency and rollback."""

from __future__ import annotations

import copy
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from chromaflow import effects as fx
from chromaflow import ledfx
from chromaflow.__main__ import main as cli_main
from chromaflow.api import create_app
from chromaflow.engine import Engine
from chromaflow.ledfx_effects import PaletteResolver, Unmapped, map_effect, normalize_type
from chromaflow.models import Effect, ValidationError
from chromaflow.storage import Store

RAINBOW_CSS = ("linear-gradient(90deg, rgb(255, 0, 0) 0%, rgb(255, 120, 0) 14%, rgb(255, 200, 0) 28%, "
               "rgb(0, 255, 0) 42%, rgb(0, 255, 255) 57%, rgb(0, 0, 255) 71%, rgb(128, 0, 128) 85%, "
               "rgb(255, 0, 178) 100%)")


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "ledfx.db")
    yield s
    s.close()


def ledfx_config():
    """A LedFx 2.x config.json shaped like the public docs: devices, virtuals, scenes, playlists, gradients."""
    return {
        "configuration_version": "2.3.6",
        "host": "0.0.0.0",
        "port": 8888,
        "password": "hunter2-secret",
        "devices": [
            {"id": "strip", "type": "wled", "config": {"name": "Desk Strip", "ip_address": "10.0.0.20",
                                                       "pixel_count": 60, "sync_mode": "DDP"}},
            {"id": "panel", "type": "ddp", "config": {"name": "Wall Panel", "ip_address": "10.0.0.21",
                                                      "pixel_count": 256}},
            {"id": "motor", "type": "e131", "config": {"name": "Spin Motor", "ip_address": "10.0.0.22",
                                                       "pixel_count": 1, "universe": 5, "universe_size": 3}},
            {"id": "gone", "type": "dummy", "config": {"name": "Dummy", "pixel_count": 10}},
        ],
        "virtuals": {
            "strip": {"config": {"name": "Desk Strip", "is_device": "strip"}, "segments": [["strip", 0, 59, False]]},
            "panel": {"config": {"name": "Wall Panel"}, "segments": [["panel", 0, 255, False]]},
            "motor-v": {"config": {"name": "Spin motor"}, "segments": [["motor", 0, 0, False]]},
            "dummy-v": {"config": {"name": "Ghost"}, "segments": [["gone", 0, 9, False]]},
        },
        "user_gradients": {
            "Sunrise": "linear-gradient(90deg, #ff4500 0%, #ffd700 60%, rgb(255, 255, 255) 100%)",
            "Rainbowish": RAINBOW_CSS,
            "Broken": "linear-gradient(red 3px, blue)",
        },
        "user_colors": {"warm": "#ffb46b", "navy": "rgb(0, 0, 128)", "nope": "not-a-colour"},
        "scenes": {
            "party": {
                "name": "Party Time", "scene_image": "Rainbow", "scene_tags": "", "scene_puturl": "",
                "scene_payload": "", "scene_midiactivate": "",
                "virtuals": {
                    "strip": {"type": "energy", "action": "activate", "config": {
                        "blur": 3.0, "mixing_mode": "additive", "sensitivity": 0.7, "brightness": 0.8,
                        "color_lows": "red", "color_mids": "green", "color_high": "blue",
                        "background_color": "#000000", "background_brightness": 1.0, "mirror": False, "flip": False}},
                    "panel": {"type": "plasma2d", "action": "activate", "config": {
                        "speed": 2.0, "gradient": "Rainbowish", "mirror": True, "flip": True}},
                    "motor-v": {"type": "rainbow", "action": "activate", "config": {}},
                    "ghost": {"type": "rainbow", "action": "activate", "config": {}},
                },
            },
            "chill": {
                "name": "Chill",
                "virtuals": {
                    "strip": {"type": "gradient", "action": "activate",
                              "config": {"gradient": "Sunrise", "gradient_roll": 2, "background_color": "#101010",
                                         "background_brightness": 0.5}},
                    "panel": {"type": "gifplayer", "action": "activate", "config": {"image_location": "x.gif"}},
                },
            },
            "dark": {"name": "Lights Out", "virtuals": {"strip": {"action": "forceblack"}}},
            "empty": {"name": "Everything ignored", "virtuals": {"strip": {"type": "rainbow", "action": "ignore"}}},
        },
        "playlists": {
            "evening": {"id": "evening", "name": "Evening Loop", "mode": "shuffle", "default_duration_ms": 20000,
                        "timing": {"jitter": {"enabled": True, "factor": 0.2}},
                        "items": [{"scene_id": "party", "duration_ms": 30000}, {"scene_id": "chill"},
                                  {"scene_id": "missing"}]},
            "hollow": {"name": "Only ignored", "items": [{"scene_id": "empty"}]},
            "plain": {"name": "Old style", "scenes": ["chill", "dark"]},
        },
        "user_presets": {
            "energy": {"punchy": {"name": "Punchy", "config": {"sensitivity": 0.9, "gradient": "Ocean"}}},
            "gifplayer": {"anim": {"name": "Animated", "config": {}}},
        },
        "ledfx_presets": {"rainbow": {"reset": {"name": "Reset", "config": {"speed": 3.0, "frequency": 2.0}}}},
        "audio": {"audio_device": 3, "sample_rate": 44100, "min_volume": 0.2, "gain": 2.0, "sensitivity": 0.6,
                  "beat_sensitivity": 0.4},
    }


def planned(plan, kind):
    return {d["id"]: d for d in plan[kind]}


# --------------------------------------------------------------------------- dry-run report


def test_dry_run_reports_every_section_without_touching_anything(store):
    before = store.snapshot()
    settings_before = store.get_settings()
    plan = ledfx.import_ledfx(store, ledfx_config(), dry_run=True)
    assert plan["dry_run"] is True and plan["applied"] is False and plan["transmits_output"] is False
    assert store.snapshot() == before and store.get_settings() == settings_before
    c = plan["counts"]
    assert (c["devices"], c["fixtures"], c["groups"], c["palettes"], c["scenes"], c["playlists"], c["audio"]) == (
        2, 2, 2, 4, 3, 2, 1)
    assert plan["errors"] == [] and plan["applicable"] is True
    # gradients/colours -> palettes (CSS stops parsed, positions kept, bad ones reported)
    pals = planned(plan, "palettes")
    assert pals["ledfx-gradient-sunrise"]["colors"] == ["#ff4500", "#ffd700", "#ffffff"]
    assert pals["ledfx-gradient-sunrise"]["positions"] == [0.0, 0.6, 1.0]
    assert len(pals["ledfx-gradient-rainbowish"]["colors"]) == 8
    assert pals["ledfx-color-warm"]["colors"] == ["#ffb46b"] and pals["ledfx-color-navy"]["colors"] == ["#000080"]
    reasons = {u["id"]: u["reason"] for u in plan["unsupported"]}
    assert "Broken" in reasons and "nope" in reasons and "anim" not in reasons  # preset skip is in `skipped`
    # virtuals -> groups of imported fixtures
    groups = planned(plan, "groups")
    assert set(groups) == {"ledfx-vg-strip", "ledfx-vg-panel"}
    fix_ids = {f["id"] for f in plan["fixtures"]}
    assert all(m["fixture_id"] in fix_ids for g in groups.values() for m in g["members"])
    # scenes
    scenes = planned(plan, "scenes")
    assert set(scenes) == {"ledfx-scene-party", "ledfx-scene-chill", "ledfx-scene-dark"}
    party = scenes["ledfx-scene-party"]
    assert [a["group_id"] for a in party["assignments"]] == ["ledfx-vg-strip", "ledfx-vg-panel"]
    assert party["assignments"][0]["brightness"] == pytest.approx(0.8)  # LedFx brightness -> assignment brightness
    by_name = {r["name"]: r for r in plan["scene_report"]}
    assert by_name["Party Time"]["assignments"] == 2 and len(by_name["Party Time"]["skipped"]) == 2
    assert by_name["Everything ignored"]["status"] == "skipped" and by_name["Everything ignored"]["ignored"] == 1
    assert by_name["Lights Out"]["assignments"] == 1 and by_name["Chill"]["assignments"] == 1  # gif skipped
    effects = planned(plan, "effects")
    assert effects["ledfx-fx-black"]["layers"][0]["params"]["color"] == "#000000"
    # explicit warnings: missing/unsupported virtuals, unmapped types, mode/jitter, audio, placement
    text = "\n".join(plan["warnings"])
    for needle in ("virtual 'ghost'", "virtual 'motor-v'", "gifplayer", "min_volume",
                   "not placed in a Space", "Broken"):
        assert needle in text, needle
    assert any(s["id"] == "empty" for s in plan["skipped"])
    # secrets never appear in the report
    assert "hunter2" not in json.dumps(plan)


def test_scene_effects_translate_with_palette_links_transforms_and_background(store):
    plan = ledfx.import_ledfx(store, ledfx_config(), dry_run=True)
    fxs = planned(plan, "effects")
    energy = fxs["ledfx-fx-party--strip"]["layers"][0]
    assert energy["type"] == "audio_energy" and [s["color"] for s in energy["palette"]] == ["#ff0000", "#00ff00", "#0000ff"]
    plasma = fxs["ledfx-fx-party--panel"]["layers"]
    assert plasma[0]["type"] == "plasma" and plasma[0]["palette_ref"] == "ledfx-gradient-rainbowish"
    assert plasma[0]["transform"]["mirror"] == "x" and plasma[0]["transform"]["flip_x"] is True
    gradient = fxs["ledfx-fx-chill--strip"]["layers"]
    assert [layer["type"] for layer in gradient] == ["solid", "palette_cycle"] and gradient[0]["params"]["color"] == "#080808"
    assert gradient[1]["palette_ref"] == "ledfx-gradient-sunrise" and gradient[1]["blend_mode"] == "add"
    assert "blur 3 dropped" in fxs["ledfx-fx-party--strip"]["description"]
    notes = {n["id"]: n for n in plan["effect_notes"]}
    strip_notes = notes["ledfx-fx-party--strip"]
    assert any("mixing_mode" in n for n in strip_notes["notes"]) and "mixing_mode" not in strip_notes["ignored"]
    assert "scene_image" not in json.dumps(plan["effects"])  # scene-level keys are not effect settings
    for e in plan["effects"]:
        Effect.model_validate(e)
        fx.validate_effect(e)  # every imported effect is a valid ChromaFlow effect
    # presets: user + builtin, named predictably
    assert "ledfx-user-preset-energy-punchy" in fxs and "ledfx-builtin-preset-rainbow-reset" in fxs
    assert fxs["ledfx-user-preset-energy-punchy"]["layers"][0]["palette_ref"] == "ocean"
    assert any(s["id"] == "user_presets.gifplayer.anim" for s in plan["skipped"])


def test_playlists_translate_items_durations_and_report_dropped(store):
    plan = ledfx.import_ledfx(store, ledfx_config(), dry_run=True)
    pls = planned(plan, "playlists")
    assert set(pls) == {"ledfx-playlist-evening", "ledfx-playlist-plain"}
    items = pls["ledfx-playlist-evening"]["items"]
    assert [(i["scene_id"], i["duration_s"]) for i in items] == [("ledfx-scene-party", 30.0), ("ledfx-scene-chill", 20.0)]
    assert pls["ledfx-playlist-evening"]["loop"] is True
    assert [i["scene_id"] for i in pls["ledfx-playlist-plain"]["items"]] == ["ledfx-scene-chill", "ledfx-scene-dark"]
    assert any("'missing' was not imported" in w for w in plan["warnings"])
    assert any(u["id"] == "hollow" and "none of its scenes" in u["reason"] for u in plan["unsupported"])
    rep = {r["name"]: r for r in plan["playlist_report"]}
    assert rep["Evening Loop"]["items"] == 2 and rep["Only ignored"]["status"] == "unsupported"


def test_scenes_and_playlists_accept_list_formats_and_clamp(store):
    cfg = {
        "devices": [{"id": "d1", "type": "ddp", "config": {"name": "D1", "ip_address": "10.1.1.1", "pixel_count": 30}}],
        "virtuals": [{"id": "v1", "config": {"name": "V1"}, "segments": [["d1", 0, 29, False]]}],
        "scenes": [
            {"id": "s1", "name": "List scene", "virtuals": {"v1": {"type": "singleColor", "config": {"color": "#00ff80"}}}},
            {"id": "s2", "name": "Effect obj", "virtuals": [
                {"virtual_id": "v1", "effect": {"type": "bar", "config": {}}, "action": "activate"}]},
        ],
        "playlists": [{"id": "p1", "name": "Quick", "items": ["s1", {"scene": "s2", "duration": 0.01}]}],
    }
    plan = ledfx.import_ledfx(store, cfg, dry_run=True)
    assert set(planned(plan, "scenes")) == {"ledfx-scene-s1", "ledfx-scene-s2"}
    assert planned(plan, "effects")["ledfx-fx-s1--v1"]["layers"][0]["params"] == {"color": "#00ff80"}
    items = plan["playlists"][0]["items"]
    assert items[0]["duration_s"] == 10.0 and items[1]["duration_s"] == 0.1  # default / clamped
    assert any("clamped" in w for w in plan["warnings"])


# --------------------------------------------------------------------------- apply, idempotency, safety


def test_apply_writes_everything_inactive_without_changing_engine_state(store):
    eng = Engine(store, send_enabled=False)
    eng.tick()
    state_before = (eng.state()["active_scene_id"], eng.state()["playing"], eng.state()["active_devices"])
    plan = ledfx.import_ledfx(store, ledfx_config(), dry_run=False, confirm=True)
    assert plan["applied"] is True
    ac = plan["applied_counts"]
    assert ac["scenes"] == 3 and ac["palettes"] == 4 and ac["playlists"] == 2 and ac["groups"] == 2 and ac["settings"] == 1
    eng.tick()
    assert (eng.state()["active_scene_id"], eng.state()["playing"], eng.state()["active_devices"]) == state_before
    assert all(d["output_enabled"] is False for d in store.list_entities("devices"))
    assert store.get_settings()["autoplay_scene_id"] is None and store.list_entities("schedules") == []
    # the imported scene can be previewed (inactive) once its fixtures are placed
    store.put("spaces", {"id": "room", "name": "Room"})
    for i, f in enumerate(store.list_entities("fixtures")):
        store.put("placements", {"id": f"pl{i}", "fixture_id": f["id"], "space_id": "room", "position": [1, 1, 1 + i],
                                 "geometry": {"type": "strip", "length": 1.0}})
    colors = eng.compositor.render_scene(store.get("scenes", "ledfx-scene-chill"), 0.0)
    assert colors and all(c.max() > 0 for c in colors.values())
    assert eng.state()["active_scene_id"] is None  # rendering for preview does not activate anything


def test_audio_import_is_safe_subset_and_never_enables_capture(store):
    ledfx.import_ledfx(store, ledfx_config(), dry_run=False, confirm=True)
    audio = store.get_settings()["audio"]
    assert audio["enabled"] is False and audio["source"] == "device" and audio["device"] == "3"
    assert (audio["gain"], audio["sensitivity"], audio["beat_sensitivity"]) == (2.0, 0.6, 0.4)
    # a user who has audio running is not disturbed: settings left alone and reported
    store.set_settings({"audio": {**audio, "enabled": True, "source": "synthetic", "device": None, "gain": 1.0}})
    cfg = ledfx_config()
    plan = ledfx.import_ledfx(store, cfg, dry_run=False, confirm=True, overwrite=True)
    assert plan["audio"]["status"] == "skipped" and "currently enabled" in "\n".join(plan["warnings"])
    now = store.get_settings()["audio"]
    assert now["enabled"] is True and now["source"] == "synthetic" and now["gain"] == 1.0
    # a config with no audio section changes no settings
    cfg2 = {k: v for k, v in cfg.items() if k != "audio"}
    assert ledfx.import_ledfx(store, cfg2, dry_run=True)["audio"] is None
    # invalid values are rejected rather than clamped silently
    bad = ledfx.import_ledfx(store, {"audio": {"gain": 99.0}}, dry_run=True)
    assert bad["audio"]["status"] == "invalid" and bad["counts"]["audio"] == 0
    # captures stay off by default: import never turns a disabled configuration on
    fresh = Store(store.db_path.parent / "fresh.db")
    try:
        ledfx.import_ledfx(fresh, {"audio": {"source": "synthetic", "enabled": True}}, dry_run=False, confirm=True)
        assert fresh.get_settings()["audio"]["enabled"] is False
    finally:
        fresh.close()


def test_repeat_import_is_idempotent_and_reports_unchanged(store):
    cfg = ledfx_config()
    first = ledfx.import_ledfx(store, cfg, dry_run=False, confirm=True)
    snap = store.snapshot()
    settings = store.get_settings()
    again = ledfx.import_ledfx(store, cfg, dry_run=False, confirm=True)
    assert again["applied"] is True and again["applied_counts"] == {}
    assert store.snapshot() == snap and store.get_settings() == settings  # nothing duplicated or rewritten
    c = again["counts"]
    assert (c["devices"], c["fixtures"], c["groups"], c["palettes"], c["effects"], c["scenes"], c["playlists"],
            c["audio"], c["updated"]) == (0,) * 9
    assert c["unchanged"] >= 17 and set(again["unchanged"]) >= {"devices", "fixtures", "groups", "palettes",
                                                                  "effects", "scenes", "playlists", "settings"}
    assert first["counts"]["scenes"] == 3
    assert not any("renamed" in w or "already used" in w for w in again["warnings"])  # no endpoint-conflict noise


def test_local_edits_are_kept_unless_overwrite_and_unrelated_entities_never_touched(store):
    cfg = ledfx_config()
    ledfx.import_ledfx(store, cfg, dry_run=False, confirm=True)
    mine = store.put("effects", {"id": "my-own", "name": "Mine", "layers": [{"type": "solid", "params": {}}]})
    mine_scene = store.put("scenes", {"id": "my-scene", "name": "Mine", "assignments": []})
    store.put("scenes", {**store.get("scenes", "ledfx-scene-chill"), "name": "Chill (renamed by me)"})
    store.put("palettes", {**store.get("palettes", "ledfx-gradient-sunrise"), "colors": ["#000000", "#ffffff"],
                                "positions": None})
    keep = ledfx.import_ledfx(store, cfg, dry_run=False, confirm=True)
    assert keep["counts"]["updated"] == 0 and keep["applied_counts"] == {}
    kinds = {s["kind"] for s in keep["skipped"] if "kind" in s}
    assert {"scenes", "palettes"} <= kinds
    assert store.get("scenes", "ledfx-scene-chill")["name"] == "Chill (renamed by me)"
    assert any("overwrite" in w for w in keep["warnings"])
    over = ledfx.import_ledfx(store, cfg, dry_run=False, confirm=True, overwrite=True)
    assert over["counts"]["updated"] == 2 and set(over["updates"]) == {"scenes", "palettes"}
    assert store.get("scenes", "ledfx-scene-chill")["name"] == "Chill"
    assert store.get("palettes", "ledfx-gradient-sunrise")["colors"][0] == "#ff4500"
    assert store.get("effects", "my-own") == mine and store.get("scenes", "my-scene") == mine_scene


def test_changed_ledfx_config_updates_only_with_overwrite(store):
    cfg = ledfx_config()
    ledfx.import_ledfx(store, cfg, dry_run=False, confirm=True)
    cfg2 = copy.deepcopy(cfg)
    cfg2["scenes"]["chill"]["virtuals"]["strip"]["config"]["gradient"] = "Rainbowish"
    cfg2["scenes"]["new"] = {"name": "Brand new", "virtuals": {"panel": {"type": "noise2d", "config": {}}}}
    plan = ledfx.import_ledfx(store, cfg2, dry_run=True)
    assert "ledfx-scene-new" in planned(plan, "scenes") and "ledfx-fx-new--panel" in planned(plan, "effects")
    assert any(s.get("kind") == "effects" for s in plan["skipped"])
    applied = ledfx.import_ledfx(store, cfg2, dry_run=False, confirm=True, overwrite=True)
    assert applied["applied_counts"]["scenes"] == 1
    assert store.get("effects", "ledfx-fx-chill--strip")["layers"][-1]["palette_ref"] == "ledfx-gradient-rainbowish"


def test_importer_does_not_touch_existing_unrelated_ids_with_same_slug(store):
    store.put("palettes", {"id": "warm", "name": "My warm", "colors": ["#123456"]})  # not in the ledfx- namespace
    store.put("groups", {"id": "strip", "name": "Mine", "members": []})
    plan = ledfx.import_ledfx(store, ledfx_config(), dry_run=False, confirm=True)
    assert store.get("palettes", "warm")["name"] == "My warm" and store.get("groups", "strip")["name"] == "Mine"
    assert plan["counts"]["palettes"] == 4


def test_apply_is_all_or_nothing_and_blocks_invalid_plans(store, monkeypatch):
    before, settings = store.snapshot(), store.get_settings()
    real = Store._persist_entity
    calls = {"n": 0}

    def flaky(self, kind, entity):
        calls["n"] += 1
        if kind == "playlists":
            raise sqlite3.OperationalError("disk full")
        return real(self, kind, entity)

    monkeypatch.setattr(Store, "_persist_entity", flaky)
    with pytest.raises(sqlite3.OperationalError):
        ledfx.import_ledfx(store, ledfx_config(), dry_run=False, confirm=True)
    assert calls["n"] > 3  # devices/scenes were being written when it failed
    assert store.snapshot() == before and store.get_settings() == settings  # entities *and* audio rolled back
    monkeypatch.setattr(Store, "_persist_entity", real)
    # an endpoint already owned by a different device is skipped, not merged or overwritten
    store.put("devices", {"id": "ledfx-strip", "name": "Squatter", "protocol": "ddp", "host": "10.0.0.20",
                          "port": 4048, "pixel_count": 5})
    plan = ledfx.import_ledfx(store, ledfx_config(), dry_run=True)
    assert any(s["id"] == "strip" for s in plan["skipped"]) and plan["applicable"] is True
    assert store.get("devices", "ledfx-strip")["name"] == "Squatter"
    # a plan that fails the store's graph validation is reported, and refuses to apply
    def broken(_store, _plan):
        raise ValidationError("fixture patch overlaps")

    monkeypatch.setattr(ledfx, "_check_graph", broken)
    bad = ledfx.import_ledfx(store, ledfx_config(), dry_run=True)
    assert bad["applicable"] is False and bad["errors"] == ["fixture patch overlaps"]
    snap = store.snapshot()
    with pytest.raises(ValidationError, match="cannot be applied"):
        ledfx.import_ledfx(store, ledfx_config(), dry_run=False, confirm=True)
    assert store.snapshot() == snap
    with pytest.raises(ValidationError, match="confirm"):
        ledfx.import_ledfx(store, ledfx_config(), dry_run=False, confirm=False)


def test_settings_patch_rolls_back_with_entities_in_one_transaction(store):
    before = store.get_settings()
    with pytest.raises(ValidationError):
        store.put_many([("palettes", {"id": "p", "name": "p", "colors": ["#ffffff"]})],
                       settings_patch={"audio": {"gain": 99.0}})
    assert store.get_settings() == before and "p" not in store.view()["palettes"]
    with pytest.raises(ValidationError):  # graph failure after settings were staged
        store.put_many([("effects", {"id": "bad", "name": "bad", "layers": [{"type": "gradient", "palette_ref": "nope"}]})],
                       settings_patch={"audio": {"gain": 2.0}})
    assert store.get_settings() == before


def test_import_survives_old_stores_and_exports_roundtrip(store, tmp_path):
    ledfx.import_ledfx(store, ledfx_config(), dry_run=False, confirm=True)
    export = store.export_config()
    other = Store(tmp_path / "other.db")
    try:
        rep = other.import_config(export, dry_run=False)
        assert rep["counts"]["scenes"] == 3 and rep["counts"]["palettes"] == 4
        assert ledfx.import_ledfx(other, ledfx_config(), dry_run=True)["counts"]["unchanged"] >= 17
    finally:
        other.close()


# --------------------------------------------------------------------------- mapping table


@pytest.mark.parametrize("ledfx_type", [
    "singleColor", "gradient", "rainbow", "fade", "melt", "twirl", "scroll", "wobble", "bounce", "crawler", "strobe",
    "sparkle", "twinkle", "energy", "power", "spectrum", "equalizer", "equalizer2d", "magnitude", "multiBar", "bar",
    "concentric", "digitalrain2d", "flame2d", "noise2d", "plasma2d", "number", "filter", "bleep", "keybeat2d", "blocks",
    "real_strobe", "wavelength", "pitchSpectrum", "waterfall2d", "soap", "lavalamp", "rain", "bands",
])
def test_every_mapped_ledfx_type_yields_a_valid_chromaflow_effect(ledfx_type):
    res = PaletteResolver(gradient_ids={"mine": "ledfx-gradient-mine"})
    for cfg in ({}, {"gradient": RAINBOW_CSS, "speed": 99.0, "sensitivity": 5.0, "brightness": 0.5, "mirror": True,
                     "background_color": "#202020", "background_brightness": 0.5, "blur": 2.0, "weird": 1},
                {"gradient": "mine", "color": "orange", "frequency": 50, "density": 9999, "count": -3}):
        m = map_effect(ledfx_type, cfg, res)
        effect = {"name": "t", "layers": m.layers}
        Effect.model_validate(effect)
        fx.validate_effect(effect, custom_palettes={"ledfx-gradient-mine"})
        assert m.generators and 0.0 <= m.brightness <= 1.0
    assert normalize_type("multiBar") == normalize_type("multi_bar") == "multibar"


def test_unmapped_types_raise_with_reason_and_clamping_is_reported():
    res = PaletteResolver()
    for t, needle in (("gifplayer", "no image reference"), ("imagePlayer", "no image reference"), ("sentry", "simulation"),
                      ("webcam", "no ChromaFlow equivalent"), ("blender", "composite"),
                      ("totallyNew", "no ChromaFlow equivalent"), ("", "missing")):
        with pytest.raises(Unmapped, match=needle):
            map_effect(t, {}, res)
    m = map_effect("rainbow", {"speed": 1000.0, "frequency": 99.0, "unknown_key": 1, "blur": 4}, res)
    assert m.layers[0]["params"]["span"] == 4.0 and "unknown_key" in m.ignored
    assert any("clamped" in n for n in m.notes) or any("blur" in n for n in m.notes)
    assert any("approximated" in n for n in m.notes)


def test_builtin_ledfx_gradients_and_colours_resolve_with_notes():
    res = PaletteResolver(color_ids={"warm": "ledfx-color-warm"})
    assert res.gradient("Ocean").ref == "ocean" and "approximated" in res.gradient("Ocean").note
    assert res.gradient("Viridis").stops[0]["color"] == "#440154"
    assert res.gradient("warm").ref == "ledfx-color-warm"
    assert res.gradient("#ff00ff").stops[0]["color"] == "#ff00ff"
    assert res.gradient("no such gradient").note.startswith("unknown gradient")
    assert res.gradient("linear-gradient(red 5px, blue)").note.startswith("gradient could not be parsed")
    assert res.gradient(None) is None and res.gradient("   ") is None


# --------------------------------------------------------------------------- REST + CLI consistency


def test_rest_and_cli_produce_the_same_report_and_effects(store, tmp_path, capsys):
    cfg = ledfx_config()
    app = create_app(store=store, engine=Engine(store, send_enabled=False), start_loop=False, start_mqtt=False)
    with TestClient(app) as c:
        dry = c.post("/api/integrations/ledfx/import", json={"config": cfg}).json()  # dry_run defaults to true
        assert dry["dry_run"] is True and store.list_entities("scenes") == []
        assert c.post("/api/integrations/ledfx/import",
                      json={"config": cfg, "dry_run": False}).status_code == 400  # needs confirm
        r = c.post("/api/integrations/ledfx/import", json={"config": cfg, "dry_run": False, "confirm": True})
        assert r.status_code == 200 and r.json()["applied_counts"]["scenes"] == 3
        assert len(c.get("/api/scenes").json()) == 3 and len(c.get("/api/palettes").json()) == 4
        again = c.post("/api/integrations/ledfx/import", json={"config": cfg, "dry_run": False, "confirm": True}).json()
        assert again["applied_counts"] == {} and again["counts"]["unchanged"] > 0
        assert c.get("/api/engine/state").json()["active_scene_id"] is None
        cat = c.get("/api/catalog").json()["palettes"]
        assert {"ledfx-gradient-sunrise", "ledfx-color-warm"} <= {p["id"] for p in cat if not p["builtin"]}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    data_dir = tmp_path / "cli-data"
    assert cli_main(["import-ledfx", str(path), "--data-dir", str(data_dir)]) == 0
    cli_dry = json.loads(capsys.readouterr().out)
    assert cli_dry["dry_run"] is True and cli_dry["counts"] == dry["counts"]
    assert cli_main(["import-ledfx", str(path), "--data-dir", str(data_dir), "--apply"]) == 0
    cli_applied = json.loads(capsys.readouterr().out)
    assert cli_applied["applied"] is True and cli_applied["applied_counts"]["scenes"] == 3
    cli_store = Store(data_dir / "chromaflow.db")
    try:
        assert set(cli_store.view()["scenes"]) == set(store.view()["scenes"])
        assert cli_store.get("effects", "ledfx-fx-party--strip") == store.get("effects", "ledfx-fx-party--strip")
        assert cli_store.get_settings()["audio"]["enabled"] is False
    finally:
        cli_store.close()
    assert cli_main(["import-ledfx", str(path), "--data-dir", str(data_dir), "--apply"]) == 0
    assert json.loads(capsys.readouterr().out)["applied_counts"] == {}  # repeat CLI import is a no-op
