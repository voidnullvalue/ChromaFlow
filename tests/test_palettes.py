"""Custom palettes: model validation, storage, rendering through palette_ref, REST API, export/import."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chromaflow import effects as fx
from chromaflow.api import create_app
from chromaflow.engine import Engine
from chromaflow.ledfx_effects import parse_color, parse_css_gradient
from chromaflow.models import Effect, Palette, ValidationError, palette_stops, validate_model
from chromaflow.storage import Conflict, Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "pal.db")
    yield s
    s.close()


@pytest.fixture
def client(store):
    app = create_app(store=store, engine=Engine(store, send_enabled=False), start_loop=False, start_mqtt=False)
    with TestClient(app) as c:
        yield c


def _room(store):
    store.put("devices", {"id": "d1", "name": "D", "protocol": "ddp", "host": "127.0.0.1", "pixel_count": 4})
    store.put("fixtures", {"id": "f1", "name": "S", "device_id": "d1", "pixel_count": 4})
    store.put("spaces", {"id": "room", "name": "Room"})
    store.put("placements", {"id": "p1", "fixture_id": "f1", "space_id": "room", "position": [1, 1, 1],
                             "geometry": {"type": "strip", "length": 2}})
    store.put("groups", {"id": "g1", "name": "All", "members": [{"fixture_id": "f1"}]})


def _effect(ref=None, **kw):
    layer = {"type": "gradient", "params": {"axis": "x"}}
    if ref:
        layer["palette_ref"] = ref
    layer.update(kw)
    return {"name": "uses palette", "layers": [layer]}


# --------------------------------------------------------------------------- model


def test_palette_model_validation_and_stops():
    p = Palette.model_validate({"name": "Warm", "colors": ["#FF0000", "#00ff00", "#0000FF"]})
    assert p.colors == ["#ff0000", "#00ff00", "#0000ff"] and p.version == 1
    assert [s["pos"] for s in p.stops()] == [0.0, 0.5, 1.0]
    assert palette_stops({"colors": ["#123456"]}) == [{"pos": 0.0, "color": "#123456"}, {"pos": 1.0, "color": "#123456"}]
    for bad in ({"name": "x", "colors": []}, {"name": "x", "colors": ["red"]}, {"name": "x", "colors": ["#12345"]},
                {"name": "", "colors": ["#ffffff"]}, {"name": "x", "colors": ["#ffffff"] * 65},
                {"name": "x", "colors": ["#ffffff", "#000000"], "positions": [0.0]},
                {"name": "x", "colors": ["#ffffff", "#000000"], "positions": [0.8, 0.2]},
                {"name": "x", "colors": ["#ffffff", "#000000"], "positions": [0.0, 1.5]},
                {"name": "x", "colors": ["#ffffff"], "extra": 1}):
        with pytest.raises(ValidationError):
            validate_model("palettes", bad)
    doc = validate_model("palettes", {"name": "x", "colors": ["#ffffff", "#000000"], "positions": [0.0, 0.25]})
    assert doc["id"].startswith("palette-")
    assert [s["pos"] for s in palette_stops(doc)] == [0.0, 0.25]


def test_layer_rejects_palette_and_palette_ref_together():
    with pytest.raises(ValueError, match="either palette stops or palette_ref"):
        Effect.model_validate(_effect("ocean", palette=[{"pos": 0, "color": "#ffffff"}]))
    Effect.model_validate(_effect("ocean"))  # a built-in id is a valid reference


# --------------------------------------------------------------------------- storage + rendering


def test_effect_can_reference_builtin_and_custom_palettes_and_unknown_is_rejected(store):
    store.put("palettes", {"id": "mine", "name": "Mine", "colors": ["#ff0000", "#0000ff"]})
    store.put("effects", {"id": "e1", **_effect("mine")})
    store.put("effects", {"id": "e2", **_effect("ocean")})
    with pytest.raises(ValidationError, match="unknown palette"):
        store.put("effects", {"id": "e3", **_effect("nope")})
    with pytest.raises(ValidationError, match="reserved for a built-in"):
        store.put("palettes", {"id": "ocean", "name": "Shadow", "colors": ["#ffffff"]})
    # a failed write leaves nothing behind
    assert "e3" not in store.view()["effects"] and "ocean" not in store.view()["palettes"]


def test_delete_protection_and_update_reaches_effects(store):
    _room(store)
    store.put("palettes", {"id": "mine", "name": "Mine", "colors": ["#ff0000", "#0000ff"]})
    store.put("effects", {"id": "e1", **_effect("mine")})
    with pytest.raises(Conflict, match="effects/e1"):
        store.delete("palettes", "mine")
    coords = np.array([[0.0, 0.5, 0.5], [1.0, 0.5, 0.5]])
    palettes = fx.custom_palette_map(store.view()["palettes"])
    red_blue = fx.render_effect(store.get("effects", "e1"), coords, 0.0, palettes=palettes)
    assert red_blue[0, 0] > 0.9 and red_blue[1, 2] > 0.9
    store.put("palettes", {"id": "mine", "name": "Mine", "colors": ["#00ff00", "#ffffff"]})
    green = fx.render_effect(store.get("effects", "e1"), coords, 0.0,
                             palettes=fx.custom_palette_map(store.view()["palettes"]))
    assert green[0, 1] > 0.9 and green[0, 0] < 0.05  # editing the palette recolours every effect using it
    store.delete("effects", "e1")
    store.delete("palettes", "mine")


def test_unresolved_reference_falls_back_to_generator_default_without_crashing():
    eff = {"loop_duration": 10, "layers": [{"type": "gradient", "params": {}, "palette_ref": "gone"}]}
    coords = np.linspace(0, 1, 5)[:, None] * np.array([[1.0, 0.0, 0.0]])
    out = fx.render_effect(eff, coords, 0.0)
    ref = fx.render_effect({"loop_duration": 10, "layers": [{"type": "gradient", "params": {}}]}, coords, 0.0)
    assert np.array_equal(out, ref)


def test_compositor_renders_custom_palette_in_scene_and_preview(store):
    _room(store)
    store.put("palettes", {"id": "mine", "name": "Mine", "colors": ["#ff0000"]})
    store.put("effects", {"id": "e1", "name": "red", "layers": [{"type": "gradient", "palette_ref": "mine"}]})
    store.put("scenes", {"id": "s1", "name": "S", "assignments": [{"group_id": "g1", "effect_id": "e1"}]})
    eng = Engine(store, send_enabled=False)
    colors = eng.compositor.render_scene(store.get("scenes", "s1"), 0.0)["f1"]
    assert colors[:, 0].min() > 0.9 and colors[:, 1:].max() < 0.01
    iso = eng.compositor.render_effect_isolated(store.get("effects", "e1"), ["g1"], 0.0)
    assert iso["fixtures"]["f1"]  # preview path resolves the same palette


def test_old_layers_without_palette_ref_still_validate_and_render(store):
    legacy = {"id": "old", "name": "old", "layers": [{"type": "solid", "params": {"color": "#102030"}}]}
    doc = store.put("effects", legacy)
    assert doc["layers"][0]["palette_ref"] is None  # new optional field defaults in
    assert fx.render_effect(doc, np.zeros((2, 3)), 0.0).shape == (2, 3)


def test_palette_param_names_resolve_custom_palettes(monkeypatch):
    gen = fx.Generator("pal_probe", "p", "d", [fx.P_palette("pal", "Palette", "ocean")],
                       lambda ctx: np.tile(fx.sample_palette(ctx.palette, 0.0), (len(ctx.coords), 1)))
    monkeypatch.setitem(fx.GENERATORS, "pal_probe", gen)
    eff = {"loop_duration": 10, "layers": [{"type": "pal_probe", "params": {"pal": "mine"}}]}
    custom = fx.custom_palette_map([{"id": "mine", "colors": ["#ff0000", "#00ff00"]}])
    out = fx.render_effect(eff, np.zeros((1, 3)), 0.0, palettes=custom)
    assert out[0, 0] > 0.9
    fx.validate_effect(eff, custom_palettes=custom)
    with pytest.raises(ValidationError, match="unknown palette"):
        fx.validate_effect(eff, custom_palettes={})


# --------------------------------------------------------------------------- gradient parsing


def test_parse_css_gradient_stops_positions_and_errors():
    colors, pos = parse_css_gradient(
        "linear-gradient(90deg, rgb(255, 0, 0) 0%, rgba(0,255,0,0.5) 30%, #00f 100%)")
    assert colors == ["#ff0000", "#00ff00", "#0000ff"] and pos == [0.0, 0.3, 1.0]
    colors, pos = parse_css_gradient("linear-gradient(to right, red, #00ff00, blue)")
    assert colors == ["#ff0000", "#00ff00", "#0000ff"] and pos is None  # evenly spaced -> no positions
    colors, pos = parse_css_gradient("linear-gradient(red, yellow 20%, blue)")
    assert pos == [0.0, 0.2, 1.0]
    colors, pos = parse_css_gradient("linear-gradient(red 10%, blue 10%, green)")  # hard stop, auto last
    assert pos == [0.1, 0.1, 1.0]
    colors, pos = parse_css_gradient("#ff0000, #0000ff")  # bare list
    assert colors == ["#ff0000", "#0000ff"]
    colors, _ = parse_css_gradient("linear-gradient(hsl(120, 100%, 50%), hsl(240 100% 50%))")
    assert colors == ["#00ff00", "#0000ff"]
    for bad in ("", "linear-gradient()", "linear-gradient(90deg)", "linear-gradient(red 10px, blue)",
                "linear-gradient(red, notacolour)", "linear-gradient(" + ", ".join(["red"] * 70) + ")"):
        with pytest.raises(ValueError):
            parse_css_gradient(bad)
    assert parse_color("rgb(300, -5, 12.4)") == "#ff000c"
    assert parse_color("#abc") == "#aabbcc" and parse_color("#aabbccdd") == "#aabbcc"
    assert parse_color("lightblue") == "#0080ff" and parse_color("zzz") is None


# --------------------------------------------------------------------------- REST API


def test_palette_crud_catalog_and_effect_usage_over_rest(client, store):
    _room(store)
    r = client.post("/api/palettes", json={"id": "sunrise", "name": "Sunrise", "colors": ["#ff4500", "#ffd700"]})
    assert r.status_code == 200 and r.json()["version"] == 1
    assert client.post("/api/palettes", json={"name": "bad", "colors": ["red"]}).status_code == 400
    assert client.post("/api/palettes", json={"id": "fire", "name": "x", "colors": ["#ffffff"]}).status_code == 400
    cat = client.get("/api/catalog").json()
    by_id = {p["id"]: p for p in cat["palettes"]}
    assert by_id["fire"]["builtin"] is True
    assert by_id["sunrise"]["builtin"] is False and by_id["sunrise"]["stops"][0] == {"pos": 0.0, "color": "#ff4500"}
    assert "palettes" in cat["entity_kinds"]
    # preview and live render accept the reference; unknown references are rejected
    eff = {"name": "x", "layers": [{"type": "gradient", "palette_ref": "sunrise"}]}
    assert client.post("/api/effects", json=eff).status_code == 200
    r = client.post("/api/preview/effect", json={"effect": eff, "group_ids": ["g1"], "t": 1.0})
    assert r.status_code == 200 and r.json()["transmits"] is False
    bad = {"name": "x", "layers": [{"type": "gradient", "palette_ref": "missing"}]}
    assert client.post("/api/preview/effect", json={"effect": bad}).status_code == 400
    assert client.post("/api/effects", json=bad).status_code == 400
    # in use -> 409; after removing the effect it can go
    eid = [e for e in client.get("/api/effects").json() if e["name"] == "x"][0]["id"]
    assert client.delete("/api/palettes/sunrise").status_code == 409
    assert client.delete(f"/api/effects/{eid}").status_code == 200
    assert client.delete("/api/palettes/sunrise").status_code == 200


def test_from_gradient_endpoint_previews_then_saves(client, store):
    css = "linear-gradient(90deg, rgb(255, 0, 0) 0%, rgb(0, 0, 255) 25%, #00ff00 100%)"
    r = client.post("/api/palettes/from-gradient", json={"gradient": css, "name": "LedFx grad"})
    assert r.status_code == 200
    body = r.json()
    assert body["saved"] is False and body["palette"]["colors"] == ["#ff0000", "#0000ff", "#00ff00"]
    assert body["palette"]["positions"] == [0.0, 0.25, 1.0] and "id" not in body["palette"]
    assert client.get("/api/palettes").json() == []  # a preview stores nothing
    r = client.post("/api/palettes/from-gradient", json={"gradient": css, "name": "LedFx grad", "save": True})
    assert r.json()["saved"] is True and r.json()["palette"]["id"].startswith("palette-")
    assert len(client.get("/api/palettes").json()) == 1
    assert client.post("/api/palettes/from-gradient", json={"gradient": "linear-gradient(red 5px, blue)"}).status_code == 400


def test_palettes_survive_export_import_backup_and_old_exports_load(store, tmp_path):
    store.put("palettes", {"id": "mine", "name": "Mine", "colors": ["#ff0000", "#0000ff"], "positions": [0.0, 0.4]})
    store.put("effects", {"id": "e1", **_effect("mine")})
    export = store.export_config()
    assert set(export["entities"]["palettes"]) == {"mine"}
    other = Store(tmp_path / "other.db")
    try:
        rep = other.import_config(export, dry_run=False)
        assert rep["applied"] and rep["counts"]["palettes"] == 1
        assert other.get("palettes", "mine")["positions"] == [0.0, 0.4]
        # an export from before palettes existed has no such key and still imports
        legacy = {"format": "chromaflow-export", "version": 1,
                  "entities": {k: v for k, v in export["entities"].items() if k != "palettes" and k != "effects"}}
        rep = other.import_config(legacy, dry_run=False)
        assert rep["counts"]["palettes"] == 0
        # an export whose effect points at a palette missing from the export is rejected, not half-applied
        broken = {**export, "entities": {**export["entities"], "palettes": {}}}
        with pytest.raises(ValidationError, match="unknown palette"):
            other.import_config(broken, dry_run=True)
        name = store.backup()
        store.delete("effects", "e1")
        store.delete("palettes", "mine")
        store.restore(name)
        assert "mine" in store.view()["palettes"]
    finally:
        other.close()
