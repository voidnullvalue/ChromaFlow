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


# --------------------------------------------------------------------------- color science


def test_color_srgb_and_oklab_round_trip():
    from chromaflow import color as col

    lin = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.8, 0.2, 0.05], [0.1, 0.6, 0.9]])
    assert np.allclose(col.srgb_to_linear(col.linear_to_srgb(lin)), lin, atol=1e-6)
    lab = col.linear_to_oklab(lin)
    back = col.oklab_to_linear(lab)
    assert np.allclose(back, lin, atol=1e-6)
    lch = col.linear_to_oklch(lin)
    assert np.allclose(col.oklch_to_linear(lch), lin, atol=1e-6)
    # neutral stays neutral (C ~ 0)
    neutral = col.linear_to_oklab(np.array([[0.5, 0.5, 0.5]]))[0]
    assert abs(neutral[1]) < 1e-6 and abs(neutral[2]) < 1e-6


def test_palette_oklch_endpoints_and_saturated_midpoint():
    red_blue = [{"pos": 0.0, "color": "#ff0000"}, {"pos": 1.0, "color": "#0000ff"}]
    # exact stop colours are returned at stop positions
    assert np.allclose(fx.sample_palette(red_blue, 0.0), fx.hex_to_linear("#ff0000"))
    assert np.allclose(fx.sample_palette(red_blue, 1.0), fx.hex_to_linear("#0000ff"))
    # midpoint passes through a saturated purple/magenta, not a muddy dark gray
    mid = fx.sample_palette(red_blue, 0.5)
    srgb = fx.linear_to_srgb(mid)
    assert srgb[0] > 0.5 and srgb[2] > 0.5 and srgb[1] < 0.15
    from chromaflow import color as col
    lch = col.linear_to_oklch(mid)
    assert lch[1] > 0.2  # clearly chromatic
    # old linear-light midpoint was dark blue-purple (0.5, 0, 0.5); OKLCH stays brighter/more saturated
    lin_mid = np.array([0.5, 0.0, 0.5])
    assert lch[1] > col.linear_to_oklch(lin_mid)[1] - 1e-9


def test_palette_gray_endpoints_stay_neutral():
    # red -> gray -> blue: midpoints into grays have neutral endpoints and stay near-neutral where gray
    pal = [{"pos": 0.0, "color": "#ff0000"}, {"pos": 0.5, "color": "#808080"},
           {"pos": 1.0, "color": "#0000ff"}]
    # exact midpoint is the gray stop
    assert np.allclose(fx.sample_palette(pal, 0.5), fx.hex_to_linear("#808080"))
    # just either side of the gray stop the chroma is small (no arbitrary hue swing)
    for p in (0.45, 0.55):
        c = fx.sample_palette(pal, p)
        srgb = fx.linear_to_srgb(c)
        assert srgb.max() - srgb.min() < 0.35
    # pure grayscale palette stays neutral at every sample
    gray = [{"pos": 0.0, "color": "#000000"}, {"pos": 1.0, "color": "#ffffff"}]
    samples = fx.sample_palette(gray, np.linspace(0, 1, 9))
    assert np.allclose(samples[:, 0], samples[:, 1], atol=1e-6)
    assert np.allclose(samples[:, 1], samples[:, 2], atol=1e-6)


def test_palette_cyclic_seam_is_continuous():
    pal = [{"pos": 0.0, "color": "#ff0000"}, {"pos": 0.5, "color": "#00ff00"},
           {"pos": 1.0, "color": "#0000ff"}]
    before = fx.sample_palette_cyclic(pal, 0.999)
    after = fx.sample_palette_cyclic(pal, 0.001)
    wrap = fx.sample_palette_cyclic(pal, 0.0)
    assert np.allclose(fx.sample_palette_cyclic(pal, 0.0), fx.hex_to_linear("#ff0000"))
    # the wrap remains continuous (small jump across the seam)
    assert np.max(np.abs(before - after)) < 0.25
    assert np.max(np.abs(wrap - after)) < 0.1


def test_highlight_compression_preserves_hue_and_range():
    from chromaflow import effects as fx2
    knee = fx2.HIGHLIGHT_KNEE
    # values at or below the knee are untouched
    low = np.array([[0.0, 0.0, 0.0], [knee, knee * 0.5, 0.0]])
    assert np.allclose(fx2.compress_highlights(low), low)
    # no discontinuity at the knee
    eps = 1e-6
    c_lo = fx2.compress_highlights(np.array([[knee - eps, 0.0, 0.0]]))[0, 0]
    c_hi = fx2.compress_highlights(np.array([[knee + eps, 0.0, 0.0]]))[0, 0]
    assert abs(c_hi - c_lo) < 1e-4
    # monotonic, within [0, 1], finite
    xs = np.linspace(0.0, 1.0, 101)
    vals = fx2.compress_highlights(np.stack([xs, xs * 0.5, xs * 0.25], axis=1))
    assert np.all(np.isfinite(vals)) and vals.min() >= 0.0 and vals.max() <= 1.0
    assert np.all(np.diff(vals[:, 0]) >= -1e-9)
    # channel ratios are preserved (hue/saturation kept): a bright red stays red, not white
    bright = np.array([[1.0, 0.2, 0.1]])
    out = fx2.compress_highlights(bright)
    r = bright / bright.max()
    o = out / out.max()
    assert np.allclose(r, o, atol=1e-6)
    assert out[0, 0] > out[0, 1] > out[0, 2]
    # bright layers stay coloured instead of washing to white: a 3-layer additive render of red
    eff = {"loop_duration": 10, "layers": [
        {"type": "solid", "params": {"color": "#ff0000"}, "blend_mode": "add", "opacity": 1.0},
        {"type": "solid", "params": {"color": "#ff0000"}, "blend_mode": "add", "opacity": 1.0},
        {"type": "solid", "params": {"color": "#ff0000"}, "blend_mode": "add", "opacity": 1.0},
    ]}
    layer = fx.render_effect(eff, np.zeros((1, 3)), 0.0)[0]
    assert layer[0] > 0.8 and layer[1] < 0.05 and layer[2] < 0.05
