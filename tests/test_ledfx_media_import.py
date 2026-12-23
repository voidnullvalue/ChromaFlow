"""LedFx importer refresh: game_of_life, image/GIF media matching and the extra simple effect names."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from test_ledfx_content import ledfx_config, planned

from chromaflow import effects as fx
from chromaflow import ledfx
from chromaflow.api import create_app
from chromaflow.engine import Engine
from chromaflow.ledfx_effects import PaletteResolver, Unmapped, map_effect, resolve_media_asset
from chromaflow.models import Effect
from chromaflow.storage import Store

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "ledfx.db")
    yield s
    s.close()


def valid(mapped):
    effect = {"name": "t", "layers": mapped.layers}
    Effect.model_validate(effect)
    fx.validate_effect(effect, custom_palettes=set())


# --------------------------------------------------------------------------- game of life


def test_game_of_life_maps_common_keys():
    m = map_effect("game_of_life", {"rule": "B368/S245", "seed": 42, "density": 40, "wrap": False, "fps": 5,
                                    "gradient": "Ocean", "trail": 0.5, "brightness": 0.5, "unknown": 1}, PaletteResolver())
    valid(m)
    p = m.layers[0]["params"]
    assert m.layers[0]["type"] == "game_of_life"
    assert p["rule"] == "custom" and p["birth"] == "368" and p["survive"] == "245"
    assert p["seed"] == 42 and p["density"] == pytest.approx(0.4) and p["wrap"] is False
    assert p["step_seconds"] == pytest.approx(0.2) and p["trail"] == 0.5 and p["color_mode"] == "age"
    assert m.brightness == 0.5 and "unknown" in m.ignored
    assert any("Game of Life" in n for n in m.notes)


def test_game_of_life_named_rules_and_defaults_and_aliases():
    for name, rule in (("highlife", "highlife"), ("Day & Night", "day_night"), ("conway", "conway"), ("B2/S", "seeds"),
                       ("B36/S23", "highlife"), ("Maze", "maze")):
        m = map_effect("gameoflife2d", {"rule": name}, PaletteResolver())
        valid(m)
        assert m.layers[0]["params"]["rule"] == rule
    m = map_effect("life2d", {"rule": "nonsense"}, PaletteResolver())
    valid(m)
    assert any("not understood" in n for n in m.notes)
    valid(map_effect("game_of_life", {}, PaletteResolver()))
    m = map_effect("game_of_life", {"speed": 2.0, "random_seed": 123456, "initial_density": 0.2}, PaletteResolver())
    assert m.layers[0]["params"]["step_seconds"] == pytest.approx(0.175)
    assert m.layers[0]["params"]["seed"] == 123456 % 10000


# --------------------------------------------------------------------------- media matching


@pytest.mark.parametrize("ref, expect", [
    ("builtin:neon-sign", "builtin:neon-sign"),
    ("neon-sign.png", "builtin:neon-sign"),
    ("/home/me/.ledfx/assets/Neon_Sign.GIF", "builtin:neon-sign"),
    ("https://example.com/img/pixel sprites.gif?x=1#frag", "builtin:pixel-sprites"),
    ("C:\\pics\\color_bars.png", "builtin:color-bars"),
    ("plasma-loop", "builtin:plasma-loop"),
])
def test_builtin_asset_matching(ref, expect):
    assert resolve_media_asset(ref, [])[0] == expect


def test_uploaded_asset_matching_is_case_insensitive_and_sanitised():
    assert resolve_media_asset("/x/Fireplace.GIF", ["fireplace.gif", "other.png"]) == ("fireplace.gif", "uploaded media asset")
    assert resolve_media_asset("my fire.gif", ["my fire.gif"])[0] == "my fire.gif"
    assert resolve_media_asset("../../etc/passwd", ["passwd.png"]) is None
    assert resolve_media_asset("nothing.gif", ["fireplace.gif"]) is None
    assert resolve_media_asset("", []) is None and resolve_media_asset(None, []) is None


def test_gifplayer_and_imagespin_map_to_image_layers():
    m = map_effect("gifplayer", {"image_location": "/a/b/Neon-Sign.gif", "resize_method": "Fit", "ping_pong": True,
                                 "gif_fps": 20, "bg_color": "#112233", "mirror": True}, PaletteResolver())
    valid(m)
    p = m.layers[0]["params"]
    assert m.layers[0]["type"] == "image" and p["asset"] == "builtin:neon-sign" and p["fit"] == "fit"
    assert p["background"] == "#112233" and m.layers[0]["transform"]["mirror"] == "x"
    assert any("ping_pong" in n for n in m.notes) and any("matched built-in" in n for n in m.notes)
    assert m.ignored == []
    m = map_effect("imagespin", {"image_source": "wall.png", "speed": 3}, PaletteResolver(), media=["Wall.PNG"])
    valid(m)
    assert m.layers[0]["params"]["asset"] == "Wall.PNG" and m.layers[0]["params"]["fit"] == "fill"
    assert any("spin" in n for n in m.notes)


def test_unmatched_media_is_reported_skipped_with_a_clear_reason():
    for t, cfg, needle in (
        ("gifplayer", {"image_location": "https://x/y/cat.gif"}, "matches no ChromaFlow media asset"),
        ("imagespin", {"image_source": "dog.png"}, "upload the file in Media"),
        ("gifplayer", {}, "no image reference"),
    ):
        with pytest.raises(Unmapped, match=needle):
            map_effect(t, cfg, PaletteResolver(), media=["other.png"])
    with pytest.raises(Unmapped, match="cat.gif"):
        map_effect("gifplayer", {"image_location": "cat.gif"}, PaletteResolver())


# --------------------------------------------------------------------------- full import


def config_with_media():
    cfg = ledfx_config()
    cfg["scenes"]["media"] = {"name": "Pictures", "virtuals": {
        "strip": {"type": "gifplayer", "action": "activate", "config": {"image_location": "plasma_loop.gif"}},
        "panel": {"type": "game_of_life", "action": "activate", "config": {"rule": "highlife", "seed": 3}},
    }}
    cfg["scenes"]["missing"] = {"name": "Cat", "virtuals": {
        "strip": {"type": "imagespin", "action": "activate", "config": {"image_source": "cat.png"}},
        "panel": {"type": "rainbow", "action": "activate", "config": {}},
    }}
    cfg["user_presets"]["gifplayer"] = {"nice": {"name": "Nice", "config": {"image_location": "color-bars.png"}}}
    return cfg


def test_import_maps_builtin_game_of_life_and_reports_unmatched(store):
    plan = ledfx.import_ledfx(store, config_with_media(), dry_run=True, media_names=[])
    effects = planned(plan, "effects")
    media_fx = effects["ledfx-fx-media--strip"]
    assert media_fx["layers"][0]["type"] == "image" and media_fx["layers"][0]["params"]["asset"] == "builtin:plasma-loop"
    assert effects["ledfx-fx-media--panel"]["layers"][0]["type"] == "game_of_life"
    assert "ledfx-fx-missing--strip" not in effects and "ledfx-fx-missing--panel" in effects
    reasons = [u["reason"] for u in plan["unsupported"] if u["id"] == "missing:strip"]
    assert reasons and "cat.png" in reasons[0] and "matches no ChromaFlow media asset" in reasons[0]
    assert any("cat.png" in w for w in plan["warnings"])
    preset = effects["ledfx-user-preset-gifplayer-nice"]
    assert preset["layers"][0]["params"]["asset"] == "builtin:color-bars"
    # the pre-existing x.gif scene assignment is still skipped, now with the new reason
    assert any("x.gif" in u["reason"] for u in plan["unsupported"])


def test_import_matches_an_uploaded_asset(store):
    cfg = config_with_media()
    plan = ledfx.import_ledfx(store, cfg, dry_run=True, media_names=["Cat.PNG"])
    effects = planned(plan, "effects")
    assert effects["ledfx-fx-missing--strip"]["layers"][0]["params"]["asset"] == "Cat.PNG"


@pytest.mark.skipif(Image is None, reason="Pillow not installed")
def test_api_import_sees_assets_uploaded_through_the_media_api(store):
    app = create_app(store=store, engine=Engine(store, send_enabled=False), start_loop=False, start_mqtt=False)
    buf = io.BytesIO()
    Image.new("RGB", (2, 2), (255, 0, 0)).save(buf, "PNG")
    with TestClient(app) as c:
        assert c.put("/api/media/cat.png", content=buf.getvalue(), headers={"content-type": "image/png"}).status_code == 200
        r = c.post("/api/integrations/ledfx/import", json={"config": config_with_media(), "dry_run": True})
        assert r.status_code == 200
        effects = planned(r.json(), "effects")
        assert effects["ledfx-fx-missing--strip"]["layers"][0]["params"]["asset"] == "cat.png"
        r = c.post("/api/integrations/ledfx/import", json={"config": config_with_media(), "dry_run": False, "confirm": True,
                                                           "overwrite": False})
        assert r.status_code == 200 and r.json()["applied"]
        assert c.get("/api/effects/ledfx-fx-missing--strip").json()["layers"][0]["params"]["asset"] == "cat.png"


# --------------------------------------------------------------------------- extra simple effect names


@pytest.mark.parametrize("ledfx_type, generator", [
    ("scan", "wipe"), ("marching", "scroll"), ("radial", "radial_pulse"), ("pulse", "pulse"),
    ("bandsMatrix", "spectrum_bars"), ("audiobar", "bar"), ("noise", "noise"), ("plasma", "plasma"),
    ("fire", "fire"), ("raindrop", "rain"),
])
def test_extra_effect_names_map_and_validate(ledfx_type, generator):
    for cfg in ({}, {"speed": 99, "gradient": "Ocean", "count": -3, "sensitivity": 9, "width": 99}):
        m = map_effect(ledfx_type, cfg, PaletteResolver())
        valid(m)
        assert m.generators == [generator]


def test_unknown_image_like_types_still_report_no_equivalent():
    for t in ("webcam", "videoplayer", "screencapture"):
        with pytest.raises(Unmapped, match="no ChromaFlow equivalent"):
            map_effect(t, {}, PaletteResolver())
