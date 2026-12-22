from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chromaflow import effects as fx
from chromaflow import geometry as geo
from chromaflow.api import create_app
from chromaflow.compositor import Compositor
from chromaflow.engine import Engine, EngineError
from chromaflow.models import ValidationError
from chromaflow.storage import Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db")
    yield s
    s.close()


def add_gradient(store, eid="grad", mode="world"):
    return store.put("effects", {
        "id": eid, "name": eid, "coordinate_mode": mode, "loop_duration": 10,
        "layers": [{"type": "gradient", "params": {"axis": "x"}}],
    })


def test_polygon_room_footprint_validation_and_geometry(store):
    space = store.put("spaces", {
        "id": "l-room", "name": "L Room", "width": 5, "height": 2.7, "depth": 4,
        "origin": [10, 0, 2], "yaw": 90,
        "shape": "polygon",
        "footprint": [[0, 0], [5, 0], [5, 2], [2, 2], [2, 4], [0, 4]],
    })
    assert space["shape"] == "polygon" and len(space["footprint"]) == 6
    outline = geo.space_outline_world(space)
    assert outline.shape == (6, 3)
    assert np.allclose(outline[:, 1], 0.0)
    corners = geo.space_room_corners(space)
    assert corners.shape == (12, 3)
    lo, hi = geo.space_world_bounds(space)
    # yaw=90 maps local x -> world +z (negated) and local z -> world +x; origin (10,0,2)
    assert np.allclose(lo, [10, 0, 2 - 5], atol=1e-6)
    assert np.allclose(hi, [10 + 4, 2.7, 2], atol=1e-6)

    # invalid: self-intersecting bow-tie
    with pytest.raises(ValidationError):
        store.put("spaces", {"id": "bad1", "name": "Bow", "width": 4, "height": 3, "depth": 4,
                             "shape": "polygon", "footprint": [[0, 0], [4, 4], [4, 0], [0, 4]]})
    # invalid: outside width/depth box
    with pytest.raises(ValidationError):
        store.put("spaces", {"id": "bad2", "name": "Out", "width": 4, "height": 3, "depth": 4,
                             "shape": "polygon", "footprint": [[0, 0], [5, 0], [0, 4]]})
    # invalid: polygon without footprint / zero area
    with pytest.raises(ValidationError):
        store.put("spaces", {"id": "bad3", "name": "Empty", "width": 4, "height": 3, "depth": 4,
                             "shape": "polygon", "footprint": []})
    with pytest.raises(ValidationError):
        store.put("spaces", {"id": "bad4", "name": "Line", "width": 4, "height": 3, "depth": 4,
                             "shape": "polygon", "footprint": [[0, 0], [1, 0], [2, 0]]})


def test_multiple_rooms_world_bounds_and_world_coordinate_continuity(store):
    store.put("spaces", {"id": "a", "name": "Room A", "width": 4, "height": 3, "depth": 4})
    store.put("spaces", {"id": "b", "name": "Room B", "width": 4, "height": 3, "depth": 4,
                         "origin": [6, 0, 0]})
    bounds = geo.world_bounds(store.view()["spaces"])
    assert bounds is not None
    assert np.allclose(bounds[0], [0, 0, 0]) and np.allclose(bounds[1], [10, 3, 4])

    for did, host, port in (("d1", "127.0.0.1", 1), ("d2", "127.0.0.1", 2)):
        store.put("devices", {"id": did, "name": did, "protocol": "ddp", "host": host,
                              "port": port, "pixel_count": 2})
    store.put("fixtures", {"id": "fa", "name": "a", "device_id": "d1", "profile": "pixel-rgb", "pixel_count": 2})
    store.put("fixtures", {"id": "fb", "name": "b", "device_id": "d2", "profile": "pixel-rgb", "pixel_count": 2})
    store.put("placements", {"id": "pa", "fixture_id": "fa", "space_id": "a",
                             "position": [2, 1.5, 2], "geometry": {"type": "strip", "length": 1.0}})
    store.put("placements", {"id": "pb", "fixture_id": "fb", "space_id": "b",
                             "position": [2, 1.5, 2], "geometry": {"type": "strip", "length": 1.0}})
    store.put("groups", {"id": "g", "name": "g", "members": [{"fixture_id": "fa"}, {"fixture_id": "fb"}]})
    add_gradient(store, "gw", mode="world")
    comp = Compositor(store)
    colors = comp.render_scene({"name": "s", "assignments": [
        {"group_id": "g", "effect_id": "gw", "priority": 0, "brightness": 1.0}]}, 0.0)
    pal = fx.default_palette("sunset")
    # strip pixels at x=1.5,2.5 in room A and world x=7.5,8.5 in room B; world bounds x=0..10
    assert np.allclose(colors["fa"][0], fx.sample_palette(pal, 0.15), atol=1e-3)
    assert np.allclose(colors["fa"][1], fx.sample_palette(pal, 0.25), atol=1e-3)
    assert np.allclose(colors["fb"][0], fx.sample_palette(pal, 0.75), atol=1e-3)
    assert np.allclose(colors["fb"][1], fx.sample_palette(pal, 0.85), atol=1e-3)
    # not normalized per room (which would make both rooms identical)
    assert not np.allclose(colors["fa"], colors["fb"])


def _scene_setup(store):
    store.put("devices", {"id": "d1", "name": "d1", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 4048, "pixel_count": 4, "output_enabled": False})
    store.put("spaces", {"id": "room", "name": "Room", "width": 4, "height": 3, "depth": 4})
    store.put("fixtures", {"id": "f1", "name": "Strip", "device_id": "d1", "profile": "pixel-rgb", "pixel_count": 4})
    store.put("placements", {"id": "p1", "fixture_id": "f1", "space_id": "room",
                             "position": [2, 1.5, 2], "geometry": {"type": "strip", "length": 2}})
    store.put("groups", {"id": "g1", "name": "All", "members": [{"fixture_id": "f1"}]})
    store.put("effects", {
        "id": "e1", "name": "Cycle", "coordinate_mode": "group", "loop_duration": 10,
        "layers": [{"type": "palette_cycle", "params": {"cycle_seconds": 30.0, "axis": "none", "span": 0.0,
                                                         "offset": 0.0}, "palette": [
            {"pos": 0.0, "color": "#ff0000"}, {"pos": 1.0, "color": "#0000ff"}]}],
    })
    store.put("scenes", {"id": "s1", "name": "Scene", "master_brightness": 1.0,
                         "assignments": [{"group_id": "g1", "effect_id": "e1", "priority": 0,
                                          "brightness": 1.0, "overrides": {}}]})


def test_live_effect_param_api_and_mqtt_command(store):
    _scene_setup(store)
    eng = Engine(store, send_enabled=False)
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)
    with TestClient(app) as client:
        r = client.post("/api/engine/scenes/s1/activate")
        assert r.status_code == 200, r.text
        # no active scene error path
        client.post("/api/engine/stop")
        bad = client.post("/api/engine/effect-param", json={"assignment_index": 0, "layer": 0,
                                                            "param": "cycle_seconds", "value": 5})
        assert bad.status_code in (400, 409)
        client.post("/api/engine/scenes/s1/activate")
        ok = client.post("/api/engine/effect-param", json={"assignment_index": 0, "layer": 0,
                                                           "param": "cycle_seconds", "value": 5})
        assert ok.status_code == 200, ok.text
        assert ok.json()["live_overrides"]["0"]["0"]["cycle_seconds"] == 5.0
        # parameter validation comes from the generator schema
        too_big = client.post("/api/engine/effect-param", json={"assignment_index": 0, "layer": 0,
                                                                "param": "cycle_seconds", "value": 99999})
        assert too_big.status_code == 400
        unknown = client.post("/api/engine/effect-param", json={"assignment_index": 0, "layer": 0,
                                                                 "param": "nope", "value": 1})
        assert unknown.status_code == 400
        bad_layer = client.post("/api/engine/effect-param", json={"assignment_index": 0, "layer": 9,
                                                                  "param": "cycle_seconds", "value": 5})
        assert bad_layer.status_code == 400
        cleared = client.delete("/api/engine/effect-param")
        assert cleared.status_code == 200 and cleared.json()["live_overrides"] == {}

    # MQTT command handler drives the same engine API (control plane only)
    from chromaflow.mqtt import MqttBridge

    eng.activate_scene("s1")
    bridge = MqttBridge(eng, store)
    bridge._cmd_effect_param(json.dumps({"assignment": 0, "layer": 0, "param": "cycle_seconds", "value": 12}))
    assert eng.live_param_overrides[0]["0"]["cycle_seconds"] == 12.0
    # null value removes the single override
    bridge._cmd_effect_param(json.dumps({"assignment": 0, "layer": 0, "param": "cycle_seconds", "value": None}))
    assert eng.live_param_overrides == {}
    bridge._cmd_effect_param(json.dumps({"assignment": 0, "layer": 0, "param": "cycle_seconds", "value": 22}))
    bridge._cmd_effect_param("clear")
    assert eng.live_param_overrides == {}
    # switching scenes clears runtime overrides
    eng.activate_scene("s1")
    bridge._cmd_effect_param(json.dumps({"assignment": 0, "layer": 0, "param": "cycle_seconds", "value": 22}))
    eng.stop_scene()
    assert eng.live_param_overrides == {}
    with pytest.raises(EngineError):
        eng.set_effect_param(0, 0, "cycle_seconds", 5)
