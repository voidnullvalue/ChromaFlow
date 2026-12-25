from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from chromaflow import effects as fx
from chromaflow.api import create_app
from chromaflow.engine import Engine
from chromaflow.storage import Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture
def client(store):
    eng = Engine(store, send_enabled=False)
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)
    with TestClient(app) as c:
        c.app_state = app.state
        yield c
    store.close()


def make_room(store, *, enabled=True):
    store.put("devices", {"id": "d1", "name": "Dev 1", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 4048, "pixel_count": 4, "output_enabled": enabled})
    store.put("fixtures", {"id": "f1", "name": "Strip", "device_id": "d1",
                           "profile": "pixel-rgb", "pixel_count": 4})
    store.put("spaces", {"id": "room", "name": "Room", "width": 4, "height": 3, "depth": 4})
    store.put("placements", {"id": "p1", "fixture_id": "f1", "space_id": "room",
                             "position": [2, 2, 0.2], "geometry": {"type": "strip", "length": 3}})
    store.put("groups", {"id": "g1", "name": "All", "members": [{"fixture_id": "f1"}]})


# --------------------------------------------------------------------------- basics


def test_health_catalog_and_docs(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    cat = client.get("/api/catalog").json()
    for key in ("profiles", "palettes", "generators", "geometry_types", "blend_modes",
                "directions", "transitions", "protocols", "coordinate_modes"):
        assert key in cat
    gen_types = {g["type"] for g in cat["generators"]}
    assert {"solid", "wave", "ocean", "fire", "lightning", "breathe", "wipe", "chase"} <= gen_types
    palettes = {p["id"] for p in cat["palettes"]}
    assert {"ocean", "fire", "rainbow"} <= palettes
    # fastapi docs still served
    assert client.get("/docs").status_code == 200
    # root describes frontend state instead of erroring
    root = client.get("/")
    assert root.status_code == 200


def test_crud_roundtrip_and_validation_errors(client, store):
    r = client.post("/api/devices", json={
        "name": "Strip", "protocol": "ddp", "host": "192.168.1.10", "pixel_count": 60})
    assert r.status_code == 200
    dev = r.json()
    assert dev["id"].startswith("device-")
    assert dev["port"] == 4048
    did = dev["id"]
    # get / list / update
    assert client.get(f"/api/devices/{did}").json()["name"] == "Strip"
    assert any(d["id"] == did for d in client.get("/api/devices").json())
    upd = client.put(f"/api/devices/{did}", json={"name": "Strip 2", "protocol": "ddp",
                                                  "host": "192.168.1.10", "pixel_count": 60,
                                                  "output_enabled": False})
    assert upd.status_code == 200 and upd.json()["name"] == "Strip 2"
    # path/body id mismatch rejected
    bad = client.put(f"/api/devices/{did}", json={"id": "other", "name": "x", "protocol": "ddp",
                                                  "host": "192.168.1.10"})
    assert bad.status_code == 400
    # invalid device definitions
    assert client.post("/api/devices", json={"name": "x", "protocol": "ddp", "host": "bad host!!",
                                             "pixel_count": 1}).status_code == 400
    assert client.post("/api/devices", json={"name": "x", "protocol": "ddp", "host": "1.2.3.4",
                                             "pixel_count": 0}).status_code == 400
    assert client.post("/api/devices", json={"name": "x", "protocol": "artnet", "host": "1.2.3.4",
                                             "pixel_count": 1}).status_code == 400
    assert client.post("/api/devices", json={"name": "x", "protocol": "ddp", "host": "1.2.3.4",
                                             "pixel_count": 1, "channel_order": "XYZ"}).status_code == 400
    assert client.post("/api/devices", json={"name": "x", "protocol": "ddp", "host": "1.2.3.4",
                                             "pixel_count": 600, "channels": "RGBW",
                                             "payload_pixels": 480}).status_code == 400
    # sACN slot overflow rejected
    assert client.post("/api/devices", json={
        "name": "x", "protocol": "sacn", "host": "1.2.3.4", "pixel_count": 10,
        "universe_size": 510, "channel_offset": 10}).status_code == 400
    # unknown fields rejected
    assert client.post("/api/devices", json={"name": "x", "protocol": "ddp", "host": "1.2.3.4",
                                             "bogus": 1}).status_code == 400
    # fixture referencing missing device
    assert client.post("/api/fixtures", json={"name": "f", "device_id": "nope",
                                              "pixel_count": 1}).status_code == 400
    # create fixture and verify patch bounds + overlap + profile channel checks
    fxr = client.post("/api/fixtures", json={"name": "f", "device_id": did, "pixel_count": 30})
    assert fxr.status_code == 200
    fid = fxr.json()["id"]
    assert client.post("/api/fixtures", json={"name": "f2", "device_id": did, "pixel_count": 40,
                                              "start_pixel": 20}).status_code == 400
    assert client.post("/api/fixtures", json={"name": "f3", "device_id": did, "pixel_count": 10,
                                              "start_pixel": 55}).status_code == 400
    assert client.post("/api/fixtures", json={"name": "f4", "device_id": did, "pixel_count": 10,
                                              "profile": "pixel-rgbw"}).status_code == 400
    assert client.post("/api/fixtures", json={"name": "f5", "device_id": did, "pixel_count": 2,
                                              "profile": "point-rgb"}).status_code == 400
    # deleting referenced device conflicts
    d = client.delete(f"/api/devices/{did}")
    assert d.status_code == 409 and "referenced" in d.json()["detail"].lower()
    # delete fixture then device succeeds
    assert client.delete(f"/api/fixtures/{fid}").status_code == 200
    assert client.delete(f"/api/devices/{did}").status_code == 200
    assert client.get(f"/api/devices/{did}").status_code == 404
    assert client.delete(f"/api/devices/{did}").status_code == 404


def test_placement_geometry_coverage_and_group_validation(client, store):
    make_room(store)
    # invalid geometry (matrix count mismatch)
    bad = client.post("/api/placements", json={
        "fixture_id": "f1", "space_id": "room", "position": [1, 1, 1],
        "geometry": {"type": "matrix", "rows": 3, "cols": 3, "width": 1, "height": 1}})
    assert bad.status_code == 400
    # duplicate placement rejected
    dup = client.post("/api/placements", json={
        "fixture_id": "f1", "space_id": "room", "position": [1, 1, 1],
        "geometry": {"type": "strip", "length": 1}})
    assert dup.status_code == 400
    # coverage rejected on multi-pixel fixture
    cov = client.post("/api/placements", json={
        "id": "p1", "fixture_id": "f1", "space_id": "room", "position": [1, 1, 1],
        "geometry": {"type": "strip", "length": 1},
        "coverage": {"center": [1, 1, 1], "size": [1, 0, 1]}})
    assert cov.status_code == 400
    # group member ranges validated
    assert client.post("/api/groups", json={"name": "bad", "members": [
        {"fixture_id": "f1", "start": 3, "end": 9}]}).status_code == 400
    assert client.post("/api/groups", json={"name": "bad2", "members": [
        {"fixture_id": "nope"}]}).status_code == 400
    assert client.post("/api/groups", json={"name": "bad3", "members": [
        {"fixture_id": "f1"}, {"fixture_id": "f1"}]}).status_code == 400
    g = client.post("/api/groups", json={"name": "subset", "members": [
        {"fixture_id": "f1", "start": 0, "end": 2}]})
    assert g.status_code == 200


def test_effect_scene_validation_and_references(client, store):
    make_room(store)
    # invalid effect payloads rejected
    assert client.post("/api/effects", json={"name": "e", "layers": []}).status_code == 400
    assert client.post("/api/effects", json={"name": "e", "layers": [
        {"type": "nope"}]}).status_code == 400
    assert client.post("/api/effects", json={"name": "e", "layers": [
        {"type": "solid", "params": {"color": "not-a-color"}}]}).status_code == 400
    assert client.post("/api/effects", json={"name": "e", "layers": [
        {"type": "wave", "params": {"speed": 999}}]}).status_code == 400
    eff = client.post("/api/effects", json={"name": "Red", "layers": [
        {"type": "solid", "params": {"color": "#ff0000"}}]})
    assert eff.status_code == 200
    eid = eff.json()["id"]
    # scenes: missing group / effect rejected
    assert client.post("/api/scenes", json={"name": "s", "assignments": [
        {"group_id": "nope", "effect_id": eid}]}).status_code == 400
    assert client.post("/api/scenes", json={"name": "s", "assignments": [
        {"group_id": "g1", "effect_id": "nope"}]}).status_code == 400
    # override targeting unknown param rejected; valid override accepted
    assert client.post("/api/scenes", json={"name": "s", "assignments": [
        {"group_id": "g1", "effect_id": eid, "overrides": {"0": {"nope": 1}}}]}).status_code == 400
    assert client.post("/api/scenes", json={"name": "s", "assignments": [
        {"group_id": "g1", "effect_id": eid, "overrides": {"9": {"color": "#00ff00"}}}]}).status_code == 400
    sc = client.post("/api/scenes", json={"name": "S1", "assignments": [
        {"group_id": "g1", "effect_id": eid, "priority": 2, "brightness": 0.5,
         "overrides": {"0": {"color": "#00ff00"}}}]})
    assert sc.status_code == 200
    sid = sc.json()["id"]
    # scene cannot be deleted while referenced by a playlist
    pl = client.post("/api/playlists", json={"name": "P", "items": [
        {"scene_id": sid, "duration_s": 5}]})
    assert pl.status_code == 200
    assert client.delete(f"/api/scenes/{sid}").status_code == 409
    assert client.post("/api/playlists", json={"name": "bad", "items": [
        {"scene_id": "nope", "duration_s": 5}]}).status_code == 400
    assert client.post("/api/schedules", json={"name": "s", "scene_id": sid,
                                               "times": ["25:99"]}).status_code == 400
    assert client.post("/api/schedules", json={"name": "s", "scene_id": "nope",
                                               "times": ["07:30"]}).status_code == 400


# --------------------------------------------------------------------------- engine control & preview


def test_engine_control_routes(client, store, monkeypatch):
    make_room(store)
    eff = store.put("effects", {"id": "red", "name": "Red", "layers": [
        {"type": "solid", "params": {"color": "#ff0000"}}]})
    store.put("scenes", {"id": "s1", "name": "S1", "assignments": [
        {"group_id": "g1", "effect_id": "red", "priority": 0, "brightness": 1.0}]})
    eng = client.app_state.engine
    # while not running, tick manually to render state
    r = client.post("/api/engine/scene", json={"scene_id": "s1"})
    assert r.status_code == 200 and r.json()["active_scene_id"] == "s1"
    assert r.json()["playing"] is True
    eng.tick()
    state = client.get("/api/engine/state").json()
    assert state["preview"]["f1"] == fx.linear_to_u8(fx.compress_highlights(fx.hex_to_linear("#ff0000"))).tolist()
    # activate missing scene -> 404
    assert client.post("/api/engine/scene", json={"scene_id": "nope"}).status_code == 404
    # pause / resume / brightness / blackout
    assert client.post("/api/engine/pause").json()["paused"] is True
    assert client.post("/api/engine/resume").json()["paused"] is False
    b = client.put("/api/engine/brightness", json={"value": 0.5})
    assert b.status_code == 200 and b.json()["master_brightness"] == 0.5
    assert client.put("/api/engine/brightness", json={"value": 2}).status_code in (400, 422)
    blk = client.post("/api/engine/blackout", json={"enabled": True})
    assert blk.json()["blackout"] is True
    assert client.post("/api/engine/blackout", json={"enabled": False}).json()["blackout"] is False
    # pixels endpoint
    px = client.get("/api/engine/pixels?max_per_fixture=2&max_total=10")
    assert px.status_code == 200
    assert len(px.json()["fixtures"]["f1"]) == 2
    # release
    rel = client.post("/api/engine/release")
    assert rel.status_code == 200 and rel.json()["active_scene_id"] is None
    assert client.post("/api/engine/playlist", json={"playlist_id": "nope"}).status_code == 404
    # test playback route: disabled output refused; enabled allowed
    store.put("devices", {**store.get("devices", "d1"), "output_enabled": False})
    assert client.post("/api/engine/test", json={"device_id": "d1"}).status_code == 409
    store.put("devices", {**store.get("devices", "d1"), "output_enabled": True})
    r = client.post("/api/engine/test", json={"device_id": "d1", "mode": "fill",
                                              "color": "#00ff00", "duration_s": 2})
    assert r.status_code == 200 and "d1" in r.json()["test_overrides"]
    assert client.delete("/api/engine/test?device_id=d1").json()["test_overrides"] == {}
    # active scene device cannot be tested
    client.post("/api/engine/scene", json={"scene_id": "s1"})
    assert client.post("/api/engine/test", json={"device_id": "d1"}).status_code == 409
    client.post("/api/engine/stop")
    assert client.post("/api/engine/test", json={"device_id": "d1", "duration_s": 99}).status_code == 400
    assert client.post("/api/engine/test", json={"device_id": "missing"}).status_code == 404


def test_preview_routes_never_transmit(client, store, monkeypatch):
    make_room(store)
    store.put("effects", {"id": "red", "name": "Red", "layers": [
        {"type": "solid", "params": {"color": "#ff0000"}}]})
    store.put("scenes", {"id": "s1", "name": "S1", "assignments": [
        {"group_id": "g1", "effect_id": "red", "priority": 0, "brightness": 1.0}]})
    eng = client.app_state.engine

    def boom(*a, **k):
        raise AssertionError("preview must never transmit")

    monkeypatch.setattr(eng.transport, "send", boom)
    monkeypatch.setattr(eng.compositor, "encode_device", boom)

    r = client.post("/api/preview/render", json={"scene_id": "s1", "t": 1.0})
    assert r.status_code == 200
    body = r.json()
    assert body["origin"] == "preview-only" and body["transmits"] is False
    red = fx.linear_to_u8(fx.compress_highlights(fx.hex_to_linear("#ff0000"))).tolist()
    assert body["fixtures"]["f1"] == red
    assert body["pixels"]["f1"] == [red] * 4
    # draft scene by id-less payload
    draft = {"name": "Draft", "assignments": [
        {"group_id": "g1", "effect_id": "red", "priority": 0, "brightness": 0.5}]}
    r = client.post("/api/preview/render", json={"scene": draft, "t": 0})
    assert r.status_code == 200 and r.json()["fixtures"]["f1"] == fx.linear_to_u8(fx.compress_highlights(fx.hex_to_linear("#ff0000")) * 0.5).tolist()
    # invalid draft references rejected
    bad = {"name": "Bad", "assignments": [{"group_id": "nope", "effect_id": "red"}]}
    assert client.post("/api/preview/render", json={"scene": bad}).status_code == 400
    assert client.post("/api/preview/render", json={}).status_code == 400
    # effect preview endpoint (draft effect)
    eff = {"name": "Blue", "coordinate_mode": "group", "layers": [
        {"type": "solid", "params": {"color": "#0000ff"}}]}
    r = client.post("/api/preview/effect", json={"effect": eff, "group_ids": ["g1"], "t": 0})
    assert r.status_code == 200
    assert r.json()["fixtures"]["f1"] == fx.linear_to_u8(fx.compress_highlights(fx.hex_to_linear("#0000ff"))).tolist()
    # invalid effect rejected
    assert client.post("/api/preview/effect", json={"effect": {"name": "x", "layers": [
        {"type": "bogus"}]}}).status_code == 400
    # previews did not alter engine state or activate anything
    assert client.get("/api/engine/state").json()["active_scene_id"] is None
    assert client.get("/api/engine/state").json()["playing"] is False
    # preview/active works without activation either
    assert client.get("/api/preview/active").status_code == 200


def test_preview_does_not_transmit_even_when_engine_can_send(tmp_path, monkeypatch):
    """Engine with send enabled still sends nothing for preview endpoints."""
    store = Store(tmp_path / "t.db")
    eng = Engine(store, send_enabled=True)
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)
    sent = []
    monkeypatch.setattr(eng.transport, "send", lambda dev, buf: sent.append(dev["id"]) or True)
    with TestClient(app) as c:
        make_room(store)
        store.put("effects", {"id": "red", "name": "Red", "layers": [
            {"type": "solid", "params": {"color": "#ff0000"}}]})
        store.put("scenes", {"id": "s1", "name": "S1", "assignments": [
            {"group_id": "g1", "effect_id": "red", "priority": 0, "brightness": 1.0}]})
        assert c.post("/api/preview/render", json={"scene_id": "s1"}).status_code == 200
        assert c.post("/api/preview/effect", json={"effect": {
            "name": "B", "layers": [{"type": "solid", "params": {"color": "#0000ff"}}]}}).status_code == 200
        assert c.get("/api/preview/active").status_code == 200
        assert sent == []
        # activating via API returns state, no send happens until the engine loop ticks
        assert c.post("/api/engine/scene", json={"scene_id": "s1"}).status_code == 200
        assert sent == []
    store.close()


def test_diagnostics_route(client, store):
    make_room(store)
    store.put("effects", {"id": "red", "name": "Red", "layers": [
        {"type": "solid", "params": {"color": "#ff0000"}}]})
    store.put("scenes", {"id": "s1", "name": "S1", "assignments": [
        {"group_id": "g1", "effect_id": "red", "priority": 0, "brightness": 1.0}]})
    client.post("/api/engine/scene", json={"scene_id": "s1"})
    client.app_state.engine.tick()
    d = client.get("/api/diagnostics").json()
    assert d["version"]
    assert d["engine"]["frames_rendered"] >= 1
    assert d["devices"][0]["id"] == "d1"
    assert d["devices"][0]["state"] == "active"
    assert d["mqtt"]["enabled"] is False
    assert d["store"]["counts"]["devices"] == 1
    assert "state" in d


# --------------------------------------------------------------------------- settings, auth, config


def test_settings_redaction_and_preservation(client, store):
    r = client.put("/api/settings", json={
        "timezone": "America/Chicago", "target_fps": 40,
        "api_token": "tok-123", "mqtt": {"enabled": False, "host": "10.0.0.2",
                                        "username": "u", "password": "pw-secret"}})
    assert r.status_code == 200
    body = r.json()
    assert body["api_token"] == "" and body["has_api_token"] is True
    assert body["mqtt"]["password"] == "" and body["mqtt"]["password_set"] is True
    assert body["timezone"] == "America/Chicago" and body["target_fps"] == 40
    # internal settings still have secrets
    internal = store.get_settings()
    assert internal["api_token"] == "tok-123"
    assert internal["mqtt"]["password"] == "pw-secret"
    # update without password keeps old secret; explicit token omitted keeps existing
    r = client.put("/api/settings", json={"mqtt": {"host": "10.0.0.3"}, "master_brightness": 0.25})
    assert r.status_code == 200
    internal = store.get_settings()
    assert internal["mqtt"]["password"] == "pw-secret"
    assert internal["mqtt"]["host"] == "10.0.0.3"
    assert internal["mqtt"]["username"] == "u"
    assert internal["api_token"] == "tok-123"
    # clear token explicitly
    r = client.put("/api/settings", json={"clear_api_token": True})
    assert r.json()["has_api_token"] is False
    assert store.get_settings()["api_token"] == ""
    # invalid timezone/target
    assert client.put("/api/settings", json={"timezone": "Mars/Olympus"}).status_code == 400
    assert client.put("/api/settings", json={"target_fps": 0}).status_code == 400
    # autoplay reference validated
    assert client.put("/api/settings", json={"autoplay_scene_id": "nope"}).status_code == 400


def test_room_outputs_and_live_effect_targets(client, store):
    make_room(store, enabled=False)
    store.put("effects", {"id": "fxred", "name": "Red", "loop_duration": 10, "coordinate_mode": "group",
                          "layers": [{"type": "solid", "params": {"color": "#ff0000"}}]})
    r = client.put("/api/spaces/room/outputs", json={"enabled": True})
    assert r.status_code == 200
    body = r.json()
    assert body["enabled"] is True and [d["name"] for d in body["devices"]] == ["Dev 1"]
    assert store.view()["devices"]["d1"]["output_enabled"] is True
    # Space-targeted live effect renders onto fixtures in that room.
    r = client.post("/api/engine/live-effect", json={"effect_id": "fxred", "space_id": "room"})
    assert r.status_code == 200, r.text
    state = r.json()
    assert state["playing"] is True and state["live_effect"]["target"] == {"kind": "space", "space_id": "room"}
    assert state["live_fixture_count"] == 1
    eng = client.app_state.engine
    eng.tick(eng.clock())
    assert "f1" in eng.last_linear and "d1" in eng.active_device_ids
    # Stop clears live effect.
    stopped = client.post("/api/engine/stop").json()
    assert stopped["live_effect"] is None and stopped["playing"] is False
    # Device target auto-enables a disabled device output.
    dev = store.view()["devices"]["d1"]
    store.put("devices", {**dev, "output_enabled": False})
    store.put("effects", {"id": "fxblue", "name": "Blue", "loop_duration": 10, "coordinate_mode": "group",
                          "layers": [{"type": "solid", "params": {"color": "#0000ff"}}]})
    r = client.post("/api/engine/live-effect", json={"effect_id": "fxred", "device_id": "d1"})
    assert r.status_code == 200, r.text
    assert r.json()["live_effect"]["target"] == {"kind": "device", "device_id": "d1"}
    assert "Dev 1" in r.json()["live_enabled_devices"]
    assert store.view()["devices"]["d1"]["output_enabled"] is True
    # Switching effects does not require stopping the running live effect first.
    r = client.post("/api/engine/live-effect", json={"effect_id": "fxblue", "device_id": "d1"})
    assert r.status_code == 200, r.text
    switched = r.json()
    assert switched["playing"] is True and switched["live_effect"]["name"] == "Blue"
    assert switched["live_effect"]["target"] == {"kind": "device", "device_id": "d1"}
    assert client.post("/api/engine/stop").json()["live_effect"] is None
    # Room outputs can be switched off again.
    r = client.put("/api/spaces/room/outputs", json={"enabled": False})
    assert r.status_code == 200 and store.view()["devices"]["d1"]["output_enabled"] is False
    assert client.put("/api/spaces/nope/outputs", json={"enabled": True}).status_code == 404
    assert client.post("/api/engine/live-effect", json={"effect_id": "fxred", "space_id": "nope"}).status_code == 404
    assert client.post("/api/engine/live-effect", json={"effect_id": "fxred", "device_id": "d1",
                                                        "space_id": "room"}).status_code == 400


def test_trust_lan_auto_authorizes_private_clients_and_protects_public(tmp_path):
    store = Store(tmp_path / "t.db")
    eng = Engine(store, send_enabled=False)
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False, trust_lan=True)
    with TestClient(app, client=("192.168.88.50", 5555)) as lan:
        assert lan.get("/api/health").status_code == 200
        assert lan.get("/api/devices").status_code == 200
    with TestClient(app, client=("100.101.102.103", 5555)) as tailnet:
        assert tailnet.get("/api/health").status_code == 200
    with TestClient(app, client=("203.0.113.9", 5555)) as public:
        assert public.get("/api/health").status_code == 403
        store.set_settings({"api_token": "s3cret"})
        assert public.get("/api/health").status_code == 403
        assert public.get("/api/health", headers={"X-API-Token": "s3cret"}).status_code == 200
    store.close()


def test_remote_access_requires_token(tmp_path):
    store = Store(tmp_path / "t.db")
    eng = Engine(store, send_enabled=False)
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)
    with TestClient(app, client=("203.0.113.9", 5555)) as remote:
        # no api_token configured -> remote denied entirely
        r = remote.get("/api/health")
        assert r.status_code == 403
        store.set_settings({"api_token": "s3cret"})
        assert remote.get("/api/health").status_code == 403
        assert remote.get("/api/health", headers={"X-API-Token": "wrong"}).status_code == 403
        assert remote.get("/api/health", headers={"X-API-Token": "s3cret"}).status_code == 200
        assert remote.get("/api/health", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert remote.get("/api/devices").status_code == 403
        assert remote.get("/api/devices", headers={"X-API-Token": "s3cret"}).status_code == 200
        # local clients are still trusted without token
        local = TestClient(app, client=("127.0.0.1", 5555))
        with local:
            assert local.get("/api/health").status_code == 200
    store.close()


def test_config_export_import_backup_restore(client, store, tmp_path):
    make_room(store)
    store.put("effects", {"id": "red", "name": "Red", "layers": [
        {"type": "solid", "params": {"color": "#ff0000"}}]})
    store.put("scenes", {"id": "s1", "name": "S1", "assignments": [
        {"group_id": "g1", "effect_id": "red", "priority": 0, "brightness": 1.0}]})
    client.put("/api/settings", json={"api_token": "secret-token",
                                      "mqtt": {"enabled": False, "password": "mqtt-secret"}})
    exp = client.get("/api/config/export")
    assert exp.status_code == 200
    export = exp.json()
    assert export["format"] == "chromaflow-export" and export["version"] == 1
    dump = json.dumps(export)
    assert "secret-token" not in dump and "mqtt-secret" not in dump
    assert export["settings"]["api_token"] == ""
    assert export["settings"]["mqtt"]["password"] == ""
    # import dry run reports counts, doesn't mutate
    counts_before = store.list_backups()
    dry = client.post("/api/config/import", json={"config": export, "dry_run": True})
    assert dry.status_code == 200
    assert dry.json()["dry_run"] is True and dry.json()["applied"] is False
    assert dry.json()["counts"]["devices"] == 1
    # invalid import
    assert client.post("/api/config/import", json={"config": {"format": "nope"},
                                                   "dry_run": True}).status_code == 400
    # import without confirm rejected when applying
    assert client.post("/api/config/import", json={"config": export, "dry_run": False,
                                                   "confirm": False}).status_code == 400
    # modify store then restore from imported export
    store.put("devices", {"id": "extra", "name": "Extra", "protocol": "ddp", "host": "10.9.9.9",
                          "port": 4048, "pixel_count": 1})
    applied = client.post("/api/config/import", json={"config": export, "dry_run": False,
                                                      "confirm": True})
    assert applied.status_code == 200 and applied.json()["applied"] is True
    assert [d["id"] for d in store.list_entities("devices")] == ["d1"]
    # credentials were not imported over existing ones
    assert store.get_settings()["api_token"] == "secret-token"
    # backup + restore
    b = client.post("/api/config/backup")
    assert b.status_code == 200
    name = b.json()["name"]
    assert name.startswith("chromaflow-backup-")
    assert any(x["name"] == name for x in client.get("/api/config/backups").json())
    store.put("devices", {"id": "extra2", "name": "Extra2", "protocol": "ddp", "host": "10.9.9.10",
                          "port": 4048, "pixel_count": 1})
    restored = client.post("/api/config/restore", json={"name": name})
    assert restored.status_code == 200
    assert [d["id"] for d in store.list_entities("devices")] == ["d1"]
    assert client.post("/api/config/restore", json={"name": "../evil.db"}).status_code == 400
    assert client.post("/api/config/restore", json={"name": "chromaflow-backup-missing.db"}).status_code == 404


def test_ledfx_import_endpoint_and_demo(client, store):
    cfg = {"configuration_version": "2.3.6", "devices": [
        {"id": "wled1", "type": "wled", "config": {"name": "WLED", "ip_address": "192.168.1.50",
                                                   "pixel_count": 30}}]}
    r = client.post("/api/integrations/ledfx/import", json={"config": cfg, "dry_run": True})
    assert r.status_code == 200
    plan = r.json()
    assert plan["counts"]["devices"] == 1 and plan["applied"] is False
    assert store.list_entities("devices") == []
    r = client.post("/api/integrations/ledfx/import", json={"config": cfg, "dry_run": False,
                                                            "confirm": True})
    assert r.status_code == 200 and r.json()["applied"] is True
    assert len(store.list_entities("devices")) == 1
    assert client.get("/api/integrations/ledfx/audit").status_code == 200
    # demo endpoint loads once; second call conflicts
    demo = client.post("/api/demo")
    assert demo.status_code == 200 and demo.json()["loaded"] is True
    assert client.post("/api/demo").status_code == 409
    # demo scenes preview without sending
    eng = client.app_state.engine
    r = client.post("/api/preview/render", json={"scene_id": "demo-scene-ocean", "t": 2.0})
    assert r.status_code == 200
    assert r.json()["fixtures"]["demo-par"][0] != 0 or r.json()["fixtures"]["demo-par"][2] != 0


def test_discover_endpoint(client, monkeypatch):
    monkeypatch.setattr("chromaflow.api.discovery.discover_wled",
                        lambda timeout: {"devices": [{"name": "wled", "host": "192.168.1.5"}],
                                         "errors": [], "timeout_s": timeout})
    r = client.post("/api/devices/discover", json={"timeout_s": 1.0})
    assert r.status_code == 200
    assert r.json()["devices"][0]["host"] == "192.168.1.5"


def test_websocket_state_broadcasts(store):
    make_room(store)
    eng = Engine(store, send_enabled=False)
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)
    with TestClient(app) as c:
        with c.websocket_connect("/ws/state") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "state"
            assert msg["active_scene_id"] is None
            assert "preview" in msg
    store.close()


def test_mqtt_disabled_status_and_settings(client, store):
    s = client.get("/api/settings").json()
    assert s["mqtt"]["enabled"] is False
    assert "password" in s["mqtt"] and s["mqtt"]["password"] == ""
    r = client.put("/api/settings", json={"mqtt": {"enabled": True, "host": "127.0.0.1",
                                                  "port": 1883, "topic_prefix": "cf"}})
    assert r.status_code == 200
    assert r.json()["mqtt"]["enabled"] is True
    # invalid topic prefix
    assert client.put("/api/settings", json={"mqtt": {"topic_prefix": "bad/#"}}).status_code == 400


def test_catalog_exposes_new_generators_palettes_blends_and_presets_preview(client, store):
    make_room(store)
    cat = client.get("/api/catalog").json()
    gen_types = {g["type"] for g in cat["generators"]}
    assert {"aurora_curtains", "fireworks", "meteors", "rain", "vortex", "nebula", "matrix_rain",
            "laser_fan", "embers", "kaleidoscope", "helix", "confetti", "interference", "silk",
            "tunnel"} <= gen_types
    assert {"neon", "matrix", "ember", "nebula", "ice", "candy"} <= {p["id"] for p in cat["palettes"]}
    blends = {b["value"] for b in cat["blend_modes"]}
    assert {"normal", "add", "multiply", "screen", "mix",
            "overlay", "soft_light", "lighten", "darken", "difference"} <= blends
    # every advertised blend mode is accepted by the effect API; unknown ones are rejected
    for mode in sorted(blends):
        r = client.post("/api/effects", json={"name": f"blend-{mode}", "layers": [
            {"type": "solid", "params": {"color": "#202020"}},
            {"type": "solid", "params": {"color": "#40a0ff"}, "blend_mode": mode, "opacity": 0.7}]})
        assert r.status_code == 200, (mode, r.text)
    assert client.post("/api/effects", json={"name": "bad", "layers": [
        {"type": "solid", "blend_mode": "dodge"}]}).status_code in (400, 422)
    # a new-generator preset previews without transmitting
    eff = next(e for e in fx.preset_effects() if e["id"] == "preset-midnight-aurora")
    r = client.post("/api/preview/effect", json={"effect": eff, "group_ids": ["g1"], "t": 3.0})
    assert r.status_code == 200 and r.json()["transmits"] is False


def test_catalog_flags_audio_reactive_generators_and_lists_new_presets(client):
    cat = client.get("/api/catalog").json()
    gens = {g["type"]: g for g in cat["generators"]}
    for name in ("audio_energy", "spectrum_bars", "vu_meter", "bass_ripple", "stereo_field"):
        assert gens[name]["audio"] is True
    for name in ("melt", "twirl", "scroll", "wobble", "bounce", "crawler", "strobe", "fade", "pulse", "glitch"):
        assert name in gens and gens[name]["audio"] is False
    assert "vu" in {p["id"] for p in cat["palettes"]}
    ids = {e["id"] for e in client.get("/api/effects").json()}
    assert {"preset-bass-cathedral", "preset-glitch-storm", "preset-vu-pillars"} <= ids


def test_effect_preview_works_with_audio_disabled_and_enabled(store):
    from chromaflow.audio import AudioAnalyzer

    make_room(store)
    eng = Engine(store, send_enabled=False, audio=AudioAnalyzer(threaded=False))
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)
    with TestClient(app) as client:
        _preview_audio_roundtrip(client, eng)


def _preview_audio_roundtrip(client, eng):
    effect = {"id": "tmp", "name": "Bars", "coordinate_mode": "group", "loop_duration": 10.0,
              "layers": [{"type": "vu_meter", "params": {"axis": "x", "track": 0.0}}]}
    r = client.post("/api/preview/effect", json={"effect": effect, "group_ids": ["g1"], "t": 0.0})
    assert r.status_code == 200 and r.json()["transmits"] is False
    assert r.json()["fixtures"]["f1"] == [0, 0, 0]  # disabled audio = deterministic silence
    client.put("/api/audio/settings", json={"enabled": True, "source": "synthetic",
                                            "synthetic_pattern": "tone", "synthetic_tone_hz": 1000})
    eng.audio.advance(1.5)  # drive the manual (thread-less) analyzer
    r = client.post("/api/preview/effect", json={"effect": effect, "group_ids": ["g1"], "t": 0.0})
    assert r.status_code == 200 and max(r.json()["fixtures"]["f1"]) > 50
