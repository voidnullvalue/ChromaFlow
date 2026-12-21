from __future__ import annotations

import json

import pytest

from chromaflow import discovery, ledfx
from chromaflow.engine import Engine
from chromaflow.models import ValidationError
from chromaflow.storage import Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db")
    yield s
    s.close()


def sample_config():
    return {
        "configuration_version": "2.3.6",
        "host": "0.0.0.0",
        "port": 8888,
        "password": "super-secret-password",
        "devices": [
            {
                "id": "wled1", "type": "wled",
                "config": {"name": "Living Room WLED", "ip_address": "192.168.1.50",
                           "pixel_count": 120, "secret_token": "abc123"},
            },
            {
                "id": "sacn1", "type": "e131",
                "config": {"name": "Wall Washer", "ip_address": "192.168.1.60",
                           "pixel_count": 180, "universe": 10, "universe_size": 510,
                           "channel_offset": 0, "packet_priority": 120,
                           "transmission": "unicast"},
            },
            {
                "id": "ddp1", "type": "ddp",
                "config": {"name": "DDP Strip", "ip_address": "192.168.1.70",
                           "pixel_count": 60, "port": 4048, "destination_id": 1},
            },
            {
                "id": "sacn-multi", "type": "e131",
                "config": {"name": "Multicast Wall", "pixel_count": 60, "universe": 20,
                           "transmission": "multicast"},
            },
            {"id": "dummy1", "type": "dummy", "config": {"name": "Dummy", "pixel_count": 4096}},
            {"id": "bad1", "type": "e131", "config": {"name": "No IP", "pixel_count": 100}},
            {"id": "dup", "type": "ddp", "config": {"name": "Dup", "ip_address": "192.168.1.70",
                                                    "pixel_count": 30, "port": 4048}},
        ],
        "virtuals": {
            "v-no-device": {"type": "singleColor", "config": {"segments": [
                {"start": 0, "end": 30}]}},
            "v-wled": {"type": "breath", "config": {
                "device_id": "wled1",
                "segments": [
                    {"start": 0, "end": 30, "name": "left"},
                    {"start": 30, "end": 60, "name": "right", "reverse": True},
                    {"start": 50, "end": 70, "name": "overlap"},  # overlaps right: skipped
                ],
            }},
        },
    }


def test_dry_run_reports_without_touching_store_or_transmitting(store):
    before = store.snapshot()
    plan = ledfx.import_ledfx(store, sample_config(), dry_run=True)
    assert plan["dry_run"] is True and plan["applied"] is False
    assert plan["transmits_output"] is False
    assert store.snapshot() == before
    assert plan["ledfx_version"] == "2.3.6"
    names = {d["name"] for d in plan["devices"]}
    assert names == {"Living Room WLED", "Wall Washer", "DDP Strip", "Multicast Wall"}
    ids = {d["id"] for d in plan["devices"]}
    assert ids == {"ledfx-wled1", "ledfx-sacn1", "ledfx-ddp1", "ledfx-sacn-multi"}
    by_id = {d["id"]: d for d in plan["devices"]}
    assert by_id["ledfx-wled1"]["protocol"] == "ddp" and by_id["ledfx-wled1"]["port"] == 4048
    sacn = by_id["ledfx-sacn1"]
    assert (sacn["protocol"], sacn["host"], sacn["pixel_count"], sacn["universe"],
            sacn["universe_size"], sacn["priority"], sacn["multicast"]) == (
        "sacn", "192.168.1.60", 180, 10, 510, 120, False)
    multi = by_id["ledfx-sacn-multi"]
    assert multi["multicast"] is True and multi["protocol"] == "sacn"
    # unsupported/skipped reported explicitly
    unsupported = {u["id"]: u for u in plan["unsupported"]}
    assert "dummy1" in unsupported
    skipped = {s["id"]: s for s in plan["skipped"]}
    assert "bad1" in skipped and "dup" in skipped
    assert any("overlaps" in w or "overlap" in w for w in plan["warnings"])
    # WLED DDP warning present
    assert any("DDP realtime mode" in w for w in plan["warnings"])
    # virtual without device id was not imported; virtual with device id produced segments
    assert any("v-no-device" in w for w in plan["warnings"])
    # fixtures: segments for wled1 (left + right, overlap skipped) + full fixture for other devices
    fix = {f["device_id"]: [] for f in plan["fixtures"]}
    for f in plan["fixtures"]:
        fix[f["device_id"]].append(f)
    wled_segments = sorted(fix["ledfx-wled1"], key=lambda f: f["start_pixel"])
    assert [(f["start_pixel"], f["pixel_count"], f["reverse"], f["name"]) for f in wled_segments] == [
        (0, 30, False, "Living Room WLED: left"),
        (30, 30, True, "Living Room WLED: right"),
    ]
    assert len(fix["ledfx-sacn1"]) == 1 and fix["ledfx-sacn1"][0]["pixel_count"] == 180
    assert fix["ledfx-sacn1"][0]["profile"] == "pixel-rgb"
    assert len(fix["ledfx-ddp1"]) == 1 and fix["ledfx-ddp1"][0]["pixel_count"] == 60
    # no credentials leak into the plan
    dump = json.dumps(plan)
    assert "super-secret-password" not in dump
    assert "abc123" not in dump
    assert "password" not in dump.lower()


def test_apply_requires_confirmation_and_is_transactional(store):
    before = store.snapshot()
    with pytest.raises(ValidationError):
        ledfx.import_ledfx(store, sample_config(), dry_run=False, confirm=False)
    assert store.snapshot() == before
    plan = ledfx.import_ledfx(store, sample_config(), dry_run=False, confirm=True)
    assert plan["applied"] is True
    assert plan["applied_counts"]["devices"] == 4
    assert len(store.list_entities("devices")) == 4
    assert len(store.list_entities("fixtures")) == len(plan["fixtures"])
    # imported devices are configured, not active; no engine output on tick
    eng = Engine(store, send_enabled=False)
    eng.tick()
    assert eng.state()["active_scene_id"] is None
    assert eng.state()["active_devices"] == []
    # second import: ids and endpoints now exist -> skipped, not silently overwritten
    before2 = store.snapshot()
    plan2 = ledfx.import_ledfx(store, sample_config(), dry_run=True)
    assert plan2["counts"]["devices"] == 0
    assert store.snapshot() == before2


def test_import_against_existing_store_endpoint_conflict(store):
    store.put("devices", {"id": "existing", "name": "Existing", "protocol": "ddp",
                          "host": "192.168.1.70", "port": 4048, "pixel_count": 10})
    store.put("fixtures", {"id": "fe", "name": "fe", "device_id": "existing",
                           "profile": "pixel-rgb", "pixel_count": 10})
    plan = ledfx.import_ledfx(store, sample_config(), dry_run=True)
    assert plan["counts"]["devices"] >= 1
    # ddp1 targets the same endpoint as existing device -> skipped
    skipped = {s["id"] for s in plan["skipped"]}
    assert "ddp1" in skipped
    assert any("endpoint" in w and "existing" in w for w in plan["warnings"])


def test_import_accepts_dict_devices_and_invalid_json(store):
    cfg = {"devices": {"d1": {"id": "d1", "type": "ddp",
                              "config": {"name": "D1", "ip_address": "10.0.0.5", "pixel_count": 20}}}}
    plan = ledfx.import_ledfx(store, cfg, dry_run=True)
    assert plan["counts"]["devices"] == 1
    assert plan["devices"][0]["host"] == "10.0.0.5"
    with pytest.raises(ValidationError):
        ledfx.import_ledfx(store, "{not json", dry_run=True)
    with pytest.raises(ValidationError):
        ledfx.import_ledfx(store, "[]", dry_run=True)


def test_import_invalid_e131_settings_reported(store):
    cfg = {"devices": [{"id": "bad", "type": "e131",
                        "config": {"name": "Bad", "ip_address": "10.0.0.9", "pixel_count": 200,
                                   "universe": 1, "universe_size": 510, "channel_offset": 20}}]}
    plan = ledfx.import_ledfx(store, cfg, dry_run=True)
    assert plan["counts"]["devices"] == 0
    assert plan["unsupported"][0]["id"] == "bad"
    assert "incompatible configuration" in plan["unsupported"][0]["reason"]


def test_audit_host_missing_and_found(store, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("LEDFX_CONFIG", raising=False)
    report = ledfx.audit_host()
    assert report["found"] is False
    assert report["inventory"] is None
    assert "no ledfx" in report["note"].lower()
    # found config: inventory without leaking credentials
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({**sample_config(), "api_key": "top-secret-key"}))
    monkeypatch.setenv("LEDFX_CONFIG", str(cfg_path))
    report = ledfx.audit_host()
    assert report["found"] is True
    inv = report["inventory"]
    assert inv["configuration_version"] == "2.3.6"
    assert inv["device_types"]["wled"] == 1
    assert inv["device_types"]["e131"] == 3
    assert inv["device_types"]["dummy"] == 1
    dump = json.dumps(report)
    assert "top-secret-key" not in dump and "super-secret-password" not in dump


def test_discovery_returns_structure_without_raising():
    result = discovery.discover_wled(timeout=0.3)
    assert set(result) == {"devices", "errors", "timeout_s"}
    assert isinstance(result["devices"], list)
    assert isinstance(result["errors"], list)


def test_probe_wled_http_unreachable_is_safe():
    info = discovery.probe_wled_http("127.0.0.1", timeout=0.2)
    assert info["reachable"] is False
    assert "error" in info
