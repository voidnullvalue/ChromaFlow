"""Fixture roles, derived capabilities, API round-trip and catalog exposure."""

from __future__ import annotations

from fastapi.testclient import TestClient
from pydantic import ValidationError as PydanticError

from chromaflow.api import create_app
from chromaflow.capabilities import fixture_capabilities, resolve_role
from chromaflow.engine import Engine
from chromaflow.models import FIXTURE_ROLES, Fixture
from chromaflow.storage import Store


def _fixture(**kw):
    base = {"id": "f", "name": "F", "device_id": "d"}
    base.update(kw)
    return Fixture.model_validate(base)


def test_fixture_model_accepts_all_roles_and_rejects_unknown():
    for role in FIXTURE_ROLES:
        f = _fixture(role=role)
        assert f.role == role
    assert _fixture().role == "auto"
    import pytest
    with pytest.raises(PydanticError):
        _fixture(role="spotlight")


def test_capabilities_resolve_auto_roles_for_profiles_and_geometries():
    # single emitter profile, no coverage
    caps = fixture_capabilities(_fixture(profile="point-rgb", pixel_count=1))
    assert caps["role"] == "emitter" and caps["single_emitter"] and not caps["spatial"]
    assert caps["kind"] == "unknown" and caps["channels"] == "RGB" and caps["pixels"] == 1

    # point geometry on a single emitter
    pl_point = {"geometry": {"type": "point"}, "position": [0, 0, 0], "rotation": [0, 0, 0]}
    caps = fixture_capabilities(_fixture(profile="point-rgbw", pixel_count=1), pl_point)
    assert caps["role"] == "emitter" and caps["kind"] == "point" and caps["channels"] == "RGBW"

    # coverage with area sampling turns a single emitter into a wash
    pl_area = {"geometry": {"type": "point"}, "coverage": {"center": [0, 0, 0], "size": [1, 1, 1],
                                                         "sampling": "area"}}
    assert fixture_capabilities(_fixture(profile="point-rgb", pixel_count=1), pl_area)["role"] == "wash"
    assert fixture_capabilities(_fixture(profile="point-rgb", pixel_count=1), pl_area)["area_average"]
    # centre sampling stays an emitter
    pl_center = {**pl_area, "coverage": {"center": [0, 0, 0], "size": [1, 1, 1], "sampling": "center"}}
    assert fixture_capabilities(_fixture(profile="point-rgb", pixel_count=1), pl_center)["role"] == "emitter"

    # matrix plane / cylinder
    for shape in ("plane", "cylinder"):
        pl = {"geometry": {"type": "matrix", "shape": shape}}
        caps = fixture_capabilities(_fixture(profile="pixel-rgb", pixel_count=64), pl)
        assert caps["role"] == "matrix" and caps["kind"] == "matrix" and caps["spatial"]

    # strip / polyline / ring -> addressable
    for gtype, extra in (("strip", {"length": 2.0}), ("polyline", {"points": [[0, 0, 0], [1, 0, 0]]}),
                         ("ring", {"radius": 0.5})):
        caps = fixture_capabilities(_fixture(profile="pixel-rgb", pixel_count=8),
                                    {"geometry": {"type": gtype, **extra}})
        assert caps["role"] == "addressable" and caps["kind"] == ({"strip": "strip", "polyline": "polyline",
                                                                    "ring": "ring"}[gtype])

    # coverage on a non-matrix (e.g. sphere with pixels) -> wash
    caps = fixture_capabilities(_fixture(profile="pixel-rgb", pixel_count=12),
                                {"geometry": {"type": "sphere", "radius": 1.0},
                                 "coverage": {"center": [0, 0, 0], "size": [1, 1, 1]}})
    assert caps["role"] == "wash" and caps["kind"] == "area"

    # spatial without specific geometry -> decorative; single pixel profile-less -> emitter
    caps = fixture_capabilities(_fixture(profile="pixel-rgb", pixel_count=4))
    assert caps["role"] == "decorative" and caps["spatial"]
    assert fixture_capabilities(_fixture(profile="pixel-rgb", pixel_count=1))["role"] == "emitter"

    # explicit roles override auto
    f = _fixture(profile="pixel-rgb", pixel_count=8, role="accent")
    assert resolve_role(f, {"geometry": {"type": "matrix"}}) == "accent"
    assert fixture_capabilities(f)["area_average"] is False
    assert fixture_capabilities(_fixture(role="projector", profile="point-rgb", pixel_count=1))["area_average"] is True


def test_api_fixture_role_roundtrip_and_catalog_lists_roles(tmp_path):
    store = Store(tmp_path / "cap.db")
    try:
        app = create_app(store=store, engine=Engine(store, send_enabled=False), start_loop=False,
                         start_mqtt=False)
        with TestClient(app) as client:
            cat = client.get("/api/catalog").json()
            assert cat["fixture_roles"] == list(FIXTURE_ROLES)
            assert {"auto", "addressable", "matrix", "emitter", "wash", "projector", "accent",
                    "decorative"} <= set(cat["fixture_roles"])
            # every profile still advertises channels/single_emitter defaults
            for prof in cat["profiles"]:
                assert "channels" in prof and "single_emitter" in prof
            dev = client.post("/api/devices", json={"name": "dev", "protocol": "ddp",
                                                    "host": "127.0.0.1", "pixel_count": 4}).json()
            # default role is auto
            r = client.post("/api/fixtures", json={"name": "f", "device_id": dev["id"],
                                                   "profile": "pixel-rgb", "pixel_count": 4})
            assert r.status_code == 200 and r.json()["role"] == "auto"
            fid = r.json()["id"]
            # update role and read back
            r = client.put(f"/api/fixtures/{fid}", json={**r.json(), "role": "matrix"})
            assert r.status_code == 200 and r.json()["role"] == "matrix"
            assert client.get(f"/api/fixtures/{fid}").json()["role"] == "matrix"
            # invalid role rejected
            bad = client.put(f"/api/fixtures/{fid}", json={**r.json(), "role": "spotlight"})
            assert bad.status_code == 400
    finally:
        store.close()
