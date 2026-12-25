"""FastAPI REST + WebSocket control plane for ChromaFlow."""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import logging
import os
import tempfile
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__, discovery
from . import archive as media_archive
from . import effects as fx
from . import geometry as geo
from .capabilities import fixture_capabilities
from .compositor import CompositorError
from .engine import Engine, EngineError
from .geometry import GeometryError
from .ledfx import audit_host, import_ledfx
from .ledfx_effects import parse_css_gradient
from .media import (
    EXTENSIONS,
    FORMAT_MIME,
    MAX_UPLOAD_BYTES,
    MediaError,
    MediaLibrary,
    builtin_png,
    check_name,
    is_builtin,
)
from .models import ENTITY_MODELS, FIXTURE_ROLES, PROFILES, ValidationError, validate_model
from .mqtt import MqttBridge
from .storage import SCHEMA_VERSION, Conflict, NotFound, Store

_LOGGER = logging.getLogger("chromaflow.api")

LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}
KINDS = tuple(ENTITY_MODELS.keys())
WS_SEND_TIMEOUT_S = 10.0  # a client that cannot take one message in this time is dropped


# --------------------------------------------------------------------------- request schemas


class EngineSceneReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scene_id: str
    transition: dict[str, Any] | None = None


class BrightnessReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: float = Field(ge=0.0, le=1.0)


class BlackoutReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool


class TestReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device_id: str
    mode: str = "fill"
    color: Any = "#ffffff"
    pixel_index: int = 0
    duration_s: float = 2.0


class EffectParamReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assignment_index: int = Field(default=0, ge=0, le=999)
    layer: int = Field(default=0, ge=0, le=999)
    param: str
    value: Any


class PlaylistReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    playlist_id: str


class PreviewSceneReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scene_id: str | None = None
    scene: dict[str, Any] | None = None
    t: float | None = Field(default=None, ge=-1e9, le=1e9)  # bounds also reject NaN/Infinity


class PreviewEffectReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    effect: dict[str, Any]
    group_ids: list[str] | None = None
    t: float | None = Field(default=None, ge=-1e9, le=1e9)  # bounds also reject NaN/Infinity


class SpaceOutputsReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool


class LiveEffectReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    effect: dict[str, Any] | None = None
    effect_id: str | None = None
    space_id: str | None = None
    device_id: str | None = None
    group_ids: list[str] | None = None
    brightness: float = Field(default=1.0, ge=0.0, le=1.0)
    enable_outputs: bool = True


class LedfxImportReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    config: Any
    dry_run: bool = True
    confirm: bool = False
    overwrite: bool = False


class GradientReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gradient: str = Field(min_length=1, max_length=8000)
    name: str = Field(default="Imported gradient", min_length=1, max_length=120)
    id: str | None = None
    save: bool = False


class ConfigImportReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    config: dict[str, Any]
    dry_run: bool = True
    confirm: bool = False


class SyntheticTestReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pattern: Literal["music", "pulse", "tone", "sweep"] = "music"
    bpm: float = Field(default=120.0, ge=40.0, le=220.0)
    tone_hz: float = Field(default=440.0, ge=20.0, le=16000.0)
    duration_s: float = Field(default=10.0, ge=1.0, le=120.0)


class RestoreReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str


class DiscoverReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timeout_s: float = Field(default=2.5, ge=0.5, le=10.0)


# --------------------------------------------------------------------------- helpers


def _validate_scene_draft(store: Store, payload: dict[str, Any]) -> dict[str, Any]:
    scene = validate_model("scenes", payload)
    snap = store.view()
    for a in scene["assignments"]:
        if a["group_id"] not in snap["groups"]:
            raise ValidationError(f"scene references unknown group {a['group_id']!r}")
        eff = snap["effects"].get(a["effect_id"])
        if eff is None:
            raise ValidationError(f"scene references unknown effect {a['effect_id']!r}")
        for lk, ov in (a.get("overrides") or {}).items():
            if not str(lk).isdigit():
                raise ValidationError("override keys must be layer indices")
            li = int(lk)
            if li < 0 or li >= len(eff["layers"]):
                raise ValidationError(f"override layer {li} out of range")
            merged = dict(eff["layers"][li].get("params") or {})
            merged.update(ov)
            fx.validate_params(eff["layers"][li]["type"], merged)
    return scene


def _redacted_settings(settings: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(settings))
    out["has_api_token"] = bool(out.get("api_token"))
    out["api_token"] = ""
    mqtt = out.get("mqtt") or {}
    mqtt["password_set"] = bool(mqtt.get("password"))
    mqtt["password"] = ""
    out["mqtt"] = mqtt
    return out


def _request_is_local(host: str | None) -> bool:
    return (host or "") in LOCAL_HOSTS


def _request_is_lan(host: str | None) -> bool:
    """True for explicitly private LAN/overlay source ranges (not test/docs ranges)."""
    raw = (host or "").split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if ip.is_loopback:
        return True
    if ip.is_unspecified:
        return False
    nets = (
        ipaddress.ip_network("10.0.0.0/8"),
        ipaddress.ip_network("172.16.0.0/12"),
        ipaddress.ip_network("192.168.0.0/16"),
        ipaddress.ip_network("169.254.0.0/16"),
        ipaddress.ip_network("100.64.0.0/10"),  # Tailscale / CGNAT overlay
        ipaddress.ip_network("fc00::/7"),       # IPv6 ULA
        ipaddress.ip_network("fe80::/10"),      # IPv6 link-local
    )
    return any(ip.version == net.version and ip in net for net in nets)


def _authorize(store: Store, host: str | None, token: str | None, *, trust_lan: bool = False) -> tuple[bool, str]:
    if _request_is_local(host):
        return True, ""
    if trust_lan and _request_is_lan(host):
        return True, ""
    configured = (store.get_settings().get("api_token") or "").strip()
    if not configured:
        return False, "remote access requires api_token to be configured"
    if not token:
        return False, "missing API token"
    if not hmac.compare_digest(str(token), configured):
        return False, "invalid API token"
    return True, ""


def demo_items() -> list[tuple[str, dict[str, Any]]]:
    """Demo room configuration with output disabled so it is preview-only by default."""
    items: list[tuple[str, dict[str, Any]]] = [
        ("devices", {
            "id": "demo-ddp", "name": "Demo DDP Controller (output disabled)",
            "protocol": "ddp", "host": "127.0.0.1", "port": 4048, "pixel_count": 232,
            "channels": "RGB", "output_enabled": False, "tags": ["demo"],
        }),
        ("devices", {
            "id": "demo-sacn", "name": "Demo sACN Projector (output disabled)",
            "protocol": "sacn", "host": "127.0.0.1", "port": 5568, "pixel_count": 1,
            "channels": "RGB", "output_enabled": False, "multicast": False,
            "tags": ["demo"],
        }),
        ("fixtures", {
            "id": "demo-strip", "name": "Demo Ceiling Strip", "device_id": "demo-ddp",
            "profile": "pixel-rgb", "pixel_count": 120, "start_pixel": 0,
        }),
        ("fixtures", {
            "id": "demo-matrix", "name": "Demo Back Wall Matrix", "device_id": "demo-ddp",
            "profile": "pixel-rgb", "pixel_count": 64, "start_pixel": 120,
        }),
        ("fixtures", {
            "id": "demo-ring", "name": "Demo Ceiling Ring", "device_id": "demo-ddp",
            "profile": "pixel-rgb", "pixel_count": 48, "start_pixel": 184,
        }),
        ("fixtures", {
            "id": "demo-par", "name": "Demo Water Projector", "device_id": "demo-sacn",
            "profile": "point-rgb", "pixel_count": 1, "start_pixel": 0,
        }),
        ("spaces", {
            "id": "demo-room", "name": "Demo Living Room", "width": 5.0, "height": 3.0,
            "depth": 4.0, "origin": [0.0, 0.0, 0.0], "yaw": 0.0, "grid_size": 0.25, "snap": True,
        }),
        ("placements", {
            "id": "demo-pl-strip", "fixture_id": "demo-strip", "space_id": "demo-room",
            "position": [2.5, 2.78, 0.35], "rotation": [0.0, 0.0, 0.0],
            "geometry": {"type": "strip", "length": 4.4},
        }),
        ("placements", {
            "id": "demo-pl-matrix", "fixture_id": "demo-matrix", "space_id": "demo-room",
            "position": [2.5, 1.8, 3.94], "rotation": [0.0, 0.0, 0.0],
            "geometry": {"type": "matrix", "rows": 8, "cols": 8, "width": 1.5, "height": 1.5,
                         "start_corner": "top-left", "order": "row", "serpentine": True},
        }),
        ("placements", {
            "id": "demo-pl-ring", "fixture_id": "demo-ring", "space_id": "demo-room",
            "position": [2.5, 2.72, 2.0], "rotation": [0.0, 0.0, 0.0],
            "geometry": {"type": "ring", "radius": 0.6, "axis": "y", "start_angle": 0.0,
                         "clockwise": False},
        }),
        ("placements", {
            "id": "demo-pl-par", "fixture_id": "demo-par", "space_id": "demo-room",
            "position": [2.5, 0.15, 3.6], "rotation": [0.0, 0.0, 0.0],
            "geometry": {"type": "point"},
            "coverage": {"center": [2.5, 2.55, 1.6], "size": [1.6, 0.1, 1.4], "sampling": "area"},
        }),
        ("groups", {
            "id": "demo-group-all", "name": "Demo: Whole Room",
            "members": [{"fixture_id": "demo-strip"}, {"fixture_id": "demo-matrix"},
                        {"fixture_id": "demo-ring"}, {"fixture_id": "demo-par"}],
        }),
        ("groups", {
            "id": "demo-group-warm", "name": "Demo: Warm Accents",
            "members": [{"fixture_id": "demo-strip"}, {"fixture_id": "demo-par"}],
        }),
        ("groups", {
            "id": "demo-group-wall", "name": "Demo: Back Wall",
            "members": [{"fixture_id": "demo-matrix"}, {"fixture_id": "demo-ring"}],
        }),
    ]
    scenes = [
        ("Ocean Evening", "preset-deep-ocean", 0.9),
        ("Aurora Drift", "preset-aurora-wave", 0.9),
        ("Top to Bottom Sweep", "preset-top-down-sweep", 1.0),
        ("Fireplace", "preset-fireplace", 1.0),
    ]
    for i, (name, effect_id, mb) in enumerate(scenes):
        items.append(("scenes", {
            "id": f"demo-scene-{['ocean', 'aurora', 'sweep', 'fire'][i]}",
            "name": name,
            "assignments": [{"group_id": "demo-group-all", "effect_id": effect_id,
                             "priority": 0, "brightness": 1.0}],
            "master_brightness": mb,
            "transition": {"type": "crossfade", "duration": 0.8},
        }))
    items.append(("playlists", {
        "id": "demo-playlist", "name": "Demo Showcase", "loop": True,
        "items": [{"scene_id": f"demo-scene-{k}", "duration_s": 12.0}
                  for k in ("ocean", "aurora", "sweep", "fire")],
    }))
    return items


# --------------------------------------------------------------------------- app factory


def create_app(*, db_path: str | os.PathLike[str] | None = None,
               data_dir: str | os.PathLike[str] | None = None,
               store: Store | None = None, engine: Engine | None = None,
               start_loop: bool = True, start_mqtt: bool = True,
               frontend_dir: str | os.PathLike[str] | None = None,
               trust_lan: bool = False) -> FastAPI:
    owns_store = store is None
    if store is None:
        if db_path is None:
            base = Path(data_dir or os.environ.get("CHROMAFLOW_DATA_DIR") or (Path.home() / ".local" / "share" / "chromaflow"))
            base.mkdir(parents=True, exist_ok=True)
            db_path = base / "chromaflow.db"
        store = Store(db_path)
    if engine is None:
        engine = Engine(store)
    mqtt_bridge = MqttBridge(engine, store)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task: asyncio.Task | None = None
        stopping = asyncio.Event()

        async def _bridge_ticker() -> None:
            # Starting/stopping an MQTT client can block for seconds (joining a thread that is stuck
            # connecting), so it runs in a worker thread and never stalls the render loop. The task
            # is asked to finish instead of being cancelled: cancelling would abandon that thread.
            loop = asyncio.get_running_loop()

            def step() -> None:
                mqtt_bridge.sync(loop)
                mqtt_bridge.publish_state()

            while not stopping.is_set():
                try:
                    await asyncio.to_thread(step)
                except Exception as exc:  # noqa: BLE001
                    mqtt_bridge.last_error = str(exc)
                try:
                    await asyncio.wait_for(stopping.wait(), 0.25)
                except TimeoutError:
                    pass

        # Everything after this point is torn down again even when startup itself fails.
        try:
            if owns_store:
                store.reopen()
            try:
                engine.audio.apply_settings(store.get_settings().get("audio"))
            except Exception as exc:  # noqa: BLE001 - audio is optional; never block startup
                _LOGGER.warning("audio startup failed: %s", exc)
            if start_loop:
                engine.start_loop()
            if start_mqtt:
                task = asyncio.create_task(_bridge_ticker(), name="chromaflow-mqtt")
            yield
        finally:
            # Remote commands first, then outputs/audio/sockets, then the database.
            stopping.set()
            if task is not None:
                await asyncio.gather(task, return_exceptions=True)
            await asyncio.to_thread(mqtt_bridge.close)
            await engine.stop_loop()
            if owns_store:
                store.close()

    app = FastAPI(title="ChromaFlow", version=__version__, lifespan=lifespan)
    app.state.store = store
    app.state.engine = engine
    app.state.mqtt = mqtt_bridge
    app.state.start_loop = start_loop

    # ------------------------------------------------------------------ error handling

    @app.exception_handler(ValidationError)
    async def _on_validation(request: Request, exc: ValidationError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(MediaError)
    async def _on_media_error(request: Request, exc: MediaError):
        return JSONResponse(status_code=exc.status, content={"detail": str(exc)})

    @app.exception_handler(NotFound)
    async def _on_notfound(request: Request, exc: NotFound):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(Conflict)
    async def _on_conflict(request: Request, exc: Conflict):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(EngineError)
    async def _on_engine_error(request: Request, exc: EngineError):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(CompositorError)
    async def _on_compositor_error(request: Request, exc: CompositorError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(GeometryError)
    async def _on_geometry_error(request: Request, exc: GeometryError):
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def _on_request_validation(request: Request, exc: RequestValidationError):
        # Without the rejected input: it may be a credential, or NaN (which cannot be serialised).
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.exception_handler(Exception)
    async def _on_unexpected(request: Request, exc: Exception):
        # The traceback is logged by the server; clients get the same JSON shape as other errors.
        return JSONResponse(status_code=500, content={"detail": "internal server error"})

    @app.exception_handler(StarletteHTTPException)
    async def _on_http(request: Request, exc: StarletteHTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    # ------------------------------------------------------------------ auth middleware

    @app.middleware("http")
    async def _auth_middleware(request: Request, call_next):
        path = request.url.path
        if path.startswith("/api") or path.startswith("/ws"):
            host = request.client.host if request.client else ""
            token = request.headers.get("x-api-token")
            auth = request.headers.get("authorization", "")
            if not token and auth.lower().startswith("bearer "):
                token = auth[7:].strip()
            allowed, reason = _authorize(store, host, token, trust_lan=trust_lan)
            if not allowed:
                return JSONResponse(status_code=403, content={"detail": reason})
        return await call_next(request)

    # ------------------------------------------------------------------ core

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
            "loop_running": engine.loop_running,
        }

    @app.get("/api/catalog")
    def catalog():
        profiles = [{"id": k, **v} for k, v in PROFILES.items()]
        palettes = [{"id": k, "name": v["name"], "stops": v["stops"], "builtin": True}
                    for k, v in fx.PALETTES.items()]
        custom = store.view()["palettes"]
        palettes += [{"id": pid, "name": custom[pid]["name"], "stops": stops, "builtin": False}
                     for pid, stops in fx.custom_palette_map(custom).items()]
        geometry_types = [
            {"type": "point", "label": "Point / wash (single emitter)", "params": []},
            {"type": "strip", "label": "Linear strip", "params": [
                {"name": "length", "label": "Length", "type": "number", "default": 1.0,
                 "min": 0.01, "max": 100.0, "step": 0.05, "unit": "m"}]},
            {"type": "matrix", "label": "Matrix panel", "params": [
                {"name": "rows", "label": "Rows", "type": "int", "default": 8, "min": 1, "max": 200},
                {"name": "cols", "label": "Columns", "type": "int", "default": 8, "min": 1, "max": 200},
                {"name": "width", "label": "Width", "type": "number", "default": 1.0, "min": 0.01,
                 "max": 100.0, "step": 0.05, "unit": "m"},
                {"name": "height", "label": "Height", "type": "number", "default": 1.0, "min": 0.01,
                 "max": 100.0, "step": 0.05, "unit": "m"},
                {"name": "start_corner", "label": "Start corner", "type": "select", "default": "top-left",
                 "options": [{"value": c, "label": c} for c in ("top-left", "top-right", "bottom-left", "bottom-right")]},
                {"name": "order", "label": "Scan order", "type": "select", "default": "row",
                 "options": [{"value": "row", "label": "Row major"}, {"value": "column", "label": "Column major"}]},
                {"name": "serpentine", "label": "Serpentine wiring", "type": "bool", "default": False},
                {"name": "shape", "label": "Matrix shape", "type": "select", "default": "plane",
                 "options": [{"value": "plane", "label": "Flat plane"}, {"value": "cylinder", "label": "Cylinder"}]},
                {"name": "radius", "label": "Cylinder radius", "type": "number", "default": 0.5, "min": 0.01,
                 "max": 100.0, "step": 0.05, "unit": "m"},
                {"name": "arc", "label": "Wrap angle", "type": "number", "default": 360.0, "min": 1.0,
                 "max": 360.0, "step": 5.0, "unit": "°"},
            ]},
            {"type": "ring", "label": "Ring", "params": [
                {"name": "radius", "label": "Radius", "type": "number", "default": 0.5, "min": 0.01,
                 "max": 100.0, "step": 0.05, "unit": "m"},
                {"name": "axis", "label": "Axis", "type": "select", "default": "y",
                 "options": [{"value": "x", "label": "X"}, {"value": "y", "label": "Y"}, {"value": "z", "label": "Z"}]},
                {"name": "start_angle", "label": "Start angle", "type": "number", "default": 0.0,
                 "min": -360.0, "max": 360.0, "step": 5.0, "unit": "°"},
                {"name": "clockwise", "label": "Clockwise", "type": "bool", "default": False},
            ]},
            {"type": "sphere", "label": "Sphere / decorative", "params": [
                {"name": "radius", "label": "Radius", "type": "number", "default": 0.5, "min": 0.01,
                 "max": 100.0, "step": 0.05, "unit": "m"}]},
            {"type": "polyline", "label": "Custom polyline", "params": [
                {"name": "points", "label": "Waypoints [x,y,z]…", "type": "points", "default": [[0, 0, 0], [1, 0, 0]]}]},
            {"type": "points", "label": "Custom points", "params": [
                {"name": "points", "label": "Points [x,y,z]…", "type": "points", "default": []}]},
        ]
        return {
            "version": __version__,
            "profiles": profiles,
            "fixture_roles": list(FIXTURE_ROLES),
            "palettes": palettes,
            "generators": fx.generator_catalog(),
            "geometry_types": geometry_types,
            "coordinate_modes": [
                {"value": "world", "label": "World (shared coordinates across all rooms)"},
                {"value": "group", "label": "Group rooms (union of target rooms, stable scale)"},
                {"value": "fixture", "label": "Fixture local (each fixture fills its long axis)"},
            ],
            "blend_modes": fx.BLEND_MODES,
            "directions": fx.DIRECTION_OPTIONS,
            "transitions": [
                {"value": "none", "label": "None"},
                {"value": "fade", "label": "Fade from black"},
                {"value": "crossfade", "label": "Crossfade"},
                {"value": "dissolve", "label": "Dissolve"},
                {"value": "wipe", "label": "Wipe"},
            ],
            "protocols": [
                {"value": "ddp", "label": "DDP (WLED / compatible)", "default_port": 4048},
                {"value": "sacn", "label": "E1.31 / sACN", "default_port": 5568},
            ],
            "entity_kinds": list(KINDS),
        }

    # ------------------------------------------------------------------ CRUD

    def _put(kind: str, entity_id: str | None, body: dict[str, Any]) -> dict[str, Any]:
        payload = dict(body)
        if entity_id is not None:
            if payload.get("id") not in (None, "", entity_id):
                raise ValidationError("body id does not match path id")
            payload["id"] = entity_id
        return store.put(kind, payload)

    for kind in KINDS:

        def _make_list(k: str):
            def _list():
                return store.list_entities(k)
            return _list

        def _make_get(k: str):
            def _get(entity_id: str):
                return store.get(k, entity_id)
            return _get

        def _make_create(k: str):
            def _create(body: dict[str, Any]):
                return _put(k, None, body)
            return _create

        def _make_update(k: str):
            def _update(entity_id: str, body: dict[str, Any]):
                return _put(k, entity_id, body)
            return _update

        def _make_delete(k: str):
            def _delete(entity_id: str):
                store.delete(k, entity_id)
                return {"deleted": f"{k}/{entity_id}"}
            return _delete

        app.add_api_route(f"/api/{kind}", _make_list(kind), methods=["GET"],
                          name=f"list_{kind}")
        app.add_api_route(f"/api/{kind}", _make_create(kind), methods=["POST"],
                          name=f"create_{kind}")
        app.add_api_route(f"/api/{kind}/{{entity_id}}", _make_get(kind), methods=["GET"],
                          name=f"get_{kind}")
        app.add_api_route(f"/api/{kind}/{{entity_id}}", _make_update(kind), methods=["PUT"],
                          name=f"update_{kind}")
        app.add_api_route(f"/api/{kind}/{{entity_id}}", _make_delete(kind), methods=["DELETE"],
                          name=f"delete_{kind}")

    @app.post("/api/palettes/from-gradient")
    def palette_from_gradient(req: GradientReq):
        """Turn a CSS ``linear-gradient(...)`` (e.g. a LedFx gradient) into a custom palette.

        Without ``save`` this is a preview: nothing is stored. With ``save`` the palette is created (or, with
        ``id`` of an existing palette, replaced).
        """
        try:
            colors, positions = parse_css_gradient(req.gradient)
        except ValueError as exc:
            raise ValidationError(f"gradient: {exc}") from exc
        doc: dict[str, Any] = {"name": req.name, "colors": colors, "positions": positions}
        if req.id:
            doc["id"] = req.id
        if not req.save:
            preview = validate_model("palettes", doc)
            if not req.id:
                preview.pop("id", None)
            return {"saved": False, "palette": preview, "stops": fx.custom_palette_map([{**preview, "id": "p"}])["p"]}
        saved = store.put("palettes", doc)
        return {"saved": True, "palette": saved, "stops": fx.custom_palette_map([saved])[saved["id"]]}

    # ------------------------------------------------------------------ engine control

    @app.get("/api/engine/state")
    def engine_state():
        return engine.state()

    @app.post("/api/engine/scene")
    def engine_scene(req: EngineSceneReq):
        return engine.activate_scene(req.scene_id, transition=req.transition)

    @app.post("/api/engine/scenes/{scene_id}/activate")
    def engine_scene_activate(scene_id: str, transition: dict[str, Any] | None = None):
        return engine.activate_scene(scene_id, transition=transition)

    @app.post("/api/engine/stop")
    def engine_stop():
        return engine.stop_scene()

    @app.post("/api/engine/pause")
    def engine_pause():
        return engine.pause()

    @app.post("/api/engine/resume")
    def engine_resume():
        return engine.resume()

    @app.post("/api/engine/blackout")
    def engine_blackout(req: BlackoutReq):
        return engine.set_blackout(req.enabled)

    @app.post("/api/engine/release")
    def engine_release():
        return engine.release_all()

    @app.put("/api/engine/brightness")
    def engine_brightness(req: BrightnessReq):
        store.set_settings({"master_brightness": req.value})
        return engine.state()

    @app.post("/api/engine/playlist")
    def engine_playlist(req: PlaylistReq):
        return engine.play_playlist(req.playlist_id)

    @app.post("/api/engine/playlists/{playlist_id}/play")
    def engine_playlist_play(playlist_id: str):
        return engine.play_playlist(playlist_id)

    @app.post("/api/engine/playlist/next")
    def engine_playlist_next():
        return engine.next_playlist_item()

    @app.post("/api/engine/playlist/prev")
    def engine_playlist_prev():
        return engine.previous_playlist_item()

    @app.post("/api/engine/playlist/stop")
    def engine_playlist_stop():
        return engine.stop_playlist()

    @app.post("/api/engine/test")
    def engine_test(req: TestReq):
        return engine.start_test(req.device_id, mode=req.mode, color=req.color,
                                 pixel_index=req.pixel_index, duration_s=req.duration_s)

    @app.delete("/api/engine/test")
    def engine_test_stop(device_id: str | None = None):
        return engine.stop_test(device_id)

    @app.put("/api/spaces/{space_id}/outputs")
    def space_outputs(space_id: str, req: SpaceOutputsReq):
        snap = store.view()
        if space_id not in snap["spaces"]:
            raise NotFound(f"space {space_id} not found")
        fixture_ids = {pl["fixture_id"] for pl in snap["placements"].values() if pl["space_id"] == space_id}
        device_ids = sorted({
            snap["fixtures"][fid]["device_id"] for fid in fixture_ids
            if fid in snap["fixtures"] and snap["fixtures"][fid]["device_id"] in snap["devices"]
        })
        updates = []
        for did in device_ids:
            dev = snap["devices"][did]
            if bool(dev.get("output_enabled", True)) != req.enabled:
                updates.append(("devices", {**dev, "output_enabled": req.enabled}))
        if updates:
            store.put_many(updates)
        after = store.view()
        return {
            "space_id": space_id,
            "enabled": req.enabled,
            "devices": [
                {"id": did, "name": after["devices"][did]["name"],
                 "output_enabled": bool(after["devices"][did].get("output_enabled", True))}
                for did in device_ids
            ],
        }

    @app.post("/api/engine/live-effect")
    def engine_live_effect(req: LiveEffectReq):
        snap = store.view()
        if (req.effect is None) == (req.effect_id is None):
            raise ValidationError("provide exactly one of effect or effect_id")
        if req.effect_id is not None:
            effect = snap["effects"].get(req.effect_id)
            if effect is None:
                raise NotFound(f"effect {req.effect_id} not found")
        else:
            effect = validate_model("effects", req.effect or {})
            fx.validate_effect(effect, store.view()["palettes"])
        target_kinds = int(bool(req.space_id)) + int(bool(req.device_id)) + int(bool(req.group_ids))
        if target_kinds > 1:
            raise ValidationError("provide at most one of space_id, device_id or group_ids")
        meta: dict[str, Any] = {"kind": "all"}
        if req.space_id:
            if req.space_id not in snap["spaces"]:
                raise NotFound(f"space {req.space_id} not found")
            fixture_ids = sorted({pl["fixture_id"] for pl in snap["placements"].values()
                                  if pl["space_id"] == req.space_id})
            meta = {"kind": "space", "space_id": req.space_id}
        elif req.device_id:
            if req.device_id not in snap["devices"]:
                raise NotFound(f"device {req.device_id} not found")
            fixture_ids = sorted(fid for fid, fix in snap["fixtures"].items()
                                 if fix["device_id"] == req.device_id)
            meta = {"kind": "device", "device_id": req.device_id}
        elif req.group_ids:
            fids: set[str] = set()
            for gid in req.group_ids:
                group = snap["groups"].get(gid)
                if group is None:
                    raise ValidationError(f"unknown group {gid!r}")
                fids.update(m["fixture_id"] for m in group["members"])
            fixture_ids = sorted(fid for fid in fids if fid in snap["fixtures"])
            meta = {"kind": "groups", "group_ids": list(req.group_ids)}
        else:
            fixture_ids = sorted({pl["fixture_id"] for pl in snap["placements"].values()})
            if not fixture_ids:
                fixture_ids = sorted(snap["fixtures"])
            meta = {"kind": "all"}
        if not fixture_ids:
            raise ValidationError("no fixtures matched the live effect target")
        enabled_names: list[str] = []
        if req.enable_outputs:
            device_ids = sorted({
                snap["fixtures"][fid]["device_id"] for fid in fixture_ids
                if fid in snap["fixtures"] and snap["fixtures"][fid]["device_id"] in snap["devices"]
            })
            updates = []
            for did in device_ids:
                dev = snap["devices"][did]
                if not dev.get("output_enabled", True):
                    updates.append(("devices", {**dev, "output_enabled": True}))
                    enabled_names.append(dev["name"])
            if updates:
                store.put_many(updates)
        result = engine.start_live_effect(effect, fixture_ids, brightness=req.brightness, meta=meta)
        result["live_enabled_devices"] = enabled_names
        result["live_fixture_count"] = len(fixture_ids)
        return result

    @app.post("/api/engine/effect-param")
    def engine_effect_param(req: EffectParamReq):
        return engine.set_effect_param(req.assignment_index, req.layer, req.param, req.value)

    @app.delete("/api/engine/effect-param")
    def engine_effect_param_clear(assignment_index: int | None = None):
        return engine.clear_effect_overrides(assignment_index)

    @app.get("/api/engine/pixels")
    def engine_pixels(max_per_fixture: int = Query(default=128, ge=1, le=1024),
                      max_total: int = Query(default=4096, ge=1, le=65536)):
        out = engine.live_pixels(max_per_fixture=max_per_fixture, max_total=max_total)
        return out

    @app.get("/api/diagnostics")
    def diagnostics():
        diag = engine.diagnostics()
        snap = store.view()
        diag["mqtt"] = mqtt_bridge.status()
        diag["audio"] = engine.audio.status(arrays=False)
        diag["store"] = {
            "db_path": str(store.db_path),
            "revision": store.revision,
            "counts": {k: len(snap[k]) for k in KINDS},
            "backups": len(store.list_backups()),
        }
        diag["version"] = __version__
        return diag

    # ------------------------------------------------------------------ spatial geometry for the 3D editor

    @app.get("/api/spaces/{space_id}/geometry")
    def space_geometry(space_id: str, include_world: bool = Query(default=True)):
        snap = store.view()
        space = snap["spaces"].get(space_id)
        if space is None:
            raise NotFound(f"space {space_id} not found")
        comp = engine.compositor
        placements = comp.geometry_map()
        fixtures = snap["fixtures"]
        out: list[dict[str, Any]] = []
        for fid, pl in placements.items():
            if pl["space_id"] != space_id:
                continue
            fix = fixtures.get(fid)
            if fix is None:
                continue
            caps = fixture_capabilities(fix, pl)
            single = caps["single_emitter"]
            cov = pl.get("coverage")
            if single and cov:
                sampling = cov.get("sampling", "center")
                pts = comp.coverage_points(pl, space) if sampling == "area" else comp.coverage_center(pl, space)
                if len(pts) == 0:
                    pts = comp.fixture_world_points(fix, pl, space)
            else:
                pts = comp.fixture_world_points(fix, pl, space)
            out.append({
                "placement_id": pl["id"],
                "fixture_id": fid,
                "fixture_name": fix["name"],
                "device_id": fix["device_id"],
                "profile": fix["profile"],
                "pixel_count": fix["pixel_count"],
                "start_pixel": fix["start_pixel"],
                "reverse": fix["reverse"],
                "position": pl["position"],
                "rotation": pl["rotation"],
                "geometry": pl["geometry"],
                "coverage": cov,
                "visible": pl.get("visible", True),
                "points": np.round(pts, 4).tolist(),
            })
        corners = geo.space_room_corners(space)
        world_corners = np.round(corners, 4).tolist()
        floor_world = np.round(geo.space_outline_world(space), 4).tolist()
        world_spaces = []
        if include_world:
            for sid, sp in snap["spaces"].items():
                world_spaces.append({
                    "id": sid,
                    "name": sp["name"],
                    "current": sid == space_id,
                    "space": sp,
                    "room_corners": np.round(geo.space_room_corners(sp), 4).tolist(),
                    "floor_polygon": np.round(geo.space_outline_world(sp), 4).tolist(),
                })
        return {
            "space": space,
            "placements": out,
            "room_corners": world_corners,
            "floor_polygon": floor_world,
            "world_spaces": world_spaces,
        }

    # ------------------------------------------------------------------ preview (never transmits)

    @app.post("/api/preview/render")
    def preview_render(req: PreviewSceneReq):
        if (req.scene_id is None) == (req.scene is None):
            raise ValidationError("provide exactly one of scene_id or scene")
        snap = store.view()
        settings = store.get_settings()
        t = float(req.t) if req.t is not None else engine._elapsed(engine.clock()) if engine.playing else 0.0
        if req.scene_id is not None:
            scene = snap["scenes"].get(req.scene_id)
            if scene is None:
                raise NotFound(f"scene {req.scene_id} not found")
        else:
            scene = _validate_scene_draft(store, req.scene or {})
        result = engine.compositor.render_preview(scene, t, master_brightness=float(settings.get("master_brightness", 1.0)))
        result.update({"origin": "preview-only", "transmits": False, "scene_id": req.scene_id})
        return result

    @app.post("/api/preview/effect")
    def preview_effect(req: PreviewEffectReq):
        snap = store.view()
        effect = validate_model("effects", req.effect)
        fx.validate_effect(effect, snap["palettes"])
        group_ids = req.group_ids
        if group_ids:
            for gid in group_ids:
                if gid not in snap["groups"]:
                    raise ValidationError(f"unknown group {gid!r}")
        t = float(req.t) if req.t is not None else (engine._elapsed(engine.clock()) if engine.playing else 0.0)
        result = engine.compositor.render_effect_isolated(effect, group_ids, t)
        result.update({"origin": "preview-only", "transmits": False})
        return result

    @app.get("/api/preview/active")
    def preview_active():
        return {"origin": "preview-only", "transmits": False, **engine.live_pixels()}

    # ------------------------------------------------------------------ media library (images / GIFs)

    media_lib: MediaLibrary = engine.compositor.media or MediaLibrary(Path(store.db_path).parent / "media")

    def _media_users() -> dict[str, list[dict[str, str]]]:
        """asset name -> effects whose image layers use it."""
        users: dict[str, list[dict[str, str]]] = {}
        for eid, eff in store.view()["effects"].items():
            for layer in eff.get("layers", []):
                if layer.get("type") == "image":
                    asset = (layer.get("params") or {}).get("asset")
                    if isinstance(asset, str) and asset:
                        entry = {"id": eid, "name": eff.get("name", eid)}
                        if entry not in users.setdefault(asset, []):
                            users[asset].append(entry)
        return users

    @app.get("/api/media/status")
    def media_status():
        return media_lib.status()

    @app.get("/api/media")
    def media_list():
        users = _media_users()
        return [{**m, "used_by": users.get(m["name"], [])} for m in media_lib.list_assets()]

    @app.put("/api/media/{name}")
    async def media_put(name: str, request: Request):
        check_name(name)
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
            raise MediaError(f"file too large; at most {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB", 413)
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise MediaError(f"file too large; at most {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB", 413)
            chunks.append(chunk)
        meta = await asyncio.to_thread(media_lib.save, name, b"".join(chunks), request.headers.get("content-type"))
        return JSONResponse(status_code=200, content={**meta, "used_by": _media_users().get(name, [])})

    @app.get("/api/media/{name}/meta")
    def media_meta(name: str):
        return {**media_lib.meta(name), "used_by": _media_users().get(name, [])}

    @app.get("/api/media/{name}/raw")
    def media_raw(name: str):
        headers = {"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff",
                   "Content-Security-Policy": "default-src 'none'; sandbox"}
        if is_builtin(name):
            return Response(builtin_png(name), media_type="image/png", headers=headers)
        path = media_lib.path_for(name)
        return FileResponse(path, media_type=FORMAT_MIME[EXTENSIONS[name.rpartition(".")[2].lower()]], headers=headers)

    @app.delete("/api/media/{name}")
    def media_delete(name: str):
        media_lib.delete(name)
        return {"deleted": name}

    # ------------------------------------------------------------------ integrations

    @app.post("/api/integrations/ledfx/import")
    def ledfx_import(req: LedfxImportReq):
        return import_ledfx(store, req.config, dry_run=req.dry_run, confirm=req.confirm,
                            overwrite=req.overwrite, media_names=media_lib.names())

    @app.get("/api/integrations/ledfx/audit")
    def ledfx_audit():
        return audit_host()

    @app.post("/api/devices/discover")
    def devices_discover(req: DiscoverReq | None = None):
        timeout = req.timeout_s if req else 2.5
        return discovery.discover_wled(timeout=timeout)

    # ------------------------------------------------------------------ settings / config / backup

    @app.get("/api/settings")
    def get_settings():
        return _redacted_settings(store.get_settings())

    @app.put("/api/settings")
    def put_settings(body: dict[str, Any]):
        if not isinstance(body, dict):
            raise ValidationError("settings payload must be an object")
        patch = dict(body)
        patch.pop("id", None)
        for flag in ("has_api_token", "api_token_set"):
            patch.pop(flag, None)
        clear_token = bool(patch.pop("clear_api_token", False))
        if "api_token" in patch:
            tok = patch["api_token"]
            if clear_token:
                patch["api_token"] = ""
            elif not tok:
                patch.pop("api_token", None)  # keep existing unless explicitly cleared
        elif clear_token:
            patch["api_token"] = ""
        with store.lock:  # nested sections are read-modify-write
            current = store.get_settings()
            if "mqtt" in patch and isinstance(patch["mqtt"], dict):
                m = dict(patch["mqtt"])
                m.pop("password_set", None)
                merged_mqtt = dict(current.get("mqtt") or {})
                if not m.get("password"):
                    m.pop("password", None)
                merged_mqtt.update(m)
                patch["mqtt"] = merged_mqtt
            if "audio" in patch:
                patch["audio"] = _merge_audio(current, patch["audio"])
            updated = store.set_settings(patch)
        if "audio" in patch:
            engine.audio.apply_settings(updated.get("audio"), retry=True)
        return _redacted_settings(updated)

    # ------------------------------------------------------------------ audio

    def _merge_audio(current: dict[str, Any], incoming: Any) -> dict[str, Any]:
        if not isinstance(incoming, dict):
            raise ValidationError("audio settings must be an object")
        merged = dict(current.get("audio") or {})
        merged.update(incoming)
        return merged

    @app.get("/api/audio/settings")
    def get_audio_settings():
        return store.get_settings().get("audio", {})

    @app.put("/api/audio/settings")
    def put_audio_settings(body: dict[str, Any]):
        if not isinstance(body, dict):
            raise ValidationError("audio settings payload must be an object")
        with store.lock:
            updated = store.set_settings({"audio": _merge_audio(store.get_settings(), body)})
        engine.audio.apply_settings(updated.get("audio"), retry=True)
        return updated["audio"]

    @app.get("/api/audio/status")
    def get_audio_status():
        return engine.audio.status()

    @app.get("/api/audio/devices")
    def get_audio_devices():
        return engine.audio.list_devices()

    @app.post("/api/audio/synthetic")
    def post_audio_synthetic(req: SyntheticTestReq):
        """Temporarily drive analysis from the synthetic generator (calibration/testing; not persisted)."""
        engine.audio.start_synthetic_test(pattern=req.pattern, bpm=req.bpm, tone_hz=req.tone_hz,
                                          duration_s=req.duration_s)
        return engine.audio.status(arrays=False)

    @app.delete("/api/audio/synthetic")
    def delete_audio_synthetic():
        engine.audio.stop_synthetic_test()
        return engine.audio.status(arrays=False)

    @app.get("/api/config/export")
    async def config_export(media: bool = False):
        """Versioned JSON export; ``?media=true`` returns a .zip with manifest.json, config.json and media/*."""
        if not media:
            return store.export_config()
        spool = tempfile.SpooledTemporaryFile(max_size=16 * 1024 * 1024)  # noqa: SIM115 - closed by the stream
        try:
            await asyncio.to_thread(store.export_archive, spool, media=media_lib)
        except BaseException:
            spool.close()
            raise
        spool.seek(0)

        def stream():
            try:
                while chunk := spool.read(256 * 1024):
                    yield chunk
            finally:
                spool.close()

        return StreamingResponse(stream(), media_type="application/zip", headers={
            "Content-Disposition": 'attachment; filename="chromaflow-export.zip"', "Cache-Control": "no-store"})

    @app.post("/api/config/import-archive")
    async def config_import_archive(request: Request, dry_run: bool = True, confirm: bool = False):
        """Import a .zip export/backup (raw request body): configuration plus media assets, validated first."""
        if not dry_run and not confirm:
            raise ValidationError("import requires confirm=true when dry_run is false")
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > media_archive.MAX_ARCHIVE_BYTES:
            raise ValidationError("archive is too large")
        spool = tempfile.SpooledTemporaryFile(max_size=16 * 1024 * 1024)  # noqa: SIM115
        try:
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > media_archive.MAX_ARCHIVE_BYTES:
                    raise ValidationError("archive is too large")
                spool.write(chunk)
            spool.seek(0)

            def run():
                arch = media_archive.read_archive(spool)
                return store.import_archive(arch, dry_run=dry_run, before_apply=engine.stop_scene, media=media_lib)

            return await asyncio.to_thread(run)
        finally:
            spool.close()

    @app.post("/api/config/import")
    def config_import(req: ConfigImportReq):
        if not req.dry_run:
            if not req.confirm:
                raise ValidationError("import requires confirm=true when dry_run is false")
        return store.import_config(req.config, dry_run=req.dry_run, before_apply=engine.stop_scene, media=media_lib)

    @app.post("/api/config/backup")
    def config_backup():
        name = store.backup(media=media_lib)
        return {"name": name, "backups": store.list_backups()}

    @app.get("/api/config/backups")
    def config_backups():
        return store.list_backups()

    @app.post("/api/config/restore")
    def config_restore(req: RestoreReq):
        return store.restore(req.name, before_apply=engine.stop_scene, media=media_lib)

    @app.post("/api/demo")
    def load_demo():
        items = demo_items()
        existing = store.view()
        present = [f"{kind}/{doc['id']}" for kind, doc in items if doc["id"] in existing[kind]]
        if present:
            raise Conflict(
                "demo configuration is already loaded or conflicts with existing ids: "
                + ", ".join(present[:5])
            )
        # Preset effects are seeded on a fresh store; ensure any missing presets exist.
        missing_presets = [e for e in fx.preset_effects() if e["id"] not in existing["effects"]]
        for preset in missing_presets:
            items.append(("effects", preset))
        counts = store.put_many(items)
        return {"loaded": True, "counts": counts}

    # ------------------------------------------------------------------ websockets

    async def _ws_stream(websocket: WebSocket, interval: float, payload: Callable[[], dict[str, Any]]) -> None:
        """Push ``payload()`` every ``interval`` seconds until the client leaves or stalls."""
        host = websocket.client.host if websocket.client else ""
        token = websocket.query_params.get("token") or websocket.headers.get("x-api-token")
        allowed, reason = _authorize(store, host, token, trust_lan=trust_lan)
        if not allowed:
            await websocket.close(code=1008, reason=reason)
            return
        await websocket.accept()

        async def _until_disconnect() -> None:
            # Reading is what surfaces a disconnect promptly; it also drains unexpected messages.
            while (await websocket.receive())["type"] != "websocket.disconnect":
                pass

        reader = asyncio.create_task(_until_disconnect())
        try:
            while not reader.done():
                await asyncio.wait_for(websocket.send_json(payload()), WS_SEND_TIMEOUT_S)
                await asyncio.wait({reader}, timeout=interval)
        except (WebSocketDisconnect, RuntimeError, TimeoutError):
            pass
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    @app.websocket("/ws/state")
    async def ws_state(websocket: WebSocket):
        await _ws_stream(websocket, 0.5, lambda: {"type": "state", **engine.state()})

    @app.websocket("/ws/pixels")
    async def ws_pixels(websocket: WebSocket):
        await _ws_stream(websocket, 0.2, lambda: {
            "type": "pixels", **engine.live_pixels(max_per_fixture=128, max_total=2048)})

    # ------------------------------------------------------------------ frontend

    dist = Path(frontend_dir) if frontend_dir else Path(__file__).resolve().parent.parent / "frontend" / "dist"
    index = dist / "index.html"
    if index.is_file():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")
    else:
        @app.get("/")
        def root():
            return JSONResponse({
                "name": "ChromaFlow",
                "version": __version__,
                "frontend": "not built",
                "hint": "Run `npm install && npm run build` in frontend/, then restart.",
                "api": "/api/health",
                "docs": "/docs",
            })

    return app
