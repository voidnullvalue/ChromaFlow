# ChromaFlow usage guide

## Install and run

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
(cd frontend && npm ci && npm run build)
.venv/bin/chromaflow demo            # preview-only demo room (optional)
.venv/bin/chromaflow serve           # http://127.0.0.1:8090
```

Data lives in `~/.local/share/chromaflow/chromaflow.db` unless `--data-dir` or `CHROMAFLOW_DATA_DIR` is set. Stop ChromaFlow before copying the SQLite file; use Backup & config in the UI (or `chromaflow export`) for live-safe JSON exports.

## First steps with real hardware

1. **Devices** — add a device: protocol `ddp` (default UDP 4048, destination ID, offset) or `sacn` (UDP 5568, universe start, universe size, priority, multicast/unicast). Set pixel count and channel order. Keep *Output enabled* off while configuring.
2. **Fixtures** — add logical fixtures under each device, set patch `start_pixel`/`pixel_count` and profile. The patch map shows overlaps and gaps. Fixtures are device-independent; the same effect works across strips, matrices, rings and points.
3. **Spaces** — create a room with dimensions in meters, add each fixture to the room's *All fixtures* group, then drag the fixture from *Unplaced* into the room (or use the numeric placement editor). Choose a geometry template (strip, matrix, ring, sphere, polyline, points), rotation, and optional projected-coverage box for single-emitter fixtures.
4. **Groups** — create spatial selector groups (whole room, ceiling, back wall, warm accents) or explicit members. Scenes target groups, so effects cover arbitrary physical arrangements.
5. **Effects** — pick a preset or build layers: generator, palette, spatial axis/span, cycle duration, blend mode, opacity, keyframes. Preview is rendered server-side with no UDP traffic.
6. **Scenes** — assign effects to groups, set priority (higher wins on overlapping pixels; ties keep list order), brightness, per-assignment param overrides and scene transition. Save, then **Activate**.
7. **Output** — enable the device only after verifying host/port/patch. An identify/test pulse is bounded and exclusive with the active scene for its devices; it restores the scene buffer afterwards.
8. **Diagnostics** — confirm per-device packet counters rise for the active scene and watch errors/skipped frames. A send success only proves kernel acceptance — check the physical fixtures.

## Playback safety

- Output is sent only for devices that are both output-enabled and targeted by the active scene (or a test override).
- **Blackout** sends a black frame / zero-level output for active targets, but does not prove hardware response; receivers fall back on their own timeout. **Release** streams stream-termination/black frames where applicable and disables output for the device.
- Schedules are evaluated with their configured timezone; missed runs after downtime are skipped, not replayed. Autoplay is opt-in.
- MQTT is optional and control-plane only. Retained command messages are ignored on subscribe/reconnect so a restart never activates anything unexpectedly. Supported commands: `scene/set` (id or `off`), `playlist/set`, `brightness/set` 0–100, `pause/set`, `blackout/set`, `release/set` under the configured topic prefix.
- Remote binding requires an API token (`--api-token`, `CHROMAFLOW_API_TOKEN`, or stored via localhost settings). Never expose unauthenticated access to the internet.

## LedFx import

```bash
chromaflow import-ledfx /path/to/ledfx/config.json          # dry run + audit
chromaflow import-ledfx http://192.168.88.26:8888           # or pull read-only from LedFx's API
chromaflow import-ledfx http://192.168.88.26:8888 --apply   # write devices/fixtures into ChromaFlow
```

Supported entries: `ddp`, `wled` (must have `sync_mode: DDP`; imported as DDP realtime), `e131`/`e1_31`. LedFx 2.x list-style virtuals with `[device, start, inclusive_end, reverse]` segments are expanded into fixtures; RGBW is detected from `rgbw_led`; multiple sACN universes on one receiver host are allowed. Dummy virtual-only devices are reported unsupported; motor/laser/specialized virtuals (e.g. Spooboola motors and lasers, Projector Motor) are excluded and listed under `specialized` rather than imported as RGB. All imported devices are created **output-disabled**. The importer never transmits, never writes to the LedFx install, and never copies credentials. Review the dry-run output before `--apply`; stop/release the same endpoints in LedFx before enabling ChromaFlow output. See [docs/LEDFX_AUDIT.md](LEDFX_AUDIT.md) for the real inventory audit.

## API

The UI uses the same REST/WebSocket API under `/api/...`. Highlights:

- Entity CRUD: `/api/{devices,fixtures,spaces,placements,groups,effects,scenes,playlists,schedules}`
- POST `/api/scenes/{id}/activate`, `/api/playlists/{id}/play`, `/api/playlists/stop`, `/api/engine/{pause,resume,blackout,release,brightness}`
- Devices: `/api/devices/{id}/test` (bounded identify), `/api/devices/{id}/release`
- Previews (no transmission): POST `/api/preview/effect`, `/api/preview/scene`, GET `/api/spaces/{id}/geometry`
- Config: GET `/api/export`, POST `/api/import`, GET `/api/backup`, POST `/api/restore`
- Discovery/import: POST `/api/discover/wled`, POST `/api/import/ledfx` (dry-run/apply)
- Settings and status: GET/PUT `/api/settings`, GET `/api/status`, POST `/api/diagnostics/refresh`
- WebSocket `/ws` streams live engine state.

Detailed request/response schemas are described by OpenAPI at `/openapi.json` and `/docs` when the server is running.
