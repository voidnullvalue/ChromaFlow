# ChromaFlow

**A spatially aware, programmable lighting engine for network-connected fixtures.**

ChromaFlow is a self-hosted lighting controller that creates effects in physical space, rather than treating all lights as a single linear pixel strip. Map fixtures approximately in a room, organize them into groups, build layered effects in a visual editor, and play synchronized scenes across heterogeneous DDP and E1.31 (sACN) devices.

It complements LedFx: import compatible LedFx device/virtual definitions (dry-run first, unsupported entries reported), release devices back to other controllers when needed, and create spatial ambient effects without requiring music or firmware changes.

## Features

- **Outputs** — one owned compositor renders scenes and sends DDP (UDP 4048, 10-byte header, RGB/RGBW, 1440-byte packets) and ANSI E1.31/sACN (UDP 5568, multicast/unicast, priority, stream termination, 3-packet termination) from a single process. No competing streams.
- **Spatial model** — multiple rooms sharing one world coordinate frame (origin, yaw, dimensions, grid/snap), rectangular walls or custom polygon footprints (L-shaped/irregular rooms), placements, and geometry templates: strip, matrix (row/column, wiring order, serpentine, start corner; flat plane or cylindrical wrap with radius and wrap angle), ring, sphere, polyline, points (polyline supports optional per-segment LED counts), plus approximate coverage boxes for single-emitter projections. World-coordinate effects normalize across all rooms combined. Three.js editor with perspective/top/front/side views, all-rooms context view, orbit/pan/zoom, move/rotate/scale gizmo, grid snap, numeric edits, multi-select, duplicate, undo/redo, grid frame-selection, and unplaced-fixture inventory.
- **Effects** — reusable layered effects with 30+ deterministic procedural generators (solid, gradient, palette/HSV cycle, breathe, wave, chase, sweep, radial pulse, beams, lightning/storm, plus immersive scenes: aurora curtains, fireworks, meteor showers, rain, vortex, galaxy nebula, matrix rain, laser fans, rising embers, kaleidoscope, DNA helix, confetti, ripple interference, silk/flame curtains, cyber tunnel), 22 palettes, 10 blend modes (normal, add, multiply, screen, mix, overlay, soft light, lighten, darken, difference), 30+ built-in preset scenes (e.g. Midnight Aurora, Fireworks Finale, Rainy Neon, Ember Storm, Deep Space, Laser Club), keyframes, opacity, per-layer parameters, seeds, coordinate modes (fixture/group/world), and server-side packet-free previews.
- **Groups & scenes** — device-independent fixtures grouped by geometry or hand-picked members; scenes assign effects to groups with deterministic priority, brightness, parameter overrides, and transitions (crossfade/fade/dissolve/wipe).
- **Playback** — one-click **Play on outputs** for any effect to all placed fixtures, a room, a group, or a device (auto-enables targeted device outputs; ad-hoc live playback, not persisted); per-device output On/Off toggles and per-room outputs On/Off; playlists with per-item durations and optional looping, time-based schedules (timezone-aware, days, enabled toggle; missed runs are not replayed), optional MQTT control (retained commands ignored on reconnect), engine pause/resume, master brightness, blackout/release with documented fallback behavior, and bounded identify/test playback.
- **Management UI** — Dashboard, Devices & fixtures (patch maps, output enable/release, identify/test, guided setup/calibration wizard), Spaces 3D editor, Groups, Effects designer, Scenes, Automation (playlists, schedules, MQTT, engine, backup/config, remote API token), Diagnostics (frame timing, per-device packet counters, transport errors).
- **Safety** — binds to `127.0.0.1` by default; non-loopback binding refuses to start without an API token. The web UI has a token prompt, stores the token in browser local storage, and sends it on REST and WebSocket requests. Exports and logs exclude credentials. Previews and discovery send no packets. Blackout/release does not prove hardware response; receivers fall back according to their own timeout behavior.
- **Storage** — SQLite entity store with full-graph validation before commit, referential delete protection, configurable data directory, schema version, export/import/backup/restore.

## Quick start

Requires Python 3.11+ (3.13 tested), Node 20+ and npm (frontend build only), Linux. GPL-3.0-only.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
(cd frontend && npm ci && npm run build)

# Load the preview-only demo room, then serve the UI + engine
.venv/bin/chromaflow demo
.venv/bin/chromaflow serve            # http://127.0.0.1:8090
```

Or with make: `make setup`, `make demo`, `make serve`.

Data defaults to `~/.local/share/chromaflow/chromaflow.db` (override with `--data-dir` or `CHROMAFLOW_DATA_DIR`).

To control real fixtures: open **Devices**, edit each device's host/port/protocol/patch, enable output, then **Activate** a scene whose group includes those fixtures. Scenes only transmit for devices that are both output-enabled and targeted by the active scene. Keep `output_enabled` off — and keep the demo on `127.0.0.1` — until you have confirmed your receivers.

### CLI

```
chromaflow serve [--host 127.0.0.1] [--port 8090] [--data-dir DIR] [--api-token TOKEN] [--trust-lan] [--log-level info]
chromaflow demo [--data-dir DIR]
chromaflow import-ledfx PATH_OR_URL [--apply] [--data-dir DIR]
chromaflow export PATH [--data-dir DIR]
chromaflow benchmark [--samples 10000] [--devices 10] [--rooms 4] [--seconds 5] [--target-fps 30]
chromaflow version
```

- `import-ledfx` accepts a local `config.json` or a read-only LedFx URL (`http://host:8888`, which fetches `/api/info` and `/api/config` without transmitting). It handles LedFx 2.x list-style virtuals with inclusive segment ends, `rgbw_led`, per-universe sACN endpoints on a shared host, dummy/virtual-only devices, and excludes motor/laser/specialized virtuals from generic colour import. Imported devices are always created **output-disabled**; reports list every unsupported device, skipped item, specialized channel and warning. Never transmits or modifies the LedFx install. `--apply` writes to the local ChromaFlow DB only.
- For remote (non-loopback) access, provide `--api-token` or `CHROMAFLOW_API_TOKEN`, or configure a token from localhost first. Do not expose unauthenticated control to the public internet.
- `demo` loads a preview-only dataset: all demo devices stay output-disabled and released.

## Testing

```bash
PYTHONPATH= .venv/bin/python -m pytest -q     # backend suite
.venv/bin/ruff check chromaflow tests          # lint
(cd frontend && npm run build)                 # typecheck + production bundle
PYTHONPATH= .venv/bin/python -m chromaflow benchmark  # 10k-sample render benchmark
```

CI (`.github/workflows/ci.yml`) runs the backend suite on Python 3.11 and 3.13, Ruff lint, and the frontend typecheck/build.

## Deployment

- **Systemd**: see [deploy/chromaflow.service](deploy/chromaflow.service) (hardened unit, runs as a dedicated user; enable a LAN bind/token only when needed).
- **Docker / Compose**: `Dockerfile` builds the frontend and runs the package; `docker-compose.yml` uses host networking for mDNS discovery and multicast, with `/data` volume and `CHROMAFLOW_API_TOKEN` required for the `0.0.0.0` bind.
- **Remote access**: set a strong token (Automation → Backup & config, or `chromaflow serve --host 0.0.0.0 --api-token ...`, or `CHROMAFLOW_API_TOKEN`). The UI prompts for the token on 401/403 and sends it on REST/WebSocket requests. For a home LAN where you do not want to enter a token in every browser, add `--trust-lan`: private/loopback/link-local/Tailscale (`100.64.0.0/10`) clients are authorized automatically while public clients still require the token (and are denied if no token is configured).
- See [docs/USAGE.md](docs/USAGE.md) for multi-room setup, calibration workflow, MQTT topics and benchmark results in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

Coverage includes DDP/sACN wire formats and termination, geometry templates, effect determinism and transforms, compositor rules/coordinate modes/device encoding, engine rate limiting/tests/playlists/schedules/transitions/blackout, LedFx import/audit, and the REST API (validation, conflicts, previews, engine control, MQTT settings, export/import/backup).

## Architecture

```
chromaflow/
  models.py       Pydantic entity models + validation (devices, fixtures, spaces, placements, groups, effects, scenes, playlists, schedules, settings)
  storage.py      SQLite JSON entity store, full-graph validation, delete protection, export/backup/restore
  geometry.py     fixture geometry point generation (strip, matrix, ring, sphere, polyline, points) + validation
  effects.py      generator registry, palettes, layered effect rendering, keyframes, presets
  compositor.py   scene compositing (rules, priority, coordinate modes, transitions), device encoding (channel order, gamma, RGBW)
  protocols/      ddp.py, sacn.py — packet build/parse + frame encoders
  transport.py    per-device UDP links, rate-limit skip (never queue), frame encoding, send counters
  engine.py       render loop, playback state, transitions, identify/test overrides, schedules, playlists, blackout/release
  ledfx.py        LedFx config.json import + host audit (read-only)
  discovery.py    read-only WLED mDNS/HTTP probe
  mqtt.py         optional control-plane MQTT bridge
  api.py          FastAPI app: REST, WebSocket live link, static frontend serving
  __main__.py     CLI (serve/demo/import-ledfx/export/version)
frontend/src/
  main.ts, api.ts, store.ts, ui.ts, dom.ts, icons.ts, space3d.ts
  views/          dashboard, devices, spaces, groups, effects, scenes, automation, diagnostics
tests/            pytest suite (protocols, geometry, effects, compositor, engine, api, ledfx)
```

Rendering is linear-light RGB from effect sampling through compositing and master brightness; sRGB encoding happens once in the device encoder, with per-device channel order, gamma and optional RGBW extraction.

## LedFx import notes

LedFx config formats evolve. The importer accepts a LedFx config path or a live LedFx 2.x URL, pulls `/api/config` read-only, and reports unsupported fields instead of guessing. Supported for import: `ddp`, `wled` (treated as DDP, requiring the receiver to be in DDP mode), and `e131`/`e1_31`. DDP endpoints dedupe by `destination_id`, sACN endpoints dedupe by `(host, port, multicast, universe)`, and every imported device is created output-disabled. LedFx 2.x dummy/virtual-only layer devices are reported as unsupported and skipped; specialized channels (such as motor/laser virtuals) are reported separately and kept out of ordinary colour effects. Validate the audit before `--apply`; everything is applied locally and nothing is sent to or changed in LedFx.

## Project status

Core software is implemented and software-verified: backend test suite (106 tests), Ruff lint, frontend typecheck/build, and headless-browser passes over every view including the 3D Spaces editor (multiple rooms, polygon footprint, multi-select, duplicate fixture+placement, undo/redo, and the device setup wizard). The render benchmark meets the 30 FPS budget at 10,000 samples across 10 devices in 4 rooms — see [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

Real hardware data has been pulled read-only from a live LedFx 2.2.1 instance and imported (24 devices, 27 fixtures; all output-disabled) — see [docs/LEDFX_AUDIT.md](docs/LEDFX_AUDIT.md). Imported WLEDs are treated as DDP targets; dummy devices are reported unsupported and Spooboola motor/laser channels are excluded from colour rendering.

**Not yet validated on physical hardware**: generated DDP and E1.31 frames have been checked against codec tests and loopback UDP only — not yet sent to real WLED or sACN receivers. Spooboola firmware channel layout still needs verification, and live LedFx virtuals show specialized channels that need per-device validation before enabling output. See [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the roadmap and open validation items.

## Documentation

- [Product and technical specification](docs/SPECIFICATION.md)
- [Implementation roadmap and acceptance criteria](docs/IMPLEMENTATION_PLAN.md)
- [Usage guide](docs/USAGE.md)
- [LedFx hardware inventory audit](docs/LEDFX_AUDIT.md)
- [Benchmark results](docs/PERFORMANCE.md)

## License

GPL-3.0-only. See [LICENSE](LICENSE).
