# ChromaFlow

**A spatially aware, programmable lighting engine for network-connected fixtures.**

ChromaFlow is a self-hosted lighting controller that creates effects in physical space, rather than treating all lights as a single linear pixel strip. Map fixtures approximately in a room, organize them into groups, build layered effects in a visual editor, and play synchronized scenes across heterogeneous DDP and E1.31 (sACN) devices.

It assimilates LedFx's core ideas and adapts them to space: import compatible LedFx devices, virtuals, scenes, playlists, gradients, presets and a safe audio-settings subset (dry-run first, unsupported entries reported, nothing activated), release devices back to other controllers when needed, analyse audio (synthetic, WAV file, live capture or a Snapcast stream) and drive **audio-reactive effects that radiate through the room from a placed origin**, plus spatial ambient effects that need no music or firmware changes.

## Features

- **Outputs** — one owned compositor renders scenes and sends DDP (UDP 4048, 10-byte header, RGB/RGBW, 1440-byte packets) and ANSI E1.31/sACN (UDP 5568, multicast/unicast, priority, stream termination, 3-packet termination) from a single process. No competing streams.
- **Spatial model** — multiple rooms sharing one world coordinate frame (origin, yaw, dimensions, grid/snap), rectangular walls or custom polygon footprints (L-shaped/irregular rooms), placements, and geometry templates: strip, matrix (row/column, wiring order, serpentine, start corner; flat plane or cylindrical wrap with radius and wrap angle), ring, sphere, polyline, points (polyline supports optional per-segment LED counts), plus approximate coverage boxes for single-emitter projections. World-coordinate effects normalize across all rooms combined. Three.js editor with perspective/top/front/side views, all-rooms context view, orbit/pan/zoom, move/rotate/scale gizmo, grid snap, numeric edits, multi-select, duplicate, undo/redo, grid frame-selection, and unplaced-fixture inventory.
- **Audio input & analysis** — a thread-safe analyzer (`chromaflow/audio.py`) with synthetic (deterministic test signals), WAV-file, optional `sounddevice` capture and Snapcast (`snapclient` child process) sources. It publishes an immutable snapshot ~45×/s: RMS/peak level, a 64-bin log spectrum, five band energies (bass → treble) with configurable decay, a waveform scope buffer, a 3 s spectrogram history, onset/beat detection (adaptive spectral flux) with BPM estimate, and stereo L/R + balance, all calibrated with gain/offset/sensitivity and a slow AGC. Disabled by default and fully optional: no hardware, library or device means silence and a clear status error — the render loop never stops.
- **Effects** — reusable layered effects with 74 deterministic procedural generators (solid, gradient, palette/HSV cycle, breathe, wave, chase, sweep, radial pulse, beams, lightning/storm, plus immersive scenes: aurora curtains, fireworks, meteor showers, rain, vortex, galaxy nebula, matrix rain, laser fans, rising embers, kaleidoscope, DNA helix, confetti, ripple interference, silk/flame curtains, cyber tunnel, concentric shapes, rising smoke, soap film, lava lamp, searchlights, and 10 **atmospheric** scenes: rolling mist banks, god rays, bokeh drift, drifting snow, water caustics, storm ceiling with sheet lightning, sunlit dust motes, heat shimmer, fireflies, eclipse corona), **14 spatial audio-reactive generators** (audio energy, power bands, spectrum bars, 2D equalizer/waterfall, VU meter, audio wave, bass ripple, stereo field, onset sparks, pitch tracker, plus the LedFx-gap set: spectrum **magnitude** heat strip, **multi bar** band meters, beat-hopping **bar**, beat-locked **bleep**/keybeat pings — each laid out from an `origin`/axis in the room's normalised coordinates), **10 kinetic LedFx-style generators** (melt, twirl, scroll, wobble, bouncing packets, crawler, strobe, fade trails, pulse, glitch — strobe/pulse/glitch can lock to the beat) two non-audio LedFx-gap generators: **number** (pixel-font text, counter, stopwatch, countdown or simulated clock on any matrix plane, with marquee scroll) and **filter** (hue/saturation/brightness/contrast/gamma/tint/invert/posterize colour grade), plus **image** (PNG/JPEG/WebP/GIF pictures and animations sampled on a spatial plane: fit/fill/tile, flip, rotate, scroll, grade, palette recolour; needs the optional `media` extra) and **game_of_life** (a seeded cellular automaton with Conway/HighLife/Seeds/custom rules, trails and a bounded replay cache), 27 built-in palettes plus unlimited **custom palettes** (named hex-colour lists, linked to layers by reference, importable from LedFx/CSS gradients), 10 blend modes (normal, add, multiply, screen, mix, overlay, soft light, lighten, darken, difference), 77 built-in preset scenes (including the 12 curated **Reference** looks Firelight, Thunderstorm, Underwater, Aurora, Ambient Flow, Spatial Chase, Embers, Spectrum, Bass Impact, Musical Choreography, Organic Plasma and Cinematic Ambience; plus e.g. Midnight Aurora, Fireworks Finale, Laser Club, Mist Valley, God Rays Cathedral, Quiet Snowfall, Caustic Lagoon, and audio/kinetic shows: Bass Cathedral, Spectrum Wall, Beat Riot, Stereo Horizon, VU Pillars, Onset Sparks, Neon Melt, Twirl Tunnel, Wobble Room, Glitch Storm, Pitch Aurora, Crawler Highway, Waterfall Room, Matrix Clock, Marquee Ticker, Magnitude Glow, Keybeat Club, Sunrise Grade, Neon Sign, GIF Wall, Pixel Marquee, Retro Life, Life Bloom), keyframes, opacity, per-layer transforms (rotate/spin, flip, mirror, radial) that work on every generator, per-layer parameters, seeds, coordinate modes (fixture/group/world), and server-side packet-free previews.
- **Groups & scenes** — device-independent fixtures grouped by geometry or hand-picked members; scenes assign effects to groups with deterministic priority, brightness, parameter overrides, and transitions (crossfade/fade/dissolve/wipe).
- **Playback** — one-click **Play on outputs** for any effect to all placed fixtures, a room, a group, or a device (auto-enables targeted device outputs; ad-hoc live playback, not persisted); per-device output On/Off toggles and per-room outputs On/Off; playlists with per-item durations, optional looping, shuffle and timing jitter (previous/next controls), time-based schedules (timezone-aware, days, enabled toggle; missed runs are not replayed), optional MQTT control (retained commands ignored on reconnect), engine pause/resume, master brightness, blackout/release with documented fallback behavior, and bounded identify/test playback.
- **Management UI** — Dashboard (with a compact audio meter), Devices & fixtures (patch maps, output enable/release, identify/test, guided setup/calibration wizard), Spaces 3D editor, Groups, **Audio** (source/device/file/Snapcast, gain/sensitivity/decay/beat controls, live meters, spectrum + waveform, beat/BPM, stereo balance), Effects designer (Audio family filter and AUDIO badges), **Media** library (upload, preview and delete pictures and GIFs), Scenes, Automation (playlists, schedules, MQTT, engine, backup/config, remote API token), Diagnostics (frame timing, per-device packet counters, transport errors).
- **Safety** — binds to `127.0.0.1` by default; non-loopback binding refuses to start without an API token. The web UI has a token prompt, stores the token in browser local storage, and sends it on REST and WebSocket requests. Exports and logs exclude credentials. Previews and discovery send no packets. Blackout/release does not prove hardware response; receivers fall back according to their own timeout behavior.
- **Storage** — SQLite entity store with full-graph validation before commit, referential delete protection, configurable data directory, schema version, export/import/backup/restore.

## Quick start

Requires Python 3.11+ (3.13 tested), Node 20+ and npm (frontend build only), Linux. GPL-3.0-only.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'      # add ',audio' for live capture, ',media' for images/GIFs: '.[dev,audio,media]'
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
chromaflow import-ledfx PATH_OR_URL [--apply] [--overwrite] [--data-dir DIR]
chromaflow export PATH [--data-dir DIR]
chromaflow benchmark [--samples 10000] [--devices 10] [--rooms 4] [--seconds 5] [--target-fps 30]
chromaflow benchmark --effects    # CPU ms per frame for every generator and preset
python -m chromaflow.visual_eval --out DIR --effects fire,plasma --layouts heterogeneous,matrix
python -m chromaflow.preset_migration --db PATH [--apply] [--refresh]   # add missing/updated built-in presets
chromaflow version
```

- `import-ledfx` accepts a local `config.json` or a read-only LedFx URL (`http://host:8888`, which fetches `/api/info` and `/api/config` without transmitting). It handles LedFx 2.x list-style virtuals with inclusive segment ends, `rgbw_led`, per-universe sACN endpoints on a shared host, dummy/virtual-only devices, and excludes motor/laser/specialized virtuals from generic colour import. Imported devices are always created **output-disabled**; reports list every unsupported device, skipped item, specialized channel and warning. It also imports **scenes**, **playlists**, `user_gradients`/`user_colors` (as custom palettes), `user_presets`/`ledfx_presets` (as effects) and a safe subset of `audio` (see [LedFx import notes](#ledfx-import-notes)); everything is stored inactive. Repeat imports update-or-skip instead of duplicating, and `--overwrite` updates previously imported items that differ. Never transmits or modifies the LedFx install. `--apply` writes to the local ChromaFlow DB only, in one transaction.
- For remote (non-loopback) access, provide `--api-token` or `CHROMAFLOW_API_TOKEN`, or configure a token from localhost first. Do not expose unauthenticated control to the public internet.
- `demo` loads a preview-only dataset: all demo devices stay output-disabled and released.

## Audio-reactive lighting

Audio is **off by default**. Enable it in the **Audio** view (or `PUT /api/audio/settings`). Sources:

| Source | Needs | Notes |
| --- | --- | --- |
| `synthetic` | nothing | Deterministic generator (music / kick pulse / tone / sweep, adjustable BPM) for calibration, demos and tests. |
| `file` | a PCM WAV path on the server | 8/16/24/32-bit integer WAV, optional loop; streamed in real time. |
| `device` | `pip install 'chromaflow[audio]'` (`sounddevice` + PortAudio) | Microphone, line-in or a loopback/monitor device. Missing library or device is reported as a status error, never a crash. |
| `snapclient` | the `snapclient` binary (`apt install snapclient`, 0.31) | Analyses the synchronized stream of an existing Snapcast server. See below. |

### Snapcast (`snapclient`) source

ChromaFlow starts **its own `snapclient` process** and reads the decoded raw PCM from its stdout (`--player file:filename=stdout`). No playback device, ALSA or PulseAudio configuration is needed, and the real speakers keep playing through your normal Snapcast clients. Setup:

```bash
sudo apt install snapclient          # Debian/Ubuntu/Raspberry Pi OS; the packaged service may stay disabled
```

Then in the **Audio** view pick *Snapclient (Snapcast stream)*, or:

```bash
curl -X PUT 127.0.0.1:8090/api/audio/settings -H 'Content-Type: application/json' -d '{
  "enabled": true, "source": "snapclient",
  "snapcast_host": "192.168.88.17", "snapcast_port": 1704, "snapcast_instance": 1,
  "snapcast_sample_rate": 48000, "snapcast_bits": 16, "snapcast_channels": 2 }'
```

(Example: Snapserver at `192.168.88.17:1704`, stream `music`, 48000:16:2 FLAC.) The command ChromaFlow runs (argument list, never a shell) is `snapclient --host H --port P --instance N --logsink null --player file:filename=stdout`; the client shows up on the server as a normal client with that instance number, in the group playing the stream you want analysed (assign it to `music` in the Snapcast app/web UI). Settings: `snapcast_host` (hostname/IP, ≤255 chars), `snapcast_port` (1–65535, default 1704), `snapcast_instance` (1–255, default 1), `snapcast_sample_rate` (8000–192000, default 48000), `snapcast_bits` (16/24/32), `snapcast_channels` (1/2) and the optional `snapcast_binary` (name or path, default `snapclient`; the environment variable `CHROMAFLOW_SNAPCLIENT_BINARY` overrides it). **Sample rate/bits/channels must match the stream's sample format** because snapclient writes the stream as-is; 24-bit uses Snapcast's 32-bit containers. The process starts only while audio is enabled, is restarted with backoff (1 s → 30 s) if it exits, and is terminated (then killed) on disable, settings change and shutdown. A missing binary is reported in the status (`apt install snapclient` hint); `GET /api/audio/status` carries a `snapclient` block (host, port, instance, format, pid, running/connected, bytes, frames, restarts, last exit code). `snapcast_binary` selects an executable run with the ChromaFlow user's rights, so keep API access restricted (see the remote API token).

The analyzer feeds **one immutable snapshot per render tick** to every effect layer, previews included. When audio is disabled, errored or stale (>1.5 s without data) effects receive deterministic silence and show their idle glow. Audio-reactive generators take an `origin` and/or `axis`, so the response is *spatial*: bass rings expand outward from a point in the room, frequency bands are laid out along X/Y/Z or radially, VU meters fill floor-to-ceiling, stereo left/right maps to the room's left/right, sparks burst from an origin.

REST (all under the normal auth rules): `GET/PUT /api/audio/settings`, `GET /api/audio/status` (snapshot with spectrum + waveform; `snapclient` connection block for the Snapcast source), `GET /api/audio/devices`, `POST/DELETE /api/audio/synthetic` (a 1–120 s temporary calibration signal, not persisted). A compact meter block is also included in `/api/diagnostics`, `/api/engine/state` and the `/ws/state` stream.

## LedFx parity matrix

LedFx is a music-first system; ChromaFlow is space-first. "Adapted" means the capability exists but is expressed through room coordinates instead of a 1-D pixel index. LedFx names are from memory of its public docs and change between versions — verify against yours.

| LedFx capability | ChromaFlow | Notes |
| --- | --- | --- |
| DDP / E1.31 (sACN) / WLED output | **Yes** | One compositor owns each endpoint; per-universe sACN endpoints; WLED treated as DDP. |
| Device & virtual import | **Yes (read-only)** | `import-ledfx`, dry-run first, motors/lasers excluded; repeat imports are idempotent. |
| Scenes (`scenes`, dict or list; activate / ignore / force-black actions) | **Yes (imported inactive)** | Each LedFx virtual becomes a ChromaFlow group of the imported fixtures; effect type/config is translated by a documented mapping table (65 LedFx effect names and aliases). Unmapped effect types and missing virtuals are warnings, never silently replaced. |
| Playlists (sequence / shuffle / jitter) | **Yes** | Scene lists with per-item durations. `mode: shuffle` plays every item once per cycle in a seeded random order (a fresh order each cycle, never the same scene twice in a row across the boundary); `jitter` (0..1) varies each item's duration by ± that fraction (never below 0.1 s). Imported from LedFx `mode` and `timing.jitter`; optional `seed` makes a show repeatable. Previous / next controls in the UI and `POST /api/engine/playlist/{next,prev}`. |
| `user_gradients` / `user_colors` | **Yes** | Custom palettes (stops + positions parsed from CSS `linear-gradient(...)`); also `POST /api/palettes/from-gradient` and an import box in the palette manager. |
| `user_presets` / `ledfx_presets` | **Yes** | Imported as ChromaFlow effects named `LedFx user/builtin preset: …`; presets of unmapped effect types are skipped with a reason. |
| Audio settings (device, gain, sensitivity, decay, beat) | **Safe subset** | Applied atomically with the rest of the import; capture is **never** enabled by an import and a running capture is left untouched. LedFx-only keys (sample rate, min volume, …) are listed as not carried over. |
| Virtuals with segments / reverse | **Adapted** | Groups with pixel ranges + fixture `reverse`; placed in 3D. |
| Audio capture (device / loopback) | **Yes (optional)** | `sounddevice` extra; PortAudio loopback is OS-dependent. |
| Audio analysis (FFT bands, volume, beat, BPM, pitch) | **Yes** | 64-bin log spectrum, 5 bands, onsets, BPM, dominant pitch, stereo; own algorithm, not LedFx's aubio/melbank. Accuracy is good on clear rhythmic material, weaker on dense/ambient music. |
| Audio-reactive effect family (energy, power, bars, equalizer, wave, strobe, sparks, magnitude, bar, multi-bar, bleep/keybeat …) | **Adapted** | 14 spatial generators + beat-synced strobe/pulse/glitch; no 1:1 clones of every LedFx effect (LedFx `blocks` is approximated by `bleep` cells). |
| Non-reactive "normal" effects (melt, scroll, bounce, crawler, fade, pulse …) | **Adapted** | 10 kinetic generators plus concentric, smoke, soap, lava lamp and searchlights, on top of the other spatial generators. |
| Matrix text / number / clock (`number`, `texter2d`) | **Adapted** | `number`: built-in 5×7 pixel font, text/counter/stopwatch/countdown/clock, marquee. The clock is driven by effect time (deterministic), not the wall clock; no external fonts or assets. |
| `filter` colour grade | **Adapted** | `filter` grades its own palette/solid source (hue, saturation, brightness, contrast, gamma, tint, invert, posterize); it cannot post-process other layers (generators are pure functions of position/time), so stack it with overlay/multiply blends. |
| Custom gradients / palettes | **Yes** | Persisted `palettes` entity, selectable in every layer, referenced live (`palette_ref`). |
| Per-effect blur/mirror/flip/background/brightness | **Adapted** | Layers, blend modes, opacity, brightness, palettes, coordinate modes replace per-virtual post-filters. Mirror, flip, rotate/spin and radial are per-layer transforms. No generic blur: pixels have no neighbour topology, so use each effect's softness/width parameters. |
| Audio meters / audio settings UI | **Yes** | Audio view + dashboard widget. |
| Scenes, presets, playlists, schedules | **Yes** | Plus spatial priority/transition handling. |
| MQTT | **Yes** | Control plane with scene/brightness/param topics. Opt-in Home Assistant discovery (`mqtt.ha_discovery`): retained entities for master brightness, blackout, pause, scene select and release; removed again when switched off. Details in [docs/USAGE.md](docs/USAGE.md). |
| Spatial awareness | **Beyond LedFx** | Rooms, polygon footprints, 3D placement, world-coordinate effects across rooms. |
| Hue, Nanoleaf, Govee, Twinkly, Art-Net, OpenRGB, serial/USB (Adalight), LIFX, Philips/Home Assistant native devices | **No** | Deliberate: ChromaFlow outputs DDP and sACN only. Use a WLED/sACN bridge or run LedFx for those. |
| GIF/image effects (`gifplayer`, `imageplayer`) | **Adapted** | `image` generator + Media library (`PUT /api/media/{name}`; PNG/JPEG/WebP/GIF, animated GIF/WebP frame timing, size/pixel/frame limits). The picture is sampled on a chosen plane (wall, floor, side wall, or the target's two widest axes), so strips read a row or column. Needs Pillow (`pip install 'chromaflow[media]'`; absent: clear 503 on upload and an idle shimmer, built-in procedural pictures still work). On import, LedFx `gifplayer` / `imagespin` / `image` effects and presets are mapped when the referenced file name matches a built-in picture (`neon-sign`, `pixel-sprites`, `color-bars`, `plasma-loop`) or an asset already uploaded to the Media library (case-insensitive); otherwise they are reported skipped with the file name and a hint to upload it under the same name and import again. LedFx's own image spin/ping-pong playback is not reproduced (noted per effect). |
| Webcam / video / screen-capture effects | **No** | No live video sources or video decoding. |
| Plugin/community effect packages, Spotify integration, LedFx REST/WebSocket API compatibility | **No** | ChromaFlow has its own REST/WebSocket API; no LedFx-compatible aliases. `blender`/`clone` composite effects are also unsupported (reported on import). |
| Game of Life / simulation-based effects | **Yes** | `game_of_life` runs a seeded cellular automaton (Conway, HighLife, Seeds, Day & Night, … or custom birth/survive) on a spatial plane. It stays stateless by being a *replayable* simulation: generation *k* is a pure function of (rule, seed, grid, k) served from a bounded thread-safe LRU cache and restarted from a fresh seeded board every N generations. Its trails are per-cell and exact. Other per-pixel feedback effects (smoke/soap-style smear) are still closed-form approximations. LedFx `game_of_life` effects import as `game_of_life` layers (rule `B../S..` or name, seed, density, wrap, speed, colours/gradient); the exact LedFx cell pattern is not reproduced. |
| Config backup / export of uploaded media | **Yes** | JSON export/import is unchanged (and warns about referenced media that is missing). `GET /api/config/export?media=true`, `chromaflow export out.zip` and each backup's `.media.zip` companion bundle uploaded images/GIFs with a checksummed manifest; archives are read with path-traversal, symlink, size, entry-count and zip-bomb protection and fully validated before anything is written. |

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

Coverage includes DDP/sACN wire formats and termination, geometry templates, effect determinism and transforms, compositor rules/coordinate modes/device encoding, engine rate limiting/tests/playlists/schedules/transitions/blackout, LedFx import/audit, and the REST API (validation, conflicts, previews, engine control, MQTT settings and Home Assistant discovery, playlist shuffle/jitter, export/import/backup including media archives, LedFx media/game-of-life mapping).

## Architecture

```
chromaflow/
  models.py       Pydantic entity models + validation (devices, fixtures, spaces, placements, groups, palettes, effects, scenes, playlists, schedules, settings)
  storage.py      SQLite JSON entity store, full-graph validation, delete protection, export/backup/restore
  geometry.py     fixture geometry point generation (strip, matrix, ring, sphere, polyline, points) + validation
  effects.py      generator registry, palettes, layered effect rendering, keyframes, presets
  effects_audio.py   spatial audio-reactive generators (energy, power, spectrum bars, eq2d, VU, wave, ripple, stereo, sparks, pitch)
  effects_kinetic.py kinetic generators (melt, twirl, scroll, wobble, bounce, crawler, strobe, fade, pulse, glitch)
  effects_spatial.py concentric, smoke, soap film, lava lamp, searchlights
  effects_atmosphere.py fog bank, god rays, bokeh, snowfall, caustics, storm ceiling, dust motes, heat haze, fireflies, eclipse corona
  effects_ledfx.py   number (matrix text/clock), filter (colour grade), magnitude, multi_bar, bar, bleep
  effects_media.py   image (pictures/GIFs on a plane) and game_of_life generators
  archive.py      portable zip archives (config + media manifest, safe reading) used by .zip export and backup companions
  media.py        media library (<data-dir>/media): safe names, limits, Pillow decode, built-in pictures, bounded decode cache
  simulation.py   cellular-automaton rules and the bounded, thread-safe replay cache behind game_of_life
  audio.py        audio sources (synthetic/WAV/sounddevice/snapclient), pure analysis core, thread-safe AudioAnalyzer
  compositor.py   scene compositing (rules, priority, coordinate modes, transitions), device encoding (channel order, gamma, RGBW)
  protocols/      ddp.py, sacn.py — packet build/parse + frame encoders
  transport.py    per-device UDP links, rate-limit skip (never queue), frame encoding, send counters
  engine.py       render loop, playback state, transitions, identify/test overrides, schedules, playlists, blackout/release
  ledfx.py        LedFx config.json import planning/apply (devices, fixtures) + host audit (read-only)
  ledfx_content.py  scenes, playlists, groups, palettes, presets and audio planning for the importer; update-or-skip rules
  ledfx_effects.py  LedFx effect/colour/CSS-gradient translation tables
  discovery.py    read-only WLED mDNS/HTTP probe
  mqtt.py         optional control-plane MQTT bridge (+ opt-in Home Assistant discovery)
  api.py          FastAPI app: REST, WebSocket live link, static frontend serving
  __main__.py     CLI (serve/demo/import-ledfx/export/version)
frontend/src/
  main.ts, api.ts, store.ts, media.ts, ui.ts, dom.ts, icons.ts, space3d.ts
  views/          dashboard, devices, spaces, groups, audio, effects, palettes, media, scenes, automation, diagnostics
tests/            pytest suite (protocols, geometry, effects, palettes, compositor, engine, api, ledfx import)
```

Rendering is linear-light RGB from effect sampling through compositing and master brightness; sRGB encoding happens once in the device encoder, with per-device channel order, gamma and optional RGBW extraction.

## LedFx import notes

LedFx config formats evolve; names below come from LedFx's public documentation and example configs, so verify against your version. The importer accepts a LedFx config path or a live LedFx 2.x URL, pulls `/api/config` read-only, and reports unsupported fields instead of guessing. It never talks to LedFx beyond that read, never transmits, never starts output, never activates a scene, schedule or autoplay and never enables audio capture. Dry run is the default (CLI without `--apply`, REST `dry_run: true`); applying (`--apply`, or `dry_run: false` plus `confirm: true`) writes everything below in **one transaction**, so a failure rolls back entities and settings together.

| LedFx section | ChromaFlow result | Id / name |
| --- | --- | --- |
| `devices` (`ddp`, `wled` in DDP mode, `e131`) | Devices, created **output-disabled**; dummy/unsupported ones reported | `ledfx-<device>` |
| `virtuals` + segments | Fixtures per segment, plus one **group** per virtual (its fixtures) | `ledfx-vg-<virtual>` |
| `scenes` (dict or list; per-virtual `action`: `activate`, `ignore`, `forceblack`/`stop`) | **Scenes** assigning an imported effect to each virtual's group (`brightness` → assignment brightness); `ignore` skips the virtual, black actions use a shared black effect | `ledfx-scene-<scene>`, `ledfx-fx-<scene>--<virtual>`, `ledfx-fx-black` |
| `playlists` (`items` of `{scene_id, duration_ms}`, or `scenes` lists) | **Playlists** (looping) with durations; LedFx `mode: shuffle`/`random` → `mode: shuffle`, `timing.jitter` (`{enabled, factor}`) → `jitter` (0..1, clamped with a warning); other modes warn; missing scenes dropped, empty playlists reported unsupported | `ledfx-playlist-<playlist>` |
| `user_gradients`, `user_colors` | Custom **palettes** (CSS `linear-gradient` stops and positions; a colour becomes a one-colour palette) | `ledfx-gradient-<name>`, `ledfx-color-<name>` |
| `user_presets`, `ledfx_presets`, `custom_presets` | **Effects** from each preset's effect type + config | `ledfx-user-preset-<type>-<preset>`, `ledfx-builtin-preset-…` |
| `audio` | Safe subset of the audio settings: `audio_device`/`device`, `source`, `gain`, `sensitivity`, `decay`, `beat_sensitivity`, `agc`; `enabled` is forced off, and nothing is changed while capture is currently enabled | settings |

Effect mapping (LedFx type → ChromaFlow generator, approximations noted per effect in the report's `effect_notes` and the effect's description): `singleColor`→solid, `gradient`→gradient (or palette cycle with `gradient_roll`), `rainbow`/`fade`→palette cycle, `twinkle`→sparkle, `melt`, `twirl`, `scroll`, `wobble`, `bounce`, `crawler`, `strobe`/`real_strobe`, `energy`→audio energy, `power`/`bands`→power bands, `spectrum`/`equalizer`/`equalizer2d`→spectrum bars, `waterfall2d`→2D equalizer, `wavelength`→audio wave, `pitchSpectrum`→pitch tracker, `magnitude`, `bar`, `multiBar`→multi bar, `blocks`/`bleep`/`keybeat2d`→bleep, `concentric`, `digitalrain2d`→matrix rain, `flame2d`→fire, `noise2d`, `plasma2d`, `soap`, `lavalamp`, `rain`, `number`/`texter2d`→number, `filter`. Common settings: `gradient`/colours become a palette (a name from `user_gradients` becomes a live `palette_ref`; LedFx built-in gradient names are approximated by ChromaFlow palettes and flagged), `mirror`/`flip` become the layer transform, `background_color` becomes a base layer, `blur` is dropped with a note. `scan`→wipe, `marching`→scroll, `radial`→radial pulse, `pulse`, `bandsMatrix`→spectrum bars, `audiobar`→bar, `noise`/`plasma`/`fire`/`raindrop`, `game_of_life`/`gameoflife2d`/`life2d`→game_of_life, `gifplayer`/`gif`/`imagespin`/`image`/`imageplayer`→image (when the asset resolves, see below). **Unmapped effect types** (video/webcam/screen capture, unresolvable image files, `blender`/`clone`, anything unknown) skip that assignment with a warning and an `unsupported` entry. Motor/laser virtuals stay excluded, so scenes that target them lose that assignment (warned) rather than driving them with colour.

Idempotency: every generated id is in the `ledfx-` namespace and derived from LedFx ids. Identical existing items are reported `unchanged`; items that differ (edited locally or changed in LedFx) are **skipped** with a report entry unless `--overwrite` / `overwrite: true`, which updates only `ledfx-` items; devices/fixtures matching an earlier import are reused for scene mapping. Items outside that namespace are never touched. The report adds `counts` (groups, palettes, effects, scenes, playlists, audio, updated, unchanged), `scene_report`, `playlist_report`, `effect_notes`, `updates`, `unchanged`, `errors` and `applicable` (the planned result is checked against the same graph validation as a write). Imported fixtures have no spatial placement: place them in a Space before the imported scenes show anything.

DDP endpoints dedupe by `destination_id`, sACN endpoints dedupe by `(host, port, multicast, universe)`, and every imported device is created output-disabled. LedFx 2.x dummy/virtual-only layer devices are reported as unsupported and skipped; specialized channels (such as motor/laser virtuals) are reported separately and kept out of ordinary colour effects. Validate the audit before `--apply`; everything is applied locally and nothing is sent to or changed in LedFx.

## Project status

Core software is implemented and software-verified: backend test suite (850+ tests, including deterministic audio analysis, lifecycle and spatial-effect tests), Ruff lint, frontend typecheck/build, and headless-browser passes over every view including the 3D Spaces editor (multiple rooms, polygon footprint, multi-select, duplicate fixture+placement, undo/redo, and the device setup wizard). The render benchmark meets the 30 FPS budget at 10,000 samples across 10 devices in 4 rooms — see [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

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
