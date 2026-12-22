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
3. **Spaces** — create one or more rooms; each has its own origin (world X/Y/Z), yaw, width/height/depth, grid and snap, and can be a rectangular box or a custom **polygon footprint** (L-shaped/irregular room defined by local `[x, z]` vertices inside the width/depth bounding box, extruded by the room height). Multiple rooms share the world coordinate system; the editor's **All rooms** toggle shows context rooms and room labels (click a room label to switch). World-coordinate effects normalize across all rooms combined, so waves can flow from one room to the next. Add each fixture to a room from *Unplaced fixtures* (or numeric placement), choose a geometry template (strip, matrix — flat plane or cylinder wrap with radius/wrap angle — ring, sphere, polyline — optional per-segment LED counts instead of uniform resampling —, points), rotation, and optional projected-coverage box for single-emitter fixtures.
   - Editor controls: click to select; Ctrl/Cmd/Shift-click for multi-select; drag the gizmo to move/rotate/scale (multi-selected placements move/rotate/scale together); `F` frames selection; `Ctrl/Cmd+D` duplicates; `Ctrl/Cmd+Z` / `Ctrl/Cmd+Shift+Z` undo/redo; `Delete` removes; `Esc` clears selection. Button toolbar exposes Frame, Duplicate, Delete, Undo, Redo and All rooms. The side panel has **Room outputs** (shows each device in the room and a one-click ON/OFF for all of them); the preview bar has **Send live / Switch live** to play or replace the effect live in the current room without stopping first, plus a separate **Stop live** button.
4. **Groups** — create spatial selector groups (whole room, ceiling, back wall, warm accents) or explicit members. Scenes target groups, so effects cover arbitrary physical arrangements.
5. **Effects** — pick a preset or build layers: generator, palette, spatial axis/span, cycle duration, blend mode, opacity, keyframes. Preview is rendered server-side with no UDP traffic. To actually light outputs, use **Live outputs → Play on outputs** in the Effects panel (targets: all placed fixtures, a room, a device, or a group). Targeted device outputs are enabled automatically. While a live effect is running, selecting another effect keeps the **Switch live effect** button available — click it to replace the running effect directly without stopping first; **Stop live** remains available separately. For saved looks, assign effects to groups in **Scenes** and activate them.
6. **Scenes** — assign effects to groups, set priority (higher wins on overlapping pixels; ties keep list order), brightness, per-assignment param overrides and scene transition. Save, then **Activate**.
7. **Output** — enable the device only after verifying host/port/patch. Each device card has a **guided setup wizard** (sliders icon): enable output for testing, calibrate channel order with red/green/blue single-pixel checks, light a selected pixel or fill, run a bounded start → end pixel walk to confirm wiring direction, then release the device. Device identify/test is also available from a placement's properties panel in Spaces. Test playback is bounded and exclusive with the active scene for its devices; it restores the scene buffer afterwards.
8. **Diagnostics** — confirm per-device packet counters rise for the active scene and watch errors/skipped frames. A send success only proves kernel acceptance — check the physical fixtures.

## Audio-reactive effects

1. Open **Audio**. With no hardware, pick *Synthetic test signal* (Music pattern, 120 BPM) and switch **Audio analysis enabled** on — the meters, spectrum, beat dot and BPM should move immediately. *Test signal (10 s)* does the same temporarily without changing saved settings.
2. For real sound choose **WAV file** (a PCM `.wav` path on the ChromaFlow host; loop optional) or **Capture device**. Capture needs the optional extra: `.venv/bin/pip install -e '.[audio]'` (installs `sounddevice`; on Linux also `libportaudio2`). To react to what a PC plays, select a loopback/monitor input (PipeWire/PulseAudio "Monitor of …", Windows "Stereo Mix"/WASAPI loopback). If the library or device is missing the view shows a clear error and everything else keeps working.
3. Calibrate: **Input gain** and **Sensitivity** until quiet passages register but the noise floor stays at 0 %; **Decay** sets meter/band fall-off; **Beat sensitivity** raises or lowers the beat threshold (the beat dot should pulse on the kick, BPM should settle); **Level offset** shifts all meters; **Automatic gain** lifts quiet sources. Press **Save & apply** (changes apply live; the enable switch applies immediately).
4. In **Effects**, use the **Audio** family filter or the AUDIO badge to find reactive effects/presets (Bass Cathedral, Spectrum Wall, Beat Riot, Stereo Horizon, VU Pillars, Onset Sparks, Pitch Aurora, Waterfall Room, …). Each audio layer has an `origin` and/or `axis`/`layout`: place the origin where the "speaker" should be (e.g. `[0.5, 0, 0.5]` = floor centre, with the effect's coordinate mode set to *world* so it is in room terms), choose which axis carries frequency or level, and tune *Reactivity* and *Idle glow*. Without audio, effects render their idle state (so scenes never go black). Previews and live playback both use the current analysis.
5. LedFx-gap generators: **magnitude** (spectrum magnitude as a smooth heat strip along an axis, with ghost/peak hold and depth fade), **multi_bar** (a few thick band meters, standing along an axis or as sectors around an origin), **bar** (one bar that hops on every beat — step, glide or random) and **bleep** (beat-locked pings: grid cells like pressed keys, dots or rings, with echoes; set *Ping space* to *Front wall* for panels). All idle with a gentle motion or a free-running metronome when no audio flows. Presets: *Magnitude Glow*, *Keybeat Club*.
6. Kinetic effects (melt, twirl, scroll, wobble, bounce, crawler, strobe, fade, pulse, glitch) need no audio; strobe/pulse/glitch can lock to the beat via `sync`/`trigger`. **Strobe and glitch flash — keep rates low around people sensitive to flashing lights.**

## Text, clocks and colour grading

- **number** draws text with a built-in 5×7 pixel font (0-9, A-Z and `: . , - + / % ! ? = _ * ' ( ) # < >`) on a plane of your matrix: *Front wall* (X/Y), *Floor* (X/Z) or *Side wall* (Z/Y). Modes: *Text*, *Counter* (digits, rate), *Stopwatch* and *Countdown* (MM:SS) and *Clock* (HH:MM, optional seconds, blinking colon). Time comes from the effect clock, not the wall clock: set **Start** (seconds since midnight for the clock) and **Count rate**, or drive them live with overrides/keyframes. Coordinates are normalised per axis, so set **Target width / height** to your matrix's aspect (a 48×20 matrix is `2.4`) or glyphs look stretched; **Shrink to fit width** keeps long strings on the wall, and a non-zero **Marquee scroll** turns it into a ticker. Presets: *Matrix Clock*, *Marquee Ticker*.
- **filter** grades its own palette sweep or solid colour (hue shift/rotation, saturation, brightness, contrast, gamma, tint, invert, posterize). It cannot read the layers below it; put it above them with *overlay*, *multiply*, *soft light* or *screen* to tint a whole look. Preset: *Sunrise Grade*.

## Pictures, GIFs and simulations

- **Media** (sidebar, *Create*) is the library of pictures that **Image / GIF** layers show. Install the optional dependency once (`.venv/bin/pip install -e '.[media]'`, i.e. Pillow), then drag PNG, JPEG, WebP or GIF files onto the page or use *Upload images*. Files are stored under `<data-dir>/media/` (limits: 8 MB per file, 16 megapixels, 300 frames, 128 assets / 256 MB; uploads are decoded to prove they render, names are restricted to letters, digits, space, `_`, `-`, `.` plus the extension). Without Pillow the page says so, uploads return a clear 503, existing files can still be deleted, and built-in pictures (`builtin:neon-sign`, `builtin:pixel-sprites`, `builtin:color-bars`, `builtin:plasma-loop`) keep working, so the presets render on a fresh install.
- **image** samples the picture on a plane: *Front wall* (X across, Y up), *Floor / ceiling* (X across, Z deep), *Side wall* (Z across, Y up) or *Auto* (the target's two widest axes; a strip reads a row or column of the picture). *Fit mode*: stretch, fit (letterbox), fill (crop) or tile; set **Target width / height** to your panel's aspect so pixels stay square. Flip, 90° rotation steps, zoom, offset and scroll (pictures per second; enable *Repeat* to wrap), smooth or crisp (nearest) sampling, brightness / saturation / contrast, tint and **Palette recolour** (picture brightness or hue picks a colour from the layer palette, built-in or custom). GIFs and animated WebP play at their own frame timing (*Animation speed*, *Loop animation*); transparency shows the background colour. A missing, deleted or unreadable asset renders a dim idle shimmer instead of failing, so deleting a file never stops playback.
- **game_of_life** runs Conway's Life (or HighLife, Seeds, Day & Night, Replicator, Maze, or your own *birth* / *survive* digits, e.g. `3` / `23`) on a grid of 2-128 cells per side, mapped onto a plane the same way (*Board centre*, *Board size*, *Square cells* + *Target width / height*). It advances every *Seconds per generation*, restarts from a fresh seeded board every *Restart after* generations, fades dead cells over *Trail*, and shows *Outside the board* colour elsewhere. Everything is determined by the seed, so previews and outputs agree; pick *Palette by cell age / position* for colour. Presets: *Neon Sign*, *GIF Wall*, *Pixel Marquee*, *Retro Life*, *Life Bloom*. New presets are seeded into new databases only (the demo configuration also adds missing ones).
- Media files live in `<data-dir>/media/`, **not** in the JSON export/backup (effects only store the asset *name*): copy that directory when moving an installation. The Docker image installs ChromaFlow without the `media` extra; build with `pip install '.[media]'` if you want uploads there.

## Custom palettes

Effects → any layer's **Palette** selector lists the 25 built-in palettes and your custom ones (★). **Manage palettes…** opens the palette manager: create palettes (a named list of `#rrggbb` colours, optional stop positions), edit or delete them, or paste a CSS / LedFx `linear-gradient(...)` and preview it as a palette before saving. A custom palette is linked to the layer by reference (`palette_ref`), so editing the palette recolours every effect that uses it, and a palette in use cannot be deleted. REST: CRUD on `/api/palettes`, `POST /api/palettes/from-gradient` (`{gradient, name, save}`; without `save` it only previews), custom palettes also appear in `GET /api/catalog` (`builtin: false`). Palettes are part of export/import/backup; exports from before this feature still load.

Audio is process-wide, not per scene. It is disabled by default, and a failing audio source never interrupts output.

## Playback safety

- Output is sent only for devices that are both output-enabled and targeted by the active scene (or a test override).
- **Blackout** sends a black frame / zero-level output for active targets, but does not prove hardware response; receivers fall back on their own timeout. **Release** streams stream-termination/black frames where applicable and disables output for the device.
- Schedules are evaluated with their configured timezone; missed runs after downtime are skipped, not replayed. Autoplay is opt-in.
- MQTT is optional and control-plane only. Retained command messages are ignored on subscribe/reconnect so a restart never activates anything unexpectedly. Supported commands: `scene/set` (id or `off`), `playlist/set`, `brightness/set` 0–100, `pause/set`, `blackout/set`, `release/set`, and live effect parameters: `effect/param/set` with JSON `{"assignment":0,"layer":0,"param":"cycle_seconds","value":12}` (`value:null` clears that override; payload `clear` clears all) and `effect/param/clear`. Overrides apply at runtime to the active scene only, are validated against the generator schema, and are cleared on scene change.
- Remote binding requires an API token (`--api-token`, `CHROMAFLOW_API_TOKEN`, or stored via localhost settings / Automation → Backup & config). Use `--trust-lan` for automatic LAN/Tailscale login without a token prompt while still requiring the token for public clients. The browser UI stores any entered token locally, sends `X-API-Token` on REST requests and `?token=` on WebSockets, and prompts on HTTP 401/403. Never expose unauthenticated access to the public internet.
- Deployment examples: `deploy/chromaflow.service` (systemd, dedicated user) and `Dockerfile` + `docker-compose.yml` (host networking for mDNS/multicast; set `CHROMAFLOW_API_TOKEN` when binding `0.0.0.0`).

## Not supported / deliberate differences from LedFx

ChromaFlow sends only **DDP and E1.31/sACN**. Hue, Nanoleaf, Govee, Twinkly, LIFX, Art-Net, OpenRGB, Adalight/serial and Home-Assistant-native lights are not integrated (use a WLED/sACN bridge, or keep LedFx for them). Video/webcam effects, a generic per-virtual blur, LedFx plugins/community effect packages, Spotify integration and LedFx REST/WebSocket API compatibility (including aliases) are not implemented, nor are LedFx's `blender`/`clone` composite effects (scene assignments that use them, or LedFx's own GIF/image/Game-of-Life effects, are reported and skipped on import; recreate them with the `image` / `game_of_life` generators). Images, GIFs and Game of Life are adapted spatially, see above. Effects remain functions of position and time: Game of Life is a seeded, replayable simulation rather than hidden per-frame state. Audio analysis is ChromaFlow's own NumPy implementation: beat/BPM quality is good on clear rhythmic material and weaker on dense or ambient audio; live capture has been verified only through a mocked `sounddevice` in tests, not on real audio hardware. The full parity matrix is in the README.

## LedFx import

```bash
chromaflow import-ledfx /path/to/ledfx/config.json          # dry run: full report, writes nothing
chromaflow import-ledfx http://192.168.88.26:8888           # or pull read-only from LedFx's API
chromaflow import-ledfx http://192.168.88.26:8888 --apply   # write the plan into ChromaFlow (one transaction)
chromaflow import-ledfx config.json --apply --overwrite     # also update previously imported items that differ
```

The same flow is in the UI (Devices → *Import from LedFx*: choose or paste `config.json`, **Preview import (dry run)**, review, **Apply import…**) and over REST (`POST /api/integrations/ledfx/import` with `{config, dry_run, confirm, overwrite}`; `GET /api/integrations/ledfx/audit` reads a local LedFx config). All three produce the same report.

What is imported:

- **Devices and virtuals** (unchanged behaviour): `ddp`, `wled` (must have `sync_mode: DDP`; imported as DDP realtime), `e131`/`e1_31`; list-style virtuals with `[device, start, inclusive_end, reverse]` segments become fixtures; RGBW from `rgbw_led`; several sACN universes on one receiver host are allowed. Dummy devices are unsupported; motor/laser/specialized virtuals (Spooboola motors/lasers, Projector Motor) are excluded and listed under `specialized`. Devices are created **output-disabled**. Each virtual also becomes a **group** (`ledfx-vg-<virtual>`) of its fixtures.
- **Scenes** (`scenes` as an object or a list): each scene becomes a ChromaFlow scene with one assignment per `activate`d virtual. The LedFx effect `type` + `config` are translated to an effect (`ledfx-fx-<scene>--<virtual>`); see the mapping table in the README. `ignore` skips the virtual, `forceblack`/`stop` assign a shared black effect. Virtuals missing from the export, not imported (unsupported/specialized device) or using an effect type without an equivalent are listed in the report and warnings, and that assignment is skipped; a scene left with no assignments is not created.
- **Playlists** become looping playlists of the imported scenes with per-item durations (`duration_ms`, else `default_duration_ms`, else 10 s). Shuffle mode and jitter are dropped with a warning; scenes that were not imported are dropped; a playlist with nothing left is reported unsupported.
- **`user_gradients` / `user_colors`** become custom palettes. **`user_presets` / `ledfx_presets`** become effects. LedFx gradient names used in effects resolve to your imported palettes; LedFx's built-in gradient names are approximated and flagged.
- **`audio`**: only `audio_device`/`device`, `source`, `gain`, `sensitivity`, `decay`, `beat_sensitivity`, `agc` are applied, and **capture is never enabled** by an import. If audio is currently enabled the section is skipped (turn audio off, then import again). The LedFx device index may not match this host's capture devices; check it in the Audio view.

Safety: the import never transmits, never writes to LedFx, never copies credentials, and never activates a scene, playlist, schedule or autoplay, so the running engine state is unaffected. Imported fixtures have no placement yet: put them in a Space before the imported scenes show anything. Review `warnings`, `effect_notes` (approximated or dropped settings per effect) and `scene_report` in the dry run; stop/release the same endpoints in LedFx before enabling ChromaFlow output.

Repeating an import is safe: every imported item has a stable `ledfx-…` id. Identical items are `unchanged`; items that differ are skipped (they may have local edits) unless `overwrite` is on, in which case only `ledfx-…` items are updated. Your own items are never touched. The apply is all-or-nothing, including the audio settings. See [docs/LEDFX_AUDIT.md](LEDFX_AUDIT.md) for the real inventory audit.

## API

The UI uses the same REST/WebSocket API under `/api/...`. Highlights:

- Entity CRUD: `/api/{devices,fixtures,spaces,placements,groups,palettes,effects,scenes,playlists,schedules}`; `POST /api/palettes/from-gradient` turns a CSS/LedFx gradient into a palette (preview unless `save`)
- POST `/api/scenes/{id}/activate`, `/api/playlists/{id}/play`, `/api/playlists/stop`, `/api/engine/{pause,resume,blackout,release,brightness}`
- Live runtime parameter overrides for the active scene (not persisted): POST `/api/engine/effect-param` with `{assignment_index, layer, param, value}`, DELETE `/api/engine/effect-param[?assignment_index=]`
- Devices: `/api/devices/{id}/test` (bounded identify), `/api/devices/{id}/release`
- Previews (no transmission): POST `/api/preview/effect`, `/api/preview/scene`, GET `/api/spaces/{id}/geometry` (includes `floor_polygon` and `world_spaces` context)
- Config: GET `/api/export`, POST `/api/import`, GET `/api/backup`, POST `/api/restore`
- Discovery/import: POST `/api/devices/discover`, POST `/api/integrations/ledfx/import` (dry-run/apply), GET `/api/integrations/ledfx/audit`
- Settings and status: GET/PUT `/api/settings`, GET `/api/status`, POST `/api/diagnostics/refresh`
- Media (images/GIFs for `image` layers; same auth rules as the rest of the API): GET `/api/media` (list: name, kind, format, width, height, frames, duration, size, mtime, builtin, `used_by`), GET `/api/media/status` (Pillow availability and limits), PUT `/api/media/{name}` (raw bytes, `Content-Type` image/png|jpeg|webp|gif or octet-stream; 400 bad name, 413 too large/full, 415 not a matching image, 503 Pillow missing), GET `/api/media/{name}/meta`, GET `/api/media/{name}/raw` (preview bytes), DELETE `/api/media/{name}`. Built-in assets are named `builtin:*`.
- Audio: GET/PUT `/api/audio/settings`, GET `/api/audio/status` (full snapshot incl. spectrum/waveform; the UI polls it every 200 ms only while the Audio view is open), GET `/api/audio/devices`, POST/DELETE `/api/audio/synthetic` (temporary test signal). `/api/engine/state`, `/ws/state` and `/api/diagnostics` carry a compact `audio` block (level, bands, beat, BPM, balance, state, last_error).
- WebSocket `/ws` streams live engine state.

Detailed request/response schemas are described by OpenAPI at `/openapi.json` and `/docs` when the server is running.

## Playback behaviour worth knowing

- **Pause** freezes the scene and any running transition, but brightness, blackout, live parameters and configuration edits still apply immediately. Unchanged frames are repeated at `keepalive_hz`.
- **Assignment overrides** (Scenes → parameter overrides) are part of the scene. Live overrides sit on top until the scene changes. Both win over keyframes.
- **`max_fps`** on a device limits its average rate; at or above the engine rate it has no effect.
- **A failing frame** (render error) keeps the previous look on the lights; the error shows in Diagnostics and is logged at most every 30 s.
- **Audio device lost** (unplugged): effects fall back to silence and ChromaFlow retries with backoff. A device that never opened, or a WAV file that has finished, starts again when you re-apply the audio settings.
- **Audio punch**: raise `punch` (2-4) on VU meter, energy, stereo and bass-ripple layers when loud music keeps them near full scale.
- **New presets** are seeded into new databases only. Existing installations keep their effects; add the new generators as layers, or load the demo configuration, which adds any missing presets (the five LedFx-gap presets arrive that way).
