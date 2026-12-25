# ChromaFlow: Product and technical specification

Status: proposed initial design, December 2026.

## 1. Purpose

ChromaFlow is a self-hosted, spatially aware lighting engine. It generates configurable effects across heterogeneous networked fixtures, independently of the fixtures' firmware, protocol, physical controller or pixel wiring. The main differentiator is a graphical approximation of the actual physical environment: a wave can roll from ceiling to floor, front to back, or through several rooms, and every mapped light samples the same effect at its position.

### Requirements

- Support DDP and E1.31/sACN output from the first usable release, including WLED and compatible custom firmware.
- Import supported devices and virtual/segment definitions from existing LedFx configuration exports. Audit the user's actual inventory and report incompatible devices; never claim universal LedFx compatibility without verification.
- Provide a GUI for device management, fixture patching, spatial mapping, groups, effects, scenes and playback. No code or hand-written configuration required for normal operation.
- Provide standalone ambient effects, including slow color cycling, gradients, breathing, flowing water, fire simulation and directional waves.
- Make effects independent of physical devices so they can be reused in any space or group.
- Run the engine continuously on a Linux host without an open browser, mandatory cloud service or subscription.
- Support approximate spatial mapping; accurate measurements, CAD drawings and specialized tracking hardware are not required.

### Non-goals for initial releases

Hardware-specific smart-light integrations (Hue, Nanoleaf, …), GIF/video playback, physically accurate optical illumination modeling, professional moving-head choreography, photogrammetry, and a cloud platform are not initial requirements. Art-Net and LedFx input bridging are extensions, not prerequisites for core DDP/sACN operation.

## 2. Core domain model

| Entity | Responsibility |
| --- | --- |
| Device | A physical controller/network endpoint with a protocol address and capabilities. |
| Fixture profile | Reusable description of logical outputs, channel semantics, supported color formats, defaults and physical geometry options. |
| Fixture | An independently controllable logical output of a device (strip, panel, wash, projector, ball, etc.). |
| Patch | Translation from fixture pixels/attributes to protocol slots or DDP offsets. |
| Space | A room or virtual world volume with a defined coordinate system, optional parent transform and dimensions. |
| Placement | Position, orientation, extent, pixel geometry and optional projected coverage of a fixture in a space. |
| Group | Named set of fixtures or pixel subsets; can span devices and spaces. |
| Effect | Reusable spatial/temporal generator with a parameter schema, palette, layers and optional keyframes. |
| Effect instance | Effect plus parameter values, playback state, coordinate mode and target group. |
| Scene | Collection of effect instances plus brightness, blend/priority and transition settings. |
| Playlist/schedule | Declarative sequence or timed activation of scenes. |

Physical devices may expose several fixtures; fixtures may be members of multiple groups. The default fixture definition for an addressable strip is one pixel array. An RGB wash can be one controllable color point, even when its illuminated surface is large. A multi-effect projector can expose several separate logical fixtures.

Each entity needs a stable ID independent of display name or IP address. Configuration changes must be validated before activation and saved transactionally.

## 3. Protocol and device layer

### DDP

- UDP output, default port 4048; configurable endpoint, pixel count, channel format and patch offsets.
- Encode and fragment frames, respecting payload limits, byte offsets, sequence and frame completion/PUSH behavior.
- Pack contiguous device frames and send a final completion indication as required by the receiver.
- RGB baseline; support RGBW only where the receiver's documented/wire-tested format permits it. A profile may need explicit channel packing for nonstandard receivers.
- WLED is a first-class target. Its DDP receive mode is separate from its HTTP JSON management API.

### E1.31 / sACN

- UDP output, default port 5568; unicast and multicast.
- Configure start universe, slot offset, universe size, channel order, packet priority, source name and per-source sequence number.
- Support multi-universe RGB pixel streams and explicit channel-level patching of RGB/RGBW DMX fixtures; ensure universe boundaries do not accidentally truncate or duplicate pixels.
- Permit protocol-appropriate termination/release and configurable refresh/keepalive behavior.
- Validate legal universe/slot ranges and distinguish full-universe DMX slots from conventions such as 510 channels for 170 RGB pixels.
- Do not assume that the receiver supports synchronization packets or perfectly simultaneous latching across universes.

### WLED and discovery

Discover compatible WLED devices where available on the LAN; allow manual entry and hostnames/IP addresses for all device types. Use WLED JSON API for device information, pixel counts, optional segment metadata and identification/state handling, not as the primary real-time rendering protocol.

A device setup wizard should provide a selectable test pixel, static test colors, channel-order calibration, start/end direction check and a clearly labeled release action. Avoid automatically transmitting while merely discovering or importing devices.

### LedFx migration

Read a user-provided LedFx config.json export and optionally support a read-only API import when compatible with the installed version.

Import compatible endpoint/protocol details, device names, pixel counts, E1.31 settings, virtuals, segment ranges and reversal flags. Provide dry-run review, mapping warnings, duplicate detection and explicit confirmation. Unknown device types or incompatible settings are reported, not silently transformed. Never import credentials unnecessarily or overwrite the LedFx installation. A fixture may start as an unplaced virtual segment until the user maps it.

The import also covers LedFx **scenes** (virtual → group of the imported fixtures, effect `type`/`config` translated through a mapping table, `activate`/`ignore`/`forceblack` actions), **playlists** (scene lists with durations; `shuffle` and `timing.jitter` map to the playlist `mode`/`jitter` fields), `user_gradients`/`user_colors` (custom palettes), `user_presets`/`ledfx_presets` (effects) and a safe subset of `audio`. `game_of_life` effects map to `game_of_life` layers, and `gifplayer`/`imagespin`/`image` map to `image` layers when the referenced file name matches a built-in picture or an uploaded media asset (otherwise the assignment is skipped with the file name in the reason). Rules: the report lists counts, warnings, `scene_report`, `playlist_report`, `effect_notes`, `unchanged` and `updates`; unmapped effect types, missing virtuals and specialized (motor/laser) targets skip the affected assignment with an explicit warning; every generated id lives in the `ledfx-` namespace and derives from LedFx ids, so a repeat import reports identical items `unchanged` and skips (or, with `overwrite`, updates) differing ones without touching entities outside that namespace; all writes, including the audio settings, commit in one transaction; scenes and playlists are stored inactive and the import never changes the playing scene, schedules, autoplay or audio capture (`enabled` stays off and a running capture is left alone). The planned result is graph-validated before it can be applied (`errors`, `applicable`).

The user's actual LedFx device inventory and version must be checked before marking migration complete.

### Device ownership

One ChromaFlow output compositor owns each active physical endpoint. All active fixtures for that endpoint are merged into coherent per-device frames. Multiple applications independently transmitting DDP to one target are not reliable arbitration.

States: configured/released, active, and observable error (with diagnostics); DDP/sACN are normally one-way UDP and successful transmission is not proof the physical device received or displayed the frame. Use management-protocol reachability when available and label it accurately.

A released device receives no ongoing frames from ChromaFlow; explicitly configure whether stop means fade to black or release/return to native behavior, since actual receiver timeout behavior varies. Do not black out or take control of unrelated devices on import or service startup. Release all outputs on demand. The `release_mode` policy applies once whenever ChromaFlow stops driving a device it was driving: on stop, shutdown, a scene or live-effect switch that no longer uses it (after the transition), the end of test playback, and when the device is disabled, deleted or re-addressed (at its old address). For a disabled device that single release frame is the last thing sent. Future optional input bridging may ingest LedFx output as a compositable layer.

### Custom fixtures and non-color channels

Custom profiles must describe actual wire mappings rather than assuming all outputs are consecutive RGB pixels. Spooboola should expose independently controllable color fixtures (including its water effect, wash, Derby, BeeEye, RGBW ball and extra RGB where supported by the verified firmware). Actual names/mappings and DDP behavior must be verified from firmware and hardware.

Non-color outputs and specialized attributes must be explicitly typed and excluded from generic color/effect rendering. Use profile-defined safe defaults and capability-specific controls; do not treat motors, lasers or other potentially hazardous outputs as ordinary RGB channels. Unknown or unmapped channels must not be driven speculatively. If a receiver needs a full frame, the profile must define appropriate values and ownership for every included channel.

## 4. Spatial editor

### Coordinate system

Use a documented right-handed coordinate convention: +X to the right, +Y up, +Z from front to back, in meters. Store positions, dimensions and rotations in local space with transforms to world coordinates. Rooms may have a parent world/installation transform; default world origin is explicitly defined by the user.

Approximation is sufficient: users may specify an estimated room width, height and depth and place fixtures visually. Unmapped devices can still use fixture-local effects.

### GUI interactions

- Orbitable 3D viewport and orthographic top, front and side views.
- Add/edit rooms with optional grid, snap-to-grid, dimensions, named orientation and floor/wall/ceiling reference planes.
- Drag a fixture into position, move/rotate/scale it with gizmos and edit numeric position, rotation and size.
- Select one or multiple fixtures, duplicate placements, undo/redo, zoom/pan and frame selection.
- Select a device/virtual from an unplaced inventory. Identify a physical device from its placement using explicit, bounded test playback.
- Show device name, fixture type, pixel/channel count, placement, orientation and group membership.
- Preview static and animated effects on geometry in the viewport. Provide a preview-only mode that never sends device packets.
- Allow approximate projected coverage to be set independently from hardware position. For example, a water projector on the floor may represent a patch on a ceiling. A single controllable emitter still has only one independent output color; sample at its selected representative point or aggregate over its coverage rather than pretending it can render multiple independent pixels.

### Geometry templates

| Template | Mapping behavior |
| --- | --- |
| Point / wash | One spatial sample or area-averaged sample per independently controlled light. |
| Linear strip | Uniform arc-length spacing between endpoints. |
| Matrix | Rectangular grid with explicit rows, columns, start corner, row/column order and serpentine/reversed wiring. |
| Ring | Evenly spaced angular samples with rotation/start offset and reversal. |
| Sphere / decorative fixture | Approximate surface layout when addressable; single emitter if not independently addressable. |
| Custom polyline | Uniform arc-length spacing along editable waypoints. |
| Custom points | Optional manually placed/imported pixel coordinates. |

Store geometry parameters and derive ordered pixel coordinates. Cache transformed coordinates; rebuild when placement or patch changes. Mapping from geometry index to wire index is explicit and testable. Validate counts, dimensions, degenerate paths, matrix dimensions and channel overlaps.

## 5. Spatial effect engine

An effect is conceptually a function of position, time and parameters:

    RGB(x, y, z, t, parameters)

Evaluate vectorized arrays of coordinates using NumPy, driven by a monotonic engine clock, not by GUI refreshes. A single frame timestamp is shared by all active effects and output devices. Use stable, documented color and brightness handling; prefer linear-light interpolation/compositing with per-device output calibration.

Coordinate modes (all use a single uniform physical scale `span = max(extent)` per target bounds — `0.5 + (p - centre) / span` per axis — so physical aspect ratio is preserved, the centre maps to 0.5, shorter axes occupy a centred sub-range and degenerate axes become 0.5):

- **World/room:** physical coordinates normalized over the union of all rooms' world bounds, so effects flow continuously across rooms.
- **Group:** coordinates normalized over the union of the world bounds of the rooms containing the group's targeted fixtures (not the targeted fixture points themselves), so adding or removing a fixture from a group never changes apparent scale or velocity; falls back to the targeted points' bounds when nothing is placed.
- **Fixture:** coordinates normalized separately for each logical fixture against its own full world points, so each fixture fills its long axis and keeps its own shape aspect, independent of any group range subset.

Provide deterministic behavior for degenerate/zero-width axes and unplaced fixtures.

### Fixture roles and capabilities

Each fixture carries a semantic `role`: `auto`, `addressable`, `matrix`, `emitter`, `wash`, `projector`, `accent` or `decorative`. `auto` derives the role from the profile, pixel count and placement geometry (`matrix` → matrix; `strip`/`polyline`/`ring` → addressable; single-pixel profile → emitter, or wash when a projected coverage area is sampled as an average; coverage on a non-matrix → wash; otherwise decorative when spatial, emitter when a single pixel). Derived capabilities (`role`, `kind`, `single_emitter`, `spatial`, `channels`, `pixels`) are resolved by `chromaflow/capabilities.py` and exposed via `/api/catalog`.

For a single-emitter fixture with a projected coverage box, only `wash` and `projector` roles average the coverage area; every other role samples the effect at the coverage centre (one point) so spatial effects are not averaged into an indistinct colour.

### Colour science and calibration

Palette interpolation is perceptual (OKLCH): lightness and chroma interpolate linearly, hue along the shortest arc; achromatic endpoints interpolate in OKLab so grays stay neutral. Exact stop positions return the stop colour. After compositing, a hue-preserving highlight shoulder compresses values above a knee (0.78) toward 1.0 by scaling RGB uniformly, keeping bright colours saturated instead of washing to white.

Per-device calibration adds linear-light **RGB gains** (`rgb_gains`, 0–2 per channel, applied before sRGB/gamma encoding) and an **RGBW extraction** fraction (`rgbw_extract`, 0–1: `white = min(rgb) * rgbw_extract`, `rgb = rgb - white`). Build effects as functions of a projected direction vector (including arbitrary diagonal direction), distance to an origin, or time. For example, a downward wave samples position along -Y; a front-to-back wipe samples +Z; a radial pulse samples distance to a chosen origin.

### Effect library

| Category | Initial or planned generators |
| --- | --- |
| Color | Static color, palette interpolation, HSV cycle, gradients |
| Spatial | Directional wave, wipe, chase, radial pulse, rotation |
| Modulation | Sine/breathing, triangle, noise, seeded random, phase offsets |
| Procedural | Ocean/water, fire, cloud/plasma, lightning simulation |
| Immersive scenes | Aurora curtains, fireworks, meteors, rain, vortex, galaxy nebula, matrix rain, laser fan, embers, kaleidoscope, DNA helix, confetti, ripple interference, silk/flame curtains, cyber tunnel, concentric shapes, smoke, soap film, lava lamp, searchlights |
| Atmospheric scenes | Rolling mist (`fog_bank`), god rays, bokeh drift, drifting snow, water caustics, storm ceiling (sheet lightning), sunlit dust motes, heat shimmer, fireflies, eclipse corona |
| Audio-reactive (spatial) | Audio energy wash, power bands, spectrum bars (axis or ring), 2D equalizer/waterfall, VU meter, audio wave, bass ripple, stereo field, onset sparks, pitch tracker, spectrum magnitude heat strip, multi-bar band meters (axis or radial), beat-hopping bar, beat-locked bleep/keybeat pings |
| Media and simulation | `image` (PNG/JPEG/WebP/GIF from the media library or a `builtin:*` picture, sampled on a spatial plane with fit/fill/tile, flip/rotate, scroll, grade and palette recolour; animated assets follow their frame timing) and `game_of_life` (seeded Conway-style automaton, preset or custom B/S rules, trails, wrap, plane mapping) |
| Matrix text and grading | `number` (5×7 pixel font: text, counter, stopwatch, countdown, simulated clock, marquee; effect-time driven, no wall clock) and `filter` (hue/saturation/brightness/contrast/gamma/tint/invert/posterize grade of its own palette or solid source) |
| Kinetic | Melt, twirl, scroll (gradient/bands/noise), wobble, bouncing packets, crawler, strobe, fade trails, pulse, glitch (strobe/pulse/glitch optionally beat-synced) |
| Timing | Looping keyframes, easing, playback speed and phase |
| Composition | Replace/normal, add, multiply, screen, mix, overlay, soft light, lighten, darken and difference |
| Transition | Fade, crossfade, dissolve, directional wipe |

Effect definitions should be portable, versioned JSON documents with validation, generator type, parameters, palette (literal stops, or `palette_ref` naming a built-in or custom palette), layers, blend mode, timing and coordinate mode. GUI controls are generated from parameter schemas (color pickers, sliders, selectors, curves). Keep parameters bounded and show units. Trusted local Python plugins may be added later; arbitrary uploaded executable code is not part of the initial GUI.

### Custom palettes

A `palettes` entity is a named list of `#rrggbb` colours (1-64) with optional ascending stop `positions` (0..1; evenly spread when absent), `description` and `version: 1`. A layer chooses its palette by literal `palette` stops or by `palette_ref` (a built-in palette id or a stored palette id; both together are rejected). Resolution order at render time: `palette`, `palette_ref`, a palette-typed generator parameter, the generator default; an unresolvable name falls back to the generator default so a frame never fails. Storage validates references (unknown names are rejected, a palette in use cannot be deleted, custom ids may not shadow built-in ids) and the compositor passes the stored palettes to the renderer, so editing a palette recolours every effect that references it. Palettes are included in export/import/backup; documents and exports written before palettes existed load unchanged (missing `palette_ref` and `palettes` default to none). REST: CRUD on `/api/palettes`, `POST /api/palettes/from-gradient` to convert a CSS/LedFx `linear-gradient(...)` (percent stops; optional `save`), custom palettes listed in `/api/catalog` with `builtin: false`.

### Visual effect designer

- Select preset or create new effect.
- Add/edit/reorder/delete layers and choose blend mode and opacity.
- Configure color stops, keyframes, interpolation, loop duration, phase, direction, origin, wavelength, speed and brightness.
- Preview immediately in a room or group; edit live without restarting the engine.
- Save as reusable effect; duplicate, import/export and validate schema versions.
- Keyframe timeline supports duration and interpolation, with logical looping and smooth wraparound.

Generators receive a context `(coords, t, params, palette, audio)`. `audio` is an immutable snapshot (section 5.1); with no audio it is deterministic silence, so every effect remains a pure function of its inputs and previews stay reproducible.

Each layer may carry a `transform` that remaps coordinates before the generator samples them, in this order, about the centre of the volume: `rotate`/`spin` around `rotate_axis`, `flip_x/y/z`, `radial` (X becomes distance from an axis, Y the angle, Z the position along it), `mirror`. It costs almost nothing and applies to every generator.

Keyframe semantics: a keyframe takes effect exactly at its time and the track wraps cyclically at `loop_duration`. Rate parameters (`speed`, `rate`, `rotation`, ...) and periods are *integrated* over time, so animating a speed changes how fast the pattern moves without making it jump. Animating a purely spatial scale (`bands`, `scale`, `count`) of a moving pattern is not compensated. Parameter overrides replace keyframes. Time-cycled palettes that do not end on their first colour blend back over the last 10 % of the cycle.

Example: Deep Ocean uses a 120-second palette cycle, a downward 20-second spatial wave and a 15-second slow breathing layer. It can target selected water lights, ambient fixtures, or the whole room without rewriting the definition.

**Reference preset pack.** The built-in library includes 12 curated **Reference** presets (`preset-ref-firelight`, `preset-ref-thunderstorm`, `preset-ref-underwater`, `preset-ref-aurora`, `preset-ref-ambient-flow`, `preset-ref-spatial-chase`, `preset-ref-embers`, `preset-ref-spectrum`, `preset-ref-bass-impact`, `preset-ref-musical-choreography`, `preset-ref-organic-plasma`, `preset-ref-cinematic-ambience`), each composed of an ambient foundation, a primary movement and at most one accent/transient layer (2-3 layers, mixed blend modes, cyclic keyframes, tuned palettes, no broad clipping). The flagship generators they build on (`fire`, `embers`, `aurora_curtains`, `plasma`) are vectorised and budgeted: fire uses irregular non-periodic flicker, hot cores and rising tongues under dark smoke, embers are independent hashed lifecycles fading in/out, aurora curtains are slanted ribbons with a sharp hem, soft upper fade and vertical rays, and plasma is a domain-warped multi-octave flow with vein ridges and slow morphing.

**Migration and evaluation.** Built-in presets are seeded into new databases only; `chromaflow.preset_migration` (`plan(store, refresh=False)`, `apply(store_or_db_path, refresh=False)`, CLI `python -m chromaflow.preset_migration --db PATH [--apply] [--refresh]`) adds missing built-in presets and, only with `refresh=True`, replaces stale built-in presets (ids present in `effects.preset_effects()`), never touching user effects, scenes, groups, spaces or fixtures. `chromaflow.visual_eval` (CLI `python -m chromaflow.visual_eval --out DIR`) renders effects on eight fixed layouts (single emitter, ambient wash points, strips, ring, matrix, sparse room, heterogeneous installation) through the real compositor and reports spatial/temporal contrast, saturation, highlight clipping, motion, discontinuity, coherence, coverage, render time and an optional audio correlation, with contact sheets and `metrics.json`/`summary.md`.

### 5.1 Audio subsystem

`chromaflow/audio.py` is split so the maths is testable without hardware:

| Part | Responsibility |
| --- | --- |
| `synth_block()` | Stateless, block-size-independent deterministic signals (`music`, `pulse`, `tone`, `sweep`) addressed by absolute sample index. |
| `AudioAnalysis` | Pure analysis core: feed mono/stereo float blocks, get an `AudioSnapshot`. No threads, clock or I/O. |
| `AudioSnapshot` | Frozen result: `level`, `peak`, `bands{bass,low_mid,mid,high_mid,treble}`, 64-bin log `spectrum` (30 Hz–16 kHz), 128-sample `waveform` (zero-crossing triggered scope), 36-row `history` (12 Hz, newest first, for waterfalls), `beat`/`beat_strength`/`since_beat`/`last_beat_at`/`beat_count`, `bpm`, `left`/`right`/`balance` (−1..1). All values 0..1 on a dB scale unless noted. |
| `AudioAnalyzer` | Lifecycle owner: applies `AudioSettings`, runs one worker thread (`chromaflow-audio`, daemon), publishes snapshots, reports `state` (`disabled`/`starting`/`running`/`ended`/`error`) and `last_error`. `threaded=False` plus `advance()`/`feed()` give fully deterministic tests. |

Analysis details: Hann-windowed 2048-point FFT (zero-padded ×2) per block (~45 Hz); bands are RMS-summed over fixed Hz ranges; spectrum bins are peak-picked in log-spaced ranges with a +2.5 dB/octave display tilt; level/bands/spectrum use instant attack and exponential release controlled by `decay`; `sensitivity` sets the dB floor (−30…−80 dB); `gain` and `offset` calibrate; a slow AGC (8 s half-life, boost only, ≤40×) lifts quiet sources. Beats are positive weighted spectral flux above an adaptive threshold (`mean + k·σ`, relative-to-mean gate, absolute floor, 200 ms refractory, warm-up), with `beat_sensitivity` scaling the thresholds; BPM folds inter-onset intervals into 60–180 BPM, rejects outliers and smooths. Silence is gated to exact zeros and never beats.

Engine integration: the engine applies settings when the store revision changes, takes **one** snapshot per tick and passes it to `Compositor.render_scene/render_live_effect`; previews call the compositor without a snapshot and get the analyzer's *current* snapshot through `Compositor.audio_provider`. Any analyzer failure falls back to silence; the render loop is never interrupted. The worker thread is created only while audio is enabled, stopped (and joined) on disable, settings change, engine stop and app shutdown. Snapshots older than 1.5 s are treated as silence so a stalled capture device cannot freeze visuals.

Settings (`settings.audio`, persisted, backward compatible — missing means defaults): `enabled`, `source` (`synthetic|file|device|snapclient`), `device`, `file_path`, `file_loop`, `gain` (0.1–10), `offset` (±0.5), `sensitivity`, `decay`, `beat_sensitivity` (0–1), `agc`, `synthetic_pattern`, `synthetic_bpm`, `synthetic_tone_hz`, `snapcast_host` (hostname/IP ≤255, default `127.0.0.1`; required when the snapclient source is enabled), `snapcast_port` (1–65535, 1704), `snapcast_instance` (1–255, 1), `snapcast_sample_rate` (8000–192000, 48000), `snapcast_bits` (16/24/32, 16), `snapcast_channels` (1/2, 2), `snapcast_binary` (≤512, default `snapclient`). API: `GET/PUT /api/audio/settings`, `GET /api/audio/status`, `GET /api/audio/devices`, `POST/DELETE /api/audio/synthetic` (temporary calibration signal). Audio endpoints use the same authentication as the rest of `/api`; no credentials are stored in audio settings.

Spatial adaptation: every audio generator maps the snapshot into normalised effect coordinates — band zones along an axis or radius (`audio_power`), frequency along one axis and amplitude/time along another (`spectrum_bars`, `eq2d`), propagation delay proportional to distance from `origin` using the loudness history (`audio_wave`), rings born at the beat and travelling outward at `speed` (`bass_ripple`), left/right channel energy anchored to opposite ends of an axis (`stereo_field`), beat-seeded spark bursts from `origin` (`onset_sparks`), dominant pitch mapped to an axis position (`audio_pitch`). Because coordinates are normalised per fixture/group/world, the same effect adapts to a strip, a wall, or a multi-room installation.

**Snapclient source.** `AudioAnalyzer` can run the Snapcast client `snapclient` (package `snapclient`, 0.31) as a managed child process: `argv = [binary, --host, host, --port, port, --instance, n, --logsink, null, --player, file:filename=stdout]`, no shell, stdin/stderr to `/dev/null`, stdout a binary pipe, own process group. The binary is `$CHROMAFLOW_SNAPCLIENT_BINARY` if set, else `snapcast_binary`, else `snapclient`. No playback device or ALSA is involved: snapclient writes the decoded stream in its native format (e.g. 48000:16:2 from the `music` stream of the Snapserver at 192.168.88.17:1704) and `snapcast_sample_rate/bits/channels` tell ChromaFlow how to decode it (little-endian signed PCM; 24-bit is carried in 32-bit containers as in Snapcast). The worker thread polls the pipe, re-blocks the byte stream into frame-aligned blocks of ~22 ms (same sizing as other pull sources) and feeds the unchanged analysis core, so level/bands/spectrum/beat/BPM/waveform/stereo behave as for every other source. Lifecycle: the process exists only while enabled; a settings change, disable or shutdown bumps the generation (stale output is ignored), sends SIGTERM to the process group at once, and escalates to SIGKILL after 1 s; the worker joins and closes the pipe. A missing/non-executable binary sets `last_error` (with an `apt install snapclient` hint) and waits for an explicit retry; a process that exits is reported (`snapclient exited unexpectedly (exit code N)`) and restarted with 1 s → 30 s exponential backoff (reset after audio was received); a running process delivering no PCM for 8 s is reported and recovers by itself. `GET /api/audio/status` adds `snapclient` (`kind`, `host`, `port`, `instance`, `sample_rate`, `bits`, `channels`, `binary`, `pid`, `process_running`, `connected`, `bytes`, `frames`, `restarts`, `last_exit_code`; `null` for other sources), also visible in `/api/diagnostics`. It requires the threaded analyzer. Setting `snapcast_binary` means the API can select an executable to run; protect remote access with the API token.

### 5.2 LedFx parity (audio and effects)

See the matrix in the README. Summary: audio capture/analysis, reactive and kinetic effect families, meters and beat/BPM are implemented natively and spatially; deliberate differences are the absence of non-DDP/sACN device integrations (Hue, Nanoleaf, Govee, LIFX, Twinkly, Art-Net, OpenRGB, serial), no video/webcam effects, no generic per-virtual blur (mirror/flip are layer transforms), no LedFx plugin/community packages or REST/WebSocket API compatibility (no aliases), and no `blender`/`clone` composites. GIF/image effects and Game of Life are adapted spatially (§5.3). LedFx matrix text and colour filters are covered by `number` and `filter`; the filter grades its own source because generators are pure functions of position and time and cannot read the layers beneath.

### 5.3 Media assets and simulations

**Media library.** `chromaflow/media.py` stores uploaded pictures in `<data-dir>/media/` (next to the database; the compositor owns one `MediaLibrary`, so image layers always read the library of the data directory that is running). Pillow is an optional extra (`media = ["pillow>=10"]`) imported lazily; there is no mandatory new dependency. Names are an allow-list (`[A-Za-z0-9][A-Za-z0-9 _.-]*`, no `..`, known extension, at most 64 characters), paths must be plain regular files directly inside the directory (symlinks and directories are ignored/refused), and uploads are limited (8 MiB, 16 megapixels, 300 frames, 128 assets, 256 MiB total), decoded to prove they render, must match their extension and `Content-Type`, and are written to a temporary file and moved into place atomically. Decoded RGBA frames (longest side ≤ 512 px, ≤ 48 MiB per asset) are kept in a bounded LRU keyed by `(path, mtime, size)`, so replacing or deleting a file takes effect on the next frame; failures are cached per revision. `builtin:*` pictures are generated procedurally (no Pillow, no files). REST: `GET /api/media`, `GET /api/media/status`, `PUT|DELETE /api/media/{name}`, `GET /api/media/{name}/meta|raw`; errors are `{detail}` with 400/404/413/415/503.

**`image`.** For each pixel the layer takes two normalised coordinates from the chosen plane (`xy`, `xz`, `yz`, or `auto` = the two axes with the largest extent), applies flip, rotation (image rotated clockwise in 90° steps), fit (stretch/fit/fill/tile with `aspect` keeping pixels square), zoom, offset and scroll (pictures/s, `speed` and scrolls are integrated rates so keyframing them never lurches), samples the frame bilinearly in linear light with premultiplied alpha (or nearest), then applies saturation/contrast/brightness, optional palette recolour (brightness→palette or hue→palette) and tint, and composites over `background` with `opacity`. Animated frames are selected by `speed·t` against the asset's frame durations (loop or hold the last frame). Missing, invalid or Pillow-less assets render a dim deterministic shimmer; the layer never raises at render time. The idle reason is available from `MediaLibrary.load()` and, for files, `GET /api/media` (`error`).

**`game_of_life`.** Generations come from `chromaflow/simulation.py`: generation *k* of a board is a pure function of `(birth mask, survive mask, seed, width, height, wrap, density)`; the generator uses `step = floor(t / step_seconds)`, splits it into an epoch (`step // restart_after`, which re-seeds deterministically) and a generation within the epoch, so any `t` costs at most `restart_after` generations from the nearest cached one. `LifeCache` is a thread-safe LRU (bounded entries and bytes) of generations, storing every 16th and the requested one; each state holds alive, age and "generations since death" planes, which give age colouring and exact fading trails (`trail^(d+fraction)`). Cells map from the plane with a board centre, size, optional square cells and gap; outside the board the layer shows `background`. Rules: Conway, HighLife, Seeds, Day & Night, Replicator, Maze or custom digits (validated by the generator's `check` hook). A still life or dead board simply holds (until the next restart).

## 6. Groups, scenes and automation

Groups are arbitrary selections of fixtures or pixel subsets and may cross device and space boundaries. Provide GUI create/rename/reorder/delete, membership filtering, multi-select and optional nested groups only if cycle validation is implemented.

Scene editing assigns effects and parameters independently to each group. Support scene transitions, global master brightness, group brightness, pause/stop/release, playlists, optional scheduled activation and temporary overrides.

**Playlists.** `Playlist` = `items[{scene_id, duration_s 0.1..86400}]`, `loop`, and the optional, backward-compatible `mode` (`sequential` | `shuffle`), `jitter` (0..1) and `seed` (uint32). The engine keeps a playlist *session*: an order per cycle (identity, or a permutation seeded by `seed|engine session seed`, playlist id and cycle number; the first item of a cycle never equals the previous cycle's last), the (cycle, position) cursor, and a per-(cycle, position) jitter factor in `1 ± jitter`, so every item is revisited with identical timing when stepping back/forward. The effective duration is `clamp(duration_s × factor, 0.1 s, 24 h)` and is compared with the scene's own pause-aware clock, so pause/resume, transitions and stalls behave as for fixed durations (overshoot is carried across items; a stall longer than a second starts the next item fresh). `playlist_index` in the engine state stays the index into `items`; `state.playlist` adds `mode`, `jitter`, `cycle`, `position`, `order` and `item_duration_s`. Next/previous (`/api/engine/playlist/next|prev`) move along the played order and keep a paused show paused. Starting a playlist resets the session; any direct scene activation, live effect or stop leaves playlist mode. Editing a running playlist re-seats the session when the item count or mode changes.

When groups overlap, the compositor must apply a deterministic documented priority/order and blend policy at the pixel/attribute level; do not use last UDP packet as conflict resolution. The GUI should expose overlaps. Defaults should be predictable (explicit z-order/priority, replace) and allow compositing only for compatible attributes.

MQTT topics and REST endpoints expose discovery/status, scene start/stop/pause, effect parameters, brightness and release. Define an explicit, versioned API contract, use configurable topic prefix, and publish state; prevent command/state feedback loops. Optional Home Assistant discovery (`mqtt.ha_discovery`, `mqtt.ha_discovery_prefix`, off by default) publishes retained discovery configs for master brightness (`number`), blackout and pause (`switch`), scene (`select`, option labels = scene names, plus a retained `<prefix>/scene/active`) and release (`button`) under one device, re-publishes on reconnect and scene-list changes, and removes them with empty retained payloads when disabled or re-prefixed. Scheduling should respect configured local timezone and document missed-run/restart behavior. Times skipped when clocks go forward run in the first minute after the gap; times repeated when they go back run once; runs missed while the service is down are not replayed. Persist configuration; automatic playback after restart is opt-in.

## 7. GUI information architecture

| Page | Function |
| --- | --- |
| Dashboard | Active scenes, playback, master brightness, status, release controls, compact audio meter. |
| Devices | Discover/import, configure, patch, identify, test and inspect. |
| Spaces | 3D/orthographic spatial room editor, geometry templates and live preview. |
| Groups | Create and edit selections; highlight members in spatial editor. |
| Audio | Source (synthetic/file/device/Snapclient with host, port, instance, format, binary) selection, gain, sensitivity, decay and beat controls, live level/band/stereo/beat meters, spectrum and waveform. |
| Media | Upload, preview (thumbnails through the authenticated raw endpoint) and delete pictures/GIFs, usage by effects, Pillow-missing notice, size limits. |
| Effects | Preset library (Audio, Media and Simulation family filters, AUDIO badges), asset picker for `image` layers, layer editor, palette selector (built-in and custom, with a palette manager and CSS/LedFx gradient import) and keyframe controls, preview/play. |
| Scenes | Multi-group assignments, priority, transitions and activation. |
| Automation | MQTT control settings, schedules and playlists. |
| Diagnostics | Frame rate, timing, packet counters, errors and management reachability where available. |

Desktop-first responsive web interface; normal operations must not require a CLI or editing files. The preview represents commanded output, not camera feedback or receiver confirmation.

## 8. Architecture and technology

- Python 3, asyncio for control plane and transport scheduling; NumPy for vectorized effect evaluation.
- FastAPI REST API and WebSocket status/live preview; TypeScript frontend with Three.js for spatial visualization.
- SQLite with migrations for configuration and scene persistence; versioned JSON import/export.
- Linux service deployment and/or Docker; document network requirements for UDP multicast/discovery and host networking where applicable. No mandatory external DB/Redis/cloud dependencies.
- Modular transport adapter interface for DDP, sACN and future Art-Net. MQTT is control plane/integration, not mandatory pixel transport.

Pipeline:

    GUI / REST / MQTT
          -> scene manager and playback clock
          -> compiled spatial coordinates and fixture masks
          -> vectorized effect layer generation
          -> deterministic composition and calibration
          -> device patch/frame buffers
          -> DDP or E1.31 transport
          -> physical receivers

Use a single logical render loop with monotonic timing, configurable target FPS and per-device rate limits. Target 30 FPS initially; 60 FPS is a stretch/optional target subject to benchmarking. Separate device network failures from the engine loop, avoid unbounded send queues, skip stale frames rather than accumulating lag, and surface overruns. Device buffers are independent of group enumeration. Synchronization across UDP/Wi-Fi receivers is best-effort; do not promise hard real-time or exact hardware latch alignment.

Provide gamma, brightness-limit and channel-order calibration per device/fixture. Define a deliberate RGB-to-RGBW conversion policy and avoid applying white-channel conversion twice when receivers already do it.

Validate domain data centrally; keep rendering isolated from web requests and configuration mutation. Apply validated configuration snapshots at frame boundaries. Use bounded preview frame rates and payloads so multiple browser clients do not degrade output.

## 9. Safety, privacy and operational controls

Operate as a local-network service. Bind to loopback or explicitly configured interfaces, add authentication for non-local access/commands, validate all API/import inputs, limit outbound targets to configured authorized LAN devices, and keep credentials out of exports and logs. Do not expose unauthenticated control to the public internet. Provide packet-free preview, explicit activation, master blackout for controlled color outputs, release and clear error states. Guard specialized outputs by profile and keep them outside ordinary color effects. A blackout/release command does not prove hardware response; document receiver timeout and fallback behavior.

A missing device, malformed import, invalid patch or packet delivery error must not crash the engine or corrupt existing configuration. Configuration export/import and backup/restore must be available through the GUI.

**Portable archives.** The JSON export (`chromaflow-export` v1) stays the canonical configuration format and is read unchanged by every version. Uploaded media is carried by `chromaflow-archive` v1 zips (`chromaflow/archive.py`): `manifest.json` (`format`, `version`, `created_at`, `has_config`, `media[{name,size,sha256}]`), optional `config.json` (a normal export) and flat `media/<name>` entries, produced by `GET /api/config/export?media=true`, `chromaflow export *.zip` and as the `<backup>.media.zip` companion of each SQLite backup. Reading is allow-list based and never extracts by path: only those entry shapes with valid media names; no folders, traversal, absolute/drive paths, backslashes, symlinks, encryption or duplicates; bounded entry count, per-entry (8 MiB for media, 32 MiB for config) and total (media library limit) sizes enforced while reading rather than from headers; checksums verified. Import (`POST /api/config/import-archive`, raw body, `dry_run` default true, `confirm` required to apply) validates the configuration graph and decodes every image (magic-byte check without Pillow) against the media-library limits before any write; media writes are additive and atomic per file. Restore of a backup validates the companion first; a bad companion is reported and does not block the configuration restore.

## 10. References and verification

- [WLED DDP documentation](https://kno.wled.ge/interfaces/ddp/)
- [WLED E1.31 and Art-Net documentation](https://kno.wled.ge/interfaces/e1.31-dmx/)
- [LedFx configuration import/export documentation](https://docs.ledfx.app/en/latest/howto/example_config.html)
- [LedFx networking and protocol notes](https://docs.ledfx.app/en/latest/troubleshoot/network.html)

Confirm actual receivers, firmware, WLED settings, supported LedFx version and protocol field behavior during implementation. These documents specify intended behavior, not evidence that ChromaFlow already implements it.
