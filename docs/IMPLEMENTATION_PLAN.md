# ChromaFlow: Implementation plan

This roadmap implements the [specification](SPECIFICATION.md) in independently testable vertical slices. Completion means demonstrated behavior, not merely adding source files.

## Phase 0 — Foundation and inventory

- [ ] Inspect the user's installed LedFx version/config export and enumerate device types, network endpoints, pixel counts, universes, virtuals and segments. Record sanitized test fixtures.
- [ ] Inspect Spooboola firmware/profile and document actual DDP channel layout; distinguish color outputs from other attributes.
- [ ] Establish repository structure, Python packaging, frontend build, linting, formatting, CI, unit/integration test harness, headless simulator and local dev instructions.
- [ ] Define versioned configuration schema and stable device/fixture identifiers; implement SQLite migrations and backup/export.
- [ ] Decide supported dependency versions and repository-compatible licensing (existing LICENSE is authoritative).

**Exit criteria:** A fresh checkout can run automated tests and launch an empty local development instance. Inventory unknowns are documented; no undocumented receiver mappings assumed.

## Phase 1 — Device transport and management

- [ ] Implement DDP packet encoding, fragmentation, offsets, sequence and frame completion.
- [ ] Implement E1.31/sACN packet encoding, source identity, priority, sequences, universe/slot mapping, unicast/multicast and termination policy.
- [ ] Implement device/profile/fixture patch model, range/overlap validation and RGB/RGBW capability handling.
- [ ] Implement device GUI CRUD, discovery where available, identifying/test colors and explicit activate/release.
- [ ] Add LedFx config import with dry-run, segment and reversed-index support, unsupported-type reporting and confirmation.
- [ ] Add simulated receivers and golden packet tests; physically validate at least one actual WLED DDP target and one actual E1.31 target with the user's approval/available hardware.

**Exit criteria:** Supported imported devices can be individually tested from the GUI without editing configuration files. DDP and E1.31 output can be decoded by test receivers across fragmentation/universe boundaries. Invalid mappings are rejected before output, and import is non-transmitting by default. Any unsupported actual LedFx device is listed explicitly.

## Phase 2 — Fixture groups and effect player

- [ ] Implement stable fixture-level selection, groups, memberships, masks, group/fixture-local dimensions and deterministic overlap priority.
- [ ] Implement monotonic render clock, frame compositor, per-device buffers, rate limits and bounded output.
- [ ] Implement static color, palette cycle, HSV cycle, gradient and breathe generators with GUI parameters and a basic preview.
- [ ] Implement preset persistence, live parameter updates, stop/release and master brightness.
- [ ] Validate custom Spooboola color fixture patch against observed firmware behavior; non-color outputs remain outside generic rendering.

**Exit criteria:** Two groups using different fixtures on one physical device can render independent effects without competing streams. A group containing DDP and E1.31 devices can run a synchronized slow color cycle (best-effort hardware display timing), change brightness/speed live, and keep running after the GUI closes.

## Phase 3 — Spatial mapping and directional effects

- [ ] Add room/world coordinate system, dimensions, fixture transforms and geometry generation.
- [ ] Add Three.js room editor with orbit and orthographic views, drag/drop, move/rotate/scale, grid snapping, numeric fields, unplaced inventory, group highlighting and persistence.
- [ ] Implement point, strip, matrix (including wiring order), ring, sphere/point and custom path templates.
- [ ] Support separate representative point or coverage geometry for single-output projectors.
- [ ] Cache pixel coordinates and add vectorized world/room, group and fixture sampling modes.
- [ ] Implement top/bottom, front/back, left/right, arbitrary-direction and radial waves/wipes, with position/width/speed/phase controls.
- [ ] Display live animated preview without activating physical outputs.

**Exit criteria:** A user can visually map a room containing at least one strip, one matrix and one point fixture without coding. A top-to-bottom wave reaches higher coordinates before lower coordinates, front-to-back respects Z, and reversed matrix/strip wiring still aligns with physical positions. Unplaced fixtures can remain in local effects. Save/reload restores geometry and preview-only operation sends zero output packets.

## Phase 4 — Visual effect designer

- [ ] Implement versioned reusable JSON effect definitions with typed parameter schemas.
- [ ] Build palette editor, animated parameter controls, layer list, blend modes, timeline/keyframes, easing and loop controls.
- [ ] Add ocean/water, noise/plasma and fire effects; provide extensible generator interface.
- [ ] Add save/duplicate/import/export, validation, error handling and live spatial preview.
- [ ] Test rendering determinism at fixed time/seed and validate interpolation, loop boundaries and color conversion.

**Exit criteria:** Entirely within the GUI, create a reusable looping ocean effect from a palette cycle, directional wave and brightness modulation. Save, reload, modify and apply it to a group with no code or firmware changes. Playback produces deterministic preview and output frames at a common timestamp.

## Phase 5 — Scenes and automation

- [ ] Implement multi-group scene editor, priorities, transitions, play/pause/stop, temporary overrides, scene playlists and master release.
- [ ] Add authenticated REST control and WebSocket state, optional MQTT command/state integration and configurable scheduling.
- [ ] Add transactional scene changes, startup behavior settings and recovery/backup restore.
- [ ] Document coexistence with LedFx: explicit release, receiver timeout behavior and how to avoid concurrent output streams.
- [ ] Add Debian-/Void-friendly generic Linux install/service instructions and container deployment guidance if supported.

**Exit criteria:** A saved scene assigns different effects to at least two groups, transitions without unintended intermediate output, supports GUI and MQTT/REST activation, and persists across restart. Closing a browser does not stop playback. Restart does not unexpectedly activate outputs unless explicitly configured.

## Phase 6 — Expansion and hardening

- [ ] Evaluate optional DDP/E1.31 input bridge so LedFx can become an effect input layer; add explicit source ownership and packet-loop prevention.
- [ ] Evaluate Art-Net and additional actual inventory requirements.
- [ ] Add more geometry/placement tools, installation-level multi-room mapping and reusable profile/palette packs.
- [ ] Evaluate trusted local effect plugins with documented lifecycle and isolation limitations.
- [ ] Benchmark scalability, resilience and network behavior; tune rate/preview limits.
- [ ] Prepare installable packages and releases, user documentation and reproducible test configurations.

## Test and acceptance strategy

| Area | Automated coverage / evidence |
| --- | --- |
| Protocol codecs | Golden packet bytes, offsets, fragment length, completion flags, sequence wrapping, universe/slot boundaries, unicast/multicast destination selection, release semantics. |
| Import | Supported and unsupported fixtures, different config versions, duplicate/invalid mappings, missing fields, segment reversal, no credentials or unexpected activation. |
| Geometry | Strip endpoints, matrix dimensions/serpentine/reversal, ring phase, polyline arc length, world transform/rotation, degenerate axes, point vs projection semantics. |
| Effect math | Fixed-time samples, direction order, palette interpolation, wraparound, modulation bounds, blend order, deterministic seed, RGB/RGBW conversion. |
| Compositor | Disjoint fixtures on one device, overlapping groups, multi-device groups, priority/fades, excluded channels and unrelated-device isolation. |
| Engine | Independent of GUI lifecycle, monotonic timing, bounded queues, packet loss/failure handling, stale-frame skipping, configurable FPS and release. |
| GUI | CRUD, import preview, mapping interactions, group/scene configuration, effect editor, live preview and persistence; browser automation for common user workflows. |
| Security and ops | Invalid input/patch rejection, unauthorized command rejection, credential redaction, config backup/restore, opt-in startup playback, preview sends no UDP. |
| Hardware | Actual LedFx inventory audit; WLED DDP, E1.31 fixture(s), Spooboola mapping checks and receiver-specific stop/release behavior. Record failures and untested devices explicitly. |

Target an initial benchmark of 30 FPS at 10,000 mapped RGB samples across simulated mixed-protocol endpoints on a representative Linux host; record actual hardware, effect complexity, frame time, overruns, CPU, memory, output rate and whether preview is active. This is a performance target, not a measured result. Higher FPS and hardware synchronization claims require measurements. Include at least a single-device and multi-device benchmark, including a slow receiver or unreachable destination.

## Suggested repository organization

    chromaflow/
      api/           HTTP and WebSocket control
      core/          scene clock, domain models, renderer and compositor
      geometry/      coordinate transforms and geometry templates
      effects/       generator registry and built-in effects
      protocols/     DDP and E1.31 adapters
      integrations/  discovery, LedFx import and MQTT
      storage/       schema, migrations and persistence
    frontend/        TypeScript GUI and spatial editor
    tests/           unit, packet, integration and browser tests
    docs/            specification, architecture and user documentation

Keep boundaries simple initially; refactor only where actual complexity warrants it. The first implementation should deliver a working test-color vertical slice before investing in elaborate UI or an extensive effect library.

## Decisions to revisit with real hardware

- Which precise LedFx device configurations exist and which can be imported losslessly?
- What is the actual Spooboola fixture/channel profile, including receiver behavior when color updates omit unrelated channels?
- Which WLED/sACN targets support RGBW, offset patching, multicast and timeout/release semantics?
- Which effects need absolute meter scale rather than normalized bounds?
- What group-overlap behavior and restart preferences work best in the user's installation?
- What practical device/FPS ceiling is supported on the chosen host and network?

Do not block fundamental fixture/group/spatial rendering on future Art-Net, LedFx input bridging or plugin work.
