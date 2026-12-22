# Performance benchmarks

Environment for every number below: Linux LXC container (unprivileged, 4 vCPU, **shared and busy: load
average 17-20**), Python 3.13.5, NumPy 2.5.5, 2026-12-22. Treat them as conservative.

## Engine frame budget

`chromaflow benchmark --samples 10000 --devices 10 --rooms 4 --seconds 3 --target-fps 30`

- 10,000 mapped RGB/RGBW samples, 10 fixtures on 10 devices (7 DDP, 3 sACN unicast), 4 rooms
- Built-in **Deep Ocean** effect (3 layers) in world coordinate mode, 90 ticks
- Effect evaluation, compositing and per-device encoding; `send_enabled=False` (no UDP packets)

Three alternating runs of the previous and the current code (range):

| Metric | Before | After |
| --- | ---: | ---: |
| Average frame | 13.0-14.0 ms | 9.0-9.8 ms |
| p95 frame | 14.8-18.2 ms | 10.1-12.7 ms |
| Render-only rate | 71-77 FPS | 102-110 FPS |
| 30 FPS budget (33.3 ms at p95) | met | met |

The gain comes from caching normalised coordinates per group (they were rebuilt every frame) and from
faster hashing and palette lookup.

## Effects

`chromaflow benchmark --effects` prints the tables below: CPU milliseconds per frame, best of 5, for a
random 3D cloud of pixels, with synthetic music just after a beat. CPU time keeps results comparable on a
busy host. `tests/test_effects_quality.py` enforces a coarse limit at 5k pixels (50 ms at defaults).

### Changes in this pass (slowest 16 before)

| Effect | Before (1k / 5k / 20k) | After (1k / 5k / 20k) |
| --- | ---: | ---: |
| `preset-deep-space` | 17 / 42 / 208 | 9.3 / 23 / 122 |
| `preset-enchanted-forest` | 13 / 37 / 127 | 9.3 / 18 / 104 |
| `preset-onset-sparks` | 20 / 36 / 134 | 4.2 / 13 / 57 |
| `preset-midnight-aurora` | 12 / 35 / 160 | 6.7 / 20 / 89 |
| `nebula` | 5.0 / 28 / 112 | 2.7 / 17 / 70 |
| `preset-galactic-vortex` | 11 / 25 / 123 | 5.8 / 14 / 81 |
| `preset-ember-storm` | 7.7 / 25 / 113 | 6.6 / 17 / 77 |
| `preset-beat-riot` | 7.5 / 23 / 62 | 2.4 / 6.9 / 31 |
| `preset-pitch-aurora` | 8.9 / 22 / 68 | 3.4 / 11 / 46 |
| `onset_sparks` | 10 / 20 / 87 | 1.9 / 4.4 / 25 |
| `aurora_curtains` | 5.8 / 18 / 58 | 2.6 / 7.4 / 28 |
| `preset-flame-curtains` | 5.4 / 17 / 65 | 4.5 / 12 / 44 |
| `preset-wobble-room` | 4.8 / 15 / 60 | 2.5 / 6.9 / 28 |
| `preset-crawler-highway` | 4.6 / 14 / 59 | 2.9 / 10 / 37 |
| `preset-neon-melt` | 5.4 / 13 / 51 | 3.1 / 5.6 / 39 |
| `bounce` | 5.4 / 12 / 41 | 1.5 / 4.0 / 13 |

Lattice noise shares its per-axis hash terms between cell corners (bit-identical output), and blob effects
(`onset_sparks`, `bounce`, `fade`) use one blocked matrix product instead of a loop per blob.

### Generators, default parameters

| Generator | 1k px | 5k px | 20k px |
| --- | ---: | ---: | ---: |
| `nebula` | 2.5 | 11.8 | 61.6 |
| `soap` | 1.6 | 5.0 | 37.5 |
| `aurora_curtains` | 4.8 | 8.9 | 28.1 |
| `embers` | 2.6 | 5.8 | 26.9 |
| `smoke` | 2.2 | 6.6 | 25.9 |
| `onset_sparks` | 1.7 | 5.7 | 21.9 |
| `noise` | 0.9 | 4.5 | 21.5 |
| `fireworks` | 1.3 | 6.3 | 20.2 |
| `vortex` | 1.9 | 6.0 | 20.2 |
| `laser_fan` | 1.0 | 3.5 | 17.7 |
| `silk` | 0.8 | 4.5 | 16.6 |
| `helix` | 0.6 | 2.5 | 15.8 |
| `glitch` | 1.1 | 2.2 | 15.3 |
| `bounce` | 1.6 | 2.8 | 15.2 |
| `fade` | 1.3 | 2.6 | 13.9 |
| `kaleidoscope` | 1.2 | 3.1 | 13.9 |
| `crawler` | 1.2 | 3.7 | 13.5 |
| `searchlights` | 1.3 | 2.5 | 12.4 |
| `fire` | 1.3 | 3.6 | 12.2 |
| `rain` | 0.8 | 3.3 | 11.6 |
| `melt` | 1.1 | 2.5 | 11.4 |
| `confetti` | 1.1 | 3.7 | 11.3 |
| `hsv_cycle` | 0.6 | 2.7 | 11.2 |
| `ocean` | 0.8 | 3.4 | 10.6 |
| `matrix_rain` | 0.5 | 1.9 | 9.7 |
| `interference` | 0.8 | 1.5 | 9.1 |
| `meteors` | 0.6 | 1.4 | 9.0 |
| `lava_lamp` | 0.4 | 1.8 | 8.9 |
| `wobble` | 0.5 | 1.8 | 8.7 |
| `tunnel` | 0.8 | 2.2 | 8.5 |
| `bleep` | 1.5 | 2.6 | 8.4 |
| `eq2d` | 0.4 | 1.6 | 8.3 |
| `concentric` | 0.5 | 1.5 | 8.1 |
| `audio_pitch` | 0.5 | 1.6 | 8.0 |
| `audio_power` | 0.4 | 1.2 | 7.9 |
| `bass_ripple` | 0.6 | 1.8 | 7.5 |
| `rotate` | 0.5 | 1.3 | 7.4 |
| `sparkle` | 0.3 | 0.9 | 7.2 |
| `twirl` | 0.4 | 1.5 | 7.1 |
| `audio_wave` | 0.5 | 1.7 | 7.0 |
| `filter` | 0.6 | 1.4 | 6.9 |
| `radial_pulse` | 0.5 | 1.2 | 6.7 |
| `chase` | 0.5 | 1.1 | 6.5 |
| `audio_energy` | 0.4 | 0.8 | 6.2 |
| `stereo_field` | 0.4 | 1.2 | 6.2 |
| `wave` | 0.4 | 1.0 | 6.1 |
| `wipe` | 0.4 | 0.9 | 6.1 |
| `plasma` | 0.5 | 1.3 | 6.0 |
| `vu_meter` | 0.6 | 1.2 | 5.9 |
| `spectrum_bars` | 0.5 | 0.8 | 5.8 |
| `magnitude` | 0.7 | 1.6 | 5.6 |
| `pulse` | 0.2 | 0.7 | 5.5 |
| `strobe` | 0.3 | 1.1 | 5.4 |
| `number` | 0.8 | 1.4 | 5.1 |
| `gradient` | 0.2 | 0.6 | 3.8 |
| `multi_bar` | 0.4 | 1.3 | 3.8 |
| `scroll` | 0.2 | 0.7 | 3.6 |
| `breathe` | 0.3 | 0.6 | 3.6 |
| `palette_cycle` | 0.2 | 0.5 | 3.5 |
| `lightning` | 0.3 | 0.6 | 3.4 |
| `bar` | 0.3 | 0.6 | 2.2 |
| `solid` | 0.1 | 0.3 | 1.8 |

### Generators, every count / rate / lifetime at its maximum (10 slowest)

| Generator (worst case) | 1k px | 5k px | 20k px |
| --- | ---: | ---: | ---: |
| `fireworks` | 24.1 | 71.7 | 246.5 |
| `aurora_curtains` | 4.7 | 12.5 | 57.7 |
| `bounce` | 2.7 | 11.7 | 47.1 |
| `nebula` | 2.5 | 7.8 | 32.9 |
| `noise` | 2.4 | 4.1 | 32.1 |
| `onset_sparks` | 2.0 | 7.1 | 28.3 |
| `fade` | 2.7 | 6.6 | 28.0 |
| `crawler` | 2.1 | 5.9 | 25.1 |
| `searchlights` | 2.5 | 8.8 | 24.4 |
| `lightning` | 3.1 | 8.4 | 24.4 |

`fireworks` exceeds 50 ms at 5k pixels only here: maximum launch rate and fade keep about 40 bursts alive
at once, each with its own noise field. Its defaults are among the tables above.

### Presets

| Preset | 1k px | 5k px | 20k px |
| --- | ---: | ---: | ---: |
| `preset-deep-space` | 6.2 | 21.4 | 88.9 |
| `preset-enchanted-forest` | 10.0 | 19.0 | 80.3 |
| `preset-midnight-aurora` | 6.5 | 14.8 | 65.6 |
| `preset-galactic-vortex` | 6.3 | 14.2 | 57.0 |
| `preset-ember-storm` | 7.6 | 12.6 | 55.2 |
| `preset-ring-of-fire` | 3.3 | 8.0 | 35.2 |
| `preset-onset-sparks` | 2.9 | 8.8 | 35.1 |
| `preset-laser-club` | 3.2 | 9.4 | 34.6 |
| `preset-flame-curtains` | 3.3 | 9.0 | 34.0 |
| `preset-pitch-aurora` | 3.9 | 8.5 | 31.6 |
| `preset-beat-riot` | 3.6 | 7.5 | 30.9 |
| `preset-crawler-highway` | 4.1 | 7.0 | 30.6 |
| `preset-sunrise-grade` | 2.3 | 5.9 | 30.4 |
| `preset-dna-lab` | 1.7 | 6.9 | 25.8 |
| `preset-ripple-pond` | 2.9 | 6.3 | 25.3 |
| `preset-soap-bubble` | 1.7 | 5.0 | 24.4 |
| `preset-wobble-room` | 2.6 | 5.7 | 22.9 |
| `preset-smoke-machine` | 3.7 | 5.5 | 22.6 |
| `preset-neon-melt` | 2.7 | 7.0 | 19.9 |
| `preset-fireworks-finale` | 2.4 | 5.7 | 19.8 |
| `preset-matrix-code` | 2.8 | 5.8 | 18.1 |
| `preset-storm-front` | 1.8 | 4.6 | 17.7 |
| `preset-meteor-night` | 2.8 | 4.1 | 17.6 |
| `preset-cyber-tunnel` | 2.2 | 5.8 | 17.6 |
| `preset-rainy-neon` | 2.3 | 4.0 | 16.8 |
| `preset-confetti-party` | 2.3 | 5.8 | 16.8 |
| `preset-bass-cathedral` | 1.6 | 3.5 | 15.8 |
| `preset-twirl-tunnel` | 1.5 | 3.8 | 15.5 |
| `preset-kaleidoscope-bloom` | 1.5 | 4.0 | 15.5 |
| `preset-keybeat-club` | 2.0 | 4.3 | 14.6 |
| `preset-glitch-storm` | 1.0 | 3.3 | 12.5 |
| `preset-magnitude-glow` | 1.6 | 3.9 | 12.5 |
| `preset-vu-pillars` | 1.5 | 2.8 | 11.3 |
| `preset-waterfall-room` | 1.3 | 3.8 | 11.3 |
| `preset-spectrum-wall` | 0.9 | 3.6 | 11.2 |
| `preset-marquee-ticker` | 1.4 | 3.8 | 10.0 |
| `preset-stereo-horizon` | 1.2 | 2.6 | 9.4 |
| `preset-ocean-waves` | 0.6 | 1.7 | 7.5 |
| `preset-fireplace` | 1.0 | 1.9 | 7.5 |
| `preset-hypno-rings` | 0.5 | 2.0 | 6.4 |
| `preset-deep-ocean` | 0.6 | 1.9 | 6.4 |
| `preset-matrix-clock` | 0.9 | 1.6 | 6.0 |
| `preset-spinning-beams` | 0.5 | 1.1 | 5.9 |
| `preset-lava-lamp` | 0.8 | 1.2 | 5.0 |
| `preset-hsv-cycle` | 0.3 | 1.2 | 4.8 |
| `preset-aurora-wave` | 0.6 | 1.6 | 4.8 |
| `preset-radial-pulse` | 0.4 | 1.2 | 4.3 |
| `preset-warm-chase` | 0.5 | 1.2 | 3.3 |
| `preset-plasma-dream` | 0.4 | 1.1 | 3.2 |
| `preset-starlight` | 0.4 | 0.9 | 3.0 |
| `preset-top-down-sweep` | 0.3 | 0.9 | 2.8 |
| `preset-rainbow-flow` | 0.1 | 0.5 | 2.2 |
| `preset-lightning-storm` | 0.2 | 0.4 | 1.4 |
| `preset-gradient-sunset` | 0.2 | 0.5 | 1.4 |
| `preset-breathing-warm` | 0.1 | 0.6 | 1.3 |
| `preset-solid-warm` | 0.1 | 0.1 | 0.5 |

### Media and simulation generators

CPU ms per frame (best of 3, same host as above). `image` cost is dominated by the four-corner bilinear
gather plus, when enabled, the sRGB round trip of brightness/saturation/contrast or palette recolouring;
decoding happens once per asset revision and is cached (bounded LRU). `game_of_life` costs one grid
lookup per pixel plus at most one generation step per rendered frame (evolved grids come from a bounded
replay cache).

| Generator / preset | 1k px | 5k px | 20k px |
| --- | ---: | ---: | ---: |
| `image` (defaults) | 1.3 | 4.6 | 17.6 |
| `game_of_life` (defaults) | 0.7 | 1.7 | 8.0 |
| `preset-neon-sign` (2 image layers, one palette-recoloured) | 3.1 | 13.6 | 51.8 |
| `preset-gif-wall` (2 image layers, hue recolour) | 3.2 | 12.5 | 44.7 |
| `preset-pixel-marquee` | 1.5 | 4.9 | 24.9 |
| `preset-retro-life` | 1.0 | 2.3 | 12.1 |
| `preset-life-bloom` (2 simulations) | 1.4 | 4.2 | 17.0 |

## Notes

- Render and encode only: network, receivers and browser previews are excluded.
- A 30 FPS frame has 33 ms for *all* active layers. At 20k pixels the richest multi-layer presets exceed
  that on this host; use fewer layers, fewer pixels per group, or a lower `target_fps`.
- Rendering is single threaded and runs on the server's event loop, so API latency rises with frame time.
- Re-run on the target host before planning a large installation.
