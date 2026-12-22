# LedFx inventory audit (read-only)

Audit date: 2026-12-21. Source: a local LedFx 2.2.1 instance, fetched read-only via
`GET /api/info` and `GET /api/config` (no LedFx files were modified, no output was sent).
ChromaFlow command used:

```bash
chromaflow import-ledfx http://<ledfx-host>:8888 --apply
```

## Source inventory

- LedFx version: **2.2.1** (config schema `configuration_version` = **2.3.6**)
- Devices: **31** total
  - **18 WLED** (DDP sync mode): 2 RGBW (`rgbw_led: true`), 16 RGB; one reported
    offline by LedFx (`online: false`) at audit time. Pixel counts 7–288.
  - **5 E1.31/sACN**: four RGB outputs (one 70-pixel, three single-pixel) plus one
    single-pixel **Projector Motor** (`icon_name: mdi:fan`, universe 3).
    Two single-pixel universes share the same projector receiver host:port
    (universes 1 and 2), confirming sACN endpoints must be unique per universe,
    not per host:port.
  - **2 DDP**: one 1-pixel target, and **SPOOBOOLA** (11 pixels; `send_black_on_segment_release: true`).
  - **6 dummy** devices: virtual-only masks/foreground/background layers
    (`sides-*`, `projector-h801-*`) with no physical protocol mapping.
- Virtuals: **41** (list format in the API response; 4-element array segments
  `[device_id, start, inclusive_end, reverse]`).

## Spooboola channel layout inferred from LedFx virtuals

The LedFx device is an 11-pixel DDP target. Its virtuals reveal the logical channel map:

| Pixel | Virtual / fixture | Classification | Import decision |
| --- | --- | --- | --- |
| 0 | SPOOBOOLA BeeEye | colour | imported as `point-rgb` fixture |
| 1 | SPOOBOOLA Derby | colour | imported as `point-rgb` fixture |
| 2 | SPOOBOOLA Wash | colour | imported as `point-rgb` fixture |
| 3 | SPOOBOOLA RGBW | colour (RGBW stream format unverified) | imported as `point-rgb` fixture, flagged |
| 4 | SPOOBOOLA Red Laser | non-colour / laser | **excluded** (specialized) |
| 5 | SPOOBOOLA Green Laser | non-colour / laser | **excluded** (specialized) |
| 6 | SPOOBOOLA Water Motor | motor | **excluded** (specialized) |
| 7 | SPOOBOOLA BeeEye Motor | motor | **excluded** (specialized) |
| 8 | SPOOBOOLA Laser Motor | motor/laser | **excluded** (specialized) |
| 9 | SPOOBOOLA Derby Motor | motor | **excluded** (specialized) |
| 10 | SPOOBOOLA Green Star Laser | non-colour / laser | **excluded** (specialized) |

This mapping is inferred from LedFx virtual names only. Firmware channel semantics
(especially the RGBW ball's wire format and whether excluded channels must still be
present in a DDP frame) still require firmware/hardware verification before output is
enabled for Spooboola.

## Import result

`import-ledfx --apply` into ChromaFlow:

| Result | Count | Notes |
| --- | --- | --- |
| Devices imported | 24 | 18 WLED (as DDP) + 4 sACN + 2 DDP; **all created output-disabled** |
| Fixtures imported | 27 | one-pixel outputs use `point-rgb`/`point-rgbw`; RGBW WLEDs use `pixel-rgbw` |
| Unsupported | 6 | dummy/virtual-only devices reported, not imported |
| Specialized (excluded) | 8 | Projector Motor + 7 Spooboola motor/laser channels; listed, never driven as RGB |
| Skipped | 0 | both projector universes accepted (per-universe endpoint ownership) |

## Read-only WLED probe

One reachable WLED target was probed through ChromaFlow's read-only discovery helper
(`/json/info`): WLED **17.0.0-dev**, **189 LEDs**, `rgbw: true`, matching the LedFx
device entry. Most `.local` hostnames were not resolvable from the ChromaFlow container
at audit time, and some LedFx devices were unreachable from this host; they remain
configured but **output-disabled**.

## Hardware validation status

- **Data pull**: done (LedFx config/virtuals/info read-only; imported disabled).
- **Output transmission**: **not started** — no DDP or sACN packets have been sent to the
  real receivers yet. Enabling output requires releasing the same endpoints in LedFx
  first to avoid competing streams.
- **Still to verify on hardware**: real WLED DDP reception for one RGB and one RGBW
  target; sACN reception for the projector universes and Air Purifier; Spooboola
  firmware mapping and specialized-channel behavior; receiver timeout/release behavior.
