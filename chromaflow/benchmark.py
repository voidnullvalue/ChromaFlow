"""Synthetic engine benchmark: N mapped samples across mixed-protocol devices.

Measures the full render path (effect evaluation, compositing, device encoding)
at a target cadence without emitting network packets. Useful for checking the
30 FPS @ 10,000 samples target on a given host.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import effects as fx
from .engine import Engine
from .storage import Store


def build_benchmark_store(samples: int = 10000, devices: int = 10, rooms: int = 4) -> Store:
    samples = max(1, int(samples))
    devices = max(1, min(int(devices), 64))
    rooms = max(1, int(rooms))
    tmp = tempfile.mkdtemp(prefix="chromaflow-bench-")
    store = Store(Path(tmp) / "bench.db")

    # Rooms in a 2x2-ish world grid (all in the shared world coordinate system).
    room_ids = []
    for r in range(rooms):
        rid = f"room-{r}"
        room_ids.append(rid)
        store.put("spaces", {
            "id": rid, "name": f"Room {r}", "width": 5.0, "height": 3.0, "depth": 4.0,
            "origin": [float((r % 2) * 6), 0.0, float((r // 2) * 5)],
        })

    per_device = samples // devices
    remainder = samples - per_device * devices
    fixtures: list[str] = []
    for d in range(devices):
        count = per_device + (1 if d < remainder else 0)
        if count <= 0:
            continue
        proto = "ddp" if d % 3 != 2 else "sacn"
        dev = {
            "id": f"dev-{d}", "name": f"Bench {'DDP' if proto == 'ddp' else 'sACN'} {d}",
            "protocol": proto, "host": "127.0.0.1",
            "port": 4100 + d if proto == "ddp" else 4200 + d,
            "pixel_count": count, "channels": "RGBW" if d % 7 == 6 else "RGB",
            "output_enabled": True,
        }
        if proto == "sacn":
            dev.update({"universe": 100 + d * 4, "universe_size": 510, "multicast": False})
        store.put("devices", dev)
        fid = f"fix-{d}"
        fixtures.append(fid)
        profile = "pixel-rgbw" if dev["channels"] == "RGBW" else "pixel-rgb"
        store.put("fixtures", {
            "id": fid, "name": f"Strip {d}", "device_id": f"dev-{d}",
            "profile": profile, "pixel_count": count, "start_pixel": 0,
        })
        rid = room_ids[d % rooms]
        # Spread fixtures along walls; matrix-ish geometry not needed for sample count.
        length = max(0.5, min(4.5, count * 0.02))
        store.put("placements", {
            "id": f"pl-{d}", "fixture_id": fid, "space_id": rid,
            "position": [2.5, 0.5 + (d % 5) * 0.5, 0.3 + (d % 4) * 0.9],
            "geometry": {"type": "strip", "length": length},
        })

    store.put("groups", {
        "id": "all", "name": "All bench fixtures",
        "members": [{"fixture_id": fid} for fid in fixtures],
    })
    # Use the built-in Deep Ocean effect (3 layers) for a realistic workload.
    deep = next((e for e in fx.preset_effects() if e["id"] == "preset-deep-ocean"), None)
    if deep is None:
        deep = {
            "id": "bench-effect", "name": "Bench effect", "coordinate_mode": "world",
            "loop_duration": 60, "layers": [
                {"type": "palette_cycle", "params": {"cycle_seconds": 60, "axis": "x"}},
                {"type": "wave", "params": {"speed": 0.05, "wavelength": 2.0, "direction": "down"}},
            ],
        }
    effect = dict(deep)
    effect["id"] = "bench-effect"
    effect["name"] = "Bench Deep Ocean"
    effect["coordinate_mode"] = "world"
    store.put("effects", effect)
    store.put("scenes", {
        "id": "bench-scene", "name": "Bench scene", "master_brightness": 1.0,
        "transition": {"type": "none", "duration": 0.0},
        "assignments": [{"group_id": "all", "effect_id": "bench-effect", "priority": 0,
                         "brightness": 1.0, "overrides": {}}],
    })
    return store


def run_benchmark(samples: int = 10000, devices: int = 10, seconds: float = 5.0,
                  target_fps: float = 30.0, rooms: int = 4) -> dict[str, Any]:
    store = build_benchmark_store(samples=samples, devices=devices, rooms=rooms)
    try:
        eng = Engine(store, clock=lambda: 0.0, send_enabled=False)
        eng.activate_scene("bench-scene")
        frames = max(1, int(round(seconds * target_fps)))
        per_frame: list[float] = []
        t0 = time.perf_counter()
        for i in range(frames):
            now = i / target_fps
            start = time.perf_counter()
            eng.tick(now=now)
            per_frame.append((time.perf_counter() - start) * 1000.0)
        wall = time.perf_counter() - t0
        arr = np.asarray(per_frame, dtype=float)
        snap = store.view()
        total_samples = sum(f["pixel_count"] for f in snap["fixtures"].values())
        result = {
            "samples": int(total_samples),
            "fixtures": len(snap["fixtures"]),
            "devices": len(snap["devices"]),
            "rooms": rooms,
            "target_fps": float(target_fps),
            "frames": frames,
            "wall_seconds": round(wall, 4),
            "achieved_fps": round(frames / wall, 2) if wall > 0 else 0.0,
            "avg_frame_ms": round(float(arr.mean()), 3),
            "p95_frame_ms": round(float(np.percentile(arr, 95)), 3),
            "max_frame_ms": round(float(arr.max()), 3),
            "within_30fps_budget": bool(float(np.percentile(arr, 95)) <= 1000.0 / target_fps),
            "active_fixtures": len(eng.state().get("active_fixtures", [])),
            "loop_errors": eng.last_loop_error,
            "transmits_output": False,
            "host": {"python": __import__("sys").version.split()[0], "numpy": np.__version__},
        }
        return result
    finally:
        store.close()


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Benchmark ChromaFlow render path")
    p.add_argument("--samples", type=int, default=10000)
    p.add_argument("--devices", type=int, default=10)
    p.add_argument("--rooms", type=int, default=4)
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--target-fps", type=float, default=30.0)
    args = p.parse_args()
    print(json.dumps(run_benchmark(args.samples, args.devices, args.seconds,
                                   args.target_fps, args.rooms), indent=2))


if __name__ == "__main__":
    main()
