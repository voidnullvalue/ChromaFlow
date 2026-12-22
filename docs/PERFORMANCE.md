# Performance benchmark

Measured with `chromaflow benchmark --samples 10000 --devices 10 --rooms 4 --seconds 3 --target-fps 30`
on 2026-12-21.

Environment: Linux LXC container (unprivileged), Python 3.13.5, NumPy 2.5.5.

Workload:
- 10,000 mapped RGB/RGBW samples across 10 devices (7 DDP, 3 sACN unicast) and 10 fixtures in 4 rooms
- Built-in **Deep Ocean** effect (3 layers: palette cycle, downward spatial wave, breathing) in world coordinate mode
- Full render path: effect evaluation → compositing → per-device frame encoding; `send_enabled=False` (no UDP packets)
- 90 ticks at a 30 FPS cadence

Result:

| Metric | Value |
| --- | --- |
| Samples | 10,000 |
| Fixtures / devices / rooms | 10 / 10 / 4 |
| Frames | 90 |
| Wall time | 1.270 s |
| Achieved rate (render-only) | 70.8 FPS |
| Average frame time | 14.11 ms |
| p95 frame time | 17.38 ms |
| Max frame time | 24.82 ms |
| 30 FPS budget (33.33 ms) | met (p95 < 33.33 ms) |

Notes:
- This is a render+encode benchmark, not a hardware/display timing claim. Network send/socket overhead, receiver behavior and GUI preview load are excluded; loopback UDP tests cover framing separately.
- Re-run on the target host with `chromaflow benchmark`; adjust `--samples`, `--devices`, `--rooms` to match the installation.
- The 30 FPS target at 10,000 samples is a benchmark target from the implementation plan; 60 FPS was not targeted or measured.
