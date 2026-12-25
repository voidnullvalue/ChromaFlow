"""Effect robustness, continuity, visibility on real fixture shapes, and performance bounds."""

from __future__ import annotations

import functools
import itertools
import warnings

import numpy as np
import pytest

from chromaflow import effects as fx
from chromaflow.audio import SILENT, AudioAnalysis, AudioSnapshot, synth_block
from chromaflow.benchmark import _best_cpu_ms, benchmark_audio, format_effects_benchmark, worst_case_params
from chromaflow.models import ValidationError, validate_model


def _c(rgb):
    """Expected linear color after the hue-preserving highlight shoulder."""
    return fx.compress_highlights(np.asarray(rgb, dtype=float))

SPATIAL = ("concentric", "smoke", "soap", "lava_lamp", "searchlights")
SPATIAL_PRESETS = ("preset-lava-lamp", "preset-smoke-machine", "preset-soap-bubble", "preset-hypno-rings",
                   "preset-ring-of-fire")
MUSIC = benchmark_audio()
CLIPPED = AudioSnapshot(
    seq=1, time=1.0, active=True, level=1.0, peak=1.0,
    bands={b: 1.0 for b in ("bass", "low_mid", "mid", "high_mid", "treble")},
    spectrum=np.ones(64), waveform=np.ones(128), history=np.ones((36, 64)), beat=True, beat_strength=1.0,
    since_beat=0.0, last_beat_at=1.0, beat_count=1, bpm=900.0, left=1.0, right=1.0, balance=1.0)
G = np.linspace(0.0, 1.0, 21)
HALF = np.full(21, 0.5)
WALL = np.stack([a.ravel() for a in np.meshgrid(G, G, [0.5])], axis=1)
H_STRIP = np.stack([G, HALF, HALF], axis=1)
V_STRIP = np.stack([HALF, G, HALF], axis=1)
ROOM = np.random.default_rng(0).random((400, 3))
SHAPES = {
    "empty": np.zeros((0, 3)),
    "one": np.full((1, 3), 0.5),
    "duplicates": np.full((5, 3), 0.5),
    "strip": H_STRIP,
    "corners": np.array(list(itertools.product((0.0, 1.0), repeat=3))),
    "outside": np.random.default_rng(1).random((20, 3)) * 200.0 - 100.0,
    "room": ROOM[:60],
}


def layer(gtype, **kw):
    params = {k: v for k, v in kw.items() if k not in ("keyframes", "transform", "palette", "blend_mode", "opacity")}
    extra = {k: v for k, v in kw.items() if k not in params}
    return {"type": gtype, "params": params, **extra}


def effect(*layers, loop=10.0):
    return {"loop_duration": loop, "layers": list(layers)}


def show(coords, t, *layers, audio=None, loop=10.0):
    return fx.render_effect(effect(*layers, loop=loop), coords, t, audio=audio)


def bright(rgb):
    return fx.linear_to_srgb(rgb).max(axis=1)


def param_sets(gen, rng):
    """Defaults, both extremes, unbounded-looking vectors and random valid combinations."""
    numeric = [s for s in gen.params if s["type"] in ("number", "int")]
    vectors = [s for s in gen.params if s["type"] == "vec3"]
    yield {}
    yield {s["name"]: s["min"] for s in numeric}
    yield {s["name"]: s["max"] for s in numeric}
    if vectors:
        yield {s["name"]: [1e300, -1e300, 10**400] for s in vectors}
    for _ in range(4):
        out = {s["name"]: s["min"] + (s["max"] - s["min"]) * float(rng.random()) for s in numeric}
        out |= {s["name"]: list(rng.random(3) * 4.0 - 2.0) for s in vectors}
        out |= {s["name"]: bool(rng.integers(2)) for s in gen.params if s["type"] == "bool"}
        out |= {s["name"]: str(rng.choice([o["value"] for o in s["options"]]))
                for s in gen.params if s["type"] == "select"}
        if "up" in out and out["up"] == out["axis"]:
            del out["up"], out["axis"]
        yield out


# --------------------------------------------------------------------------- robustness


@pytest.mark.parametrize("name", sorted(fx.GENERATORS))
def test_generator_is_finite_and_in_range_at_every_extreme(name):
    gen = fx.GENERATORS[name]
    rng = np.random.default_rng(7)
    palette = fx.default_palette(gen.palette_default or "white")
    audios = (SILENT, MUSIC, CLIPPED)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # overflow / invalid casts are bugs even when clipped later
        for raw in param_sets(gen, rng):
            params = fx.validate_params(name, raw)
            for (label, coords), t, audio in itertools.product(SHAPES.items(), (0.0, 3.7, 2.6e6), audios):
                ctx = fx.Ctx(coords=coords, t=t, p=params, palette=palette, audio=audio)
                out = gen.fn(ctx)
                where = (label, t, raw)
                assert out.shape == (len(coords), 3), where
                assert np.isfinite(out).all() and (out >= -1e-9).all(), where
                assert np.array_equal(out, gen.fn(ctx)), where


def test_generators_never_modify_the_shared_coordinates():
    coords = ROOM.copy()
    coords.setflags(write=False)  # the compositor caches and shares them
    for name in fx.GENERATORS:
        show(coords, 1.0, layer(name))


def test_params_reject_unrepresentable_numbers():
    for bad in (10**400, float("nan"), float("inf"), "1", None, True):
        with pytest.raises(ValidationError):
            fx.validate_params("wave", {"speed": bad})
    with pytest.raises(ValidationError):
        fx.validate_params("radial_pulse", {"origin": [0, float("nan"), 0]})
    assert fx.validate_params("radial_pulse", {"origin": [10**400, 0, -1e300]})["origin"] == [1e4, 0.0, -1e4]


def test_nan_from_one_layer_cannot_poison_the_frame(monkeypatch):
    bad = fx.Generator("bad", "Bad", "", [], lambda ctx: np.full((len(ctx.coords), 3), np.nan))
    monkeypatch.setitem(fx.GENERATORS, "bad", bad)
    out = show(ROOM, 0.0, layer("solid", color="#ff0000"), layer("bad", blend_mode="add"))
    assert np.allclose(out, _c([1.0, 0.0, 0.0]))


@pytest.mark.parametrize("mode", sorted(fx.BLEND_MODE_NAMES))
def test_blend_modes_stay_in_range_and_opacity_is_continuous(mode):
    levels = np.linspace(0.0, 1.0, 11)
    a, b = (np.repeat(v.ravel()[:, None], 3, axis=1) for v in np.meshgrid(levels, levels))
    full = fx._blend(a, b, mode, 1.0)
    assert np.array_equal(fx._blend(a, b, mode, 0.0), a)
    assert np.allclose(fx._blend(a, b, mode, 1e-9), a, atol=1e-6)
    if mode != "add":  # add is clipped by the renderer
        assert full.min() >= -1e-12 and full.max() <= 1.0 + 1e-12
    half = fx._blend(a, b, mode, 0.5)
    assert np.allclose(half, (a + full) / 2.0)  # opacity is a plain mix towards the blended result
    if mode in ("lighten", "darken", "difference", "screen", "multiply"):
        assert np.allclose(full, fx._blend(b, a, mode, 1.0))  # commutative


def test_palette_edge_cases():
    one = [{"pos": 0.3, "color": "#ff0000"}]
    assert np.allclose(fx.sample_palette(one, np.array([0.0, 1.0])), [1, 0, 0])
    assert np.allclose(fx.sample_palette_cyclic(one, np.array([-3.2, 0.95, 7.0])), [1, 0, 0])
    hard = [{"pos": 0.5, "color": "#00ff00"}, {"pos": 0.0, "color": "#ff0000"}, {"pos": 0.5, "color": "#0000ff"}]
    out = fx.sample_palette(hard, np.array([0.0, 0.49, 0.51, 1.0]))
    assert np.isfinite(out).all() and np.allclose(out[-1], out[2])
    for sampler in (fx.sample_palette, fx.sample_palette_cyclic):
        with pytest.raises(ValidationError):
            sampler([], 0.5)


# --------------------------------------------------------------------------- continuity


@pytest.mark.parametrize("name", sorted(fx.PALETTES))
def test_cycling_any_palette_has_no_seam(name):
    pal = fx.default_palette(name)
    pos = np.linspace(-0.5, 1.5, 4001)
    out = fx.sample_palette_cyclic(pal, pos)
    assert np.abs(np.diff(out, axis=0)).max() < 0.02  # a hard wrap would be up to 1.0
    if np.allclose(fx.hex_to_linear(pal[0]["color"]), fx.hex_to_linear(pal[-1]["color"])):
        inside = pos[(pos >= 0) & (pos < 1)]
        assert np.allclose(fx.sample_palette_cyclic(pal, inside), fx.sample_palette(pal, inside))


@pytest.mark.parametrize("preset", ["preset-deep-ocean", "preset-aurora-wave", "preset-radial-pulse"])
def test_slow_presets_never_flash(preset):
    e = next(p for p in fx.preset_effects() if p["id"] == preset)
    coords = ROOM[:80]
    frames = np.array([fx.linear_to_srgb(fx.render_effect(e, coords, t)) for t in np.arange(0.0, 130.0, 0.1)])
    assert np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2)).max() < 0.05


def test_full_palette_span_ends_on_the_last_color():
    pal = [{"pos": 0, "color": "#ff0000"}, {"pos": 1, "color": "#0000ff"}]
    out = show(H_STRIP, 0.0, layer("wave", direction="right", palette=pal, palette_span=1.0, amplitude=0.0, base=1.0))
    assert np.allclose(out[0], _c([1, 0, 0])) and np.allclose(out[-1], _c([0, 0, 1]))


def test_wipe_completes_before_it_restarts():
    kw = dict(direction="right", speed=0.1, width=0.4, base=0.0, amplitude=1.0,
              palette=[{"pos": 0, "color": "#ffffff"}])
    assert show(H_STRIP, 9.999, layer("wipe", **kw)).min() > 0.99
    assert show(H_STRIP, 10.001, layer("wipe", **kw)).max() < 0.01


def test_keyframes_take_effect_exactly_at_their_time():
    ks = [{"t": 0.0, "value": 1.0}, {"t": 10.0, "value": 5.0}]
    assert fx.eval_keyframes(ks, 0.0, 10.0) == 1.0  # not the value of the last keyframe
    assert fx.eval_keyframes(ks, 10.0, 10.0) == 1.0
    jump = [{"t": 0.0, "value": 0.0}, {"t": 5.0, "value": 1.0}, {"t": 5.0, "value": 9.0}]
    assert fx.eval_keyframes(jump, 5.0, 10.0) == 9.0
    assert fx.eval_keyframes(jump, 5.0 - 1e-9, 10.0) == pytest.approx(1.0)
    assert fx.eval_keyframes([{"t": 4.0, "value": 2.0}, {"t": 6.0, "value": 4.0}], 0.0, 10.0) == pytest.approx(3.0)


@pytest.mark.parametrize("easing", ["linear", "ease_in_out", "step"])
@pytest.mark.parametrize("reciprocal", [False, True])
def test_keyframe_integral_matches_brute_force(easing, reciprocal):
    ks = [{"t": 1.0, "value": 0.5, "easing": easing}, {"t": 4.0, "value": 2.0, "easing": easing},
          {"t": 7.5, "value": 1.0, "easing": "linear"}]
    grid = (np.arange(60000) + 0.5) * (23.0 / 60000)
    values = np.array([fx.eval_keyframes(ks, t, 9.0) for t in grid])
    expected = np.sum(1.0 / values if reciprocal else values) * (23.0 / 60000)
    assert fx.integrate_keyframes(ks, 23.0, 9.0, reciprocal=reciprocal) == pytest.approx(expected, rel=1e-4)


RATE_CASES = [
    ("wave", "speed", 0.1, 0.4), ("twirl", "speed", 0.1, 0.5), ("tunnel", "twist", 0.1, 0.5),
    ("noise", "speed", 0.05, 0.3), ("breathe", "period", 3.0, 8.0), ("lightning", "rate", 0.3, 1.5),
    ("fireworks", "rate", 0.3, 1.5), ("matrix_rain", "flicker", 1.0, 3.0), ("hsv_cycle", "hue_speed", 0.02, 0.1),
]


@pytest.mark.parametrize("gtype, name, lo, hi", RATE_CASES)
def test_keyframed_rates_do_not_run_away_over_hours(gtype, name, lo, hi):
    """Motion with an animated speed must be as smooth after hours as in the first loop."""
    kfs = {name: [{"t": 0.0, "value": lo, "easing": "ease_in_out"}, {"t": 5.0, "value": hi, "easing": "ease_in_out"}]}
    lay = layer(gtype, keyframes=kfs)

    def activity(start):
        frames = [show(ROOM[:150], start + i / 30.0, lay) for i in range(300)]
        return float(np.mean(np.abs(np.diff(frames, axis=0))))

    early, late = activity(0.0), activity(36000.0)
    assert late < 2.0 * early + 1e-3


def test_constant_keyframes_equal_a_constant_parameter():
    for gtype, name, lo, _hi in RATE_CASES:
        flat = {name: [{"t": 0.0, "value": lo}, {"t": 5.0, "value": lo}]}
        for t in (0.0, 3.3, 777.7):
            a = show(ROOM[:50], t, layer(gtype, keyframes=flat))
            assert np.allclose(a, show(ROOM[:50], t, layer(gtype, **{name: lo})), atol=1e-6), (gtype, t)


def test_overrides_win_over_keyframes():
    e = effect(layer("breathe", max_brightness=1.0, min_brightness=0.0, period=2.0,
                     keyframes={"max_brightness": [{"t": 0.0, "value": 0.2}]}))
    pick = lambda ov: float(fx.render_effect(e, WALL[:1], 1.0, ov).max())  # noqa: E731
    assert pick(None) == pytest.approx(0.2)
    assert pick({"0": {"max_brightness": 0.8}}) == pytest.approx(_c([0.8, 0.8, 0.8])[0])


# --------------------------------------------------------------------------- visibility on real fixtures


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("name", ["meteors", "rain", "matrix_rain", "confetti", "embers"])
def test_lane_effects_are_visible_on_flat_and_thin_fixtures(name, seed):
    """Missing axes normalise to exactly 0.5, which used to be the dark gap between two lanes."""
    times = np.arange(0.0, 20.0, 0.37)  # not a multiple of any default speed
    for shape, coords in (("wall", WALL), ("horizontal", H_STRIP), ("vertical", V_STRIP)):
        peak = max(bright(show(coords, t, layer(name, seed=seed))).max() for t in times)
        assert peak > 0.2, (shape, peak)


def test_lane_density_is_honoured_on_a_panel():
    share = {}
    for density in (0.0, 0.25, 1.0):
        lit = np.zeros(len(WALL), dtype=bool)
        for t in np.arange(0.0, 12.0, 0.2):
            lit |= bright(show(WALL, t, layer("meteors", density=density, seed=1))) > 0.2
        share[density] = lit.mean()
    assert share[0.0] == 0.0 and 0.1 < share[0.25] < 0.5 < share[1.0]


@functools.cache
def music_every_1_7_s():
    core = AudioAnalysis()
    snaps = [core.process(synth_block("music", i * 980, 980)) for i in range(14 * 76)]
    return tuple(snaps[75::76])


@pytest.mark.parametrize("preset", [p["id"] for p in fx.preset_effects()])
def test_every_preset_lights_a_wall_panel_and_moves(preset):
    e = next(p for p in fx.preset_effects() if p["id"] == preset)
    frames = np.array([fx.linear_to_srgb(fx.render_effect(e, WALL, 0.5 + i * 1.7, audio=snap))
                       for i, snap in enumerate(music_every_1_7_s())])
    assert frames.max() > 0.25 and (frames.max(axis=2) > 0.05).mean() > 0.02
    if preset not in ("preset-gradient-sunset", "preset-solid-warm"):
        assert frames.std(axis=0).max() > 0.05


def test_punch_expands_meter_dynamics_and_is_neutral_by_default():
    def fill(level, **kw):
        snap = AudioSnapshot(active=True, level=level, peak=level)
        return float((bright(show(V_STRIP, 0.0, layer("vu_meter", peak_marker=False, track=0.0, reactivity=1.0, **kw),
                                  audio=snap)) > 0.3).mean())
    assert fill(0.9) - fill(0.7) < 0.3 < fill(0.9, punch=3.0) - fill(0.7, punch=3.0)
    assert fill(1.0, punch=3.0) == fill(1.0) and fill(0.0, punch=3.0) == 0.0


# --------------------------------------------------------------------------- layer transforms


def test_transform_flip_mirror_rotate_radial():
    pal = [{"pos": 0, "color": "#000000"}, {"pos": 1, "color": "#ffffff"}]

    def ramp(coords, t=0.0, **tf):
        return show(coords, t, layer("gradient", axis="x", palette=pal, transform=tf or None))[:, 0]

    x = H_STRIP[:, 0]

    def expected(t):
        # black -> white gradient interpolates perceptually, then the shoulder caps the top
        from chromaflow import color as col
        lin = col.oklch_to_linear(np.stack([np.clip(t, 0, 1), np.zeros_like(t), np.zeros_like(t)], axis=1))
        return _c(lin)[:, 0]

    assert np.allclose(ramp(H_STRIP), expected(x))
    assert np.allclose(ramp(H_STRIP, flip_x=True), expected(1.0 - x))
    assert np.allclose(ramp(H_STRIP, mirror="x"), expected(np.abs(2.0 * x - 1.0)))
    # +90 degrees around Z turns "right" into "up"
    assert np.allclose(ramp(V_STRIP, rotate=90.0), expected(V_STRIP[:, 1]))
    assert np.allclose(ramp(WALL, rotate=360.0), ramp(WALL))
    assert np.allclose(ramp(V_STRIP, t=1.0, spin=0.25), expected(V_STRIP[:, 1]))
    assert np.allclose(ramp(WALL, t=4.0e6, spin=0.25), ramp(WALL))
    # radial: center -> edge, identical in every direction
    r = np.hypot(WALL[:, 0] - 0.5, WALL[:, 1] - 0.5) / np.sqrt(0.5)
    assert np.allclose(ramp(WALL, radial="z"), expected(r))


def test_transform_works_for_every_generator_and_round_trips_through_the_model():
    tf = {"rotate": 30.0, "spin": 0.1, "flip_y": True, "radial": "y", "mirror": "z"}
    for name in fx.GENERATORS:
        out = show(ROOM[:40], 2.0, layer(name, transform=tf), audio=MUSIC)
        assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
    doc = validate_model("effects", {"name": "x", "layers": [{"type": "plasma", "transform": tf}]})
    assert doc["layers"][0]["transform"]["rotate_axis"] == "z"
    assert validate_model("effects", {"name": "x", "layers": [{"type": "plasma"}]})["layers"][0]["transform"] is None
    for bad in ({"spin": 99}, {"radial": "w"}, {"rotate": float("nan")}, {"zoom": 2}):
        with pytest.raises(ValidationError):
            validate_model("effects", {"name": "x", "layers": [{"type": "plasma", "transform": bad}]})


# --------------------------------------------------------------------------- new spatial generators


@pytest.mark.parametrize("name", SPATIAL)
def test_spatial_generators_have_structure_motion_and_seeds(name):
    gen = fx.GENERATORS[name]
    assert gen.palette_default in fx.PALETTES and not gen.audio
    assert set(gen.keyframe_params) <= {s["name"] for s in gen.params}
    a, b = (bright(show(WALL, t, layer(name))) for t in (2.0, 4.0))
    assert a.std() > 0.08 and np.abs(a - b).mean() > 0.015
    if any(s["name"] == "seed" for s in gen.params):
        assert not np.allclose(show(WALL, 2.0, layer(name, seed=1)), show(WALL, 2.0, layer(name, seed=2)))
    assert show(WALL, 2.0, layer(name), audio=MUSIC) == pytest.approx(show(WALL, 2.0, layer(name)))


def test_concentric_is_symmetric_flows_outward_and_follows_its_shape():
    kw = {"color_step": 0.0, "palette_span": 0.0, "base": 0.0}
    img = bright(show(WALL, 0.3, layer("concentric", **kw))).reshape(21, 21)
    assert np.allclose(img, img.T) and np.allclose(img, img[::-1]) and np.allclose(img, img[:, ::-1])
    line = np.stack([np.linspace(0.55, 0.95, 400), np.full(400, 0.5), np.full(400, 0.5)], axis=1)

    def crest(t):  # first ring outside the center
        lum = bright(show(line, t, layer("concentric", rings=2.0, speed=0.5, **kw)))
        return line[int(np.argmax(lum)), 0]

    assert crest(0.0) < crest(0.3) < crest(0.6)
    square = np.array([[0.8, 0.5, 0.5], [0.8, 0.8, 0.5], [0.5, 0.8, 0.5]])
    out = show(square, 0.0, layer("concentric", shape="square", **kw))
    assert np.allclose(out, out[0])


def test_smoke_rises_and_thins_out():
    tall = np.stack([a.ravel() for a in np.meshgrid(np.linspace(0, 1, 30), G, [0.5])], axis=1)
    kw = {"dissipate": 1.0, "density": 0.9}
    mean = np.mean([bright(show(tall, t, layer("smoke", **kw))) for t in range(12)], axis=0)
    low, high = mean[tall[:, 1] < 0.3].mean(), mean[tall[:, 1] > 0.8].mean()
    assert low > 2.0 * high
    down = np.mean([bright(show(tall, t, layer("smoke", flow="down", **kw))) for t in range(12)], axis=0)
    assert down[tall[:, 1] > 0.7].mean() > 2.0 * down[tall[:, 1] < 0.2].mean()


def test_searchlights_start_at_the_truss_and_flip_when_floor_mounted():
    kw = {"beams": 1, "spacing": 0.0, "sweep": 0.0, "haze": 0.0, "base": 0.0, "falloff": 0.0, "width": 10.0}
    top = bright(show(WALL, 0.0, layer("searchlights", **kw))).reshape(21, 21)  # rows are x or y symmetric in 0.5
    col = WALL[:, 0] == 0.5
    lum = top.ravel()
    assert (lum[col & (WALL[:, 1] < 0.95)] > 0.5).all() and lum[np.abs(WALL[:, 0] - 0.5) > 0.2].max() < 0.01
    floor = bright(show(WALL, 0.0, layer("searchlights", origin=[0.5, 0.0, 0.5], **kw)))
    widths = [(floor[WALL[:, 1] == y] > 0.1).sum() for y in (G[2], G[-1])]
    assert widths[1] >= widths[0] and (floor[col & (WALL[:, 1] > 0.05)] > 0.5).all()


def test_soap_film_is_colorful_and_lava_blobs_keep_moving():
    rgb = fx.linear_to_srgb(show(WALL, 3.0, layer("soap", sheen=0.0)))
    assert (rgb.max(axis=1) - rgb.min(axis=1)).mean() > 0.3
    assert len({tuple(np.argsort(p)) for p in rgb}) >= 5  # most hue sectors appear
    centroid = [float((bright(o) * WALL[:, 1]).sum() / bright(o).sum())
                for o in (show(WALL, t, layer("lava_lamp", glow=0.0)) for t in np.arange(0.0, 40.0, 4.0))]
    assert np.ptp(centroid) > 0.08


def test_new_presets_are_registered():
    by_id = {p["id"]: p for p in fx.preset_effects()}
    assert set(SPATIAL_PRESETS) <= set(by_id)
    assert set(SPATIAL) <= {lay["type"] for pid in SPATIAL_PRESETS for lay in by_id[pid]["layers"]}
    for pid in SPATIAL_PRESETS:
        validate_model("effects", by_id[pid])


# --------------------------------------------------------------------------- performance


def test_vectorised_splat_matches_the_direct_sum():
    rng = np.random.default_rng(5)
    pts, centers, colors = rng.random((1300, 3)), rng.random((7, 3)), rng.random((7, 3))
    d2 = ((pts[:, None] - centers[None]) ** 2).sum(axis=2)
    assert np.allclose(fx.splat(pts, centers, 0.13, colors), np.exp(-d2 / (2 * 0.13**2)) @ colors)


@pytest.mark.parametrize("name", sorted(fx.GENERATORS))
def test_generator_budget_at_5k_pixels(name):
    """CPU time, so a busy host does not fail it. Generous margins: this catches accidental
    per-pixel loops, the exact numbers live in docs/PERFORMANCE.md."""
    coords = np.random.default_rng(1).random((5000, 3))
    assert _best_cpu_ms(effect(layer(name)), coords, MUSIC, 3) < 50.0
    if name != "fireworks":  # ~40 overlapping bursts at maximum rate and fade; documented
        assert _best_cpu_ms(effect(layer(name, **worst_case_params(name))), coords, MUSIC, 3) < 60.0


def test_preset_budget_at_5k_pixels():
    coords = np.random.default_rng(1).random((5000, 3))
    slow = {p["id"]: ms for p in fx.preset_effects() if (ms := _best_cpu_ms(p, coords, MUSIC, 2)) > 60.0}
    assert slow == {}


REFERENCE_PRESET_IDS = (
    "preset-ref-firelight", "preset-ref-thunderstorm", "preset-ref-underwater", "preset-ref-aurora",
    "preset-ref-ambient-flow", "preset-ref-spatial-chase", "preset-ref-embers", "preset-ref-spectrum",
    "preset-ref-bass-impact", "preset-ref-musical-choreography", "preset-ref-organic-plasma",
    "preset-ref-cinematic-ambience",
)


def test_reference_preset_budget_at_5k_pixels():
    """The curated Reference preset pack stays well inside the 60 ms/frame preset budget."""
    coords = np.random.default_rng(1).random((5000, 3))
    by_id = {p["id"]: p for p in fx.preset_effects()}
    timings = {pid: _best_cpu_ms(by_id[pid], coords, MUSIC, 2) for pid in REFERENCE_PRESET_IDS}
    slow = {pid: round(ms, 1) for pid, ms in timings.items() if ms > 60.0}
    assert slow == {}


def test_flagship_generator_budget_at_5k_pixels():
    coords = np.random.default_rng(1).random((5000, 3))
    for name in ("fire", "embers", "aurora_curtains", "plasma"):
        assert _best_cpu_ms(effect(layer(name)), coords, MUSIC, 3) < 50.0, name
        assert _best_cpu_ms(effect(layer(name, **worst_case_params(name))), coords, MUSIC, 3) < 60.0, name


def test_benchmark_formatting():
    table = format_effects_benchmark({
        "sizes": [1000, 500], "generators": {"a": [1.0, 2.0], "b": [3.0, 4.0]}, "generators_worst_case": {},
        "presets": {}})
    assert "| Generator | 1k px | 500 px |" in table and table.index("`b`") < table.index("`a`")
