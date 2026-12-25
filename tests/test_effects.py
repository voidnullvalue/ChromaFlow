from __future__ import annotations

import numpy as np
import pytest

from chromaflow import effects as fx
from chromaflow.models import ValidationError


def _c(rgb):
    """Expected rendered linear color after the highlight shoulder."""
    return fx.compress_highlights(np.asarray(rgb, dtype=float))


def _norm(n=8):
    xs = np.linspace(0, 1, n)
    return np.stack([xs, np.zeros(n), np.zeros(n)], axis=1)


def test_palette_interpolation_endpoints_and_linear_light():
    pal = [{"pos": 0.0, "color": "#000000"}, {"pos": 1.0, "color": "#ffffff"}]
    c0 = fx.sample_palette(pal, 0.0)
    c1 = fx.sample_palette(pal, 1.0)
    assert np.allclose(c0, [0, 0, 0])
    assert np.allclose(c1, [1, 1, 1])
    mid = fx.sample_palette(pal, 0.5)
    # Perceptual (OKLCH) interpolation: the midpoint is the perceptual mid gray, not linear 0.5.
    from chromaflow import color as col
    lin_mid_gray = col.oklch_to_linear(np.array([0.5, 0.0, 0.0]))
    assert np.allclose(mid, lin_mid_gray, atol=1e-6)
    assert np.allclose(mid[0], mid[1]) and np.allclose(mid[1], mid[2])
    # clamped outside range
    assert np.allclose(fx.sample_palette(pal, 2.0), [1, 1, 1])
    # unsorted stops handled
    c = fx.sample_palette([{"pos": 1.0, "color": "#ffffff"}, {"pos": 0.0, "color": "#000000"}], 0.25)
    assert np.allclose(c[0], c[1]) and np.allclose(c[1], c[2]) and 0.0 < c[0] < 0.5


def test_hsv_cycle_primary_colors_and_linear_roundtrip():
    effect = {"loop_duration": 10, "layers": [
        {"type": "hsv_cycle", "params": {"hue_start": 0.0, "hue_speed": 0.0, "hue_span": 0.0,
                                         "axis": "none", "saturation": 1.0, "value": 1.0}}]}
    coords = _norm(3)
    red = fx.render_effect(effect, coords, 0.0)
    assert np.allclose(fx.linear_to_srgb(red[0]), fx.linear_to_srgb(_c([1, 0, 0])), atol=1e-6)
    effect["layers"][0]["params"]["hue_start"] = 1 / 3
    green = fx.render_effect(effect, coords, 0.0)
    assert np.allclose(fx.linear_to_srgb(green[0]), fx.linear_to_srgb(_c([0, 1, 0])), atol=1e-6)
    effect["layers"][0]["params"]["hue_start"] = 2 / 3
    blue = fx.render_effect(effect, coords, 0.0)
    assert np.allclose(fx.linear_to_srgb(blue[0]), fx.linear_to_srgb(_c([0, 0, 1])), atol=1e-6)
    effect["layers"][0]["params"]["hue_start"] = 0.0
    effect["layers"][0]["params"]["hue_speed"] = 0.1
    later = fx.render_effect(effect, coords, 1.0)
    assert not np.allclose(later[0], red[0])
    # bright orange is slightly compressed above the shoulder knee
    assert np.allclose(fx.linear_to_srgb(later[0]), fx.linear_to_srgb(_c(fx.hex_to_linear("#ff9900"))), atol=0.02)


def test_solid_color_hex_roundtrip():
    effect = {"loop_duration": 10, "layers": [{"type": "solid", "params": {"color": "#ff8000"}}]}
    out = fx.render_effect(effect, _norm(2), 0.0)
    assert out.shape == (2, 3)
    assert np.allclose(fx.linear_to_srgb(out[0]), fx.linear_to_srgb(_c(fx.hex_to_linear("#ff8000"))), atol=1e-5)


def test_wave_direction_top_to_bottom_reaches_top_first():
    effect = {"loop_duration": 10, "layers": [{
        "type": "wave", "palette": [{"pos": 0, "color": "#ffffff"}, {"pos": 1, "color": "#ffffff"}],
        "params": {"direction": "down", "wavelength": 1.0, "speed": 0.1, "sharpness": 2.0,
                   "base": 0.0, "amplitude": 1.0, "phase": 0.0}}]}
    coords = np.array([[0.5, 0.9, 0.5], [0.5, 0.1, 0.5]])
    ts = np.linspace(0, 20, 2001)
    series = np.array([fx.render_effect(effect, coords, t)[:, 0] for t in ts])
    peak_hi = ts[int(np.argmax(series[:, 0]))]
    peak_lo = ts[int(np.argmax(series[:, 1]))]
    assert peak_hi < peak_lo
    # wave crest travels downward: brightness of a point peaks periodically
    assert peak_lo - peak_hi == pytest.approx(8.0, abs=0.1)
    # up direction reversed
    effect["layers"][0]["params"]["direction"] = "up"
    series_up = np.array([fx.render_effect(effect, coords, t)[:, 0] for t in ts])
    assert ts[int(np.argmax(series_up[:, 1]))] < ts[int(np.argmax(series_up[:, 0]))]


def test_wave_front_to_back_uses_z_axis():
    effect = {"loop_duration": 10, "layers": [{
        "type": "wave", "palette": [{"pos": 0, "color": "#ffffff"}, {"pos": 1, "color": "#ffffff"}],
        "params": {"direction": "back", "wavelength": 1.0, "speed": 0.1, "sharpness": 2.0,
                   "base": 0.0, "amplitude": 1.0, "phase": 0.0}}]}
    coords = np.array([[0.5, 0.5, 0.1], [0.5, 0.5, 0.9]])  # front, back
    ts = np.linspace(0, 20, 1001)
    s = np.array([fx.render_effect(effect, coords, t)[:, 0] for t in ts])
    # direction "back" = +Z: front (z=0.1) is upstream, peaks before back (z=0.9)
    assert ts[int(np.argmax(s[:, 0]))] < ts[int(np.argmax(s[:, 1]))]


def test_custom_direction_vector_and_zero_vector_rejected():
    effect = {"loop_duration": 10, "layers": [{
        "type": "wave", "params": {"direction": "custom", "custom_dir": [0.0, -2.0, 0.0],
                                   "wavelength": 1.0, "speed": 0.1}}]}
    coords = np.array([[0.5, 0.9, 0.5], [0.5, 0.1, 0.5]])
    a = fx.render_effect(effect, coords, 0.0)
    b = fx.render_effect(effect, coords, 2.0)
    assert not np.allclose(a, b)
    effect["layers"][0]["params"]["custom_dir"] = [0.0, 0.0, 0.0]
    with pytest.raises(ValidationError):
        fx.render_effect(effect, coords, 0.0)


def test_breathe_min_max_cycles():
    effect = {"loop_duration": 4, "layers": [{
        "type": "breathe", "palette": [{"pos": 0, "color": "#ffffff"}, {"pos": 1, "color": "#ffffff"}],
        "params": {"period": 4.0, "min_brightness": 0.1, "max_brightness": 1.0, "phase": 0.0}}]}
    c = _norm(4)
    t0 = fx.render_effect(effect, c, 0.0)
    t2 = fx.render_effect(effect, c, 2.0)
    t4 = fx.render_effect(effect, c, 4.0)
    t1 = fx.render_effect(effect, c, 1.0)
    assert np.allclose(t0, 0.1)
    assert np.allclose(t2, _c([1.0, 1.0, 1.0]))
    assert np.allclose(t4, 0.1)
    assert 0.1 < t1.mean() < 1.0


def test_layer_blend_modes_exact():
    coords = _norm(1)
    red = [{"pos": 0, "color": "#ff0000"}, {"pos": 1, "color": "#ff0000"}]
    blue = [{"pos": 0, "color": "#0000ff"}, {"pos": 1, "color": "#0000ff"}]
    lin_red = fx.hex_to_linear("#ff0000")
    lin_blue = fx.hex_to_linear("#0000ff")

    def render(mode, opacity=1.0):
        effect = {"loop_duration": 10, "layers": [
            {"type": "solid", "params": {"color": "#ff0000"}, "blend_mode": "normal"},
            {"type": "solid", "params": {"color": "#0000ff"}, "blend_mode": mode, "opacity": opacity},
        ]}
        return fx.render_effect(effect, coords, 0.0)[0]

    # blending happens in linear light, then the highlight shoulder compresses the result
    assert np.allclose(render("normal", 1.0), _c(lin_blue))
    assert np.allclose(render("normal", 0.5), _c((lin_red + lin_blue) / 2))
    assert np.allclose(render("add", 1.0), _c(np.clip(lin_red + lin_blue, 0, 1)))
    assert np.allclose(render("multiply", 1.0), lin_red * lin_blue)
    assert np.allclose(render("screen", 1.0), _c(1 - (1 - lin_red) * (1 - lin_blue)))
    assert np.allclose(render("mix", 1.0), _c((lin_red + lin_blue) / 2))
    # opacity 0 leaves base unchanged, and clipping applies for add
    assert np.allclose(render("add", 0.0), _c(lin_red))
    assert np.allclose(render("add", 1.0), _c(fx.hex_to_linear("#ff00ff")))


def test_disabled_layer_is_skipped():
    effect = {"loop_duration": 10, "layers": [
        {"type": "solid", "params": {"color": "#00ff00"}},
        {"type": "solid", "params": {"color": "#ff0000"}, "enabled": False},
    ]}
    out = fx.render_effect(effect, _norm(1), 0.0)
    assert np.allclose(out, _c(fx.hex_to_linear("#00ff00")))


def test_keyframe_interpolation_loop_wrap_and_easing():
    kf = [{"t": 0.0, "value": 0.0, "easing": "linear"}, {"t": 5.0, "value": 10.0, "easing": "linear"}]
    assert fx.eval_keyframes(kf, 0.0, 10.0) == pytest.approx(0.0)
    assert fx.eval_keyframes(kf, 2.5, 10.0) == pytest.approx(5.0)
    assert fx.eval_keyframes(kf, 5.0, 10.0) == pytest.approx(10.0)
    # cyclic wrap between t=5 (10) and t=10==0 (0): at t=7.5 -> 5
    assert fx.eval_keyframes(kf, 7.5, 10.0) == pytest.approx(5.0)
    assert fx.eval_keyframes(kf, 12.5, 10.0) == pytest.approx(5.0)
    # exact loop boundary resets
    assert fx.eval_keyframes(kf, 10.0, 10.0) == pytest.approx(0.0)
    step = [{"t": 0.0, "value": 1.0, "easing": "step"}, {"t": 4.0, "value": 9.0, "easing": "linear"}]
    assert fx.eval_keyframes(step, 3.99, 10.0) == pytest.approx(1.0)
    assert fx.eval_keyframes(step, 4.0, 10.0) == pytest.approx(9.0)
    ease = [{"t": 0.0, "value": 0.0, "easing": "ease_in_out"}, {"t": 4.0, "value": 1.0, "easing": "linear"}]
    assert fx.eval_keyframes(ease, 1.0, 10.0) == pytest.approx(0.15625)
    assert fx.eval_keyframes(ease, 2.0, 10.0) == pytest.approx(0.5)
    assert fx.eval_keyframes(ease, 3.0, 10.0) == pytest.approx(0.84375)
    single = [{"t": 2.0, "value": 3.0}]
    assert fx.eval_keyframes(single, 0.0, 10.0) == 3.0


def test_keyframes_apply_in_render():
    effect = {"loop_duration": 10, "layers": [{
        "type": "breathe", "blend_mode": "normal",
        "palette": [{"pos": 0, "color": "#ffffff"}, {"pos": 1, "color": "#ffffff"}],
        "params": {"period": 4.0, "min_brightness": 0.1, "max_brightness": 1.0},
        "keyframes": {"max_brightness": [{"t": 0, "value": 0.2}, {"t": 5, "value": 1.0}]},
    }]}
    # at t=0, breathe is at min -> 0.1 regardless; at t=2, breathe max but keyframed max=0.2+0.8*0.4=0.52
    assert np.allclose(fx.render_effect(effect, _norm(1), 2.0), 0.52)


def test_validation_rejects_bad_layers_and_params():
    good = {"loop_duration": 10, "layers": [{"type": "solid", "params": {"color": "#ffffff"}}]}
    fx.validate_effect(good)
    with pytest.raises(ValidationError):
        fx.validate_effect({"loop_duration": 10, "layers": [{"type": "nope"}]})
    with pytest.raises(ValidationError):
        fx.validate_effect({"loop_duration": 10, "layers": [
            {"type": "solid", "params": {"colour": "#ffffff"}}]})  # typo rejected
    with pytest.raises(ValidationError):
        fx.validate_effect({"loop_duration": 10, "layers": [
            {"type": "wave", "params": {"speed": 999}}]})  # out of bounds
    with pytest.raises(ValidationError):
        fx.validate_effect({"loop_duration": 10, "layers": [
            {"type": "wave", "params": {"direction": "sideways"}}]})
    with pytest.raises(ValidationError):
        fx.validate_effect({"loop_duration": 10, "layers": [
            {"type": "solid", "params": {"color": "red"}}]})
    with pytest.raises(ValidationError):
        fx.validate_effect({"loop_duration": 5, "layers": [
            {"type": "breathe", "keyframes": {"color": [{"t": 0, "value": 1}]}}]})
    with pytest.raises(ValidationError):
        fx.validate_effect({"loop_duration": 5, "layers": [
            {"type": "breathe", "keyframes": {"period": [{"t": 6, "value": 1}]}}]})
    with pytest.raises(ValidationError):
        fx.validate_effect({"loop_duration": 5, "layers": [
            {"type": "breathe", "keyframes": {"period": [{"t": 1, "value": 0.0}]}}]})


def test_all_registered_generators_render_deterministically_and_bounded():
    coords = np.random.default_rng(1).random((40, 3))
    for name, gen in fx.GENERATORS.items():
        params = {spec["name"]: spec["default"] for spec in gen.params}
        effect = {"loop_duration": 10, "layers": [
            {"type": name, "params": params,
             **({"palette": fx.default_palette(gen.palette_default)} if gen.palette_default else {})}]}
        out1 = fx.render_effect(effect, coords, 3.25)
        out2 = fx.render_effect(effect, coords, 3.25)
        assert out1.shape == (40, 3), name
        assert np.isfinite(out1).all(), name
        assert out1.min() >= 0.0 and out1.max() <= 1.0, name
        assert np.array_equal(out1, out2), f"{name} not deterministic"
        # does not crash at other timestamps
        for t in (0.0, 0.01, 7.77, 1000.0):
            o = fx.render_effect(effect, coords, t)
            assert np.isfinite(o).all(), f"{name} at t={t}"


def test_presets_validate_and_vary():
    presets = fx.preset_effects()
    ids = [p["id"] for p in presets]
    assert len(ids) == len(set(ids))
    coords = _norm(12)
    for preset in presets:
        fx.validate_effect(preset)
        a = fx.render_effect(preset, coords, 0.0)
        b = fx.render_effect(preset, coords, 1.3)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert a.shape == (12, 3)


def test_seeded_effects_differ_by_seed_and_match_same_seed():
    coords = _norm(30)
    for gtype in ("fire", "ocean", "lightning", "sparkle", "noise"):
        base = {s["name"]: s["default"] for s in fx.GENERATORS[gtype].params}
        e1 = {"loop_duration": 20, "layers": [{"type": gtype, "params": {**base, "seed": 1}}]}
        e2 = {"loop_duration": 20, "layers": [{"type": gtype, "params": {**base, "seed": 2}}]}
        a1 = fx.render_effect(e1, coords, 1.0)
        a2 = fx.render_effect(e1, coords, 1.0)
        assert np.array_equal(a1, a2)
        b = fx.render_effect(e2, coords, 1.0)
        if gtype == "lightning":
            # Flash timing depends on the seed, so compare across several instants.
            diffs = [
                np.abs(fx.render_effect(e1, coords, t) - fx.render_effect(e2, coords, t)).max()
                for t in np.linspace(0.2, 20.0, 60)
            ]
            assert max(diffs) > 0.05, gtype
        else:
            assert not np.allclose(a1, b), gtype


def test_sparkle_twinkles_and_radial_pulse_exceeds_ring():
    coords = np.array([[0.5, 0.5, 0.5], [0.9, 0.5, 0.5]])  # center vs outer
    pulse = {"loop_duration": 10, "layers": [{
        "type": "radial_pulse", "palette": [{"pos": 0, "color": "#ffffff"}, {"pos": 1, "color": "#ffffff"}],
        "params": {"origin": [0.5, 0.5, 0.5], "wavelength": 0.5, "speed": 0.25, "sharpness": 2.0,
                   "base": 0.0, "amplitude": 1.0, "phase": 0.0, "palette_span": 0.0}}]}
    t0 = fx.render_effect(pulse, coords, 0.0)
    assert t0[0, 0] == pytest.approx(_c([1.0, 1.0, 1.0])[0])
    t_outer = 0.5 / 0.25  # outer ring (d=0.4) peaks at t = 0.4/0.5 /0.25 = 3.2
    # outer point (dx=0.4) has peak at t = (0.4/0.5)/0.25 = 3.2
    peak_outer = np.array([fx.render_effect(pulse, coords, t)[1, 0] for t in np.linspace(0, 5, 501)])
    assert np.linspace(0, 5, 501)[int(np.argmax(peak_outer))] == pytest.approx(3.2, abs=0.05)


# --------------------------------------------------------------------------- v2 generators, palettes, blends

NEW_GENERATORS = (
    "aurora_curtains", "fireworks", "meteors", "rain", "vortex", "nebula", "matrix_rain",
    "laser_fan", "embers", "kaleidoscope", "helix", "confetti", "interference", "silk", "tunnel",
)
NEW_PALETTES = ("neon", "matrix", "ember", "nebula", "ice", "candy", "midnight", "enchanted",
                "laser", "party", "lava", "gold")
NEW_BLENDS = ("overlay", "soft_light", "lighten", "darken", "difference")
NEW_PRESET_IDS = (
    "preset-midnight-aurora", "preset-fireworks-finale", "preset-rainy-neon", "preset-ember-storm",
    "preset-deep-space", "preset-laser-club", "preset-enchanted-forest", "preset-cyber-tunnel",
    "preset-matrix-code", "preset-meteor-night", "preset-galactic-vortex", "preset-dna-lab",
    "preset-confetti-party", "preset-ripple-pond", "preset-flame-curtains",
    "preset-kaleidoscope-bloom", "preset-storm-front",
)


def _grid(n=10):
    """Dense 3D grid of normalized coordinates, offset off cell boundaries."""
    g = (np.arange(n) + 0.37) / n
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)


def _single(gtype, **params):
    return {"loop_duration": 10, "layers": [{"type": gtype, "params": params}]}


def test_at_least_ten_new_generators_registered_with_sane_schemas():
    assert len(NEW_GENERATORS) >= 10
    for name in NEW_GENERATORS:
        gen = fx.GENERATORS[name]
        assert gen.label and len(gen.description) > 20, name
        assert 4 <= len(gen.params) <= 9, name
        assert gen.palette_default in fx.PALETTES, name
        numeric = {s["name"] for s in gen.params if s["type"] in ("number", "int")}
        assert gen.keyframe_params and set(gen.keyframe_params) <= numeric, name
        for spec in gen.params:
            if spec["type"] in ("number", "int"):
                assert spec["min"] <= spec["default"] <= spec["max"], (name, spec["name"])
    assert len({fx.GENERATORS[n].label for n in NEW_GENERATORS}) == len(NEW_GENERATORS)


@pytest.mark.parametrize("name", NEW_GENERATORS)
def test_new_generator_deterministic_shape_and_range(name):
    coords = _grid(8)
    effect = _single(name)
    for t in (0.0, 1.37, 8.9, 123.456):
        a = fx.render_effect(effect, coords, t)
        b = fx.render_effect(effect, coords, t)
        assert a.shape == (len(coords), 3)
        assert np.array_equal(a, b), (name, t)
        assert np.isfinite(a).all()
        assert a.min() >= 0.0 and a.max() <= 1.0
    # direct generator call is stateless and returns the same thing as render_effect
    gen = fx.GENERATORS[name]
    params = fx.validate_params(name, {})
    pal = fx.default_palette(gen.palette_default)
    d1 = gen.fn(fx.Ctx(coords=coords, t=2.5, p=params, palette=pal))
    d2 = gen.fn(fx.Ctx(coords=coords, t=2.5, p=params, palette=pal))
    assert np.array_equal(d1, d2)
    assert d1.shape == (len(coords), 3)
    assert gen.fn(fx.Ctx(coords=np.zeros((0, 3)), t=1.0, p=params, palette=pal)).shape == (0, 3)


@pytest.mark.parametrize("name", NEW_GENERATORS)
def test_new_generator_parameter_validation_and_clamping(name):
    gen = fx.GENERATORS[name]
    coords = _grid(5)
    for spec in gen.params:
        pname = spec["name"]
        if spec["type"] in ("number", "int"):
            for bad in (spec["min"] - 1.0, spec["max"] + 1.0, float("nan"), "1", True):
                with pytest.raises(ValidationError):
                    fx.validate_params(name, {pname: bad})
            # exact bounds are accepted and render finite, in-range output
            for edge in (spec["min"], spec["max"]):
                out = fx.render_effect(_single(name, **{pname: edge}), coords, 1.1)
                assert np.isfinite(out).all(), (name, pname, edge)
                assert out.min() >= 0.0 and out.max() <= 1.0, (name, pname, edge)
        elif spec["type"] == "select":
            with pytest.raises(ValidationError):
                fx.validate_params(name, {pname: "__nope__"})
        elif spec["type"] == "bool":
            with pytest.raises(ValidationError):
                fx.validate_params(name, {pname: "yes"})
        elif spec["type"] == "vec3":
            with pytest.raises(ValidationError):
                fx.validate_params(name, {pname: [0.0, 1.0]})
    with pytest.raises(ValidationError):
        fx.validate_params(name, {"not_a_param": 1})
    # defaults are filled and keyframes bounded by the parameter ranges
    full = fx.validate_params(name, {})
    assert set(full) == {s["name"] for s in gen.params}
    kp = gen.keyframe_params[0]
    spec = next(s for s in gen.params if s["name"] == kp)
    fx.validate_effect({"loop_duration": 5, "layers": [
        {"type": name, "keyframes": {kp: [{"t": 0, "value": spec["min"]}, {"t": 4, "value": spec["max"]}]}}]})
    with pytest.raises(ValidationError):
        fx.validate_effect({"loop_duration": 5, "layers": [
            {"type": name, "keyframes": {kp: [{"t": 0, "value": spec["max"] + 5}]}}]})


@pytest.mark.parametrize("name", ("meteors", "rain", "silk"))
def test_directional_new_generators_reject_zero_custom_vector(name):
    with pytest.raises(ValidationError):
        fx.validate_params(name, {"direction": "custom", "custom_dir": [0.0, 0.0, 0.0]})
    fx.validate_params(name, {"direction": "custom", "custom_dir": [1.0, -1.0, 0.0]})


@pytest.mark.parametrize("name", NEW_GENERATORS)
def test_new_generator_has_distinct_spatial_and_temporal_structure(name):
    coords = _grid(10)
    effect = _single(name)
    frames = [fx.render_effect(effect, coords, t) for t in (0.4, 1.9, 4.3, 7.7)]
    # spatially structured at every sampled time (not a flat fill) ...
    assert max(f.std() for f in frames) > 0.01, name
    assert max(f.max() for f in frames) > 0.1, name
    # ... and animated
    assert any(not np.allclose(frames[0], f, atol=1e-4) for f in frames[1:]), f"{name} is static"


def test_new_generators_are_seeded():
    coords = _grid(10)
    for name in ("aurora_curtains", "meteors", "rain", "vortex", "nebula", "matrix_rain", "embers",
                 "kaleidoscope", "confetti", "interference", "silk"):
        a = fx.render_effect(_single(name, seed=1), coords, 2.2)
        b = fx.render_effect(_single(name, seed=2), coords, 2.2)
        assert not np.allclose(a, b), name
    # fireworks bursts depend on the seed at some instant
    diffs = [np.abs(fx.render_effect(_single("fireworks", seed=1), coords, t)
                    - fx.render_effect(_single("fireworks", seed=2), coords, t)).max()
             for t in np.linspace(0.3, 12.0, 25)]
    assert max(diffs) > 0.05


def test_fireworks_burst_lifecycle_rises_then_expands_then_fades():
    # one burst per second; sample the whole field over a burst's life
    coords = _grid(14)
    params = {"rate": 0.05, "rise": 0.5, "fade": 0.6, "radius": 0.5}
    effect = _single("fireworks", **params)
    peaks = np.array([fx.render_effect(effect, coords, t).sum() for t in np.linspace(0.0, 12.0, 121)])
    assert peaks.max() > 1.0
    # starts dark, ends dark between launches (rate 0.05 -> 20 s apart)
    assert fx.render_effect(effect, coords, 0.0).sum() == pytest.approx(0.0, abs=1e-6) or peaks[0] < peaks.max()
    assert peaks[-1] < peaks.max() * 0.2


def test_matrix_rain_columns_fall_down_and_reverse_flag_flips_direction():
    n = 400
    ys = np.linspace(0.0, 1.0, n)
    # x=0.25 is the center of the first of two columns
    coords = np.stack([np.full(n, 0.25), ys, np.full(n, 0.5)], axis=1)
    base = {"columns": 2, "speed": 0.25, "tail": 0.5, "flicker": 0.0, "head_glow": 1.0}

    def centroids(reverse):
        effect = _single("matrix_rain", reverse=reverse, **base)
        out = []
        for t in np.linspace(0.0, 0.15, 6):
            lum = fx.render_effect(effect, coords, t).max(axis=1)
            assert lum.sum() > 0.5
            out.append(float((lum * ys).sum() / lum.sum()))
        return np.diff(out)

    assert (centroids(False) < 0).all()  # falling: the lit mass moves down (decreasing y)
    assert (centroids(True) > 0).all()  # rising


def test_laser_fan_beams_radiate_from_origin_and_sweep():
    coords = np.array([[0.5, 0.9, 0.5], [0.05, 0.5, 0.5]])
    one = _single("laser_fan", beams=1, fan=0.02, sweep=0.0, speed=0.0, width=0.01, haze=0.0)
    out = fx.render_effect(one, coords, 0.0)
    # single un-swept beam straight up from the origin lights the first point only
    assert out[0].max() > 0.3 and out[1].max() < 0.01
    swept = _single("laser_fan", beams=1, fan=0.02, sweep=0.25, speed=0.25, width=0.01, haze=0.0)
    seen = [fx.render_effect(swept, coords, t)[0].max() for t in np.linspace(0, 4, 40)]
    assert max(seen) > 0.3 and min(seen) < 0.05


def test_helix_strands_rotate_and_axis_changes_layout():
    coords = _grid(12)
    y_axis = fx.render_effect(_single("helix", axis="y"), coords, 1.0)
    x_axis = fx.render_effect(_single("helix", axis="x"), coords, 1.0)
    assert not np.allclose(y_axis, x_axis)
    # more rungs add light between the strands
    plain = fx.render_effect(_single("helix", rungs=0, glow=0.0), coords, 1.0).sum()
    rungs = fx.render_effect(_single("helix", rungs=20, glow=0.0), coords, 1.0).sum()
    assert rungs > plain


def test_new_generators_efficient_for_thousands_of_pixels():
    import time

    rng = np.random.default_rng(3)
    coords = rng.random((5000, 3))
    start = time.perf_counter()
    for name in NEW_GENERATORS:
        out = fx.render_effect(_single(name), coords, 3.3)
        assert out.shape == (5000, 3)
    per_gen = (time.perf_counter() - start) / len(NEW_GENERATORS)
    assert per_gen < 0.25, f"new generators too slow: {per_gen * 1000:.0f} ms avg for 5000 px"


def test_every_catalog_generator_renders_nontrivial_varied_output_on_grid():
    coords = _grid(10)
    catalog = fx.generator_catalog()
    assert {g["type"] for g in catalog} >= set(NEW_GENERATORS) | {"wave", "fire", "sparkle"}
    for entry in catalog:
        name = entry["type"]
        if name == "solid":
            continue  # a constant fill is trivially uniform by design
        params = {s["name"]: s["default"] for s in entry["params"]}
        effect = {"loop_duration": 10, "layers": [{"type": name, "params": params}]}
        # many instants so sparse generators (lightning flashes) are caught
        frames = [fx.render_effect(effect, coords, t) for t in (0.6, 2.9, 5.1, 8.3, *range(10, 70, 3))]
        assert all(np.isfinite(f).all() and f.min() >= 0 and f.max() <= 1 for f in frames), name
        assert max(f.max() for f in frames) > 0.05, f"{name} renders (near) black"
        # varied output: distinct values across the grid, or (for uniform time-only
        # generators such as palette_cycle/breathe) distinct values over time
        spatial = max(len(np.unique(np.round(f, 3), axis=0)) for f in frames)
        temporal = len({tuple(np.round(f.mean(axis=0), 3)) for f in frames})
        assert spatial > 5 or temporal > 1, name


def test_new_palettes_registered_valid_and_distinct():
    assert len(NEW_PALETTES) >= 6
    seen = set()
    for pid in NEW_PALETTES:
        pal = fx.PALETTES[pid]
        assert pal["name"]
        stops = pal["stops"]
        assert len(stops) >= 4
        pos = [s["pos"] for s in stops]
        assert pos == sorted(pos) and pos[0] == 0.0 and pos[-1] == 1.0
        for s in stops:
            assert 0.0 <= s["pos"] <= 1.0 and len(s["color"]) == 7 and s["color"].startswith("#")
            int(s["color"][1:], 16)
        key = tuple(s["color"] for s in stops)
        assert key not in seen
        seen.add(key)
        sampled = fx.sample_palette(fx.default_palette(pid), np.linspace(0, 1, 9))
        assert sampled.shape == (9, 3) and np.isfinite(sampled).all()
        # accepted as a layer palette
        effect = {"loop_duration": 10, "layers": [
            {"type": "gradient", "palette": stops, "params": {"axis": "x"}}]}
        fx.validate_effect(effect)
        out = fx.render_effect(effect, _norm(5), 0.0)
        assert np.allclose(out[0], _c(fx.hex_to_linear(stops[0]["color"])))
    # every generator's palette_default resolves
    for gen in fx.GENERATORS.values():
        assert gen.palette_default is None or gen.palette_default in fx.PALETTES, gen.type
    # the API-facing palette dict has the shape the catalog expects
    assert all({"name", "stops"} <= set(v) for v in fx.PALETTES.values())


def test_palette_param_name_resolution_for_every_palette():
    for pid in fx.PALETTES:
        assert fx.default_palette(pid)
        effect = {"loop_duration": 10, "layers": [
            {"type": "gradient", "palette": fx.default_palette(pid), "params": {}}]}
        out = fx.render_effect(effect, _norm(4), 0.0)
        assert out.shape == (4, 3) and np.isfinite(out).all()


def test_blend_mode_registry_matches_models_literal():
    from typing import get_args

    from chromaflow.models import Layer

    literal = set(get_args(Layer.model_fields["blend_mode"].annotation))
    registry = {m["value"] for m in fx.BLEND_MODES}
    assert literal == registry
    assert set(NEW_BLENDS) <= registry
    assert {"normal", "add", "multiply", "screen", "mix"} <= registry
    for mode in registry:
        Layer(type="solid", blend_mode=mode)
    with pytest.raises(ValueError):
        Layer(type="solid", blend_mode="dodge")


def test_new_blend_modes_exact_values():
    acc = np.array([[0.2, 0.5, 0.8]])
    lay = np.array([[0.6, 0.5, 0.1]])
    expect = {
        "overlay": np.array([[2 * 0.2 * 0.6, 1 - 2 * 0.5 * 0.5, 1 - 2 * 0.2 * 0.9]]),
        "soft_light": (1 - 2 * lay) * acc**2 + 2 * lay * acc,
        "lighten": np.array([[0.6, 0.5, 0.8]]),
        "darken": np.array([[0.2, 0.5, 0.1]]),
        "difference": np.array([[0.4, 0.0, 0.7]]),
    }
    for mode, want in expect.items():
        got = fx._blend(acc, lay, mode, 1.0)
        assert np.allclose(got, want), mode
        # opacity lerps between base and full result; zero opacity is a no-op
        assert np.allclose(fx._blend(acc, lay, mode, 0.5), acc + (want - acc) * 0.5), mode
        assert np.array_equal(fx._blend(acc, lay, mode, 0.0), acc), mode
        assert np.all(got >= -1e-12) and np.all(got <= 1 + 1e-12), mode
    # identities / known behaviors
    black, white, grey = np.zeros((1, 3)), np.ones((1, 3)), np.full((1, 3), 0.5)
    assert np.allclose(fx._blend(acc, grey, "soft_light", 1.0), acc)  # 50% grey is neutral
    assert np.allclose(fx._blend(acc, grey, "overlay", 1.0), np.array([[0.2, 0.5, 0.8]]))
    assert np.allclose(fx._blend(acc, black, "darken", 1.0), black)
    assert np.allclose(fx._blend(acc, white, "lighten", 1.0), white)
    assert np.allclose(fx._blend(acc, acc, "difference", 1.0), black)
    assert np.allclose(fx._blend(black, lay, "overlay", 1.0), black)


def test_new_blend_modes_in_render_effect_and_existing_modes_unchanged():
    coords = _norm(2)
    base_hex, top_hex = "#808080", "#40a0ff"
    base, top = fx.hex_to_linear(base_hex), fx.hex_to_linear(top_hex)

    def render(mode, opacity=1.0):
        effect = {"loop_duration": 10, "layers": [
            {"type": "solid", "params": {"color": base_hex}},
            {"type": "solid", "params": {"color": top_hex}, "blend_mode": mode, "opacity": opacity}]}
        fx.validate_effect(effect)
        return fx.render_effect(effect, coords, 0.0)[0]

    assert np.allclose(render("lighten"), _c(np.maximum(base, top)))
    assert np.allclose(render("darken"), _c(np.minimum(base, top)))
    assert np.allclose(render("difference"), _c(np.abs(base - top)))
    assert np.allclose(render("overlay"), _c(fx._blend(base[None], top[None], "overlay", 1.0)[0]))
    assert np.allclose(render("soft_light", 0.5), _c(fx._blend(base[None], top[None], "soft_light", 0.5)[0]))
    # existing modes are untouched (linear-light blend, then the highlight shoulder)
    assert np.allclose(render("normal"), _c(top))
    assert np.allclose(render("add"), _c(base + top))
    assert np.allclose(render("multiply"), _c(base * top))
    assert np.allclose(render("screen"), _c(1 - (1 - base) * (1 - top)))
    assert np.allclose(render("mix"), (base + top) / 2)


def test_invalid_blend_mode_rejected_everywhere():
    with pytest.raises(ValidationError):
        fx._blend(np.zeros((1, 3)), np.ones((1, 3)), "dodge", 1.0)
    bad = {"loop_duration": 10, "layers": [
        {"type": "solid", "params": {"color": "#ffffff"}, "blend_mode": "dodge"}]}
    with pytest.raises(ValidationError):
        fx.validate_effect(bad)
    with pytest.raises(ValidationError):
        fx.render_effect(bad, _norm(2), 0.0)
    ok = {"loop_duration": 10, "layers": [
        {"type": "solid", "params": {"color": "#ffffff"}, "blend_mode": "overlay"}]}
    assert fx.validate_effect(ok) is ok


def test_new_presets_present_unique_and_use_richer_layering():
    presets = fx.preset_effects()
    by_id = {p["id"]: p for p in presets}
    assert len(by_id) == len(presets)
    assert all(pid.startswith("preset-") for pid in by_id)
    assert set(NEW_PRESET_IDS) <= set(by_id)
    assert len(NEW_PRESET_IDS) >= 12
    new_blends_used = set()
    new_gens_used = set()
    for pid in NEW_PRESET_IDS:
        p = by_id[pid]
        assert 2 <= len(p["layers"]) <= 5, pid
        assert p["name"] and len(p["description"]) > 30
        new_gens_used |= {layer["type"] for layer in p["layers"]} & set(NEW_GENERATORS)
        new_blends_used |= {layer["blend_mode"] for layer in p["layers"]} & set(NEW_BLENDS)
    assert new_gens_used == set(NEW_GENERATORS)  # every new generator is showcased
    assert new_blends_used >= {"overlay", "soft_light"}
    assert any(layer.get("keyframes") for pid in NEW_PRESET_IDS for layer in by_id[pid]["layers"])
    assert any(layer["opacity"] < 1.0 for pid in NEW_PRESET_IDS for layer in by_id[pid]["layers"])
    assert any(layer["type"] in ("palette_cycle", "hsv_cycle")
               for pid in NEW_PRESET_IDS for layer in by_id[pid]["layers"])


def test_every_preset_validates_via_models_and_renders_varied_output():
    from chromaflow.models import Effect

    coords = _grid(8)
    for preset in fx.preset_effects():
        fx.validate_effect(preset)
        Effect.model_validate(preset)  # also passes the API's strict model
        frames = [fx.render_effect(preset, coords, t) for t in (0.5, 3.1, 7.7)]
        # sparse effects (lightning) need more instants to catch a flash
        frames += [fx.render_effect(preset, coords, t) for t in np.linspace(9.0, 40.0, 24)]
        for f in frames:
            assert f.shape == (len(coords), 3)
            assert np.isfinite(f).all() and f.min() >= 0.0 and f.max() <= 1.0
        assert max(f.max() for f in frames) > 0.05, preset["id"]
        assert max(f.std() for f in frames) > 0.005, preset["id"]
        # deterministic, including with keyframes
        assert np.array_equal(frames[1], fx.render_effect(preset, coords, 3.1)), preset["id"]
        # every layer keyframe stays within the loop and the parameter's declared range
        for layer in preset["layers"]:
            gen = fx.GENERATORS[layer["type"]]
            for pname, kfs in (layer.get("keyframes") or {}).items():
                assert pname in gen.keyframe_params or pname in {s["name"] for s in gen.params}
                assert all(k["t"] <= preset["loop_duration"] for k in kfs)


def test_presets_loop_seamlessly_where_keyframed():
    coords = _grid(6)
    for preset in fx.preset_effects():
        if not any(layer.get("keyframes") for layer in preset["layers"]):
            continue
        # keyframes are cyclic, so keyframed params at t=0 and t=loop agree exactly
        for layer in preset["layers"]:
            for kfs in (layer.get("keyframes") or {}).values():
                assert fx.eval_keyframes(kfs, 0.0, preset["loop_duration"]) == pytest.approx(
                    fx.eval_keyframes(kfs, preset["loop_duration"], preset["loop_duration"]))
        assert np.isfinite(fx.render_effect(preset, coords, preset["loop_duration"])).all()


# --------------------------------------------------------------------------- audio-reactive + kinetic generators

import dataclasses  # noqa: E402
import functools  # noqa: E402
from types import MappingProxyType  # noqa: E402

from chromaflow.audio import (  # noqa: E402
    BAND_NAMES,
    HISTORY_ROWS,
    SILENT,
    SPECTRUM_BINS,
    AudioAnalysis,
    synth_block,
)

AUDIO_GENERATORS = (
    "audio_energy", "audio_power", "spectrum_bars", "eq2d", "vu_meter", "audio_wave", "bass_ripple",
    "stereo_field", "onset_sparks", "audio_pitch",
)
KINETIC_GENERATORS = (
    "melt", "twirl", "scroll", "wobble", "bounce", "crawler", "strobe", "fade", "pulse", "glitch",
)
AUDIO_PRESET_IDS = (
    "preset-bass-cathedral", "preset-spectrum-wall", "preset-beat-riot", "preset-stereo-horizon",
    "preset-vu-pillars", "preset-onset-sparks", "preset-neon-melt", "preset-twirl-tunnel",
    "preset-wobble-room", "preset-glitch-storm", "preset-pitch-aurora", "preset-crawler-highway",
    "preset-waterfall-room",
)
ALL_AUDIO_KINETIC = AUDIO_GENERATORS + KINETIC_GENERATORS


@functools.lru_cache(maxsize=1)
def _music():
    """(snapshots) of 6 s of synthetic music at 120 BPM through the pure analyser."""
    core = AudioAnalysis(44100)
    out, pos = [], 0
    for _ in range(int(6 * 44100 / 980)):
        out.append(core.process(synth_block("music", pos, 980, 44100, bpm=120.0)))
        pos += 980
    return tuple(out)


def _live():
    return _music()[-1]


def _on_beat():
    s = next(s for s in reversed(_music()) if s.beat and s.beat_strength > 0.3)
    return s


def _snap(**kw):
    """A hand-built snapshot (silence with selected fields replaced)."""
    bands = kw.pop("bands", None)
    if bands is not None:
        full = {n: 0.0 for n in BAND_NAMES}
        full.update(bands)
        kw["bands"] = MappingProxyType(full)
    return dataclasses.replace(SILENT, active=True, **kw)


def _line(n=41, axis=0):
    xs = np.linspace(0.0, 1.0, n)
    c = np.full((n, 3), 0.5)
    c[:, axis] = xs
    return c


def _lum(a):
    return a.sum(axis=1)


_WHITE = [{"pos": 0.0, "color": "#ffffff"}, {"pos": 1.0, "color": "#ffffff"}]


def _fx(gtype, coords, t=1.0, audio=None, pal=None, **params):
    """Render one layer; ``pal="white"`` keeps luminance comparisons about brightness only."""
    layer = {"type": gtype, "params": params}
    if pal == "white":
        layer["palette"] = _WHITE
    return fx.render_effect({"loop_duration": 10, "layers": [layer]}, coords, t, audio=audio)


def _fxw(gtype, coords, t=1.0, audio=None, **params):
    return _fx(gtype, coords, t, audio, pal="white", **params)


def test_audio_and_kinetic_generators_registered_with_sane_schemas():
    assert len(AUDIO_GENERATORS) >= 7 and len(KINETIC_GENERATORS) >= 7
    cat = {g["type"]: g for g in fx.generator_catalog()}
    for name in ALL_AUDIO_KINETIC:
        gen = fx.GENERATORS[name]
        assert gen.label and len(gen.description) > 40, name
        assert gen.palette_default in fx.PALETTES, name
        numeric = {s["name"] for s in gen.params if s["type"] in ("number", "int")}
        assert gen.keyframe_params and set(gen.keyframe_params) <= numeric, name
        assert len({s["name"] for s in gen.params}) == len(gen.params), name
        for spec in gen.params:
            if spec["type"] in ("number", "int"):
                assert spec["min"] <= spec["default"] <= spec["max"], (name, spec["name"])
            if spec["type"] == "select":
                assert spec["default"] in [o["value"] for o in spec["options"]], (name, spec["name"])
        assert cat[name]["audio"] is (name in AUDIO_GENERATORS), name
        if name in AUDIO_GENERATORS:
            # every audio generator is spatial: an origin, or an axis / orientation to lay out audio
            names = {s["name"] for s in gen.params}
            assert names & {"origin", "axis", "layout", "propagation"}, name
    assert not any(g["audio"] for t, g in cat.items() if t in NEW_GENERATORS or t == "wave")
    assert set(ALL_AUDIO_KINETIC) | set(NEW_GENERATORS) | {"wave", "fire"} <= set(fx.GENERATORS)


@pytest.mark.parametrize("name", ALL_AUDIO_KINETIC)
def test_audio_kinetic_deterministic_shape_range_with_and_without_audio(name):
    coords = _grid(7)
    effect = _single(name)
    fx.validate_effect(effect)
    for audio in (None, SILENT, _live(), _on_beat()):
        a = fx.render_effect(effect, coords, 3.7, audio=audio)
        b = fx.render_effect(effect, coords, 3.7, audio=audio)
        assert a.shape == (len(coords), 3) and np.array_equal(a, b), name
        assert np.isfinite(a).all() and a.min() >= 0.0 and a.max() <= 1.0, name
    for t in (0.0, 0.01, 12.5, 1000.0):
        assert np.isfinite(fx.render_effect(effect, coords, t, audio=_live())).all(), (name, t)
    assert fx.render_effect(effect, np.zeros((0, 3)), 1.0, audio=_live()).shape == (0, 3)
    # a single pixel and a degenerate (all-equal) cloud must not produce NaNs either
    for pts in (np.array([[0.5, 0.5, 0.5]]), np.full((6, 3), 0.25)):
        assert np.isfinite(fx.render_effect(effect, pts, 2.0, audio=_live())).all(), name


@pytest.mark.parametrize("name", AUDIO_GENERATORS)
def test_audio_generator_idle_state_is_lit_deterministic_and_nan_free(name):
    coords = _grid(8)
    frames = [_fx(name, coords, t, audio=None) for t in (0.0, 1.3, 7.9)]
    for f in frames:
        assert np.isfinite(f).all() and f.min() >= 0 and f.max() <= 1
    assert max(f.max() for f in frames) > 0.05, f"{name} idles black"
    assert max(len(np.unique(np.round(f, 3), axis=0)) for f in frames) > 5, name
    assert np.array_equal(frames[1], _fx(name, coords, 1.3, audio=SILENT))
    assert np.array_equal(frames[1], _fx(name, coords, 1.3, audio=_snap()))  # active-but-silent too


@pytest.mark.parametrize("name", AUDIO_GENERATORS)
def test_audio_active_output_differs_from_audio_zero(name):
    coords = np.random.default_rng(11).random((400, 3))
    idle = _fx(name, coords, 1.0, audio=None)
    for snap in (_live(), _on_beat()):
        active = _fx(name, coords, 1.0, audio=snap)
        assert float(np.abs(active - idle).mean()) > 0.003, name
    # the response follows the audio, not just the clock
    quiet = _snap(level=0.1, peak=0.1, bands={"bass": 0.1, "mid": 0.1, "treble": 0.1},
                  left=0.1, right=0.1)
    loud = _live()
    assert float(np.abs(_fx(name, coords, 1.0, audio=loud) - _fx(name, coords, 1.0, audio=quiet)).mean()) > 0.003


@pytest.mark.parametrize("name,params", [("strobe", {"sync": "beat"}), ("pulse", {"sync": "beat"}),
                                         ("pulse", {"sync": "level"}), ("strobe", {"sync": "level", "duty": 0.9}),
                                         ("glitch", {"trigger": "beat"})])
def test_beat_synced_kinetic_modes_follow_audio(name, params):
    coords = _grid(8)
    silent = _fx(name, coords, 2.3, audio=None, **params)
    beat = _fx(name, coords, 2.3, audio=_on_beat(), **params)
    assert float(np.abs(beat - silent).mean()) > 0.01, (name, params)


@pytest.mark.parametrize("name", KINETIC_GENERATORS)
def test_default_kinetic_generators_ignore_audio(name):
    coords = _grid(7)
    assert np.array_equal(_fx(name, coords, 4.1, audio=None), _fx(name, coords, 4.1, audio=_live()))
    # and they move: output changes over time
    assert not np.array_equal(_fx(name, coords, 1.0), _fx(name, coords, 1.6))


def test_audio_kinetic_param_validation_and_clamping():
    for name in ALL_AUDIO_KINETIC:
        gen = fx.GENERATORS[name]
        defaults = fx.validate_params(name, {})
        assert set(defaults) == {s["name"] for s in gen.params}, name
        with pytest.raises(ValidationError):
            fx.validate_params(name, {"nonexistent": 1})
        for spec in gen.params:
            n = spec["name"]
            if spec["type"] in ("number", "int"):
                with pytest.raises(ValidationError):
                    fx.validate_params(name, {n: spec["max"] + 1})
                with pytest.raises(ValidationError):
                    fx.validate_params(name, {n: spec["min"] - 1})
                with pytest.raises(ValidationError):
                    fx.validate_params(name, {n: "1"})
                with pytest.raises(ValidationError):
                    fx.validate_params(name, {n: float("nan")})
                assert fx.validate_params(name, {n: spec["max"]})[n] == spec["max"]
            elif spec["type"] == "select":
                with pytest.raises(ValidationError):
                    fx.validate_params(name, {n: "bogus"})
            elif spec["type"] == "bool":
                with pytest.raises(ValidationError):
                    fx.validate_params(name, {n: "yes"})
            elif spec["type"] == "vec3":
                with pytest.raises(ValidationError):
                    fx.validate_params(name, {n: [1, 2]})
                with pytest.raises(ValidationError):
                    fx.validate_params(name, {n: [0, float("inf"), 0]})
    for name in ("scroll", "crawler"):
        with pytest.raises(ValidationError):
            fx.validate_params(name, {"direction": "custom", "custom_dir": [0, 0, 0]})
        assert fx.validate_params(name, {"direction": "custom", "custom_dir": [1, 1, 0]})
    for name in ("spectrum_bars", "eq2d"):
        with pytest.raises(ValidationError):
            fx.validate_params(name, {"axis": "y", "up": "y"})
    # keyframes target numeric params only and are bounded by the parameter range
    fx.validate_effect({"loop_duration": 10, "layers": [
        {"type": "bass_ripple", "keyframes": {"speed": [{"t": 0, "value": 0.5}, {"t": 5, "value": 2.0}]}}]})
    with pytest.raises(ValidationError):
        fx.validate_effect({"loop_duration": 10, "layers": [
            {"type": "bass_ripple", "keyframes": {"speed": [{"t": 0, "value": 99}]}}]})
    with pytest.raises(ValidationError):
        fx.validate_effect({"loop_duration": 10, "layers": [
            {"type": "vu_meter", "keyframes": {"axis": [{"t": 0, "value": 1}]}}]})


def test_audio_kinetic_efficient_for_thousands_of_pixels():
    import time

    coords = np.random.default_rng(5).random((5000, 3))
    for name in ALL_AUDIO_KINETIC:
        effect = _single(name)
        fx.render_effect(effect, coords, 1.0, audio=_on_beat())  # warm up
        start = time.perf_counter()
        for _ in range(3):
            out = fx.render_effect(effect, coords, 3.3, audio=_on_beat())
        per = (time.perf_counter() - start) / 3
        assert out.shape == (5000, 3) and per < 0.25, f"{name}: {per * 1000:.0f} ms for 5000 px"


# ---- spatial behaviour ---------------------------------------------------------------------


def test_audio_energy_falls_off_from_origin_and_origin_moves_the_glow():
    line = _line()
    loud = _snap(level=0.9, peak=0.9, bands={"bass": 0.9})
    left = _lum(_fxw("audio_energy", line, audio=loud, origin=[0.0, 0.5, 0.5], radius=0.6, base=0.0))
    right = _lum(_fxw("audio_energy", line, audio=loud, origin=[1.0, 0.5, 0.5], radius=0.6, base=0.0))
    assert left[0] > 2.0 * left[len(line) // 2] and left[-1] < 0.05 * left[0]
    assert right[-1] > 2.0 * right[len(line) // 2] and right[0] < 0.05 * right[-1]
    assert np.allclose(left, right[::-1], atol=1e-9)
    assert np.all(np.diff(left) <= 1e-9)  # monotonic falloff with distance
    # source selects the band
    bass = _fxw("audio_energy", line, audio=loud, source="bass", base=0.0).sum()
    treble = _fxw("audio_energy", line, audio=loud, source="treble", base=0.0).sum()
    assert bass > 10 * max(treble, 1e-9)


def test_audio_power_lays_out_bands_along_axis_and_reverse_and_radial():
    line = _line(51)
    bass_only = _snap(bands={"bass": 1.0})
    treble_only = _snap(bands={"treble": 1.0})
    kw = {"base": 0.0, "reactivity": 1.0}
    b = _lum(_fxw("audio_power", line, audio=bass_only, axis="x", **kw))
    t = _lum(_fxw("audio_power", line, audio=treble_only, axis="x", **kw))
    assert b[:10].mean() > 5 * b[-10:].mean() and t[-10:].mean() > 5 * t[:10].mean()
    br = _lum(_fxw("audio_power", line, audio=bass_only, axis="x", reverse=True, **kw))
    assert br[-10:].mean() > 5 * br[:10].mean()
    # axis y on an x-line is constant (every pixel shares the same y)
    flat = _lum(_fxw("audio_power", line, audio=bass_only, axis="y", **kw))
    assert np.ptp(flat) < 1e-9
    # radial layout: bass near the origin, treble far from it
    rb = _lum(_fxw("audio_power", line, audio=bass_only, layout="radial", origin=[0.0, 0.5, 0.5],
                  radius=1.0, **kw))
    rt = _lum(_fxw("audio_power", line, audio=treble_only, layout="radial", origin=[0.0, 0.5, 0.5],
                  radius=1.0, **kw))
    assert rb[:8].mean() > 5 * rb[-8:].mean() and rt[-8:].mean() > 5 * rt[:8].mean()


def test_spectrum_bars_frequency_runs_along_axis_height_up_and_ring_angle():
    spec = np.zeros(SPECTRUM_BINS)
    spec[:SPECTRUM_BINS // 4] = 0.9  # only the lowest quarter of the spectrum is active
    snap = _snap(spectrum=spec)
    g = _grid(12)
    out = _lum(_fxw("spectrum_bars", g, audio=snap, layout="bars", axis="x", up="y", bars=8, gap=0.0,
                   stub=0.0, base=0.0, reactivity=1.0))
    x, y = g[:, 0], g[:, 1]
    lit = out > 0.2
    assert lit[(x < 0.2) & (y < 0.7)].all()  # low-frequency columns rise to ~0.9
    assert not lit[(x > 0.4)].any()  # higher bands stay dark
    assert not lit[(x < 0.2) & (y > 0.95)].any()  # bars do not exceed their amplitude
    mirrored = _lum(_fxw("spectrum_bars", g, audio=snap, axis="x", up="y", bars=8, gap=0.0, stub=0.0,
                        base=0.0, reverse=True, reactivity=1.0)) > 0.2
    assert mirrored[(x > 0.8) & (y < 0.7)].all() and not mirrored[x < 0.5].any()
    centre = _lum(_fxw("spectrum_bars", g, audio=snap, axis="x", up="y", bars=8, gap=0.0, stub=0.0,
                      base=0.0, mirror=True, reactivity=1.0)) > 0.2
    assert centre[(np.abs(x - 0.5) < 0.1) & (y < 0.5)].all() and not centre[(x < 0.15) | (x > 0.85)].any()
    # height axis choice: with up=z the bars rise along z instead
    up_z = _lum(_fxw("spectrum_bars", g, audio=snap, axis="x", up="z", bars=8, gap=0.0, stub=0.0,
                    base=0.0, reactivity=1.0)) > 0.2
    assert up_z[(x < 0.2) & (g[:, 2] < 0.7)].all() and not up_z[(x < 0.2) & (g[:, 2] > 0.95)].any()
    # ring layout: low frequencies occupy the first angular sector around the origin, radius = height
    ring = _lum(_fxw("spectrum_bars", g, audio=snap, layout="ring", plane="xz", origin=[0.5, 0.5, 0.5],
                    radius=0.5, bars=8, gap=0.0, stub=0.0, base=0.0, reactivity=1.0)) > 0.2
    ang = (np.arctan2(g[:, 2] - 0.5, g[:, 0] - 0.5) / (2 * np.pi)) % 1.0
    rad = np.hypot(g[:, 0] - 0.5, g[:, 2] - 0.5)
    assert ring[(ang < 0.2) & (rad < 0.3)].all() and not ring[ang > 0.5].any()
    assert not ring[rad > 0.5].any()


def test_idle_spectrum_bars_show_stubs_at_floor_only():
    g = _grid(12)
    out = _lum(_fxw("spectrum_bars", g, audio=None, stub=0.1, base=0.0, gap=0.0))
    low = g[:, 1] < 0.08
    assert (out[low] > 0.05).all() and (out[g[:, 1] > 0.3] < 1e-6).all()


def test_vu_meter_fills_along_axis_and_mirrors_and_tracks_level():
    n = 41
    ys = _line(n, axis=1)
    kw = {"axis": "y", "track": 0.0, "peak_marker": False, "softness": 0.02, "reactivity": 1.0}
    half = _lum(_fxw("vu_meter", ys, audio=_snap(level=0.5, peak=0.5), **kw))
    assert (half[ys[:, 1] < 0.45] > 0.3).all() and (half[ys[:, 1] > 0.55] < 1e-3).all()
    full = _lum(_fxw("vu_meter", ys, audio=_snap(level=1.0, peak=1.0), **kw))
    assert (full > 0.3).all()
    # reverse fills from the top down; the x axis fills left to right independently of y
    rev = _lum(_fxw("vu_meter", ys, audio=_snap(level=0.5), reverse=True, **kw))
    assert (rev[ys[:, 1] > 0.55] > 0.3).all() and (rev[ys[:, 1] < 0.45] < 1e-3).all()
    xs = _line(n, axis=0)
    along_x = _lum(_fxw("vu_meter", xs, audio=_snap(level=0.5), **{**kw, "axis": "x"}))
    assert (along_x[xs[:, 0] < 0.45] > 0.3).all() and (along_x[xs[:, 0] > 0.55] < 1e-3).all()
    # mirrored from the centre outwards
    mir = _lum(_fxw("vu_meter", ys, audio=_snap(level=0.5), mirror=True, center=0.5, **kw))
    assert (mir[np.abs(ys[:, 1] - 0.5) < 0.2] > 0.3).all() and (mir[np.abs(ys[:, 1] - 0.5) > 0.3] < 1e-3).all()
    # segmented LEDs leave gaps; the track glows when level is zero; the peak marker floats above
    seg = _lum(_fxw("vu_meter", ys, audio=_snap(level=1.0), **{**kw, "segments": 8, "segment_gap": 0.4}))
    assert (seg < 1e-3).any() and (seg > 0.3).any()
    track = _lum(_fxw("vu_meter", ys, audio=None, **{**kw, "track": 0.2}))
    assert (track > 0.02).all()
    marker = _lum(_fxw("vu_meter", ys, audio=_snap(level=0.2, peak=0.8), **{**kw, "peak_marker": True}))
    assert marker[np.argmin(np.abs(ys[:, 1] - 0.8))] > 0.3 and marker[np.argmin(np.abs(ys[:, 1] - 0.6))] < 1e-3
    # source selection
    treb = _lum(_fxw("vu_meter", ys, audio=_snap(level=0.1, bands={"treble": 0.9}), source="treble", **kw))
    assert (treb[ys[:, 1] < 0.8] > 0.3).all()


def test_bass_ripple_rings_travel_outward_from_origin_over_time():
    line = _line(201)
    kw = {"origin": [0.0, 0.5, 0.5], "radius": 2.0, "speed": 1.0, "width": 0.05, "rings": 1, "life": 3.0,
          "bass_gain": 0.0, "idle_ripple": 0.0, "base": 0.0}

    def ring_at(age):
        snap = _snap(since_beat=age, last_beat_at=10.0 - age, beat_strength=1.0, beat_count=3, bpm=120.0)
        lum = _lum(_fxw("bass_ripple", line, audio=snap, **kw))
        return float(line[int(np.argmax(lum)), 0]), float(lum.max())

    p1, m1 = ring_at(0.2)
    p2, m2 = ring_at(0.6)
    assert p1 == pytest.approx(0.2, abs=0.05) and p2 == pytest.approx(0.6, abs=0.05)
    assert m2 < m1  # rings fade as they age
    # more trailing rings -> older beats appear further out (one beat period behind)
    snap = _snap(since_beat=0.1, last_beat_at=1.0, beat_strength=1.0, beat_count=4, bpm=120.0)
    two = _lum(_fxw("bass_ripple", line, audio=snap, **{**kw, "rings": 3}))
    peaks = [i for i in range(1, len(two) - 1) if two[i] > two[i - 1] and two[i] >= two[i + 1] and two[i] > 0.05]
    assert len(peaks) >= 2 and line[peaks[1], 0] > line[peaks[0], 0] + 0.3
    # moving the origin moves the ring; no beat -> no ring (idle only)
    far = _lum(_fxw("bass_ripple", line, audio=_snap(since_beat=0.3, last_beat_at=1.0, beat_strength=1.0,
                                                  beat_count=1), **{**kw, "origin": [1.0, 0.5, 0.5]}))
    assert line[int(np.argmax(far)), 0] == pytest.approx(0.7, abs=0.05)
    assert _fxw("bass_ripple", line, audio=_snap(), **kw).max() == 0.0
    # bass pumps the core at the origin
    core = _lum(_fxw("bass_ripple", line, audio=_snap(bands={"bass": 1.0}), **{**kw, "bass_gain": 1.0}))
    assert core[0] > 5 * core[-1]


def test_stereo_field_left_right_balance_map_to_axis():
    line = _line(41)
    kw = {"axis": "x", "spread": 0.3, "marker": 0.0, "base": 0.0, "reactivity": 1.0}
    left = _lum(_fxw("stereo_field", line, audio=_snap(left=0.9, right=0.0, balance=-1.0, level=0.5), **kw))
    right = _lum(_fxw("stereo_field", line, audio=_snap(left=0.0, right=0.9, balance=1.0, level=0.5), **kw))
    assert left[:5].mean() > 5 * left[-5:].mean() and right[-5:].mean() > 5 * right[:5].mean()
    both = _lum(_fxw("stereo_field", line, audio=_snap(left=0.9, right=0.9, level=0.9), **kw))
    assert both[0] > both[20] and both[-1] > both[20]
    swapped = _lum(_fxw("stereo_field", line, audio=_snap(left=0.9, right=0.0, level=0.5), **{**kw, "reverse": True}))
    assert swapped[-5:].mean() > 5 * swapped[:5].mean()
    # the balance marker tracks the pan position
    mk = {**kw, "marker": 1.0, "spread": 0.05}
    for bal in (-0.6, 0.0, 0.6):
        lum = _lum(_fxw("stereo_field", line, audio=_snap(level=0.9, balance=bal), **mk))
        assert line[int(np.argmax(lum)), 0] == pytest.approx(0.5 + 0.5 * bal, abs=0.04)


def test_audio_pitch_spot_follows_dominant_frequency_and_pitch_class():
    line = _line(101)

    def spot(bin_index, **kw):
        spec = np.zeros(SPECTRUM_BINS)
        spec[bin_index] = 0.9
        lum = _lum(_fxw("audio_pitch", line, audio=_snap(spectrum=spec), base=0.0, harmonics=0, width=0.05,
                       reactivity=1.0, **kw))
        return float(line[int(np.argmax(lum)), 0])

    assert spot(10) == pytest.approx(10 / (SPECTRUM_BINS - 1), abs=0.03)
    assert spot(50) == pytest.approx(50 / (SPECTRUM_BINS - 1), abs=0.03)
    assert spot(50, reverse=True) == pytest.approx(1.0 - 50 / (SPECTRUM_BINS - 1), abs=0.03)
    # harmonic echoes add light at higher positions
    spec = np.zeros(SPECTRUM_BINS)
    spec[10] = 0.9
    plain = _lum(_fxw("audio_pitch", line, audio=_snap(spectrum=spec), base=0.0, harmonics=0))
    rich = _lum(_fxw("audio_pitch", line, audio=_snap(spectrum=spec), base=0.0, harmonics=3))
    assert rich.sum() > plain.sum() * 1.2
    # pitch class: an octave apart gives the same colour (positionally they differ)
    def colour(bin_index, mode):
        s = np.zeros(SPECTRUM_BINS)
        s[bin_index] = 0.9
        c = _fx("audio_pitch", np.array([[bin_index / (SPECTRUM_BINS - 1), 0.5, 0.5]]), audio=_snap(spectrum=s),
                base=0.0, harmonics=0, width=0.3, color_mode=mode, reactivity=1.0)[0]
        return c / max(c.max(), 1e-9)
    octave = round((SPECTRUM_BINS - 1) / np.log2(16000.0 / 30.0))
    assert np.allclose(colour(12, "pitch_class"), colour(12 + octave, "pitch_class"), atol=0.12)
    assert not np.allclose(colour(12, "position"), colour(12 + octave, "position"), atol=0.12)


def test_eq2d_waterfall_time_axis_and_amplitude_contour():
    ys = np.linspace(0.0, 1.0, 73)
    low = np.stack([np.full(73, 0.1), ys, np.full(73, 0.5)], axis=1)  # a column in the low-frequency region
    high = np.stack([np.full(73, 0.9), ys, np.full(73, 0.5)], axis=1)
    hist = np.zeros((HISTORY_ROWS, SPECTRUM_BINS))
    hist[0:3, : SPECTRUM_BINS // 3] = 0.9  # newest rows: low band active
    hist[10:13, SPECTRUM_BINS * 2 // 3:] = 0.9  # ~0.85 s ago: high band active
    snap = _snap(history=hist, spectrum=hist[0])
    kw = {"mode": "waterfall", "axis": "x", "up": "y", "history_s": 3.0, "base": 0.0, "reactivity": 1.0,
          "contrast": 1.0}
    lo = _lum(_fxw("eq2d", low, audio=snap, **kw))
    hi = _lum(_fxw("eq2d", high, audio=snap, **kw))
    assert lo[ys < 0.04].mean() > 0.5 and lo[ys > 0.2].max() < 0.02  # newest data at the low end of the time axis
    assert hi[ys < 0.1].max() < 0.02  # the high band was silent just now ...
    older = hi[(ys > 0.8 * 11 / 36 * 1.0 - 0.05) & (ys < 11 / 36 * 1.0 + 0.1)]
    assert older.max() > 0.3  # ... but lit about 11 rows (0.9 s) ago, further along the time axis
    flipped = _lum(_fxw("eq2d", low, audio=snap, flow="down", **kw))
    assert flipped[ys > 0.96].mean() > 0.5 and flipped[ys < 0.8].max() < 0.02
    # the frequency / time axes are configurable: frequency along z, time along x
    zline = np.stack([ys, np.full(73, 0.5), np.full(73, 0.1)], axis=1)
    swapped = _lum(_fxw("eq2d", zline, audio=snap, **{**kw, "axis": "z", "up": "x"}))
    assert swapped[ys < 0.04].mean() > 0.5 and swapped[ys > 0.2].max() < 0.02
    # reversing the frequency axis moves the low band to the other end
    rev = _lum(_fxw("eq2d", np.stack([np.full(73, 0.9), ys, np.full(73, 0.5)], axis=1), audio=snap, reverse=True,
                   **kw))
    assert rev[ys < 0.04].mean() > 0.5
    # amplitude contour mode: bars of the live spectrum, filled up to their level
    g = _grid(12)
    x, y = g[:, 0], g[:, 1]
    spec = np.zeros(SPECTRUM_BINS)
    spec[:SPECTRUM_BINS // 2] = 0.6
    amp = _lum(_fxw("eq2d", g, audio=_snap(spectrum=spec), mode="amplitude", axis="x", up="y", base=0.0,
                   reactivity=1.0, softness=0.02))
    assert amp[(x < 0.4) & (y < 0.5)].min() > 0.1 and amp[(x < 0.4) & (y > 0.7)].max() < 0.02
    assert amp[x > 0.7].max() < 0.02


def test_audio_wave_propagates_from_origin_with_delay():
    line = _line(81)
    hist = np.zeros((HISTORY_ROWS, SPECTRUM_BINS))
    hist[8:12, :] = 0.9  # a loud moment ~0.7 s ago
    wf = np.sin(np.linspace(0, 2 * np.pi * 3, 128)) * 0.8
    snap = _snap(level=0.0, history=hist, waveform=wf)
    kw = {"origin": [0.0, 0.5, 0.5], "radius": 2.0, "speed": 1.0, "base": 0.0, "idle_motion": 0.0,
          "reactivity": 1.0}
    lum = _lum(_fxw("audio_wave", line, audio=snap, **kw))
    peak_x = float(line[int(np.argmax(lum)), 0])
    # the loud moment has travelled ~speed * age = 0.7 normalised units away from the origin
    assert peak_x == pytest.approx(0.7, abs=0.15)
    assert lum[:6].max() < 0.2 * lum.max()
    moved = _lum(_fxw("audio_wave", line, audio=snap, **{**kw, "origin": [1.0, 0.5, 0.5]}))
    assert float(line[int(np.argmax(moved)), 0]) == pytest.approx(0.3, abs=0.15)
    axis_mode = _lum(_fxw("audio_wave", line, audio=snap, **{**kw, "propagation": "axis", "axis": "x"}))
    assert float(line[int(np.argmax(axis_mode)), 0]) == pytest.approx(0.7, abs=0.15)
    # sound now (level) lights the origin region first
    now = _lum(_fxw("audio_wave", line, audio=_snap(level=0.9, waveform=wf), **kw))
    assert now[:8].mean() > now[-8:].mean()


def test_onset_sparks_burst_from_origin_and_follow_beat_identity():
    g = _grid(10)
    kw = {"base": 0.0, "flash": 0.0, "scatter": 0.0, "gravity": 0.0, "sparks": 12, "speed": 1.0, "size": 0.08,
          "life": 1.5}

    def centroid(origin, age=0.25, count=2):
        snap = _snap(since_beat=age, last_beat_at=1.0, beat_strength=1.0, beat_count=count, bpm=120.0)
        lum = _lum(_fxw("onset_sparks", g, audio=snap, origin=origin, **kw))
        return (lum[:, None] * g).sum(axis=0) / max(lum.sum(), 1e-9), lum

    c_lo, lum_lo = centroid([0.2, 0.5, 0.5])
    c_hi, lum_hi = centroid([0.8, 0.5, 0.5])
    assert lum_lo.max() > 0.1 and c_lo[0] < c_hi[0] - 0.2  # origin shifts the burst
    # sparks fly outward: the lit mass moves away from the origin as the burst ages
    d_young = np.linalg.norm(g - np.array([0.5, 0.5, 0.5]), axis=1)
    _, young = centroid([0.5, 0.5, 0.5], age=0.1)
    _, old = centroid([0.5, 0.5, 0.5], age=0.7)
    mean_r = lambda lum: float((lum * d_young).sum() / lum.sum())  # noqa: E731
    assert mean_r(old) > mean_r(young) + 0.1
    # a different beat number (seed) scatters sparks differently; same beat -> identical
    snap_a = _snap(since_beat=0.3, last_beat_at=1.0, beat_strength=1.0, beat_count=5)
    snap_b = dataclasses.replace(snap_a, beat_count=6)
    a1, a2 = (_fxw("onset_sparks", g, audio=snap_a, **kw) for _ in range(2))
    assert np.array_equal(a1, a2) and not np.allclose(a1, _fxw("onset_sparks", g, audio=snap_b, **kw))
    # a beat flash lights the whole room right at the onset
    flash = _lum(_fxw("onset_sparks", g, audio=_snap(since_beat=0.0, last_beat_at=1.0, beat_strength=1.0,
                                                  beat_count=1), **{**kw, "flash": 1.0, "sparks": 3}))
    assert (flash > 0.2).all()


# ---- strobe & kinetic specifics ---------------------------------------------------------------


def test_strobe_timing_duty_burst_and_beat_decay():
    line = _line(5)
    kw = {"rate": 4.0, "duty": 0.25, "decay": 0.0, "spread": 0.0, "base": 0.0}
    for t in (0.0, 0.03, 0.1, 0.2, 0.26, 0.3, 0.5, 0.57, 0.9):
        expected = _c([1.0, 1.0, 1.0])[0] if (t * 4.0) % 1.0 < 0.25 else 0.0
        assert float(_fxw("strobe", line, t, **kw).max()) == pytest.approx(expected), t
    count = sum(float(_fxw("strobe", line, t, **kw).max()) > 0.5 for t in np.arange(0.0, 2.0, 0.01))
    assert 0.2 * 100 * 2 * 0.9 < count < 0.25 * 100 * 4 * 1.2  # ~ rate * duty * 2 s of the time
    burst = {**kw, "burst_count": 2, "burst_gap": 1.0}
    lit_times = [t for t in np.arange(0.0, 3.0, 0.01) if _fxw("strobe", line, t, **burst).max() > 0.5]
    assert all((t % 1.5) < 0.5 for t in lit_times) and len(lit_times) > 10
    # beat mode flashes at the beat and decays; spread delays the far end
    snap = lambda age: _snap(since_beat=age, last_beat_at=1.0, beat_strength=1.0, beat_count=2)  # noqa: E731
    b0 = _lum(_fxw("strobe", line, audio=snap(0.0), sync="beat", beat_decay=0.1, base=0.0, spread=1.0))
    b1 = _lum(_fxw("strobe", line, audio=snap(0.3), sync="beat", beat_decay=0.1, base=0.0, spread=1.0))
    assert b0[0] > 0.5 and b0[-1] == 0.0  # the flash has not reached the far end yet ...
    assert b1[0] < 0.3 * b0[0] and b1[-1] > 0.1  # ... arrives there later, after the near end has decayed
    assert _fxw("strobe", line, audio=None, sync="beat").max() == 0.0


def test_scroll_moves_along_direction_and_bands_repeat():
    line = _line(60)
    a = _fx("scroll", line, 0.0, mode="gradient", direction="right", speed=0.25, repeat=1.0)
    b = _fx("scroll", line, 1.0, mode="gradient", direction="right", speed=0.25, repeat=1.0)
    # a quarter-turn later, the pattern at x equals the earlier pattern at x - 0.25 (moves toward +x)
    shift = int(round(0.25 * (len(line) - 1)))
    assert np.allclose(b[shift:], a[:-shift], atol=0.06)
    rev = _fx("scroll", line, 1.0, mode="gradient", direction="left", speed=0.25, repeat=1.0)
    assert not np.allclose(rev, b)
    bands = _lum(_fx("scroll", line, 0.0, mode="bands", direction="right", repeat=4.0, duty=0.5, softness=0.02,
                     base=0.0))
    assert (bands < 1e-6).any() and (bands > 0.3).any()
    noise = _fx("scroll", _grid(6), 2.0, mode="noise")
    assert len(np.unique(np.round(noise, 3), axis=0)) > 20


def test_twirl_rotates_around_axis_and_center():
    n = 64
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([0.5 + 0.3 * np.cos(ang), np.full(n, 0.5), 0.5 + 0.3 * np.sin(ang)], axis=1)
    kw = {"axis": "y", "arms": 1, "twist": 0.0, "pitch": 0.0, "contrast": 1.0, "falloff": 0.0, "speed": 0.0,
          "sharpness": 1.0}
    now = _lum(_fx("twirl", ring, 0.0, **kw))
    later = _lum(_fx("twirl", ring, 1.0, **{**kw, "speed": 0.25}))  # a quarter revolution
    assert np.allclose(later, np.roll(now, n // 4), atol=0.1) or np.allclose(later, np.roll(now, -n // 4), atol=0.1)
    moved = _lum(_fx("twirl", ring, 0.0, **{**kw, "center": [0.9, 0.5, 0.5]}))
    assert not np.allclose(moved, now, atol=0.05)


def test_bounce_stays_in_bounds_reflects_and_moves():
    # triangle-wave reflection keeps positions in [0, 1] forever
    from chromaflow.effects_kinetic import _tri
    xs = _tri(np.linspace(-7.3, 40.0, 500))
    assert xs.min() >= 0.0 and xs.max() <= 1.0
    assert np.allclose(_tri(np.array([0.0, 0.5, 1.0, 1.5, 2.0])), [0.0, 0.5, 1.0, 0.5, 0.0])
    g = _grid(8)
    frames = [_fx("bounce", g, t, mode="room", balls=2, base=0.0) for t in (0.0, 0.7, 1.4, 50.0)]
    assert all(f.max() > 0.2 for f in frames)
    assert not np.array_equal(frames[0], frames[1])
    line = _line(60)
    l1 = _lum(_fx("bounce", line, 0.3, mode="line", axis="x", balls=1, size=0.05, base=0.0, trail=0.0))
    assert l1.max() > 0.2 and (l1 > 0.2).sum() < 25


def test_crawler_heads_move_and_wrap_or_pingpong():
    line = _line(100)
    kw = {"direction": "right", "heads": 1, "speed": 0.25, "variation": 0.0, "tail": 0.1, "head_size": 0.02,
          "base": 0.0, "lane_width": 2.0}
    for loop in ("wrap", "pingpong"):
        positions = []
        for t in (0.0, 1.0, 2.0):
            lum = _lum(_fx("crawler", line, t, loop=loop, **kw))
            positions.append(float(line[int(np.argmax(lum)), 0]))
        assert positions[1] > positions[0] + 0.15 or loop == "pingpong" and positions[1] != positions[0]
    wrap = [float(line[int(np.argmax(_lum(_fx("crawler", line, t, loop="wrap", **kw)))), 0]) for t in (0.0, 1.0, 3.9)]
    assert wrap[0] == pytest.approx(0.0, abs=0.05) and wrap[1] == pytest.approx(0.25, abs=0.05)
    assert wrap[2] == pytest.approx(0.975, abs=0.06) or wrap[2] < 0.05  # wraps back to the start
    ping = [float(line[int(np.argmax(_lum(_fx("crawler", line, t, loop="pingpong", **kw)))), 0])
            for t in (1.0, 2.0, 3.0, 4.0)]
    assert ping[0] < ping[1] and ping[2] > ping[3] or ping[1] > ping[2]  # turns around at the end
    more = _fx("crawler", line, 1.0, **{**kw, "heads": 5}).sum()
    assert more > _fx("crawler", line, 1.0, **kw).sum()
    # the tail trails behind the head
    lum = _lum(_fx("crawler", line, 1.0, loop="wrap", **kw))
    head = int(np.argmax(lum))
    assert lum[head - 5] > lum[head + 5]


def test_melt_wobble_pulse_fade_glitch_change_with_their_parameters():
    g = _grid(8)
    melt = _fx("melt", g, 1.0, axis="y")
    assert not np.array_equal(melt, _fx("melt", g, 1.0, axis="y", reverse=True))
    assert not np.array_equal(melt, _fx("melt", g, 1.0, axis="y", viscosity=0.0))
    assert not np.array_equal(_fx("wobble", g, 1.0, amplitude=0.0), _fx("wobble", g, 1.0, amplitude=0.3))
    assert not np.array_equal(_fx("wobble", g, 1.0, pattern="rings"), _fx("wobble", g, 1.0, pattern="grid"))
    line = _line(30)
    # pulse: phase sweep across the axis makes neighbouring pixels differ; no sweep -> uniform brightness
    flat = _lum(_fx("pulse", line, 0.9, spread=0.0, spread_mode="axis", palette_span=0.0))
    swept = _lum(_fx("pulse", line, 0.9, spread=1.0, spread_mode="axis", palette_span=0.0))
    assert np.ptp(flat) < 1e-9 and np.ptp(swept) > 0.1
    radial = _lum(_fx("pulse", line, 0.9, spread=1.0, spread_mode="radial", origin=[0.0, 0.5, 0.5],
                      palette_span=0.0))
    assert not np.allclose(radial, swept)
    # fade trails smear: a longer trail lights more of the room
    short = _fx("fade", g, 3.0, trail=0.1, base=0.0).sum()
    long_ = _fx("fade", g, 3.0, trail=4.0, base=0.0).sum()
    assert long_ > short
    # glitch only tears the picture while a glitch slot is active
    quiet = _fx("glitch", g, 1.0, amount=0.0)
    still = _fx("glitch", g, 1.0, amount=0.0, density=1.0)
    assert np.array_equal(quiet, still)
    torn = [t for t in np.arange(0.0, 5.0, 0.15) if not np.array_equal(
        _fx("glitch", g, t, amount=1.0, density=0.6), _fx("glitch", g, t, amount=0.0))]
    assert len(torn) > 5


# ---- presets -------------------------------------------------------------------------------


def test_new_audio_kinetic_presets_validate_render_and_use_the_new_generators():
    from chromaflow.models import Effect

    presets = {p["id"]: p for p in fx.preset_effects()}
    assert len(AUDIO_PRESET_IDS) >= 10 and set(AUDIO_PRESET_IDS) <= set(presets)
    wanted_names = {"Bass Cathedral", "Spectrum Wall", "Beat Riot", "Stereo Horizon", "VU Pillars",
                    "Onset Sparks", "Neon Melt", "Twirl Tunnel", "Wobble Room", "Glitch Storm"}
    assert wanted_names <= {p["name"] for p in presets.values()}
    used = set()
    coords = _grid(7)
    for pid in AUDIO_PRESET_IDS:
        p = presets[pid]
        fx.validate_effect(p)
        Effect.model_validate(p)
        assert 2 <= len(p["layers"]) <= 5 and len(p["description"]) > 60, pid
        used |= {layer["type"] for layer in p["layers"]}
        assert len({layer["blend_mode"] for layer in p["layers"]}) >= 2 or len(p["layers"]) == 2, pid
        for audio in (None, SILENT, _live(), _on_beat()):
            frames = [fx.render_effect(p, coords, t, audio=audio) for t in (0.4, 3.3, 9.1, 17.0)]
            for f in frames:
                assert f.shape == (len(coords), 3) and np.isfinite(f).all()
                assert f.min() >= 0.0 and f.max() <= 1.0
            assert np.array_equal(frames[1], fx.render_effect(p, coords, 3.3, audio=audio)), pid
        # idle (no audio) is a visible, varied look rather than black
        idle = [fx.render_effect(p, coords, t) for t in (0.5, 3.1, 7.7, 12.2)]
        assert max(f.max() for f in idle) > 0.05 and max(f.std() for f in idle) > 0.005, pid
    assert set(AUDIO_GENERATORS) <= used  # every audio generator is showcased by a preset
    assert len(set(KINETIC_GENERATORS) & used) >= 8
    # audio presets really react
    reactive = [pid for pid in AUDIO_PRESET_IDS
                if any(fx.GENERATORS[layer["type"]].audio for layer in presets[pid]["layers"])]
    assert len(reactive) >= 8
    for pid in reactive:
        p = presets[pid]
        diff = float(np.abs(fx.render_effect(p, coords, 3.3, audio=_on_beat())
                            - fx.render_effect(p, coords, 3.3)).mean())
        assert diff > 0.005, pid
    # keyframes stay inside the loop and the parameter range
    for pid in AUDIO_PRESET_IDS:
        for layer in presets[pid]["layers"]:
            for kfs in (layer.get("keyframes") or {}).values():
                assert all(k["t"] <= presets[pid]["loop_duration"] for k in kfs)


def test_audio_presets_seeded_in_a_fresh_store_and_listed_in_catalog(tmp_path):
    from chromaflow.storage import Store

    store = Store(tmp_path / "fresh.db")
    try:
        assert set(AUDIO_PRESET_IDS) <= set(store.view()["effects"])
    finally:
        store.close()
    cat = {g["type"]: g for g in fx.generator_catalog()}
    # the LedFx-gap generators (tests/test_ledfx_gap_effects.py) are audio-reactive too
    gap = {"magnitude", "multi_bar", "bar", "bleep"}
    assert {n for n, g in cat.items() if g["audio"]} == set(AUDIO_GENERATORS) | gap


# --------------------------------------------------------------------------- flagship generators (visual overhaul)

def _wall(n=33):
    g = (np.arange(n) + 0.5) / n
    gx, gy = np.meshgrid(g, g)
    return np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.5)], axis=1)


def _srgb_lum(a):
    return fx.linear_to_srgb(a) @ np.array([0.2126, 0.7152, 0.0722])


FLAGSHIP = ("fire", "embers", "aurora_curtains", "plasma")


@pytest.mark.parametrize("name", FLAGSHIP)
def test_flagship_generators_schema_determinism_and_range(name):
    gen = fx.GENERATORS[name]
    assert gen.label and len(gen.description) > 40
    assert gen.palette_default in fx.PALETTES
    names = [s["name"] for s in gen.params]
    assert len(set(names)) == len(names)
    for spec in gen.params:
        if spec["type"] in ("number", "int"):
            assert spec["min"] <= spec["default"] <= spec["max"], (name, spec["name"])
    coords = _grid(8)
    effect = _single(name)
    for t in (0.0, 1.37, 7.71, 1234.5):
        a = fx.render_effect(effect, coords, t)
        b = fx.render_effect(effect, coords, t)
        assert a.shape == (len(coords), 3) and np.array_equal(a, b)
        assert np.isfinite(a).all() and a.min() >= 0.0 and a.max() <= 1.0
    # empty and single point inputs are safe
    assert fx.render_effect(effect, np.zeros((0, 3)), 0.0).shape == (0, 3)
    one = fx.render_effect(effect, np.array([[0.5, 0.5, 0.5]]), 1.0)
    assert one.shape == (1, 3) and np.isfinite(one).all()


def test_fire_is_irregular_warm_and_darker_at_the_top():
    wall = _wall(33)
    frames = [fx.render_effect(_single("fire"), wall, t) for t in np.arange(0.0, 4.0, 0.11)]
    lum = np.array([_srgb_lum(f) for f in frames])
    # spatially structured flames rather than a uniform glow
    assert lum.std(axis=1).min() > 0.08
    # irregular, non-periodic flicker: the mean-luminance series has no simple dominant pulse
    series = lum.mean(axis=1)
    assert series.std() > 0.004
    ac = np.correlate(series - series.mean(), series - series.mean(), mode="full")[len(series) - 1:]
    ac = ac / (ac[0] + 1e-12)
    assert ac[1:].max() < 0.97  # not a pure periodic pulse
    # dark negative space / smoke at the top, hot at the bottom
    mean_lum = lum.mean(axis=0)
    top = mean_lum[wall[:, 1] > 0.86].mean()
    bottom = mean_lum[wall[:, 1] < 0.25].mean()
    assert bottom > 2.5 * top and top < 0.25
    # warm palette by default: red >= green >= blue on average, no rainbow/blue dominance
    rgb = fx.linear_to_srgb(np.array(frames).reshape(-1, 3)).mean(axis=0)
    assert rgb[0] > rgb[1] > rgb[2] and rgb[0] > 0.4
    # on a single emitter it is a warm, visible, flickering point glow
    pt = np.array([[0.5, 0.5, 0.5]])
    pseries = np.array([_srgb_lum(fx.render_effect(_single("fire"), pt, t))[0] for t in np.arange(0.0, 4.0, 0.13)])
    assert pseries.mean() > 0.15 and pseries.std() > 0.01


def test_embers_are_independent_sparse_warm_and_fade_without_popping():
    wall = _wall(41)
    effect = _single("embers", glow=0.0)
    frames = np.array([fx.render_effect(effect, wall, t) for t in np.arange(0.0, 8.0, 0.2)])
    lum = np.array([_srgb_lum(f) for f in frames])
    # dark background with sparse bright particles, not a full-frame wash
    assert (lum < 0.02).mean() > 0.55
    assert lum.max() > 0.45
    # particles are not locked to a regular grid: neighbouring bright spots vary in spacing
    peak_frame = lum[int(np.argmax(lum.max(axis=1)))]
    img = peak_frame.reshape(41, 41)
    cols = np.where(img.max(axis=0) > 0.2)[0]
    assert len(np.unique(cols)) >= 2 and len(np.unique(cols)) < 30
    # multiple independent lifecycles: brightness varies a lot over time across the wall
    tstd = lum.std(axis=0)
    assert tstd.max() > 0.08 and (tstd > 0.01).sum() > 20
    # warm default palette (red > blue) and it moves
    rgb = fx.linear_to_srgb(np.array(frames).reshape(-1, 3)).mean(axis=0)
    assert rgb[0] > rgb[2] * 1.5
    assert np.abs(np.diff(lum, axis=0)).mean() > 0.002
    # a single emitter still glows as a warm flicker rather than going black
    pt = np.array([[0.5, 0.5, 0.5]])
    pseries = np.array([_srgb_lum(fx.render_effect(_single("embers"), pt, t))[0] for t in np.arange(0.0, 12.0, 0.25)])
    assert pseries.mean() > 0.03 and pseries.max() > 0.08
    # no popping: turning the base glow off leaves nothing when amount is 0
    assert fx.render_effect(_single("embers", glow=0.0, amount=0.0), wall, 1.0).max() == 0.0


def test_aurora_curtains_are_vertical_slanted_ribbons_over_dark_sky():
    wall = _wall(49)
    effect = _single("aurora_curtains")
    frames = np.array([fx.render_effect(effect, wall, t) for t in np.arange(0.0, 6.0, 0.15)])
    lum = np.array([_srgb_lum(f) for f in frames])
    img = lum[0].reshape(49, 49)  # row = y (bottom -> top)
    # dark sky negative space at the bottom, bright ribbon band in the middle/upper area
    assert img[:10].mean() < 0.22
    assert img[18:42].mean() > 1.3 * img[:10].mean() + 0.05
    # sharper lower boundary than upper fade: vertical gradient is stronger below the hem than above
    grad = np.abs(np.diff(img, axis=0))
    rows = grad.mean(axis=1)
    assert rows.max() > 0.03
    # vertical ray striations: columns vary (horizontal detail) inside the band
    band = img[22:38]
    assert band.std(axis=1).mean() > 0.02
    # it drifts slowly and smoothly horizontally, no flat horizontal banding
    assert np.abs(np.diff(lum, axis=0)).mean() > 0.0015
    # saturated cyan/green/violet default palette
    srgb = fx.linear_to_srgb(np.array(frames).reshape(-1, 3))
    lit = srgb[srgb.max(axis=1) > 0.2]
    assert (lit.max(axis=1) - lit.min(axis=1)).mean() > 0.35
    # hue variety: green/cyan and violet both appear
    greenish = ((lit[:, 1] > lit[:, 0]) & (lit[:, 1] >= lit[:, 2] * 0.8)).mean()
    violet = ((lit[:, 2] > lit[:, 1]) & (lit[:, 0] > 0.1)).mean()
    assert greenish > 0.15 and violet > 0.15


def test_plasma_is_organic_slow_rich_and_does_not_clip():
    wall = _wall(41)
    effect = _single("plasma")
    frames = np.array([fx.render_effect(effect, wall, t) for t in np.arange(0.0, 4.0, 0.1)])
    lum = np.array([_srgb_lum(f) for f in frames])
    # rich structure at several scales, changing slowly (not static, not fast rainbow cycling)
    assert lum[0].std() > 0.05
    step = np.abs(np.diff(lum, axis=0)).mean()
    assert 0.0005 < step < 0.05
    # no clamped white-out / channel clipping in the default look
    srgb = fx.linear_to_srgb(np.array(frames).reshape(-1, 3))
    assert (srgb.max(axis=1) > 0.99).mean() < 0.02
    # saturated palette-driven colour, not muddy grey
    assert (srgb.max(axis=1) - srgb.min(axis=1)).mean() > 0.25
    # contrast and scale genuinely change the picture
    assert not np.allclose(frames[0], fx.render_effect(_single("plasma", contrast=2.5), wall, 0.0))
    assert not np.allclose(frames[0], fx.render_effect(_single("plasma", scale=3.0), wall, 0.0))
    # default palette is the rich plasma default
    assert fx.GENERATORS["plasma"].palette_default in ("nebula", "aurora")


@pytest.mark.parametrize("name", FLAGSHIP)
def test_flagship_generators_fast_for_thousands_of_pixels(name):
    import time

    coords = np.random.default_rng(3).random((5000, 3))
    effect = _single(name)
    fx.render_effect(effect, coords, 0.0)  # warm caches
    t0 = time.perf_counter()
    for i in range(3):
        out = fx.render_effect(effect, coords, 1.1 + i / 30.0)
        assert out.shape == (5000, 3)
    assert (time.perf_counter() - t0) / 3 < 0.05


# --------------------------------------------------------------------------- curated reference preset pack

REF_PRESET_IDS = (
    "preset-ref-firelight", "preset-ref-thunderstorm", "preset-ref-underwater", "preset-ref-aurora",
    "preset-ref-ambient-flow", "preset-ref-spatial-chase", "preset-ref-embers", "preset-ref-spectrum",
    "preset-ref-bass-impact", "preset-ref-musical-choreography", "preset-ref-organic-plasma",
    "preset-ref-cinematic-ambience",
)


def test_reference_presets_exist_validate_and_are_composed():
    from chromaflow.models import Effect

    by_id = {p["id"]: p for p in fx.preset_effects()}
    assert len(by_id) == len(fx.preset_effects())
    assert set(REF_PRESET_IDS) <= set(by_id)
    for pid in REF_PRESET_IDS:
        p = by_id[pid]
        fx.validate_effect(p)
        Effect.model_validate(p)
        assert p["name"].startswith("Reference: ") and len(p["description"]) > 70, pid
        assert p["loop_duration"] >= 10.0, pid
        assert 2 <= len(p["layers"]) <= 3, pid  # ambient foundation + movement (+ accent)
        assert len({layer["type"] for layer in p["layers"]}) == len(p["layers"]), pid
        assert len({layer["blend_mode"] for layer in p["layers"]}) >= 2, pid
        # every keyframed parameter is numeric and within the loop duration
        for layer in p["layers"]:
            gen = fx.GENERATORS[layer["type"]]
            for pname, kfs in (layer.get("keyframes") or {}).items():
                assert pname in {s["name"] for s in gen.params}, (pid, pname)
                assert all(k["t"] <= p["loop_duration"] for k in kfs), (pid, pname)
        # keyframes wrap smoothly (they are cyclic by construction)
        assert any(layer.get("keyframes") for layer in p["layers"]), pid


@functools.lru_cache(maxsize=1)
def _music_every_1_7_s():
    """14 snapshots 1.7 s apart through the synthetic music (same cadence as the quality suite)."""
    core = AudioAnalysis(44100)
    snaps, pos = [], 0
    for i in range(14 * 76):
        core.process(synth_block("music", pos, 980, 44100, bpm=120.0))
        pos += 980
        if (i + 1) % 76 == 0:
            snaps.append(core.snapshot)
    return tuple(snaps)


def test_reference_presets_light_and_animate_a_wall_panel_without_whiteout():
    g = np.linspace(0.0, 1.0, 21)
    gx, gy = np.meshgrid(g, g)
    wall = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.5)], axis=1)
    by_id = {p["id"]: p for p in fx.preset_effects()}
    for pid in REF_PRESET_IDS:
        p = by_id[pid]
        snaps = _music_every_1_7_s()
        frames = np.array([fx.linear_to_u8(fx.render_effect(p, wall, 0.5 + i * 1.7, audio=snap))
                           for i, snap in enumerate(snaps)], dtype=float) / 255.0
        assert frames.max() > 0.25, pid
        assert (frames.max(axis=2) > 0.05).mean() > 0.02, pid
        # spatially non-flat at some instant and genuinely animating over the sampled loop
        assert frames.max(axis=0).std(axis=1).max() > 0.05, pid
        assert frames.std(axis=0).max() > 0.05, pid
        # no broad white-out/clipping; lit colour stays saturated
        assert (frames.max(axis=2) > 0.99).mean() < 0.06, pid
        # reference presets that carry an audio layer react to audio
        if any(fx.GENERATORS[layer["type"]].audio for layer in p["layers"]):
            assert np.abs(fx.render_effect(p, wall, 3.3, audio=_on_beat())
                          - fx.render_effect(p, wall, 3.3)).mean() > 0.005, pid
