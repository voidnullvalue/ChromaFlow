from __future__ import annotations

import numpy as np
import pytest

from chromaflow import effects as fx
from chromaflow.models import ValidationError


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
    # Linear-light interpolation: linear value 0.5, sRGB-encoded ~0.735
    assert np.allclose(mid, [0.5, 0.5, 0.5])
    assert np.allclose(fx.linear_to_srgb(mid), [0.7353569] * 3, atol=1e-5)
    # clamped outside range
    assert np.allclose(fx.sample_palette(pal, 2.0), [1, 1, 1])
    # unsorted stops handled
    c = fx.sample_palette([{"pos": 1.0, "color": "#ffffff"}, {"pos": 0.0, "color": "#000000"}], 0.25)
    assert np.allclose(c, [0.25, 0.25, 0.25])


def test_hsv_cycle_primary_colors_and_linear_roundtrip():
    effect = {"loop_duration": 10, "layers": [
        {"type": "hsv_cycle", "params": {"hue_start": 0.0, "hue_speed": 0.0, "hue_span": 0.0,
                                         "axis": "none", "saturation": 1.0, "value": 1.0}}]}
    coords = _norm(3)
    red = fx.render_effect(effect, coords, 0.0)
    assert np.allclose(fx.linear_to_srgb(red[0]), [1, 0, 0], atol=1e-6)
    effect["layers"][0]["params"]["hue_start"] = 1 / 3
    green = fx.render_effect(effect, coords, 0.0)
    assert np.allclose(fx.linear_to_srgb(green[0]), [0, 1, 0], atol=1e-6)
    effect["layers"][0]["params"]["hue_start"] = 2 / 3
    blue = fx.render_effect(effect, coords, 0.0)
    assert np.allclose(fx.linear_to_srgb(blue[0]), [0, 0, 1], atol=1e-6)
    effect["layers"][0]["params"]["hue_start"] = 0.0
    effect["layers"][0]["params"]["hue_speed"] = 0.1
    later = fx.render_effect(effect, coords, 1.0)
    assert not np.allclose(later[0], red[0])
    assert np.allclose(fx.linear_to_srgb(later[0]), fx.hex_to_srgb("#ff9900"), atol=0.02)


def test_solid_color_hex_roundtrip():
    effect = {"loop_duration": 10, "layers": [{"type": "solid", "params": {"color": "#ff8000"}}]}
    out = fx.render_effect(effect, _norm(2), 0.0)
    assert out.shape == (2, 3)
    assert np.allclose(fx.linear_to_srgb(out[0]), fx.hex_to_srgb("#ff8000"), atol=1e-5)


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
    assert np.allclose(t2, 1.0)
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

    assert np.allclose(render("normal", 1.0), lin_blue)
    assert np.allclose(render("normal", 0.5), (lin_red + lin_blue) / 2)
    assert np.allclose(render("add", 1.0), np.clip(lin_red + lin_blue, 0, 1))
    assert np.allclose(render("multiply", 1.0), lin_red * lin_blue)
    assert np.allclose(render("screen", 1.0), 1 - (1 - lin_red) * (1 - lin_blue))
    assert np.allclose(render("mix", 1.0), (lin_red + lin_blue) / 2)
    # opacity 0 leaves base unchanged, and clipping applies for add
    assert np.allclose(render("add", 0.0), lin_red)
    assert np.allclose(render("add", 1.0), fx.hex_to_linear("#ff00ff"))


def test_disabled_layer_is_skipped():
    effect = {"loop_duration": 10, "layers": [
        {"type": "solid", "params": {"color": "#00ff00"}},
        {"type": "solid", "params": {"color": "#ff0000"}, "enabled": False},
    ]}
    out = fx.render_effect(effect, _norm(1), 0.0)
    assert np.allclose(out, fx.hex_to_linear("#00ff00"))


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
    assert t0[0, 0] == pytest.approx(1.0)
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
        assert np.allclose(out[0], fx.hex_to_linear(stops[0]["color"]))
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

    assert np.allclose(render("lighten"), np.maximum(base, top))
    assert np.allclose(render("darken"), np.minimum(base, top))
    assert np.allclose(render("difference"), np.abs(base - top))
    assert np.allclose(render("overlay"), fx._blend(base[None], top[None], "overlay", 1.0)[0])
    assert np.allclose(render("soft_light", 0.5), fx._blend(base[None], top[None], "soft_light", 0.5)[0])
    # existing modes are untouched
    assert np.allclose(render("normal"), top)
    assert np.allclose(render("add"), np.clip(base + top, 0, 1))
    assert np.allclose(render("multiply"), base * top)
    assert np.allclose(render("screen"), 1 - (1 - base) * (1 - top))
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
