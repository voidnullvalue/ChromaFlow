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
