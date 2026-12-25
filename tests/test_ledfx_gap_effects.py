"""number / filter / magnitude / multi_bar / bar / bleep: LedFx effect gaps adapted to space."""

from __future__ import annotations

import dataclasses
from types import MappingProxyType

import numpy as np
import pytest

from chromaflow import effects as fx
from chromaflow.audio import BAND_NAMES, SILENT, SPECTRUM_BINS, AudioAnalysis, synth_block
from chromaflow.effects_ledfx import (
    _FONT,
    FONT_CHARS,
    display_text,
    grade_srgb,
    render_text_bitmap,
)
from chromaflow.models import Effect, ValidationError

NEW = ("number", "filter", "magnitude", "multi_bar", "bar", "bleep")
AUDIO_NEW = ("magnitude", "multi_bar", "bar", "bleep")
NEW_PRESETS = ("preset-matrix-clock", "preset-marquee-ticker", "preset-magnitude-glow",
               "preset-keybeat-club", "preset-sunrise-grade")
WHITE = [{"pos": 0.0, "color": "#ffffff"}, {"pos": 1.0, "color": "#ffffff"}]


def _grid(n=8):
    g = (np.arange(n) + 0.37) / n
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)


def _wall(w, h, z=0.5):
    """Pixel-centre coordinates of a w x h front-wall matrix, row 0 at the top (y = 1)."""
    xs, ys = (np.arange(w) + 0.5) / w, 1.0 - (np.arange(h) + 0.5) / h
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], axis=1)


def _one(gtype, palette=None, **params):
    layer = {"type": gtype, "params": params}
    if palette is not False:
        layer["palette"] = palette or WHITE
    return {"loop_duration": 10, "layers": [layer]}


def _music():
    core, out, pos = AudioAnalysis(44100), [], 0
    for _ in range(int(6 * 44100 / 980)):
        out.append(core.process(synth_block("music", pos, 980, 44100, bpm=120.0)))
        pos += 980
    return tuple(out)


@pytest.fixture(scope="module")
def music():
    return _music()


def _snap(**kw):
    bands = kw.pop("bands", None)
    if bands is not None:
        full = {n: 0.0 for n in BAND_NAMES}
        full.update(bands)
        kw["bands"] = MappingProxyType(full)
    return dataclasses.replace(SILENT, active=True, **kw)


def _beat(count, since=0.05, strength=0.9, **kw):
    kw.setdefault("level", 0.5)
    return _snap(beat=True, beat_count=count, since_beat=since, last_beat_at=10.0, beat_strength=strength,
                 bpm=120.0, **kw)


def _lum(a):
    return a.sum(axis=1)


# --------------------------------------------------------------------------- registry / validation


def test_registered_with_descriptions_params_and_keyframes():
    cat = {g["type"]: g for g in fx.generator_catalog()}
    for name in NEW:
        g = cat[name]
        assert len(g["description"]) > 40 and g["palette_default"] in fx.PALETTES
        assert g["audio"] is (name in AUDIO_NEW)
        numeric = {p["name"] for p in g["params"] if p["type"] in ("number", "int")}
        assert g["keyframe_params"] and set(g["keyframe_params"]) <= numeric, name
        for spec in g["params"]:  # defaults satisfy their own bounds
            fx._coerce_param(spec, spec["default"], spec["name"])
    assert {"number", "filter"}.isdisjoint({n for n, g in cat.items() if g["audio"]})


def test_parameter_validation_rejects_bad_values():
    for gtype, bad in (("number", {"height": 9.0}), ("number", {"text": "x" * 100}), ("number", {"text": "a\nb"}),
                       ("number", {"text": 5}), ("number", {"mode": "lunar"}), ("number", {"plane": "yz"}),
                       ("filter", {"gamma": 0.0}), ("filter", {"hue_shift": 400}), ("filter", {"color": "red"}),
                       ("multi_bar", {"bars": 0}), ("multi_bar", {"bars": 99}), ("bar", {"motion": "teleport"}),
                       ("bleep", {"grid": 99}), ("bleep", {"axes": "x"}), ("magnitude", {"bands": 2}),
                       ("bar", {"nope": 1})):
        with pytest.raises(ValidationError):
            fx.validate_params(gtype, bad)
    assert fx.validate_params("number", {})["text"] == "LED"
    with pytest.raises(ValidationError):  # keyframes only on numeric parameters
        fx.validate_effect({"loop_duration": 5, "layers": [{"type": "number", "params": {}, "keyframes": {
            "text": [{"t": 0, "value": 1}]}}]})
    fx.validate_effect({"loop_duration": 5, "layers": [{"type": "filter", "params": {}, "keyframes": {
        "hue_shift": [{"t": 0, "value": -90}, {"t": 4, "value": 90}]}}]})


@pytest.mark.parametrize("name", NEW)
def test_every_new_generator_is_finite_bounded_deterministic_and_handles_empty(name, music):
    coords = _grid(7)
    eff = _one(name, palette=False)
    for audio in (None, SILENT, music[-1], _beat(5)):
        a = fx.render_effect(eff, coords, 3.3, audio=audio)
        assert a.shape == (len(coords), 3) and np.isfinite(a).all() and a.min() >= 0.0 and a.max() <= 1.0
        assert np.array_equal(a, fx.render_effect(eff, coords, 3.3, audio=audio))
    assert fx.render_effect(eff, np.zeros((0, 3)), 1.0).shape == (0, 3)
    # flat panels normalise their missing axes to exactly 0.5 and must still show something
    flat = np.stack([np.linspace(0, 1, 16), np.full(16, 0.5), np.full(16, 0.5)], axis=1)
    assert np.isfinite(fx.render_effect(eff, flat, 1.0, audio=music[-1])).all()


@pytest.mark.parametrize("name", AUDIO_NEW)
def test_audio_generators_have_a_lit_idle_state_that_moves(name):
    coords = _grid(8)
    eff = _one(name, palette=False)
    frames = [fx.render_effect(eff, coords, t) for t in (0.0, 0.37, 0.8, 1.9, 3.1)]
    assert max(f.max() for f in frames) > 0.03, name  # not black with no audio
    assert any(not np.array_equal(frames[0], f) for f in frames[1:]), name  # and not frozen


# --------------------------------------------------------------------------- number


def test_font_is_complete_and_rectangular():
    for ch in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ :.-+/%!?":
        rows = _FONT[ch]
        assert len(rows) == 7 and len({len(r) for r in rows}) == 1, ch
    assert all(c in FONT_CHARS for c in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    zero = render_text_bitmap("0", 0)
    assert zero[0] == ".###." and zero[3] == "#.#.#" and zero[6] == ".###."
    assert render_text_bitmap("1 1", 1)[6].count("#") == 6  # 3 lit cells per base... twice
    assert len({tuple(render_text_bitmap(c, 0)) for c in "0123456789"}) == 10  # distinguishable digits
    assert render_text_bitmap("a", 0) == render_text_bitmap("A", 0)  # lower case is upper-cased
    assert render_text_bitmap("é", 0) == render_text_bitmap("?", 0)  # unknown -> ?


def test_display_text_modes_are_pure_functions_of_time():
    base = {"mode": "text", "text": "hi", "start": 0.0, "count_rate": 1.0, "digits": 3, "blink": False, "seconds": False}
    assert display_text(base, 5.0) == "hi"
    counter = {**base, "mode": "counter", "start": 5.0, "count_rate": 2.0}
    assert display_text(counter, 0.0) == "005" and display_text(counter, 7.0) == "019"
    assert display_text({**counter, "digits": 2}, 50.0) == "05"  # odometer wrap
    assert display_text({**counter, "digits": 0, "count_rate": -3.0}, 4.0) == "-7"
    assert display_text({**base, "mode": "stopwatch", "start": 59.0}, 2.0) == "01:01"
    cd = {**base, "mode": "countdown", "start": 10.0}
    assert display_text(cd, 3.0) == "00:07" and display_text(cd, 99.0) == "00:00"
    clock = {**base, "mode": "clock", "start": 23 * 3600 + 59 * 60 + 58}
    assert display_text(clock, 1.0) == "23:59" and display_text(clock, 3.0) == "00:00"
    assert display_text({**clock, "seconds": True}, 0.0) == "23:59:58"
    blink = {**clock, "blink": True}
    assert display_text(blink, 0.0) == "23:59" and display_text(blink, 1.0) == "23\x0159"  # colon blinks


def test_number_renders_the_bitmap_where_the_pixels_are():
    w, h = 21, 15  # odd sizes: the text centre is a pixel centre, so cell edges fall on pixel edges
    coords = _wall(w, h)
    # one font cell == one matrix pixel when the text is 7 pixels tall and the aspect matches the matrix
    eff = _one("number", text="1", mode="text", plane="xy", height=7 / h, aspect=w / h, fit_width=0.0, softness=0.0,
               spacing=0)
    img = fx.render_effect(eff, coords, 0.0)[:, 0].reshape(h, w) > 0.5
    bmp = np.array([[c == "#" for c in row] for row in render_text_bitmap("1", 0)])
    by, bx = np.nonzero(bmp)
    bmp = bmp[by.min():by.max() + 1, bx.min():bx.max() + 1]  # the glyph's lit bounding box
    ys, xs = np.nonzero(img)
    assert (ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) == bmp.shape
    assert np.array_equal(img[ys.min():ys.max() + 1, xs.min():xs.max() + 1], bmp)  # 1 font cell = 1 pixel
    assert abs((xs.min() + xs.max()) / 2 - (w - 1) / 2) <= 0.5 and abs((ys.min() + ys.max()) / 2 - (h - 1) / 2) <= 0.5
    # mirrored
    mir = fx.render_effect({**eff, "layers": [{**eff["layers"][0], "params": {**eff["layers"][0]["params"],
                                                                                    "reverse": True}}]}, coords, 0.0)
    assert np.array_equal(mir[:, 0].reshape(h, w) > 0.5, img[:, ::-1])


def test_number_scrolls_fits_and_uses_the_chosen_plane():
    coords = _wall(32, 14)
    base = {"text": "HI", "mode": "text", "plane": "xy", "height": 0.5, "aspect": 32 / 14, "softness": 0.0}
    still = fx.render_effect(_one("number", **base, fit_width=0.0, scroll_speed=0.0), coords, 0.0)
    moved = fx.render_effect(_one("number", **base, fit_width=0.0, scroll_speed=6.0), coords, 1.0)
    assert not np.array_equal(still, moved) and moved.max() > 0.5
    period = (11 + 6) / 6.0  # marquee wraps after text width + gap
    again = fx.render_effect(_one("number", **base, fit_width=0.0, scroll_speed=6.0), coords, 1.0 + period)
    assert np.allclose(moved, again, atol=1e-9)
    # long text shrinks to fit when fit_width is on, so the whole string stays on the wall
    fit = fx.render_effect(_one("number", **{**base, "text": "ABCDEFGH"}, fit_width=0.95), coords, 0.0)[:, 0] > 0.5
    cols = np.nonzero(fit.reshape(14, 32).any(axis=0))[0]
    assert cols.min() >= 0 and cols.max() <= 31 and cols.max() - cols.min() > 16
    # floor plane reads x/z, side wall z/y: same text lights different pixels
    cube = _grid(10)
    eight = {**base, "text": "8", "fit_width": 0.0, "height": 0.8}
    xy = fx.render_effect(_one("number", **eight), cube, 0.0)
    xz = fx.render_effect(_one("number", **{**eight, "plane": "xz"}), cube, 0.0)
    assert xy.max() > 0.5 and xz.max() > 0.5 and not np.array_equal(xy, xz)
    assert np.allclose(xy.reshape(10, 10, 10, 3)[:, :, 0], xy.reshape(10, 10, 10, 3)[:, :, 5])  # constant in z


def test_number_palette_runs_along_the_text():
    coords = _wall(40, 10)
    pal = [{"pos": 0.0, "color": "#ff0000"}, {"pos": 1.0, "color": "#0000ff"}]
    eff = _one("number", palette=pal, text="HHHH", height=0.6, aspect=4.0, fit_width=0.9, softness=0.0,
               palette_span=1.0)
    img = fx.render_effect(eff, coords, 0.0).reshape(10, 40, 3)
    lit = img.sum(axis=2) > 0.1
    cols = np.nonzero(lit.any(axis=0))[0]
    left, right = img[:, cols.min():cols.min() + 3][lit[:, cols.min():cols.min() + 3]], \
        img[:, cols.max() - 2:cols.max() + 1][lit[:, cols.max() - 2:cols.max() + 1]]
    assert left[:, 0].mean() > left[:, 2].mean() and right[:, 2].mean() > right[:, 0].mean()


def test_number_clock_changes_each_second_and_counter_counts():
    coords = _wall(24, 10)
    clock = _one("number", mode="clock", start=0.0, aspect=2.4, height=0.8, softness=0.0, blink=False, seconds=True)
    a, b = fx.render_effect(clock, coords, 0.2), fx.render_effect(clock, coords, 1.2)
    assert not np.array_equal(a, b) and np.array_equal(a, fx.render_effect(clock, coords, 0.9))  # same second
    counter = _one("number", mode="counter", start=0.0, count_rate=1.0, digits=2, aspect=2.4, height=0.8, softness=0.0)
    seen = {fx.render_effect(counter, coords, t).tobytes() for t in range(12)}
    assert len(seen) == 12


# --------------------------------------------------------------------------- filter


def _flat(color, **params):
    return _one("filter", palette=False, source="solid", color=color, **params)


def test_filter_identity_and_grades():
    coords = _grid(3)
    ident = fx.render_effect(_flat("#c06020"), coords, 0.0)
    assert np.allclose(ident, fx.hex_to_linear("#c06020"), atol=1e-4)
    red = fx.hex_to_linear("#ff0000")
    green = fx.render_effect(_flat("#ff0000", hue_shift=120.0), coords, 0.0)[0]
    assert green[1] > 0.95 and green[0] < 0.02 and green[2] < 0.02
    assert np.allclose(fx.render_effect(_flat("#ff0000", hue_shift=360.0 - 360.0), coords, 0.0)[0], red, atol=1e-4)
    grey = fx.render_effect(_flat("#ff8040", saturation=0.0), coords, 0.0)[0]
    assert np.ptp(grey) < 1e-6
    assert fx.render_effect(_flat("#ff8040", brightness=0.0), coords, 0.0).max() == 0.0
    assert np.allclose(fx.render_effect(_flat("#ff0000", invert=True), coords, 0.0)[0], [0.0, 1.0, 1.0], atol=1e-4)
    dim = fx.render_effect(_flat("#808080", brightness=0.5), coords, 0.0)[0, 0]
    assert 0.0 < dim < fx.hex_to_linear("#808080")[0]
    hi = fx.render_effect(_flat("#a0a0a0", contrast=2.5), coords, 0.0)[0, 0]
    lo = fx.render_effect(_flat("#a0a0a0", contrast=0.4), coords, 0.0)[0, 0]
    assert hi > fx.hex_to_linear("#a0a0a0")[0] > lo
    tinted = fx.render_effect(_flat("#ffffff", tint="#ff0000", tint_amount=1.0), coords, 0.0)[0]
    assert tinted[0] > 0.95 and tinted[1] < 0.02
    poster = fx.render_effect(_one("filter", palette=[{"pos": 0, "color": "#000000"}, {"pos": 1, "color": "#ffffff"}],
                                   axis="x", posterize=3, palette_span=1.0), np.linspace(0, 1, 60)[:, None]
                              * np.array([[1.0, 0.0, 0.0]]), 0.0)
    assert len({round(float(v), 4) for v in poster[:, 0]}) == 3


def test_filter_hue_rotation_over_time_palette_sweep_and_layer_use():
    coords = np.linspace(0, 1, 9)[:, None] * np.array([[1.0, 0.0, 0.0]])
    spin = _flat("#ff0000", hue_speed=60.0)
    a, b = fx.render_effect(spin, coords, 0.0)[0], fx.render_effect(spin, coords, 2.0)[0]  # +120 degrees
    assert a[0] > 0.95 and b[1] > 0.95
    sweep = fx.render_effect(_one("filter", palette=[{"pos": 0, "color": "#ff0000"}, {"pos": 1, "color": "#0000ff"}],
                                  axis="x", palette_span=1.0), coords, 0.0)
    assert sweep[0, 0] > 0.9 and sweep[-1, 2] > 0.9
    cyc = _one("filter", axis="none", palette_cycle_seconds=10.0, palette=fx.default_palette("rainbow"))
    assert not np.array_equal(fx.render_effect(cyc, coords, 0.0), fx.render_effect(cyc, coords, 2.5))
    # keyframes animate the grade like any parameter
    kf = {"loop_duration": 10, "layers": [{"type": "filter", "params": {"source": "solid", "color": "#ff0000"},
                                            "keyframes": {"hue_shift": [{"t": 0, "value": 0}, {"t": 5, "value": 120},
                                                                        {"t": 10, "value": 0}]}}]}
    assert fx.render_effect(kf, coords, 5.0)[0, 1] > 0.95 and fx.render_effect(kf, coords, 0.0)[0, 0] > 0.95
    px = np.array([[1.0, 0.5, 0.25]])
    assert np.allclose(grade_srgb(px, fx.validate_params("filter", {}), 0.0), px)


# --------------------------------------------------------------------------- magnitude


def _spectrum(peak_bins, width=3):
    s = np.zeros(SPECTRUM_BINS)
    for b in peak_bins:
        s[max(0, b - width): b + width + 1] = 0.9
    return s


def test_magnitude_follows_the_spectrum_along_the_axis_and_is_not_bars():
    n = 33
    line = np.stack([np.linspace(0, 1, n), np.full(n, 0.5), np.full(n, 0.5)], axis=1)
    eff = _one("magnitude", axis="x", floor=0.0, base=0.0, ghost=0.0, fade_axis="none")
    low = _snap(spectrum=_spectrum([6]))
    high = _snap(spectrum=_spectrum([56]))
    a, b = _lum(fx.render_effect(eff, line, 0.0, audio=low)), _lum(fx.render_effect(eff, line, 0.0, audio=high))
    assert a[:8].mean() > 4 * a[-8:].mean() and b[-8:].mean() > 4 * b[:8].mean()
    # every pixel of the cross-section shows the same magnitude (a heat strip), unlike spectrum_bars
    cube = _grid(8).reshape(8, 8, 8, 3)
    mag = fx.render_effect(eff, cube.reshape(-1, 3), 0.0, audio=low).reshape(8, 8, 8, 3)
    assert np.allclose(mag[:, 0], mag[:, 7]) and np.allclose(mag[:, :, 0], mag[:, :, 7])
    bars = fx.render_effect(_one("spectrum_bars", axis="x", up="y", base=0.0), cube.reshape(-1, 3), 0.0,
                            audio=low).reshape(8, 8, 8, 3)
    assert not np.allclose(bars[:, 0], bars[:, 7])
    mirrored = _lum(fx.render_effect({**eff, "layers": [{**eff["layers"][0], "params": {
        **eff["layers"][0]["params"], "mirror": True}}]}, line, 0.0, audio=low))
    assert mirrored[n // 2 - 3: n // 2 + 3].mean() > 3 * mirrored[:6].mean()


def test_magnitude_gate_ghost_depth_fade_and_color_mode():
    n = 21
    line = np.stack([np.linspace(0, 1, n), np.full(n, 0.5), np.full(n, 0.5)], axis=1)
    quiet = _snap(spectrum=np.full(SPECTRUM_BINS, 0.04))
    open_gate = fx.render_effect(_one("magnitude", floor=0.0, base=0.0, ghost=0.0), line, 0.0, audio=quiet)
    gated = fx.render_effect(_one("magnitude", floor=0.3, base=0.0, ghost=0.0), line, 0.0, audio=quiet)
    assert gated.max() < open_gate.max() * 0.2
    hist = np.zeros((36, SPECTRUM_BINS))
    hist[10, :] = 0.9  # a loud moment 10 rows ago
    ghostly = _snap(history=hist)
    shown = fx.render_effect(_one("magnitude", base=0.0, ghost=1.0, hold_s=1.5), line, 0.0, audio=ghostly)
    hidden = fx.render_effect(_one("magnitude", base=0.0, ghost=1.0, hold_s=0.3), line, 0.0, audio=ghostly)
    assert shown.max() > 0.2 and hidden.max() < 0.01
    cube = _grid(8)
    loud = _snap(spectrum=np.full(SPECTRUM_BINS, 0.8))
    faded = fx.render_effect(_one("magnitude", base=0.0, fade_axis="y", fade_origin=0.0, depth_fade=1.0), cube, 0.0,
                             audio=loud)
    low_y, high_y = _lum(faded)[cube[:, 1] < 0.2].mean(), _lum(faded)[cube[:, 1] > 0.8].mean()
    assert low_y > 2 * high_y


# --------------------------------------------------------------------------- multi_bar


def test_multi_bar_bars_follow_their_bands_and_fill_upwards():
    cube = _grid(10)
    eff = _one("multi_bar", palette=False, bars=5, source_mode="bands", gap=0.0, track=0.0, cap=False,
               beat_flash=0.0, reactivity=1.0, punch=1.0, axis="x", up="y", softness=0.05)
    audio = _snap(bands={"bass": 0.9, "low_mid": 0.05, "mid": 0.5, "high_mid": 0.05, "treble": 0.9})
    img = _lum(fx.render_effect(eff, cube, 0.0, audio=audio)).reshape(10, 10, 10)  # [x, y, z]
    height = (img[:, :, 0] > 0.1).sum(axis=1)  # lit rows per x column
    first, second, middle, fifth = height[0], height[2], height[4], height[9]
    assert first >= 8 and fifth >= 8 and second <= 2 and 3 <= middle <= 7
    # lit cells are contiguous from the bottom of each bar
    col = img[0, :, 0] > 0.1
    assert col[:first].all() and not col[first:].any()
    # radial layout: sectors around the origin fill outward
    rad = _one("multi_bar", palette=False, layout="radial", plane="xz", bars=4, source_mode="bands", track=0.0,
               cap=False, beat_flash=0.0, radius=0.7)
    out = fx.render_effect(rad, cube, 0.0, audio=_snap(bands={"bass": 0.9, "treble": 0.9}))
    centre = np.linalg.norm(cube[:, [0, 2]] - 0.5, axis=1)
    assert _lum(out)[centre < 0.2].mean() > _lum(out)[centre > 0.6].mean()


def test_multi_bar_segments_caps_modes_and_idle():
    line = np.stack([np.full(40, 0.1), np.linspace(0, 1, 40), np.full(40, 0.5)], axis=1)
    audio = _snap(bands={"bass": 0.8, "low_mid": 0.8, "mid": 0.8, "high_mid": 0.8, "treble": 0.8})
    seg = fx.render_effect(_one("multi_bar", bars=1, segments=8, segment_gap=0.4, track=0.0, cap=False,
                                beat_flash=0.0, punch=1.0, reactivity=1.0), line, 0.0, audio=audio)
    lit = _lum(seg) > 0.05
    transitions = np.count_nonzero(lit[1:] != lit[:-1])
    assert transitions >= 8  # discrete LED segments with dark gaps
    assert fx.render_effect(_one("multi_bar", source_mode="spectrum", bars=8), line, 0.0, audio=audio).max() > 0
    stereo = _snap(left=0.9, right=0.05, level=0.4)
    st = fx.render_effect(_one("multi_bar", palette=False, source_mode="stereo", bars=3, gap=0.0, track=0.0, cap=False,
                               beat_flash=0.0, axis="x", up="y"), _grid(9), 0.0, audio=stereo)
    cols = _lum(st).reshape(9, 9, 9)[:, :, 0].sum(axis=1)
    assert cols[:3].mean() > 2 * cols[-3:].mean()
    # idle: bars bob without audio, so a silent room still shows something; real silence (active) stays dark
    cube = _grid(8)
    idle = [fx.render_effect(_one("multi_bar", track=0.0), cube, t) for t in (0.0, 2.0)]
    assert idle[0].max() > 0.05 and not np.array_equal(idle[0], idle[1])
    assert fx.render_effect(_one("multi_bar", track=0.0, cap=False), cube, 0.0, audio=_snap()).max() == 0.0
    # the beat flash lifts the bars
    quiet = _snap(bands={"bass": 0.3})
    flash = dataclasses.replace(quiet, beat=True, beat_strength=1.0, since_beat=0.0, last_beat_at=1.0, beat_count=3)
    p = {"bars": 5, "beat_flash": 0.5, "track": 0.0, "cap": False}
    assert fx.render_effect(_one("multi_bar", **p), cube, 0.0, audio=flash).sum() > \
        fx.render_effect(_one("multi_bar", **p), cube, 0.0, audio=quiet).sum()


# --------------------------------------------------------------------------- bar


def _bar_centre(effect, count, coords, **audio_kw):
    img = _lum(fx.render_effect(effect, coords, 0.0, audio=_beat(count, **audio_kw)))
    return float((img * coords[:, 0]).sum() / img.sum())


def test_bar_hops_on_every_beat_and_ping_pongs():
    line = np.stack([np.linspace(0, 1, 101), np.full(101, 0.5), np.full(101, 0.5)], axis=1)
    eff = _one("bar", axis="x", motion="step", step=0.2, pingpong=False, size=0.06, size_from_level=0.0,
               base=0.0, softness=0.2, hold=1.0)
    centres = [_bar_centre(eff, c, line) for c in (1, 2, 3, 4)]
    assert centres == pytest.approx([0.2, 0.4, 0.6, 0.8], abs=0.02)
    ping = _one("bar", axis="x", motion="step", step=0.4, pingpong=True, size=0.06, size_from_level=0.0, base=0.0,
                hold=1.0, softness=0.2)
    seen = [_bar_centre(ping, c, line) for c in range(1, 8)]
    assert all(0.0 <= s <= 1.0 for s in seen) and seen[3] < seen[1]  # reversed after hitting the end
    assert seen[3] == pytest.approx(0.4, abs=0.03)
    rnd = _one("bar", axis="x", motion="random", size=0.06, size_from_level=0.0, base=0.0, hold=1.0, seed=3)
    assert len({round(_bar_centre(rnd, c, line), 2) for c in range(1, 9)}) >= 5
    assert _bar_centre(_one("bar", axis="x", motion="step", step=0.2, pingpong=False, reverse=True, size=0.06,
                            size_from_level=0.0, base=0.0, hold=1.0, softness=0.2), 1, line) == pytest.approx(0.8, abs=0.02)


def test_bar_glides_flashes_widens_and_idles():
    line = np.stack([np.linspace(0, 1, 101), np.full(101, 0.5), np.full(101, 0.5)], axis=1)
    glide = _one("bar", axis="x", motion="glide", step=0.4, pingpong=False, size=0.06, size_from_level=0.0, base=0.0,
                 hold=1.0, glide_s=0.2, softness=0.2)
    start = _bar_centre(glide, 2, line, since=0.0)
    mid = _bar_centre(glide, 2, line, since=0.1)
    end = _bar_centre(glide, 2, line, since=0.5)
    assert start == pytest.approx(0.4, abs=0.03)  # begins where the previous beat left it
    assert end == pytest.approx(0.8, abs=0.03) and start < mid < end
    wide = _one("bar", axis="x", size=0.1, size_from_level=1.0, base=0.0, hold=1.0)
    narrow_audio, wide_audio = _beat(1, level=0.0), _beat(1, level=1.0)
    n = (_lum(fx.render_effect(wide, line, 0.0, audio=narrow_audio)) > 0.02).sum()
    w = (_lum(fx.render_effect(wide, line, 0.0, audio=wide_audio)) > 0.02).sum()
    assert w > n
    pulse = _one("bar", axis="x", hold=0.0, flash=1.0, decay=0.2, base=0.0)
    fresh = fx.render_effect(pulse, line, 0.0, audio=_beat(2, since=0.0)).max()
    stale = fx.render_effect(pulse, line, 0.0, audio=_beat(2, since=1.0)).max()
    assert fresh > 5 * stale
    # shell shape is radial
    cube = _grid(10)
    shell = _lum(fx.render_effect(_one("bar", shape="ring", radius=0.7, step=0.2, pingpong=False, size=0.1,
                                       size_from_level=0.0, hold=1.0, base=0.0, softness=0.2), cube, 0.0,
                                   audio=_beat(2, since=0.0)))
    dist = np.linalg.norm(cube - 0.5, axis=1)
    lit = shell > 0.3
    assert lit.any() and abs(dist[lit].mean() - 0.4 * 0.7) < 0.05  # a shell at 40 % of the 0.7 reach
    # idle metronome hops without audio; idle_bpm=0 keeps the bar still
    still = _one("bar", idle_bpm=0.0, base=0.0)
    assert np.array_equal(fx.render_effect(still, line, 0.0), fx.render_effect(still, line, 3.0))
    assert not np.array_equal(fx.render_effect(_one("bar", idle_bpm=120.0), line, 0.0),
                              fx.render_effect(_one("bar", idle_bpm=120.0), line, 0.5))


# --------------------------------------------------------------------------- bleep


def test_bleep_lights_grid_cells_that_change_per_beat():
    coords = _wall(24, 24)
    eff = _one("bleep", shape="cell", axes="xy", grid=6, pings=1, echo=0, decay=0.3, base=0.0, seed=2)
    cells = []
    for count in range(1, 9):
        img = _lum(fx.render_effect(eff, coords, 0.0, audio=_beat(count, since=0.0))).reshape(24, 24) > 0.05
        ys, xs = np.nonzero(img)
        assert 0 < img.sum() <= 16 * 4 * 1.01  # exactly one 4x4 cell of the 6x6 grid
        assert np.ptp(ys) <= 3 and np.ptp(xs) <= 3 and ys.min() % 4 == 0 and xs.min() % 4 == 0  # snapped to the grid
        cells.append((ys.min(), xs.min()))
    assert len(set(cells)) >= 4
    # same beat -> same cell; it fades as the beat ages
    a = fx.render_effect(eff, coords, 0.0, audio=_beat(3, since=0.0))
    assert np.array_equal(a, fx.render_effect(eff, coords, 9.0, audio=_beat(3, since=0.0)))
    assert fx.render_effect(eff, coords, 0.0, audio=_beat(3, since=1.5)).max() < a.max() * 0.05


def test_bleep_echoes_shapes_planes_and_sync():
    coords = _wall(24, 24)
    base = {"shape": "cell", "axes": "xy", "grid": 6, "pings": 1, "decay": 1.0, "base": 0.0, "seed": 4}
    none = fx.render_effect(_one("bleep", **base, echo=0), coords, 0.0, audio=_beat(6, since=0.1))
    echoed = fx.render_effect(_one("bleep", **base, echo=3), coords, 0.0, audio=_beat(6, since=0.1))
    assert (echoed.sum(axis=1) > 0.02).sum() > (none.sum(axis=1) > 0.02).sum()  # earlier beats still visible
    dot = fx.render_effect(_one("bleep", **{**base, "shape": "dot", "grid": 0}, echo=0, size=0.08), coords, 0.0,
                           audio=_beat(2, since=0.0))
    assert dot.max() > 0.5 and (dot.sum(axis=1) > 0.02).sum() < 150
    ring = _one("bleep", **{**base, "shape": "ring", "grid": 0}, echo=0, size=0.04, spread=1.0)
    young, older = (fx.render_effect(ring, coords, 0.0, audio=_beat(2, since=s)) for s in (0.05, 0.35))
    assert young.max() > 0.2 and not np.array_equal(young, older)
    # xy keeps pings on the wall regardless of depth; a flat wall at z=0.5 still lights
    for z in (0.0, 0.5, 1.0):
        assert fx.render_effect(_one("bleep", **base, echo=0), _wall(24, 24, z), 0.0,
                                audio=_beat(5, since=0.0)).max() > 0.3
    full = _grid(8)
    volume = fx.render_effect(_one("bleep", **{**base, "axes": "xyz"}, echo=0), full, 0.0, audio=_beat(5, since=0.0))
    assert (volume.sum(axis=1) > 0.05).sum() < len(full) * 0.1  # one cell of a 3-D grid
    # sync=time ignores the audio; sync=beat free-runs when no beat was ever seen
    t = _one("bleep", **base, echo=0, sync="time", idle_bpm=120.0)
    assert np.array_equal(fx.render_effect(t, coords, 0.3, audio=_beat(9)), fx.render_effect(t, coords, 0.3))
    free = _one("bleep", **base, echo=0, sync="beat", idle_bpm=120.0)
    assert fx.render_effect(free, coords, 0.3).max() > 0.2
    assert not np.array_equal(fx.render_effect(free, coords, 0.1), fx.render_effect(free, coords, 0.8))
    assert fx.render_effect(_one("bleep", **base, echo=0, idle_bpm=0.0), coords, 0.3).max() == 0.0


def test_bleep_is_not_onset_sparks():
    coords = _wall(24, 24)
    audio = _beat(4, since=0.2)
    b = fx.render_effect(_one("bleep", shape="cell", axes="xy", grid=6, pings=2, echo=0, base=0.0), coords, 0.0, audio=audio)
    s = fx.render_effect(_one("onset_sparks", base=0.0, flash=0.0), coords, 0.0, audio=audio)
    assert not np.allclose(b, s)


# --------------------------------------------------------------------------- real audio + presets


def test_new_audio_generators_react_to_real_analysis(music):
    coords = _grid(8)
    for name in AUDIO_NEW:
        eff = _one(name, palette=False)
        idle = fx.render_effect(eff, coords, 4.0)
        frames = [fx.render_effect(eff, coords, 4.0, audio=s) for s in music[-60::6]]
        assert any(not np.array_equal(idle, f) for f in frames), name
        assert len({f.tobytes() for f in frames}) > 1, name


def test_new_presets_exist_validate_and_showcase_the_new_generators():
    presets = {p["id"]: p for p in fx.preset_effects()}
    assert set(NEW_PRESETS) <= set(presets) and len(NEW_PRESETS) >= 3
    used = set()
    coords = _grid(8)
    for pid in NEW_PRESETS:
        p = presets[pid]
        Effect.model_validate(p)
        fx.validate_effect(p)
        used |= {layer["type"] for layer in p["layers"]}
        frames = [fx.render_effect(p, coords, t) for t in (0.5, 3.1, 7.7, 21.0, 33.3)]
        assert max(f.max() for f in frames) > 0.05 and max(f.std() for f in frames) > 0.005, pid
        assert np.array_equal(frames[1], fx.render_effect(p, coords, 3.1))
    assert set(NEW) <= used  # every new generator is showcased
    audio_presets = [pid for pid in NEW_PRESETS if any(fx.GENERATORS[layer["type"]].audio for layer in presets[pid]["layers"])]
    assert len(audio_presets) >= 2


def test_new_generators_are_listed_by_the_api_catalog(tmp_path):
    from fastapi.testclient import TestClient

    from chromaflow.api import create_app
    from chromaflow.engine import Engine
    from chromaflow.storage import Store

    store = Store(tmp_path / "c.db")
    try:
        app = create_app(store=store, engine=Engine(store, send_enabled=False), start_loop=False, start_mqtt=False)
        with TestClient(app) as c:
            cat = {g["type"]: g for g in c.get("/api/catalog").json()["generators"]}
            assert set(NEW) <= set(cat) and cat["number"]["params"][1]["type"] == "text"
            ids = {e["id"] for e in c.get("/api/effects").json()}
            assert set(NEW_PRESETS) <= ids
            eff = next(p for p in fx.preset_effects() if p["id"] == "preset-matrix-clock")
            r = c.post("/api/preview/effect", json={"effect": eff, "t": 2.0})
            assert r.status_code == 200 and r.json()["transmits"] is False
    finally:
        store.close()
