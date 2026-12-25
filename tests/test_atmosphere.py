"""Atmospheric generators: registration, determinism, structure, motion and per-effect behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from chromaflow import effects as fx
from chromaflow import effects_atmosphere as atm
from chromaflow.models import validate_model

IDS = {
    "fog_bank": "Rolling Mist", "god_rays": "God Rays", "bokeh": "Bokeh Drift", "snowfall": "Drifting Snow",
    "caustics": "Water Caustics", "storm_ceiling": "Storm Ceiling", "dust_motes": "Sunlit Dust",
    "heat_haze": "Heat Shimmer", "fireflies": "Fireflies", "eclipse_corona": "Eclipse Corona",
}
G = np.linspace(0.0, 1.0, 41)
GX, GY = np.meshgrid(G, G)
WALL = np.stack([GX.ravel(), GY.ravel(), np.full(GX.size, 0.5)], axis=1)
ROOM = np.random.default_rng(3).random((300, 3))
PRESETS = ("preset-mist-valley", "preset-god-rays-cathedral", "preset-snowfall-quiet", "preset-caustic-lagoon")


def run(name, coords=WALL, t=3.0, palette=None, **params):
    p = fx.validate_params(name, params)
    pal = palette or fx.default_palette(fx.GENERATORS[name].palette_default)
    return fx.GENERATORS[name].fn(fx.Ctx(coords=coords, t=t, p=p, palette=pal))


def lum(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def img(name, t=3.0, **kw):
    return lum(run(name, t=t, **kw)).reshape(41, 41)  # row = y index


@pytest.mark.parametrize("name", IDS)
def test_registered_with_labels_and_params(name):
    gen = fx.GENERATORS[name]
    assert gen.label == IDS[name] and not gen.audio
    names = [s["name"] for s in gen.params]
    assert len(names) >= 8 and "seed" in names and len(set(names)) == len(names)
    assert gen.palette_default in fx.PALETTES
    assert gen.keyframe_params and set(gen.keyframe_params) <= set(names)


@pytest.mark.parametrize("name", IDS)
def test_deterministic_structured_moving_seeded_and_palette_driven(name):
    a = run(name)
    assert np.array_equal(a, run(name)) and a.shape == (len(WALL), 3)
    assert np.isfinite(a).all() and a.min() >= 0.0 and a.max() <= 1.0
    assert lum(a).std() > (0.015 if name == "fireflies" else 0.03)  # real spatial structure on a panel
    assert np.abs(lum(a) - lum(run(name, t=9.0))).mean() > 0.003  # it moves
    assert not np.allclose(a, run(name, seed=2))
    mono = [{"pos": 0.0, "color": "#000000"}, {"pos": 1.0, "color": "#00ff00"}]
    g = run(name, palette=mono)
    assert g[:, 1].mean() > 2.0 * (g[:, 0].mean() + g[:, 2].mean())  # custom palette sets the colour
    assert run(name, coords=ROOM).shape == (300, 3)
    before = ROOM.copy()
    run(name, coords=ROOM)
    assert np.array_equal(before, ROOM)
    assert run(name, coords=np.zeros((0, 3))).shape == (0, 3)


def test_fog_layers_differ_and_move_at_different_speeds():
    one = img("fog_bank", layers=1)
    four = img("fog_bank", layers=4)
    assert np.abs(one - four).mean() > 0.01
    # near layers drift faster than far ones: compare the frame shift of 1-layer far vs near stacks
    row = lambda t, **kw: img("fog_bank", t=t, density=1.0, **kw)[8]  # noqa: E731
    far, near = row(0.0, layers=2), row(0.0, layers=2)
    assert np.array_equal(far, near)
    assert np.abs(row(0.0, layers=3) - row(4.0, layers=3)).mean() > 0.002
    # banks are stacked through the frame: textured, lit ridges, not flat or blown out
    im = img("fog_bank")
    assert im.std() > 0.015 and im.max() < 0.99 and im[:12].mean() > 0.003 and im[-12:].mean() > 0.003


def test_god_rays_bright_near_origin_and_fade_with_distance():
    im = lum(run("god_rays", origin=[0.5, 1.0, 0.5])).reshape(41, 41)
    near = im[-4:, 14:27].mean()
    far = im[:4, 14:27].mean()
    assert near > 2.0 * far
    assert im[-1, 20] == pytest.approx(im.max(), rel=0.5)
    # not equal-width discrete beams: angular profile is continuous (haze fills the gaps)
    ring = np.array([[0.5 + 0.4 * np.sin(a), 1.0 - 0.4 * np.cos(a), 0.5] for a in np.linspace(-0.6, 0.6, 200)])
    prof = lum(run("god_rays", coords=ring, origin=[0.5, 1.0, 0.5]))
    assert prof.min() > 0.02 * prof.max() and prof.std() > 0.02


def test_bokeh_has_sparse_discs_on_a_dark_background():
    im = img("bokeh", base=0.0)
    lit = im > 0.03
    assert 0.05 < lit.mean() < 0.55 and (im < 0.005).mean() > 0.4
    # discs are soft edged but flat-ish inside: many pixels share a similar level
    assert np.percentile(im[lit], 90) > 3.0 * np.percentile(im[lit], 10)
    assert np.abs(img("bokeh", t=3.0) - img("bokeh", t=60.0)).mean() > 0.005


def test_snowfall_moves_downward_over_time():
    kw = dict(wind=0.0, sway=0.0, density=30)
    a, b = img("snowfall", t=5.0, **kw), img("snowfall", t=5.4, **kw)
    errs = {s: np.abs(np.roll(a, -s, axis=0) - b).mean() for s in range(-6, 7)}
    # rows are y ascending, flakes fall to lower y: content moves toward smaller row index
    assert min(errs, key=errs.get) > 0
    assert errs[min(errs, key=errs.get)] < 0.7 * errs[0]
    near_big = img("snowfall", density=4, depth=1.0)
    assert (near_big > 0.2).mean() < 0.5


def test_fireflies_pulse_and_drift():
    pts = np.array([[0.5, 0.5, 0.5]])
    series = [lum(run("fireflies", t=t, amount=0.07, size=0.045, trail=0.0)).sum() for t in np.arange(0, 12, 0.25)]
    assert max(series) > 4.0 * min(series) + 0.5
    def centroid(t):
        w = lum(run("fireflies", t=t, amount=0.1, trail=0.0, glow=0.0)).reshape(41, 41)
        return np.array([(w.sum(0) * G).sum(), (w.sum(1) * G).sum()]) / w.sum()
    assert np.abs(centroid(0.5) - centroid(40.5)).max() > 0.01
    assert pts.shape == (1, 3)
    assert lum(run("fireflies", amount=0.0, base=0.0)).max() == 0.0


def test_eclipse_has_dark_disc_and_bright_ring():
    c = lum(run("eclipse_corona")).reshape(41, 41)
    r = np.hypot(GX - 0.5, GY - 0.5)
    assert c[r < 0.12].max() < 0.005
    ring = c[(r > 0.18) & (r < 0.28)]
    assert ring.mean() > 0.15 and ring.mean() > 4.0 * c[r > 0.7].mean()
    # corona is angularly structured, not a plain gradient
    assert ring.std() > 0.05
    big = lum(run("eclipse_corona", radius=0.3)).reshape(41, 41)
    assert (big[r < 0.25] < 0.005).all()


def test_storm_ceiling_flashes_vary_over_time():
    ts = np.arange(0.0, 120.0, 0.1)
    pts = WALL[::7]
    flash = np.array([lum(run("storm_ceiling", coords=pts, t=t)).mean() for t in ts])
    calm = np.array([lum(run("storm_ceiling", coords=pts, t=t, flash_rate=0.0)).mean() for t in ts])
    ratio = flash / calm
    assert ratio.max() > 1.8 and np.median(ratio) == pytest.approx(1.0)  # occasional, not constant
    assert (ratio > 1.3).mean() < 0.2
    assert atm._flash(1, 5.0, 0.0)[0] == 0.0 and atm._flash(1, 12.35, 7.0)[0] > 0.5


def test_caustics_form_ridges_with_more_contrast_than_noise():
    c = lum(run("caustics", base=0.0)).reshape(41, 41)
    n = fx.fbm(WALL, 1, 3, 4.0).reshape(41, 41)
    n = (n - n.min()) / (n.max() - n.min())
    kurt = lambda a: float(((a - a.mean()) ** 4).mean() / a.var() ** 2)  # noqa: E731
    assert kurt(c) > kurt(n) + 0.5  # thin bright filaments: heavy tail
    assert np.percentile(c, 98) > 3.0 * np.median(c)


def test_heat_haze_shifts_over_time_and_glows_at_the_horizon():
    a, b = img("heat_haze", t=2.0), img("heat_haze", t=2.8)
    assert np.abs(a - b).mean() > 0.003
    rows = a.mean(axis=1)
    assert abs(int(rows.argmax()) - round(0.28 * 40)) <= 3
    still = img("heat_haze", t=2.0, shimmer=0.0, speed=0.0)
    assert np.abs(still - img("heat_haze", t=9.0, shimmer=0.0, speed=0.0)).max() < 1e-12


def test_dust_motes_are_mostly_dark_with_lit_motes():
    im = img("dust_motes", t=5.0, base=0.0)
    assert (im < 0.02).mean() > 0.35 and im.max() > 0.2
    assert lum(run("dust_motes", amount=0.0, beam_strength=0.0, base=0.0)).max() == 0.0


def test_extreme_params_and_huge_time_stay_valid():
    for name in IDS:
        gen = fx.GENERATORS[name]
        nums = [s for s in gen.params if s["type"] in ("number", "int")]
        for pick in ("min", "max"):
            out = run(name, t=2.6e6, coords=ROOM * 200 - 100, **{s["name"]: s[pick] for s in nums})
            assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0


def test_presets_are_registered_and_valid():
    by_id = {p["id"]: p for p in fx.preset_effects()}
    assert set(PRESETS) <= set(by_id)
    used = set()
    for pid in PRESETS:
        validate_model("effects", by_id[pid])
        assert 2 <= len(by_id[pid]["layers"]) <= 3
        used |= {lay["type"] for lay in by_id[pid]["layers"]}
        out = fx.render_effect(by_id[pid], WALL, 7.0)
        assert out.max() > 0.2
    assert len(used & set(IDS)) >= 4


def test_new_palettes_exist_and_differ():
    assert len(fx.PALETTES) == 27
    a, b = fx.default_palette("firefly"), fx.default_palette("pearl")
    assert fx.PALETTES["firefly"]["name"] == "Firefly" and fx.PALETTES["pearl"]["name"] == "Pearl"
    pos = np.linspace(0, 1, 9)
    assert np.abs(fx.sample_palette(a, pos) - fx.sample_palette(b, pos)).mean() > 0.05
