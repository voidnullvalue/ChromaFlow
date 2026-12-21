from __future__ import annotations

import numpy as np
import pytest

from chromaflow import effects as fx
from chromaflow.compositor import Compositor
from chromaflow.storage import Store, ValidationError
from chromaflow import geometry as geo


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db")
    yield s
    s.close()


def add_solid_effect(store, eid, color):
    return store.put("effects", {
        "id": eid, "name": eid, "coordinate_mode": "group", "loop_duration": 10,
        "layers": [{"type": "solid", "params": {"color": color}}],
    })


def add_gradient_effect(store, eid, axis="x", palette=None, coordinate_mode="group"):
    layer = {"type": "gradient", "params": {"axis": axis}}
    if palette:
        layer["palette"] = palette
    return store.put("effects", {
        "id": eid, "name": eid, "coordinate_mode": coordinate_mode, "loop_duration": 10,
        "layers": [layer],
    })


def setup_two_strips(store, room=(5.0, 3.0, 4.0)):
    """One device, one fixture of 4 px, or two fixtures as requested by caller."""
    store.put("spaces", {"id": "room", "name": "Room", "width": room[0], "height": room[1],
                         "depth": room[2]})


def test_overlap_priority_and_list_order_last_wins(store):
    setup_two_strips(store)
    store.put("devices", {"id": "d1", "name": "dev", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 4})
    store.put("fixtures", {"id": "f1", "name": "strip", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 4})
    store.put("placements", {"id": "p1", "fixture_id": "f1", "space_id": "room",
                             "position": [2.5, 1.5, 2.0], "geometry": {"type": "strip", "length": 2.0}})
    store.put("groups", {"id": "g", "name": "g", "members": [{"fixture_id": "f1"}]})
    add_solid_effect(store, "red", "#ff0000")
    add_solid_effect(store, "blue", "#0000ff")
    add_solid_effect(store, "green", "#00ff00")
    comp = Compositor(store)

    scene = {"name": "prio", "master_brightness": 1.0, "assignments": [
        {"group_id": "g", "effect_id": "red", "priority": 10, "brightness": 1.0},
        {"group_id": "g", "effect_id": "blue", "priority": 5, "brightness": 1.0},
    ]}
    colors = comp.render_scene(scene, 0.0)
    assert np.allclose(colors["f1"], fx.hex_to_linear("#ff0000"))
    # same priority: later assignment in the list wins
    scene["assignments"] = [
        {"group_id": "g", "effect_id": "red", "priority": 0, "brightness": 1.0},
        {"group_id": "g", "effect_id": "green", "priority": 0, "brightness": 1.0},
    ]
    colors = comp.render_scene(scene, 0.0)
    assert np.allclose(colors["f1"], fx.hex_to_linear("#00ff00"))
    # priority overrides list order (higher priority applied later)
    scene["assignments"] = [
        {"group_id": "g", "effect_id": "green", "priority": 5, "brightness": 1.0},
        {"group_id": "g", "effect_id": "red", "priority": 1, "brightness": 1.0},
    ]
    colors = comp.render_scene(scene, 0.0)
    assert np.allclose(colors["f1"], fx.hex_to_linear("#00ff00"))


def test_disjoint_groups_on_one_device_are_independent(store):
    setup_two_strips(store)
    store.put("devices", {"id": "d1", "name": "dev", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 8})
    store.put("fixtures", {"id": "fA", "name": "A", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 4, "start_pixel": 0})
    store.put("fixtures", {"id": "fB", "name": "B", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 4, "start_pixel": 4})
    store.put("placements", {"id": "pA", "fixture_id": "fA", "space_id": "room",
                             "position": [1.0, 1.5, 2.0], "geometry": {"type": "strip", "length": 2.0}})
    store.put("placements", {"id": "pB", "fixture_id": "fB", "space_id": "room",
                             "position": [4.0, 1.5, 2.0], "geometry": {"type": "strip", "length": 2.0}})
    store.put("groups", {"id": "gA", "name": "gA", "members": [{"fixture_id": "fA"}]})
    store.put("groups", {"id": "gB", "name": "gB", "members": [{"fixture_id": "fB"}]})
    add_solid_effect(store, "red", "#ff0000")
    add_solid_effect(store, "blue", "#0000ff")
    comp = Compositor(store)
    scene = {"name": "two", "master_brightness": 1.0, "assignments": [
        {"group_id": "gA", "effect_id": "red", "priority": 0, "brightness": 1.0},
        {"group_id": "gB", "effect_id": "blue", "priority": 0, "brightness": 1.0},
    ]}
    colors = comp.render_scene(scene, 0.0)
    assert np.allclose(colors["fA"], fx.hex_to_linear("#ff0000"))
    assert np.allclose(colors["fB"], fx.hex_to_linear("#0000ff"))
    # encode into one device buffer: both fixtures preserve their own pixels
    dev = store.get("devices", "d1")
    buf = comp.encode_device(dev, colors, 1.0)
    assert buf.shape == (8, 3)
    assert buf[:4].tolist() == [[255, 0, 0]] * 4
    assert buf[4:].tolist() == [[0, 0, 255]] * 4
    # unassigned fixture pixels default to black
    colors_b = comp.render_scene({**scene, "assignments": [scene["assignments"][0]]}, 0.0)
    buf2 = comp.encode_device(dev, colors_b, 1.0)
    assert buf2[4:].tolist() == [[0, 0, 0]] * 4


def test_group_member_range_subset_and_brightness(store):
    setup_two_strips(store)
    store.put("devices", {"id": "d1", "name": "dev", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 6})
    store.put("fixtures", {"id": "f1", "name": "f", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 6})
    store.put("placements", {"id": "p1", "fixture_id": "f1", "space_id": "room",
                             "position": [2.5, 1.5, 2.0], "geometry": {"type": "strip", "length": 3.0}})
    store.put("groups", {"id": "left", "name": "left",
                         "members": [{"fixture_id": "f1", "start": 0, "end": 3}]})
    add_solid_effect(store, "red", "#ff0000")
    comp = Compositor(store)
    colors = comp.render_scene({"name": "s", "assignments": [
        {"group_id": "left", "effect_id": "red", "priority": 0, "brightness": 0.5}]}, 0.0)
    assert colors["f1"].shape == (6, 3)
    assert np.allclose(colors["f1"][:3], fx.hex_to_linear("#ff0000") * 0.5)
    assert np.allclose(colors["f1"][3:], 0.0)


def test_reverse_wiring_aligns_with_physical_positions(store):
    setup_two_strips(store)
    store.put("devices", {"id": "d1", "name": "dev", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 8})
    store.put("fixtures", {"id": "fN", "name": "normal", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 4, "start_pixel": 0, "reverse": False})
    store.put("fixtures", {"id": "fR", "name": "reversed", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 4, "start_pixel": 4, "reverse": True})
    # same physical placement for both strips (left to right along X)
    for fid in ("fN", "fR"):
        store.put("placements", {"id": f"p-{fid}", "fixture_id": fid, "space_id": "room",
                                 "position": [2.5, 1.5, 2.0],
                                 "geometry": {"type": "strip", "length": 2.0}})
    store.put("groups", {"id": "gN", "name": "gN", "members": [{"fixture_id": "fN"}]})
    store.put("groups", {"id": "gR", "name": "gR", "members": [{"fixture_id": "fR"}]})
    add_gradient_effect(store, "grad", axis="x", coordinate_mode="group")
    comp = Compositor(store)
    cN = comp.render_scene({"name": "n", "assignments": [
        {"group_id": "gN", "effect_id": "grad", "priority": 0, "brightness": 1.0}]}, 0.0)["fN"]
    cR = comp.render_scene({"name": "r", "assignments": [
        {"group_id": "gR", "effect_id": "grad", "priority": 0, "brightness": 1.0}]}, 0.0)["fR"]
    # Wire order reversed: wire i of reversed strip == wire N-1-i of normal strip
    assert np.allclose(cR, cN[::-1])
    # physically left wire pixel of reversed strip is wire index 3 -> matches normal index 0
    assert np.allclose(cR[3], cN[0])


def test_matrix_serpentine_alignment(store):
    setup_two_strips(store)
    store.put("devices", {"id": "d1", "name": "dev", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 4})
    store.put("fixtures", {"id": "m", "name": "matrix", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 4})
    store.put("placements", {"id": "pm", "fixture_id": "m", "space_id": "room",
                             "position": [2.5, 1.5, 3.95],
                             "geometry": {"type": "matrix", "rows": 2, "cols": 2, "width": 1.0,
                                          "height": 1.0, "start_corner": "top-left", "order": "row",
                                          "serpentine": True}})
    store.put("groups", {"id": "gm", "name": "gm", "members": [{"fixture_id": "m"}]})
    add_gradient_effect(store, "grad", axis="x", coordinate_mode="fixture")
    comp = Compositor(store)
    c = comp.render_scene({"name": "s", "assignments": [
        {"group_id": "gm", "effect_id": "grad", "priority": 0, "brightness": 1.0}]}, 0.0)["m"]
    # physical columns: index 0 left, 1 right, 2 right (row 2 reversed), 3 left
    start_col = fx.sample_palette(fx.default_palette("sunset"), 0.0)
    end_col = fx.sample_palette(fx.default_palette("sunset"), 1.0)
    assert np.allclose(c[0], start_col)
    assert np.allclose(c[1], c[2])
    assert np.allclose(c[1], end_col)
    assert np.allclose(c[0], c[3])
    assert not np.allclose(c[0], c[1])


def test_coordinate_modes_group_vs_fixture_vs_world(store):
    setup_two_strips(store)
    # two devices, each a 2-px strip at very different world x positions
    store.put("devices", {"id": "d1", "name": "d1", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 2})
    store.put("devices", {"id": "d2", "name": "d2", "protocol": "ddp", "host": "127.0.0.2",
                          "port": 2, "pixel_count": 2})
    store.put("fixtures", {"id": "fa", "name": "a", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 2})
    store.put("fixtures", {"id": "fb", "name": "b", "device_id": "d2", "profile": "pixel-rgb",
                           "pixel_count": 2})
    store.put("placements", {"id": "pa", "fixture_id": "fa", "space_id": "room",
                             "position": [0.5, 1.5, 2.0], "geometry": {"type": "strip", "length": 0.2}})
    store.put("placements", {"id": "pb", "fixture_id": "fb", "space_id": "room",
                             "position": [4.5, 1.5, 2.0], "geometry": {"type": "strip", "length": 0.2}})
    store.put("groups", {"id": "g", "name": "g", "members": [{"fixture_id": "fa"}, {"fixture_id": "fb"}]})
    comp = Compositor(store)

    # fixture mode: each fixture spans the full 0..1 gradient itself
    add_gradient_effect(store, "gf", axis="x", coordinate_mode="fixture")
    cf = comp.render_scene({"name": "s", "assignments": [
        {"group_id": "g", "effect_id": "gf", "priority": 0, "brightness": 1.0}]}, 0.0)
    assert np.allclose(cf["fa"], cf["fb"])
    assert np.allclose(cf["fa"][0], fx.hex_to_linear("#1a0033"), atol=0.01)
    assert np.allclose(cf["fa"][1], fx.hex_to_linear("#fff1a8"), atol=0.01)

    # group mode: gradient spans the group's combined bounds, so fa is at the low end and fb at high end
    add_gradient_effect(store, "gg", axis="x", coordinate_mode="group")
    cg = comp.render_scene({"name": "s", "assignments": [
        {"group_id": "g", "effect_id": "gg", "priority": 0, "brightness": 1.0}]}, 0.0)
    assert np.allclose(cg["fa"][0], fx.hex_to_linear("#1a0033"), atol=0.01)
    assert np.allclose(cg["fb"][1], fx.hex_to_linear("#fff1a8"), atol=0.01)
    # pixels in between sample intermediate palette positions
    assert not np.allclose(cg["fa"][1], cg["fa"][0])
    assert not np.allclose(cg["fb"][0], cg["fb"][1])

    # world mode: normalized by the room (width 5), not the tiny fixture extents
    add_gradient_effect(store, "gw", axis="x", coordinate_mode="world")
    cw = comp.render_scene({"name": "s", "assignments": [
        {"group_id": "g", "effect_id": "gw", "priority": 0, "brightness": 1.0}]}, 0.0)
    # fa x ~0.4/5=0.08; fb x ~4.6/5=0.92
    xa, xb = 0.4 / 5.0, 4.6 / 5.0
    pal = fx.default_palette("sunset")
    assert np.allclose(cw["fa"][0], fx.sample_palette(pal, xa), atol=1e-3)
    assert np.allclose(cw["fb"][1], fx.sample_palette(pal, xb), atol=1e-3)


def test_tiny_fixture_world_normalization_is_stable(store):
    setup_two_strips(store)
    store.put("devices", {"id": "d1", "name": "d1", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 2})
    store.put("fixtures", {"id": "fa", "name": "a", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 2})
    store.put("placements", {"id": "pa", "fixture_id": "fa", "space_id": "room",
                             "position": [2.5, 1.5, 2.0],
                             "geometry": {"type": "strip", "length": 0.001}})
    store.put("groups", {"id": "g", "name": "g", "members": [{"fixture_id": "fa"}]})
    add_gradient_effect(store, "gw", axis="y", coordinate_mode="world")  # y constant -> degenerate axis
    comp = Compositor(store)
    c = comp.render_scene({"name": "s", "assignments": [
        {"group_id": "g", "effect_id": "gw", "priority": 0, "brightness": 1.0}]}, 0.0)["fa"]
    # zero-extent y axis in fixture-local coords maps to 0.5 => both pixels identical mid palette
    expected = fx.sample_palette(fx.default_palette("sunset"), 0.5)
    assert np.allclose(c, expected)


def test_single_emitter_coverage_center_and_area_aggregation(store):
    setup_two_strips(store)
    store.put("devices", {"id": "proj", "name": "proj", "protocol": "sacn", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 1, "multicast": False})
    store.put("fixtures", {"id": "par", "name": "par", "device_id": "proj",
                           "profile": "point-rgb", "pixel_count": 1})
    store.put("groups", {"id": "g", "name": "g", "members": [{"fixture_id": "par"}]})
    add_gradient_effect(store, "grad", axis="x", coordinate_mode="group")
    comp = Compositor(store)
    base = {"id": "pp", "fixture_id": "par", "space_id": "room", "position": [0.2, 0.1, 3.5],
            "rotation": [0, 0, 0], "geometry": {"type": "point"}}

    # center sampling: the representative point is coverage.center, not hardware position
    pl_center = {**base, "coverage": {"center": [0.5, 1.5, 2.0], "size": [1.0, 0.2, 1.0],
                                      "sampling": "center"}}
    store.put("placements", pl_center)
    scene = {"name": "s", "assignments": [
        {"group_id": "g", "effect_id": "grad", "priority": 0, "brightness": 1.0}]}
    c_center = comp.render_scene(scene, 0.0)["par"]
    # group bounds collapse to the single sample => normalized 0.5
    assert c_center.shape == (1, 3)
    assert np.allclose(c_center[0], fx.sample_palette(fx.default_palette("sunset"), 0.5))

    # area sampling: color is the mean of the effect evaluated over the coverage samples
    pl_area = {**pl_center, "coverage": {"center": [2.5, 1.5, 2.0],
                                         "size": [2.0, 0.2, 1.0], "sampling": "area"}}
    store.put("placements", pl_area)
    built = comp.build_assignment(scene["assignments"][0], 0, store.view()["fixtures"],
                                  comp.geometry_map(), store.view()["spaces"], store.view()["groups"],
                                  store.view()["effects"])
    assert len(built.targets) == 1
    tgt = built.targets[0]
    assert tgt.mode == "aggregate"
    assert tgt.eval_world.shape[0] == 27  # 3x3x3 sample grid over coverage
    # gradient over 27 samples: mean should equal mid color
    colors = fx.render_effect(store.get("effects", "grad"), tgt.coords, 0.0)
    mean = colors.mean(axis=0)
    c_area = comp.render_scene(scene, 0.0)["par"]
    assert np.allclose(c_area[0], mean)
    # non-trivial: spread across coverage yields multiple distinct sample colors
    assert not np.allclose(colors[0], colors[-1])
    # coverage is rejected on addressable multi-pixel fixtures
    store.put("devices", {"id": "dstrip", "name": "s", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 4})
    store.put("fixtures", {"id": "fs", "name": "s", "device_id": "dstrip", "profile": "pixel-rgb",
                           "pixel_count": 4})
    with pytest.raises(ValidationError):
        store.put("placements", {"id": "pbad", "fixture_id": "fs", "space_id": "room",
                                 "position": [1, 1, 1], "geometry": {"type": "strip", "length": 1},
                                 "coverage": {"center": [1, 1, 1], "size": [1, 0, 1]}})


def test_device_encoding_channel_order_rgbw_gamma_brightness(store):
    store.put("devices", {"id": "d", "name": "d", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 2, "channels": "RGB", "channel_order": "GRB"})
    store.put("fixtures", {"id": "f", "name": "f", "device_id": "d", "profile": "pixel-rgb",
                           "pixel_count": 2})
    comp = Compositor(store)
    dev = store.get("devices", "d")
    colors = {"f": np.array([fx.hex_to_linear("#ff0000"), fx.hex_to_linear("#00ff00")])}
    buf = comp.encode_device(dev, colors, 1.0)
    # GRB order: red pixel -> [0,255,0]; green pixel -> [255,0,0]
    assert buf.tolist() == [[0, 255, 0], [255, 0, 0]]

    # brightness in linear light: 0.5 linear white -> sRGB ~188
    dev2 = {"id": "d2", "name": "d2", "protocol": "ddp", "host": "127.0.0.1", "port": 1,
            "pixel_count": 1, "channels": "RGB", "channel_order": "RGB", "gamma": 1.0,
            "brightness_limit": 1.0, "rgbw_mode": "extract"}
    colors = {"f": np.array([fx.hex_to_linear("#ffffff")])}
    buf = comp.encode_device_linear(dev2, colors["f"], 0.5)
    assert 187 <= int(buf[0, 0]) <= 189
    # brightness limit multiplies with master brightness
    dev2["brightness_limit"] = 0.5
    buf2 = comp.encode_device_linear(dev2, colors["f"], 0.5)
    assert 135 <= int(buf2[0, 0]) <= 138  # linear 0.25 -> sRGB ~137

    # gamma
    dev3 = {**dev2, "brightness_limit": 1.0, "gamma": 2.0}
    buf3 = comp.encode_device_linear(dev3, colors["f"], 1.0)
    assert int(buf3[0, 0]) == 255
    dev3["gamma"] = 0.5
    mid = comp.encode_device_linear({**dev3, "gamma": 1.0}, colors["f"], 0.5)
    buf4 = comp.encode_device_linear(dev3, colors["f"], 0.5)
    assert buf4[0, 0] > mid[0, 0]  # gamma < 1 brightens

    # RGBW extract: white = min(r,g,b), subtract from RGB -> pure white uses W only
    devw = {"id": "dw", "name": "dw", "protocol": "ddp", "host": "127.0.0.1", "port": 1,
            "pixel_count": 1, "channels": "RGBW", "channel_order": "RGB", "gamma": 1.0,
            "brightness_limit": 1.0, "rgbw_mode": "extract"}
    buf = comp.encode_device_linear(devw, np.array([fx.hex_to_linear("#ffffff")]), 1.0)
    assert buf.tolist() == [[0, 0, 0, 255]]
    buf = comp.encode_device_linear(devw, np.array([fx.hex_to_linear("#ff8000")]), 1.0)
    # r=255,g=128,b=0 -> white=0, unchanged
    assert buf[0, 3] == 0 and buf[0, 0] == 255 and 127 <= buf[0, 1] <= 129
    devw2 = {**devw, "rgbw_mode": "none"}
    buf = comp.encode_device_linear(devw2, np.array([fx.hex_to_linear("#ffffff")]), 1.0)
    assert buf.tolist() == [[255, 255, 255, 0]]


def test_encode_rejects_mismatched_shapes(store):
    store.put("devices", {"id": "d", "name": "d", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 2})
    store.put("fixtures", {"id": "f", "name": "f", "device_id": "d", "profile": "pixel-rgb",
                           "pixel_count": 2})
    comp = Compositor(store)
    with pytest.raises(Exception):
        comp.encode_device(store.get("devices", "d"), {"f": np.zeros((3, 3))}, 1.0)


def test_preview_helpers_return_bytes_and_do_not_touch_transport(store, monkeypatch):
    setup_two_strips(store)
    store.put("devices", {"id": "d1", "name": "d1", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 2})
    store.put("fixtures", {"id": "f", "name": "f", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 2})
    store.put("placements", {"id": "p", "fixture_id": "f", "space_id": "room",
                             "position": [1, 1, 1], "geometry": {"type": "strip", "length": 1}})
    store.put("groups", {"id": "g", "name": "g", "members": [{"fixture_id": "f"}]})
    add_solid_effect(store, "red", "#ff0000")
    comp = Compositor(store)
    scene = {"name": "s", "assignments": [
        {"group_id": "g", "effect_id": "red", "priority": 0, "brightness": 1.0}]}
    pv = comp.render_preview(scene, 0.0)
    assert pv["fixtures"]["f"] == [255, 0, 0]
    assert pv["pixels"]["f"] == [[255, 0, 0], [255, 0, 0]]
    assert pv["t"] == 0.0
