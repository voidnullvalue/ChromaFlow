from __future__ import annotations

import numpy as np
import pytest

from chromaflow import effects as fx
from chromaflow.compositor import Compositor
from chromaflow.storage import Store, ValidationError


def compressed(color):
    """Expected rendered color after the hue-preserving highlight shoulder."""
    return fx.compress_highlights(np.asarray(color, dtype=float))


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
    assert np.allclose(colors["f1"], compressed(fx.hex_to_linear("#ff0000")))
    # same priority: later assignment in the list wins
    scene["assignments"] = [
        {"group_id": "g", "effect_id": "red", "priority": 0, "brightness": 1.0},
        {"group_id": "g", "effect_id": "green", "priority": 0, "brightness": 1.0},
    ]
    colors = comp.render_scene(scene, 0.0)
    assert np.allclose(colors["f1"], compressed(fx.hex_to_linear("#00ff00")))
    # priority overrides list order (higher priority applied later)
    scene["assignments"] = [
        {"group_id": "g", "effect_id": "green", "priority": 5, "brightness": 1.0},
        {"group_id": "g", "effect_id": "red", "priority": 1, "brightness": 1.0},
    ]
    colors = comp.render_scene(scene, 0.0)
    assert np.allclose(colors["f1"], compressed(fx.hex_to_linear("#00ff00")))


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
    assert np.allclose(colors["fA"], compressed(fx.hex_to_linear("#ff0000")))
    assert np.allclose(colors["fB"], compressed(fx.hex_to_linear("#0000ff")))
    # encode into one device buffer: both fixtures preserve their own pixels
    dev = store.get("devices", "d1")
    buf = comp.encode_device(dev, colors, 1.0)
    assert buf.shape == (8, 3)
    red = fx.linear_to_u8(compressed(fx.hex_to_linear("#ff0000"))).tolist()
    blue = fx.linear_to_u8(compressed(fx.hex_to_linear("#0000ff"))).tolist()
    assert buf[:4].tolist() == [red] * 4
    assert buf[4:].tolist() == [blue] * 4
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
    # highlight shoulder runs at render time, brightness scales afterwards
    assert np.allclose(colors["f1"][:3], compressed(fx.hex_to_linear("#ff0000")) * 0.5)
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
    start_col = compressed(fx.sample_palette(fx.default_palette("sunset"), 0.0))
    end_col = compressed(fx.sample_palette(fx.default_palette("sunset"), 1.0))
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

    pal = fx.default_palette("sunset")

    # fixture mode: each fixture spans the full 0..1 gradient itself (long axis)
    add_gradient_effect(store, "gf", axis="x", coordinate_mode="fixture")
    cf = comp.render_scene({"name": "s", "assignments": [
        {"group_id": "g", "effect_id": "gf", "priority": 0, "brightness": 1.0}]}, 0.0)
    assert np.allclose(cf["fa"], cf["fb"])
    assert np.allclose(cf["fa"][0], compressed(fx.sample_palette(pal, 0.0)), atol=0.01)
    assert np.allclose(cf["fa"][1], compressed(fx.sample_palette(pal, 1.0)), atol=0.01)

    # group mode: normalized against the union of the rooms holding the group's fixtures.
    # Both fixtures are in the 5m-wide room, so x runs 0..1 across the room (fa ~0.04, fb ~0.96).
    add_gradient_effect(store, "gg", axis="x", coordinate_mode="group")
    cg = comp.render_scene({"name": "s", "assignments": [
        {"group_id": "g", "effect_id": "gg", "priority": 0, "brightness": 1.0}]}, 0.0)
    xa, xb = 0.4 / 5.0, 4.6 / 5.0
    assert np.allclose(cg["fa"][0], compressed(fx.sample_palette(pal, xa)), atol=0.01)
    assert np.allclose(cg["fb"][1], compressed(fx.sample_palette(pal, xb)), atol=0.01)
    # pixels in between sample intermediate palette positions
    assert not np.allclose(cg["fa"][1], cg["fa"][0])
    assert not np.allclose(cg["fb"][0], cg["fb"][1])

    # world mode: normalized by the room (width 5), same within a single room
    add_gradient_effect(store, "gw", axis="x", coordinate_mode="world")
    cw = comp.render_scene({"name": "s", "assignments": [
        {"group_id": "g", "effect_id": "gw", "priority": 0, "brightness": 1.0}]}, 0.0)
    assert np.allclose(cw["fa"][0], compressed(fx.sample_palette(pal, xa)), atol=1e-3)
    assert np.allclose(cw["fb"][1], compressed(fx.sample_palette(pal, xb)), atol=1e-3)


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
    expected = compressed(fx.sample_palette(fx.default_palette("sunset"), 0.5))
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
    # group mode normalizes against the room: coverage center x=0.5/5=0.1
    assert c_center.shape == (1, 3)
    pal = fx.default_palette("sunset")
    assert np.allclose(c_center[0], compressed(fx.sample_palette(pal, 0.5 / 5.0)), atol=0.01)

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
    assert np.allclose(c_area[0], fx.compress_highlights(mean))
    # non-trivial: spread across coverage yields multiple distinct sample colors
    assert not np.allclose(colors[0], colors[-1])
    # an explicitly non-wash role (emitter) samples only the coverage centre, not the mean
    store.put("fixtures", {**store.get("fixtures", "par"), "role": "emitter"})
    built_em = comp.build_assignment(scene["assignments"][0], 0, store.view()["fixtures"],
                                     comp.geometry_map(), store.view()["spaces"], store.view()["groups"],
                                     store.view()["effects"])
    assert built_em.targets[0].mode == "per_pixel"
    assert built_em.targets[0].eval_world.shape == (1, 3)
    assert np.allclose(built_em.targets[0].eval_world[0], [2.5, 1.5, 2.0])
    c_emit = comp.render_scene(scene, 0.0)["par"]
    assert np.allclose(c_emit[0], compressed(fx.sample_palette(pal, 2.5 / 5.0)), atol=0.01)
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
    red = fx.linear_to_u8(compressed(fx.hex_to_linear("#ff0000"))).tolist()
    assert pv["fixtures"]["f"] == red
    assert pv["pixels"]["f"] == [red, red]
    assert pv["t"] == 0.0


def _build_targets(store, comp, member_ids, mode, group_id="gx"):
    pls = store.view()["placements"]
    ids = [pl["fixture_id"] for pl in pls.values() if pl["fixture_id"] in member_ids]
    group = {"id": group_id, "members": [{"fixture_id": fid} for fid in ids]}
    return comp._build_targets(group, ids, mode, store.view()["fixtures"], comp.geometry_map(),
                               store.view()["spaces"])


def test_group_mode_scale_is_stable_when_members_are_added_or_removed(store):
    setup_two_strips(store)
    store.put("devices", {"id": "d1", "name": "d1", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 6})
    for fid, start, pos in (("fa", 0, [0.5, 1.5, 2.0]), ("fb", 2, [4.5, 1.5, 2.0])):
        store.put("fixtures", {"id": fid, "name": fid, "device_id": "d1", "profile": "pixel-rgb",
                               "pixel_count": 2, "start_pixel": start})
        store.put("placements", {"id": f"p-{fid}", "fixture_id": fid, "space_id": "room",
                                 "position": pos, "geometry": {"type": "strip", "length": 0.2}})
    comp = Compositor(store)
    alone = _build_targets(store, comp, {"fa"}, "group")
    both = _build_targets(store, comp, {"fa", "fb"}, "group")
    ca = alone[0][0].coords
    ca_both = [t for t in both[0] if t.fixture_id == "fa"][0].coords
    # group bounds come from the room, not the targeted fixtures, so coords are identical
    assert np.allclose(ca, ca_both)
    assert ca[0, 0] < ca[1, 0]
    assert ca[1, 0] - ca[0, 0] < 0.1  # 0.2 m over 5 m room


def test_fixture_mode_is_independent_of_group_range_subset(store):
    setup_two_strips(store)
    store.put("devices", {"id": "d1", "name": "d1", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 4})
    store.put("fixtures", {"id": "f1", "name": "f", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 4})
    store.put("placements", {"id": "p1", "fixture_id": "f1", "space_id": "room",
                             "position": [2.5, 1.5, 2.0], "geometry": {"type": "strip", "length": 2.0}})
    comp = Compositor(store)
    # full fixture
    full = _build_targets(store, comp, {"f1"}, "fixture")
    # subset of the same fixture via group member range
    group = {"id": "sub", "members": [{"fixture_id": "f1", "start": 0, "end": 2}]}
    sub, _ = comp._build_targets(group, ["f1"], "fixture", store.view()["fixtures"],
                                 comp.geometry_map(), store.view()["spaces"])
    # the first two coords fill 0..~0.33 of the fixture's own full range in both cases
    assert np.allclose(full[0][0].coords[:2], sub[0].coords)
    assert np.isclose(full[0][0].coords[0, 0], 0.0)
    assert np.isclose(full[0][0].coords[-1, 0], 1.0)
    # subset coords stay inside the full range and do not re-stretch to 0..1
    assert sub[0].coords[-1, 0] < 1.0


def test_world_mode_is_stable_across_rooms(store):
    store.put("spaces", {"id": "r1", "name": "r1", "width": 4, "height": 2, "depth": 1})
    store.put("spaces", {"id": "r2", "name": "r2", "width": 4, "height": 2, "depth": 1,
                         "origin": [10.0, 0.0, 0.0]})
    store.put("devices", {"id": "d1", "name": "d1", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 4})
    for fid, start, sid, x in (("fa", 0, "r1", 2.0), ("fb", 2, "r2", 2.0)):
        store.put("fixtures", {"id": fid, "name": fid, "device_id": "d1", "profile": "pixel-rgb",
                               "pixel_count": 2, "start_pixel": start})
        store.put("placements", {"id": f"p-{fid}", "fixture_id": fid, "space_id": sid,
                                 "position": [x, 1.0, 0.5], "geometry": {"type": "strip", "length": 0.4}})
    comp = Compositor(store)
    both = _build_targets(store, comp, {"fa", "fb"}, "world")
    only_r1 = _build_targets(store, comp, {"fa"}, "world")
    ca = [t for t in both[0] if t.fixture_id == "fa"][0].coords
    cb = [t for t in both[0] if t.fixture_id == "fb"][0].coords
    # world spans 0..14 m: r1 fixture near x=0, r2 fixture near x=0.71
    assert ca[0, 0] < 0.2 and cb[1, 0] > 0.7
    # removing the other room from the group does not change fa's world coordinates
    assert np.allclose(only_r1[0][0].coords, ca)
    # shorter axes are centred sub-ranges about the world centre (y at 1.0 = 0.5, z at 0.5 = 0.5)
    assert np.allclose(ca[:, 1], 0.5)
    assert np.allclose(ca[:, 2], 0.5)
    # a point half a metre above centre shifts by 0.5/14 in world-normalised units
    store.put("placements", {"id": "p-fa", "fixture_id": "fa", "space_id": "r1",
                             "position": [2.0, 1.5, 0.5], "geometry": {"type": "strip", "length": 0.4}})
    ca2 = [t for t in _build_targets(store, comp, {"fa", "fb"}, "world")[0]
           if t.fixture_id == "fa"][0].coords
    assert np.allclose(ca2[:, 1], 0.5 + 0.5 / 14.0, atol=1e-9)


def test_device_rgb_gains_and_rgbw_extract_calibration(store):
    store.put("devices", {"id": "d", "name": "d", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 1, "pixel_count": 1})
    comp = Compositor(store)
    base = {"id": "d", "name": "d", "protocol": "ddp", "host": "127.0.0.1", "port": 1,
            "pixel_count": 1, "channels": "RGB", "channel_order": "RGB", "gamma": 1.0,
            "brightness_limit": 1.0, "rgbw_mode": "extract"}
    white = np.array([fx.hex_to_linear("#ffffff")])
    # a 2x gain on red doubles linear red before sRGB encoding
    dev_r = {**base, "rgb_gains": [1.0, 0.5, 0.25]}
    buf = comp.encode_device_linear(dev_r, np.array([fx.hex_to_linear("#808080")]), 1.0)
    assert buf[0, 0] == 128 and 90 <= int(buf[0, 1]) <= 93 and 63 <= int(buf[0, 2]) <= 66
    # zero gain blackens one channel
    buf_z = comp.encode_device_linear({**base, "rgb_gains": [0.0, 1.0, 1.0]}, white, 1.0)
    assert buf_z[0, 0] == 0 and buf_z[0, 1] == 255 and buf_z[0, 2] == 255
    # RGBW extract fraction: 1.0 moves the full min into W; 0.0 leaves RGB untouched (no W)
    devw = {**base, "channels": "RGBW", "rgbw_extract": 1.0}
    b1 = comp.encode_device_linear(devw, white, 1.0)
    assert b1.tolist() == [[0, 0, 0, 255]]
    devw0 = {**devw, "rgbw_extract": 0.0}
    b0 = comp.encode_device_linear(devw0, white, 1.0)
    assert b0.tolist() == [[255, 255, 255, 0]]
    devw_half = {**devw, "rgbw_extract": 0.5}
    bh = comp.encode_device_linear(devw_half, white, 1.0)
    assert 127 <= int(bh[0, 3]) <= 128 and 127 <= int(bh[0, 0]) <= 128  # white = 0.5, rgb = 0.5
    # validation: wrong length / out of range / non-finite rejected
    for bad in ([1.0, 1.0], [1.0, 1.0, 2.5], [1.0, -0.1, 1.0]):
        with pytest.raises(ValidationError):
            store.put("devices", {**base, "id": f"bad{len(str(bad))}", "rgb_gains": bad})
    with pytest.raises(ValidationError):
        store.put("devices", {**base, "id": "badx", "rgbw_extract": 1.5})
