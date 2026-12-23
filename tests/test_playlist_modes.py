"""Playlist shuffle / jitter: model, deterministic engine behaviour, controls, API and LedFx import."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from test_engine import Clock, add_scene, simple_setup
from test_lifecycle import step

from chromaflow.api import create_app
from chromaflow.engine import Engine
from chromaflow.models import Playlist, ValidationError
from chromaflow.storage import Store

NAMES = ["s0", "s1", "s2", "s3", "s4"]


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "pl.db")
    yield s
    s.close()


def setup(store, *, mode="sequential", jitter=0.0, seed=None, loop=True, durations=None, n=5):
    simple_setup(store, {})
    for name in NAMES[:n]:
        add_scene(store, name, "g", "red")
    doc = {"id": "pl", "name": "pl", "loop": loop, "mode": mode, "jitter": jitter,
           "items": [{"scene_id": name, "duration_s": (durations or [1.0] * n)[i]} for i, name in enumerate(NAMES[:n])]}
    if seed is not None:
        doc["seed"] = seed
    store.put("playlists", doc)


def play(store, **engine_kw):
    clk = Clock(0.0)
    eng = Engine(store, clock=clk, send_enabled=False, **engine_kw)
    eng.play_playlist("pl")
    return eng, clk


def collect(eng, clk, count, dt=0.05, limit=600.0):
    """Scene ids in play order for the first ``count`` items, and the time each item started."""
    pos = (eng._pl_cycle, eng._pl_pos)
    seen, starts = [eng.active_scene_id], [clk.t]
    while len(seen) < count and clk.t < limit and eng.playlist_id:
        step(eng, clk, dt)
        if (eng._pl_cycle, eng._pl_pos) != pos:
            pos = (eng._pl_cycle, eng._pl_pos)
            seen.append(eng.active_scene_id)
            starts.append(clk.t)
    return seen, starts


# --------------------------------------------------------------------------- model


def test_playlist_model_defaults_are_backward_compatible():
    pl = Playlist.model_validate({"name": "old", "items": [{"scene_id": "a"}]})
    assert pl.mode == "sequential" and pl.jitter == 0.0 and pl.seed is None and pl.loop is True
    for bad in ({"mode": "random"}, {"jitter": -0.1}, {"jitter": 1.5}, {"seed": -1}, {"seed": 2**32}):
        with pytest.raises(Exception):
            Playlist.model_validate({"name": "x", **bad})


def test_old_playlist_documents_load_and_play_sequentially(store):
    simple_setup(store, {})
    add_scene(store, "s0", "g", "red")
    add_scene(store, "s1", "g", "red")
    # a stored document written before mode/jitter existed (raw dict, no defaults applied)
    store._data["playlists"]["old"] = {"id": "old", "name": "old", "loop": True,
                                       "items": [{"scene_id": "s0", "duration_s": 1.0}, {"scene_id": "s1", "duration_s": 1.0}]}
    clk = Clock(0.0)
    eng = Engine(store, clock=clk, send_enabled=False)
    eng.play_playlist("old")
    seq, _ = collect(eng, clk, 5)
    assert seq == ["s0", "s1", "s0", "s1", "s0"]


# --------------------------------------------------------------------------- sequential unchanged


def test_sequential_order_and_state(store):
    setup(store)
    eng, clk = play(store)
    seq, _ = collect(eng, clk, 12)
    assert seq == (NAMES * 3)[:12]
    st = eng.state()["playlist"]
    assert st["mode"] == "sequential" and st["jitter"] == 0.0 and st["order"] == [0, 1, 2, 3, 4]


# --------------------------------------------------------------------------- shuffle


def test_shuffle_plays_every_item_once_per_cycle_and_reshuffles(store):
    setup(store, mode="shuffle", seed=7)
    eng, clk = play(store)
    seq, _ = collect(eng, clk, 5 * 6)
    cycles = [seq[i:i + 5] for i in range(0, 30, 5)]
    for c in cycles:
        assert sorted(c) == sorted(NAMES), c  # full coverage, no repeats inside a cycle
    assert len({tuple(c) for c in cycles}) > 1  # a fresh order per cycle
    for a, b in zip(cycles, cycles[1:], strict=False):
        assert a[-1] != b[0]  # never the same scene twice in a row across the boundary
    assert any(c != NAMES for c in cycles)


def test_shuffle_is_deterministic_for_a_seed_and_differs_between_seeds(store):
    setup(store, mode="shuffle", seed=11)
    runs = []
    for _ in range(2):
        eng, clk = play(store)
        runs.append(collect(eng, clk, 15)[0])
    assert runs[0] == runs[1]
    setup(store, mode="shuffle", seed=12)
    eng, clk = play(store)
    assert collect(eng, clk, 15)[0] != runs[0]


def test_unseeded_shuffle_uses_the_engine_session_seed(store):
    setup(store, mode="shuffle")
    a = collect(*play(store, playlist_seed=5), 10)[0]
    b = collect(*play(store, playlist_seed=5), 10)[0]
    assert a == b
    assert a != collect(*play(store, playlist_seed=6), 10)[0]


def test_shuffle_single_item_and_non_looping(store):
    setup(store, mode="shuffle", seed=1, loop=False)
    eng, clk = play(store)
    seq, _ = collect(eng, clk, 5)
    assert sorted(seq) == sorted(NAMES)
    for _ in range(40):
        step(eng, clk, 0.05)
    assert eng.state()["playing"] is False and eng.state()["playlist_id"] is None
    setup(store, mode="shuffle", n=1)
    eng, clk = play(store)
    seq, _ = collect(eng, clk, 3)
    assert seq == ["s0", "s0", "s0"]


def test_playlist_index_tracks_the_item_not_the_shuffle_position(store):
    setup(store, mode="shuffle", seed=3)
    eng, clk = play(store)
    for _ in range(80):
        step(eng, clk, 0.05)
        st = eng.state()
        assert NAMES[st["playlist_index"]] == st["active_scene_id"]
        assert st["playlist"]["order"][st["playlist"]["position"]] == st["playlist_index"]


# --------------------------------------------------------------------------- jitter


def test_jitter_bounds_and_determinism(store):
    setup(store, jitter=0.5, seed=4, durations=[2.0] * 5)
    eng, clk = play(store)
    _, starts = collect(eng, clk, 25, dt=0.02)
    lengths = [b - a for a, b in zip(starts, starts[1:], strict=False)]
    assert all(2.0 * 0.5 - 0.05 <= x <= 2.0 * 1.5 + 0.05 for x in lengths), lengths
    assert max(lengths) - min(lengths) > 0.3  # actually jittered
    eng2, clk2 = play(store)
    _, starts2 = collect(eng2, clk2, 25, dt=0.02)
    assert starts == starts2


def test_jitter_never_goes_below_the_minimum_item_duration(store):
    setup(store, jitter=1.0, seed=9, durations=[0.1] * 5)
    eng, clk = play(store)
    for _ in range(400):
        step(eng, clk, 0.01)
        assert eng.state()["playlist"]["item_duration_s"] >= Engine.PLAYLIST_MIN_ITEM_S - 1e-9
        assert eng.state()["playlist"]["item_duration_s"] <= 0.2 + 1e-9


def test_zero_jitter_keeps_exact_durations(store):
    setup(store, durations=[3.0] * 5)
    eng, clk = play(store)
    assert eng.state()["playlist"]["item_duration_s"] == 3.0


# --------------------------------------------------------------------------- pause / stop / next / prev / schedules


def test_pause_freezes_a_jittered_shuffled_item_and_resume_continues(store):
    setup(store, mode="shuffle", jitter=0.4, seed=2, durations=[2.0] * 5)
    eng, clk = play(store)
    first = eng.active_scene_id
    step(eng, clk, 0.5)
    eng.pause()
    for _ in range(100):
        step(eng, clk, 1.0)  # a long pause never advances the playlist
    assert eng.active_scene_id == first and eng.state()["paused"]
    eng.resume()
    d = eng.state()["playlist"]["item_duration_s"]
    for _ in range(int((d - 0.5) / 0.05) - 4):
        step(eng, clk, 0.05)
    assert eng.active_scene_id == first
    for _ in range(12):
        step(eng, clk, 0.05)
    assert eng.active_scene_id != first or len(NAMES) == 1


def test_stop_playlist_and_stop_scene_clear_the_session(store):
    setup(store, mode="shuffle", seed=2)
    eng, clk = play(store)
    eng.stop_playlist()
    st = eng.state()
    assert st["playlist_id"] is None and st["playlist"] is None
    seen = eng.active_scene_id
    for _ in range(100):
        step(eng, clk, 0.05)
    assert eng.active_scene_id == seen  # the scene keeps playing but nothing advances
    eng2, clk2 = play(store)
    eng2.stop_scene()
    assert eng2.state()["playlist"] is None and not eng2.playing


def test_replaying_a_playlist_restarts_the_session(store):
    setup(store, mode="shuffle", seed=5)
    eng, clk = play(store)
    first_run, _ = collect(eng, clk, 12)
    eng.play_playlist("pl")
    assert eng.state()["playlist"]["cycle"] == 0 and eng.state()["playlist"]["position"] == 0
    second_run, _ = collect(eng, clk, 12)
    assert first_run == second_run


def test_next_and_previous_walk_the_shuffled_order(store):
    setup(store, mode="shuffle", seed=8)
    eng, clk = play(store)
    order = [eng.active_scene_id]
    for _ in range(4):
        eng.next_playlist_item()
        order.append(eng.active_scene_id)
    assert sorted(order) == sorted(NAMES)
    for expected in reversed(order[:-1]):
        eng.previous_playlist_item()
        assert eng.active_scene_id == expected
    # stepping back over the start of the very first cycle wraps (looping) without leaving the playlist
    eng.previous_playlist_item()
    assert eng.state()["playlist_id"] == "pl" and eng.active_scene_id == order[-1]
    # going forward again re-enters the same item with the same jitter factor (no re-roll)
    eng.next_playlist_item()
    assert eng.active_scene_id == order[0]


def test_next_across_a_cycle_boundary_and_back(store):
    setup(store, mode="shuffle", seed=8)
    eng, clk = play(store)
    c0 = [eng.active_scene_id]
    for _ in range(4):
        eng.next_playlist_item()
        c0.append(eng.active_scene_id)
    eng.next_playlist_item()
    assert eng.state()["playlist"]["cycle"] == 1 and eng.active_scene_id != c0[-1]
    eng.previous_playlist_item()
    assert eng.state()["playlist"]["cycle"] == 0 and eng.active_scene_id == c0[-1]


def test_next_while_paused_stays_paused_and_non_looping_next_ends(store):
    setup(store, loop=False, n=2)
    eng, clk = play(store)
    eng.pause()
    eng.next_playlist_item()
    st = eng.state()
    assert st["active_scene_id"] == "s1" and st["paused"] and st["scene_time"] == 0.0
    for _ in range(100):
        step(eng, clk, 1.0)
    assert eng.active_scene_id == "s1"
    eng.resume()
    eng.next_playlist_item()
    assert eng.state()["playing"] is False and eng.state()["playlist_id"] is None


def test_next_without_a_running_playlist_is_rejected(store):
    setup(store)
    eng = Engine(store, clock=Clock(0.0), send_enabled=False)
    with pytest.raises(ValidationError):
        eng.next_playlist_item()
    with pytest.raises(ValidationError):
        eng.previous_playlist_item()


def test_manual_scene_activation_or_schedule_leaves_playlist_mode(store):
    setup(store, mode="shuffle", seed=1)
    eng, clk = play(store)
    eng.activate_scene("s3")  # what a schedule or MQTT scene command does
    assert eng.state()["playlist_id"] is None and eng.state()["playlist"] is None
    for _ in range(100):
        step(eng, clk, 0.05)
    assert eng.active_scene_id == "s3"


def test_editing_the_playlist_while_it_runs_keeps_things_consistent(store):
    setup(store, mode="shuffle", seed=6)
    eng, clk = play(store)
    for _ in range(30):
        step(eng, clk, 0.05)
    # drop two items and turn shuffle off mid-run
    store.put("playlists", {"id": "pl", "name": "pl", "loop": True, "mode": "sequential",
                            "items": [{"scene_id": n, "duration_s": 1.0} for n in NAMES[:3]]})
    for _ in range(120):
        step(eng, clk, 0.05)
        st = eng.state()
        assert st["playlist_id"] == "pl" and 0 <= st["playlist_index"] < 3
        assert NAMES[st["playlist_index"]] == st["active_scene_id"]
    # deleting a scene referenced by the playlist is prevented by the store; a missing playlist stops it cleanly
    store.delete("playlists", "pl")
    step(eng, clk, 0.05)
    assert eng.state()["playlist_id"] is None


# --------------------------------------------------------------------------- API


def test_playlist_api_accepts_validates_and_controls(store):
    setup(store, n=3)
    eng = Engine(store, clock=Clock(0.0), send_enabled=False)
    with TestClient(create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)) as c:
        body = {"name": "Mixed", "mode": "shuffle", "jitter": 0.25, "seed": 42, "loop": True,
                "items": [{"scene_id": "s0", "duration_s": 5}, {"scene_id": "s1", "duration_s": 5}]}
        r = c.post("/api/playlists", json=body)
        assert r.status_code in (200, 201), r.text
        pid = r.json()["id"]
        assert r.json()["mode"] == "shuffle" and r.json()["jitter"] == 0.25 and r.json()["seed"] == 42
        assert c.post("/api/playlists", json={**body, "mode": "bogus"}).status_code == 400
        assert c.post("/api/playlists", json={**body, "jitter": 3}).status_code == 400
        plain = c.post("/api/playlists", json={"name": "Old", "items": [{"scene_id": "s0"}]}).json()
        assert plain["mode"] == "sequential" and plain["jitter"] == 0.0
        assert c.post("/api/engine/playlist/next").status_code == 400  # nothing running
        assert c.post("/api/engine/playlist", json={"playlist_id": pid}).status_code == 200
        st = c.post("/api/engine/playlist/next").json()
        assert st["playlist"]["mode"] == "shuffle" and st["playlist"]["position"] == 1
        st = c.post("/api/engine/playlist/prev").json()
        assert st["playlist"]["position"] == 0
        # export / import round trip keeps the new fields; old exports without them still import
        exp = c.get("/api/config/export").json()
        assert exp["entities"]["playlists"][pid]["mode"] == "shuffle"
        assert c.post("/api/config/import", json={"config": exp, "dry_run": True}).status_code == 200
        legacy = {"format": "chromaflow-export", "version": 1, "entities": {
            **{k: v for k, v in exp["entities"].items()}}}
        legacy["entities"]["playlists"] = {"x": {"id": "x", "name": "legacy", "loop": True,
                                                 "items": [{"scene_id": "s0", "duration_s": 3}]}}
        r = c.post("/api/config/import", json={"config": legacy, "dry_run": False, "confirm": True})
        assert r.status_code == 200, r.text
        assert c.get("/api/playlists/x").json()["mode"] == "sequential"
        bad = {**legacy, "entities": {**legacy["entities"], "playlists": {"x": {
            "id": "x", "name": "bad", "mode": "zigzag", "items": [{"scene_id": "s0"}]}}}}
        assert c.post("/api/config/import", json={"config": bad, "dry_run": True}).status_code == 400


# --------------------------------------------------------------------------- LedFx import


def test_ledfx_playlist_mode_and_jitter_are_imported(store):
    from test_ledfx_content import ledfx_config

    from chromaflow import ledfx

    cfg = ledfx_config()
    cfg["playlists"] = {
        "p1": {"name": "Shuf", "mode": "shuffle", "items": [{"scene_id": "party", "duration_ms": 4000}, {"scene_id": "chill"}],
               "timing": {"jitter": {"enabled": True, "factor": 0.3}}},
        "p2": {"name": "Off", "mode": "sequence", "items": [{"scene_id": "party"}],
               "timing": {"jitter": {"enabled": False, "factor": 0.3}}},
        "p3": {"name": "Odd", "mode": "mystery", "items": [{"scene_id": "party"}],
               "timing": {"jitter": {"enabled": True, "factor": 7}}},
    }
    plan = ledfx.import_ledfx(store, cfg, dry_run=True)
    pls = {p["name"]: p for p in plan["playlists"]}
    assert pls["Shuf"]["mode"] == "shuffle" and pls["Shuf"]["jitter"] == 0.3
    assert pls["Off"]["mode"] == "sequential" and pls["Off"]["jitter"] == 0.0
    assert pls["Odd"]["mode"] == "sequential" and pls["Odd"]["jitter"] == 1.0
    text = "\n".join(plan["warnings"])
    assert "mystery" in text and "clamped to 1" in text
    assert "shuffle" not in text and "jitter timing is not supported" not in text
