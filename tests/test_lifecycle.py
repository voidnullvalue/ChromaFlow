"""Runtime lifecycle: startup/shutdown, loop resilience, output ownership, audio and persistence."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import sqlite3
import threading
import time
import tracemalloc
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_audio import FakeSD, audio_threads, wait_for, write_wav
from test_engine import Clock, UdpReceiver, add_scene, simple_setup, solid

from chromaflow import transport as transport_mod
from chromaflow.api import create_app
from chromaflow.audio import SILENT, AudioAnalyzer
from chromaflow.engine import Engine
from chromaflow.models import ValidationError
from chromaflow.mqtt import MqttBridge
from chromaflow.protocols import ddp, sacn
from chromaflow.storage import Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture
def rx():
    made: list[UdpReceiver] = []

    def make() -> UdpReceiver:
        made.append(UdpReceiver())
        return made[-1]

    yield make
    for r in made:
        r.close()


def frames(r: UdpReceiver) -> list[bytes]:
    return [ddp.decode_ddp_packet(p)["data"] for p in r.drain(0.05)]


def second_device(store, port, **kw):
    """Device ``e`` with one pixel, group ``ge`` and scene ``sB`` (blue)."""
    store.put("devices", {"id": "e", "name": "e", "protocol": "ddp", "host": "127.0.0.1", "port": port,
                          "pixel_count": 1, **kw})
    store.put("fixtures", {"id": "fe", "name": "fe", "device_id": "e", "profile": "pixel-rgb", "pixel_count": 1})
    store.put("groups", {"id": "ge", "name": "ge", "members": [{"fixture_id": "fe"}]})
    solid(store, "blue", "#0000ff")
    add_scene(store, "sB", "ge", "blue")


def running(store, clk=None, scene="sA", **kw):
    clk = clk or Clock()
    eng = Engine(store, clock=clk, **kw)
    eng.activate_scene(scene)
    eng.tick()
    return eng, clk


def step(eng, clk, dt=0.05):
    clk.t += dt
    eng.tick()


# --------------------------------------------------------------------------- engine loop


def test_real_loop_does_not_drop_frames_to_timer_jitter(store, rx):
    simple_setup(store, {"port": rx().port})
    eng = Engine(store)

    async def go():
        eng.activate_scene("sA")
        eng.start_loop()
        await asyncio.sleep(1.0)
        sent, ticks = eng.transport.links["d"].frames_encoded, eng.tick_count
        await eng.stop_loop()
        return sent, ticks

    sent, ticks = asyncio.run(go())
    assert ticks > 5 and sent == ticks and eng.stale_frames_skipped == 0


@pytest.mark.parametrize("limit, expected", [(20.0, 200), (12.0, 120), (30.0, 300), (0.0, 300), (240.0, 300)])
def test_max_fps_average_is_exact_despite_jitter(store, limit, expected):
    simple_setup(store, {"max_fps": limit})
    clk = Clock(100.0)
    eng = Engine(store, clock=clk, send_enabled=False)
    sent = []
    orig = eng._send_due
    eng._send_due = lambda dev, now, fps: (r := orig(dev, now, fps), sent.append(r))[0]
    eng.activate_scene("sA")
    rng = np.random.default_rng(3)
    for i in range(300):  # 10 s at 30 FPS with up to 6 ms of wake-up jitter
        clk.t = 100.0 + i / 30.0 + float(rng.random()) * 0.006
        eng.tick()
    assert abs(sum(sent) - expected) <= 2


def test_loop_survives_settings_and_tick_errors_and_logs_are_bounded(store, caplog):
    store.set_settings({"target_fps": 100.0})
    eng = Engine(store, send_enabled=False)
    calls = [0]

    def boom():
        calls[0] += 1
        raise RuntimeError("db gone")

    async def go():
        eng.start_loop()
        await asyncio.sleep(0.05)
        original, store.get_settings = store.get_settings, boom
        await asyncio.sleep(0.4)
        store.get_settings = original
        ticks = eng.tick_count
        await asyncio.sleep(0.2)
        assert eng.loop_running and eng.tick_count > ticks
        await eng.stop_loop()

    with caplog.at_level(logging.WARNING, logger="chromaflow.engine"):
        asyncio.run(go())
    assert calls[0] > 3
    assert "db gone" in eng.last_loop_error and eng.last_loop_error_at is not None
    assert len([r for r in caplog.records if "db gone" in r.message]) == 1


def test_render_failure_holds_last_look_and_recovers(store, rx, caplog):
    r = rx()
    simple_setup(store, {"port": r.port, "release_mode": "black"})
    eng, clk = running(store)
    assert frames(r) == [bytes([255, 0, 0] * 2)]
    good = eng.compositor.render_scene
    eng.compositor.render_scene = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad frame"))
    with caplog.at_level(logging.WARNING, logger="chromaflow.engine"):
        for _ in range(20):
            step(eng, clk)
    assert set(frames(r)) == {bytes([255, 0, 0] * 2)}  # neither dark nor released
    assert "bad frame" in eng.last_loop_error and len(caplog.records) == 1
    eng.compositor.render_scene = good
    step(eng, clk)
    assert eng.state()["playing"] and frames(r)


def test_overruns_are_counted_and_do_not_replay_missed_frames(store):
    simple_setup(store, {})
    eng, clk = running(store, send_enabled=False)
    before = eng.frames_rendered
    step(eng, clk, 5.0)
    assert eng.overruns == 1 and eng.frames_rendered == before + 1
    assert eng.state()["scene_time"] == pytest.approx(5.0)


def test_engine_can_be_stopped_and_restarted_and_sends_again(store, rx):
    r = rx()
    simple_setup(store, {"port": r.port})
    eng = Engine(store)

    async def once():
        eng.activate_scene("sA")
        eng.start_loop()
        eng.start_loop()  # idempotent: no second task
        await asyncio.sleep(0.15)
        await eng.stop_loop()
        await eng.stop_loop()
        assert not eng.loop_running and eng.transport.links == {}

    async def go():
        for _ in range(2):
            await once()
            assert frames(r)

    asyncio.run(go())


def test_stop_loop_cleans_everything_up_even_if_a_step_fails(store):
    simple_setup(store, {})
    eng = Engine(store)

    async def go():
        eng.activate_scene("sA")
        eng.start_loop()
        await asyncio.sleep(0.1)
        eng._stop_locked = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("nope"))
        eng.audio.close = lambda: (_ for _ in ()).throw(RuntimeError("nope"))
        await eng.stop_loop()

    asyncio.run(go())
    assert eng.transport.links == {}


def test_memory_and_buffers_stay_bounded(store, rx):
    simple_setup(store, {"port": rx().port})
    eng, clk = running(store)

    def churn(n):
        for i in range(n):
            step(eng, clk, 1 / 30)
            if i % 10 == 0:
                store.put("placements", {**store.get("placements", "p"), "position": [i % 5, 1, 1]})
                eng.state()
            if i % 50 == 0:
                eng.activate_scene("sA", transition={"type": "crossfade", "duration": 0.2})

    churn(200)  # warm caches and fill the ring buffers
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    churn(500)
    grown = tracemalloc.get_traced_memory()[0] - base
    tracemalloc.stop()
    assert grown < 100_000
    assert len(eng._frame_ms) <= 120 and len(eng._render_window) <= 600
    assert len(eng.compositor._cache) < 20 and len(eng._log_times) < 5


# --------------------------------------------------------------------------- playback state machine


def test_pause_freezes_transition_and_resume_continues_it(store):
    simple_setup(store, {})
    solid(store, "blue", "#0000ff")
    add_scene(store, "sB", "g", "blue", transition={"type": "crossfade", "duration": 2.0})
    eng, clk = running(store, send_enabled=False)
    eng.activate_scene("sB")
    step(eng, clk, 1.0)
    assert eng.state()["transition"]["progress"] == pytest.approx(0.5)
    eng.pause()
    look = eng.last_buffers["d"].copy()
    step(eng, clk, 60.0)
    assert eng.state()["transition"]["progress"] == pytest.approx(0.5)
    eng.resume()
    eng.tick()
    assert np.array_equal(eng.last_buffers["d"], look)  # no jump
    step(eng, clk, 0.5)
    assert eng.state()["transition"]["progress"] == pytest.approx(0.75)
    step(eng, clk, 0.6)
    assert eng.state()["transition"] is None and eng.state()["scene_time"] == pytest.approx(2.1)


@pytest.mark.parametrize("keepalive", [0.0, 1.0])
def test_blackout_brightness_and_edits_apply_while_paused(store, rx, keepalive):
    r = rx()
    simple_setup(store, {"port": r.port})
    store.set_settings({"keepalive_hz": keepalive})
    eng, clk = running(store)
    eng.pause()
    step(eng, clk, 0.02)
    frames(r)
    eng.set_blackout(True)
    step(eng, clk, 0.02)
    assert frames(r) == [bytes(6)]
    step(eng, clk, 0.02)
    assert frames(r) == []  # unchanged: nothing until the keepalive
    eng.set_blackout(False)
    store.set_settings({"master_brightness": 0.5})
    step(eng, clk, 0.02)
    assert frames(r) == [bytes([188, 0, 0] * 2)]
    eng.set_effect_param(0, 0, "color", "#00ff00")
    step(eng, clk, 0.02)
    assert frames(r) == [bytes([0, 188, 0] * 2)]
    assert eng.state()["scene_time"] == 0.0


def test_transition_starts_from_what_was_visible(store):
    """Scenes of different brightness must not make the outgoing look jump; fast switches keep it."""
    simple_setup(store, {})
    solid(store, "blue", "#0000ff")
    add_scene(store, "dim", "g", "red", master=0.2)
    add_scene(store, "bright", "g", "blue", transition={"type": "crossfade", "duration": 1.0})
    eng, clk = running(store, scene="dim", send_enabled=False)
    before = eng.last_buffers["d"].copy()
    eng.activate_scene("sA")  # replaced before it ever rendered
    eng.activate_scene("bright")
    step(eng, clk, 0.0)
    assert np.abs(eng.last_buffers["d"].astype(int) - before).max() <= 1


def test_transition_survives_fixture_resize_and_bad_override_is_rejected(store):
    simple_setup(store, {}, pixel_count=4)
    solid(store, "blue", "#0000ff")
    add_scene(store, "sB", "g", "blue", transition={"type": "wipe", "duration": 5.0})
    eng, clk = running(store, send_enabled=False)
    eng.activate_scene("sB")
    step(eng, clk)
    store.put("placements", {**store.get("placements", "p"), "geometry": {"type": "strip", "length": 1.0}})
    store.put("fixtures", {**store.get("fixtures", "f"), "pixel_count": 3})
    step(eng, clk)
    assert eng.last_loop_error is None and eng.last_linear["f"].shape == (3, 3)
    for bad in ({"type": "spin"}, {"type": "fade", "duration": "x"}, {"type": "fade", "duration": float("nan")}):
        with pytest.raises(ValidationError):
            eng.activate_scene("sA", transition=bad)
    assert eng.state()["active_scene_id"] == "sB"


def test_stop_during_transition_and_playlist_clears_everything(store):
    simple_setup(store, {})
    add_scene(store, "sB", "g", "red", transition={"type": "fade", "duration": 5.0})
    store.put("playlists", {"id": "pl", "name": "pl", "items": [
        {"scene_id": "sA", "duration_s": 1.0}, {"scene_id": "sB", "duration_s": 9.0}]})
    clk = Clock()
    eng = Engine(store, clock=clk, send_enabled=False)
    eng.play_playlist("pl")
    step(eng, clk, 1.01)
    assert eng.state()["transition"] is not None and eng.state()["playlist_index"] == 1
    at_stop = eng.stop_scene()
    step(eng, clk, 20.0)
    for st in (at_stop, eng.state()):
        assert st["transition"] is None and st["playlist_id"] is None and not st["playing"]
        assert st["preview"] == {} and st["active_devices"] == [] and st["scene_time"] == 0.0


def test_playlist_does_not_drift_and_a_stall_does_not_race_through_items(store):
    simple_setup(store, {})
    add_scene(store, "sB", "g", "red")
    store.put("playlists", {"id": "pl", "name": "pl", "items": [
        {"scene_id": "sA", "duration_s": 1.0}, {"scene_id": "sB", "duration_s": 1.0}]})
    clk = Clock(0.0)
    eng = Engine(store, clock=clk, send_enabled=False)
    eng.play_playlist("pl")
    switches, last = [], "sA"
    while clk.t < 60.0:
        step(eng, clk, 0.034)
        if eng.active_scene_id != last:
            last = eng.active_scene_id
            switches.append(clk.t)
    assert len(switches) in (59, 60)
    assert max(abs(t - (i + 1)) for i, t in enumerate(switches)) < 0.04
    index = eng.playlist_index
    step(eng, clk, 3600.0)
    assert eng.playlist_index == 1 - index and eng.state()["scene_time"] == 0.0


def test_live_effect_round_trip_scopes_overrides_and_playlist(store):
    simple_setup(store, {})
    eng, clk = running(store, send_enabled=False)
    eng.set_effect_param(0, 0, "color", "#00ff00")
    eng.start_live_effect({"name": "x", "layers": [{"type": "solid", "params": {"color": "#0000ff"}}]}, ["f"])
    step(eng, clk)
    assert eng.last_buffers["d"][0].tolist() == [0, 0, 255] and eng.state()["live_overrides"] == {}
    eng.activate_scene("sA")
    step(eng, clk)
    assert eng.last_buffers["d"][0].tolist() == [255, 0, 0] and eng.state()["live_effect"] is None


def test_stored_assignment_overrides_apply_and_live_overrides_win(store):
    simple_setup(store, {})
    scene = store.get("scenes", "sA")
    scene["assignments"][0]["overrides"] = {"0": {"color": "#00ff00"}}
    store.put("scenes", scene)
    eng, clk = running(store, send_enabled=False)
    assert eng.last_buffers["d"][0].tolist() == [0, 255, 0]
    assert eng.compositor.render_preview(scene, 0.0)["fixtures"]["f"] == [0, 255, 0]
    eng.set_effect_param(0, 0, "color", "#0000ff")
    step(eng, clk)
    assert eng.last_buffers["d"][0].tolist() == [0, 0, 255]
    eng.clear_effect_param(0, 0, "color")
    step(eng, clk)
    assert eng.last_buffers["d"][0].tolist() == [0, 255, 0] and eng.state()["live_overrides"] == {}


def test_live_override_is_dropped_when_the_effect_changes_under_it(store):
    simple_setup(store, {})
    eng, clk = running(store, send_enabled=False)
    eng.set_effect_param(0, 0, "color", "#00ff00")
    store.put("effects", {**store.get("effects", "red"), "layers": [{"type": "plasma"}]})
    step(eng, clk)
    assert eng.last_loop_error is None and eng.state()["live_overrides"] == {}


def test_settings_changed_in_the_middle_of_a_tick_are_not_lost(store):
    simple_setup(store, {})
    an = AudioAnalyzer(threaded=False)
    eng, clk = running(store, send_enabled=False, audio=an)
    eng.pause()
    step(eng, clk)
    original = store.get_settings

    def commit_right_after_the_read():
        got = original()
        store.get_settings = original
        updated = store.set_settings({"master_brightness": 0.5, "audio": {"enabled": True, "gain": 4.0}})
        an.apply_settings(updated["audio"])  # as the API does
        return got

    store.set_settings({"target_fps": 31.0})  # make the next tick look at the settings again
    store.get_settings = commit_right_after_the_read
    step(eng, clk)
    step(eng, clk)
    assert an.status()["enabled"] and an._persisted["gain"] == 4.0
    assert eng.last_buffers["d"][0].tolist() == [188, 0, 0]
    an.close()


def test_state_snapshot_is_detached_from_live_state(store):
    simple_setup(store, {})
    eng, _ = running(store, send_enabled=False)
    eng.set_effect_param(0, 0, "color", "#00ff00")
    st = eng.state()
    eng.clear_effect_overrides()
    assert st["live_overrides"][0]["0"]["color"] == "#00ff00"
    json.dumps(st, allow_nan=False)
    json.dumps(eng.diagnostics(), allow_nan=False)


def test_schedule_dst_gap_fold_and_minute_boundaries(store):
    solid(store, "red", "#ff0000")
    store.put("groups", {"id": "g", "name": "g", "members": []})
    add_scene(store, "sA", "g", "red")
    sch = {"id": "s", "name": "s", "enabled": True, "scene_id": "sA", "times": ["02:30"],
           "days": [], "timezone": "America/Chicago"}
    store.put("schedules", sch)

    def fired(start: datetime, minutes: int) -> list[datetime]:
        eng = Engine(store, send_enabled=False)
        return [t for i in range(minutes * 4)
                if eng.check_schedules(t := start + timedelta(seconds=15 * i))]

    normal = datetime(2026, 1, 10, 8, 0, tzinfo=UTC)  # 02:00 CST
    assert fired(normal, 60) == [normal + timedelta(minutes=30)]
    # 2026-03-08: 02:00 CST jumps to 03:00 CDT (08:00 UTC); 02:30 does not exist -> runs at 03:00
    gap = datetime(2026, 3, 8, 7, 0, tzinfo=UTC)
    assert fired(gap, 180) == [gap + timedelta(minutes=60)]
    # 2026-11-01: 01:30 happens twice -> runs once, at the first occurrence
    store.put("schedules", {**sch, "times": ["01:30"]})
    fold = datetime(2026, 11, 1, 6, 0, tzinfo=UTC)  # 01:00 CDT
    assert fired(fold, 180) == [fold + timedelta(minutes=30)]
    # weekday filter uses the local day
    store.put("schedules", {**sch, "times": ["23:59"], "days": [5]})  # Saturday
    assert len(fired(datetime(2026, 1, 11, 5, 50, tzinfo=UTC), 20)) == 1  # Sunday in UTC


# --------------------------------------------------------------------------- output ownership


def test_scene_switch_releases_devices_the_new_scene_does_not_use(store, rx):
    ra, rb = rx(), rx()
    simple_setup(store, {"port": ra.port, "release_mode": "black"})
    second_device(store, rb.port, release_mode="black")
    eng, clk = running(store)
    frames(ra)
    eng.activate_scene("sB")
    step(eng, clk)
    step(eng, clk)
    assert frames(ra) == [bytes(6)] and frames(rb) == [bytes([0, 0, 255])] * 2
    # live effect on the first device releases the second, then stop releases only the first
    eng.start_live_effect({"layers": [{"type": "solid", "params": {"color": "#ffffff"}}]}, ["f"])
    step(eng, clk)
    assert frames(rb) == [bytes(3)] and frames(ra) == [b"\xff" * 6]
    eng.stop_scene()
    assert frames(ra) == [bytes(6)] and frames(rb) == []


def test_crossfade_keeps_outgoing_device_until_done_then_releases_it(store, rx):
    ra, rb = rx(), rx()
    simple_setup(store, {"port": ra.port, "release_mode": "black"})
    second_device(store, rb.port)
    eng, clk = running(store)
    frames(ra)
    eng.activate_scene("sB", transition={"type": "crossfade", "duration": 1.0})
    step(eng, clk, 0.5)
    mid = frames(ra)
    assert len(mid) == 1 and 0 < mid[0][0] < 255
    step(eng, clk, 0.6)
    assert frames(ra) == [bytes(6)]
    step(eng, clk)
    assert frames(ra) == []


@pytest.mark.parametrize("change", ["disable", "delete", "readdress", "ungroup"])
def test_config_edits_while_playing_release_the_old_output(store, rx, change):
    r, moved = rx(), rx()
    simple_setup(store, {"port": r.port, "release_mode": "black"})
    eng, clk = running(store)
    frames(r)
    dev = store.get("devices", "d")
    if change == "disable":
        store.put("devices", {**dev, "output_enabled": False})
    elif change == "readdress":
        store.put("devices", {**dev, "port": moved.port})
    else:
        store.put("groups", {"id": "g", "name": "g", "members": []})
        if change == "delete":
            store.delete("placements", "p")
            store.delete("fixtures", "f")
            store.delete("devices", "d")
    for _ in range(3):
        step(eng, clk)
    assert frames(r) == [bytes(6)]  # exactly one release frame, then silence
    assert len(frames(moved)) == (3 if change == "readdress" else 0)
    assert set(eng.transport.links) == ({"d"} if change in ("readdress", "ungroup") else set())
    if change == "disable":
        store.put("devices", {**dev, "output_enabled": True})
        step(eng, clk)
        assert frames(r) == [bytes([255, 0, 0] * 2)]


def test_disabling_sacn_device_terminates_the_stream(store, rx):
    r = rx()
    simple_setup(store, {"protocol": "sacn", "port": r.port, "multicast": False, "release_mode": "terminate"})
    eng, clk = running(store)
    r.drain()
    store.put("devices", {**store.get("devices", "d"), "output_enabled": False})
    step(eng, clk)
    pkts = [sacn.decode_sacn_packet(p) for p in r.drain()]
    assert len(pkts) == 3 and all(p["options"] & sacn.SACN_OPT_STREAM_TERMINATED for p in pkts)


def test_edits_that_keep_the_destination_do_not_blink(store, rx):
    r = rx()
    simple_setup(store, {"port": r.port, "release_mode": "black"})
    eng, clk = running(store)
    store.put("devices", {**store.get("devices", "d"), "name": "renamed", "push": False})
    step(eng, clk)
    assert set(frames(r)) == {bytes([255, 0, 0] * 2)}
    # the release policy is read when it is needed, not when the link was created
    store.put("devices", {**store.get("devices", "d"), "release_mode": "release"})
    step(eng, clk)
    frames(r)
    eng.stop_scene()
    assert frames(r) == []


def test_test_playback_expiry_and_stop_release_the_device(store, rx):
    r = rx()
    simple_setup(store, {"port": r.port, "release_mode": "black"})
    clk = Clock()
    eng = Engine(store, clock=clk)
    for finish in (lambda: step(eng, clk, 1.5), lambda: eng.stop_test("d"), eng.stop_scene):
        eng.start_test("d", duration_s=1.0)
        step(eng, clk)
        assert frames(r) == [b"\xff" * 6]
        finish()
        step(eng, clk)
        assert frames(r) == [bytes(6)]


def test_idle_devices_are_never_released_or_touched(store, rx):
    r = rx()
    simple_setup(store, {"port": r.port, "release_mode": "black"})
    clk = Clock()
    eng = Engine(store, clock=clk)
    eng.tick()
    eng.stop_scene()
    store.put("devices", {**store.get("devices", "d"), "output_enabled": False})
    step(eng, clk)
    asyncio.run(eng.stop_loop())
    assert frames(r) == []


def test_frame_rendered_before_a_resize_is_dropped_not_an_error(store, rx):
    r = rx()
    simple_setup(store, {"port": r.port})
    eng, _ = running(store)
    frames(r)
    old = store.get("devices", "d")
    store.put("devices", {**old, "pixel_count": 5})
    assert eng.transport.send(old, np.zeros((2, 3), dtype=np.uint8)) is False
    assert frames(r) == []


def test_multicast_sacn_does_not_wait_for_host_resolution(monkeypatch):
    monkeypatch.setattr(transport_mod.socket, "getaddrinfo",
                        lambda *a, **k: pytest.fail("multicast must not resolve the host"))
    link = transport_mod.DeviceLink({
        "id": "m", "protocol": "sacn", "host": "stage.invalid", "port": 5568, "channels": "RGB",
        "pixel_count": 1, "source_name": "t", "universe": 1, "universe_size": 510, "channel_offset": 0,
        "priority": 100, "multicast": True})
    link.open()
    assert link.sock is not None and link.destination_for(1) == ("239.255.0.1", 5568)
    link.close()


def test_send_errors_back_off_and_recover(store, monkeypatch):
    simple_setup(store, {})
    eng, clk = running(store)
    link = eng.transport.links["d"]
    wall = [1000.0]
    monkeypatch.setattr(transport_mod.time, "time", lambda: wall[0])

    class BadSock:
        tries = 0

        def sendto(self, data, addr):
            BadSock.tries += 1
            raise OSError("unreachable")

        def close(self):
            pass

    link.sock.close()
    link.sock = BadSock()
    for _ in range(30):  # one second at 30 FPS
        wall[0] += 1 / 30
        step(eng, clk, 1 / 30)
    assert BadSock.tries <= 2 and link.stats()["state"] == "error" and link.frames_skipped >= 28
    link.close()
    link.open()
    wall[0] += 1.1
    step(eng, clk)
    assert link.stats()["state"] == "ok" and link.consecutive_errors == 0


def test_stale_geometry_is_not_cached_across_a_concurrent_edit(store):
    simple_setup(store, {})
    eng = Engine(store, send_enabled=False)
    comp = eng.compositor
    old = store.view()
    store.put("placements", {**store.get("placements", "p"), "position": [0.5, 0.5, 0.5]})
    args = [(v["fixtures"]["f"], v["placements"]["p"], v["spaces"]["room"]) for v in (old, store.view())]
    before, after = comp.fixture_world_points(*args[0]), comp.fixture_world_points(*args[1])
    assert not np.allclose(before, after)


def test_concurrent_api_mutation_and_rendering_is_consistent(store):
    simple_setup(store, {}, pixel_count=8)
    solid(store, "blue", "#0000ff")
    add_scene(store, "sB", "g", "blue", transition={"type": "dissolve", "duration": 0.05})
    store.set_settings({"target_fps": 120.0})
    eng = Engine(store, send_enabled=False)
    stop = threading.Event()
    errors: list[Exception] = []

    def hammer(fn):
        i = 0
        while not stop.is_set():
            i += 1
            try:
                fn(i)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
                return

    jobs = [
        lambda i: eng.activate_scene("sA" if i % 2 else "sB"),
        lambda i: (eng.pause(), eng.resume(), eng.set_blackout(bool(i % 2))),
        lambda i: store.put("placements", {**store.get("placements", "p"), "position": [i % 5, 1, 1]}),
        lambda i: store.set_settings({"master_brightness": (i % 10) / 10}),
        lambda i: json.dumps([eng.state(), eng.diagnostics(), eng.live_pixels()]),
        lambda i: eng.compositor.render_preview(store.get("scenes", "sB"), i * 0.1),
    ]

    async def go():
        threads = [threading.Thread(target=hammer, args=(j,)) for j in jobs]
        eng.start_loop()
        for t in threads:
            t.start()
        await asyncio.sleep(1.0)
        assert eng.tick_count > 0
        stop.set()
        for t in threads:
            await asyncio.to_thread(t.join, 10)
            assert not t.is_alive()  # no deadlock
        await eng.stop_loop()

    asyncio.run(go())
    assert errors == [] and eng.last_loop_error is None


# --------------------------------------------------------------------------- app lifespan


def app_threads():
    return [t for t in threading.enumerate() if t.name.startswith(("chromaflow", "paho", "resolve"))]


def test_app_shutdown_while_playing_releases_and_leaves_nothing_behind(tmp_path, rx):
    r = rx()
    app = create_app(db_path=tmp_path / "a.db")
    store, eng = app.state.store, app.state.engine
    simple_setup(store, {"port": r.port, "release_mode": "black"})
    store.set_settings({"autoplay_scene_id": "sA", "audio": {"enabled": True}})
    for _ in range(2):  # the same app object can be started again
        with TestClient(app) as c:
            assert wait_for(lambda: r.drain(0.05))
            assert wait_for(lambda: c.get("/api/audio/status").json()["state"] == "running")
            assert c.get("/api/health").json()["loop_running"] is True
        out = frames(r)
        assert out and out[-1] == bytes(6)
        assert not app_threads() and not eng.loop_running and eng.transport.links == {}
        assert eng.audio.snapshot() is SILENT
        with pytest.raises(sqlite3.ProgrammingError):
            store._conn.execute("SELECT 1")


def test_app_without_loop_closes_audio_and_sockets_but_not_a_shared_store(store):
    simple_setup(store, {})
    eng = Engine(store)
    with TestClient(create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)) as c:
        c.post("/api/engine/scenes/sA/activate")
        eng.tick()
        c.post("/api/audio/synthetic", json={"duration_s": 60})
        assert eng.transport.links and audio_threads()
    assert eng.transport.links == {} and not audio_threads()
    assert store.list_entities("scenes")
    store.set_settings({"master_brightness": 0.4})  # still writable


def test_failed_startup_still_tears_down(store):
    store.set_settings({"audio": {"enabled": True}})
    eng = Engine(store, send_enabled=False)
    eng.start_loop = lambda: (_ for _ in ()).throw(RuntimeError("cannot start"))
    with pytest.raises(RuntimeError, match="cannot start"):
        with TestClient(create_app(store=store, engine=eng)):
            pass
    assert not app_threads()


def test_stuck_mqtt_broker_neither_blocks_the_loop_nor_leaks_a_thread(store):
    """A broker that accepts TCP but never answers keeps paho's thread busy inside connect."""
    broker = socket.socket()
    broker.bind(("127.0.0.1", 0))
    broker.listen(8)
    cfg = {"enabled": True, "host": "127.0.0.1", "port": broker.getsockname()[1]}
    store.set_settings({"mqtt": cfg})
    eng = Engine(store, send_enabled=False)
    app = create_app(store=store, engine=eng)
    try:
        with TestClient(app) as c:
            assert wait_for(lambda: app.state.mqtt.client is not None)
            store.set_settings({"mqtt": {**cfg, "topic_prefix": "other"}})
            assert wait_for(lambda: app.state.mqtt._prefix == "other", 10)
            assert c.get("/api/health").json()["loop_running"]
    finally:
        broker.close()
    assert app.state.mqtt.client is None and not app_threads()


def test_mqtt_prefix_change_marks_the_old_topic_offline(store):
    published = []

    class Info:
        def wait_for_publish(self, timeout=None):
            pass

    class Client:
        def publish(self, topic, payload, retain=False):
            published.append((topic, payload))
            return Info()

        def disconnect(self):
            pass

        def loop_stop(self):
            pass

    bridge = MqttBridge(Engine(store, send_enabled=False), store)
    bridge.client, bridge.connected, bridge._prefix = Client(), True, "old"
    store.set_settings({"mqtt": {"topic_prefix": "new"}})
    bridge.sync()
    assert published == [("old/availability", "offline")]
    bridge.close()
    bridge.close()


# --------------------------------------------------------------------------- websocket / API


def test_websocket_client_leaving_ends_the_handler_and_messages_are_drained(store):
    eng = Engine(store, send_enabled=False)
    calls = [0]
    original = eng.state

    def counting():
        calls[0] += 1
        return original()

    eng.state = counting
    with TestClient(create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)) as c:
        with c.websocket_connect("/ws/state") as ws:
            ws.send_text("ignored")
            assert ws.receive_json()["type"] == "state"
            assert ws.receive_json()["type"] == "state"
        after = calls[0]
        time.sleep(1.2)
        assert calls[0] <= after + 1


def test_stalled_websocket_client_is_dropped_without_blocking_others(store, monkeypatch):
    import chromaflow.api as api

    monkeypatch.setattr(api, "WS_SEND_TIMEOUT_S", 0.2)
    eng = Engine(store, send_enabled=False)
    app = create_app(store=store, engine=eng, start_mqtt=False)
    sent = []

    async def go():
        async with app.router.lifespan_context(app):
            async def receive():
                if not sent:
                    return {"type": "websocket.connect"}
                await asyncio.Event().wait()

            async def send(msg):
                sent.append(msg["type"])
                if msg["type"] == "websocket.send":
                    await asyncio.Event().wait()  # the peer's TCP window never opens

            scope = {"type": "websocket", "path": "/ws/state", "raw_path": b"/ws/state", "headers": [],
                     "query_string": b"", "client": ("127.0.0.1", 1), "server": ("x", 80), "scheme": "ws",
                     "subprotocols": [], "root_path": ""}
            ticks = eng.tick_count
            await asyncio.wait_for(app(scope, receive, send), 5.0)
            assert eng.tick_count > ticks

    asyncio.run(go())
    assert "websocket.send" in sent


def test_api_errors_are_json_and_never_echo_input(store):
    simple_setup(store, {})
    app = create_app(store=store, engine=Engine(store, send_enabled=False), start_loop=False, start_mqtt=False)
    with TestClient(app, raise_server_exceptions=False) as c:
        raw = {"Content-Type": "application/json"}
        r = c.post("/api/preview/render", content='{"scene_id":"sA","t":NaN}', headers=raw)
        assert r.status_code == 422 and "input" not in r.json()["detail"][0]
        r = c.put("/api/spaces/room", content='{"name":"R","yaw":Infinity}', headers=raw)
        assert r.status_code == 400
        store.set_settings({"api_token": "stored-secret", "mqtt": {"password": "stored-pass"}})
        for body in ({"api_token": ["typed-secret"]}, {"mqtt": {"password": 5, "port": "typed-secret"}},
                     {"audio": {"source": "file", "enabled": True}}):
            r = c.put("/api/settings", json=body)
            assert r.status_code == 400
            assert not any(s in r.text for s in ("typed-secret", "stored-secret", "stored-pass"))
        r = c.post("/api/engine/scene", json={"scene_id": "sA", "transition": {"type": "nope"}})
        assert r.status_code == 400 and isinstance(r.json()["detail"], str)
        app.state.engine.state = lambda: (_ for _ in ()).throw(KeyError("secret-internals"))
        r = c.get("/api/engine/state")
        assert r.status_code == 500 and r.json() == {"detail": "internal server error"}


def test_rejected_import_or_restore_does_not_stop_playback(store, tmp_path):
    simple_setup(store, {})
    eng = Engine(store, send_enabled=False)
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)
    with TestClient(app) as c:
        c.post("/api/engine/scenes/sA/activate")
        bad = {"config": {"format": "chromaflow-export", "version": 99}, "dry_run": False, "confirm": True}
        assert c.post("/api/config/import", json=bad).status_code == 400
        assert c.post("/api/config/restore", json={"name": "chromaflow-backup-x.db"}).status_code == 404
        (store.backup_dir() / "chromaflow-backup-junk.db").write_bytes(b"not sqlite" * 200)
        assert c.post("/api/config/restore", json={"name": "chromaflow-backup-junk.db"}).status_code == 400
        assert eng.state()["playing"] is True
        name = c.post("/api/config/backup").json()["name"]
        assert c.post("/api/config/restore", json={"name": name}).status_code == 200
        assert eng.state()["playing"] is False


def test_previews_never_start_audio(store):
    simple_setup(store, {})
    eng = Engine(store, send_enabled=False)
    with TestClient(create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)) as c:
        body = {"effect": {"name": "x", "layers": [{"type": "spectrum_bars"}]}}
        a = c.post("/api/preview/effect", json={**body, "t": 1.0}).json()
        assert a == c.post("/api/preview/effect", json={**body, "t": 1.0}).json()
        c.post("/api/preview/render", json={"scene_id": "sA"})
        c.get("/api/audio/devices")
        assert not audio_threads() and c.get("/api/audio/status").json()["state"] == "disabled"


# --------------------------------------------------------------------------- audio lifecycle


def test_audio_reconfiguration_never_blocks_the_caller_or_overlaps_captures():
    sd = FakeSD([{"name": "Mic", "max_input_channels": 1, "default_samplerate": 44100.0}])
    base = sd.InputStream

    class Slow(base):
        def start(self):
            assert not [s for s in sd.streams if s is not self and not s.closed]  # exclusive device
            super().start()

        def close(self):
            time.sleep(0.4)
            super().close()

    sd.InputStream = Slow
    an = AudioAnalyzer(sounddevice_loader=lambda: sd)
    try:
        an.apply_settings({"enabled": True, "source": "device"})
        assert wait_for(lambda: sd.streams and sd.streams[0].started)
        t0 = time.monotonic()
        an.apply_settings({"enabled": True, "source": "synthetic"})
        an.apply_settings({"enabled": True, "source": "device", "device": "Mic"})
        assert time.monotonic() - t0 < 0.2
        assert wait_for(lambda: len(sd.streams) == 2 and sd.streams[1].started)
        assert sd.streams[0].closed and an.status()["state"] == "running"
        assert wait_for(lambda: len(audio_threads()) == 1)
    finally:
        an.close()
    assert not audio_threads() and all(s.closed for s in sd.streams)


def test_lost_capture_device_is_reported_and_reopened(monkeypatch, caplog):
    monkeypatch.setattr(AudioAnalyzer, "RECONNECT_S", (0.05, 0.05))
    sd = FakeSD([{"name": "Mic", "max_input_channels": 1, "default_samplerate": 44100.0}])
    an = AudioAnalyzer(sounddevice_loader=lambda: sd)
    block = np.full((980, 1), 0.3, dtype=np.float32)
    try:
        with caplog.at_level(logging.WARNING, logger="chromaflow.audio"):
            an.apply_settings({"enabled": True, "source": "device"})
            assert wait_for(lambda: an.status()["state"] == "running")
            sd.streams[0].kw["callback"](block, 980, None, None)
            assert an.snapshot().active
            mic = sd._devices.pop()
            sd.streams[0].active = False  # PortAudio aborts the stream when the device vanishes
            assert wait_for(lambda: an.status()["state"] == "error")
            assert an.snapshot() is SILENT and an.status()["last_error"]
            time.sleep(0.4)  # several failed attempts
        assert len(caplog.records) <= 2  # lost + "no device", not one line per attempt
        sd._devices.append(mic)
        assert wait_for(lambda: an.status()["state"] == "running")
        assert an.status()["last_error"] is None and len(sd.streams) == 2 and sd.streams[0].closed
    finally:
        an.close()
    assert not audio_threads()


def test_finished_file_stops_working_and_restarts_only_on_request(tmp_path, monkeypatch):
    monkeypatch.setattr(AudioAnalyzer, "ENDED_TAIL_S", 0.1)
    path = tmp_path / "short.wav"
    write_wav(path, np.full((2000, 2), 0.4))
    cfg = {"enabled": True, "source": "file", "file_path": str(path), "file_loop": False}
    an = AudioAnalyzer()
    try:
        an.apply_settings(cfg)
        assert wait_for(lambda: an.status()["state"] == "ended" and not audio_threads())
        an.apply_settings(cfg)  # passive re-application by the engine must not replay the file
        assert an.status()["state"] == "ended" and not audio_threads()
        an.apply_settings(cfg, retry=True)
        assert an.status()["state"] == "running"
    finally:
        an.close()


def test_very_short_and_truncated_wavs_loop_cleanly(tmp_path):
    path = tmp_path / "tiny.wav"
    write_wav(path, np.full((100, 2), 0.5))  # shorter than one analysis block
    path.write_bytes(path.read_bytes()[:-3])  # cut inside the last frame
    an = AudioAnalyzer(threaded=False)
    an.apply_settings({"enabled": True, "source": "file", "file_path": str(path)})
    block = an._source.read(980)
    assert block.shape == (980, 2) and block.min() > 0.45  # no silent gaps
    an.close()


def test_audio_settings_error_clears_and_expired_override_keeps_a_newer_one():
    now = [0.0]
    an = AudioAnalyzer(clock=lambda: now[0], threaded=False)
    an.apply_settings({"enabled": "garbage"})
    assert an.status()["last_error"]
    an.apply_settings({"enabled": False})
    assert an.status()["last_error"] is None
    an.start_synthetic_test(duration_s=1.0)
    now[0] = 2.0
    an.start_synthetic_test(duration_s=5.0)
    an.snapshot()
    assert an.status()["test_override"]["remaining_s"] == 5.0
    an.close()


def test_audio_settings_survive_restart_and_follow_restore(tmp_path):
    path = tmp_path / "a.db"
    with TestClient(create_app(db_path=path, start_mqtt=False)) as c:
        assert c.put("/api/audio/settings", json={"enabled": True, "gain": 2.5}).status_code == 200
        name = c.post("/api/config/backup").json()["name"]
        c.put("/api/audio/settings", json={"enabled": False})
        assert wait_for(lambda: not audio_threads())
        c.post("/api/config/restore", json={"name": name})
        assert wait_for(lambda: c.get("/api/audio/status").json()["state"] == "running")  # applied live
    with TestClient(create_app(db_path=path, start_mqtt=False)) as c:
        assert c.get("/api/audio/settings").json()["gain"] == 2.5
        assert wait_for(lambda: c.get("/api/audio/status").json()["state"] == "running")
    assert not audio_threads()


# --------------------------------------------------------------------------- persistence


def edit_db(path, sql, *args):
    con = sqlite3.connect(path)
    with con:
        con.execute(sql, args)
    con.close()


def test_old_and_damaged_rows_load_with_defaults(tmp_path, caplog):
    path = tmp_path / "old.db"
    s = Store(path)
    simple_setup(s, {})
    s.set_settings({"api_token": "keep-me", "master_brightness": 0.5})
    dev, settings = s.get("devices", "d"), s.get_settings()
    s.close()
    for newer in ("release_mode", "max_fps", "multicast"):
        dev.pop(newer)
    settings.pop("audio")  # written before audio existed
    settings["mqtt"] = {"publish_hz": 9999}  # one invalid section
    settings["autoplay_scene_id"] = "gone"
    edit_db(path, "UPDATE entities SET json=? WHERE kind='devices'", json.dumps(dev))
    edit_db(path, "UPDATE meta SET value=? WHERE key='settings'", json.dumps(settings))
    edit_db(path, "INSERT INTO entities VALUES('spaces','broken','{oops',0)")
    s = Store(path)
    got = s.get_settings()
    assert got["api_token"] == "keep-me" and got["master_brightness"] == 0.5
    assert got["audio"]["enabled"] is False and got["mqtt"]["publish_hz"] == 1.0
    assert got["autoplay_scene_id"] is None
    assert s.get("devices", "d")["release_mode"] == "release"
    assert "broken" not in s.view()["spaces"] and "spaces/broken" in caplog.text
    s.put("spaces", {"name": "still editable"})
    s.close()


def test_entities_only_import_drops_a_dangling_autoplay(store):
    simple_setup(store, {})
    store.set_settings({"autoplay_scene_id": "sA"})
    report = store.import_config({"format": "chromaflow-export", "version": 1, "entities": {}}, dry_run=False)
    assert report["warnings"] and store.get_settings()["autoplay_scene_id"] is None
    store.put("spaces", {"name": "editable again"})


def test_export_import_and_backup_round_trip(store, tmp_path):
    simple_setup(store, {})
    store.set_settings({"audio": {"enabled": True, "gain": 3.0}, "api_token": "s3cret"})
    exported = store.export_config()
    assert "s3cret" not in json.dumps(exported)
    other = Store(tmp_path / "other.db")
    other.import_config(json.loads(json.dumps(exported)), dry_run=False)
    assert other.snapshot() == store.snapshot()
    assert other.get_settings()["audio"] == store.get_settings()["audio"]
    other.close()
    names = {store.backup() for _ in range(3)}  # within the same second
    assert len(names) == 3 and len(store.list_backups()) == 3
    rev = store.revision
    store.delete("scenes", "sA")
    store.restore(sorted(names)[0])
    assert store.get("scenes", "sA") and store.revision > rev


def test_concurrent_partial_settings_updates_do_not_undo_each_other(store):
    keys = {"target_fps": 40.0, "keepalive_hz": 2.0, "master_brightness": 0.3, "timezone": "Europe/Berlin"}
    for _ in range(5):
        store.set_settings({"target_fps": 30.0, "keepalive_hz": 1.0, "master_brightness": 1.0, "timezone": "UTC"})
        barrier = threading.Barrier(len(keys))

        def write(k, v, gate=barrier):
            gate.wait()
            store.set_settings({k: v})

        threads = [threading.Thread(target=write, args=kv) for kv in keys.items()]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        got = store.get_settings()
        assert {k: got[k] for k in keys} == keys
