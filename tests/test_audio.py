from __future__ import annotations

import dataclasses
import json
import math
import os
import stat
import subprocess
import sys
import threading
import time
import types
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from chromaflow import effects as fx
from chromaflow.api import create_app
from chromaflow.audio import (
    BAND_NAMES,
    BEAT_NEVER,
    HISTORY_ROWS,
    SILENT,
    SNAPCLIENT_ENV,
    SPECTRUM_BINS,
    WAVEFORM_SAMPLES,
    AudioAnalysis,
    AudioAnalyzer,
    AudioSnapshot,
    PcmFramer,
    decode_pcm,
    pcm_frame_bytes,
    snapclient_argv,
    synth_block,
)
from chromaflow.engine import Engine
from chromaflow.models import AudioSettings, EngineSettings
from chromaflow.storage import Store

SR = 44100
BLOCK = 980


def run_analysis(pattern="music", seconds=6.0, *, settings=None, sr=SR, **kw):
    """Feed a synthetic pattern through the pure core; returns (core, list of snapshots)."""
    core = AudioAnalysis(sr, settings)
    pos, snaps = 0, []
    for _ in range(int(seconds * sr / BLOCK)):
        snaps.append(core.process(synth_block(pattern, pos, BLOCK, sr, **kw)))
        pos += BLOCK
    return core, snaps


def band_peak(snap: AudioSnapshot) -> str:
    return max(snap.bands, key=lambda k: snap.bands[k])


# --------------------------------------------------------------------------- synthetic signal


def test_synth_block_is_deterministic_and_block_size_independent():
    for pattern in ("music", "pulse", "tone", "sweep"):
        whole = synth_block(pattern, 1234, 4000, SR, bpm=128.0)
        parts = np.concatenate([synth_block(pattern, 1234, 1500, SR, bpm=128.0),
                                synth_block(pattern, 2734, 2500, SR, bpm=128.0)])
        assert whole.shape == (4000, 2) and whole.dtype == np.float32
        assert np.array_equal(whole, parts), pattern
        assert np.abs(whole).max() <= 1.0 and np.isfinite(whole).all()
        assert np.array_equal(whole, synth_block(pattern, 1234, 4000, SR, bpm=128.0))


# --------------------------------------------------------------------------- analysis: level/spectrum/bands


@pytest.mark.parametrize("hz,band", [(80, "bass"), (300, "low_mid"), (1000, "mid"),
                                     (3500, "high_mid"), (9000, "treble")])
def test_tone_dominant_band_spectrum_and_level(hz, band):
    _, snaps = run_analysis("tone", 2.5, tone_hz=hz)
    s = snaps[-1]
    assert band_peak(s) == band
    assert s.bands[band] > 0.8
    others = [v for k, v in s.bands.items() if k != band]
    assert max(others) < 0.5 * s.bands[band] + 0.05
    assert s.spectrum.shape == (SPECTRUM_BINS,) and SPECTRUM_BINS >= 32
    assert 0.0 <= s.spectrum.min() and s.spectrum.max() <= 1.0
    # the spectrum's peak bin sits at the tone's log-frequency position (within ~2 bins)
    expected = np.log(hz / 30.0) / np.log(16000.0 / 30.0) * (SPECTRUM_BINS - 1)
    assert abs(int(np.argmax(s.spectrum)) - expected) <= 3
    assert 0.6 < s.level <= 1.0 and 0.6 < s.peak <= 1.0
    assert s.active and s.waveform.shape == (WAVEFORM_SAMPLES,)
    assert np.abs(s.waveform).max() > 0.2
    assert not s.beat and s.beat_count == 0 and s.bpm == 0.0


def test_silence_is_all_zero_and_never_beats():
    core = AudioAnalysis(SR)
    for _ in range(100):
        s = core.process(np.zeros(BLOCK))
    assert s.level == 0.0 and s.peak == 0.0 and not s.beat and s.beat_count == 0
    assert max(s.bands.values()) == 0.0 and float(s.spectrum.max()) == 0.0
    assert s.balance == 0.0 and s.bpm == 0.0


def test_levels_track_amplitude_and_agc_boosts_quiet_sources():
    def level_of(amp, agc):
        core = AudioAnalysis(SR, {"agc": agc})
        s = None
        for i in range(120):
            idx = np.arange(i * BLOCK, (i + 1) * BLOCK)
            s = core.process(amp * np.sin(2 * np.pi * 500 * idx / SR))
        return s.level

    assert level_of(0.5, False) > level_of(0.05, False) > level_of(0.005, False)
    # AGC lifts a very quiet source far above the un-normalised reading
    assert level_of(0.01, True) > level_of(0.01, False) + 0.2
    assert level_of(0.5, True) == pytest.approx(level_of(0.5, False), abs=0.02)


def test_gain_offset_and_sensitivity_calibration():
    def final(settings):
        core = AudioAnalysis(SR, settings)
        s = None
        for i in range(80):
            idx = np.arange(i * BLOCK, (i + 1) * BLOCK)
            s = core.process(0.02 * np.sin(2 * np.pi * 1000 * idx / SR))
        return s

    base = final({"agc": False, "gain": 1.0})
    assert final({"agc": False, "gain": 4.0}).level > base.level + 0.05
    assert final({"agc": False, "offset": 0.2}).level == pytest.approx(min(1.0, base.level + 0.2), abs=0.02)
    assert final({"agc": False, "sensitivity": 1.0}).level > final({"agc": False, "sensitivity": 0.0}).level


def test_smoothing_decay_release_is_monotonic_and_decay_param_slows_it():
    def release_curve(decay):
        core = AudioAnalysis(SR, {"decay": decay, "agc": False})
        for i in range(60):
            idx = np.arange(i * BLOCK, (i + 1) * BLOCK)
            core.process(0.5 * np.sin(2 * np.pi * 100 * idx / SR))
        return [core.process(np.zeros(BLOCK)).bands["bass"] for _ in range(30)]

    fast, slow = release_curve(0.0), release_curve(1.0)
    assert fast[0] > 0.5 and slow[0] > 0.5
    assert all(b <= a + 1e-9 for a, b in zip(slow, slow[1:], strict=False))
    assert slow[10] > fast[10] + 0.15  # larger decay holds the level longer
    assert fast[-1] < 0.05


def test_stereo_balance_and_channel_levels():
    def final(left, right):
        core = AudioAnalysis(SR)
        s = None
        for i in range(60):
            idx = np.arange(i * BLOCK, (i + 1) * BLOCK)
            tone = 0.5 * np.sin(2 * np.pi * 440 * idx / SR)
            s = core.process(np.stack([tone * left, tone * right], axis=1))
        return s

    l_only, r_only, centre = final(1, 0), final(0, 1), final(1, 1)
    assert l_only.balance < -0.95 and l_only.left > 0.6 and l_only.right < 0.05
    assert r_only.balance > 0.95 and r_only.right > 0.6 and r_only.left < 0.05
    assert abs(centre.balance) < 0.02
    assert l_only.stereo["balance"] == l_only.balance
    # a mono (1-D) block counts as centred
    core = AudioAnalysis(SR)
    assert abs(core.process(0.3 * np.sin(np.arange(BLOCK) * 0.1)).balance) < 0.02


def test_core_is_deterministic_and_robust_to_bad_input():
    a, b = AudioAnalysis(SR), AudioAnalysis(SR)
    for i in range(50):
        blk = synth_block("music", i * BLOCK, BLOCK, SR)
        sa, sb = a.process(blk), b.process(blk.copy())
    assert sa.to_dict() == sb.to_dict()
    assert np.array_equal(sa.spectrum, sb.spectrum) and sa.beat_count == sb.beat_count
    bad = np.full((BLOCK, 2), np.nan, dtype=np.float32)
    bad[::7] = np.inf
    s = AudioAnalysis(SR).process(bad)
    assert np.isfinite(s.spectrum).all() and np.isfinite(s.level)
    assert AudioAnalysis(SR).process(np.zeros((0, 2))).seq == 0  # empty block is a no-op
    tiny = AudioAnalysis(SR).process(np.ones(3) * 0.2)  # blocks shorter than the FFT are fine
    assert tiny.active and tiny.waveform.shape == (WAVEFORM_SAMPLES,)
    low_sr = AudioAnalysis(8000)  # high bands clamp to Nyquist
    for i in range(30):
        s = low_sr.process(0.4 * np.sin(2 * np.pi * 440 * np.arange(i * 180, (i + 1) * 180) / 8000))
    assert np.isfinite(s.spectrum).all() and s.bands["low_mid"] > 0.5


def test_snapshot_is_immutable():
    _, snaps = run_analysis("music", 1.5)
    s = snaps[-1]
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.level = 0.3  # type: ignore[misc]
    for arr in (s.spectrum, s.waveform, s.history):
        with pytest.raises(ValueError):
            arr[0] = 1.0
    with pytest.raises(TypeError):
        s.bands["bass"] = 1.0  # type: ignore[index]
    assert s.history.shape[0] == HISTORY_ROWS and set(s.bands) == set(BAND_NAMES)
    assert SILENT.level == 0.0 and not SILENT.active and SILENT.since_beat == BEAT_NEVER


# --------------------------------------------------------------------------- onset / beat / bpm


def beat_times(snaps):
    out = []
    for s in snaps:
        if s.last_beat_at is not None and (not out or s.last_beat_at != out[-1]):
            out.append(s.last_beat_at)
    return out


def test_pulse_train_triggers_one_beat_per_kick():
    _, snaps = run_analysis("pulse", 8.0, bpm=120.0)
    times = beat_times(snaps)
    assert 13 <= len(times) <= 16  # 16 kicks, the first few are swallowed by warm-up
    gaps = np.diff(times)
    assert np.all(gaps > 0.4) and np.all(gaps < 0.62)
    assert abs(float(np.mean(gaps)) - 0.5) < 0.03
    assert snaps[-1].beat_count == len(times)
    flagged = [s for s in snaps if s.beat]
    assert flagged and all(0.0 < s.beat_strength <= 1.0 for s in flagged)
    # `beat` is only true shortly after an onset, and since_beat measures from it
    assert all(s.since_beat <= 0.0601 for s in flagged)
    assert any(not s.beat for s in snaps) and snaps[-1].last_beat_at == times[-1]


def test_steady_tone_and_noise_do_not_beat():
    _, tone = run_analysis("tone", 6.0, tone_hz=440)
    assert tone[-1].beat_count == 0
    rng = np.random.default_rng(3)
    core = AudioAnalysis(SR)
    for _ in range(200):
        s = core.process(rng.uniform(-0.3, 0.3, BLOCK))
    assert s.beat_count <= 1


def test_beat_sensitivity_changes_detection():
    _, strict = run_analysis("music", 8.0, bpm=120.0, settings={"beat_sensitivity": 0.0})
    _, loose = run_analysis("music", 8.0, bpm=120.0, settings={"beat_sensitivity": 1.0})
    assert strict[-1].beat_count <= loose[-1].beat_count
    assert loose[-1].beat_count >= 10


@pytest.mark.parametrize("bpm", [90.0, 120.0, 150.0])
def test_bpm_estimate_pulse_and_music(bpm):
    for pattern in ("pulse", "music"):
        _, snaps = run_analysis(pattern, 12.0, bpm=bpm)
        assert snaps[-1].bpm == pytest.approx(bpm, abs=4.0), (pattern, bpm, snaps[-1].bpm)
    assert run_analysis("tone", 3.0)[1][-1].bpm == 0.0


def test_beat_envelope_helper():
    _, snaps = run_analysis("pulse", 4.0, bpm=120.0)
    flagged = next(s for s in snaps if s.beat)
    assert 0.0 < flagged.beat_envelope(0.2) <= 1.0
    assert SILENT.beat_envelope(0.2) == 0.0
    later = snaps[-1]
    assert later.beat_envelope(0.01) <= later.beat_envelope(0.5)


# --------------------------------------------------------------------------- settings validation


def test_audio_settings_defaults_validation_and_backward_compat():
    d = AudioSettings()
    assert d.enabled is False and d.source == "synthetic" and d.gain == 1.0
    assert EngineSettings().audio == d
    legacy = EngineSettings().model_dump()
    legacy.pop("audio")  # a database written before audio existed
    assert EngineSettings.model_validate(legacy).audio.enabled is False
    for bad in ({"gain": 0.0}, {"gain": 99}, {"sensitivity": 1.5}, {"decay": -0.1},
                {"beat_sensitivity": 2}, {"source": "microphone"}, {"synthetic_bpm": 10},
                {"offset": 0.9}, {"bogus": 1}, {"enabled": True, "source": "file"},
                {"file_path": "a\x00b"}):
        with pytest.raises(ValueError):
            AudioSettings.model_validate(bad)
    ok = AudioSettings.model_validate({"enabled": True, "source": "file", "file_path": " /tmp/x.wav "})
    assert ok.file_path == "/tmp/x.wav"
    assert AudioSettings.model_validate({"device": "  "}).device is None


def test_settings_persist_in_store_and_old_rows_load(tmp_path):
    db = tmp_path / "a.db"
    s = Store(db)
    s.set_settings({"audio": {"enabled": True, "source": "synthetic", "gain": 2.5}})
    s.close()
    s2 = Store(db)
    assert s2.get_settings()["audio"]["gain"] == 2.5 and s2.get_settings()["audio"]["enabled"] is True
    s2._conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('settings', ?)",
                     ('{"id":"settings","target_fps":24.0}',))
    s2._conn.commit()
    s2.close()
    s3 = Store(db)
    assert s3.get_settings()["target_fps"] == 24.0 and s3.get_settings()["audio"]["enabled"] is False
    s3.close()


# --------------------------------------------------------------------------- analyzer lifecycle


def wait_for(cond, timeout=4.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def audio_threads():
    return [t for t in threading.enumerate() if t.name == "chromaflow-audio" and t.is_alive()]


def test_analyzer_disabled_is_silent_and_threadless():
    an = AudioAnalyzer()
    assert an.snapshot() is SILENT and not audio_threads()
    an.apply_settings({"enabled": False})
    assert an.status()["state"] == "disabled" and not an.status()["enabled"]
    assert an.compact_status()["level"] == 0.0 and not audio_threads()
    an.close()
    an.close()  # idempotent


def test_analyzer_synthetic_thread_start_stop_and_restart():
    an = AudioAnalyzer()
    try:
        an.apply_settings({"enabled": True, "source": "synthetic", "synthetic_pattern": "tone",
                           "synthetic_tone_hz": 1000.0})
        assert wait_for(lambda: an.snapshot().active)
        assert len(audio_threads()) == 1
        st = an.status()
        assert st["state"] == "running" and st["source"] == "synthetic" and st["last_error"] is None
        assert wait_for(lambda: an.status()["frames"] > 3)
        assert an.status()["snapshot"]["bands"]["mid"] > 0.5
        assert wait_for(lambda: an.status()["analysis_hz"] > 10)  # ~45 Hz in practice
        first = audio_threads()[0]
        # live tuning (gain etc.) does not restart the worker
        an.apply_settings({"enabled": True, "source": "synthetic", "synthetic_pattern": "tone",
                           "synthetic_tone_hz": 1000.0, "gain": 2.0})
        assert audio_threads() == [first]
        # changing the signal restarts it with a single fresh worker
        an.apply_settings({"enabled": True, "source": "synthetic", "synthetic_pattern": "tone",
                           "synthetic_tone_hz": 80.0})
        assert wait_for(lambda: an.snapshot().active and band_peak(an.snapshot()) == "bass")
        assert len(audio_threads()) == 1 and audio_threads()[0] is not first
        an.apply_settings({"enabled": False})
        assert wait_for(lambda: not audio_threads())
        assert an.snapshot() is SILENT and an.status()["state"] == "disabled"
    finally:
        an.close()
    assert not audio_threads()


def test_analyzer_close_stops_everything_and_stale_snapshot_goes_silent():
    now = [100.0]
    an = AudioAnalyzer(clock=lambda: now[0])
    try:
        an.apply_settings({"enabled": True, "source": "synthetic"})
        assert wait_for(lambda: an._snapshot.active)
        assert an.snapshot().active
        now[0] += AudioAnalyzer.STALE_AFTER_S + 5.0  # no fresh block for a long time
        assert an.snapshot() is SILENT
    finally:
        an.close()
    assert not audio_threads() and an.snapshot() is SILENT


def test_device_source_without_sounddevice_reports_clear_error():
    def missing():
        from chromaflow.audio import AudioUnavailable

        raise AudioUnavailable("audio capture needs the optional 'sounddevice' package")

    an = AudioAnalyzer(sounddevice_loader=missing)
    try:
        an.apply_settings({"enabled": True, "source": "device"})
        assert wait_for(lambda: an.status()["state"] == "error")
        st = an.status()
        assert "sounddevice" in st["last_error"] and st["running"] is False
        assert an.snapshot() is SILENT
        devs = an.list_devices()
        assert devs["available"] is False and devs["devices"] == [] and "sounddevice" in devs["error"]
    finally:
        an.close()
    assert wait_for(lambda: not audio_threads())


class FakeSD:
    """Minimal stand-in for the sounddevice module."""

    def __init__(self, devices):
        self._devices = devices
        self.default = types.SimpleNamespace(device=(0, None))
        self.streams: list[FakeSD.InputStream] = []
        sd = self

        class InputStream:
            def __init__(self, **kw):
                self.kw = kw
                self.started = self.closed = False
                sd.streams.append(self)

            def start(self):
                self.started = True

            def stop(self):
                self.started = False

            def close(self):
                self.closed = True

        self.InputStream = InputStream

    def query_devices(self, device=None, kind=None):
        if device is None:
            return self._devices
        if isinstance(device, int):
            return self._devices[device]
        for d in self._devices:
            if device in d["name"]:
                return d
        raise ValueError("no such device")


def test_device_source_no_capture_device_is_graceful():
    sd = FakeSD([{"name": "HDMI out", "max_input_channels": 0, "default_samplerate": 48000.0}])
    an = AudioAnalyzer(sounddevice_loader=lambda: sd)
    try:
        an.apply_settings({"enabled": True, "source": "device"})
        assert wait_for(lambda: an.status()["state"] == "error")
        assert "no audio capture device" in an.status()["last_error"]
        assert an.list_devices() == {"available": True, "devices": [], "default": None, "error": None}
        assert not sd.streams
        an.apply_settings({"enabled": True, "source": "device", "device": "Missing"})
    finally:
        an.close()


def test_errored_source_is_retried_only_on_explicit_apply():
    sd = FakeSD([])
    an = AudioAnalyzer(sounddevice_loader=lambda: sd)
    cfg = {"enabled": True, "source": "device"}
    try:
        an.apply_settings(cfg)
        assert wait_for(lambda: an.status()["state"] == "error")
        sd._devices.append({"name": "Mic", "max_input_channels": 1, "default_samplerate": 44100.0})
        an.apply_settings(cfg)  # passive re-application (engine revision change): no retry storm
        time.sleep(0.2)
        assert an.status()["state"] == "error" and not sd.streams
        an.apply_settings(cfg, retry=True)  # explicit user action: try again, now succeeds
        assert wait_for(lambda: sd.streams and sd.streams[0].started)
        assert an.status()["last_error"] is None
    finally:
        an.close()
    assert not audio_threads()


def test_device_source_captures_through_callback_and_closes_stream():
    sd = FakeSD([{"name": "Loopback", "max_input_channels": 2, "default_samplerate": 48000.0},
                 {"name": "USB Mic", "max_input_channels": 1, "default_samplerate": 44100.0}])
    an = AudioAnalyzer(sounddevice_loader=lambda: sd)
    try:
        assert [d["name"] for d in an.list_devices()["devices"]] == ["Loopback", "USB Mic"]
        assert an.list_devices()["devices"][0]["default"] is True
        an.apply_settings({"enabled": True, "source": "device", "device": "USB Mic"})
        assert wait_for(lambda: sd.streams and sd.streams[0].started)
        stream = sd.streams[0]
        assert stream.kw["samplerate"] == 44100 and stream.kw["channels"] == 1
        cb = stream.kw["callback"]
        for i in range(40):
            idx = np.arange(i * BLOCK, (i + 1) * BLOCK)
            cb((0.5 * np.sin(2 * np.pi * 3500 * idx / 44100)).astype(np.float32)[:, None], BLOCK, None, None)
        snap = an.snapshot()
        assert snap.active and band_peak(snap) == "high_mid"
        assert an.status()["device"] == "USB Mic" and an.status()["state"] == "running"
    finally:
        an.close()
    assert sd.streams[0].closed and not audio_threads()


def write_wav(path, samples, sr=SR, width=2, channels=2):
    pcm = np.clip(samples, -1, 1)
    if width == 2:
        data = (pcm * 32767).astype("<i2").tobytes()
    elif width == 3:
        v = (pcm * 8388607).astype("<i4")
        data = b"".join(int(x).to_bytes(4, "little", signed=True)[:3] for x in v.ravel())
    else:
        data = ((pcm * 127) + 128).astype(np.uint8).tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(sr)
        w.writeframes(data)


@pytest.mark.parametrize("width", [1, 2, 3])
def test_file_source_streams_pcm_wav_and_loops(tmp_path, width):
    path = tmp_path / "tone.wav"
    idx = np.arange(SR // 2)
    tone = 0.5 * np.sin(2 * np.pi * 80 * idx / SR)
    write_wav(path, np.stack([tone, tone], axis=1), width=width)
    an = AudioAnalyzer(threaded=False)
    an.apply_settings({"enabled": True, "source": "file", "file_path": str(path), "file_loop": True})
    assert an.status()["state"] == "running" and an.status()["device"] == "file:tone.wav"
    snap = an.advance(1.2)  # longer than the 0.5 s file: loops seamlessly
    assert band_peak(snap) == "bass" and snap.level > 0.5
    # no loop: playback ends, the meters decay to zero and the state says so
    an.apply_settings({"enabled": True, "source": "file", "file_path": str(path), "file_loop": False})
    an.advance(0.4)
    assert an._source.ended is False
    snap = an.advance(2.0)
    assert an._source.ended and snap.level < 0.05
    an.close()


def test_file_source_errors_are_clear(tmp_path):
    an = AudioAnalyzer(threaded=False)
    an.apply_settings({"enabled": True, "source": "file", "file_path": str(tmp_path / "nope.wav")})
    st = an.status()
    assert st["state"] == "error" and "not found" in st["last_error"] and an.snapshot() is SILENT
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"this is not audio")
    an.apply_settings({"enabled": True, "source": "file", "file_path": str(bad)})
    assert an.status()["state"] == "error" and "PCM WAV" in an.status()["last_error"]
    empty = tmp_path / "empty.wav"
    write_wav(empty, np.zeros((0, 2)))
    an.apply_settings({"enabled": True, "source": "file", "file_path": str(empty)})
    assert "no samples" in an.status()["last_error"]
    an.apply_settings({"enabled": False})
    assert an.status()["last_error"] is None and an.status()["state"] == "disabled"
    an.apply_settings({"enabled": "garbage"})  # invalid settings never raise
    assert "invalid audio settings" in an.status()["last_error"]


def test_manual_analyzer_advance_matches_pure_core():
    an = AudioAnalyzer(threaded=False)
    an.apply_settings({"enabled": True, "source": "synthetic", "synthetic_pattern": "pulse",
                       "synthetic_bpm": 120.0})
    snap = an.advance(5.0)
    assert snap.beat_count >= 7 and snap.bpm == pytest.approx(120.0, abs=5.0)
    assert an.snapshot().seq == snap.seq
    assert not audio_threads()


def test_synthetic_test_override_expires_and_is_not_persisted():
    now = [10.0]
    an = AudioAnalyzer(clock=lambda: now[0], threaded=False)
    an.apply_settings({"enabled": False})
    an.start_synthetic_test(pattern="tone", tone_hz=1000.0, duration_s=5.0)
    st = an.status(arrays=False)
    assert st["enabled"] and st["persisted_enabled"] is False and st["test_override"]["remaining_s"] == 5.0
    assert band_peak(an.advance(1.0)) == "mid"
    now[0] += 6.0
    assert an.snapshot() is SILENT  # override expired -> back to the persisted (disabled) settings
    assert an.status()["test_override"] is None and not an.status()["enabled"]
    an.start_synthetic_test(duration_s=30.0)
    an.stop_synthetic_test()
    assert an.snapshot() is SILENT


# --------------------------------------------------------------------------- API


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture
def client(store):
    eng = Engine(store, send_enabled=False, audio=AudioAnalyzer(threaded=False))
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)
    with TestClient(app) as c:
        c.engine = eng
        yield c


def test_api_audio_settings_get_put_validation(client):
    r = client.get("/api/audio/settings")
    assert r.status_code == 200 and r.json()["enabled"] is False and r.json()["source"] == "synthetic"
    r = client.put("/api/audio/settings", json={"gain": 2.0, "decay": 0.8})
    assert r.status_code == 200 and r.json()["gain"] == 2.0 and r.json()["enabled"] is False
    assert client.get("/api/audio/settings").json()["decay"] == 0.8
    # partial updates merge; invalid ones are rejected without changing anything
    assert client.put("/api/audio/settings", json={"gain": 99}).status_code == 400
    assert client.put("/api/audio/settings", json={"nonsense": 1}).status_code == 400
    assert client.put("/api/audio/settings", json={"source": "file", "enabled": True}).status_code == 400
    assert client.get("/api/audio/settings").json()["gain"] == 2.0
    # the general settings endpoint carries the nested audio block, and merges partial audio patches
    s = client.get("/api/settings").json()
    assert s["audio"]["gain"] == 2.0 and "password" in s["mqtt"]
    assert client.put("/api/settings", json={"audio": {"sensitivity": 0.9}}).json()["audio"]["gain"] == 2.0
    assert client.get("/api/audio/settings").json()["sensitivity"] == 0.9


def test_api_audio_apply_live_status_and_synthetic_test(client):
    st = client.get("/api/audio/status").json()
    assert st["enabled"] is False and st["state"] == "disabled" and st["snapshot"]["level"] == 0.0
    assert len(st["snapshot"]["spectrum"]) == SPECTRUM_BINS and len(st["snapshot"]["waveform"]) == 128
    r = client.put("/api/audio/settings", json={"enabled": True, "source": "synthetic",
                                                "synthetic_pattern": "tone", "synthetic_tone_hz": 1000})
    assert r.json()["enabled"] is True
    st = client.get("/api/audio/status").json()
    assert st["enabled"] and st["state"] == "running" and st["source"] == "synthetic"
    client.engine.audio.advance(2.0)  # manual analyzer in tests: drive deterministically
    st = client.get("/api/audio/status").json()
    assert st["snapshot"]["bands"]["mid"] > 0.7 and st["snapshot"]["level"] > 0.5
    client.put("/api/audio/settings", json={"enabled": False})
    assert client.get("/api/audio/status").json()["enabled"] is False
    # temporary synthetic calibration signal: validated, not persisted, cancellable
    assert client.post("/api/audio/synthetic", json={"bpm": 5}).status_code == 422
    r = client.post("/api/audio/synthetic", json={"pattern": "pulse", "bpm": 100, "duration_s": 5})
    assert r.status_code == 200 and r.json()["enabled"] and r.json()["test_override"]["remaining_s"] > 0
    assert client.get("/api/audio/settings").json()["enabled"] is False
    r = client.delete("/api/audio/synthetic")
    assert r.json()["test_override"] is None and r.json()["enabled"] is False


def test_api_audio_devices_without_hardware(client):
    r = client.get("/api/audio/devices")
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"available", "devices", "error"}
    assert isinstance(body["devices"], list)
    if not body["available"]:
        assert body["devices"] == [] and body["error"]


def test_api_diagnostics_state_and_settings_expose_compact_audio_without_secrets(client):
    client.put("/api/audio/settings", json={"enabled": True, "source": "synthetic"})
    client.engine.audio.advance(1.0)
    diag = client.get("/api/diagnostics").json()
    assert diag["audio"]["enabled"] and "spectrum" not in diag["audio"]["snapshot"]
    state = client.get("/api/engine/state").json()
    au = state["audio"]
    assert au["enabled"] and len(au["bands"]) == 5 and "spectrum" not in au
    assert {"level", "beat", "bpm", "balance", "state", "last_error"} <= set(au)
    assert "api_token" not in str(client.get("/api/audio/status").json())
    ws_state = None
    with client.websocket_connect("/ws/state") as ws:
        ws_state = ws.receive_json()
    assert ws_state["audio"]["enabled"] is True


def test_api_requires_token_for_remote_clients(store):
    store.set_settings({"api_token": "s3cret"})
    eng = Engine(store, send_enabled=False, audio=AudioAnalyzer(threaded=False))
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)
    with TestClient(app, client=("203.0.113.9", 5000)) as remote:
        assert remote.get("/api/audio/status").status_code == 403
        assert remote.put("/api/audio/settings", json={"enabled": True}).status_code == 403
        ok = remote.get("/api/audio/status", headers={"X-API-Token": "s3cret"})
        assert ok.status_code == 200 and "s3cret" not in ok.text


# --------------------------------------------------------------------------- engine / preview wiring

EFFECT = {"id": "fx-audio", "name": "Audio test", "coordinate_mode": "group", "loop_duration": 10.0,
          "layers": [{"type": "audio_energy", "params": {"source": "level", "base": 0.0, "reactivity": 2.0},
                      "palette": [{"pos": 0.0, "color": "#ffffff"}, {"pos": 1.0, "color": "#ffffff"}]}]}


def make_room(store):
    store.put("devices", {"id": "d1", "name": "Dev", "protocol": "ddp", "host": "127.0.0.1",
                          "port": 4048, "pixel_count": 4, "output_enabled": False})
    store.put("fixtures", {"id": "f1", "name": "Strip", "device_id": "d1", "profile": "pixel-rgb",
                           "pixel_count": 4})
    store.put("spaces", {"id": "room", "name": "Room", "width": 4, "height": 3, "depth": 4})
    store.put("placements", {"id": "p1", "fixture_id": "f1", "space_id": "room", "position": [2, 2, 0.2],
                             "geometry": {"type": "strip", "length": 3}})
    store.put("groups", {"id": "g1", "name": "All", "members": [{"fixture_id": "f1"}]})
    store.put("effects", EFFECT)
    store.put("scenes", {"id": "s1", "name": "S", "assignments": [
        {"group_id": "g1", "effect_id": "fx-audio", "priority": 0, "brightness": 1.0}]})


def test_engine_ticks_and_previews_with_audio_disabled(store):
    make_room(store)
    eng = Engine(store, send_enabled=False, audio=AudioAnalyzer(threaded=False))
    eng.activate_scene("s1")
    for i in range(5):
        eng.tick(eng.clock() + i * 0.05)
    assert eng.frames_rendered >= 1 and eng.last_loop_error is None
    assert float(eng.last_linear["f1"].max()) == 0.0  # silence + base 0 -> deterministic black
    pre = eng.compositor.render_preview(store.get("scenes", "s1"), 1.0)
    assert pre["fixtures"]["f1"] == [0, 0, 0]
    iso = eng.compositor.render_effect_isolated(EFFECT, ["g1"], 0.0)
    assert iso["fixtures"]["f1"] == [0, 0, 0]
    assert eng.state()["audio"]["enabled"] is False
    # an exploding analyzer must not break the render loop
    eng.audio.snapshot = lambda now=None: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
    eng.tick(eng.clock() + 1.0)
    assert eng.last_loop_error is None


def test_engine_shares_one_audio_snapshot_per_tick_and_effects_react(store):
    make_room(store)
    an = AudioAnalyzer(threaded=False)
    eng = Engine(store, send_enabled=False, audio=an)
    eng.activate_scene("s1")
    store.set_settings({"audio": {"enabled": True, "source": "synthetic", "synthetic_pattern": "tone",
                                  "synthetic_tone_hz": 500.0}})
    eng.tick()  # picks up the changed settings and starts the (manual) analyzer
    assert an.status()["state"] == "running"
    an.advance(1.5)
    seen = []
    orig = eng.compositor.render_scene

    def spy(scene, t, overrides=None, audio=None):
        seen.append(audio)
        return orig(scene, t, overrides, audio)

    eng.compositor.render_scene = spy  # type: ignore[method-assign]
    eng.tick(eng.clock() + 0.1)
    assert len(seen) == 1 and seen[0] is not None and seen[0].level > 0.5
    assert float(eng.last_linear["f1"].max()) > 0.2
    # previews and live effects use the *current* snapshot without being handed one
    pre = eng.compositor.render_preview(store.get("scenes", "s1"), 0.5)
    assert max(pre["fixtures"]["f1"]) > 40
    live = eng.compositor.render_live_effect(EFFECT, ["f1"], 0.5)
    assert float(live["f1"].max()) > 0.2
    # disabling audio returns the effects to their deterministic idle (black) state
    store.set_settings({"audio": {"enabled": False}})
    eng.tick(eng.clock() + 0.2)
    assert float(eng.last_linear["f1"].max()) == 0.0


def test_engine_loop_start_stop_closes_audio_without_leaks(store):
    import asyncio

    make_room(store)
    store.set_settings({"audio": {"enabled": True, "source": "synthetic"}})

    async def go():
        an = AudioAnalyzer()
        eng = Engine(store, send_enabled=False, audio=an)
        eng.start_loop()
        for _ in range(100):
            await asyncio.sleep(0.02)
            if an.snapshot().active:
                break
        assert an.snapshot().active and len(audio_threads()) == 1
        await eng.stop_loop()
        assert not audio_threads() and an.snapshot() is SILENT

    asyncio.run(go())


def test_app_lifespan_starts_enabled_audio_and_stops_it_on_shutdown(store):
    store.set_settings({"audio": {"enabled": True, "source": "synthetic"}})
    eng = Engine(store, send_enabled=False)
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)
    with TestClient(app) as c:
        assert wait_for(lambda: c.get("/api/audio/status").json()["state"] == "running")
        assert len(audio_threads()) == 1
    assert wait_for(lambda: not audio_threads())
    assert eng.audio.snapshot() is SILENT


def test_effect_render_accepts_audio_kwarg_and_default_is_silence():
    coords = np.random.default_rng(0).random((20, 3))
    eff = {"loop_duration": 10, "layers": [{"type": "audio_energy", "params": {}}]}
    a = fx.render_effect(eff, coords, 1.0)
    b = fx.render_effect(eff, coords, 1.0, None, SILENT)
    c = fx.render_effect(eff, coords, 1.0, audio=None)
    assert np.array_equal(a, b) and np.array_equal(a, c)
    _, snaps = run_analysis("music", 3.0)
    assert not np.array_equal(a, fx.render_effect(eff, coords, 1.0, audio=snaps[-1]))


# =========================================================================== snapclient source

FAKE_SCRIPT = '''#!{python}
import json, os, signal, sys, time
cfg = json.load(open(os.path.abspath(__file__) + ".json"))
with open(cfg["args_file"], "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
with open(cfg["pid_file"], "a") as f:
    f.write(str(os.getpid()) + "\\n")
if cfg.get("ignore_term"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
pcm = open(cfg["pcm"], "rb").read() if cfg.get("pcm") else b""
out = sys.stdout.buffer
chunk, pos, started = cfg.get("chunk", 4001), 0, time.time()
while pcm:
    out.write(pcm[pos:pos + chunk]); out.flush()
    pos = (pos + chunk) % len(pcm)
    time.sleep(cfg.get("interval", 0.004))
    if cfg.get("exit_after") is not None and time.time() - started > cfg["exit_after"]:
        sys.exit(cfg.get("exit_code", 3))
if cfg.get("exit_after") is not None:
    time.sleep(cfg["exit_after"]); sys.exit(cfg.get("exit_code", 3))
while True:
    time.sleep(0.05)
'''


def encode_pcm(x: np.ndarray, bits: int) -> bytes:
    """float (n, ch) in -1..1 -> little-endian signed PCM (24-bit in a 32-bit container, as Snapcast)."""
    x = np.clip(np.asarray(x, dtype=float), -1.0, 1.0)
    if bits == 16:
        return np.round(x * 32767.0).astype("<i2").tobytes()
    if bits == 24:
        return np.round(x * 8388607.0).astype("<i4").tobytes()
    return np.round(x * 2147483647.0).astype("<i4").tobytes()


def tone_pcm(hz=1000.0, bits=16, channels=2, sr=48000, seconds=1.0, amp=0.5, left_only=False):
    t = np.arange(int(sr * seconds)) / sr
    s = amp * np.sin(2 * np.pi * hz * t)
    cols = [s] if channels == 1 else [s, np.zeros_like(s) if left_only else s]
    return encode_pcm(np.stack(cols, axis=1), bits)


class Fake:
    def __init__(self, tmp_path, **cfg):
        self.path = tmp_path / "fake-snapclient"
        self.args_file = tmp_path / "args.txt"
        self.pid_file = tmp_path / "pids.txt"
        pcm = cfg.pop("pcm_bytes", None)
        if pcm is not None:
            (tmp_path / "audio.pcm").write_bytes(pcm)
            cfg["pcm"] = str(tmp_path / "audio.pcm")
        cfg.update(args_file=str(self.args_file), pid_file=str(self.pid_file))
        self.path.write_text(FAKE_SCRIPT.format(python=sys.executable))
        self.path.chmod(self.path.stat().st_mode | stat.S_IXUSR)
        (tmp_path / "fake-snapclient.json").write_text(json.dumps(cfg))

    @property
    def starts(self) -> int:
        return len(self.args_file.read_text().splitlines()) if self.args_file.exists() else 0

    @property
    def pids(self) -> list[int]:
        return [int(x) for x in self.pid_file.read_text().split()] if self.pid_file.exists() else []

    def args(self, i=-1) -> list[str]:
        return json.loads(self.args_file.read_text().splitlines()[i])


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # pragma: no cover
        return True
    try:  # a zombie still answers kill(0); it is not "alive"
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def snap_cfg(binary, **kw):
    cfg = {"enabled": True, "source": "snapclient", "snapcast_host": "192.168.88.17", "snapcast_port": 1704,
           "snapcast_binary": str(binary), "snapcast_instance": 2}
    cfg.update(kw)
    return cfg


@pytest.fixture(autouse=True)
def _no_snapclient_env(monkeypatch):
    monkeypatch.delenv(SNAPCLIENT_ENV, raising=False)


# --------------------------------------------------------------------------- settings


def test_snapclient_settings_defaults_and_backward_compat():
    d = AudioSettings()
    assert (d.snapcast_host, d.snapcast_port, d.snapcast_instance) == ("127.0.0.1", 1704, 1)
    assert (d.snapcast_sample_rate, d.snapcast_bits, d.snapcast_channels) == (48000, 16, 2)
    assert d.snapcast_binary == "snapclient" and d.source == "synthetic"
    # settings written before the snapclient source existed still load with defaults
    old = {k: v for k, v in d.model_dump().items() if not k.startswith("snapcast_")}
    assert AudioSettings.model_validate(old) == d
    ok = AudioSettings.model_validate({
        "enabled": True, "source": "snapclient", "snapcast_host": " 192.168.88.17 ", "snapcast_port": 1704,
        "snapcast_instance": 3, "snapcast_sample_rate": 44100, "snapcast_bits": 24, "snapcast_channels": 1,
        "snapcast_binary": " /usr/bin/snapclient "})
    assert ok.snapcast_host == "192.168.88.17" and ok.snapcast_binary == "/usr/bin/snapclient"
    assert AudioSettings.model_validate({"snapcast_host": "snap.local"}).snapcast_host == "snap.local"
    assert AudioSettings.model_validate({"snapcast_host": "[::1]"}).snapcast_host == "::1"
    assert AudioSettings.model_validate({"snapcast_binary": " "}).snapcast_binary is None
    assert EngineSettings().audio == d


@pytest.mark.parametrize("bad", [
    {"snapcast_host": "a\x00b"}, {"snapcast_host": "x" * 256}, {"snapcast_host": "bad host"},
    {"snapcast_host": "-oops"}, {"snapcast_host": "a;b"}, {"snapcast_host": "::zz"},
    {"snapcast_host": "", "enabled": True, "source": "snapclient"},
    {"snapcast_port": 0}, {"snapcast_port": 65536}, {"snapcast_port": "x"},
    {"snapcast_instance": 0}, {"snapcast_instance": 256},
    {"snapcast_sample_rate": 7999}, {"snapcast_sample_rate": 192001},
    {"snapcast_bits": 8}, {"snapcast_bits": 20}, {"snapcast_channels": 0}, {"snapcast_channels": 6},
    {"snapcast_binary": "a\x00b"}, {"snapcast_binary": "x" * 513}, {"source": "snapserver"},
])
def test_snapclient_settings_rejects_invalid(bad):
    with pytest.raises(ValueError):
        AudioSettings.model_validate(bad)


def test_snapclient_host_only_required_when_enabled():
    assert AudioSettings.model_validate({"snapcast_host": "", "source": "snapclient"}).snapcast_host == ""
    assert AudioSettings.model_validate({"source": "snapclient", "enabled": True}).snapcast_host == "127.0.0.1"


def test_snapclient_argv_and_binary_resolution(monkeypatch):
    cfg = AudioSettings.model_validate(snap_cfg("/opt/snapclient")).model_dump()
    assert snapclient_argv("/opt/snapclient", cfg) == [
        "/opt/snapclient", "--host", "192.168.88.17", "--port", "1704", "--instance", "2",
        "--logsink", "null", "--player", "file:filename=stdout"]
    from chromaflow.audio import resolve_snapclient_binary
    assert resolve_snapclient_binary(cfg) == "/opt/snapclient"
    assert resolve_snapclient_binary({}) == "snapclient"
    monkeypatch.setenv(SNAPCLIENT_ENV, "/env/snapclient")
    assert resolve_snapclient_binary(cfg) == "/env/snapclient"


# --------------------------------------------------------------------------- PCM decode / framing


@pytest.mark.parametrize("bits", [16, 24, 32])
@pytest.mark.parametrize("channels", [1, 2])
def test_decode_pcm_round_trips_little_endian_signed(bits, channels):
    rng = np.random.default_rng(bits + channels)
    x = rng.uniform(-0.9, 0.9, size=(257, channels))
    raw = encode_pcm(x, bits)
    assert len(raw) == 257 * pcm_frame_bytes(bits, channels)
    y = decode_pcm(raw, bits, channels)
    assert y.shape == (257, channels) and y.dtype == np.float32
    assert np.abs(y - x).max() < (2e-4 if bits == 16 else 1e-5)
    extra = decode_pcm(raw + b"\x01", bits, channels)  # trailing partial frame dropped
    assert np.array_equal(extra, y)
    assert decode_pcm(b"", bits, channels).shape == (0, channels)


def test_decode_pcm_extremes_and_24bit_container():
    assert decode_pcm(np.array([-32768, 32767, 0], "<i2").tobytes(), 16, 1)[:, 0].tolist() == [
        -1.0, 32767 / 32768.0, 0.0]
    raw = np.array([-8388608, 8388607, 0], "<i4").tobytes()
    assert decode_pcm(raw, 24, 1)[:, 0].tolist() == [-1.0, 8388607 / 8388608.0, 0.0]
    # junk in the container's top byte (not sign extension) must not change the 24-bit value
    junk = np.array([0x7F000000 | 0x000100, 0x55FFFFFF], "<i4").tobytes()
    assert decode_pcm(junk, 24, 1)[:, 0].tolist() == [256 / 8388608.0, -1 / 8388608.0]
    assert decode_pcm(np.array([-2**31, 2**31 - 1], "<i4").tobytes(), 32, 1)[:, 0].tolist() == [-1.0, 1.0]


def test_pcm_framer_aligns_partial_chunks_to_frames_and_blocks():
    x = np.random.default_rng(1).uniform(-0.8, 0.8, size=(1000, 2))
    raw = encode_pcm(x, 24)
    framer = PcmFramer(24, 2, 128)
    out, pos = [], 0
    for n in (1, 3, 7, 5, 64, 1000, 3, 2):  # chunks that split samples and frames arbitrarily
        out += framer.push(raw[pos:pos + n])
        pos += n
    out += framer.push(raw[pos:])
    assert all(b.shape == (128, 2) for b in out) and len(out) == 1000 // 128
    assert framer.pending_bytes == (1000 - 7 * 128) * 8
    joined = np.concatenate(out)
    assert np.abs(joined - x[:len(joined)]).max() < 1e-5


# --------------------------------------------------------------------------- analyzer with a fake binary


def make_analyzer(**kw):
    an = AudioAnalyzer(**kw)
    an.RECONNECT_S = (0.05, 0.2)
    return an


@pytest.mark.parametrize("bits", [16, 24, 32])
@pytest.mark.parametrize("channels", [1, 2])
def test_snapclient_tone_level_band_and_stereo(tmp_path, bits, channels):
    fake = Fake(tmp_path, pcm_bytes=tone_pcm(1000.0, bits, channels))
    an = make_analyzer()
    try:
        an.apply_settings(snap_cfg(fake.path, snapcast_bits=bits, snapcast_channels=channels))
        assert wait_for(lambda: an.status()["state"] == "running" and an.snapshot().level > 0.5, 8)
        st = an.status()
        s = an.snapshot()
        assert band_peak(s) == "mid" and s.bands["mid"] > 0.7 and s.level > 0.5
        assert abs(s.balance) < 0.1 and s.left > 0.4 and s.right > 0.4
        sc = st["snapclient"]
        assert st["source"] == "snapclient" and st["sample_rate"] == 48000
        assert st["device"] == "snapclient 192.168.88.17:1704"
        assert sc["kind"] == "snapclient" and sc["host"] == "192.168.88.17" and sc["port"] == 1704
        assert sc["instance"] == 2 and sc["bits"] == bits and sc["channels"] == channels
        assert sc["connected"] and sc["process_running"] and sc["bytes"] > 0 and sc["frames"] > 0
        assert sc["pid"] == fake.pids[-1] and st["last_error"] is None
        assert len(audio_threads()) == 1
        # real command line, no shell
        assert fake.args() == ["--host", "192.168.88.17", "--port", "1704", "--instance", "2",
                               "--logsink", "null", "--player", "file:filename=stdout"]
    finally:
        an.close()
    assert not audio_threads() and not pid_alive(fake.pids[-1])


def test_snapclient_stereo_balance_left_only(tmp_path):
    fake = Fake(tmp_path, pcm_bytes=tone_pcm(300.0, 16, 2, left_only=True))
    an = make_analyzer()
    try:
        an.apply_settings(snap_cfg(fake.path))
        assert wait_for(lambda: an.snapshot().active and an.snapshot().level > 0.4, 8)
        assert wait_for(lambda: an.snapshot().balance < -0.8, 4)
        s = an.snapshot()
        assert s.left > 0.4 and s.right < 0.1 and band_peak(s) == "low_mid"
    finally:
        an.close()


def test_snapclient_partial_odd_chunks_still_decode_aligned(tmp_path):
    # 3-byte chunks never align to the 8-byte 24-bit stereo frame
    fake = Fake(tmp_path, pcm_bytes=tone_pcm(1000.0, 24, 2, seconds=0.5), chunk=3001, interval=0.002)
    an = make_analyzer()
    try:
        an.apply_settings(snap_cfg(fake.path, snapcast_bits=24))
        assert wait_for(lambda: an.snapshot().active and an.snapshot().bands["mid"] > 0.7, 8)
        assert an.status()["snapclient"]["bytes"] > 3001
    finally:
        an.close()


def test_snapclient_env_binary_overrides_setting(tmp_path, monkeypatch):
    fake = Fake(tmp_path, pcm_bytes=tone_pcm(1000.0))
    monkeypatch.setenv(SNAPCLIENT_ENV, str(fake.path))
    an = make_analyzer()
    try:
        an.apply_settings(snap_cfg("/nonexistent/snapclient"))
        assert wait_for(lambda: an.status()["state"] == "running", 8)
        assert an.status()["snapclient"]["binary"] == str(fake.path)
    finally:
        an.close()


def test_snapclient_missing_binary_reports_install_hint_and_never_crashes(tmp_path):
    an = make_analyzer()
    try:
        an.apply_settings(snap_cfg(tmp_path / "nope"))
        assert wait_for(lambda: an.status()["state"] == "error", 4)
        st = an.status()
        assert "snapclient" in st["last_error"] and "apt install snapclient" in st["last_error"]
        assert st["running"] is False and an.snapshot() is SILENT
        assert wait_for(lambda: not audio_threads())  # setup problem: no spinning respawn loop
        an.apply_settings(snap_cfg(tmp_path / "nope"))  # passive re-apply keeps the error
        assert an.status()["state"] == "error"
        fake = Fake(tmp_path, pcm_bytes=tone_pcm(1000.0))
        an.apply_settings(snap_cfg(fake.path), retry=True)  # fixed config recovers
        assert wait_for(lambda: an.status()["state"] == "running" and an.status()["last_error"] is None, 8)
    finally:
        an.close()


def test_snapclient_non_executable_binary_is_a_clear_error(tmp_path):
    f = tmp_path / "plain"
    f.write_text("x")
    an = make_analyzer()
    try:
        an.apply_settings(snap_cfg(f))
        assert wait_for(lambda: an.status()["state"] == "error", 4)
        assert "snapclient" in an.status()["last_error"]
    finally:
        an.close()


def test_snapclient_crash_restarts_with_backoff_and_recovers(tmp_path):
    fake = Fake(tmp_path, pcm_bytes=tone_pcm(1000.0, seconds=0.2), exit_after=0.15, exit_code=7)
    an = make_analyzer()
    try:
        an.apply_settings(snap_cfg(fake.path))
        assert wait_for(lambda: fake.starts >= 3, 10)
        assert wait_for(lambda: an.status()["snapclient"]["restarts"] >= 2, 5)
        sc = an.status()["snapclient"]
        assert sc["last_exit_code"] == 7
        assert wait_for(lambda: an.status()["state"] in ("running", "error"))
        pids = fake.pids
        assert len(set(pids)) == len(pids)
        assert all(not pid_alive(p) for p in pids[:-1])  # previous incarnations are reaped
    finally:
        an.close()
    assert all(not pid_alive(p) for p in fake.pids)
    assert not audio_threads()


def test_snapclient_exit_reports_error_then_clears_when_audio_returns(tmp_path):
    fake = Fake(tmp_path, exit_after=0.05, exit_code=2)  # exits at once without audio
    an = make_analyzer()
    an.RECONNECT_S = (0.3, 0.3)
    try:
        an.apply_settings(snap_cfg(fake.path))
        assert wait_for(lambda: an.status()["state"] == "error", 5)
        st = an.status()
        assert "exited" in st["last_error"] and "code 2" in st["last_error"] and an.snapshot() is SILENT
        assert wait_for(lambda: fake.starts >= 2, 5)  # backoff restart
        Fake(tmp_path, pcm_bytes=tone_pcm(1000.0))  # now it works
        assert wait_for(lambda: an.status()["state"] == "running" and an.status()["last_error"] is None, 8)
        assert an.status()["snapclient"]["connected"]
    finally:
        an.close()


def test_snapclient_running_but_silent_process_is_reported_and_recovers(tmp_path):
    fake = Fake(tmp_path)  # alive, writes nothing
    an = make_analyzer()
    an.SNAP_NO_DATA_S = 0.4
    try:
        an.apply_settings(snap_cfg(fake.path))
        assert wait_for(lambda: an.status()["state"] == "error", 5)
        assert "no audio" in an.status()["last_error"] and not an.status()["snapclient"]["connected"]
        assert an.status()["snapclient"]["process_running"]
    finally:
        an.close()
    assert not pid_alive(fake.pids[-1])


def test_snapclient_generation_change_kills_old_process_and_ignores_old_output(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = Fake(tmp_path / "a", pcm_bytes=tone_pcm(80.0, seconds=1.0))  # loud bass
    b = Fake(tmp_path / "b", pcm_bytes=tone_pcm(9000.0, seconds=1.0))  # treble
    an = make_analyzer()
    try:
        an.apply_settings(snap_cfg(a.path))
        assert wait_for(lambda: an.snapshot().active and band_peak(an.snapshot()) == "bass", 8)
        pid_a = a.pids[-1]
        gen_before = an._gen
        an.apply_settings(snap_cfg(b.path))
        assert an._gen > gen_before
        assert wait_for(lambda: not pid_alive(pid_a), 4)  # the old child is gone promptly
        assert wait_for(lambda: b.starts == 1 and an.snapshot().active and band_peak(an.snapshot()) == "treble", 8)
        old_gen = gen_before
        seq = an.snapshot().seq
        an._feed(old_gen, np.ones((512, 2)))  # a straggler from the previous config is dropped
        assert an.snapshot().seq >= seq and band_peak(an.snapshot()) == "treble"
        assert an._snap["binary"] == str(b.path)
        # switching away to a non-process source also stops the child
        an.apply_settings({"enabled": True, "source": "synthetic"})
        assert wait_for(lambda: not pid_alive(b.pids[-1]), 4)
        assert an.status()["snapclient"] is None
    finally:
        an.close()


def test_snapclient_disable_terminates_child_without_orphans(tmp_path):
    fake = Fake(tmp_path, pcm_bytes=tone_pcm(1000.0))
    an = make_analyzer()
    an.apply_settings(snap_cfg(fake.path))
    assert wait_for(lambda: an.snapshot().active, 8)
    pid = fake.pids[-1]
    assert pid_alive(pid)
    t0 = time.monotonic()
    an.apply_settings({"enabled": False})
    assert wait_for(lambda: not pid_alive(pid), 3) and time.monotonic() - t0 < 3
    assert an.status()["state"] == "disabled" and an.snapshot() is SILENT
    assert wait_for(lambda: not audio_threads())
    an.close()


def test_snapclient_close_kills_a_child_that_ignores_sigterm(tmp_path):
    fake = Fake(tmp_path, pcm_bytes=tone_pcm(1000.0), ignore_term=True)
    an = make_analyzer()
    an.apply_settings(snap_cfg(fake.path))
    assert wait_for(lambda: an.snapshot().active, 8)
    pid = fake.pids[-1]
    from chromaflow.audio import _SnapclientSource
    old = _SnapclientSource.TERM_GRACE_S
    _SnapclientSource.TERM_GRACE_S = 0.3
    try:
        t0 = time.monotonic()
        an.close()
    finally:
        _SnapclientSource.TERM_GRACE_S = old
    assert not pid_alive(pid) and not audio_threads() and time.monotonic() - t0 < 4
    an.close()  # idempotent
    assert an.snapshot() is SILENT


def test_snapclient_requires_threaded_analyzer_and_reports_it(tmp_path):
    an = AudioAnalyzer(threaded=False)
    an.apply_settings(snap_cfg(tmp_path / "x"))
    assert an.status()["state"] == "error" and "threaded" in an.status()["last_error"]
    an.close()


def test_snapclient_popen_injection_and_spawn_failure_is_contained():
    calls = []

    def boom(argv, **kw):
        calls.append((argv, kw))
        raise OSError(8, "Exec format error")

    an = AudioAnalyzer(snapclient_popen=boom)
    try:
        an.apply_settings(snap_cfg("snapclient"))
        assert wait_for(lambda: an.status()["state"] == "error", 4)
        assert "apt install snapclient" in an.status()["last_error"]
        argv, kw = calls[0]
        assert argv[0] == "snapclient" and kw["shell"] is False and kw["stderr"] == subprocess.DEVNULL
    finally:
        an.close()


# --------------------------------------------------------------------------- API / engine


@pytest.fixture
def snap_client(store):
    eng = Engine(store, send_enabled=False, audio=make_analyzer())
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)
    with TestClient(app) as c:
        c.engine = eng
        yield c


def test_api_snapclient_settings_validation_and_roundtrip(client):
    s = client.get("/api/audio/settings").json()
    assert s["snapcast_host"] == "127.0.0.1" and s["snapcast_port"] == 1704 and s["snapcast_bits"] == 16
    r = client.put("/api/audio/settings", json={
        "source": "snapclient", "snapcast_host": "192.168.88.17", "snapcast_port": 1704,
        "snapcast_instance": 4, "snapcast_sample_rate": 48000, "snapcast_bits": 16, "snapcast_channels": 2})
    assert r.status_code == 200 and r.json()["source"] == "snapclient" and r.json()["snapcast_instance"] == 4
    assert client.get("/api/audio/settings").json()["snapcast_host"] == "192.168.88.17"
    assert client.get("/api/settings").json()["audio"]["snapcast_port"] == 1704
    for bad in ({"snapcast_port": 0}, {"snapcast_bits": 8}, {"snapcast_channels": 3},
                {"snapcast_host": "bad host"}, {"snapcast_host": ""}, {"snapcast_instance": 999},
                {"snapcast_sample_rate": 10}, {"snapcast_binary": "x\x00"}, {"source": "nope"}):
        payload = dict(bad)
        if bad == {"snapcast_host": ""}:
            payload["enabled"] = True
        assert client.put("/api/audio/settings", json=payload).status_code == 400, bad
    assert client.get("/api/audio/settings").json()["snapcast_port"] == 1704
    assert client.get("/api/audio/devices").status_code == 200  # still works


def test_api_snapclient_status_with_fake_binary_and_missing_binary(snap_client, tmp_path):
    c = snap_client
    st = c.get("/api/audio/status").json()
    assert st["snapclient"] is None and st["state"] == "disabled"
    r = c.put("/api/audio/settings", json=snap_cfg(tmp_path / "missing"))
    assert r.status_code == 200 and r.json()["snapcast_binary"] == str(tmp_path / "missing")
    assert wait_for(lambda: c.get("/api/audio/status").json()["state"] == "error", 4)
    st = c.get("/api/audio/status").json()
    assert "apt install snapclient" in st["last_error"] and st["source"] == "snapclient"
    assert st["snapclient"]["host"] == "192.168.88.17" and st["snapclient"]["connected"] is False
    fake = Fake(tmp_path, pcm_bytes=tone_pcm(1000.0))
    c.put("/api/audio/settings", json={"snapcast_binary": str(fake.path)})
    assert wait_for(lambda: c.get("/api/audio/status").json()["state"] == "running", 8)
    assert wait_for(lambda: c.get("/api/audio/status").json()["snapshot"]["bands"]["mid"] > 0.7, 5)
    st = c.get("/api/audio/status").json()
    assert st["snapclient"]["connected"] and st["snapclient"]["bytes"] > 0
    diag = c.get("/api/diagnostics").json()["audio"]
    assert diag["snapclient"]["port"] == 1704 and "spectrum" not in diag["snapshot"]
    assert c.get("/api/engine/state").json()["audio"]["source"] == "snapclient"
    assert "s3cret" not in str(st)
    c.put("/api/audio/settings", json={"enabled": False})
    assert wait_for(lambda: not pid_alive(fake.pids[-1]), 4)
    assert c.get("/api/audio/status").json()["snapclient"] is None


def test_engine_keeps_rendering_with_snapclient_missing_or_failing(store, tmp_path):
    make_room(store)
    store.set_settings({"audio": snap_cfg(tmp_path / "missing")})
    an = make_analyzer()
    eng = Engine(store, send_enabled=False, audio=an)
    try:
        for i in range(5):
            eng.tick(eng.clock() + 0.05 * i)
        assert wait_for(lambda: an.status()["state"] == "error", 4)
        eng.tick(eng.clock() + 0.5)
        assert eng.audio.snapshot() is SILENT
        # a crashing fake keeps the engine ticking too
        fake = Fake(tmp_path, exit_after=0.05)
        store.set_settings({"audio": snap_cfg(fake.path)})
        for i in range(10):
            eng.tick(eng.clock() + 0.05 * i)
            time.sleep(0.05)
        assert wait_for(lambda: fake.starts >= 1, 4)
    finally:
        eng.audio.close()
    assert not audio_threads()


def test_app_shutdown_stops_snapclient_child(store, tmp_path):
    fake = Fake(tmp_path, pcm_bytes=tone_pcm(1000.0))
    store.set_settings({"audio": snap_cfg(fake.path)})
    eng = Engine(store, send_enabled=False, audio=make_analyzer())
    app = create_app(store=store, engine=eng, start_loop=False, start_mqtt=False)
    with TestClient(app) as c:
        assert wait_for(lambda: c.get("/api/audio/status").json()["state"] == "running", 8)
        pid = fake.pids[-1]
        assert pid_alive(pid)
    assert wait_for(lambda: not pid_alive(pid), 4) and wait_for(lambda: not audio_threads())
    assert eng.audio.snapshot() is SILENT


# --------------------------------------------------------------------------- independent band normalization


def _run_gain(gain, pattern="music", seconds=5.0, settings=None):
    core = AudioAnalysis(SR, settings)
    pos = 0
    for _ in range(int(seconds * SR / BLOCK)):
        core.process(gain * synth_block(pattern, pos, BLOCK, SR))
        pos += BLOCK
    return core.snapshot


def test_band_normalization_is_comparable_between_quiet_and_loud_signals():
    quiet = _run_gain(0.05)
    loud = _run_gain(0.10)  # 2x gain
    # independent per-band trackers bring both recordings to comparable band dynamics
    for name in BAND_NAMES:
        assert quiet.bands[name] > 0.05, name
        assert abs(quiet.bands[name] - loud.bands[name]) < 0.2, (name, quiet.bands[name], loud.bands[name])
    # broadband level is also comparable (existing AGC + bands agree)
    assert abs(quiet.level - loud.level) < 0.1


def test_band_normalization_is_independent_per_band_and_gated_at_silence():
    # A quiet tone confined to one band normalizes that band up without lifting others
    core = AudioAnalysis(SR)
    for i in range(140):
        idx = np.arange(i * BLOCK, (i + 1) * BLOCK)
        core.process(0.03 * np.sin(2 * math.pi * 1000 * idx / SR))
    s = core.snapshot
    assert s.bands["mid"] > 0.6
    assert s.bands["bass"] < 0.1 and s.bands["treble"] < 0.1
    # silence stays silence even after loud material (gate prevents noise-floor amplification)
    for _ in range(120):
        s = core.process(np.zeros(BLOCK))
    assert max(s.bands.values()) < 1e-2 and s.level < 1e-3  # only the release tail remains
    # bands still respond to a single band only after the gate re-opens
    for i in range(120):
        idx = np.arange(i * BLOCK, (i + 1) * BLOCK)
        s = core.process(0.04 * np.sin(2 * math.pi * 80 * idx / SR))
    assert s.bands["bass"] > 0.7 and s.bands["mid"] < 0.1
