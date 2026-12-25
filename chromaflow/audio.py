"""Audio input and analysis for audio-reactive lighting.

Layers
------
* :class:`AudioAnalysis` is a *pure* analysis core. Feed it sample blocks (mono or
  stereo float arrays) and it returns an immutable :class:`AudioSnapshot`. It has no
  threads, no clock and no I/O, so the same input always yields the same output.
* :func:`synth_block` is a deterministic, stateless test-signal generator (kick/snare/
  hat "music", pulse train, tone, sweep) addressed by absolute sample index.
* :class:`AudioAnalyzer` owns the lifecycle: it turns :class:`~chromaflow.models.AudioSettings`
  into a running source (synthetic / WAV file / optional ``sounddevice`` capture / a managed
  ``snapclient`` child process), feeds the analysis core from a single worker thread and publishes
  the latest snapshot.

The module never requires audio hardware or optional libraries. Every failure (no
``sounddevice``, no device, missing/invalid file) is captured into ``last_error`` and the
analyzer simply publishes silence, so the render engine keeps running.

Level conventions
-----------------
All published values are normalised to 0..1 on a dB scale: a full-scale sine is ~1.0 and
the "noise floor" (``-30 dB`` at sensitivity 0 down to ``-80 dB`` at sensitivity 1) is 0.
A slow AGC boosts quiet sources (never attenuates), ``gain`` is a user calibration
multiplier and ``offset`` is added to the level meters.
"""

from __future__ import annotations

import logging
import math
import os
import select
import signal
import subprocess
import threading
import time
import wave
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

_LOGGER = logging.getLogger("chromaflow.audio")

SPECTRUM_BINS = 64
WAVEFORM_SAMPLES = 128
HISTORY_ROWS = 36
HISTORY_RATE_HZ = 12.0
BAND_NAMES: tuple[str, ...] = ("bass", "low_mid", "mid", "high_mid", "treble")
BAND_EDGES_HZ: tuple[tuple[float, float], ...] = (
    (20.0, 150.0), (150.0, 500.0), (500.0, 2000.0), (2000.0, 6000.0), (6000.0, 16000.0),
)
BAND_LABELS = {"bass": "Bass", "low_mid": "Low mid", "mid": "Mid", "high_mid": "High mid",
               "treble": "Treble"}
SPECTRUM_RANGE_HZ = (30.0, 16000.0)
BEAT_NEVER = 60.0  # `since_beat` when no beat has been detected yet (or the last one is stale)
BEAT_HOLD_S = 0.06
BLOCK_HZ = 45.0
DEFAULT_SAMPLE_RATE = 44100

_DEFAULT_SETTINGS: dict[str, Any] = {
    "gain": 1.0, "offset": 0.0, "sensitivity": 0.5, "decay": 0.5, "beat_sensitivity": 0.5,
    "agc": True,
}


class AudioUnavailable(RuntimeError):
    """Raised for expected, user-visible capture problems (no library, no device, bad file)."""


def _ro(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


_ZERO_SPECTRUM = _ro(np.zeros(SPECTRUM_BINS))
_ZERO_WAVEFORM = _ro(np.zeros(WAVEFORM_SAMPLES))
_ZERO_HISTORY = _ro(np.zeros((HISTORY_ROWS, SPECTRUM_BINS)))
_ZERO_BANDS: Mapping[str, float] = MappingProxyType({n: 0.0 for n in BAND_NAMES})


# --------------------------------------------------------------------------- snapshot


@dataclass(frozen=True, eq=False)
class AudioSnapshot:
    """Immutable analysis result for one instant. All floats are 0..1 unless noted."""

    seq: int = 0
    time: float = 0.0  # stream time of the analysed block, seconds
    active: bool = False  # False for the shared "silence" snapshot
    level: float = 0.0
    peak: float = 0.0
    bands: Mapping[str, float] = field(default_factory=lambda: _ZERO_BANDS)
    spectrum: np.ndarray = field(default_factory=lambda: _ZERO_SPECTRUM)  # (SPECTRUM_BINS,)
    waveform: np.ndarray = field(default_factory=lambda: _ZERO_WAVEFORM)  # (WAVEFORM_SAMPLES,) -1..1
    history: np.ndarray = field(default_factory=lambda: _ZERO_HISTORY)  # (HISTORY_ROWS, bins) newest first
    beat: bool = False  # an onset happened within the last BEAT_HOLD_S
    beat_strength: float = 0.0  # strength of the most recent onset
    since_beat: float = BEAT_NEVER  # seconds since the most recent onset (BEAT_NEVER = none)
    last_beat_at: float | None = None  # stream time of the most recent onset
    beat_count: int = 0
    bpm: float = 0.0  # 0.0 = unknown
    left: float = 0.0
    right: float = 0.0
    balance: float = 0.0  # -1 (left) .. +1 (right)

    @property
    def stereo(self) -> dict[str, float]:
        return {"left": self.left, "right": self.right, "balance": self.balance}

    def band(self, name: str) -> float:
        return float(self.bands.get(name, 0.0))

    def beat_envelope(self, decay: float = 0.25) -> float:
        """Strength of the last onset decaying exponentially with ``decay`` seconds (0 if none)."""
        if self.last_beat_at is None or self.since_beat >= BEAT_NEVER or decay <= 0.0:
            return 0.0
        return float(self.beat_strength * math.exp(-self.since_beat / decay))

    def sample_spectrum(self, pos: np.ndarray) -> np.ndarray:
        """Linearly sample the log-spaced spectrum at normalised positions 0..1 (vectorised)."""
        x = np.clip(np.asarray(pos, dtype=float), 0.0, 1.0) * (len(self.spectrum) - 1)
        return np.interp(x, np.arange(len(self.spectrum)), self.spectrum)

    def sample_waveform(self, pos: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(pos, dtype=float), 0.0, 1.0) * (len(self.waveform) - 1)
        return np.interp(x, np.arange(len(self.waveform)), self.waveform)

    def to_dict(self, *, arrays: bool = True, digits: int = 3) -> dict[str, Any]:
        out: dict[str, Any] = {
            "seq": self.seq,
            "time": round(self.time, 3),
            "active": self.active,
            "level": round(self.level, digits),
            "peak": round(self.peak, digits),
            "bands": {k: round(float(v), digits) for k, v in self.bands.items()},
            "beat": self.beat,
            "beat_strength": round(self.beat_strength, digits),
            "since_beat": round(min(self.since_beat, BEAT_NEVER), 3),
            "last_beat_at": None if self.last_beat_at is None else round(self.last_beat_at, 3),
            "beat_count": self.beat_count,
            "bpm": round(self.bpm, 1),
            "stereo": {k: round(v, digits) for k, v in self.stereo.items()},
        }
        if arrays:
            out["spectrum"] = [round(float(v), digits) for v in self.spectrum]
            out["waveform"] = [round(float(v), digits) for v in self.waveform]
        return out

    def compact(self) -> dict[str, Any]:
        """Small meter payload (no arrays) for engine state / websocket."""
        return {
            "level": round(self.level, 3),
            "peak": round(self.peak, 3),
            "bands": [round(float(self.bands.get(n, 0.0)), 3) for n in BAND_NAMES],
            "beat": self.beat,
            "since_beat": round(min(self.since_beat, BEAT_NEVER), 2),
            "bpm": round(self.bpm, 1),
            "balance": round(self.balance, 3),
            "left": round(self.left, 3),
            "right": round(self.right, 3),
        }


SILENT = AudioSnapshot()


# --------------------------------------------------------------------------- synthetic signals


def _hash_noise(idx: np.ndarray, salt: int = 0) -> np.ndarray:
    """Deterministic white noise in -1..1 addressed by absolute sample index."""
    n = (idx.astype(np.uint64) + np.uint64(salt * 7919 + 1)) & np.uint64(0xFFFFFFFF)
    n = ((n ^ (n >> np.uint64(16))) * np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
    n = ((n ^ (n >> np.uint64(16))) * np.uint64(0x45D9F3B)) & np.uint64(0xFFFFFFFF)
    n = n ^ (n >> np.uint64(16))
    return (n.astype(float) / 4294967295.0) * 2.0 - 1.0


def synth_block(pattern: str, start: int, n: int, sample_rate: int = DEFAULT_SAMPLE_RATE, *,
                bpm: float = 120.0, tone_hz: float = 440.0) -> np.ndarray:
    """Return an (n, 2) float32 block of the synthetic test signal beginning at sample ``start``.

    Stateless and block-size independent: ``synth_block(p, 0, 2000) == concat(synth_block(p, 0,
    1000), synth_block(p, 1000, 1000))`` bit-for-bit.
    """
    idx = np.arange(int(start), int(start) + int(n), dtype=np.int64)
    t = idx / float(sample_rate)
    left = np.zeros(len(idx))
    right = np.zeros(len(idx))
    if pattern == "tone":
        s = 0.5 * np.sin(2.0 * math.pi * float(tone_hz) * t)
        left, right = s, s.copy()
    elif pattern == "sweep":
        period, f0, f1 = 8.0, 40.0, 12000.0
        ratio = f1 / f0
        frac = (t % period) / period
        phase = 2.0 * math.pi * f0 * period / math.log(ratio) * (np.power(ratio, frac) - 1.0)
        s = 0.5 * np.sin(phase)
        left, right = s, s.copy()
    else:  # "pulse" and "music" share the kick drum
        beat_len = sample_rate * 60.0 / float(bpm)
        phase = idx / beat_len
        beat_idx = np.floor(phase).astype(np.int64)
        tb = (phase % 1.0) * beat_len / sample_rate
        kick_ph = 2.0 * math.pi * (45.0 * tb + 110.0 * 0.03 * (1.0 - np.exp(-tb / 0.03)))
        kick = 0.9 * np.sin(kick_ph) * np.exp(-tb / 0.11) * (1.0 - np.exp(-tb / 0.0015))
        left, right = kick.copy(), kick.copy()
        if pattern == "music":
            noise = _hash_noise(idx)
            snare_gate = (beat_idx % 2) == 1
            snare = (0.35 * noise + 0.25 * np.sin(2.0 * math.pi * 190.0 * tb)) * np.exp(-tb / 0.07)
            snare = np.where(snare_gate, snare, 0.0)
            th = ((phase + 0.5) % 1.0) * beat_len / sample_rate
            hat = 0.3 * (_hash_noise(idx, 3) - _hash_noise(idx - 1, 3)) * np.exp(-th / 0.018)
            notes = np.array([55.0, 55.0, 82.41, 73.42])
            f_bass = notes[beat_idx % 4]
            bass = 0.22 * np.sin(2.0 * math.pi * f_bass * t) * np.exp(-tb / 0.35)
            pad = sum(np.sin(2.0 * math.pi * f * t) for f in (261.63, 329.63, 392.0)) * 0.035
            pad = pad * (0.75 + 0.25 * np.sin(2.0 * math.pi * 0.25 * t))
            left = left + 0.55 * snare + 1.0 * hat + bass + pad
            right = right + 1.0 * snare + 0.35 * hat + bass + pad * 0.9
    out = np.stack([left, right], axis=1)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- pure analysis core


def _bpm_from_onsets(times: list[float]) -> float:
    """Tempo from onset times: fold intervals into 60..180 BPM, drop outliers, average."""
    if len(times) < 4:
        return 0.0
    ivs = np.diff(np.asarray(times, dtype=float))
    ivs = ivs[ivs > 0.05]
    if len(ivs) < 3:
        return 0.0
    folded = ivs.copy()
    for _ in range(6):
        folded = np.where(folded < 1.0 / 3.0, folded * 2.0, folded)
        folded = np.where(folded > 1.0, folded / 2.0, folded)
    med = float(np.median(folded))
    keep = folded[np.abs(folded - med) <= 0.15 * med]
    if len(keep) < 2:
        return 0.0
    return float(60.0 / float(np.mean(keep)))


class AudioAnalysis:
    """Stateful but deterministic analysis of a stream of sample blocks."""

    RING = 4096

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE, settings: Mapping[str, Any] | None = None,
                 fft_size: int = 2048):
        self.sample_rate = int(sample_rate)
        self.fft_size = int(fft_size)
        self.cfg: dict[str, Any] = dict(_DEFAULT_SETTINGS)
        self._window = np.hanning(self.fft_size)
        # 2x zero padding interpolates the spectrum: better peak placement at low frequencies.
        self._pad = 2
        self._nfft = self.fft_size * self._pad
        self._freqs = np.fft.rfftfreq(self._nfft, 1.0 / self.sample_rate)
        self._df = self.sample_rate / self._nfft
        self._build_bins()
        self.configure(settings)
        self.reset()

    # ------------------------------------------------------------------ setup

    def _build_bins(self) -> None:
        nyq = self.sample_rate / 2.0
        nbin = len(self._freqs)
        self._band_idx: list[tuple[int, int]] = []
        for lo_hz, hi_hz in BAND_EDGES_HZ:
            lo = int(np.searchsorted(self._freqs, lo_hz))
            hi = int(np.searchsorted(self._freqs, min(hi_hz, nyq)))
            lo = min(max(lo, 1), nbin - 1)
            hi = min(max(hi, lo + 1), nbin)
            self._band_idx.append((lo, hi))
        f0, f1 = SPECTRUM_RANGE_HZ
        f1 = min(f1, 0.95 * nyq)
        f0 = min(f0, f1 / 4.0)
        edges = np.geomspace(f0, f1, SPECTRUM_BINS + 1)
        self._centers = np.sqrt(edges[:-1] * edges[1:])
        start = np.floor(edges[:-1] / self._df).astype(int)
        end = np.ceil(edges[1:] / self._df).astype(int)
        start = np.clip(start, 1, nbin - 1)
        end = np.clip(np.maximum(end, start + 1), 2, nbin)
        self._wide = (end - start) >= 2
        # reduceat over interleaved [start0, end0, start1, end1, ...] (mag is padded by one zero)
        inter = np.empty(2 * SPECTRUM_BINS, dtype=int)
        inter[0::2], inter[1::2] = start, end
        self._reduce_idx = inter
        # Display tilt (+2.5 dB/octave around 1 kHz) compensates the natural pink roll-off of music so
        # the high end of the spectrum is readable. Beat detection uses the untilted spectrum.
        self._tilt_db = 2.5 * np.log2(self._centers / 1000.0)
        self._flux_weight = np.linspace(1.6, 0.6, SPECTRUM_BINS)

    def configure(self, settings: Mapping[str, Any] | None) -> None:
        cfg = dict(_DEFAULT_SETTINGS)
        if settings:
            cfg.update({k: settings[k] for k in _DEFAULT_SETTINGS if k in settings})
        self.cfg = cfg
        sens = float(cfg["sensitivity"])
        self.floor_db = -30.0 - 50.0 * min(max(sens, 0.0), 1.0)
        self.release_tau = 0.04 + 0.6 * min(max(float(cfg["decay"]), 0.0), 1.0)
        self.attack_tau = 0.012
        bs = min(max(float(cfg["beat_sensitivity"]), 0.0), 1.0)
        self.beat_k = 2.4 - 1.6 * bs
        self.beat_min_flux = 1.4 * (1.5 - bs)
        self.beat_ratio = 2.2 + 1.6 * (1.0 - bs)  # an onset must also dwarf the average flux

    def reset(self) -> None:
        self._buf = np.zeros(self.RING)
        self._samples = 0
        self._seq = 0
        self._agc_peak = 0.0
        # Per-band independent normalisation trackers (slow decaying peaks per band).
        self._band_peaks = np.zeros(len(BAND_NAMES))
        self._level = 0.0
        self._peak = 0.0
        self._bands = np.zeros(len(BAND_NAMES))
        self._spec = np.zeros(SPECTRUM_BINS)
        self._prev_raw_spec = np.zeros(SPECTRUM_BINS)
        self._flux_hist: deque[float] = deque(maxlen=48)
        self._flux_peak = 1e-6
        self._prev_flux = 0.0
        self._last_beat: float | None = None
        self._beat_strength = 0.0
        self._beat_count = 0
        self._onsets: deque[float] = deque(maxlen=24)
        self._bpm = 0.0
        self._left = 0.0
        self._right = 0.0
        self._lin_l = 0.0
        self._lin_r = 0.0
        self._balance = 0.0
        self._history: deque[np.ndarray] = deque(maxlen=HISTORY_ROWS)
        self._history_arr = _ZERO_HISTORY
        self._last_history_at = -1e9
        self._waveform = _ZERO_WAVEFORM
        self._snapshot = SILENT

    # ------------------------------------------------------------------ helpers

    def _db_norm(self, amp: np.ndarray | float, gain: float, tilt_db: np.ndarray | float = 0.0
                 ) -> np.ndarray:
        db = 20.0 * np.log10(np.asarray(amp, dtype=float) * gain + 1e-9) + tilt_db
        return np.clip((db - self.floor_db) / -self.floor_db, 0.0, 1.0)

    def _smooth(self, prev: np.ndarray | float, new: np.ndarray | float, dt: float) -> Any:
        a_att = 1.0 - math.exp(-dt / self.attack_tau)
        a_rel = 1.0 - math.exp(-dt / self.release_tau)
        new = np.asarray(new, dtype=float)
        prev = np.asarray(prev, dtype=float)
        alpha = np.where(new > prev, a_att, a_rel)
        return prev + (new - prev) * alpha

    # Per-band AGC floor: below this linear amplitude a band is treated as silent (no normalisation).
    _BAND_SILENCE_AMP = 1e-3

    def _normalize_bands(self, amps: np.ndarray, dt: float, silent: bool) -> np.ndarray:
        """Independent slow adaptive normalisation for each frequency band.

        Each band tracks its own decaying peak (same ~8 s half-life as the broadband AGC) and is
        boosted up to a fixed target, never attenuated. This makes quiet and loud recordings
        produce comparable band dynamics without manual gain, while a band that is silent stays
        silent (gated by both the block's silence flag and the band's own amplitude floor).
        """
        if not self.cfg["agc"]:
            return amps
        decay = math.exp(-dt * math.log(2.0) / 8.0)
        active = (not silent) & (amps > self._BAND_SILENCE_AMP)
        self._band_peaks = np.where(
            active,
            np.maximum(amps, self._band_peaks * decay),
            self._band_peaks * decay,
        )
        # Never lower the tracker below the silence amp so a quiet band does not overshoot.
        self._band_peaks = np.maximum(self._band_peaks, self._BAND_SILENCE_AMP)
        gain = np.clip(0.35 / self._band_peaks, 1.0, 40.0)
        return np.where(active, amps * gain, amps)

    @property
    def stream_time(self) -> float:
        return self._samples / float(self.sample_rate)

    @property
    def snapshot(self) -> AudioSnapshot:
        return self._snapshot

    # ------------------------------------------------------------------ main entry

    def process(self, block: Any) -> AudioSnapshot:
        x = np.asarray(block, dtype=float)
        if x.size == 0:
            return self._snapshot
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if x.ndim == 1:
            left = right = x
        else:
            left = x[:, 0]
            right = x[:, 1] if x.shape[1] > 1 else x[:, 0]
        mono = 0.5 * (left + right) if x.ndim > 1 else x
        n = len(mono)
        dt = n / float(self.sample_rate)
        self._samples += n
        now = self.stream_time
        self._seq += 1
        self._buf = np.concatenate([self._buf, mono])[-self.RING:]

        rms = float(np.sqrt(np.mean(mono * mono)))
        sample_peak = float(np.max(np.abs(mono)))
        rms_l = float(np.sqrt(np.mean(left * left)))
        rms_r = float(np.sqrt(np.mean(right * right)))
        silent = rms < 1e-4 and sample_peak < 3e-4

        # AGC: slow peak tracker (8 s half life); boosts quiet material, never attenuates.
        if self.cfg["agc"]:
            self._agc_peak = max(rms, self._agc_peak * math.exp(-dt * math.log(2.0) / 8.0))
            agc = float(np.clip(0.35 / max(self._agc_peak, 0.008), 1.0, 40.0))
        else:
            agc = 1.0
        gain = float(self.cfg["gain"]) * agc
        offset = float(self.cfg["offset"])

        win = self._buf[-self.fft_size:]
        mag = np.abs(np.fft.rfft(win * self._window, n=self._nfft)) / (self.fft_size / 4.0)
        if silent:
            raw_spec = raw_flat = np.zeros(SPECTRUM_BINS)
            raw_bands = np.zeros(len(BAND_NAMES))
            raw_level = raw_peak = raw_l = raw_r = 0.0
        else:
            padded = np.append(mag, 0.0)
            red = np.maximum.reduceat(padded, self._reduce_idx)[0::2]
            interp = np.interp(self._centers, self._freqs, mag)
            spec_amp = np.where(self._wide, red, interp)
            raw_flat = self._db_norm(spec_amp, gain)
            raw_spec = self._db_norm(spec_amp, gain, self._tilt_db)
            amps = np.array([math.sqrt(float(np.sum(mag[lo:hi] ** 2)) / self._pad) for lo, hi in self._band_idx])
            # Bands use their own per-band adaptive normalisation (independent of broadband AGC).
            band_gain = float(self.cfg["gain"])
            norm_amps = self._normalize_bands(amps, dt, silent)
            raw_bands = self._db_norm(norm_amps, band_gain)
            raw_level = float(self._db_norm(rms, gain))
            raw_peak = float(self._db_norm(sample_peak, gain))
            raw_l = float(self._db_norm(rms_l, gain))
            raw_r = float(self._db_norm(rms_r, gain))

        # --- onset detection (weighted positive spectral flux, adaptive threshold)
        flux = float(np.sum(np.maximum(raw_flat - self._prev_raw_spec, 0.0) * self._flux_weight))
        self._prev_raw_spec = raw_flat
        beat_now = False
        warmed = self._samples >= int(1.5 * self.fft_size) and len(self._flux_hist) >= 10
        if warmed and not silent:
            hist = np.asarray(self._flux_hist)
            mean = float(hist.mean())
            thr = max(mean + self.beat_k * float(hist.std()), self.beat_ratio * mean, self.beat_min_flux)
            since = (now - self._last_beat) if self._last_beat is not None else 1e9
            if flux > thr and flux >= self._prev_flux and since >= 0.2:
                beat_now = True
                self._last_beat = now
                self._beat_strength = float(np.clip(flux / max(self._flux_peak, 1e-6), 0.2, 1.0))
                self._beat_count += 1
                self._onsets.append(now)
        self._flux_peak = max(flux, self._flux_peak * math.exp(-dt / 6.0), 1e-3)
        self._prev_flux = flux
        self._flux_hist.append(flux)
        if beat_now:
            recent = [t for t in self._onsets if now - t <= 10.0]
            est = _bpm_from_onsets(recent)
            if est > 0.0:
                if self._bpm > 0.0 and abs(est - self._bpm) / self._bpm < 0.12:
                    self._bpm = 0.6 * self._bpm + 0.4 * est
                else:
                    self._bpm = est
        elif self._last_beat is not None and now - self._last_beat > 6.0:
            self._bpm = 0.0

        # --- smoothing / decay
        self._level = float(self._smooth(self._level, raw_level, dt))
        self._bands = self._smooth(self._bands, raw_bands, dt)
        self._spec = self._smooth(self._spec, raw_spec, dt)
        self._left = float(self._smooth(self._left, raw_l, dt))
        self._right = float(self._smooth(self._right, raw_r, dt))
        self._peak = max(raw_peak, self._peak * math.exp(-dt / 0.8))
        a_bal = 1.0 - math.exp(-dt / 0.08)
        self._lin_l += (rms_l - self._lin_l) * a_bal
        self._lin_r += (rms_r - self._lin_r) * a_bal
        tot = self._lin_l + self._lin_r
        target_bal = (self._lin_r - self._lin_l) / tot if tot > 1e-5 else 0.0
        self._balance = float(np.clip(self._balance + (target_bal - self._balance) * a_bal, -1.0, 1.0))

        # --- waveform (scope view triggered on a rising zero crossing)
        self._waveform = self._make_waveform(gain)

        # --- spectrum history for waterfall displays
        if now - self._last_history_at >= 1.0 / HISTORY_RATE_HZ:
            self._last_history_at = now
            self._history.appendleft(self._spec.copy())
            arr = np.zeros((HISTORY_ROWS, SPECTRUM_BINS))
            rows = np.asarray(self._history)
            arr[: len(rows)] = rows
            self._history_arr = _ro(arr)

        since_beat = BEAT_NEVER if self._last_beat is None else min(now - self._last_beat, BEAT_NEVER)
        lvl = float(np.clip(self._level + offset, 0.0, 1.0))
        bands = {name: float(np.clip(v + offset, 0.0, 1.0)) for name, v in zip(BAND_NAMES, self._bands, strict=True)}
        spectrum = _ro(np.clip(self._spec + offset, 0.0, 1.0))
        self._snapshot = AudioSnapshot(
            seq=self._seq, time=now, active=True, level=lvl,
            peak=float(np.clip(self._peak + offset, 0.0, 1.0)),
            bands=MappingProxyType(bands), spectrum=spectrum, waveform=self._waveform,
            history=self._history_arr,
            beat=bool(self._last_beat is not None and since_beat <= BEAT_HOLD_S),
            beat_strength=float(self._beat_strength if self._last_beat is not None else 0.0),
            since_beat=float(since_beat),
            last_beat_at=self._last_beat, beat_count=self._beat_count, bpm=float(self._bpm),
            left=float(np.clip(self._left + offset, 0.0, 1.0)),
            right=float(np.clip(self._right + offset, 0.0, 1.0)),
            balance=self._balance,
        )
        return self._snapshot

    def _make_waveform(self, gain: float) -> np.ndarray:
        span = 1024
        window = self._buf[-(span + 1024):]
        head = window[:1024]
        rising = (head[:-1] <= 0.0) & (head[1:] > 0.0)
        start = int(np.argmax(rising)) + 1 if rising.any() else 0
        seg = window[start:start + span]
        if len(seg) < span:
            seg = np.concatenate([seg, np.zeros(span - len(seg))])
        # Keep the largest-magnitude (signed) sample of each segment: preserves amplitude even for
        # tones whose period is shorter than a segment (plain averaging would cancel them out).
        parts = seg.reshape(WAVEFORM_SAMPLES, span // WAVEFORM_SAMPLES)
        wave_ = np.take_along_axis(parts, np.argmax(np.abs(parts), axis=1)[:, None], axis=1)[:, 0]
        return _ro(np.clip(wave_ * min(gain, 40.0), -1.0, 1.0))


# --------------------------------------------------------------------------- sources


class _SyntheticSource:
    def __init__(self, cfg: Mapping[str, Any]):
        self.pattern = str(cfg.get("synthetic_pattern", "music"))
        self.bpm = float(cfg.get("synthetic_bpm", 120.0))
        self.tone_hz = float(cfg.get("synthetic_tone_hz", 440.0))
        self.sample_rate = DEFAULT_SAMPLE_RATE
        self.cursor = 0
        self.info = {"device": f"synthetic:{self.pattern}"}

    def read(self, n: int) -> np.ndarray:
        blk = synth_block(self.pattern, self.cursor, n, self.sample_rate, bpm=self.bpm,
                          tone_hz=self.tone_hz)
        self.cursor += n
        return blk

    def close(self) -> None:
        pass


class _FileSource:
    """Streaming PCM WAV reader (8/16/24/32-bit integer, any channel count)."""

    def __init__(self, path: str, loop: bool):
        import os

        if not path:
            raise AudioUnavailable("no audio file path configured")
        if not os.path.isfile(path):
            raise AudioUnavailable(f"audio file not found: {os.path.basename(path)}")
        try:
            self._wav = wave.open(path, "rb")  # noqa: SIM115 - closed in close()
        except (wave.Error, EOFError) as exc:
            raise AudioUnavailable(f"only PCM WAV files are supported ({exc})") from exc
        except OSError as exc:
            raise AudioUnavailable(f"cannot open audio file: {exc.strerror or exc}") from exc
        self.sample_rate = int(self._wav.getframerate())
        self._width = int(self._wav.getsampwidth())
        self._channels = max(1, int(self._wav.getnchannels()))
        self._frames = int(self._wav.getnframes())
        if self._width not in (1, 2, 3, 4):
            self.close()
            raise AudioUnavailable(f"unsupported WAV sample width: {self._width * 8} bit")
        if not 4000 <= self.sample_rate <= 192000:
            self.close()
            raise AudioUnavailable(f"unsupported WAV sample rate: {self.sample_rate} Hz")
        if self._frames <= 0:
            self.close()
            raise AudioUnavailable("audio file contains no samples")
        self.loop = bool(loop)
        self.ended = False
        self.info = {"device": f"file:{os.path.basename(path)}", "duration_s": round(
            self._frames / self.sample_rate, 2)}

    def _decode(self, raw: bytes) -> np.ndarray:
        w = self._width
        raw = raw[: len(raw) - len(raw) % (w * self._channels)]  # truncated file: drop the partial frame
        if w == 1:
            a = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif w == 2:
            a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif w == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            v = ((b[:, 2] << 24) | (b[:, 1] << 16) | (b[:, 0] << 8)) >> 8
            a = v.astype(np.float32) / 8388608.0
        else:
            a = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        return a.reshape(-1, self._channels)[:, :2]

    def read(self, n: int) -> np.ndarray:
        if self.ended:
            return np.zeros((n, 2), dtype=np.float32)
        parts: list[np.ndarray] = []
        got = 0
        rewound = False
        while got < n:
            part = self._decode(self._wav.readframes(n - got))
            if len(part):
                parts.append(part)
                got += len(part)
                rewound = False
            elif self.loop and not rewound:  # a second empty read after rewinding means no data at all
                self._wav.rewind()
                rewound = True
            else:
                self.ended = True
                parts.append(np.zeros((n - got, min(2, self._channels)), dtype=np.float32))
                got = n
        blk = np.concatenate(parts, axis=0)
        return blk

    def close(self) -> None:
        try:
            self._wav.close()
        except Exception:  # noqa: BLE001
            pass


def _load_sounddevice() -> Any:
    try:
        import sounddevice  # type: ignore[import-not-found]
    except ImportError as exc:
        raise AudioUnavailable(
            "audio capture needs the optional 'sounddevice' package (pip install chromaflow[audio])"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - e.g. OSError: PortAudio library not found
        raise AudioUnavailable(f"audio capture library could not be loaded: {exc}") from exc
    return sounddevice


# --------------------------------------------------------------------------- snapclient source

SNAPCLIENT_ENV = "CHROMAFLOW_SNAPCLIENT_BINARY"
SNAPCLIENT_DEFAULT_BINARY = "snapclient"


def pcm_frame_bytes(bits: int, channels: int) -> int:
    """Bytes per sample frame. Snapcast stores 24-bit audio in 32-bit containers (4 bytes/sample)."""
    return (2 if int(bits) == 16 else 4) * int(channels)


def decode_pcm(raw: bytes | bytearray | memoryview, bits: int, channels: int) -> np.ndarray:
    """Decode little-endian signed interleaved PCM into a float32 ``(frames, channels)`` array.

    A trailing partial frame is dropped. 24-bit samples are the low 24 bits of a 32-bit
    little-endian word (the Snapcast layout); any garbage in the top byte is ignored.
    """
    ch = max(1, int(channels))
    fb = pcm_frame_bytes(bits, ch)
    raw = bytes(raw)
    raw = raw[: len(raw) - len(raw) % fb]
    if bits == 16:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif bits == 24:
        v = np.frombuffer(raw, dtype="<i4").astype(np.int32)
        v = (v << 8) >> 8  # sign-extend the low 24 bits
        a = v.astype(np.float32) / 8388608.0
    elif bits == 32:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported PCM bit depth: {bits}")
    return a.reshape(-1, ch)


class PcmFramer:
    """Re-blocks an arbitrary byte stream into frame-aligned blocks of ``block_frames`` frames."""

    def __init__(self, bits: int, channels: int, block_frames: int):
        self.bits = int(bits)
        self.channels = int(channels)
        self.frame_bytes = pcm_frame_bytes(bits, channels)
        self.block_frames = max(1, int(block_frames))
        self._buf = bytearray()

    @property
    def pending_bytes(self) -> int:
        return len(self._buf)

    def push(self, data: bytes) -> list[np.ndarray]:
        self._buf += data
        size = self.block_frames * self.frame_bytes
        blocks: list[np.ndarray] = []
        pos = 0
        while len(self._buf) - pos >= size:
            blocks.append(decode_pcm(memoryview(self._buf)[pos:pos + size], self.bits, self.channels))
            pos += size
        if pos:
            del self._buf[:pos]
        return blocks


def resolve_snapclient_binary(cfg: Mapping[str, Any]) -> str:
    """The binary to run: ``$CHROMAFLOW_SNAPCLIENT_BINARY`` wins over settings, default ``snapclient``."""
    return (os.environ.get(SNAPCLIENT_ENV, "").strip() or str(cfg.get("snapcast_binary") or "").strip()
            or SNAPCLIENT_DEFAULT_BINARY)


def snapclient_argv(binary: str, cfg: Mapping[str, Any]) -> list[str]:
    """Command line for snapclient 0.31: decoded raw PCM on stdout, no logging, no audio device."""
    return [binary, "--host", str(cfg["snapcast_host"]), "--port", str(int(cfg["snapcast_port"])),
            "--instance", str(int(cfg["snapcast_instance"])), "--logsink", "null",
            "--player", "file:filename=stdout"]


class _SnapclientSource:
    """Manages the ``snapclient`` child process (spawn / non-blocking read / terminate-then-kill).

    Thread model: the analyzer worker spawns, reads and closes; any thread may call :meth:`abort`
    (terminate only, never blocks, never closes pipes) so a blocked read wakes up with EOF promptly.
    """

    TERM_GRACE_S = 1.0

    def __init__(self, cfg: Mapping[str, Any], popen: Callable[..., Any] | None = None):
        self.binary = resolve_snapclient_binary(cfg)
        self.argv = snapclient_argv(self.binary, cfg)
        self.host = str(cfg["snapcast_host"])
        self.port = int(cfg["snapcast_port"])
        self.sample_rate = int(cfg["snapcast_sample_rate"])
        self.bits = int(cfg["snapcast_bits"])
        self.channels = int(cfg["snapcast_channels"])
        self._popen = popen or subprocess.Popen
        self._lock = threading.Lock()
        self._proc: Any = None
        self._aborted = False
        self.info = {"device": f"snapclient {self.host}:{self.port}"}

    @property
    def pid(self) -> int | None:
        p = self._proc
        return int(p.pid) if p is not None else None

    def spawn(self) -> None:
        with self._lock:
            if self._aborted:
                raise AudioUnavailable("snapclient source was stopped")
            try:
                self._proc = self._popen(
                    self.argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    bufsize=0, close_fds=True, start_new_session=(os.name == "posix"), shell=False)
            except FileNotFoundError as exc:
                raise AudioUnavailable(
                    f"snapclient binary {self.binary!r} not found; install it (apt install snapclient) "
                    "or set the binary path") from exc
            except PermissionError as exc:
                raise AudioUnavailable(f"snapclient binary {self.binary!r} is not executable: {exc}") from exc
            except OSError as exc:
                raise AudioUnavailable(
                    f"could not start snapclient ({self.binary!r}): {exc.strerror or exc}; "
                    "is the snapclient package installed (apt install snapclient)?") from exc

    def read(self, timeout: float) -> bytes | None:
        """Next chunk of stdout; ``None`` on timeout, ``b""`` on EOF (process gone)."""
        proc = self._proc
        if proc is None or proc.stdout is None:
            return b""
        try:
            fd = proc.stdout.fileno()
            ready, _, _ = select.select([fd], [], [], timeout)
            if not ready:
                return None
            return os.read(fd, 65536)
        except (OSError, ValueError):
            return b""

    @staticmethod
    def _signal(proc: Any, sig: int) -> None:
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "posix":
                os.killpg(proc.pid, sig)  # own session: also reaches children of a wrapper script
            elif sig == signal.SIGTERM:
                proc.terminate()
            else:
                proc.kill()
        except OSError:
            try:
                proc.terminate() if sig == signal.SIGTERM else proc.kill()
            except Exception:  # noqa: BLE001
                pass

    def abort(self) -> None:
        """Ask the process to exit and refuse further spawns. Non-blocking; safe from any thread."""
        with self._lock:
            self._aborted = True
            proc = self._proc
        self._signal(proc, signal.SIGTERM)

    def stop_process(self) -> int | None:
        """Terminate (then kill) the current process, reap it and close its pipe. Returns the exit code."""
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is None:
            return None
        try:
            if proc.poll() is None:
                self._signal(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=self.TERM_GRACE_S)
                except subprocess.TimeoutExpired:
                    self._signal(proc, signal.SIGKILL)
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:  # pragma: no cover - unkillable (D state)
                        _LOGGER.warning("snapclient (pid %s) did not exit after SIGKILL", proc.pid)
            return proc.poll()
        finally:
            for pipe in (proc.stdout, proc.stdin, proc.stderr):
                try:
                    if pipe is not None:
                        pipe.close()
                except Exception:  # noqa: BLE001
                    pass

    def close(self) -> None:
        with self._lock:
            self._aborted = True
        self.stop_process()


# --------------------------------------------------------------------------- analyzer lifecycle


class AudioAnalyzer:
    """Thread-safe owner of the audio source, analysis core and latest snapshot.

    ``threaded=False`` keeps the analyzer fully passive (no worker thread); drive it with
    :meth:`advance` / :meth:`feed` for deterministic tests.
    """

    STALE_AFTER_S = 1.5
    ENDED_TAIL_S = 3.0  # keep feeding silence this long after a file ends so meters decay
    RECONNECT_S = (1.0, 30.0)  # first / longest wait between attempts to reopen a lost device / restart snapclient
    SNAP_NO_DATA_S = 8.0  # a running snapclient that delivers no PCM for this long is reported

    def __init__(self, *, clock: Callable[[], float] | None = None,
                 sounddevice_loader: Callable[[], Any] | None = None, threaded: bool = True,
                 snapclient_popen: Callable[..., Any] | None = None):
        self._clock = clock or time.monotonic
        self._load_sd = sounddevice_loader or _load_sounddevice
        self._snap_popen = snapclient_popen
        self._snap: dict[str, Any] = {}  # live snapclient diagnostics (guarded by _lock)
        self._threaded = threaded
        self._ctl = threading.RLock()  # serialises lifecycle changes
        self._lock = threading.Lock()  # guards core/snapshot/status
        self._persisted: dict[str, Any] = {"enabled": False}
        self._override: dict[str, Any] | None = None
        self._sig: tuple | None = None
        self._core: AudioAnalysis | None = None
        self._snapshot: AudioSnapshot = SILENT
        self._published_at = 0.0
        self._publish_times: deque[float] = deque(maxlen=64)
        self._frames = 0
        self._gen = 0
        self._state = "disabled"
        self._last_error: str | None = None
        self._source: Any = None
        self._source_info: dict[str, Any] = {}
        self._sample_rate: int | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._retired: list[threading.Thread] = []  # stopped workers that may still be winding down

    # ------------------------------------------------------------------ settings / lifecycle

    def apply_settings(self, settings: Mapping[str, Any] | None, *, retry: bool = False) -> None:
        """Apply (possibly changed) audio settings. Never raises; problems land in ``last_error``.

        An errored source is only restarted when ``retry`` is true (an explicit user action); the
        engine's passive re-application on every store revision must not spam failing opens. The same
        goes for a file that has played to its end. Never blocks on audio I/O (the engine calls this
        from the render loop): a replaced worker winds down in the background.
        """
        from .models import AudioSettings  # local import keeps this module model-light

        try:
            cfg = AudioSettings.model_validate(dict(settings or {})).model_dump()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._last_error = f"invalid audio settings: {exc}"
            return
        with self._ctl:
            with self._lock:
                if self._state != "error":
                    self._last_error = None  # an earlier "invalid settings" report is resolved
            self._persisted = cfg
            self._reconcile(retry=retry)

    def _effective(self) -> dict[str, Any]:
        eff = dict(self._persisted)
        override = self._override  # may be cleared by another thread
        if override is not None:
            eff.update(override["cfg"])
            eff["enabled"] = True
            eff["source"] = "synthetic"
        return eff

    @staticmethod
    def _signature(cfg: Mapping[str, Any]) -> tuple:
        if not cfg.get("enabled"):
            return ("off",)
        base = (cfg["source"],)
        if cfg["source"] == "synthetic":
            return base + (cfg["synthetic_pattern"], cfg["synthetic_bpm"], cfg["synthetic_tone_hz"])
        if cfg["source"] == "file":
            return base + (cfg.get("file_path"), cfg["file_loop"])
        if cfg["source"] == "snapclient":
            return base + (cfg["snapcast_host"], cfg["snapcast_port"], cfg["snapcast_instance"],
                           cfg["snapcast_sample_rate"], cfg["snapcast_bits"], cfg["snapcast_channels"],
                           resolve_snapclient_binary(cfg))
        return base + (cfg.get("device"),)

    def _reconcile(self, retry: bool = False) -> None:
        eff = self._effective()
        sig = self._signature(eff)
        with self._lock:
            if self._core is not None:
                self._core.configure(eff)
        alive = self._thread is not None and self._thread.is_alive()
        stopped = self._state in ("error", "ended")  # needs an explicit retry to start again
        healthy = stopped or alive or not self._threaded
        if sig == self._sig and (not eff.get("enabled") or (healthy and not (stopped and retry))):
            return
        self._teardown()
        self._sig = sig
        if not eff.get("enabled"):
            return
        self._launch(eff)

    def _teardown(self, wait: bool = False) -> None:
        """Stop the worker and publish silence. ``wait`` joins it; otherwise it is retired.

        Bumping the generation first makes anything a retiring worker still produces a no-op. The
        next worker joins the retired ones before opening its source, so two captures never overlap.
        """
        thread, self._thread = self._thread, None
        self._stop.set()
        with self._lock:
            self._gen += 1
            src, self._source = self._source, None
            self._core = None
            self._snapshot = SILENT
            self._published_at = 0.0
            self._publish_times.clear()
            self._state = "disabled"
            self._last_error = None
            self._source_info = {}
            self._sample_rate = None
            self._snap = {}
        if thread is not None:
            self._retired.append(thread)  # the worker closes its own source
            abort = getattr(src, "abort", None)
            if abort is not None:  # a child process: signal it now so a blocked read wakes up promptly
                try:
                    abort()
                except Exception:  # noqa: BLE001
                    pass
        elif src is not None:
            src.close()
        if wait:
            for t in self._retired:
                if t is not threading.current_thread():
                    t.join(timeout=2.0)
                    if t.is_alive():  # pragma: no cover - a stuck driver; the thread is a daemon
                        _LOGGER.warning("audio worker did not stop within 2 s; abandoning it")
        self._retired = [t for t in self._retired if t.is_alive()]

    def _fail(self, gen: int, message: str) -> None:
        with self._lock:
            if gen != self._gen:
                return
            repeated = self._state == "error" and self._last_error == message
            self._state = "error"
            self._last_error = message
            self._snapshot = SILENT
        if not repeated:
            _LOGGER.warning("audio input unavailable: %s", message)

    def _launch(self, eff: dict[str, Any]) -> None:
        with self._lock:
            gen = self._gen
            self._state = "starting"
            self._last_error = None
        self._stop = threading.Event()
        try:
            if eff["source"] == "synthetic":
                source: Any = _SyntheticSource(eff)
            elif eff["source"] == "file":
                source = _FileSource(str(eff.get("file_path") or ""), bool(eff.get("file_loop", True)))
            elif eff["source"] == "snapclient":
                if not self._threaded:
                    self._fail(gen, "snapclient capture requires the threaded analyzer")
                    return
                source = _SnapclientSource(eff, self._snap_popen)  # the process starts in the worker
            else:
                source = None  # device capture is opened inside the worker thread
        except AudioUnavailable as exc:
            self._fail(gen, str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            self._fail(gen, f"audio source failed: {exc}")
            return
        if isinstance(source, _SnapclientSource):
            with self._lock:
                if gen != self._gen:
                    return
                self._source = source
                self._source_info = dict(source.info)
                self._sample_rate = source.sample_rate
                self._core = AudioAnalysis(source.sample_rate, eff)
                self._state = "starting"
                self._snap = {
                    "kind": "snapclient", "host": source.host, "port": source.port,
                    "instance": int(eff["snapcast_instance"]), "sample_rate": source.sample_rate,
                    "bits": source.bits, "channels": source.channels, "binary": source.binary,
                    "pid": None, "process_running": False, "connected": False, "bytes": 0, "frames": 0,
                    "restarts": 0, "last_exit_code": None,
                }
        elif source is not None:
            with self._lock:
                self._source = source
                self._source_info = dict(getattr(source, "info", {}))
                self._sample_rate = source.sample_rate
                self._core = AudioAnalysis(source.sample_rate, eff)
                self._state = "running"
        elif not self._threaded:
            self._fail(gen, "device capture requires the threaded analyzer")
            return
        if not self._threaded:
            return
        t = threading.Thread(target=self._run, args=(gen, eff, self._stop, source, list(self._retired)),
                             name="chromaflow-audio", daemon=True)
        self._thread = t
        t.start()

    def close(self) -> None:
        """Stop everything and publish silence. Safe to call repeatedly."""
        with self._ctl:
            self._override = None
            self._teardown(wait=True)
            self._sig = None

    stop = close

    # ------------------------------------------------------------------ workers

    def _run(self, gen: int, eff: dict[str, Any], stop: threading.Event, source: Any,
             predecessors: list[threading.Thread]) -> None:
        try:
            for t in predecessors:  # an exclusive capture device must be closed before it is reopened
                t.join(timeout=5.0)
            if stop.is_set():
                return
            if isinstance(source, _SnapclientSource):
                self._run_snapclient(gen, source, stop)
            elif source is None:
                self._run_device(gen, eff, stop)
            else:
                self._run_pull(gen, source, stop)
        except Exception as exc:  # noqa: BLE001
            self._fail(gen, f"audio source error: {exc}")
        finally:
            if source is not None:
                source.close()

    def _run_pull(self, gen: int, source: Any, stop: threading.Event) -> None:
        sr = source.sample_rate
        block = int(min(2048, max(128, sr / BLOCK_HZ)))
        due = time.monotonic()
        ended_at: float | None = None
        while not stop.is_set():
            self._feed(gen, source.read(block))
            now = time.monotonic()
            if getattr(source, "ended", False):
                if ended_at is None:
                    ended_at = now
                    with self._lock:
                        if gen == self._gen:
                            self._state = "ended"
                elif now - ended_at > self.ENDED_TAIL_S:
                    return  # nothing left to play: do not analyse silence forever
            due += block / sr
            wait = due - now
            if wait < -0.25:
                due = now
            elif wait > 0.0:
                stop.wait(wait)

    def _snap_set(self, gen: int, **kw: Any) -> None:
        with self._lock:
            if gen == self._gen and self._snap:
                self._snap.update(kw)

    def _run_snapclient(self, gen: int, src: _SnapclientSource, stop: threading.Event) -> None:
        """Run snapclient until stopped; restart it with backoff when it exits or crashes.

        A binary that cannot be started at all (missing / not executable) is a setup problem: report it
        and wait for an explicit retry instead of spinning.
        """
        first, longest = self.RECONNECT_S
        delay = first
        block = int(min(2048, max(128, src.sample_rate / BLOCK_HZ)))
        while not stop.is_set():
            try:
                src.spawn()
            except AudioUnavailable as exc:
                if not stop.is_set():
                    self._fail(gen, str(exc))
                return
            self._snap_set(gen, pid=src.pid, process_running=True, connected=False)
            framer = PcmFramer(src.bits, src.channels, block)
            got = False
            try:
                got = self._pump_snapclient(gen, src, stop, framer)
            finally:
                code = src.stop_process()
            if stop.is_set():
                return
            with self._lock:
                if gen == self._gen and self._snap:
                    self._snap.update(pid=None, process_running=False, connected=False,
                                      last_exit_code=code, restarts=self._snap.get("restarts", 0) + 1)
            self._fail(gen, f"snapclient exited unexpectedly (exit code {code}); restarting")
            if got:
                delay = first
            stop.wait(delay)
            delay = min(delay * 2.0, longest)

    def _pump_snapclient(self, gen: int, src: _SnapclientSource, stop: threading.Event,
                         framer: PcmFramer) -> bool:
        """Read PCM from the process until EOF/stop; returns whether any audio arrived."""
        got = False
        down = False  # currently reported as "not delivering audio"
        last_data = time.monotonic()
        while not stop.is_set():
            chunk = src.read(0.25)
            now = time.monotonic()
            if chunk is None:
                if not down and now - last_data > self.SNAP_NO_DATA_S:
                    down = True
                    self._snap_set(gen, connected=False)
                    self._fail(gen, f"snapclient is running but no audio is arriving from "
                                    f"{src.host}:{src.port} (server unreachable or stream idle)")
                continue
            if not chunk:
                return got  # EOF: the process exited (or was told to)
            last_data = now
            if not got or down:
                got, down = True, False
                with self._lock:
                    if gen == self._gen:
                        self._state = "running"
                        self._last_error = None
                        if self._snap:
                            self._snap["connected"] = True
            blocks = framer.push(chunk)
            with self._lock:  # counters first, so a visible snapshot never precedes its statistics
                if gen == self._gen and self._snap:
                    self._snap["bytes"] += len(chunk)
                    self._snap["frames"] += sum(len(b) for b in blocks)
            for blk in blocks:
                self._feed(gen, blk)
        return got

    def _run_device(self, gen: int, eff: dict[str, Any], stop: threading.Event) -> None:
        """Capture until stopped; reopen with backoff when a device that worked goes away."""
        first, longest = self.RECONNECT_S
        delay = first
        had_audio = False
        while not stop.is_set():
            opened_before = self._frames
            try:
                self._capture(gen, eff, stop)
                return
            except AudioUnavailable as exc:
                self._fail(gen, str(exc))
            except Exception as exc:  # noqa: BLE001 - PortAudioError etc.
                self._fail(gen, f"audio capture failed: {exc}")
            if self._frames > opened_before:
                had_audio, delay = True, first
            elif not had_audio:
                return  # never delivered audio: a setup problem, wait for an explicit retry
            stop.wait(delay)
            delay = min(delay * 2.0, longest)

    def _capture(self, gen: int, eff: dict[str, Any], stop: threading.Event) -> None:
        stream = None
        try:
            sd = self._load_sd()
            devices = sd.query_devices()
            inputs = [d for d in devices if d.get("max_input_channels", 0) > 0]
            if not inputs:
                raise AudioUnavailable("no audio capture device found")
            wanted = eff.get("device")
            if wanted is None:
                dev: Any = None
                try:
                    default_in = sd.default.device[0]
                    if default_in is None or int(default_in) < 0:
                        default_in = None
                except Exception:  # noqa: BLE001
                    default_in = None
                info = devices[int(default_in)] if default_in is not None else inputs[0]
                if default_in is not None:
                    dev = int(default_in)
            else:
                dev = int(wanted) if str(wanted).isdigit() else str(wanted)
                try:
                    info = sd.query_devices(dev, "input")
                except Exception as exc:  # noqa: BLE001
                    raise AudioUnavailable(f"audio capture device {wanted!r} not found") from exc
            sr = int(info.get("default_samplerate") or DEFAULT_SAMPLE_RATE)
            channels = int(min(2, max(1, info.get("max_input_channels", 1))))
            with self._lock:
                if gen != self._gen:
                    return
                self._core = AudioAnalysis(sr, eff)
                self._sample_rate = sr
                self._source_info = {"device": str(info.get("name", "device")), "channels": channels}

            def _callback(indata, frames, time_info, status):  # noqa: ANN001
                self._feed(gen, indata.copy())

            stream = sd.InputStream(device=dev, channels=channels, samplerate=sr, blocksize=int(sr / BLOCK_HZ),
                                    dtype="float32", callback=_callback)
            stream.start()
            with self._lock:
                if gen == self._gen:
                    self._state = "running"
                    self._last_error = None
            while not stop.wait(0.25):
                if getattr(stream, "active", True) is False:
                    raise AudioUnavailable("audio capture stopped; the device may have been disconnected")
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass

    # ------------------------------------------------------------------ feeding / reading

    def _feed(self, gen: int | None, block: Any) -> AudioSnapshot:
        with self._lock:
            if gen is not None and gen != self._gen:
                return self._snapshot
            if self._core is None:
                self._core = AudioAnalysis(DEFAULT_SAMPLE_RATE, self._effective())
            snap = self._core.process(block)
            self._snapshot = snap
            now = self._clock()
            self._published_at = now
            self._publish_times.append(now)
            self._frames += 1
            return snap

    def feed(self, block: Any) -> AudioSnapshot:
        """Feed a sample block directly (tests / manual sources). Thread-safe."""
        return self._feed(None, block)

    def advance(self, seconds: float) -> AudioSnapshot:
        """Deterministically pull ``seconds`` of audio from the configured pull source."""
        with self._lock:
            source = self._source
            sr = self._sample_rate
        if source is None or sr is None:
            return self._snapshot
        block = int(min(2048, max(128, sr / BLOCK_HZ)))
        remaining = int(seconds * sr)
        snap = self._snapshot
        while remaining > 0:
            n = min(block, remaining)
            snap = self._feed(None, source.read(n))
            remaining -= n
        return snap

    def snapshot(self, now: float | None = None) -> AudioSnapshot:
        """Latest immutable snapshot (silence when disabled, errored or stale)."""
        self._check_override()
        snap = self._snapshot
        if snap.active and self._thread is not None:
            t = self._clock() if now is None else now
            if t - self._published_at > self.STALE_AFTER_S:
                return SILENT
        return snap

    # ------------------------------------------------------------------ synthetic test override

    def start_synthetic_test(self, *, pattern: str = "music", bpm: float = 120.0, tone_hz: float = 440.0,
                             duration_s: float = 10.0) -> None:
        """Temporarily drive the analyzer from the synthetic generator (never persisted)."""
        with self._ctl:
            self._override = {
                "until": self._clock() + float(duration_s),
                "cfg": {"synthetic_pattern": pattern, "synthetic_bpm": float(bpm),
                        "synthetic_tone_hz": float(tone_hz)},
            }
            self._reconcile()

    def stop_synthetic_test(self) -> None:
        with self._ctl:
            if self._override is not None:
                self._override = None
                self._reconcile()

    def _check_override(self) -> None:
        ov = self._override
        if ov is not None and self._clock() >= ov["until"]:
            with self._ctl:
                if self._override is ov:  # not replaced by a new test meanwhile
                    self.stop_synthetic_test()

    # ------------------------------------------------------------------ introspection

    def list_devices(self) -> dict[str, Any]:
        """Capture devices when ``sounddevice`` works; otherwise an empty list plus the reason."""
        try:
            sd = self._load_sd()
            raw = sd.query_devices()
            default_in = None
            try:
                d = sd.default.device[0]
                default_in = int(d) if d is not None and int(d) >= 0 else None
            except Exception:  # noqa: BLE001
                pass
            if default_in is not None and not (
                    default_in < len(raw) and raw[default_in].get("max_input_channels", 0) > 0):
                default_in = None
            devices = [
                {"index": i, "name": str(d.get("name", f"device {i}")),
                 "channels": int(d.get("max_input_channels", 0)),
                 "default_samplerate": float(d.get("default_samplerate") or 0.0),
                 "default": i == default_in}
                for i, d in enumerate(raw) if d.get("max_input_channels", 0) > 0
            ]
            return {"available": True, "devices": devices, "default": default_in, "error": None}
        except AudioUnavailable as exc:
            return {"available": False, "devices": [], "default": None, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "devices": [], "default": None,
                    "error": f"could not list audio devices: {exc}"}

    @property
    def running(self) -> bool:
        return self._state in ("running", "ended", "starting")

    def status(self, *, arrays: bool = True) -> dict[str, Any]:
        snap = self.snapshot()
        with self._lock:
            times = list(self._publish_times)
            fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) >= 2 and times[-1] > times[0] else 0.0
            if snap is SILENT or (self._clock() - self._published_at) > 3.0:
                fps = 0.0
            ov = self._override
            return {
                "enabled": bool(self._effective().get("enabled")),
                "persisted_enabled": bool(self._persisted.get("enabled")),
                "state": self._state,
                "source": self._effective().get("source"),
                "running": self._state in ("running", "ended", "starting"),
                "last_error": self._last_error,
                "sample_rate": self._sample_rate,
                "device": self._source_info.get("device"),
                "snapclient": dict(self._snap) if self._snap and self._effective().get("source") == "snapclient"
                else None,
                "frames": self._frames,
                "analysis_hz": round(fps, 1),
                "test_override": None if ov is None else {
                    "remaining_s": round(max(0.0, ov["until"] - self._clock()), 2), **ov["cfg"]},
                "snapshot": snap.to_dict(arrays=arrays),
            }

    def compact_status(self) -> dict[str, Any]:
        """Tiny payload for engine state / websocket (no arrays)."""
        snap = self.snapshot()
        with self._lock:
            return {
                "enabled": bool(self._effective().get("enabled")),
                "state": self._state,
                "source": self._effective().get("source"),
                "last_error": self._last_error,
                "test": self._override is not None,
                **snap.compact(),
            }
