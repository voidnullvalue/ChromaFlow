import { api } from "../api";
import { h, mount } from "../dom";
import { icon } from "../icons";
import { errorMessage, store } from "../store";
import {
  badge,
  btn,
  card,
  checkbox,
  labeled,
  numberInput,
  sectionHead,
  selectEl,
  slider,
  statusPill,
  textInput,
  toast,
  toggleSwitch,
} from "../ui";

export const BAND_KEYS = ["bass", "low_mid", "mid", "high_mid", "treble"] as const;
export const BAND_LABELS: Record<string, string> = {
  bass: "Bass",
  low_mid: "Low mid",
  mid: "Mid",
  high_mid: "High mid",
  treble: "Treble",
};
const BAND_RANGES: Record<string, string> = {
  bass: "20–150 Hz",
  low_mid: "150–500 Hz",
  mid: "0.5–2 kHz",
  high_mid: "2–6 kHz",
  treble: "6–16 kHz",
};

interface AudioSettings {
  enabled: boolean;
  source: "synthetic" | "file" | "device" | "snapclient";
  device: string | null;
  file_path: string | null;
  file_loop: boolean;
  gain: number;
  offset: number;
  sensitivity: number;
  decay: number;
  beat_sensitivity: number;
  agc: boolean;
  synthetic_pattern: "music" | "pulse" | "tone" | "sweep";
  synthetic_bpm: number;
  synthetic_tone_hz: number;
  snapcast_host: string;
  snapcast_port: number;
  snapcast_instance: number;
  snapcast_sample_rate: number;
  snapcast_bits: 16 | 24 | 32;
  snapcast_channels: 1 | 2;
  snapcast_binary: string | null;
}

/** Human description of the analyzer state, shared with the dashboard widget. */
export function audioStateInfo(a: any): { label: string; tone: string; detail: string } {
  if (!a) return { label: "Unknown", tone: "muted", detail: "Waiting for the engine…" };
  if (a.state === "error") return { label: "Unavailable", tone: "error", detail: a.last_error || "The audio source could not be started." };
  if (!a.enabled) return { label: "Off", tone: "muted", detail: "Audio input is disabled. Audio-reactive effects show their idle glow." };
  if (a.state === "starting") {
    return {
      label: "Starting",
      tone: "warn",
      detail: a.source === "snapclient" ? "Starting snapclient and waiting for audio from the Snapcast server…" : "Opening the audio source…",
    };
  }
  if (a.state === "ended") return { label: "File ended", tone: "warn", detail: "The audio file finished (looping is off)." };
  if (a.state === "running") return { label: a.test ? "Test signal" : "Listening", tone: "live", detail: "" };
  return { label: String(a.state || "Idle"), tone: "neutral", detail: "" };
}

function pct(v: number): string {
  return `${Math.round(Math.max(0, Math.min(1, v)) * 100)}%`;
}

function meterBar(label: string, sub?: string): { el: HTMLElement; set: (v: number, peak?: number) => void } {
  const fill = h("div", { class: "meter-fill" });
  const peak = h("div", { class: "meter-peak" });
  const val = h("span", { class: "meter-val mono small muted", text: "0%" });
  const track = h("div", { class: "meter-track", role: "meter", "aria-label": label, "aria-valuemin": 0, "aria-valuemax": 100 }, fill, peak);
  const el = h(
    "div",
    { class: "meter-row" },
    h("div", { class: "meter-name" }, h("span", { text: label }), sub ? h("span", { class: "muted small", text: sub }) : null),
    track,
    val,
  );
  return {
    el,
    set(v: number, p?: number) {
      const c = Math.max(0, Math.min(1, v || 0));
      fill.style.width = `${c * 100}%`;
      if (p !== undefined) {
        peak.style.left = `${Math.max(0, Math.min(1, p)) * 100}%`;
        peak.style.opacity = p > 0.02 ? "1" : "0";
      }
      val.textContent = pct(c);
      track.setAttribute("aria-valuenow", String(Math.round(c * 100)));
    },
  };
}

export function renderAudio(root: HTMLElement): () => void {
  let disposed = false;
  let inflight = false;
  let status: any = null;
  let saved: AudioSettings | null = null;
  let draft: AudioSettings | null = null;
  let devices: any = null;
  let devicesLoading = false;
  let saving = false;

  // Live display state, eased towards the latest polled snapshot in the animation loop.
  const target = { spectrum: new Array<number>(64).fill(0), waveform: new Array<number>(128).fill(0) };
  const shown = { spectrum: new Array<number>(64).fill(0), waveform: new Array<number>(128).fill(0) };
  let beatAt = 0;
  let lastBeatCount = 0;

  // ---- structure
  const stateBox = h("div", { class: "audio-state" });
  const notice = h("div", { class: "audio-notice" });
  const formBox = h("div", { class: "stack audio-form" });
  const actionsBox = h("div", { class: "row gap wrap" });

  const levelMeter = meterBar("Level", "RMS + peak hold");
  const bandMeters = BAND_KEYS.map((k) => ({ key: k, m: meterBar(BAND_LABELS[k], BAND_RANGES[k]) }));
  const leftMeter = meterBar("Left");
  const rightMeter = meterBar("Right");
  const balanceMarker = h("div", { class: "balance-marker" });
  const balanceLabel = h("span", { class: "mono small muted", text: "centre" });
  const beatDot = h("span", { class: "beat-dot", "aria-hidden": "true" });
  const beatLabel = h("span", { class: "beat-label", text: "No beat" });
  const bpmLabel = h("span", { class: "bpm-label mono", text: "— BPM" });
  const analysisLabel = h("span", { class: "mono small muted", text: "" });

  const spectrumCanvas = h("canvas", { class: "audio-canvas spectrum-canvas", width: 640, height: 180, "aria-label": "Spectrum analyzer", role: "img" });
  const waveCanvas = h("canvas", { class: "audio-canvas wave-canvas", width: 640, height: 70, "aria-label": "Waveform", role: "img" });

  const metersCard = card(
    sectionHead("Live meters", "Normalised 0–100 % on a dB scale; the values the effects receive each frame."),
    h("div", { class: "meter-group" }, levelMeter.el, ...bandMeters.map((b) => b.m.el)),
    h("div", { class: "divider" }),
    h(
      "div",
      { class: "audio-extra" },
      h(
        "div",
        { class: "audio-stereo" },
        h("div", { class: "stat-label", text: "Stereo balance" }),
        h("div", { class: "balance-track" }, h("i", { class: "balance-center" }), balanceMarker),
        h("div", { class: "row-between" }, h("span", { class: "muted small", text: "L" }), balanceLabel, h("span", { class: "muted small", text: "R" })),
        h("div", { class: "audio-lr" }, leftMeter.el, rightMeter.el),
      ),
      h(
        "div",
        { class: "audio-beat" },
        h("div", { class: "stat-label", text: "Beat" }),
        h("div", { class: "row gap" }, beatDot, h("div", { class: "stack-tight" }, beatLabel, bpmLabel)),
        analysisLabel,
      ),
    ),
    h("div", { class: "divider" }),
    h("div", { class: "stat-label", text: "Spectrum (30 Hz – 16 kHz, log scale)" }),
    spectrumCanvas,
    h(
      "div",
      { class: "audio-axis mono small muted" },
      ...[["30", 0], ["100", 0.192], ["500", 0.448], ["2k", 0.669], ["8k", 0.89], ["16k Hz", 1]].map(([label, pos]) =>
        h("span", { class: "audio-tick", style: { left: `${(pos as number) * 100}%` }, text: String(label) }),
      ),
    ),
    h("div", { class: "stat-label", text: "Waveform" }),
    waveCanvas,
  );

  const inputCard = card(
    sectionHead("Audio input", "Choose what ChromaFlow listens to. Nothing is captured until you enable it."),
    notice,
    formBox,
    actionsBox,
  );

  const layout = h(
    "div",
    { class: "view audio-view" },
    sectionHead(
      "Audio",
      "Analyse sound (spectrum, bands, beat, BPM, stereo) and feed it to audio-reactive effects across your space.",
      stateBox,
    ),
    h("div", { class: "two-col audio-cols" }, inputCard, metersCard),
  );
  mount(root, layout);

  // ---- settings form -----------------------------------------------------------------------

  const isDirty = () => !!saved && !!draft && JSON.stringify(saved) !== JSON.stringify(draft);

  function patch<K extends keyof AudioSettings>(key: K, value: AudioSettings[K], rebuild = false) {
    if (!draft) return;
    draft[key] = value;
    refreshActions();
    if (rebuild) buildForm();
  }

  function numField(label: string, key: "gain" | "offset" | "sensitivity" | "decay" | "beat_sensitivity", min: number, max: number, step: number, hint?: string): HTMLElement {
    const d = draft!;
    return labeled(label, slider(d[key], min, max, step, (v) => patch(key, v)), hint);
  }

  function buildForm() {
    if (disposed) return;
    if (!draft) {
      mount(formBox, h("p", { class: "muted", text: "Loading audio settings…" }));
      return;
    }
    const d = draft;
    const rows: HTMLElement[] = [];
    rows.push(
      h(
        "div",
        { class: "row-between audio-enable" },
        toggleSwitch(d.enabled, (v) => void setEnabled(v), "Audio analysis enabled", "Start or stop audio capture/analysis immediately"),
        h("span", { class: "muted small", text: d.enabled ? "Analysing now" : "Off — effects use their idle state" }),
      ),
    );
    rows.push(
      labeled(
        "Source",
        selectEl(
          [
            { value: "synthetic", label: "Synthetic test signal (no hardware)" },
            { value: "file", label: "WAV file" },
            { value: "device", label: "Capture device (microphone / line-in / loopback)" },
            { value: "snapclient", label: "Snapclient (Snapcast stream)" },
          ],
          d.source,
          (v) => {
            patch("source", v as AudioSettings["source"], true);
            if (v === "device" && !devices) void loadDevices();
          },
        ),
      ),
    );
    if (d.source === "synthetic") {
      rows.push(
        h(
          "div",
          { class: "form-grid tight" },
          labeled(
            "Pattern",
            selectEl(
              [
                { value: "music", label: "Music (kick, snare, hats, bass)" },
                { value: "pulse", label: "Kick pulse train" },
                { value: "tone", label: "Steady tone" },
                { value: "sweep", label: "Frequency sweep" },
              ],
              d.synthetic_pattern,
              (v) => patch("synthetic_pattern", v as AudioSettings["synthetic_pattern"], true),
            ),
          ),
          d.synthetic_pattern === "tone"
            ? labeled("Tone frequency (Hz)", numberInput(d.synthetic_tone_hz, { min: 20, max: 16000, step: 1, onInput: (v) => patch("synthetic_tone_hz", v) }))
            : labeled("Tempo (BPM)", numberInput(d.synthetic_bpm, { min: 40, max: 220, step: 1, onInput: (v) => patch("synthetic_bpm", v) })),
        ),
      );
    } else if (d.source === "file") {
      rows.push(
        labeled(
          "File path on the ChromaFlow host",
          textInput(d.file_path || "", { placeholder: "/path/to/track.wav", mono: true, onInput: (v) => patch("file_path", v.trim() ? v : null) }),
          "PCM WAV (8/16/24/32-bit). Read on the server, not uploaded.",
        ),
      );
      rows.push(checkbox(d.file_loop, (v) => patch("file_loop", v), "Loop the file"));
    } else if (d.source === "snapclient") {
      rows.push(
        h(
          "div",
          { class: "form-grid tight" },
          labeled(
            "Snapserver host",
            textInput(d.snapcast_host || "", { placeholder: "192.168.88.17", mono: true, onInput: (v) => patch("snapcast_host", v.trim()) }),
            "Hostname or IP of the Snapcast server.",
          ),
          labeled("Port", numberInput(d.snapcast_port, { min: 1, max: 65535, step: 1, onInput: (v) => patch("snapcast_port", Math.round(v)) }), "Snapserver stream port (default 1704)."),
          labeled(
            "Client instance",
            numberInput(d.snapcast_instance, { min: 1, max: 255, step: 1, onInput: (v) => patch("snapcast_instance", Math.round(v)) }),
            "Distinguishes several snapclients on this host in the Snapcast client list.",
          ),
          labeled(
            "Sample rate (Hz)",
            numberInput(d.snapcast_sample_rate, { min: 8000, max: 192000, step: 1, onInput: (v) => patch("snapcast_sample_rate", Math.round(v)) }),
            "Must match the Snapcast stream, e.g. 48000:16:2.",
          ),
          labeled(
            "Bits",
            selectEl(
              [
                { value: "16", label: "16-bit" },
                { value: "24", label: "24-bit" },
                { value: "32", label: "32-bit" },
              ],
              String(d.snapcast_bits),
              (v) => patch("snapcast_bits", Number(v) as AudioSettings["snapcast_bits"]),
            ),
          ),
          labeled(
            "Channels",
            selectEl(
              [
                { value: "2", label: "Stereo (2)" },
                { value: "1", label: "Mono (1)" },
              ],
              String(d.snapcast_channels),
              (v) => patch("snapcast_channels", Number(v) as AudioSettings["snapcast_channels"]),
            ),
          ),
        ),
      );
      rows.push(
        labeled(
          "snapclient binary (optional)",
          textInput(d.snapcast_binary || "", { placeholder: "snapclient", mono: true, onInput: (v) => patch("snapcast_binary", v.trim() ? v : null) }),
          "Name or path; empty uses \"snapclient\" from PATH. ChromaFlow starts its own snapclient writing raw PCM to stdout — no playback device or ALSA needed. Install with: apt install snapclient",
        ),
      );
    } else {
      const opts = [{ value: "", label: "System default input" }];
      for (const dev of devices?.devices || []) {
        opts.push({ value: dev.name, label: `${dev.name}${dev.default ? " (default)" : ""} · ${dev.channels} ch` });
      }
      if (d.device && !opts.some((o) => o.value === d.device)) opts.push({ value: d.device, label: `${d.device} (not currently listed)` });
      rows.push(
        labeled(
          "Capture device",
          h(
            "div",
            { class: "row gap" },
            selectEl(opts, d.device || "", (v) => patch("device", v || null), "grow"),
            btn("", { icon: "refresh", small: true, title: "Rescan capture devices", variant: "ghost", disabled: devicesLoading, onClick: () => void loadDevices() }),
          ),
        ),
      );
      if (devicesLoading) rows.push(h("p", { class: "muted small", text: "Scanning devices…" }));
      else if (devices && !devices.available) {
        rows.push(
          h(
            "div",
            { class: "notice warn" },
            icon("warning", 16),
            h("span", { text: devices.error || "Audio capture is not available on this host." }),
          ),
        );
      } else if (devices && devices.devices.length === 0) {
        rows.push(h("p", { class: "muted small", text: "No capture devices were found on the server." }));
      }
    }
    rows.push(h("div", { class: "divider" }));
    rows.push(
      h(
        "div",
        { class: "stack" },
        numField("Input gain", "gain", 0.1, 10, 0.05, "Calibration multiplier applied before analysis."),
        numField("Sensitivity", "sensitivity", 0, 1, 0.01, "Higher shows quieter detail (lowers the noise floor)."),
        numField("Decay / smoothing", "decay", 0, 1, 0.01, "How slowly meters and bands fall back down."),
        numField("Beat sensitivity", "beat_sensitivity", 0, 1, 0.01, "Higher triggers beats on softer onsets."),
        numField("Level offset", "offset", -0.5, 0.5, 0.01, "Added to every meter; use to calibrate a noisy floor."),
        checkbox(d.agc, (v) => patch("agc", v), "Automatic gain (boost quiet sources)"),
      ),
    );
    mount(formBox, rows);
    refreshActions();
  }

  function refreshActions() {
    const dirty = isDirty();
    mount(
      actionsBox,
      btn(saving ? "Applying…" : "Save & apply", { icon: "check", variant: "primary", disabled: !dirty || saving, onClick: () => void save() }),
      btn("Revert", {
        variant: "ghost",
        disabled: !dirty || saving,
        onClick: () => {
          draft = saved ? { ...saved } : null;
          buildForm();
        },
      }),
      btn("Test signal (10 s)", { icon: "zap", variant: "soft", title: "Temporarily drive the meters with the synthetic signal; does not change saved settings", onClick: () => void testSignal() }),
      dirty ? badge("unsaved changes", "warn") : badge("applied", "ok"),
    );
  }

  async function loadSettings() {
    try {
      const s = (await api("/audio/settings")) as AudioSettings;
      saved = { ...s };
      draft = { ...s };
      if (draft.source === "device") void loadDevices();
    } catch (e) {
      toast(errorMessage(e), "error");
    }
    buildForm();
  }

  async function loadDevices() {
    devicesLoading = true;
    if (draft?.source === "device") buildForm();
    try {
      devices = await api("/audio/devices");
    } catch (e) {
      devices = { available: false, devices: [], error: errorMessage(e) };
    }
    devicesLoading = false;
    if (draft?.source === "device") buildForm();
  }

  async function save() {
    if (!draft || saving) return;
    saving = true;
    refreshActions();
    try {
      const updated = (await api("/audio/settings", { method: "PUT", body: draft })) as AudioSettings;
      saved = { ...updated };
      draft = { ...updated };
      await store.refreshSettings().catch(() => {});
      toast("Audio settings applied", "success");
      await poll();
    } catch (e) {
      toast(errorMessage(e), "error");
    }
    saving = false;
    buildForm();
  }

  async function setEnabled(v: boolean) {
    if (!draft) return;
    try {
      const updated = (await api("/audio/settings", { method: "PUT", body: { enabled: v } })) as AudioSettings;
      if (saved) saved.enabled = updated.enabled;
      draft.enabled = updated.enabled;
      toast(v ? "Audio analysis started" : "Audio analysis stopped", "success");
      await poll();
    } catch (e) {
      draft.enabled = !v;
      toast(errorMessage(e), "error");
    }
    buildForm();
  }

  async function testSignal() {
    try {
      await api("/audio/synthetic", {
        method: "POST",
        body: { pattern: draft?.synthetic_pattern || "music", bpm: draft?.synthetic_bpm || 120, tone_hz: draft?.synthetic_tone_hz || 440, duration_s: 10 },
      });
      toast("Synthetic test signal running for 10 s", "info");
      await poll();
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  // ---- live status ---------------------------------------------------------------------------

  function renderStatus() {
    if (disposed) return;
    const info = audioStateInfo(status ? { ...status, test: !!status.test_override } : null);
    mount(stateBox, statusPill(info.label, info.tone));
    const parts: HTMLElement[] = [];
    if (status?.state === "error") {
      parts.push(h("div", { class: "notice error" }, icon("warning", 16), h("span", { text: info.detail })));
      const sc = status.source === "snapclient" ? status.snapclient : null;
      if (sc && sc.restarts) {
        parts.push(h("div", { class: "notice" }, icon("info", 16), h("span", { text: `snapclient ${sc.host}:${sc.port}: ${sc.restarts} restart${sc.restarts === 1 ? "" : "s"}, last exit code ${sc.last_exit_code ?? "n/a"}. It is restarted automatically with backoff.` })));
      }
    } else if (status && !status.enabled) {
      parts.push(h("div", { class: "notice" }, icon("info", 16), h("span", { text: info.detail })));
    } else if (status?.state === "ended") {
      parts.push(h("div", { class: "notice warn" }, icon("info", 16), h("span", { text: info.detail })));
    } else if (status?.test_override) {
      parts.push(h("div", { class: "notice" }, icon("zap", 16), h("span", { text: `Temporary test signal (${Math.ceil(status.test_override.remaining_s)} s left). Saved settings are unchanged.` })));
    } else if (status?.source === "snapclient" && status?.snapclient) {
      const sc = status.snapclient;
      const fmt = `${sc.sample_rate} Hz · ${sc.bits}-bit · ${sc.channels} ch`;
      const traffic = `${(Number(sc.bytes || 0) / 1048576).toFixed(1)} MB received${sc.restarts ? ` · ${sc.restarts} restart${sc.restarts === 1 ? "" : "s"}` : ""}`;
      const detail = `snapclient ${sc.host}:${sc.port} (instance ${sc.instance}${sc.pid ? `, pid ${sc.pid}` : ""}) · ${fmt} · ${sc.connected ? "receiving audio" : sc.process_running ? "connecting, no audio yet" : "not running"} · ${traffic}`;
      parts.push(h("div", { class: `notice ${sc.connected ? "success" : "warn"}` }, icon(sc.connected ? "check" : "info", 16), h("span", { text: detail })));
    } else if (status?.device) {
      parts.push(h("div", { class: "notice success" }, icon("check", 16), h("span", { text: `Source: ${status.device}${status.sample_rate ? ` · ${status.sample_rate} Hz` : ""}` })));
    }
    mount(notice, parts);
  }

  function applySnapshot() {
    if (disposed) return;
    const snap = status?.snapshot;
    const live = !!status?.enabled && status?.state !== "error";
    levelMeter.set(live ? snap?.level ?? 0 : 0, live ? snap?.peak ?? 0 : 0);
    for (const b of bandMeters) b.m.set(live ? snap?.bands?.[b.key] ?? 0 : 0);
    leftMeter.set(live ? snap?.stereo?.left ?? 0 : 0);
    rightMeter.set(live ? snap?.stereo?.right ?? 0 : 0);
    const bal: number = live ? snap?.stereo?.balance ?? 0 : 0;
    balanceMarker.style.left = `${50 + bal * 50}%`;
    balanceLabel.textContent = Math.abs(bal) < 0.04 ? "centre" : bal < 0 ? `${Math.round(-bal * 100)}% left` : `${Math.round(bal * 100)}% right`;
    const count: number = live ? snap?.beat_count ?? 0 : 0;
    if (count !== lastBeatCount) {
      if (count > lastBeatCount) beatAt = performance.now();
      lastBeatCount = count;
    }
    const bpm: number = live ? snap?.bpm ?? 0 : 0;
    bpmLabel.textContent = bpm > 0 ? `${bpm.toFixed(1)} BPM` : "— BPM";
    beatLabel.textContent = !live ? "No audio" : count > 0 ? `${count} beats detected` : "Listening for beats…";
    analysisLabel.textContent = live && status?.analysis_hz ? `analysis ${Number(status.analysis_hz).toFixed(0)} Hz` : "";
    target.spectrum = live && Array.isArray(snap?.spectrum) ? snap.spectrum : new Array<number>(64).fill(0);
    target.waveform = live && Array.isArray(snap?.waveform) ? snap.waveform : new Array<number>(128).fill(0);
  }

  async function poll() {
    if (disposed || inflight) return;
    inflight = true;
    try {
      status = await api("/audio/status");
    } catch (e) {
      status = { enabled: false, state: "error", last_error: errorMessage(e), snapshot: null };
    } finally {
      inflight = false;
    }
    renderStatus();
    applySnapshot();
  }

  // ---- canvas animation ---------------------------------------------------------------------

  function drawSpectrum() {
    const ctx = spectrumCanvas.getContext("2d");
    if (!ctx) return;
    const w = spectrumCanvas.width;
    const hgt = spectrumCanvas.height;
    ctx.clearRect(0, 0, w, hgt);
    ctx.fillStyle = "rgba(8, 12, 21, 0.6)";
    ctx.fillRect(0, 0, w, hgt);
    const n = shown.spectrum.length;
    const bw = w / n;
    for (let i = 0; i < n; i++) {
      const v = Math.max(0, Math.min(1, shown.spectrum[i]));
      const bh = Math.max(2, v * (hgt - 6));
      ctx.fillStyle = `hsl(${Math.round(340 - (i / (n - 1)) * 300)}, 85%, ${45 + v * 20}%)`;
      ctx.fillRect(i * bw + 1, hgt - bh, Math.max(1, bw - 2), bh);
    }
  }

  function drawWave() {
    const ctx = waveCanvas.getContext("2d");
    if (!ctx) return;
    const w = waveCanvas.width;
    const hgt = waveCanvas.height;
    ctx.clearRect(0, 0, w, hgt);
    ctx.fillStyle = "rgba(8, 12, 21, 0.6)";
    ctx.fillRect(0, 0, w, hgt);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, hgt / 2);
    ctx.lineTo(w, hgt / 2);
    ctx.stroke();
    ctx.strokeStyle = "#5eead4";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    const n = shown.waveform.length;
    for (let i = 0; i < n; i++) {
      const x = (i / (n - 1)) * w;
      const y = hgt / 2 - Math.max(-1, Math.min(1, shown.waveform[i])) * (hgt / 2 - 3);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  let raf = 0;
  let lastFrame = performance.now();
  function frame(now: number) {
    if (disposed) return;
    raf = window.requestAnimationFrame(frame);
    if (document.hidden) {
      lastFrame = now;
      return;
    }
    const dt = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    const k = 1 - Math.exp(-dt / 0.045);
    for (let i = 0; i < shown.spectrum.length; i++) shown.spectrum[i] += ((target.spectrum[i] ?? 0) - shown.spectrum[i]) * k;
    for (let i = 0; i < shown.waveform.length; i++) shown.waveform[i] += ((target.waveform[i] ?? 0) - shown.waveform[i]) * k;
    beatDot.classList.toggle("on", now - beatAt < 140);
    drawSpectrum();
    drawWave();
  }
  raf = window.requestAnimationFrame(frame);

  // Poll only while this view is mounted (and the tab is visible). One request at a time.
  const timer = window.setInterval(() => {
    if (!document.hidden) void poll();
  }, 200);

  renderStatus();
  applySnapshot();
  buildForm();
  void loadSettings();
  void poll();

  return () => {
    disposed = true;
    window.clearInterval(timer);
    window.cancelAnimationFrame(raf);
  };
}
