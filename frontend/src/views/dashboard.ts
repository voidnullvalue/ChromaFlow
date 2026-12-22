import { api } from "../api";
import { activateScene, releaseOutputs, stopPlayback, toggleBlackout, togglePause } from "../actions";
import { h, mount } from "../dom";
import { activeLoopSeconds, averagePreview, liveTargetLabel, sceneGradient } from "../fxmeta";
import { icon } from "../icons";
import { BAND_KEYS, BAND_LABELS, audioStateInfo } from "./audio";
import { errorMessage, store } from "../store";
import {
  badge,
  btn,
  card,
  emptyState,
  errorBox,
  fixtureGridArt,
  fmtTime,
  rgbCss,
  round,
  sectionHead,
  statusPill,
  swatch,
  toast,
} from "../ui";

type Rgb = [number, number, number];

function pixelBar(pixels: Rgb[] | undefined, maxSegments = 96): HTMLElement {
  const bar = h("div", { class: "pixel-bar" });
  if (!pixels || pixels.length === 0) {
    for (let i = 0; i < Math.min(maxSegments, 24); i++) {
      bar.appendChild(h("span", { class: "px", style: { background: "rgba(255,255,255,.035)" } }));
    }
    return bar;
  }
  const step = Math.max(1, Math.ceil(pixels.length / maxSegments));
  for (let i = 0; i < pixels.length && bar.childElementCount < maxSegments; i += step) {
    bar.appendChild(h("span", { class: "px", style: { background: rgbCss(pixels[i]) } }));
  }
  return bar;
}

function avgRgb(pixels: Rgb[] | undefined): Rgb {
  if (!pixels || pixels.length === 0) return [30, 36, 54];
  let r = 0, g = 0, b = 0;
  for (const p of pixels) {
    r += p[0];
    g += p[1];
    b += p[2];
  }
  const n = pixels.length;
  return [Math.round(r / n), Math.round(g / n), Math.round(b / n)];
}

/** Gradient across a fixture's pixels (sampled), so a tile looks like the strip it represents. */
function pixelGradient(pixels: Rgb[], maxStops = 28): string {
  if (pixels.length === 0) return "rgb(30,36,54)";
  if (pixels.length === 1) return rgbCss(pixels[0]);
  const step = Math.max(1, Math.ceil(pixels.length / maxStops));
  const stops: string[] = [];
  for (let i = 0; i < pixels.length; i += step) stops.push(rgbCss(pixels[i]));
  if (stops.length === 1) stops.push(stops[0]);
  return `linear-gradient(90deg, ${stops.join(", ")})`;
}

/** Lift a possibly dark colour to a visible glow tint while keeping its hue. Returns the tint and a 0..1 strength. */
function glowTint(rgb: Rgb): { rgb: Rgb; strength: number } {
  const max = Math.max(rgb[0], rgb[1], rgb[2]);
  if (max < 6) return { rgb: [94, 234, 212], strength: 0.25 };
  const k = Math.min(4, 210 / max);
  return { rgb: rgb.map((c) => Math.min(255, Math.round(c * k))) as Rgb, strength: Math.min(1, 0.3 + (max / 255) * 0.7) };
}

export function renderDashboard(root: HTMLElement): () => void {
  let disposed = false;
  let previewData: any = null;
  let lastPreviewKey = "";
  // Scene tiles / playlists only rebuild when data or the relevant engine bits change (state is pushed every 500 ms).
  let dataVersion = 0;
  let lastScenesSig = "";
  let lastPlaylistsSig = "";
  // Local clock anchor so elapsed/loop readouts advance smoothly between engine pushes.
  let clock = { t: 0, at: performance.now(), running: false, loop: 0 };

  const eyebrow = h("div", { class: "eyebrow", text: "NOW PLAYING" });
  const sceneTitle = h("h1", { class: "hero-title", text: "Nothing playing" });
  const sceneSub = h("p", { class: "hero-sub muted", text: "Choose a scene below to start rendering ambient light." });
  const heroChips = h("div", { class: "hero-chips" });
  const loopFill = h("div", { class: "loop-fill" });
  const loopLabel = h("span", { class: "mono small muted" });
  const loopWrap = h("div", { class: "loop-wrap" }, h("div", { class: "loop-track" }, loopFill), loopLabel);
  const transitionBar = h("div", { class: "transition-track" }, h("div", { class: "transition-fill" }));
  const transitionLabel = h("span", { class: "mono small muted" });
  const transitionWrap = h("div", { class: "transition-wrap" }, transitionBar, transitionLabel);

  const pauseBtn = btn("Pause", { icon: "pause", variant: "primary", title: "Pause / resume (Space)", onClick: () => void togglePause() });
  const stopBtn = btn("Stop", { icon: "stop", variant: "soft", onClick: () => void stopPlayback() });
  const blackoutBtn = btn("Blackout", { icon: "moon", variant: "soft", title: "Toggle blackout (B)", onClick: () => void toggleBlackout() });
  const releaseBtn = btn("Release outputs", { icon: "release", variant: "ghost", title: "Hand every device back to its own firmware state", onClick: () => void releaseOutputs() });

  const heroGlow = h("div", { class: "hero-glow" });
  const heroCard = h(
    "section",
    { class: "hero card is-idle" },
    heroGlow,
    h("div", { class: "hero-main" }, eyebrow, sceneTitle, sceneSub, heroChips, loopWrap, transitionWrap),
    h(
      "div",
      { class: "hero-side" },
      h("div", { class: "transport-row" }, pauseBtn, stopBtn, blackoutBtn, releaseBtn),
      h("div", { class: "hero-hint muted small" }, icon("sun", 14), h("span", { text: "Master brightness is the Master slider in the top bar; every output follows it." })),
    ),
  );

  const scenesContainer = h("div", { class: "scene-grid" });
  const scenesEmpty = h("div");
  const fieldBox = h("div", { class: "light-field-wrap" });
  const previewContainer = h("div", { class: "preview-list" });
  const engineStats = h("div", { class: "stat-grid" });
  const devicesList = h("div", { class: "endpoint-list" });
  const playlistRow = h("div", { class: "playlist-row" });

  const scenesCard = card(
    sectionHead("Scenes", "Activate a saved look. Transitions are applied per scene."),
    scenesContainer,
    scenesEmpty,
  );
  const previewCard = card(
    sectionHead("Live preview", "Commanded output from the most recent rendered frame (not receiver feedback)."),
    fieldBox,
    previewContainer,
  );
  const sideCard = card(
    sectionHead("Engine", "Render loop and controlled endpoints"),
    engineStats,
    h("div", { class: "divider" }),
    devicesList,
  );
  const playlistCard = card(sectionHead("Playlists", "Run a sequence of scenes on a timer"), playlistRow);

  // Compact audio widget: reuses the engine state that is already pushed over the WebSocket (no extra polling).
  const audioPill = h("span", { class: "audio-widget-pill" });
  const audioHint = h("p", { class: "muted small audio-widget-hint" });
  const audioBeat = h("span", { class: "beat-dot sm", "aria-hidden": "true" });
  const audioBpm = h("span", { class: "mono small muted", text: "— BPM" });
  const audioLevelFill = h("div", { class: "meter-fill" });
  const audioBands = BAND_KEYS.map((k) => {
    const fill = h("i", { class: "mini-band-fill" });
    return { key: k, fill, el: h("div", { class: "mini-band", title: BAND_LABELS[k] }, fill, h("span", { class: "mini-band-label", text: BAND_LABELS[k].slice(0, 3) })) };
  });
  const audioCard = card(
    sectionHead("Audio", "Input for audio-reactive effects", h("a", { class: "link small", href: "#/audio", text: "Open audio" })),
    h("div", { class: "row-between" }, audioPill, h("div", { class: "row gap" }, audioBeat, audioBpm)),
    h("div", { class: "meter-track slim", "aria-label": "Audio level", role: "meter" }, audioLevelFill),
    h("div", { class: "mini-bands" }, ...audioBands.map((b) => b.el)),
    audioHint,
  );

  const layout = h(
    "div",
    { class: "view dashboard" },
    heroCard,
    h("div", { class: "dash-grid" }, h("div", { class: "dash-main" }, scenesCard, previewCard), h("div", { class: "dash-side" }, sideCard, audioCard, playlistCard)),
  );
  mount(root, layout);

  function buildScenes() {
    const eng = store.engine;
    const sig = `${dataVersion}|${eng?.active_scene_id}|${eng?.playing}|${eng?.paused}|${!!eng?.live_effect}`;
    if (sig === lastScenesSig) return;
    lastScenesSig = sig;
    mount(scenesContainer);
    mount(scenesEmpty);
    const scenes = store.entities.scenes;
    if (scenes.length === 0) {
      scenesEmpty.appendChild(
        emptyState(
          "No scenes yet",
          "Create a scene that assigns reusable effects to groups of fixtures, or load the preview-only demo room to explore.",
          h(
            "div",
            { class: "row gap" },
            btn("Load demo room", { icon: "sparkles", variant: "primary", onClick: loadDemo }),
            btn("Open scenes", { icon: "scenes", onClick: () => (location.hash = "#/scenes") }),
          ),
        ),
      );
      return;
    }
    for (const sc of scenes) {
      const active = store.engine?.active_scene_id === sc.id && !!store.engine?.playing && !store.engine?.live_effect;
      const fxMeta = (sc.assignments || [])
        .map((a: any) => store.byId("effects", a.effect_id))
        .filter(Boolean);
      const fxNames = fxMeta.map((e: any) => e.name).join(", ");
      const subText =
        fxMeta.length === 1 && fxMeta[0].name === sc.name
          ? (fxMeta[0].description || fxNames)
          : fxNames;
      const nAssign = (sc.assignments || []).length;
      const strip = h(
        "div",
        { class: "scene-strip" },
        active ? h("span", { class: "scene-strip-badge" }, h("span", { class: "pulse-dot live" }), store.engine?.paused ? "Paused" : "Playing") : null,
      );
      const c = h(
        "div",
        { class: `scene-tile ${active ? "active" : ""}` },
        strip,
        h("div", { class: "scene-tile-head" }, h("div", { class: "scene-tile-title", text: sc.name })),
        h("div", { class: "scene-tile-sub muted small", text: subText || "No assignments" }),
        h(
          "div",
          { class: "scene-tile-meta" },
          badge(`${nAssign} assignment${nAssign === 1 ? "" : "s"}`, "neutral"),
          badge(`Master ${Math.round((sc.master_brightness ?? 1) * 100)}%`, "neutral"),
          sc.transition?.type && sc.transition.type !== "none"
            ? badge(`${sc.transition.type} ${sc.transition.duration}s`, "violet")
            : null,
        ),
        h(
          "div",
          { class: "scene-tile-actions" },
          btn(active ? "Restart" : "Activate", {
            icon: "play",
            variant: active ? "soft" : "primary",
            onClick: () => void activateScene(sc.id),
          }),
          h("a", { class: "link small", href: "#/scenes", text: "Edit" }),
        ),
      );
      c.style.setProperty("--tile-grad", sceneGradient(sc));
      scenesContainer.appendChild(c);
    }
  }

  async function loadDemo() {
    try {
      await api("/demo", { method: "POST" });
      await store.refreshAll();
      await store.refreshEngine();
      toast("Demo room loaded (outputs disabled for safe previews)", "success");
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  function buildPlaylists() {
    const sig = `${dataVersion}|${store.engine?.playlist_id}`;
    if (sig === lastPlaylistsSig) return;
    lastPlaylistsSig = sig;
    mount(playlistRow);
    const pls = store.entities.playlists;
    if (pls.length === 0) {
      playlistRow.appendChild(h("p", { class: "muted small", text: "No playlists yet. Build one under Automation." }));
      return;
    }
    for (const pl of pls) {
      const playing = store.engine?.playlist_id === pl.id;
      playlistRow.appendChild(
        h(
          "div",
          { class: "playlist-item" },
          h(
            "div",
            null,
            h("div", { class: "playlist-name", text: pl.name }),
            h("div", { class: "muted small", text: `${(pl.items || []).length} scenes · ${pl.loop ? "loops" : "plays once"}` }),
          ),
          playing
            ? btn("Stop playlist", {
                icon: "stop",
                small: true,
                onClick: async () => {
                  try {
                    store.engine = await api("/engine/playlist/stop", { method: "POST" });
                    store.notifyEngine();
                  } catch (e) {
                    toast(errorMessage(e), "error");
                  }
                },
              })
            : btn("Play playlist", {
                icon: "play",
                small: true,
                variant: "soft",
                onClick: async () => {
                  try {
                    store.engine = await api("/engine/playlist", { body: { playlist_id: pl.id } });
                    store.notifyEngine();
                    toast(`Playing playlist “${pl.name}”`, "success", 2000);
                  } catch (e) {
                    toast(errorMessage(e), "error");
                  }
                },
              }),
        ),
      );
    }
  }

  function chip(iconName: string, text: string, tone = ""): HTMLElement {
    return h("span", { class: `hero-chip ${tone}` }, icon(iconName, 13), h("span", { text }));
  }

  function updateHero(st: any) {
    const scene = st?.active_scene_id ? store.byId("scenes", st.active_scene_id) : null;
    const live = st?.live_effect;
    const devices = st?.active_devices?.length ?? 0;
    const fixtures = live?.fixture_count ?? st?.active_fixtures?.length ?? 0;
    mount(heroChips);
    if (st?.playing && (live || scene)) {
      sceneTitle.textContent = live ? live.name : scene.name;
      const where = `${fixtures} fixture${fixtures === 1 ? "" : "s"} on ${devices} device${devices === 1 ? "" : "s"}`;
      if (st.paused) {
        eyebrow.textContent = "PAUSED";
        sceneSub.textContent = `Holding frame at ${fmtTime(st.scene_time)} · keepalive ${round(st.keepalive_hz ?? 1, 1)} Hz`;
      } else if (st.blackout) {
        eyebrow.textContent = "BLACKOUT";
        sceneSub.textContent = `Clock running (${fmtTime(st.scene_time)}) while outputs are blacked out.`;
      } else {
        eyebrow.textContent = live ? "LIVE EFFECT" : "NOW PLAYING";
        sceneSub.textContent = live
          ? `Streaming to ${liveTargetLabel(live.target)} · ${where}`
          : `${where}${st.playlist_id ? " · playlist" : ""}`;
      }
      heroChips.append(
        chip(live ? "zap" : "scenes", live ? "Live effect" : "Scene", live ? "live" : ""),
        chip("layers", `${fixtures} fixture${fixtures === 1 ? "" : "s"}`),
        chip("plug", `${devices} device${devices === 1 ? "" : "s"}`),
        chip("sun", `Master ${Math.round((st.master_brightness ?? 1) * 100)}%`),
        chip(st.paused ? "pause" : "play", st.paused ? "Paused" : st.blackout ? "Blackout" : "Playing", st.paused ? "warn" : st.blackout ? "violet" : "live"),
      );
      pauseBtn.className = `btn ${st.paused ? "btn-primary" : "btn-soft"}`;
      pauseBtn.replaceChildren(icon(st.paused ? "play" : "pause", 16), h("span", { text: st.paused ? "Resume" : "Pause" }));
      pauseBtn.disabled = false;
      stopBtn.disabled = false;
      blackoutBtn.disabled = false;
      blackoutBtn.replaceChildren(icon("moon", 16), h("span", { text: st.blackout ? "End blackout" : "Blackout" }));
      blackoutBtn.classList.toggle("is-active", !!st.blackout);
      transitionWrap.style.display = st.transition ? "" : "none";
      clock = { t: Number(st.scene_time) || 0, at: performance.now(), running: !st.paused, loop: activeLoopSeconds(st) };
      loopWrap.style.display = "";
    } else {
      eyebrow.textContent = "STANDBY";
      sceneTitle.textContent = "Nothing playing";
      sceneSub.textContent =
        store.entities.scenes.length > 0
          ? "Pick a scene to begin. Devices stay silent until a scene or playlist is activated."
          : "No scenes yet. Create effects and scenes, or load the demo room to explore.";
      heroChips.append(chip("moon", "Standby"), chip("sun", `Master ${Math.round((st?.master_brightness ?? 1) * 100)}%`));
      pauseBtn.className = "btn btn-soft";
      pauseBtn.replaceChildren(icon("pause", 16), h("span", { text: "Pause" }));
      pauseBtn.disabled = true;
      stopBtn.disabled = true;
      blackoutBtn.disabled = true;
      blackoutBtn.classList.remove("is-active");
      transitionWrap.style.display = "none";
      loopWrap.style.display = "none";
      blackoutBtn.replaceChildren(icon("moon", 16), h("span", { text: "Blackout" }));
      clock = { t: 0, at: performance.now(), running: false, loop: 0 };
    }
    if (st?.transition) {
      (transitionBar.firstElementChild as HTMLElement).style.width = `${Math.round(st.transition.progress * 100)}%`;
      transitionLabel.textContent = `${st.transition.type} transition · ${Math.round(st.transition.progress * 100)}%`;
    }
    tickClock();
    updateGlow();
  }

  /** Smoothly advance the elapsed / loop readout between engine pushes. */
  function tickClock() {
    if (!store.engine?.playing) return;
    const t = clock.t + (clock.running ? (performance.now() - clock.at) / 1000 : 0);
    if (clock.loop > 0) {
      const phase = (t % clock.loop) / clock.loop;
      loopFill.style.width = `${(phase * 100).toFixed(1)}%`;
      loopLabel.textContent = `Elapsed ${fmtTime(t)} · loop ${fmtTime(t % clock.loop)} / ${fmtTime(clock.loop)}`;
    } else {
      loopFill.style.width = "0%";
      loopLabel.textContent = `Elapsed ${fmtTime(t)}`;
    }
  }

  /** Ambient hero glow tinted by the average of the commanded preview pixels. */
  function updateGlow() {
    const st = store.engine;
    let avg = averagePreview(st);
    if (!avg && st?.playing && previewData?.fixtures) {
      const all = Object.values(previewData.fixtures).flatMap((px: any) => (Array.isArray(px) ? [avgRgb(px)] : []));
      if (all.length) avg = avgRgb(all);
    }
    const idle = !avg;
    heroCard.classList.toggle("is-idle", idle);
    const tint = glowTint(avg || [94, 234, 212]);
    heroCard.style.setProperty("--gr", String(tint.rgb[0]));
    heroCard.style.setProperty("--gg", String(tint.rgb[1]));
    heroCard.style.setProperty("--gb", String(tint.rgb[2]));
    heroCard.style.setProperty("--glow-a", idle ? "0.12" : (0.18 + tint.strength * 0.3).toFixed(2));
  }

  function stat(label: string, value: string, sub?: string) {
    return h(
      "div",
      { class: "stat" },
      h("div", { class: "stat-label", text: label }),
      h("div", { class: "stat-value", text: value }),
      sub ? h("div", { class: "stat-sub muted small", text: sub }) : null,
    );
  }

  function telemetryCell(label: string, value: string, tone = "") {
    return h("div", { class: `tele ${tone}` }, h("span", { class: "tele-label", text: label }), h("span", { class: "tele-value mono", text: value }));
  }

  function updateSide(st: any) {
    const diag = store.diagnostics;
    mount(engineStats);
    const measured = diag?.engine?.measured_fps;
    engineStats.appendChild(
      stat(
        "Render rate",
        st?.playing && (st?.active_scene_id || st?.live_effect) ? (measured ? `${round(measured, 1)} fps` : "warming up") : "idle",
        `target ${Math.round(st?.target_fps ?? 30)} fps`,
      ),
    );
    engineStats.appendChild(stat("Frame time", diag?.engine ? `${round(diag.engine.frame_ms_avg, 2)} ms` : "—", diag?.engine ? `max ${round(diag.engine.frame_ms_max, 2)} ms` : ""));
    engineStats.appendChild(stat("Active fixtures", String(st?.active_fixtures?.length ?? 0), `${st?.active_devices?.length ?? 0} devices`));
    engineStats.appendChild(stat("Uptime", fmtTime(st?.uptime_s ?? 0), st?.loop_running ? "loop running" : "loop not started"));

    mount(devicesList);
    if (store.entities.devices.length === 0) {
      devicesList.appendChild(h("p", { class: "muted small", text: "No devices configured yet." }));
    }
    for (const dev of store.entities.devices) {
      const dInfo = diag?.devices?.find((d: any) => d.id === dev.id);
      const state: string = dInfo?.state || (dev.output_enabled ? "idle" : "released");
      const tone = state === "active" ? "live" : state === "error" ? "error" : state === "released" ? "muted" : state === "testing" ? "warn" : "neutral";
      const link = dInfo?.transport;
      const errors = Number(link?.errors) || 0;
      devicesList.appendChild(
        h(
          "div",
          { class: `endpoint state-${state}` },
          h(
            "div",
            { class: "endpoint-head" },
            h("span", { class: `endpoint-dot tone-${tone}` }, state === "active" ? h("span", { class: "pulse-dot live" }) : null),
            h("div", { class: "endpoint-id" }, h("span", { class: "endpoint-name", text: dev.name }), h("span", { class: "muted small mono", text: `${String(dev.protocol).toUpperCase()} ${dev.host}:${dev.port}` })),
            badge(state, tone),
          ),
          h(
            "div",
            { class: "telemetry" },
            telemetryCell("pkts", link ? String(link.packets_sent ?? 0) : "—"),
            telemetryCell("frames", link ? String(link.frames_encoded ?? 0) : "—"),
            telemetryCell("errors", link ? String(errors) : "—", errors ? "bad" : ""),
          ),
        ),
      );
    }
    if (st?.last_loop_error) {
      devicesList.appendChild(errorBox(`Engine loop error: ${st.last_loop_error}`));
    }
  }

  function emptyField(message: string) {
    mount(
      fieldBox,
      h(
        "div",
        { class: "light-empty" },
        fixtureGridArt(),
        h("div", { class: "light-empty-text" }, h("strong", { text: "Dark stage" }), h("span", { class: "muted small", text: message })),
      ),
    );
    mount(previewContainer);
  }

  function updatePreview() {
    if (!previewData) {
      if (!previewContainer.childElementCount && !fieldBox.childElementCount) {
        emptyField("No rendered frame yet. Activate a scene or send a live effect to see commanded output here.");
      }
      return;
    }
    const fixtures = previewData.fixtures || {};
    const ids = Object.keys(fixtures);
    const key = JSON.stringify(fixtures);
    if (key === lastPreviewKey) return;
    lastPreviewKey = key;
    updateGlow();
    if (ids.length === 0) {
      emptyField("No active fixtures in the most recent frame. Activate a scene to light up the stage.");
      return;
    }

    // Light-field mosaic: one glowing tile per fixture, shaped by its sampled pixels.
    const tiles = h("div", { class: "light-tiles" });
    const avgs: Rgb[] = [];
    const rows: HTMLElement[] = [];
    for (const fid of ids) {
      const fix = store.byId("fixtures", fid);
      const dev = fix ? store.byId("devices", fix.device_id) : null;
      const pixels = fixtures[fid] as Rgb[];
      const avg = avgRgb(pixels);
      avgs.push(avg);
      const tile = h("div", { class: "light-tile", title: `${fix?.name || fid}${dev ? ` · ${dev.name}` : ""} · rgb(${avg.join(" ")})` }, h("span", { class: "light-tile-name", text: fix?.name || fid }));
      tile.style.background = pixelGradient(pixels);
      tile.style.boxShadow = `0 8px 26px -10px ${rgbCss(avg)}, inset 0 1px 0 rgba(255,255,255,.18), inset 0 0 0 1px rgba(255,255,255,.08)`;
      tiles.appendChild(tile);
      rows.push(
        h(
          "div",
          { class: "preview-row" },
          swatch(avg, 34),
          h(
            "div",
            { class: "preview-main" },
            h(
              "div",
              { class: "preview-title" },
              h("span", { text: fix?.name || fid }),
              h("span", { class: "muted small", text: dev ? ` · ${dev.name}` : "" }),
              previewData.truncated ? badge("sampled pixels", "warn") : null,
            ),
            pixelBar(pixels),
          ),
          h("span", { class: "mono small muted", text: `rgb(${avg.join(" ")})` }),
        ),
      );
    }
    const glow = h("div", { class: "light-field-glow", "aria-hidden": "true" });
    glow.style.background = `linear-gradient(90deg, ${(avgs.length > 1 ? avgs : [avgs[0], avgs[0]]).map((c) => rgbCss(glowTint(c).rgb)).join(", ")})`;
    mount(fieldBox, h("div", { class: "light-field" }, glow, tiles));
    mount(previewContainer, rows);
  }

  let beatTimer = 0;
  function updateAudio(st: any) {
    const a = st?.audio;
    const info = audioStateInfo(a);
    const live = !!a?.enabled && a?.state === "running";
    mount(audioPill, statusPill(info.label, info.tone));
    audioHint.textContent = info.detail || (a?.source ? `Source: ${a.source}` : "");
    audioLevelFill.style.width = `${Math.round((live ? a.level ?? 0 : 0) * 100)}%`;
    audioBands.forEach((b, i) => {
      b.fill.style.height = `${Math.round((live ? a.bands?.[i] ?? 0 : 0) * 100)}%`;
    });
    audioBpm.textContent = live && a.bpm > 0 ? `${a.bpm.toFixed(0)} BPM` : "— BPM";
    const beat = live && !!a.beat;
    if (beat && !audioBeat.classList.contains("on")) {
      audioBeat.classList.add("on");
      window.clearTimeout(beatTimer);
      beatTimer = window.setTimeout(() => audioBeat.classList.remove("on"), 160);
    }
  }

  function updateAll() {
    if (disposed) return;
    const st = store.engine;
    updateHero(st);
    updateSide(st);
    updateAudio(st);
    buildScenes();
    buildPlaylists();
    updatePreview();
  }

  const unsubStore = store.subscribe((what) => {
    if (what === "all" || what === "scenes" || what === "effects" || what === "playlists" || what === "devices") {
      dataVersion++;
      updateAll();
    }
  });
  const unsubEngine = store.subscribeEngine(() => updateAll());

  async function pollPreview() {
    if (disposed) return;
    if (!document.hidden) {
      try {
        previewData = await api("/preview/active");
      } catch {
        /* ignore */
      }
    }
    if (!disposed) {
      updatePreview();
      window.setTimeout(pollPreview, 300);
    }
  }
  pollPreview();
  store.refreshDiagnostics().catch(() => {});
  const diagTimer = window.setInterval(() => {
    if (!disposed) store.refreshDiagnostics().catch(() => {});
  }, 1500);
  const clockTimer = window.setInterval(() => {
    if (!disposed && !document.hidden) tickClock();
  }, 250);

  // Dashboard transport shortcuts: Space = pause/resume, B = blackout.
  const onKeyDown = (ev: KeyboardEvent) => {
    if (disposed || ev.ctrlKey || ev.metaKey || ev.altKey || ev.repeat) return;
    const t = ev.target as HTMLElement | null;
    if (t && (t.closest("input, textarea, select, button, a, summary, [contenteditable='true']") || t.isContentEditable)) return;
    if (document.querySelector(".modal-overlay")) return;
    if (ev.key === " " || ev.code === "Space") {
      if (!store.engine?.playing) return;
      ev.preventDefault();
      void togglePause();
    } else if (ev.key.toLowerCase() === "b") {
      if (!store.engine?.playing) return;
      ev.preventDefault();
      void toggleBlackout();
    }
  };
  window.addEventListener("keydown", onKeyDown);

  updateAll();

  return () => {
    disposed = true;
    unsubStore();
    unsubEngine();
    window.clearInterval(diagTimer);
    window.clearInterval(clockTimer);
    window.removeEventListener("keydown", onKeyDown);
    window.clearTimeout(beatTimer);
  };
}
