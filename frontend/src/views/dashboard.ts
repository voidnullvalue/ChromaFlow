import { api } from "../api";
import { debounce, h, mount } from "../dom";
import { icon } from "../icons";
import { errorMessage, store } from "../store";
import {
  badge,
  btn,
  card,
  emptyState,
  errorBox,
  fmtTime,
  rgbCss,
  round,
  sectionHead,
  slider,
  statusPill,
  swatch,
  toast,
} from "../ui";

function pixelBar(pixels: Array<[number, number, number]> | undefined, maxSegments = 96): HTMLElement {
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

function avgRgb(pixels: Array<[number, number, number]> | undefined): [number, number, number] {
  if (!pixels || pixels.length === 0) return [30, 36, 54];
  let r = 0, g = 0, b = 0;
  for (const p of pixels) {
    r += p[0];
    g += p[1];
    b += p[2];
  }
  const n = pixels.length;
  return [r / n, g / n, b / n].map((x) => Math.round(x)) as [number, number, number];
}

export function renderDashboard(root: HTMLElement): () => void {
  let disposed = false;
  let previewData: any = null;
  let brightnessDragging = false;
  let pendingBrightness: number | null = null;
  let lastPreviewKey = "";
  let busy = false;

  const eyebrow = h("div", { class: "eyebrow", text: "NOW PLAYING" });
  const sceneTitle = h("h1", { class: "hero-title", text: "Nothing playing" });
  const sceneSub = h("p", { class: "hero-sub muted", text: "Choose a scene below to start rendering ambient light." });
  const transitionBar = h("div", { class: "transition-track" }, h("div", { class: "transition-fill" }));
  const transitionLabel = h("span", { class: "mono small muted" });
  const transitionWrap = h("div", { class: "transition-wrap" }, transitionBar, transitionLabel);

  const pauseBtn = btn("Pause", { icon: "pause", variant: "primary", onClick: () => transport("pause") });
  const stopBtn = btn("Stop", { icon: "stop", variant: "soft", onClick: () => transport("stop") });
  const blackoutBtn = btn("Blackout", { icon: "moon", variant: "soft", onClick: () => transport("blackout") });
  const releaseBtn = btn("Release outputs", { icon: "release", variant: "ghost", onClick: () => transport("release") });

  const brightnessLabel = h("span", { class: "mono brightness-val", text: "100%" });
  const brightnessRange = h("input", {
    class: "range brightness-range",
    type: "range",
    min: 0,
    max: 100,
    step: 1,
    value: "100",
  });
  brightnessRange.addEventListener("input", () => {
    brightnessDragging = true;
    const pct = parseFloat(brightnessRange.value);
    brightnessLabel.textContent = `${Math.round(pct)}%`;
    pendingBrightness = pct / 100;
    setTimeout(applyBrightness, 80);
  });
  brightnessRange.addEventListener("change", () => {
    brightnessDragging = false;
    const pct = parseFloat(brightnessRange.value);
    pendingBrightness = pct / 100;
    applyBrightness();
  });
  let applyTimer: number | undefined;
  const applyBrightness = () => {
    if (applyTimer) window.clearTimeout(applyTimer);
    applyTimer = window.setTimeout(async () => {
      if (pendingBrightness === null) return;
      const v = pendingBrightness;
      pendingBrightness = null;
      try {
        store.engine = await api("/engine/brightness", { method: "PUT", body: { value: v } });
        store.notifyEngine();
      } catch (e) {
        toast(errorMessage(e), "error");
      }
    }, 120);
  };

  async function transport(action: string) {
    if (busy) return;
    busy = true;
    try {
      let res: any;
      if (action === "pause") {
        res = store.engine?.paused ? await api("/engine/resume", { method: "POST" }) : await api("/engine/pause", { method: "POST" });
      } else if (action === "stop") {
        res = await api("/engine/stop", { method: "POST" });
      } else if (action === "blackout") {
        res = await api("/engine/blackout", { body: { enabled: !store.engine?.blackout } });
      } else if (action === "release") {
        res = await api("/engine/release", { method: "POST" });
        toast("All outputs released", "success");
      }
      if (res) {
        store.engine = res;
        store.notifyEngine();
      }
    } catch (e) {
      toast(errorMessage(e), "error");
    } finally {
      busy = false;
    }
  }

  const heroCard = h(
    "section",
    { class: "hero card" },
    h("div", { class: "hero-glow" }),
    h(
      "div",
      { class: "hero-main" },
      eyebrow,
      sceneTitle,
      sceneSub,
      transitionWrap,
    ),
    h(
      "div",
      { class: "hero-side" },
      h("div", { class: "transport-row" }, pauseBtn, stopBtn, blackoutBtn, releaseBtn),
      h(
        "div",
        { class: "brightness-row" },
        h("span", { class: "brightness-icon" }, icon("sun", 18)),
        brightnessRange,
        brightnessLabel,
      ),
      h("div", { class: "hero-hint muted small", text: "Master brightness is applied in linear light across every active device." }),
    ),
  );

  const scenesContainer = h("div", { class: "scene-grid" });
  const scenesEmpty = h("div");
  const previewContainer = h("div", { class: "preview-list" });
  const engineStats = h("div", { class: "stat-grid" });
  const devicesList = h("div", { class: "mini-device-list" });
  const playlistRow = h("div", { class: "playlist-row" });

  const scenesCard = card(
    sectionHead("Scenes", "Activate a saved look. Transitions are applied per scene."),
    scenesContainer,
    scenesEmpty,
  );
  const previewCard = card(
    sectionHead("Live preview", "Commanded output from the most recent rendered frame (not receiver feedback)."),
    previewContainer,
  );
  const sideCard = card(
    sectionHead("Engine", "Render loop and controlled endpoints"),
    engineStats,
    h("div", { class: "divider" }),
    devicesList,
  );
  const playlistCard = card(sectionHead("Playlists", "Run a sequence of scenes on a timer"), playlistRow);

  const layout = h(
    "div",
    { class: "view dashboard" },
    heroCard,
    h("div", { class: "dash-grid" }, h("div", { class: "dash-main" }, scenesCard, previewCard), h("div", { class: "dash-side" }, sideCard, playlistCard)),
  );
  mount(root, layout);

  function buildScenes() {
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
            btn("Load demo room", { icon: "sparkles" as any, variant: "primary", onClick: loadDemo }),
            btn("Open scenes", { icon: "scenes", onClick: () => (location.hash = "#/scenes") }),
          ),
        ),
      );
      return;
    }
    for (const sc of scenes) {
      const active = store.engine?.active_scene_id === sc.id;
      const fxMeta = (sc.assignments || [])
        .map((a: any) => store.byId("effects", a.effect_id))
        .filter(Boolean);
      const fxNames = fxMeta.map((e: any) => e.name).join(", ");
      const subText =
        fxMeta.length === 1 && fxMeta[0].name === sc.name
          ? (fxMeta[0].description || fxNames)
          : fxNames;
      const c = h(
        "div",
        { class: `scene-tile ${active ? "active" : ""}` },
        h(
          "div",
          { class: "scene-tile-head" },
          h("div", { class: "scene-tile-title", text: sc.name }),
          active ? badge(store.engine?.paused ? "Paused" : "Playing", "live") : null,
        ),
        h("div", { class: "scene-tile-sub muted small", text: subText || "No assignments" }),
        h(
          "div",
          { class: "scene-tile-meta" },
          badge(`${(sc.assignments || []).length} assignment${(sc.assignments || []).length === 1 ? "" : "s"}`, "neutral"),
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
            onClick: () => activateScene(sc.id),
          }),
          h("a", { class: "link small", href: "#/scenes", text: "Edit" }),
        ),
      );
      scenesContainer.appendChild(c);
    }
  }

  async function activateScene(id: string) {
    try {
      const st = await api("/engine/scene", { body: { scene_id: id } });
      store.engine = st;
      store.notifyEngine();
      toast(`Activated “${store.byId("scenes", id)?.name || id}”`, "success", 2000);
    } catch (e) {
      toast(errorMessage(e), "error");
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

  function updateHero(st: any) {
    const scene = st?.active_scene_id ? store.byId("scenes", st.active_scene_id) : null;
    if (scene && st.playing) {
      sceneTitle.textContent = scene.name;
      if (st.paused) {
        eyebrow.textContent = "PAUSED";
        sceneSub.textContent = `Holding frame at ${fmtTime(st.scene_time)} · keepalive ${round(st.keepalive_hz ?? 1, 1)} Hz`;
      } else if (st.blackout) {
        eyebrow.textContent = "BLACKOUT";
        sceneSub.textContent = `Scene clock running (${fmtTime(st.scene_time)}) while outputs are blacked out.`;
      } else {
        eyebrow.textContent = "NOW PLAYING";
        const devices = st.active_devices?.length ?? 0;
        const fixtures = st.active_fixtures?.length ?? 0;
        sceneSub.textContent = `Elapsed ${fmtTime(st.scene_time)} · ${fixtures} fixture${fixtures === 1 ? "" : "s"} on ${devices} device${devices === 1 ? "" : "s"}${st.playlist_id ? " · playlist" : ""}`;
      }
      pauseBtn.className = `btn ${st.paused ? "btn-primary" : "btn-soft"}`;
      pauseBtn.replaceChildren(icon(st.paused ? "play" : "pause", 16), h("span", { text: st.paused ? "Resume" : "Pause" }));
      pauseBtn.disabled = false;
      stopBtn.disabled = false;
      blackoutBtn.replaceChildren(icon("moon", 16), h("span", { text: st.blackout ? "End blackout" : "Blackout" }));
      blackoutBtn.classList.toggle("is-active", !!st.blackout);
      transitionWrap.style.display = st.transition ? "" : "none";
    } else {
      eyebrow.textContent = "STANDBY";
      sceneTitle.textContent = "Nothing playing";
      sceneSub.textContent =
        store.entities.scenes.length > 0
          ? "Pick a scene to begin. Devices stay silent until a scene or playlist is activated."
          : "No scenes yet. Create effects and scenes, or load the demo room to explore.";
      pauseBtn.className = "btn btn-soft";
      pauseBtn.replaceChildren(icon("pause", 16), h("span", { text: "Pause" }));
      pauseBtn.disabled = true;
      stopBtn.disabled = true;
      blackoutBtn.classList.remove("is-active");
      transitionWrap.style.display = "none";
      blackoutBtn.replaceChildren(icon("moon", 16), h("span", { text: "Blackout" }));
    }
    if (st?.transition) {
      (transitionBar.firstElementChild as HTMLElement).style.width = `${Math.round(st.transition.progress * 100)}%`;
      transitionLabel.textContent = `${st.transition.type} transition · ${Math.round(st.transition.progress * 100)}%`;
    }
    if (!brightnessDragging && pendingBrightness === null) {
      const pct = Math.round((st?.master_brightness ?? 1) * 100);
      brightnessRange.value = String(pct);
      brightnessLabel.textContent = `${pct}%`;
    }
  }

  function updateSide(st: any) {
    const diag = store.diagnostics;
    mount(engineStats);
    const stat = (label: string, value: string, sub?: string) =>
      h(
        "div",
        { class: "stat" },
        h("div", { class: "stat-label", text: label }),
        h("div", { class: "stat-value", text: value }),
        sub ? h("div", { class: "stat-sub muted small", text: sub }) : null,
      );
    const measured = diag?.engine?.measured_fps;
    engineStats.appendChild(
      stat(
        "Render rate",
        st?.active_scene_id && st?.playing ? (measured ? `${round(measured, 1)} fps` : "warming up") : "idle",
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
      const state = dInfo?.state || (dev.output_enabled ? "idle" : "released");
      const tone = state === "active" ? "live" : state === "error" ? "error" : state === "released" ? "muted" : state === "testing" ? "warn" : "neutral";
      const link = dInfo?.transport;
      devicesList.appendChild(
        h(
          "div",
          { class: "mini-device" },
          h(
            "div",
            { class: "mini-device-main" },
            h("span", { class: "mini-device-name", text: dev.name }),
            h("span", { class: "muted small mono", text: `${dev.protocol.toUpperCase()} ${dev.host}:${dev.port}` }),
          ),
          h("div", { class: "mini-device-side" }, dInfo?.state === "active" ? h("span", { class: "pulse-dot live" }) : null, badge(state, tone)),
          link ? h("div", { class: "mini-device-stats muted small mono", text: `${link.packets_sent} pkts · ${link.frames_encoded} frames${link.errors ? ` · ${link.errors} errors` : ""}` }) : null,
        ),
      );
    }
    if (st?.last_loop_error) {
      devicesList.appendChild(errorBox(`Engine loop error: ${st.last_loop_error}`));
    }
  }

  function updatePreview() {
    if (!previewData) {
      if (!previewContainer.childElementCount) {
        mount(
          previewContainer,
          h("p", { class: "muted small", text: "No rendered frame yet. Activate a scene to see commanded output here." }),
        );
      }
      return;
    }
    const fixtures = previewData.fixtures || {};
    const ids = Object.keys(fixtures);
    const key = JSON.stringify(fixtures);
    if (key === lastPreviewKey) return;
    lastPreviewKey = key;
    mount(previewContainer);
    if (ids.length === 0) {
      previewContainer.appendChild(h("p", { class: "muted small", text: "No active fixtures in the most recent frame." }));
      return;
    }
    for (const fid of ids) {
      const fix = store.byId("fixtures", fid);
      const dev = fix ? store.byId("devices", fix.device_id) : null;
      const pixels = fixtures[fid] as Array<[number, number, number]>;
      const avg = avgRgb(pixels);
      previewContainer.appendChild(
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
  }

  function updateAll() {
    if (disposed) return;
    const st = store.engine;
    updateHero(st);
    updateSide(st);
    buildScenes();
    buildPlaylists();
    updatePreview();
  }

  const unsubStore = store.subscribe((what) => {
    if (what === "all" || what === "scenes" || what === "effects" || what === "playlists" || what === "devices") updateAll();
  });
  const unsubEngine = store.subscribeEngine(() => updateAll());

  async function pollPreview() {
    if (disposed) return;
    try {
      previewData = await api("/preview/active");
    } catch {
      /* ignore */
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

  updateAll();

  return () => {
    disposed = true;
    unsubStore();
    unsubEngine();
    window.clearInterval(diagTimer);
    if (applyTimer) window.clearTimeout(applyTimer);
  };
}
