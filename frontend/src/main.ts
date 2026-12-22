import "./styles.css";

import { ApiError, api, getApiToken, setApiToken } from "./api";
import { stopPlayback, toggleBlackout, togglePause } from "./actions";
import { debounce, h, mount } from "./dom";
import { averagePreview } from "./fxmeta";
import { icon } from "./icons";
import { MOD_KEY, isPaletteOpen, openPalette, openShortcuts } from "./palette";
import { errorMessage, store } from "./store";
import { renderDashboard } from "./views/dashboard";
import { renderDevices } from "./views/devices";
import { renderSpaces } from "./views/spaces";
import { renderGroups } from "./views/groups";
import { renderAudio } from "./views/audio";
import { renderEffects } from "./views/effects";
import { renderMedia } from "./views/media";
import { renderScenes } from "./views/scenes";
import { renderAutomation } from "./views/automation";
import { renderDiagnostics } from "./views/diagnostics";
import { btn, modal, textInput, toast } from "./ui";

interface Route {
  id: string;
  label: string;
  icon: string;
  desc: string;
  section: "Control" | "Create" | "System";
  render: (root: HTMLElement) => () => void;
}

const ROUTES: Route[] = [
  { id: "dashboard", section: "Control", label: "Dashboard", icon: "dashboard", desc: "Playback, brightness and live commanded output", render: renderDashboard },
  { id: "devices", section: "Control", label: "Devices", icon: "devices", desc: "Endpoints, fixtures, patching and discovery", render: renderDevices },
  { id: "spaces", section: "Control", label: "Spaces", icon: "spaces", desc: "3D rooms, fixtures and spatial geometry", render: renderSpaces },
  { id: "groups", section: "Control", label: "Groups", icon: "groups", desc: "Reusable fixture and pixel selections", render: renderGroups },
  { id: "audio", section: "Control", label: "Audio", icon: "audio", desc: "Audio input, analysis settings and live meters for audio-reactive effects", render: renderAudio },
  { id: "effects", section: "Create", label: "Effects", icon: "effects", desc: "Layered spatial effect designer", render: renderEffects },
  { id: "media", section: "Create", label: "Media", icon: "image", desc: "Images and GIFs for spatial Image / GIF effect layers", render: renderMedia },
  { id: "scenes", section: "Create", label: "Scenes", icon: "scenes", desc: "Group assignments, priorities and transitions", render: renderScenes },
  { id: "automation", section: "System", label: "Automation", icon: "automation", desc: "Playlists, schedules, MQTT, engine settings, backup", render: renderAutomation },
  { id: "diagnostics", section: "System", label: "Diagnostics", icon: "diagnostics", desc: "Frame timing, packet counters and device state", render: renderDiagnostics },
];

const SECTIONS: Array<Route["section"]> = ["Control", "Create", "System"];

let cleanup: (() => void) | null = null;
let brightnessDragging = false;
let splashEl: HTMLElement | null = null;

interface ShellRefs {
  nav: HTMLElement;
  view: HTMLElement;
  wsDot: HTMLElement;
  wsLabel: HTMLElement;
  loopLabel: HTMLElement;
  clock: HTMLElement;
  pageTitle: HTMLElement;
  pageDesc: HTMLElement;
  statusDot: HTMLElement;
  statusText: HTMLElement;
  nowChip: HTMLAnchorElement;
  nowKind: HTMLElement;
  nowName: HTMLElement;
  nowMeta: HTMLElement;
  brightnessRange: HTMLInputElement;
  brightnessPct: HTMLElement;
  pauseBtn: HTMLButtonElement;
  stopBtn: HTMLButtonElement;
  blackoutBtn: HTMLButtonElement;
}
let shellRefs: ShellRefs | null = null;

function parseRoute(): string {
  const hash = location.hash.replace(/^#\/?/, "");
  const id = hash.split("?")[0] || "dashboard";
  return ROUTES.some((r) => r.id === id) ? id : "dashboard";
}

function goTo(id: string): void {
  location.hash = `#/${id}`;
}

function formatClock(d: Date): string {
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
}

function buildShell(): HTMLElement {
  const nav = h("nav", { class: "nav", "aria-label": "Primary" });
  for (const section of SECTIONS) {
    nav.appendChild(h("div", { class: "nav-section", text: section }));
    for (const r of ROUTES.filter((x) => x.section === section)) {
      nav.appendChild(
        h(
          "a",
          { class: "nav-item", href: `#/${r.id}`, dataset: { route: r.id }, title: r.desc },
          h("span", { class: "nav-icon" }, icon(r.icon, 18)),
          h("span", { class: "nav-label", text: r.label }),
        ),
      );
    }
  }

  const wsDot = h("i", { class: "dot" });
  const wsLabel = h("span", { text: "connecting…" });
  const loopLabel = h("span", { class: "mono", text: "loop —" });
  const clock = h("time", { class: "foot-clock mono", text: formatClock(new Date()) });
  const searchBtn = h(
    "button",
    { class: "nav-search", type: "button", title: `Command palette (${MOD_KEY}+K)`, "aria-label": "Open command palette", onClick: () => openPalette(ROUTES, goTo) },
    icon("search", 15),
    h("span", { class: "nav-search-text", text: "Search" }),
    h("kbd", { text: `${MOD_KEY} K` }),
  );
  const sidebar = h(
    "aside",
    { class: "sidebar" },
    h(
      "a",
      { class: "brand", href: "#/dashboard" },
      h("span", { class: "brand-orb" }),
      h("span", null, h("span", { class: "brand-name", text: "ChromaFlow" }), h("span", { class: "brand-sub", text: "spatial lighting engine" })),
    ),
    searchBtn,
    nav,
    h(
      "div",
      { class: "sidebar-foot" },
      h("div", { class: "foot-row" }, h("span", { class: "foot-label" }, wsDot, wsLabel), clock),
      h("div", { class: "foot-row" }, loopLabel, h("a", { class: "foot-help", href: "#", title: "Keyboard shortcuts (?)", onClick: (e: Event) => { e.preventDefault(); openShortcuts(); } }, icon("keyboard", 13), h("span", { text: "Shortcuts" }))),
      h("div", { class: "foot-version mono", text: "v0.1.0 · local-first" }),
    ),
  );

  const pageTitle = h("h1", { class: "topbar-title", text: "Dashboard" });
  const pageDesc = h("span", { class: "topbar-desc", text: "" });

  const statusDot = h("i", { class: "dot" });
  const statusText = h("span", { text: "Idle" });
  const statusPill = h("span", { class: "top-status", role: "status" }, statusDot, statusText);

  const nowKind = h("span", { class: "now-kind", text: "Scene" });
  const nowName = h("span", { class: "now-name", text: "" });
  const nowMeta = h("span", { class: "now-meta mono", text: "" });
  const nowChip = h(
    "a",
    { class: "now-chip", href: "#/dashboard", hidden: true },
    h("i", { class: "now-dot" }),
    h("span", { class: "now-text" }, nowKind, nowName),
    nowMeta,
  );

  const brightnessRange = h("input", { class: "range top-brightness", type: "range", min: 0, max: 100, step: 1, value: "100", title: "Master brightness (applies to every output)", "aria-label": "Master brightness" });
  const brightnessPct = h("span", { class: "mono small top-brightness-val", text: "100%" });
  const pauseBtn = h("button", { class: "icon-btn top-ctrl", title: "Pause / resume playback", "aria-label": "Pause or resume playback" }, icon("pause", 17));
  const blackoutBtn = h("button", { class: "icon-btn top-ctrl", title: "Toggle master blackout", "aria-label": "Toggle blackout" }, icon("moon", 17));
  const stopBtn = h("button", { class: "icon-btn top-ctrl", title: "Stop scene and release outputs", "aria-label": "Stop playback" }, icon("stop", 17));
  const paletteBtn = h("button", { class: "icon-btn top-ctrl", title: `Command palette (${MOD_KEY}+K)`, "aria-label": "Open command palette", onClick: () => openPalette(ROUTES, goTo) }, icon("command", 16));

  const applyBrightness = debounce(async () => {
    const pct = parseFloat(brightnessRange.value);
    if (!Number.isFinite(pct)) return;
    try {
      store.engine = await api("/engine/brightness", { method: "PUT", body: { value: pct / 100 } });
      store.notifyEngine();
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }, 120);

  brightnessRange.addEventListener("input", () => {
    brightnessDragging = true;
    const pct = parseFloat(brightnessRange.value);
    brightnessPct.textContent = `${Math.round(pct)}%`;
    applyBrightness();
  });
  brightnessRange.addEventListener("change", () => {
    brightnessDragging = false;
    applyBrightness();
  });

  pauseBtn.addEventListener("click", () => void togglePause());
  blackoutBtn.addEventListener("click", () => void toggleBlackout());
  stopBtn.addEventListener("click", () => void stopPlayback());

  const topbar = h(
    "header",
    { class: "topbar" },
    h("div", { class: "topbar-heading" }, pageTitle, pageDesc),
    h(
      "div",
      { class: "topbar-controls" },
      nowChip,
      statusPill,
      h("span", { class: "top-sep" }),
      h(
        "label",
        { class: "top-brightness-wrap", title: "Master brightness — the single master control for the whole app" },
        icon("sun", 15),
        h("span", { class: "top-brightness-label", text: "Master" }),
        brightnessRange,
        brightnessPct,
      ),
      h("span", { class: "top-ctrls" }, pauseBtn, blackoutBtn, stopBtn, paletteBtn),
    ),
  );

  const view = h("main", { class: "view-root", id: "view-root" });
  const shell = h("div", { class: "shell" }, sidebar, h("div", { class: "main-col" }, topbar, view));
  shellRefs = { nav, view, wsDot, wsLabel, loopLabel, clock, pageTitle, pageDesc, statusDot, statusText, nowChip, nowKind, nowName, nowMeta, brightnessRange, brightnessPct, pauseBtn, stopBtn, blackoutBtn };
  return shell;
}

function refreshTopbar() {
  const s = shellRefs;
  if (!s) return;
  const eng = store.engine;
  // WS status
  s.wsDot.className = `dot ${store.wsConnected ? "ok" : "warn"}`;
  s.wsLabel.textContent = store.wsConnected ? "live link" : "polling";
  const fps = store.diagnostics?.engine?.measured_fps;
  s.loopLabel.textContent = !eng?.loop_running
    ? "loop stopped"
    : eng?.playing && !eng?.paused
      ? `loop ${fps ? fps.toFixed(0) : "—"} fps`
      : "loop · idle";

  let label = "Idle";
  let tone = "idle";
  if (eng?.playing) {
    if (eng.paused) { label = "Paused"; tone = "warn"; }
    else if (eng.blackout) { label = "Blackout"; tone = "violet"; }
    else { label = "Playing"; tone = "live"; }
  }
  s.statusDot.className = `dot ${tone}`;
  s.statusText.textContent = label;

  // "Now playing" chip: live effect wins over scene (the engine renders only one of them)
  const live = eng?.live_effect;
  const scene = eng?.active_scene_id ? store.byId("scenes", eng.active_scene_id) : null;
  if (eng?.playing && (live || scene)) {
    const fixtures = live?.fixture_count ?? eng.active_fixtures?.length ?? 0;
    s.nowKind.textContent = live ? "Live effect" : "Scene";
    s.nowName.textContent = live ? live.name : scene.name;
    s.nowMeta.textContent = fixtures ? `${fixtures} fx` : "";
    s.nowChip.hidden = false;
    s.nowChip.href = live ? "#/effects" : "#/dashboard";
    s.nowChip.title = `${live ? "Live effect" : "Scene"} “${s.nowName.textContent}”${fixtures ? ` · ${fixtures} fixture${fixtures === 1 ? "" : "s"}` : ""}${eng.paused ? " · paused" : ""}`;
    s.nowChip.classList.toggle("is-paused", !!eng.paused || !!eng.blackout);
    const avg = averagePreview(eng);
    s.nowChip.style.setProperty("--now-rgb", avg ? avg.join(" ") : "94 234 212");
  } else {
    s.nowChip.hidden = true;
  }

  s.pauseBtn.replaceChildren(icon(eng?.paused ? "play" : "pause", 17));
  s.pauseBtn.disabled = !eng?.playing;
  s.stopBtn.disabled = !eng?.playing;
  s.blackoutBtn.classList.toggle("is-active", !!eng?.blackout);
  s.blackoutBtn.disabled = !eng?.playing;
  if (!brightnessDragging) {
    const pct = Math.round((eng?.master_brightness ?? store.settings?.master_brightness ?? 1) * 100);
    s.brightnessRange.value = String(pct);
    s.brightnessPct.textContent = `${pct}%`;
  }
}

function isTypingTarget(t: EventTarget | null): boolean {
  const el = t as HTMLElement | null;
  return !!el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable);
}

function installGlobalKeys() {
  window.addEventListener("keydown", (e) => {
    const mod = e.ctrlKey || e.metaKey;
    if (mod && !e.shiftKey && !e.altKey && e.key.toLowerCase() === "k") {
      e.preventDefault();
      openPalette(ROUTES, goTo);
      return;
    }
    if (e.key === "?" && !mod && !e.altKey && !isTypingTarget(e.target) && !document.querySelector(".modal-overlay") && !isPaletteOpen()) {
      e.preventDefault();
      openShortcuts();
    }
  });
}

function renderRoute() {
  const routeId = parseRoute();
  const route = ROUTES.find((r) => r.id === routeId)!;
  const s = shellRefs!;
  if (cleanup) {
    try {
      cleanup();
    } catch (e) {
      console.error("cleanup failed", e);
    }
    cleanup = null;
  }
  s.pageTitle.textContent = route.label;
  s.pageDesc.textContent = route.desc;
  document.title = `${route.label} · ChromaFlow`;
  for (const a of s.nav.querySelectorAll<HTMLElement>(".nav-item")) {
    const on = a.dataset.route === routeId;
    a.classList.toggle("active", on);
    if (on) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  mount(s.view);
  try {
    cleanup = route.render(s.view);
  } catch (e) {
    console.error(e);
    mount(s.view, h("div", { class: "empty" }, h("h3", { text: "This view failed to render" }), h("p", { class: "muted", text: errorMessage(e) })));
  }
  s.view.scrollTop = 0;
  window.scrollTo(0, 0);
}

function showSplash(message: string, isError = false, retry?: () => void) {
  if (!splashEl) {
    splashEl = h("div", { class: "splash" });
    document.body.appendChild(splashEl);
  }
  mount(
    splashEl,
    h(
      "div",
      { class: `splash-inner ${isError ? "error" : ""}` },
      h("div", { class: "splash-orb" }),
      h("h1", { text: "ChromaFlow" }),
      h("p", { class: "muted", text: message }),
      retry ? h("button", { class: "btn btn-primary", onClick: retry }, icon("refresh", 16), h("span", { text: "Retry" })) : null,
    ),
  );
}

function hideSplash() {
  if (!splashEl) return;
  splashEl.classList.add("splash-out");
  const el = splashEl;
  splashEl = null;
  window.setTimeout(() => el.remove(), 350);
}

let tokenDialogOpen = false;

export function openTokenDialog(reason: string = "This server requires an API token for remote access."): void {
  if (tokenDialogOpen) return;
  tokenDialogOpen = true;
  const input = textInput(getApiToken(), { type: "password", placeholder: "API token" });
  const err = h("div");
  const save = () => {
    const val = input.value.trim();
    if (!val) {
      mount(err, h("div", { class: "notice error" }, icon("warning", 16), h("span", { text: "Enter the API token configured on the server." })));
      return;
    }
    setApiToken(val);
    tokenDialogOpen = false;
    m.close();
    window.location.reload();
  };
  const m = modal({
    title: "API token required",
    body: h(
      "div",
      { class: "stack" },
      h("p", { class: "muted small", text: reason }),
      h("p", { class: "muted small", text: "The token is stored in this browser's local storage and sent as an X-API-Token header (and WebSocket query token). It is never written to configuration exports." }),
      h("div", { class: "field" }, h("span", { class: "field-label", text: "API token" }), input),
      err,
    ),
    footer: h("div", { class: "modal-actions" },
      btn("Cancel", { variant: "ghost", onClick: () => { tokenDialogOpen = false; m.close(); } }),
      btn("Use token", { variant: "primary", icon: "check", onClick: save }),
    ),
  });
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") save(); });
  input.focus();
}

async function boot() {
  const app = document.getElementById("app")!;
  showSplash("Starting the engine…");
  window.addEventListener("chromaflow:unauthorized", ((ev: Event) => {
    const detail = (ev as CustomEvent).detail;
    openTokenDialog(typeof detail === "string" ? detail : "This server requires an API token for remote access.");
  }) as EventListener);
  try {
    await store.refreshAll();
    await store.refreshEngine();
    store.refreshDiagnostics().catch(() => {});
    store.connectWS();
    const shell = buildShell();
    mount(app, shell);
    store.subscribe((what) => {
      if (what === "ws" || what === "settings") refreshTopbar();
      if (what === "all") refreshTopbar();
    });
    store.subscribeEngine(() => refreshTopbar());
    window.addEventListener("hashchange", () => {
      renderRoute();
    });
    refreshTopbar();
    installGlobalKeys();
    hideSplash();
    renderRoute();
    const clockTimer = window.setInterval(() => {
      if (!document.hidden && shellRefs) shellRefs.clock.textContent = formatClock(new Date());
    }, 1000);
    const diagTimer = window.setInterval(() => {
      if (!document.hidden) store.refreshDiagnostics().catch(() => {});
    }, 2000);
    window.addEventListener("beforeunload", () => {
      window.clearInterval(diagTimer);
      window.clearInterval(clockTimer);
      if (cleanup) cleanup();
      try {
        store.connectWS();
      } catch {
        /* ignore */
      }
    });
  } catch (e) {
    if (e instanceof ApiError && (e.status === 401 || e.status === 403)) {
      // The unauthorized listener already opened the API token dialog.
      hideSplash();
      return;
    }
    showSplash(`Could not reach the ChromaFlow API: ${errorMessage(e)}`, true, () => boot());
  }
}

boot();
