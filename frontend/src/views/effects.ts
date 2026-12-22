import { api } from "../api";
import { clone, h, mount } from "../dom";
import { FAMILIES, effectFamily, effectGradient, gradientCss, generatorFamily, isAudioEffect, isAudioLayer, liveTargetLabel, onIntent } from "../fxmeta";
import { icon } from "../icons";
import { media, previewUrl, refreshMedia, subscribeMedia } from "../media";
import { MOD_KEY } from "../palette";
import { errorMessage, store } from "../store";
import { openPaletteManager } from "./palettes";
import {
  badge,
  btn,
  colorControl,
  checkbox,
  confirmDialog,
  downloadText,
  errorBox,
  fixtureGridArt,
  iconBtn,
  labeled,
  modal,
  numberInput,
  readFileText,
  rgbCss,
  sectionHead,
  selectEl,
  slider,
  textInput,
  toast,
  toggleSwitch,
} from "../ui";

function genCatalog(type: string): any {
  return store.catalog?.generators?.find((g: any) => g.type === type);
}

function paletteStops(name: string): any[] {
  const p = store.catalog?.palettes?.find((x: any) => x.id === name);
  return p ? clone(p.stops) : [];
}

function defaultLayer(type: string): any {
  const gen = genCatalog(type);
  const params: any = {};
  for (const spec of gen?.params || []) params[spec.name] = spec.default;
  const layer: any = { type, params, blend_mode: "normal", opacity: 1, enabled: true, keyframes: {} };
  if (gen?.palette_default) layer.palette = paletteStops(gen.palette_default);
  return layer;
}

const AXIS_CHOICES = [
  { value: "none", label: "Off" },
  { value: "x", label: "X (left → right)" },
  { value: "y", label: "Y (vertical)" },
  { value: "z", label: "Z (front → back)" },
];

const DEFAULT_TRANSFORM = {
  rotate_axis: "z", rotate: 0, spin: 0, flip_x: false, flip_y: false, flip_z: false, radial: "none", mirror: "none",
};

/** Stops a layer renders with: its own, its referenced (built-in/custom) palette, or the generator default. */
function layerPaletteStops(layer: any, gen: any): any[] | null {
  if (layer.palette) return layer.palette;
  if (layer.palette_ref) {
    const stops = paletteStops(layer.palette_ref);
    if (stops.length) return stops;
  }
  const pn = paletteParamName(gen);
  const named = pn ? layer.params?.[pn] : null;
  if (typeof named === "string" && paletteStops(named).length) return paletteStops(named);
  return gen?.palette_default ? paletteStops(gen.palette_default) : null;
}

/** Name of a generator's palette-type parameter (e.g. image / game_of_life `palette`), if it has one. */
function paletteParamName(gen: any): string | null {
  return (gen?.params || []).find((s: any) => s.type === "palette")?.name ?? null;
}

function inferPaletteName(layer: any, gen: any): string {
  const def = gen?.palette_default || "white";
  if (layer.palette_ref) return layer.palette_ref;
  if (!layer.palette) {
    // a layer saved through the API may select its palette only through the generator's palette parameter
    const pn = paletteParamName(gen);
    const named = pn ? layer.params?.[pn] : null;
    if (typeof named === "string" && store.catalog?.palettes?.some((p: any) => p.id === named)) return named;
    return def;
  }
  for (const p of store.catalog?.palettes || []) {
    if (JSON.stringify(p.stops) === JSON.stringify(layer.palette)) return p.id;
  }
  return "__custom";
}

function pixelBar(pixels: Array<[number, number, number]> | undefined, maxSegments = 120): HTMLElement {
  const bar = h("div", { class: "pixel-bar" });
  if (!pixels || pixels.length === 0) {
    for (let i = 0; i < 24; i++) bar.appendChild(h("span", { class: "px", style: { background: "rgba(255,255,255,.035)" } }));
    return bar;
  }
  const step = Math.max(1, Math.ceil(pixels.length / maxSegments));
  for (let i = 0; i < pixels.length && bar.childElementCount < maxSegments; i += step) {
    bar.appendChild(h("span", { class: "px", style: { background: rgbCss(pixels[i]) } }));
  }
  return bar;
}

export function renderEffects(root: HTMLElement): () => void {
  let disposed = false;
  let selectedId: string | null = null;
  let draft: any = null;
  let isNew = false;
  let dirty = false;
  let previewGroup = "all";
  let previewPlaying = true;
  let previewT = 0;
  let previewData: any = null;
  let previewError = "";
  let previewBusy = false;
  let previewFresh = false;
  let lastPreviewSig = "";
  let lastTick = performance.now();
  let search = "";
  let familyFilter = "All";
  const collapsedLayers = new WeakSet<object>();

  const listBox = h("div", { class: "effect-list", role: "list" });
  const libCount = h("span", { class: "lib-count mono small muted" });
  const chipsBox = h("div", { class: "chip-filter", role: "group", "aria-label": "Filter by family" });
  const searchInput = h("input", { class: "input search-input", type: "search", placeholder: "Search effects…", "aria-label": "Search effects", autocomplete: "off" });
  const editorBox = h("div", { class: "editor" });
  const previewBox = h("div", { class: "preview-body" });
  const previewTime = h("span", { class: "mono small" });
  const previewLoopFill = h("div", { class: "loop-fill" });
  const previewLoop = h("div", { class: "loop-meter" }, h("div", { class: "loop-track" }, previewLoopFill), previewTime);
  const saveBtn = btn("Save effect", { icon: "save", variant: "primary", title: `Save the draft (${MOD_KEY}+S)`, onClick: () => save() });
  const duplicateBtn = btn("Duplicate", { icon: "copy", variant: "soft", title: "Save a copy of the current effect under a new name", disabled: true, onClick: () => void duplicateEffect() });
  const previewErr = h("div");
  let footSave: HTMLButtonElement | null = null;
  let footStatus: HTMLElement | null = null;

  let liveTarget = "all";
  let lastLiveSig = "";
  const groupSelect = h("select", { class: "input select", "aria-label": "Preview target group" });
  const liveTargetSelect = h("select", { class: "input select", "aria-label": "Live output target" });
  const liveHost = h("div", { class: "live-box" });
  const previewToggle = iconBtn("pause", "Pause preview", () => {
    previewPlaying = !previewPlaying;
    previewToggle.replaceChildren(icon(previewPlaying ? "pause" : "play", 15));
    previewToggle.title = previewPlaying ? "Pause preview" : "Resume preview";
    previewToggle.setAttribute("aria-label", previewToggle.title);
  });

  const layout = h(
    "div",
    { class: "view effects-view" },
    sectionHead(
      "Effect designer",
      "Reusable, versioned effects built from layers. Preview is rendered on the server without transmitting any packets.",
      h(
        "div",
        { class: "row gap wrap" },
        btn("New effect", { icon: "plus", variant: "soft", onClick: () => newEffect() }),
        duplicateBtn,
        btn("Import JSON", { icon: "upload", variant: "soft", onClick: () => importEffect() }),
        btn("Export JSON", { icon: "download", variant: "ghost", onClick: () => exportEffect() }),
        saveBtn,
      ),
    ),
    h(
      "div",
      { class: "effects-layout" },
      h(
        "aside",
        { class: "effect-side card" },
        h("div", { class: "side-head" }, h("div", { class: "panel-title", text: "Effect library" }), libCount),
        h("div", { class: "search-field" }, icon("search", 14), searchInput),
        chipsBox,
        listBox,
      ),
      h("section", { class: "effect-editor card" }, editorBox),
      h(
        "aside",
        { class: "effect-preview card" },
        h(
          "div",
          { class: "preview-head" },
          h("div", { class: "panel-title", text: "Live preview" }),
          badge("preview only", "violet"),
        ),
        h(
          "div",
          { class: "row gap-sm align-center" },
          h("span", { class: "muted small", text: "Preview on" }),
          groupSelect,
          previewToggle,
        ),
        previewLoop,
        previewErr,
        previewBox,
        h("p", { class: "muted small preview-note", text: "Samples this draft effect against the selected group’s real coordinates at the current time. Never activates outputs." }),
        liveHost,
      ),
    ),
  );
  mount(root, layout);

  function fillGroupSelect() {
    mount(groupSelect);
    groupSelect.appendChild(h("option", { value: "all", text: "All fixtures (synthetic group)" }));
    for (const g of store.entities.groups) groupSelect.appendChild(h("option", { value: g.id, text: `${g.name} (${(g.members || []).length})` }));
    groupSelect.value = previewGroup;
    groupSelect.onchange = () => {
      previewGroup = groupSelect.value;
    };
  }
  fillGroupSelect();

  function fillLiveTargets() {
    mount(liveTargetSelect);
    const section = (label: string, items: Array<[string, string]>) => {
      if (!items.length) return;
      const og = h("optgroup", { label });
      for (const [val, text] of items) og.appendChild(h("option", { value: val, text }));
      liveTargetSelect.appendChild(og);
    };
    liveTargetSelect.appendChild(h("option", { value: "all", text: "All placed fixtures" }));
    section("Rooms", store.entities.spaces.map((sp: any) => [`space:${sp.id}`, sp.name]));
    section("Devices", store.entities.devices.map((dev: any) => [`device:${dev.id}`, dev.name]));
    section("Groups", store.entities.groups.map((g: any) => [`group:${g.id}`, g.name]));
    if (![...liveTargetSelect.options].some((o) => o.value === liveTarget)) liveTarget = "all";
    liveTargetSelect.value = liveTarget;
    liveTargetSelect.onchange = () => { liveTarget = liveTargetSelect.value; };
  }

  function renderLiveControls() {
    const live = store.engine?.live_effect;
    const sig = `${live ? `${live.name}|${JSON.stringify(live.target || {})}|${live.fixture_count}` : "off"}|${draft ? (draft.id || "draft") : "none"}`;
    if (sig === lastLiveSig && liveHost.childElementCount) return;
    lastLiveSig = sig;
    const body = h("div", { class: "stack" });
    body.appendChild(
      h("div", { class: "row-between" },
        h("span", { class: "panel-title", text: "Live outputs" }),
        live ? badge("streaming", "live") : badge("preview only", "violet"),
      ),
    );
    const fx = live?.fixture_count;
    body.appendChild(
      h("div", { class: `live-status ${live ? "is-live" : ""}` },
        h("span", { class: live ? "pulse-dot live" : "pulse-dot idle" }),
        h("div", { class: "live-status-text" },
          h("strong", { text: live ? live.name : "Not streaming" }),
          h("span", { class: "muted small", text: live ? `to ${liveTargetLabel(live.target)}${fx ? ` · ${fx} fixture${fx === 1 ? "" : "s"}` : ""}` : "No packets are being sent to any device." }),
        ),
        live && draft && live.name === draft.name ? badge("this effect", "cyan") : null,
      ),
    );
    if (live) {
      const targetKey = live.target?.kind === "space" ? `space:${live.target.space_id}`
        : live.target?.kind === "device" ? `device:${live.target.device_id}`
        : live.target?.kind === "groups" && live.target.group_ids?.length ? `group:${live.target.group_ids[0]}`
        : "all";
      if ([...liveTargetSelect.options].some((o) => o.value === targetKey)) {
        liveTarget = targetKey;
        liveTargetSelect.value = targetKey;
      }
    }
    body.appendChild(
      h("label", { class: "field" },
        h("span", { class: "field-label", text: "Output target" }),
        liveTargetSelect,
      ),
    );
    const controls = h("div", { class: "row gap-sm wrap" });
    controls.appendChild(
      btn(live ? "Switch live effect" : "Play on outputs", {
        icon: live ? "refresh" : "zap",
        variant: "primary",
        disabled: !draft,
        title: live ? "Replace the running live effect with this effect on the selected target (no stop needed)" : "Enable output for the target's devices and start this effect live",
        onClick: async () => {
          if (!draft) { toast("Select or create an effect first", "error"); return; }
          const wasLive = !!store.engine?.live_effect;
          const payload: any = { effect: clone(draft), brightness: 1.0, enable_outputs: true };
          if (liveTarget.startsWith("space:")) payload.space_id = liveTarget.slice(6);
          else if (liveTarget.startsWith("device:")) payload.device_id = liveTarget.slice(7);
          else if (liveTarget.startsWith("group:")) payload.group_ids = [liveTarget.slice(6)];
          try {
            const res = await api("/engine/live-effect", { body: payload });
            store.engine = res;
            store.notifyEngine();
            await store.refreshKind("devices");
            const n = (res.live_enabled_devices || []).length;
            toast(`${wasLive ? `Switched live output to “${draft.name}”` : "Live effect started"}${n ? ` — enabled ${n} device output${n === 1 ? "" : "s"}` : ""}`, "success", 3000);
          } catch (e) {
            toast(errorMessage(e), "error", 3400);
          }
        },
      }),
    );
    if (live) {
      controls.appendChild(
        btn("Stop live output", {
          icon: "stop",
          variant: "ghost",
          small: true,
          onClick: async () => {
            try {
              store.engine = await api("/engine/stop", { method: "POST" });
              store.notifyEngine();
              toast("Live output stopped", "info", 1800);
            } catch (e) {
              toast(errorMessage(e), "error", 3200);
            }
          },
        }),
      );
    }
    body.appendChild(controls);
    body.appendChild(h("p", { class: "muted small", text: live ? "Pick another effect in the library and press Switch live effect to switch directly without stopping first." : "Starts this effect on the chosen room, device, group, or all placed fixtures. Targeted device outputs are enabled automatically; preview remains packet-free." }));
    mount(liveHost, body);
  }
  fillLiveTargets();
  renderLiveControls();

  function refreshSaveState() {
    const label = isNew ? "Create effect" : "Save effect";
    for (const b of [saveBtn, footSave]) {
      if (!b) continue;
      b.replaceChildren(icon("save", 16), h("span", { text: label }));
      b.classList.toggle("has-changes", dirty);
      b.disabled = !draft;
    }
    if (footStatus) {
      mount(footStatus, dirty ? badge(isNew ? "unsaved new effect" : "unsaved changes", "warn") : badge("saved", "ok"));
      footStatus.title = dirty ? `Press ${MOD_KEY}+S to save` : "All changes are saved";
    }
    duplicateBtn.disabled = !draft || isNew || !draft.id;
    listBox.querySelector(".effect-item.active")?.classList.toggle("is-dirty", dirty);
  }

  function markDirty() {
    if (dirty) return;
    dirty = true;
    refreshSaveState();
  }

  // ------------------------------------------------------------------ library

  function visibleEffects(): any[] {
    const q = search.trim().toLowerCase();
    return store.entities.effects.filter((e: any) => {
      if (familyFilter !== "All" && effectFamily(e) !== familyFilter) return false;
      if (!q) return true;
      const hay = `${e.name} ${e.description || ""} ${effectFamily(e)} ${(e.layers || []).map((l: any) => l.type).join(" ")}`.toLowerCase();
      return q.split(/\s+/).every((w) => hay.includes(w));
    });
  }

  function buildChips() {
    mount(chipsBox);
    const effects = store.entities.effects;
    const counts = new Map<string, number>();
    for (const e of effects) counts.set(effectFamily(e), (counts.get(effectFamily(e)) || 0) + 1);
    if (familyFilter !== "All" && !counts.has(familyFilter)) familyFilter = "All";
    const mk = (name: string, n: number) =>
      h(
        "button",
        {
          class: `chip ${familyFilter === name ? "active" : ""}`,
          type: "button",
          "aria-pressed": String(familyFilter === name),
          onClick: () => { familyFilter = name; buildChips(); buildList(); },
        },
        name,
        h("span", { class: "chip-n", text: String(n) }),
      );
    chipsBox.appendChild(mk("All", effects.length));
    for (const f of FAMILIES) if (counts.get(f)) chipsBox.appendChild(mk(f, counts.get(f)!));
  }

  function buildList() {
    mount(listBox);
    const effects = store.entities.effects;
    const shown = visibleEffects();
    libCount.textContent = shown.length === effects.length ? `${effects.length} effect${effects.length === 1 ? "" : "s"}` : `${shown.length} of ${effects.length}`;
    if (effects.length === 0) {
      listBox.appendChild(h("div", { class: "lib-empty" }, fixtureGridArt(8, 4), h("strong", { text: "No effects yet" }), h("span", { class: "muted small", text: "Create your first layered effect." })));
      return;
    }
    if (shown.length === 0) {
      listBox.appendChild(
        h("div", { class: "lib-empty" }, icon("search", 20), h("strong", { text: "No effects match" }), h("span", { class: "muted small", text: "Try another search or clear the family filter." }),
          btn("Clear filters", { small: true, variant: "ghost", onClick: () => { search = ""; searchInput.value = ""; familyFilter = "All"; buildChips(); buildList(); } })),
      );
      return;
    }
    for (const e of shown) {
      const active = selectedId === e.id && !isNew;
      const nLayers = (e.layers || []).length;
      const row = h(
        "div",
        { class: "effect-row", role: "listitem" },
        h(
          "button",
          {
            class: `effect-item ${active ? "active" : ""} ${active && dirty ? "is-dirty" : ""}`,
            type: "button",
            "aria-current": active ? "true" : undefined,
            onClick: () => selectEffect(e.id),
          },
          h("span", { class: "effect-item-icon" }, icon("effects", 16)),
          h(
            "span",
            { class: "effect-item-main" },
            h("span", { class: "effect-item-name" }, e.name, isAudioEffect(e) ? badge("Audio", "audio") : null),
            h("span", { class: "muted small effect-item-meta", text: `${effectFamily(e)} · ${nLayers} layer${nLayers === 1 ? "" : "s"} · ${e.loop_duration}s` }),
            h("span", { class: "effect-strip", style: { background: effectGradient(e) } }),
          ),
        ),
        iconBtn("copy", `Duplicate “${e.name}”`, (ev) => { ev.stopPropagation(); void duplicateEffect(e); }, "row-dup", 14),
      );
      listBox.appendChild(row);
    }
  }

  searchInput.addEventListener("input", () => {
    search = searchInput.value;
    buildList();
  });
  searchInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && searchInput.value) {
      ev.preventDefault();
      ev.stopPropagation();
      search = "";
      searchInput.value = "";
      buildList();
    }
  });

  function selectEffect(id: string) {
    const e = store.byId("effects", id);
    if (!e) return;
    selectedId = id;
    isNew = false;
    draft = clone(e);
    dirty = false;
    previewT = 0;
    buildList();
    buildEditor();
    renderLiveControls();
  }

  function newEffect() {
    selectedId = null;
    isNew = true;
    draft = {
      name: "New Effect",
      description: "",
      version: 1,
      coordinate_mode: "group",
      loop_duration: 10,
      layers: [defaultLayer("solid")],
    };
    dirty = true;
    previewT = 0;
    buildList();
    buildEditor();
    renderLiveControls();
  }

  async function save() {
    if (!draft) return;
    try {
      let saved: any;
      if (isNew || !draft.id) {
        const payload = clone(draft);
        delete payload.id;
        saved = await api("/effects", { body: payload });
        selectedId = saved.id;
        isNew = false;
      } else {
        saved = await api(`/effects/${draft.id}`, { method: "PUT", body: clone(draft) });
        selectedId = saved.id;
      }
      const collapsedIdx = (draft.layers || []).map((l: any) => collapsedLayers.has(l));
      draft = clone(saved);
      draft.layers.forEach((l: any, i: number) => { if (collapsedIdx[i]) collapsedLayers.add(l); });
      dirty = false;
      await store.refreshKind("effects");
      buildChips();
      buildList();
      buildEditor();
      renderLiveControls();
      toast(`Saved “${saved.name}”`, "success");
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  async function duplicateEffect(src: any = draft) {
    if (!src) return;
    try {
      const payload = clone(src);
      delete payload.id;
      payload.name = `${src.name} copy`;
      const saved = await api("/effects", { body: payload });
      await store.refreshKind("effects");
      selectEffect(saved.id);
      toast(`Duplicated as “${saved.name}”`, "success");
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  async function deleteEffect() {
    if (!draft || isNew) return;
    if (!(await confirmDialog("Delete effect?", `Delete “${draft.name}”? Scenes referencing it must be updated first.`, "Delete", true))) return;
    try {
      await api(`/effects/${draft.id}`, { method: "DELETE" });
      await store.refreshKind("effects");
      selectedId = null;
      draft = null;
      const first = store.entities.effects[0];
      if (first) selectEffect(first.id);
      else { draft = null; renderLiveControls(); buildEditor(); }
      buildList();
      toast("Effect deleted", "success");
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  function exportEffect() {
    if (!draft) return;
    downloadText(`${(draft.name || "effect").replace(/[^a-z0-9]+/gi, "-").toLowerCase()}.json`, JSON.stringify(draft, null, 2));
  }

  function importEffect() {
    const ta = h("textarea", { class: "input textarea mono", rows: 10, placeholder: "Paste effect JSON…" });
    const file = h("input", { type: "file", accept: ".json,application/json" });
    const err = h("div");
    file.addEventListener("change", async () => {
      if (file.files?.[0]) ta.value = await readFileText(file.files[0]);
    });
    const doImport = async () => {
      try {
        mount(err);
        const obj = JSON.parse(ta.value);
        delete obj.id;
        const saved = await api("/effects", { body: obj });
        await store.refreshKind("effects");
        selectEffect(saved.id);
        toast(`Imported “${saved.name}”`, "success");
        m.close();
      } catch (e) {
        mount(err, errorBox(e));
      }
    };
    const body = h("div", { class: "stack" }, h("p", { class: "muted small", text: "Imported effects are validated against the versioned schema before saving" }), ta, file, err);
    const m = modal({ title: "Import effect JSON", body, footer: h("div", { class: "modal-actions" }, btn("Cancel", { variant: "ghost", onClick: () => m.close() }), btn("Import", { variant: "primary", icon: "check", onClick: doImport })), wide: true });
  }

  // ------------------------------------------------------------------ editor

  function colorParam(name: string, spec: any, layer: any): HTMLElement {
    const val = layer.params[name] ?? spec.default;
    return labeled(
      spec.label,
      colorControl(val, (v) => {
        layer.params[name] = v;
        markDirty();
      }),
    );
  }

  /** Asset picker for `image` layers: a select of the media library (uploads + built-ins), or text when it is unavailable. */
  function assetControl(spec: any, layer: any, set: (v: any) => void): HTMLElement {
    const val = String(layer.params[spec.name] ?? spec.default ?? "");
    const hint = h(
      "span",
      { class: "muted small" },
      media.status && !media.status.pillow ? "Pillow is missing, so only built-in pictures are available. " : "",
      "Upload files in ",
      h("a", { href: "#/media", target: "_blank", rel: "noopener", text: "Media" }),
      ".",
    );
    if (!media.loaded || media.error || media.assets.length === 0) {
      const input = textInput(val, { onInput: (v) => set(v.trim()) });
      return labeled(spec.label, h("div", { class: "stack-tight" }, input, h("span", { class: "muted small", text: media.loaded ? (media.error ? `Media list unavailable (${media.error}); type an asset name.` : "No assets yet; type an asset name.") : "Loading assets…" }), hint));
    }
    const opts: Array<{ value: string; label: string }> = [{ value: "", label: "— none (idle shimmer) —" }];
    for (const a of media.assets) {
      if (a.kind === "invalid") continue;
      opts.push({ value: a.name, label: a.builtin ? `Built-in · ${a.label || a.name}` : a.name });
    }
    if (val && !opts.some((o) => o.value === val)) opts.push({ value: val, label: `${val} (missing)` });
    const thumb = h("img", { class: "media-param-thumb", alt: "", draggable: false }) as HTMLImageElement;
    const showThumb = (name: string) => {
      const a = media.assets.find((x) => x.name === name);
      thumb.style.display = "none";
      if (!a || a.kind === "invalid") return;
      previewUrl(a).then((url) => { thumb.src = url; thumb.style.display = ""; }).catch(() => undefined);
    };
    const sel = selectEl(opts, val, (v) => { set(v); showThumb(v); });
    const refresh = iconBtn("refresh", "Refresh media list", () => { void refreshMedia(); });
    showThumb(val);
    return labeled(spec.label, h("div", { class: "stack-tight" }, h("div", { class: "row gap-sm align-center" }, thumb, sel, refresh), val && !media.assets.some((a) => a.name === val) ? h("span", { class: "media-error small", text: "This asset does not exist; the layer shows an idle shimmer." }) : null, hint));
  }

  function renderParamControl(spec: any, layer: any): HTMLElement {
    const name = spec.name;
    const val = layer.params[name] ?? spec.default;
    const set = (v: any) => {
      layer.params[name] = v;
      markDirty();
    };
    if (layer.type === "image" && name === "asset") return assetControl(spec, layer, set);
    if (spec.type === "number") {
      const s = slider(Number(val), spec.min, spec.max, spec.step ?? 0.01, (v) => set(v), { unit: spec.unit ? ` ${spec.unit}` : "" });
      return labeled(spec.label, s);
    }
    if (spec.type === "int") {
      return labeled(spec.label, numberInput(Number(val), { min: spec.min, max: spec.max, step: 1, onInput: (v) => set(Math.round(v)) }));
    }
    if (spec.type === "select") {
      return labeled(spec.label, selectEl(spec.options || [], String(val), (v) => set(v)));
    }
    if (spec.type === "bool") {
      return labeled(spec.label, checkbox(Boolean(val), (v) => set(v)));
    }
    if (spec.type === "color") {
      return colorParam(name, spec, layer);
    }
    if (spec.type === "vec3") {
      const arr = Array.isArray(val) ? val : spec.default;
      const inputs = [0, 1, 2].map((i) =>
        numberInput(Number(arr[i] ?? 0), {
          step: 0.05,
          onInput: (v) => {
            const cur = [...(layer.params[name] || spec.default)];
            cur[i] = v;
            set(cur);
          },
        }),
      );
      return labeled(spec.label, h("div", { class: "vec3-row" }, inputs));
    }
    return labeled(spec.label, textInput(String(val ?? ""), { onInput: (v) => set(v) }));
  }

  function renderPaletteControl(layer: any, gen: any): HTMLElement | null {
    if (!gen?.palette_default) return null;
    const currentStops = layerPaletteStops(layer, gen) || paletteStops(gen.palette_default);
    const name = inferPaletteName(layer, gen);
    const all: any[] = store.catalog?.palettes || [];
    const opts = all.filter((p: any) => p.builtin !== false).map((p: any) => ({ value: p.id, label: p.name }));
    for (const p of all.filter((x: any) => x.builtin === false)) opts.push({ value: p.id, label: `★ ${p.name}` });
    opts.push({ value: "__custom", label: "Custom palette…" });
    const sel = selectEl(opts, name, (v) => {
      const picked = all.find((p: any) => p.id === v);
      if (v === "__custom") {
        layer.palette = clone(currentStops);
        delete layer.palette_ref;
      } else if (picked && picked.builtin === false) {
        // stored custom palettes are linked by reference, so editing the palette updates every effect using it
        layer.palette_ref = v;
        delete layer.palette;
      } else {
        layer.palette = paletteStops(v);
        delete layer.palette_ref;
      }
      const pn = paletteParamName(gen);
      if (pn && v !== "__custom") layer.params[pn] = v; // keep the generator's palette parameter in step
      markDirty();
      buildEditor();
    });
    const grad = h("div", { class: "palette-bar", style: { background: gradientCss(currentStops) } });
    const manage = btn("Manage palettes…", {
      icon: "sliders", small: true, variant: "ghost",
      onClick: () => void openPaletteManager(() => buildEditor()),
    });
    const wrap = h("div", { class: "palette-control" }, labeled("Palette", sel), grad, manage);
    if (name === "__custom" || (!layer.palette && name === "__custom")) {
      const stopsBox = h("div", { class: "stops-editor" });
      const stops = layer.palette || currentStops;
      stops.forEach((stop: any, i: number) => {
        stopsBox.appendChild(
          h(
            "div",
            { class: "stop-row" },
            colorControl(stop.color, (v) => {
              stop.color = v;
              markDirty();
              grad.style.background = gradientCss(stops);
            }, { compact: true }),
            numberInput(stop.pos, { min: 0, max: 1, step: 0.01, onInput: (v) => {
              stop.pos = Math.min(1, Math.max(0, v));
              markDirty();
              grad.style.background = gradientCss(stops);
            } }),
            iconBtn("trash", "Remove stop", () => {
              layer.palette = stops.filter((_: any, j: number) => j !== i);
              markDirty();
              buildEditor();
            }),
          ),
        );
      });
      stopsBox.appendChild(
        btn("Add stop", {
          icon: "plus",
          small: true,
          variant: "ghost",
          onClick: () => {
            layer.palette = [...stops, { pos: 1, color: "#ffffff" }];
            markDirty();
            buildEditor();
          },
        }),
      );
      wrap.appendChild(stopsBox);
    }
    return wrap;
  }

  function renderKeyframes(layer: any, gen: any): HTMLElement | null {
    const numeric = (gen?.params || []).filter((p: any) => p.type === "number" || p.type === "int");
    if (numeric.length === 0) return null;
    const kf = layer.keyframes || {};
    const tracks = Object.keys(kf);
    const box = h("details", { class: "keyframe-box", open: tracks.length > 0 });
    box.appendChild(h("summary", null, icon("sliders", 14), h("span", { text: `Animate parameters${tracks.length ? ` (${tracks.length})` : ""}` })));

    const addRow = h("div", { class: "row gap-sm align-center" });
    const paramSel = selectEl(numeric.map((p: any) => ({ value: p.name, label: p.label })), numeric[0]?.name, undefined);
    addRow.appendChild(paramSel);
    addRow.appendChild(
      btn("Add keyframe track", {
        icon: "plus",
        small: true,
        variant: "ghost",
        onClick: () => {
          const pname = paramSel.value;
          const spec = numeric.find((p: any) => p.name === pname);
          const cur = layer.params[pname] ?? spec.default;
          layer.keyframes = layer.keyframes || {};
          layer.keyframes[pname] = [
            { t: 0, value: cur, easing: "linear" },
            { t: draft.loop_duration, value: cur, easing: "linear" },
          ];
          markDirty();
          buildEditor();
        },
      }),
    );
    box.appendChild(addRow);

    for (const pname of tracks) {
      const spec = numeric.find((p: any) => p.name === pname);
      const kfs: any[] = kf[pname] || [];
      const track = h("div", { class: "kf-track" });
      track.appendChild(
        h(
          "div",
          { class: "kf-head" },
          h("span", { class: "kf-name", text: spec?.label || pname }),
          h("span", { class: "muted small", text: `${pname} · ${spec?.min} … ${spec?.max}` }),
          iconBtn("trash", "Remove track", () => {
            delete layer.keyframes[pname];
            markDirty();
            buildEditor();
          }),
        ),
      );
      kfs.forEach((k, ki) => {
        track.appendChild(
          h(
            "div",
            { class: "kf-row" },
            h("span", { class: "muted small", text: "t" }),
            numberInput(k.t, { min: 0, max: draft.loop_duration, step: 0.1, onInput: (v) => {
              k.t = Math.min(draft.loop_duration, Math.max(0, v));
              markDirty();
            } }),
            h("span", { class: "muted small", text: "value" }),
            numberInput(k.value, { min: spec?.min, max: spec?.max, step: spec?.step ?? 0.1, onInput: (v) => {
              k.value = v;
              markDirty();
            } }),
            selectEl([
              { value: "linear", label: "linear" },
              { value: "ease_in_out", label: "ease in-out" },
              { value: "step", label: "step" },
            ], k.easing || "linear", (v) => {
              k.easing = v;
              markDirty();
            }, "select-sm"),
            iconBtn("x", "Remove keyframe", () => {
              kfs.splice(ki, 1);
              if (kfs.length === 0) delete layer.keyframes[pname];
              markDirty();
              buildEditor();
            }),
          ),
        );
      });
      track.appendChild(
        btn("Add keyframe", {
          icon: "plus",
          small: true,
          variant: "ghost",
          onClick: () => {
            const last = kfs[kfs.length - 1] || { t: 0, value: 0 };
            kfs.push({ t: Math.min(draft.loop_duration, last.t + 0.5), value: last.value, easing: "linear" });
            markDirty();
            buildEditor();
          },
        }),
      );
      box.appendChild(track);
    }
    return box;
  }

  function layerCard(layer: any, idx: number): HTMLElement {
    const gen = genCatalog(layer.type);
    const total = draft.layers.length;
    const collapsed = collapsedLayers.has(layer);
    const family = generatorFamily(layer.type);
    const palStops = layerPaletteStops(layer, gen);

    const toggleCollapse = () => {
      const now = !collapsedLayers.has(layer);
      if (now) collapsedLayers.add(layer);
      else collapsedLayers.delete(layer);
      card.classList.toggle("collapsed", now);
      collapseBtn.setAttribute("aria-expanded", String(!now));
      collapseBtn.title = now ? "Expand layer" : "Collapse layer";
      collapseBtn.replaceChildren(icon(now ? "chevronRight" : "chevronDown", 16));
    };
    const collapseBtn = h(
      "button",
      { class: "icon-btn layer-collapse", type: "button", title: collapsed ? "Expand layer" : "Collapse layer", "aria-label": "Toggle layer details", "aria-expanded": String(!collapsed), onClick: toggleCollapse },
      icon(collapsed ? "chevronRight" : "chevronDown", 16),
    );
    const upBtn = iconBtn("arrowUp", "Move layer up in the list", () => {
      if (idx === 0) return;
      const arr = draft.layers;
      [arr[idx - 1], arr[idx]] = [arr[idx], arr[idx - 1]];
      markDirty();
      buildEditor();
    });
    upBtn.disabled = idx === 0;
    const downBtn = iconBtn("arrowDown", "Move layer down in the list", () => {
      if (idx >= total - 1) return;
      const arr = draft.layers;
      [arr[idx + 1], arr[idx]] = [arr[idx], arr[idx + 1]];
      markDirty();
      buildEditor();
    });
    downBtn.disabled = idx >= total - 1;

    const header = h(
      "div",
      { class: "layer-head" },
      collapseBtn,
      h("span", { class: "layer-index", title: idx === 0 ? "Base layer (composited first)" : idx === total - 1 ? "Top layer (composited last)" : `Layer ${idx + 1}`, text: String(idx + 1) }),
      h(
        "span",
        { class: "layer-titles" },
        h("span", { class: "layer-type" }, gen?.label || layer.type, isAudioLayer(layer) ? badge("Audio", "audio") : null),
        h("span", { class: "layer-sub muted small", text: `${family}${total > 1 ? (idx === 0 ? " · base" : idx === total - 1 ? " · top" : "") : ""}${gen?.description ? ` · ${gen.description}` : ""}` }),
      ),
      palStops ? h("span", { class: "layer-palette-mini", style: { background: gradientCss(palStops) }, title: "Palette" }) : null,
      h("span", { class: "layer-summary mono small muted", text: `${layer.blend_mode || "normal"} · ${Math.round((layer.opacity ?? 1) * 100)}%` }),
      h(
        "div",
        { class: "layer-tools" },
        toggleSwitch(layer.enabled !== false, (v) => {
          layer.enabled = v;
          card.classList.toggle("disabled", !v);
          markDirty();
        }, "On", "Enable or disable this layer"),
        upBtn,
        downBtn,
        iconBtn("copy", "Duplicate layer", () => {
          draft.layers.splice(idx + 1, 0, clone(layer));
          markDirty();
          buildEditor();
        }),
        iconBtn("trash", "Remove layer", () => {
          if (draft.layers.length <= 1) {
            toast("An effect needs at least one layer", "error");
            return;
          }
          draft.layers.splice(idx, 1);
          markDirty();
          buildEditor();
        }),
      ),
    );
    const card = h("div", { class: `layer-card ${layer.enabled === false ? "disabled" : ""} ${collapsed ? "collapsed" : ""}` }, header);
    const bodyEl = h("div", { class: "layer-body" });
    card.appendChild(bodyEl);

    const paramsGrid = h("div", { class: "params-grid" });
    paramsGrid.appendChild(
      labeled(
        "Generator",
        selectEl(
          (store.catalog?.generators || []).map((g: any) => ({ value: g.type, label: g.audio ? `${g.label} · audio` : g.label })),
          layer.type,
          (v) => {
            const replacement = defaultLayer(v);
            replacement.blend_mode = layer.blend_mode;
            replacement.opacity = layer.opacity;
            replacement.enabled = layer.enabled;
            if (layer.transform) replacement.transform = layer.transform;
            draft.layers[idx] = replacement;
            markDirty();
            buildEditor();
          },
        ),
      ),
    );
    for (const spec of gen?.params || []) {
      if (spec.type === "palette") continue; // chosen with the layer palette selector below (built-in and custom palettes)
      paramsGrid.appendChild(renderParamControl(spec, layer));
    }
    bodyEl.appendChild(paramsGrid);

    const paletteCtrl = renderPaletteControl(layer, gen);
    if (paletteCtrl) bodyEl.appendChild(paletteCtrl);

    bodyEl.appendChild(renderTransform(layer));

    const summary = header.querySelector(".layer-summary") as HTMLElement;
    const blendGroup = h(
      "div",
      { class: "blend-group" },
      h("div", { class: "blend-group-head" }, icon("layers", 13), h("span", { text: "Compositing" }), h("span", { class: "muted small", text: "how this layer mixes with the ones below" })),
      h(
        "div",
        { class: "blend-row" },
        labeled("Blend mode", selectEl(store.catalog?.blend_modes || [], layer.blend_mode || "normal", (v) => {
          layer.blend_mode = v;
          summary.textContent = `${v} · ${Math.round((layer.opacity ?? 1) * 100)}%`;
          markDirty();
        })),
        labeled("Opacity", slider(Number(layer.opacity ?? 1), 0, 1, 0.01, (v) => {
          layer.opacity = v;
          summary.textContent = `${layer.blend_mode || "normal"} · ${Math.round(v * 100)}%`;
          markDirty();
        })),
      ),
    );
    bodyEl.appendChild(blendGroup);

    const kf = renderKeyframes(layer, gen);
    if (kf) bodyEl.appendChild(kf);
    return card;
  }

  /** Mirror / flip / rotate / radial remap of the space the generator is drawn in; works for every generator. */
  function renderTransform(layer: any): HTMLElement {
    const tf: any = { ...DEFAULT_TRANSFORM, ...(layer.transform || {}) };
    const set = (key: string, value: any) => {
      tf[key] = value;
      const isDefault = Object.entries(DEFAULT_TRANSFORM).every(([k, v]) => k === "rotate_axis" || tf[k] === v);
      layer.transform = isDefault ? null : { ...tf };
      markDirty();
    };
    return h(
      "div",
      { class: "blend-group" },
      h("div", { class: "blend-group-head" }, icon("move", 13), h("span", { text: "Transform" }), h("span", { class: "muted small", text: "rotate, flip, mirror or wrap the layer around a center" })),
      h(
        "div",
        { class: "params-grid" },
        labeled("Radial (around axis)", selectEl(AXIS_CHOICES, tf.radial, (v) => set("radial", v)), "Left → right becomes center → edge"),
        labeled("Mirror", selectEl(AXIS_CHOICES, tf.mirror, (v) => set("mirror", v))),
        labeled("Rotation axis", selectEl(AXIS_CHOICES.slice(1), tf.rotate_axis, (v) => set("rotate_axis", v))),
        labeled("Rotate", slider(Number(tf.rotate), -180, 180, 1, (v) => set("rotate", v), { unit: "°" })),
        labeled("Spin", slider(Number(tf.spin), -2, 2, 0.01, (v) => set("spin", v), { unit: "rev/s" })),
        h(
          "div",
          { class: "row gap-sm wrap" },
          checkbox(tf.flip_x, (v) => set("flip_x", v), "Flip X"),
          checkbox(tf.flip_y, (v) => set("flip_y", v), "Flip Y"),
          checkbox(tf.flip_z, (v) => set("flip_z", v), "Flip Z"),
        ),
      ),
    );
  }

  function setAllCollapsed(collapse: boolean) {
    for (const l of draft?.layers || []) {
      if (collapse) collapsedLayers.add(l);
      else collapsedLayers.delete(l);
    }
    buildEditor();
  }

  function buildEditor() {
    mount(editorBox);
    mount(previewErr);
    footSave = null;
    footStatus = null;
    if (!draft) {
      editorBox.appendChild(
        h(
          "div",
          { class: "empty" },
          h("div", { class: "empty-orb" }),
          h("h3", { text: "Select or create an effect" }),
          h("p", { class: "muted", text: "Effects are reusable; the same definition can target different groups, rooms or fixtures. Pick one from the library, or start a fresh layered look." }),
          btn("New effect", { icon: "plus", variant: "primary", onClick: () => newEffect() }),
        ),
      );
      refreshSaveState();
      return;
    }
    const nLayers = draft.layers.length;
    editorBox.appendChild(
      h(
        "div",
        { class: "editor-banner" },
        h("div", { class: "editor-banner-strip", style: { background: effectGradient(draft) } }),
        h("div", { class: "row gap-sm wrap" },
          badge(effectFamily(draft), "violet"),
          isAudioEffect(draft) ? badge("Audio", "audio") : null,
          badge(`${nLayers} layer${nLayers === 1 ? "" : "s"}`, "neutral"),
          badge(`${draft.loop_duration}s loop`, "neutral"),
          badge(String(draft.coordinate_mode), "neutral"),
        ),
      ),
    );
    if (isAudioEffect(draft)) {
      const au = store.engine?.audio;
      const on = !!au?.enabled && au?.state !== "error";
      editorBox.appendChild(
        h(
          "div",
          { class: `notice ${on ? "success" : "warn"} audio-hint` },
          icon("audio", 16),
          h("span", {
            text: on
              ? "This effect reacts to live audio; previews and playback use the current analysis."
              : "This effect reacts to audio, but audio input is off or unavailable — previews show its idle glow. ",
          }),
          on ? null : h("a", { class: "link", href: "#/audio", text: "Set up audio" }),
        ),
      );
    }
    const meta = h("div", { class: "form-grid" });
    meta.appendChild(labeled("Name", textInput(draft.name, { onInput: (v) => {
      draft.name = v;
      markDirty();
    } }), undefined, "span-2"));
    meta.appendChild(labeled("Description", (() => {
      const ta = h("textarea", { class: "input ta-desc", rows: 2, placeholder: "What this effect is for (optional)" });
      ta.value = draft.description || "";
      ta.addEventListener("input", () => {
        draft.description = ta.value;
        markDirty();
      });
      return ta;
    })(), undefined, "span-2"));
    meta.appendChild(
      labeled(
        "Coordinate mode",
        selectEl(store.catalog?.coordinate_modes || [], draft.coordinate_mode, (v) => {
          draft.coordinate_mode = v;
          markDirty();
        }),
      ),
    );
    meta.appendChild(
      labeled(
        "Loop duration (s)",
        numberInput(draft.loop_duration, { min: 0.1, max: 3600, step: 0.1, onInput: (v) => {
          draft.loop_duration = Math.max(0.1, v);
          markDirty();
        } }),
        "Keyframes loop over this duration.",
      ),
    );
    editorBox.appendChild(meta);

    editorBox.appendChild(
      h(
        "div",
        { class: "layers-head" },
        h("div", null, h("h3", { class: "layers-title", text: `Layers (${nLayers})` }), h("span", { class: "muted small", text: "Composited in order, in linear light — layer 1 is the base, the last layer is on top." })),
        nLayers > 1
          ? h("div", { class: "row gap-sm" },
              btn("Collapse all", { small: true, variant: "ghost", onClick: () => setAllCollapsed(true) }),
              btn("Expand all", { small: true, variant: "ghost", onClick: () => setAllCollapsed(false) }))
          : null,
      ),
    );
    const layersWrap = h("div", { class: "layers" });
    if (nLayers === 0) {
      layersWrap.appendChild(
        h("div", { class: "empty compact layers-empty" }, fixtureGridArt(8, 4), h("h3", { text: "No layers yet" }), h("p", { class: "muted", text: "An effect is a stack of generators. Add a generator below to start painting light." })),
      );
    }
    draft.layers.forEach((layer: any, idx: number) => layersWrap.appendChild(layerCard(layer, idx)));
    editorBox.appendChild(layersWrap);

    const addRow = h("div", { class: "layer-add-row" });
    const newLayerSel = selectEl(
      (store.catalog?.generators || []).map((g: any) => ({ value: g.type, label: g.audio ? `${g.label} · audio` : g.label })),
      "solid",
      undefined,
    );
    addRow.appendChild(newLayerSel);
    addRow.appendChild(
      btn("Add layer", {
        icon: "plus",
        variant: "soft",
        onClick: () => {
          draft.layers.push(defaultLayer(newLayerSel.value));
          markDirty();
          buildEditor();
        },
      }),
    );
    editorBox.appendChild(addRow);

    footSave = btn(isNew ? "Create effect" : "Save effect", { icon: "save", variant: "primary", title: `Save the draft (${MOD_KEY}+S)`, onClick: () => save() });
    footStatus = h("span", { class: "save-status" });
    editorBox.appendChild(
      h(
        "div",
        { class: "editor-foot savebar" },
        !isNew && draft.id ? btn("Duplicate", { icon: "copy", variant: "ghost", small: true, onClick: () => void duplicateEffect() }) : null,
        !isNew && draft.id ? btn("Delete", { icon: "trash", variant: "danger", small: true, onClick: deleteEffect }) : null,
        h("span", { class: "grow" }),
        footStatus,
        footSave,
      ),
    );
    refreshSaveState();
  }

  // ------------------------------------------------------------------ preview

  function updatePreviewDom() {
    const loop = Number(draft?.loop_duration) || 0;
    if (draft && loop > 0) {
      const into = previewT % loop;
      previewLoopFill.style.width = `${((into / loop) * 100).toFixed(1)}%`;
      previewTime.textContent = `${into.toFixed(1)} / ${loop.toFixed(1)} s · ${previewPlaying ? "playing" : "paused"}`;
    } else {
      previewLoopFill.style.width = "0%";
      previewTime.textContent = "no effect selected";
    }
    if (previewError) mount(previewErr, errorBox(previewError));
    else mount(previewErr);
    if (!previewFresh) return;
    previewFresh = false;

    mount(previewBox);
    if (!previewData) {
      previewBox.appendChild(
        h("div", { class: "preview-empty" }, fixtureGridArt(16, 8), h("span", { class: "muted small", text: draft ? "Rendering preview…" : "Create or select an effect to preview it." })),
      );
      return;
    }
    const fixtures = previewData.fixtures || {};
    const pixels = previewData.pixels || {};
    const ids = Object.keys(fixtures);
    if (ids.length === 0) {
      previewBox.appendChild(
        h("div", { class: "preview-empty" }, fixtureGridArt(16, 8), h("span", { class: "muted small", text: "No fixtures matched the preview target. Add fixtures and placements, or choose another group." })),
      );
      return;
    }
    for (const fid of ids) {
      const fix = store.byId("fixtures", fid);
      const rgb = fixtures[fid];
      const css = rgbCss(rgb);
      const dev = fix ? store.byId("devices", fix.device_id) : null;
      const cardEl = h(
        "div",
        { class: "preview-fixture" },
        h(
          "div",
          { class: "preview-fixture-head" },
          h("span", { class: "swatch", style: { width: "26px", height: "26px", background: css, color: css } }),
          h("span", { class: "preview-fixture-name", text: fix?.name || fid }),
          h("span", { class: "muted small mono", text: rgb ? `rgb(${rgb.join(" ")})` : "" }),
        ),
        pixelBar(pixels[fid]),
        dev ? h("div", { class: "preview-fixture-sub muted small", text: dev.name }) : null,
      );
      cardEl.style.boxShadow = `inset 3px 0 0 ${css}`;
      previewBox.appendChild(cardEl);
    }
  }

  async function previewTick() {
    if (disposed) return;
    const now = performance.now();
    const dt = Math.min(0.2, (now - lastTick) / 1000);
    lastTick = now;
    if (previewPlaying && draft && !document.hidden) previewT += dt;
    if (draft && !previewBusy && !document.hidden) {
      // Only hit the server when something changed (time advancing, draft edited or group switched).
      const sig = `${previewGroup}|${previewT.toFixed(3)}|${JSON.stringify(draft)}`;
      if (sig !== lastPreviewSig) {
        lastPreviewSig = sig;
        previewBusy = true;
        try {
          const body: any = { effect: clone(draft), t: previewT };
          if (previewGroup !== "all") body.group_ids = [previewGroup];
          previewData = await api("/preview/effect", { body });
          previewError = "";
        } catch (e) {
          previewError = errorMessage(e);
        } finally {
          previewBusy = false;
          previewFresh = true;
        }
      }
    } else if (!draft && !previewFresh && !previewBox.childElementCount) {
      previewFresh = true;
    }
    if (!disposed) {
      updatePreviewDom();
      window.setTimeout(previewTick, 140);
    }
  }

  const onKeyDown = (ev: KeyboardEvent) => {
    if (disposed) return;
    if ((ev.ctrlKey || ev.metaKey) && !ev.shiftKey && !ev.altKey && ev.key.toLowerCase() === "s") {
      ev.preventDefault();
      if (document.querySelector(".modal-overlay")) return;
      if (draft && (dirty || isNew)) void save();
      else if (draft) toast("No changes to save", "info", 1200);
    }
  };
  window.addEventListener("keydown", onKeyDown);

  const offNew = onIntent("new-effect", () => newEffect());
  const offSelect = onIntent("select-effect", async (id?: string) => {
    if (!id || (id === selectedId && !isNew)) return;
    if (dirty && !(await confirmDialog("Discard unsaved changes?", `“${draft?.name || "This effect"}” has unsaved changes that will be lost.`, "Discard", true))) return;
    selectEffect(id);
    window.requestAnimationFrame(() => listBox.querySelector(".effect-item.active")?.scrollIntoView({ block: "nearest" }));
  });

  const unsub = store.subscribe((what) => {
    if (what === "all") {
      fillGroupSelect();
      fillLiveTargets();
      buildChips();
      buildList();
      renderLiveControls();
    } else if (what === "effects") {
      buildChips();
      buildList();
      if (!draft && store.entities.effects.length) selectEffect(store.entities.effects[0].id);
      renderLiveControls();
    } else if (what === "groups" || what === "spaces" || what === "devices") {
      fillLiveTargets();
      renderLiveControls();
    }
  });
  const unsubEngine = store.subscribeEngine(() => {
    if (!disposed) renderLiveControls();
  });

  // Image layers pick their asset from the media library: load it, and refresh the editor once it arrives.
  let mediaSig = "";
  const unsubMedia = subscribeMedia(() => {
    const sig = media.assets.map((a) => `${a.name}:${a.mtime}`).join("|") + (media.error || "") + String(media.loaded);
    if (disposed || sig === mediaSig) return;
    mediaSig = sig;
    if (draft?.layers?.some((l: any) => l.type === "image")) buildEditor();
  });
  void refreshMedia();

  buildChips();
  buildList();
  if (store.entities.effects.length > 0) selectEffect(store.entities.effects[0].id);
  else buildEditor();
  previewTick();

  return () => {
    disposed = true;
    unsub();
    unsubEngine();
    unsubMedia();
    offNew();
    offSelect();
    window.removeEventListener("keydown", onKeyDown);
  };
}
