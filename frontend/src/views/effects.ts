import { api } from "../api";
import { clone, h, mount } from "../dom";
import { icon } from "../icons";
import { errorMessage, store } from "../store";
import {
  badge,
  btn,
  colorControl,
  checkbox,
  confirmDialog,
  downloadText,
  errorBox,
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

function paletteGradient(stops: any[] | null | undefined): string {
  if (!stops || stops.length === 0) return "linear-gradient(90deg, #1b2338, #2a3555)";
  const sorted = [...stops].sort((a, b) => a.pos - b.pos);
  const parts = sorted.map((s) => `${s.color} ${Math.round(s.pos * 100)}%`);
  return `linear-gradient(90deg, ${parts.join(", ")})`;
}

function inferPaletteName(layer: any, gen: any): string {
  const def = gen?.palette_default || "white";
  if (!layer.palette) return def;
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
  let lastTick = performance.now();

  const listBox = h("div", { class: "effect-list" });
  const editorBox = h("div", { class: "editor" });
  const previewBox = h("div", { class: "preview-body" });
  const previewMeta = h("div", { class: "muted small mono" });
  const saveBtn = btn("Save effect", { icon: "save", variant: "primary", onClick: () => save() });
  const previewErr = h("div");

  let liveTarget = "all";
  let lastLiveSig = "";
  const groupSelect = h("select", { class: "input select" });
  const liveTargetSelect = h("select", { class: "input select" });
  const liveHost = h("div", { class: "live-box" });
  const previewToggle = iconBtn("pause", "Pause preview", () => {
    previewPlaying = !previewPlaying;
    previewToggle.replaceChildren(icon(previewPlaying ? "pause" : "play", 15));
    previewToggle.title = previewPlaying ? "Pause preview" : "Resume preview";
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
        btn("Import JSON", { icon: "upload", variant: "soft", onClick: () => importEffect() }),
        btn("Export JSON", { icon: "download", variant: "ghost", onClick: () => exportEffect() }),
        saveBtn,
      ),
    ),
    h(
      "div",
      { class: "effects-layout" },
      h("aside", { class: "effect-side card" }, h("div", { class: "panel-title", text: "Effect library" }), listBox),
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
          h("span", { class: "muted small", text: "Target" }),
          groupSelect,
          previewToggle,
        ),
        previewMeta,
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
    const opts: Array<[string, string]> = [["all", "All placed fixtures"]];
    for (const sp of store.entities.spaces) opts.push([`space:${sp.id}`, `Room — ${sp.name}`]);
    for (const dev of store.entities.devices) opts.push([`device:${dev.id}`, `Device — ${dev.name}`]);
    for (const g of store.entities.groups) opts.push([`group:${g.id}`, `Group — ${g.name}`]);
    for (const [val, label] of opts) liveTargetSelect.appendChild(h("option", { value: val, text: label }));
    if (!opts.some(([val]) => val === liveTarget)) liveTarget = "all";
    liveTargetSelect.value = liveTarget;
    liveTargetSelect.onchange = () => { liveTarget = liveTargetSelect.value; };
  }

  function liveTargetLabel(target: any): string {
    if (!target || target.kind === "all") return "all placed fixtures";
    if (target.kind === "space") return `room ${store.byId("spaces", target.space_id)?.name || target.space_id}`;
    if (target.kind === "device") return `device ${store.byId("devices", target.device_id)?.name || target.device_id}`;
    if (target.kind === "groups") return `group${(target.group_ids || []).length === 1 ? "" : "s"} ${(target.group_ids || []).map((id: string) => store.byId("groups", id)?.name || id).join(", ")}`;
    return target.kind;
  }

  function renderLiveControls() {
    const live = store.engine?.live_effect;
    const sig = `${live ? `${live.name}|${JSON.stringify(live.target || {})}` : "off"}|${draft ? (draft.id || "draft") : "none"}`;
    if (sig === lastLiveSig && liveHost.childElementCount) return;
    lastLiveSig = sig;
    const body = h("div", { class: "stack" });
    body.appendChild(
      h("div", { class: "row gap-sm wrap align-center" },
        h("span", { class: "panel-title", text: "Live outputs" }),
        live ? badge("live", "live") : badge("preview only", "violet"),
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
      body.appendChild(h("p", { class: "muted small", text: `Playing “${live.name}” live on ${liveTargetLabel(live.target)}${live.fixture_count ? ` (${live.fixture_count} fixture${live.fixture_count === 1 ? "" : "s"})` : ""}.` }));
    }
    body.appendChild(
      h("div", { class: "row gap-sm wrap align-center" },
        h("span", { class: "muted small", text: "Target" }),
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

  function markDirty() {
    dirty = true;
    saveBtn.replaceChildren(icon("save", 16), h("span", { text: isNew ? "Create effect" : "Save effect" }));
    saveBtn.classList.add("has-changes");
  }

  function buildList() {
    mount(listBox);
    const effects = store.entities.effects;
    if (effects.length === 0) {
      listBox.appendChild(h("p", { class: "muted small pad", text: "No effects yet." }));
      return;
    }
    for (const e of effects) {
      const row = h(
        "button",
        {
          class: `effect-item ${selectedId === e.id && !isNew ? "active" : ""}`,
          onClick: () => selectEffect(e.id),
        },
        h("span", { class: "effect-item-icon" }, icon("effects", 16)),
        h(
          "span",
          { class: "effect-item-main" },
          h("span", { class: "effect-item-name", text: e.name }),
          h("span", { class: "muted small", text: `${(e.layers || []).length} layer${(e.layers || []).length === 1 ? "" : "s"} · ${e.coordinate_mode} · ${e.loop_duration}s` }),
        ),
        h("span", { class: "effect-item-swatch", style: { background: `linear-gradient(135deg, hsl(${(e.name.charCodeAt(0) * 37) % 360} 70% 55%), hsl(${(e.name.charCodeAt(0) * 37 + 90) % 360} 70% 45%))` } }),
      );
      listBox.appendChild(row);
    }
  }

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
      draft = clone(saved);
      dirty = false;
      saveBtn.classList.remove("has-changes");
      saveBtn.replaceChildren(icon("save", 16), h("span", { text: "Save effect" }));
      await store.refreshKind("effects");
      buildList();
      toast(`Saved “${saved.name}”`, "success");
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  async function duplicateEffect() {
    if (!draft) return;
    try {
      const payload = clone(draft);
      delete payload.id;
      payload.name = `${draft.name} copy`;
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

  function renderParamControl(spec: any, layer: any): HTMLElement {
    const name = spec.name;
    const val = layer.params[name] ?? spec.default;
    const set = (v: any) => {
      layer.params[name] = v;
      markDirty();
    };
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
    const currentStops = layer.palette || paletteStops(gen.palette_default);
    const name = inferPaletteName(layer, gen);
    const opts = (store.catalog?.palettes || []).map((p: any) => ({ value: p.id, label: p.name }));
    opts.push({ value: "__custom", label: "Custom palette…" });
    const sel = selectEl(opts, name, (v) => {
      if (v === "__custom") layer.palette = clone(currentStops);
      else layer.palette = paletteStops(v);
      markDirty();
      buildEditor();
    });
    const grad = h("div", { class: "palette-bar", style: { background: paletteGradient(currentStops) } });
    const wrap = h("div", { class: "palette-control" }, labeled("Palette", sel), grad);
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
              grad.style.background = paletteGradient(stops);
            }, { compact: true }),
            numberInput(stop.pos, { min: 0, max: 1, step: 0.01, onInput: (v) => {
              stop.pos = Math.min(1, Math.max(0, v));
              markDirty();
              grad.style.background = paletteGradient(stops);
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
    const header = h(
      "div",
      { class: "layer-head" },
      h("span", { class: "layer-index", text: String(idx + 1) }),
      h("span", { class: "layer-type", text: gen?.label || layer.type }),
      h("span", { class: "muted small", text: gen?.description || "" }),
      h(
        "div",
        { class: "layer-tools" },
        checkbox(layer.enabled !== false, (v) => {
          layer.enabled = v;
          markDirty();
        }),
        iconBtn("arrowUp", "Move layer up", () => {
          if (idx === 0) return;
          const arr = draft.layers;
          [arr[idx - 1], arr[idx]] = [arr[idx], arr[idx - 1]];
          markDirty();
          buildEditor();
        }),
        iconBtn("arrowDown", "Move layer down", () => {
          if (idx === draft.layers.length - 1) return;
          const arr = draft.layers;
          [arr[idx + 1], arr[idx]] = [arr[idx], arr[idx + 1]];
          markDirty();
          buildEditor();
        }),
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
    const layerCard = h("div", { class: `layer-card ${layer.enabled === false ? "disabled" : ""}` }, header);

    const paramsGrid = h("div", { class: "params-grid" });
    paramsGrid.appendChild(
      labeled(
        "Generator",
        selectEl(
          (store.catalog?.generators || []).map((g: any) => ({ value: g.type, label: g.label })),
          layer.type,
          (v) => {
            const replacement = defaultLayer(v);
            replacement.blend_mode = layer.blend_mode;
            replacement.opacity = layer.opacity;
            replacement.enabled = layer.enabled;
            draft.layers[idx] = replacement;
            markDirty();
            buildEditor();
          },
        ),
      ),
    );
    for (const spec of gen?.params || []) {
      paramsGrid.appendChild(renderParamControl(spec, layer));
    }
    layerCard.appendChild(paramsGrid);

    const paletteCtrl = renderPaletteControl(layer, gen);
    if (paletteCtrl) layerCard.appendChild(paletteCtrl);

    const blendRow = h(
      "div",
      { class: "blend-row" },
      labeled("Blend mode", selectEl(store.catalog?.blend_modes || [], layer.blend_mode || "normal", (v) => {
        layer.blend_mode = v;
        markDirty();
      })),
      labeled("Opacity", slider(Number(layer.opacity ?? 1), 0, 1, 0.01, (v) => {
        layer.opacity = v;
        markDirty();
      })),
    );
    layerCard.appendChild(blendRow);

    const kf = renderKeyframes(layer, gen);
    if (kf) layerCard.appendChild(kf);
    return layerCard;
  }

  function buildEditor() {
    mount(editorBox);
    mount(previewErr);
    if (!draft) {
      editorBox.appendChild(
        h(
          "div",
          { class: "empty" },
          h("div", { class: "empty-orb" }),
          h("h3", { text: "Select or create an effect" }),
          h("p", { class: "muted", text: "Effects are reusable; the same definition can target different groups, rooms or fixtures." }),
          btn("New effect", { icon: "plus", variant: "primary", onClick: () => newEffect() }),
        ),
      );
      return;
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

    const layersWrap = h("div", { class: "layers" });
    draft.layers.forEach((layer: any, idx: number) => layersWrap.appendChild(layerCard(layer, idx)));
    editorBox.appendChild(layersWrap);

    const addRow = h("div", { class: "layer-add-row" });
    const newLayerSel = selectEl(
      (store.catalog?.generators || []).map((g: any) => ({ value: g.type, label: g.label })),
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
    addRow.appendChild(
      h("span", { class: "muted small", text: "Layers composite bottom-to-top in linear light." }),
    );
    editorBox.appendChild(addRow);

    const footer = h(
      "div",
      { class: "editor-foot" },
      !isNew && draft.id ? btn("Duplicate", { icon: "copy", variant: "ghost", small: true, onClick: duplicateEffect }) : null,
      !isNew && draft.id ? btn("Delete", { icon: "trash", variant: "danger", small: true, onClick: deleteEffect }) : null,
      h("span", { class: "grow" }),
      dirty ? badge(isNew ? "unsaved new effect" : "unsaved changes", "warn") : badge("saved", "ok"),
      btn(isNew ? "Create effect" : "Save effect", { icon: "save", variant: "primary", onClick: () => save() }),
    );
    editorBox.appendChild(footer);
    saveBtn.replaceChildren(icon("save", 16), h("span", { text: isNew ? "Create effect" : "Save effect" }));
    saveBtn.classList.toggle("has-changes", dirty);
  }

  // ------------------------------------------------------------------ preview

  function updatePreviewDom() {
    mount(previewBox);
    previewMeta.textContent = `t = ${previewT.toFixed(2)} s · ${previewPlaying ? "playing" : "paused"}`;
    if (previewError) {
      mount(previewErr, errorBox(previewError));
    } else {
      mount(previewErr);
    }
    if (!previewData) {
      previewBox.appendChild(h("p", { class: "muted small", text: draft ? "Rendering preview…" : "Create or select an effect to preview it." }));
      return;
    }
    const fixtures = previewData.fixtures || {};
    const pixels = previewData.pixels || {};
    const ids = Object.keys(fixtures);
    if (ids.length === 0) {
      previewBox.appendChild(h("p", { class: "muted small", text: "No fixtures matched the preview target. Add fixtures and placements, or choose another group." }));
      return;
    }
    for (const fid of ids) {
      const fix = store.byId("fixtures", fid);
      const rgb = fixtures[fid];
      previewBox.appendChild(
        h(
          "div",
          { class: "preview-fixture" },
          h("div", { class: "preview-fixture-head" }, h("span", { class: "swatch", style: { width: "20px", height: "20px", background: rgbCss(rgb) } }), h("span", { class: "preview-fixture-name", text: fix?.name || fid }), h("span", { class: "muted small mono", text: rgb ? `rgb(${rgb.join(" ")})` : "" })),
          pixelBar(pixels[fid]),
        ),
      );
    }
  }

  async function previewTick() {
    if (disposed) return;
    const now = performance.now();
    const dt = Math.min(0.2, (now - lastTick) / 1000);
    lastTick = now;
    if (previewPlaying && draft) previewT += dt;
    if (draft && !previewBusy) {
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
      }
    }
    if (!disposed) {
      updatePreviewDom();
      window.setTimeout(previewTick, 140);
    }
  }

  function exportCurrent() {
    exportEffect();
  }
  void exportCurrent;

  const unsub = store.subscribe((what) => {
    if (what === "all") {
      fillGroupSelect();
      fillLiveTargets();
      buildList();
      renderLiveControls();
    } else if (what === "effects") {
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

  buildList();
  if (store.entities.effects.length > 0) selectEffect(store.entities.effects[0].id);
  else buildEditor();
  previewTick();

  return () => {
    disposed = true;
    unsub();
    unsubEngine();
  };
}
