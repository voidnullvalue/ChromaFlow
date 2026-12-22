import { api } from "../api";
import { clone, h, mount } from "../dom";
import { sceneGradient } from "../fxmeta";
import { icon } from "../icons";
import { errorMessage, store } from "../store";
import {
  badge,
  btn,
  confirmDialog,
  errorBox,
  fixtureGridArt,
  iconBtn,
  labeled,
  numberInput,
  rgbCss,
  sectionHead,
  selectEl,
  slider,
  textInput,
  toast,
} from "../ui";

function pixelBar(pixels: Array<[number, number, number]> | undefined, maxSegments = 100): HTMLElement {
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

function layerParams(effect: any, layerIdx: number): any[] {
  if (!effect || !effect.layers?.[layerIdx]) return [];
  const gen = store.catalog?.generators?.find((g: any) => g.type === effect.layers[layerIdx].type);
  return (gen?.params || []).filter((p: any) => p.type !== "vec3" && p.type !== "palette");
}

function parseOverrideValue(paramSpec: any, raw: string): any {
  if (paramSpec?.type === "bool") return raw === "true" || raw === "on" || raw === "1";
  if (paramSpec?.type === "number" || paramSpec?.type === "int") {
    const n = Number(raw);
    return Number.isFinite(n) ? n : raw;
  }
  return raw;
}

export function renderScenes(root: HTMLElement): () => void {
  let disposed = false;
  let selectedId: string | null = null;
  let draft: any = null;
  let isNew = false;
  let dirty = false;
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
  const previewErr = h("div");
  const saveBtn = btn("Save scene", { icon: "save", variant: "primary", onClick: () => save() });
  const activateBtn = btn("Activate", { icon: "play", variant: "soft", onClick: () => saveAndActivate() });
  const previewToggle = iconBtn("pause", "Pause preview", () => {
    previewPlaying = !previewPlaying;
    previewToggle.replaceChildren(icon(previewPlaying ? "pause" : "play", 15));
  });

  const layout = h(
    "div",
    { class: "view scenes-view" },
    sectionHead(
      "Scenes",
      "Assign reusable effects to groups with deterministic priority, brightness and scene transitions. Preview is packet-free.",
      h("div", { class: "row gap wrap" }, btn("New scene", { icon: "plus", variant: "soft", onClick: () => newScene() }), activateBtn, saveBtn),
    ),
    h(
      "div",
      { class: "effects-layout" },
      h("aside", { class: "effect-side card" }, h("div", { class: "panel-title", text: "Scenes" }), listBox),
      h("section", { class: "effect-editor card" }, editorBox),
      h(
        "aside",
        { class: "effect-preview card" },
        h("div", { class: "preview-head" }, h("div", { class: "panel-title", text: "Scene preview" }), badge("preview only", "violet")),
        h("div", { class: "row gap-sm align-center" }, previewToggle, h("span", { class: "muted small", text: "No UDP packets are sent by preview." })),
        previewMeta,
        previewErr,
        previewBox,
      ),
    ),
  );
  mount(root, layout);

  function markDirty() {
    dirty = true;
    saveBtn.classList.add("has-changes");
    refreshHeaderButtons();
  }
  function refreshHeaderButtons() {
    if (!draft) return;
    const active = !isNew && store.engine?.active_scene_id === draft.id;
    activateBtn.replaceChildren(icon(active ? "refresh" : "play", 16), h("span", { text: active ? "Restart" : "Activate" }));
    saveBtn.replaceChildren(icon("save", 16), h("span", { text: isNew ? "Create scene" : "Save scene" }));
    saveBtn.classList.toggle("has-changes", dirty);
  }

  function buildList() {
    mount(listBox);
    if (store.entities.scenes.length === 0) {
      listBox.appendChild(h("div", { class: "lib-empty" }, fixtureGridArt(8, 4), h("strong", { text: "No scenes yet" }), h("span", { class: "muted small", text: "Create a scene to group effects into a look." })));
      return;
    }
    for (const sc of store.entities.scenes) {
      const active = store.engine?.active_scene_id === sc.id;
      listBox.appendChild(
        h(
          "button",
          { class: `effect-item ${selectedId === sc.id && !isNew ? "active" : ""}`, onClick: () => selectScene(sc.id) },
          h("span", { class: "effect-item-icon" }, icon(active ? "play" : "scenes", 16)),
          h(
            "span",
            { class: "effect-item-main" },
            h("span", { class: "effect-item-name", text: sc.name }),
            h("span", { class: "muted small effect-item-meta", text: `${(sc.assignments || []).length} assignment${(sc.assignments || []).length === 1 ? "" : "s"} · ${sc.transition?.type || "none"}` }),
            h("span", { class: "effect-strip", style: { background: sceneGradient(sc) } }),
          ),
          active ? h("span", { class: "pulse-dot live" }) : null,
        ),
      );
    }
  }

  function selectScene(id: string) {
    const sc = store.byId("scenes", id);
    if (!sc) return;
    selectedId = id;
    isNew = false;
    draft = clone(sc);
    dirty = false;
    previewT = 0;
    previewData = null;
    previewError = "";
    buildList();
    buildEditor();
    refreshHeaderButtons();
  }

  function newScene() {
    selectedId = null;
    isNew = true;
    const firstGroup = store.entities.groups[0];
    const firstEffect = store.entities.effects[0];
    draft = {
      name: "New Scene",
      master_brightness: 1.0,
      transition: { type: "crossfade", duration: 0.8 },
      assignments: firstGroup && firstEffect ? [{ group_id: firstGroup.id, effect_id: firstEffect.id, priority: 0, brightness: 1.0, overrides: {} }] : [],
    };
    dirty = true;
    previewT = 0;
    previewData = null;
    previewError = "";
    buildList();
    buildEditor();
    refreshHeaderButtons();
  }

  async function save(): Promise<any | null> {
    if (!draft) return null;
    try {
      let saved: any;
      if (isNew || !draft.id) {
        const payload = clone(draft);
        delete payload.id;
        saved = await api("/scenes", { body: payload });
        isNew = false;
      } else {
        saved = await api(`/scenes/${draft.id}`, { method: "PUT", body: clone(draft) });
      }
      draft = clone(saved);
      selectedId = saved.id;
      dirty = false;
      await store.refreshKind("scenes");
      buildList();
      buildEditor();
      refreshHeaderButtons();
      toast(`Saved “${saved.name}”`, "success");
      return saved;
    } catch (e) {
      toast(errorMessage(e), "error");
      return null;
    }
  }

  async function saveAndActivate() {
    const saved = await save();
    if (!saved) return;
    try {
      store.engine = await api("/engine/scene", { body: { scene_id: saved.id } });
      store.notifyEngine();
      toast(`Activated “${saved.name}”`, "success");
      refreshHeaderButtons();
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  async function duplicateScene() {
    if (!draft) return;
    try {
      const payload = clone(draft);
      delete payload.id;
      payload.name = `${draft.name} copy`;
      const saved = await api("/scenes", { body: payload });
      await store.refreshKind("scenes");
      selectScene(saved.id);
      toast(`Duplicated as “${saved.name}”`, "success");
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  async function deleteScene() {
    if (!draft || isNew) return;
    if (!(await confirmDialog("Delete scene?", `Delete “${draft.name}”? Playlists and schedules referencing it must be updated first.`, "Delete", true))) return;
    try {
      await api(`/scenes/${draft.id}`, { method: "DELETE" });
      await store.refreshKind("scenes");
      selectedId = null;
      draft = null;
      const first = store.entities.scenes[0];
      if (first) selectScene(first.id);
      else buildEditor();
      buildList();
      toast("Scene deleted", "success");
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  function assignmentCard(a: any, idx: number): HTMLElement {
    const effect = store.byId("effects", a.effect_id);
    const overrides: Record<string, Record<string, any>> = a.overrides || (a.overrides = {});
    const card = h("div", { class: "assignment-card" });
    const head = h(
      "div",
      { class: "assignment-head" },
      h("span", { class: "layer-index", text: String(idx + 1) }),
      h("span", { class: "assignment-title", text: `${store.byId("groups", a.group_id)?.name || a.group_id} ← ${effect?.name || a.effect_id}` }),
      h("div", { class: "layer-tools" },
        iconBtn("arrowUp", "Move assignment up", () => {
          if (idx === 0) return;
          const arr = draft.assignments;
          [arr[idx - 1], arr[idx]] = [arr[idx], arr[idx - 1]];
          markDirty();
          buildEditor();
        }),
        iconBtn("arrowDown", "Move assignment down", () => {
          if (idx === draft.assignments.length - 1) return;
          const arr = draft.assignments;
          [arr[idx + 1], arr[idx]] = [arr[idx], arr[idx + 1]];
          markDirty();
          buildEditor();
        }),
        iconBtn("trash", "Remove assignment", () => {
          draft.assignments.splice(idx, 1);
          markDirty();
          buildEditor();
        }),
      ),
    );
    card.appendChild(head);

    const grid = h("div", { class: "form-grid" });
    grid.appendChild(
      labeled(
        "Group",
        selectEl(store.entities.groups.map((g) => ({ value: g.id, label: `${g.name} (${(g.members || []).length} fixtures)` })), a.group_id, (v) => {
          a.group_id = v;
          markDirty();
        }),
      ),
    );
    grid.appendChild(
      labeled(
        "Effect",
        selectEl(store.entities.effects.map((e) => ({ value: e.id, label: e.name })), a.effect_id, (v) => {
          a.effect_id = v;
          a.overrides = {};
          markDirty();
          buildEditor();
        }),
      ),
    );
    grid.appendChild(
      labeled(
        "Priority",
        numberInput(a.priority ?? 0, { min: -100, max: 100, step: 1, onInput: (v) => {
          a.priority = Math.round(v);
          markDirty();
        } }),
        "Higher priority is applied later and replaces overlapping pixels. Ties keep list order.",
      ),
    );
    grid.appendChild(
      labeled(
        "Brightness",
        slider(Number(a.brightness ?? 1), 0, 1, 0.01, (v) => {
          a.brightness = v;
          markDirty();
        }),
      ),
    );
    card.appendChild(grid);

    // Overrides editor
    const ovBox = h("div", { class: "overrides" });
    ovBox.appendChild(h("div", { class: "ov-head" }, h("span", { class: "field-label", text: "Parameter overrides" }), h("span", { class: "muted small", text: "Overrides specific layer params for this assignment only." })));
    const layerCount = effect?.layers?.length || 0;
    if (layerCount === 0) {
      ovBox.appendChild(h("p", { class: "muted small", text: "Choose an effect to add overrides." }));
    }
    for (const [layerKey, params] of Object.entries(overrides)) {
      for (const [pname, pval] of Object.entries(params || {})) {
        const layerIdx = Number(layerKey);
        const specs = layerParams(effect, layerIdx);
        const currentSpec = specs.find((s: any) => s.name === pname);
        const row = h("div", { class: "ov-row" });
        row.appendChild(
          selectEl(
            Array.from({ length: layerCount }, (_, i) => ({
              value: String(i),
              label: `Layer ${i + 1}: ${store.catalog?.generators?.find((g: any) => g.type === effect?.layers?.[i]?.type)?.label || effect?.layers?.[i]?.type || "?"}`,
            })),
            String(layerIdx),
            (v) => {
              const newIdx = Number(v);
              const newSpecs = layerParams(effect, newIdx);
              const first = newSpecs[0];
              if (!first) return;
              delete overrides[layerKey][pname];
              if (Object.keys(overrides[layerKey]).length === 0) delete overrides[layerKey];
              if (!overrides[String(newIdx)]) overrides[String(newIdx)] = {};
              overrides[String(newIdx)][first.name] = first.default;
              markDirty();
              buildEditor();
            },
          ),
        );
        row.appendChild(
          selectEl(
            specs.map((s: any) => ({ value: s.name, label: s.label })),
            pname,
            (v) => {
              const spec = specs.find((s: any) => s.name === v);
              const layerObj = overrides[layerKey];
              delete layerObj[pname];
              if (!overrides[layerKey] || Object.keys(overrides[layerKey]).length === 0) delete overrides[layerKey];
              if (!overrides[String(layerIdx)]) overrides[String(layerIdx)] = {};
              overrides[String(layerIdx)][v] = spec?.default ?? "";
              markDirty();
              buildEditor();
            },
          ),
        );
        const valInput = textInput(String(pval), {
          mono: true,
          onChange: (v) => {
            overrides[layerKey][pname] = parseOverrideValue(currentSpec, v);
            markDirty();
          },
        });
        valInput.placeholder = currentSpec ? `${currentSpec.type} · default ${JSON.stringify(currentSpec.default)}` : "value";
        row.appendChild(valInput);
        row.appendChild(
          iconBtn("x", "Remove override", () => {
            delete overrides[layerKey][pname];
            if (Object.keys(overrides[layerKey]).length === 0) delete overrides[layerKey];
            markDirty();
            buildEditor();
          }),
        );
        ovBox.appendChild(row);
      }
    }
    if (layerCount > 0) {
      ovBox.appendChild(
        btn("Add override", {
          icon: "plus",
          small: true,
          variant: "ghost",
          onClick: () => {
            const layerIdx = 0;
            const specs = layerParams(effect, layerIdx);
            if (!specs.length) {
              toast("This effect has no override-capable parameters", "error");
              return;
            }
            const key = String(layerIdx);
            overrides[key] = overrides[key] || {};
            const free = specs.find((s: any) => !(s.name in overrides[key])) || specs[0];
            overrides[key][free.name] = free.default;
            markDirty();
            buildEditor();
          },
        }),
      );
    }
    card.appendChild(ovBox);
    return card;
  }

  function buildEditor() {
    mount(editorBox);
    if (!draft) {
      editorBox.appendChild(
        h("div", { class: "empty" }, h("div", { class: "empty-orb" }), h("h3", { text: "Select or create a scene" }), h("p", { class: "muted", text: "Scenes combine reusable effects and groups into activatable looks with transitions." }), btn("New scene", { icon: "plus", variant: "primary", onClick: () => newScene() })),
      );
      return;
    }
    const meta = h("div", { class: "form-grid" });
    meta.appendChild(labeled("Scene name", textInput(draft.name, { onInput: (v) => {
      draft.name = v;
      markDirty();
    } }), undefined, "span-2"));
    meta.appendChild(
      labeled(
        "Scene master brightness",
        slider(Number(draft.master_brightness ?? 1), 0, 1, 0.01, (v) => {
          draft.master_brightness = v;
          markDirty();
        }),
      ),
    );
    const transition = draft.transition || (draft.transition = { type: "none", duration: 0.5 });
    meta.appendChild(
      labeled(
        "Transition",
        selectEl(store.catalog?.transitions || [], transition.type || "none", (v) => {
          transition.type = v;
          markDirty();
        }),
      ),
    );
    meta.appendChild(
      labeled(
        "Transition duration (s)",
        numberInput(transition.duration ?? 0.5, { min: 0, max: 60, step: 0.1, onInput: (v) => {
          transition.duration = Math.max(0, v);
          markDirty();
        } }),
      ),
    );
    editorBox.appendChild(meta);

    const active = !isNew && store.engine?.active_scene_id === draft.id;
    editorBox.appendChild(
      h(
        "div",
        { class: "scene-status-row" },
        active ? badge(store.engine?.paused ? "paused" : "currently active", "live") : badge("not active", "neutral"),
        h("span", { class: "muted small", text: "Activating applies the scene immediately; transitions apply on activation and playlist switches." }),
      ),
    );

    const assignWrap = h("div", { class: "layers" });
    (draft.assignments || []).forEach((a: any, i: number) => assignWrap.appendChild(assignmentCard(a, i)));
    if (!draft.assignments || draft.assignments.length === 0) {
      assignWrap.appendChild(h("p", { class: "muted pad", text: "No assignments yet." }));
    }
    editorBox.appendChild(assignWrap);

    const canAdd = store.entities.groups.length > 0 && store.entities.effects.length > 0;
    editorBox.appendChild(
      h(
        "div",
        { class: "layer-add-row" },
        btn("Add assignment", {
          icon: "plus",
          variant: "soft",
          disabled: !canAdd,
          onClick: () => {
            draft.assignments = draft.assignments || [];
            draft.assignments.push({
              group_id: store.entities.groups[0].id,
              effect_id: store.entities.effects[0].id,
              priority: 0,
              brightness: 1.0,
              overrides: {},
            });
            markDirty();
            buildEditor();
          },
        }),
        !canAdd ? h("span", { class: "muted small", text: "Create at least one group and one effect first." }) : h("span", { class: "muted small", text: "Overlapping groups resolve by priority (higher replaces), then list order." }),
      ),
    );

    editorBox.appendChild(
      h(
        "div",
        { class: "editor-foot" },
        !isNew && draft.id ? btn("Duplicate", { icon: "copy", variant: "ghost", small: true, onClick: duplicateScene }) : null,
        !isNew && draft.id ? btn("Delete", { icon: "trash", variant: "danger", small: true, onClick: deleteScene }) : null,
        h("span", { class: "grow" }),
        dirty ? badge(isNew ? "unsaved new scene" : "unsaved changes", "warn") : badge("saved", "ok"),
        btn(isNew ? "Create scene" : "Save scene", { icon: "save", variant: "primary", onClick: () => save() }),
      ),
    );
    refreshHeaderButtons();
  }

  function updatePreviewDom() {
    mount(previewBox);
    mount(previewErr);
    previewMeta.textContent = draft ? `t = ${previewT.toFixed(2)} s · ${previewPlaying ? "playing" : "paused"}` : "";
    if (previewError) mount(previewErr, errorBox(previewError));
    if (!previewData) {
      previewBox.appendChild(h("p", { class: "muted small", text: draft ? "Rendering preview…" : "Select a scene to preview." }));
      return;
    }
    const fixtures = previewData.fixtures || {};
    const pixels = previewData.pixels || {};
    const ids = Object.keys(fixtures);
    if (ids.length === 0) {
      previewBox.appendChild(h("p", { class: "muted small", text: "No fixtures targeted. Add an assignment to see output." }));
      return;
    }
    for (const fid of ids) {
      const fix = store.byId("fixtures", fid);
      const rgb = fixtures[fid];
      previewBox.appendChild(
        h(
          "div",
          { class: "preview-fixture" },
          h("div", { class: "preview-fixture-head" }, h("span", { class: "swatch", style: { width: "20px", height: "20px", background: rgbCss(rgb) } }), h("span", { class: "preview-fixture-name", text: fix?.name || fid }), h("span", { class: "muted small mono", text: `rgb(${rgb.join(" ")})` })),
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
        const body: any = { scene: clone(draft), t: previewT };
        previewData = await api("/preview/render", { body });
        previewError = "";
      } catch (e) {
        previewError = errorMessage(e);
      } finally {
        previewBusy = false;
      }
    }
    if (!disposed) {
      updatePreviewDom();
      window.setTimeout(previewTick, 150);
    }
  }

  const unsub = store.subscribe((what) => {
    if (what === "all") {
      buildList();
      if (!draft && store.entities.scenes.length) selectScene(store.entities.scenes[0].id);
      else refreshHeaderButtons();
    } else if (what === "scenes") {
      buildList();
      if (!draft && store.entities.scenes.length) selectScene(store.entities.scenes[0].id);
    } else if (what === "groups" || what === "effects") {
      if (draft) buildEditor();
    }
  });
  const unsubEngine = store.subscribeEngine(() => {
    buildList();
    if (draft) refreshHeaderButtons();
  });

  buildList();
  if (store.entities.scenes.length > 0) selectScene(store.entities.scenes[0].id);
  else buildEditor();
  previewTick();

  return () => {
    disposed = true;
    unsub();
    unsubEngine();
  };
}
