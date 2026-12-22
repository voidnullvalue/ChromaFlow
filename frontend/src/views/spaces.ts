import { api } from "../api";
import { clone, h, mount, type Child } from "../dom";
import { onIntent } from "../fxmeta";
import { icon } from "../icons";
import { Space3D, type TransformKind } from "../space3d";
import { roomCenter, roomDims, round3, snapToSurfaces, yawToward } from "../spaceGeom";
import { errorMessage, store } from "../store";
import {
  badge,
  btn,
  card,
  checkbox,
  confirmDialog,
  errorBox,
  iconBtn,
  labeled,
  modal,
  numberInput,
  sectionHead,
  selectEl,
  textInput,
  toast,
} from "../ui";

const FIXTURE_COLORS = ["#5eead4", "#a78bfa", "#f472b6", "#fbbf24", "#60a5fa", "#34d399", "#fb7185", "#c084fc"];

const PREFS_KEY = "chromaflow.spaces.editor";

/** Editor-only preferences (never sent to the backend). */
function loadPrefs(): { surfaces: boolean; labels: boolean } {
  try {
    const raw = JSON.parse(localStorage.getItem(PREFS_KEY) || "{}");
    return { surfaces: !!raw.surfaces, labels: raw.labels !== false };
  } catch {
    return { surfaces: false, labels: true };
  }
}

function savePrefs(p: { surfaces: boolean; labels: boolean }): void {
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify(p));
  } catch {
    /* storage unavailable: preference just won't persist */
  }
}

const AXES = ["x", "y", "z"] as const;

function vec3Field(
  values: number[],
  step: number,
  onChange: (i: number, v: number) => void,
  opts: { tags?: string[]; min?: number } = {},
): { el: HTMLElement; inputs: HTMLInputElement[] } {
  const tags = opts.tags || ["X", "Y", "Z"];
  const inputs = [0, 1, 2].map((i) => numberInput(values[i] ?? 0, { step, min: opts.min, onInput: (v) => onChange(i, v) }));
  const el = h(
    "div",
    { class: "vec3-row compact" },
    inputs.map((inp, i) => h("label", { class: `axis-field ax-${AXES[i]}` }, h("span", { class: "axis-tag", text: tags[i] }), inp)),
  );
  return { el, inputs };
}

function setVec(inputs: HTMLInputElement[], v: number[]): void {
  inputs.forEach((inp, i) => (inp.value = String(round3(v[i] ?? 0))));
}

function propSection(title: string, ...children: Child[]): HTMLElement {
  return h("section", { class: "prop-section" }, h("h5", { class: "prop-section-head", text: title }), ...children);
}

function isSingle(fix: any): boolean {
  return ["point-rgb", "point-rgbw"].includes(fix?.profile) || fix?.pixel_count === 1;
}

function defaultGeometry(fix: any): any {
  if (isSingle(fix)) return { type: "point" };
  const n = Number(fix.pixel_count) || 1;
  const root = Math.round(Math.sqrt(n));
  if (root * root === n && n > 1) {
    return { type: "matrix", rows: root, cols: root, width: 1.0, height: 1.0, start_corner: "top-left", order: "row", serpentine: false };
  }
  return { type: "strip", length: Math.max(0.5, Math.min(3, Math.round(n * 0.03 * 20) / 20)) };
}

function openSpaceModal(existing?: any, onSaved?: (space: any) => void): void {
  const isEdit = !!existing;
  const draft: any = existing
    ? clone(existing)
    : { name: "", width: 5.0, height: 3.0, depth: 4.0, origin: [0, 0, 0], yaw: 0, grid_size: 0.25, snap: true, shape: "box", footprint: [] };
  draft.shape = draft.shape || "box";
  draft.footprint = Array.isArray(draft.footprint) ? draft.footprint : [];
  const err = h("div");
  const originInputs = [0, 1, 2].map((i) =>
    numberInput(draft.origin?.[i] ?? 0, { step: 0.1, onInput: (v) => {
      draft.origin = draft.origin || [0, 0, 0];
      draft.origin[i] = v;
    } }),
  );
  const fpText = h("textarea", { class: "input textarea mono", rows: 3 });
  const defaultFootprint = () => [[0, 0], [Number(draft.width) || 5, 0], [Number(draft.width) || 5, Number(draft.depth) || 4], [0, Number(draft.depth) || 4]];
  fpText.value = JSON.stringify(draft.footprint.length ? draft.footprint : []);
  fpText.placeholder = JSON.stringify(defaultFootprint());
  fpText.addEventListener("input", () => {
    try {
      const val = JSON.parse(fpText.value || "[]");
      if (!Array.isArray(val)) throw new Error("footprint must be a list");
      draft.footprint = val;
      fpText.classList.remove("invalid");
    } catch {
      fpText.classList.add("invalid");
    }
  });
  const fpWrap = h(
    "div",
    { class: "field span-2" },
    h("span", { class: "field-label", text: "Room footprint polygon — local [x, z] vertices (m)" }),
    fpText,
    h("span", { class: "field-hint", text: "Custom room shape: at least 3 vertices inside the width/depth bounding box, ordered around the perimeter. Leave empty for the full rectangle; the height extrudes this footprint into a room volume." }),
  );
  const shapeSel = selectEl([
    { value: "box", label: "Rectangular box" },
    { value: "polygon", label: "Custom polygon footprint" },
  ], draft.shape, (v) => {
    draft.shape = v;
    if (v === "polygon" && draft.footprint.length === 0) {
      draft.footprint = defaultFootprint();
      fpText.value = JSON.stringify(draft.footprint);
    }
    fpWrap.style.display = draft.shape === "polygon" ? "" : "none";
  });
  fpWrap.style.display = draft.shape === "polygon" ? "" : "none";
  const body = h(
    "div",
    { class: "stack" },
    h("div", { class: "form-grid" },
      labeled("Space name", textInput(draft.name, { onInput: (v) => (draft.name = v), placeholder: "Living room" }), undefined, "span-2"),
      labeled("Width X (m)", numberInput(draft.width, { min: 0.1, max: 500, step: 0.1, onInput: (v) => (draft.width = v) })),
      labeled("Height Y (m)", numberInput(draft.height, { min: 0.1, max: 500, step: 0.1, onInput: (v) => (draft.height = v) })),
      labeled("Depth Z (m)", numberInput(draft.depth, { min: 0.1, max: 500, step: 0.1, onInput: (v) => (draft.depth = v) })),
      labeled("Yaw (deg, around +Y)", numberInput(draft.yaw, { step: 5, onInput: (v) => (draft.yaw = v) })),
      labeled("World origin X / Y / Z (m)", h("div", { class: "vec3-row" }, originInputs), "Room origin in the installation’s world frame. Multiple rooms share this world coordinate system.", "span-2"),
      labeled("Room geometry", shapeSel, "Rectangular rooms use width × depth. Polygon footprints allow L-shaped/irregular rooms within the bounding box.", "span-2"),
      fpWrap,
      labeled("Grid size (m)", numberInput(draft.grid_size, { min: 0.01, max: 10, step: 0.05, onInput: (v) => (draft.grid_size = v) })),
      labeled("Snap to grid", checkbox(!!draft.snap, (v) => (draft.snap = v), "Gizmo and drag snapping")),
    ),
    h("p", { class: "muted small", text: "Approximate dimensions are sufficient. Coordinates are right-handed meters: +X right, +Y up, +Z front to back. Each room has its own origin and yaw in the shared world frame; create multiple rooms for multi-room installations." }),
    err,
  );
  const submit = async () => {
    try {
      mount(err);
      if (!draft.name.trim()) throw new Error("Space name is required");
      if (draft.shape === "polygon" && (!Array.isArray(draft.footprint) || draft.footprint.length < 3)) {
        throw new Error("A polygon room needs at least 3 footprint vertices [x, z]");
      }
      const outDraft = { ...draft, footprint: draft.shape === "polygon" ? draft.footprint : [] };
      let saved: any;
      if (isEdit) saved = await api(`/spaces/${draft.id}`, { method: "PUT", body: { ...outDraft, id: draft.id } });
      else saved = await api("/spaces", { body: { ...outDraft } });
      await store.refreshKind("spaces");
      toast(isEdit ? "Space updated" : "Space created", "success");
      m.close();
      onSaved?.(saved);
    } catch (e) {
      mount(err, errorBox(e));
    }
  };
  const m = modal({
    title: isEdit ? `Edit space — ${existing.name}` : "New space",
    body,
    wide: true,
    footer: h("div", { class: "modal-actions" }, btn("Cancel", { variant: "ghost", onClick: () => m.close() }), btn(isEdit ? "Save space" : "Create space", { variant: "primary", icon: "check", onClick: submit })),
  });
}

function geometryParamFields(g: any, pixelCount: number): HTMLElement {
  const box = h("div", { class: "form-grid tight" });
  const type = g.type || "strip";
  if (type === "strip") {
    box.appendChild(labeled("Length (m)", numberInput(g.length ?? 1, { min: 0.01, max: 200, step: 0.05, onInput: (v) => (g.length = v) }), undefined, "span-2"));
  } else if (type === "matrix") {
    box.appendChild(labeled("Rows", numberInput(g.rows ?? 4, { min: 1, max: 200, step: 1, onInput: (v) => {
      g.rows = Math.round(v);
      if (pixelCount % g.rows === 0) g.cols = pixelCount / g.rows;
    } })));
    box.appendChild(labeled("Columns", numberInput(g.cols ?? 4, { min: 1, max: 200, step: 1, onInput: (v) => (g.cols = Math.round(v)) }), `rows × cols must equal ${pixelCount}`));
    const planeField = labeled("Width (m)", numberInput(g.width ?? 1, { min: 0.01, max: 200, step: 0.05, onInput: (v) => (g.width = v) }));
    const cylFields = h(
      "div",
      { class: "span-2 form-grid tight", style: { display: (g.shape ?? "plane") === "cylinder" ? "" : "none" } },
      labeled("Radius (m)", numberInput(g.radius ?? 0.5, { min: 0.01, max: 200, step: 0.05, onInput: (v) => (g.radius = v) })),
      labeled("Wrap angle (deg)", numberInput(g.arc ?? 360, { min: 1, max: 360, step: 5, onInput: (v) => (g.arc = v) }), "360 = full cylinder; smaller values wrap a partial arc centered on the front."),
    );
    if ((g.shape ?? "plane") === "cylinder") planeField.style.display = "none";
    box.appendChild(labeled("Matrix shape", selectEl([{ value: "plane", label: "Flat plane" }, { value: "cylinder", label: "Cylinder" }], g.shape ?? "plane", (v) => {
      g.shape = v;
      if (v === "cylinder") {
        if (g.radius === undefined) g.radius = 0.5;
        if (g.arc === undefined) g.arc = 360;
      }
      planeField.style.display = v === "plane" ? "" : "none";
      cylFields.style.display = v === "cylinder" ? "" : "none";
    }), "Cylinder wraps columns around the Y axis; rows run vertically."));
    box.appendChild(planeField);
    box.appendChild(cylFields);
    box.appendChild(labeled("Height (m)", numberInput(g.height ?? 1, { min: 0.01, max: 200, step: 0.05, onInput: (v) => (g.height = v) })));
    box.appendChild(labeled("Start corner", selectEl(["top-left", "top-right", "bottom-left", "bottom-right"].map((v) => ({ value: v, label: v })), g.start_corner ?? "top-left", (v) => (g.start_corner = v))));
    box.appendChild(labeled("Scan order", selectEl([{ value: "row", label: "Row major" }, { value: "column", label: "Column major" }], g.order ?? "row", (v) => (g.order = v))));
    box.appendChild(labeled("Serpentine wiring", checkbox(!!g.serpentine, (v) => (g.serpentine = v), "Alternate direction on each row/column")));
  } else if (type === "ring") {
    box.appendChild(labeled("Radius (m)", numberInput(g.radius ?? 0.5, { min: 0.01, max: 200, step: 0.05, onInput: (v) => (g.radius = v) })));
    box.appendChild(labeled("Axis", selectEl([{ value: "y", label: "Y (horizontal ring)" }, { value: "x", label: "X" }, { value: "z", label: "Z" }], g.axis ?? "y", (v) => (g.axis = v))));
    box.appendChild(labeled("Start angle (deg)", numberInput(g.start_angle ?? 0, { step: 5, onInput: (v) => (g.start_angle = v) })));
    box.appendChild(labeled("Clockwise", checkbox(!!g.clockwise, (v) => (g.clockwise = v), "Reverse winding direction")));
  } else if (type === "sphere") {
    box.appendChild(labeled("Radius (m)", numberInput(g.radius ?? 0.5, { min: 0.01, max: 200, step: 0.05, onInput: (v) => (g.radius = v) }), undefined, "span-2"));
  } else if (type === "point") {
    box.appendChild(h("p", { class: "muted small span-2", text: "One independently controllable emitter. Position and rotation place the fixture; optional projected coverage below sets the sample area." }));
  } else if (type === "polyline") {
    const ta = h("textarea", { class: "input textarea mono", rows: 4, value: JSON.stringify(g.points || [[-0.5, 0, 0], [0.5, 0, 0]]) });
    ta.addEventListener("change", () => {
      try {
        g.points = JSON.parse(ta.value);
        ta.classList.remove("invalid");
      } catch {
        ta.classList.add("invalid");
      }
    });
    box.appendChild(h("div", { class: "field span-2" }, h("span", { class: "field-label", text: "Waypoints JSON [[x,y,z], …]" }), ta, h("span", { class: "field-hint", text: "Uniform arc-length resampling to the fixture’s pixel count, or use per-segment LED counts below." })));
    const countsInput = textInput(Array.isArray(g.counts) ? g.counts.join(", ") : "", { placeholder: "e.g. 36, 64" });
    countsInput.addEventListener("change", () => {
      const raw = countsInput.value.trim();
      if (!raw) {
        delete g.counts;
        countsInput.classList.remove("invalid");
        return;
      }
      const parts = raw.split(/[\s,]+/).filter(Boolean).map(Number);
      if (!parts.length || !parts.every((n) => Number.isInteger(n) && n >= 1)) {
        countsInput.classList.add("invalid");
        return;
      }
      countsInput.classList.remove("invalid");
      g.counts = parts;
    });
    const segCount = Math.max(1, (Array.isArray(g.points) ? g.points.length : 2) - 1);
    box.appendChild(h("div", { class: "field span-2" }, h("span", { class: "field-label", text: "LEDs per segment (comma separated)" }), countsInput, h("span", { class: "field-hint", text: `Optional: ${segCount} segment${segCount === 1 ? "" : "s"}; positive integers summing to ${pixelCount}. Blank = uniform arc-length resampling.` })));
  } else if (type === "points") {
    const placeholder = JSON.stringify(Array.from({ length: Math.min(pixelCount, 3) }, (_, i) => [i * 0.05, 0, 0]));
    const ta = h("textarea", { class: "input textarea mono", rows: 4, placeholder });
    ta.value = JSON.stringify(g.points || []);
    ta.addEventListener("change", () => {
      try {
        g.points = JSON.parse(ta.value);
        ta.classList.remove("invalid");
      } catch {
        ta.classList.add("invalid");
      }
    });
    box.appendChild(h("div", { class: "field span-2" }, h("span", { class: "field-label", text: `Explicit points JSON (exactly ${pixelCount} [x,y,z])` }), ta));
  }
  return box;
}

export function renderSpaces(root: HTMLElement): () => void {
  let disposed = false;
  let currentSpaceId: string | null = null;
  let selectedPlacementId: string | null = null;
  let selectedIds: string[] = [];
  let undoStack: any[] = [];
  let redoStack: any[] = [];
  let historyBusy = false;
  let showAllRooms = true;
  const prefs = loadPrefs();
  let placingFixtureId: string | null = null;
  let gizmoMode: "translate" | "rotate" | "scale" = "translate";
  let previewEffectId: string = "";
  let previewGroupId = "__all__";
  let previewMode: "effect" | "active" = "effect";
  let previewPlaying = true;
  let previewT = 0;
  let previewError = "";
  let previewBusy = false;
  let lastPreviewAt = performance.now();
  let lastPixels: Record<string, number[][]> = {};
  let loadSeq = 0;
  let propDraft: any = null;
  let propErr = h("div");
  let view: Space3D | null = null;
  let timer: number | null = null;

  const sideBox = h("div", { class: "space-side-inner" });
  const propsBox = h("div", { class: "space-props-inner" });
  const toolbar = h("div", { class: "space-toolbar" });
  const previewBar = h("div", { class: "space-preview-bar" });
  const hint = h("div", { class: "space-hint" });
  const previewStatus = h("div", { class: "space-preview-status muted small mono" });
  const viewport = h("div", { class: "space-viewport" }, hint, previewStatus);
  const propsTitle = h("div", { class: "panel-title", text: "Placement properties" });

  function snapshotPlacements(): { placements: any[]; fixtures: any[] } {
    return {
      placements: clone(store.entities.placements || []),
      fixtures: clone(store.entities.fixtures || []),
    };
  }

  function pushHistory(before: { placements: any[]; fixtures: any[] }): void {
    undoStack.push(before);
    if (undoStack.length > 60) undoStack.shift();
    redoStack = [];
  }

  async function applyPlacementSnapshot(snap: { placements?: any[]; fixtures?: any[] } | any[]): Promise<void> {
    // Backward-compatible with array snapshots (placements only).
    const snapPlacements: any[] = Array.isArray(snap) ? snap : (snap.placements || []);
    const snapFixtures: any[] | null = Array.isArray(snap) ? null : (snap.fixtures ?? null);
    // Restore fixtures first (new fixtures must exist before placements reference them).
    if (snapFixtures) {
      const savedFixtureIds = new Set(snapFixtures.map((f) => f.id));
      const curFixtures = new Map((store.entities.fixtures || []).map((f: any) => [f.id, f]));
      for (const f of snapFixtures) {
        const cur = curFixtures.get(f.id);
        if (!cur || JSON.stringify(cur) !== JSON.stringify(f)) {
          await api(`/fixtures/${f.id}`, { method: "PUT", body: { ...f, id: f.id } });
        }
      }
      // Placements saved/updated next, then remove now-unreferenced fixtures.
      const curPlacements = new Map((store.entities.placements || []).map((p: any) => [p.id, p]));
      for (const p of snapPlacements) {
        const cur = curPlacements.get(p.id);
        if (!cur || JSON.stringify(cur) !== JSON.stringify(p)) {
          await api(`/placements/${p.id}`, { method: "PUT", body: { ...p, id: p.id } });
        }
      }
      const savedPlacementIds = new Set(snapPlacements.map((p) => p.id));
      for (const cur of store.entities.placements || []) {
        if (!savedPlacementIds.has(cur.id)) await api(`/placements/${cur.id}`, { method: "DELETE" });
      }
      for (const cur of store.entities.fixtures || []) {
        if (!savedFixtureIds.has(cur.id)) await api(`/fixtures/${cur.id}`, { method: "DELETE" });
      }
      await store.refreshKind("fixtures");
      await store.refreshKind("placements");
    } else {
      const savedIds = new Set(snapPlacements.map((p) => p.id));
      const curPlacements = new Map((store.entities.placements || []).map((p: any) => [p.id, p]));
      for (const p of snapPlacements) {
        const cur = curPlacements.get(p.id);
        if (!cur || JSON.stringify(cur) !== JSON.stringify(p)) {
          await api(`/placements/${p.id}`, { method: "PUT", body: { ...p, id: p.id } });
        }
      }
      for (const cur of store.entities.placements || []) {
        if (!savedIds.has(cur.id)) {
          await api(`/placements/${cur.id}`, { method: "DELETE" });
        }
      }
      await store.refreshKind("placements");
    }
    selectedIds = selectedIds.filter((id) => snapPlacements.some((p) => p.id === id));
    selectedPlacementId = selectedIds.length ? selectedIds[selectedIds.length - 1] : null;
    await loadGeometry(true);
    renderSide();
    renderProps();
    renderToolbar();
  }

  async function undo(): Promise<void> {
    if (historyBusy || undoStack.length === 0) return;
    historyBusy = true;
    try {
      const target = undoStack.pop()!;
      redoStack.push(snapshotPlacements());
      await applyPlacementSnapshot(target);
      toast("Undone", "info", 1100);
    } catch (e) {
      toast(errorMessage(e), "error");
    } finally {
      historyBusy = false;
    }
  }

  async function redo(): Promise<void> {
    if (historyBusy || redoStack.length === 0) return;
    historyBusy = true;
    try {
      const target = redoStack.pop()!;
      undoStack.push(snapshotPlacements());
      await applyPlacementSnapshot(target);
      toast("Redone", "info", 1100);
    } catch (e) {
      toast(errorMessage(e), "error");
    } finally {
      historyBusy = false;
    }
  }

  function selectPlacement(pid: string | null, additive = false): void {
    if (!pid) {
      if (!additive) {
        selectedIds = [];
        selectedPlacementId = null;
      }
    } else if (additive) {
      if (selectedIds.includes(pid)) {
        selectedIds = selectedIds.filter((id) => id !== pid);
        selectedPlacementId = selectedIds.length ? selectedIds[selectedIds.length - 1] : null;
      } else {
        selectedIds = [...selectedIds, pid];
        selectedPlacementId = pid;
      }
    } else {
      if (selectedIds.length === 1 && selectedIds[0] === pid) {
        renderProps();
        return;
      }
      selectedIds = [pid];
      selectedPlacementId = pid;
    }
    view?.setSelection(selectedIds);
    renderSide();
    renderProps();
  }

  function selectMany(ids: string[]): void {
    selectedIds = [...new Set(ids)];
    selectedPlacementId = selectedIds.length ? selectedIds[selectedIds.length - 1] : null;
    view?.setSelection(selectedIds);
    renderSide();
    renderProps();
    renderToolbar();
  }

  function scaleGeometry(g: any, scale: number[]): boolean {
    const [sx, sy, sz] = scale;
    const clampMin = (v: number) => Math.max(0.01, v);
    if (!g) return false;
    if (g.type === "strip") { g.length = Math.max(0.01, Number(g.length || 1) * sx); return true; }
    if (g.type === "matrix") {
      g.width = clampMin(Number(g.width || 1) * sx);
      g.height = clampMin(Number(g.height || 1) * sy);
      return true;
    }
    if (g.type === "ring" || g.type === "sphere") {
      g.radius = clampMin(Number(g.radius || 0.5) * ((sx + sy + sz) / 3));
      return true;
    }
    if (g.type === "polyline" && Array.isArray(g.points)) {
      g.points = g.points.map((p: number[]) => [p[0] * sx, p[1] * sy, p[2] * sz]);
      return true;
    }
    if (g.type === "points" && Array.isArray(g.points)) {
      g.points = g.points.map((p: number[]) => [p[0] * sx, p[1] * sy, p[2] * sz]);
      return true;
    }
    return false;
  }

  async function applyTransformUpdates(updates: Array<{ placementId: string; kind: TransformKind; data: any }>, message?: string): Promise<void> {
    if (!updates.length) return;
    const before = snapshotPlacements();
    const attempted: any[] = [];
    try {
      for (const u of updates) {
        const placement = store.byId("placements", u.placementId);
        if (!placement) continue;
        const payload = clone(placement);
        if (u.kind === "translate" && u.data.position) {
          payload.position = u.data.position;
        } else if (u.kind === "rotate") {
          if (u.data.rotation) payload.rotation = u.data.rotation;
          if (u.data.position) payload.position = u.data.position;
        } else if (u.kind === "scale" && u.data.scale) {
          if (!scaleGeometry(payload.geometry, u.data.scale)) continue;
        } else {
          continue;
        }
        attempted.push({ id: u.placementId, payload });
      }
      if (!attempted.length) {
        if (updates.some((u) => u.kind === "scale")) {
          toast("This geometry type has no scale parameters", "info", 1800);
          await loadGeometry(true);
        }
        return;
      }
      for (const item of attempted) {
        await api(`/placements/${item.id}`, { method: "PUT", body: { ...item.payload, id: item.id } });
      }
      pushHistory(before);
      await store.refreshKind("placements");
      await loadGeometry(true);
      renderProps();
      renderToolbar();
      const kind = updates[0].kind;
      const verb = kind === "translate" ? "Moved" : kind === "rotate" ? "Rotated" : "Scaled";
      toast(message ?? (attempted.length > 1 ? `${verb} ${attempted.length} fixtures` : `${verb} ${store.byId("fixtures", attempted[0].payload.fixture_id)?.name || ""}`), "success", 1300);
    } catch (e) {
      toast(errorMessage(e), "error");
      await loadGeometry(true);
    }
  }

  function findFreePatch(device: any, need: number): number | null {
    if (!device) return null;
    const total = Number(device.pixel_count) || 0;
    const used: Array<[number, number]> = [];
    for (const f of store.entities.fixtures.filter((x: any) => x.device_id === device.id)) {
      used.push([Number(f.start_pixel) || 0, (Number(f.start_pixel) || 0) + (Number(f.pixel_count) || 0)]);
    }
    used.sort((a, b) => a[0] - b[0]);
    let cursor = 0;
    for (const [s, e] of used) {
      if (s - cursor >= need) return cursor;
      cursor = Math.max(cursor, e);
    }
    if (total - cursor >= need) return cursor;
    return null;
  }

  async function duplicateSelected(): Promise<void> {
    if (!selectedIds.length) return;
    const before = snapshotPlacements();
    const createdPlacements: any[] = [];
    const createdFixtureIds: string[] = [];
    try {
      let skippedNoSpace = 0;
      for (const id of selectedIds) {
        const pl = store.byId("placements", id);
        if (!pl) continue;
        const fix = store.byId("fixtures", pl.fixture_id);
        if (!fix) continue;
        const dev = store.byId("devices", fix.device_id);
        const need = Number(fix.pixel_count) || 1;
        // A placement is tied to one fixture; duplicate the logical fixture too,
        // patching it into the first free pixel range on the same device.
        const freeStart = findFreePatch(dev, need);
        if (freeStart === null) {
          skippedNoSpace++;
          continue;
        }
        const newFixBody = clone(fix);
        delete newFixBody.id;
        newFixBody.name = `${fix.name} copy`;
        newFixBody.start_pixel = freeStart;
        const newFix = await api("/fixtures", { body: newFixBody });
        createdFixtureIds.push(newFix.id);
        const newPlBody = clone(pl);
        delete newPlBody.id;
        newPlBody.fixture_id = newFix.id;
        newPlBody.position = [Number(pl.position?.[0] || 0) + 0.25, Number(pl.position?.[1] || 0), Number(pl.position?.[2] || 0)];
        const saved = await api("/placements", { body: newPlBody });
        createdPlacements.push(saved);
      }
      if (!createdPlacements.length) {
        if (skippedNoSpace) toast("No free patch space on the device(s) to duplicate these fixtures", "info", 2800);
        return;
      }
      undoStack.push(before);
      if (undoStack.length > 60) undoStack.shift();
      redoStack = [];
      await store.refreshKind("fixtures");
      await store.refreshKind("placements");
      await loadGeometry(true);
      selectMany(createdPlacements.map((p) => p.id));
      const extra = skippedNoSpace ? ` (${skippedNoSpace} skipped: no free patch space)` : "";
      toast(createdPlacements.length > 1 ? `Duplicated ${createdPlacements.length} fixtures + placements${extra}` : `Placement and fixture duplicated${extra}`, "success", 1800);
    } catch (e) {
      // Best-effort rollback of partially created fixtures/placements.
      for (const p of createdPlacements) {
        try { await api(`/placements/${p.id}`, { method: "DELETE" }); } catch { /* ignore */ }
      }
      for (const fid of createdFixtureIds) {
        try { await api(`/fixtures/${fid}`, { method: "DELETE" }); } catch { /* ignore */ }
      }
      toast(errorMessage(e), "error");
    }
  }

  async function deleteSelected(): Promise<void> {
    if (!selectedIds.length) return;
    const names = selectedIds.map((id) => store.byId("fixtures", store.byId("placements", id)?.fixture_id)?.name || "fixture");
    if (!(await confirmDialog("Remove placements?", `Remove ${names.length > 1 ? `${names.length} placements` : names[0]} from this space? Fixtures stay configured but unplaced.`, "Remove", true))) return;
    const before = snapshotPlacements();
    try {
      for (const id of selectedIds) {
        await api(`/placements/${id}`, { method: "DELETE" });
      }
      undoStack.push(before);
      if (undoStack.length > 60) undoStack.shift();
      redoStack = [];
      await store.refreshKind("placements");
      selectedIds = [];
      selectedPlacementId = null;
      await loadGeometry(true);
      view?.setSelection([]);
      renderSide();
      renderProps();
      renderToolbar();
      toast("Placement(s) removed", "success", 1400);
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  function activeDeviceForPlacement(pid: string): any {
    const pl = store.byId("placements", pid);
    const fix = pl ? store.byId("fixtures", pl.fixture_id) : null;
    return fix ? store.byId("devices", fix.device_id) : null;
  }

  function newSpace(): void {
    openSpaceModal(undefined, (s) => { currentSpaceId = s.id; selectedIds = []; selectedPlacementId = null; reloadAll(); });
  }

  const layout = h(
    "div",
    { class: "view spaces-view" },
    sectionHead(
      "Spaces & spatial mapping",
      "Approximate rooms in meters. Effects sample real world coordinates, so waves roll ceiling → floor or across rooms regardless of wiring.",
      h("div",      { class: "row gap wrap" }, btn("New space", { icon: "plus", variant: "primary", onClick: () => newSpace() })),
    ),
    h(
      "div",
      { class: "spaces-layout" },
      h("aside", { class: "space-side card" }, sideBox),
      h("section", { class: "space-center-card card" }, toolbar, viewport, previewBar),
      h("aside", { class: "space-props card" }, propsTitle, propsBox),
    ),
  );
  mount(root, layout);

  function switchSpace(sid: string): void {
    if (!sid || sid === currentSpaceId) return;
    cancelPlacement();
    currentSpaceId = sid;
    selectedIds = [];
    selectedPlacementId = null;
    propDraft = null;
    previewT = 0;
    view?.setSelection([]);
    renderSide();
    renderProps();
    renderToolbar();
    loadGeometry();
  }

  const viewCallbacks = {
    onSelect: (pid: string | null, additive?: boolean) => {
      selectPlacement(pid, !!additive);
    },
    onSelectSpace: (sid: string) => switchSpace(sid),
    onTransform: async (pid: string, kind: TransformKind, data: any) => {
      await applyTransformUpdates([{ placementId: pid, kind, data }]);
    },
    onTransformMany: async (updates: Array<{ placementId: string; kind: TransformKind; data: any }>) => {
      await applyTransformUpdates(updates);
    },
  };

  try {
    view = new Space3D(viewport, viewCallbacks);
  } catch (e) {
    view = null;
    mount(
      viewport,
      h(
        "div",
        { class: "webgl-fallback" },
        icon("spaces", 36),
        h("h3", { text: "3D viewport unavailable" }),
        h("p", { class: "muted", text: `This browser could not create a WebGL context (${errorMessage(e)}). The spatial list and numeric placement editor still work; open ChromaFlow in a WebGL-capable desktop browser for the interactive 3D editor.` }),
      ),
    );
  }

  view?.setSurfaceSnap(prefs.surfaces);
  view?.setShowLabels(prefs.labels);

  // ------------------------------------------------------------------ rendering helpers

  function currentSpace(): any {
    return store.byId("spaces", currentSpaceId);
  }

  function ensureSpace(): boolean {
    const spaces = store.entities.spaces;
    if (spaces.length === 0) {
      currentSpaceId = null;
      return false;
    }
    if (!currentSpaceId || !spaces.some((s: any) => s.id === currentSpaceId)) {
      currentSpaceId = spaces[0].id;
      selectedIds = [];
      selectedPlacementId = null;
    }
    return true;
  }

  function renderSide() {
    mount(sideBox);
    const spaces = store.entities.spaces;
    sideBox.appendChild(
      h(
        "div",
        { class: "space-list" },
        spaces.map((s: any) =>
          h(
            "div",
            { class: `space-row ${s.id === currentSpaceId ? "active" : ""}` },
            h(
              "button",
              { class: "space-pick", onClick: () => {
                switchSpace(s.id);
              } },
              icon("spaces", 16),
              h("span", { class: "space-pick-main" },              h("span", { class: "chip-primary", text: s.name }), h("span", { class: "muted small mono", text: `${s.width} × ${s.height} × ${s.depth} m${s.shape === "polygon" ? " · polygon" : ""}` })),
            ),
            h("div", { class: "row gap-sm" },
              iconBtn("edit", "Edit space", () => openSpaceModal(s, () => { reloadAll(); })),
              iconBtn("trash", "Delete space", async () => {
                if (!(await confirmDialog("Delete space?", `Delete “${s.name}”? Remove its placements first.`, "Delete", true))) return;
                try {
                  await api(`/spaces/${s.id}`, { method: "DELETE" });
                  await store.refreshKind("spaces");
                  selectedIds = [];
                  selectedPlacementId = null;
                  toast("Space deleted", "success");
                } catch (e) {
                  toast(errorMessage(e), "error");
                }
              }),
            ),
          ),
        ),
      ),
    );

    if (!currentSpaceId) return;
    const space = currentSpace();
    if (!space) return;
    const placementsHere = store.entities.placements.filter((p) => p.space_id === currentSpaceId);
    const placedIds = new Set(store.entities.placements.map((p) => p.fixture_id));
    const unplaced = store.entities.fixtures.filter((f) => !placedIds.has(f.id));

    sideBox.appendChild(h("div", { class: "divider" }));
    const roomDeviceMap = new Map<string, any>();
    for (const pl of placementsHere) {
      const plFix = store.byId("fixtures", pl.fixture_id);
      const plDev = plFix ? store.byId("devices", plFix.device_id) : null;
      if (plDev) roomDeviceMap.set(plDev.id, plDev);
    }
    const roomDevices = [...roomDeviceMap.values()];
    if (roomDevices.length) {
      const onCount = roomDevices.filter((d: any) => d.output_enabled).length;
      const allOn = onCount === roomDevices.length;
      sideBox.appendChild(
        h(
          "div",
          { class: "room-outputs" },
          h("div", { class: "row gap-sm align-center wrap" },
            h("span", { class: "side-heading-inline", text: "Room outputs" }),
            badge(`${onCount}/${roomDevices.length} on`, onCount ? "live" : "muted"),
            btn(allOn ? "Room outputs OFF" : "Room outputs ON", {
              icon: "power",
              small: true,
              variant: allOn ? "ghost" : "primary",
              title: allOn ? "Disable output for all devices with fixtures in this room" : "Enable output for all devices with fixtures in this room",
              onClick: async () => {
                try {
                  await api(`/spaces/${currentSpaceId}/outputs`, { method: "PUT", body: { enabled: !allOn } });
                  await store.refreshKind("devices");
                  await store.refreshEngine();
                  toast(!allOn ? `Room outputs ON (${roomDevices.length} device${roomDevices.length === 1 ? "" : "s"})` : "Room outputs OFF", "success", 2200);
                } catch (e) {
                  toast(errorMessage(e), "error");
                }
              },
            }),
          ),
          h("div", { class: "muted small", text: roomDevices.map((d: any) => `${d.name}: ${d.output_enabled ? "ON" : "OFF"}`).join(" · ") }),
        ),
      );
    }
    sideBox.appendChild(h("div", { class: "side-heading" }, h("span", { text: "Placed in this space" }), badge(String(placementsHere.length), "neutral")));
    if (placementsHere.length === 0) {
      sideBox.appendChild(h("p", { class: "muted small pad-sm", text: "Nothing placed here yet. Place a fixture from the list below." }));
    }
    const allFixtures = store.entities.fixtures;
    for (const pl of placementsHere) {
      const fix = store.byId("fixtures", pl.fixture_id);
      const color = FIXTURE_COLORS[Math.max(0, allFixtures.findIndex((f) => f.id === pl.fixture_id)) % FIXTURE_COLORS.length];
      sideBox.appendChild(
        h(
          "div",
          { class: `placed-row ${selectedIds.includes(pl.id) ? "active" : ""} ${pl.visible === false ? "is-hidden" : ""}` },
          h("button", { class: "placed-pick", onClick: (ev: MouseEvent) => { selectPlacement(pl.id, !!(ev.ctrlKey || ev.metaKey || ev.shiftKey)); } },
            h("span", { class: "fixture-dot", style: { background: color } }),
            h("span", { class: "placed-main" },
              h("span", { class: "chip-primary", text: fix?.name || pl.fixture_id }),
              h("span", { class: "muted small", text: `${pl.geometry?.type || "?"}${pl.coverage ? ` · coverage ${pl.coverage.sampling}` : ""}${pl.visible === false ? " · hidden" : ""}` }),
            ),
          ),
          iconBtn(pl.visible === false ? "eyeOff" : "eye", pl.visible === false ? "Hidden — click to show in the 3D view and preview" : "Visible — click to hide", () => togglePlacementVisible(pl), pl.visible === false ? "vis-off" : "vis-on", 15),
          iconBtn("trash", "Remove placement", async () => {
            if (!(await confirmDialog("Remove placement?", `Remove ${fix?.name || "fixture"} from ${space.name}? Its fixture stays configured but unplaced.`, "Remove", true))) return;
            try {
              await api(`/placements/${pl.id}`, { method: "DELETE" });
              await store.refreshKind("placements");
              selectedIds = selectedIds.filter((id) => id !== pl.id);
              if (selectedPlacementId === pl.id) selectedPlacementId = selectedIds.length ? selectedIds[selectedIds.length - 1] : null;
              view?.setSelection(selectedIds);
              renderSide(); renderProps();
              toast("Placement removed", "success");
            } catch (e) {
              toast(errorMessage(e), "error");
            }
          }),
        ),
      );
    }

    sideBox.appendChild(h("div", { class: "divider" }));
    sideBox.appendChild(h("div", { class: "side-heading" }, h("span", { text: "Unplaced fixtures" }), badge(String(unplaced.length), unplaced.length ? "warn" : "muted")));
    if (store.entities.fixtures.length === 0) {
      sideBox.appendChild(h("p", { class: "muted small pad-sm", text: "No fixtures configured. Add a device and fixtures first." }));
    } else if (unplaced.length === 0) {
      sideBox.appendChild(h("p", { class: "muted small pad-sm", text: "All fixtures are placed in a space." }));
    }
    for (const fix of unplaced) {
      const dev = store.byId("devices", fix.device_id);
      sideBox.appendChild(
        h(
          "div",
          { class: `unplaced-row ${placingFixtureId === fix.id ? "armed" : ""}` },
          h("div", { class: "placed-main" }, h("span", { class: "chip-primary", text: fix.name }), h("span", { class: "muted small", text: `${dev?.name || fix.device_id} · ${fix.pixel_count} px` })),
          h("div", { class: "row gap-sm" },
            placingFixtureId === fix.id
              ? btn("Cancel", { icon: "x", small: true, variant: "danger", title: "Cancel placement (Esc)", onClick: () => cancelPlacement() })
              : btn("Place", { icon: "plus", small: true, variant: "soft", title: "Arm placement, then click the floor in the 3D view", onClick: () => startPlacement(fix) }),
            iconBtn("target", "Place at the room default position without clicking", () => { cancelPlacement(); placeFixture(fix); }, "", 15),
          ),
        ),
      );
    }
  }

  /** Arm click-to-place for a fixture; the next valid floor click creates the placement. */
  function startPlacement(fix: any): void {
    const space = currentSpace();
    if (!space) return;
    if (!view) {
      void placeFixture(fix);
      return;
    }
    // The floor can only be picked from views that look at it.
    if (view.getViewMode() === "front" || view.getViewMode() === "side") view.setViewMode("persp");
    placingFixtureId = fix.id;
    const done = () => {
      placingFixtureId = null;
      renderSide();
      renderToolbar();
    };
    view.setPlaceMode(
      true,
      (pt) => {
        done();
        void placeFixture(fix, pt);
      },
      done,
      `Click the floor to place ${fix.name} · Esc to cancel`,
    );
    renderSide();
    renderToolbar();
  }

  function cancelPlacement(): void {
    if (!placingFixtureId) return;
    placingFixtureId = null;
    view?.setPlaceMode(false);
    renderSide();
    renderToolbar();
  }

  async function placeFixture(fix: any, at?: number[]) {
    const space = currentSpace();
    if (!space) return;
    const single = isSingle(fix);
    const [rw, rh, rd] = roomDims(space);
    const r2 = (v: number) => Math.round(v * 100) / 100;
    let pos: number[];
    let covCenter: number[];
    if (at) {
      // Clicked floor point: single emitters sit near the floor, others float at half room height.
      pos = [r2(at[0]), single ? 0.15 : r2(Math.min(rh, Math.max(0.5, rh / 2))), r2(at[2])];
      covCenter = [pos[0], Math.max(0.2, rh * 0.85), pos[2]];
    } else {
      pos = single ? [r2(rw / 2), 0.15, r2(rd * 0.9)] : [r2(rw / 2), r2(rh / 2), r2(rd / 2)];
      covCenter = [rw / 2, Math.max(0.2, rh * 0.85), rd / 2];
    }
    const payload: any = {
      fixture_id: fix.id,
      space_id: currentSpaceId,
      position: pos,
      rotation: [0, 0, 0],
      geometry: defaultGeometry(fix),
      visible: true,
    };
    if (single) {
      payload.coverage = {
        center: covCenter,
        size: [Math.min(2, rw * 0.4), 0.1, Math.min(2, rd * 0.4)],
        sampling: "center",
      };
    }
    try {
      const before = snapshotPlacements();
      const saved = await api("/placements", { body: payload });
      pushHistory(before);
      await store.refreshKind("placements");
      selectedIds = [saved.id];
      selectedPlacementId = saved.id;
      await loadGeometry();
      view?.setSelection(selectedIds);
      renderSide();
      renderProps();
      renderToolbar();
      toast(`Placed ${fix.name}`, "success", 1800);
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  async function togglePlacementVisible(pl: any): Promise<void> {
    const next = pl.visible === false;
    const before = snapshotPlacements();
    try {
      await api(`/placements/${pl.id}`, { method: "PUT", body: { ...clone(pl), id: pl.id, visible: next } });
      pushHistory(before);
      await store.refreshKind("placements");
      await loadGeometry(true);
      renderSide();
      renderProps();
      renderToolbar();
      toast(`${store.byId("fixtures", pl.fixture_id)?.name || "Placement"} ${next ? "shown" : "hidden"}`, "info", 1300);
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  // ------------------------------------------------------------------ geometry loading

  async function loadGeometry(keepView = false): Promise<void> {
    if (!currentSpaceId) {
      view?.setSelection([]);
      return;
    }
    const seq = ++loadSeq;
    try {
      const data = await api(`/spaces/${currentSpaceId}/geometry`);
      if (disposed || seq !== loadSeq) return;
      const fixtures = store.entities.fixtures;
      for (const p of data.placements || []) {
        const idx = fixtures.findIndex((f: any) => f.id === p.fixture_id);
        p.accent = FIXTURE_COLORS[Math.max(0, idx) % FIXTURE_COLORS.length];
      }
      data.world_spaces = (data.world_spaces || []).map((ws: any) => {
        if (ws.id === currentSpaceId) return { ...ws, current: true };
        return ws;
      });
      view?.setData(data);
      if (view && view.getShowAllRooms() !== showAllRooms) view.setShowAllRooms(showAllRooms);
      const present = new Set((data.placements || []).map((p: any) => p.placement_id));
      selectedIds = selectedIds.filter((id) => present.has(id));
      selectedPlacementId = selectedIds.length ? selectedIds[selectedIds.length - 1] : null;
      view?.setSelection(selectedIds);
      view?.setColors(lastPixels);
      if (!keepView) view?.setViewMode(view.getViewMode());
    } catch (e) {
      if (!disposed) previewError = errorMessage(e);
    }
  }

  function reloadAll() {
    if (!ensureSpace()) {
      renderSide();
      renderProps();
      view?.setSelection([]);
      return;
    }
    renderSide();
    renderProps();
    loadGeometry();
  }

  // ------------------------------------------------------------------ toolbar

  function toggleBtn(label: string, on: boolean, title: string, onClick: () => void): HTMLElement {
    return h(
      "button",
      { class: `seg-btn toggle ${on ? "active" : ""}`, title, "aria-pressed": String(on), onClick },
      h("span", { class: "tg-dot" }),
      h("span", { text: label }),
    );
  }

  function renderToolbar() {
    if (!view) {
      mount(toolbar);
      return;
    }
    mount(toolbar);
    const viewModes: Array<[any, string, string]> = [
      ["persp", "Persp", "maximize"],
      ["top", "Top", "arrowUp"],
      ["front", "Front", "eye"],
      ["side", "Side", "layers"],
    ];
    const viewGroup = h(
      "div",
      { class: "segmented", title: "Camera view" },
      viewModes.map(([mode, label, ic]) =>
        h(
          "button",
          { class: `seg-btn ${view!.getViewMode() === mode ? "active" : ""}`, title: `${label === "Persp" ? "Perspective" : label} view`, onClick: () => {
            if (placingFixtureId && (mode === "front" || mode === "side")) {
              toast("Switch to Perspective or Top view to click-place on the floor", "info", 2200);
              return;
            }
            view?.setViewMode(mode);
            renderToolbar();
          } },
          icon(ic, 14),
          h("span", { text: label }),
        ),
      ),
    );
    const gizmoGroup = h(
      "div",
      { class: "segmented", title: "Gizmo mode (W / E / R)" },
      [
        ["translate", "Move", "move", "W"],
        ["rotate", "Rotate", "rotate", "E"],
        ["scale", "Scale", "sliders", "R"],
      ].map(([mode, label, ic, key]) =>
        h(
          "button",
          { class: `seg-btn ${gizmoMode === mode ? "active" : ""}`, title: `${label} gizmo (${key})`, onClick: () => setGizmo(mode as any) },
          icon(ic, 14),
          h("span", { text: label }),
        ),
      ),
    );
    const historyBtns = h("div", { class: "segmented" },
      h("button", { class: "seg-btn", title: "Undo (Ctrl+Z)", "aria-label": "Undo", disabled: undoStack.length === 0 || historyBusy, onClick: () => undo() }, icon("rotate", 14), h("span", { text: "Undo" })),
      h("button", { class: "seg-btn", title: "Redo (Ctrl+Shift+Z)", "aria-label": "Redo", disabled: redoStack.length === 0 || historyBusy, onClick: () => redo() }, icon("refresh", 14), h("span", { text: "Redo" })),
    );

    // Row 2: place light · toggles · actions
    const unplaced = store.entities.fixtures.filter((f: any) => !store.entities.placements.some((p: any) => p.fixture_id === f.id));
    const placeCtl = placingFixtureId
      ? btn("Cancel placing", { icon: "x", small: true, variant: "danger", title: "Cancel placement (Esc / right-click)", onClick: () => cancelPlacement() })
      : (() => {
        const sel = selectEl(
          [{ value: "", label: unplaced.length ? "+ Place light" : "No unplaced fixtures" }, ...unplaced.map((f: any) => ({ value: f.id, label: f.name }))],
          "",
          (v) => {
            sel.value = "";
            const fix = store.byId("fixtures", v);
            if (fix) startPlacement(fix);
          },
          "place-select",
        );
        sel.disabled = !unplaced.length || !currentSpaceId;
        sel.title = "Place light — pick an unplaced fixture, then click the floor of the 3D view to place it";
        sel.setAttribute("aria-label", "Place light");
        return sel;
      })();
    const toggles = h("div", { class: "segmented" },
      toggleBtn("Snap", !!currentSpace()?.snap, `Snap gizmo moves to the ${currentSpace()?.grid_size ?? 0.25} m grid`, () => {
        const sp = currentSpace();
        if (!sp) return;
        const v = !sp.snap;
        view?.setSnap(v, sp.grid_size);
        api(`/spaces/${sp.id}`, { method: "PUT", body: { ...sp, snap: v } }).then(() => store.refreshKind("spaces")).catch((e) => toast(errorMessage(e), "error"));
      }),
      toggleBtn("Surfaces", prefs.surfaces, "While dragging, snap placements to the floor, ceiling and walls within ~0.2 m", () => {
        prefs.surfaces = !prefs.surfaces;
        view?.setSurfaceSnap(prefs.surfaces);
        savePrefs(prefs);
        renderToolbar();
      }),
      toggleBtn("Labels", prefs.labels, "Show fixture labels in the viewport", () => {
        prefs.labels = !prefs.labels;
        view?.setShowLabels(prefs.labels);
        savePrefs(prefs);
        renderToolbar();
      }),
      toggleBtn("All rooms", showAllRooms, "Show the other rooms of the installation for context", () => {
        showAllRooms = !showAllRooms;
        view?.setShowAllRooms(showAllRooms);
        renderToolbar();
      }),
    );
    const actions = h("div", { class: "row gap-sm" },
      btn("Frame", { icon: "maximize", small: true, variant: "ghost", title: "Frame selection or room (F)", onClick: () => view?.frameSelection() }),
      btn("", { icon: "copy", small: true, variant: "ghost", title: "Duplicate selected placement(s) (Ctrl+D)", disabled: selectedIds.length === 0, onClick: () => duplicateSelected() }),
      btn("", { icon: "trash", small: true, variant: "ghost", title: "Delete selected placement(s) (Del)", disabled: selectedIds.length === 0, onClick: () => deleteSelected() }),
    );
    toolbar.appendChild(h("div", { class: "toolbar-row" }, viewGroup, gizmoGroup, h("span", { class: "grow" }), historyBtns));
    toolbar.appendChild(h("div", { class: "toolbar-row" }, placeCtl, toggles, h("span", { class: "grow" }), actions));
  }

  function setGizmo(mode: "translate" | "rotate" | "scale"): void {
    gizmoMode = mode;
    view?.setGizmoMode(mode);
    renderToolbar();
  }

  function renderPreviewBar() {
    mount(previewBar);
    const effects = store.entities.effects;
    if (!previewEffectId || !effects.some((e: any) => e.id === previewEffectId)) {
      previewEffectId = effects[0]?.id || "";
    }
    const modeSel = selectEl([
      { value: "effect", label: "Effect preview" },
      { value: "active", label: "Active output (read-only)" },
    ], previewMode, (v) => {
      previewMode = v as any;
      store.refreshDiagnostics().catch(() => {});
    });
    const effSel = selectEl(effects.map((e: any) => ({ value: e.id, label: e.name })), previewEffectId, (v) => (previewEffectId = v));
    effSel.disabled = previewMode !== "effect";
    const groupOpts = [{ value: "__all__", label: "All fixtures" }, ...store.entities.groups.map((g: any) => ({ value: g.id, label: g.name }))];
    const grpSel = selectEl(groupOpts, previewGroupId, (v) => (previewGroupId = v));
    grpSel.disabled = previewMode !== "effect";
    const live = store.engine?.live_effect;
    previewBar.append(
      h("span", { class: "preview-tag", title: "Preview (packet-free; never affects outputs)" }, icon("eye", 14)),
      modeSel,
      effSel,
      grpSel,
      btn(previewPlaying ? "Pause" : "Play", {
        icon: previewPlaying ? "pause" : "play",
        small: true,
        variant: "ghost",
        title: "Pause or resume the preview clock (never affects outputs)",
        onClick: () => {
          previewPlaying = !previewPlaying;
          renderPreviewBar();
        },
      }),
      h("span", { class: "grow" }),
      btn(live ? "Switch live" : "Send live", {
        icon: "zap",
        small: true,
        variant: "primary",
        disabled: (previewMode !== "effect" || !previewEffectId || !currentSpaceId),
        title: live
          ? "Replace the running live effect with this effect in this room (no stop needed)"
          : "Play the selected effect live on fixtures placed in this room (auto-enables their device outputs)",
        onClick: async () => {
          try {
            const eff = store.byId("effects", previewEffectId);
            const sp = currentSpace();
            const wasLive = !!store.engine?.live_effect;
            if (!eff || !sp) { toast("Select an effect and a room first", "error"); return; }
            const res = await api("/engine/live-effect", {
              body: { effect: clone(eff), space_id: sp.id, brightness: 1.0, enable_outputs: true },
            });
            store.engine = res;
            store.notifyEngine();
            await store.refreshKind("devices");
            const n = (res.live_enabled_devices || []).length;
            toast(`${wasLive ? `Switched live to ${eff.name}` : `Live ${eff.name}`} on ${sp.name}${n ? ` — enabled ${n} device${n === 1 ? "" : "s"}` : ""}`, "success", 2800);
            renderPreviewBar();
          } catch (e) {
            toast(errorMessage(e), "error", 3400);
          }
        },
      }),
      ...(live ? [btn("Stop live", {
        icon: "stop",
        small: true,
        variant: "danger",
        title: "Stop the running live output",
        onClick: async () => {
          try {
            store.engine = await api("/engine/stop", { method: "POST" });
            store.notifyEngine();
            toast("Live output stopped", "info", 1800);
            renderPreviewBar();
          } catch (e) {
            toast(errorMessage(e), "error", 3400);
          }
        },
      })] : []),
    );
  }

  // ------------------------------------------------------------------ props panel

  const AXIS_NAMES = ["X", "Y", "Z"];

  /** Move every selected placement along one axis to the min / centre / max of the selection. */
  async function alignSelected(axis: 0 | 1 | 2, mode: "min" | "center" | "max"): Promise<void> {
    const pls = selectedIds.map((id) => store.byId("placements", id)).filter(Boolean);
    if (pls.length < 2) return;
    const vals = pls.map((p: any) => Number(p.position?.[axis]) || 0);
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    const target = round3(mode === "min" ? lo : mode === "max" ? hi : (lo + hi) / 2);
    const updates = pls
      .filter((p: any) => Math.abs((Number(p.position?.[axis]) || 0) - target) > 1e-6)
      .map((p: any) => {
        const position = [...(p.position || [0, 0, 0])];
        position[axis] = target;
        return { placementId: p.id, kind: "translate" as TransformKind, data: { position } };
      });
    if (!updates.length) {
      toast(`Already aligned on ${AXIS_NAMES[axis]}`, "info", 1400);
      return;
    }
    await applyTransformUpdates(updates, `Aligned ${updates.length} fixture${updates.length === 1 ? "" : "s"} · ${AXIS_NAMES[axis]} ${mode} = ${target} m`);
  }

  /** Evenly space the selection along one axis, keeping the two extremes fixed. */
  async function distributeSelected(axis: 0 | 1 | 2): Promise<void> {
    const pls = selectedIds.map((id) => store.byId("placements", id)).filter(Boolean);
    if (pls.length < 3) {
      toast("Select at least 3 placements to distribute", "info", 1800);
      return;
    }
    const sorted = [...pls].sort((a: any, b: any) => (Number(a.position?.[axis]) || 0) - (Number(b.position?.[axis]) || 0));
    const lo = Number(sorted[0].position?.[axis]) || 0;
    const hi = Number(sorted[sorted.length - 1].position?.[axis]) || 0;
    const step = (hi - lo) / (sorted.length - 1);
    const updates: Array<{ placementId: string; kind: TransformKind; data: any }> = [];
    sorted.forEach((p: any, i: number) => {
      const target = round3(lo + step * i);
      if (Math.abs((Number(p.position?.[axis]) || 0) - target) <= 1e-6) return;
      const position = [...(p.position || [0, 0, 0])];
      position[axis] = target;
      updates.push({ placementId: p.id, kind: "translate", data: { position } });
    });
    if (!updates.length) {
      toast(`Already evenly distributed along ${AXIS_NAMES[axis]}`, "info", 1400);
      return;
    }
    await applyTransformUpdates(updates, `Distributed ${sorted.length} fixtures evenly along ${AXIS_NAMES[axis]}`);
  }

  function renderAlignPanel(count: number): HTMLElement {
    const modes: Array<["min" | "center" | "max", string]> = [["min", "Min"], ["center", "Center"], ["max", "Max"]];
    const rows = ([0, 1, 2] as const).map((axis) =>
      h(
        "div",
        { class: "align-row" },
        h("span", { class: `align-axis ax-${AXES[axis]}`, text: AXIS_NAMES[axis] }),
        h(
          "div",
          { class: "segmented" },
          modes.map(([mode, label]) =>
            h("button", { class: "seg-btn", title: `Align ${AXIS_NAMES[axis]} to the ${mode === "center" ? "centre" : mode === "min" ? "minimum" : "maximum"} of the selection`, onClick: () => alignSelected(axis, mode) }, label),
          ),
        ),
        btn("Distribute", {
          small: true,
          variant: "soft",
          disabled: count < 3,
          title: count < 3 ? "Needs 3 or more placements" : `Space the placements evenly along ${AXIS_NAMES[axis]}`,
          onClick: () => distributeSelected(axis),
        }),
      ),
    );
    return propSection("Align & distribute", h("div", { class: "align-grid" }, rows), h("p", { class: "field-hint", text: "Uses placement positions in room coordinates. Min/Max are the lowest/highest values on that axis." }));
  }

  function renderProps() {
    mount(propsBox);
    if (selectedIds.length > 1) {
      const sel = selectedIds.map((id) => store.byId("placements", id)).filter(Boolean);
      propsBox.appendChild(
        h(
          "div",
          { class: "stack" },
          h("div", { class: "prop-head" },
            h("div", null,
              h("div", { class: "chip-primary big", text: `${sel.length} placements selected` }),
              h("div", { class: "muted small", text: "Ctrl/Cmd/Shift-click to add or remove; the last selected placement carries the gizmo. Drag to move all selected together." }),
            ),
          ),
          renderAlignPanel(sel.length),
          propSection(
            "Selection",
            h("div", { class: "member-editor" },
              sel.map((pl) => {
                const fix = store.byId("fixtures", pl.fixture_id);
                return h("div", { class: "placed-row" },
                  h("span", { class: "placed-main" }, h("span", { class: "chip-primary", text: fix?.name || pl.fixture_id }), h("span", { class: "muted small mono", text: `(${Number(pl.position?.[0] || 0).toFixed(2)}, ${Number(pl.position?.[1] || 0).toFixed(2)}, ${Number(pl.position?.[2] || 0).toFixed(2)})` })),
                  iconBtn("target", "Focus this placement", () => { selectMany([pl.id]); view?.frameSelection(); }),
                );
              }),
            ),
          ),
          h("div", { class: "prop-actions" },
            btn("Duplicate selected", { icon: "copy", variant: "soft", onClick: () => duplicateSelected() }),
            btn("Frame selection", { icon: "maximize", variant: "ghost", onClick: () => view?.frameSelection() }),
            h("span", { class: "grow" }),
            btn("Remove selected", { icon: "trash", variant: "danger", small: true, onClick: () => deleteSelected() }),
          ),
          h("p", { class: "muted small", text: "Select a single placement to edit numeric position, rotation, geometry and coverage. Ctrl+Z / Ctrl+Shift+Z undo and redo placement edits." }),
        ),
      );
      return;
    }
    const pl = store.byId("placements", selectedPlacementId);
    if (!pl) {
      propDraft = null;
      propsBox.appendChild(
        h(
          "div",
          { class: "props-empty" },
          icon("move", 26),
          h("h4", { text: "Nothing selected" }),
          h("p", { class: "muted small", text: "Click a fixture in the viewport or the placed list to edit its position, rotation and geometry. Use “Place light” in the toolbar to click a new fixture onto the floor." }),
          h("p", { class: "muted small", text: "Approximate projected coverage can be set for single-emitter fixtures (e.g. a water projector)." }),
        ),
      );
      return;
    }
    propDraft = clone(pl);
    const fix = store.byId("fixtures", propDraft.fixture_id);
    const dev = fix ? store.byId("devices", fix.device_id) : null;
    const single = isSingle(fix);
    const space = currentSpace() || { width: 5, height: 3, depth: 4 };
    const [rw, rh, rd] = roomDims(space);
    propDraft.position = propDraft.position || [0, 0, 0];
    propDraft.rotation = propDraft.rotation || [0, 0, 0];
    propDraft.geometry = propDraft.geometry || { type: "strip", length: 1 };
    propErr = h("div");

    const apply = async (message = "Placement saved") => {
      try {
        mount(propErr);
        if (!propDraft.position.every((v: number) => Number.isFinite(v))) throw new Error("Position must be finite numbers");
        if (!propDraft.rotation.every((v: number) => Number.isFinite(v))) throw new Error("Rotation must be finite numbers");
        const before = snapshotPlacements();
        const body = {
          id: pl.id,
          fixture_id: pl.fixture_id,
          space_id: pl.space_id,
          position: propDraft.position,
          rotation: propDraft.rotation,
          geometry: propDraft.geometry,
          coverage: propDraft.coverage || null,
          visible: propDraft.visible !== false,
        };
        await api(`/placements/${pl.id}`, { method: "PUT", body });
        pushHistory(before);
        await store.refreshKind("placements");
        await loadGeometry(true);
        renderSide();
        renderProps();
        renderToolbar();
        toast(message, "success", 1500);
      } catch (e) {
        mount(propErr, errorBox(e));
      }
    };

    propsBox.appendChild(
      h(
        "div",
        { class: "prop-head" },
        h("div", null, h("div", { class: "chip-primary big", text: fix?.name || propDraft.fixture_id }), h("div", { class: "muted small", text: `${dev?.name || fix?.device_id || ""} · ${fix?.pixel_count ?? "?"} px` })),
        h("div", { class: "row gap-sm wrap" }, badge(fix?.profile || "?", "cyan"), single ? badge("single emitter", "violet") : null, fix?.reverse ? badge("reversed wire", "warn") : null, pl.visible === false ? badge("hidden", "warn") : null),
      ),
    );

    // ---- Transform: position, rotation, orientation helpers
    const pos = vec3Field(propDraft.position, 0.05, (i, v) => (propDraft.position[i] = v));
    const rot = vec3Field(propDraft.rotation, 5, (i, v) => (propDraft.rotation[i] = v), { tags: ["X°", "Y°", "Z°"] });
    const setRot = (r: number[], message: string) => {
      propDraft.rotation = r.map(round3);
      setVec(rot.inputs, propDraft.rotation);
      void apply(message);
    };
    const orient = (label: string, ...buttons: Child[]) =>
      h("div", { class: "orient-row" }, h("span", { class: "orient-label", text: label }), h("div", { class: "orient-btns" }, ...buttons));
    const ob = (label: string, title: string, onClick: () => void) => h("button", { class: "mini-btn", type: "button", title, onClick }, label);
    const dirType = propDraft.geometry?.type;
    const upDown = single || dirType === "matrix";
    const transform = propSection(
      "Transform",
      labeled("Position (m)  X · Y · Z", pos.el, `Room is ${rw} × ${rh} × ${rd} m (+X right, +Y up, +Z front→back).`),
      h(
        "div",
        { class: "orient-row" },
        h("span", { class: "orient-label", text: "Surface" }),
        h("div", { class: "orient-btns" },
          ob("Snap to surface", "Move to the nearest room surface: floor, ceiling or wall", () => {
            const res = snapToSurfaces(propDraft.position, space, Infinity);
            propDraft.position = res.position;
            setVec(pos.inputs, res.position);
            void apply(`Snapped to ${res.surfaces[0] || "surface"}`);
          }),
        ),
      ),
      labeled("Rotation (degrees)  X pitch · Y yaw · Z roll", rot.el, "Euler angles Rz·Ry·Rx. A fixture’s local +Z is its facing direction; numeric values are authoritative."),
      orient("Face", 
        ob("Face center", "Set yaw (rotation Y) so the fixture faces the room centre", () => {
          const yaw = yawToward(propDraft.position, roomCenter(space));
          setRot([propDraft.rotation[0], yaw, propDraft.rotation[2]], `Facing room centre (yaw ${yaw}°)`);
        }),
        upDown ? ob("Face up", "Point local +Z straight up (rotation X = −90°)", () => setRot([-90, 0, 0], "Facing up")) : null,
        upDown ? ob("Face down", "Point local +Z straight down (rotation X = +90°)", () => setRot([90, 0, 0], "Facing down")) : null,
      ),
      orient("Yaw",
        ob("+Z 0°", "Face +Z (front → back), yaw 0°", () => setRot([propDraft.rotation[0], 0, propDraft.rotation[2]], "Yaw 0° (+Z)")),
        ob("+X 90°", "Face +X (right), yaw 90°", () => setRot([propDraft.rotation[0], 90, propDraft.rotation[2]], "Yaw 90° (+X)")),
        ob("−Z 180°", "Face −Z (back → front), yaw 180°", () => setRot([propDraft.rotation[0], 180, propDraft.rotation[2]], "Yaw 180° (−Z)")),
        ob("−X 270°", "Face −X (left), yaw 270°", () => setRot([propDraft.rotation[0], 270, propDraft.rotation[2]], "Yaw 270° (−X)")),
        ob("Reset", "Reset rotation to 0°, 0°, 0°", () => setRot([0, 0, 0], "Rotation reset")),
      ),
      labeled("Visibility", checkbox(propDraft.visible !== false, (v) => (propDraft.visible = v), "Show in 3D view and preview")),
    );
    propsBox.appendChild(transform);

    // ---- Geometry
    const geom = propDraft.geometry;
    const typeOptions = (single ? ["point"] : ["strip", "matrix", "ring", "sphere", "polyline", "points"]).map((t) => ({ value: t, label: t[0].toUpperCase() + t.slice(1) }));
    const geomBox = h("div");
    const refreshGeomFields = () => mount(geomBox, geometryParamFields(propDraft.geometry, fix?.pixel_count || 1));
    refreshGeomFields();
    propsBox.appendChild(
      propSection(
        "Geometry",
        labeled(
          "Template",
          selectEl(typeOptions, geom.type || "strip", (v) => {
            propDraft.geometry = v === "point" ? { type: "point" } : v === "matrix"
              ? { type: "matrix", rows: Math.round(Math.sqrt(fix?.pixel_count || 4)), cols: Math.round(Math.sqrt(fix?.pixel_count || 4)), width: 1, height: 1, start_corner: "top-left", order: "row", serpentine: false, shape: "plane", radius: 0.5, arc: 360 }
              : v === "strip" ? { type: "strip", length: 1 }
              : v === "ring" ? { type: "ring", radius: 0.5, axis: "y", start_angle: 0, clockwise: false }
              : v === "sphere" ? { type: "sphere", radius: 0.5 }
              : v === "polyline" ? { type: "polyline", points: [[-0.5, 0, 0], [0.5, 0, 0]] }
              : { type: "points", points: [] };
            refreshGeomFields();
          }),
        ),
        geomBox,
      ),
    );

    // ---- Coverage (single emitters)
    if (single) {
      const hasCov = !!propDraft.coverage;
      const covChildren: Child[] = [
        checkbox(hasCov, (v) => {
          if (v) {
            propDraft.coverage = {
              center: propDraft.coverage?.center || [rw / 2, Math.max(0.2, rh * 0.85), rd / 2],
              size: propDraft.coverage?.size || [Math.min(2, rw * 0.4), 0.1, Math.min(2, rd * 0.4)],
              sampling: propDraft.coverage?.sampling || "center",
            };
          } else {
            delete propDraft.coverage;
          }
          renderProps();
        }, "Use projected coverage"),
      ];
      if (hasCov) {
        const cov = propDraft.coverage;
        covChildren.push(
          labeled("Center (m)  X · Y · Z", vec3Field(cov.center, 0.05, (i, v) => (cov.center[i] = v)).el),
          labeled("Size (m)  W · H · D", vec3Field(cov.size, 0.05, (i, v) => (cov.size[i] = Math.max(0, v)), { min: 0 }).el),
          labeled("Sampling", selectEl([
            { value: "center", label: "Representative point (center)" },
            { value: "area", label: "Area average over coverage" },
          ], cov.sampling || "center", (v) => (cov.sampling = v)), "A single emitter has one output color; area sampling averages the effect over a 3×3×3 grid."),
        );
      }
      propsBox.appendChild(propSection("Coverage", ...covChildren));
    }

    // ---- Fixture info (read-only)
    const kv = (k: string, v: string) => h("div", { class: "kv" }, h("span", { class: "muted", text: k }), h("span", { class: "kv-v mono", text: v }));
    propsBox.appendChild(
      propSection(
        "Fixture info",
        kv("Fixture", fix?.name || propDraft.fixture_id),
        kv("Device", dev?.name || fix?.device_id || "—"),
        kv("Profile", fix?.profile || "—"),
        kv("Pixels", `${fix?.pixel_count ?? "?"} (start ${fix?.start_pixel ?? 0})`),
        kv("Wiring", fix?.reverse ? "reversed" : "normal"),
        kv("Output", dev ? (dev.output_enabled ? "enabled" : "disabled") : "—"),
      ),
    );

    propsBox.appendChild(propErr);
    const actions = h(
      "div",
      { class: "prop-actions" },
      btn("Apply changes", { icon: "check", variant: "primary", onClick: () => apply() }),
      btn("Revert", { icon: "refresh", variant: "ghost", onClick: () => renderProps() }),
      h("span", { class: "grow" }),
      btn("Identify", { icon: "target", variant: "soft", small: true, title: "Bounded white pixel test on this fixture's device (auto-enables output)", onClick: async () => {
        const devObj = dev || (fix ? store.byId("devices", fix.device_id) : null);
        if (!devObj) { toast("Device not found", "error"); return; }
        try {
          if (!devObj.output_enabled) {
            const saved = await api(`/devices/${devObj.id}`, { method: "PUT", body: { ...devObj, output_enabled: true } });
            await store.refreshKind("devices");
            await store.refreshEngine();
            toast(`Output enabled for ${saved.name || devObj.name}`, "info", 1500);
          }
          store.engine = await api("/engine/test", { body: { device_id: devObj.id, mode: "pixel", pixel_index: fix?.start_pixel ?? 0, color: "#ffffff", duration_s: 2.0 } });
          store.notifyEngine();
          toast(`Identify sent to ${devObj.name} (2 s, pixel ${fix?.start_pixel ?? 0})`, "success");
        } catch (e) {
          toast(errorMessage(e), "error", 3200);
        }
      } }),
      btn("Remove", { icon: "trash", variant: "danger", small: true, onClick: async () => {
        if (!(await confirmDialog("Remove placement?", `Remove ${fix?.name || "fixture"} from the space?`, "Remove", true))) return;
        const before = snapshotPlacements();
        try {
          await api(`/placements/${pl.id}`, { method: "DELETE" });
          pushHistory(before);
          await store.refreshKind("placements");
          selectedIds = [];
          selectedPlacementId = null;
          view?.setSelection([]);
          await loadGeometry(true);
          renderSide();
          renderProps();
          renderToolbar();
          toast("Placement removed", "success");
        } catch (e) {
          toast(errorMessage(e), "error");
        }
      } }),
    );
    propsBox.appendChild(actions);
  }

  // ------------------------------------------------------------------ preview loop

  async function previewTick() {
    if (disposed) return;
    const now = performance.now();
    const dt = Math.min(0.25, (now - lastPreviewAt) / 1000);
    lastPreviewAt = now;
    if (previewPlaying) previewT += dt;
    if (!previewBusy && currentSpaceId) {
      previewBusy = true;
      try {
        if (previewMode === "effect") {
          const eff = store.byId("effects", previewEffectId);
          if (eff) {
            const body: any = { effect: clone(eff), t: previewT };
            if (previewGroupId !== "__all__") body.group_ids = [previewGroupId];
            const res = await api("/preview/effect", { body });
            lastPixels = res.pixels || {};
            previewError = "";
          }
        } else {
          const res = await api("/engine/pixels", { query: { max_per_fixture: 1024, max_total: 8192 } });
          lastPixels = res.fixtures || {};
          previewError = "";
        }
        if (view) view.setColors(lastPixels);
      } catch (e) {
        previewError = errorMessage(e);
      } finally {
        previewBusy = false;
      }
    }
    if (!disposed) {
      previewStatus.textContent = previewError
        ? `Preview error: ${previewError}`
        : previewMode === "effect"
          ? `effect preview · t=${previewT.toFixed(1)}s · packet-free`
          : store.engine?.live_effect
            ? `live output · ${store.engine.live_effect.name} · ${store.engine.live_effect.fixture_count ?? "?"} fixture${store.engine.live_effect.fixture_count === 1 ? "" : "s"}`
            : `active output preview · ${store.engine?.active_scene_id ? store.byId("scenes", store.engine.active_scene_id)?.name || "scene" : "no active scene"} · read-only`;
      previewStatus.classList.toggle("error", !!previewError);
      timer = window.setTimeout(previewTick, 160);
    }
  }

  // ------------------------------------------------------------------ store wiring

  const unsub = store.subscribe((what) => {
    if (disposed) return;
    if (what === "all") {
      ensureSpace();
      renderToolbar();
      renderPreviewBar();
      renderSide();
      renderProps();
      loadGeometry();
      return;
    }
    if (what === "spaces") {
      ensureSpace();
      renderToolbar();
      renderSide();
      loadGeometry();
    } else if (what === "placements" || what === "fixtures") {
      renderSide();
      renderToolbar();
      if (what === "placements") loadGeometry();
    } else if (what === "effects" || what === "groups") {
      renderPreviewBar();
    } else if (what === "devices") {
      renderSide();
    }
  });
  let lastLiveKey = "";
  const unsubEngine = store.subscribeEngine(() => {
    if (disposed) return;
    const live = store.engine?.live_effect;
    const key = live ? `${live.name}|${JSON.stringify(live.target || {})}` : "";
    if (key !== lastLiveKey) {
      lastLiveKey = key;
      renderPreviewBar();
    }
  });

  ensureSpace();
  renderToolbar();
  renderPreviewBar();
  renderSide();
  renderProps();
  loadGeometry();
  previewTick();
  hint.textContent = "Click select · Ctrl/⌘/Shift multi-select · W/E/R gizmo · F frame · Ctrl+D duplicate · Ctrl+Z undo · Esc cancel · right-drag pan";

  const onKeyDown = (ev: KeyboardEvent) => {
    if (disposed) return;
    const t = ev.target as HTMLElement | null;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)) return;
    if (document.querySelector(".modal-backdrop, .modal-overlay, .modal")) return;
    const mod = ev.ctrlKey || ev.metaKey;
    const key = ev.key.toLowerCase();
    if (mod && key === "z") {
      ev.preventDefault();
      if (ev.shiftKey) redo(); else undo();
    } else if (mod && key === "y") {
      ev.preventDefault();
      redo();
    } else if (mod && key === "d") {
      if (selectedIds.length) { ev.preventDefault(); duplicateSelected(); }
    } else if (key === "f" && !mod && !ev.altKey) {
      if (selectedIds.length) { ev.preventDefault(); view?.frameSelection(); }
    } else if ((key === "delete" || key === "backspace") && selectedIds.length) {
      ev.preventDefault();
      deleteSelected();
    } else if (key === "escape") {
      if (placingFixtureId) { ev.preventDefault(); cancelPlacement(); }
      else if (selectedIds.length) { ev.preventDefault(); selectPlacement(null); }
    } else if (!mod && !ev.altKey && (key === "w" || key === "e" || key === "r")) {
      setGizmo(key === "w" ? "translate" : key === "e" ? "rotate" : "scale");
    }
  };
  window.addEventListener("keydown", onKeyDown);
  const offNewSpace = onIntent("new-space", () => newSpace());

  return () => {
    disposed = true;
    offNewSpace();
    window.removeEventListener("keydown", onKeyDown);
    if (timer) window.clearTimeout(timer);
    unsub();
    unsubEngine();
    view?.dispose();
    view = null;
  };
}
