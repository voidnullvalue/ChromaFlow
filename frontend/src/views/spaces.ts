import { api } from "../api";
import { clone, h, mount } from "../dom";
import { icon } from "../icons";
import { Space3D, type TransformKind } from "../space3d";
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
    : { name: "", width: 5.0, height: 3.0, depth: 4.0, origin: [0, 0, 0], yaw: 0, grid_size: 0.25, snap: true };
  const err = h("div");
  const originInputs = [0, 1, 2].map((i) =>
    numberInput(draft.origin?.[i] ?? 0, { step: 0.1, onInput: (v) => {
      draft.origin = draft.origin || [0, 0, 0];
      draft.origin[i] = v;
    } }),
  );
  const body = h(
    "div",
    { class: "stack" },
    h("div", { class: "form-grid" },
      labeled("Space name", textInput(draft.name, { onInput: (v) => (draft.name = v), placeholder: "Living room" }), undefined, "span-2"),
      labeled("Width X (m)", numberInput(draft.width, { min: 0.1, max: 500, step: 0.1, onInput: (v) => (draft.width = v) })),
      labeled("Height Y (m)", numberInput(draft.height, { min: 0.1, max: 500, step: 0.1, onInput: (v) => (draft.height = v) })),
      labeled("Depth Z (m)", numberInput(draft.depth, { min: 0.1, max: 500, step: 0.1, onInput: (v) => (draft.depth = v) })),
      labeled("Yaw (deg, around +Y)", numberInput(draft.yaw, { step: 5, onInput: (v) => (draft.yaw = v) })),
      labeled("World origin X / Y / Z (m)", h("div", { class: "vec3-row" }, originInputs), "Room origin in the installation’s world frame.", "span-2"),
      labeled("Grid size (m)", numberInput(draft.grid_size, { min: 0.01, max: 10, step: 0.05, onInput: (v) => (draft.grid_size = v) })),
      labeled("Snap to grid", checkbox(!!draft.snap, (v) => (draft.snap = v), "Gizmo and drag snapping")),
    ),
    h("p", { class: "muted small", text: "Approximate dimensions are sufficient. Coordinates are right-handed meters: +X right, +Y up, +Z front to back." }),
    err,
  );
  const submit = async () => {
    try {
      mount(err);
      if (!draft.name.trim()) throw new Error("Space name is required");
      let saved: any;
      if (isEdit) saved = await api(`/spaces/${draft.id}`, { method: "PUT", body: { ...draft, id: draft.id } });
      else saved = await api("/spaces", { body: { ...draft } });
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
    box.appendChild(labeled("Width (m)", numberInput(g.width ?? 1, { min: 0.01, max: 200, step: 0.05, onInput: (v) => (g.width = v) })));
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
    box.appendChild(h("div", { class: "field span-2" }, h("span", { class: "field-label", text: "Waypoints JSON [[x,y,z], …]" }), ta, h("span", { class: "field-hint", text: "Uniform arc-length resampling to the fixture’s pixel count." })));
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
  const viewport = h("div", { class: "space-viewport" });
  const toolbar = h("div", { class: "space-toolbar" });
  const previewBar = h("div", { class: "space-preview-bar" });
  const hint = h("div", { class: "space-hint muted small" });
  const previewStatus = h("div", { class: "space-preview-status muted small mono" });
  const propsTitle = h("div", { class: "panel-title", text: "Placement properties" });

  const layout = h(
    "div",
    { class: "view spaces-view" },
    sectionHead(
      "Spaces & spatial mapping",
      "Approximate rooms in meters. Effects sample real world coordinates, so waves roll ceiling → floor or across rooms regardless of wiring.",
      h("div", { class: "row gap wrap" }, btn("New space", { icon: "plus", variant: "primary", onClick: () => openSpaceModal(undefined, (s) => { currentSpaceId = s.id; selectedPlacementId = null; reloadAll(); }) })),
    ),
    h(
      "div",
      { class: "spaces-layout" },
      h("aside", { class: "space-side card" }, sideBox),
      h("section", { class: "space-center-card card" }, viewport, toolbar, previewBar, hint, previewStatus),
      h("aside", { class: "space-props card" }, propsTitle, propsBox),
    ),
  );
  mount(root, layout);

  const viewCallbacks = {
    onSelect: (pid: string | null) => {
      if (pid === selectedPlacementId) return;
      selectedPlacementId = pid;
      view?.setSelected(pid);
      renderProps();
      renderSide();
    },
    onTransform: async (pid: string, kind: TransformKind, data: any) => {
      const placement = store.byId("placements", pid);
      if (!placement) return;
      const payload = clone(placement);
      let note = "";
      if (kind === "translate" && data.position) {
        payload.position = data.position;
        note = "Moved";
      } else if (kind === "rotate" && data.rotation) {
        payload.rotation = data.rotation;
        note = "Rotated";
      } else if (kind === "scale" && data.scale) {
        const [sx, sy, sz] = data.scale;
        const g = payload.geometry || (payload.geometry = { type: "strip", length: 1 });
        const clampMin = (v: number) => Math.max(0.01, v);
        if (g.type === "strip") g.length = Math.max(0.01, Number(g.length || 1) * sx);
        else if (g.type === "matrix") {
          g.width = clampMin(Number(g.width || 1) * sx);
          g.height = clampMin(Number(g.height || 1) * sy);
        } else if (g.type === "ring" || g.type === "sphere") g.radius = clampMin(Number(g.radius || 0.5) * ((sx + sy + sz) / 3));
        else if (g.type === "polyline" && Array.isArray(g.points)) g.points = g.points.map((p: number[]) => [p[0] * sx, p[1] * sy, p[2] * sz]);
        else if (g.type === "points" && Array.isArray(g.points)) g.points = g.points.map((p: number[]) => [p[0] * sx, p[1] * sy, p[2] * sz]);
        else {
          toast("This geometry type has no scale parameters", "info", 1800);
          await loadGeometry(true);
          return;
        }
        note = "Scaled";
      }
      try {
        await api(`/placements/${pid}`, { method: "PUT", body: { ...payload, id: pid } });
        await store.refreshKind("placements");
        await loadGeometry(true);
        renderProps(); // refresh draft from saved
        toast(`${note} ${store.byId("fixtures", payload.fixture_id)?.name || ""}`, "success", 1300);
      } catch (e) {
        toast(errorMessage(e), "error");
        await loadGeometry(true);
      }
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
                currentSpaceId = s.id;
                selectedPlacementId = null;
                propDraft = null;
                previewT = 0;
                view?.setSelected(null);
                renderSide();
                renderProps();
                loadGeometry();
              } },
              icon("spaces", 16),
              h("span", { class: "space-pick-main" }, h("span", { class: "chip-primary", text: s.name }), h("span", { class: "muted small mono", text: `${s.width} × ${s.height} × ${s.depth} m` })),
            ),
            h("div", { class: "row gap-sm" },
              iconBtn("edit", "Edit space", () => openSpaceModal(s, () => { reloadAll(); })),
              iconBtn("trash", "Delete space", async () => {
                if (!(await confirmDialog("Delete space?", `Delete “${s.name}”? Remove its placements first.`, "Delete", true))) return;
                try {
                  await api(`/spaces/${s.id}`, { method: "DELETE" });
                  await store.refreshKind("spaces");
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
          { class: `placed-row ${pl.id === selectedPlacementId ? "active" : ""}` },
          h("button", { class: "placed-pick", onClick: () => { selectedPlacementId = pl.id; view?.setSelected(pl.id); renderSide(); renderProps(); } },
            h("span", { class: "fixture-dot", style: { background: color } }),
            h("span", { class: "placed-main" },
              h("span", { class: "chip-primary", text: fix?.name || pl.fixture_id }),
              h("span", { class: "muted small", text: `${pl.geometry?.type || "?"}${pl.coverage ? ` · coverage ${pl.coverage.sampling}` : ""}` }),
            ),
          ),
          iconBtn("trash", "Remove placement", async () => {
            if (!(await confirmDialog("Remove placement?", `Remove ${fix?.name || "fixture"} from ${space.name}? Its fixture stays configured but unplaced.`, "Remove", true))) return;
            try {
              await api(`/placements/${pl.id}`, { method: "DELETE" });
              await store.refreshKind("placements");
              if (selectedPlacementId === pl.id) { selectedPlacementId = null; view?.setSelected(null); }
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
          { class: "unplaced-row" },
          h("div", { class: "placed-main" }, h("span", { class: "chip-primary", text: fix.name }), h("span", { class: "muted small", text: `${dev?.name || fix.device_id} · ${fix.pixel_count} px` })),
          btn("Place", { icon: "plus", small: true, variant: "soft", onClick: () => placeFixture(fix) }),
        ),
      );
    }
  }

  async function placeFixture(fix: any) {
    const space = currentSpace();
    if (!space) return;
    const single = isSingle(fix);
    const pos = single ? [Math.round((space.width / 2) * 100) / 100, 0.15, Math.round((space.depth * 0.9) * 100) / 100] : [Math.round((space.width / 2) * 100) / 100, Math.round((space.height / 2) * 100) / 100, Math.round((space.depth / 2) * 100) / 100];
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
        center: [space.width / 2, Math.max(0.2, space.height * 0.85), space.depth / 2],
        size: [Math.min(2, space.width * 0.4), 0.1, Math.min(2, space.depth * 0.4)],
        sampling: "center",
      };
    }
    try {
      const saved = await api("/placements", { body: payload });
      await store.refreshKind("placements");
      selectedPlacementId = saved.id;
      await loadGeometry();
      view?.setSelected(saved.id);
      renderSide();
      renderProps();
      toast(`Placed ${fix.name}`, "success", 1800);
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  // ------------------------------------------------------------------ geometry loading

  async function loadGeometry(keepView = false): Promise<void> {
    if (!currentSpaceId) {
      view?.setSelected(null);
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
      view?.setData(data);
      if (selectedPlacementId && !data.placements.some((p: any) => p.placement_id === selectedPlacementId)) {
        selectedPlacementId = null;
      }
      view?.setSelected(selectedPlacementId);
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
      view?.setSelected(null);
      return;
    }
    renderSide();
    renderProps();
    loadGeometry();
  }

  // ------------------------------------------------------------------ toolbar

  function renderToolbar() {
    mount(toolbar);
    const viewModes: Array<[any, string, string]> = [
      ["persp", "Perspective", "maximize"],
      ["top", "Top", "arrowUp"],
      ["front", "Front", "eye"],
      ["side", "Side", "layers"],
    ];
    const viewGroup = h(
      "div",
      { class: "segmented" },
      viewModes.map(([mode, label, ic]) =>
        h(
          "button",
          { class: `seg-btn ${view!.getViewMode() === mode ? "active" : ""}`, title: `${label} view`, onClick: () => {
            view?.setViewMode(mode);
            renderToolbar();
          } },
          icon(ic, 15),
          h("span", { text: label }),
        ),
      ),
    );
    const gizmoGroup = h(
      "div",
      { class: "segmented" },
      [
        ["translate", "Move", "move"],
        ["rotate", "Rotate", "rotate"],
        ["scale", "Scale", "sliders"],
      ].map(([mode, label, ic]) =>
        h(
          "button",
          { class: `seg-btn ${gizmoMode === mode ? "active" : ""}`, title: `${label} gizmo`, onClick: () => {
            gizmoMode = mode as any;
            view?.setGizmoMode(gizmoMode);
            renderToolbar();
          } },
          icon(ic as string, 15),
          h("span", { text: label as string }),
        ),
      ),
    );
    const snapCheck = checkbox(!!currentSpace()?.snap, (v) => {
      view?.setSnap(v, currentSpace()?.grid_size);
      const sp = currentSpace();
      if (sp) {
        api(`/spaces/${sp.id}`, { method: "PUT", body: { ...sp, snap: v } }).then(() => store.refreshKind("spaces")).catch(() => {});
      }
    }, "Snap");
    toolbar.appendChild(h("div", { class: "toolbar-row" }, viewGroup, gizmoGroup, snapCheck));
  }
  let gizmoMode: "translate" | "rotate" | "scale" = "translate";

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
    previewBar.append(
      h("span", { class: "preview-tag" }, icon("eye", 14), "Preview"),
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
    );
  }

  // ------------------------------------------------------------------ props panel

  function renderProps() {
    mount(propsBox);
    const pl = store.byId("placements", selectedPlacementId);
    if (!pl) {
      propDraft = null;
      propsBox.appendChild(
        h(
          "div",
          { class: "props-empty" },
          icon("move", 26),
          h("h4", { text: "Nothing selected" }),
          h("p", { class: "muted small", text: "Click a fixture in the viewport or the placed list to edit its position, rotation and geometry. Use the Move gizmo to drag it, Rotate to turn it and Scale to resize supported geometry." }),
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
    propDraft.position = propDraft.position || [0, 0, 0];
    propDraft.rotation = propDraft.rotation || [0, 0, 0];
    propDraft.geometry = propDraft.geometry || { type: "strip", length: 1 };

    propsBox.appendChild(
      h(
        "div",
        { class: "prop-head" },
        h("div", null, h("div", { class: "chip-primary big", text: fix?.name || propDraft.fixture_id }), h("div", { class: "muted small", text: `${dev?.name || fix?.device_id || ""} · ${fix?.pixel_count ?? "?"} px` })),
        h("div", { class: "row gap-sm wrap" }, badge(fix?.profile || "?", "cyan"), single ? badge("single emitter", "violet") : null, fix?.reverse ? badge("reversed wire", "warn") : null),
      ),
    );

    const posInputs = [0, 1, 2].map((i) =>
      numberInput(propDraft.position[i] ?? 0, { step: 0.05, onInput: (v) => (propDraft.position[i] = v) }),
    );
    const rotInputs = [0, 1, 2].map((i) =>
      numberInput(propDraft.rotation[i] ?? 0, { step: 5, onInput: (v) => (propDraft.rotation[i] = v) }),
    );
    const form = h("div", { class: "form-grid tight" });
    form.appendChild(labeled("Position X / Y / Z (m)", h("div", { class: "vec3-row" }, posInputs), `Room is ${space.width} × ${space.height} × ${space.depth} m.`, "span-2"));
    form.appendChild(labeled("Rotation X / Y / Z (deg)", h("div", { class: "vec3-row" }, rotInputs), "Euler angles; numeric values are authoritative.", "span-2"));
    form.appendChild(labeled("Visible", checkbox(propDraft.visible !== false, (v) => (propDraft.visible = v), "Show and render")));

    // Geometry type + fields
    const geom = propDraft.geometry;
    const typeOptions = (single ? ["point"] : ["strip", "matrix", "ring", "sphere", "polyline", "points"]).map((t) => ({ value: t, label: t[0].toUpperCase() + t.slice(1) }));
    form.appendChild(
      labeled(
        "Geometry template",
        selectEl(typeOptions, geom.type || "strip", (v) => {
          propDraft.geometry = v === "point" ? { type: "point" } : v === "matrix"
            ? { type: "matrix", rows: Math.round(Math.sqrt(fix?.pixel_count || 4)), cols: Math.round(Math.sqrt(fix?.pixel_count || 4)), width: 1, height: 1, start_corner: "top-left", order: "row", serpentine: false }
            : v === "strip" ? { type: "strip", length: 1 }
            : v === "ring" ? { type: "ring", radius: 0.5, axis: "y", start_angle: 0, clockwise: false }
            : v === "sphere" ? { type: "sphere", radius: 0.5 }
            : v === "polyline" ? { type: "polyline", points: [[-0.5, 0, 0], [0.5, 0, 0]] }
            : { type: "points", points: [] };
          renderProps();
        }),
      ),
    );
    propsBox.appendChild(form);
    const geomBox = geometryParamFields(propDraft.geometry, fix?.pixel_count || 1);
    propsBox.appendChild(geomBox);

    // Coverage
    if (single) {
      const covWrap = h("div", { class: "coverage-box" });
      const hasCov = !!propDraft.coverage;
      covWrap.appendChild(h("div", { class: "side-heading" }, h("span", { text: "Projected coverage" })));
      covWrap.appendChild(
        checkbox(hasCov, (v) => {
          if (v) {
            propDraft.coverage = {
              center: propDraft.coverage?.center || [space.width / 2, Math.max(0.2, space.height * 0.85), space.depth / 2],
              size: propDraft.coverage?.size || [Math.min(2, space.width * 0.4), 0.1, Math.min(2, space.depth * 0.4)],
              sampling: propDraft.coverage?.sampling || "center",
            };
          } else {
            delete propDraft.coverage;
          }
          renderProps();
        }, "Use projected coverage"),
      );
      if (hasCov) {
        const cov = propDraft.coverage;
        const cIn = [0, 1, 2].map((i) => numberInput(cov.center[i], { step: 0.05, onInput: (v) => (cov.center[i] = v) }));
        const sIn = [0, 1, 2].map((i) => numberInput(cov.size[i], { min: 0, step: 0.05, onInput: (v) => (cov.size[i] = Math.max(0, v)) }));
        const cg = h("div", { class: "form-grid tight" });
        cg.appendChild(labeled("Coverage center X / Y / Z (m)", h("div", { class: "vec3-row" }, cIn), undefined, "span-2"));
        cg.appendChild(labeled("Coverage size W / H / D (m)", h("div", { class: "vec3-row" }, sIn), undefined, "span-2"));
        cg.appendChild(labeled("Sampling", selectEl([
          { value: "center", label: "Representative point (center)" },
          { value: "area", label: "Area average over coverage" },
        ], cov.sampling || "center", (v) => (cov.sampling = v)), "A single emitter has one output color; area sampling averages the effect over a 3×3×3 grid.", "span-2"));
        covWrap.appendChild(cg);
      }
      propsBox.appendChild(covWrap);
    }

    propErr = h("div");
    propsBox.appendChild(propErr);
    const apply = async () => {
      try {
        mount(propErr);
        if (!propDraft.position.every((v: number) => Number.isFinite(v))) throw new Error("Position must be finite numbers");
        if (!propDraft.rotation.every((v: number) => Number.isFinite(v))) throw new Error("Rotation must be finite numbers");
        const payload = { ...clone(pl), ...clone(propDraft), id: pl.id, fixture_id: pl.fixture_id, space_id: pl.space_id };
        // re-clone cleanly from propDraft (keeps geometry edits and coverage)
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
        void payload;
        await api(`/placements/${pl.id}`, { method: "PUT", body });
        await store.refreshKind("placements");
        await loadGeometry(true);
        renderProps();
        toast("Placement saved", "success", 1500);
      } catch (e) {
        mount(propErr, errorBox(e));
      }
    };
    const actions = h(
      "div",
      { class: "prop-actions" },
      btn("Apply changes", { icon: "check", variant: "primary", onClick: apply }),
      btn("Revert", { icon: "refresh", variant: "ghost", onClick: () => renderProps() }),
      h("span", { class: "grow" }),
      btn("Remove", { icon: "trash", variant: "danger", small: true, onClick: async () => {
        if (!(await confirmDialog("Remove placement?", `Remove ${fix?.name || "fixture"} from the space?`, "Remove", true))) return;
        try {
          await api(`/placements/${pl.id}`, { method: "DELETE" });
          await store.refreshKind("placements");
          selectedPlacementId = null;
          view?.setSelected(null);
          renderSide();
          renderProps();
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
          : `active output preview · ${store.engine?.active_scene_id ? store.byId("scenes", store.engine.active_scene_id)?.name || "scene" : "no active scene"} · read-only`;
      previewStatus.classList.toggle("error", !!previewError);
      timer = window.setTimeout(previewTick, 160);
    }
  }

  // ------------------------------------------------------------------ store wiring

  let lastRevKey = "";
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
      if (what === "placements") loadGeometry();
    } else if (what === "effects" || what === "groups") {
      renderPreviewBar();
    }
  });
  const unsubEngine = store.subscribeEngine(() => {
    if (disposed || previewMode !== "active") return;
    // previewTick reads engine state on its own cadence
  });

  ensureSpace();
  renderToolbar();
  renderPreviewBar();
  renderSide();
  renderProps();
  loadGeometry();
  previewTick();
  hint.textContent = "Drag gizmo to edit · click a fixture to select · enter in numeric fields then Apply · scroll to zoom · right-drag to pan";

  return () => {
    disposed = true;
    if (timer) window.clearTimeout(timer);
    unsub();
    unsubEngine();
    view?.dispose();
    view = null;
    void lastRevKey;
  };
}
