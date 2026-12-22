import { api } from "../api";
import { clone, h, mount } from "../dom";
import { gradientCss } from "../fxmeta";
import { icon } from "../icons";
import { store } from "../store";
import { badge, btn, colorControl, confirmDialog, errorBox, iconBtn, labeled, modal, numberInput, textInput, toast } from "../ui";

interface PaletteDraft {
  id?: string;
  name: string;
  description?: string;
  colors: string[];
  positions: number[] | null;
}

/** Gradient stops of a palette document (evenly spread when it has no positions). */
export function paletteDocStops(p: { colors: string[]; positions?: number[] | null }): Array<{ pos: number; color: string }> {
  const n = p.colors.length;
  return p.colors.map((color, i) => ({
    color,
    pos: p.positions ? p.positions[i] : n === 1 ? i : i / (n - 1),
  }));
}

/**
 * Manage custom palettes: list, create, edit, delete, and import a CSS/LedFx `linear-gradient(...)`.
 * Custom palettes appear in every effect layer's palette selector (linked by reference).
 */
export async function openPaletteManager(onChange?: () => void): Promise<void> {
  const listHost = h("div", { class: "stack" });
  const editorHost = h("div", { class: "stack" });
  const errHost = h("div");
  let draft: PaletteDraft | null = null;

  const changed = async () => {
    await store.refreshPalettes();
    onChange?.();
  };

  const renderList = () => {
    mount(listHost);
    const list: any[] = store.entities.palettes || [];
    if (list.length === 0) {
      listHost.appendChild(h("p", { class: "muted small", text: "No custom palettes yet. Create one below, or import a LedFx gradient." }));
      return;
    }
    for (const p of list) {
      listHost.appendChild(
        h(
          "div",
          { class: "row gap align-center" },
          h("div", { class: "palette-bar", style: { background: gradientCss(paletteDocStops(p)), width: "120px", flex: "none" } }),
          h("div", { style: { flex: "1" } }, h("strong", { text: p.name }), h("div", { class: "muted small mono", text: `${p.id} · ${p.colors.length} colour${p.colors.length === 1 ? "" : "s"}` })),
          iconBtn("edit", "Edit palette", () => {
            draft = clone({ id: p.id, name: p.name, description: p.description || "", colors: p.colors, positions: p.positions ?? null });
            renderEditor();
          }),
          iconBtn("trash", "Delete palette", async () => {
            if (!(await confirmDialog("Delete palette?", `“${p.name}” will be removed. Effects that still use it block the delete.`, "Delete", true))) return;
            try {
              await api(`/palettes/${p.id}`, { method: "DELETE" });
              await changed();
              renderList();
              toast("Palette deleted", "success");
            } catch (e: any) {
              mount(errHost, errorBox(e));
            }
          }, "danger"),
        ),
      );
    }
  };

  const renderEditor = () => {
    mount(editorHost);
    if (!draft) {
      editorHost.appendChild(btn("New palette", {
        icon: "plus", variant: "soft",
        onClick: () => {
          draft = { name: "My palette", colors: ["#ff4500", "#ffd700"], positions: null };
          renderEditor();
        },
      }));
      editorHost.appendChild(importBox());
      return;
    }
    const d = draft;
    const bar = h("div", { class: "palette-bar", style: { background: gradientCss(paletteDocStops(d)) } });
    const refreshBar = () => { bar.style.background = gradientCss(paletteDocStops(d)); };
    const rows = h("div", { class: "stops-editor" });
    d.colors.forEach((color, i) => {
      rows.appendChild(
        h(
          "div",
          { class: "stop-row" },
          colorControl(color, (v) => { d.colors[i] = v; refreshBar(); }, { compact: true }),
          d.positions
            ? numberInput(d.positions[i], { min: 0, max: 1, step: 0.01, onInput: (v) => { d.positions![i] = Math.min(1, Math.max(0, v)); refreshBar(); } })
            : h("span", { class: "muted small", text: "even" }),
          iconBtn("trash", "Remove colour", () => {
            if (d.colors.length <= 1) return;
            d.colors.splice(i, 1);
            d.positions?.splice(i, 1);
            renderEditor();
          }),
        ),
      );
    });
    const customPos = h("input", { type: "checkbox" }) as HTMLInputElement;
    customPos.checked = !!d.positions;
    customPos.addEventListener("change", () => {
      d.positions = customPos.checked ? d.colors.map((_, i) => (d.colors.length === 1 ? 0 : i / (d.colors.length - 1))) : null;
      renderEditor();
    });
    editorHost.appendChild(
      h(
        "div",
        { class: "stack" },
        h("h4", { text: d.id ? "Edit palette" : "New palette" }),
        labeled("Name", textInput(d.name, { onInput: (v) => { d.name = v; } })),
        bar,
        rows,
        h("label", { class: "check" }, customPos, h("span", { text: "Custom stop positions" })),
        h(
          "div",
          { class: "row gap" },
          btn("Add colour", { icon: "plus", small: true, variant: "ghost", onClick: () => {
            d.colors.push("#ffffff");
            if (d.positions) d.positions.push(1);
            renderEditor();
          } }),
          btn("Save palette", { icon: "check", variant: "primary", onClick: async () => {
            try {
              mount(errHost);
              const body = { name: d.name.trim(), description: d.description || "", colors: d.colors, positions: d.positions };
              if (d.id) await api(`/palettes/${d.id}`, { method: "PUT", body: { ...body, id: d.id } });
              else await api("/palettes", { body });
              draft = null;
              await changed();
              renderList();
              renderEditor();
              toast("Palette saved", "success");
            } catch (e: any) {
              mount(errHost, errorBox(e));
            }
          } }),
          btn("Cancel", { variant: "ghost", onClick: () => { draft = null; renderEditor(); } }),
        ),
      ),
    );
  };

  const importBox = (): HTMLElement => {
    const ta = h("textarea", { class: "input textarea mono", rows: 3, placeholder: "linear-gradient(90deg, rgb(255, 0, 0) 0%, #00f 100%)" }) as HTMLTextAreaElement;
    return h(
      "div",
      { class: "stack" },
      h("h4", { text: "Import a CSS / LedFx gradient" }),
      h("p", { class: "muted small", text: "Paste a linear-gradient(...) (LedFx stores gradients this way). Colours and stop positions become a palette you can review before saving." }),
      ta,
      btn("Preview as palette", { icon: "eye", variant: "soft", onClick: async () => {
        try {
          mount(errHost);
          const res = await api("/palettes/from-gradient", { body: { gradient: ta.value, name: "Imported gradient", save: false } });
          draft = { name: res.palette.name, colors: res.palette.colors, positions: res.palette.positions ?? null };
          renderEditor();
        } catch (e: any) {
          mount(errHost, errorBox(e));
        }
      } }),
    );
  };

  renderList();
  renderEditor();
  modal({
    title: "Custom palettes",
    wide: true,
    body: h("div", { class: "stack" }, h("div", { class: "row gap align-center" }, icon("palette", 16), badge(`${(store.entities.palettes || []).length} stored`, "neutral")), listHost, errHost, editorHost),
  });
}
