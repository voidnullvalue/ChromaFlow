import { api } from "../api";
import { clone, h, mount } from "../dom";
import { icon } from "../icons";
import { errorMessage, store } from "../store";
import {
  badge,
  btn,
  confirmDialog,
  errorBox,
  iconBtn,
  labeled,
  modal,
  numberInput,
  sectionHead,
  textInput,
  toast,
} from "../ui";

function openGroupModal(existing?: any): void {
  const isEdit = !!existing;
  const draft: any = existing
    ? clone(existing)
    : { name: "", members: [], tags: [] };
  const errHost = h("div");
  const membersBox = h("div", { class: "member-editor" });

  const renderMembers = () => {
    mount(membersBox);
    if (store.entities.fixtures.length === 0) {
      membersBox.appendChild(h("p", { class: "muted small", text: "No fixtures exist yet. Add devices and fixtures first." }));
      return;
    }
    for (const fix of store.entities.fixtures) {
      const dev = store.byId("devices", fix.device_id);
      const member = draft.members.find((m: any) => m.fixture_id === fix.id);
      const enabled = !!member;
      const startVal = member?.start ?? null;
      const endVal = member?.end ?? null;
      const rangeRow = h(
        "div",
        { class: `member-range ${enabled ? "" : "disabled"}` },
        h("span", { class: "muted small", text: "pixels" }),
        numberInput(startVal ?? 0, { min: 0, max: fix.pixel_count - 1, step: 1, disabled: !enabled, onChange: (v) => {
          const m = draft.members.find((x: any) => x.fixture_id === fix.id);
          if (m) m.start = v <= 0 ? null : v;
        } }),
        h("span", { class: "muted", text: "to" }),
        numberInput(endVal ?? fix.pixel_count, { min: 1, max: fix.pixel_count, step: 1, disabled: !enabled, onChange: (v) => {
          const m = draft.members.find((x: any) => x.fixture_id === fix.id);
          if (m) m.end = v >= fix.pixel_count ? null : v;
        } }),
        h("span", { class: "muted small", text: ` of ${fix.pixel_count}` }),
      );
      membersBox.appendChild(
        h(
          "div",
          { class: "member-row" },
          h(
            "label",
            { class: "check member-check" },
            h("input", {
              type: "checkbox",
              checked: enabled,
              onChange: (e: any) => {
                if (e.target.checked) draft.members.push({ fixture_id: fix.id, start: null, end: null });
                else draft.members = draft.members.filter((m: any) => m.fixture_id !== fix.id);
                renderMembers();
              },
            }),
            h(
              "span",
              { class: "member-label" },
              h("span", { class: "member-name", text: fix.name }),
              h("span", { class: "muted small", text: `${dev?.name || fix.device_id} · ${fix.pixel_count} px` }),
            ),
          ),
          rangeRow,
        ),
      );
    }
  };
  renderMembers();

  const body = h(
    "div",
    { class: "stack" },
    labeled("Group name", textInput(draft.name, { onInput: (v) => (draft.name = v), placeholder: "Living room accents" })),
    h("div", { class: "field" }, h("span", { class: "field-label", text: "Members" }), h("span", { class: "field-hint", text: "Select fixtures and optionally limit each to a pixel range. Groups are reused by scenes and effects." }), membersBox),
    errHost,
  );
  const submit = async () => {
    try {
      mount(errHost);
      if (!draft.name.trim()) throw new Error("Group name is required");
      if (draft.members.length === 0) throw new Error("Select at least one fixture");
      const payload = { name: draft.name, members: draft.members, tags: [] };
      if (isEdit) await api(`/groups/${draft.id}`, { method: "PUT", body: { ...payload, id: draft.id } });
      else await api("/groups", { body: payload });
      await store.refreshKind("groups");
      toast(isEdit ? "Group updated" : "Group created", "success");
      m.close();
    } catch (e) {
      mount(errHost, errorBox(e));
    }
  };
  const m = modal({
    title: isEdit ? `Edit group — ${existing.name}` : "New group",
    body,
    footer: h("div", { class: "modal-actions" }, btn("Cancel", { variant: "ghost", onClick: () => m.close() }), btn(isEdit ? "Save group" : "Create group", { variant: "primary", icon: "check", onClick: submit })),
    wide: true,
  });
}

export function renderGroups(root: HTMLElement): () => void {
  let disposed = false;
  const grid = h("div", { class: "card-grid" });
  const layout = h(
    "div",
    { class: "view groups" },
    sectionHead(
      "Groups",
      "Arbitrary selections of fixtures or pixel subsets, reusable across scenes. A group may span devices and rooms.",
      btn("New group", { icon: "plus", variant: "primary", onClick: () => openGroupModal() }),
    ),
    grid,
  );
  mount(root, layout);

  function membersSummary(group: any): HTMLElement[] {
    const rows: HTMLElement[] = [];
    for (const m of group.members || []) {
      const fix = store.byId("fixtures", m.fixture_id);
      const dev = fix ? store.byId("devices", fix.device_id) : null;
      const start = m.start ?? 0;
      const end = m.end ?? fix?.pixel_count ?? 0;
      const pl = store.placementOfFixture(m.fixture_id);
      const space = pl ? store.byId("spaces", pl.space_id) : null;
      rows.push(
        h(
          "div",
          { class: "chip-row" },
          icon("layers", 14),
          h("span", { class: "chip-primary", text: fix?.name || `${m.fixture_id} (missing)` }),
          h("span", { class: "muted small", text: `${dev?.name || ""} · px ${start}–${end - 1}${m.start != null || m.end != null ? " (subset)" : ""} · ${pl ? space?.name || "placed" : "unplaced"}` }),
        ),
      );
    }
    if (rows.length === 0) rows.push(h("span", { class: "muted small", text: "No members" }));
    return rows;
  }

  function update() {
    if (disposed) return;
    mount(grid);
    const groups = store.entities.groups;
    if (groups.length === 0) {
      grid.appendChild(
        h(
          "div",
          { class: "empty", style: { gridColumn: "1/-1" } },
          h("div", { class: "empty-orb" }),
          h("h3", { text: "No groups yet" }),
          h("p", { class: "muted", text: "Group fixtures (or pixel subsets) so scenes and effects can target them together." }),
          btn("Create group", { icon: "plus", variant: "primary", onClick: () => openGroupModal() }),
        ),
      );
      return;
    }
    for (const g of groups) {
      const usedBy = store.entities.scenes.filter((s) => (s.assignments || []).some((a: any) => a.group_id === g.id));
      const totalPx = (g.members || []).reduce((acc: number, m: any) => {
        const fix = store.byId("fixtures", m.fixture_id);
        if (!fix) return acc;
        const s = m.start ?? 0;
        const e = m.end ?? fix.pixel_count;
        return acc + Math.max(0, e - s);
      }, 0);
      grid.appendChild(
        h(
          "div",
          { class: "card group-card" },
          h(
            "div",
            { class: "card-head" },
            h("div", null, h("h3", { class: "card-title", text: g.name }), h("div", { class: "muted small", text: `${(g.members || []).length} member${(g.members || []).length === 1 ? "" : "s"} · ${totalPx} px${usedBy.length ? ` · used in ${usedBy.map((s) => s.name).join(", ")}` : ""}` })),
            h("div", { class: "row gap-sm" }, iconBtn("edit", "Edit group", () => openGroupModal(g)), iconBtn("trash", "Delete group", async () => {
              if (!(await confirmDialog("Delete group?", `Delete “${g.name}”? Scenes referencing it must be updated first.`, "Delete", true))) return;
              try {
                await api(`/groups/${g.id}`, { method: "DELETE" });
                await store.refreshKind("groups");
                toast("Group deleted", "success");
              } catch (e) {
                toast(errorMessage(e), "error");
              }
            })),
          ),
          h("div", { class: "chip-list" }, membersSummary(g)),
          usedBy.length ? h("div", { class: "card-foot row gap wrap" }, badge(`${usedBy.length} scene assignment${usedBy.length === 1 ? "" : "s"}`, "violet")) : h("div", { class: "card-foot muted small", text: "Not used by any scene yet." }),
        ),
      );
    }
  }

  const unsub = store.subscribe((what) => {
    if (what === "all" || what === "groups" || what === "fixtures" || what === "scenes" || what === "placements" || what === "spaces") update();
  });
  update();
  return () => {
    disposed = true;
    unsub();
  };
}
