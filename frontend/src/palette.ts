import { activateScene, releaseOutputs, stopPlayback, toggleBlackout, togglePause } from "./actions";
import { h, mount } from "./dom";
import { effectFamily, effectGradient, raiseIntent, sceneGradient } from "./fxmeta";
import { icon } from "./icons";
import { store } from "./store";
import { modal } from "./ui";

export interface PaletteRoute {
  id: string;
  label: string;
  icon: string;
  desc: string;
}

interface Command {
  id: string;
  group: "Quick actions" | "Go to" | "Scenes" | "Effects";
  label: string;
  hint?: string;
  icon: string;
  keywords?: string;
  swatch?: string;
  active?: boolean;
  run: () => void;
}

const isMac = /Mac|iPhone|iPad/.test(navigator.platform || "");
export const MOD_KEY = isMac ? "⌘" : "Ctrl";

/** Score a query against a command: 0 = no match, higher is better. Each word must match the label, keywords or (tightly) as a subsequence of the label. */
function score(query: string, label: string, keywords = ""): number {
  if (!query) return 1;
  const l = label.toLowerCase();
  const k = keywords.toLowerCase();
  let total = 0;
  for (const word of query.toLowerCase().split(/\s+/).filter(Boolean)) {
    const i = l.indexOf(word);
    if (i >= 0) {
      total += 100 - Math.min(i, 60) + (i === 0 || l[i - 1] === " " ? 40 : 0);
      continue;
    }
    if (k.includes(word)) {
      total += 30;
      continue;
    }
    // subsequence fallback ("dsh" -> "Dashboard"), only when the match is compact
    if (word.length >= 3) {
      let p = 0;
      let first = -1;
      let ok = true;
      for (const ch of word) {
        p = l.indexOf(ch, p);
        if (p < 0) { ok = false; break; }
        if (first < 0) first = p;
        p++;
      }
      if (ok && p - first <= word.length * 2) {
        total += 10;
        continue;
      }
    }
    return 0;
  }
  return total;
}

function buildCommands(routes: PaletteRoute[], go: (id: string) => void): Command[] {
  const eng = store.engine;
  const playing = !!eng?.playing;
  const cmds: Command[] = [];

  cmds.push(
    {
      id: "a:pause", group: "Quick actions", icon: eng?.paused ? "play" : "pause",
      label: eng?.paused ? "Resume playback" : "Pause playback", hint: playing ? "Hold or release the current frame" : "Nothing is playing",
      keywords: "pause resume play hold freeze", run: () => void togglePause(),
    },
    {
      id: "a:blackout", group: "Quick actions", icon: "moon",
      label: eng?.blackout ? "End blackout" : "Blackout", hint: "Master blackout toggle (clock keeps running)",
      keywords: "blackout dark off", run: () => void toggleBlackout(),
    },
    {
      id: "a:stop", group: "Quick actions", icon: "stop", label: "Stop playback",
      hint: "Stop the scene or live effect and release outputs per device policy", keywords: "stop halt end", run: () => void stopPlayback(),
    },
    {
      id: "a:release", group: "Quick actions", icon: "release", label: "Release outputs",
      hint: "Hand all devices back to their own firmware state", keywords: "release outputs devices free", run: () => void releaseOutputs(),
    },
    {
      id: "a:new-effect", group: "Quick actions", icon: "plus", label: "New effect",
      hint: "Open the effect designer with a blank draft", keywords: "create new effect design", run: () => { go("effects"); raiseIntent("new-effect"); },
    },
    {
      id: "a:new-space", group: "Quick actions", icon: "plus", label: "New space",
      hint: "Create a room for spatial mapping", keywords: "create new space room", run: () => { go("spaces"); raiseIntent("new-space"); },
    },
    {
      id: "a:shortcuts", group: "Quick actions", icon: "keyboard", label: "Keyboard shortcuts",
      hint: "Show every shortcut", keywords: "help keys keyboard shortcuts ?", run: () => openShortcuts(),
    },
  );

  for (const r of routes) {
    cmds.push({ id: `r:${r.id}`, group: "Go to", icon: r.icon, label: r.label, hint: r.desc, keywords: `page view open ${r.id}`, run: () => go(r.id) });
  }

  for (const sc of store.entities.scenes) {
    const active = eng?.active_scene_id === sc.id && playing;
    const n = (sc.assignments || []).length;
    cmds.push({
      id: `s:${sc.id}`, group: "Scenes", icon: "scenes", label: sc.name,
      hint: `${active ? "Playing now · " : ""}Activate · ${n} assignment${n === 1 ? "" : "s"}`,
      keywords: "scene activate play", swatch: sceneGradient(sc), active,
      run: () => void activateScene(sc.id),
    });
  }

  for (const ef of store.entities.effects) {
    const n = (ef.layers || []).length;
    cmds.push({
      id: `e:${ef.id}`, group: "Effects", icon: "effects", label: ef.name,
      hint: `${effectFamily(ef)} · ${n} layer${n === 1 ? "" : "s"} · open in designer`,
      keywords: `effect ${effectFamily(ef)} design edit`, swatch: effectGradient(ef),
      run: () => { go("effects"); raiseIntent("select-effect", ef.id); },
    });
  }
  return cmds;
}

let closeActive: (() => void) | null = null;

export function isPaletteOpen(): boolean {
  return closeActive !== null;
}

export function openPalette(routes: PaletteRoute[], go: (id: string) => void): void {
  if (closeActive) {
    closeActive();
    return;
  }
  if (document.querySelector(".modal-overlay")) return;

  const previouslyFocused = document.activeElement as HTMLElement | null;
  const all = buildCommands(routes, go);
  let results: Command[] = [];
  let activeIdx = 0;

  const listId = "cf-palette-list";
  const input = h("input", {
    class: "palette-input",
    type: "text",
    placeholder: "Search pages, scenes, effects and actions…",
    role: "combobox",
    "aria-expanded": "true",
    "aria-controls": listId,
    "aria-autocomplete": "list",
    "aria-label": "Command palette search",
    autocomplete: "off",
    spellcheck: "false",
  });
  const list = h("div", { class: "palette-list", id: listId, role: "listbox", "aria-label": "Results" });
  const foot = h(
    "div",
    { class: "palette-foot" },
    h("span", null, h("kbd", { text: "↑" }), h("kbd", { text: "↓" }), " navigate"),
    h("span", null, h("kbd", { text: "↵" }), " run"),
    h("span", null, h("kbd", { text: "Esc" }), " close"),
    h("span", { class: "grow" }),
    h("span", { class: "muted", text: "Scenes activate immediately" }),
  );
  const box = h(
    "div",
    { class: "palette", role: "dialog", "aria-modal": "true", "aria-label": "Command palette" },
    h("div", { class: "palette-search" }, icon("search", 18), input, h("kbd", { class: "palette-esc", text: "Esc" })),
    list,
    foot,
  );
  const overlay = h("div", { class: "modal-overlay palette-overlay" }, box);

  function close(restoreFocus = true) {
    if (closeActive !== close) return;
    closeActive = null;
    document.removeEventListener("keydown", onKey, true);
    overlay.remove();
    if (restoreFocus && previouslyFocused && document.contains(previouslyFocused)) previouslyFocused.focus();
  }

  function optionId(i: number): string {
    return `cf-palette-opt-${i}`;
  }

  function setActive(i: number, scroll = true) {
    if (results.length === 0) return;
    activeIdx = (i + results.length) % results.length;
    for (const el of list.querySelectorAll<HTMLElement>(".palette-item")) {
      const on = Number(el.dataset.idx) === activeIdx;
      el.classList.toggle("active", on);
      el.setAttribute("aria-selected", String(on));
      if (on) {
        input.setAttribute("aria-activedescendant", el.id);
        if (scroll) el.scrollIntoView({ block: "nearest" });
      }
    }
  }

  function execute(cmd: Command) {
    close();
    cmd.run();
  }

  function render() {
    const q = input.value.trim();
    results = all
      .map((c) => ({ c, s: score(q, c.label, c.keywords) }))
      .filter((x) => x.s > 0)
      .sort((a, b) => (q ? b.s - a.s : 0))
      .map((x) => x.c);
    if (q) results = results.slice(0, 40);
    activeIdx = 0;
    mount(list);
    if (results.length === 0) {
      list.appendChild(
        h("div", { class: "palette-empty" }, icon("search", 22), h("div", { text: `No matches for “${q}”` }), h("div", { class: "muted small", text: "Try a page name, a scene, an effect or an action like “pause”." })),
      );
      input.removeAttribute("aria-activedescendant");
      return;
    }
    let lastGroup = "";
    results.forEach((cmd, i) => {
      // When searching, results are ranked and shown flat with a type tag; otherwise grouped by section.
      if (!q && cmd.group !== lastGroup) {
        lastGroup = cmd.group;
        list.appendChild(h("div", { class: "palette-group", role: "presentation", text: cmd.group }));
      }
      list.appendChild(
        h(
          "div",
          {
            class: `palette-item ${cmd.active ? "is-live" : ""}`,
            id: optionId(i),
            role: "option",
            "aria-selected": "false",
            dataset: { idx: String(i) },
            onMouseMove: () => { if (activeIdx !== i) setActive(i, false); },
            onClick: () => execute(cmd),
          },
          h("span", { class: "palette-ico" }, icon(cmd.icon, 16)),
          h(
            "span",
            { class: "palette-text" },
            h("span", { class: "palette-label", text: cmd.label }),
            cmd.hint ? h("span", { class: "palette-hint", text: cmd.hint }) : null,
          ),
          cmd.swatch ? h("span", { class: "palette-swatch", style: { background: cmd.swatch } }) : null,
          q ? h("span", { class: "palette-tag", text: cmd.group === "Quick actions" ? "Action" : cmd.group === "Go to" ? "Page" : cmd.group.replace(/s$/, "") }) : null,
        ),
      );
    });
    setActive(0);
  }

  function onKey(e: KeyboardEvent) {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      close();
    } else if (e.key === "ArrowDown" || (e.key === "n" && e.ctrlKey)) {
      e.preventDefault();
      setActive(activeIdx + 1);
    } else if (e.key === "ArrowUp" || (e.key === "p" && e.ctrlKey)) {
      e.preventDefault();
      setActive(activeIdx - 1);
    } else if (e.key === "Home" && e.target !== input) {
      e.preventDefault();
      setActive(0);
    } else if (e.key === "Enter") {
      e.preventDefault();
      const cmd = results[activeIdx];
      if (cmd) execute(cmd);
    } else if (e.key === "Tab") {
      // keep focus trapped in the search field
      e.preventDefault();
      input.focus();
    } else if (e.key.toLowerCase() === "k" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      close();
    }
  }

  overlay.addEventListener("mousedown", (e) => {
    if (e.target === overlay) close();
  });
  input.addEventListener("input", render);
  document.addEventListener("keydown", onKey, true);
  closeActive = close;
  document.body.appendChild(overlay);
  render();
  input.focus();
}

// ------------------------------------------------------------------ shortcuts help

function keys(...parts: string[]): HTMLElement {
  const el = h("span", { class: "kbd-group" });
  parts.forEach((p, i) => {
    if (i > 0) el.appendChild(h("span", { class: "kbd-plus", text: "+" }));
    el.appendChild(h("kbd", { text: p }));
  });
  return el;
}

export function openShortcuts(): void {
  if (closeActive) closeActive();
  const section = (title: string, rows: Array<[HTMLElement, string]>) =>
    h(
      "section",
      { class: "shortcut-section" },
      h("h4", { text: title }),
      ...rows.map(([k, label]) => h("div", { class: "shortcut-row" }, h("span", { text: label }), k)),
    );
  const body = h(
    "div",
    { class: "shortcut-grid" },
    section("Global", [
      [keys(MOD_KEY, "K"), "Open command palette"],
      [keys("?"), "Show this help"],
      [keys("Esc"), "Close dialog / palette"],
    ]),
    section("Dashboard transport", [
      [keys("Space"), "Pause / resume playback"],
      [keys("B"), "Toggle blackout"],
    ]),
    section("Effect designer", [
      [keys(MOD_KEY, "S"), "Save the draft effect"],
    ]),
    section("Spaces editor", [
      [keys("W"), "Move gizmo"],
      [keys("E"), "Rotate gizmo"],
      [keys("R"), "Scale gizmo"],
      [keys("F"), "Frame selection"],
      [keys(MOD_KEY, "D"), "Duplicate selection"],
      [keys(MOD_KEY, "Z"), "Undo"],
      [keys(MOD_KEY, "Shift", "Z"), "Redo"],
      [keys("Del"), "Remove selected placement"],
      [keys("Esc"), "Cancel placing / clear selection"],
    ]),
  );
  modal({ title: "Keyboard shortcuts", body, wide: true });
}
