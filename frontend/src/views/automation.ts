import { api, apiBlob, apiPostRaw, clearApiToken, getApiToken, setApiToken } from "../api";
import { clone, h, mount } from "../dom";
import { icon } from "../icons";
import { errorMessage, store } from "../store";
import {
  badge,
  btn,
  card,
  checkbox,
  confirmDialog,
  downloadText,
  errorBox,
  iconBtn,
  labeled,
  modal,
  numberInput,
  readFileText,
  sectionHead,
  selectEl,
  textInput,
  toast,
} from "../ui";

const TABS = [
  { id: "playlists", label: "Playlists", icon: "list" },
  { id: "schedules", label: "Schedules", icon: "clock" },
  { id: "mqtt", label: "MQTT", icon: "wifi" },
  { id: "engine", label: "Engine", icon: "sliders" },
  { id: "config", label: "Backup & config", icon: "download" },
];

function openPlaylistModal(existing?: any): void {
  const isEdit = !!existing;
  const draft: any = existing ? clone(existing) : { name: "", loop: true, mode: "sequential", jitter: 0, seed: null, items: [] };
  draft.mode = draft.mode || "sequential";
  draft.jitter = draft.jitter || 0;
  const err = h("div");
  const itemsBox = h("div", { class: "stack" });
  const renderItems = () => {
    mount(itemsBox);
    if (draft.items.length === 0) itemsBox.appendChild(h("p", { class: "muted small", text: "No items yet. Add scenes in playback order." }));
    draft.items.forEach((item: any, i: number) => {
      itemsBox.appendChild(
        h(
          "div",
          { class: "playlist-edit-row" },
          h("span", { class: "layer-index", text: String(i + 1) }),
          selectEl(store.entities.scenes.map((s) => ({ value: s.id, label: s.name })), item.scene_id, (v) => {
            item.scene_id = v;
          }),
          numberInput(item.duration_s, { min: 0.1, max: 86400, step: 0.5, onInput: (v) => (item.duration_s = v) }),
          h("span", { class: "muted small", text: "sec" }),
          iconBtn("arrowUp", "Move up", () => {
            if (i === 0) return;
            [draft.items[i - 1], draft.items[i]] = [draft.items[i], draft.items[i - 1]];
            renderItems();
          }),
          iconBtn("arrowDown", "Move down", () => {
            if (i === draft.items.length - 1) return;
            [draft.items[i + 1], draft.items[i]] = [draft.items[i], draft.items[i + 1]];
            renderItems();
          }),
          iconBtn("trash", "Remove", () => {
            draft.items.splice(i, 1);
            renderItems();
          }),
        ),
      );
    });
  };
  renderItems();
  const addBtn = btn("Add scene", {
    icon: "plus",
    small: true,
    variant: "ghost",
    disabled: store.entities.scenes.length === 0,
    onClick: () => {
      draft.items.push({ scene_id: store.entities.scenes[0].id, duration_s: 10 });
      renderItems();
    },
  });
  const submit = async () => {
    try {
      mount(err);
      const payload = { name: draft.name, loop: draft.loop, mode: draft.mode, jitter: draft.jitter, seed: draft.seed ?? null, items: draft.items };
      if (isEdit) await api(`/playlists/${draft.id}`, { method: "PUT", body: { ...payload, id: draft.id } });
      else await api("/playlists", { body: payload });
      await store.refreshKind("playlists");
      toast(isEdit ? "Playlist saved" : "Playlist created", "success");
      m.close();
    } catch (e) {
      mount(err, errorBox(e));
    }
  };
  const body = h(
    "div",
    { class: "stack" },
    labeled("Playlist name", textInput(draft.name, { onInput: (v) => (draft.name = v) })),
    checkbox(draft.loop, (v) => (draft.loop = v), "Loop playlist"),
    h("div", { class: "form-grid" },
      labeled("Order", selectEl([{ value: "sequential", label: "Sequential" }, { value: "shuffle", label: "Shuffle (each scene once per cycle)" }], draft.mode, (v) => (draft.mode = v))),
      labeled("Duration jitter (%)", numberInput(Math.round(draft.jitter * 100), { min: 0, max: 100, step: 5, onInput: (v) => (draft.jitter = Math.max(0, Math.min(1, v / 100))) }), "Each item runs for its duration ± this many percent. 0 = exact."),
    ),
    h("div", { class: "field" }, h("span", { class: "field-label", text: "Items" }), itemsBox, addBtn),
    err,
  );
  const m = modal({ title: isEdit ? `Edit playlist — ${existing.name}` : "New playlist", body, wide: true, footer: h("div", { class: "modal-actions" }, btn("Cancel", { variant: "ghost", onClick: () => m.close() }), btn(isEdit ? "Save playlist" : "Create playlist", { variant: "primary", icon: "check", onClick: submit })) });
}

function openScheduleModal(existing?: any): void {
  const isEdit = !!existing;
  const draft: any = existing
    ? clone(existing)
    : { name: "", enabled: true, scene_id: store.entities.scenes[0]?.id || "", times: [], days: [], timezone: "" };
  const err = h("div");
  const timesInput = textInput((draft.times || []).join(", "), { placeholder: "07:00, 18:30", mono: true });
  const dayNames = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
  const dayBoxes = h(
    "div",
    { class: "day-row" },
    dayNames.map((d, i) => checkbox((draft.days || []).includes(i), (v) => {
      const set = new Set<number>(draft.days || []);
      if (v) set.add(i);
      else set.delete(i);
      draft.days = [...set].sort();
    }, d)),
  );
  const submit = async () => {
    try {
      mount(err);
      const times = timesInput.value.split(",").map((s) => s.trim()).filter(Boolean);
      const payload = {
        name: draft.name,
        enabled: !!draft.enabled,
        scene_id: draft.scene_id,
        times,
        days: draft.days || [],
        timezone: draft.timezone || "",
      };
      if (isEdit) await api(`/schedules/${draft.id}`, { method: "PUT", body: { ...payload, id: draft.id } });
      else await api("/schedules", { body: payload });
      await store.refreshKind("schedules");
      await store.refreshDiagnostics();
      toast(isEdit ? "Schedule saved" : "Schedule created", "success");
      m.close();
    } catch (e) {
      mount(err, errorBox(e));
    }
  };
  const body = h(
    "div",
    { class: "stack" },
    h("div", { class: "form-grid" },
      labeled("Schedule name", textInput(draft.name, { onInput: (v) => (draft.name = v) })),
      labeled("Scene", selectEl(store.entities.scenes.map((s) => ({ value: s.id, label: s.name })), draft.scene_id, (v) => (draft.scene_id = v))),
      labeled("Times (24h HH:MM, comma separated)", timesInput, "Local times in the schedule timezone."),
      labeled("Timezone", textInput(draft.timezone || "", { onInput: (v) => (draft.timezone = v.trim()), placeholder: "City/Area (empty = engine timezone)", mono: true })),
    ),
    h("div", { class: "field" }, h("span", { class: "field-label", text: "Days" }), dayBoxes, h("span", { class: "field-hint", text: "Leave all unchecked to run every day." })),
    checkbox(draft.enabled, (v) => (draft.enabled = v), "Schedule enabled"),
    h("p", { class: "muted small", text: "Schedules trigger at the matching minute. Missed runs after downtime are not replayed." }),
    err,
  );
  const m = modal({ title: isEdit ? `Edit schedule — ${existing.name}` : "New schedule", body, wide: true, footer: h("div", { class: "modal-actions" }, btn("Cancel", { variant: "ghost", onClick: () => m.close() }), btn(isEdit ? "Save schedule" : "Create schedule", { variant: "primary", icon: "check", onClick: submit })) });
}

export function renderAutomation(root: HTMLElement): () => void {
  let disposed = false;
  let activeTab = "playlists";
  let diagTimer: number | null = null;

  const tabBar = h("div", { class: "tabs" });
  const content = h("div", { class: "tab-content" });

  const layout = h(
    "div",
    { class: "view automation" },
    sectionHead("Automation", "Playlists, time schedules, optional MQTT control, engine defaults and configuration backup."),
    tabBar,
    content,
  );
  mount(root, layout);

  function renderTabs() {
    mount(tabBar);
    for (const tab of TABS) {
      tabBar.appendChild(
        h(
          "button",
          { class: `tab ${activeTab === tab.id ? "active" : ""}`, onClick: () => { activeTab = tab.id; renderTabs(); renderContent(); } },
          icon(tab.icon, 15),
          h("span", { text: tab.label }),
        ),
      );
    }
  }

  function renderContent() {
    mount(content);
    if (activeTab === "playlists") renderPlaylists();
    else if (activeTab === "schedules") renderSchedules();
    else if (activeTab === "mqtt") renderMqtt();
    else if (activeTab === "engine") renderEngine();
    else renderConfig();
  }

  // ------------------------------------------------------------------ playlists

  function renderPlaylists() {
    const wrap = h("div", { class: "stack" });
    wrap.appendChild(
      h("div", { class: "row-between" }, h("p", { class: "muted", text: "Sequences of scenes with per-item durations. Playlists can loop." }), btn("New playlist", { icon: "plus", variant: "primary", onClick: () => openPlaylistModal() })),
    );
    const pls = store.entities.playlists;
    if (pls.length === 0) {
      wrap.appendChild(h("div", { class: "empty compact" }, h("h3", { text: "No playlists" }), h("p", { class: "muted", text: "Create a playlist to cycle through scenes automatically." })));
    }
    for (const pl of pls) {
      const playing = store.engine?.playlist_id === pl.id;
      wrap.appendChild(
        card(
          h(
            "div",
            { class: "card-head" },
            h("div", null, h("h3", { class: "card-title", text: pl.name }), h("div", { class: "muted small", text: `${(pl.items || []).length} scene${(pl.items || []).length === 1 ? "" : "s"} · ${pl.loop ? "loops" : "plays once"}${pl.mode === "shuffle" ? " · shuffled" : ""}${pl.jitter ? ` · ±${Math.round(pl.jitter * 100)}% timing` : ""}` })),
            h("div", { class: "row gap-sm" },
              playing ? badge(`playing · item ${(store.engine?.playlist_index ?? 0) + 1}`, "live") : null,
              playing ? iconBtn("arrowLeft", "Previous scene", async () => {
                try {
                  store.engine = await api("/engine/playlist/prev", { method: "POST" });
                  store.notifyEngine();
                  renderContent();
                } catch (e) {
                  toast(errorMessage(e), "error");
                }
              }) : null,
              playing ? iconBtn("arrowRight", "Next scene", async () => {
                try {
                  store.engine = await api("/engine/playlist/next", { method: "POST" });
                  store.notifyEngine();
                  renderContent();
                } catch (e) {
                  toast(errorMessage(e), "error");
                }
              }) : null,
              playing
                ? btn("Stop", { icon: "stop", small: true, variant: "danger", onClick: async () => {
                    try {
                      store.engine = await api("/engine/playlist/stop", { method: "POST" });
                      store.notifyEngine();
                      renderContent();
                    } catch (e) {
                      toast(errorMessage(e), "error");
                    }
                  } })
                : btn("Play", { icon: "play", small: true, variant: "primary", disabled: (pl.items || []).length === 0, onClick: async () => {
                    try {
                      store.engine = await api("/engine/playlist", { body: { playlist_id: pl.id } });
                      store.notifyEngine();
                      renderContent();
                    } catch (e) {
                      toast(errorMessage(e), "error");
                    }
                  } }),
              iconBtn("edit", "Edit playlist", () => openPlaylistModal(pl)),
              iconBtn("trash", "Delete playlist", async () => {
                if (!(await confirmDialog("Delete playlist?", `Delete “${pl.name}”?`, "Delete", true))) return;
                try {
                  await api(`/playlists/${pl.id}`, { method: "DELETE" });
                  await store.refreshKind("playlists");
                  renderContent();
                } catch (e) {
                  toast(errorMessage(e), "error");
                }
              }),
            ),
          ),
          h(
            "div",
            { class: "playlist-items" },
            (pl.items || []).map((it: any, i: number) =>
              h("div", { class: `playlist-item-row ${playing && store.engine?.playlist_index === i ? "current" : ""}` },
                h("span", { class: "layer-index", text: String(i + 1) }),
                h("span", { class: "chip-primary", text: store.byId("scenes", it.scene_id)?.name || it.scene_id }),
                h("span", { class: "muted small mono", text: `${it.duration_s}s` }),
              ),
            ),
          ),
        ),
      );
    }
    content.appendChild(wrap);
  }

  // ------------------------------------------------------------------ schedules

  function renderSchedules() {
    const wrap = h("div", { class: "stack" });
    wrap.appendChild(
      h("div", { class: "row-between" }, h("p", { class: "muted", text: "Activate a scene at local times of day. Timezone-aware; missed runs are skipped, not replayed." }), btn("New schedule", { icon: "plus", variant: "primary", onClick: () => openScheduleModal() })),
    );
    const rows = h("div", { class: "card table-wrap" });
    const schedules = store.entities.schedules;
    if (schedules.length === 0) {
      wrap.appendChild(h("div", { class: "empty compact" }, h("h3", { text: "No schedules" }), h("p", { class: "muted", text: "Create a schedule to start a scene at a specific time of day." })));
    } else {
      rows.appendChild(
        h("table", { class: "table" },
          h("thead", null, h("tr", null, h("th", { text: "Name" }), h("th", { text: "Scene" }), h("th", { text: "Times" }), h("th", { text: "Days" }), h("th", { text: "Timezone" }), h("th", { text: "Enabled" }), h("th", { text: "" }))),
          h("tbody", null, schedules.map((s: any) => h("tr", null,
            h("td", null, h("div", { class: "table-primary", text: s.name })),
            h("td", { text: store.byId("scenes", s.scene_id)?.name || s.scene_id }),
            h("td", { class: "mono", text: (s.times || []).join(", ") }),
            h("td", { class: "small", text: (s.days || []).length ? (s.days || []).map((d: number) => ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d]).join(" ") : "Every day" }),
            h("td", { class: "mono small", text: s.timezone || "engine default" }),
            h("td", null, checkbox(!!s.enabled, async (v) => {
              try {
                await api(`/schedules/${s.id}`, { method: "PUT", body: { ...s, enabled: v } });
                await store.refreshKind("schedules");
                await store.refreshDiagnostics();
                toast(v ? "Schedule enabled" : "Schedule disabled", "success", 1800);
              } catch (e) {
                toast(errorMessage(e), "error");
                renderContent();
              }
            })),
            h("td", null, h("div", { class: "row gap-sm" }, iconBtn("edit", "Edit schedule", () => openScheduleModal(s)), iconBtn("trash", "Delete schedule", async () => {
              if (!(await confirmDialog("Delete schedule?", `Delete “${s.name}”?`, "Delete", true))) return;
              try {
                await api(`/schedules/${s.id}`, { method: "DELETE" });
                await store.refreshKind("schedules");
                await store.refreshDiagnostics();
                renderContent();
              } catch (e) {
                toast(errorMessage(e), "error");
              }
            }))),
          ))),
        ),
      );
      wrap.appendChild(rows);
    }
    content.appendChild(wrap);
  }

  // ------------------------------------------------------------------ mqtt

  function renderMqtt() {
    const mq = clone(store.settings?.mqtt || {});
    const err = h("div");
    const statusBox = h("div", { class: "kv-grid" });
    const host = textInput(mq.host || "127.0.0.1", { onInput: (v) => (mq.host = v), mono: true });
    const port = numberInput(mq.port ?? 1883, { min: 1, max: 65535, step: 1, onInput: (v) => (mq.port = v) });
    const user = textInput(mq.username || "", { onInput: (v) => (mq.username = v) });
    const pass = textInput("", { onInput: (v) => (mq.password = v), placeholder: store.settings?.mqtt?.password_set ? "unchanged (stored)" : "not set", type: "password" });
    const prefix = textInput(mq.topic_prefix || "chromaflow", { onInput: (v) => (mq.topic_prefix = v), mono: true });
    const clientId = textInput(mq.client_id || "chromaflow", { onInput: (v) => (mq.client_id = v), mono: true });
    const hz = numberInput(mq.publish_hz ?? 1, { min: 0.1, max: 10, step: 0.1, onInput: (v) => (mq.publish_hz = v) });
    const enabled = checkbox(!!mq.enabled, (v) => (mq.enabled = v));
    const haOn = checkbox(!!mq.ha_discovery, (v) => (mq.ha_discovery = v));
    const haPrefix = textInput(mq.ha_discovery_prefix || "homeassistant", { onInput: (v) => (mq.ha_discovery_prefix = v), mono: true });

    const save = async () => {
      try {
        mount(err);
        const payload: any = { ...mq };
        if (!pass.value) delete payload.password;
        else payload.password = pass.value;
        delete payload.password_set;
        store.settings = await api("/settings", { method: "PUT", body: { mqtt: payload } });
        store.notify("settings");
        toast("MQTT settings saved", "success");
        await store.refreshDiagnostics().catch(() => {});
        renderContent();
      } catch (e) {
        mount(err, errorBox(e));
      }
    };
    const body = h(
      "div",
      { class: "stack" },
      h("div", { class: "stack" },
        h("div", { class: "form-grid" },
          labeled("Enable MQTT integration", enabled, "Optional control plane only — pixel transport stays DDP / E1.31."),
          labeled("Broker host", host),
          labeled("Broker port", port),
          labeled("Username", user),
          labeled("Password", pass, store.settings?.mqtt?.password_set ? "Leave empty to keep the stored password." : undefined),
          labeled("Topic prefix", prefix, "Topics become <prefix>/state, <prefix>/scene/set, etc."),
          labeled("Client ID", clientId),
          labeled("State publish rate (Hz)", hz),
          labeled("Home Assistant discovery", haOn, "Publishes retained entities (master brightness, blackout, pause, scene select, release). Turning it off removes them again."),
          labeled("Discovery prefix", haPrefix, "Must match Home Assistant's MQTT discovery prefix."),
        ),
        h("div", { class: "row gap" }, btn("Save MQTT settings", { icon: "save", variant: "primary", onClick: save }), h("span", { class: "muted small", text: "Changes take effect within a second." })),
        err,
      ),
      h("div", { class: "divider" }),
      h("h4", { class: "form-section", text: "Topic contract" }),
      h("pre", { class: "code-block", text: `${mq.topic_prefix || "chromaflow"}/availability    retained "online" / "offline" (LWT)
${mq.topic_prefix || "chromaflow"}/state           retained JSON state snapshot
${mq.topic_prefix || "chromaflow"}/scene/set       scene id, or "off" to stop
${mq.topic_prefix || "chromaflow"}/playlist/set    playlist id, or "off"
${mq.topic_prefix || "chromaflow"}/brightness/set  master brightness 0..100 (%)
${mq.topic_prefix || "chromaflow"}/pause/set       "on" / "off"
${mq.topic_prefix || "chromaflow"}/blackout/set    "on" / "off"
${mq.topic_prefix || "chromaflow"}/release/set     any payload releases all outputs
${mq.topic_prefix || "chromaflow"}/scene/active    retained active scene name or "off" (only with HA discovery)
${mq.ha_discovery_prefix || "homeassistant"}/<component>/<client-id>/<object>/config   retained discovery (only with HA discovery)` }),
      h("p", { class: "muted small", text: "Commands are ignored if retained, and the bridge never subscribes to its own state topics, preventing feedback loops." }),
      card(h("h3", { class: "card-title", text: "Bridge status" }), statusBox),
    );
    content.appendChild(body);
    const renderStatus = () => {
      const s = store.diagnostics?.mqtt || {};
      mount(statusBox);
      statusBox.appendChild(h("div", { class: "kv" }, h("span", { class: "kv-k muted small", text: "Connection" }), badge(s.connected ? "connected" : s.enabled ? "disconnected" : "disabled", s.connected ? "ok" : s.enabled ? "warn" : "muted")));
      statusBox.appendChild(h("div", { class: "kv" }, h("span", { class: "kv-k muted small", text: "Published" }), h("span", { class: "kv-v mono", text: String(s.published_count ?? 0) })));
      statusBox.appendChild(h("div", { class: "kv" }, h("span", { class: "kv-k muted small", text: "Commands handled" }), h("span", { class: "kv-v mono", text: String(s.commands_handled ?? 0) })));
      statusBox.appendChild(h("div", { class: "kv" }, h("span", { class: "kv-k muted small", text: "Last error" }), h("span", { class: "kv-v", text: s.last_error || "none" })));
    };
    renderStatus();
    store.refreshDiagnostics().then(renderStatus).catch(() => {});
    diagTimer = window.setInterval(() => {
      if (!disposed && activeTab === "mqtt") store.refreshDiagnostics().then(renderStatus).catch(() => {});
    }, 2000);
  }

  // ------------------------------------------------------------------ engine settings

  function renderEngine() {
    const s = store.settings || {};
    const patch: any = {
      target_fps: s.target_fps ?? 30,
      keepalive_hz: s.keepalive_hz ?? 1,
      timezone: s.timezone || "UTC",
      autoplay_scene_id: s.autoplay_scene_id || null,
      master_brightness: s.master_brightness ?? 1,
    };
    const err = h("div");
    const tzInput = textInput(patch.timezone, { onInput: (v) => (patch.timezone = v.trim()), mono: true, placeholder: "UTC" });
    const save = async () => {
      try {
        mount(err);
        store.settings = await api("/settings", { method: "PUT", body: { ...patch, autoplay_scene_id: patch.autoplay_scene_id || null } });
        store.notify("settings");
        toast("Engine settings saved", "success");
        await store.refreshEngine();
        renderContent();
      } catch (e) {
        mount(err, errorBox(e));
      }
    };
    content.appendChild(
      h("div", { class: "stack", style: { maxWidth: "760px" } },
        h("div", { class: "form-grid" },
          labeled("Target render rate (FPS)", numberInput(patch.target_fps, { min: 1, max: 120, step: 1, onInput: (v) => (patch.target_fps = v) }), "30 fps default; measured rate appears in Diagnostics."),
          labeled("Keepalive rate while paused (Hz)", numberInput(patch.keepalive_hz, { min: 0, max: 10, step: 0.1, onInput: (v) => (patch.keepalive_hz = v) }), "0 = send nothing while paused; receivers may time out their hold."),
          labeled("Engine timezone", tzInput, "IANA timezone used by schedules without their own timezone (e.g. America/Chicago)."),
          labeled("Autoplay scene after restart", selectEl([{ value: "", label: "None — stay idle after restart (default)" }, ...store.entities.scenes.map((sc) => ({ value: sc.id, label: sc.name }))], patch.autoplay_scene_id || "", (v) => (patch.autoplay_scene_id = v || null)), "Opt-in only. Restart does not activate outputs unless this is set."),
        ),
        h("div", { class: "row gap" }, btn("Save engine settings", { icon: "save", variant: "primary", onClick: save })),
        err,
        h("div", { class: "notice" }, icon("info", 16),
          h("div", null,
            h("strong", { text: "Render loop & device ownership" }),
            h("p", { class: "muted small", text: "One compositor owns each active endpoint. DDP and E1.31 are one-way UDP: successful send does not prove the receiver displayed the frame. A released device receives no ongoing frames. UDP multicast requires host networking in container deployments." }),
          ),
        ),
      ),
    );
  }

  // ------------------------------------------------------------------ config / backup

  function renderConfig() {
    let backups: any[] = [];
    const backupsBox = h("div", { class: "stack" });
    const renderBackups = () => {
      mount(backupsBox);
      if (backups.length === 0) backupsBox.appendChild(h("p", { class: "muted small", text: "No backups yet. Create one before risky changes or restores." }));
      for (const b of backups) {
        backupsBox.appendChild(
          h("div", { class: "backup-row" },
            icon("save", 16),
            h("div", { class: "grow" }, h("div", { class: "chip-primary mono", text: b.name }), h("div", { class: "muted small", text: `${Math.round((b.size / 1024) * 10) / 10} KB · ${new Date(b.modified * 1000).toLocaleString()}${b.media ? ` · ${b.media.assets} media file${b.media.assets === 1 ? "" : "s"}` : ""}` })),
            btn("Restore", { icon: "refresh", small: true, variant: "soft", onClick: async () => {
              if (!(await confirmDialog("Restore backup?", `Restore ${b.name}? Active playback will stop and current configuration will be replaced.`, "Restore"))) return;
              try {
                await api("/config/restore", { body: { name: b.name } });
                await store.refreshAll();
                await store.refreshEngine();
                toast("Backup restored", "success");
                renderContent();
              } catch (e) {
                toast(errorMessage(e), "error");
              }
            } }),
          ),
        );
      }
    };
    const loadBackups = async () => {
      try {
        backups = await api("/config/backups");
        renderBackups();
      } catch (e) {
        toast(errorMessage(e), "error");
      }
    };
    const exportConfig = async () => {
      try {
        const cfg = await api("/config/export");
        downloadText(`chromaflow-export-${new Date().toISOString().slice(0, 10)}.json`, JSON.stringify(cfg, null, 2));
        toast("Configuration exported (no credentials included)", "success");
      } catch (e) {
        toast(errorMessage(e), "error");
      }
    };
    const exportArchive = async () => {
      try {
        const blob = await apiBlob("/config/export?media=true");
        const url = URL.createObjectURL(blob);
        const a = h("a", { href: url, download: `chromaflow-export-${new Date().toISOString().slice(0, 10)}.zip` });
        document.body.appendChild(a);
        a.click();
        a.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
        toast("Configuration and media exported (no credentials included)", "success");
      } catch (e) {
        toast(errorMessage(e), "error");
      }
    };
    const importArchive = () => {
      const file = h("input", { type: "file", accept: ".zip,application/zip" });
      const report = h("div", { class: "import-report" });
      let validated: File | null = null;
      const send = async (dry: boolean) => {
        const f = file.files?.[0];
        if (!f) throw new Error("Choose a .zip export first.");
        const q = dry ? "dry_run=true" : "dry_run=false&confirm=true";
        return apiPostRaw(`/config/import-archive?${q}`, f);
      };
      const dry = async () => {
        try {
          mount(report);
          const plan = await send(true);
          validated = file.files?.[0] || null;
          mount(report,
            h("div", { class: "import-summary" },
              Object.entries(plan.counts || {}).map(([k, v]) => h("div", { class: "import-stat" }, h("span", { class: "label", text: k }), h("strong", { text: String(v) }))),
              h("div", { class: "import-stat" }, h("span", { class: "label", text: "media files" }), h("strong", { text: String(plan.media?.count ?? 0) })),
            ),
            ...(plan.warnings || []).map((w: string) => h("p", { class: "muted small", text: w })),
            h("p", { class: "muted small", text: "Dry run only — nothing was changed. Media files are added or replaced; files not in the archive are kept." }),
          );
        } catch (e) {
          mount(report, errorBox(e));
        }
      };
      const apply = async () => {
        try {
          mount(report);
          if (!validated || validated !== file.files?.[0]) throw new Error("Run the dry-run validation first.");
          const res = await send(false);
          await store.refreshAll();
          await store.refreshEngine();
          toast(`Archive imported (${(res.media?.new?.length ?? 0) + (res.media?.replaced?.length ?? 0)} media file(s) written)`, "success");
          m.close();
        } catch (e) {
          mount(report, errorBox(e));
        }
      };
      const m = modal({
        title: "Import archive (.zip)",
        body: h("div", { class: "stack" }, h("p", { class: "muted small", text: "A .zip export that includes uploaded images/GIFs. Everything (configuration graph and every image) is validated before anything changes; the active scene stops first if you apply." }), file, report),
        footer: h("div", { class: "modal-actions" }, btn("Cancel", { variant: "ghost", onClick: () => m.close() }), btn("Validate (dry run)", { icon: "eye", onClick: dry }), btn("Apply import", { icon: "check", variant: "primary", onClick: apply })),
        wide: true,
      });
    };
    const doBackup = async () => {
      try {
        const res = await api("/config/backup", { method: "POST" });
        backups = res.backups || [];
        renderBackups();
        toast(`Backup created: ${res.name}`, "success");
      } catch (e) {
        toast(errorMessage(e), "error");
      }
    };
    const importConfig = () => {
      const ta = h("textarea", { class: "input textarea mono", rows: 10, placeholder: "Paste ChromaFlow export JSON…" });
      const file = h("input", { type: "file", accept: ".json,application/json" });
      file.addEventListener("change", async () => {
        if (file.files?.[0]) ta.value = await readFileText(file.files[0]);
      });
      const report = h("div", { class: "import-report" });
      let raw: any = null;
      let lastPlan: any = null;
      const dry = async () => {
        try {
          mount(report);
          raw = JSON.parse(ta.value);
          lastPlan = await api("/config/import", { body: { config: raw, dry_run: true } });
          mount(report,
            h("div", { class: "import-summary" }, Object.entries(lastPlan.counts || {}).map(([k, v]) => h("div", { class: "import-stat" }, h("span", { class: "label", text: k }), h("strong", { text: String(v) })))),
            h("p", { class: "muted small", text: "Dry run only — nothing was changed. Export/import carries no credentials; existing secrets are preserved." }),
          );
        } catch (e) {
          mount(report, errorBox(e));
        }
      };
      const apply = async () => {
        try {
          mount(report);
          if (!lastPlan) throw new Error("Run the dry-run validation first.");
          raw = raw || JSON.parse(ta.value);
          const res = await api("/config/import", { body: { config: raw, dry_run: false, confirm: true } });
          await store.refreshAll();
          await store.refreshEngine();
          toast(`Configuration imported (${JSON.stringify(res.counts)})`, "success");
          m.close();
        } catch (e) {
          mount(report, errorBox(e));
        }
      };
      const m = modal({
        title: "Import configuration",
        body: h("div", { class: "stack" }, h("p", { class: "muted small", text: "Import is transactional: validation covers the whole graph before replacing configuration. The active scene stops first if you apply." }), ta, file, report),
        footer: h("div", { class: "modal-actions" }, btn("Cancel", { variant: "ghost", onClick: () => m.close() }), btn("Validate (dry run)", { icon: "eye", onClick: dry }), btn("Apply import", { icon: "check", variant: "primary", onClick: apply })),
        wide: true,
      });
    };

    content.appendChild(
      h("div", { class: "stack" },
        h("div", { class: "two-col" },
          card(
            h("h3", { class: "card-title", text: "Configuration export / import" }),
            h("p", { class: "muted small", text: "Versioned JSON export of devices, fixtures, spatial mappings, groups, effects, scenes, playlists, schedules and settings. Credentials are stripped." }),
            h("div", { class: "row gap wrap" }, btn("Export configuration", { icon: "download", variant: "soft", onClick: exportConfig }), btn("Import configuration", { icon: "upload", variant: "soft", onClick: importConfig })),
            h("p", { class: "muted small", text: "The JSON export has no image files. To move uploaded images/GIFs to another installation use the .zip export (configuration + media)." }),
            h("div", { class: "row gap wrap" }, btn("Export with media (.zip)", { icon: "download", variant: "soft", onClick: exportArchive }), btn("Import archive (.zip)", { icon: "upload", variant: "soft", onClick: importArchive })),
          ),
          card(
            h("h3", { class: "card-title", text: "Backups" }),
            h("p", { class: "muted small", text: "SQLite snapshots of the full configuration database, stored beside it under backups/. Uploaded media is saved next to each snapshot (.media.zip) and restored with it." }),
            h("div", { class: "row gap wrap" }, btn("Backup now", { icon: "save", variant: "primary", onClick: doBackup })),
            backupsBox,
          ),
        ),
        card(
          h("h3", { class: "card-title", text: "Remote access & API token" }),
          h("p", { class: "muted small", text: "Remote binding requires a server API token. Browser requests and WebSocket connections include the token below; it is stored only in this browser." }),
          (() => {
            const browserTok = textInput(getApiToken(), { type: "password", placeholder: "Token for this browser" });
            const serverTok = textInput("", { type: "password", placeholder: "New server API token (localhost only)" });
            const status = h("div");
            const saveBrowser = () => {
              setApiToken(browserTok.value.trim());
              status.appendChild(h("div", { class: "notice success" }, "Browser token saved; reloading…"));
              window.setTimeout(() => window.location.reload(), 500);
            };
            const setServer = async () => {
              try {
                mount(status);
                const tok = serverTok.value.trim();
                if (!tok) throw new Error("Enter a server token first");
                await api("/settings", { method: "PUT", body: { api_token: tok } });
                setApiToken(tok);
                toast("Server API token set", "success");
                window.setTimeout(() => window.location.reload(), 500);
              } catch (e) {
                mount(status, errorBox(e));
              }
            };
            const clear = () => { clearApiToken(); window.setTimeout(() => window.location.reload(), 200); };
            return h("div", { class: "stack" },
              labeled("Token for this browser", browserTok, "Sent as X-API-Token and ws ?token=. Required when ChromaFlow is bound beyond loopback."),
              h("div", { class: "row gap wrap" },
                btn("Save browser token", { icon: "check", variant: "soft", onClick: saveBrowser }),
                btn("Clear browser token", { icon: "trash", variant: "ghost", onClick: clear }),
              ),
              labeled("Set server API token", serverTok, "Configures the server-side token (requests must already be authorized, e.g. from localhost)."),
              h("div", { class: "row gap wrap" }, btn("Set token on server", { icon: "lock", variant: "soft", onClick: setServer })),
              status,
            );
          })(),
        ),
        card(
          h("h3", { class: "card-title", text: "Security notes" }),
          h("ul", { class: "plain-list" },
            h("li", { text: "The service binds to 127.0.0.1 by default. Remote binding requires configuring an API token; non-loopback requests without the token are rejected." }),
            h("li", { text: "API and MQTT credentials are never exported and never returned by the settings endpoint." }),
            h("li", { text: "Preview endpoints never transmit frames; only explicit scene activation, playlists, test playback or schedules cause output." }),
          ),
        ),
      ),
    );
    loadBackups();
  }

  const unsub = store.subscribe((what) => {
    if (what === "settings" || what === "playlists" || what === "schedules") renderContent();
    else if (what === "all") renderContent();
  });

  renderTabs();
  renderContent();
  return () => {
    disposed = true;
    unsub();
    if (diagTimer) window.clearInterval(diagTimer);
  };
}
