import { api } from "../api";
import { h, mount } from "../dom";
import { icon } from "../icons";
import { errorMessage, store } from "../store";
import { badge, btn, card, errorBox, fmtTime, round, sectionHead, statusPill, timeAgo, toast } from "../ui";

function deviceTone(state: string): string {
  return state === "active" ? "live" : state === "error" ? "error" : state === "released" ? "muted" : state === "testing" ? "warn" : "neutral";
}

export function renderDiagnostics(root: HTMLElement): () => void {
  let disposed = false;
  const stats = h("div", { class: "diag-stats" });
  const deviceTable = h("div", { class: "table-wrap" });
  const engineInfo = h("div", { class: "kv-grid" });
  const mqttBox = h("div", { class: "kv-grid" });
  const schedulesBox = h("div", { class: "stack" });

  const layout = h(
    "div",
    { class: "view diagnostics" },
    sectionHead(
      "Diagnostics",
      "Engine timing, per-device packet counters and error state. UDP send success proves only kernel acceptance — never receiver display.",
      btn("Refresh now", { icon: "refresh", variant: "soft", onClick: () => refresh() }),
    ),
    stats,
    h("div", { class: "diag-grid" }, card(h("h3", { class: "card-title", text: "Engine" }), engineInfo), card(h("h3", { class: "card-title", text: "MQTT" }), mqttBox)),
    card(h("h3", { class: "card-title", text: "Devices & transport" }), deviceTable),
    card(h("h3", { class: "card-title", text: "Schedules" }), schedulesBox),
  );
  mount(root, layout);

  async function refresh() {
    try {
      await store.refreshDiagnostics();
      update();
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  }

  function statCard(label: string, value: string, sub?: string, tone = "") {
    return h(
      "div",
      { class: `stat-card ${tone}` },
      h("div", { class: "stat-label", text: label }),
      h("div", { class: "stat-value big", text: value }),
      sub ? h("div", { class: "stat-sub muted small", text: sub }) : null,
    );
  }

  function kv(k: string, v: any, mono = false) {
    return h("div", { class: "kv" }, h("span", { class: "kv-k muted small", text: k }), h("span", { class: `kv-v ${mono ? "mono" : ""}`, text: String(v ?? "—") }));
  }

  function update() {
    if (disposed) return;
    const d = store.diagnostics;
    const eng = d?.engine;
    mount(stats);
    if (!eng) {
      stats.appendChild(h("p", { class: "muted", text: "Collecting diagnostics…" }));
      return;
    }
    stats.appendChild(statCard("Measured render rate", `${round(eng.measured_fps ?? 0, 1)} fps`, `target ${eng.target_fps} fps`, "accent"));
    stats.appendChild(statCard("Frame time (avg)", `${round(eng.frame_ms_avg, 2)} ms`, `max ${round(eng.frame_ms_max, 2)} ms`));
    stats.appendChild(statCard("Frames rendered", String(eng.frames_rendered), `${eng.ticks} ticks`));
    stats.appendChild(statCard("Overruns", String(eng.overruns), "ticks behind 1.5× interval", eng.overruns ? "warn" : ""));
    stats.appendChild(statCard("Stale frames skipped", String(eng.stale_frames_skipped), "rate-limited, never queued"));
    stats.appendChild(statCard("Uptime", fmtTime(eng.uptime_s), eng.loop_running ? "render loop running" : "render loop stopped", eng.loop_running ? "ok" : "warn"));

    mount(engineInfo);
    engineInfo.appendChild(kv("Loop running", eng.loop_running ? "yes" : "no"));
    engineInfo.appendChild(kv("Active fixtures", eng.active_fixtures));
    engineInfo.appendChild(kv("Active devices", eng.active_devices));
    engineInfo.appendChild(kv("Geometry / config revision", eng.geometry_revision));
    engineInfo.appendChild(kv("Last loop error", eng.last_loop_error || "none"));
    engineInfo.appendChild(kv("Scheduler note", "Missed runs are skipped after restart; autoplay is opt-in."));

    mount(mqttBox);
    const mqtt = d.mqtt || {};
    mqttBox.appendChild(kv("Enabled", mqtt.enabled ? "yes" : "no"));
    mqttBox.appendChild(kv("Connected", mqtt.connected ? "yes" : "no"));
    mqttBox.appendChild(kv("Topic prefix", mqtt.topic_prefix || "—", true));
    mqttBox.appendChild(kv("Published states", mqtt.published_count ?? 0));
    mqttBox.appendChild(kv("Commands handled", mqtt.commands_handled ?? 0));
    mqttBox.appendChild(kv("Last error", mqtt.last_error || "none"));

    mount(deviceTable);
    const devices = d.devices || [];
    if (devices.length === 0) {
      deviceTable.appendChild(h("p", { class: "muted pad", text: "No devices configured." }));
    } else {
      deviceTable.appendChild(
        h(
          "table",
          { class: "table" },
          h(
            "thead",
            null,
            h(
              "tr",
              null,
              h("th", { text: "Device" }),
              h("th", { text: "State" }),
              h("th", { text: "Destination" }),
              h("th", { text: "Packets" }),
              h("th", { text: "Bytes" }),
              h("th", { text: "Frames" }),
              h("th", { text: "Skipped" }),
              h("th", { text: "Errors" }),
              h("th", { text: "Last send" }),
              h("th", { text: "Last error" }),
            ),
          ),
          h(
            "tbody",
            null,
            devices.map((row: any) => {
              const t = row.transport;
              return h(
                "tr",
                null,
                h("td", null, h("div", { class: "table-primary", text: row.name }), h("div", { class: "muted small mono", text: row.id })),
                h("td", null, badge(row.state, deviceTone(row.state))),
                h("td", { class: "mono small", text: `${row.protocol.toUpperCase()} ${row.host}:${row.port}` }),
                h("td", { class: "mono", text: t ? String(t.packets_sent) : "—" }),
                h("td", { class: "mono", text: t ? String(t.bytes_sent) : "—" }),
                h("td", { class: "mono", text: t ? String(t.frames_encoded) : "—" }),
                h("td", { class: "mono", text: t ? String(t.frames_skipped) : "—" }),
                h("td", null, t?.errors ? badge(String(t.errors), "error") : h("span", { class: "muted", text: "0" })),
                h("td", { class: "small muted", text: t ? timeAgo(t.last_send_at) : "—" }),
                h("td", { class: "small muted", text: t?.last_error || t?.resolve_error || "—" }),
              );
            }),
          ),
        ),
      );
    }

    mount(schedulesBox);
    const scheds = eng.schedules || [];
    if (scheds.length === 0) schedulesBox.appendChild(h("p", { class: "muted small", text: "No schedules configured." }));
    for (const s of scheds) {
      schedulesBox.appendChild(
        h(
          "div",
          { class: "schedule-row" },
          badge(s.enabled ? "enabled" : "disabled", s.enabled ? "ok" : "muted"),
          h("span", { class: "chip-primary", text: s.name }),
          h("span", { class: "muted small", text: `scene ${store.byId("scenes", s.scene_id)?.name || s.scene_id} · ${(s.times || []).join(", ") || "no times"}` }),
        ),
      );
    }

    if (eng.last_loop_error) {
      schedulesBox.appendChild(errorBox(`Engine error: ${eng.last_loop_error}`));
    }
    const s = d.state;
    if (s) {
      schedulesBox.appendChild(
        h("div", { class: "row gap wrap", style: { marginTop: "8px" } }, statusPill(s.playing ? (s.paused ? "paused" : s.blackout ? "blackout" : "playing") : "idle", s.playing ? (s.paused ? "warn" : "live") : "muted"), badge(`scene: ${s.active_scene_id || "none"}`, "neutral"), badge(`master ${Math.round((s.master_brightness ?? 1) * 100)}%`, "neutral")),
      );
    }
  }

  const unsub = store.subscribe(() => update());
  const timer = window.setInterval(() => {
    if (!disposed) store.refreshDiagnostics().then(update).catch(() => {});
  }, 1500);
  store.refreshDiagnostics().then(update).catch((e) => toast(errorMessage(e), "error"));
  return () => {
    disposed = true;
    unsub();
    window.clearInterval(timer);
  };
}
