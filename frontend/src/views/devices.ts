import { api } from "../api";
import { clone, h, mount } from "../dom";
import { icon } from "../icons";
import { errorMessage, store } from "../store";
import {
  badge,
  btn,
  card,
  checkbox,
  colorControl,
  confirmDialog,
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

let devices: any[] = [];
let disposed = false;
let reportHolder: HTMLElement | null = null;

const PROFILE_LABELS: Record<string, string> = {
  "pixel-rgb": "RGB pixels",
  "pixel-rgbw": "RGBW pixels",
  "point-rgb": "Single RGB emitter",
  "point-rgbw": "Single RGBW emitter",
  "custom-rgb": "Custom RGB",
  "custom-rgbw": "Custom RGBW",
};

const CHANNEL_ORDERS = ["RGB", "GRB", "BRG", "RBG", "GBR", "BGR"];

const FIXTURE_ROLE_OPTIONS = [
  { value: "auto", label: "Auto" },
  { value: "addressable", label: "Addressable" },
  { value: "matrix", label: "Matrix" },
  { value: "emitter", label: "Emitter" },
  { value: "wash", label: "Wash" },
  { value: "projector", label: "Projector" },
  { value: "accent", label: "Accent" },
  { value: "decorative", label: "Decorative" },
];

function profileOptions(channels: string) {
  return [
    { value: channels === "RGBW" ? "pixel-rgbw" : "pixel-rgb", label: PROFILE_LABELS[channels === "RGBW" ? "pixel-rgbw" : "pixel-rgb"] },
    { value: channels === "RGBW" ? "point-rgbw" : "point-rgb", label: PROFILE_LABELS[channels === "RGBW" ? "point-rgbw" : "point-rgb"] },
    { value: channels === "RGBW" ? "custom-rgbw" : "custom-rgb", label: PROFILE_LABELS[channels === "RGBW" ? "custom-rgbw" : "custom-rgb"] },
  ];
}

function defaultDevice() {
  return {
    name: "",
    protocol: "ddp",
    host: "",
    port: 4048,
    pixel_count: 60,
    channels: "RGB",
    output_enabled: true,
    offset_pixels: 0,
    payload_pixels: 0,
    destination_id: 1,
    push: true,
    universe: 1,
    universe_size: 510,
    channel_offset: 0,
    priority: 100,
    multicast: true,
    source_name: "ChromaFlow",
    termination: "terminate",
    gamma: 1.0,
    brightness_limit: 1.0,
    rgb_gains: [1.0, 1.0, 1.0],
    rgbw_extract: 1.0,
    channel_order: "RGB",
    rgbw_mode: "extract",
    release_mode: "release",
    max_fps: 0,
    tags: [],
  };
}

export function openDeviceModal(existing?: any, prefill?: Partial<any>, onSaved?: () => void): void {
  const isEdit = !!existing;
  const draft: any = { ...defaultDevice(), ...(existing ? clone(existing) : {}), ...(prefill || {}) };
  if (isEdit && existing.id) draft.id = existing.id;
  const errHost = h("div");
  const body = h("div", { class: "form-grid" });

  const render = () => {
    mount(body);
    body.appendChild(
      labeled("Name", textInput(draft.name, { onInput: (v) => (draft.name = v), placeholder: "Living room strip" }), undefined, "span-2"),
    );
    body.appendChild(
      labeled(
        "Protocol",
        selectEl(
          [
            { value: "ddp", label: "DDP — WLED / compatible" },
            { value: "sacn", label: "E1.31 / sACN" },
          ],
          draft.protocol,
          (v) => {
            if ((draft.port === 4048 || draft.port === 5568) && !isEdit) {
              draft.port = v === "ddp" ? 4048 : 5568;
            }
            draft.protocol = v;
            render();
          },
        ),
      ),
    );
    body.appendChild(
      labeled("Host / IP", textInput(draft.host, { onInput: (v) => (draft.host = v), placeholder: "192.168.1.50", mono: true })),
    );
    body.appendChild(
      labeled("UDP port", numberInput(draft.port, { onInput: (v) => (draft.port = v), min: 1, max: 65535, step: 1 })),
    );
    body.appendChild(
      labeled("Pixel count", numberInput(draft.pixel_count, { onInput: (v) => (draft.pixel_count = v), min: 1, step: 1 }), "Total logical pixels the device accepts."),
    );
    body.appendChild(
      labeled(
        "Color channels",
        selectEl(
          [
            { value: "RGB", label: "RGB (3 ch/pixel)" },
            { value: "RGBW", label: "RGBW (4 ch/pixel)" },
          ],
          draft.channels,
          (v) => {
            draft.channels = v;
            render();
          },
        ),
      ),
    );
    body.appendChild(
      labeled(
        "Output enabled",
        checkbox(draft.output_enabled, (v) => (draft.output_enabled = v), "Own the endpoint and allow transmission when a scene activates it"),
        "Disable to keep a device configured but released from any output.",
        "span-2",
      ),
    );

    if (draft.protocol === "ddp") {
      body.appendChild(h("h4", { class: "form-section", text: "DDP options" }));
      body.appendChild(labeled("Pixel offset", numberInput(draft.offset_pixels, { onInput: (v) => (draft.offset_pixels = v), min: 0, step: 1 }), "Start offset in the DDP buffer (pixels)."));
      body.appendChild(labeled("Pixels per packet", numberInput(draft.payload_pixels, { onInput: (v) => (draft.payload_pixels = v), min: 0, max: 480, step: 1 }), "0 = auto (480 RGB / 360 RGBW). Max payload 1440 bytes."));
      body.appendChild(labeled("Destination ID", numberInput(draft.destination_id, { onInput: (v) => (draft.destination_id = v), min: 1, max: 255, step: 1 }), "1 = default display."));
      body.appendChild(labeled("Push on final packet", checkbox(draft.push, (v) => (draft.push = v), "Set the DDP PUSH flag")));
    } else {
      body.appendChild(h("h4", { class: "form-section", text: "E1.31 / sACN options" }));
      body.appendChild(labeled("Start universe", numberInput(draft.universe, { onInput: (v) => (draft.universe = v), min: 1, max: 63999, step: 1 })));
      body.appendChild(labeled("Channels per universe", numberInput(draft.universe_size, { onInput: (v) => (draft.universe_size = v), min: 1, max: 512, step: 1 }), "510 keeps RGB pixels from crossing universe boundaries; use 512 for full-universe fixtures."));
      body.appendChild(labeled("Slot offset (first universe)", numberInput(draft.channel_offset, { onInput: (v) => (draft.channel_offset = v), min: 0, max: 511, step: 1 }), "Offset + channels per universe must be ≤ 512."));
      body.appendChild(labeled("Priority", numberInput(draft.priority, { onInput: (v) => (draft.priority = v), min: 0, max: 200, step: 1 })));
      body.appendChild(labeled("Source name", textInput(draft.source_name, { onInput: (v) => (draft.source_name = v), placeholder: "ChromaFlow" })));
      body.appendChild(labeled("Destination", checkbox(draft.multicast, (v) => (draft.multicast = v), "Multicast to per-universe sACN groups (unicast to host otherwise)"), "Multicast on Wi-Fi is lossy; unicast is more reliable for a single receiver."));
    }

    body.appendChild(h("h4", { class: "form-section", text: "Calibration & release" }));
    body.appendChild(labeled("Channel order", selectEl(CHANNEL_ORDERS.map((o) => ({ value: o, label: o })), draft.channel_order, (v) => (draft.channel_order = v)), "Wire order of RGB bytes sent to the receiver (e.g. GRB for many WS281x strips)."));
    body.appendChild(labeled("RGBW white handling", selectEl([
      { value: "extract", label: "Extract white (ChromavFlow computes W)" },
      { value: "none", label: "None (receiver adds white)" },
    ], draft.rgbw_mode, (v) => (draft.rgbw_mode = v)), "Only used when channels = RGBW. Avoid applying extraction twice."));
    body.appendChild(labeled("Gamma", numberInput(draft.gamma, { onInput: (v) => (draft.gamma = v), min: 0.1, max: 4, step: 0.05 }), "Applied after sRGB encoding; 1.0 leaves output unchanged."));
    body.appendChild(labeled("Brightness limit", numberInput(draft.brightness_limit, { onInput: (v) => (draft.brightness_limit = v), min: 0, max: 1, step: 0.05 })));
    const gains = Array.isArray(draft.rgb_gains) && draft.rgb_gains.length === 3 ? draft.rgb_gains : [1, 1, 1];
    body.appendChild(labeled("RGB calibration gains (R / G / B)", h("div", { class: "row gap-sm" },
      ["R", "G", "B"].map((label, i) =>
        h("span", { class: "row gap-sm", style: { alignItems: "center" } }, h("span", { class: "muted small", text: label }),
          numberInput(gains[i] ?? 1.0, { onInput: (v) => { const next = [...gains]; next[i] = v; draft.rgb_gains = next; }, min: 0, max: 2, step: 0.05 }))),
    ), "Linear-light per-channel trim (0–2, 1.0 = unity) applied before sRGB encoding to match LED/lens response.", "span-2"));
    if (draft.channels === "RGBW") {
      body.appendChild(labeled("RGBW white extraction", numberInput(draft.rgbw_extract, { onInput: (v) => (draft.rgbw_extract = v), min: 0, max: 1, step: 0.05 }), "Fraction of the RGB minimum moved into the white channel (0–1). Lower values reduce white contamination."));
    }
    body.appendChild(labeled("Maximum FPS", numberInput(draft.max_fps, { onInput: (v) => (draft.max_fps = v), min: 0, max: 240, step: 1 }), "0 = follow the engine target rate."));
    body.appendChild(labeled("On stop / release", selectEl([
      { value: "release", label: "Release — stop sending, receiver holds last frame" },
      { value: "black", label: "Black — send one zero frame, then release" },
      { value: "terminate", label: "Terminate — sACN termination packets (DDP: black frame)" },
    ], draft.release_mode, (v) => (draft.release_mode = v)), "UDP is one-way; receivers may time out their hold after the stream stops.", "span-2"));
  };
  render();

  const submit = async () => {
    try {
      mount(errHost);
      if (!draft.name.trim()) throw new Error("Name is required");
      if (!draft.host.trim()) throw new Error("Host / IP is required");
      const payload = { ...draft };
      if (isEdit) {
        await api(`/devices/${draft.id}`, { method: "PUT", body: payload });
      } else {
        delete payload.id;
        await api("/devices", { body: payload });
      }
      await store.refreshKind("devices");
      await store.refreshKind("fixtures");
      await store.refreshEngine();
      toast(isEdit ? "Device updated" : "Device added", "success");
      m.close();
      onSaved?.();
    } catch (e) {
      mount(errHost, errorBox(e));
    }
  };

  const footer = h(
    "div",
    { class: "modal-actions" },
    btn("Cancel", { variant: "ghost", onClick: () => m.close() }),
    btn(isEdit ? "Save device" : "Add device", { variant: "primary", icon: "check", onClick: submit }),
  );
  const m = modal({
    title: isEdit ? `Edit ${existing.name}` : "Add device",
    body: h("div", null, body, errHost),
    footer,
    wide: true,
  });
}

function openFixtureModal(device: any, existing?: any): void {
  const isEdit = !!existing;
  const draft: any = existing
    ? clone(existing)
    : {
        name: "",
        device_id: device.id,
        profile: device.channels === "RGBW" ? "pixel-rgbw" : "pixel-rgb",
        pixel_count: Math.max(1, device.pixel_count),
        start_pixel: 0,
        reverse: false,
        notes: "",
        role: "auto",
      };
  const errHost = h("div");
  const body = h("div", { class: "form-grid" });
  body.appendChild(labeled("Fixture name", textInput(draft.name, { onInput: (v) => (draft.name = v), placeholder: "Ceiling strip" }), undefined, "span-2"));
  body.appendChild(
    labeled(
      "Profile",
      selectEl(profileOptions(device.channels), draft.profile, (v) => {
        draft.profile = v;
        if (v.startsWith("point")) draft.pixel_count = 1;
      }),
      undefined,
      "span-2",
    ),
  );
  body.appendChild(
    labeled(
      "Role (Auto / Addressable / Matrix / Emitter / Wash / Projector / Accent / Decorative)",
      selectEl(FIXTURE_ROLE_OPTIONS, draft.role || "auto", (v) => (draft.role = v)),
      "How this fixture is treated spatially. Auto derives it from the profile and placement geometry; only Wash and Projector average a projected coverage area.",
      "span-2",
    ),
  );
  body.appendChild(labeled("Start pixel", numberInput(draft.start_pixel, { onInput: (v) => (draft.start_pixel = v), min: 0, step: 1 }), `Device has ${device.pixel_count} pixels.`));
  body.appendChild(labeled("Pixel count", numberInput(draft.pixel_count, { onInput: (v) => (draft.pixel_count = v), min: 1, step: 1 })));
  body.appendChild(
    labeled(
      "Reverse wire order",
      checkbox(draft.reverse, (v) => (draft.reverse = v), "First wire pixel is the last physical pixel"),
      "Maps the fixture’s wire index onto reversed physical geometry; useful for imported segments.",
      "span-2",
    ),
  );
  body.appendChild(labeled("Notes", textInput(draft.notes, { onInput: (v) => (draft.notes = v) }), undefined, "span-2"));

  const submit = async () => {
    try {
      mount(errHost);
      if (!draft.name.trim()) throw new Error("Name is required");
      if (isEdit) await api(`/fixtures/${draft.id}`, { method: "PUT", body: draft });
      else {
        const payload = { ...draft };
        delete payload.id;
        await api("/fixtures", { body: payload });
      }
      await store.refreshKind("fixtures");
      await store.refreshEngine();
      toast(isEdit ? "Fixture updated" : "Fixture added", "success");
      m.close();
    } catch (e) {
      mount(errHost, errorBox(e));
    }
  };
  const footer = h(
    "div",
    { class: "modal-actions" },
    btn("Cancel", { variant: "ghost", onClick: () => m.close() }),
    btn(isEdit ? "Save fixture" : "Add fixture", { variant: "primary", icon: "check", onClick: submit }),
  );
  const m = modal({
    title: isEdit ? `Edit fixture` : `Add fixture to ${device.name}`,
    body: h("div", null, body, errHost),
    footer,
  });
}

function openTestModal(dev: any): void {
  const draft: any = { mode: "fill", color: "#ffffff", pixel_index: 0, duration_s: 2.0 };
  const enabled = { value: !!dev.output_enabled };
  const errHost = h("div");
  const outHost = h("div", { class: "span-2" });
  const renderOutputState = () => {
    mount(
      outHost,
      h(
        "div",
        { class: "row gap-sm wrap", style: { alignItems: "center" } },
        badge(enabled.value ? "Output enabled" : "Output disabled", enabled.value ? "live" : "muted"),
        btn(enabled.value ? "Turn output OFF" : "Turn output ON", {
          icon: "power",
          variant: enabled.value ? "ghost" : "primary",
          small: true,
          onClick: async () => {
            try {
              mount(errHost);
              const next = !enabled.value;
              const saved = await api(`/devices/${dev.id}`, { method: "PUT", body: { ...dev, output_enabled: next } });
              enabled.value = next;
              Object.assign(dev, saved);
              await store.refreshKind("devices");
              await store.refreshEngine();
              toast(next ? `${dev.name} output ON` : `${dev.name} output OFF`, "success", 1800);
              renderOutputState();
            } catch (e) {
              mount(errHost, errorBox(e));
            }
          },
        }),
        h("span", { class: "muted small", text: enabled.value ? "Testing is still explicit and time-bounded." : "Tests auto-enable output when you press Start." }),
      ),
    );
  };
  renderOutputState();
  const body = h(
    "div",
    { class: "form-grid" },
    h("p", { class: "muted small span-2", text: "Explicit, bounded test playback. Nothing is sent until you press Start, and transmission stops after the chosen duration." }),
    outHost,
    labeled("Mode", selectEl([
      { value: "fill", label: "Fill whole device" },
      { value: "pixel", label: "Light one pixel" },
    ], draft.mode, (v) => (draft.mode = v))),
    labeled("Pixel index", numberInput(draft.pixel_index, { onInput: (v) => (draft.pixel_index = v), min: 0, step: 1 })),
    labeled("Color", colorControl("#ffffff", (v) => (draft.color = v)), undefined, "span-2"),
    labeled("Duration (seconds)", numberInput(draft.duration_s, { onInput: (v) => (draft.duration_s = v), min: 0.1, max: 10, step: 0.1 }), "Maximum 10 seconds; may be stopped early."),
    errHost,
  );
  const start = async () => {
    try {
      mount(errHost);
      if (!enabled.value) {
        const saved = await api(`/devices/${dev.id}`, { method: "PUT", body: { ...dev, output_enabled: true } });
        enabled.value = true;
        Object.assign(dev, saved);
        await store.refreshKind("devices");
        await store.refreshEngine();
        renderOutputState();
        toast(`${dev.name} output enabled for test`, "info", 1800);
      }
      const res = await api("/engine/test", { body: { device_id: dev.id, ...draft } });
      store.engine = res;
      store.notifyEngine();
      toast(`Test playback started on ${dev.name}`, "success");
      m.close();
    } catch (e) {
      mount(errHost, errorBox(e));
    }
  };
  const m = modal({
    title: `Identify / test — ${dev.name}`,
    body,
    footer: h("div", { class: "modal-actions" }, btn("Cancel", { variant: "ghost", onClick: () => m.close() }), btn("Start test", { variant: "primary", icon: "play", onClick: start })),
  });
}

function openSetupWizard(dev: any): void {
  const draft: any = clone(dev);
  const state = {
    pixel_index: 0,
    color: "#ffffff",
    duration_s: 4.0,
    walkTimer: null as number | null,
    walkIndex: 0,
    startedTest: false,
  };
  const errHost = h("div");
  const statusHost = h("div", { style: { display: "none" } });
  const orderHost = h("div", { class: "span-2" });
  const updateStatus = (msg: string, kind: "info" | "warn" | "error" | "success" = "info") => {
    statusHost.style.display = "";
    statusHost.className = "";
    mount(statusHost, h("div", { class: `notice ${kind === "info" ? "" : kind}` }, msg));
  };
  const stopWalk = () => {
    if (state.walkTimer !== null) {
      window.clearInterval(state.walkTimer);
      state.walkTimer = null;
    }
  };
  const stopTest = async (silent = false) => {
    stopWalk();
    try {
      store.engine = await api(`/engine/test?device_id=${encodeURIComponent(dev.id)}`, { method: "DELETE" });
      store.notifyEngine();
      if (!silent) updateStatus("Test stopped.", "info");
    } catch (e) {
      if (!silent) mount(errHost, errorBox(e));
    }
  };
  const saveDevice = async (patch: Partial<any>, successMsg?: string) => {
    try {
      mount(errHost);
      const saved = await api(`/devices/${dev.id}`, { method: "PUT", body: { ...draft, ...patch } });
      Object.assign(draft, saved);
      await store.refreshKind("devices");
      if (successMsg) toast(successMsg, "success", 1800);
      return saved;
    } catch (e) {
      mount(errHost, errorBox(e));
      return null;
    }
  };
  const sendTest = async (mode: "fill" | "pixel", color = state.color, index = state.pixel_index, duration = state.duration_s) => {
    try {
      mount(errHost);
      if (!draft.output_enabled) {
        const saved = await saveDevice({ output_enabled: true }, `${dev.name} output enabled for testing`);
        if (!saved) return;
        draft.output_enabled = true;
        rebuild();
      }
      store.engine = await api("/engine/test", { body: { device_id: dev.id, mode, color, pixel_index: index, duration_s: duration } });
      store.notifyEngine();
      state.startedTest = true;
      updateStatus(`${mode === "fill" ? "Fill" : `Pixel ${index}`} ${color} sent for ${duration}s — bounded test playback.`, "info");
    } catch (e) {
      mount(errHost, errorBox(e));
    }
  };
  const colorBtns = h("div", { class: "row gap-sm wrap" },
    [["#ff0000", "Red"], ["#00ff00", "Green"], ["#0000ff", "Blue"], ["#ffffff", "White"]].map(([hex, label]) =>
      h("button", {
        class: "btn ghost sm",
        onClick: () => { state.color = hex; colorInput.value = hex; sendTest("pixel", hex, state.pixel_index, state.duration_s); },
        title: `Light pixel ${state.pixel_index} ${label.toLowerCase()}`,
      }, h("span", { class: "swatch", style: { background: hex } }), h("span", { text: label })),
    ),
  );
  const colorInput = h("input", { type: "color", class: "color-picker", value: state.color });
  colorInput.addEventListener("input", () => (state.color = colorInput.value));
  const pixelInput = numberInput(0, { min: 0, max: Math.max(0, (dev.pixel_count || 1) - 1), step: 1, onInput: (v) => (state.pixel_index = Math.max(0, Math.min((dev.pixel_count || 1) - 1, Math.round(v)))) });
  const durationInput = numberInput(state.duration_s, { min: 0.1, max: 10, step: 0.1, onInput: (v) => (state.duration_s = Math.max(0.1, Math.min(10, v))) });
  const walkStatus = h("span", { class: "muted small mono" });

  const outputToggle = btn(draft.output_enabled ? "Release output (disable)" : "Enable output for testing", {
    icon: draft.output_enabled ? "stop" : "play",
    variant: draft.output_enabled ? "danger" : "soft",
    onClick: async () => {
      const en = !draft.output_enabled;
      stopWalk();
      if (!en) await stopTest(true);
      const saved = await saveDevice({ output_enabled: en });
      if (saved) {
        draft.output_enabled = en;
        toast(en ? `${dev.name} output enabled — testing is now explicit only` : `${dev.name} released (output disabled)`, en ? "info" : "success", 2600);
        rebuild();
      }
    },
  });

  const orderSel = selectEl(["RGB", "GRB", "BRG", "RBG", "GBR", "BGR"].map((v) => ({ value: v, label: v })), draft.channel_order || "RGB", async (v) => {
    const saved = await saveDevice({ channel_order: v });
    if (saved) {
      draft.channel_order = v;
      toast(`Channel order set to ${v}`, "success", 1600);
      rebuildOrder();
    }
  });

  const rebuildOrder = () => {
    mount(orderHost,
      labeled("Channel order calibration", orderSel, "Use the Red/Green/Blue buttons below: whichever single-color test looks wrong identifies the swap. Changing order is saved immediately and respects the receiver's wire mapping.", "span-2"),
    );
  };

  const body = h("div", { class: "stack" });
  const rebuild = () => {
    mount(body);
    mount(errHost);
    rebuildOrder();
    body.appendChild(
      h("div", { class: "stack" },
        h("p", { class: "muted small", text: `Guided setup for ${dev.name} (${dev.protocol.toUpperCase()} ${dev.host}:${dev.port}, ${dev.pixel_count} px, ${dev.channels}). Every test is bounded (max 10 s) and explicit; nothing is sent until you click a test button. Release the same endpoint in LedFx before enabling output here.` }),
        statusHost,
        h("div", { class: "row gap wrap" }, outputToggle,
          badge(draft.output_enabled ? "output enabled" : "output disabled", draft.output_enabled ? "warn" : "muted"),
          draft.rgbw_mode ? badge(`${draft.channels}·${draft.channel_order}`, "cyan") : null,
        ),
        h("div", { class: "form-grid" },
          labeled("1 · Output & channel order", h("div", { class: "row gap wrap" }, h("span", { class: "muted small", text: `Current order: ${draft.channel_order}` })), "Calibrate wiring before running colour effects.", "span-2"),
          orderHost,
          h("div", { class: "field span-2" }, h("span", { class: "field-label", text: "Signal check — press a color to light the selected pixel" }), colorBtns,
            h("span", { class: "field-hint", text: "Red should look red, Green green, Blue blue. If colors swap, adjust channel order above; if the whole strip lights unintended colors, stop and verify RGBW/pixel count." })),
          labeled("2 · Test pixel index", pixelInput, `0..${Math.max(0, (dev.pixel_count || 1) - 1)}`),
          labeled("Test color", colorInput),
          labeled("Bounded duration (s)", durationInput, "Maximum 10 seconds per command."),
        ),
        h("div", { class: "row gap wrap" },
          btn("Light pixel", { icon: "target", variant: "primary", onClick: () => sendTest("pixel", state.color, state.pixel_index, state.duration_s) }),
          btn("Fill device", { icon: "zap", variant: "soft", onClick: () => sendTest("fill", state.color, state.pixel_index, state.duration_s) }),
          btn("Stop test", { icon: "stop", variant: "ghost", onClick: () => stopTest() }),
        ),
        h("div", { class: "divider" }),
        h("div", { class: "stack" },
          h("h4", { class: "card-title", text: "3 · Start → end direction check" }),
          h("p", { class: "muted small", text: "Walks a white pixel from pixel 0 to the last pixel in steps (about 24 steps), so you can confirm wiring direction. Stops automatically; use Stop to end early." }),
          h("div", { class: "row gap wrap" },
            btn("Walk start → end", { icon: "play", variant: "soft", onClick: async () => {
              if (!draft.output_enabled) { updateStatus("Enable output first before running the direction check.", "warn"); return; }
              stopWalk();
              const n = Math.max(1, Number(draft.pixel_count) || 1);
              const step = Math.max(1, Math.ceil(n / 24));
              state.walkIndex = 0;
              const tick = async () => {
                if (state.walkIndex >= n) {
                  stopWalk();
                  walkStatus.textContent = "walk complete";
                  return;
                }
                walkStatus.textContent = `pixel ${state.walkIndex}/${n - 1}`;
                await sendTest("pixel", "#ffffff", state.walkIndex, 1.25);
                state.walkIndex += step;
              };
              await tick();
              if (state.walkIndex < n) state.walkTimer = window.setInterval(tick, 1400);
            } }),
            btn("Stop walk & test", { icon: "stop", variant: "ghost", onClick: () => { stopWalk(); walkStatus.textContent = "stopped"; void stopTest(); } }),
            walkStatus,
          ),
        ),
        h("div", { class: "divider" }),
        h("div", { class: "row gap wrap" },
          btn("Release device", { icon: "lock", variant: "danger", onClick: async () => {
            stopWalk();
            await stopTest(true);
            const saved = await saveDevice({ output_enabled: false }, `${dev.name} released (output disabled)`);
            if (saved) {
              draft.output_enabled = false;
              rebuild();
            }
          } }),
          h("span", { class: "muted small", text: "Release sends the configured stop/release policy and disables output; receiver timeout behavior varies." }),
        ),
        errHost,
      ),
    );
  };
  rebuild();
  const m = modal({
    title: `Setup wizard — ${dev.name}`,
    body,
    wide: true,
    footer: h("div", { class: "modal-actions" },
      btn("Close", { variant: "ghost", onClick: () => { stopWalk(); if (state.startedTest) void stopTest(true); m.close(); } }),
      btn("Done", { variant: "primary", icon: "check", onClick: () => { stopWalk(); if (state.startedTest) void stopTest(true); m.close(); } }),
    ),
  });
}

export async function openLedfxImport(): Promise<void> {
  const textarea = h("textarea", { class: "input textarea mono", rows: 8, placeholder: "Paste LedFx config.json here, or choose a file…" });
  const fileInput = h("input", { type: "file", accept: ".json,application/json", class: "file-input" });
  const overwrite = h("input", { type: "checkbox" });
  const reportTarget = h("div", { class: "import-report" });
  let lastDryRun: any = null;
  let rawConfig: any = null;

  fileInput.addEventListener("change", async () => {
    const f = fileInput.files?.[0];
    if (!f) return;
    textarea.value = await readFileText(f);
  });

  const readConfig = (): any => {
    const txt = textarea.value.trim();
    if (!txt) throw new Error("Paste a LedFx config.json export or choose a file first");
    try {
      return JSON.parse(txt);
    } catch (e: any) {
      throw new Error(`Invalid JSON: ${e.message}`);
    }
  };

  const renderReport = (plan: any) => {
    mount(reportTarget);
    reportTarget.appendChild(
      h(
        "div",
        { class: "import-summary" },
        h("div", { class: "import-stat" }, h("span", { class: "label", text: "Devices" }), h("strong", { text: String(plan.counts?.devices ?? 0) })),
        h("div", { class: "import-stat" }, h("span", { class: "label", text: "Fixtures" }), h("strong", { text: String(plan.counts?.fixtures ?? 0) })),
        h("div", { class: "import-stat" }, h("span", { class: "label", text: "Unsupported" }), h("strong", { text: String(plan.counts?.unsupported ?? 0) })),
        h("div", { class: "import-stat" }, h("span", { class: "label", text: "Skipped" }), h("strong", { text: String(plan.counts?.skipped ?? 0) })),
        h("div", { class: "import-stat" }, h("span", { class: "label", text: "LedFx version" }), h("strong", { text: String(plan.ledfx_version || "unknown") })),
      ),
    );
    const stat = (label: string, v: any) => h("div", { class: "import-stat" }, h("span", { class: "label", text: label }), h("strong", { text: String(v ?? 0) }));
    reportTarget.appendChild(
      h(
        "div",
        { class: "import-summary" },
        stat("Groups", plan.counts?.groups),
        stat("Palettes", plan.counts?.palettes),
        stat("Effects", plan.counts?.effects),
        stat("Scenes", plan.counts?.scenes),
        stat("Playlists", plan.counts?.playlists),
        stat("Audio settings", plan.counts?.audio),
        stat("Updated", plan.counts?.updated),
        stat("Unchanged", plan.counts?.unchanged),
      ),
    );
    if (plan.errors?.length) {
      reportTarget.appendChild(
        h("div", { class: "notice error" }, icon("warning", 16), h("div", null, h("strong", { text: "This import cannot be applied" }), h("ul", { class: "plain-list" }, plan.errors.map((w: string) => h("li", { text: w }))))),
      );
    }
    if (plan.audio) {
      const a = plan.audio;
      const changes = Object.entries(a.patch || {}).map(([k, v]) => `${k}=${v}`).join(", ") || "no changes";
      reportTarget.appendChild(
        h("div", { class: "notice" }, icon("info", 16), h("span", { text: `Audio settings (${a.status}): ${changes}. Capture stays disabled${a.ignored?.length ? `; not carried over: ${a.ignored.join(", ")}` : ""}.` })),
      );
    }
    if (plan.scene_report?.length) {
      reportTarget.appendChild(
        h(
          "div",
          { class: "import-plan" },
          h("h4", { text: "Scenes (imported inactive)" }),
          h(
            "table",
            { class: "table compact" },
            h("thead", null, h("tr", null, h("th", { text: "LedFx scene" }), h("th", { text: "Result" }), h("th", { text: "Assignments" }), h("th", { text: "Ignored" }), h("th", { text: "Skipped" }))),
            h(
              "tbody",
              null,
              plan.scene_report.map((r: any) =>
                h(
                  "tr",
                  null,
                  h("td", { text: r.name }),
                  h("td", null, badge(r.status || "?", r.status === "skipped" || r.status === "conflict" ? "warn" : "cyan")),
                  h("td", { class: "mono", text: String(r.assignments) }),
                  h("td", { class: "mono", text: String(r.ignored) }),
                  h("td", { class: "small muted", text: r.skipped?.length ? `${r.skipped.length} (see warnings)` : "—" }),
                ),
              ),
            ),
          ),
        ),
      );
    }
    if (plan.playlist_report?.length) {
      reportTarget.appendChild(
        h(
          "div",
          { class: "import-plan" },
          h("h4", { text: "Playlists" }),
          h(
            "ul",
            { class: "plain-list" },
            plan.playlist_report.map((r: any) => h("li", null, h("strong", { text: r.name }), ` — ${r.status}, ${r.items} scene(s)`, r.dropped?.length ? ` · ${r.dropped.length} note(s) in warnings` : "")),
          ),
        ),
      );
    }
    if (plan.effect_notes?.length) {
      reportTarget.appendChild(
        h(
          "details",
          { class: "notice" },
          h("summary", { text: `${plan.effect_notes.length} imported effect(s) are approximations or drop settings` }),
          h(
            "ul",
            { class: "plain-list" },
            plan.effect_notes.map((n: any) => h("li", null, h("code", { text: n.id }), ` — ${[...(n.notes || []), n.ignored?.length ? `not carried over: ${n.ignored.join(", ")}` : ""].filter(Boolean).join("; ")}`)),
          ),
        ),
      );
    }
    if (plan.applied) {
      reportTarget.appendChild(h("div", { class: "notice success" }, icon("check", 16), h("span", { text: `Applied — ${JSON.stringify(plan.applied_counts || {})}. Imported devices are configured and inactive until you activate a scene.` })));
    }
    if (plan.warnings?.length) {
      reportTarget.appendChild(
        h(
          "div",
          { class: "notice warn" },
          icon("warning", 16),
          h("div", null, h("strong", { text: `Warnings (${plan.warnings.length})` }), h("ul", { class: "plain-list" }, plan.warnings.map((w: string) => h("li", { text: w })))),
        ),
      );
    }
    if (plan.unsupported?.length) {
      reportTarget.appendChild(
        h(
          "div",
          { class: "notice error" },
          icon("warning", 16),
          h(
            "div",
            null,
            h("strong", { text: "Unsupported / incompatible devices" }),
            h(
              "ul",
              { class: "plain-list" },
              plan.unsupported.map((u: any) => h("li", null, h("code", { text: `${u.id} (${u.type})` }), ` — ${u.reason}`)),
            ),
          ),
        ),
      );
    }
    if (plan.skipped?.length) {
      reportTarget.appendChild(
        h(
          "div",
          { class: "notice" },
          icon("info", 16),
          h(
            "div",
            null,
            h("strong", { text: "Skipped" }),
            h("ul", { class: "plain-list" }, plan.skipped.map((s: any) => h("li", null, h("code", { text: s.id }), ` — ${s.reason}`))),
          ),
        ),
      );
    }
    if (plan.devices?.length) {
      reportTarget.appendChild(
        h(
          "div",
          { class: "import-plan" },
          h("h4", { text: "Devices to import" }),
          h(
            "table",
            { class: "table compact" },
            h("thead", null, h("tr", null, h("th", { text: "ID" }), h("th", { text: "Name" }), h("th", { text: "Protocol" }), h("th", { text: "Endpoint" }), h("th", { text: "Pixels" }), h("th", { text: "Details" }))),
            h(
              "tbody",
              null,
              plan.devices.map((d: any) =>
                h(
                  "tr",
                  null,
                  h("td", { class: "mono small", text: d.id }),
                  h("td", { text: d.name }),
                  h("td", null, badge(d.protocol.toUpperCase(), d.protocol === "ddp" ? "cyan" : "violet")),
                  h("td", { class: "mono small", text: `${d.host}:${d.port}` }),
                  h("td", { class: "mono", text: String(d.pixel_count) }),
                  h(
                    "td",
                    { class: "small muted" },
                    d.protocol === "sacn"
                      ? `universe ${d.universe} · size ${d.universe_size} · ${d.multicast ? "multicast" : "unicast"}`
                      : `offset ${d.offset_pixels} · dest ${d.destination_id}`,
                  ),
                ),
              ),
            ),
          ),
          h("h4", { text: "Fixtures to import" }),
          h(
            "table",
            { class: "table compact" },
            h("thead", null, h("tr", null, h("th", { text: "Name" }), h("th", { text: "Device" }), h("th", { text: "Range" }), h("th", { text: "Reverse" }), h("th", { text: "Notes" }))),
            h(
              "tbody",
              null,
              plan.fixtures.map((f: any) =>
                h(
                  "tr",
                  null,
                  h("td", { text: f.name }),
                  h("td", { class: "mono small", text: f.device_id }),
                  h("td", { class: "mono", text: `${f.start_pixel} … ${f.start_pixel + f.pixel_count - 1}` }),
                  h("td", null, f.reverse ? badge("reversed", "warn") : h("span", { class: "muted", text: "—" })),
                  h("td", { class: "small muted", text: f.notes || "" }),
                ),
              ),
            ),
          ),
        ),
      );
    }
    if (!plan.devices?.length) {
      reportTarget.appendChild(h("p", { class: "muted", text: "No new devices would be imported (already imported devices are reused)." }));
    }
  };

  const dryRun = async () => {
    try {
      mount(reportTarget);
      rawConfig = readConfig();
      const plan = await api("/integrations/ledfx/import", { body: { config: rawConfig, dry_run: true, overwrite: overwrite.checked } });
      lastDryRun = plan;
      renderReport(plan);
    } catch (e) {
      mount(reportTarget, errorBox(e));
    }
  };

  const apply = async () => {
    try {
      const cfg = rawConfig ?? readConfig();
      if (!lastDryRun) throw new Error("Run the dry-run preview first so you can review the mapping.");
      if (!(await confirmImport(lastDryRun))) return;
      const plan = await api("/integrations/ledfx/import", { body: { config: cfg, dry_run: false, confirm: true, overwrite: overwrite.checked } });
      lastDryRun = plan;
      renderReport(plan);
      await store.refreshAll();
      await store.refreshEngine();
      toast("LedFx import applied — outputs are not started automatically", "success");
    } catch (e) {
      mount(reportTarget, errorBox(e));
    }
  };

  const audit = async () => {
    const holder = h("pre", { class: "code-block", text: "Scanning…" });
    const m2 = modal({ title: "LedFx audit on this host (read-only)", body: holder });
    try {
      const res = await api("/integrations/ledfx/audit");
      holder.textContent = JSON.stringify(res, null, 2);
    } catch (e) {
      holder.textContent = errorMessage(e);
    }
    m2;
  };

  const body = h(
    "div",
    { class: "stack" },
    h("div", { class: "notice" }, icon("info", 16), h("span", { text: "Import never transmits frames and never starts output. Review the dry-run report; unsupported or ambiguous devices, scenes and effects are listed rather than guessed. Credentials in the LedFx export are ignored." })),
    h("div", { class: "row gap wrap" }, h("label", { class: "file-label" }, icon("upload", 16), h("span", { text: "Choose config.json" }), fileInput), h("label", { class: "check" }, overwrite, h("span", { text: "Update previously imported items that differ" })), btn("Audit this host", { icon: "search" as any, variant: "ghost", small: true, onClick: audit })),
    textarea,
    h("div", { class: "modal-actions sticky-inline" }, btn("Preview import (dry run)", { icon: "eye", variant: "soft", onClick: dryRun }), btn("Apply import…", { icon: "check", variant: "primary", onClick: apply })),
    reportTarget,
  );
  const m = modal({ title: "Import from LedFx", body, wide: true, xl: true });
  reportHolder = reportTarget;
  m.el.addEventListener("remove", () => {
    if (reportHolder === reportTarget) reportHolder = null;
  });
}

async function confirmImport(plan: any): Promise<boolean> {
  return new Promise((resolve) => {
    const m = modal({
      title: "Apply LedFx import?",
      body: h(
        "div",
        { class: "stack" },
        h("p", { text: `This will add ${plan.counts?.devices ?? 0} devices, ${plan.counts?.fixtures ?? 0} fixtures, ${plan.counts?.groups ?? 0} groups, ${plan.counts?.palettes ?? 0} palettes, ${plan.counts?.effects ?? 0} effects, ${plan.counts?.scenes ?? 0} scenes and ${plan.counts?.playlists ?? 0} playlists${plan.counts?.audio ? " and the audio settings subset" : ""} to ChromaFlow (${plan.counts?.updated ?? 0} existing items updated, ${plan.counts?.unchanged ?? 0} unchanged).` }),
        h("p", { class: "muted", text: "Nothing is activated and no UDP output is sent: devices stay output-disabled, scenes and playlists are stored inactive, audio capture stays disabled. Unsupported items remain unimported." }),
      ),
      footer: h(
        "div",
        { class: "modal-actions" },
        btn("Cancel", {
          variant: "ghost",
          onClick: () => {
            m.close();
            resolve(false);
          },
        }),
        btn("Apply import", {
          variant: "primary",
          icon: "check",
          onClick: () => {
            m.close();
            resolve(true);
          },
        }),
      ),
      onClose: () => resolve(false),
    });
  });
}

export async function openDiscoverModal(): Promise<void> {
  const holder = h("div", { class: "stack" }, h("p", { class: "muted", text: "Browsing mDNS for _wled._tcp services and probing /json/info (HTTP management API). No UDP lighting packets are sent during discovery." }));
  const m = modal({ title: "Discover WLED devices", body: holder, wide: true });
  try {
    const res = await api("/devices/discover", { body: { timeout_s: 2.5 } });
    mount(holder);
    holder.appendChild(h("p", { class: "muted small", text: `Listening ${res.timeout_s}s · found ${res.devices.length} device(s).` }));
    if (res.errors?.length) holder.appendChild(errorBox(res.errors.join("; ")));
    if (res.devices.length === 0) {
      holder.appendChild(h("div", { class: "empty compact" }, h("h3", { text: "No WLED devices answered" }), h("p", { class: "muted", text: "WLED advertises _wled._tcp via mDNS. If discovery is blocked on your network segment, add the device manually with its IP address." })));
    }
    for (const d of res.devices) {
      const info = d.info || {};
      holder.appendChild(
        h(
          "div",
          { class: "discover-row" },
          swatchFromHex("#2dd4bf", 34),
          h(
            "div",
            { class: "grow" },
            h("div", { class: "discover-name", text: d.name || d.host || "WLED" }),
            h("div", { class: "muted small mono", text: `${d.host || "?"} · HTTP ${d.http_port || 80}${info.reachable ? ` · WLED ${info.version || "?"} · ${info.name || ""}` : " · HTTP probe failed"}` }),
            d.properties?.mac ? h("div", { class: "muted small mono", text: `MAC ${d.properties.mac}` }) : null,
          ),
          btn("Add device", {
            icon: "plus",
            variant: "primary",
            small: true,
            onClick: () => {
              m.close();
              const count = d.suggested_pixel_count || (info.leds && typeof info.leds === "object" ? info.leds.count : undefined);
              openDeviceModal(undefined, {
                name: info.name || d.name || "WLED",
                protocol: "ddp",
                host: d.host,
                port: 4048,
                pixel_count: Number(count) || 60,
                channels: "RGB",
                output_enabled: true,
              });
            },
          }),
        ),
      );
    }
  } catch (e) {
    mount(holder, errorBox(e));
  }
}

function swatchFromHex(hex: string, size = 22): HTMLElement {
  return h("span", { class: "swatch", style: { width: `${size}px`, height: `${size}px`, background: hex } });
}

export function renderDevices(root: HTMLElement): () => void {
  disposed = false;
  const listTarget = h("div", { class: "device-list" });
  const summary = h("div", { class: "row wrap gap" });
  const header = sectionHead(
    "Devices & fixtures",
    "Network endpoints and their logical outputs. DDP and E1.31/sACN are rendered by one owned compositor; no competing streams.",
    h(
      "div",
      { class: "row gap wrap" },
      btn("Discover WLED", { icon: "wifi", variant: "soft", onClick: () => openDiscoverModal() }),
      btn("Import from LedFx", { icon: "upload", variant: "soft", onClick: () => openLedfxImport() }),
      btn("Add device", { icon: "plus", variant: "primary", onClick: () => openDeviceModal() }),
    ),
  );

  const layout = h("div", { class: "view devices" }, header, summary, listTarget);
  mount(root, layout);

  function stateOf(dev: any): { state: string; tone: string; link: any } {
    const dInfo = store.diagnostics?.devices?.find((d: any) => d.id === dev.id);
    const state = dInfo?.state || (dev.output_enabled ? "idle" : "released");
    const tone = state === "active" ? "live" : state === "error" ? "error" : state === "released" ? "muted" : state === "testing" ? "warn" : "neutral";
    return { state, tone, link: dInfo?.transport };
  }

  function deviceCard(dev: any): HTMLElement {
    const fixtures = store.fixturesOfDevice(dev.id);
    const { state, tone, link } = stateOf(dev);
    const test = store.engine?.test_overrides?.[dev.id];

    // patch bar
    const patchBar = h("div", { class: "patch-bar", title: `Patch layout for ${dev.pixel_count} pixels` });
    const palette = ["#5eead4", "#a78bfa", "#f472b6", "#fbbf24", "#60a5fa", "#34d399", "#fb7185", "#c084fc"];
    for (const f of fixtures) {
      const left = (f.start_pixel / dev.pixel_count) * 100;
      const width = (f.pixel_count / dev.pixel_count) * 100;
      patchBar.appendChild(
        h("div", {
          class: "patch-seg",
          style: { left: `${left}%`, width: `${Math.max(width, 1.5)}%`, background: palette[fixtures.indexOf(f) % palette.length] },
          title: `${f.name}: pixels ${f.start_pixel}–${f.start_pixel + f.pixel_count - 1} (${f.pixel_count} px)`,
        }, h("span", { text: String(f.pixel_count) })),
      );
    }

    const fixtureRows = fixtures.map((f) =>
      h(
        "div",
        { class: "fixture-row" },
        h("span", { class: "fixture-dot", style: { background: palette[fixtures.indexOf(f) % palette.length] } }),
        h("div", { class: "fixture-main" }, h("span", { class: "fixture-name", text: f.name }), h("span", { class: "muted small", text: ` · ${PROFILE_LABELS[f.profile] || f.profile} · ${f.pixel_count} px @ ${f.start_pixel}` }), f.reverse ? badge("reversed", "warn") : null),
        h("div", { class: "row gap-sm" }, iconBtn("edit", "Edit fixture", () => openFixtureModal(dev, f)), iconBtn("trash", "Delete fixture", async () => {
          if (!(await confirmDialog("Delete fixture?", `Delete “${f.name}” from ${dev.name}? Placements and group memberships referencing it must be removed first.`, "Delete", true))) return;
          try {
            await api(`/fixtures/${f.id}`, { method: "DELETE" });
            await store.refreshKind("fixtures");
            await store.refreshKind("placements");
            await store.refreshKind("groups");
            toast("Fixture deleted", "success");
          } catch (e) {
            toast(errorMessage(e), "error");
          }
        })),
      ),
    );

    return h(
      "div",
      { class: `device-card card ${state === "active" ? "is-active" : ""}` },
      h(
        "div",
        { class: "device-head" },
        h("div", { class: "device-icon" }, icon("plug", 20)),
        h(
          "div",
          { class: "device-title-block" },
          h("div", { class: "device-name-row" }, h("span", { class: "device-name", text: dev.name }), state === "active" ? h("span", { class: "pulse-dot live" }) : null, badge(dev.protocol.toUpperCase(), dev.protocol === "ddp" ? "cyan" : "violet"), dev.output_enabled ? badge(state, tone) : badge("output disabled", "muted")),
          h("div", { class: "device-sub muted mono small", text: `${dev.host}:${dev.port} · ${dev.pixel_count} px · ${dev.channels}${dev.channel_order && dev.channel_order !== dev.channels ? ` / ${dev.channel_order}` : ""}${dev.protocol === "sacn" ? ` · universes from ${dev.universe} (${dev.universe_size} ch/u)` : ` · DDP offset ${dev.offset_pixels}`}` }),
        ),
        h(
          "div",
          { class: "device-actions" },
          btn(dev.output_enabled ? "Output ON" : "Output OFF", {
            icon: "power",
            variant: dev.output_enabled ? "primary" : "ghost",
            small: true,
            title: dev.output_enabled ? "Output is on — click to release/disable" : "Output is off — click to enable",
            onClick: async () => {
              const enabled = !dev.output_enabled;
              try {
                await api(`/devices/${dev.id}`, { method: "PUT", body: { ...dev, output_enabled: enabled } });
                await store.refreshKind("devices");
                await store.refreshEngine();
                toast(enabled ? `${dev.name} output ON` : `${dev.name} output OFF (released)`, "success", 2200);
              } catch (err) {
                toast(errorMessage(err), "error");
              }
            },
          }),
          btn(test ? "Stop test" : "Identify / test", {
            icon: test ? "stop" : "target",
            variant: test ? "danger" : "soft",
            small: true,
            onClick: async () => {
              if (test) {
                try {
                  store.engine = await api(`/engine/test?device_id=${encodeURIComponent(dev.id)}`, { method: "DELETE" });
                  store.notifyEngine();
                } catch (e) {
                  toast(errorMessage(e), "error");
                }
              } else openTestModal(dev);
            },
          }),
          iconBtn("sliders", "Device setup wizard", () => openSetupWizard(dev)),
          iconBtn("edit", "Edit device", () => openDeviceModal(dev)),
          iconBtn("trash", "Delete device", async () => {
            if (!(await confirmDialog("Delete device?", `Delete ${dev.name}? Its fixtures must be deleted first.`, "Delete", true))) return;
            try {
              await api(`/devices/${dev.id}`, { method: "DELETE" });
              await store.refreshKind("devices");
              await store.refreshKind("fixtures");
              toast("Device deleted", "success");
            } catch (e) {
              toast(errorMessage(e), "error");
            }
          }),
        ),
      ),
      test
        ? h("div", { class: "test-banner" }, icon("zap", 16), h("span", { text: `Test ${test.mode === "pixel" ? `pixel ${test.pixel_index}` : "fill"} ${typeof test.color === "string" ? test.color : `rgb(${(test.color || []).join(",")})`} · ${test.remaining_s.toFixed(1)}s remaining` }), h("span", { class: "badge badge-warn", text: "explicit test playback" }))
        : null,
      h("div", { class: "patch-wrap" }, h("div", { class: "patch-label muted small" }, h("span", { text: "Patch map" }), h("span", { class: "mono", text: `0 … ${dev.pixel_count - 1}` })), patchBar),
      h(
        "div",
        { class: "fixture-list" },
        fixtureRows.length ? fixtureRows : h("div", { class: "muted small pad", text: "No fixtures yet — add one to expose this device’s pixels to the engine." }),
        h("div", { class: "fixture-add" }, btn("Add fixture", { icon: "plus", small: true, variant: "ghost", onClick: () => openFixtureModal(dev) })),
      ),
      h(
        "div",
        { class: "device-foot muted small" },
        link
          ? h("span", { class: "mono", text: `${link.packets_sent} packets · ${link.bytes_sent} bytes · ${link.frames_encoded} frames encoded${link.frames_skipped ? ` · ${link.frames_skipped} skipped` : ""}${link.errors ? ` · ${link.errors} errors (${link.last_error || "unknown"})` : ""}` })
          : h("span", { text: "No transport activity yet. Frames are only sent when a scene actively targets this output and output is enabled." }),
        dev.max_fps ? h("span", { text: `rate cap ${dev.max_fps} fps` }) : h("span", { text: "rate follows engine target" }),
      ),
    );
  }

  function update() {
    if (disposed) return;
    mount(listTarget);
    devices = store.entities.devices;
    mount(summary);
    summary.appendChild(badge(`${devices.length} device${devices.length === 1 ? "" : "s"}`, "neutral"));
    summary.appendChild(badge(`${store.entities.fixtures.length} fixtures`, "neutral"));
    const enabled = devices.filter((d) => d.output_enabled).length;
    summary.appendChild(badge(`${enabled} output-enabled`, enabled ? "cyan" : "muted"));
    const active = store.engine?.active_devices?.length || 0;
    if (active) summary.appendChild(badge(`${active} active now`, "live"));

    if (devices.length === 0) {
      listTarget.appendChild(
        h(
          "div",
          { class: "empty" },
          h("div", { class: "empty-orb" }),
          h("h3", { text: "No devices configured" }),
          h("p", { class: "muted", text: "Add a WLED/DDP controller or an E1.31/sACN receiver, discover WLED via mDNS, or import existing LedFx devices with a dry-run review." }),
          h("div", { class: "row gap" }, btn("Add device", { icon: "plus", variant: "primary", onClick: () => openDeviceModal() }), btn("Discover WLED", { icon: "wifi", onClick: () => openDiscoverModal() }), btn("Import from LedFx", { icon: "upload", onClick: () => openLedfxImport() })),
        ),
      );
      return;
    }
    for (const dev of devices) listTarget.appendChild(deviceCard(dev));
  }

  const unsub = store.subscribe((what) => {
    if (what === "all" || what === "devices" || what === "fixtures") update();
  });
  const unsubEngine = store.subscribeEngine(() => update());
  store.refreshDiagnostics().catch(() => {});
  const timer = window.setInterval(() => {
    if (!disposed) store.refreshDiagnostics().catch(() => {});
  }, 1500);
  update();

  return () => {
    disposed = true;
    unsub();
    unsubEngine();
    window.clearInterval(timer);
    reportHolder = null;
  };
}
