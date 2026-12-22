import { h, type Child } from "./dom";
import { icon } from "./icons";

// ------------------------------------------------------------------ toast

let toastRoot: HTMLElement | null = null;
function ensureToastRoot(): HTMLElement {
  if (!toastRoot) {
    toastRoot = h("div", { class: "toast-root", "aria-live": "polite" });
    document.body.appendChild(toastRoot);
  }
  return toastRoot;
}

export function toast(message: string, tone: "info" | "success" | "error" = "info", timeout = 4200): void {
  const root = ensureToastRoot();
  const iconName = tone === "error" ? "warning" : tone === "success" ? "check" : "info";
  const el = h(
    "div",
    { class: `toast toast-${tone}` },
    icon(iconName, 18),
    h("div", { class: "toast-msg", text: message }),
    h("button", { class: "toast-close", title: "Dismiss", onClick: () => el.remove() }, icon("x", 14)),
  );
  root.appendChild(el);
  window.setTimeout(() => {
    el.classList.add("toast-out");
    window.setTimeout(() => el.remove(), 260);
  }, timeout);
}

// ------------------------------------------------------------------ modal

let activeModalClose: (() => void) | null = null;

export interface ModalOptions {
  title: string;
  body: Child;
  footer?: Child;
  wide?: boolean;
  xl?: boolean;
  onClose?: () => void;
}

export function modal(opts: ModalOptions): { close: () => void; el: HTMLElement } {
  if (activeModalClose) activeModalClose();
  const overlay = h("div", { class: "modal-overlay" });
  const box = h("div", { class: `modal ${opts.wide ? "modal-wide" : ""} ${opts.xl ? "modal-xl" : ""}` });
  const close = () => {
    document.removeEventListener("keydown", onKey);
    overlay.remove();
    if (activeModalClose === close) activeModalClose = null;
    opts.onClose?.();
  };
  const onKey = (e: KeyboardEvent) => {
    if (e.key === "Escape") close();
  };
  const header = h(
    "div",
    { class: "modal-head" },
    h("h3", { text: opts.title }),
    h("button", { class: "icon-btn", title: "Close", onClick: close }, icon("x", 18)),
  );
  const body = h("div", { class: "modal-body" });
  const footer = h("div", { class: "modal-foot" });
  if (opts.body instanceof Node) body.appendChild(opts.body);
  else if (typeof opts.body === "string") body.appendChild(h("p", { text: opts.body }));
  if (opts.footer instanceof Node) footer.appendChild(opts.footer);
  else if (typeof opts.footer === "string") footer.appendChild(h("span", { text: opts.footer }));
  box.append(header, body, footer);
  overlay.appendChild(box);
  overlay.addEventListener("mousedown", (e) => {
    if (e.target === overlay) close();
  });
  document.addEventListener("keydown", onKey);
  document.body.appendChild(overlay);
  activeModalClose = close;
  return { close, el: box };
}

export function confirmDialog(
  title: string,
  message: string,
  confirmLabel = "Confirm",
  danger = false,
): Promise<boolean> {
  return new Promise((resolve) => {
    let done = false;
    const finish = (v: boolean) => {
      if (done) return;
      done = true;
      m.close();
      resolve(v);
    };
    const footer = h(
      "div",
      { class: "modal-actions" },
      h("button", { class: "btn btn-ghost", onClick: () => finish(false) }, "Cancel"),
      h(
        "button",
        { class: `btn ${danger ? "btn-danger" : "btn-primary"}`, onClick: () => finish(true) },
        confirmLabel,
      ),
    );
    const m = modal({
      title,
      body: h("p", { class: "modal-text", text: message }),
      footer,
      onClose: () => {
        if (!done) {
          done = true;
          resolve(false);
        }
      },
    });
    (footer.querySelector(".btn-danger, .btn-primary") as HTMLElement | null)?.focus();
  });
}

// ------------------------------------------------------------------ primitives

export function badge(text: string, tone = "neutral"): HTMLElement {
  return h("span", { class: `badge badge-${tone}`, text });
}

export function btn(
  label: string,
  opts: {
    icon?: string;
    variant?: "primary" | "ghost" | "danger" | "soft" | "success";
    onClick?: (e: MouseEvent) => void;
    title?: string;
    disabled?: boolean;
    small?: boolean;
    active?: boolean;
    type?: "button" | "submit";
  } = {},
): HTMLButtonElement {
  const b = h(
    "button",
    {
      class: `btn btn-${opts.variant || "soft"} ${opts.small ? "btn-sm" : ""} ${opts.active ? "is-active" : ""}`,
      title: opts.title,
      disabled: opts.disabled,
      type: opts.type || "button",
      onClick: opts.onClick,
    },
    opts.icon ? icon(opts.icon, opts.small ? 14 : 16) : null,
    label ? h("span", { text: label }) : null,
  );
  return b;
}

export function iconBtn(
  name: string,
  title: string,
  onClick: (e: MouseEvent) => void,
  variant = "",
  size = 16,
): HTMLButtonElement {
  return h(
    "button",
    { class: `icon-btn ${variant}`, title, "aria-label": title, onClick },
    icon(name, size),
  );
}

export function labeled(label: string, control: Node, hint?: string, cls = ""): HTMLElement {
  return h(
    "label",
    { class: `field ${cls}` },
    h("span", { class: "field-label", text: label }),
    control,
    hint ? h("span", { class: "field-hint", text: hint }) : null,
  );
}

export function textInput(
  value: string | number | null | undefined,
  opts: {
    onInput?: (v: string) => void;
    onChange?: (v: string) => void;
    placeholder?: string;
    type?: string;
    min?: number;
    max?: number;
    step?: number | string;
    disabled?: boolean;
    mono?: boolean;
  } = {},
): HTMLInputElement {
  const input = h("input", {
    class: `input ${opts.mono ? "mono" : ""}`,
    type: opts.type || "text",
    value: value === null || value === undefined ? "" : String(value),
    placeholder: opts.placeholder,
    min: opts.min,
    max: opts.max,
    step: opts.step,
    disabled: opts.disabled,
  });
  if (opts.onInput) input.addEventListener("input", () => opts.onInput!(input.value));
  if (opts.onChange) input.addEventListener("change", () => opts.onChange!(input.value));
  return input;
}

export function numberInput(
  value: number | null | undefined,
  opts: {
    onInput?: (v: number) => void;
    onChange?: (v: number) => void;
    min?: number;
    max?: number;
    step?: number;
    disabled?: boolean;
    placeholder?: string;
  } = {},
): HTMLInputElement {
  const input = h("input", {
    class: "input mono",
    type: "number",
    value: value === null || value === undefined ? "" : String(value),
    min: opts.min,
    max: opts.max,
    step: opts.step ?? "any",
    disabled: opts.disabled,
    placeholder: opts.placeholder,
  });
  const emit = (cb?: (v: number) => void) => {
    if (!cb) return;
    const v = parseFloat(input.value);
    if (Number.isFinite(v)) cb(v);
  };
  if (opts.onInput) input.addEventListener("input", () => emit(opts.onInput));
  if (opts.onChange) input.addEventListener("change", () => emit(opts.onChange));
  return input;
}

export interface Option {
  value: string;
  label: string;
}

export function selectEl(
  options: Option[],
  value: string,
  onChange?: (v: string) => void,
  cls = "",
): HTMLSelectElement {
  const sel = h("select", { class: `input select ${cls}` });
  for (const o of options) {
    sel.appendChild(h("option", { value: o.value, text: o.label, selected: o.value === value }));
  }
  sel.value = value;
  if (onChange) sel.addEventListener("change", () => onChange(sel.value));
  return sel;
}

export function checkbox(
  checked: boolean,
  onChange: (v: boolean) => void,
  label?: string,
  cls = "",
): HTMLElement {
  const input = h("input", { type: "checkbox", checked, onChange: () => onChange(input.checked) });
  if (!label) return h("label", { class: `check ${cls}` }, input);
  return h("label", { class: `check ${cls}` }, input, h("span", { text: label }));
}

/** Accessible on/off switch (a styled checkbox). */
export function toggleSwitch(
  checked: boolean,
  onChange: (v: boolean) => void,
  label: string,
  title?: string,
): HTMLElement {
  const input = h("input", { type: "checkbox", class: "switch-input", checked, "aria-label": title || label });
  input.addEventListener("change", () => onChange(input.checked));
  return h(
    "label",
    { class: "switch", title: title || label },
    input,
    h("span", { class: "switch-track" }, h("span", { class: "switch-thumb" })),
    h("span", { class: "switch-label", text: label }),
  );
}

export function slider(
  value: number,
  min: number,
  max: number,
  step: number,
  onInput: (v: number) => void,
  opts: { showValue?: boolean; unit?: string; format?: (v: number) => string } = {},
): HTMLElement {
  const num = h("input", { class: "input mono slider-num", type: "number", value: String(value), min, max, step });
  const range = h("input", {
    class: "range",
    type: "range",
    min,
    max,
    step,
    value: String(value),
  });
  range.addEventListener("input", () => {
    const v = parseFloat(range.value);
    num.value = String(v);
    onInput(v);
  });
  num.addEventListener("change", () => {
    let v = parseFloat(num.value);
    if (!Number.isFinite(v)) return;
    v = Math.min(max, Math.max(min, v));
    num.value = String(v);
    range.value = String(v);
    onInput(v);
  });
  return h(
    "div",
    { class: "slider-row" },
    range,
    num,
  );
}

export function colorControl(value: string, onChange: (hex: string) => void, opts: { compact?: boolean } = {}): HTMLElement {
  const picker = h("input", { type: "color", class: "color-picker", value: normalizeHex(value) });
  const text = h("input", { class: "input mono color-text", type: "text", value: value, maxlength: 7 });
  const emit = (v: string, syncText = true) => {
    const hex = normalizeHex(v);
    picker.value = hex;
    if (syncText) text.value = hex;
    onChange(hex);
  };
  picker.addEventListener("input", () => emit(picker.value));
  text.addEventListener("change", () => emit(text.value));
  const wrap = h("div", { class: "color-control" }, picker, text);
  if (opts.compact) wrap.classList.add("compact");
  return wrap;
}

export function normalizeHex(v: string): string {
  let s = String(v || "").trim();
  if (!s.startsWith("#")) s = "#" + s;
  if (/^#[0-9a-fA-F]{6}$/.test(s)) return s.toLowerCase();
  if (/^#[0-9a-fA-F]{3}$/.test(s)) {
    return ("#" + s[1] + s[1] + s[2] + s[2] + s[3] + s[3]).toLowerCase();
  }
  return "#ffffff";
}

export function hexToRgb(hex: string): [number, number, number] {
  const h = normalizeHex(hex);
  return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
}

export function rgbCss(rgb: ArrayLike<number> | null | undefined): string {
  if (!rgb || rgb.length < 3) return "rgb(30,36,54)";
  return `rgb(${Math.round(Number(rgb[0]))}, ${Math.round(Number(rgb[1]))}, ${Math.round(Number(rgb[2]))})`;
}

export function swatch(rgb: [number, number, number], size = 22): HTMLElement {
  return h("span", {
    class: "swatch",
    style: { width: `${size}px`, height: `${size}px`, background: rgbCss(rgb), color: rgbCss(rgb) },
  });
}

export function sectionHead(title: string, sub?: string, actions?: Child): HTMLElement {
  return h(
    "div",
    { class: "section-head" },
    h("div", null, h("h2", { text: title }), sub ? h("p", { class: "muted", text: sub }) : null),
    h("div", { class: "section-actions" }, actions ?? null),
  );
}

export function emptyState(title: string, text: string, action?: Child): HTMLElement {
  return h(
    "div",
    { class: "empty" },
    h("div", { class: "empty-orb" }),
    h("h3", { text: title }),
    h("p", { class: "muted", text }),
    action ? h("div", { class: "empty-action" }, action) : null,
  );
}

/** Decorative dim fixture grid with a slow travelling shimmer, used for "nothing to show yet" states. */
export function fixtureGridArt(cells = 24, cols = 8): HTMLElement {
  const grid = h("div", { class: "light-empty-grid", "aria-hidden": "true", style: { gridTemplateColumns: `repeat(${cols}, 1fr)` } });
  for (let i = 0; i < cells; i++) {
    grid.appendChild(h("span", { class: "light-empty-cell", style: { animationDelay: `${((i % cols) + Math.floor(i / cols)) * 0.18}s` } }));
  }
  return grid;
}

export function card(...children: Child[]): HTMLElement {
  return h("div", { class: "card" }, ...children);
}

export function codeBadge(text: string): HTMLElement {
  return h("code", { class: "code-badge", text });
}

export function errorBox(e: any): HTMLElement {
  const msg = e?.message || String(e);
  return h("div", { class: "error-box" }, icon("warning", 16), h("span", { text: msg }));
}

export function round(v: number, digits = 2): number {
  const p = Math.pow(10, digits);
  return Math.round(v * p) / p;
}

export function fmtTime(seconds: number): string {
  if (!Number.isFinite(seconds)) return "0:00";
  const s = Math.max(0, Math.floor(seconds));
  const hh = Math.floor(s / 3600);
  const mm = Math.floor((s % 3600) / 60);
  const ss = s % 60;
  if (hh > 0) return `${hh}:${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
  return `${mm}:${String(ss).padStart(2, "0")}`;
}

export function timeAgo(epochSeconds: number | null | undefined): string {
  if (!epochSeconds) return "—";
  const diff = Math.max(0, Date.now() / 1000 - epochSeconds);
  if (diff < 1) return "just now";
  if (diff < 60) return `${Math.round(diff)}s ago`;
  if (diff < 3600) return `${Math.round(diff / 60)}m ago`;
  return `${Math.round(diff / 3600)}h ago`;
}

export function downloadText(filename: string, text: string, mime = "application/json"): void {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = h("a", { href: url, download: filename });
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function copyText(text: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
    toast("Copied to clipboard", "success", 1500);
  } catch {
    toast("Clipboard unavailable", "error");
  }
}

export function readFileText(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result || ""));
    r.onerror = () => reject(r.error || new Error("read failed"));
    r.readAsText(file);
  });
}

export function statusPill(text: string, tone: string): HTMLElement {
  return h("span", { class: `status-pill tone-${tone}` }, h("i", { class: "dot" }), text);
}
