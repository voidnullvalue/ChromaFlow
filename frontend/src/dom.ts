export type Child = Node | string | number | false | null | undefined | Child[];
export type Props = Record<string, any>;

function append(parent: Node, children: Child[]): void {
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    if (Array.isArray(c)) append(parent, c);
    else if (c instanceof Node) parent.appendChild(c);
    else parent.appendChild(document.createTextNode(String(c)));
  }
}

/** Tiny hyperscript helper. Text is always set via text nodes, never innerHTML. */
export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Props | null = null,
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  const deferred: Array<[string, any]> = [];
  if (props) {
    for (const [k, v] of Object.entries(props)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "class" || k === "className") el.className = String(v);
      else if (k === "text") el.textContent = String(v);
      else if (k === "html") el.innerHTML = String(v); // only for trusted constant SVG
      else if (k === "style") {
        if (typeof v === "string") el.style.cssText = v;
        else Object.assign(el.style, v);
      } else if (k.startsWith("on") && typeof v === "function") {
        el.addEventListener(k.slice(2).toLowerCase(), v as EventListener);
      } else if (k === "dataset") {
        Object.assign(el.dataset, v);
      } else if (k === "value" || k === "checked" || k === "selected" || k === "disabled" || k === "indeterminate") {
        deferred.push([k, v]);
      } else if (k === "for") {
        el.setAttribute("for", String(v));
      } else if (k in el && typeof (el as any)[k] !== "function") {
        try {
          (el as any)[k] = v;
        } catch {
          el.setAttribute(k, v === true ? "" : String(v));
        }
      } else {
        el.setAttribute(k, v === true ? "" : String(v));
      }
    }
  }
  append(el, children);
  for (const [k, v] of deferred) {
    try {
      (el as any)[k] = v;
    } catch {
      el.setAttribute(k, String(v));
    }
  }
  return el;
}

export function frag(...children: Child[]): DocumentFragment {
  const f = document.createDocumentFragment();
  append(f, children);
  return f;
}

export function mount(parent: Element, ...children: Child[]): void {
  parent.replaceChildren();
  append(parent, children);
}

export function clear(el: Element): void {
  el.replaceChildren();
}

export function debounce<T extends (...args: any[]) => void>(fn: T, ms = 250): T & { cancel(): void } {
  let timer: number | undefined;
  const wrapped = ((...args: any[]) => {
    if (timer) window.clearTimeout(timer);
    timer = window.setTimeout(() => fn(...args), ms);
  }) as T & { cancel(): void };
  wrapped.cancel = () => {
    if (timer) window.clearTimeout(timer);
  };
  return wrapped;
}

export function clone<T>(v: T): T {
  return JSON.parse(JSON.stringify(v));
}
