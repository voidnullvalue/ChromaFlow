import { store } from "./store";

/** Shared, UI-only helpers that derive visual metadata (families, palettes, gradients) from effects. */

export interface PaletteStop {
  pos: number;
  color: string;
}

export const FAMILIES = ["Classic", "Audio", "Motion", "Atmospheric", "Nature", "Sci-fi", "Party", "Media", "Simulation"] as const;
export type Family = (typeof FAMILIES)[number];

const GENERATOR_FAMILY: Record<string, Family> = {
  solid: "Classic", palette_cycle: "Classic", hsv_cycle: "Classic", gradient: "Classic", breathe: "Classic",
  wave: "Motion", wipe: "Motion", chase: "Motion", radial_pulse: "Motion", rotate: "Motion", vortex: "Motion", interference: "Motion",
  aurora_curtains: "Atmospheric", nebula: "Atmospheric", silk: "Atmospheric", plasma: "Atmospheric", noise: "Atmospheric",
  ocean: "Nature", fire: "Nature", lightning: "Nature", rain: "Nature", embers: "Nature", meteors: "Nature",
  matrix_rain: "Sci-fi", tunnel: "Sci-fi", helix: "Sci-fi", kaleidoscope: "Sci-fi", laser_fan: "Sci-fi",
  sparkle: "Party", fireworks: "Party", confetti: "Party",
  // audio-reactive generators (the catalog `audio` flag is authoritative; this keeps the fallback in sync)
  audio_energy: "Audio", audio_power: "Audio", spectrum_bars: "Audio", eq2d: "Audio", vu_meter: "Audio",
  audio_wave: "Audio", bass_ripple: "Audio", stereo_field: "Audio", onset_sparks: "Audio", audio_pitch: "Audio",
  // kinetic generators
  melt: "Motion", twirl: "Motion", scroll: "Motion", wobble: "Atmospheric", bounce: "Motion", crawler: "Motion",
  fade: "Atmospheric", pulse: "Motion", strobe: "Party", glitch: "Party",
  // further spatial generators
  concentric: "Motion", smoke: "Atmospheric", soap: "Atmospheric", lava_lamp: "Atmospheric", searchlights: "Party",
  // atmospheric generators
  fog_bank: "Atmospheric", god_rays: "Atmospheric", bokeh: "Atmospheric", snowfall: "Nature", caustics: "Nature",
  storm_ceiling: "Nature", dust_motes: "Atmospheric", heat_haze: "Nature", fireflies: "Nature", eclipse_corona: "Sci-fi",
  // LedFx-gap generators: text/colour grade are classic; the rest react to audio
  number: "Classic", filter: "Classic", magnitude: "Audio", multi_bar: "Audio", bar: "Audio", bleep: "Audio",
  // pictures / GIFs mapped onto a plane, and cellular-automaton simulations
  image: "Media", game_of_life: "Simulation",
};

/** True for a generator that reacts to audio by default (catalog flag, with a fallback while the catalog loads). */
export function isAudioGenerator(type: string): boolean {
  const g = store.catalog?.generators?.find((x: any) => x.type === type);
  return g ? !!g.audio : GENERATOR_FAMILY[type] === "Audio";
}

/** A layer is audio-reactive when its generator is, or when a kinetic one is switched to beat/level sync. */
export function isAudioLayer(layer: any): boolean {
  if (!layer || layer.enabled === false) return false;
  if (isAudioGenerator(layer.type)) return true;
  const p = layer.params || {};
  return p.sync === "beat" || p.sync === "level" || p.trigger === "beat";
}

export function isAudioEffect(effect: any): boolean {
  return (effect?.layers || []).some((l: any) => isAudioLayer(l));
}

export function generatorFamily(type: string): Family {
  return GENERATOR_FAMILY[type] ?? "Classic";
}

/** Family of an effect: audio-reactive effects are "Audio"; otherwise the first enabled non-Classic layer wins. */
export function effectFamily(effect: any): Family {
  const layers: any[] = (effect?.layers || []).filter((l: any) => l.enabled !== false);
  if (layers.some((l) => isAudioLayer(l))) return "Audio";
  for (const l of layers) {
    const f = generatorFamily(l.type);
    if (f !== "Classic") return f;
  }
  return layers[0] ? generatorFamily(layers[0].type) : "Classic";
}

export function generatorLabel(type: string): string {
  return store.catalog?.generators?.find((g: any) => g.type === type)?.label || type;
}

const FALLBACK_STOPS: PaletteStop[] = [
  { pos: 0, color: "#2dd4bf" },
  { pos: 0.55, color: "#7c8cff" },
  { pos: 1, color: "#f472b6" },
];

function layerStops(layer: any): PaletteStop[] | null {
  if (Array.isArray(layer?.palette) && layer.palette.length) return layer.palette;
  if (layer?.palette_ref) {
    const ref = store.catalog?.palettes?.find((x: any) => x.id === layer.palette_ref);
    if (ref?.stops?.length) return ref.stops;
  }
  const gen = store.catalog?.generators?.find((g: any) => g.type === layer?.type);
  if (gen?.palette_default) {
    const p = store.catalog?.palettes?.find((x: any) => x.id === gen.palette_default);
    if (p?.stops?.length) return p.stops;
  }
  const c = layer?.params?.color;
  if (typeof c === "string" && /^#[0-9a-f]{3,6}$/i.test(c)) return [{ pos: 0, color: c }, { pos: 1, color: c }];
  return null;
}

/** Palette stops that best represent an effect (first enabled layer that has a palette). */
export function effectStops(effect: any): PaletteStop[] | null {
  const layers: any[] = (effect?.layers || []).filter((l: any) => l.enabled !== false);
  // Prefer a layer whose palette is not a flat colour, so a base "solid" layer does not hide the real look.
  let flat: PaletteStop[] | null = null;
  for (const l of layers) {
    const s = layerStops(l);
    if (!s) continue;
    if (s.length > 1 && s.some((x) => x.color !== s[0].color)) return s;
    flat = flat || s;
  }
  return flat;
}

export function gradientCss(stops: PaletteStop[] | null | undefined, angle = "90deg"): string {
  const s = stops && stops.length ? stops : FALLBACK_STOPS;
  const sorted = [...s].sort((a, b) => a.pos - b.pos);
  if (sorted.length === 1) return `linear-gradient(${angle}, ${sorted[0].color}, ${sorted[0].color})`;
  return `linear-gradient(${angle}, ${sorted.map((x) => `${x.color} ${Math.round(x.pos * 100)}%`).join(", ")})`;
}

export function effectGradient(effect: any): string {
  return gradientCss(effectStops(effect));
}

/** Gradient built from the palettes of every effect assigned in the scene. */
export function sceneGradient(scene: any): string {
  const parts: PaletteStop[][] = [];
  const seen = new Set<string>();
  for (const a of scene?.assignments || []) {
    if (seen.has(a.effect_id)) continue;
    seen.add(a.effect_id);
    const st = effectStops(store.byId("effects", a.effect_id));
    if (st) parts.push(st);
  }
  if (parts.length === 0) return gradientCss(null);
  if (parts.length === 1) return gradientCss(parts[0]);
  const merged: PaletteStop[] = [];
  const seg = 1 / parts.length;
  parts.forEach((st, i) => {
    const sorted = [...st].sort((a, b) => a.pos - b.pos);
    for (const s of sorted) merged.push({ pos: i * seg + s.pos * seg, color: s.color });
  });
  return gradientCss(merged);
}

/** Loop length in seconds of the effect(s) driving the current engine state, or 0 when unknown. */
export function activeLoopSeconds(st: any): number {
  if (!st?.playing) return 0;
  if (st.live_effect) {
    const e = store.entities.effects.find((x: any) => x.name === st.live_effect.name);
    return Number(e?.loop_duration) || 0;
  }
  const sc = st.active_scene_id ? store.byId("scenes", st.active_scene_id) : null;
  let best = 0;
  for (const a of sc?.assignments || []) {
    const d = Number(store.byId("effects", a.effect_id)?.loop_duration) || 0;
    if (d > best) best = d;
  }
  return best;
}

// ------------------------------------------------------------------ cross-view intents

type IntentFn = (payload?: any) => void;
const handlers = new Map<string, Set<IntentFn>>();
const pending = new Map<string, any>();

/** Ask a view to do something (e.g. select an effect). Delivered immediately if the view is mounted, otherwise on mount. */
export function raiseIntent(name: string, payload?: any): void {
  const set = handlers.get(name);
  if (set && set.size) {
    for (const fn of [...set]) fn(payload);
    return;
  }
  pending.set(name, payload ?? true);
}

/** Subscribe to an intent. Any pending intent is delivered once, right after the view finishes mounting. */
export function onIntent(name: string, fn: IntentFn): () => void {
  let set = handlers.get(name);
  if (!set) handlers.set(name, (set = new Set()));
  set.add(fn);
  if (pending.has(name)) {
    const payload = pending.get(name);
    pending.delete(name);
    window.setTimeout(() => {
      if (set!.has(fn)) fn(payload === true ? undefined : payload);
    }, 0);
  }
  return () => set!.delete(fn);
}

/** Average colour of the engine's commanded preview (engine state `preview`: fixture id → [r,g,b]); null when unavailable. */
export function averagePreview(st: any): [number, number, number] | null {
  const vals = Object.values(st?.preview || {}) as number[][];
  if (!st?.playing || vals.length === 0) return null;
  let r = 0, g = 0, b = 0, n = 0;
  for (const v of vals) {
    if (!Array.isArray(v) || v.length < 3) continue;
    r += Number(v[0]); g += Number(v[1]); b += Number(v[2]);
    n++;
  }
  return n ? [Math.round(r / n), Math.round(g / n), Math.round(b / n)] : null;
}

/** Human label for an engine `live_effect.target` descriptor. */
export function liveTargetLabel(target: any): string {
  if (!target || target.kind === "all") return "all placed fixtures";
  if (target.kind === "space") return `room ${store.byId("spaces", target.space_id)?.name || target.space_id}`;
  if (target.kind === "device") return `device ${store.byId("devices", target.device_id)?.name || target.device_id}`;
  if (target.kind === "groups") {
    const ids: string[] = target.group_ids || [];
    return `group${ids.length === 1 ? "" : "s"} ${ids.map((id) => store.byId("groups", id)?.name || id).join(", ")}`;
  }
  return String(target.kind);
}
