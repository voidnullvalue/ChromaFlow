import { api, getApiToken } from "./api";

export const KINDS = [
  "devices",
  "fixtures",
  "spaces",
  "placements",
  "groups",
  "palettes",
  "effects",
  "scenes",
  "playlists",
  "schedules",
] as const;
export type Kind = (typeof KINDS)[number];

export interface EntityMap {
  devices: any[];
  fixtures: any[];
  spaces: any[];
  placements: any[];
  groups: any[];
  palettes: any[];
  effects: any[];
  scenes: any[];
  playlists: any[];
  schedules: any[];
}

class AppStore {
  catalog: any = null;
  settings: any = null;
  entities: EntityMap = {
    devices: [],
    fixtures: [],
    spaces: [],
    placements: [],
    groups: [],
    palettes: [],
    effects: [],
    scenes: [],
    playlists: [],
    schedules: [],
  };
  engine: any = null;
  diagnostics: any = null;
  wsConnected = false;
  ready = false;
  private listeners = new Set<(what?: string) => void>();
  private engineListeners = new Set<() => void>();
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private pollTimer: number | null = null;
  private busSubs: Record<string, Set<(detail?: any) => void>> = {};

  subscribe(fn: (what?: string) => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  subscribeEngine(fn: () => void): () => void {
    this.engineListeners.add(fn);
    return () => this.engineListeners.delete(fn);
  }

  notify(what = "all"): void {
    for (const fn of [...this.listeners]) {
      try {
        fn(what);
      } catch (e) {
        console.error("store listener error", e);
      }
    }
  }

  notifyEngine(): void {
    for (const fn of [...this.engineListeners]) {
      try {
        fn();
      } catch (e) {
        console.error("engine listener error", e);
      }
    }
  }

  on(event: string, fn: (detail?: any) => void): () => void {
    if (!this.busSubs[event]) this.busSubs[event] = new Set();
    this.busSubs[event].add(fn);
    return () => this.busSubs[event]?.delete(fn);
  }

  bus(event: string, detail?: any): void {
    for (const fn of [...(this.busSubs[event] || [])]) {
      try {
        fn(detail);
      } catch (e) {
        console.error("bus listener error", e);
      }
    }
  }

  async refreshAll(): Promise<void> {
    const [catalog, settings, ...lists] = await Promise.all([
      api("/catalog"),
      api("/settings"),
      ...KINDS.map((k) => api("/" + k)),
    ]);
    this.catalog = catalog;
    this.settings = settings;
    KINDS.forEach((k, i) => {
      (this.entities as any)[k] = lists[i] || [];
    });
    this.notify("all");
  }

  async refreshKind(kind: Kind): Promise<void> {
    (this.entities as any)[kind] = await api("/" + kind);
    this.notify(kind);
  }

  /** Reload custom palettes and the catalog (whose palette list merges built-in and custom ones). */
  async refreshPalettes(): Promise<void> {
    const [catalog, palettes] = await Promise.all([api("/catalog"), api("/palettes")]);
    this.catalog = catalog;
    this.entities.palettes = palettes || [];
    this.notify("palettes");
  }

  async refreshSettings(): Promise<void> {
    this.settings = await api("/settings");
    this.notify("settings");
  }

  async refreshEngine(): Promise<void> {
    try {
      this.engine = await api("/engine/state");
      this.notifyEngine();
    } catch {
      /* transient */
    }
  }

  async refreshDiagnostics(): Promise<void> {
    this.diagnostics = await api("/diagnostics");
    if (this.diagnostics?.state) this.engine = this.diagnostics.state;
    this.notifyEngine();
  }

  byId(kind: Kind, id: string | null | undefined): any | undefined {
    if (!id) return undefined;
    return (this.entities as any)[kind]?.find((e: any) => e.id === id);
  }

  fixturesOfDevice(deviceId: string): any[] {
    return this.entities.fixtures.filter((f) => f.device_id === deviceId);
  }

  placementOfFixture(fixtureId: string): any | undefined {
    return this.entities.placements.find((p) => p.fixture_id === fixtureId);
  }

  connectWS(): void {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) return;
    const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
    const token = getApiToken();
    const qs = token ? `?token=${encodeURIComponent(token)}` : "";
    try {
      this.ws = new WebSocket(`${wsProto}//${location.host}/ws/state${qs}`);
    } catch {
      this.scheduleReconnect();
      return;
    }
    this.ws.onopen = () => {
      this.wsConnected = true;
      this.notify("ws");
    };
    this.ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg && msg.type === "state") {
          const { type, ...rest } = msg;
          this.engine = rest;
          this.notifyEngine();
        }
      } catch {
        /* ignore malformed */
      }
    };
    this.ws.onclose = () => {
      this.wsConnected = false;
      this.notify("ws");
      this.ws = null;
      this.scheduleReconnect();
    };
    this.ws.onerror = () => {
      try {
        this.ws?.close();
      } catch {
        /* ignore */
      }
    };
    if (!this.pollTimer) {
      this.pollTimer = window.setInterval(() => {
        if (!this.wsConnected) this.refreshEngine();
      }, 2000);
    }
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer) return;
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.connectWS();
    }, 1500);
  }
}

export const store = new AppStore();

export function errorMessage(e: any): string {
  return e?.message || String(e);
}
