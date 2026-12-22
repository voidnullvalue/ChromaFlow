import { api } from "./api";
import { errorMessage, store } from "./store";
import { toast } from "./ui";

/** Engine transport actions shared by the topbar, dashboard and command palette. */

let busy = false;

async function run(fn: () => Promise<any>, okMessage?: string, okTone: "info" | "success" = "success"): Promise<boolean> {
  if (busy) return false;
  busy = true;
  try {
    const res = await fn();
    if (res) {
      store.engine = res;
      store.notifyEngine();
    }
    if (okMessage) toast(okMessage, okTone, 2000);
    return true;
  } catch (e) {
    toast(errorMessage(e), "error");
    return false;
  } finally {
    busy = false;
  }
}

export const togglePause = () =>
  run(() => api(store.engine?.paused ? "/engine/resume" : "/engine/pause", { method: "POST" }));

export const toggleBlackout = () =>
  run(() => api("/engine/blackout", { body: { enabled: !store.engine?.blackout } }));

export const stopPlayback = () =>
  run(() => api("/engine/stop", { method: "POST" }), "Playback stopped; outputs released per device policy", "info");

export const releaseOutputs = () => run(() => api("/engine/release", { method: "POST" }), "All outputs released");

export const activateScene = (id: string) =>
  run(() => api("/engine/scene", { body: { scene_id: id } }), `Activated “${store.byId("scenes", id)?.name || id}”`);
