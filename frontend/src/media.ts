import { api, apiBlob, apiUpload } from "./api";

/** Shared media-library state: the asset list, Pillow status, upload helper and auth-aware previews. */

export interface MediaAsset {
  name: string;
  builtin: boolean;
  kind: "image" | "animation" | "invalid" | "unknown";
  format: string | null;
  width: number | null;
  height: number | null;
  frames: number | null;
  duration: number | null;
  size: number;
  mtime: number;
  mime: string | null;
  label?: string;
  error: string | null;
  used_by: Array<{ id: string; name: string }>;
}

export interface MediaStatus {
  pillow: boolean;
  pillow_version: string | null;
  error: string | null;
  extensions: string[];
  limits: { max_upload_bytes: number; max_pixels: number; max_frames: number; max_assets: number; max_total_bytes: number; max_name_length: number };
  usage: { assets: number; bytes: number };
}

export const media = {
  assets: [] as MediaAsset[],
  status: null as MediaStatus | null,
  loaded: false,
  error: "",
};

const listeners = new Set<() => void>();

export function subscribeMedia(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function notify(): void {
  for (const fn of [...listeners]) {
    try {
      fn();
    } catch (e) {
      console.error("media listener error", e);
    }
  }
}

/** (Re)load the asset list and the Pillow/limits status. Never throws; failures land in `media.error`. */
export async function refreshMedia(): Promise<void> {
  try {
    const [assets, status] = await Promise.all([api<MediaAsset[]>("/media"), api<MediaStatus>("/media/status")]);
    media.assets = assets;
    media.status = status;
    media.error = "";
  } catch (e: any) {
    media.error = e?.message || String(e);
  }
  media.loaded = true;
  notify();
}

/** Mirror of the server's file-name rules (the server re-validates). Returns "" when nothing usable remains. */
export function sanitizeAssetName(raw: string): string {
  const base = raw.replace(/\\/g, "/").split("/").pop() || "";
  const dot = base.lastIndexOf(".");
  if (dot <= 0) return "";
  const ext = base.slice(dot + 1).toLowerCase();
  if (!["png", "jpg", "jpeg", "webp", "gif"].includes(ext)) return "";
  let stem = base
    .slice(0, dot)
    .normalize("NFKD")
    .replace(/[^\x20-\x7e]/g, "")
    .replace(/[^A-Za-z0-9 _.\-]+/g, "_")
    .replace(/\.{2,}/g, ".")
    .replace(/\s+/g, " ")
    .replace(/^[ ._-]+|[ ._-]+$/g, "");
  stem = stem.slice(0, 64 - ext.length - 1).replace(/[ ._-]+$/g, "");
  return stem ? `${stem}.${ext}` : "";
}

export async function uploadAsset(file: File, name: string): Promise<MediaAsset> {
  return apiUpload<MediaAsset>(`/media/${encodeURIComponent(name)}`, file, file.type || "application/octet-stream");
}

export async function deleteAsset(name: string): Promise<void> {
  await api(`/media/${encodeURIComponent(name)}`, { method: "DELETE" });
}

// Previews: <img src> cannot send the API token header, so fetch the bytes and use an object URL.
const urlCache = new Map<string, string>();
const inflight = new Map<string, Promise<string>>();

export function previewUrl(asset: Pick<MediaAsset, "name" | "mtime" | "size">): Promise<string> {
  const key = `${asset.name}|${asset.mtime}|${asset.size}`;
  const hit = urlCache.get(key);
  if (hit) return Promise.resolve(hit);
  const pending = inflight.get(key);
  if (pending) return pending;
  const job = apiBlob(`/media/${encodeURIComponent(asset.name)}/raw`)
    .then((blob) => {
      forgetPreview(asset.name); // an older revision of the same file
      const url = URL.createObjectURL(blob);
      urlCache.set(key, url);
      return url;
    })
    .finally(() => inflight.delete(key));
  inflight.set(key, job);
  return job;
}

export function forgetPreview(name: string): void {
  for (const [k, v] of urlCache) {
    if (k.startsWith(`${name}|`)) {
      URL.revokeObjectURL(v);
      urlCache.delete(k);
    }
  }
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(n < 10 * 1024 ? 1 : 0)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}
