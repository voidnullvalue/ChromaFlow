export class ApiError extends Error {
  status: number;
  detail: any;
  constructor(message: string, status: number, detail?: any) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

const TOKEN_KEY = "chromaflow_api_token";

export function getApiToken(): string {
  try {
    return localStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

export function setApiToken(token: string): void {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* storage unavailable */
  }
}

export function clearApiToken(): void {
  setApiToken("");
}

function formatDetail(detail: any): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((e: any) => {
        const loc = Array.isArray(e.loc) ? e.loc.filter((x: any) => x !== "body").join(".") : "";
        return loc ? `${loc}: ${e.msg}` : e.msg || JSON.stringify(e);
      })
      .join("; ");
  }
  if (detail && typeof detail === "object") return detail.message || JSON.stringify(detail);
  return String(detail ?? "request failed");
}

export async function api<T = any>(
  path: string,
  opts: { method?: string; body?: any; query?: Record<string, any> } = {},
): Promise<T> {
  let url = "/api" + path;
  if (opts.query) {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(opts.query)) {
      if (v !== undefined && v !== null) q.set(k, String(v));
    }
    const s = q.toString();
    if (s) url += (url.includes("?") ? "&" : "?") + s;
  }
  const method = opts.method || (opts.body !== undefined ? "POST" : "GET");
  const headers: Record<string, string> = {};
  if (opts.body !== undefined) headers["Content-Type"] = "application/json";
  const token = getApiToken();
  if (token) headers["X-API-Token"] = token;
  let res: Response;
  try {
    res = await fetch(url, {
      method,
      headers,
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
    });
  } catch (e: any) {
    throw new ApiError(`Network error: ${e?.message || "request failed"}`, 0);
  }
  const text = await res.text();
  let data: any = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }
  if (!res.ok) {
    const detail = data && typeof data === "object" ? (data as any).detail ?? data : data;
    if (res.status === 401 || res.status === 403) {
      window.dispatchEvent(new CustomEvent("chromaflow:unauthorized", { detail: detail || "API token required" }));
    }
    throw new ApiError(formatDetail(detail) || `HTTP ${res.status}`, res.status, data);
  }
  return data as T;
}

async function failFrom(res: Response): Promise<never> {
  const text = await res.text();
  let data: any = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }
  const detail = data && typeof data === "object" ? (data as any).detail ?? data : data;
  if (res.status === 401 || res.status === 403) {
    window.dispatchEvent(new CustomEvent("chromaflow:unauthorized", { detail: detail || "API token required" }));
  }
  throw new ApiError(formatDetail(detail) || `HTTP ${res.status}`, res.status, data);
}

function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const token = getApiToken();
  return token ? { ...extra, "X-API-Token": token } : extra;
}

/** Send raw bytes (e.g. a media file) with PUT and return the parsed JSON reply. */
export async function apiUpload<T = any>(path: string, body: Blob, contentType: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch("/api" + path, { method: "PUT", headers: authHeaders({ "Content-Type": contentType }), body });
  } catch (e: any) {
    throw new ApiError(`Network error: ${e?.message || "upload failed"}`, 0);
  }
  if (!res.ok) return failFrom(res);
  return (await res.json()) as T;
}

/** POST raw bytes (e.g. a .zip archive) and return the parsed JSON reply. */
export async function apiPostRaw<T = any>(path: string, body: Blob, contentType = "application/zip"): Promise<T> {
  let res: Response;
  try {
    res = await fetch("/api" + path, { method: "POST", headers: authHeaders({ "Content-Type": contentType }), body });
  } catch (e: any) {
    throw new ApiError(`Network error: ${e?.message || "upload failed"}`, 0);
  }
  if (!res.ok) return failFrom(res);
  return (await res.json()) as T;
}

/** Fetch a binary resource (with the API token) as a Blob, e.g. for an <img> preview behind auth. */
export async function apiBlob(path: string): Promise<Blob> {
  let res: Response;
  try {
    res = await fetch("/api" + path, { headers: authHeaders() });
  } catch (e: any) {
    throw new ApiError(`Network error: ${e?.message || "request failed"}`, 0);
  }
  if (!res.ok) return failFrom(res);
  return await res.blob();
}
