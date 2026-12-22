import { h, mount } from "../dom";
import { icon } from "../icons";
import { MediaAsset, deleteAsset, forgetPreview, formatBytes, media, previewUrl, refreshMedia, sanitizeAssetName, subscribeMedia, uploadAsset } from "../media";
import { errorMessage } from "../store";
import { badge, btn, confirmDialog, emptyState, iconBtn, sectionHead, toast } from "../ui";

const ACCEPT = ".png,.jpg,.jpeg,.webp,.gif,image/png,image/jpeg,image/webp,image/gif";

function describe(a: MediaAsset): string {
  const parts: string[] = [];
  if (a.width && a.height) parts.push(`${a.width}×${a.height}`);
  if (a.builtin) parts.push("built-in");
  else if (a.format) parts.push(a.format);
  if (!a.builtin) parts.push(formatBytes(a.size));
  if (a.frames && a.frames > 1) parts.push(`${a.frames} frames${a.duration ? ` · ${a.duration.toFixed(1)} s` : ""}`);
  return parts.join(" · ");
}

/** Media library: upload, preview and delete the pictures and GIFs that `image` effect layers sample. */
export function renderMedia(root: HTMLElement): () => void {
  let disposed = false;
  let busy = false;
  const grid = h("div", { class: "media-grid" });
  const notices = h("div", { class: "stack" });
  const summary = h("span", { class: "muted small" });
  const fileInput = h("input", {
    type: "file", accept: ACCEPT, multiple: true, class: "media-file-input", "aria-label": "Choose image or GIF files to upload",
    onChange: () => {
      const files = Array.from(fileInput.files || []);
      fileInput.value = "";
      void upload(files);
    },
  }) as HTMLInputElement;
  const uploadBtn = btn("Upload images", { icon: "upload", variant: "primary", onClick: () => fileInput.click() });
  const refreshBtn = btn("Refresh", { icon: "refresh", variant: "ghost", onClick: () => void reload() });
  const drop = h(
    "div",
    { class: "media-drop", role: "button", tabindex: 0, "aria-label": "Drop image files here or press Enter to choose files" },
    icon("upload", 22),
    h("div", null, h("strong", { text: "Drop PNG, JPEG, WebP or GIF files here" }), h("div", { class: "muted small", text: "or click to browse. Files are stored on the ChromaFlow host and used by Image / GIF effect layers." })),
  );
  drop.addEventListener("click", () => fileInput.click());
  drop.addEventListener("keydown", (e: KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  const setDrag = (v: boolean) => drop.classList.toggle("dragging", v);
  for (const ev of ["dragenter", "dragover"]) {
    drop.addEventListener(ev, (e) => {
      e.preventDefault();
      setDrag(true);
    });
  }
  drop.addEventListener("dragleave", () => setDrag(false));
  drop.addEventListener("drop", (e: DragEvent) => {
    e.preventDefault();
    setDrag(false);
    void upload(Array.from(e.dataTransfer?.files || []));
  });

  const layout = h(
    "div",
    { class: "view media-view" },
    sectionHead("Media", "Pictures and animated GIFs that Image / GIF effect layers map onto walls, floors and strips.", h("div", { class: "row gap" }, refreshBtn, uploadBtn)),
    notices,
    drop,
    fileInput,
    h("div", { class: "row gap align-center" }, summary),
    grid,
  );
  mount(root, layout);

  async function reload(): Promise<void> {
    await refreshMedia();
  }

  async function upload(files: File[]): Promise<void> {
    if (busy || files.length === 0) return;
    if (media.status && !media.status.pillow) {
      toast("Uploads need Pillow: pip install 'chromaflow[media]'", "error");
      return;
    }
    busy = true;
    uploadBtn.disabled = true;
    drop.classList.add("busy");
    const maxBytes = media.status?.limits.max_upload_bytes ?? 8 * 1024 * 1024;
    let ok = 0;
    for (const file of files) {
      const name = sanitizeAssetName(file.name);
      if (!name) {
        toast(`“${file.name}” is not a PNG, JPEG, WebP or GIF file name`, "error");
        continue;
      }
      if (file.size > maxBytes) {
        toast(`“${file.name}” is too large (limit ${formatBytes(maxBytes)})`, "error");
        continue;
      }
      if (media.assets.some((a) => a.name === name && !a.builtin) && !(await confirmDialog("Replace asset?", `“${name}” already exists. Replace it with the new file? Effects using it update immediately.`, "Replace", true))) continue;
      try {
        await uploadAsset(file, name);
        forgetPreview(name);
        ok++;
        if (name !== file.name) toast(`Stored as “${name}”`, "info");
      } catch (e) {
        toast(`${file.name}: ${errorMessage(e)}`, "error", 7000);
      }
    }
    busy = false;
    uploadBtn.disabled = false;
    drop.classList.remove("busy");
    if (ok) toast(ok === 1 ? "Uploaded" : `Uploaded ${ok} files`, "success");
    await reload();
  }

  function card(a: MediaAsset): HTMLElement {
    const thumb = h("div", { class: `media-thumb${a.width && a.width <= 96 ? " pixelated" : ""}` });
    if (a.kind === "invalid" || a.error) {
      thumb.appendChild(h("div", { class: "media-thumb-note", title: a.error || "" }, icon("warning", 20), h("span", { text: a.kind === "invalid" ? "Unreadable" : "No preview" })));
    }
    if (a.kind !== "invalid") {
      const img = h("img", { alt: a.label || a.name, loading: "lazy", decoding: "async", draggable: false }) as HTMLImageElement;
      img.addEventListener("error", () => img.remove());
      thumb.appendChild(img);
      previewUrl(a).then((url) => { if (!disposed) img.src = url; }).catch(() => img.remove());
    }
    const users = a.used_by || [];
    const actions = a.builtin
      ? null
      : h(
          "div",
          { class: "row gap-sm" },
          iconBtn("copy", "Copy asset name", async () => {
            try {
              await navigator.clipboard.writeText(a.name);
              toast("Name copied", "success", 1800);
            } catch {
              toast(a.name, "info");
            }
          }),
          iconBtn("trash", "Delete asset", async () => {
            const warn = users.length ? ` It is used by ${users.map((u) => `“${u.name}”`).join(", ")}; those layers will show an idle shimmer until you pick another asset.` : "";
            if (!(await confirmDialog("Delete asset?", `Delete “${a.name}” from the media library?${warn}`, "Delete", true))) return;
            try {
              await deleteAsset(a.name);
              forgetPreview(a.name);
              toast("Asset deleted", "success");
              await reload();
            } catch (e) {
              toast(errorMessage(e), "error");
            }
          }, "danger"),
        );
    return h(
      "div",
      { class: "card media-card" },
      thumb,
      h(
        "div",
        { class: "media-info" },
        h("div", { class: "media-name", title: a.name, text: a.name }),
        a.label ? h("div", { class: "muted small", text: a.label }) : null,
        h("div", { class: "muted small mono", text: describe(a) || "—" }),
        a.error && a.kind === "invalid" ? h("div", { class: "small media-error", text: a.error }) : null,
        h(
          "div",
          { class: "row gap-sm wrap media-tags" },
          a.kind === "animation" ? badge("Animated", "violet") : null,
          a.builtin ? badge("Built-in", "cyan") : null,
          a.kind === "invalid" ? badge("Invalid", "error") : null,
          users.length ? badge(`Used by ${users.length} effect${users.length === 1 ? "" : "s"}`, "ok") : null,
        ),
      ),
      actions ? h("div", { class: "media-actions" }, actions) : null,
    );
  }

  function update(): void {
    if (disposed) return;
    mount(notices);
    if (media.status && !media.status.pillow) {
      notices.appendChild(
        h(
          "div",
          { class: "notice warn", role: "status" },
          icon("warning", 16),
          h("div", null, h("strong", { text: "Pillow is not installed. " }), h("span", { text: "Uploading, validating and previewing your own images and GIFs needs it: " }), h("code", { text: "pip install 'chromaflow[media]'" }), h("span", { text: ". The built-in pictures below still work, and existing files can be deleted." })),
        ),
      );
    }
    if (media.error) {
      notices.appendChild(h("div", { class: "notice error", role: "alert" }, icon("warning", 16), h("div", null, h("strong", { text: "Could not load the media library. " }), h("span", { text: media.error }), " ", btn("Retry", { small: true, variant: "soft", onClick: () => void reload() }))));
    }
    const uploadsOn = !media.status || media.status.pillow;
    uploadBtn.disabled = busy || !uploadsOn;
    drop.classList.toggle("disabled", !uploadsOn);
    mount(grid);
    if (!media.loaded) {
      summary.textContent = "Loading…";
      for (let i = 0; i < 4; i++) grid.appendChild(h("div", { class: "card media-card media-skeleton", "aria-hidden": "true" }, h("div", { class: "media-thumb" }), h("div", { class: "media-info" }, h("div", { class: "skeleton-line" }), h("div", { class: "skeleton-line short" }))));
      return;
    }
    const mine = media.assets.filter((a) => !a.builtin);
    const builtin = media.assets.filter((a) => a.builtin);
    const total = mine.reduce((s, a) => s + a.size, 0);
    const limit = media.status?.limits;
    summary.textContent = `${mine.length} uploaded asset${mine.length === 1 ? "" : "s"} · ${formatBytes(total)}${limit ? ` of ${formatBytes(limit.max_total_bytes)}` : ""} · up to ${limit ? formatBytes(limit.max_upload_bytes) : "8 MB"} per file`;
    if (mine.length === 0 && !media.error) {
      grid.appendChild(
        h("div", { class: "media-empty" }, emptyState("No uploaded images yet", uploadsOn ? "Upload a PNG, JPEG, WebP or GIF above to use it in an Image / GIF effect layer. Built-in pictures are listed below." : "Install Pillow to upload your own pictures. Built-in pictures are listed below.", uploadsOn ? btn("Upload images", { icon: "upload", variant: "primary", onClick: () => fileInput.click() }) : null)),
      );
    }
    for (const a of mine) grid.appendChild(card(a));
    if (builtin.length) {
      grid.appendChild(h("h3", { class: "media-group-title", text: "Built-in pictures" }));
      for (const a of builtin) grid.appendChild(card(a));
    }
  }

  const unsub = subscribeMedia(update);
  update();
  void reload();
  return () => {
    disposed = true;
    unsub();
  };
}
