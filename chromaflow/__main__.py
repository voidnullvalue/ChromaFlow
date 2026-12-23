"""ChromaFlow command line entry point.

Usage:
  chromaflow serve [--host 127.0.0.1] [--port 8090] [--data-dir DIR]
  chromaflow demo [--data-dir DIR]
  chromaflow import-ledfx PATH [--apply] [--data-dir DIR]
  chromaflow export PATH [--data-dir DIR]   (PATH ending in .zip also bundles uploaded media)
  chromaflow version
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _data_dir(value: str | None) -> Path:
    base = Path(value or os.environ.get("CHROMAFLOW_DATA_DIR") or (Path.home() / ".local" / "share" / "chromaflow"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def _store(data_dir: str | None):
    from .storage import Store

    return Store(_data_dir(data_dir) / "chromaflow.db")


def cmd_serve(args: argparse.Namespace) -> int:
    from .api import create_app

    base = _data_dir(args.data_dir)
    token = args.api_token or os.environ.get("CHROMAFLOW_API_TOKEN")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        # Remote binding requires a token unless explicitly trusting the LAN.
        from .storage import Store
        store = Store(base / "chromaflow.db")
        stored = store.get_settings().get("api_token")
        if not token and not stored and not args.trust_lan:
            print(
                "Refusing to bind non-loopback host without authentication.\n"
                "Set --api-token or CHROMAFLOW_API_TOKEN, configure api_token in settings via localhost,\n"
                "or pass --trust-lan to auto-authorize private LAN clients (public clients still need a token).",
                file=sys.stderr,
            )
            store.close()
            return 2
        if token:
            store.set_settings({"api_token": token})
        store.close()
        if args.trust_lan:
            print(
                f"Remote access enabled on {args.host}:{args.port}; private LAN clients are trusted without a token"
                + (", public clients require the API token" if token or stored else ", public clients are denied"),
                file=sys.stderr,
            )
        else:
            print(f"Remote access enabled on {args.host}:{args.port} with token authentication", file=sys.stderr)
    app = create_app(db_path=base / "chromaflow.db", trust_lan=args.trust_lan)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .api import demo_items
    from .models import ValidationError
    from .storage import Conflict

    store = _store(args.data_dir)
    try:
        items = demo_items()
        existing = store.view()
        present = [f"{k}/{d['id']}" for k, d in items if d["id"] in existing[k]]
        if present:
            raise Conflict("demo configuration already loaded: " + ", ".join(present[:5]))
        counts = store.put_many(items)
        print(json.dumps({"loaded": True, "counts": counts}, indent=2))
    except (ValidationError, Conflict) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    return 0


def _load_ledfx_source(path: str) -> tuple[str, dict]:
    """Read a local config.json path or fetch a read-only LedFx HTTP API export."""
    if path.startswith(("http://", "https://")):
        import urllib.request

        base = path.split("#", 1)[0].rstrip("/")
        meta: dict = {"source": base}
        try:
            with urllib.request.urlopen(f"{base}/api/info", timeout=10) as resp:  # noqa: S310
                info = json.loads(resp.read().decode("utf-8"))
            if isinstance(info, dict):
                meta["version"] = info.get("version")
                meta["name"] = info.get("name")
        except Exception:  # noqa: BLE001 - info endpoint is optional
            pass
        with urllib.request.urlopen(f"{base}/api/config", timeout=20) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8")
        return raw, meta
    return Path(path).read_text(encoding="utf-8"), {"source": str(path)}


def cmd_import_ledfx(args: argparse.Namespace) -> int:
    from .ledfx import import_ledfx
    from .models import ValidationError

    store = _store(args.data_dir)
    try:
        raw, meta = _load_ledfx_source(args.path)
        report = import_ledfx(store, raw, dry_run=not args.apply, confirm=args.apply,
                              overwrite=args.overwrite, meta=meta)
        print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValidationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()


def cmd_export(args: argparse.Namespace) -> int:
    store = _store(args.data_dir)
    try:
        if str(args.path).lower().endswith(".zip"):
            with open(args.path, "wb") as fh:
                manifest = store.export_archive(fh)
            print(f"exported configuration and {len(manifest['media'])} media asset(s) to {args.path}")
        else:
            Path(args.path).write_text(json.dumps(store.export_config(), indent=2), encoding="utf-8")
            print(f"exported configuration to {args.path}")
    finally:
        store.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    from . import __version__

    parser = argparse.ArgumentParser(prog="chromaflow", description="Spatially aware lighting engine")
    parser.add_argument("--version", action="version", version=f"chromaflow {__version__}")
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("serve", help="Run the ChromaFlow web UI and engine service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--api-token", default=None)
    p.add_argument("--trust-lan", action="store_true",
                   help="Auto-authorize private LAN clients without a token (public clients still require one)")
    p.add_argument("--log-level", default="info")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("demo", help="Load a preview-only demo room")
    p.add_argument("--data-dir", default=None)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("import-ledfx", help="Dry-run or apply a LedFx config.json export or LedFx URL")
    p.add_argument("path", help="path to config.json or LedFx base URL (read-only GET /api/config)")
    p.add_argument("--apply", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--data-dir", default=None)
    p.set_defaults(func=cmd_import_ledfx)

    p = sub.add_parser("export", help="Export configuration JSON (no credentials); a .zip PATH also includes uploaded media")
    p.add_argument("path")
    p.add_argument("--data-dir", default=None)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("version", help="Print version")
    p.set_defaults(func=lambda a: (print(__version__), 0)[1])

    p = sub.add_parser("benchmark", help="Benchmark the render/compositor path (no packets sent)")
    p.add_argument("--samples", type=int, default=10000)
    p.add_argument("--devices", type=int, default=10)
    p.add_argument("--rooms", type=int, default=4)
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--target-fps", type=float, default=30.0)

    p.add_argument("--effects", action="store_true",
                   help="Time every generator and preset instead (CPU ms per frame, as Markdown tables)")

    def _cmd_benchmark(a: argparse.Namespace) -> int:
        from .benchmark import format_effects_benchmark, run_benchmark, run_effects_benchmark

        if a.effects:
            print(format_effects_benchmark(run_effects_benchmark()))
            return 0

        print(json.dumps(run_benchmark(a.samples, a.devices, a.seconds, a.target_fps, a.rooms), indent=2))
        return 0

    p.set_defaults(func=_cmd_benchmark)

    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
