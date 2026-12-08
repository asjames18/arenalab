#!/usr/bin/env python3
"""ArenaLab v0.3 Local Web Studio Server (3-stage ML memory compiler, zero external dependencies)."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import engine

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 20 * 1024 * 1024  # 20 MB cap for uploaded .onnx/.dag/.json


def _resolve_graph_from_payload(payload: dict[str, Any]) -> engine.GraphModel:
    if "preset" in payload and payload["preset"]:
        presets = engine.get_presets()
        key = str(payload["preset"])
        if key not in presets:
            raise ValueError(f"Unknown preset '{key}'. Available: {list(presets.keys())}")
        return presets[key]

    fmt = str(payload.get("format", "")).lower().strip()
    filename = str(payload.get("filename", "uploaded_model"))
    stem = Path(filename).stem or "uploaded_model"
    content = payload.get("content")
    if content is None:
        raise ValueError("Request must include either 'preset' or ('format' + 'content')")

    if fmt == "dag":
        return engine.parse_dag_text(str(content), name=stem)
    if fmt == "json":
        return engine.parse_json_graph(str(content), name=stem)
    if fmt == "onnx_b64":
        raw = base64.b64decode(str(content), validate=True)
        return engine.parse_onnx_bytes(raw, name=stem)
    raise ValueError(f"Unsupported format '{fmt}'. Expected 'dag', 'json', or 'onnx_b64'.")


class ArenaLabHandler(BaseHTTPRequestHandler):
    server_version = "ArenaLab/0.3"

    def log_message(self, fmt: str, *args: Any) -> None:
        if getattr(self.server, "quiet", False):
            return
        super().log_message(fmt, *args)

    def _send_bytes(self, status: int, body: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, obj: Any) -> None:
        body = json.dumps(obj).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError(f"Invalid Content-Length: {length}")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            index_file = STATIC_DIR / "index.html"
            if not index_file.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI index.html not found"})
                return
            self._send_bytes(HTTPStatus.OK, index_file.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/api/health":
            presets = engine.get_presets()
            self._send_json(HTTPStatus.OK, {
                "ok": True,
                "version": "0.3.0",
                "minpeak_ready": engine.MINPEAK_BIN.exists(),
                "remat_zero_ready": engine.REMAT_ZERO_BIN.exists(),
                "fast_minimalloc_ready": engine.FAST_MINIMALLOC_BIN.exists(),
                "presets_count": len(presets),
            })
            return

        if path == "/api/presets":
            presets = engine.get_presets()
            items = [
                {
                    "id": k,
                    "name": gm.name,
                    "description": gm.description,
                    "n_nodes": gm.n_nodes,
                    "n_tensors": len(gm.tensors),
                    "unit": gm.unit,
                    "default_budget": gm.default_budget,
                    "default_remat_budget": gm.default_remat_budget,
                    "is_training": gm.is_training,
                }
                for k, gm in presets.items()
            ]
            self._send_json(HTTPStatus.OK, {"presets": items})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            payload = self._read_json_body()
            if path == "/api/optimize":
                gm = _resolve_graph_from_payload(payload)
                result = engine.optimize_graph(
                    gm,
                    alignment=int(payload.get("alignment", 16)),
                    minpeak_timeout=float(payload.get("minpeak_timeout", 0.5)),
                    minimalloc_timeout=float(payload.get("minimalloc_timeout", 2.0)),
                    budget_bytes=int(payload["budget_bytes"]) if payload.get("budget_bytes") else None,
                    remat_enabled=bool(payload.get("remat_enabled", False)),
                    remat_timeout=float(payload.get("remat_timeout", 0.4)),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/pareto":
                gm = _resolve_graph_from_payload(payload)
                ratios = payload.get("ratios")
                if ratios is not None:
                    ratios = [float(r) for r in ratios]
                pareto = engine.scan_pareto(
                    gm,
                    alignment=int(payload.get("alignment", 16)),
                    ratios=ratios,
                )
                self._send_json(HTTPStatus.OK, pareto)
                return

            if path == "/api/export/header":
                result = payload.get("result")
                if not isinstance(result, dict):
                    gm = _resolve_graph_from_payload(payload)
                    result = engine.optimize_graph(
                        gm,
                        alignment=int(payload.get("alignment", 16)),
                        minpeak_timeout=float(payload.get("minpeak_timeout", 0.5)),
                        minimalloc_timeout=float(payload.get("minimalloc_timeout", 2.0)),
                        budget_bytes=int(payload["budget_bytes"]) if payload.get("budget_bytes") else None,
                        remat_enabled=bool(payload.get("remat_enabled", False)),
                        remat_timeout=float(payload.get("remat_timeout", 0.4)),
                    )
                header_text = engine.export_c_header(result, which=str(payload.get("which", "optimized")))
                self._send_bytes(
                    HTTPStatus.OK,
                    header_text.encode("utf-8"),
                    "text/plain; charset=utf-8",
                    {"Content-Disposition": 'attachment; filename="arena_plan.h"'},
                )
                return

            if path == "/api/export/svg":
                result = payload.get("result")
                if not isinstance(result, dict):
                    gm = _resolve_graph_from_payload(payload)
                    result = engine.optimize_graph(
                        gm,
                        alignment=int(payload.get("alignment", 16)),
                        minpeak_timeout=float(payload.get("minpeak_timeout", 0.5)),
                        minimalloc_timeout=float(payload.get("minimalloc_timeout", 2.0)),
                        budget_bytes=int(payload["budget_bytes"]) if payload.get("budget_bytes") else None,
                        remat_enabled=bool(payload.get("remat_enabled", False)),
                        remat_timeout=float(payload.get("remat_timeout", 0.4)),
                    )
                svg_text = engine.export_svg(result)
                self._send_bytes(
                    HTTPStatus.OK,
                    svg_text.encode("utf-8"),
                    "image/svg+xml; charset=utf-8",
                    {"Content-Disposition": 'attachment; filename="arena_comparison.svg"'},
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Optimization error: {exc}"})


def make_server(host: str = "127.0.0.1", port: int = 8765, quiet: bool = False) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), ArenaLabHandler)
    srv.quiet = quiet  # type: ignore[attr-defined]
    return srv


def main() -> None:
    parser = argparse.ArgumentParser(description="ArenaLab v0.3 Local Web Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args()

    srv = make_server(host=args.host, port=args.port)
    print(f"ArenaLab v0.3 studio running at http://{args.host}:{args.port}/ (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ArenaLab...")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
