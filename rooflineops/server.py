"""HTTP & JSON API SRE Workbench for RooflineOps."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict
from urllib.parse import urlparse

from .agent import run_autonomous_triage, run_visual_diagnostics, verify_replacement_recovery
from .gpu_gate import SYNTHETIC_SCENARIOS
from .nebius_client import (
    DEFAULT_NVIDIA_MODEL,
    NEBIUS_BASE_URL,
    SUPPORTED_NEMOTRON_MODELS,
    VISION_NVIDIA_MODEL,
)
from .roofline import GPU_SPECS, MODEL_PRESETS
from .xid_parser import (
    SAMPLE_DMESG_XID_LOG,
    SAMPLE_NCCL_LOG,
    SAMPLE_NVIDIA_SMI_XML,
    parse_dmesg_xid_log,
    parse_nccl_busbw_log,
    parse_nvidia_smi_xml,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def make_handler():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Dict, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(min(length, 8_000_000)).decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/api/health":
                self._send_json(
                    {
                        "status": "ok",
                        "nebius_configured": bool(os.environ.get("NEBIUS_API_KEY", "").strip()),
                        "vision_model": VISION_NVIDIA_MODEL,
                    }
                )
                return
            if path == "/api/catalog":
                self._send_json(
                    {
                        "gpus": [g.to_dict() for g in GPU_SPECS.values()],
                        "models": [m.to_dict() for m in MODEL_PRESETS.values()],
                        "scenarios": [
                            {"id": "live", "label": "Live Local / Nebius AI Cloud Node (nvidia-smi)"}
                        ]
                        + [{"id": k, "label": v["label"]} for k, v in SYNTHETIC_SCENARIOS.items()],
                        "sample_dmesg": SAMPLE_DMESG_XID_LOG.strip(),
                        "sample_xml": SAMPLE_NVIDIA_SMI_XML.strip(),
                        "sample_nccl": SAMPLE_NCCL_LOG.strip(),
                        "nebius": {
                            "base_url": NEBIUS_BASE_URL,
                            "default_model": DEFAULT_NVIDIA_MODEL,
                            "vision_model": VISION_NVIDIA_MODEL,
                            "supported_models": list(SUPPORTED_NEMOTRON_MODELS),
                            "api_key_configured": bool(os.environ.get("NEBIUS_API_KEY", "").strip()),
                        },
                    }
                )
                return

            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            target = (STATIC_DIR / rel).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            ctype, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/triage":
                    result = run_autonomous_triage(
                        scenario=body.get("scenario", "healthy_hgx_h200_nebius"),
                        gpu_id=body.get("gpu_id", "h200_sxm"),
                        num_gpus=int(body.get("num_gpus", 8)),
                        model_id=body.get("model_id", "nemotron_3_super_120b"),
                        weight_bpw=float(body.get("weight_bpw", 4.5)),
                        kv_precision=body.get("kv_precision", "fp8"),
                        context_len=int(body.get("context_len", 32768)),
                        batch_size=int(body.get("batch_size", 4)),
                        os_mode=body.get("os_mode", "headless_linux"),
                        run_cuda_probe=bool(body.get("run_cuda_probe", False)),
                    )
                    self._send_json(result)
                elif path == "/api/parse/dmesg":
                    self._send_json(
                        parse_dmesg_xid_log(body.get("log_text", ""), node_name=body.get("node_name", "nebius-hgx-node04"))
                    )
                elif path == "/api/parse/xml":
                    self._send_json(
                        parse_nvidia_smi_xml(body.get("xml_text", ""), node_name=body.get("node_name", "nebius-hgx-node04"))
                    )
                elif path == "/api/parse/nccl":
                    self._send_json(parse_nccl_busbw_log(body.get("log_text", ""), gpu_id=body.get("gpu_id", "h200_sxm")))
                elif path == "/api/analyze/vision":
                    self._send_json(
                        run_visual_diagnostics(
                            image_data_url=body.get("image_data_url", ""),
                            context_note=body.get("context_note", ""),
                            node_name=body.get("node_name", "nebius-h200-hgx-04"),
                        )
                    )
                elif path == "/api/verify_recovery":
                    self._send_json(
                        verify_replacement_recovery(
                            faulty_scenario=body.get("scenario", "straggler_thermal_gpu5"),
                            gpu_id=body.get("gpu_id", "h200_sxm"),
                            num_gpus=int(body.get("num_gpus", 8)),
                            model_id=body.get("model_id", "nemotron_3_super_120b"),
                            weight_bpw=float(body.get("weight_bpw", 4.5)),
                            kv_precision=body.get("kv_precision", "fp8"),
                            context_len=int(body.get("context_len", 32768)),
                            batch_size=int(body.get("batch_size", 4)),
                            os_mode=body.get("os_mode", "headless_linux"),
                        )
                    )
                else:
                    self._send_json({"error": "Unknown endpoint"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return Handler


def run_server(host: str = "127.0.0.1", port: int = 8788, open_browser: bool = False) -> None:
    server = ThreadingHTTPServer((host, port), make_handler())
    url = f"http://{host}:{port}"
    print(f"RooflineOps SRE Workbench running at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    default_host = os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    default_port = int(os.environ.get("PORT", "8788"))
    parser = argparse.ArgumentParser(description="RooflineOps — NVIDIA HGX Hardware Gate & Nebius AI SRE Workbench")
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, open_browser=args.open)


if __name__ == "__main__":
    main()
