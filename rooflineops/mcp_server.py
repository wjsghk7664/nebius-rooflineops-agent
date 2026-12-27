"""JSON-RPC 2.0 MCP Server (stdio) exposing 7 GPU hardware gate, roofline & VL diagnostic tools."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict

from .agent import run_autonomous_triage, run_visual_diagnostics
from .gpu_gate import run_hardware_audit
from .roofline import simulate_roofline
from .xid_parser import parse_dmesg_xid_log, parse_nccl_busbw_log, parse_nvidia_smi_xml

TOOLS = [
    {
        "name": "audit_gpu_node",
        "description": "Run 5-second NVIDIA HGX hardware gate (TDP, throttle, PCIe lanes, NVLink CRC, NCCL straggler z-score, cgroup RAM).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario": {"type": "string", "default": "live"},
                "run_cuda_probe": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "parse_xid_dmesg",
        "description": "Decode Linux dmesg NVRM Xid kernel logs (Hopper/Blackwell taxonomy) and emit Slurm/Kubernetes quarantine commands.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "log_text": {"type": "string"},
                "node_name": {"type": "string", "default": "nebius-hgx-node04"},
            },
            "required": ["log_text"],
        },
    },
    {
        "name": "parse_nvidia_smi_xml",
        "description": "Parse raw `nvidia-smi -q -x` XML telemetry dumps for power caps, ECC DBE, row remapping, and PCIe degradation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "xml_text": {"type": "string"},
                "node_name": {"type": "string", "default": "nebius-hgx-node04"},
            },
            "required": ["xml_text"],
        },
    },
    {
        "name": "simulate_llm_roofline",
        "description": "Compute physical VRAM breakdown, log-log roofline operating point (FLOP/B), decode/prefill ceilings & $/1M tokens.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "gpu_id": {"type": "string"},
                "num_gpus": {"type": "integer"},
                "model_id": {"type": "string"},
                "weight_bpw": {"type": "number"},
                "kv_precision": {"type": "string"},
                "context_len": {"type": "integer"},
                "batch_size": {"type": "integer"},
            },
        },
    },
    {
        "name": "parse_nccl_busbw",
        "description": "Parse nccl-tests all_reduce_perf output and audit NVLink busbw efficiency against Hopper/Blackwell line rate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "log_text": {"type": "string"},
                "gpu_id": {"type": "string", "default": "h200_sxm"},
            },
            "required": ["log_text"],
        },
    },
    {
        "name": "analyze_dashboard_screenshot",
        "description": "Analyze a Grafana / DCGM / Slurm PNG screenshot via NVIDIA Nemotron-3.5-Super-VL and emit quarantine runbooks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_data_url": {"type": "string"},
                "context_note": {"type": "string", "default": ""},
                "node_name": {"type": "string", "default": "nebius-h200-hgx-04"},
            },
            "required": ["image_data_url"],
        },
    },
    {
        "name": "diagnose_cluster",
        "description": "Run end-to-end RooflineOps triage (HGX Hardware Gate -> Physical Roofline -> Multi-turn Nebius Nemotron 3).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario": {"type": "string"},
                "gpu_id": {"type": "string"},
                "num_gpus": {"type": "integer"},
                "model_id": {"type": "string"},
            },
        },
    },
]


def handle_rpc_request(req: Dict[str, Any]) -> Dict[str, Any]:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "rooflineops-mcp", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        try:
            if name == "audit_gpu_node":
                out = run_hardware_audit(
                    scenario=args.get("scenario", "live"),
                    run_cuda_probe=bool(args.get("run_cuda_probe", False)),
                )
            elif name == "parse_xid_dmesg":
                out = parse_dmesg_xid_log(args.get("log_text", ""), node_name=args.get("node_name", "nebius-hgx-node04"))
            elif name == "parse_nvidia_smi_xml":
                out = parse_nvidia_smi_xml(args.get("xml_text", ""), node_name=args.get("node_name", "nebius-hgx-node04"))
            elif name == "parse_nccl_busbw":
                out = parse_nccl_busbw_log(args.get("log_text", ""), gpu_id=args.get("gpu_id", "h200_sxm"))
            elif name == "analyze_dashboard_screenshot":
                out = run_visual_diagnostics(
                    image_data_url=args.get("image_data_url", ""),
                    context_note=args.get("context_note", ""),
                    node_name=args.get("node_name", "nebius-h200-hgx-04"),
                )
            elif name == "simulate_llm_roofline":
                out = simulate_roofline(**args)
            elif name == "diagnose_cluster":
                out = run_autonomous_triage(**args)
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {name}"}}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}]},
            }
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unsupported method: {method}"}}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "id" not in req:
            continue
        sys.stdout.write(json.dumps(handle_rpc_request(req), ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
