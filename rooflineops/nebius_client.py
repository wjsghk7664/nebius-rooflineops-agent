"""Nebius Token Factory client (2026 OpenAI-compatible REST) targeting NVIDIA Nemotron 3 / 3.5 models."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Dict, Optional

NEBIUS_BASE_URL = os.environ.get("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1").rstrip("/")
DEFAULT_NVIDIA_MODEL = os.environ.get("NEBIUS_NVIDIA_MODEL", "nvidia/nemotron-3-super-120b-a12b")

SUPPORTED_NEMOTRON_MODELS = (
    "nvidia/nemotron-3-nano-30b-a3b",
    "nvidia/nemotron-3-super-120b-a12b",
    "nvidia/Nemotron-3.5-Super-VL",
    "nvidia/Nemotron-3-Ultra-550B",
    "nvidia/Llama-3_1-Nemotron-Ultra-253B-v1",
)

NEMOTRON_TIERS = {
    "NANO": {
        "model": "nvidia/nemotron-3-nano-30b-a3b",
        "cost_savings_vs_ultra_pct": 82,
        "role": "Fast Verification & Low-Latency Gate Confirmation",
    },
    "SUPER": {
        "model": "nvidia/nemotron-3-super-120b-a12b",
        "cost_savings_vs_ultra_pct": 54,
        "role": "Deep Multi-Signal Hardware RCA & Roofline Right-Sizing",
    },
    "ULTRA": {
        "model": "nvidia/Nemotron-3-Ultra-550B",
        "cost_savings_vs_ultra_pct": 0,
        "role": "Escalated Fatal-RMA & Multi-Node Fleet Quarantine Synthesis",
    },
}

NEMOTRON_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "quarantine_slurm_node",
            "description": "Generate verified Slurm DRAIN command for an HGX node failing hardware gate.",
            "parameters": {"type": "object", "properties": {"node_name": {"type": "string"}, "reason": {"type": "string"}}, "required": ["node_name", "reason"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_replacement_node",
            "description": "Run 5-second hardware gate & roofline check on replacement HGX node before resuming training/inference.",
            "parameters": {"type": "object", "properties": {"scenario": {"type": "string"}}, "required": ["scenario"]},
        },
    },
]


def select_nemotron_tier(hw: Dict, rf: Dict) -> Dict:
    """Multi-tier NVIDIA Nemotron 3 cost/latency router for Nebius Token Factory."""
    num_gpus = int(rf.get("inputs", {}).get("num_gpus", 8))
    worst = hw.get("worst_severity", "CLEAN")
    hw_bad = hw.get("verdict") != "PASS"
    rf_bad = rf.get("verdict") != "PASS"

    if worst == "FATAL_RMA" or (hw_bad and num_gpus > 8):
        tier = "ULTRA"
        reason = f"Escalated to Nemotron-3-Ultra-550B: {worst} / {num_gpus}-GPU blast-radius quarantine requires frontier RCA."
    elif hw_bad or rf_bad:
        tier = "SUPER"
        reason = "Routed to Nemotron-3-Super-120B (12B active MoE): single-node straggler/throttle/VRAM RCA at 54% lower token cost than Ultra."
    else:
        tier = "NANO"
        reason = "Routed to Nemotron-3-Nano-30B (3B active MoE): clean hardware gate & roofline PASS — fast verification saving 82% token cost."

    meta = NEMOTRON_TIERS[tier]
    return {
        "tier": tier,
        "model": meta["model"],
        "role": meta["role"],
        "reason": reason,
        "cost_savings_vs_ultra_pct": meta["cost_savings_vs_ultra_pct"],
    }


def call_nebius_nvidia_reasoner(
    system_prompt: str,
    user_payload: Dict,
    model: Optional[str] = None,
    timeout_s: int = 45,
) -> Dict:
    """Invoke NVIDIA Nemotron on Nebius Token Factory when NEBIUS_API_KEY is set."""
    api_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    chosen_model = model or DEFAULT_NVIDIA_MODEL
    if not api_key:
        return {
            "mode": "offline_physics_fallback",
            "model": chosen_model,
            "endpoint": f"{NEBIUS_BASE_URL}/chat/completions",
            "content": None,
            "note": "Set NEBIUS_API_KEY to invoke live NVIDIA Nemotron 3 Super reasoning on Nebius Token Factory.",
        }

    req_body = {
        "model": chosen_model,
        "temperature": 0.1,
        "max_tokens": 750,
        "tools": NEMOTRON_TOOL_SCHEMAS,
        "tool_choice": "none",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, indent=2)},
        ],
    }
    req = urllib.request.Request(
        f"{NEBIUS_BASE_URL}/chat/completions",
        data=json.dumps(req_body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        return {
            "mode": "nebius_token_factory_live",
            "model": chosen_model,
            "endpoint": f"{NEBIUS_BASE_URL}/chat/completions",
            "content": text,
            "usage": data.get("usage", {}),
        }
    except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
        return {
            "mode": "nebius_api_error_fallback",
            "model": chosen_model,
            "endpoint": f"{NEBIUS_BASE_URL}/chat/completions",
            "content": None,
            "error": str(exc),
        }
