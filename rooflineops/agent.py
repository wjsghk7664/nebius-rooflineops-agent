"""Autonomous RooflineOps SRE Triage Agent (GPU-Gate -> Roofline -> Multi-Turn Nemotron 3 -> Verifier)."""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from typing import Any, Callable, Dict, List, Optional

from .gpu_gate import run_hardware_audit
from .nebius_client import (
    analyze_dashboard_screenshot_vl,
    run_nemotron_tool_loop,
    select_nemotron_tier,
)
from .roofline import compare_nebius_nvidia_fleet, simulate_batch_sweep, simulate_roofline
from .xid_parser import generate_sre_runbook

SYSTEM_PROMPT = (
    "You are RooflineOps Agent, a principal NVIDIA HGX H100/H200/B200 GPU Cluster SRE on Nebius AI Cloud. "
    "Diagnose strictly from measured telemetry (nvidia-smi, NVLink/IB counters, NCCL step z-scores, dmesg Xids, "
    "and physical roofline equations). Never invent metrics. Output concise sections: (1) Root Cause, "
    "(2) Go/No-Go Node Verdict, (3) Slurm/Kubernetes Quarantine Plan, and (4) Optimal Nebius NVIDIA Deployment."
)


def _compute_goodput_and_blast_radius(hw: Dict, rf: Dict) -> Dict:
    """Quantify effective Cluster Goodput % and $/day wasted if a straggler or dead GPU stays in rotation."""
    hourly_node = float(rf["performance"]["cluster_hourly_usd"])
    gpus = hw.get("gpus") or []
    active_steps = [g["nccl_step_ms"] for g in gpus if g.get("nccl_step_ms", 0.0) > 0]
    worst = hw.get("worst_severity", "CLEAN")

    if worst == "FATAL_RMA":
        goodput_pct = 0.0
        drag_pct = 100.0
        cause = "Hard node outage (FATAL_RMA / bus drop) halts synchronous job until drained"
    elif hw.get("verdict") == "PASS":
        goodput_pct = 100.0
        drag_pct = 0.0
        cause = "Clean node — all 8 HGX ranks balanced within nominal <1% variance"
    elif active_steps and len(active_steps) >= 3:
        med = statistics.median(active_steps)
        mx = max(active_steps)
        raw_gp = round(min(100.0, (med / max(1e-6, mx)) * 100.0), 1)
        raw_drag = round(max(0.0, 100.0 - raw_gp), 1)
        goodput_pct = raw_gp
        drag_pct = raw_drag
        cause = f"NCCL synchronous barrier dragged by slowest rank ({mx:.1f}ms vs {med:.1f}ms median)"
    else:
        bw_r = float(hw.get("measured_bw_ratio", 0.7))
        goodput_pct = round(max(10.0, min(95.0, bw_r * 100.0)), 1)
        drag_pct = round(100.0 - goodput_pct, 1)
        cause = "Hardware power-cap / PCIe downgrade / cgroup limit reduces usable throughput"

    node_waste_hr = round(hourly_node * (drag_pct / 100.0), 2)
    node_waste_day = round(node_waste_hr * 24.0, 2)
    fleet_64_waste_day = round(node_waste_day * 8.0, 2)
    return {
        "goodput_pct": goodput_pct,
        "straggler_tax_pct": drag_pct,
        "node_waste_usd_hr": node_waste_hr,
        "node_waste_usd_day": node_waste_day,
        "fleet_64gpu_waste_usd_day": fleet_64_waste_day,
        "cause": cause,
    }


def _deterministic_sre_report(hw: Dict, rf: Dict, goodput: Dict, routing: Dict) -> str:
    lines: List[str] = [
        f"# SRE TRIAGE BRIEF — `{hw.get('node_name', 'node')}`",
        f"- **Hardware Gate**: `{hw['verdict']}` (`{hw.get('worst_severity', 'CLEAN')}`)",
        f"- **Workload Roofline**: `{rf['verdict']}` (`{rf['model']['name']}` on `{rf['inputs']['num_gpus']}x {rf['gpu']['name']}`)",
        f"- **Nemotron 3 Router**: Tier `{routing['tier']}` (`{routing['model']}`) · Token Cost Savings `{routing['cost_savings_vs_ultra_pct']}%` vs Ultra-always",
        "",
        "## 1. Root-Cause Findings",
    ]
    if hw["disqualifiers"]:
        for d in hw["disqualifiers"]:
            lines.append(f"- [CRITICAL] {d}")
    else:
        lines.append("- All power, thermal, PCIe link, HBM ECC, NVLink CRC, NCCL step-time parity, and cgroup checks passed.")

    v = rf["vram"]
    p = rf["performance"]
    slo_suffix = " (HW DEGRADED — DRAIN REQUIRED)" if (p["slo_pass"] and hw["verdict"] != "PASS") else ""
    lines.extend(
        [
            "",
            "## 2. Physical Roofline, Latency SLO & Blast Radius",
            f"- **VRAM**: `{v['required_gib']} GiB` / `{v['total_gib']} GiB` (`headroom {v['headroom_gib']:+.2f} GiB` — Weights `{v['weights_gib']}` + KV `{v['kv_cache_gib']}` + Scratch/OS `{v['cuda_scratch_gib'] + v['os_reserve_gib']:.2f}`)",
            f"- **Interactive SLO**: TTFT `{p['ttft_ms']} ms` (<=500ms) · TPOT `{p['tpot_ms']} ms/tok` (<=25ms) · Latency SLO `{'PASS' if p['slo_pass'] else 'BREACH'}`{slo_suffix}",
            f"- **Operating Point**: Decode AI `{p['decode_ai_flop_b']} FLOP/B` vs Ridge `{p['ridge_point_flop_b']} FLOP/B` · Expected Decode `{p['decode_expected_tps']} tok/s` (`${p['usd_per_1m_tokens']:.4f}/1M out`)",
            f"- **Cluster Goodput & Financial Blast Radius**: Goodput `{goodput['goodput_pct']}%` (Tax `{goodput['straggler_tax_pct']}%`) · Node waste `${goodput['node_waste_usd_day']:.2f}/day` · 64-GPU job stall `${goodput['fleet_64gpu_waste_usd_day']:.2f}/day`",
            "",
            "## 3. Recommended Actions",
        ]
    )
    if hw["verdict"] == "FAIL_DISQUALIFY":
        lines.append("- **Quarantine immediately** via the Slurm/Kubernetes/Prometheus runbook before pulling weights or launching NCCL jobs.")
    for rec in rf["recommendations"]:
        lines.append(f"- {rec}")
    return "\n".join(lines)


def _build_verification_receipt(hw: Dict, rf: Dict, overall: str) -> Dict:
    """Independent physics critic: cross-checks verdict against raw invariants with SHA-256 digest."""
    gpus = hw.get("gpus") or []
    checks = [
        {"invariant": "rated_tdp_and_no_throttle", "passed": not any("Power cap" in d or "throttle" in d.lower() for d in hw.get("disqualifiers", []))},
        {"invariant": "pcie_full_lanes_and_bw", "passed": not any("PCIe" in d or "HBM D2D" in d for d in hw.get("disqualifiers", []))},
        {"invariant": "zero_nccl_straggler_2sigma", "passed": len(hw.get("stragglers", [])) == 0},
        {"invariant": "zero_fatal_xid_or_ecc_dbe", "passed": hw.get("worst_severity") != "FATAL_RMA"},
        {"invariant": "vram_fits_hbm_headroom", "passed": bool(rf["vram"]["fits_vram"])},
        {"invariant": "interactive_ttft_tpot_slo", "passed": bool(rf["performance"]["slo_pass"])},
    ]
    passed_cnt = sum(1 for c in checks if c["passed"])
    status = "VERIFIED_DEPLOY" if (overall == "PASS_DEPLOY" and passed_cnt == len(checks)) else "REFUSE_DEPLOY"
    canonical = json.dumps(
        {"node": hw.get("node_name"), "gpu_count": len(gpus), "overall": overall, "checks": checks, "headroom": rf["vram"]["headroom_gib"]},
        sort_keys=True,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return {
        "status": status,
        "passed_count": passed_cnt,
        "total_checks": len(checks),
        "receipt_sha256": digest,
        "checks": checks,
    }


def _build_tool_registry(default_hw: Dict) -> Dict[str, Callable[..., Any]]:
    return {
        "audit_gpu_node": lambda scenario="live": run_hardware_audit(scenario=scenario, run_cuda_probe=False),
        "simulate_llm_roofline": lambda **kw: simulate_roofline(**kw),
        "simulate_batch_sweep": lambda **kw: simulate_batch_sweep(**kw),
        "compare_nebius_nvidia_fleet": lambda **kw: compare_nebius_nvidia_fleet(**kw),
        "generate_quarantine_runbook": lambda node_name="", reason="hardware_gate_fail", severity="CORDON_REBOOT": generate_sre_runbook(
            node_name=node_name or default_hw.get("node_name", "nebius-hgx-node04"),
            worst_severity=severity,
            reason=reason,
            gpu_indices=[0],
            pci_buses=[],
        ),
    }


def run_autonomous_triage(
    scenario: str = "healthy_hgx_h200_nebius",
    gpu_id: str = "h200_sxm",
    num_gpus: int = 8,
    model_id: str = "nemotron_3_super_120b",
    weight_bpw: float = 4.5,
    kv_precision: str = "fp8",
    context_len: int = 32768,
    batch_size: int = 4,
    os_mode: str = "headless_linux",
    run_cuda_probe: bool = False,
    nebius_api_key: Optional[str] = None,
    nebius_base_url: Optional[str] = None,
) -> Dict:
    trace: List[Dict] = []

    t0 = time.perf_counter()
    hw = run_hardware_audit(scenario=scenario, run_cuda_probe=run_cuda_probe)
    trace.append(
        {
            "step": 1,
            "tool": "gpu_gate.hgx_audit",
            "verdict": hw["verdict"],
            "faults": len(hw["disqualifiers"]),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    )

    t1 = time.perf_counter()
    rf = simulate_roofline(
        gpu_id=gpu_id,
        num_gpus=num_gpus,
        model_id=model_id,
        weight_bpw=weight_bpw,
        kv_precision=kv_precision,
        context_len=context_len,
        batch_size=batch_size,
        os_mode=os_mode,
        measured_bw_ratio=hw.get("measured_bw_ratio", 1.0),
    )
    batch_sweep = simulate_batch_sweep(
        gpu_id=gpu_id,
        num_gpus=num_gpus,
        model_id=model_id,
        weight_bpw=weight_bpw,
        kv_precision=kv_precision,
        context_len=context_len,
        os_mode=os_mode,
        measured_bw_ratio=hw.get("measured_bw_ratio", 1.0),
    )
    fleet_matrix = compare_nebius_nvidia_fleet(
        model_id=model_id,
        weight_bpw=weight_bpw,
        kv_precision=kv_precision,
        context_len=context_len,
        batch_size=batch_size,
        os_mode=os_mode,
    )
    goodput = _compute_goodput_and_blast_radius(hw, rf)
    trace.append(
        {
            "step": 2,
            "tool": "roofline.physical_model",
            "verdict": rf["verdict"],
            "headroom_gib": rf["vram"]["headroom_gib"],
            "latency_ms": round((time.perf_counter() - t1) * 1000, 1),
        }
    )

    routing = select_nemotron_tier(hw, rf)
    trace.append(
        {
            "step": 3,
            "tool": "nemotron3.tier_router",
            "verdict": routing["tier"],
            "model": routing["model"],
            "savings_pct": routing["cost_savings_vs_ultra_pct"],
            "latency_ms": 0.2,
        }
    )

    measured_tps = [
        rf["performance"]["decode_expected_tps"],
        rf["performance"]["decode_roofline_tps"],
        rf["performance"]["prefill_expected_tps"],
        rf["performance"]["prefill_roofline_tps"],
    ]
    if batch_sweep.get("optimal_batch"):
        measured_tps.append(batch_sweep["optimal_batch"]["decode_tps"])
    for row in fleet_matrix:
        measured_tps.append(row["decode_tps"])

    t3 = time.perf_counter()
    nebius = run_nemotron_tool_loop(
        system_prompt=SYSTEM_PROMPT,
        user_payload={"hardware_audit": hw, "roofline_simulation": rf, "goodput_impact": goodput},
        tool_registry=_build_tool_registry(hw),
        model=routing["model"],
        measured_tps_bounds=measured_tps,
        api_key=nebius_api_key,
        base_url=nebius_base_url,
    )
    trace.append(
        {
            "step": 4,
            "tool": "nebius_token_factory.nemotron3",
            "mode": nebius["mode"],
            "model": nebius["model"],
            "turns": nebius.get("turns_used", 0),
            "tool_calls": len(nebius.get("tool_invocations", [])),
            "critic": nebius.get("critic_status", ""),
            "latency_ms": round((time.perf_counter() - t3) * 1000, 1),
        }
    )

    overall = "PASS_DEPLOY" if (hw["verdict"] == "PASS" and rf["verdict"] == "PASS") else "BLOCK_REMEDIATE"
    receipt = _build_verification_receipt(hw, rf, overall)
    trace.append(
        {
            "step": 5,
            "tool": "verifier.physics_receipt",
            "verdict": receipt["status"],
            "sha256": receipt["receipt_sha256"],
            "latency_ms": 0.1,
        }
    )

    sre_markdown = nebius["content"] if nebius.get("content") else _deterministic_sre_report(hw, rf, goodput, routing)

    return {
        "overall_verdict": overall,
        "agent_trace": trace,
        "routing_decision": routing,
        "goodput_impact": goodput,
        "verification_receipt": receipt,
        "batch_sweep": batch_sweep,
        "fleet_matrix": fleet_matrix,
        "hardware_audit": hw,
        "roofline_simulation": rf,
        "nebius_inference": {k: v for k, v in nebius.items() if k != "content"},
        "sre_report_markdown": sre_markdown,
    }


def run_visual_diagnostics(
    image_data_url: str,
    context_note: str = "",
    node_name: str = "nebius-h200-hgx-04",
    nebius_api_key: Optional[str] = None,
    nebius_base_url: Optional[str] = None,
) -> Dict:
    """Analyze a GPU telemetry screenshot with Nemotron-3.5-Super-VL and attach quarantine runbooks."""
    vl = analyze_dashboard_screenshot_vl(
        image_data_url=image_data_url,
        context_note=context_note,
        api_key=nebius_api_key,
        base_url=nebius_base_url,
    )
    runbook = generate_sre_runbook(
        node_name=node_name,
        worst_severity=vl.get("severity", "WARN_MONITOR"),
        reason=f"nemotron_vl_{vl.get('severity', 'warn').lower()}",
        gpu_indices=[0],
        pci_buses=[],
    )
    vl["node_name"] = node_name
    vl["runbook"] = runbook
    return vl


def verify_replacement_recovery(
    faulty_scenario: str = "straggler_thermal_gpu5",
    gpu_id: str = "h200_sxm",
    num_gpus: int = 8,
    model_id: str = "nemotron_3_super_120b",
    weight_bpw: float = 4.5,
    kv_precision: str = "fp8",
    context_len: int = 32768,
    batch_size: int = 4,
    os_mode: str = "headless_linux",
) -> Dict:
    """Closed-loop SRE recovery check: quarantine faulty node -> verify healthy replacement HGX node."""
    before = run_autonomous_triage(
        scenario=faulty_scenario,
        gpu_id=gpu_id,
        num_gpus=num_gpus,
        model_id=model_id,
        weight_bpw=weight_bpw,
        kv_precision=kv_precision,
        context_len=context_len,
        batch_size=batch_size,
        os_mode=os_mode,
    )
    after = run_autonomous_triage(
        scenario="healthy_hgx_h200_nebius",
        gpu_id=gpu_id,
        num_gpus=num_gpus,
        model_id=model_id,
        weight_bpw=weight_bpw,
        kv_precision=kv_precision,
        context_len=context_len,
        batch_size=batch_size,
        os_mode=os_mode,
    )
    return {
        "quarantined_node": before["hardware_audit"]["node_name"],
        "replacement_node": after["hardware_audit"]["node_name"],
        "goodput_before_pct": before["goodput_impact"]["goodput_pct"],
        "goodput_after_pct": after["goodput_impact"]["goodput_pct"],
        "fleet_usd_recovered_per_day": round(
            before["goodput_impact"]["fleet_64gpu_waste_usd_day"] - after["goodput_impact"]["fleet_64gpu_waste_usd_day"],
            2,
        ),
        "tier_before": before["routing_decision"]["tier"],
        "tier_after": after["routing_decision"]["tier"],
        "receipt_before": before["verification_receipt"],
        "receipt_after": after["verification_receipt"],
        "recovered_triage": after,
    }
