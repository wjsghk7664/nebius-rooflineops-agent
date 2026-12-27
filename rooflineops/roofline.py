"""First-principles NVIDIA GPU specifications, Log-Log Roofline coordinates & 2026 Nemotron MoE math."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class NvidiaGpuSpec:
    id: str
    name: str
    arch: str
    vram_gib: float
    mem_bw_gbs: float
    fp16_tflops: float
    tdp_w: float
    pcie_gen: int
    pcie_width: int
    nvlink: bool
    hourly_usd_ref: float

    @property
    def ridge_point_flop_per_byte(self) -> float:
        return round((self.fp16_tflops * 1000.0) / max(1.0, self.mem_bw_gbs), 1)

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "name": self.name,
            "arch": self.arch,
            "vram_gib": self.vram_gib,
            "mem_bw_gbs": self.mem_bw_gbs,
            "fp16_tflops": self.fp16_tflops,
            "ridge_point": self.ridge_point_flop_per_byte,
            "tdp_w": self.tdp_w,
            "pcie_gen": self.pcie_gen,
            "pcie_width": self.pcie_width,
            "nvlink": self.nvlink,
            "hourly_usd_ref": self.hourly_usd_ref,
        }


GPU_SPECS: Dict[str, NvidiaGpuSpec] = {
    "b200_sxm": NvidiaGpuSpec("b200_sxm", "NVIDIA B200 SXM (180GB)", "Blackwell", 180.0, 8000.0, 2250.0, 1000.0, 5, 16, True, 4.90),
    "h200_sxm": NvidiaGpuSpec("h200_sxm", "NVIDIA H200 SXM (141GB)", "Hopper", 141.0, 4800.0, 989.0, 700.0, 5, 16, True, 3.50),
    "h100_sxm": NvidiaGpuSpec("h100_sxm", "NVIDIA H100 SXM (80GB)", "Hopper", 80.0, 3350.0, 989.0, 700.0, 5, 16, True, 2.95),
    "h100_pcie": NvidiaGpuSpec("h100_pcie", "NVIDIA H100 PCIe (80GB)", "Hopper", 80.0, 2000.0, 756.0, 350.0, 5, 16, False, 2.30),
    "l40s": NvidiaGpuSpec("l40s", "NVIDIA L40S (48GB)", "Ada", 48.0, 864.0, 362.0, 350.0, 4, 16, False, 1.15),
    "a100_80g_sxm": NvidiaGpuSpec("a100_80g_sxm", "NVIDIA A100 SXM (80GB)", "Ampere", 80.0, 2039.0, 312.0, 400.0, 4, 16, True, 1.75),
    "rtx_5090": NvidiaGpuSpec("rtx_5090", "NVIDIA GeForce RTX 5090 (32GB)", "Blackwell", 32.0, 1792.0, 209.5, 575.0, 5, 16, False, 0.85),
    "rtx_4090": NvidiaGpuSpec("rtx_4090", "NVIDIA GeForce RTX 4090 (24GB)", "Ada", 24.0, 1008.0, 165.2, 450.0, 4, 16, False, 0.55),
    "rtx_3090": NvidiaGpuSpec("rtx_3090", "NVIDIA GeForce RTX 3090 (24GB)", "Ampere", 24.0, 936.0, 71.0, 350.0, 4, 16, False, 0.30),
    "v100_sxm2": NvidiaGpuSpec("v100_sxm2", "NVIDIA Tesla V100 SXM2 (16GB)", "Volta", 16.0, 900.0, 125.0, 300.0, 3, 16, True, 0.28),
    "rtx_5060ti_16g": NvidiaGpuSpec("rtx_5060ti_16g", "NVIDIA GeForce RTX 5060 Ti (16GB)", "Blackwell", 16.0, 448.0, 48.0, 180.0, 5, 8, False, 0.20),
    "rtx_4060ti_16g": NvidiaGpuSpec("rtx_4060ti_16g", "NVIDIA GeForce RTX 4060 Ti (16GB)", "Ada", 16.0, 288.0, 44.0, 165.0, 4, 8, False, 0.18),
}


@dataclass(frozen=True)
class ModelPreset:
    id: str
    name: str
    params_b: float
    active_params_b: float
    layers: int
    n_kv_heads: int
    head_dim: int

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "name": self.name,
            "params_b": self.params_b,
            "active_params_b": self.active_params_b,
            "layers": self.layers,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.head_dim,
        }


MODEL_PRESETS: Dict[str, ModelPreset] = {
    "nemotron_3_super_120b": ModelPreset("nemotron_3_super_120b", "NVIDIA Nemotron-3-Super-120B (12B Active MoE)", 120.0, 12.0, 64, 8, 128),
    "nemotron_3_ultra_550b": ModelPreset("nemotron_3_ultra_550b", "NVIDIA Nemotron-3-Ultra-550B (48B Active MoE)", 550.0, 48.0, 96, 8, 128),
    "nemotron_super_49b": ModelPreset("nemotron_super_49b", "NVIDIA Llama-3.3-Nemotron-Super-49B (Dense)", 49.0, 49.0, 80, 8, 128),
    "nemotron_nano_30b": ModelPreset("nemotron_nano_30b", "NVIDIA Nemotron-3-Nano-30B", 30.0, 30.0, 56, 8, 128),
    "llama33_70b": ModelPreset("llama33_70b", "Llama 3.3 70B Instruct (Dense)", 70.6, 70.6, 80, 8, 128),
    "qwen3_14b": ModelPreset("qwen3_14b", "Dense 14.8B Model (GQA)", 14.8, 14.8, 40, 8, 128),
    "moe_220b_active24b": ModelPreset("moe_220b_active24b", "Sparse MoE 220B (24B Active)", 220.0, 24.0, 64, 8, 128),
}


def simulate_roofline(
    gpu_id: str = "h200_sxm",
    num_gpus: int = 8,
    model_id: str = "nemotron_3_super_120b",
    weight_bpw: float = 4.5,
    kv_precision: str = "fp8",
    context_len: int = 32768,
    batch_size: int = 4,
    os_mode: str = "headless_linux",
    measured_bw_ratio: float = 1.0,
) -> Dict:
    if gpu_id not in GPU_SPECS:
        raise ValueError(f"Unknown gpu_id: {gpu_id}")
    if model_id not in MODEL_PRESETS:
        raise ValueError(f"Unknown model_id: {model_id}")
    if num_gpus < 1 or num_gpus > 64:
        raise ValueError("num_gpus must be between 1 and 64")

    gpu = GPU_SPECS[gpu_id]
    model = MODEL_PRESETS[model_id]

    kv_bytes = 2.0 if kv_precision.lower() == "fp16" else 1.0
    total_vram_gib = gpu.vram_gib * num_gpus

    weight_gib = (model.params_b * 1e9 * (weight_bpw / 8.0)) / (1024**3)
    active_weight_gb = model.active_params_b * (weight_bpw / 8.0)
    kv_gib = (2.0 * model.layers * model.n_kv_heads * model.head_dim * context_len * batch_size * kv_bytes) / (1024**3)
    cuda_scratch_gib = 0.85 * num_gpus + 0.015 * model.active_params_b * max(1, batch_size**0.5)
    os_reserve_gib = 2.1 if os_mode == "windows_desktop" else 0.15
    total_required_gib = weight_gib + kv_gib + cuda_scratch_gib + os_reserve_gib
    headroom_gib = total_vram_gib - total_required_gib
    fits_vram = headroom_gib >= 0.0

    if num_gpus == 1:
        tp_eff = 1.0
    elif gpu.nvlink:
        tp_eff = 0.88 if num_gpus <= 8 else 0.80
    else:
        tp_eff = 0.72 if num_gpus <= 4 else 0.58

    agg_bw_gbs = gpu.mem_bw_gbs * num_gpus * tp_eff * max(0.1, min(1.05, measured_bw_ratio))
    kv_gb_per_step = (2.0 * model.layers * model.n_kv_heads * model.head_dim * context_len * kv_bytes) / 1e9
    bytes_read_per_step_gb = active_weight_gb + kv_gb_per_step * batch_size
    decode_roofline_tps = (agg_bw_gbs / max(0.05, bytes_read_per_step_gb)) * batch_size
    decode_expected_tps = decode_roofline_tps * 0.78

    agg_tflops = gpu.fp16_tflops * num_gpus * tp_eff * max(0.1, min(1.05, measured_bw_ratio))
    prefill_roofline_tps = (agg_tflops * 1e12) / max(1.0, 2.0 * model.active_params_b * 1e9)
    prefill_expected_tps = prefill_roofline_tps * 0.65

    # Exact Roofline Physics Coordinates (Arithmetic Intensity in FLOP/Byte vs Achieved TFLOPS)
    decode_flops_per_step = 2.0 * model.active_params_b * 1e9 * batch_size
    decode_ai = decode_flops_per_step / max(1.0, bytes_read_per_step_gb * 1e9)
    decode_achieved_tflops = min(agg_tflops, (decode_ai * agg_bw_gbs) / 1000.0) * 0.78

    # Prefill chunk (e.g. 2048 tokens) is strongly compute-bound above ridge point
    prefill_chunk = min(context_len, 2048)
    prefill_ai = (2.0 * model.active_params_b * 1e9 * prefill_chunk) / max(1.0, active_weight_gb * 1e9)
    prefill_achieved_tflops = min(agg_tflops, (prefill_ai * agg_bw_gbs) / 1000.0) * 0.65
    ridge_point = (agg_tflops * 1000.0) / max(1.0, agg_bw_gbs)

    cluster_hourly_usd = gpu.hourly_usd_ref * num_gpus
    usd_per_1m_out = (cluster_hourly_usd / max(1.0, decode_expected_tps * 3600.0)) * 1_000_000.0

    # Production Interactive Inference SLO Envelope (2K prompt prefill TTFT + per-user stream TPOT)
    prompt_eval_tokens = min(context_len, 2048)
    ttft_ms = round((prompt_eval_tokens / max(1.0, prefill_expected_tps)) * 1000.0 + 12.0, 1)
    per_user_tps = decode_expected_tps / max(1, batch_size)
    tpot_ms = round(1000.0 / max(0.1, per_user_tps), 2)
    slo_pass = bool(fits_vram and ttft_ms <= 500.0 and tpot_ms <= 25.0)

    recommendations: List[str] = []
    if not fits_vram:
        if kv_precision.lower() == "fp16" and kv_gib >= 2.0:
            recommendations.append(f"$0 Fix: Quantize KV cache FP16 -> INT8/FP8 to reclaim {kv_gib * 0.5:.2f} GiB VRAM.")
        if os_mode == "windows_desktop":
            recommendations.append("$0 Fix: Move workload to headless Linux to reclaim ~1.95 GiB display VRAM.")
        if weight_bpw > 4.2:
            recommendations.append(f"Lower weight quantization ({weight_bpw:.1f} -> 4.0 bpw) to shrink model footprint.")
        min_gpus = int((total_required_gib / max(1.0, gpu.vram_gib - 1.0)) + 0.999)
        recommendations.append(f"Provision at least {max(num_gpus + 1, min_gpus)}x {gpu.name} on Nebius AI Cloud to fit in HBM.")
    else:
        if headroom_gib < 2.0:
            recommendations.append(f"Tight VRAM headroom ({headroom_gib:.2f} GiB) — enable FP8/INT8 KV cache before raising concurrency.")
        if measured_bw_ratio < 0.80:
            recommendations.append(f"CRITICAL HARDWARE THROTTLE: Effective bandwidth dropped to {measured_bw_ratio*100:.0f}% of spec — drain & replace node.")
        if decode_ai < ridge_point * 0.25 and batch_size < 16:
            recommendations.append(f"Decode is strongly memory-bandwidth bound (AI {decode_ai:.1f} vs ridge {ridge_point:.0f} FLOP/B). Increase batch or enable lossless speculative decoding.")
        if not recommendations:
            recommendations.append(f"Cleared for deployment: +{headroom_gib:.2f} GiB HBM headroom, {decode_expected_tps:.1f} tok/s expected decode (${usd_per_1m_out:.4f}/1M out).")

    return {
        "gpu": gpu.to_dict(),
        "model": model.to_dict(),
        "inputs": {
            "num_gpus": num_gpus,
            "weight_bpw": weight_bpw,
            "kv_precision": kv_precision,
            "context_len": context_len,
            "batch_size": batch_size,
            "os_mode": os_mode,
            "measured_bw_ratio": measured_bw_ratio,
        },
        "vram": {
            "total_gib": round(total_vram_gib, 2),
            "weights_gib": round(weight_gib, 2),
            "kv_cache_gib": round(kv_gib, 2),
            "cuda_scratch_gib": round(cuda_scratch_gib, 2),
            "os_reserve_gib": round(os_reserve_gib, 2),
            "required_gib": round(total_required_gib, 2),
            "headroom_gib": round(headroom_gib, 2),
            "fits_vram": fits_vram,
        },
        "performance": {
            "aggregate_bw_gbs": round(agg_bw_gbs, 1),
            "aggregate_tflops": round(agg_tflops, 1),
            "ridge_point_flop_b": round(ridge_point, 1),
            "decode_ai_flop_b": round(decode_ai, 2),
            "decode_achieved_tflops": round(decode_achieved_tflops, 1),
            "prefill_ai_flop_b": round(prefill_ai, 1),
            "prefill_achieved_tflops": round(prefill_achieved_tflops, 1),
            "decode_roofline_tps": round(decode_roofline_tps, 1),
            "decode_expected_tps": round(decode_expected_tps, 1),
            "prefill_roofline_tps": round(prefill_roofline_tps, 1),
            "prefill_expected_tps": round(prefill_expected_tps, 1),
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "slo_pass": slo_pass,
            "cluster_hourly_usd": round(cluster_hourly_usd, 2),
            "usd_per_1m_tokens": round(usd_per_1m_out, 4),
        },
        "verdict": "PASS" if (fits_vram and measured_bw_ratio >= 0.80) else ("FAIL_OOM" if not fits_vram else "FAIL_THROTTLED"),
        "recommendations": recommendations,
    }


def simulate_batch_sweep(
    gpu_id: str = "h200_sxm",
    num_gpus: int = 8,
    model_id: str = "nemotron_3_super_120b",
    weight_bpw: float = 4.5,
    kv_precision: str = "fp8",
    context_len: int = 32768,
    os_mode: str = "headless_linux",
    measured_bw_ratio: float = 1.0,
) -> Dict:
    """Sweep concurrency B in [1, 2, 4, 8, 16, 32, 64, 128] to find max-throughput SLO-passing batch B*."""
    batches = (1, 2, 4, 8, 16, 32, 64, 128)
    points: List[Dict] = []
    optimal: Dict | None = None
    for b in batches:
        sim = simulate_roofline(
            gpu_id=gpu_id,
            num_gpus=num_gpus,
            model_id=model_id,
            weight_bpw=weight_bpw,
            kv_precision=kv_precision,
            context_len=context_len,
            batch_size=b,
            os_mode=os_mode,
            measured_bw_ratio=measured_bw_ratio,
        )
        p = sim["performance"]
        v = sim["vram"]
        pt = {
            "batch": b,
            "decode_ai_flop_b": p["decode_ai_flop_b"],
            "achieved_tflops": p["decode_achieved_tflops"],
            "decode_tps": p["decode_expected_tps"],
            "tpot_ms": p["tpot_ms"],
            "fits_vram": v["fits_vram"],
            "slo_pass": p["slo_pass"],
            "usd_per_1m_tokens": p["usd_per_1m_tokens"],
        }
        points.append(pt)
        if v["fits_vram"] and p["slo_pass"]:
            if optimal is None or pt["decode_tps"] > optimal["decode_tps"]:
                optimal = pt
    return {"points": points, "optimal_batch": optimal}


def compare_nebius_nvidia_fleet(
    model_id: str = "nemotron_3_super_120b",
    weight_bpw: float = 4.5,
    kv_precision: str = "fp8",
    context_len: int = 32768,
    batch_size: int = 4,
    os_mode: str = "headless_linux",
) -> List[Dict]:
    """Compare real NVIDIA GPU tiers on Nebius AI Cloud for the exact workload & flag Pareto Optimal."""
    configs = [
        ("b200_sxm", 8, "8x B200 SXM (1.44 TB HBM3e)"),
        ("h200_sxm", 8, "8x H200 SXM (1.13 TB HBM3e)"),
        ("h200_sxm", 4, "4x H200 SXM (564 GB HBM3e)"),
        ("h100_sxm", 8, "8x H100 SXM (640 GB HBM3)"),
        ("l40s", 8, "8x L40S PCIe (384 GB GDDR6)"),
    ]
    rows: List[Dict] = []
    for gid, n, label in configs:
        sim = simulate_roofline(
            gpu_id=gid,
            num_gpus=n,
            model_id=model_id,
            weight_bpw=weight_bpw,
            kv_precision=kv_precision,
            context_len=context_len,
            batch_size=batch_size,
            os_mode=os_mode,
        )
        p = sim["performance"]
        v = sim["vram"]
        rows.append(
            {
                "gpu_id": gid,
                "num_gpus": n,
                "label": label,
                "fits_vram": v["fits_vram"],
                "headroom_gib": v["headroom_gib"],
                "decode_tps": p["decode_expected_tps"],
                "ttft_ms": p["ttft_ms"],
                "tpot_ms": p["tpot_ms"],
                "slo_pass": p["slo_pass"],
                "hourly_usd": p["cluster_hourly_usd"],
                "usd_per_1m_tokens": p["usd_per_1m_tokens"],
                "pareto_optimal": False,
            }
        )
    viable = [r for r in rows if r["fits_vram"] and r["slo_pass"]]
    if viable:
        best = min(viable, key=lambda r: r["usd_per_1m_tokens"])
        best["pareto_optimal"] = True
    return rows
