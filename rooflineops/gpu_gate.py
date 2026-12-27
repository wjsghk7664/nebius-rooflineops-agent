"""5-Second NVIDIA Hardware Gate + 8-GPU HGX Baseboard Straggler Radar & CUDA Driver API Probe."""

from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

from .xid_parser import generate_sre_runbook, parse_dmesg_xid_log

NVIDIA_SMI_FIELDS = (
    "name",
    "pci.bus_id",
    "power.limit",
    "power.default_limit",
    "power.max_limit",
    "power.draw",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "temperature.gpu",
    "clocks.current.sm",
    "clocks_event_reasons.sw_power_cap",
    "clocks_event_reasons.hw_slowdown",
    "clocks_event_reasons.hw_thermal_slowdown",
    "clocks_event_reasons.hw_power_brake_slowdown",
    "pcie.link.gen.current",
    "pcie.link.gen.max",
    "pcie.link.width.current",
    "pcie.link.width.max",
)


def _hgx_gpu(
    idx: int,
    name: str = "NVIDIA H200 SXM 141GB",
    p_lim: float = 700.0,
    p_def: float = 700.0,
    p_draw: float = 412.0,
    util: float = 96.0,
    temp: float = 56.0,
    sm_clk: int = 1980,
    mem_used: float = 112400.0,
    mem_tot: float = 143771.0,
    sw_cap: str = "Not Active",
    hw_slow: str = "Not Active",
    hw_therm: str = "Not Active",
    hw_brk: str = "Not Active",
    gen_c: int = 5,
    gen_m: int = 5,
    wid_c: int = 16,
    wid_m: int = 16,
    ecc_dbe: int = 0,
    nvlink_crc: int = 0,
    ib_sym_err: int = 0,
    step_ms: float = 142.0,
) -> Dict:
    buses = ["0000:1b:00.0", "0000:34:00.0", "0000:4d:00.0", "0000:66:00.0", "0000:8a:00.0", "0000:a3:00.0", "0000:bc:00.0", "0000:d5:00.0"]
    return {
        "index": idx,
        "pci_bus": buses[idx % len(buses)],
        "name": name,
        "power_limit_w": p_lim,
        "power_default_w": p_def,
        "power_draw_w": p_draw,
        "util_gpu_pct": util,
        "mem_used_mib": mem_used,
        "mem_total_mib": mem_tot,
        "temp_c": temp,
        "sm_clock_mhz": sm_clk,
        "sw_power_cap": sw_cap,
        "hw_slowdown": hw_slow,
        "hw_thermal_slowdown": hw_therm,
        "hw_power_brake": hw_brk,
        "pcie_gen_cur": gen_c,
        "pcie_gen_max": gen_m,
        "pcie_width_cur": wid_c,
        "pcie_width_max": wid_m,
        "ecc_dbe": ecc_dbe,
        "nvlink_crc_err": nvlink_crc,
        "ib_symbol_err": ib_sym_err,
        "nccl_step_ms": step_ms,
    }


SYNTHETIC_SCENARIOS: Dict[str, Dict] = {
    "healthy_hgx_h200_nebius": {
        "node_name": "nebius-h200-hgx-01",
        "label": "Healthy 8x H200 SXM HGX Node (Nebius AI Cloud)",
        "gpus": [_hgx_gpu(i, temp=54.0 + (i % 3), p_draw=408.0 + i * 2.5, step_ms=141.5 + (i % 3) * 0.4) for i in range(8)],
        "bandwidth_probe": {"h2d_gbs": 54.2, "d2h_gbs": 52.8, "d2d_gbs": 4280.0, "spec_d2d_gbs": 4800.0, "method": "hgx_h200_sxm_probe"},
        "cgroup": {"host_ram_gib": 2048.0, "cgroup_limit_gib": 1920.0, "trap_detected": False},
        "dmesg": "",
    },
    "straggler_thermal_gpu5": {
        "node_name": "nebius-h200-hgx-04",
        "label": "FAULT: Silent Straggler GPU5 (0 XIDs · Coolant Droop · z=+2.47σ NCCL Drag)",
        "gpus": [
            _hgx_gpu(i, temp=55.0 + (i % 2), p_draw=410.0, sm_clk=1980, step_ms=142.0 + (i % 2) * 0.5)
            if i != 5
            else _hgx_gpu(5, temp=84.0, p_draw=520.0, sm_clk=1410, hw_therm="Active", step_ms=184.6, nvlink_crc=14)
            for i in range(8)
        ],
        "bandwidth_probe": {"h2d_gbs": 53.1, "d2h_gbs": 51.9, "d2d_gbs": 3420.0, "spec_d2d_gbs": 4800.0, "method": "hgx_straggler_probe"},
        "cgroup": {"host_ram_gib": 2048.0, "cgroup_limit_gib": 1920.0, "trap_detected": False},
        "dmesg": "",
    },
    "xid79_nvlink_hgx_fault": {
        "node_name": "nebius-h200-hgx-07",
        "label": "FAULT: Fatal Xid 79 Bus Drop + Xid 74 NVLink CRC Storm (GPU4)",
        "gpus": [
            _hgx_gpu(i, temp=56.0, step_ms=143.0)
            if i != 4
            else _hgx_gpu(4, temp=79.0, p_draw=0.0, util=0.0, sm_clk=0, ecc_dbe=2, nvlink_crc=418, ib_sym_err=92, wid_c=0, step_ms=0.0)
            for i in range(8)
        ],
        "bandwidth_probe": {"h2d_gbs": 0.0, "d2h_gbs": 0.0, "d2d_gbs": 0.0, "spec_d2d_gbs": 4800.0, "method": "hgx_xid79_fault"},
        "cgroup": {"host_ram_gib": 2048.0, "cgroup_limit_gib": 1920.0, "trap_detected": False},
        "dmesg": (
            "[48224.88] NVRM: Xid (PCI:0000:8a:00): 74, pid=94112, name=pt_main_thread, NVLink fatal CRC\n"
            "[48225.41] NVRM: Xid (PCI:0000:8a:00): 79, pid=94112, name=pt_main_thread, GPU has fallen off the bus.\n"
        ),
    },
    "power_capped_5090": {
        "node_name": "rented-gpu-host-19",
        "label": "FAULT: Silent TDP Cap (RTX 5090 575W -> 320W, SW Power Cap Active)",
        "gpus": [
            _hgx_gpu(0, name="NVIDIA GeForce RTX 5090", p_lim=320.0, p_def=575.0, p_draw=42.0, util=0.0, temp=36.0, sm_clk=1620, mem_used=140.0, mem_tot=32607.0, sw_cap="Active", step_ms=0.0)
        ],
        "bandwidth_probe": {"h2d_gbs": 51.2, "d2h_gbs": 49.6, "d2d_gbs": 1120.0, "spec_d2d_gbs": 1792.0, "method": "synthetic_fault_tdp"},
        "cgroup": {"host_ram_gib": 128.0, "cgroup_limit_gib": 64.0, "trap_detected": False},
        "dmesg": "",
    },
    "pcie_riser_gen3x4": {
        "node_name": "rented-pcie-host-08",
        "label": "FAULT: PCIe Riser Downgrade (Gen5 x16 -> Gen3 x4, 3.18 GB/s H2D)",
        "gpus": [
            _hgx_gpu(0, name="NVIDIA H100 PCIe 80GB", p_lim=350.0, p_def=350.0, p_draw=49.0, util=0.0, temp=34.0, mem_used=16.0, mem_tot=81559.0, gen_c=3, gen_m=5, wid_c=4, wid_m=16, step_ms=0.0)
        ],
        "bandwidth_probe": {"h2d_gbs": 3.18, "d2h_gbs": 3.09, "d2d_gbs": 1740.0, "spec_d2d_gbs": 2000.0, "method": "synthetic_fault_pcie"},
        "cgroup": {"host_ram_gib": 256.0, "cgroup_limit_gib": 128.0, "trap_detected": False},
        "dmesg": "",
    },
    "cgroup_oom_trap": {
        "node_name": "nebius-k8s-pod-l40s",
        "label": "FAULT: Docker cgroup OOM Trap (Host 128 GiB vs memory.max 8 GiB)",
        "gpus": [
            _hgx_gpu(0, name="NVIDIA L40S 48GB", p_lim=350.0, p_def=350.0, p_draw=52.0, util=2.0, temp=38.0, mem_used=88.0, mem_tot=46068.0, gen_c=4, gen_m=4, step_ms=0.0)
        ],
        "bandwidth_probe": {"h2d_gbs": 25.4, "d2h_gbs": 24.9, "d2d_gbs": 748.0, "spec_d2d_gbs": 864.0, "method": "synthetic_fault_cgroup"},
        "cgroup": {"host_ram_gib": 128.0, "cgroup_limit_gib": 8.0, "trap_detected": True},
        "dmesg": "",
    },
}


def _to_float(val: str, default: float = 0.0) -> float:
    try:
        return float(val.strip().split()[0])
    except (ValueError, IndexError):
        return default


def _to_int(val: str, default: int = 0) -> int:
    try:
        return int(float(val.strip().split()[0]))
    except (ValueError, IndexError):
        return default


def query_live_nvidia_smi() -> List[Dict]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    cmd = [smi, f"--query-gpu={','.join(NVIDIA_SMI_FIELDS)}", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=8, stderr=subprocess.DEVNULL)
    except (subprocess.SubprocessError, OSError):
        return []

    gpus: List[Dict] = []
    for idx, line in enumerate(out.strip().splitlines()):
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < len(NVIDIA_SMI_FIELDS):
            continue
        gpus.append(
            {
                "index": idx,
                "name": cols[0],
                "pci_bus": cols[1],
                "power_limit_w": _to_float(cols[2]),
                "power_default_w": _to_float(cols[3]),
                "power_max_w": _to_float(cols[4]),
                "power_draw_w": _to_float(cols[5]),
                "util_gpu_pct": _to_float(cols[6]),
                "mem_used_mib": _to_float(cols[7]),
                "mem_total_mib": _to_float(cols[8]),
                "temp_c": _to_float(cols[9]),
                "sm_clock_mhz": _to_int(cols[10]),
                "sw_power_cap": cols[11],
                "hw_slowdown": cols[12],
                "hw_thermal_slowdown": cols[13],
                "hw_power_brake": cols[14],
                "pcie_gen_cur": _to_int(cols[15]),
                "pcie_gen_max": _to_int(cols[16]),
                "pcie_width_cur": _to_int(cols[17]),
                "pcie_width_max": _to_int(cols[18]),
                "ecc_dbe": 0,
                "nvlink_crc_err": 0,
                "ib_symbol_err": 0,
                "nccl_step_ms": 0.0,
            }
        )
    return gpus


def check_linux_cgroup_ram() -> Dict:
    if platform.system() != "Linux":
        return {"host_ram_gib": None, "cgroup_limit_gib": None, "trap_detected": False, "platform": platform.system()}
    host_gib: Optional[float] = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                host_gib = round(float(line.split()[1]) / (1024 * 1024), 2)
                break
    except OSError:
        pass
    cgroup_gib: Optional[float] = None
    for p in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        if p.exists():
            raw = p.read_text(encoding="utf-8").strip()
            if raw.isdigit() and int(raw) < (1 << 50):
                cgroup_gib = round(int(raw) / (1024**3), 2)
            break
    trap = bool(host_gib and cgroup_gib and cgroup_gib < 24.0 and host_gib > cgroup_gib * 2.0)
    return {"host_ram_gib": host_gib, "cgroup_limit_gib": cgroup_gib, "trap_detected": trap, "platform": "Linux"}


def run_cuda_driver_bandwidth_probe(size_mb: int = 128) -> Optional[Dict]:
    lib_names = ("nvcuda.dll",) if os.name == "nt" else ("libcuda.so.1", "libcuda.so")
    cuda = None
    for name in lib_names:
        try:
            cuda = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if cuda is None:
        return None
    try:
        if cuda.cuInit(0) != 0:
            return None
        dev = ctypes.c_int()
        if cuda.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return None
        ctx = ctypes.c_void_p()
        if cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) != 0:
            return None
        nbytes = size_mb * 1024 * 1024
        d_a, d_b, h_ptr = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_void_p()
        try:
            if cuda.cuMemAlloc_v2(ctypes.byref(d_a), ctypes.c_size_t(nbytes)) != 0:
                return None
            if cuda.cuMemAlloc_v2(ctypes.byref(d_b), ctypes.c_size_t(nbytes)) != 0:
                return None
            if cuda.cuMemAllocHost_v2(ctypes.byref(h_ptr), ctypes.c_size_t(nbytes)) != 0:
                return None
            cuda.cuMemcpyHtoD_v2(d_a, h_ptr, ctypes.c_size_t(nbytes))
            cuda.cuCtxSynchronize()
            t0 = time.perf_counter()
            for _ in range(3):
                cuda.cuMemcpyHtoD_v2(d_a, h_ptr, ctypes.c_size_t(nbytes))
            cuda.cuCtxSynchronize()
            h2d = (3 * nbytes / 1e9) / max(1e-6, time.perf_counter() - t0)
            t0 = time.perf_counter()
            for _ in range(3):
                cuda.cuMemcpyDtoH_v2(h_ptr, d_a, ctypes.c_size_t(nbytes))
            cuda.cuCtxSynchronize()
            d2h = (3 * nbytes / 1e9) / max(1e-6, time.perf_counter() - t0)
            t0 = time.perf_counter()
            for _ in range(5):
                cuda.cuMemcpyDtoD_v2(d_b, d_a, ctypes.c_size_t(nbytes))
            cuda.cuCtxSynchronize()
            d2d = (5 * 2 * nbytes / 1e9) / max(1e-6, time.perf_counter() - t0)
            return {"h2d_gbs": round(h2d, 2), "d2h_gbs": round(d2h, 2), "d2d_gbs": round(d2d, 1), "probe_size_mb": size_mb, "method": "cuda_driver_api_ctypes"}
        finally:
            if h_ptr.value:
                cuda.cuMemFreeHost(h_ptr)
            if d_b.value:
                cuda.cuMemFree_v2(d_b)
            if d_a.value:
                cuda.cuMemFree_v2(d_a)
            cuda.cuCtxDestroy_v2(ctx)
    except Exception:
        return None


def compute_straggler_zscores(gpus: List[Dict]) -> List[Dict]:
    """Detect silent straggler GPUs whose NCCL step time deviates > 2.0 sigma from peer median."""
    active_times = [g["nccl_step_ms"] for g in gpus if g.get("nccl_step_ms", 0.0) > 0]
    if len(active_times) < 3:
        for g in gpus:
            g["step_zscore"] = 0.0
            g["is_straggler"] = False
        return []
    mean_t = statistics.mean(active_times)
    std_t = statistics.stdev(active_times)
    stragglers = []
    for g in gpus:
        t = g.get("nccl_step_ms", 0.0)
        z = round((t - mean_t) / std_t, 2) if (t > 0 and std_t > 1e-6) else 0.0
        g["step_zscore"] = z
        g["is_straggler"] = z > 2.0
        if g["is_straggler"]:
            stragglers.append({"index": g["index"], "pci_bus": g.get("pci_bus", ""), "step_ms": t, "zscore": z})
    return stragglers


def evaluate_hardware_gate(
    gpus: List[Dict],
    bandwidth_probe: Optional[Dict],
    cgroup: Dict,
    node_name: str = "nebius-node",
    dmesg_text: str = "",
) -> Dict:
    disqualifiers: List[str] = []
    warnings: List[str] = []
    bad_indices: List[int] = []
    bad_buses: List[str] = []

    if not gpus:
        return {
            "node_name": node_name,
            "verdict": "NO_GPU_DETECTED",
            "worst_severity": "WARN_MONITOR",
            "disqualifiers": ["No NVIDIA GPU detected via nvidia-smi on this host."],
            "warnings": [],
            "measured_bw_ratio": 1.0,
            "stragglers": [],
            "xid_report": parse_dmesg_xid_log(dmesg_text, node_name=node_name),
            "gpus": [],
            "bandwidth_probe": bandwidth_probe,
            "cgroup": cgroup,
            "runbook": generate_sre_runbook(node_name, "CLEAN", "No GPU detected", [], []),
        }

    gpus_copy = [dict(g) for g in gpus]
    stragglers = compute_straggler_zscores(gpus_copy)
    xid_report = parse_dmesg_xid_log(dmesg_text, node_name=node_name)

    for g in gpus_copy:
        idx = g.get("index", 0)
        bus = g.get("pci_bus", f"gpu-{idx}")
        label = f"GPU{idx} ({bus})"
        gpu_bad = False

        if g["power_default_w"] > 0 and g["power_limit_w"] < g["power_default_w"] * 0.98:
            disqualifiers.append(f"{label}: Power cap detected ({g['power_limit_w']:.0f}W < rated {g['power_default_w']:.0f}W).")
            gpu_bad = True
        if g["power_draw_w"] >= 100.0 and g["util_gpu_pct"] <= 10.0:
            disqualifiers.append(f"{label}: Abnormal idle power draw ({g['power_draw_w']:.1f}W).")
            gpu_bad = True
        for fk, fn in (("sw_power_cap", "SW Power Cap"), ("hw_slowdown", "HW Slowdown"), ("hw_thermal_slowdown", "HW Thermal Slowdown"), ("hw_power_brake", "HW Power Brake")):
            if str(g.get(fk, "")).strip().lower() == "active":
                disqualifiers.append(f"{label}: Active throttle reason '{fn}'.")
                gpu_bad = True
        if g.get("pcie_width_max", 0) >= 16 and g.get("pcie_width_cur", 0) < 16:
            disqualifiers.append(f"{label}: PCIe lane downgrade (x{g['pcie_width_cur']} < x{g['pcie_width_max']}).")
            gpu_bad = True
        if g.get("ecc_dbe", 0) > 0:
            disqualifiers.append(f"{label}: Uncorrectable HBM ECC DBE={g['ecc_dbe']}.")
            gpu_bad = True
        if g.get("nvlink_crc_err", 0) >= 10:
            disqualifiers.append(f"{label}: Elevated NVLink CRC error counter ({g['nvlink_crc_err']}).")
            gpu_bad = True
        if g.get("ib_symbol_err", 0) >= 20:
            disqualifiers.append(f"{label}: InfiniBand SymbolErrorCounter spike ({g['ib_symbol_err']}).")
            gpu_bad = True
        if g.get("is_straggler"):
            disqualifiers.append(f"{label}: Silent NCCL Straggler detected ({g['nccl_step_ms']}ms, z=+{g['step_zscore']}σ > 2.0σ).")
            gpu_bad = True

        g["health"] = "FAULT" if gpu_bad else "HEALTHY"
        if gpu_bad:
            bad_indices.append(idx)
            bad_buses.append(bus)

    bw_ratio = 1.0
    if bandwidth_probe:
        spec_d2d = bandwidth_probe.get("spec_d2d_gbs")
        if spec_d2d and bandwidth_probe.get("d2d_gbs") is not None:
            bw_ratio = round(bandwidth_probe["d2d_gbs"] / spec_d2d, 3)
            if bw_ratio < 0.80:
                disqualifiers.append(f"HBM D2D bandwidth collapsed to {bandwidth_probe['d2d_gbs']} GB/s ({bw_ratio*100:.1f}% of {spec_d2d} GB/s spec).")
        h2d = bandwidth_probe.get("h2d_gbs", 0.0)
        if gpus_copy[0].get("pcie_gen_max", 0) >= 5 and h2d < 40.0:
            disqualifiers.append(f"Pinned PCIe H2D bandwidth below Gen5 x16 floor ({h2d:.2f} GB/s < 40 GB/s).")
        elif gpus_copy[0].get("pcie_gen_max", 0) == 4 and h2d < 20.0:
            disqualifiers.append(f"Pinned PCIe H2D bandwidth below Gen4 x16 floor ({h2d:.2f} GB/s < 20 GB/s).")

    if cgroup.get("trap_detected"):
        disqualifiers.append(f"Container cgroup RAM trap: host {cgroup['host_ram_gib']} GiB vs container limit {cgroup['cgroup_limit_gib']} GiB (Exit 137).")

    for ev in xid_report["events"]:
        if ev["severity"] in ("FATAL_RMA", "CORDON_REBOOT"):
            disqualifiers.append(f"Kernel dmesg Xid {ev['xid']} ({ev['name']}) on PCI:{ev['pci_bus']}.")

    verdict = "FAIL_DISQUALIFY" if disqualifiers else ("WARN" if warnings else "PASS")
    worst_sev = (
        "FATAL_RMA"
        if (xid_report["worst_severity"] == "FATAL_RMA" or any(g.get("ecc_dbe", 0) > 0 for g in gpus_copy))
        else ("CORDON_REBOOT" if disqualifiers else "CLEAN")
    )
    runbook = generate_sre_runbook(
        node_name=node_name,
        worst_severity=worst_sev,
        reason=disqualifiers[0] if disqualifiers else "Healthy",
        gpu_indices=bad_indices or [0],
        pci_buses=bad_buses,
    )
    return {
        "node_name": node_name,
        "verdict": verdict,
        "worst_severity": worst_sev,
        "disqualifiers": disqualifiers,
        "warnings": warnings,
        "measured_bw_ratio": max(0.1, bw_ratio) if bw_ratio > 0 else 0.1,
        "stragglers": stragglers,
        "xid_report": xid_report,
        "gpus": gpus_copy,
        "bandwidth_probe": bandwidth_probe,
        "cgroup": cgroup,
        "runbook": runbook,
    }


def run_hardware_audit(scenario: str = "live", run_cuda_probe: bool = False) -> Dict:
    if scenario != "live" and scenario in SYNTHETIC_SCENARIOS:
        sc = SYNTHETIC_SCENARIOS[scenario]
        res = evaluate_hardware_gate(sc["gpus"], sc["bandwidth_probe"], sc["cgroup"], node_name=sc["node_name"], dmesg_text=sc.get("dmesg", ""))
        res["scenario"] = scenario
        res["label"] = sc["label"]
        return res

    gpus = query_live_nvidia_smi()
    probe = run_cuda_driver_bandwidth_probe(size_mb=128) if (run_cuda_probe and gpus) else None
    cgroup = check_linux_cgroup_ram()
    res = evaluate_hardware_gate(gpus, probe, cgroup, node_name=platform.node() or "local-node")
    res["scenario"] = "live"
    res["label"] = f"Live Node ({platform.node() or 'localhost'})"
    return res
