"""Production NVIDIA dmesg NVRM Xid decoder, nvidia-smi -q -x XML parser & Slurm/K8s runbook generator."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional

# Official NVIDIA Hopper / Blackwell Xid error taxonomy for automated SRE triage
XID_TAXONOMY: Dict[int, Dict[str, str]] = {
    13: {"name": "Graphics Engine Exception", "severity": "APP_FAULT", "action": "Inspect CUDA kernel / illegal memory access; no hardware RMA needed unless recurring across jobs."},
    31: {"name": "GPU Memory Page Fault (MMU)", "severity": "APP_FAULT", "action": "Check application CUDA pointer bounds or corrupt tensor allocation; verify with dcgmi diag -r 1."},
    32: {"name": "Invalid or Corrupted Push Buffer Stream", "severity": "CORDON_REBOOT", "action": "Cordon node, verify PCIe bus integrity and driver/firmware versions; run dcgmi diag -r 2."},
    43: {"name": "GPU Stopped Processing (Channel Stop)", "severity": "APP_FAULT", "action": "Often secondary to NCCL hang or upstream peer fault; inspect cluster-wide peer logs first."},
    45: {"name": "Preemptive Cleanup (Context Reset)", "severity": "WARN_MONITOR", "action": "Expected after fatal context kill; correlate with preceding Xid on the same PCI bus."},
    48: {"name": "Double Bit ECC Error (DBE)", "severity": "FATAL_RMA", "action": "Uncorrectable HBM3/HBM3e memory fault. Immediately DRAIN/cordon node, run dcgmi diag -r 2, and open hardware RMA."},
    63: {"name": "ECC Page Retirement / Row Remapping Recording", "severity": "WARN_MONITOR", "action": "Dynamic row remapping triggered. Schedule node drain & cold reboot to activate remapped rows; monitor remap bank exhaustion."},
    64: {"name": "ECC Page Retirement / Row Remapping Failure", "severity": "FATAL_RMA", "action": "Row remapping pool exhausted or failed. Drain node permanently and initiate GPU RMA."},
    74: {"name": "NVLink Error (Fabric / NVSwitch)", "severity": "CORDON_REBOOT", "action": "NVLink/NVSwitch link error. Drain node, inspect nvidia-smi nvlink -e and nvidia-fabricmanager logs; escalate RMA if persistent."},
    79: {"name": "GPU Has Fallen Off the Bus", "severity": "FATAL_RMA", "action": "Critical PCIe bus drop (power rail droop, thermal trip, or baseboard/riser fault). Immediately DRAIN/cordon node; cold power cycle and file RMA if recurring."},
    92: {"name": "High Single-Bit ECC Error Rate", "severity": "CORDON_REBOOT", "action": "Degrading HBM stack. Drain at next checkpoint and run extended memory diagnostics (dcgmi diag -r 3)."},
    94: {"name": "Contained ECC Error (Hopper/Blackwell)", "severity": "CONTAINED_EVICT", "action": "Hardware-contained uncorrectable ECC: affected job context killed while GPU stays online. Evict workload safely, reset GPU, verify row remapping."},
    95: {"name": "Uncontained ECC Error", "severity": "FATAL_RMA", "action": "Uncontained memory corruption affecting host/NVLink domain. Immediately DRAIN/cordon node and reboot; RMA if repeated."},
    119: {"name": "GSP RPC Timeout", "severity": "CORDON_REBOOT", "action": "GPU System Processor firmware RPC timeout. Drain node, capture nvidia-bug-report.sh, verify driver/GSP firmware parity, reboot."},
    120: {"name": "GSP Error", "severity": "CORDON_REBOOT", "action": "GSP firmware fault. Drain node, capture bug report, and check driver release notes."},
    144: {"name": "NVLink Fabric Fatal Error (Subcode)", "severity": "CORDON_REBOOT", "action": "Fabric Manager / NVSwitch fatal subcode. Drain HGX node and inspect NVSwitch port CRC counters."},
    149: {"name": "NVLink NETIR / Switch Fault", "severity": "FATAL_RMA", "action": "NVLink interconnect hardware fault. Drain HGX node and escalate baseboard/NVSwitch RMA."},
}

_XID_RE = re.compile(
    r"NVRM:\s+Xid\s+\(PCI:([0-9a-fA-F:\.]+)\):\s+(\d+)(?:,\s*pid='?(\d+)'?(?:,\s*name=([^,]+))?)?(.*)",
    re.IGNORECASE,
)

SAMPLE_DMESG_XID_LOG = """[48219.104218] NVRM: Xid (PCI:0000:8a:00): 63, pid=0, name=<unknown>, Row remapping event: 1 pending bank(s) on HBM3 stack 2
[48224.882910] NVRM: Xid (PCI:0000:8a:00): 74, pid=94112, name=pt_main_thread, NVLink: fatal CRC recovery threshold exceeded on link 4
[48225.419002] NVRM: Xid (PCI:0000:8a:00): 79, pid=94112, name=pt_main_thread, GPU has fallen off the bus.
[48225.420114] NVRM: GPU 0000:8a:00.0: GPU has fallen off the bus.
[48227.011442] NVRM: Xid (PCI:0000:1b:00): 43, pid=94109, name=pt_main_thread, Channel 0000001a stopped processing (peer timeout)
"""

SAMPLE_NVIDIA_SMI_XML = """<?xml version="1.0" ?>
<nvidia_smi_log>
  <driver_version>560.35.03</driver_version>
  <cuda_version>12.6</cuda_version>
  <attached_gpus>2</attached_gpus>
  <gpu id="00000000:1B:00.0">
    <product_name>NVIDIA H200 SXM 141GB</product_name>
    <uuid>GPU-9a1b2c3d-1111-4444-aaaa-000000000000</uuid>
    <pci><pci_gpu_link_info><pcie_gen><max_link_gen>5</max_link_gen><current_link_gen>5</current_link_gen></pcie_gen><link_widths><max_link_width>16x</max_link_width><current_link_width>16x</current_link_width></link_widths></pci_gpu_link_info></pci>
    <fb_memory_usage><total>143771 MiB</total><used>612 MiB</used></fb_memory_usage>
    <utilization><gpu_util>0 %</gpu_util></utilization>
    <temperature><gpu_temp>32 C</gpu_temp></temperature>
    <gpu_power_readings><power_draw>71.40 W</power_draw><current_power_limit>700.00 W</current_power_limit><default_power_limit>700.00 W</default_power_limit></gpu_power_readings>
    <clocks_event_reasons><clocks_event_reason_sw_power_cap>Not Active</clocks_event_reason_sw_power_cap><clocks_event_reason_hw_slowdown>Not Active</clocks_event_reason_hw_slowdown><clocks_event_reason_hw_thermal_slowdown>Not Active</clocks_event_reason_hw_thermal_slowdown><clocks_event_reason_hw_power_brake_slowdown>Not Active</clocks_event_reason_hw_power_brake_slowdown></clocks_event_reasons>
    <ecc_errors><volatile><dram_uncorrectable>0</dram_uncorrectable></volatile></ecc_errors>
    <remapped_rows><remapped_row_pending>No</remapped_row_pending><remapped_row_failure>No</remapped_row_failure></remapped_rows>
  </gpu>
  <gpu id="00000000:8A:00.0">
    <product_name>NVIDIA H200 SXM 141GB</product_name>
    <uuid>GPU-9a1b2c3d-2222-4444-bbbb-111111111111</uuid>
    <pci><pci_gpu_link_info><pcie_gen><max_link_gen>5</max_link_gen><current_link_gen>3</current_link_gen></pcie_gen><link_widths><max_link_width>16x</max_link_width><current_link_width>8x</current_link_width></link_widths></pci_gpu_link_info></pci>
    <fb_memory_usage><total>143771 MiB</total><used>640 MiB</used></fb_memory_usage>
    <utilization><gpu_util>0 %</gpu_util></utilization>
    <temperature><gpu_temp>81 C</gpu_temp></temperature>
    <gpu_power_readings><power_draw>142.80 W</power_draw><current_power_limit>450.00 W</current_power_limit><default_power_limit>700.00 W</default_power_limit></gpu_power_readings>
    <clocks_event_reasons><clocks_event_reason_sw_power_cap>Active</clocks_event_reason_sw_power_cap><clocks_event_reason_hw_slowdown>Not Active</clocks_event_reason_hw_slowdown><clocks_event_reason_hw_thermal_slowdown>Active</clocks_event_reason_hw_thermal_slowdown><clocks_event_reason_hw_power_brake_slowdown>Not Active</clocks_event_reason_hw_power_brake_slowdown></clocks_event_reasons>
    <ecc_errors><volatile><dram_uncorrectable>3</dram_uncorrectable></volatile></ecc_errors>
    <remapped_rows><remapped_row_pending>Yes</remapped_row_pending><remapped_row_failure>No</remapped_row_failure></remapped_rows>
  </gpu>
</nvidia_smi_log>
"""


def parse_dmesg_xid_log(log_text: str, node_name: str = "nebius-hgx-node04") -> Dict:
    events: List[Dict] = []
    severity_rank = {"FATAL_RMA": 4, "CORDON_REBOOT": 3, "CONTAINED_EVICT": 2, "WARN_MONITOR": 1, "APP_FAULT": 0}
    worst_sev = "CLEAN"
    worst_rank = -1
    affected_buses: List[str] = []

    for line in log_text.splitlines():
        m = _XID_RE.search(line)
        if not m:
            continue
        pci_bus = m.group(1)
        code = int(m.group(2))
        pid = m.group(3) or "-"
        proc = (m.group(4) or "-").strip()
        tail = (m.group(5) or "").strip(" ,")
        info = XID_TAXONOMY.get(
            code,
            {"name": f"NVIDIA Xid {code}", "severity": "CORDON_REBOOT", "action": "Capture nvidia-bug-report.sh and inspect NVIDIA Xid catalog."},
        )
        if pci_bus not in affected_buses:
            affected_buses.append(pci_bus)
        rk = severity_rank.get(info["severity"], 1)
        if rk > worst_rank:
            worst_rank = rk
            worst_sev = info["severity"]
        events.append(
            {
                "pci_bus": pci_bus,
                "xid": code,
                "name": info["name"],
                "severity": info["severity"],
                "pid": pid,
                "process": proc,
                "detail": tail,
                "action": info["action"],
            }
        )

    runbook = generate_sre_runbook(
        node_name=node_name,
        worst_severity=worst_sev,
        reason=f"NVRM Xid {','.join(str(e['xid']) for e in events[:3])} on {','.join(affected_buses[:2])}" if events else "Healthy",
        gpu_indices=[0],
        pci_buses=affected_buses,
    )
    return {
        "node_name": node_name,
        "event_count": len(events),
        "worst_severity": worst_sev,
        "affected_pci_buses": affected_buses,
        "events": events,
        "runbook": runbook,
    }


def _xml_num(el: Optional[ET.Element], default: float = 0.0) -> float:
    if el is None or not el.text:
        return default
    m = re.search(r"[-+]?\d+(?:\.\d+)?", el.text)
    return float(m.group(0)) if m else default


def _xml_txt(el: Optional[ET.Element], default: str = "") -> str:
    return (el.text or default).strip() if el is not None else default


def parse_nvidia_smi_xml(xml_text: str, node_name: str = "nebius-hgx-node04") -> Dict:
    root = ET.fromstring(xml_text.strip())
    driver = _xml_txt(root.find("driver_version"), "unknown")
    cuda_ver = _xml_txt(root.find("cuda_version"), "unknown")
    gpus: List[Dict] = []
    disqualifiers: List[str] = []
    bad_indices: List[int] = []
    bad_buses: List[str] = []

    for idx, g in enumerate(root.findall("gpu")):
        bus = g.attrib.get("id", f"gpu-{idx}")
        name = _xml_txt(g.find("product_name"), "NVIDIA GPU")
        uuid = _xml_txt(g.find("uuid"), "")
        pwr = g.find("gpu_power_readings")
        if pwr is None:
            pwr = g.find("power_readings")
        p_draw = _xml_num(pwr.find("power_draw") if pwr is not None else None)
        p_lim = _xml_num(pwr.find("current_power_limit") if pwr is not None else None)
        p_def = _xml_num(pwr.find("default_power_limit") if pwr is not None else None)
        temp_c = _xml_num(g.find("temperature/gpu_temp"))
        mem_used = _xml_num(g.find("fb_memory_usage/used"))
        mem_tot = _xml_num(g.find("fb_memory_usage/total"))
        util = _xml_num(g.find("utilization/gpu_util"))
        gen_cur = int(_xml_num(g.find("pci/pci_gpu_link_info/pcie_gen/current_link_gen")))
        gen_max = int(_xml_num(g.find("pci/pci_gpu_link_info/pcie_gen/max_link_gen")))
        wid_cur = int(_xml_num(g.find("pci/pci_gpu_link_info/link_widths/current_link_width")))
        wid_max = int(_xml_num(g.find("pci/pci_gpu_link_info/link_widths/max_link_width")))
        sw_cap = _xml_txt(g.find("clocks_event_reasons/clocks_event_reason_sw_power_cap"), "Not Active")
        hw_thrm = _xml_txt(g.find("clocks_event_reasons/clocks_event_reason_hw_thermal_slowdown"), "Not Active")
        ecc_dbe = int(_xml_num(g.find("ecc_errors/volatile/dram_uncorrectable")))
        remap_pend = _xml_txt(g.find("remapped_rows/remapped_row_pending"), "No")
        remap_fail = _xml_txt(g.find("remapped_rows/remapped_row_failure"), "No")

        gpu_flags = []
        if p_def > 0 and p_lim < p_def * 0.98:
            gpu_flags.append(f"Power capped ({p_lim:.0f}W < {p_def:.0f}W)")
        if sw_cap.lower() == "active":
            gpu_flags.append("SW Power Cap active")
        if hw_thrm.lower() == "active":
            gpu_flags.append("HW Thermal Slowdown active")
        if wid_max >= 16 and wid_cur < 16:
            gpu_flags.append(f"PCIe width degraded (x{wid_cur} < x{wid_max})")
        if ecc_dbe > 0:
            gpu_flags.append(f"Uncorrectable HBM ECC DBE={ecc_dbe}")
        if remap_pend.lower() == "yes" or remap_fail.lower() == "yes":
            gpu_flags.append(f"Row remapping pending={remap_pend}/fail={remap_fail}")

        if gpu_flags:
            bad_indices.append(idx)
            bad_buses.append(bus)
            disqualifiers.extend([f"GPU{idx} ({bus}): {f}" for f in gpu_flags])

        gpus.append(
            {
                "index": idx,
                "pci_bus": bus,
                "name": name,
                "uuid": uuid,
                "power_draw_w": p_draw,
                "power_limit_w": p_lim,
                "power_default_w": p_def,
                "temp_c": temp_c,
                "mem_used_mib": mem_used,
                "mem_total_mib": mem_tot,
                "util_gpu_pct": util,
                "pcie_gen_cur": gen_cur,
                "pcie_gen_max": gen_max,
                "pcie_width_cur": wid_cur,
                "pcie_width_max": wid_max,
                "ecc_dbe": ecc_dbe,
                "remap_pending": remap_pend,
                "flags": gpu_flags,
            }
        )

    sev = "FATAL_RMA" if any(g["ecc_dbe"] > 0 for g in gpus) else ("CORDON_REBOOT" if disqualifiers else "CLEAN")
    return {
        "node_name": node_name,
        "driver_version": driver,
        "cuda_version": cuda_ver,
        "gpu_count": len(gpus),
        "verdict": "FAIL_DISQUALIFY" if disqualifiers else "PASS",
        "worst_severity": sev,
        "disqualifiers": disqualifiers,
        "gpus": gpus,
        "runbook": generate_sre_runbook(
            node_name=node_name,
            worst_severity=sev,
            reason="; ".join(disqualifiers[:2]) if disqualifiers else "Healthy",
            gpu_indices=bad_indices or [0],
            pci_buses=bad_buses,
        ),
    }


def generate_sre_runbook(
    node_name: str,
    worst_severity: str,
    reason: str,
    gpu_indices: List[int],
    pci_buses: List[str],
) -> Dict[str, str]:
    safe_reason = reason.replace('"', "'")[:110]
    gpu_csv = ",".join(str(i) for i in gpu_indices) if gpu_indices else "0"
    if worst_severity in ("CLEAN", "PASS", "APP_FAULT"):
        return {
            "slurm": f"# Node {node_name} cleared — no Slurm drain required.\nscontrol show node {node_name}",
            "kubernetes": f"# Node {node_name} healthy — keep schedulable.\nkubectl describe node {node_name} | grep -E 'Taints|nvidia.com/gpu'",
            "diagnostics": f"dcgmi diag -r 1 -i {gpu_csv}\nnvidia-smi nvlink -s",
            "prometheus": _prometheus_dcgm_yaml(node_name),
            "slurm_prolog": _slurm_prolog_script(node_name),
            "k8s_npd": _k8s_npd_json(node_name),
        }
    taint_key = "rma-required" if worst_severity == "FATAL_RMA" else "health-quarantine"
    return {
        "slurm": (
            f'scontrol update NodeName={node_name} State=DRAIN Reason="{worst_severity}: {safe_reason}"\n'
            f"# Verify drain status before running Level-2 DCGM:\n"
            f"sinfo -N -n {node_name} -o '%N %T %E'"
        ),
        "kubernetes": (
            f"kubectl cordon {node_name}\n"
            f"kubectl taint nodes {node_name} nvidia.com/gpu-fault={taint_key}:NoSchedule --overwrite\n"
            f"kubectl label node {node_name} nvidia.com/gpu.health=unhealthy --overwrite"
        ),
        "diagnostics": (
            f"dcgmi diag -r 2 -i {gpu_csv}\n"
            f"nvidia-smi nvlink -e\n"
            f"ibdiagnet --ber_thresh 1e-12 --skip dup_guids\n"
            f"sudo nvidia-bug-report.sh --output-file /tmp/rma_{node_name}.log.gz"
        ),
        "prometheus": _prometheus_dcgm_yaml(node_name),
        "slurm_prolog": _slurm_prolog_script(node_name),
        "k8s_npd": _k8s_npd_json(node_name),
    }


def _slurm_prolog_script(node_name: str) -> str:
    return (
        "#!/usr/bin/env bash\n"
        f"# /etc/slurm/prolog.d/01-nvidia-gpu-gate.sh — Auto-drain pre-flight gate ({node_name})\n"
        "set -euo pipefail\n"
        "python3 -m rooflineops.gpu_gate --scenario live || {\n"
        '  scontrol update NodeName="$(hostname -s)" State=DRAIN Reason="ROOFLINEOPS_PROLOG_GATE_FAIL"\n'
        "  exit 1\n"
        "}\n"
        "dcgmi diag -r 1 --fail-early >/dev/null 2>&1 || {\n"
        '  scontrol update NodeName="$(hostname -s)" State=DRAIN Reason="DCGM_PROLOG_L1_FAIL"\n'
        "  exit 1\n"
        "}"
    )


def _k8s_npd_json(node_name: str) -> str:
    return (
        "{\n"
        '  "plugin": "kmsg",\n'
        '  "logPath": "/dev/kmsg",\n'
        f'  "source": "rooflineops-nvidia-xid-monitor ({node_name})",\n'
        '  "conditions": [{ "type": "NvidiaGpuHardwareFault", "reason": "AllGpusHealthy" }],\n'
        '  "rules": [\n'
        '    { "type": "permanent", "condition": "NvidiaGpuHardwareFault", "reason": "NvidiaXidFatalRMA",\n'
        '      "pattern": "NVRM: Xid \\\\(PCI:[^)]+\\\\): (48|64|79|95|149)\\\\b" },\n'
        '    { "type": "permanent", "condition": "NvidiaGpuHardwareFault", "reason": "NvidiaNVLinkFabricFault",\n'
        '      "pattern": "NVRM: Xid \\\\(PCI:[^)]+\\\\): (74|144)\\\\b" }\n'
        "  ]\n"
        "}"
    )


def _prometheus_dcgm_yaml(node_name: str) -> str:
    return (
        f"# Prometheus DCGM-Exporter Alerting Rules — {node_name}\n"
        "groups:\n"
        "  - name: nvidia_hgx_hardware_gate\n"
        "    interval: 15s\n"
        "    rules:\n"
        "      - alert: NvidiaXidFatalRMA\n"
        '        expr: DCGM_FI_DEV_XID_ERRORS{Hostname="' + node_name + '"} == 48 or DCGM_FI_DEV_XID_ERRORS{Hostname="' + node_name + '"} == 79\n'
        "        for: 0m\n"
        "        labels: { severity: critical, action: drain_rma }\n"
        "      - alert: NvidiaSilentThermalOrPowerThrottle\n"
        '        expr: DCGM_FI_DEV_CLOCK_THROTTLE_REASONS{Hostname="' + node_name + '"} > 0\n'
        "        for: 30s\n"
        "        labels: { severity: warning, action: straggler_check }\n"
        "      - alert: NvidiaNVLinkCRCSpike\n"
        '        expr: rate(DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL{Hostname="' + node_name + '"}[5m]) > 0.1\n'
        "        for: 1m\n"
        "        labels: { severity: critical, action: fabric_drain }"
    )


SAMPLE_NCCL_LOG = """# nThread 1 nGpus 8 minBytes 8388608 maxBytes 1073741824 step: 2(factor) warmup iters: 5 iters: 20
#                                                              out-of-place                       in-place
#       size         count      type   redop    root     time   algbw   busbw #wrong     time   algbw   busbw #wrong
#        (B)    (elements)                               (us)  (GB/s)  (GB/s)            (us)  (GB/s)  (GB/s)
     8388608       4194304      half     sum      -1     68.4  122.64  214.62      0     67.9  123.54  216.20      0
    67108864      33554432      half     sum      -1    392.1  171.15  299.51      0    389.5  172.30  301.52      0
   268435456     134217728      half     sum      -1   1418.0  189.31  331.29      0   1411.2  190.22  332.88      0
  1073741824     536870912      half     sum      -1   6140.5  174.80  305.90      0   6118.2  175.44  307.02      0
"""

_NCCL_ROW_RE = re.compile(
    r"^\s*(\d+)\s+\d+\s+\w+\s+\w+\s+-?\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\d+"
)


def parse_nccl_busbw_log(log_text: str, gpu_id: str = "h200_sxm") -> Dict:
    """Parse nccl-tests `all_reduce_perf` stdout and audit busbw against NVLink 4.0/5.0 line rate."""
    ceilings = {"b200_sxm": 720.0, "h200_sxm": 420.0, "h100_sxm": 420.0, "a100_80g_sxm": 270.0}
    target_busbw = ceilings.get(gpu_id, 380.0)
    rows: List[Dict] = []
    for line in log_text.splitlines():
        m = _NCCL_ROW_RE.match(line)
        if not m:
            continue
        size_b = int(m.group(1))
        time_us = float(m.group(2))
        algbw = float(m.group(3))
        busbw = float(m.group(4))
        rows.append(
            {
                "size_mb": round(size_b / (1024 * 1024), 1),
                "time_us": time_us,
                "algbw_gbs": algbw,
                "busbw_gbs": busbw,
            }
        )
    if not rows:
        return {
            "row_count": 0,
            "peak_busbw_gbs": 0.0,
            "target_busbw_gbs": target_busbw,
            "efficiency_pct": 0.0,
            "verdict": "NO_DATA",
            "finding": "No nccl-tests all_reduce_perf data rows parsed.",
            "rows": [],
        }
    peak = max(rows, key=lambda r: r["busbw_gbs"])
    eff = round((peak["busbw_gbs"] / max(1.0, target_busbw)) * 100.0, 1)
    degraded = eff < 82.0
    finding = (
        f"FABRIC DEGRADATION: Peak busbw {peak['busbw_gbs']:.1f} GB/s ({eff:.1f}% of {target_busbw:.0f} GB/s expected NVLink ceiling at {peak['size_mb']} MiB) — inspect NVSwitch CRC / thermal straggler."
        if degraded
        else f"HEALTHY FABRIC: Peak busbw {peak['busbw_gbs']:.1f} GB/s ({eff:.1f}% of {target_busbw:.0f} GB/s ceiling at {peak['size_mb']} MiB)."
    )
    return {
        "row_count": len(rows),
        "peak_busbw_gbs": peak["busbw_gbs"],
        "peak_algbw_gbs": peak["algbw_gbs"],
        "peak_size_mb": peak["size_mb"],
        "target_busbw_gbs": target_busbw,
        "efficiency_pct": eff,
        "verdict": "DEGRADED_FABRIC" if degraded else "HEALTHY_FABRIC",
        "finding": finding,
        "rows": rows,
    }
