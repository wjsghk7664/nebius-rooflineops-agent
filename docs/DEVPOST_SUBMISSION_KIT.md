# Devpost Submission Kit — RooflineOps

> **Target Event**: Nebius AI Builder Hackathon  
> **Prize Pool**: `$50,000+` cash (`1st $20,000` / `2nd $15,000` / `3rd $10,000` + **`Best Use of NVIDIA $5,000`**)  
> **Deadline**: `2027-03-12 05:00 KST` (Mar 11, 2027 12:00 PM PT)  
> **Target Tracks**: *Main Track* + *Best Use of NVIDIA Special Prize*  
> **Live Demo URL**: https://rooflineops-agent.onrender.com  
> **Public Repository**: https://github.com/wjsghk7664/nebius-rooflineops-agent

---

## 1. Copy-Paste Devpost Form Fields

### Project Name (Title)
```
RooflineOps
```

### Tagline (Elevator Pitch — max 200 chars)
```
5-second NVIDIA HGX hardware gate, log-log roofline engine & multi-turn Nemotron 3 / 3.5-VL SRE agent with physics critic verification on Nebius Token Factory.
```

### Built With (Tags)
`python`, `nvidia`, `cuda`, `nemotron`, `nebius-token-factory`, `nebius-ai-cloud`, `mcp`, `slurm`, `kubernetes`, `roofline-model`

---

### Inspiration
Running large open-weight NVIDIA models like **Nemotron-3-Super-120B (12B Active MoE)** and **Nemotron-3-Ultra-550B** across multi-GPU HGX nodes often breaks in silent, expensive ways before serving a single production request. One GPU suffering coolant droop slows an entire 8-GPU NCCL collective without firing a kernel Xid error. A hidden TDP cap, PCIe riser downgrade (`Gen5 x16` to `Gen3 x4`), uncorrectable HBM ECC DBE, or Docker `cgroup` RAM ceiling (`128 GiB` host vs `8 GiB` container `memory.max`) burns thousands of dollars of cluster spend before anyone checks raw hardware counters. We built **RooflineOps** to turn physical hardware telemetry, kernel forensics, Grafana/DCGM screenshots, and log-log roofline physics into an autonomous 5-second Go/No-Go gate and closed-loop SRE quarantine agent powered by **NVIDIA Nemotron 3 & 3.5-VL** on **Nebius Token Factory**.

---

### What it does
**RooflineOps** executes a 5-stage verifiable SRE pipeline (`gpu_gate.hgx_audit` → `roofline.physical_model` → `nemotron3.tier_router` → `nebius_token_factory.nemotron3` → `verifier.physics_receipt`) via a Dual-Theme Web Console, CLI, and a **7-tool JSON-RPC 2.0 MCP Server (`stdio`)**:

- **5-Second NVIDIA Hardware Gate & 8-GPU HGX Straggler Radar (`gpu_gate.py`)**:
  - Audits 19 live `nvidia-smi` telemetry fields, runs a zero-dependency **CUDA Driver API (`ctypes` → `libcuda.so.1` / `nvcuda.dll`)** pinned `128 MB` `H2D` / `D2H` / `D2D` micro-probe, and checks Linux `cgroup` RAM limits (`/sys/fs/cgroup/memory.max` vs `/proc/meminfo`).
  - Runs per-GPU NCCL step-time z-score analysis across 8-GPU HGX baseboards (`z > 2.0σ` catches silent zero-Xid stragglers such as GPU5 at `184.6 ms`, `+2.47σ`), quantifies **Cluster Goodput %** and **64-GPU Fleet Blast Radius (`$/day`)**, and verifies closed-loop drain + replacement recovery with a **SHA-256 Physics Verification Receipt**.
- **Real Multi-Turn Nemotron 3 Tool-Calling + Anti-Hallucination Physics Critic (`nebius_client.py`)**:
  - Routes triage across **3 NVIDIA Nemotron 3 tiers** on Nebius Token Factory (`nvidia/nemotron-3-nano-30b-a3b` `-82%` cost for clean gates, `nvidia/nemotron-3-super-120b-a12b` `-54%` for single-node faults, `nvidia/Nemotron-3-Ultra-550B` for `FATAL_RMA` / multi-node blast radius).
  - Runs a genuine **multi-turn `tool_choice: "auto"` function-calling loop** over 5 deterministic SRE tools (`audit_gpu_node`, `simulate_llm_roofline`, `simulate_batch_sweep`, `compare_nebius_nvidia_fleet`, `generate_quarantine_runbook`).
  - Runs an **Independent Numeric Grounding Critic** (`verify_numeric_grounding`) that checks claimed `tok/s` numbers against measured roofline bounds and triggers a corrective turn if any ungrounded metric is detected.
- **Multimodal Grafana / DCGM Screenshot Diagnostics (`nvidia/nemotron-3.5-super-vl-120b-a12b`)**:
  - Accepts drag-and-drop, file-upload, or `Ctrl+V` clipboard PNG/JPEG/WEBP screenshots of Grafana, DCGM, or Slurm panels, extracts visible GPU anomalies via `nvidia/nemotron-3.5-super-vl-120b-a12b`, maps them into the HGX triage pipeline, and emits ready-to-paste Slurm/K8s drain runbooks.
- **12-GPU Log-Log Roofline, Batch Sweep (`B=1..128`) & Nebius NVIDIA Fleet Pareto Matrix (`roofline.py`)**:
  - Models official specifications for 12 NVIDIA GPUs (`B200 SXM`..`RTX 4060 Ti`) and 7 open-weight LLM presets, plotting an interactive log-log Roofline SVG with `B*` optimal SLO-passing batch sweep, `TTFT / TPOT` interactive SLO checks, and a 5-tier Nebius NVIDIA fleet Pareto table (`8x B200`, `8x H200`, `8x H100`, `4x H200`, `8x L40S`).
- **Forensics Suite (`xid_parser.py`) & 6-Tab Production Runbooks**:
  - Decodes 17 Hopper/Blackwell `dmesg` NVRM Xids, parses `nvidia-smi -q -x` XML dumps, audits `nccl-tests` `busbw` against NVLink 4.0/5.0 line rate, and emits copy-ready **Slurm**, **Kubernetes**, **DCGM / IB**, **Prometheus YAML**, **Slurm Prolog**, and **K8s Node Problem Detector JSON** configs.
- **7-Tool JSON-RPC 2.0 MCP Server (`mcp_server.py`)**:
  - Exposes `audit_gpu_node`, `parse_xid_dmesg`, `parse_nvidia_smi_xml`, `parse_nccl_busbw`, `simulate_llm_roofline`, `analyze_dashboard_screenshot`, and `diagnose_cluster` over `stdio`.

---

### How we built it (NVIDIA & Nebius Architecture Alignment)
- **Zero external runtime dependencies**: Pure Python 3.12 stdlib (`ctypes`, `subprocess`, `xml.etree.ElementTree`, `http.server`, `urllib.request`, `hashlib`, `statistics`, `unittest`) plus `Dockerfile`, `render.yaml`, and `pyproject.toml` for 1-click cloud deployment.
- **Deep NVIDIA hardware alignment (Best Use of NVIDIA)**: Direct `ctypes` bindings to the NVIDIA CUDA Driver API (`cuInit`, `cuCtxCreate_v2`, `cuMemAlloc_v2`, `cuMemAllocHost_v2`, `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuMemcpyDtoD_v2`), 17-rule Hopper/Blackwell Xid taxonomy, NVLink `busbw` auditing, and native multi-tier `Nemotron-3` + `Nemotron-3.5-Super-VL` integration.
- **Automated Verification (`tests/test_rooflineops.py`)**: `12/12` deterministic unit, forensics, mock multi-turn Nemotron tool-calling + hallucination-critic rejection, mock `Nemotron-3.5-Super-VL` vision, 7-tool MCP JSON-RPC, and live HTTP E2E tests.

---

## 2. Nebius Token Factory Live Smoke-Test Commands

> Never hardcode API keys or commit them. Export `NEBIUS_API_KEY` only in your shell or hosting secret store.

### PowerShell (Windows)
```powershell
$env:NEBIUS_API_KEY = "YOUR_NEBIUS_TOKEN_FACTORY_KEY"
$env:NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"

Set-Location 'd:\UserData\Desktop\earn\hackathons\nebius-rooflineops-agent'
python -B -c "import json; from rooflineops.agent import run_autonomous_triage; r = run_autonomous_triage(scenario='straggler_thermal_gpu5'); print(json.dumps(r['nebius_inference'], indent=2)); print(r['sre_report_markdown'][:600])"
python -m rooflineops.server --host 127.0.0.1 --port 8788 --open
```

### Bash / Linux (Nebius AI Cloud Node)
```bash
export NEBIUS_API_KEY="YOUR_NEBIUS_TOKEN_FACTORY_KEY"
export NEBIUS_BASE_URL="https://api.tokenfactory.nebius.com/v1"

python3 -B -c "import json; from rooflineops.agent import run_autonomous_triage; r = run_autonomous_triage(scenario='live', run_cuda_probe=True); print(r['overall_verdict'], r['nebius_inference']['mode'], r['nebius_inference']['critic_status']); print(r['sre_report_markdown'])"
```

---

## 3. Demo Video Shot List (`< 2:50` Total, 1080p 60fps Screen Recording)

| Timestamp | Duration | Screen / Action | Narration Script |
| :--- | :---: | :--- | :--- |
| `0:00–0:20` | 20s | **Terminal**: Run `python -B -m unittest discover -s tests -v` showing `12/12` passing tests (including multi-turn Nemotron tool-calling + critic + VL vision). Launch server with `NEBIUS_API_KEY` active. | *"This is RooflineOps, a zero-dependency NVIDIA HGX hardware gate, log-log roofline workbench, and multi-turn Nemotron 3 and 3.5-VL SRE agent on Nebius Token Factory. Twelve deterministic tests verify hardware gates, forensics, multi-turn tool calls, hallucination critique, and seven MCP tools."* |
| `0:20–1:00` | 40s | **Tab 1 — HGX Straggler Radar & Closed-Loop Recovery**: Inspect GPU5 (`84°C`, `+2.47σ`, `77.1%` Goodput, `$1,231/day` 64-GPU blast radius), show `Nemotron-3-Super` `-54%` routing + SHA-256 `REFUSE_DEPLOY` receipt + 6-tab runbooks, then click **Simulate Drain & Verify Recovery →** showing `77.1% → 100.0%` Goodput, `+$1,231/day` recovered, and tier drop `SUPER → NANO`. | *"GPU 5 drops cluster goodput to 77 percent with zero Xid errors, wasting over twelve hundred dollars a day on a 64-GPU job. RooflineOps routes to Nemotron 3 Super, issues a SHA-256 REFUSE_DEPLOY receipt, and emits six production runbooks. Clicking Simulate Drain verifies the replacement node and recovers full goodput."* |
| `1:00–1:40` | 40s | **Tab 2 — Log-Log Roofline, Batch Sweep & Fleet Pareto**: Show `8× H200 SXM` + `Nemotron-3-Super-120B` log-log plot with `B*=64` leader line, `TTFT/TPOT` SLO, and 5-tier Nebius NVIDIA Pareto table (`Apply` button). | *"In the Roofline tab, we plot exact arithmetic intensity and sweep batch size 1 to 128 to find the optimal SLO-passing concurrency, alongside a five-tier Nebius NVIDIA fleet Pareto table."* |
| `1:40–2:25` | 45s | **Tab 3 — Xid, XML, NCCL & `Nemotron-3.5-Super-VL` Vision**: Show Xid 63/74/79 decode, XML audit, NCCL `busbw` (`331.3 GB/s`, `78.9%`), then click **Load Sample DCGM Chart → Analyze Screenshot** on `03D Nemotron-3.5-Super-VL` and click **Load Detected Scenario → Tab 01**. | *"Beyond logs and XML, operators can paste a Grafana or DCGM PNG straight into panel 03D. Nemotron 3.5 Super VL extracts visible thermal anomalies and links straight back into the hardware gate and Slurm drain runbook."* |
| `2:25–2:50` | 25s | **7-Tool MCP Server + Dual Theme (`⌘K`)**: Toggle Instrument/Cockpit theme, open `⌘K`, and show `tools/list` on `python -m rooflineops.mcp_server`. | *"Every capability is also exposed over a seven-tool JSON-RPC MCP server on stdio for autonomous Nebius AI Cloud workflows."* |
