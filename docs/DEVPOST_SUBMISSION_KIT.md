# Devpost Submission Kit — RooflineOps Agent v2

> **Target Event**: Nebius AI Builder Hackathon  
> **Prize Pool**: `$50,000+` cash (`1st $20,000` / `2nd $15,000` / `3rd $10,000` + **`Best Use of NVIDIA $5,000`**)  
> **Deadline**: `2027-03-12 05:00 KST` (Mar 11, 2027 12:00 PM PT)  
> **Target Tracks**: *Main Track* + *Best Use of NVIDIA Special Prize*

---

## 1. Copy-Paste Devpost Form Fields

### Project Name (Title)
```
RooflineOps Agent v2
```

### Tagline (Elevator Pitch — max 200 chars)
```
5-second NVIDIA HGX hardware gate, 8-GPU straggler radar, 17-rule Hopper/Blackwell Xid & XML forensics, log-log roofline & 5-tool MCP SRE agent on Nebius Token Factory.
```

### Built With (Tags)
`python`, `nvidia`, `cuda`, `nemotron`, `nebius-token-factory`, `nebius-ai-cloud`, `mcp`, `slurm`, `kubernetes`, `roofline-model`

---

### Inspiration
Running large open-weight NVIDIA models like **Nemotron-3-Super-120B (12B Active MoE)** and **Nemotron-3-Ultra-550B** across multi-GPU HGX nodes often breaks in silent, expensive ways before serving a single production request. One GPU suffering coolant droop slows an entire 8-GPU NCCL collective without firing a kernel Xid error. A hidden TDP cap, PCIe riser downgrade (`Gen5 x16` dropping to `Gen3 x4`), uncorrectable HBM ECC DBE, or Docker `cgroup` RAM ceiling (`128 GiB` host vs `8 GiB` container `memory.max` causing `Exit 137`) burns hours of cloud spend before anyone checks raw hardware counters. We built **RooflineOps Agent v2** to turn physical hardware telemetry, kernel Xid forensics, and log-log roofline equations into a 5-second Go/No-Go gate and autonomous SRE runbook generator powered by **NVIDIA Nemotron 3** on **Nebius Token Factory**.

---

### What it does
**RooflineOps Agent v2** runs a 3-stage autonomous triage pipeline (`gpu_gate.hgx_audit` → `roofline.physical_model` → `nebius_token_factory.nemotron3`) accessible via a Web SRE Instrument Console, CLI, and a **5-tool JSON-RPC 2.0 MCP Server (`stdio`)**:

- **5-Second NVIDIA Hardware Gate & 8-GPU HGX Baseboard Straggler Radar (`gpu_gate.py`)**:
  - Audits 19 live `nvidia-smi` telemetry fields (`power.limit` vs `power.default_limit`, idle `power.draw`, SM clocks, 4 active throttle reasons `sw_power_cap` / `hw_slowdown` / `hw_thermal_slowdown` / `hw_power_brake_slowdown`, PCIe generation and lane width).
  - Executes a zero-dependency **CUDA Driver API (`ctypes` → `libcuda.so.1` / `nvcuda.dll`)** pinned `128 MB` `H2D` / `D2H` / `D2D` bandwidth micro-probe and checks Linux `cgroup v2/v1` RAM limits (`/sys/fs/cgroup/memory.max` vs `/proc/meminfo`).
  - Runs per-GPU NCCL step-time z-score analysis across 8-GPU HGX baseboards to catch silent stragglers (`z > 2.0σ`, such as GPU5 at `184.6 ms`, `z = +2.47σ` with 0 Xid events), alongside `NVLink CRC` (`>= 10`), `InfiniBand SymbolErrorCounter` (`>= 20`), and uncorrectable `HBM ECC DBE` (`> 0`).
  - Includes 6 deterministic scenarios (`healthy_hgx_h200_nebius`, `straggler_thermal_gpu5`, `xid79_nvlink_hgx_fault`, `power_capped_5090`, `pcie_riser_gen3x4`, `cgroup_oom_trap`) for immediate verification on any machine.
- **17-Rule Hopper/Blackwell `dmesg` Xid Decoder & `nvidia-smi -q -x` XML Parser (`xid_parser.py`)**:
  - Decodes **17 Hopper/Blackwell NVRM Xid codes** (`13, 31, 32, 43, 45, 48, 63, 64, 74, 79, 92, 94, 95, 119, 120, 144, 149`) across 5 severity levels (`FATAL_RMA`, `CORDON_REBOOT`, `CONTAINED_EVICT`, `WARN_MONITOR`, `APP_FAULT`).
  - Parses full `nvidia-smi -q -x` XML dumps for power caps, thermal throttling, PCIe lane degradation, volatile `dram_uncorrectable` ECC errors, and pending/failed row remapping.
  - Generates copy-ready **Slurm** (`scontrol update NodeName=... State=DRAIN`), **Kubernetes** (`kubectl cordon`, `kubectl taint nodes ... nvidia.com/gpu-fault=...:NoSchedule`), and **DCGM / InfiniBand** (`dcgmi diag -r 2`, `nvidia-smi nvlink -e`, `ibdiagnet`, `nvidia-bug-report.sh`) remediation runbooks.
- **12-GPU Log-Log Physical Roofline & Unit Economics (`roofline.py`)**:
  - Models official specifications for **12 NVIDIA GPUs** (`B200 SXM`, `H200 SXM`, `H100 SXM`, `H100 PCIe`, `L40S`, `A100 SXM`, `RTX 5090`, `RTX 4090`, `RTX 3090`, `V100 SXM2`, `RTX 5060 Ti`, `RTX 4060 Ti`) and **7 open-weight LLM presets** (including `NVIDIA Nemotron-3-Super-120B (12B Active MoE)` and `NVIDIA Nemotron-3-Ultra-550B (48B Active MoE)`).
  - Computes exact VRAM partitions (`Weights` + `GQA KV Cache` + `CUDA Scratch` + `OS Reserve`), log-log roofline operating points (`FLOP/B` vs `TFLOPS`, hardware ridge point, decode & prefill ceilings), measured bandwidth derating, `$/1M output tokens`, and `$0` remediation fixes (`FP16 → INT8/FP8` KV cache, headless Linux reclaim).
- **Nebius Token Factory + NVIDIA Nemotron 3 Synthesis (`nebius_client.py`)**:
  - Calls `https://api.tokenfactory.nebius.com/v1/chat/completions` with `nvidia/nemotron-3-super-120b-a12b` (configurable to `nvidia/Nemotron-3.5-Super-VL`, `nvidia/Nemotron-3-Ultra-550B`, or `nvidia/Llama-3_1-Nemotron-Ultra-253B-v1` via `NEBIUS_NVIDIA_MODEL`), falling back cleanly to a deterministic offline physics SRE report when `NEBIUS_API_KEY` is unset.
- **5-Tool JSON-RPC 2.0 MCP Server (`mcp_server.py`)**:
  - Exposes `audit_gpu_node`, `parse_xid_dmesg`, `parse_nvidia_smi_xml`, `simulate_llm_roofline`, and `diagnose_cluster` over `stdio` so coding and DevOps agents can gate GPU nodes before dispatching jobs.

---

### How we built it (NVIDIA & Nebius Architecture Alignment)
- **Zero external runtime dependencies**: Pure Python 3.12 standard library (`ctypes`, `subprocess`, `xml.etree.ElementTree`, `http.server`, `urllib.request`, `statistics`, `unittest`) so the SRE probe can drop onto any bare-metal Nebius AI Cloud HGX node or Kubernetes pod with zero `pip install` overhead.
- **Deep NVIDIA hardware alignment (Best Use of NVIDIA)**: Direct `ctypes` bindings to the NVIDIA CUDA Driver API (`cuInit`, `cuCtxCreate_v2`, `cuMemAlloc_v2`, `cuMemAllocHost_v2`, `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuMemcpyDtoD_v2`), Hopper/Blackwell NVRM Xid taxonomy (including contained/uncontained ECC Xids 94/95, GSP Xids 119/120, and NVLink/NVSwitch Xids 74/144/149), DCGM/NVLink runbooks, and Nemotron 3 MoE active-parameter roofline math.
- **Dual-skin SRE Instrument UI (`rooflineops/static/`)**: 3-tab hardware console with an inline SVG log-log roofline chart, switchable `01 ATELIER SILICON` / `03 SUB-ZERO PRECISION` skins, Dark/Light OKLCH polarity toggle, and `⌘K` command palette.
- **Automated Verification (`tests/test_rooflineops.py`)**: `7/7` deterministic unit, Xid/XML forensics, 5-tool MCP JSON-RPC, and live HTTP E2E tests (`python -B -m unittest discover -s tests -v`, `0.567s`).

---

### Challenges we ran into
- **Catching zero-Xid stragglers**: Thermal droop on a single HGX GPU often never triggers an Xid error, yet drags every all-reduce barrier. Adding peer-normalized NCCL step-time z-score detection (`z > 2.0σ`) isolated GPU5 (`184.6 ms`, `+2.47σ`) cleanly alongside thermal throttle and NVLink CRC counters.
- **Coupling hardware defects directly into workload projections**: Treating roofline sizing as isolated from hardware health hides throttling. Passing `measured_bw_ratio` from `gpu_gate.py` directly into `simulate_roofline()` propagates measured HBM/PCIe degradation straight into `decode_expected_tps`, `$/1M tokens`, and the final `PASS_DEPLOY` / `BLOCK_REMEDIATE` verdict.
- **Zero-dependency CUDA probing across Linux and Windows**: Calling the CUDA Driver API directly via `ctypes` against `libcuda.so.1` / `nvcuda.dll` with explicit `try/finally` host/device memory cleanup eliminated heavyweight runtime dependencies while measuring real pinned H2D/D2H/D2D throughput.

---

### Accomplishments that we're proud of
- End-to-end 8-GPU HGX H200 hardware gate + `Nemotron-3-Super-120B (12B Active MoE)` roofline audit (`86.17 GiB / 1128.0 GiB` VRAM, `206.0 FLOP/B` ridge, `3,930.0 tok/s` expected decode, `$1.9791/1M` output tokens at `4.5 bpw`, `FP8` KV, `32K` ctx, batch `4`).
- Full 17-rule Hopper/Blackwell `dmesg` Xid decoder + `nvidia-smi -q -x` XML parser emitting production Slurm and Kubernetes quarantine commands in milliseconds.
- Clean 5-tool `stdio` MCP server tested over raw JSON-RPC 2.0 alongside live HTTP E2E tests (`7/7` passing in `0.567s`).

---

### What we learned
- Grounding LLM reasoning (`nvidia/nemotron-3-super-120b-a12b` on Nebius Token Factory) strictly on structured, measured JSON telemetry (`hardware_audit` + `roofline_simulation`) eliminates hallucinated SRE metrics while producing concise, operator-ready quarantine plans.
- Container `cgroup` RAM traps (`memory.max` much lower than `/proc/meminfo`) are one of the highest-frequency preventable OOM failures in cloud Kubernetes GPU workloads and belong inside the pre-flight hardware gate.

---

### What's next
- Direct Prometheus / NVIDIA DCGM Exporter metrics scraper for live multi-node fleet views on Nebius AI Cloud.
- Optional read-only Kubernetes API / Slurm `sinfo` adapter to inspect live cluster drain state before emitting quarantine commands.

---

## 2. Nebius Token Factory Live Smoke-Test Commands (Pre-Recording Verification)

> Never hardcode API keys in code or commit them. Set `NEBIUS_API_KEY` only in your local terminal session.

### PowerShell (Windows)
```powershell
$env:NEBIUS_API_KEY = "YOUR_NEBIUS_TOKEN_FACTORY_KEY"
$env:NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
$env:NEBIUS_NVIDIA_MODEL = "nvidia/nemotron-3-super-120b-a12b"

# 1. Direct Python smoke test through rooflineops.agent (verifies live Nebius Token Factory mode)
Set-Location 'd:\UserData\Desktop\earn\hackathons\nebius-rooflineops-agent'
python -B -c "import json; from rooflineops.agent import run_autonomous_triage; r = run_autonomous_triage(scenario='straggler_thermal_gpu5'); print(json.dumps(r['nebius_inference'], indent=2)); print(r['sre_report_markdown'][:600])"

# 2. Launch Web Console with live Token Factory badge active
python -m rooflineops.server --host 127.0.0.1 --port 8788 --open
```

### Bash / Linux (Nebius AI Cloud Node)
```bash
export NEBIUS_API_KEY="YOUR_NEBIUS_TOKEN_FACTORY_KEY"
export NEBIUS_BASE_URL="https://api.tokenfactory.nebius.com/v1"
export NEBIUS_NVIDIA_MODEL="nvidia/nemotron-3-super-120b-a12b"

# 1. Direct curl check against Nebius Token Factory
curl -sS "$NEBIUS_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $NEBIUS_API_KEY" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$NEBIUS_NVIDIA_MODEL\",\"temperature\":0.1,\"max_tokens\":120,\"messages\":[{\"role\":\"user\",\"content\":\"Reply OK and state your model role in one sentence.\"}]}"

# 2. Run live RooflineOps triage on an actual Nebius NVIDIA GPU node
python3 -B -c "import json; from rooflineops.agent import run_autonomous_triage; r = run_autonomous_triage(scenario='live', run_cuda_probe=True); print(r['overall_verdict'], r['nebius_inference']['mode']); print(r['sre_report_markdown'])"
```

---

## 3. Faceless Demo Video Shot List (`< 2:50` Total, 1080p 60fps Screen Recording)

> No camera/face required. Record desktop screen (`1920×1080`) showing terminal + browser console with crisp voiceover or clean TTS.

| Timestamp | Duration | Screen / Action | Narration Script (Read Verbatim) |
| :--- | :---: | :--- | :--- |
| `0:00–0:20` | 20s | **Terminal**: Run `python -B -m unittest discover -s tests -v` showing `7/7` passing tests (`0.567s`). Briefly highlight `NEBIUS_API_KEY` set and launch `python -m rooflineops.server --port 8788 --open`. | *"This is RooflineOps Agent v2, a zero-dependency NVIDIA HGX hardware gate, log-log roofline engine, and SRE triage agent powered by NVIDIA Nemotron 3 on Nebius Token Factory. All seven unit, forensics, MCP, and HTTP tests pass in half a second."* |
| `0:20–0:55` | 35s | **Tab 1 — HGX 8-GPU Baseboard & Straggler Radar (`straggler_thermal_gpu5`)**: Show top badge `Token Factory LIVE · nvidia/nemotron-3-super-120b-a12b`, verdict `BLOCK // CORDON_REBOOT`, 8-GPU baseboard tiles highlighting GPU5 (`84°C`, `1410 MHz`, `184.6 ms`, `+2.47σ` straggler, `14` NVLink CRC), and live SRE synthesis from Nemotron 3. Switch runbook tabs (`Slurm` → `Kubernetes` → `DCGM / IB`) and click `COPY`. | *"Even with zero kernel Xid crashes, a single GPU with coolant droop slows an entire 8-GPU NCCL job. RooflineOps flags GPU 5 at plus 2.47 sigma, calls NVIDIA Nemotron 3 Super on Nebius Token Factory with the measured telemetry, and generates ready-to-paste Slurm drain, Kubernetes taint, and DCGM diagnostic runbooks."* |
| `0:55–1:25` | 30s | **Switch Scenarios**: Run `xid79_nvlink_hgx_fault` (`FATAL_RMA` on GPU4 with Xid 74/79, ECC DBE=2, 418 NVLink CRC) and then `healthy_hgx_h200_nebius` (`PASS_DEPLOY` on 8× H200 SXM). | *"Switching to a fatal Xid 79 bus drop and NVLink CRC storm immediately escalates the node to FATAL RMA quarantine. On a healthy 8-GPU H200 SXM node, all power, PCIe, ECC, NVLink, and cgroup gates clear cleanly for deployment."* |
| `1:25–2:00` | 35s | **Tab 2 — Log-Log Physical Roofline & VRAM Budget**: Show the inline SVG log-log roofline plot (`206.0 FLOP/B` ridge, Decode at `4.01 FLOP/B` / `3,930.0 tok/s`, Prefill compute operating point) for `NVIDIA Nemotron-3-Super-120B (12B Active MoE)` on `8× H200 SXM`, `86.17 / 1128.0 GiB` VRAM bar, and `$1.9791/1M` tokens. Then demonstrate OOM remediation (`RTX 3090`, `14.8B`, `8 bpw`, `FP16` KV → `INT8` KV + headless Linux turning `FAIL_OOM` to `PASS`). | *"In the Roofline workbench, we plot exact arithmetic intensity against the hardware ridge across 12 NVIDIA GPUs and 7 open-weight models, including Nemotron-3-Super-120B MoE. We break down weights, GQA KV cache, and dollar cost per million output tokens, and surface zero-dollar fixes like FP8 KV quantization before adding GPUs."* |
| `2:00–2:30` | 30s | **Tab 3 — dmesg Xid & `nvidia-smi -q -x` XML Forensics**: Click `Decode Xid Log` (17 Hopper/Blackwell rules classifying Xid 63/74/79) and `Audit XML Dump` (catching ECC DBE=3, PCIe Gen3 x8 downgrade, 450W/700W power cap, pending row remap). | *"Operators can paste raw Linux dmesg logs or full nvidia-smi XML dumps directly into the forensics workbench. Seventeen Hopper and Blackwell Xid rules and our native XML parser diagnose hardware faults and emit Slurm and Kubernetes remediation commands instantly."* |
| `2:30–2:50` | 20s | **5-Tool MCP Server + Dual Skin (`⌘K`)**: Toggle `01 SILICON` ↔ `03 SUB-ZERO` and open `⌘K` palette briefly, then show terminal piping `tools/list` into `python -m rooflineops.mcp_server` returning all 5 MCP tools (`audit_gpu_node`, `parse_xid_dmesg`, `parse_nvidia_smi_xml`, `simulate_llm_roofline`, `diagnose_cluster`). | *"Everything is also exposed over a five-tool JSON-RPC MCP server over stdio, so autonomous AI agents can gate NVIDIA clusters on Nebius AI Cloud before launching a single workload."* |

---

## 4. Devpost Screenshot Checklist
1. **Tab 1 — HGX 8-GPU Baseboard (`straggler_thermal_gpu5`) with `Token Factory LIVE` badge**: Shows GPU5 orange straggler tile (`+2.47σ`), Slurm drain runbook, and live Nebius Nemotron-3-Super-120B SRE brief.
2. **Tab 2 — Log-Log Physical Roofline (`8× H200 SXM` + `Nemotron-3-Super-120B`)**: Shows inline SVG log-log plot (`Ridge 206 FLOP/B`), exact VRAM partition bar, and `$/1M tokens` KPI.
3. **Tab 3 — Kernel `dmesg` Xid 63/74/79 + `nvidia-smi -q -x` XML Forensics**: Side-by-side decoded Xid cards and XML audit output with Slurm/K8s commands.
4. **Terminal — `7/7` Green Unit/MCP/HTTP Tests + `mcp_server` `tools/list` JSON output**: Proves zero external dependencies and 5 working MCP tools.
