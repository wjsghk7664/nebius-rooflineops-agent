English | [한국어](README.ko.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# ROOFLINEOPS

**5-Second NVIDIA HGX Hardware Gate, Log-Log Physical Roofline Engine & Multi-Turn Nemotron 3 / 3.5-VL SRE Agent on Nebius Token Factory**  
Built for the **Nebius AI Builder Hackathon** (*Main Track* + *Best Use of NVIDIA Special Prize*).

- **Live Demo (HTTPS)**: https://rooflineops-agent.onrender.com
- **Repository**: https://github.com/wjsghk7664/nebius-rooflineops-agent

> Zero external runtime dependencies (pure Python 3.12 standard library). Combines direct CUDA Driver API (`ctypes`) bandwidth probing, 8-GPU HGX straggler detection, Hopper/Blackwell kernel forensics, log-log physical roofline equations, a **real multi-turn `tool_choice: "auto"` NVIDIA Nemotron 3 agent loop with an anti-hallucination physics critic**, **`nvidia/nemotron-3.5-super-vl-120b-a12b` multimodal screenshot diagnostics**, and a **7-tool `stdio` MCP Server**.

---

## Core Capabilities

- **5-Second NVIDIA HGX Hardware Gate & Straggler Radar (`rooflineops/gpu_gate.py`)**:
  - Audits 19 live `nvidia-smi` telemetry fields (`power.limit` vs `power.default_limit`, idle draw, SM clocks, 4 active throttle reasons, PCIe gen/width).
  - Runs a zero-dependency **CUDA Driver API (`ctypes` → `libcuda.so.1` / `nvcuda.dll`)** pinned `128 MB` `H2D` / `D2H` / `D2D` micro-probe and checks Linux `cgroup` RAM caps (`/sys/fs/cgroup/memory.max` vs `/proc/meminfo`).
  - Isolates zero-Xid thermal stragglers across 8-GPU HGX baseboards via peer-normalized NCCL step-time z-scores (`z > 2.0σ`, e.g., GPU5 at `84°C`, `1410 MHz`, `184.6 ms`, `+2.47σ`), alongside `HBM ECC DBE`, `NVLink CRC`, and `InfiniBand SymbolErrorCounter`.
  - Quantifies **Cluster Goodput %** and **64-GPU Fleet Blast Radius (`$/day`)**, emitting a **SHA-256 Physics Verification Receipt** (`VERIFIED_DEPLOY` / `REFUSE_DEPLOY`) and supporting 1-click **Closed-Loop Drain & Replacement Recovery** verification (`77.1% → 100.0%` Goodput, `+$1,231/day` recovered).
- **Multi-Tier NVIDIA Nemotron 3 Tool-Calling Loop & Anti-Hallucination Critic (`rooflineops/nebius_client.py`, `agent.py`)**:
  - Routes triage across **3 NVIDIA Nemotron 3 tiers** on Nebius Token Factory (`https://api.tokenfactory.nebius.com/v1`):
    - `NANO` (`nvidia/nemotron-3-nano-30b-a3b`, `-82%` token cost vs Ultra) for clean gate confirmations
    - `SUPER` (`nvidia/nemotron-3-super-120b-a12b`, `-54%` token cost) for single-node straggler/throttle/VRAM RCA
    - `ULTRA` (`nvidia/Nemotron-3-Ultra-550B`) for `FATAL_RMA` or multi-node blast-radius quarantine
  - Executes a genuine **multi-turn `tool_choice: "auto"` function-calling loop** over 5 deterministic SRE tools (`audit_gpu_node`, `simulate_llm_roofline`, `simulate_batch_sweep`, `compare_nebius_nvidia_fleet`, `generate_quarantine_runbook`).
  - Applies an **Independent Numeric Grounding Critic** (`verify_numeric_grounding`) that checks claimed `tok/s` values against measured roofline bounds and triggers a corrective turn if any ungrounded number appears.
- **Multimodal Visual Diagnostics (`nvidia/nemotron-3.5-super-vl-120b-a12b`)**:
  - Accepts Grafana, DCGM, `nvidia-smi`, or Slurm PNG/JPEG/WEBP screenshots via drag-and-drop, file upload, or `Ctrl+V` clipboard paste (`POST /api/analyze/vision`).
  - Extracts GPU anomalies with `nvidia/nemotron-3.5-super-vl-120b-a12b`, maps them directly to the HGX triage pipeline, and generates Slurm/Kubernetes quarantine runbooks (with clean local PNG header preflight when `NEBIUS_API_KEY` is unset).
- **Log-Log Physical Roofline, Batch Sweep (`B=1..128`) & Nebius Fleet Pareto Matrix (`rooflineops/roofline.py`)**:
  - Models official specs for **12 NVIDIA GPUs** (`B200 SXM`, `H200 SXM`, `H100 SXM`, `H100 PCIe`, `L40S`, `A100 SXM`, `RTX 5090`, `RTX 4090`, `RTX 3090`, `V100 SXM2`, `RTX 5060 Ti`, `RTX 4060 Ti`) and **7 open-weight LLM presets** (including `Nemotron-3-Super-120B (12B Active MoE)` and `Nemotron-3-Ultra-550B (48B Active MoE)`).
  - Plots an inline SVG log-log Roofline chart (`FLOP/B` vs `TFLOPS`), sweeps batch sizes `1..128` to locate optimal SLO-passing concurrency `B*`, evaluates `TTFT / TPOT` interactive SLOs, and ranks 5 Nebius AI Cloud NVIDIA GPU tiers (`8x B200`..`8x L40S`) by Pareto-optimal `$/1M` output tokens.
- **Kernel Forensics, 6-Tab Production Runbooks & 7-Tool MCP Server (`xid_parser.py`, `mcp_server.py`)**:
  - Decodes **17 Hopper/Blackwell `dmesg` NVRM Xid codes** (`13`–`149`), parses `nvidia-smi -q -x` XML dumps, and audits `nccl-tests` `all_reduce_perf` `busbw` against NVLink 4.0/5.0 line rate.
  - Generates copy-ready **Slurm**, **Kubernetes**, **DCGM / IB**, **Prometheus DCGM YAML**, **Slurm Prolog**, and **Kubernetes Node Problem Detector JSON** artifacts.
  - Exposes **7 JSON-RPC 2.0 MCP tools** over `stdio`: `audit_gpu_node`, `parse_xid_dmesg`, `parse_nvidia_smi_xml`, `parse_nccl_busbw`, `simulate_llm_roofline`, `analyze_dashboard_screenshot`, and `diagnose_cluster`.

---

## Project Layout

```text
nebius-rooflineops-agent/
├── rooflineops/
│   ├── gpu_gate.py          # 19-field nvidia-smi gate, ctypes CUDA probe, cgroup check, HGX radar
│   ├── roofline.py          # 12-GPU physical roofline, VRAM budget, B=1..128 sweep, Nebius Pareto
│   ├── xid_parser.py        # 17-rule Xid decoder, nvidia-smi XML parser, NCCL busbw, 6 runbooks
│   ├── nebius_client.py     # Multi-tier Nemotron 3 tool loop, grounding critic & Nemotron-3.5-VL
│   ├── agent.py             # 5-stage autonomous SRE pipeline, SHA-256 receipt & recovery loop
│   ├── mcp_server.py        # 7-tool JSON-RPC 2.0 MCP server (stdio)
│   ├── server.py            # Zero-dependency ThreadingHTTPServer REST & web console
│   └── static/              # Dual-theme (Instrument / Cockpit), Dark/Light, ⌘K SRE Workbench
├── tests/test_rooflineops.py # 12 deterministic unit, multi-turn tool/critic, VL, MCP & HTTP tests
├── Dockerfile
├── render.yaml
└── pyproject.toml
```

---

## Quick Start

```bash
# 1. Run all 12 unit, forensics, multi-turn Nemotron tool/critic, VL, MCP & HTTP E2E tests
python -m unittest discover -s tests -v

# 2. (Optional) Export Nebius Token Factory key for live NVIDIA Nemotron 3 & 3.5-VL execution
export NEBIUS_API_KEY="your_nebius_token_factory_key"
export NEBIUS_BASE_URL="https://api.tokenfactory.nebius.com/v1"

# 3. Launch the web console (opens http://127.0.0.1:8788)
python -m rooflineops.server --host 127.0.0.1 --port 8788 --open

# 4. Run the 7-tool JSON-RPC MCP server over stdio
python -m rooflineops.mcp_server
```

### Docker / Cloud Deployment

```bash
docker build -t rooflineops .
docker run -p 8788:8788 -e PORT=8788 -e NEBIUS_API_KEY="$NEBIUS_API_KEY" rooflineops
```

Or deploy directly via the included [`render.yaml`](render.yaml) Blueprint (health check at `GET /api/health`).

---

## Verification

- `python -m unittest discover -s tests -v`: **`12/12` PASS** (healthy 8× H200 HGX gate, silent GPU5 `+2.47σ` straggler isolation, Xid 63/74/79 `FATAL_RMA` decoding, `nvidia-smi` XML audit, Docker `cgroup` OOM remediation, multi-turn `tool_choice: "auto"` Nemotron tool execution + anti-hallucination critic re-prompt verification, `nvidia/nemotron-3.5-super-vl-120b-a12b` multimodal screenshot diagnostics, 7-tool MCP JSON-RPC, closed-loop recovery receipt, batch sweep `B*`, 5-tier Nebius Pareto matrix, and live HTTP E2E).

## License

MIT License — see [`LICENSE`](LICENSE).
