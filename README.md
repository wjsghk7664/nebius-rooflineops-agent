[English](README.md) | [한국어](README.ko.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# ROOFLINEOPS v4

**Autonomous NVIDIA HGX 8-GPU Hardware Gate, Straggler Radar, Goodput & Fleet Blast-Radius Engine, Evidence-First SHA-256 Recovery Loop, Batch-Sweep Roofline & 3-Tier NVIDIA Nemotron 3 SRE Agent on Nebius Token Factory**

Built for the **Nebius AI Builder Hackathon** (*Main Track + Best Use of NVIDIA Special Prize*).

---

## The Problem

Deploying large open-weight LLMs (**NVIDIA Nemotron 3 Nano 30B-A3B**, **Nemotron 3 Super 120B-A12B**, **Nemotron 3 Ultra 550B**) onto multi-GPU cloud clusters fails in two expensive ways before serving a single token:
1. **Silent Hardware & Straggler Defects**: Hidden TDP power caps, thermal throttling on a single HGX GPU dragging down all 8 ranks during synchronous NCCL All-Reduce (`>2σ` stragglers burning **20–30%+ Cluster Goodput**), NVLink CRC errors, Hopper/Blackwell NVRM Xid faults (`Xid 63/74/79/119/149`), PCIe lane downgrades (`Gen5 x16 → Gen3 x4`), and Docker `cgroup` RAM traps (`Exit 137`).
2. **VRAM, Latency SLO & Bandwidth Mis-Sizing**: Underestimating GQA KV cache expansion at 32K–128K context or sizing clusters by peak TFLOPS instead of physical memory bandwidth (`GB/s`), interactive `TTFT / TPOT` SLO envelopes, and `$/1M output tokens`.

**ROOFLINEOPS v4** executes a 5-second NVIDIA HGX hardware gate, isolates silent stragglers and kernel Xid / NCCL `busbw` faults, quantifies **Cluster Goodput % & 64-GPU Fleet Blast Radius (`$/day`)**, verifies drain-and-replace recovery with a **SHA-256 Evidence Receipt**, emits copy-paste **Slurm / Kubernetes / DCGM / Prometheus / Slurm Prolog / K8s NPD** auto-healing configs, and routes SRE synthesis across a **3-Tier NVIDIA Nemotron 3 Router (`Nano` / `Super` / `Ultra`) on Nebius Token Factory** — accessible via a Dual-Skin Web Instrument (**ROOFLINE ATELIER — Skin 01 `ATELIER SILICON` + Skin 03 `SUB-ZERO PRECISION`**), CLI, and **6-Tool `stdio` MCP Server**.

---

## Key Capabilities

1. **5-Second NVIDIA HGX 8-GPU Hardware Gate, Click-to-Inspect Baseboard & Straggler Radar (`rooflineops/gpu_gate.py`)**
   - Audits all 8 GPUs on an HGX SXM baseboard (`power.limit`, idle draw, SM clocks, thermal throttle flags, PCIe gen/width, ECC DBE, NVLink CRC, Linux `cgroup` RAM, and per-rank NCCL step-time $z$-score `>2σ`).
   - Clicking any GPU tile reveals per-GPU `DCGM_FI_DEV_*` telemetry, a 1-click `dcgmi diag -r 2 -i <idx>` copy button, and a direct cross-tab jump into the **NCCL `busbw` Fabric Auditor** on straggler GPUs.
   - Zero-dependency **CUDA Driver API (`ctypes` → `libcuda.so.1` / `nvcuda.dll`)** pinned `H2D`/`D2H`/`D2D` bandwidth probe + deterministic **Fault Injection Scenarios** for GPU-less evaluation.
2. **3-Tier NVIDIA Nemotron 3 Agentic Router on Nebius Token Factory (`rooflineops/nebius_client.py`, `rooflineops/agent.py`)**
   - Dynamically routes SRE synthesis across `https://api.tokenfactory.nebius.com/v1/chat/completions` (controlled via `NEBIUS_API_KEY`, zero hardcoded secrets, deterministic physics fallback offline):
     - **`NANO`** (`nvidia/nemotron-3-nano-30b-a3b`): Clean node verification (`82%` token cost savings vs Ultra-always).
     - **`SUPER`** (`nvidia/nemotron-3-super-120b-a12b`): Single-node straggler, throttle, or VRAM RCA (`54%` token cost savings).
     - **`ULTRA`** (`nvidia/Nemotron-3-Ultra-550B`): Escalated exclusively on `FATAL_RMA` (Xid 48/64/79/95/149) or multi-node blast-radius quarantine (`>8 GPUs`).
   - Displays a live 5-step tool latency trace (`hgx_gate` → `roofline_math` → `nemotron_router` → `token_factory` → `physics_receipt`) with an **Independent SHA-256 Physics Verification Receipt (`VERIFIED_DEPLOY` / `REFUSE_DEPLOY`)** and 1-click **Closed-Loop Drain & Replacement Verification** proving Goodput recovery (`77.1% → 100.0%`, `+$1,231/day`).
3. **Real `dmesg` NVRM Xid Decoder, `nvidia-smi -q -x` XML Parser & `nccl-tests` `busbw` Auditor (`rooflineops/xid_parser.py`)**
   - Decodes Hopper/Blackwell kernel Xid logs (`Xid 13..149`), raw `nvidia-smi -q -x` XML dumps, and `all_reduce_perf` `busbw` tables against NVLink 4.0/5.0 line-rate ceilings.
   - Generates production **Slurm DRAIN**, **Kubernetes cordon/taint**, **DCGM/InfiniBand**, **Prometheus `DCGM_FI_DEV_*` Alerting YAML**, **`slurm-gpu-gate-prolog.sh`**, and **Kubernetes Node Problem Detector (NPD) JSON** runbooks.
4. **Log-Log Roofline Batch Sweep (`B=1..128`), `TTFT / TPOT` SLO & Nebius NVIDIA Fleet Pareto Matrix (`rooflineops/roofline.py`)**
   - Verified official NVIDIA specs across `12` architectures (`B200 SXM` through `RTX 4060 Ti`).
   - Plots a dynamic CSS-token **Tufte Log-Log SVG Roofline** with connected **Batch-Sweep Trajectory (`B=1..128`) & Optimal SLO Batch `B*`**, exact VRAM partition, interactive `TTFT (ms)` / `TPOT (ms/tok)` SLO check, **Cluster Goodput %**, **64-GPU Blast Radius (`$/day`)**, and a **5-Tier Nebius NVIDIA Fleet Right-Sizing Table** (`8x B200`, `8x H200`, `4x H200`, `8x H100`, `8x L40S`) flagging the `PARETO OPTIMAL` configuration.
5. **6-Tool JSON-RPC 2.0 `stdio` MCP Server (`rooflineops/mcp_server.py`) & Dual-Skin Web Instrument**
   - Exposes `audit_gpu_node`, `parse_xid_dmesg`, `parse_nvidia_smi_xml`, `parse_nccl_busbw`, `simulate_llm_roofline`, and `diagnose_cluster` over `stdio` MCP.
   - Ships with **01 `ATELIER SILICON`** default, live **03 `SUB-ZERO PRECISION`** cockpit toggle, **Dark/Light OKLCH polarity**, and **`⌘K` / `Ctrl+K`** SRE Command Palette.

---

## Quick Start

```bash
# 1. Run unit, Nemotron 3 router, Recovery Receipt, Batch Sweep, Fleet Pareto, Xid/XML/NCCL, MCP 6-tool & HTTP E2E tests (10/10 tests)
python -m unittest discover -s tests -v

# 2. Optional: enable live 3-tier NVIDIA Nemotron 3 reasoning on Nebius Token Factory
export NEBIUS_API_KEY="your_nebius_token_factory_key"

# 3. Launch the ROOFLINEOPS Web Instrument
python -m rooflineops.server --host 127.0.0.1 --port 8788 --open

# 4. Or run as a 6-tool stdio MCP server
python -m rooflineops.mcp_server
```

---

## Verification

Verified locally on Python 3.12 (`python -m unittest discover -s tests -v`):
- **`10/10` tests passing (0 warnings)**: Healthy HGX H200 gate (`100.0%` Goodput, `$0/day`, `NANO -82%`), GPU 5 thermal straggler (`SUPER -54%`, `z > 2σ`, `Latency SLO PASS`), `dmesg` Xid 79 `FATAL_RMA` (`ULTRA` escalation, `0.0%` Goodput), `nvidia-smi -q -x` XML parser, `nccl-tests` `busbw` auditor + Prometheus YAML + Slurm Prolog + K8s NPD JSON, SHA-256 verification receipt + closed-loop recovery + `B=1..128` batch sweep + 5-tier Nebius NVIDIA Pareto fleet matrix, `cgroup` OOM trap + KV remediation, 6-tool MCP JSON-RPC, and HTTP E2E.
- **Browser QA**: Verified at `1440×900` and `1280×900` across `01 ATELIER SILICON` & `03 SUB-ZERO PRECISION` skins, Dark & Light polarities, GPU 5 → NCCL cross-tab jump, Prometheus YAML tab, and `⌘K` Command Palette with `0` console errors and `0` horizontal overflow.

## License

MIT License — see [LICENSE](LICENSE).
