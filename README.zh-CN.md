[English](README.md) | [한국어](README.ko.md) | 简体中文 | [日本語](README.ja.md)

# ROOFLINEOPS

**基于 Nebius Token Factory 的 5 秒 NVIDIA HGX 硬件准入门控、双对数物理 Roofline 引擎与多轮 Nemotron 3 / 3.5-VL SRE 智能体**  
为 **Nebius AI Builder Hackathon**（*主赛道* + *Best Use of NVIDIA 特别奖*）打造。

- **在线演示（HTTPS）**：https://rooflineops-agent.onrender.com
- **GitHub 仓库**：https://github.com/wjsghk7664/nebius-rooflineops-agent

> 零外部运行时依赖（纯 Python 3.12 标准库）。集成直连 CUDA Driver API（`ctypes`）带宽探测、8-GPU HGX 慢卡雷达、Hopper/Blackwell 内核取证、双对数物理 Roofline 模型、**配备防幻觉物理校验器的真实多轮 `tool_choice: "auto"` NVIDIA Nemotron 3 工具调用循环**、**`nvidia/nemotron-3.5-super-vl-120b-a12b` 多模态截图诊断**以及 **7 工具 `stdio` MCP 服务器**。

---

## 核心能力

- **5 秒 NVIDIA HGX 硬件门控与慢卡雷达（`rooflineops/gpu_gate.py`）**：
  - 实时校验 19 项 `nvidia-smi` 指标（`power.limit` 与 `power.default_limit`、空闲功耗、SM 频率、4 类降频标志与 PCIe 链路代际/通道数）。
  - 通过零依赖 **CUDA Driver API（`ctypes` → `libcuda.so.1` / `nvcuda.dll`）** 执行 `128 MB` 锁页内存 `H2D` / `D2H` / `D2D` 实测微探针，并检测 Linux `cgroup` 内存上限陷阱（`/sys/fs/cgroup/memory.max` vs `/proc/meminfo`）。
  - 基于 8 卡 HGX 基板同侪归一化 NCCL 步长 z-score（`z > 2.0σ`，如 0 Xid 下 GPU5 达到 `84°C`、`1410 MHz`、`184.6 ms`、`+2.47σ`）精准隔离静默慢卡，同时监测 `HBM ECC DBE`、`NVLink CRC` 与 `InfiniBand SymbolErrorCounter`。
  - 量化 **集群有效算力 Goodput %** 与 **64-GPU 作业波及损失（`$/day`）**，签发 **SHA-256 物理校验回执**（`VERIFIED_DEPLOY` / `REFUSE_DEPLOY`），并支持一键 **闭环隔离与替换恢复验证**（Goodput `77.1% → 100.0%`，日挽回 `+$1,231/day`）。
- **三层 NVIDIA Nemotron 3 多轮工具调用与防幻觉校验器（`rooflineops/nebius_client.py`, `agent.py`）**：
  - 在 Nebius Token Factory（`https://api.tokenfactory.nebius.com/v1`）上按故障级别路由至三档 NVIDIA Nemotron 3 模型：
    - `NANO`（`nvidia/nemotron-3-nano-30b-a3b`，较 Ultra 节省 `82%` Token 成本）：健康节点快速确认
    - `SUPER`（`nvidia/nemotron-3-super-120b-a12b`，节省 `54%`）：单节点慢卡/降频/显存根因分析
    - `ULTRA`（`nvidia/Nemotron-3-Ultra-550B`）：`FATAL_RMA` 与多节点集群级隔离综合研判
  - 面向 5 项确定性 SRE 工具（`audit_gpu_node`、`simulate_llm_roofline`、`simulate_batch_sweep`、`compare_nebius_nvidia_fleet`、`generate_quarantine_runbook`）运行真实的 **多轮 `tool_choice: "auto"` 函数调用循环**。
  - 独立的 **数值落地物理校验器**（`verify_numeric_grounding`）将输出中的 `tok/s` 声明与实测 Roofline 上下界比对，若发现编造数值则自动触发纠正轮次。
- **多模态监控截图诊断（`nvidia/nemotron-3.5-super-vl-120b-a12b`）**：
  - 支持拖拽、文件上传或 `Ctrl+V` 粘贴 Grafana / DCGM / `nvidia-smi` / Slurm 的 PNG/JPEG/WEBP 截图（`POST /api/analyze/vision`）。
  - 调用 `nvidia/nemotron-3.5-super-vl-120b-a12b` 识别画面中的 GPU 异常指标，直接联动 HGX 门控场景并生成 Slurm/Kubernetes 隔离手册（未配置 `NEBIUS_API_KEY` 时运行本地 PNG 元数据预检）。
- **双对数物理 Roofline、批大小扫描（`B=1..128`）与 Nebius 机群帕累托矩阵（`rooflineops/roofline.py`）**：
  - 内置 **12 款 NVIDIA GPU**（`B200 SXM`..`RTX 4060 Ti`）与 **7 款开源权重 LLM 预设**（含 `Nemotron-3-Super-120B (12B Active MoE)` 与 `Nemotron-3-Ultra-550B`）官方物理参数。
  - 绘制内联 SVG 双对数 Roofline 图（`FLOP/B` vs `TFLOPS`），扫描 `B=1..128` 定位满足交互式 `TTFT / TPOT` SLO 的最优并发 `B*`，并对比 5 档 Nebius AI Cloud NVIDIA 机群（`8x B200`..`8x L40S`）的帕累托最优 `$/1M` 输出 Token 成本。
- **内核取证、6 合 1 生产运维手册与 7 工具 MCP 服务器（`xid_parser.py`, `mcp_server.py`）**：
  - 解码 **17 条 Hopper/Blackwell `dmesg` NVRM Xid 规则**（`13`–`149`），解析 `nvidia-smi -q -x` XML 导出，并对照 NVLink 4.0/5.0 线速审计 `nccl-tests` `busbw`。
  - 一键生成 **Slurm**、**Kubernetes**、**DCGM / IB**、**Prometheus DCGM YAML**、**Slurm Prolog** 与 **K8s Node Problem Detector JSON** 生产脚本。
  - 通过 `stdio` 暴露 **7 项 JSON-RPC 2.0 MCP 工具**：`audit_gpu_node`、`parse_xid_dmesg`、`parse_nvidia_smi_xml`、`parse_nccl_busbw`、`simulate_llm_roofline`、`analyze_dashboard_screenshot`、`diagnose_cluster`。

---

## 目录结构

```text
nebius-rooflineops-agent/
├── rooflineops/
│   ├── gpu_gate.py          # 19 项 nvidia-smi 门控、ctypes CUDA 探针、cgroup、HGX 雷达
│   ├── roofline.py          # 12 GPU 物理 Roofline、显存预算、B=1..128 扫描、Nebius 帕累托
│   ├── xid_parser.py        # 17 条 Xid 解码、XML 解析、NCCL busbw、6 合 1 运维手册
│   ├── nebius_client.py     # 多层 Nemotron 3 工具循环、物理校验器与 Nemotron-3.5-VL
│   ├── agent.py             # 5 阶段自主 SRE 流水线、SHA-256 回执与闭环恢复验证
│   ├── mcp_server.py        # 7 工具 JSON-RPC 2.0 MCP 服务器（stdio）
│   ├── server.py            # 零依赖 ThreadingHTTPServer REST 与 Web 控制台
│   └── static/              # 双主题（Instrument / Cockpit）、深浅模式、⌘K SRE 工作台
├── tests/test_rooflineops.py # 12 项单元、多轮工具/校验器、VL、MCP 与 HTTP E2E 测试
├── Dockerfile
├── render.yaml
└── pyproject.toml
```

---

## 快速启动

```bash
# 1. 运行全部 12 项单元、取证、多轮 Nemotron 工具/校验器、VL、MCP 与 HTTP 端到端测试
python -m unittest discover -s tests -v

# 2. （可选）配置 Nebius Token Factory 密钥以启用实时 NVIDIA Nemotron 3 与 3.5-VL
export NEBIUS_API_KEY="your_nebius_token_factory_key"
export NEBIUS_BASE_URL="https://api.tokenfactory.nebius.com/v1"

# 3. 启动 Web 控制台（打开 http://127.0.0.1:8788）
python -m rooflineops.server --host 127.0.0.1 --port 8788 --open

# 4. 启动 7 工具 stdio JSON-RPC MCP 服务器
python -m rooflineops.mcp_server
```

### Docker / 云端部署

```bash
docker build -t rooflineops .
docker run -p 8788:8788 -e PORT=8788 -e NEBIUS_API_KEY="$NEBIUS_API_KEY" rooflineops
```

也可直接通过内置 [`render.yaml`](render.yaml) 一键部署（健康检查端点：`GET /api/health`）。

---

## 验证结果

- `python -m unittest discover -s tests -v`：**`12/12` PASS**（健康 8× H200 HGX 门控、GPU5 `+2.47σ` 静默慢卡隔离、Xid 63/74/79 `FATAL_RMA` 解码、`nvidia-smi` XML 审计、Docker `cgroup` OOM 治理、多轮 `tool_choice: "auto"` Nemotron 工具执行与防幻觉校验器纠错验证、`nvidia/nemotron-3.5-super-vl-120b-a12b` 截图诊断、7 工具 MCP JSON-RPC、闭环恢复回执、批大小最优 `B*`、5 档 Nebius 帕累托矩阵及实时 HTTP E2E）。

## 许可证

MIT License — 详见 [`LICENSE`](LICENSE)。
