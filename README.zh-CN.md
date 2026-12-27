[English](README.md) | [한국어](README.ko.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# ROOFLINEOPS v4

**自主式 NVIDIA HGX 8-GPU 硬件门禁、慢节点雷达、Goodput 与爆炸半径引擎、SHA-256 闭环恢复校验、批次扫描 Roofline 与基于 Nebius Token Factory 的三层 NVIDIA Nemotron 3 SRE 智能体**

为 **Nebius AI Builder Hackathon** 打造（*主赛道 + Best Use of NVIDIA 特别奖*）。

---

## 要解决的问题

在多 GPU 云集群部署大型开源权重模型（**NVIDIA Nemotron 3 Nano 30B-A3B**、**Nemotron 3 Super 120B-A12B**、**Nemotron 3 Ultra 550B**）时，在输出第一个 Token 前常因两类高成本故障受挫：
1. **静默硬件与慢节点故障**：隐藏 TDP 功耗墙、HGX 8 卡中单卡热降频拖慢全部同步 NCCL All-Reduce（`>2σ` 慢节点白白吞噬 **20–30%+ 集群 Goodput**）、NVLink CRC 错误、Hopper/Blackwell NVRM Xid 故障（`Xid 63/74/79/119/149`）、PCIe 降速（`Gen5 x16 → Gen3 x4`）与 Docker `cgroup` 内存陷阱（`Exit 137`）。
2. **显存、时延 SLO 与带宽选型失误**：低估 32K–128K 长上下文 GQA KV Cache 膨胀，或按理论峰值 TFLOPS 而非物理显存带宽（`GB/s`）、交互式 `TTFT / TPOT` SLO 与 `每百万输出 Token 成本（$）` 评估集群规模。

**ROOFLINEOPS v4** 运行 5 秒 NVIDIA HGX 硬件门禁，定位静默慢节点与内核 Xid／NCCL `busbw` 故障，量化 **集群 Goodput % 与 64-GPU 爆炸半径（`$/day`）**，通过 **SHA-256 物理校验凭证**实证隔离与替换节点恢复效果，输出 **Slurm／Kubernetes／DCGM／Prometheus／Slurm Prolog／K8s NPD** 六类生产级自愈手册，并通过 **Nebius Token Factory 三层 NVIDIA Nemotron 3 路由器（`Nano` / `Super` / `Ultra`）** 综合生成 SRE 报告——支持双皮肤 Web 仪表台（**ROOFLINE ATELIER — 皮肤 01 `ATELIER SILICON` + 皮肤 03 `SUB-ZERO PRECISION`**）、CLI 与 **6 工具 `stdio` MCP 服务器**。

---

## 核心能力

1. **5 秒 NVIDIA HGX 8-GPU 硬件门禁、可点击基板检查器与慢节点雷达（`rooflineops/gpu_gate.py`）**
   - 全面审计 HGX SXM 8 张 GPU（`power.limit`、空闲功耗、SM 频率、热降频标志、PCIe 代数/通道、ECC DBE、NVLink CRC、Linux `cgroup` 内存及每 Rank NCCL 步时 $z$-score `>2σ`）。
   - 点击任意 GPU 卡片即可查看单卡 `DCGM_FI_DEV_*` 遥测、一键复制 `dcgmi diag -r 2 -i <idx>`，慢节点卡片更提供直达 **NCCL `busbw` 互联审计器**的跨标签页深链接。
   - 零依赖 **CUDA Driver API（`ctypes` → `libcuda.so.1` / `nvcuda.dll`）** 锁页 `H2D`/`D2H`/`D2D` 实测探针 + 确定性**故障注入场景**。
2. **Nebius Token Factory 三层 NVIDIA Nemotron 3 智能路由（`rooflineops/nebius_client.py`, `rooflineops/agent.py`）**
   - 依据故障严重度与集群规模在 `https://api.tokenfactory.nebius.com/v1/chat/completions` 上动态路由（通过 `NEBIUS_API_KEY` 启用，零硬编码密钥，离线自动回退至物理引擎）：
     - **`NANO`**（`nvidia/nemotron-3-nano-30b-a3b`）：健康节点快速确认（相比始终调用 Ultra 节省 `82%` Token 成本）。
     - **`SUPER`**（`nvidia/nemotron-3-super-120b-a12b`）：单节点慢节点、降频或显存根因分析（节省 `54%` 成本）。
     - **`ULTRA`**（`nvidia/Nemotron-3-Ultra-550B`）：仅在 `FATAL_RMA`（Xid 48/64/79/95/149）或跨节点（`>8 GPUs`）隔离时升级调用。
   - 实时展示 5 步工具链执行轨迹（`hgx_gate` → `roofline_math` → `nemotron_router` → `token_factory` → `physics_receipt`）、**独立 SHA-256 物理校验凭证（`VERIFIED_DEPLOY` / `REFUSE_DEPLOY`）**，以及一键**闭环隔离与替换节点恢复验证**（实证 Goodput `77.1% → 100.0%`、挽回 `+$1,231/day`）。
3. **真实 `dmesg` NVRM Xid 解码器、`nvidia-smi -q -x` XML 解析器与 `nccl-tests` `busbw` 审计器（`rooflineops/xid_parser.py`）**
   - 解析 Hopper/Blackwell 内核 Xid 日志（`Xid 13..149`）、`nvidia-smi -q -x` XML 导出及 `all_reduce_perf` `busbw` 实测表并对照 NVLink 4.0/5.0 线速上限。
   - 自动生成 **Slurm DRAIN**、**Kubernetes cordon/taint**、**DCGM/InfiniBand**、**Prometheus `DCGM_FI_DEV_*` 告警 YAML**、**`slurm-gpu-gate-prolog.sh`** 及 **Kubernetes Node Problem Detector（NPD）JSON** 六类自愈配置。
4. **双对数 Roofline 批次扫描（`B=1..128`）、`TTFT / TPOT` SLO 与 Nebius NVIDIA 集群帕累托矩阵（`rooflineops/roofline.py`）**
   - 收录 `12` 款官方 NVIDIA 架构规格（`B200 SXM` 至 `RTX 4060 Ti`）。
   - 在跟随 CSS Token 动态换肤的 **Tufte 双对数 SVG Roofline** 上绘制 **`B=1..128` 批次扫描轨迹与最优 SLO 批次 `B*`**，提供精确 VRAM 分区、`TTFT/TPOT` 时延 SLO、**集群 Goodput %**、**64-GPU 爆炸半径**及 **5 档 Nebius NVIDIA 集群选型对比表**（`8x B200`、`8x H200`、`4x H200`、`8x H100`、`8x L40S`，标注 `PARETO OPTIMAL`）。
5. **6 工具 JSON-RPC 2.0 `stdio` MCP 服务器（`rooflineops/mcp_server.py`）与双皮肤 Web 仪表台**
   - 通过 `stdio` MCP 提供 `audit_gpu_node`、`parse_xid_dmesg`、`parse_nvidia_smi_xml`、`parse_nccl_busbw`、`simulate_llm_roofline`、`diagnose_cluster` 六大工具。
   - 默认 **01 `ATELIER SILICON`**，一键切换 **03 `SUB-ZERO PRECISION`** 驾驶舱皮肤、**暗/亮 OKLCH 极性切换**与 **`⌘K` / `Ctrl+K`** SRE 命令面板。

---

## 快速开始

```bash
# 1. 运行单元测试、Nemotron 3 路由、恢复校验、批次扫描、帕累托矩阵、Xid/XML/NCCL、MCP 6 工具与 HTTP E2E 测试（10/10 项测试）
python -m unittest discover -s tests -v

# 2. 可选：启用 Nebius Token Factory 实时三层 NVIDIA Nemotron 3 推理
export NEBIUS_API_KEY="your_nebius_token_factory_key"

# 3. 启动 ROOFLINEOPS Web 仪表台
python -m rooflineops.server --host 127.0.0.1 --port 8788 --open

# 4. 或以 6 工具 stdio MCP 服务器模式运行
python -m rooflineops.mcp_server
```

---

## 验证记录

已在 Python 3.12 本地完成验证（`python -m unittest discover -s tests -v`）：
- **`10/10` 项测试全部通过（0 警告）**：覆盖健康 HGX H200（`100.0%` Goodput、`$0/day`、`NANO -82%`）、GPU 5 热慢节点（`SUPER -54%`、`z > 2σ`、`Latency SLO PASS`）、`dmesg` Xid 79 `FATAL_RMA`（升级 `ULTRA`、`0.0%` Goodput）、`nvidia-smi -q -x` XML、`nccl-tests` `busbw` + Prometheus YAML + Slurm Prolog + K8s NPD JSON、SHA-256 校验凭证与闭环恢复 + `B=1..128` 批次扫描 + 5 档 Nebius NVIDIA 帕累托集群矩阵、`cgroup` OOM 与 KV 修复、6 工具 MCP JSON-RPC 及 HTTP 端到端测试。
- **浏览器视觉质检**：在 `1440×900` 与 `1280×900` 分辨率下验证双皮肤、双极性、GPU 5 跨页跳转 NCCL 审计、Prometheus YAML 标签及 `⌘K` 命令面板，`0` 控制台错误、`0` 水平溢出。

## 许可证

MIT License — 详见 [LICENSE](LICENSE)。
