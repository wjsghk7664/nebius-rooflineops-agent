[English](README.md) | [한국어](README.ko.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# ROOFLINEOPS v4

**自律型 NVIDIA HGX 8-GPU ハードウェアゲート・ストラグラーレーダー・Goodput／フリート影響半径エンジン・SHA-256 閉ループ復旧検証・バッチスイープ物理ルーフライン & Nebius Token Factory 3 ティア NVIDIA Nemotron 3 SRE エージェント**

**Nebius AI Builder Hackathon** 出展作品（*メイントラック + Best Use of NVIDIA 特別賞*）。

---

## 解決する課題

大規模オープンウェイト LLM（**NVIDIA Nemotron 3 Nano 30B-A3B**、**Nemotron 3 Super 120B-A12B**、**Nemotron 3 Ultra 550B**）をマルチ GPU クラウドクラスタへ展開する際、最初の 1 トークンを出力する前に 2 つの高コスト障害が発生します：
1. **サイレントハードウェア／ストラグラー障害**：隠れた TDP 電力制限、HGX 8 基中 1 基のサーマルスロットリングが同期 NCCL All-Reduce 全体を遅延させる現象（`>2σ` ストラグラーによる **クラスタ Goodput 20–30%+ 損失**）、NVLink CRC エラー、Hopper/Blackwell NVRM Xid 致命障害（`Xid 63/74/79/119/149`）、PCIe 降格（`Gen5 x16 → Gen3 x4`）、Docker `cgroup` メモリ罠（`Exit 137`）。
2. **VRAM・レイテンシ SLO・帯域サイジング誤差**：32K–128K コンテキストでの GQA KV キャッシュ膨張を見誤ったり、実メモリ帯域（`GB/s`）・対話 `TTFT / TPOT` SLO・`1M 出力トークン単価（$）` ではなく理論ピーク TFLOPS でクラスタを過大確保する問題。

**ROOFLINEOPS v4** は 5 秒 NVIDIA HGX ハードウェアゲートを実行し、サイレントストラグラーとカーネル Xid・NCCL `busbw` 障害を分離、**クラスタ Goodput % と 64-GPU フリート影響半径（`$/day`）**を定量化し、**SHA-256 物理検証レシート**付きで隔離・置換復旧を実証します。**Slurm / Kubernetes / DCGM / Prometheus / Slurm Prolog / K8s NPD** の 6 種自動修復ランブック、**Nebius Token Factory 3 ティア NVIDIA Nemotron 3 ルーター（`Nano` / `Super` / `Ultra`）**、デュアルスキン Web 計器（**ROOFLINE ATELIER — Skin 01 `ATELIER SILICON` + Skin 03 `SUB-ZERO PRECISION`**）、CLI、**6 ツール `stdio` MCP サーバー**を提供します。

---

## 主な機能

1. **5 秒 NVIDIA HGX 8-GPU ハードウェアゲート・クリック検査ベースボード & ストラグラーレーダー（`rooflineops/gpu_gate.py`）**
   - HGX SXM 8 GPU を一括監査（`power.limit`、アイドル電力、SM クロック、スロットルフラグ、PCIe 世代／幅、ECC DBE、NVLink CRC、Linux `cgroup` RAM、ランク別 NCCL ステップ $z$-スコア `>2σ`）。
   - 各 GPU タイルをクリックすると `DCGM_FI_DEV_*` 個別テレメトリ、`dcgmi diag -r 2 -i <idx>` ワンクリックコピー、ストラグラー GPU から **NCCL `busbw` 監査タブ**への直接ジャンプが表示されます。
   - 外部依存ゼロの **CUDA Driver API（`ctypes` → `libcuda.so.1` / `nvcuda.dll`）** pinned `H2D`/`D2H`/`D2D` 計測プローブ + 決定論的**障害注入シナリオ**を内蔵。
2. **Nebius Token Factory 3 ティア NVIDIA Nemotron 3 ルーター（`rooflineops/nebius_client.py`, `rooflineops/agent.py`）**
   - 障害重大度とノード規模に応じ `https://api.tokenfactory.nebius.com/v1/chat/completions` の呼び出しティアを動的選択します（`NEBIUS_API_KEY` 制御、シークレット直書きゼロ、オフライン時は物理エンジンへフォールバック）：
     - **`NANO`**（`nvidia/nemotron-3-nano-30b-a3b`）：正常ノード高速確認（常時 Ultra 比 `82%` コスト削減）。
     - **`SUPER`**（`nvidia/nemotron-3-super-120b-a12b`）：単一ノードのストラグラー・スロットル・VRAM 原因解析（`54%` コスト削減）。
     - **`ULTRA`**（`nvidia/Nemotron-3-Ultra-550B`）：`FATAL_RMA`（Xid 48/64/79/95/149）またはマルチノード（`>8 GPUs`）隔離時のみエスカレーション。
   - 5 段階ツール実行トレース（`hgx_gate` → `roofline_math` → `nemotron_router` → `token_factory` → `physics_receipt`）、**独立 SHA-256 物理検証レシート（`VERIFIED_DEPLOY` / `REFUSE_DEPLOY`）**、ワンクリック**閉ループ隔離・置換復旧検証**（Goodput `77.1% → 100.0%`、`+$1,231/day` 回収）を表示。
3. **実戦 `dmesg` NVRM Xid デコーダー、`nvidia-smi -q -x` XML パーサー & `nccl-tests` `busbw` 監査器（`rooflineops/xid_parser.py`）**
   - Hopper/Blackwell カーネル Xid ログ（`Xid 13..149`）、`nvidia-smi -q -x` XML、`all_reduce_perf` `busbw` 出力を NVLink 4.0/5.0 上限比で自動評価。
   - **Slurm DRAIN**、**Kubernetes cordon/taint**、**DCGM/InfiniBand**、**Prometheus `DCGM_FI_DEV_*` アラート YAML**、**`slurm-gpu-gate-prolog.sh`**、**Kubernetes Node Problem Detector（NPD）JSON** の 6 種ランブックを生成。
4. **両対数ルーフライン バッチスイープ（`B=1..128`）、`TTFT / TPOT` SLO & Nebius NVIDIA フリートパレート比較表（`rooflineops/roofline.py`）**
   - 公式 NVIDIA 仕様 `12` アーキテクチャ（`B200 SXM`〜`RTX 4060 Ti`）対応。
   - CSS トークン連動 **Tufte 両対数 SVG ルーフライン**に **`B=1..128` バッチスイープ軌跡と最適 SLO バッチ `B*`** を描画し、精密 VRAM 内訳、`TTFT/TPOT` SLO、**クラスタ Goodput %**、**64-GPU 影響半径**、**5 構成 Nebius NVIDIA フリート比較表**（`8x B200`, `8x H200`, `4x H200`, `8x H100`, `8x L40S`、`PARETO OPTIMAL` 表示）を出力。
5. **6 ツール JSON-RPC 2.0 `stdio` MCP サーバー（`rooflineops/mcp_server.py`）& デュアルスキン Web 計器**
   - `audit_gpu_node`、`parse_xid_dmesg`、`parse_nvidia_smi_xml`、`parse_nccl_busbw`、`simulate_llm_roofline`、`diagnose_cluster` を `stdio` MCP 公開。
   - デフォルト **01 `ATELIER SILICON`**、ワンクリック **03 `SUB-ZERO PRECISION`** コックピット切替、**Dark/Light OKLCH 極性切替**、**`⌘K` / `Ctrl+K`** SRE コマンドパレット搭載。

---

## クイックスタート

```bash
# 1. ユニット・Nemotron 3 ルーター・復旧検証・バッチスイープ・パレート・Xid/XML/NCCL・MCP 6 ツール・HTTP E2E テスト（10/10 テスト）
python -m unittest discover -s tests -v

# 2. 任意：Nebius Token Factory 上で 3 ティア NVIDIA Nemotron 3 推論を有効化
export NEBIUS_API_KEY="your_nebius_token_factory_key"

# 3. ROOFLINEOPS Web 計器コンソールを起動
python -m rooflineops.server --host 127.0.0.1 --port 8788 --open

# 4. または 6 ツール stdio MCP サーバーとして起動
python -m rooflineops.mcp_server
```

---

## 検証結果

Python 3.12 ローカル環境にて検証済み（`python -m unittest discover -s tests -v`）：
- **`10/10` テスト合格（警告 0 件）**：正常 HGX H200（`100.0%` Goodput・`$0/day`・`NANO -82%`）、GPU 5 熱ストラグラー（`SUPER -54%`・`z > 2σ`・`Latency SLO PASS`）、`dmesg` Xid 79 `FATAL_RMA`（`ULTRA` 昇格・`0.0%` Goodput）、`nvidia-smi -q -x` XML、`nccl-tests` `busbw`＋Prometheus YAML＋Slurm Prolog＋K8s NPD JSON、SHA-256 検証レシート＋閉ループ復旧＋`B=1..128` バッチスイープ＋5 構成 Nebius NVIDIA パレート比較表、`cgroup` OOM＋KV 処方、6 ツール MCP JSON-RPC、HTTP E2E を確認。
- **ブラウザ視覚検証**：`1440×900`・`1280×900` にてデュアルスキン、両極性、GPU 5 → NCCL クロスジャンプ、Prometheus YAML タブ、`⌘K` コマンドパレットすべてコンソールエラー `0 件`・水平オーバーフロー `0 件`を確認。

## ライセンス

MIT License — 詳細は [LICENSE](LICENSE) を参照してください。
