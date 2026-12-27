[English](README.md) | [한국어](README.ko.md) | [简体中文](README.zh-CN.md) | 日本語

# ROOFLINEOPS

**Nebius Token Factory 連携 5秒 NVIDIA HGX ハードウェアゲート、両対数物理ルーフライン & マルチターン Nemotron 3 / 3.5-VL SRE エージェント**  
**Nebius AI Builder Hackathon**（*メイントラック* + *Best Use of NVIDIA 特別賞*）向けプロダクトです。

- **ライブデモ（HTTPS）**: https://rooflineops-agent.onrender.com
- **GitHub リポジトリ**: https://github.com/wjsghk7664/nebius-rooflineops-agent

> 外部ランタイム依存ゼロ（純粋な Python 3.12 標準ライブラリ）。CUDA Driver API（`ctypes`）帯域マイクロプローブ、8-GPU HGX ストラグラーレーダー、Hopper/Blackwell カーネルフォレンジクス、両対数物理ルーフライン、**ハルシネーション検出物理クリティック付きマルチターン `tool_choice: "auto"` NVIDIA Nemotron 3 ツール実行ループ**、**`nvidia/nemotron-3.5-super-vl-120b-a12b` マルチモーダル画面診断**、**7 ツール `stdio` MCP サーバ**を統合しています。

---

## 主な機能

- **5秒 NVIDIA HGX ハードウェアゲート & ストラグラーレーダー（`rooflineops/gpu_gate.py`）**:
  - 19 項目のリアルタイム `nvidia-smi` テレメトリ（`power.limit` 対 `power.default_limit`、アイドル電力、SM クロック、4 種のスロットル要因、PCIe 世代/レーン数）を監査。
  - 依存ゼロの **CUDA Driver API（`ctypes` → `libcuda.so.1` / `nvcuda.dll`）** ピン留め `128 MB` `H2D` / `D2H` / `D2D` 計測と、Linux `cgroup` メモリ上限トラップ（`/sys/fs/cgroup/memory.max` 対 `/proc/meminfo`）を検出。
  - 8-GPU HGX ベースボード上でピア正規化 NCCL ステップ時間 z スコア（`z > 2.0σ`、例: Xid 0 件のまま GPU5 が `84°C`、`1410 MHz`、`184.6 ms`、`+2.47σ`）によりサイレントストラグラーを特定し、`HBM ECC DBE`・`NVLink CRC`・`InfiniBand SymbolErrorCounter` を同時監視。
  - **クラスタ Goodput %** と **64-GPU ジョブ影響半径（`$/day`）** を算出し、**SHA-256 物理検証レシート**（`VERIFIED_DEPLOY` / `REFUSE_DEPLOY`）発行とワンクリック **閉ループ隔離・置換復旧検証**（Goodput `77.1% → 100.0%`、`+$1,231/day` 回復）を実証。
- **3 ティア NVIDIA Nemotron 3 マルチターンツール実行 & 物理グラウンディングクリティック（`rooflineops/nebius_client.py`, `agent.py`）**:
  - Nebius Token Factory（`https://api.tokenfactory.nebius.com/v1`）上で障害深刻度に応じ **3 ティアの NVIDIA Nemotron 3** へ自動ルーティング：
    - `NANO`（`nvidia/nemotron-3-nano-30b-a3b`、Ultra 比コスト `-82%`）：正常ゲート迅速確認
    - `SUPER`（`nvidia/nemotron-3-super-120b-a12b`、`-54%`）：単一ノード ストラグラー/スロットル/VRAM 原因解析
    - `ULTRA`（`nvidia/Nemotron-3-Ultra-550B`）：`FATAL_RMA`・マルチノード影響隔離の高度合成
  - 5 種の決定論的 SRE ツール（`audit_gpu_node`, `simulate_llm_roofline`, `simulate_batch_sweep`, `compare_nebius_nvidia_fleet`, `generate_quarantine_runbook`）に対し、本格的な **マルチターン `tool_choice: "auto"` 関数呼出ループ**を実行。
  - 独立した **数値グラウンディングクリティック**（`verify_numeric_grounding`）が回答中の `tok/s` 記述を実測ルーフライン範囲と照合し、根拠のない数値があれば自動で再生成ターンを要求。
- **マルチモーダル視覚診断（`nvidia/nemotron-3.5-super-vl-120b-a12b`）**:
  - Grafana / DCGM / `nvidia-smi` / Slurm の PNG/JPEG/WEBP スクリーンショットをドラッグ＆ドロップ・ファイル選択・`Ctrl+V` 貼付で受付（`POST /api/analyze/vision`）。
  - `nvidia/nemotron-3.5-super-vl-120b-a12b` で GPU 異常を抽出し、HGX ゲートシナリオおよび Slurm/Kubernetes 隔離ランブックへ直接連携（`NEBIUS_API_KEY` 未設定時はローカル PNG ヘッダ事前検証を実施）。
- **両対数物理ルーフライン、バッチスイープ（`B=1..128`）& Nebius フリートパレート表（`rooflineops/roofline.py`）**:
  - **12 種の NVIDIA GPU**（`B200 SXM`..`RTX 4060 Ti`）と **7 種のオープンウェイト LLM プリセット**（`Nemotron-3-Super-120B (12B Active MoE)`・`Nemotron-3-Ultra-550B` 含む）の公式仕様をモデル化。
  - インライン SVG 両対数ルーフライン図（`FLOP/B` 対 `TFLOPS`）、`TTFT / TPOT` SLO を満たす最適同時実行バッチ `B*` 探索、Nebius AI Cloud 5 ティア（`8x B200`..`8x L40S`）の `$/1M` 出力トークン最適パレート比較表を提供。
- **カーネルフォレンジクス、6 種本番ランブック & 7 ツール MCP サーバ（`xid_parser.py`, `mcp_server.py`）**:
  - **17 種の Hopper/Blackwell `dmesg` NVRM Xid コード**（`13`–`149`）、`nvidia-smi -q -x` XML、`nccl-tests` `all_reduce_perf` `busbw` を自動解析。
  - **Slurm**、**Kubernetes**、**DCGM / IB**、**Prometheus DCGM YAML**、**Slurm Prolog**、**K8s Node Problem Detector JSON** の 6 種ランブックを即時出力。
  - `stdio` 経由で **7 種の JSON-RPC 2.0 MCP ツール**（`audit_gpu_node`, `parse_xid_dmesg`, `parse_nvidia_smi_xml`, `parse_nccl_busbw`, `simulate_llm_roofline`, `analyze_dashboard_screenshot`, `diagnose_cluster`）を公開。

---

## ディレクトリ構成

```text
nebius-rooflineops-agent/
├── rooflineops/
│   ├── gpu_gate.py          # 19項目 nvidia-smi ゲート・ctypes CUDA プローブ・cgroup・HGX レーダー
│   ├── roofline.py          # 12 GPU 物理ルーフライン・VRAM 予算・B=1..128 スイープ・Nebius パレート
│   ├── xid_parser.py        # 17 Xid デコーダ・XML 解析・NCCL busbw・6 種ランブック
│   ├── nebius_client.py     # 3 ティア Nemotron 3 ツールループ・物理クリティック & Nemotron-3.5-VL
│   ├── agent.py             # 5 段階自律 SRE パイプライン・SHA-256 レシート・復旧検証
│   ├── mcp_server.py        # 7 ツール JSON-RPC 2.0 MCP サーバ（stdio）
│   ├── server.py            # 依存ゼロ ThreadingHTTPServer REST・Web コンソール
│   └── static/              # デュアルテーマ（Instrument / Cockpit）・明暗切替・⌘K SRE 画面
├── tests/test_rooflineops.py # 単体・マルチターンツール/クリティック・VL・MCP・HTTP テスト 12 件
├── Dockerfile
├── render.yaml
└── pyproject.toml
```

---

## クイックスタート

```bash
# 1. 全 12 件の単体・フォレンジクス・マルチターンツール/クリティック・VL・MCP・HTTP テストを実行
python -m unittest discover -s tests -v

# 2. （任意）Nebius Token Factory キーを設定してライブ NVIDIA Nemotron 3 & 3.5-VL を有効化
export NEBIUS_API_KEY="your_nebius_token_factory_key"
export NEBIUS_BASE_URL="https://api.tokenfactory.nebius.com/v1"

# 3. Web コンソールを起動（http://127.0.0.1:8788）
python -m rooflineops.server --host 127.0.0.1 --port 8788 --open

# 4. 7 ツール stdio JSON-RPC MCP サーバを起動
python -m rooflineops.mcp_server
```

### Docker / クラウドデプロイ

```bash
docker build -t rooflineops .
docker run -p 8788:8788 -e PORT=8788 -e NEBIUS_API_KEY="$NEBIUS_API_KEY" rooflineops
```

同梱の [`render.yaml`](render.yaml) によりワンクリック公開可能です（ヘルスチェック: `GET /api/health`）。

---

## 検証結果

- `python -m unittest discover -s tests -v`: **`12/12` PASS**（正常 8× H200 HGX ゲート、GPU5 `+2.47σ` サイレントストラグラー分離、Xid 63/74/79 `FATAL_RMA` デコード、`nvidia-smi` XML 監査、Docker `cgroup` OOM 是正、マルチターン `tool_choice: "auto"` Nemotron ツール呼出とハルシネーションクリティック再生成検証、`nvidia/nemotron-3.5-super-vl-120b-a12b` 画面診断、7 ツール MCP JSON-RPC、閉ループ復旧レシート、バッチスイープ `B*`、5 ティア Nebius パレート表、HTTP E2E）。

## ライセンス

MIT License — [`LICENSE`](LICENSE) を参照。
