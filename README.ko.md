[English](README.md) | [한국어](README.ko.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# ROOFLINEOPS v4

**자율형 NVIDIA HGX 8-GPU 하드웨어 게이트, 스트래글러 레이더, Goodput·블래스트 반경 엔진, SHA-256 폐루프 복구 검증, 배치 스윕 루프라인 & Nebius Token Factory 3-티어 NVIDIA Nemotron 3 SRE 에이전트**

**Nebius AI Builder Hackathon** 출품작 (*메인 트랙 + Best Use of NVIDIA 특별상*).

---

## 해결하려는 문제

대형 오픈웨이트 LLM(**NVIDIA Nemotron 3 Nano 30B-A3B**, **Nemotron 3 Super 120B-A12B**, **Nemotron 3 Ultra 550B**)을 멀티-GPU 클라우드 클러스터에 배포할 때, 첫 토큰을 서빙하기도 전에 두 가지 막대한 비용 손실이 발생합니다:
1. **사일런트 하드웨어 및 스트래글러 결함**: 숨겨진 TDP 전력 제한, HGX 8장 중 단 1장의 열 스로틀링이 동기식 NCCL All-Reduce 전체를 끌어내리는 현상(`>2σ` 스트래글러로 **클러스터 Goodput 20–30%+ 소실**), NVLink CRC 오류, Hopper/Blackwell NVRM Xid 결함(`Xid 63/74/79/119/149`), PCIe 레인 강등(`Gen5 x16 → Gen3 x4`), Docker `cgroup` 메모리 함정(`Exit 137`).
2. **VRAM·지연 SLO·대역폭 오산정**: 32K–128K 컨텍스트의 GQA KV 캐시 팽창을 과소평가하거나 물리 메모리 대역폭(`GB/s`), 인터랙티브 `TTFT / TPOT` SLO, `1M 출력 토큰당 단가($)` 대신 이론 피크 TFLOPS만 보고 클러스터를 과다 프로비저닝하는 문제.

**ROOFLINEOPS v4**는 5초 NVIDIA HGX 하드웨어 게이트를 실행해 사일런트 스트래글러와 커널 Xid·NCCL `busbw` 결함을 격리하고, **Cluster Goodput % 및 64-GPU 플릿 블래스트 반경(`$/day`)**을 정량화하며, **SHA-256 물리 검증 영수증**으로 격리→교체 복구를 실증합니다. 복사 즉시 배포 가능한 **Slurm / Kubernetes / DCGM / Prometheus / Slurm Prolog / K8s NPD** 자동 치유 런북과 **Nebius Token Factory 3-티어 NVIDIA Nemotron 3 라우터(`Nano` / `Super` / `Ultra`)**, 듀얼 스킨 웹 계측 콘솔(**ROOFLINE ATELIER — 스킨 01 `ATELIER SILICON` + 스킨 03 `SUB-ZERO PRECISION`**), CLI, **6-툴 `stdio` MCP 서버**를 지원합니다.

---

## 핵심 기능

1. **5초 NVIDIA HGX 8-GPU 하드웨어 게이트, 클릭-인스펙트 베이스보드 & 스트래글러 레이더 (`rooflineops/gpu_gate.py`)**
   - HGX SXM 8-GPU 전체 점검(`power.limit`, 유휴 소비전력, SM 클럭, 열 스로틀, PCIe 세대/레인, ECC DBE, NVLink CRC, Linux `cgroup` RAM, 랭크별 NCCL 스텝 $z$-점수 `>2σ`).
   - 개별 GPU 타일 클릭 시 `DCGM_FI_DEV_*` 상세 텔레메트리, `dcgmi diag -r 2 -i <idx>` 원클릭 복사, 스트래글러 GPU에서 **NCCL `busbw` 패브릭 감사기**로 바로 이동하는 크로스-탭 딥링크를 제공합니다.
   - 외부 의존성 없는 **CUDA Driver API (`ctypes` → `libcuda.so.1` / `nvcuda.dll`)** pinned `H2D`/`D2H`/`D2D` 프로브 + 로컬 GPU 없는 심사자용 결정론적 **장애 주입 시나리오** 내장.
2. **Nebius Token Factory 3-티어 NVIDIA Nemotron 3 자율 라우터 (`rooflineops/nebius_client.py`, `rooflineops/agent.py`)**
   - 장애 심각도와 클러스터 규모에 따라 `https://api.tokenfactory.nebius.com/v1/chat/completions` 호출 티어를 동적 분기합니다(`NEBIUS_API_KEY` 환경변수 제어, 시크릿 하드코딩 0건, 오프라인 시 결정론적 물리 엔진 폴백):
     - **`NANO`** (`nvidia/nemotron-3-nano-30b-a3b`): 정상 노드 고속 검증(Ultra 상시 호출 대비 토큰 비용 `82%` 절감).
     - **`SUPER`** (`nvidia/nemotron-3-super-120b-a12b`): 단일 노드 스트래글러·스로틀·VRAM 원인 분석(`54%` 비용 절감).
     - **`ULTRA`** (`nvidia/Nemotron-3-Ultra-550B`): `FATAL_RMA`(Xid 48/64/79/95/149) 또는 멀티노드(`>8 GPUs`) 격리 상황에서만 에스컬레이션.
   - 5단계 실행 트레이스(`hgx_gate` → `roofline_math` → `nemotron_router` → `token_factory` → `physics_receipt`)와 **독립 SHA-256 물리 검증 영수증(`VERIFIED_DEPLOY`/`REFUSE_DEPLOY`)**, 그리고 Goodput 회복(`77.1% → 100.0%`, `+$1,231/day`)을 증명하는 1클릭 **폐루프 격리·복구 시뮬레이터**를 제공합니다.
3. **실전 `dmesg` NVRM Xid 디코더, `nvidia-smi -q -x` XML 파서 & `nccl-tests` `busbw` 감사기 (`rooflineops/xid_parser.py`)**
   - Hopper/Blackwell 커널 Xid 로그(`Xid 13..149`), `nvidia-smi -q -x` XML 덤프, `all_reduce_perf` `busbw` 출력을 NVLink 4.0/5.0 라인레이트 대비로 자동 진단합니다.
   - **Slurm DRAIN**, **Kubernetes cordon/taint**, **DCGM/InfiniBand**, **Prometheus `DCGM_FI_DEV_*` 알람 YAML**, **`slurm-gpu-gate-prolog.sh`**, **Kubernetes Node Problem Detector(NPD) JSON** 6종 프로덕션 런북을 생성합니다.
4. **로그-로그 루프라인 배치 스윕 (`B=1..128`), `TTFT / TPOT` SLO & Nebius NVIDIA 플릿 파레토 비교표 (`rooflineops/roofline.py`)**
   - 공식 NVIDIA 스펙 `12`종 아키텍처(`B200 SXM`~`RTX 4060 Ti`) 탑재.
   - CSS 토큰 연동 **Tufte 로그-로그 SVG 루프라인** 위에 **멀티-배치 스윕 궤적(`B=1..128`)과 최적 SLO 배치 `B*`**를 표시하고, 정밀 VRAM 분할, `TTFT/TPOT` SLO 판정, **Cluster Goodput %**, **64-GPU 블래스트 반경**, **5종 Nebius NVIDIA 플릿 비교표**(`8x B200`, `8x H200`, `4x H200`, `8x H100`, `8x L40S`, `PARETO OPTIMAL` 강조)를 산출합니다.
5. **6-툴 JSON-RPC 2.0 `stdio` MCP 서버 (`rooflineops/mcp_server.py`) & 듀얼 스킨 웹 계측기**
   - `audit_gpu_node`, `parse_xid_dmesg`, `parse_nvidia_smi_xml`, `parse_nccl_busbw`, `simulate_llm_roofline`, `diagnose_cluster` 6개 도구를 `stdio` MCP로 노출합니다.
   - 기본 **01 `ATELIER SILICON`**, 실시간 **03 `SUB-ZERO PRECISION`** 콕핏 스킨 전환, **Dark/Light OKLCH 극성 전환**, **`⌘K` / `Ctrl+K`** SRE 커맨드 팔레트 지원.

---

## 빠른 실행

```bash
# 1. 단위·Nemotron 3 라우터·복구 영수증·배치 스윕·파레토·Xid/XML/NCCL·MCP 6-툴·HTTP E2E 테스트 (10/10 테스트)
python -m unittest discover -s tests -v

# 2. 선택 사항: Nebius Token Factory 실시간 3-티어 NVIDIA Nemotron 3 추론 활성화
export NEBIUS_API_KEY="your_nebius_token_factory_key"

# 3. ROOFLINEOPS 웹 계측 콘솔 실행
python -m rooflineops.server --host 127.0.0.1 --port 8788 --open

# 4. 또는 6-툴 stdio MCP 서버로 실행
python -m rooflineops.mcp_server
```

---

## 검증 결과

Python 3.12 로컬 검증 (`python -m unittest discover -s tests -v`):
- **`10/10` 테스트 통과 (경고 0건)**: 정상 HGX H200(`100.0%` Goodput, `$0/day`, `NANO -82%`), GPU 5 열 스트래글러(`SUPER -54%`, `z > 2σ`, `Latency SLO PASS`), `dmesg` Xid 79 `FATAL_RMA`(`ULTRA` 에스컬레이션, `0.0%` Goodput), `nvidia-smi -q -x` XML 파서, `nccl-tests` `busbw` + Prometheus YAML + Slurm Prolog + K8s NPD JSON, SHA-256 검증 영수증·폐루프 복구·`B=1..128` 배치 스윕·5종 Nebius NVIDIA 파레토 플릿 매트릭스, `cgroup` OOM 함정 + KV 처방, 6-툴 MCP JSON-RPC, HTTP E2E 검증 완료.
- **브라우저 시각 검수**: `1440×900` 및 `1280×900` 해상도에서 `01 ATELIER SILICON`·`03 SUB-ZERO PRECISION`, Dark/Light 양극성, GPU 5 → NCCL 크로스-탭 점프, Prometheus YAML 탭, `⌘K` 커맨드 팔레트 모두 콘솔 오류 `0건`, 가로 오버플로 `0건` 확인.

## 라이선스

MIT License — [LICENSE](LICENSE) 참고.
