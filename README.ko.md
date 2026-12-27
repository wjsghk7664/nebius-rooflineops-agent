[English](README.md) | 한국어 | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

# ROOFLINEOPS

**Nebius Token Factory 기반 5초 NVIDIA HGX 하드웨어 게이트, Log-Log 물리 루프라인 엔진 & 멀티턴 Nemotron 3 / 3.5-VL SRE 에이전트**  
**Nebius AI Builder Hackathon** (*메인 트랙* + *Best Use of NVIDIA 특별상*) 출품작입니다.

- **라이브 데모 (HTTPS)**: https://rooflineops-agent.onrender.com
- **GitHub 저장소**: https://github.com/wjsghk7664/nebius-rooflineops-agent

> 외부 런타임 패키지 의존성 0개(순수 Python 3.12 표준 라이브러리). CUDA Driver API(`ctypes`) 실측 대역폭 프로브, 8-GPU HGX 스트래글러 레이더, Hopper/Blackwell 커널 포렌식, Log-Log 물리 루프라인 모델, **할루시네이션 차단 물리 크리틱을 결합한 멀티턴 `tool_choice: "auto"` NVIDIA Nemotron 3 툴 콜링 루프**, **`nvidia/nemotron-3.5-super-vl-120b-a12b` 멀티모달 스크린샷 진단**, 그리고 **7개 도구 `stdio` MCP 서버**를 하나로 통합했습니다.

---

## 핵심 기능

- **5초 NVIDIA HGX 하드웨어 게이트 & 스트래글러 레이더 (`rooflineops/gpu_gate.py`)**:
  - 19개 실시간 `nvidia-smi` 필드(`power.limit` 대 `power.default_limit`, 유휴 전력, SM 클럭, 4종 스로틀 플래그, PCIe 세대/레인)를 즉시 점검합니다.
  - 무의존성 **CUDA Driver API (`ctypes` → `libcuda.so.1` / `nvcuda.dll`)** `128 MB` 고정 메모리 `H2D` / `D2H` / `D2D` 프로브와 Linux `cgroup` 메모리 제한(`/sys/fs/cgroup/memory.max` 대 `/proc/meminfo`) 함정을 탐지합니다.
  - 8-GPU HGX 베이스보드에서 동료 GPU 대비 NCCL 스텝 시간 z-점수(`z > 2.0σ`, 예: Xid 0건 상태에서 GPU5 `84°C`, `1410 MHz`, `184.6 ms`, `+2.47σ`)로 사일런트 스트래글러를 격리하며 `HBM ECC DBE`, `NVLink CRC`, `InfiniBand SymbolErrorCounter`를 동시 감시합니다.
  - **클러스터 Goodput %** 및 **64-GPU 잡 피해 반경(`$/day`)**을 정량화하고, **SHA-256 물리 검증 영수증**(`VERIFIED_DEPLOY` / `REFUSE_DEPLOY`)과 원클릭 **폐루프 격리·교체 복구 검증**(`77.1% → 100.0%` Goodput, `+$1,231/day` 회수)을 제공합니다.
- **3티어 NVIDIA Nemotron 3 멀티턴 툴 콜링 & 할루시네이션 물리 크리틱 (`rooflineops/nebius_client.py`, `agent.py`)**:
  - Nebius Token Factory(`https://api.tokenfactory.nebius.com/v1`)에서 장애 심각도에 따라 **3단계 NVIDIA Nemotron 3 티어**로 자동 라우팅합니다:
    - `NANO` (`nvidia/nemotron-3-nano-30b-a3b`, Ultra 대비 토큰 비용 `-82%`): 정상 게이트 신속 확인
    - `SUPER` (`nvidia/nemotron-3-super-120b-a12b`, `-54%`): 단일 노드 스트래글러/스로틀/VRAM 원인 분석
    - `ULTRA` (`nvidia/Nemotron-3-Ultra-550B`): `FATAL_RMA` 및 다중 노드 대규모 격리 합성
  - 5종 결정론적 SRE 도구(`audit_gpu_node`, `simulate_llm_roofline`, `simulate_batch_sweep`, `compare_nebius_nvidia_fleet`, `generate_quarantine_runbook`)에 대해 실제 **멀티턴 `tool_choice: "auto"` 함수 호출 루프**를 실행합니다.
  - **독립 수치 근거 크리틱**(`verify_numeric_grounding`)이 보고서 내 `tok/s` 수치를 실측 루프라인 범위와 대조해 미검증 수치가 감지되면 즉시 교정 턴을 재요청합니다.
- **멀티모달 시각 진단 (`nvidia/nemotron-3.5-super-vl-120b-a12b`)**:
  - Grafana·DCGM·`nvidia-smi`·Slurm PNG/JPEG/WEBP 스크린샷을 드래그 앤 드롭, 파일 업로드 또는 `Ctrl+V` 붙여넣기(`POST /api/analyze/vision`)로 입력받습니다.
  - `nvidia/nemotron-3.5-super-vl-120b-a12b`로 이상 징후를 추출해 HGX 게이트 시나리오 및 Slurm/Kubernetes 격리 런북으로 즉시 연결합니다(`NEBIUS_API_KEY` 미설정 시 로컬 PNG 헤더 사전 검증 모드 동작).
- **Log-Log 물리 루프라인, 배치 스윕(`B=1..128`) & Nebius 플릿 파레토 매트릭스 (`rooflineops/roofline.py`)**:
  - **12종 NVIDIA GPU**(`B200 SXM`..`RTX 4060 Ti`)와 **7종 오픈웨이트 LLM 프리셋**(`Nemotron-3-Super-120B (12B Active MoE)`, `Nemotron-3-Ultra-550B` 포함)의 공식 스펙을 모델링합니다.
  - 인라인 SVG Log-Log 루프라인 차트(`FLOP/B` 대 `TFLOPS`), SLO 충족 최대 처리량 최적 배치 `B*` 스윕, `TTFT / TPOT` 인터랙티브 SLO 판정, 5티어 Nebius NVIDIA GPU(`8x B200`..`8x L40S`) `$/1M` 출력 토큰 파레토 비교표를 제공합니다.
- **커널 포렌식, 6종 프로덕션 런북 & 7도구 MCP 서버 (`xid_parser.py`, `mcp_server.py`)**:
  - **17종 Hopper/Blackwell `dmesg` NVRM Xid 코드**(`13`–`149`), `nvidia-smi -q -x` XML 덤프, `nccl-tests` `all_reduce_perf` `busbw` 효율을 자동 분석합니다.
  - **Slurm**, **Kubernetes**, **DCGM / IB**, **Prometheus DCGM YAML**, **Slurm Prolog**, **K8s Node Problem Detector JSON** 6종 런북을 즉시 생성합니다.
  - `stdio` 기반 **7종 JSON-RPC 2.0 MCP 도구**(`audit_gpu_node`, `parse_xid_dmesg`, `parse_nvidia_smi_xml`, `parse_nccl_busbw`, `simulate_llm_roofline`, `analyze_dashboard_screenshot`, `diagnose_cluster`)를 노출합니다.

---

## 프로젝트 구조

```text
nebius-rooflineops-agent/
├── rooflineops/
│   ├── gpu_gate.py          # 19필드 nvidia-smi 게이트, ctypes CUDA 프로브, cgroup, HGX 레이더
│   ├── roofline.py          # 12 GPU 물리 루프라인, VRAM 예산, B=1..128 스윕, Nebius 파레토
│   ├── xid_parser.py        # 17종 Xid 디코더, nvidia-smi XML 파서, NCCL busbw, 6종 런북
│   ├── nebius_client.py     # 멀티티어 Nemotron 3 툴 루프, 물리 크리틱 & Nemotron-3.5-VL
│   ├── agent.py             # 5단계 자율 SRE 파이프라인, SHA-256 영수증 & 폐루프 복구 검증
│   ├── mcp_server.py        # 7도구 JSON-RPC 2.0 MCP 서버 (stdio)
│   ├── server.py            # 무의존성 ThreadingHTTPServer REST 및 웹 콘솔
│   └── static/              # 듀얼 테마(Instrument / Cockpit), 다크/라이트, ⌘K SRE 워크벤치
├── tests/test_rooflineops.py # 단위·멀티턴 툴/크리틱·VL·MCP·HTTP E2E 테스트 12종
├── Dockerfile
├── render.yaml
└── pyproject.toml
```

---

## 빠른 실행

```bash
# 1. 12종 단위·포렌식·멀티턴 Nemotron 툴/크리틱·VL·MCP·HTTP E2E 테스트 실행
python -m unittest discover -s tests -v

# 2. (선택) Nebius Token Factory 키 설정 시 실시간 NVIDIA Nemotron 3 & 3.5-VL 활성화
export NEBIUS_API_KEY="your_nebius_token_factory_key"
export NEBIUS_BASE_URL="https://api.tokenfactory.nebius.com/v1"

# 3. 웹 콘솔 실행 (http://127.0.0.1:8788)
python -m rooflineops.server --host 127.0.0.1 --port 8788 --open

# 4. 7도구 JSON-RPC MCP 서버(stdio) 실행
python -m rooflineops.mcp_server
```

### Docker / 클라우드 배포

```bash
docker build -t rooflineops .
docker run -p 8788:8788 -e PORT=8788 -e NEBIUS_API_KEY="$NEBIUS_API_KEY" rooflineops
```

포함된 [`render.yaml`](render.yaml) 블루프린트로 원클릭 배포할 수 있습니다(헬스체크: `GET /api/health`).

---

## 검증 결과

- `python -m unittest discover -s tests -v`: **`12/12` PASS** (정상 8× H200 HGX 게이트, GPU5 `+2.47σ` 사일런트 스트래글러 격리, Xid 63/74/79 `FATAL_RMA` 디코딩, `nvidia-smi` XML 감사, Docker `cgroup` OOM 해결, 멀티턴 `tool_choice: "auto"` Nemotron 툴 호출 + 할루시네이션 크리틱 재프롬프트 검증, `nvidia/nemotron-3.5-super-vl-120b-a12b` 스크린샷 진단, 7도구 MCP JSON-RPC, 폐루프 복구 영수증, 배치 스윕 `B*`, 5티어 Nebius 파레토 표, HTTP E2E).

## 라이선스

MIT License — [`LICENSE`](LICENSE) 참고.
