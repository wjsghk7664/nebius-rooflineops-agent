let CATALOG = null;
let LAST_TRIAGE = null;
let ACTIVE_RB = "slurm";
let SELECTED_GPU_IDX = 0;
let VL_IMAGE_DATA_URL = "";
let TOAST_TIMER = null;

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $("toastBar");
  el.textContent = msg;
  el.classList.remove("hidden");
  if (TOAST_TIMER) clearTimeout(TOAST_TIMER);
  TOAST_TIMER = setTimeout(() => el.classList.add("hidden"), 2600);
}

async function api(url, method = "GET", body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function switchTab(tabKey) {
  document.querySelectorAll(".nav-tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === tabKey));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabKey}`));
}

function setSkin(sig) {
  document.documentElement.dataset.sig = sig;
  document.querySelectorAll("[data-set-sig]").forEach((btn) => {
    const active = btn.dataset.setSig === sig;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  $("skinSubtitle").textContent =
    sig === "subzero"
      ? "MINERAL COCKPIT · SRE CONSOLE"
      : "NVIDIA HGX SRE INSTRUMENT";
}

function toggleMode() {
  const html = document.documentElement;
  const next = html.dataset.mode === "dark" ? "light" : "dark";
  html.dataset.mode = next;
  $("btnModeToggle").textContent = next.toUpperCase();
}

function renderRooflineSvg(perf, sweep) {
  const W = 560;
  const H = 290;
  const pad = { l: 54, r: 22, t: 22, b: 42 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const minX = 0.5;
  const maxX = 4096;
  const minY = 1;
  const maxY = Math.max(20000, perf.aggregate_tflops * 1.8);

  const sx = (x) => pad.l + (Math.log10(Math.max(minX, Math.min(maxX, x))) - Math.log10(minX)) / (Math.log10(maxX) - Math.log10(minX)) * pw;
  const sy = (y) => pad.t + ph - (Math.log10(Math.max(minY, Math.min(maxY, y))) - Math.log10(minY)) / (Math.log10(maxY) - Math.log10(minY)) * ph;

  const bw = perf.aggregate_bw_gbs;
  const peak = perf.aggregate_tflops;
  const ridge = perf.ridge_point_flop_b;

  const yAtMinX = Math.min(peak, (minX * bw) / 1000.0);
  const pts = [
    [sx(minX), sy(Math.max(minY, yAtMinX))],
    [sx(ridge), sy(peak)],
    [sx(maxX), sy(peak)],
  ].map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");

  const dx = sx(perf.decode_ai_flop_b);
  const dy = sy(Math.max(minY, perf.decode_achieved_tflops));
  const px = sx(perf.prefill_ai_flop_b);
  const py = sy(Math.max(minY, perf.prefill_achieved_tflops));
  const rx = sx(ridge);

  const sweepPts = (sweep?.points || []).filter((pt) => pt.fits_vram);
  const sweepPoly = sweepPts
    .map((pt) => `${sx(pt.decode_ai_flop_b).toFixed(1)},${sy(Math.max(minY, pt.achieved_tflops)).toFixed(1)}`)
    .join(" ");
  const sweepDots = sweepPts
    .map((pt) => {
      const cx = sx(pt.decode_ai_flop_b).toFixed(1);
      const cy = sy(Math.max(minY, pt.achieved_tflops)).toFixed(1);
      const isOpt = sweep?.optimal_batch && sweep.optimal_batch.batch === pt.batch;
      const fill = isOpt ? "var(--ok)" : pt.slo_pass ? "var(--steel)" : "var(--crit)";
      return `<circle cx="${cx}" cy="${cy}" r="${isOpt ? 4.2 : 2.5}" fill="${fill}" opacity="${isOpt ? 1 : 0.8}"><title>Batch B=${pt.batch}: ${pt.decode_tps} tok/s · TPOT ${pt.tpot_ms}ms · $${pt.usd_per_1m_tokens}/1M</title></circle>`;
    })
    .join("");
  const opt = sweep?.optimal_batch;
  const optX = opt ? sx(opt.decode_ai_flop_b) : 0;
  const optY = opt ? sy(Math.max(minY, opt.achieved_tflops)) : 0;
  const optLblX = Math.max(pad.l + 128, optX - 14);
  const optLblY = Math.max(pad.t + 18, optY - 24);
  const optLbl = opt
    ? `<line x1="${optX.toFixed(1)}" y1="${optY.toFixed(1)}" x2="${(optLblX + 2).toFixed(1)}" y2="${(optLblY + 3).toFixed(1)}" stroke="var(--steel)" stroke-width="1" opacity="0.75"/>` +
      `<text x="${optLblX.toFixed(1)}" y="${optLblY.toFixed(1)}" text-anchor="end" fill="var(--steel)" font-size="9.5" font-weight="600" font-family="var(--font-mono)" style="paint-order:stroke;stroke:var(--surface-2);stroke-width:4px;stroke-linejoin:round;">B*=${opt.batch} (${opt.decode_tps} t/s)</text>`
    : "";

  const xTicks = [1, 4, 16, 64, 256, 1024, 4096];
  const yTicks = [10, 100, 1000, 10000];

  const gridLines = [
    ...xTicks.map((t) => `<line x1="${sx(t)}" y1="${pad.t}" x2="${sx(t)}" y2="${pad.t + ph}" stroke="var(--hairline)" stroke-width="1"/><text x="${sx(t)}" y="${H - 18}" fill="var(--ink-3)" font-size="10" text-anchor="middle" font-family="var(--font-mono)">${t}</text>`),
    ...yTicks.filter((t) => t <= maxY).map((t) => `<line x1="${pad.l}" y1="${sy(t)}" x2="${pad.l + pw}" y2="${sy(t)}" stroke="var(--hairline)" stroke-width="1"/><text x="${pad.l - 7}" y="${sy(t) + 3}" fill="var(--ink-3)" font-size="10" text-anchor="end" font-family="var(--font-mono)">${t >= 1000 ? (t / 1000) + "K" : t}</text>`),
  ].join("");

  $("rooflineSvgWrap").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" style="display:block;">
      ${gridLines}
      <line x1="${rx}" y1="${pad.t}" x2="${rx}" y2="${pad.t + ph}" stroke="var(--accent)" stroke-dasharray="4 3" stroke-width="1.2" opacity="0.8"/>
      <text x="${Math.min(W - 98, rx + 5)}" y="${pad.t + 13}" fill="var(--accent)" font-size="10" font-family="var(--font-mono)">Ridge ${ridge} F/B</text>
      <polyline points="${pts}" fill="none" stroke="var(--ink-1)" stroke-width="2.2"/>
      ${sweepPts.length > 1 ? `<polyline points="${sweepPoly}" fill="none" stroke="var(--steel)" stroke-width="1.5" stroke-dasharray="3 2" opacity="0.85"/>` : ""}
      ${sweepDots}
      ${optLbl}
      <circle cx="${dx}" cy="${dy}" r="5.5" fill="var(--accent)" stroke="var(--surface-2)" stroke-width="2"/>
      <text x="${dx + 9}" y="${dy + 13}" fill="var(--accent)" font-size="10" font-weight="600" font-family="var(--font-mono)" style="paint-order:stroke;stroke:var(--surface-2);stroke-width:4px;stroke-linejoin:round;">Active B=${LAST_TRIAGE?.roofline_simulation?.inputs?.batch_size || 4} (${perf.decode_expected_tps} t/s)</text>
      <circle cx="${px}" cy="${py}" r="5.5" fill="var(--ok)" stroke="var(--surface-2)" stroke-width="2"/>
      <text x="${Math.min(px - 8, W - 180)}" y="${Math.max(pad.t + 26, py + 16)}" fill="var(--ok)" font-size="10" font-weight="600" font-family="var(--font-mono)" style="paint-order:stroke;stroke:var(--surface-2);stroke-width:4px;stroke-linejoin:round;">Prefill (${perf.prefill_achieved_tflops} TF)</text>
      <text x="${pad.l + pw / 2}" y="${H - 3}" fill="var(--ink-2)" font-size="10" text-anchor="middle" font-family="var(--font-mono)">Arithmetic Intensity (FLOP / Byte, Log Scale · Batch Sweep B=1..128)</text>
      <text x="14" y="${pad.t + ph / 2}" fill="var(--ink-2)" font-size="10" text-anchor="middle" font-family="var(--font-mono)" transform="rotate(-90 14 ${pad.t + ph / 2})">TFLOPS (Log)</text>
    </svg>
  `;
  $("ridgeTag").textContent = `BW ${bw} GB/s · Peak ${peak} TF · Ridge ${ridge} FLOP/B`;
  $("sweepSummaryTag").textContent = opt
    ? `Current Node Optimal Batch B*=${opt.batch} (${opt.decode_tps} tok/s · TPOT ${opt.tpot_ms}ms · $${opt.usd_per_1m_tokens.toFixed(4)}/1M)`
    : "Current Node Batch Sweep: No batch fits SLO within VRAM";
}

function renderFleetMatrix(rows) {
  const wrap = $("fleetTableWrap");
  if (!rows || !rows.length) {
    wrap.innerHTML = "";
    return;
  }
  const body = rows
    .map(
      (r) => `<tr class="${r.pareto_optimal ? "pareto-row" : ""}">
        <td style="font-family:var(--font-body);font-weight:600;">${r.label}${r.pareto_optimal ? '<span class="pareto-pill">PARETO OPTIMAL</span>' : ""}</td>
        <td class="num" style="color:${r.fits_vram ? "var(--ok)" : "var(--crit)"};">${r.fits_vram ? "+" + r.headroom_gib + " GiB" : "OOM (" + r.headroom_gib + ")"}</td>
        <td class="num">${r.decode_tps} t/s</td>
        <td class="num">${r.ttft_ms}ms / ${r.tpot_ms}ms</td>
        <td class="num" style="color:${r.pareto_optimal ? "var(--accent)" : "var(--ink-1)"};font-weight:600;">$${r.usd_per_1m_tokens.toFixed(4)}</td>
        <td class="num"><button class="btn-sm" data-apply-gpu="${r.gpu_id}" data-apply-n="${r.num_gpus}">Apply</button></td>
      </tr>`
    )
    .join("");
  wrap.innerHTML = `
    <table class="fleet-table">
      <thead>
        <tr>
          <th>NVIDIA FLEET CONFIG (NEBIUS AI CLOUD)</th>
          <th class="num">HBM HEADROOM</th>
          <th class="num">DECODE</th>
          <th class="num">TTFT / TPOT</th>
          <th class="num">$/1M TOKENS</th>
          <th class="num">ACTION</th>
        </tr>
      </thead>
      <tbody>${body}</tbody>
    </table>
  `;
  wrap.querySelectorAll("[data-apply-gpu]").forEach((btn) => {
    btn.onclick = () => {
      $("gpuSel").value = btn.dataset.applyGpu;
      $("numGpus").value = btn.dataset.applyN;
      runTriage();
      showToast(`Applied Nebius fleet config: ${btn.dataset.applyN}x ${btn.dataset.applyGpu}.`);
    };
  });
}

function renderRunbook() {
  if (!LAST_TRIAGE) return;
  const rb = LAST_TRIAGE.hardware_audit.runbook || {};
  $("runbookCode").textContent = rb[ACTIVE_RB] || "";
}

function renderTriage(d) {
  LAST_TRIAGE = d;
  const isPass = d.overall_verdict === "PASS_DEPLOY";
  const hw = d.hardware_audit;
  const rf = d.roofline_simulation;

  $("overallChip").textContent = d.overall_verdict;
  $("overallChip").className = "status-chip " + (isPass ? "pass" : "fail");
  $("verdictStrip").className = "verdict-strip " + (isPass ? "pass" : "fail");
  $("verdictCode").textContent = isPass ? "PASS // DEPLOY" : `BLOCK // ${hw.worst_severity || rf.verdict}`;
  $("verdictHeadline").textContent = `${hw.label} — Hardware: ${hw.verdict} · Workload Roofline: ${rf.verdict}`;
  $("nodeHostTag").textContent = `NODE: ${hw.node_name || "localhost"}`;
  const rc = d.verification_receipt;
  if (rc) {
    $("receiptTag").textContent = `${rc.status} · ${rc.passed_count}/${rc.total_checks} · #${rc.receipt_sha256.slice(0, 8)}`;
    $("receiptTag").style.color = rc.status === "VERIFIED_DEPLOY" ? "var(--ok)" : "var(--crit)";
  }
  $("btnVerifyRecovery").classList.toggle("hidden", isPass);
  $("rackLed").style.background = isPass ? "var(--ok)" : "var(--crit)";

  const v = rf.vram;
  const p = rf.performance;
  $("kVram").textContent = `${v.required_gib} / ${v.total_gib} GiB`;
  $("kDecode").textContent = `${p.decode_expected_tps} / ${p.decode_roofline_tps} t/s`;
  $("kPrefill").textContent = `${p.ttft_ms}ms / ${p.tpot_ms}ms`;
  $("kCost").textContent = `$${p.usd_per_1m_tokens.toFixed(4)}`;

  const gp = d.goodput_impact || { goodput_pct: 100, straggler_tax_pct: 0, node_waste_usd_day: 0, fleet_64gpu_waste_usd_day: 0 };
  const rt = d.routing_decision || { tier: "SUPER", model: d.nebius_inference.model, cost_savings_vs_ultra_pct: 54, reason: "" };
  $("impGoodput").textContent = `${gp.goodput_pct.toFixed(1)}% (${gp.straggler_tax_pct > 0 ? "-" + gp.straggler_tax_pct.toFixed(1) + "% tax" : "0.0% tax"})`;
  $("impGoodput").style.color = gp.goodput_pct < 90 ? "var(--crit)" : "var(--ok)";
  $("impBlast").textContent = gp.fleet_64gpu_waste_usd_day > 0 ? `$${gp.fleet_64gpu_waste_usd_day.toFixed(0)}/day (Node $${gp.node_waste_usd_day.toFixed(0)}/d)` : "$0/day · Zero Drag";
  $("impBlast").style.color = gp.fleet_64gpu_waste_usd_day > 0 ? "var(--accent)" : "var(--ok)";
  $("impTierBadge").textContent = `${rt.tier} · -${rt.cost_savings_vs_ultra_pct}% COST`;
  $("impTierBadge").className = `tier-pill tier-${rt.tier}`;
  $("impModelName").textContent = rt.model;
  $("impRouteReason").textContent = rt.reason;

  const bp = hw.bandwidth_probe;
  $("probeReadout").textContent = bp
    ? `Probe (${bp.method}): H2D ${bp.h2d_gbs} GB/s · D2D ${bp.d2d_gbs} GB/s`
    : "Probe: nvidia-smi live telemetry";

  const gpus = hw.gpus || [];
  const defaultFault = gpus.find((x) => x.is_straggler || x.health === "FAULT");
  SELECTED_GPU_IDX = defaultFault ? defaultFault.index : (gpus[0] ? gpus[0].index : 0);
  renderGpuGrid(gpus);

  const fl = $("faultList");
  fl.innerHTML = "";
  if (hw.disqualifiers.length) {
    hw.disqualifiers.forEach((msg) => {
      const div = document.createElement("div");
      div.className = "fault-item";
      div.textContent = `DISQUALIFIER // ${msg}`;
      fl.appendChild(div);
    });
  } else {
    const div = document.createElement("div");
    div.className = "ok-item";
    div.textContent = "ALL GATES CLEARED // Rated TDP, Full PCIe Lanes, Zero Xid Faults, Zero Stragglers, Zero cgroup Trap.";
    fl.appendChild(div);
  }

  const SHORT_TOOLS = {
    "gpu_gate.hgx_audit": "hgx_gate",
    "roofline.physical_model": "roofline_math",
    "nemotron3.tier_router": "nemotron_router",
    "nebius_token_factory.nemotron3": "token_factory",
    "verifier.physics_receipt": "physics_receipt",
  };
  $("traceList").innerHTML = d.agent_trace
    .map((t) => {
      const badge = t.verdict || (t.mode === "nebius_token_factory_live" ? `LIVE (${t.tool_calls || 0}T)` : "PHYSICS");
      const lat = t.latency_ms !== undefined ? `${t.latency_ms}ms` : "";
      const shortTool = SHORT_TOOLS[t.tool] || t.tool;
      return `<div class="t-row"><span title="${t.tool}">${t.step}. ${shortTool}</span><strong>${badge}${lat ? " · " + lat : ""}</strong></div>`;
    })
    .join("");
  const criticTag = d.nebius_inference.critic_status ? ` · ${d.nebius_inference.critic_status}` : "";
  $("nemotronMode").textContent = `${d.nebius_inference.mode} · ${d.nebius_inference.model}${criticTag}`;
  $("sreReport").textContent = d.sre_report_markdown;
  renderRunbook();

  renderRooflineSvg(p, d.batch_sweep);
  renderFleetMatrix(d.fleet_matrix);
  const denom = Math.max(v.total_gib, v.required_gib, 1);
  $("segW").style.width = `${(v.weights_gib / denom * 100).toFixed(1)}%`;
  $("segKv").style.width = `${(v.kv_cache_gib / denom * 100).toFixed(1)}%`;
  $("segOs").style.width = `${((v.cuda_scratch_gib + v.os_reserve_gib) / denom * 100).toFixed(1)}%`;
  $("headroomTag").textContent = `Headroom: ${v.headroom_gib >= 0 ? "+" : ""}${v.headroom_gib} GiB`;
  $("vramLegend").innerHTML = `
    Weights (${rf.inputs.weight_bpw} bpw): <strong>${v.weights_gib} GiB</strong><br/>
    KV Cache (${rf.inputs.kv_precision.toUpperCase()} @ ${rf.inputs.context_len} ctx × B${rf.inputs.batch_size}): <strong>${v.kv_cache_gib} GiB</strong><br/>
    CUDA Scratch + Host OS: <strong>${(v.cuda_scratch_gib + v.os_reserve_gib).toFixed(2)} GiB</strong>
  `;
  $("recBox").innerHTML = rf.recommendations.map((r) => `<div class="rec-line">${r}</div>`).join("");
}

function renderGpuGrid(gpus) {
  const grid = $("hgxGrid");
  grid.innerHTML = "";
  gpus.forEach((g) => {
    const tile = document.createElement("div");
    const baseCls = g.is_straggler ? "gpu-tile straggler" : g.health === "FAULT" ? "gpu-tile fault" : "gpu-tile";
    tile.className = baseCls + (g.index === SELECTED_GPU_IDX ? " selected" : "");
    const zTxt = g.nccl_step_ms > 0 ? `${Number(g.nccl_step_ms).toFixed(1)}ms (${g.step_zscore >= 0 ? "+" : ""}${Number(g.step_zscore).toFixed(2)}σ)` : "idle";
    tile.innerHTML = `
      <div class="gpu-head">
        <span class="gpu-idx">GPU ${g.index}</span>
        <span class="gpu-bus">${g.pci_bus || ""}</span>
      </div>
      <div class="gpu-metric ${g.temp_c >= 80 ? "bad" : ""}"><span>Temp / Clock</span><strong>${g.temp_c}°C · ${g.sm_clock_mhz || 0}MHz</strong></div>
      <div class="gpu-metric ${g.power_limit_w < g.power_default_w * 0.98 ? "bad" : ""}"><span>Power Draw/Cap</span><strong>${g.power_draw_w}W / ${g.power_limit_w}W</strong></div>
      <div class="gpu-metric ${g.pcie_width_cur < g.pcie_width_max ? "bad" : ""}"><span>PCIe Link</span><strong>Gen${g.pcie_gen_cur} x${g.pcie_width_cur}</strong></div>
      <div class="gpu-metric ${g.ecc_dbe > 0 || g.nvlink_crc_err >= 10 ? "bad" : ""}"><span>ECC DBE / NVL CRC</span><strong>${g.ecc_dbe || 0} / ${g.nvlink_crc_err || 0}</strong></div>
      <div class="gpu-metric ${g.is_straggler ? "warn" : ""}"><span>NCCL Step</span><strong>${zTxt}</strong></div>
    `;
    tile.onclick = () => {
      SELECTED_GPU_IDX = g.index;
      renderGpuGrid(gpus);
    };
    grid.appendChild(tile);
  });

  const sel = gpus.find((x) => x.index === SELECTED_GPU_IDX) || gpus[0];
  if (sel) {
    const flagStr = sel.is_straggler
      ? `STRAGGLER (+${Number(sel.step_zscore).toFixed(2)}σ · HW_THERMAL=${sel.hw_thermal_slowdown})`
      : sel.health === "FAULT"
      ? `FAULT (ECC_DBE=${sel.ecc_dbe || 0} · NVL_CRC=${sel.nvlink_crc_err || 0})`
      : "HEALTHY · DCGM_FI_DEV_XID_ERRORS=0";
    $("gpuDetailText").textContent = `GPU ${sel.index} (${sel.pci_bus}) · ${sel.temp_c}°C · ${sel.sm_clock_mhz || 0}MHz · ${sel.power_draw_w}W/${sel.power_limit_w}W · ${flagStr}`;
    $("gpuDetailText").style.color = sel.health === "FAULT" || sel.is_straggler ? "var(--crit)" : "var(--ok)";
    $("btnCopyGpuDiag").textContent = `Copy dcgmi diag -i ${sel.index}`;
    const showFabricLink = Boolean(sel.is_straggler || (sel.nvlink_crc_err || 0) >= 10);
    $("btnJumpNccl").classList.toggle("hidden", !showFabricLink);
  }
}

async function auditNccl() {
  const txt = $("ncclInput").value.trim();
  if (!txt) {
    $("ncclOut").innerHTML = `<div class="ok-item">Paste nccl-tests all_reduce_perf output or click "Load H200 NCCL Sample".</div>`;
    return;
  }
  const out = await api("/api/parse/nccl", "POST", { log_text: txt, gpu_id: $("gpuSel").value });
  const cls = out.verdict === "DEGRADED_FABRIC" ? "FATAL_RMA" : "";
  $("ncclOut").innerHTML = `
    <div class="xid-row ${cls}">
      <strong>${out.verdict} — Peak busbw ${out.peak_busbw_gbs} GB/s (${out.efficiency_pct}% of ${out.target_busbw_gbs} GB/s ceiling)</strong>
      <div style="margin-top:4px;color:var(--ink-2);">${out.finding}</div>
    </div>
  `;
}

function setVlImage(dataUrl) {
  VL_IMAGE_DATA_URL = dataUrl;
  $("vlPreview").src = dataUrl;
  $("vlPreview").classList.remove("hidden");
  $("vlPlaceholder").classList.add("hidden");
}

function generateSampleDcgmChartPng() {
  const cv = document.createElement("canvas");
  cv.width = 520;
  cv.height = 176;
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#181715";
  ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = "#e8e4dc";
  ctx.font = "600 11px monospace";
  ctx.fillText("DCGM GRAFANA // nebius-h200-hgx-04 — GPU Temp (C) & NCCL Step (ms)", 14, 22);

  const temps = [55, 56, 55, 56, 55, 84, 55, 56];
  const steps = [142, 142.5, 142, 142.5, 142, 184.6, 142, 142.5];
  temps.forEach((t, i) => {
    const x = 18 + i * 62;
    const h = Math.round((t / 95) * 96);
    const y = 140 - h;
    ctx.fillStyle = i === 5 ? "#f06428" : "#4ea885";
    ctx.fillRect(x, y, 42, h);
    ctx.fillStyle = "#e8e4dc";
    ctx.font = "600 10px monospace";
    ctx.fillText(`GPU${i}`, x + 6, 156);
    ctx.fillText(`${t}C`, x + 9, y - 5);
    if (i === 5) {
      ctx.fillStyle = "#f06428";
      ctx.fillText(`${steps[i]}ms (+2.47s)`, x - 16, 40);
    }
  });
  return cv.toDataURL("image/png");
}

async function runVisualAnalysis() {
  if (!VL_IMAGE_DATA_URL) {
    setVlImage(generateSampleDcgmChartPng());
    if (!$("vlNoteInput").value.trim()) {
      $("vlNoteInput").value = "GPU5 thermal 84C / 1410MHz straggler dragging NCCL step to 184.6ms on nebius-h200-hgx-04";
    }
  }
  $("btnRunVl").disabled = true;
  try {
    const out = await api("/api/analyze/vision", "POST", {
      image_data_url: VL_IMAGE_DATA_URL,
      context_note: $("vlNoteInput").value.trim(),
      node_name: LAST_TRIAGE?.hardware_audit?.node_name || "nebius-h200-hgx-04",
    });
    const cls = out.severity === "FATAL_RMA" ? "FATAL_RMA" : "";
    const anomHtml = (out.anomalies || []).map((a) => `<div style="margin-top:4px;color:var(--ink-2);">• ${a}</div>`).join("");
    $("vlOut").innerHTML = `
      <div class="xid-row ${cls}">
        <strong>${out.severity} · ${out.model} (${out.mode})</strong>
        <div style="margin-top:4px;color:var(--ink-1);">${out.summary}</div>
        ${anomHtml}
        <div style="margin-top:8px;">
          <button id="btnApplyVlScenario" class="btn-sm btn-accent">Load Detected Scenario (${out.recommended_scenario}) → Tab 01</button>
        </div>
      </div>
      <pre>${out.runbook.slurm}</pre>
    `;
    $("btnApplyVlScenario").onclick = () => {
      $("scenarioSel").value = out.recommended_scenario;
      switchTab("hgx");
      runTriage();
      showToast(`Applied Nemotron-3.5-Super-VL scenario: ${out.recommended_scenario}`);
    };
  } catch (err) {
    $("vlOut").innerHTML = `<div class="fault-item">Vision Audit Error: ${err.message}</div>`;
  } finally {
    $("btnRunVl").disabled = false;
  }
}

async function runTriage() {
  $("recoveryBanner").classList.add("hidden");
  $("runBtn").disabled = true;
  $("runBtn").textContent = "AUDITING HGX NODE & COMPUTING ROOFLINE...";
  try {
    const out = await api("/api/triage", "POST", {
      scenario: $("scenarioSel").value,
      gpu_id: $("gpuSel").value,
      num_gpus: Number($("numGpus").value),
      model_id: $("modelSel").value,
      weight_bpw: Number($("bpwInput").value),
      kv_precision: $("kvPrec").value,
      context_len: Number($("ctxInput").value),
      batch_size: Number($("batchInput").value),
      os_mode: $("osMode").value,
    });
    renderTriage(out);
  } catch (err) {
    $("sreReport").textContent = "Error: " + err.message;
    showToast(`Audit error: ${err.message}`);
  } finally {
    $("runBtn").disabled = false;
    $("runBtn").textContent = "EXECUTE 5-SEC GATE & TRIAGE";
  }
}

async function decodeDmesg() {
  const txt = $("dmesgInput").value.trim();
  if (!txt) {
    $("dmesgOut").innerHTML = `<div class="ok-item">Paste kernel dmesg NVRM lines or click "Load Xid 63/74/79 Sample".</div>`;
    return;
  }
  const out = await api("/api/parse/dmesg", "POST", { log_text: txt, node_name: "nebius-h200-hgx-07" });
  const rows = out.events
    .map(
      (e) => `<div class="xid-row ${e.severity}">
        <strong>Xid ${e.xid} — ${e.name}</strong> <span class="mono-dim">[${e.severity}] PCI:${e.pci_bus} · pid=${e.pid} (${e.process})</span>
        <div style="margin-top:4px;color:var(--ink-2);">${e.action}</div>
      </div>`
    )
    .join("");
  $("dmesgOut").innerHTML = `
    <div class="mono-dim">Decoded ${out.event_count} Xid events · Worst Severity: <strong>${out.worst_severity}</strong></div>
    ${rows || '<div class="ok-item">No NVRM Xid faults found in log.</div>'}
    <pre>${out.runbook.slurm}\n\n${out.runbook.kubernetes}</pre>
  `;
}

async function auditXml() {
  const txt = $("xmlInput").value.trim();
  if (!txt) {
    $("xmlOut").innerHTML = `<div class="ok-item">Paste nvidia-smi -q -x output or click "Load H200 XML Sample".</div>`;
    return;
  }
  const out = await api("/api/parse/xml", "POST", { xml_text: txt, node_name: "nebius-h200-hgx-04" });
  const rows = out.gpus
    .map(
      (g) => `<div class="xid-row ${g.flags.length ? "FATAL_RMA" : ""}">
        <strong>GPU${g.index} · ${g.name}</strong> <span class="mono-dim">PCI:${g.pci_bus} · ${g.temp_c}°C · ${g.power_draw_w}W/${g.power_limit_w}W · PCIe Gen${g.pcie_gen_cur}x${g.pcie_width_cur} · ECC DBE=${g.ecc_dbe}</span>
        <div style="margin-top:4px;color:${g.flags.length ? "var(--crit)" : "var(--ok)"};">${g.flags.length ? g.flags.join(" · ") : "PASS — Clean Hardware Telemetry"}</div>
      </div>`
    )
    .join("");
  $("xmlOut").innerHTML = `
    <div class="mono-dim">Driver ${out.driver_version} · CUDA ${out.cuda_version} · Verdict: <strong>${out.verdict}</strong></div>
    ${rows}
    <pre>${out.runbook.slurm}\n\n${out.runbook.diagnostics}</pre>
  `;
}

/* ============================================================================
   ⌘K SRE COMMAND PALETTE
   ============================================================================ */
function buildCommands(query) {
  const q = query.trim().toLowerCase();
  const base = [
    { label: "Execute 5-Sec Hardware Gate & Roofline Triage", hint: "RUN", run: runTriage },
    { label: "Switch Console Theme → Hardware Instrument", hint: "THEME", run: () => setSkin("silicon") },
    { label: "Switch Console Theme → Mineral Cockpit", hint: "THEME", run: () => setSkin("subzero") },
    { label: "Toggle Dark / Light Polarity", hint: "MODE", run: toggleMode },
    { label: "Copy Active Quarantine Runbook", hint: "COPY", run: () => $("btnCopyRb").click() },
    { label: "Run Nemotron-3.5-Super-VL Screenshot Diagnostics", hint: "VL", run: () => { switchTab("forensics"); runVisualAnalysis(); } },
    { label: "Jump → 01 HGX 8-GPU Baseboard & Straggler Radar", hint: "TAB", run: () => switchTab("hgx") },
    { label: "Jump → 02 Log-Log Physical Roofline & VRAM Budget", hint: "TAB", run: () => switchTab("roofline") },
    { label: "Jump → 03 dmesg Xid, XML, NCCL & VL Forensics", hint: "TAB", run: () => switchTab("forensics") },
  ];
  const scCmds = (CATALOG?.scenarios || []).map((s) => ({
    label: `Scenario → ${s.label}`,
    hint: "FAULT",
    run: () => {
      $("scenarioSel").value = s.id;
      runTriage();
    },
  }));
  return [...base, ...scCmds].filter((c) => !q || c.label.toLowerCase().includes(q));
}

function renderCmdPalette(q = "") {
  const items = buildCommands(q);
  const list = $("cmdList");
  if (!items.length) {
    list.innerHTML = `<div style="padding:12px 10px;color:var(--ink-3);font-size:12px;">No matching SRE command.</div>`;
    return;
  }
  list.innerHTML = "";
  items.forEach((item) => {
    const btn = document.createElement("button");
    btn.className = "cmd-item";
    btn.innerHTML = `<span>${item.label}</span><kbd>${item.hint}</kbd>`;
    btn.onclick = () => {
      closeCmdPalette();
      item.run();
    };
    list.appendChild(btn);
  });
}

function openCmdPalette() {
  $("cmdBackdrop").classList.remove("hidden");
  $("cmdBackdrop").setAttribute("aria-hidden", "false");
  $("cmdInput").value = "";
  renderCmdPalette("");
  setTimeout(() => $("cmdInput").focus(), 10);
}

function closeCmdPalette() {
  $("cmdBackdrop").classList.add("hidden");
  $("cmdBackdrop").setAttribute("aria-hidden", "true");
}

async function init() {
  CATALOG = await api("/api/catalog");
  CATALOG.scenarios.forEach((s) => $("scenarioSel").add(new Option(s.label, s.id)));
  $("scenarioSel").value = "straggler_thermal_gpu5";
  CATALOG.gpus.forEach((g) => $("gpuSel").add(new Option(`${g.name} (${g.mem_bw_gbs} GB/s)`, g.id)));
  $("gpuSel").value = "h200_sxm";
  CATALOG.models.forEach((m) => $("modelSel").add(new Option(m.name, m.id)));
  $("modelSel").value = "nemotron_3_super_120b";

  $("nebiusBadge").textContent = CATALOG.nebius.api_key_configured
    ? `Token Factory LIVE · ${CATALOG.nebius.default_model}`
    : `Physics Engine Ready · ${CATALOG.nebius.default_model}`;

  $("dmesgInput").value = CATALOG.sample_dmesg;
  $("xmlInput").value = CATALOG.sample_xml;
  $("ncclInput").value = CATALOG.sample_nccl || "";

  document.querySelectorAll(".nav-tab").forEach((tab) => {
    tab.onclick = () => switchTab(tab.dataset.tab);
  });

  document.querySelectorAll("[data-set-sig]").forEach((btn) => {
    btn.onclick = () => setSkin(btn.dataset.setSig);
  });

  $("btnModeToggle").onclick = toggleMode;
  $("btnCmdOpen").onclick = openCmdPalette;
  $("cmdBackdrop").onclick = (e) => {
    if (e.target === $("cmdBackdrop")) closeCmdPalette();
  };
  $("cmdInput").oninput = (e) => renderCmdPalette(e.target.value);

  document.querySelectorAll("#rbTabs .mtab").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#rbTabs .mtab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ACTIVE_RB = btn.dataset.rb;
      renderRunbook();
    };
  });

  $("btnCopyRb").onclick = async () => {
    await navigator.clipboard.writeText($("runbookCode").textContent);
    $("btnCopyRb").textContent = "COPIED";
    showToast(`Copied ${ACTIVE_RB.toUpperCase()} remediation runbook to clipboard.`);
    setTimeout(() => ($("btnCopyRb").textContent = "COPY"), 1400);
  };

  $("btnCopyGpuDiag").onclick = async () => {
    const cmd = `dcgmi diag -r 2 -i ${SELECTED_GPU_IDX} && nvidia-smi nvlink -e -i ${SELECTED_GPU_IDX}`;
    await navigator.clipboard.writeText(cmd);
    showToast(`Copied GPU ${SELECTED_GPU_IDX} DCGM + NVLink diagnostic command.`);
  };
  $("btnVerifyRecovery").onclick = async () => {
    $("btnVerifyRecovery").disabled = true;
    try {
      const rec = await api("/api/verify_recovery", "POST", {
        scenario: $("scenarioSel").value,
        gpu_id: $("gpuSel").value,
        num_gpus: Number($("numGpus").value),
        model_id: $("modelSel").value,
        weight_bpw: Number($("bpwInput").value),
        kv_precision: $("kvPrec").value,
        context_len: Number($("ctxInput").value),
        batch_size: Number($("batchInput").value),
        os_mode: $("osMode").value,
      });
      $("scenarioSel").value = "healthy_hgx_h200_nebius";
      renderTriage(rec.recovered_triage);
      const rb = $("recoveryBanner");
      rb.innerHTML = `
        <span><strong>CLOSED-LOOP RECOVERY VERIFIED</strong> · Quarantined <code>${rec.quarantined_node}</code> → Provisioned <code>${rec.replacement_node}</code> · Goodput <strong>${rec.goodput_before_pct}% → ${rec.goodput_after_pct}%</strong> · Recovered <strong>+$${rec.fleet_usd_recovered_per_day.toFixed(0)}/day</strong> (64-GPU fleet) · Nemotron Tier <strong>${rec.tier_before} → ${rec.tier_after}</strong></span>
        <span>SHA-256 #${rec.receipt_after.receipt_sha256}</span>
      `;
      rb.classList.remove("hidden");
    } finally {
      $("btnVerifyRecovery").disabled = false;
    }
  };
  $("btnJumpNccl").onclick = async () => {
    switchTab("forensics");
    await auditNccl();
    $("ncclOut").scrollIntoView({ behavior: "smooth", block: "center" });
    showToast(`Jumped from GPU ${SELECTED_GPU_IDX} straggler -> 03C NCCL busbw fabric audit.`);
  };

  $("runBtn").onclick = runTriage;
  $("btnLoadDmesg").onclick = () => ($("dmesgInput").value = CATALOG.sample_dmesg);
  $("btnLoadXml").onclick = () => ($("xmlInput").value = CATALOG.sample_xml);
  $("btnLoadNccl").onclick = () => ($("ncclInput").value = CATALOG.sample_nccl || "");
  $("btnParseDmesg").onclick = decodeDmesg;
  $("btnParseXml").onclick = auditXml;
  $("btnParseNccl").onclick = auditNccl;

  $("btnVlBrowse").onclick = () => $("vlFileInput").click();
  $("vlFileInput").onchange = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => setVlImage(String(reader.result || ""));
    reader.readAsDataURL(file);
  };
  $("vlDropzone").ondragover = (e) => {
    e.preventDefault();
    $("vlDropzone").classList.add("drag-over");
  };
  $("vlDropzone").ondragleave = () => $("vlDropzone").classList.remove("drag-over");
  $("vlDropzone").ondrop = (e) => {
    e.preventDefault();
    $("vlDropzone").classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => setVlImage(String(reader.result || ""));
    reader.readAsDataURL(file);
  };
  window.addEventListener("paste", (e) => {
    const item = Array.from(e.clipboardData?.items || []).find((it) => it.type.startsWith("image/"));
    if (!item) return;
    const file = item.getAsFile();
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      setVlImage(String(reader.result || ""));
      showToast("Pasted screenshot into 03D Nemotron-3.5-Super-VL Diagnostics.");
    };
    reader.readAsDataURL(file);
  });
  $("btnSampleVlPng").onclick = () => {
    setVlImage(generateSampleDcgmChartPng());
    $("vlNoteInput").value = "GPU5 thermal 84C / 1410MHz straggler dragging NCCL step to 184.6ms on nebius-h200-hgx-04";
    showToast("Generated sample DCGM thermal chart PNG.");
  };
  $("btnRunVl").onclick = runVisualAnalysis;

  window.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      $("cmdBackdrop").classList.contains("hidden") ? openCmdPalette() : closeCmdPalette();
      return;
    }
    if (e.key === "Escape" && !$("cmdBackdrop").classList.contains("hidden")) {
      closeCmdPalette();
    }
  });

  await runTriage();
  await decodeDmesg();
  await auditXml();
  await auditNccl();
}

init();
