let CSRF = window.__ORRERY_CSRF__ || "";
let pollPaused = false;
let pollTimer = null;
let currentTab = "logs";
let lastStatus = null;
let autoSwitchedToHfLog = false;

const PRESETS = {
  python: 'def fibonacci(n: int) -> int:\n    """Return the nth Fibonacci number."""\n',
  rust: "pub fn binary_search(slice: &[i32], target: i32) -> Option<usize> {\n",
  cpp: "template <typename T>\nconstexpr T clamp_val(T v, T lo, T hi) {\n",
  bash: "#!/usr/bin/env bash\nset -euo pipefail\n# Archive directory $1 to $2\n",
};

function toast(msg, cls = "") {
  const bar = document.getElementById("toastBar");
  const el = document.createElement("div");
  el.className = "toast " + cls;
  el.textContent = msg;
  bar.appendChild(el);
  setTimeout(() => el.remove(), 5500);
}

async function apiGet(url) {
  const r = await fetch(url, { cache: "no-store" });
  return await r.json();
}

async function refreshCsrfToken() {
  try {
    const html = await (await fetch("/", { cache: "no-store" })).text();
    const m = html.match(/window\.__ORRERY_CSRF__\s*=\s*"([^"]+)"/);
    if (m && m[1]) {
      CSRF = m[1];
      window.__ORRERY_CSRF__ = CSRF;
      return true;
    }
  } catch (e) {
    console.error("CSRF refresh failed", e);
  }
  return false;
}

async function apiPost(url, body, _retried = false) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Orrery-Token": CSRF },
    body: JSON.stringify(body || {}),
  });
  const data = await r.json();
  if (r.status === 403 && !_retried && String(data && data.error || "").toLowerCase().includes("csrf")) {
    if (await refreshCsrfToken()) {
      return await apiPost(url, body, true);
    }
  }
  return data;
}

function escHtml(v) {
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeHttpsUrl(url) {
  const s = String(url || "").trim();
  return /^https:\/\/[^\s"'<>]+$/i.test(s) ? s : "";
}

function fmtNum(v, dec = 0) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toLocaleString(undefined, { maximumFractionDigits: dec, minimumFractionDigits: dec });
}

function fmtTok(n) {
  if (!n && n !== 0) return "—";
  if (n >= 1e9) return (n / 1e9).toFixed(3) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
  return String(n);
}

function switchTab(name) {
  currentTab = name;
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
  if (name === "logs") fetchLogs();
  if (name === "checkpoints" || name === "playground") fetchCheckpoints();
}

function togglePolling() {
  pollPaused = !pollPaused;
  document.getElementById("pausePollBtn").textContent = pollPaused ? "Resume Auto-Poll" : "Pause Auto-Poll";
}

function renderMilestones(milestones, gtokEst, total) {
  const wrap = document.getElementById("milestoneTicks");
  wrap.innerHTML = "";
  (milestones || []).forEach((b) => {
    const pct = Math.min(99, Math.max(1, (b * 1e9 / total) * 100));
    const el = document.createElement("div");
    el.className = "tick" + (gtokEst >= b * 1e9 ? " reached" : "") + (Math.abs(b - 12.75) < 0.01 ? " predecay" : "");
    el.style.left = pct.toFixed(2) + "%";
    el.textContent = b === 12.75 ? "12.75B*" : b + "B";
    el.title = b === 12.75 ? "Pre-decay milestone (Stage 2 HF handoff)" : `Stage ${b}B tokens`;
    wrap.appendChild(el);
  });
}

function renderLossChart(trainSeries, evalSeries) {
  const box = document.getElementById("lossChart");
  if (!trainSeries || trainSeries.length < 2) {
    box.innerHTML = '<div class="brand-sub" style="padding:20px">Waiting for training steps…</div>';
    return;
  }
  const W = 540, H = 210, padL = 42, padR = 14, padT = 12, padB = 26;
  const xs = trainSeries.map((d) => d.step);
  const minX = Math.min(...xs), maxX = Math.max(...xs, minX + 1);
  const lossVals = trainSeries.map((d) => Number(d.loss)).filter(Number.isFinite);
  const bpbVals = (evalSeries || []).map((d) => Number(d.val_bpb)).filter(Number.isFinite);
  const allY = lossVals.concat(bpbVals);
  const minY = Math.max(0, Math.floor((Math.min(...allY) - 0.2) * 2) / 2);
  const maxY = Math.min(12, Math.ceil((Math.max(...allY) + 0.2) * 2) / 2);

  const sx = (x) => padL + ((x - minX) / Math.max(maxX - minX, 1)) * (W - padL - padR);
  const sy = (y) => H - padB - ((y - minY) / Math.max(maxY - minY, 0.1)) * (H - padT - padB);

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const yv = minY + ((maxY - minY) * i) / 4;
    const yp = sy(yv);
    grid += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="#1c2736" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 6}" y="${yp + 4}" fill="#64748b" font-size="10" text-anchor="end" font-family="monospace">${yv.toFixed(1)}</text>`;
  }

  const validTrains = trainSeries.filter((d) => Number.isFinite(Number(d.loss)));
  const localPts = validTrains
    .filter((d) => d.source !== "hf_cloud")
    .map((d) => `${sx(d.step).toFixed(1)},${sy(Number(d.loss)).toFixed(1)}`)
    .join(" ");
  const hfTrains = validTrains.filter((d) => d.source === "hf_cloud");
  let hfPts = "";
  if (hfTrains.length) {
    const lastLoc = validTrains.filter((d) => d.source !== "hf_cloud").slice(-1);
    hfPts = lastLoc.concat(hfTrains)
      .map((d) => `${sx(d.step).toFixed(1)},${sy(Number(d.loss)).toFixed(1)}`)
      .join(" ");
  }

  let evalMarkup = "";
  const validEvals = (evalSeries || []).filter((e) => Number.isFinite(Number(e.val_bpb)));
  if (validEvals.length >= 2) {
    const epts = validEvals.map((e) => `${sx(e.step).toFixed(1)},${sy(Number(e.val_bpb)).toFixed(1)}`).join(" ");
    evalMarkup += `<polyline fill="none" stroke="#34d399" stroke-width="2" points="${epts}" />`;
  }
  validEvals.forEach((e) => {
    const cx = sx(e.step).toFixed(1), cy = sy(Number(e.val_bpb)).toFixed(1);
    evalMarkup += `<circle cx="${cx}" cy="${cy}" r="4" fill="#34d399"><title>Step ${e.step}: val_bpb=${Number(e.val_bpb).toFixed(4)} (val_loss=${Number(e.val_loss).toFixed(4)})</title></circle>`;
  });

  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    ${grid}
    ${localPts ? `<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" points="${localPts}" />` : ""}
    ${hfPts ? `<polyline fill="none" stroke="#fbbf24" stroke-width="2.1" points="${hfPts}" />` : ""}
    ${evalMarkup}
    <text x="${padL}" y="${H - 6}" fill="#64748b" font-size="10" font-family="monospace">step ${minX}</text>
    <text x="${W - padR}" y="${H - 6}" fill="#64748b" font-size="10" text-anchor="end" font-family="monospace">step ${maxX}</text>
  </svg>`;
}

function renderTpsChart(syncSeries) {
  const box = document.getElementById("tpsChart");
  const rounds = (syncSeries || []).filter((r) => r.committed_tok_s && r.committed_tok_s > 0).slice(-18);
  if (rounds.length === 0) {
    box.innerHTML = '<div class="brand-sub" style="padding:20px">Waiting for 2+ DiLoCo sync rounds to measure steady committed tok/s…</div>';
    return;
  }
  const W = 520, H = 210, padL = 46, padR = 12, padT = 14, padB = 26;
  const maxY = Math.max(22000, ...rounds.map((r) => r.committed_tok_s * 1.1));
  const bw = Math.max(10, Math.min(28, (W - padL - padR) / rounds.length - 5));
  const sy = (y) => H - padB - (y / maxY) * (H - padT - padB);

  let grid = "";
  [0, 5000, 10000, 15000, 20000].forEach((yv) => {
    if (yv > maxY) return;
    const yp = sy(yv);
    grid += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="#1c2736" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 6}" y="${yp + 4}" fill="#64748b" font-size="10" text-anchor="end" font-family="monospace">${(yv / 1000).toFixed(0)}k</text>`;
  });

  let bars = "";
  rounds.forEach((r, idx) => {
    const x = padL + idx * ((W - padL - padR) / rounds.length) + 3;
    const yMainTop = sy(r.main_tok_s || 0);
    const yBase = sy(0);
    const yTotTop = sy(r.committed_tok_s || 0);
    const hMain = Math.max(0, yBase - yMainTop);
    const hNode1 = Math.max(0, yMainTop - yTotTop);
    const tip = `v${r.version} (step ${r.step}): ${fmtNum(r.committed_tok_s, 0)} tok/s = Main ${fmtNum(r.main_tok_s, 0)} + Node1 ${fmtNum(r.node1_tok_s, 0)}`;
    bars += `<g><title>${tip}</title>
      <rect x="${x.toFixed(1)}" y="${yMainTop.toFixed(1)}" width="${bw.toFixed(1)}" height="${hMain.toFixed(1)}" rx="2" fill="#38bdf8"/>
      <rect x="${x.toFixed(1)}" y="${yTotTop.toFixed(1)}" width="${bw.toFixed(1)}" height="${hNode1.toFixed(1)}" rx="2" fill="#a78bfa"/>
      <text x="${(x + bw / 2).toFixed(1)}" y="${H - 7}" fill="#64748b" font-size="9" text-anchor="middle" font-family="monospace">v${r.version}</text>
    </g>`;
  });

  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${grid}${bars}</svg>`;
}

function renderCloudTpsChart(tpsSeries) {
  const box = document.getElementById("tpsChart");
  const pts = (tpsSeries || []).filter((p) => Number(p.tok_s) > 0);
  if (pts.length < 2) {
    box.innerHTML = '<div class="brand-sub" style="padding:20px">Waiting for HF RTX PRO 6000 steps (cold compile takes ~40s)…</div>';
    return;
  }
  const W = 520, H = 210, padL = 48, padR = 14, padT = 14, padB = 26;
  const xs = pts.map((p) => p.cloud_step);
  const minX = Math.min(...xs), maxX = Math.max(...xs, minX + 1);
  const maxY = Math.max(55000, ...pts.map((p) => Number(p.tok_s) * 1.12));
  const sx = (x) => padL + ((x - minX) / Math.max(maxX - minX, 1)) * (W - padL - padR);
  const sy = (y) => H - padB - (y / maxY) * (H - padT - padB);

  let grid = "";
  for (let yv = 0; yv <= maxY; yv += 15000) {
    const yp = sy(yv);
    grid += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="#1c2736" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 6}" y="${yp + 4}" fill="#64748b" font-size="10" text-anchor="end" font-family="monospace">${(yv / 1000).toFixed(0)}k</text>`;
  }
  const warmLine = pts.map((p) => `${sx(p.cloud_step).toFixed(1)},${sy(Number(p.tok_s)).toFixed(1)}`).join(" ");
  const sessLine = pts.filter((p) => Number(p.session_tok_s) > 0)
    .map((p) => `${sx(p.cloud_step).toFixed(1)},${sy(Number(p.session_tok_s)).toFixed(1)}`).join(" ");
  const areaPts = `${sx(minX).toFixed(1)},${sy(0).toFixed(1)} ${warmLine} ${sx(maxX).toFixed(1)},${sy(0).toFixed(1)}`;

  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    ${grid}
    <polygon fill="rgba(251, 191, 36, 0.14)" points="${areaPts}" />
    ${sessLine ? `<polyline fill="none" stroke="#38bdf8" stroke-width="1.4" stroke-dasharray="4,3" points="${sessLine}" />` : ""}
    <polyline fill="none" stroke="#fbbf24" stroke-width="2.2" points="${warmLine}" />
    <text x="${padL}" y="${H - 6}" fill="#64748b" font-size="10" font-family="monospace">HF s${minX}</text>
    <text x="${W - padR}" y="${H - 6}" fill="#64748b" font-size="10" text-anchor="end" font-family="monospace">HF s${maxX}</text>
  </svg>`;
}

function applyStatus(data) {
  lastStatus = data;
  const m = data.metrics || {};
  const g = data.main_gpu || {};
  const c = data.coordinator || {};
  const n1 = data.node1 || {};
  const cr = data.cloud_relay || {};
  const isCloud = data.mode === "hf_cloud" || (cr.active && !c.running);

  const brandSub = document.getElementById("brandModeSub");
  if (brandSub) {
    brandSub.textContent = isCloud
      ? `zero-core-1b-gqa · 969M · HF CLOUD RELAY (${cr.flavor || "rtx-pro-6000"})`
      : "zero-core-1b-gqa · 969M · 2-GPU Asymmetric DiLoCo v2.1";
  }
  document.getElementById("activeRunId").textContent = isCloud ? (cr.job_id || "hf-relay") : (m.active_run_id || "none");
  const dot = document.getElementById("liveDot");
  dot.className = "brand-dot" + (isCloud ? (cr.job_live ? " cloud" : " stopped") : (c.running ? "" : " stopped"));

  const phaseBadge = document.getElementById("phaseBadge");
  if (isCloud) {
    phaseBadge.textContent = `HF CLOUD · ${cr.job_stage || "STANDBY"} · $${fmtNum(cr.live_spent_usd, 2)}/$${fmtNum(cr.budget_cap_usd, 2)}`;
    phaseBadge.className = "pill " + (cr.job_live ? "warn" : (cr.job_stage === "COMPLETED" ? "ok" : "bad"));
  } else {
    phaseBadge.textContent = `${m.fp8_decay_active ? "BF16 DECAY" : "OCP FP8"} · ${m.phase || "—"}`;
    phaseBadge.className = "pill " + (m.fp8_decay_active ? "warn" : "info");
  }

  const vrBadge = document.getElementById("vrRuntimeBadge");
  if (data.sonder_infer_vr_ready) {
    vrBadge.textContent = "SI 0004 GGUF: Ready";
    vrBadge.className = "pill ok";
  } else {
    vrBadge.textContent = "SI 0004 GGUF: Building/Pending";
    vrBadge.className = "pill warn";
  }

  // Progress hero
  document.getElementById("progTokens").textContent = fmtTok(m.global_tokens_est);
  document.getElementById("progPct").textContent = fmtNum(m.progress_pct, 2) + "%";
  document.getElementById("progFill").style.width = Math.max(0.6, Math.min(100, m.progress_pct || 0)) + "%";
  document.getElementById("progEta").textContent =
    `Next stage (${m.next_stage_b || "—"}B): ${m.eta_next_stage_h != null ? m.eta_next_stage_h + "h" : "—"} · ` +
    `Pre-decay 12.75B: ${m.eta_pre_decay_h != null ? (m.eta_pre_decay_h / 24).toFixed(1) + "d" : "—"} · ` +
    `15B: ${m.eta_15b_h != null ? (m.eta_15b_h / 24).toFixed(1) + "d" : "—"}`;
  renderMilestones(data.milestones_b, m.global_tokens_est || 0, m.total_tokens_budget || 15e9);

  // KPIs
  const kpiCLbl = document.getElementById("kpiCommittedLbl");
  const kpiSLbl = document.getElementById("kpiStepLbl");
  if (isCloud) {
    if (kpiCLbl) kpiCLbl.textContent = "HF Cloud GPU Speed";
    if (kpiSLbl) kpiSLbl.textContent = "Global Step / HF Burst";
    const tpsVal = cr.recent_tok_s || cr.session_tok_s;
    document.getElementById("kpiCommitted").textContent = tpsVal ? fmtNum(tpsVal, 0) + " tok/s" : (cr.job_stage || "STARTING…");
    document.getElementById("kpiSplit").textContent =
      cr.tok_per_usd
        ? `${(cr.tok_per_usd / 1e6).toFixed(1)}M tok/$ · ${cr.flavor || "rtx-pro-6000"} ($${cr.hourly_usd || 2.75}/hr)`
        : (cr.last_phase_line || "Booting container / downloading shards…");
    document.getElementById("kpiStep").textContent = fmtNum(m.step, 0);
    document.getElementById("kpiVersion").textContent =
      `HF Burst #${cr.burst_index || 1} (s+${fmtNum(cr.cloud_step, 0)}) · +${fmtTok(cr.cloud_tokens)} cloud tok`;
  } else {
    if (kpiCLbl) kpiCLbl.textContent = "Committed 2-GPU Speed";
    if (kpiSLbl) kpiSLbl.textContent = "Global Step / Version";
    document.getElementById("kpiCommitted").textContent = m.steady_committed_tok_s ? fmtNum(m.steady_committed_tok_s, 0) + " tok/s" : "—";
    document.getElementById("kpiSplit").textContent =
      `Main ${fmtNum(m.steady_main_tok_s, 0)} + Node1 ${fmtNum(m.steady_node1_tok_s, 0)} (${fmtNum(m.node1_share_pct, 1)}%)`;
    document.getElementById("kpiStep").textContent = fmtNum(m.step, 0);
    document.getElementById("kpiVersion").textContent =
      `DiLoCo v${m.diloco_version ?? "—"} · ${m.active_run_peer_lost ?? 0} PeerLost (30s bound)`;
  }

  const le = m.last_eval || {};
  document.getElementById("kpiValBpb").textContent = le.val_bpb ? fmtNum(le.val_bpb, 4) : "—";
  document.getElementById("kpiValLoss").textContent =
    le.val_loss ? `val_loss ${fmtNum(le.val_loss, 4)} @ step ${le.step}` : "no eval yet";

  document.getElementById("kpiLoss").textContent = m.loss ? fmtNum(m.loss, 4) : "—";
  document.getElementById("kpiGrad").textContent = isCloud
    ? `lr_mult ${fmtNum(m.lr_mult, 4)} · ep ${cr.epoch ?? 0} · ${cr.staging_family || "pretrain"}`
    : `grad_norm ${fmtNum(m.grad_norm, 4)} · lr_mult ${fmtNum(m.lr_mult, 4)}`;

  const hm = g.host_mem || {};
  document.getElementById("kpiDisk").textContent = g.disk_free_gib != null ? g.disk_free_gib + " GiB free" : "—";
  document.getElementById("kpiCommit").textContent =
    hm.ram_free_gib != null ? `RAM ${hm.ram_free_gib}G · Commit ${hm.commit_free_gib}G (${hm.commit_free_pct}%)` : "—";

  document.getElementById("kpiSyncAge").textContent = new Date().toLocaleTimeString();
  document.getElementById("kpiLastSync").textContent = isCloud
    ? (cr.polled_utc ? "HF Poll " + new Date(cr.polled_utc).toLocaleTimeString() : "—")
    : (m.last_sync_utc ? "Sync " + new Date(m.last_sync_utc).toLocaleTimeString() : "—");

  // HF Cloud GPU card (always visible with Connect / Auto-Detect / Local View)
  const hfCard = document.getElementById("hfCloudCard");
  if (hfCard) {
    hfCard.style.display = "block";
    if (cr.configured && cr.job_id) {
      document.getElementById("hfCloudTitle").textContent = `HF Cloud · ${cr.gpu_name || cr.flavor || "rtx-pro-6000"}`;
      const sp = document.getElementById("hfStatusPill");
      const stg = cr.job_stage || "STANDBY";
      sp.textContent = cr.active ? stg : `${stg} (LOCAL VIEW)`;
      sp.className = "pill " + (cr.job_live ? "warn" : (stg === "COMPLETED" ? "ok" : (stg === "STANDBY" ? "info" : "bad")));
      document.getElementById("hfSpeed").textContent =
        cr.recent_tok_s ? `${fmtNum(cr.recent_tok_s, 0)} tok/s · ${(cr.tok_per_usd / 1e6).toFixed(1)}M/$` : "warming up…";
      document.getElementById("hfTokens").textContent =
        `+${fmtTok(cr.cloud_tokens)} · B#${cr.burst_index || 1} (${fmtNum(cr.elapsed_minutes, 0)}/${fmtNum(cr.max_minutes, 0)}m)`;
      document.getElementById("hfBudget").textContent =
        `$${fmtNum(cr.live_spent_usd, 2)} / $${fmtNum(cr.budget_cap_usd, 2)} ($${fmtNum(cr.budget_remaining_usd, 2)} left)`;
      document.getElementById("hfBudgetBar").style.width = `${Math.max(1, Math.min(100, cr.budget_pct || 0))}%`;
      const remStep = cr.remote_latest && cr.remote_latest.step ? `HF ckpt s${cr.remote_latest.step}` : "no ckpt uploaded yet";
      const snapTxt = cr.pulling_snapshot ? " · pulling 3D snapshot…" : (cr.last_snapshot_pull_msg ? ` · ${cr.last_snapshot_pull_msg}` : "");
      const errTxt = cr.api_error ? ` · API err: ${cr.api_error}` : "";
      document.getElementById("hfMetaLine").textContent =
        `Job ${cr.job_id} · ${remStep}${snapTxt}${errTxt}`;
      const lnk = document.getElementById("hfJobLink");
      const safeUrl = safeHttpsUrl(cr.job_url);
      if (lnk) {
        lnk.href = safeUrl || "#";
        lnk.style.display = safeUrl ? "inline-flex" : "none";
      }
      if (isCloud && !autoSwitchedToHfLog) {
        autoSwitchedToHfLog = true;
        const sel = document.getElementById("logSource");
        if (sel) sel.value = "hf_cloud";
      }
    } else {
      document.getElementById("hfCloudTitle").textContent = "HF Cloud · RTX PRO 6000 96 GB";
      const sp = document.getElementById("hfStatusPill");
      sp.textContent = "STANDBY";
      sp.className = "pill info";
      document.getElementById("hfSpeed").textContent = "—";
      document.getElementById("hfTokens").textContent = "Waiting for Burst 1";
      document.getElementById("hfBudget").textContent = `$0.00 / $${fmtNum(cr.budget_cap_usd || 49.8, 2)}`;
      document.getElementById("hfBudgetBar").style.width = "0%";
      document.getElementById("hfMetaLine").textContent =
        "Auto-connects when HF burst launches (or paste a Job ID / click Auto-Detect).";
      const lnk = document.getElementById("hfJobLink");
      if (lnk) lnk.style.display = "none";
    }
  }

  // Hardware panels
  const cp = document.getElementById("coordStatusPill");
  if (c.running) {
    cp.textContent = "RUNNING";
    cp.className = "pill ok";
  } else if (isCloud) {
    cp.textContent = "PAUSED (CLOUD RELAY)";
    cp.className = "pill info";
  } else {
    cp.textContent = "STOPPED";
    cp.className = "pill bad";
  }
  document.getElementById("mainUtil").textContent = g.ok ? `${g.util_pct}% · ${g.clock_sm_mhz} MHz` : "—";
  document.getElementById("mainVram").textContent = g.ok ? `${fmtNum(g.mem_used_mib, 0)} / ${fmtNum(g.mem_total_mib, 0)} MiB` : "—";
  document.getElementById("mainTherm").textContent = g.ok ? `${g.temp_c}°C · ${fmtNum(g.power_w, 0)} W` : "—";
  if (g.ok && g.mem_total_mib > 0) {
    document.getElementById("mainVramBar").style.width = ((g.mem_used_mib / g.mem_total_mib) * 100).toFixed(1) + "%";
  }

  const np = document.getElementById("node1StatusPill");
  if (!n1.reachable) {
    np.textContent = n1.status === "initializing" ? "PROBING…" : "UNREACHABLE";
    np.className = "pill warn";
  } else if (n1.worker_running) {
    np.textContent = "CONNECTED";
    np.className = "pill ok";
  } else if (isCloud) {
    np.textContent = "PAUSED (CLOUD RELAY)";
    np.className = "pill info";
  } else {
    np.textContent = "STOPPED";
    np.className = "pill bad";
  }
  document.getElementById("node1Share").textContent = m.steady_node1_tok_s ? `${fmtNum(m.steady_node1_tok_s, 0)} tok/s (${fmtNum(m.node1_share_pct, 1)}%)` : "—";
  document.getElementById("node1Ram").textContent = n1.free_ram_gb != null ? `${n1.free_ram_gb} / ${n1.total_ram_gb} GB` : "—";
  document.getElementById("node1Whea").textContent = n1.display_whea_4h != null ? `${n1.display_whea_4h} events` : "—";

  // Charts
  renderLossChart(m.train_series, m.eval_series);
  const tpsTitle = document.getElementById("tpsChartTitle");
  const tpsLeg = document.getElementById("tpsChartLegend");
  if (isCloud) {
    if (tpsTitle) tpsTitle.textContent = `HF Cloud GPU Speed (${cr.flavor || "rtx-pro-6000"})`;
    if (tpsLeg) tpsLeg.innerHTML = '<span><i class="swatch" style="background:#fbbf24"></i>Warm tok/s</span><span><i class="swatch" style="background:#38bdf8"></i>Session avg</span>';
    renderCloudTpsChart(m.cloud_tps_series || cr.tps_series || []);
  } else {
    if (tpsTitle) tpsTitle.textContent = "Committed tok/s per DiLoCo Sync Round";
    if (tpsLeg) tpsLeg.innerHTML = '<span><i class="swatch" style="background:#38bdf8"></i>Main 5070 Ti</span><span><i class="swatch" style="background:#a78bfa"></i>Node1 9060 XT</span>';
    renderTpsChart(m.sync_series);
  }

  // Jobs
  const jobs = data.jobs || [];
  document.getElementById("jobsCount").textContent = String(jobs.length);
  renderJobs(jobs);
}

async function refreshHfCloud() {
  const r = await apiPost("/api/cloud/refresh", {});
  toast(r.ok ? "Triggered live HF Jobs API & log poll." : (r.error || "HF refresh failed"), r.ok ? "ok" : "bad");
  setTimeout(refreshAll, 1500);
}

async function connectHfJob(autoDetect) {
  const jid = (document.getElementById("hfJobIdInput")?.value || "").trim();
  toast(autoDetect ? "Detecting latest HF Job…" : `Connecting HF Job ${jid || "(auto)"}…`, "ok");
  const r = await apiPost("/api/cloud/connect", { job_id: autoDetect ? null : jid, auto_detect: autoDetect || !jid });
  if (r.ok) {
    toast(`Connected HF Job ${r.job_id} (${r.job_stage || "OK"}) — viewers synced!`, "ok");
    autoSwitchedToHfLog = false;
    refreshAll();
  } else {
    toast(r.error || "Could not connect HF Job", "bad");
  }
}

async function disconnectHfRelay() {
  const r = await apiPost("/api/cloud/disconnect", {});
  toast(r.ok ? r.message : (r.error || "Switch failed"), r.ok ? "ok" : "bad");
  refreshAll();
}

async function pullHfSnapshot() {
  const r = await apiPost("/api/cloud/pull_snapshot", { prefer_safetensors: true });
  toast(r.ok ? `HF -> 3D Neural Map snapshot pull: ${r.status}` : (r.error || "Snapshot pull failed"), r.ok ? "ok" : "bad");
  setTimeout(refreshAll, 2000);
}

function renderJobs(jobs) {
  const el = document.getElementById("jobsList");
  if (!jobs.length) {
    el.innerHTML = '<div class="brand-sub">No background jobs started in this session yet.</div>';
    return;
  }
  el.textContent = "";
  jobs.forEach((j) => {
    const cls = j.status === "done" ? "ok" : (j.status === "failed" ? "bad" : "info");
    const card = document.createElement("div");
    card.className = "hw-card";
    card.style.marginBottom = "10px";

    const head = document.createElement("div");
    head.className = "hw-head";

    const titleWrap = document.createElement("div");
    const b = document.createElement("b");
    b.textContent = String(j.title || "");
    const idSpan = document.createElement("span");
    idSpan.className = "brand-sub";
    idSpan.textContent = ` (${String(j.id || "")})`;
    titleWrap.appendChild(b);
    titleWrap.appendChild(idSpan);

    const btns = document.createElement("div");
    btns.className = "btn-row";
    const pill = document.createElement("span");
    pill.className = "pill " + cls;
    pill.textContent = String(j.status || "").toUpperCase() + (j.rc != null ? " rc=" + j.rc : "");
    const btn = document.createElement("button");
    btn.textContent = "View Full Output";
    btn.addEventListener("click", () => openJobLog(String(j.id || "")));
    btns.appendChild(pill);
    btns.appendChild(btn);

    head.appendChild(titleWrap);
    head.appendChild(btns);

    const pre = document.createElement("pre");
    pre.className = "log-console";
    pre.style.height = "110px";
    pre.textContent = (j.tail || []).join("\n") || "(waiting for output…)";

    card.appendChild(head);
    card.appendChild(pre);
    el.appendChild(card);
  });
}

function openJobLog(jid) {
  const sel = document.getElementById("logSource");
  const val = "job:" + jid;
  if (!Array.from(sel.options).some((o) => o.value === val)) {
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = "Job Output (" + jid + ")";
    sel.appendChild(opt);
  }
  sel.value = val;
  switchTab("logs");
  fetchLogs();
}

async function fetchLogs() {
  const src = document.getElementById("logSource").value;
  const lines = document.getElementById("logLines").value;
  const q = encodeURIComponent(document.getElementById("logFilter").value.trim());
  try {
    const res = await apiGet(`/api/logs?source=${encodeURIComponent(src)}&lines=${lines}&q=${q}`);
    const con = document.getElementById("logConsole");
    con.textContent = (res.lines && res.lines.length) ? res.lines.join("\n") : "(no matching lines)";
    if (document.getElementById("logAutoScroll").checked) {
      con.scrollTop = con.scrollHeight;
    }
    document.getElementById("logMeta").textContent = res.exists
      ? `${res.lines.length} shown${res.size_bytes ? " · " + (res.size_bytes / 1024).toFixed(1) + " KB" : ""}`
      : "File not created yet";
  } catch (e) {
    console.error(e);
  }
}

function copyLogs() {
  navigator.clipboard.writeText(document.getElementById("logConsole").textContent);
  toast("Copied log view to clipboard.", "ok");
}

async function fetchCheckpoints() {
  try {
    const d = await apiGet("/api/checkpoints");
    const stb = document.getElementById("statesTbody");
    stb.innerHTML = (d.states || []).map((s) =>
      `<tr><td>${escHtml(s.rel_path)}</td><td>${escHtml(s.size_gib)} GiB</td><td>${escHtml(String(s.mtime_utc || "").replace("T", " ").slice(0, 19))}</td></tr>`
    ).join("") || '<tr><td colspan="3">No .pt states found yet.</td></tr>';

    const etb = document.getElementById("exportsTbody");
    etb.innerHTML = (d.exports || []).map((e) => {
      const r = e.receipt || {};
      const smokeOk = r.faithful_cpu_smoke ? (r.faithful_cpu_smoke.ok ? "PASS" : "FAIL") : "—";
      return `<tr><td>${escHtml(e.id)}</td><td>${escHtml(e.gguf_name || "—")} (${escHtml(e.gguf_mb || "—")} MB)</td><td>${escHtml(smokeOk)}</td><td>${escHtml(d.hf_repo || "—")}</td></tr>`;
    }).join("") || '<tr><td colspan="4">No exported stages yet (first auto-stage at 0.50B, or trigger manually above).</td></tr>';

    // Update Playground dropdown
    const pg = document.getElementById("pgSource");
    const cur = pg.value;
    pg.innerHTML = '<option value="latest_pt">Latest Saved Checkpoint (.pt · CPU load)</option>';
    (d.exports || []).forEach((e) => {
      if (e.has_hf) {
        const opt = document.createElement("option");
        opt.value = e.hf_rel;
        opt.textContent = `Exported Stage: ${e.id} (HF · fast CPU load)`;
        pg.appendChild(opt);
      }
      if (e.gguf_rel) {
        const opt2 = document.createElement("option");
        opt2.value = e.gguf_rel;
        opt2.textContent = `Exported GGUF: ${e.gguf_name}`;
        pg.appendChild(opt2);
      }
    });
    if (Array.from(pg.options).some((o) => o.value === cur)) pg.value = cur;
  } catch (e) {
    console.error(e);
  }
}

async function controlCoord(action) {
  if ((action === "stop" || action === "restart") && !confirm(`Really ${action.toUpperCase()} the live Main RTX 5070 Ti Coordinator?`)) {
    return;
  }
  const r = await apiPost("/api/control/coordinator", { action });
  toast(r.ok ? r.message : (r.error || "Action failed"), r.ok ? "ok" : "bad");
  setTimeout(refreshAll, 1200);
}

async function controlNode1(action) {
  if ((action === "stop" || action === "restart") && !confirm(`Really ${action.toUpperCase()} the live Node1 RX 9060 XT Worker?`)) {
    return;
  }
  const r = await apiPost("/api/control/node1", { action });
  if (action === "health") {
    toast(r.ok ? `Node1 healthy · Free RAM ${r.node1.free_ram_gb} GB · WHEA 4h=${r.node1.display_whea_4h}` : "Node1 unreachable", r.ok ? "ok" : "bad");
  } else {
    toast(r.ok ? r.message : (r.error || "Node1 action failed"), r.ok ? "ok" : "bad");
  }
  setTimeout(refreshAll, 1200);
}

async function triggerExport() {
  const upload = document.getElementById("expUploadHf").checked;
  const outtype = document.getElementById("expOuttype").value;
  const stage_label = document.getElementById("expStageLabel").value.trim();
  const r = await apiPost("/api/control/export", { outtype, skip_upload: !upload, stage_label });
  if (r.ok) {
    toast(`Started CPU-only export job (${r.job.id}) — 0 MB GPU VRAM.`, "ok");
    openJobLog(r.job.id);
    refreshAll();
  } else {
    toast(r.error || "Export failed", "bad");
  }
}

async function runStage2Dryrun() {
  const pre = document.getElementById("stage2Out");
  pre.style.display = "block";
  pre.textContent = "Running Stage 2 HF rtx-pro-6000 dry-run preview ($0)…";
  const r = await apiPost("/api/control/stage2_dryrun", {});
  pre.textContent = r.output || r.error || "No output.";
}

function setPreset(key) {
  document.getElementById("pgPrompt").value = PRESETS[key] || "";
}

async function runPlayground() {
  const btn = document.getElementById("pgRunBtn");
  const out = document.getElementById("pgOutput");
  const stats = document.getElementById("pgStats");
  btn.disabled = true;
  stats.textContent = "Loading model on CPU (0 MB GPU)…";
  out.textContent = "Generating on CPU — first load of a 1B checkpoint takes ~10-20s on CPU, zero GPU VRAM touched…";
  try {
    const r = await apiPost("/api/playground/generate", {
      source: document.getElementById("pgSource").value,
      engine: document.getElementById("pgEngine").value,
      prompt: document.getElementById("pgPrompt").value,
      max_new_tokens: Number(document.getElementById("pgMaxTok").value || 48),
      temperature: Number(document.getElementById("pgTemp").value || 0),
    });
    if (r.ok) {
      out.textContent = document.getElementById("pgPrompt").value + (r.output || "");
      stats.textContent = `${r.engine} · ${r.generated_tokens ?? "?"} tok @ ${r.tok_per_s ?? "?"} tok/s (load ${r.load_s ?? r.wall_s}s) · 0 MB GPU`;
      toast("CPU generation complete (0 MB GPU VRAM).", "ok");
    } else {
      out.textContent = "ERROR: " + (r.error || "Generation failed");
      stats.textContent = "Failed";
      toast(r.error || "Generation failed", "bad");
    }
  } finally {
    btn.disabled = false;
  }
}

async function refreshAll() {
  try {
    const data = await apiGet("/api/status");
    applyStatus(data);
    if (currentTab === "logs") await fetchLogs();
    if (currentTab === "checkpoints") await fetchCheckpoints();
  } catch (e) {
    console.error("poll error", e);
  }
}

refreshAll();
fetchCheckpoints();
pollTimer = setInterval(() => {
  if (!pollPaused) refreshAll();
}, 3000);
