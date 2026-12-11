let CSRF = window.__ORRERY_CSRF__ || "";
let pollPaused = false;
let pollTimer = null;
let currentTab = "logs";
let lastStatus = null;
let autoSwitchedToHfLog = false;
let lastLogKey = null;
let lossChart = null;
let tpsChart = null;
let lastRecipeKey = null;
let pgExports = [];          // last /api/checkpoints export list, for the playground guard
let pgBusy = false;          // a playground generation is running
let pollInFlight = false;    // a /api/status poll (fetch + render) is running
let pollRerunWanted = false; // an explicit refresh arrived while one was in flight
const pollHistory = [];

const PRESETS = {
  python: 'def fibonacci(n: int) -> int:\n    """Return the nth Fibonacci number."""\n',
  rust: "pub fn binary_search(slice: &[i32], target: i32) -> Option<usize> {\n",
  cpp: "template <typename T>\nconstexpr T clamp_val(T v, T lo, T hi) {\n",
  bash: "#!/usr/bin/env bash\nset -euo pipefail\n# Archive directory $1 to $2\n",
};

// Fallback model spec. Neither dashboard server puts architecture fields in /api/status, so
// this mirrors the exported HF config of the live run:
//   <run_dir>/exports/1b-stage-2.25B-relay/hf/config.json   (run_dir = /api/status .run_dir)
// Two entries are not config.json keys: `reported_params` is the parameter count the export
// reports for this preset (zero-core-1b-gqa), and `qk_norm` is unconditional in GroupedQueryAttention
// (q_norm / k_norm RMSNorm over head_dim in the export's modeling_orrery.py).
const MODEL_SPEC_FALLBACK = {
  source: "exports/1b-stage-2.25B-relay/hf/config.json",
  name: "zero-core-1b-gqa",
  architecture: "OrreryForCausalLM",
  reported_params: 968973331,
  dtype: "bfloat16",
  num_hidden_layers: 20,
  layer_type: "gqa",
  hidden_size: 2048,
  intermediate_size: 5632,
  mlp_act: "swiglu",
  num_experts: 1,
  num_attention_heads: 16,
  num_key_value_heads: 4,
  head_dim: 128,
  rms_norm_eps: 1e-6,
  qk_norm: true,
  rope_theta: 10000,
  attn_value_residual: true,
  intra_doc_mask: true,
  tie_word_embeddings: true,
  vocab_size: 32768,
  max_position_embeddings: 32768,
  residual_init: "scaled",
  use_chunked_ce: true,
  chunked_ce_size: 1024,
  logit_softcap: 0,
  mtp_steps: 0,
};

const PREFS_KEY = "orrery.dashboard.prefs.v1";
const savedPrefs = loadPrefs();
const prefs = Object.assign({ ema: true, log: false, range: "all" }, savedPrefs);
// False until the user picks a range (now or in an earlier visit). While false the loss chart
// opens on the relay range whenever one exists, otherwise on the full range.
let rangeChosen = Object.prototype.hasOwnProperty.call(savedPrefs, "range");
const EMA_SPAN = 20;        // points, per series segment
const RECENT_POINTS = 160;  // "Recent" range = this many newest train points

/* ───────────────────────── basics ───────────────────────── */

function $(id) {
  return document.getElementById(id);
}

function setText(id, text) {
  const el = $(id);
  if (el) el.textContent = text;
}

function mk(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined && text !== null) el.textContent = String(text);
  return el;
}

function num(v) {
  if (v === null || v === undefined || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function safe(label, fn) {
  try {
    return fn();
  } catch (e) {
    console.error("[orrery] " + label + " failed", e);
    return undefined;
  }
}

function loadPrefs() {
  try {
    const raw = window.localStorage.getItem(PREFS_KEY);
    const p = raw ? JSON.parse(raw) : {};
    const out = {};
    if (typeof p.ema === "boolean") out.ema = p.ema;
    if (typeof p.log === "boolean") out.log = p.log;
    if (p.range === "all" || p.range === "relay" || p.range === "recent") out.range = p.range;
    return out;
  } catch (e) {
    return {};
  }
}

function savePrefs() {
  try {
    // The range is only stored once the user has picked one, so the relay default keeps applying.
    const out = { ema: prefs.ema, log: prefs.log };
    if (rangeChosen) out.range = prefs.range;
    window.localStorage.setItem(PREFS_KEY, JSON.stringify(out));
  } catch (e) {
    /* storage unavailable: prefs last for this page load only */
  }
}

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

// The only external link the dashboard renders is the HF job page, so it is pinned to the
// huggingface.co origin. The "/" straight after the host rules out userinfo ("huggingface.co@x"),
// look-alike hosts ("huggingface.co.x") and explicit ports.
function safeHfUrl(url) {
  const s = safeHttpsUrl(url);
  return /^https:\/\/huggingface\.co\/[^\\]*$/i.test(s) ? s : "";
}

// Missing telemetry renders as an em dash, never as 0 or a built-in default.
function orDash(v) {
  return v === null || v === undefined || v === "" || (typeof v === "number" && !Number.isFinite(v)) ? "—" : String(v);
}

function fmtUsd(v) {
  const n = num(v);
  return n === null ? "—" : "$" + fmtNum(n, 2);
}

function fmtNum(v, dec = 0) {
  if (v === null || v === undefined || v === "" || !Number.isFinite(Number(v))) return "—";
  return Number(v).toLocaleString(undefined, { maximumFractionDigits: dec, minimumFractionDigits: dec });
}

function fmtTok(n) {
  if (!n && n !== 0) return "—";
  if (n >= 1e9) return (n / 1e9).toFixed(3) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
  return String(n);
}

function fmtK(v) {
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toFixed(a % 1e6 === 0 ? 0 : 1) + "M";
  if (a >= 1e3) return (v / 1e3).toFixed(a % 1e3 === 0 ? 0 : 1) + "k";
  return String(Math.round(v * 100) / 100);
}

// Axis labels for step counts: compact (12.6k) for coarse ticks, exact for fine ones so
// neighbouring ticks never collapse to the same label.
function fmtAxisStep(v, step) {
  return step >= 1000 || (step >= 100 && v % 1000 === 0) ? fmtK(v) : fmtNum(v, 0);
}

function fmtEta(hours) {
  const h = num(hours);
  if (h === null) return "—";
  if (h < 1) return Math.max(1, Math.round(h * 60)) + " min";
  if (h < 48) return h.toFixed(1) + " h";
  return (h / 24).toFixed(1) + " d";
}

function fmtAge(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "";
  if (sec < 90) return Math.round(sec) + "s ago";
  if (sec < 5400) return Math.round(sec / 60) + "m ago";
  return (sec / 3600).toFixed(1) + "h ago";
}

/* Node1 card. Two independent sources describe Node1: the SSH probe (`data.node1`, needs
   ORRERY_NODE1_SSH_HOST on the dashboard server) and the DiLoCo sync rows of metrics.jsonl
   (`metrics.sync_series`, the same rows the tok/s chart draws). Without an SSH host nothing is probed, so
   the card says the status is not configured and never "unreachable" or "stopped"; a configured host that
   does not answer stays UNREACHABLE. Both helpers are pure and return plain text (never HTML). */
const NODE1_EVIDENCE_ROUNDS = 5;
const NODE1_UNCONFIGURED_NOTE = "Node1 status not configured: set ORRERY_NODE1_SSH_HOST (see start_dashboard.ps1).";
const NODE1_CONTROLS_OFF = "Disabled: the dashboard has no SSH host for Node1 (ORRERY_NODE1_SSH_HOST is not set).";

function node1SyncEvidence(syncSeries, nowMs) {
  const rounds = (Array.isArray(syncSeries) ? syncSeries : [])
    .filter((r) => r && typeof r === "object")
    .slice(-NODE1_EVIDENCE_ROUNDS);
  if (!rounds.length) return null;
  const contributing = rounds.filter((r) => Number(r.remote_tokens) > 0);
  const last = contributing.length ? contributing[contributing.length - 1] : null;
  const at = last && last.time_utc ? Date.parse(last.time_utc) : NaN;
  return {
    rounds: rounds.length,
    contributing: contributing.length,
    version: last && last.version !== undefined && last.version !== null ? last.version : null,
    ageSec: Number.isFinite(at) && Number.isFinite(nowMs) ? Math.max(0, (nowMs - at) / 1000) : null,
  };
}

function node1EvidenceText(ev) {
  if (!ev) return "";
  const span = ev.rounds === 1 ? "the last DiLoCo sync" : `the last ${ev.rounds} DiLoCo syncs`;
  if (!ev.contributing) return `From metrics: no Node1 tokens in ${span}.`;
  const latest = [ev.version !== null ? "v" + ev.version : "", ev.ageSec !== null ? fmtAge(ev.ageSec) : ""].filter(Boolean);
  const share = ev.rounds === 1 ? span : `${ev.contributing} of ${span}`;
  return `From metrics: Node1 contributed tokens in ${share}${latest.length ? ` (latest ${latest.join(", ")})` : ""}.`;
}

function node1CardView(n1, syncSeries, isCloud, nowMs) {
  const n = n1 && typeof n1 === "object" ? n1 : {};
  const evidence = node1EvidenceText(node1SyncEvidence(syncSeries, nowMs));
  const view = { pill: "", cls: "pill", pillTitle: "", note: "", noteTitle: "", evidence: "", controlsOff: false, controlsTitle: "" };
  if (n.status === "unconfigured") {
    view.pill = "STATUS NOT CONFIGURED";
    view.pillTitle = "No SSH host is set, so Node1 is not probed. This says nothing about whether the worker is running.";
    view.note = (n.status_detail ? String(n.status_detail) : NODE1_UNCONFIGURED_NOTE) + " Controls are off until then.";
    view.evidence = evidence;
    view.controlsOff = true;
    view.controlsTitle = NODE1_CONTROLS_OFF;
  } else if (!n.reachable) {
    if (n.status === "initializing") {
      view.pill = "PROBING…";
      view.cls = "pill warn";
    } else {
      view.pill = "UNREACHABLE";
      view.cls = "pill warn";
      view.note = "SSH probe of Node1 failed: the configured host did not answer.";
      view.noteTitle = n.ssh_err ? String(n.ssh_err) : "";
      view.evidence = evidence;
    }
  } else if (n.worker_running) {
    view.pill = "CONNECTED";
    view.cls = "pill ok";
  } else if (isCloud) {
    view.pill = "PAUSED · RELAY";
    view.cls = "pill info";
    view.pillTitle = "Paused while the HF cloud relay trains";
  } else {
    view.pill = "STOPPED";
    view.cls = "pill bad";
  }
  return view;
}

/* Freshness of the HF relay. The bridge reports five separate clocks: the last poll attempt, the last backend
   answer, the last observed step advance, the last checkpoint upload and the last eval. A poll is not
   progress, so the line under "Last Update" is built from the step advance and the backend answer, and the
   poll time only appears in the tooltip. Pure: `nowMs` is passed in. Returns plain text (never HTML). */
const PROGRESS_STATES = ["running", "stale", "stopped", "unknown"];
function relayFreshness(cr, nowMs) {
  const r = cr && typeof cr === "object" ? cr : {};
  const ageOf = (iso) => {
    const ts = typeof iso === "string" ? Date.parse(iso) : NaN;
    return Number.isFinite(ts) ? Math.max(0, (nowMs - ts) / 1000) : null;
  };
  const status = PROGRESS_STATES.includes(r.progress_status) ? r.progress_status : "unknown";
  const pollAge = ageOf(r.last_poll_at || r.polled_utc);
  const okAge = ageOf(r.last_backend_success_at);
  const stepAge = ageOf(r.last_step_advanced_at);
  const backendDown = !!r.api_error || r.backend_ok === false;

  let sub;
  if (backendDown) sub = "HF backend failing · " + (okAge !== null ? "last OK " + fmtAge(okAge) : "never answered");
  else if (status === "stopped") sub = "Job stopped" + (stepAge !== null ? " · last step " + fmtAge(stepAge) : "");
  else if (status === "stale") sub = "No new step · " + (stepAge !== null ? fmtAge(stepAge) : "—");
  else if (status === "running" && stepAge !== null) sub = "Step advanced " + fmtAge(stepAge);
  else sub = (pollAge !== null ? "HF poll " + fmtAge(pollAge) : "HF poll —") + " · no step observed";

  const when = (iso, age) => (age === null ? "—" : new Date(Date.parse(iso)).toLocaleTimeString() + " (" + fmtAge(age) + ")");
  const reason = typeof r.progress_status_reason === "string" && r.progress_status_reason ? " (" + r.progress_status_reason + ")" : "";
  const stepNo = (v) => (num(v) !== null ? " · step " + num(v) : "");
  const lines = [
    "Training progress: " + status + reason,
    "Last step advance: " + when(r.last_step_advanced_at, stepAge),
    "Last HF backend answer: " + when(r.last_backend_success_at, okAge),
    "Last poll attempt: " + when(r.last_poll_at || r.polled_utc, pollAge),
    "Last checkpoint upload: " + when(r.last_checkpoint_uploaded_at, ageOf(r.last_checkpoint_uploaded_at)) +
      (num(r.last_checkpoint_step) !== null ? " · cloud step " + num(r.last_checkpoint_step) : ""),
    "Last eval: " + when(r.last_eval_at, ageOf(r.last_eval_at)) + stepNo(r.last_eval_step),
  ];
  if (r.api_error) lines.push("Backend error: " + String(r.api_error));
  return {
    status,
    backendDown,
    warn: backendDown || status === "stale",
    sub,
    title: lines.join("\n").replace(/[<>]/g, ""),
    pillSuffix: backendDown ? " · NO BACKEND" : (status === "stale" ? " · STALE" : ""),
    stepAge,
    okAge,
  };
}

function median(values) {
  const s = values.filter(Number.isFinite).slice().sort((a, b) => a - b);
  if (!s.length) return null;
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function quantile(sorted, q) {
  if (!sorted.length) return NaN;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

// Bias-corrected exponential moving average (span in points), so the first samples of a
// segment are not dragged toward zero.
function emaSeries(values, span) {
  const a = 2 / (span + 1);
  let e = 0, w = 0;
  return values.map((v) => {
    e = (1 - a) * e + a * v;
    w = (1 - a) * w + a;
    return e / w;
  });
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

/* ───────────────────────── theme ───────────────────────── */

function cssVar(name, fallback) {
  try {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  } catch (e) {
    return fallback;
  }
}

function hexOr(v, fallback) {
  return /^#[0-9a-f]{6}$/i.test(String(v)) ? String(v) : fallback;
}

const C = {
  local: hexOr(cssVar("--c-local", ""), "#38bdf8"),
  cloud: hexOr(cssVar("--c-cloud", ""), "#fbbf24"),
  val: hexOr(cssVar("--c-val", ""), "#34d399"),
  node1: hexOr(cssVar("--c-node1", ""), "#a78bfa"),
  rose: hexOr(cssVar("--rose", ""), "#fb7185"),
  text: hexOr(cssVar("--text", ""), "#e8eef8"),
  muted: hexOr(cssVar("--muted", ""), "#93a4bb"),
  dim: hexOr(cssVar("--dim", ""), "#7f90a8"),
  inset: hexOr(cssVar("--inset", ""), "#05080d"),
  grid: "rgba(148, 170, 200, 0.10)",
  gridFaint: "rgba(148, 170, 200, 0.05)",
  axis: "rgba(148, 170, 200, 0.28)",
};
const FONT_MONO = cssVar("--font-mono", '"Cascadia Mono", Consolas, monospace');

function rgba(hex, alpha) {
  const h = hexOr(hex, "#808080");
  const r = parseInt(h.slice(1, 3), 16), g = parseInt(h.slice(3, 5), 16), b = parseInt(h.slice(5, 7), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/* ───────────────────────── scales ───────────────────────── */

function niceStep(raw) {
  if (!(raw > 0) || !Number.isFinite(raw)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  const n = f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10;
  return n * p;
}

function tickList(lo, step, count) {
  const out = [];
  for (let i = 0; i <= count; i++) out.push(Number((lo + i * step).toPrecision(12)));
  return out;
}

function niceScale(min, max, target) {
  if (!(max > min)) {
    const pad = Math.abs(min) * 0.05 || 0.5;
    min -= pad;
    max += pad;
  }
  const step = niceStep((max - min) / Math.max(1, target || 5));
  const lo = Math.floor(min / step + 1e-9) * step;
  const hi = Math.ceil(max / step - 1e-9) * step;
  const count = Math.max(1, Math.round((hi - lo) / step));
  return { min: lo, max: lo + count * step, step, ticks: tickList(lo, step, count) };
}

// A nice scale with exactly `intervals` steps, so a secondary axis shares the primary gridlines.
function alignedScale(min, max, intervals) {
  if (!(max > min)) {
    const pad = Math.abs(min) * 0.05 || 0.05;
    min -= pad;
    max += pad;
  }
  const n = Math.max(1, intervals);
  let step = niceStep((max - min) / n);
  for (let i = 0; i < 12; i++) {
    const lo = Math.floor(min / step + 1e-9) * step;
    if (lo + step * n >= max - step * 1e-9) {
      return { min: lo, max: lo + step * n, step, ticks: tickList(lo, step, n) };
    }
    step = niceStep(step * 1.01);
  }
  const lo = Math.floor(min / step) * step;
  return { min: lo, max: lo + step * n, step, ticks: tickList(lo, step, n) };
}

function stepDecimals(step) {
  let d = 0;
  while (d < 6 && Math.abs(step * Math.pow(10, d) - Math.round(step * Math.pow(10, d))) > 1e-9) d++;
  return d;
}

function logTicks(lo, hi) {
  const out = [];
  for (let k = Math.floor(Math.log10(lo)); k <= Math.ceil(Math.log10(hi)); k++) {
    [1, 2, 5].forEach((m) => {
      const v = m * Math.pow(10, k);
      if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
    });
  }
  if (out.length >= 3) return out;
  return niceScale(lo, hi, 5).ticks.filter((v) => v > 0 && v >= lo && v <= hi);
}

/* ───────────────────────── canvas chart core ───────────────────────── */

// Ownership: each chart owns one <canvas>, one tooltip <div> and one empty-state <div> inside
// its box; `data` is replaced wholesale on every status poll. Main thread only.
// `describe(data)` returns the text alternative for the canvas (role="img" + aria-label).
function makeChart(boxId, paint, describe) {
  const box = $(boxId);
  if (!box) return null;
  box.textContent = "";
  const canvas = document.createElement("canvas");
  canvas.className = "chart-canvas";
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", describe ? describe(null) : "Chart");
  const tip = mk("div", "chart-tip");
  tip.hidden = true;
  const empty = mk("div", "chart-empty");
  empty.hidden = true;
  box.appendChild(canvas);
  box.appendChild(tip);
  box.appendChild(empty);
  const ctx = canvas.getContext ? canvas.getContext("2d") : null;
  const ch = { box, canvas, tip, empty, ctx, w: 0, h: 0, hover: null, data: null, raf: 0 };
  ch.redraw = function () {
    if (ch.raf) return;
    ch.raf = requestAnimationFrame(() => {
      ch.raf = 0;
      drawChart(ch, paint);
    });
  };
  ch.setData = function (data) {
    ch.data = data;
    if (describe) {
      const label = safe("chart description", () => describe(data));
      if (label) canvas.setAttribute("aria-label", label);
    }
    ch.redraw();
  };
  canvas.addEventListener("mousemove", (e) => {
    const r = canvas.getBoundingClientRect();
    ch.hover = { x: e.clientX - r.left, y: e.clientY - r.top };
    ch.redraw();
  });
  canvas.addEventListener("mouseleave", () => {
    ch.hover = null;
    ch.redraw();
  });
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => ch.redraw()).observe(box);
  } else {
    window.addEventListener("resize", () => ch.redraw());
  }
  return ch;
}

function drawChart(ch, paint) {
  if (!ch.ctx) return;
  const w = Math.floor(ch.box.clientWidth), h = Math.floor(ch.box.clientHeight);
  if (w < 60 || h < 60) return;
  const dpr = Math.min(3, Math.max(1, window.devicePixelRatio || 1));
  const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
  if (ch.canvas.width !== pw || ch.canvas.height !== ph) {
    ch.canvas.width = pw;
    ch.canvas.height = ph;
  }
  const ctx = ch.ctx;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ch.w = w;
  ch.h = h;
  let res;
  try {
    res = paint(ch, ctx, w, h) || {};
  } catch (e) {
    console.error("[orrery] chart paint failed", e);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    res = { empty: "Chart could not be drawn — see the browser console." };
  }
  if (res.empty) {
    ch.empty.textContent = res.empty;
    ch.empty.hidden = false;
  } else {
    ch.empty.hidden = true;
  }
  showTip(ch, res.empty ? null : res.tip);
}

function showTip(ch, tip) {
  const t = ch.tip;
  if (!tip) {
    t.hidden = true;
    return;
  }
  t.textContent = "";
  t.appendChild(mk("div", "chart-tip-head", tip.title));
  tip.rows.forEach((r) => {
    const row = mk("div", "chart-tip-row");
    const sw = mk("i", "swatch");
    sw.style.background = r.color || "transparent";
    row.appendChild(sw);
    row.appendChild(mk("span", "k", r.label));
    row.appendChild(mk("b", "v", r.value));
    t.appendChild(row);
  });
  t.hidden = false;
  const tw = t.offsetWidth, th = t.offsetHeight;
  let x = tip.x + 14;
  if (x + tw > ch.w - 4) x = tip.x - 14 - tw;
  if (x < 4) x = 4;
  const y = Math.max(4, Math.min(ch.h - th - 4, tip.y - th / 2));
  t.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
}

function crisp(v) {
  return Math.round(v) + 0.5;
}

function hLine(ctx, x0, x1, y) {
  ctx.beginPath();
  ctx.moveTo(x0, crisp(y));
  ctx.lineTo(x1, crisp(y));
  ctx.stroke();
}

function vLine(ctx, x, y0, y1) {
  ctx.beginPath();
  ctx.moveTo(crisp(x), y0);
  ctx.lineTo(crisp(x), y1);
  ctx.stroke();
}

function setFont(ctx, px, weight) {
  ctx.font = `${weight || 400} ${px}px ${FONT_MONO}`;
}

function strokePath(ctx, pts, sx, sy, key) {
  if (pts.length < 2) return;
  ctx.beginPath();
  for (let i = 0; i < pts.length; i++) {
    const X = sx(pts[i].step), Y = sy(pts[i][key]);
    if (i === 0) ctx.moveTo(X, Y);
    else ctx.lineTo(X, Y);
  }
  ctx.stroke();
}

// Small label with an opaque backing so it stays readable over series lines.
function tagLabel(ctx, text, x, y, color, align) {
  setFont(ctx, 10, 600);
  const tw = ctx.measureText(text).width;
  const left = align === "right" ? x - tw - 8 : x;
  ctx.fillStyle = rgba(C.inset, 0.86);
  ctx.fillRect(left, y - 8, tw + 8, 15);
  ctx.fillStyle = color;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(text, left + 4, y);
}

/* ───────────────────────── loss / val_bpb chart ───────────────────────── */

function prepLossData(trainSeries, evalSeries, cr) {
  const local = [], cloud = [];
  (trainSeries || []).forEach((d) => {
    if (!d) return;
    const step = num(d.step), loss = num(d.loss);
    if (step === null || loss === null) return;
    const isCloudPt = d.source === "hf_cloud";
    (isCloudPt ? cloud : local).push({ step, loss, ema: loss, cloud: isCloudPt, tokens: num(d.tokens) });
  });
  [local, cloud].forEach((seg) => {
    seg.sort((a, b) => a.step - b.step);
    const e = emaSeries(seg.map((p) => p.loss), EMA_SPAN);
    seg.forEach((p, i) => { p.ema = e[i]; });
  });
  const all = local.concat(cloud).sort((a, b) => a.step - b.step);
  const evals = [];
  (evalSeries || []).forEach((e) => {
    if (!e) return;
    const step = num(e.step), bpb = num(e.val_bpb);
    if (step === null || bpb === null) return;
    evals.push({ step, bpb, valLoss: num(e.val_loss), cloud: e.source === "hf_cloud" });
  });
  evals.sort((a, b) => a.step - b.step);
  const relay = cr && cr.configured ? cr : {};
  const handoff = num(relay.handoff_step);
  return {
    local, cloud, all, evals,
    // Separate traces: the local and HF cloud evals are never joined across the handoff.
    evalsLocal: evals.filter((e) => !e.cloud),
    evalsCloud: evals.filter((e) => e.cloud),
    minStep: all.length ? all[0].step : 0,
    maxStep: all.length ? all[all.length - 1].step : 1,
    handoff,
    handoffTokens: num(relay.handoff_tokens),
    cloudStart: handoff !== null ? handoff : (cloud.length ? cloud[0].step : null),
  };
}

function relayRangeAvailable(D) {
  return !!D && D.handoff !== null && D.handoff < D.maxStep;
}

// The range the loss chart actually shows: the user's choice when there is one (falling back
// to the full range if "relay" is chosen but no relay exists), else relay-if-available.
function activeLossRange(D) {
  const relayOk = relayRangeAvailable(D);
  if (!rangeChosen) return relayOk ? "relay" : "all";
  return prefs.range === "relay" && !relayOk ? "all" : prefs.range;
}

function lossSummary(D) {
  if (!D || D.all.length < 2) return "Training loss and held-out val_bpb by step: waiting for training steps.";
  const last = D.all[D.all.length - 1];
  const parts = [
    `Training loss and held-out val_bpb by step, steps ${fmtNum(D.minStep, 0)} to ${fmtNum(D.maxStep, 0)}`,
    `latest loss ${last.loss.toFixed(4)} at step ${fmtNum(last.step, 0)} on ${last.cloud ? "the HF cloud relay" : "the local 2-GPU run"}`,
  ];
  if (D.evals.length) {
    const e = D.evals[D.evals.length - 1];
    parts.push(`${D.evals.length} held-out evals, latest val_bpb ${e.bpb.toFixed(4)} at step ${fmtNum(e.step, 0)}`);
  } else {
    parts.push("no held-out evals yet");
  }
  if (D.handoff !== null) parts.push(`HF relay handoff at step ${fmtNum(D.handoff, 0)}`);
  return parts.join("; ") + ".";
}

function tpsSummary(D) {
  if (!D) return "Throughput chart: waiting for samples.";
  if (D.mode === "cloud") {
    const pts = D.points || [];
    if (pts.length < 2) return "HF cloud GPU throughput: waiting for samples.";
    return `HF cloud GPU throughput in tokens per second over ${pts.length} samples: ` +
      `median ${fmtNum(D.median, 0)}, latest ${fmtNum(pts[pts.length - 1].tok, 0)}` +
      (D.localBaseline ? `; local 2-GPU baseline ${fmtNum(D.localBaseline, 0)}` : "") + ".";
  }
  const rounds = D.rounds || [];
  if (!rounds.length) return "Committed tokens per second per DiLoCo sync round: waiting for sync rounds.";
  return `Committed tokens per second over the last ${rounds.length} DiLoCo sync rounds: ` +
    `median ${fmtNum(D.median, 0)}, latest ${fmtNum(rounds[rounds.length - 1].total, 0)}.`;
}

function paintLoss(ch, ctx, w, h) {
  const D = ch.data;
  if (!D || D.all.length < 2) return { empty: "Waiting for training steps…" };

  const padL = 50, padR = 56, padT = 24, padB = 36;
  const x0 = padL, x1 = w - padR, y0 = padT, y1 = h - padB;
  if (x1 - x0 < 80 || y1 - y0 < 60) return {};

  // x domain
  const maxX = D.maxStep;
  let minX = D.minStep;
  const range = activeLossRange(D);
  if (range === "recent") {
    minX = D.all[Math.max(0, D.all.length - RECENT_POINTS)].step;
  } else if (range === "relay") {
    minX = Math.max(D.minStep, D.handoff - (maxX - D.handoff) * 0.06);
  }
  if (maxX - minX < 1) minX = maxX - 1;
  let vis = D.all.filter((p) => p.step >= minX);
  if (vis.length < 2) vis = D.all.slice(-2);
  const sx = (step) => x0 + ((step - minX) / (maxX - minX)) * (x1 - x0);

  // left axis: loss. With EMA on, raw outliers are clipped to the p2–p98 band so the trend
  // is readable; the raw trace is still drawn (faded) and simply runs off the plot.
  const raw = vis.map((p) => p.loss);
  let lo, hi;
  if (prefs.ema) {
    const sorted = raw.slice().sort((a, b) => a - b);
    const em = vis.map((p) => p.ema);
    lo = Math.min(quantile(sorted, 0.02), Math.min.apply(null, em));
    hi = Math.max(quantile(sorted, 0.98), Math.max.apply(null, em));
  } else {
    lo = Math.min.apply(null, raw);
    hi = Math.max.apply(null, raw);
  }
  let left, sy;
  if (prefs.log) {
    lo = Math.max(lo, 1e-3) / 1.06;
    hi = Math.max(hi, lo * 1.2) * 1.06;
    const l0 = Math.log10(lo), l1 = Math.log10(hi);
    left = { min: lo, max: hi, ticks: logTicks(lo, hi), log: true };
    sy = (v) => y1 - ((Math.log10(Math.max(v, 1e-6)) - l0) / (l1 - l0)) * (y1 - y0);
  } else {
    const pad = (hi - lo) * 0.08 || 0.05;
    left = niceScale(Math.max(0, lo - pad), hi + pad, Math.max(3, Math.min(6, Math.floor((y1 - y0) / 44))));
    sy = (v) => y1 - ((v - left.min) / (left.max - left.min)) * (y1 - y0);
  }

  // right axis: val_bpb, sharing the left gridlines when the left axis is linear
  const visEvals = D.evals.filter((e) => e.step >= minX && e.step <= maxX);
  let right = null, sy2 = null;
  if (visEvals.length) {
    const bv = visEvals.map((e) => e.bpb);
    let blo = Math.min.apply(null, bv), bhi = Math.max.apply(null, bv);
    const bpad = (bhi - blo) * 0.12 || 0.02;
    blo -= bpad;
    bhi += bpad;
    right = left.log ? niceScale(blo, bhi, 4) : alignedScale(blo, bhi, left.ticks.length - 1);
    sy2 = (v) => y1 - ((v - right.min) / (right.max - right.min)) * (y1 - y0);
  }

  // cloud relay band
  const hasCloudBand = D.cloudStart !== null && D.cloudStart < maxX;
  if (hasCloudBand) {
    const bx = Math.max(x0, sx(D.cloudStart));
    const grad = ctx.createLinearGradient(0, y0, 0, y1);
    grad.addColorStop(0, rgba(C.cloud, 0.09));
    grad.addColorStop(1, rgba(C.cloud, 0.015));
    ctx.fillStyle = grad;
    ctx.fillRect(bx, y0, x1 - bx, y1 - y0);
  }

  // grid + axes
  ctx.lineWidth = 1;
  setFont(ctx, 10.5);
  ctx.textBaseline = "middle";
  const ld = left.log ? 0 : stepDecimals(left.step);
  left.ticks.forEach((t) => {
    const y = sy(t);
    ctx.strokeStyle = C.grid;
    hLine(ctx, x0, x1, y);
    ctx.fillStyle = C.muted;
    ctx.textAlign = "right";
    ctx.fillText(left.log ? String(Number(t.toPrecision(3))) : t.toFixed(ld), x0 - 8, y);
  });
  if (right) {
    const rd = stepDecimals(right.step);
    right.ticks.forEach((t) => {
      const y = sy2(t);
      ctx.strokeStyle = rgba(C.val, 0.5);
      hLine(ctx, x1, x1 + 4, y);
      ctx.fillStyle = rgba(C.val, 0.9);
      ctx.textAlign = "left";
      ctx.fillText(t.toFixed(Math.max(2, rd)), x1 + 8, y);
    });
  }
  const xs = niceScale(minX, maxX, Math.max(3, Math.floor((x1 - x0) / 96)));
  ctx.textBaseline = "top";
  ctx.textAlign = "center";
  xs.ticks.forEach((t) => {
    if (t < minX || t > maxX) return;
    const x = sx(t);
    ctx.strokeStyle = C.gridFaint;
    vLine(ctx, x, y0, y1);
    ctx.fillStyle = C.muted;
    ctx.fillText(fmtAxisStep(t, xs.step), x, y1 + 8);
  });
  ctx.strokeStyle = C.axis;
  hLine(ctx, x0, x1, y1);
  setFont(ctx, 9.5, 600);
  ctx.textBaseline = "alphabetic";
  ctx.fillStyle = C.dim;
  ctx.textAlign = "right";
  ctx.fillText(left.log ? "LOSS · LOG" : "LOSS", x0 - 8, 13);
  if (right) {
    ctx.textAlign = "left";
    ctx.fillStyle = rgba(C.val, 0.8);
    ctx.fillText("VAL_BPB", x1 + 8, 13);
  }
  ctx.textAlign = "right";
  ctx.fillStyle = C.dim;
  ctx.fillText("STEP", x1, h - 4);

  // series (clipped to the plot)
  ctx.save();
  ctx.beginPath();
  ctx.rect(x0, y0, x1 - x0, y1 - y0);
  ctx.clip();
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  [[D.local, C.local], [D.cloud, C.cloud]].forEach((pair) => {
    const seg = pair[0], color = pair[1];
    if (!seg.length) return;
    if (prefs.ema) {
      ctx.strokeStyle = rgba(color, 0.3);
      ctx.lineWidth = 1;
      strokePath(ctx, seg, sx, sy, "loss");
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      strokePath(ctx, seg, sx, sy, "ema");
    } else {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      strokePath(ctx, seg, sx, sy, "loss");
    }
  });
  if (right) {
    // Local and HF cloud evals are separate traces; nothing is drawn across the handoff.
    ctx.strokeStyle = rgba(C.val, 0.75);
    ctx.lineWidth = 1.4;
    strokePath(ctx, D.evalsLocal, sx, sy2, "bpb");
    strokePath(ctx, D.evalsCloud, sx, sy2, "bpb");
    visEvals.forEach((e) => {
      ctx.beginPath();
      ctx.arc(sx(e.step), sy2(e.bpb), 3.4, 0, Math.PI * 2);
      ctx.fillStyle = C.val;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = e.cloud ? C.cloud : C.inset;
      ctx.stroke();
    });
  }
  ctx.restore();

  // relay handoff marker
  if (D.handoff !== null && D.handoff >= minX && D.handoff <= maxX) {
    const hx = sx(D.handoff);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = rgba(C.cloud, 0.85);
    ctx.lineWidth = 1;
    vLine(ctx, hx, y0 - 4, y1);
    ctx.restore();
    const label = "HF RELAY HANDOFF" + (D.handoffTokens ? " · " + fmtTok(D.handoffTokens) + " tok" : "") + " · s" + fmtNum(D.handoff, 0);
    const onRight = hx > (x0 + x1) / 2;
    tagLabel(ctx, label, onRight ? hx - 5 : hx + 5, y0 + 10, C.cloud, onRight ? "right" : "left");
  }

  // hover crosshair + readout
  let tip = null;
  const hv = ch.hover;
  if (hv && hv.x >= x0 - 2 && hv.x <= x1 + 2 && hv.y >= y0 - 6 && hv.y <= y1 + 6) {
    const target = minX + ((hv.x - x0) / (x1 - x0)) * (maxX - minX);
    let best = vis[0];
    for (let i = 1; i < vis.length; i++) {
      if (Math.abs(vis[i].step - target) < Math.abs(best.step - target)) best = vis[i];
    }
    const px = sx(best.step);
    const color = best.cloud ? C.cloud : C.local;
    ctx.strokeStyle = "rgba(226, 232, 240, 0.35)";
    ctx.lineWidth = 1;
    vLine(ctx, px, y0, y1);
    const dot = (yy, fill) => {
      if (yy < y0 - 1 || yy > y1 + 1) return;
      ctx.beginPath();
      ctx.arc(px, yy, 4, 0, Math.PI * 2);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = C.inset;
      ctx.stroke();
    };
    dot(sy(best.loss), rgba(color, prefs.ema ? 0.55 : 1));
    if (prefs.ema) dot(sy(best.ema), color);
    const rows = [{ color: rgba(color, prefs.ema ? 0.55 : 1), label: "loss (raw)", value: best.loss.toFixed(4) }];
    if (prefs.ema) rows.push({ color, label: "EMA-" + EMA_SPAN, value: best.ema.toFixed(4) });
    let nearEval = null;
    visEvals.forEach((e) => {
      if (!nearEval || Math.abs(e.step - best.step) < Math.abs(nearEval.step - best.step)) nearEval = e;
    });
    if (nearEval && sy2 && Math.abs(sx(nearEval.step) - px) <= 44) {
      ctx.beginPath();
      ctx.arc(sx(nearEval.step), sy2(nearEval.bpb), 6.5, 0, Math.PI * 2);
      ctx.strokeStyle = C.val;
      ctx.lineWidth = 1.5;
      ctx.stroke();
      rows.push({ color: C.val, label: "val_bpb @ s" + fmtNum(nearEval.step, 0), value: nearEval.bpb.toFixed(4) });
      if (nearEval.valLoss !== null) rows.push({ color: "", label: "val_loss", value: nearEval.valLoss.toFixed(4) });
    }
    if (best.tokens !== null) {
      rows.push({ color: "", label: best.cloud ? "global tokens" : "main-GPU tokens", value: fmtTok(best.tokens) });
    }
    tip = {
      x: px,
      y: hv.y,
      title: "step " + fmtNum(best.step, 0) + " · " + (best.cloud ? "HF cloud" : "local 2-GPU"),
      rows,
    };
  }
  return { tip };
}

function syncLossControls() {
  const D = lossChart ? lossChart.data : null;
  const relayBtn = $("lossRangeRelay");
  if (relayBtn) relayBtn.hidden = !relayRangeAvailable(D);
  const active = activeLossRange(D);
  document.querySelectorAll("#lossRangeSeg button").forEach((b) => {
    const on = b.dataset.range === active;
    b.classList.toggle("active", on);
    b.setAttribute("aria-pressed", on ? "true" : "false");
  });
  const emaBtn = $("lossEmaBtn"), logBtn = $("lossLogBtn");
  if (emaBtn) emaBtn.setAttribute("aria-pressed", prefs.ema ? "true" : "false");
  if (logBtn) logBtn.setAttribute("aria-pressed", prefs.log ? "true" : "false");
  setText("lossChartNote", prefs.ema ? `EMA span ${EMA_SPAN} pts · raw faded, y clipped to p2–p98` : "raw per-point loss");
}

function initChartControls() {
  document.querySelectorAll("#lossRangeSeg button").forEach((b) => {
    b.addEventListener("click", () => {
      prefs.range = b.dataset.range;
      rangeChosen = true;
      savePrefs();
      syncLossControls();
      if (lossChart) lossChart.redraw();
    });
  });
  const emaBtn = $("lossEmaBtn"), logBtn = $("lossLogBtn");
  if (emaBtn) emaBtn.addEventListener("click", () => {
    prefs.ema = !prefs.ema;
    savePrefs();
    syncLossControls();
    if (lossChart) lossChart.redraw();
  });
  if (logBtn) logBtn.addEventListener("click", () => {
    prefs.log = !prefs.log;
    savePrefs();
    syncLossControls();
    if (lossChart) lossChart.redraw();
  });
  syncLossControls();
}

function renderLossChart(trainSeries, evalSeries, cr) {
  if (!lossChart) lossChart = makeChart("lossChart", paintLoss, lossSummary);
  if (!lossChart) return null;
  const D = prepLossData(trainSeries, evalSeries, cr);
  lossChart.setData(D);
  syncLossControls();
  return D;
}

/* ───────────────────────── throughput chart ───────────────────────── */

function paintTps(ch, ctx, w, h) {
  const D = ch.data;
  if (!D) return { empty: "Waiting for throughput samples…" };
  return D.mode === "cloud" ? paintCloudTps(ch, ctx, w, h, D) : paintSyncTps(ch, ctx, w, h, D);
}

function drawYGrid(ctx, scale, sy, x0, x1) {
  setFont(ctx, 10.5);
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  ctx.lineWidth = 1;
  scale.ticks.forEach((t) => {
    const y = sy(t);
    ctx.strokeStyle = C.grid;
    hLine(ctx, x0, x1, y);
    ctx.fillStyle = C.muted;
    ctx.fillText(fmtK(t), x0 - 8, y);
  });
}

function drawRefLine(ctx, y, x0, x1, color, label, labelAlignRight) {
  ctx.save();
  ctx.setLineDash([6, 4]);
  ctx.strokeStyle = rgba(color, 0.8);
  ctx.lineWidth = 1;
  hLine(ctx, x0, x1, y);
  ctx.restore();
  tagLabel(ctx, label, labelAlignRight ? x1 - 4 : x0 + 6, y - 10, color, labelAlignRight ? "right" : "left");
}

function paintCloudTps(ch, ctx, w, h, D) {
  const pts = D.points;
  if (pts.length < 2) return { empty: "Waiting for HF RTX PRO 6000 steps (cold compile takes ~40s)…" };
  const padL = 50, padR = 16, padT = 26, padB = 36;
  const x0 = padL, x1 = w - padR, y0 = padT, y1 = h - padB;
  if (x1 - x0 < 80 || y1 - y0 < 50) return {};
  const minX = pts[0].cs, maxX = Math.max(pts[pts.length - 1].cs, minX + 1);
  const peak = Math.max.apply(null, pts.map((p) => p.tok));
  const scale = niceScale(0, peak * 1.12, Math.max(3, Math.min(5, Math.floor((y1 - y0) / 40))));
  const sx = (v) => x0 + ((v - minX) / (maxX - minX)) * (x1 - x0);
  const sy = (v) => y1 - ((v - scale.min) / (scale.max - scale.min)) * (y1 - y0);

  drawYGrid(ctx, scale, sy, x0, x1);
  const xs = niceScale(minX, maxX, Math.max(3, Math.floor((x1 - x0) / 96)));
  ctx.textBaseline = "top";
  ctx.textAlign = "center";
  xs.ticks.forEach((t) => {
    if (t < minX || t > maxX) return;
    ctx.strokeStyle = C.gridFaint;
    vLine(ctx, sx(t), y0, y1);
    ctx.fillStyle = C.muted;
    ctx.fillText(fmtAxisStep(t, xs.step), sx(t), y1 + 8);
  });
  ctx.strokeStyle = C.axis;
  hLine(ctx, x0, x1, y1);
  setFont(ctx, 9.5, 600);
  ctx.textBaseline = "alphabetic";
  ctx.fillStyle = C.dim;
  ctx.textAlign = "right";
  ctx.fillText("TOK/S", x0 - 8, 12);
  ctx.fillText("HF BURST STEP", x1, h - 4);

  ctx.save();
  ctx.beginPath();
  ctx.rect(x0, y0, x1 - x0, y1 - y0);
  ctx.clip();
  const grad = ctx.createLinearGradient(0, y0, 0, y1);
  grad.addColorStop(0, rgba(C.cloud, 0.3));
  grad.addColorStop(1, rgba(C.cloud, 0.02));
  ctx.beginPath();
  ctx.moveTo(sx(pts[0].cs), sy(0));
  pts.forEach((p) => ctx.lineTo(sx(p.cs), sy(p.tok)));
  ctx.lineTo(sx(pts[pts.length - 1].cs), sy(0));
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();
  const sess = pts.filter((p) => p.sess !== null && p.sess > 0);
  if (sess.length >= 2) {
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = rgba(C.local, 0.9);
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    sess.forEach((p, i) => (i ? ctx.lineTo(sx(p.cs), sy(p.sess)) : ctx.moveTo(sx(p.cs), sy(p.sess))));
    ctx.stroke();
    ctx.restore();
  }
  ctx.strokeStyle = C.cloud;
  ctx.lineWidth = 1.8;
  ctx.lineJoin = "round";
  ctx.beginPath();
  pts.forEach((p, i) => (i ? ctx.lineTo(sx(p.cs), sy(p.tok)) : ctx.moveTo(sx(p.cs), sy(p.tok))));
  ctx.stroke();
  // dips: samples more than 6% under the median (first sample is the cold-compile ramp)
  if (D.median) {
    pts.forEach((p, i) => {
      if (i === 0 || p.tok >= D.median * 0.94) return;
      ctx.beginPath();
      ctx.arc(sx(p.cs), sy(p.tok), 3, 0, Math.PI * 2);
      ctx.fillStyle = C.rose;
      ctx.fill();
    });
  }
  ctx.restore();

  if (D.median) drawRefLine(ctx, sy(D.median), x0, x1, C.cloud, "MEDIAN " + fmtK(Math.round(D.median / 100) * 100), true);
  if (D.localBaseline && D.localBaseline < scale.max) {
    const mult = D.median ? " · cloud ×" + (D.median / D.localBaseline).toFixed(1) : "";
    drawRefLine(ctx, sy(D.localBaseline), x0, x1, C.node1, "LOCAL 2-GPU " + fmtK(Math.round(D.localBaseline / 100) * 100) + mult, true);
  }

  let tip = null;
  const hv = ch.hover;
  if (hv && hv.x >= x0 - 2 && hv.x <= x1 + 2 && hv.y >= y0 - 6 && hv.y <= y1 + 6) {
    const target = minX + ((hv.x - x0) / (x1 - x0)) * (maxX - minX);
    let best = pts[0];
    pts.forEach((p) => {
      if (Math.abs(p.cs - target) < Math.abs(best.cs - target)) best = p;
    });
    const px = sx(best.cs);
    ctx.strokeStyle = "rgba(226, 232, 240, 0.35)";
    ctx.lineWidth = 1;
    vLine(ctx, px, y0, y1);
    ctx.beginPath();
    ctx.arc(px, sy(best.tok), 4, 0, Math.PI * 2);
    ctx.fillStyle = C.cloud;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = C.inset;
    ctx.stroke();
    const rows = [{ color: C.cloud, label: "warm tok/s", value: fmtNum(best.tok, 0) }];
    if (best.sess !== null && best.sess > 0) rows.push({ color: C.local, label: "session avg", value: fmtNum(best.sess, 0) });
    if (D.median) {
      const d = (best.tok / D.median - 1) * 100;
      rows.push({ color: "", label: "vs median", value: (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(1) + "%" });
    }
    if (best.tokens !== null) rows.push({ color: "", label: "global tokens", value: fmtTok(best.tokens) });
    tip = {
      x: px,
      y: hv.y,
      title: "HF step " + fmtNum(best.cs, 0) + (best.step !== null ? " · global s" + fmtNum(best.step, 0) : ""),
      rows,
    };
  }
  return { tip };
}

function paintSyncTps(ch, ctx, w, h, D) {
  const rounds = D.rounds;
  if (!rounds.length) return { empty: "Waiting for 2+ DiLoCo sync rounds to measure steady committed tok/s…" };
  const padL = 50, padR = 16, padT = 26, padB = 36;
  const x0 = padL, x1 = w - padR, y0 = padT, y1 = h - padB;
  if (x1 - x0 < 80 || y1 - y0 < 50) return {};
  const peak = Math.max.apply(null, rounds.map((r) => r.total));
  const scale = niceScale(0, peak * 1.12, Math.max(3, Math.min(5, Math.floor((y1 - y0) / 40))));
  const sy = (v) => y1 - ((v - scale.min) / (scale.max - scale.min)) * (y1 - y0);
  const band = (x1 - x0) / rounds.length;
  const bw = Math.max(4, Math.min(30, band * 0.68));

  drawYGrid(ctx, scale, sy, x0, x1);
  ctx.strokeStyle = C.axis;
  hLine(ctx, x0, x1, y1);
  setFont(ctx, 9.5, 600);
  ctx.textBaseline = "alphabetic";
  ctx.fillStyle = C.dim;
  ctx.textAlign = "right";
  ctx.fillText("TOK/S", x0 - 8, 12);

  let hoverIdx = -1;
  const hv = ch.hover;
  if (hv && hv.x >= x0 && hv.x <= x1 && hv.y >= y0 - 6 && hv.y <= y1 + 6) {
    hoverIdx = Math.max(0, Math.min(rounds.length - 1, Math.floor((hv.x - x0) / band)));
    ctx.fillStyle = "rgba(226, 232, 240, 0.05)";
    ctx.fillRect(x0 + hoverIdx * band, y0, band, y1 - y0);
  }
  const labelEvery = Math.max(1, Math.ceil(38 / band));
  setFont(ctx, 9.5);
  ctx.textBaseline = "top";
  ctx.textAlign = "center";
  rounds.forEach((r, i) => {
    const cx = x0 + (i + 0.5) * band;
    // No per-GPU split reported: draw the whole committed bar in the neutral colour.
    const yTot = sy(r.total), yBase = sy(0), yMain = r.main === null ? yTot : sy(r.main);
    ctx.fillStyle = r.main === null ? C.muted : C.local;
    ctx.fillRect(cx - bw / 2, yMain, bw, Math.max(0, yBase - yMain));
    ctx.fillStyle = C.node1;
    ctx.fillRect(cx - bw / 2, yTot, bw, Math.max(0, yMain - yTot - 1));
    if ((rounds.length - 1 - i) % labelEvery === 0 && r.version !== null) {
      ctx.fillStyle = C.muted;
      ctx.fillText("v" + r.version, cx, y1 + 8);
    }
  });
  if (D.median) drawRefLine(ctx, sy(D.median), x0, x1, C.text, "MEDIAN " + fmtK(Math.round(D.median / 100) * 100), true);

  let tip = null;
  if (hoverIdx >= 0) {
    const r = rounds[hoverIdx];
    tip = {
      x: x0 + (hoverIdx + 0.5) * band,
      y: hv.y,
      title: "DiLoCo v" + (r.version !== null ? r.version : "?") + (r.step !== null ? " · step " + fmtNum(r.step, 0) : ""),
      rows: [
        { color: "", label: "committed", value: fmtNum(r.total, 0) + " tok/s" },
        { color: C.local, label: "Main 5070 Ti", value: fmtNum(r.main, 0) },
        { color: C.node1, label: "Node1 9060 XT", value: fmtNum(r.node1, 0) },
      ],
    };
  }
  return { tip };
}

function syncRounds(syncSeries) {
  return (syncSeries || [])
    .filter((r) => r && Number(r.committed_tok_s) > 0)
    .map((r) => ({
      version: r.version === undefined || r.version === null ? null : r.version,
      step: num(r.step),
      total: Number(r.committed_tok_s),
      main: num(r.main_tok_s) === null ? null : Math.max(0, num(r.main_tok_s)),
      node1: num(r.node1_tok_s) === null ? null : Math.max(0, num(r.node1_tok_s)),
    }));
}

function renderTpsChart(syncSeries) {
  if (!tpsChart) tpsChart = makeChart("tpsChart", paintTps, tpsSummary);
  if (!tpsChart) return;
  const rounds = syncRounds(syncSeries).slice(-24);
  tpsChart.setData({ mode: "local", rounds, median: median(rounds.map((r) => r.total)) });
}

function renderCloudTpsChart(tpsSeries, syncSeries) {
  if (!tpsChart) tpsChart = makeChart("tpsChart", paintTps, tpsSummary);
  if (!tpsChart) return;
  const points = (tpsSeries || [])
    .filter((p) => p && Number(p.tok_s) > 0 && num(p.cloud_step) !== null)
    .map((p) => ({ cs: Number(p.cloud_step), step: num(p.step), tok: Number(p.tok_s), sess: num(p.session_tok_s), tokens: num(p.tokens) }))
    .sort((a, b) => a.cs - b.cs);
  tpsChart.setData({
    mode: "cloud",
    points,
    median: median(points.map((p) => p.tok)),
    localBaseline: median(syncRounds(syncSeries).map((r) => r.total)),
  });
}

/* ───────────────────────── KPI sparklines and trends ───────────────────────── */

function drawSpark(id, values, color, opts) {
  const c = $(id);
  if (!c || !c.getContext) return;
  const w = c.clientWidth, h = c.clientHeight;
  if (w < 12 || h < 8) return;
  const dpr = Math.min(3, Math.max(1, window.devicePixelRatio || 1));
  const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
  if (c.width !== pw || c.height !== ph) {
    c.width = pw;
    c.height = ph;
  }
  const ctx = c.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  let vals = (values || []).filter(Number.isFinite);
  if (vals.length < 2) return;
  if (opts && opts.robust) {
    // clamp the low tail (e.g. a cold-start sample) so it does not flatten the rest
    const floor = quantile(vals.slice().sort((a, b) => a - b), 0.06);
    vals = vals.map((v) => Math.max(v, floor));
  }
  let lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
  if (!(hi > lo)) {
    lo -= 1;
    hi += 1;
  }
  const padY = 4;
  const sx = (i) => 2 + (i / (vals.length - 1)) * (w - 6);
  const sy = (v) => h - padY - ((v - lo) / (hi - lo)) * (h - padY * 2);
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, rgba(color, 0.28));
  grad.addColorStop(1, rgba(color, 0));
  ctx.beginPath();
  ctx.moveTo(sx(0), h);
  vals.forEach((v, i) => ctx.lineTo(sx(i), sy(v)));
  ctx.lineTo(sx(vals.length - 1), h);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.beginPath();
  vals.forEach((v, i) => (i ? ctx.lineTo(sx(i), sy(v)) : ctx.moveTo(sx(i), sy(v))));
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.lineJoin = "round";
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(sx(vals.length - 1), sy(vals[vals.length - 1]), 2.4, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
}

// delta > 0 means the metric went up. opts: { goodWhen: "up"|"down"|null, eps, fmt(delta), title }
function setTrend(id, delta, opts) {
  const el = $(id);
  if (!el) return;
  if (delta === null || delta === undefined || !Number.isFinite(delta)) {
    el.textContent = "";
    el.className = "kpi-trend";
    el.title = "";
    return;
  }
  const dir = Math.abs(delta) < (opts.eps || 0) ? "flat" : (delta > 0 ? "up" : "down");
  const tone = dir === "flat" || !opts.goodWhen ? "" : (dir === opts.goodWhen ? " good" : " bad");
  el.className = "kpi-trend " + dir + tone;
  el.textContent = (dir === "up" ? "▲ " : dir === "down" ? "▼ " : "◆ ") + opts.fmt(delta);
  el.title = opts.title || "";
}

function setKpi(id, value, unit) {
  const el = $(id);
  if (!el) return;
  el.textContent = value;
  if (unit) el.appendChild(mk("small", "", " " + unit));
}

function renderKpiExtras(data, isCloud, lossData) {
  const m = data.metrics || {};
  const cr = data.cloud_relay || {};
  const g = data.main_gpu || {};
  const hm = g.host_mem || {};

  // throughput
  const speedTile = $("kpiTileSpeed"), lossTile = $("kpiTileLoss");
  if (speedTile) speedTile.classList.toggle("cloud", isCloud);
  const speedVals = isCloud
    ? (m.cloud_tps_series || cr.tps_series || []).map((p) => Number(p && p.tok_s)).filter((v) => v > 0)
    : (m.sync_series || []).map((r) => Number(r && r.committed_tok_s)).filter((v) => v > 0);
  drawSpark("sparkSpeed", speedVals, isCloud ? C.cloud : C.local, { robust: true });
  if (speedVals.length >= 4) {
    const med = median(speedVals.slice(0, -1));
    setTrend("kpiCommittedTrend", med ? (speedVals[speedVals.length - 1] / med - 1) * 100 : null, {
      goodWhen: "up",
      eps: 0.5,
      fmt: (d) => Math.abs(d).toFixed(1) + "%",
      title: "Latest sample vs the median of the plotted series",
    });
  } else {
    setTrend("kpiCommittedTrend", null, {});
  }

  // step tile meter
  const meter = $("kpiStepMeter"), meterWrap = $("kpiStepMeterWrap");
  const relaySpan = num(cr.target_tokens) !== null && num(cr.handoff_tokens) !== null ? cr.target_tokens - cr.handoff_tokens : null;
  let stepPct = null, stepTitle = "";
  if (isCloud && relaySpan && relaySpan > 0 && num(cr.cloud_tokens) !== null) {
    stepPct = (cr.cloud_tokens / relaySpan) * 100;
    stepTitle = `Cloud relay: ${fmtTok(cr.cloud_tokens)} of ${fmtTok(relaySpan)} planned (target ${fmtTok(cr.target_tokens)})`;
    setText("kpiStepTrend", stepPct.toFixed(1) + "% of relay");
  } else {
    stepPct = num(m.progress_pct);
    stepTitle = "Share of the total token budget";
    setText("kpiStepTrend", stepPct !== null ? stepPct.toFixed(1) + "% of budget" : "");
  }
  if (meter) meter.style.width = Math.max(0, Math.min(100, stepPct || 0)).toFixed(2) + "%";
  if (meterWrap) meterWrap.title = stepTitle;

  // held-out eval
  const evals = lossData ? lossData.evals : [];
  drawSpark("sparkVal", evals.slice(-18).map((e) => e.bpb), C.val);
  if (evals.length >= 2) {
    const a = evals[evals.length - 2], b = evals[evals.length - 1];
    setTrend("kpiValTrend", b.bpb - a.bpb, {
      goodWhen: "down",
      eps: 0.002,
      fmt: (d) => Math.abs(d).toFixed(3),
      title: `Change since the previous eval (step ${a.step} → ${b.step}); lower is better`,
    });
  } else {
    setTrend("kpiValTrend", null, {});
  }

  // train loss (EMA of whichever segment is live)
  if (lossTile) lossTile.classList.toggle("cloud", isCloud);
  const seg = lossData ? (lossData.cloud.length && (isCloud || !lossData.local.length) ? lossData.cloud : lossData.local) : [];
  const segColor = seg.length && seg[0].cloud ? C.cloud : C.local;
  drawSpark("sparkLoss", seg.slice(-120).map((p) => p.ema), segColor);
  if (seg.length >= 16) {
    // Mean of the newest window vs the window before it: far steadier than comparing two
    // single EMA samples of a per-step loss, so the arrow does not flip on noise.
    const win = Math.min(40, seg.length >> 1);
    const mean = (arr) => arr.reduce((acc, p) => acc + p.loss, 0) / arr.length;
    setTrend("kpiLossTrend", mean(seg.slice(-win)) - mean(seg.slice(-2 * win, -win)), {
      goodWhen: "down",
      eps: 0.02,
      fmt: (d) => Math.abs(d).toFixed(3),
      title: `Mean loss of the last ${win} points vs the ${win} before them; lower is better`,
    });
  } else {
    setTrend("kpiLossTrend", null, {});
  }

  // host commit
  const commitMeter = $("kpiCommitMeter"), commitWrap = $("kpiCommitMeterWrap");
  const freePct = num(hm.commit_free_pct);
  if (commitMeter) commitMeter.style.width = freePct !== null ? Math.max(0, Math.min(100, 100 - freePct)) + "%" : "0%";
  if (commitWrap) {
    commitWrap.classList.toggle("warn", freePct !== null && freePct < 15);
    commitWrap.title = freePct !== null ? `Commit charge in use: ${100 - freePct}% (${freePct}% free)` : "";
  }
  setText("kpiHostTrend", num(hm.memory_load_pct) !== null ? "RAM " + hm.memory_load_pct + "%" : "");

  // poll health
  drawSpark("sparkPoll", pollHistory, C.muted);
  const syncTile = $("kpiTileSync");
  // Cloud: the tile warns when the step stopped advancing or the HF backend stopped answering, however
  // recently this page (or the bridge) polled.
  const fresh = isCloud ? relayFreshness(cr, Date.now()) : null;
  if (fresh) setText("kpiLastSync", fresh.sub);
  if (syncTile) {
    syncTile.classList.toggle("stale", !!fresh && fresh.warn);
    syncTile.title = fresh ? fresh.title : "";
  }
}

/* ───────────────────────── progress hero ───────────────────────── */

function renderMilestones(milestones, gtokEst, total) {
  const wrap = document.getElementById("milestoneTicks");
  wrap.innerHTML = "";
  if (!(total > 0)) return; // no budget reported: ticks cannot be placed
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

function renderProgressExtras(m, cr) {
  const total = num(m.total_tokens_budget) > 0 ? num(m.total_tokens_budget) : null;
  const cur = num(m.global_tokens_est) || 0; // geometry only; the readout itself shows "—"
  setText("progTotal", total !== null ? (total / 1e9).toFixed(2) + "B" : "—");

  const eta = $("progEta");
  if (eta) {
    eta.textContent = "";
    // No fresh progress: the server sends no ETA at all, and the chips say "paused" rather than a bare dash.
    const suspended = m.eta_suspended === true;
    const etaTxt = (h) => (suspended ? "paused" : fmtEta(h));
    eta.title = suspended ? "ETA suspended: " + String(m.eta_suspended_reason || "no fresh training progress") : "";
    [
      ["Next stage" + (m.next_stage_b ? " · " + m.next_stage_b + "B" : ""), etaTxt(m.eta_next_stage_h)],
      ["Pre-decay · 12.75B", etaTxt(m.eta_pre_decay_h)],
      ["Budget" + (total !== null ? " · " + (total / 1e9).toFixed(0) + "B" : ""), etaTxt(m.eta_15b_h)],
    ].forEach((pair) => {
      const chip = mk("div", "eta-chip");
      chip.appendChild(mk("span", "", pair[0]));
      chip.appendChild(mk("b", "", pair[1]));
      eta.appendChild(chip);
    });
  }

  const flags = $("progFlags"), cloudEl = $("progCloud");
  if (flags) flags.textContent = "";
  const relay = cr && cr.configured ? cr : {};
  const hand = num(relay.handoff_tokens);
  const addFlag = (tokens, text, cls) => {
    if (!flags || total === null) return;
    const pct = (tokens / total) * 100;
    const f = mk("div", "flag " + cls + (pct > 78 ? " flip" : ""), text);
    f.style.left = pct.toFixed(2) + "%";
    flags.appendChild(f);
  };
  if (total !== null && hand !== null && hand > 0 && hand < total) {
    addFlag(hand, "relay handoff " + fmtTok(hand), "handoff");
    if (cloudEl) {
      if (cur > hand) {
        cloudEl.hidden = false;
        cloudEl.style.left = ((hand / total) * 100).toFixed(3) + "%";
        cloudEl.style.width = (((Math.min(cur, total) - hand) / total) * 100).toFixed(3) + "%";
        cloudEl.title = `${fmtTok(cur - hand)} tokens trained on the HF cloud relay`;
      } else {
        cloudEl.hidden = true;
      }
    }
  } else if (cloudEl) {
    cloudEl.hidden = true;
  }
  const target = num(relay.target_tokens);
  if (total !== null && target !== null && target > cur && target <= total) addFlag(target, "relay target " + fmtTok(target), "target");
}

/* ───────────────────────── model architecture ───────────────────────── */

// Parameter count from the dimensions. Every Linear in the trunk is bias-free and the LM head
// is tied to the token embedding (counted once). Checked against the export's
// modeling_orrery.py: GroupedQueryAttention, SwiGLUFFN, OrreryBlock, OrreryModel.
//   embed  = vocab * d
//   attn   = L * ( d*(Hq*dh) [q] + 2 * d*(Hkv*dh) [k, v] + (Hq*dh)*d [o] )
//   mlp    = L * 3 * d * d_ff                      (gate, up, down)
//   norms  = L * 2 * d  [pre-attn + pre-MLP RMSNorm]  +  d [final RMSNorm]
//          + L * 2 * dh [QK-RMSNorm gains, per head_dim]
//   vres   = L - 1                                 (one scalar lambda per mixing layer 1..L-1;
//                                                   layer 0 only stores its values v0)
// For zero-core-1b-gqa: 67,108,864 + 209,715,200 + 692,060,160 + 89,088 + 19 = 968,973,331,
// which equals the parameter count the export reports. That is a static consistency check of
// this formula against one reported number; nothing here is measured from the weights.
function computeParamBreakdown(s) {
  const d = s.hidden_size, L = s.num_hidden_layers, dh = s.head_dim;
  const q = s.num_attention_heads * dh, kv = s.num_key_value_heads * dh;
  const embed = s.vocab_size * d;
  const attnPerLayer = d * q + 2 * d * kv + q * d;
  const mlpPerLayer = 3 * d * s.intermediate_size;
  const norms = L * 2 * d + d + (s.qk_norm ? L * 2 * dh : 0);
  const vres = s.attn_value_residual ? Math.max(0, L - 1) : 0;
  const head = s.tie_word_embeddings ? 0 : s.vocab_size * d;
  const rows = [
    { key: "embed", label: s.tie_word_embeddings ? "Embedding (tied head)" : "Token embedding", detail: s.tie_word_embeddings ? "Token embedding; the LM head reuses the same matrix" : "Token embedding", count: embed, formula: "vocab × d", color: C.cloud },
    { key: "attn", label: `Attention × ${L}`, detail: `Attention q, k, v and o projections in each of the ${L} layers`, count: L * attnPerLayer, formula: "L·2·d·dh·(Hq + Hkv)", color: C.local },
    { key: "mlp", label: `SwiGLU MLP × ${L}`, detail: `SwiGLU MLP gate, up and down projections in each of the ${L} layers`, count: L * mlpPerLayer, formula: "L·3·d·d_ff", color: C.node1 },
    { key: "norm", label: "RMSNorm gains", detail: "RMSNorm gains: two per block, the final norm, and the QK norms", count: norms, formula: "L·2·d + d + L·2·dh", color: "#64748b" },
  ];
  if (head) rows.splice(1, 0, { key: "head", label: "LM head (untied)", detail: "Untied LM head", count: head, formula: "vocab × d", color: "#f59e0b" });
  if (vres) rows.push({ key: "vres", label: "Value-residual λ", detail: `One learned value-residual scalar λ in each of layers 1–${L - 1}`, count: vres, formula: "L − 1", color: C.val });
  const total = rows.reduce((a, r) => a + r.count, 0);
  return { rows, total, perLayer: attnPerLayer + mlpPerLayer, attnPerLayer, mlpPerLayer };
}

function buildModelDiagram(s) {
  const W = 1262, H = 238, cy = 118;
  const L = s.num_hidden_layers;
  const T = (x, y, cls, str, anchor) =>
    `<text x="${x}" y="${y}" class="${cls}" text-anchor="${anchor || "middle"}">${escHtml(str)}</text>`;
  const box = (x, y, w, h, cls) => `<rect class="md-box ${cls}" x="${x}" y="${y}" width="${w}" height="${h}" rx="8"/>`;
  const wire = (xa, xb) => `<line class="md-wire" x1="${xa}" y1="${cy}" x2="${xb}" y2="${cy}" marker-end="url(#mdArrow)"/>`;
  const add = (cx) =>
    `<circle class="md-add" cx="${cx}" cy="${cy}" r="12"/>` +
    `<line class="md-add-sign" x1="${cx - 5}" y1="${cy}" x2="${cx + 5}" y2="${cy}"/>` +
    `<line class="md-add-sign" x1="${cx}" y1="${cy - 5}" x2="${cx}" y2="${cy + 5}"/>`;
  const chip = (x, w, label, cls) =>
    `<rect class="md-chip ${cls}" x="${x}" y="122" width="${w}" height="17" rx="8.5"/>` + T(x + w / 2, 134, "md-c " + cls, label);

  const theta = Number(s.rope_theta) >= 1000 ? Number(s.rope_theta) / 1000 + "k" : String(s.rope_theta);
  const group = s.num_key_value_heads ? s.num_attention_heads / s.num_key_value_heads : 1;
  const eps = Number(s.rms_norm_eps).toExponential().replace("e-", "e−");
  const chips = [];
  if (s.qk_norm) chips.push(chip(326, 67, "QK-RMSNorm", ""));
  chips.push(chip(398, 67, "RoPE θ " + theta, ""));
  if (s.attn_value_residual) chips.push(chip(470, 61, "value-res", "v"));

  const parts = [];
  parts.push(`<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" focusable="false">`);
  parts.push(
    "<defs>" +
    '<marker id="mdArrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path class="md-arrow" d="M0 0 L8 4 L0 8 z"/></marker>' +
    '<marker id="mdArrowSkip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path class="md-arrow-skip" d="M0 0 L8 4 L0 8 z"/></marker>' +
    '<marker id="mdArrowVres" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path class="md-arrow-vres" d="M0 0 L8 4 L0 8 z"/></marker>' +
    "</defs>"
  );

  // tied-weights link (behind everything)
  parts.push('<path class="md-tie" d="M92 148 V224 H1166 V148"/>');
  parts.push('<rect class="md-label-bg" x="486" y="216" width="290" height="16"/>');
  parts.push(T(631, 228, "md-cap am", s.tie_word_embeddings ? "tied weights · LM head reuses the embedding matrix" : "untied LM head"));

  // decoder block frame with a stacked "×L" look
  parts.push('<rect class="md-frame-ghost" x="190" y="40" width="790" height="170" rx="12"/>');
  parts.push('<rect class="md-frame-ghost" x="185" y="35" width="790" height="170" rx="12"/>');
  parts.push('<rect class="md-frame-ghost" x="180" y="30" width="790" height="170" rx="12"/>');
  parts.push('<rect class="md-frame" x="180" y="30" width="790" height="170" rx="12"/>');
  parts.push(T(184, 21, "md-cap", `DECODER BLOCK × ${L}  ·  ALL ${String(s.layer_type || "").toUpperCase()}`, "start"));
  parts.push(T(966, 21, "md-s", `pre-norm residual stream · d = ${fmtNum(s.hidden_size, 0)}`, "end"));

  // main data path
  parts.push(`<circle class="md-dot" cx="12" cy="${cy}" r="3"/>`);
  parts.push(T(8, cy - 12, "md-d", "ids", "start"));
  parts.push(wire(15, 28) + wire(156, 208) + wire(292, 316) + wire(540, 561) + wire(585, 608) + wire(692, 716) + wire(902, 923) + wire(947, 1000) + wire(1084, 1108) + wire(1224, 1252));
  parts.push(`<line class="md-flow" x1="15" y1="${cy}" x2="1252" y2="${cy}"/>`);
  parts.push(T(1238, cy - 12, "md-d", "logits"));

  // residual skips
  parts.push(`<circle class="md-dot" cx="194" cy="${cy}" r="3"/>`);
  parts.push(`<path class="md-skip" d="M194 ${cy} V52 H573 V${cy - 13}" marker-end="url(#mdArrowSkip)"/>`);
  parts.push(T(384, 47, "md-cap em", "residual"));
  parts.push(`<circle class="md-dot" cx="596" cy="${cy}" r="3"/>`);
  parts.push(`<path class="md-skip" d="M596 ${cy} V52 H935 V${cy - 13}" marker-end="url(#mdArrowSkip)"/>`);
  parts.push(T(766, 47, "md-cap em", "residual"));

  // embedding
  parts.push(box(28, 88, 128, 60, "io"));
  parts.push(T(92, 113, "md-t", "Token Embedding"));
  parts.push(T(92, 131, "md-s", `${fmtNum(s.vocab_size, 0)} × ${fmtNum(s.hidden_size, 0)}`));

  // pre-attention norm
  parts.push(box(208, 96, 84, 44, "norm"));
  parts.push(T(250, 115, "md-t", "RMSNorm"));
  parts.push(T(250, 130, "md-d", "ε = " + eps));

  // attention
  parts.push(box(316, 72, 224, 92, "attn"));
  parts.push(T(428, 92, "md-t", "Grouped-Query Attention"));
  parts.push(T(428, 108, "md-s", `${s.num_attention_heads} Q / ${s.num_key_value_heads} KV heads · d_head ${s.head_dim}`));
  parts.push(chips.join(""));
  parts.push(T(428, 155, "md-d", `group ${group} · causal${s.intra_doc_mask ? " + intra-doc mask" : ""}`));

  // value residual feed
  if (s.attn_value_residual) {
    // Layer 0 stores its value states v₀; layers 1..L-1 each own a learned scalar λ (init 0.5,
    // unclamped) and blend v₀ into their own values. Matches GroupedQueryAttention.forward and
    // OrreryModel.__init__ (enable_value_residual) in the export's modeling_orrery.py.
    parts.push(T(204, 190, "md-cap vi", "v₀ from layer 0", "start"));
    parts.push('<path class="md-vres" d="M300 186 H428 V166" marker-end="url(#mdArrowVres)"/>');
    parts.push(T(438, 190, "md-cap vi", `v = λ·v + (1−λ)·v₀   (layers 1–${L - 1}, λ learned)`, "start"));
  }

  parts.push(add(573));

  // pre-MLP norm
  parts.push(box(608, 96, 84, 44, "norm"));
  parts.push(T(650, 115, "md-t", "RMSNorm"));
  parts.push(T(650, 130, "md-d", "ε = " + eps));

  // MLP
  parts.push(box(716, 80, 186, 76, "mlp"));
  parts.push(T(809, 103, "md-t", String(s.mlp_act).toLowerCase() === "swiglu" ? "SwiGLU MLP" : String(s.mlp_act) + " MLP"));
  parts.push(T(809, 120, "md-s", `${fmtNum(s.hidden_size, 0)} → ${fmtNum(s.intermediate_size, 0)} → ${fmtNum(s.hidden_size, 0)}`));
  parts.push(T(809, 138, "md-d", "down( silu(gate·x) ⊙ up·x )"));

  parts.push(add(935));

  // final norm + LM head
  parts.push(box(1000, 96, 84, 44, "norm"));
  parts.push(T(1042, 115, "md-t", "RMSNorm"));
  parts.push(T(1042, 130, "md-d", "final"));
  parts.push(box(1108, 88, 116, 60, "io"));
  parts.push(T(1166, 113, "md-t", "LM Head"));
  parts.push(T(1166, 131, "md-s", `${fmtNum(s.vocab_size, 0)} logits`));

  parts.push("</svg>");
  return parts.join("");
}

// Both cells are single-line with an ellipsis; the title carries the full text. `tip` replaces
// the label's title when a longer explanation is useful.
function specRow(label, value, cls, tip) {
  return `<div class="spec-row"><span title="${escHtml(tip || label)}">${escHtml(label)}</span>` +
    `<b${cls ? ` class="${escHtml(cls)}"` : ""} title="${escHtml(value)}">${escHtml(value)}</b></div>`;
}

// A row whose value is filled in later by setLive (textContent only), so a poll never has to
// rebuild the surrounding markup.
function liveRow(label, key) {
  return `<div class="spec-row"><span title="${escHtml(label)}">${escHtml(label)}</span><b data-live="${escHtml(key)}">—</b></div>`;
}

function setLive(root, key, text) {
  const b = root ? root.querySelector(`[data-live="${key}"]`) : null;
  if (!b || b.textContent === text) return;
  b.textContent = text;
  b.title = text;
}

function specFlag(label, on, onText, offText, tip) {
  return specRow(label, on ? (onText || "on") : (offText || "off"), on ? "on" : "off", tip);
}

// Short parameter count for the header line, derived from the spec ("969M", "1.23B").
function fmtParamsShort(nParams) {
  const v = num(nParams);
  if (v === null) return "—";
  return v >= 1e9 ? (v / 1e9).toFixed(2) + "B" : Math.round(v / 1e6) + "M";
}

function specParams(spec) {
  const reported = num(spec.reported_params);
  return reported !== null ? reported : computeParamBreakdown(spec).total;
}

// Kept short so the header line fits beside the status pills at 1280 px; the GPU flavour is
// shown on the HF card and the speed tile instead.
function brandModeText(spec, isCloud) {
  const head = `${spec.name} · ${fmtParamsShort(specParams(spec))}`;
  if (isCloud === null) return head;
  return isCloud ? `${head} · HF CLOUD RELAY` : `${head} · 2-GPU DiLoCo v2.1`;
}

function specGroup(title, rowsHtml) {
  return `<div class="spec-group"><h4>${escHtml(title)}</h4>${rowsHtml.join("")}</div>`;
}

function renderModelPanel(spec) {
  const s = spec;
  const pb = computeParamBreakdown(s);
  const reported = num(s.reported_params);
  const params = reported !== null ? reported : pb.total;
  const bytesPerParam = /16/.test(String(s.dtype)) ? 2 : 4;
  const group = s.num_key_value_heads ? s.num_attention_heads / s.num_key_value_heads : 1;
  const kvBytesPerTok = 2 * s.num_hidden_layers * s.num_key_value_heads * s.head_dim * bytesPerParam;
  const dtypeShort = String(s.dtype) === "bfloat16" ? "bf16" : String(s.dtype);

  const src = $("modelSpecSource");
  if (src) {
    src.textContent = "spec: export config.json (built-in)";
    src.title = "No architecture fields are served by /api/status; values mirror " + s.source;
  }

  const hero = $("modelHero");
  if (hero) {
    const stat = (label, value, sub, cls, key) =>
      `<div class="model-stat${cls ? " " + escHtml(cls) : ""}"${key ? ` data-stat="${escHtml(key)}"` : ""}>` +
      `<span>${escHtml(label)}</span><b title="${escHtml(value)}">${escHtml(value)}</b><i title="${escHtml(sub)}">${escHtml(sub)}</i></div>`;
    hero.innerHTML = [
      stat("Model", s.name, `${s.architecture} · dense`, "name"),
      stat("Parameters", (params / 1e6).toFixed(2) + "M", fmtNum(params, 0)),
      stat("Depth", `${s.num_hidden_layers} × ${String(s.layer_type || "").toUpperCase()}`, (pb.perLayer / 1e6).toFixed(2) + "M per block"),
      stat("Width", fmtNum(s.hidden_size, 0), `MLP ${fmtNum(s.intermediate_size, 0)} (${(s.intermediate_size / s.hidden_size).toFixed(2)}×)`),
      stat("Attention", `${s.num_attention_heads}Q / ${s.num_key_value_heads}KV`, `d_head ${s.head_dim} · group ${group}`),
      // Architectural limit, not the trained context; updateModelLive swaps the sub-line for
      // "trained seq N" once the checkpoint fingerprint reports seq_len.
      stat("Max positions", fmtNum(s.max_position_embeddings, 0), `vocab ${fmtNum(s.vocab_size, 0)}`, "", "positions"),
      stat("Weights", ((params * bytesPerParam) / Math.pow(1024, 3)).toFixed(2) + " GiB", `${dtypeShort} · KV ${(kvBytesPerTok / 1024).toFixed(0)} KiB/tok`),
    ].join("");
  }

  const diagram = $("modelDiagram");
  if (diagram) diagram.innerHTML = buildModelDiagram(s);

  const grid = $("modelSpecGrid");
  if (grid) {
    grid.innerHTML = [
      specGroup("Trunk", [
        specRow("Layers", `${s.num_hidden_layers} (all ${s.layer_type})`),
        specRow("Hidden size", fmtNum(s.hidden_size, 0)),
        specRow("MLP", `${s.mlp_act} · ${fmtNum(s.intermediate_size, 0)}`),
        specRow("Norm", `pre-RMSNorm · ε ${Number(s.rms_norm_eps).toExponential()}`, "", "Normalisation: RMSNorm before each sub-layer (pre-norm)"),
        specRow("Residual init", s.residual_init),
        specFlag("MoE", s.num_experts > 1, `${s.num_experts} experts`, "off (dense)", "Mixture of experts"),
      ]),
      specGroup("Attention", [
        specRow("Query heads", s.num_attention_heads),
        specRow("KV heads", `${s.num_key_value_heads} (group ${group})`, "", "Key/value heads; each is shared by a group of query heads"),
        specRow("Head dim", s.head_dim),
        specFlag("QK-RMSNorm", !!s.qk_norm),
        specRow("RoPE θ", fmtNum(s.rope_theta, 0)),
        specFlag("Value residual", !!s.attn_value_residual, "", "", `ResFormer value residual: v = λ·v + (1−λ)·v₀, v₀ from layer 0, mixed into layers 1–${s.num_hidden_layers - 1}`),
        specFlag("Intra-doc mask", !!s.intra_doc_mask, "", "", "Intra-document attention mask"),
      ]),
      specGroup("Embeddings & I/O", [
        specRow("Vocabulary", fmtNum(s.vocab_size, 0)),
        specRow("Max positions", fmtNum(s.max_position_embeddings, 0), "", "max_position_embeddings: the architectural limit, not the trained sequence length"),
        specFlag("Tied embeddings", !!s.tie_word_embeddings, "", "", "The LM head reuses the token embedding matrix"),
        specRow("Weight dtype", s.dtype),
      ]),
      specGroup("Loss & heads", [
        specFlag("Chunked CE", !!s.use_chunked_ce, `on · ${fmtNum(s.chunked_ce_size, 0)}`, "", "Chunked cross-entropy and its chunk size"),
        specFlag("Logit softcap", Number(s.logit_softcap) > 0, String(s.logit_softcap)),
        specFlag("MTP heads", Number(s.mtp_steps) > 0, `${s.mtp_steps} steps`, "off", "Multi-token prediction heads (mtp_steps)"),
      ]),
    ].join("");
  }

  const bar = $("modelParamBar");
  if (bar) {
    bar.innerHTML = pb.rows
      .map((r) => `<i style="width:${escHtml(((r.count / pb.total) * 100).toFixed(4))}%;background:${escHtml(r.color)}" title="${escHtml(r.detail || r.label)}: ${escHtml(fmtNum(r.count, 0))}"></i>`)
      .join("");
  }
  const table = $("modelParamTable");
  if (table) {
    const pct = (c) => {
      const p = (c / pb.total) * 100;
      return p >= 0.01 ? p.toFixed(2) + "%" : "<0.01%";
    };
    const body = pb.rows
      .map((r) =>
        `<tr><td title="${escHtml(r.detail || r.label)}"><i class="swatch" style="background:${escHtml(r.color)}"></i>${escHtml(r.label)}</td>` +
        `<td class="num">${escHtml(fmtNum(r.count, 0))}</td><td class="num">${escHtml(pct(r.count))}</td>` +
        `<td class="formula">${escHtml(r.formula)}</td></tr>`
      )
      .join("");
    let check = "";
    if (reported !== null) {
      const diff = pb.total - reported;
      check = diff === 0
        ? `<div class="param-check ok" title="Static check of the formula above against one reported number; nothing is measured from the weights."><b>Consistency check ✓</b> formula total = the export's reported count, ${escHtml(fmtNum(reported, 0))}</div>`
        : `<div class="param-check off" title="Static check of the formula above against one reported number; nothing is measured from the weights."><b>Consistency check Δ ${escHtml(fmtNum(diff, 0))}</b> formula total vs the export's reported count, ${escHtml(fmtNum(reported, 0))} (${escHtml(((diff / reported) * 100).toFixed(4))}%)</div>`;
    }
    table.innerHTML =
      '<table class="param-table"><thead><tr><th>Component</th><th class="num">Params</th><th class="num">Share</th><th>From dims</th></tr></thead>' +
      `<tbody>${body}<tr class="total"><td>Computed total</td><td class="num">${escHtml(fmtNum(pb.total, 0))}</td><td class="num">100%</td><td class="formula"></td></tr></tbody></table>` +
      check;
  }
}

// Live-only model facts: the HF checkpoint fingerprint (preset + train flags) and tokens seen.
function updateModelLive(data) {
  const m = data.metrics || {};
  const cr = data.cloud_relay || {};
  const fp = cr.remote_latest && cr.remote_latest.run_fingerprint ? cr.remote_latest.run_fingerprint : null;
  // Recipe scalars (optimizer, lr, seq_len, ...) sit directly on the fingerprint; train_flags is
  // a list of extra CLI flags.
  const tf = fp && (fp.optimizer != null || fp.seq_len != null || fp.lr != null) ? fp : null;
  const cliFlags = fp && Array.isArray(fp.train_flags) ? fp.train_flags.map(String) : [];
  const spec = MODEL_SPEC_FALLBACK;
  const params = specParams(spec);

  const pill = $("modelFingerprint");
  if (pill) {
    if (fp && fp.preset) {
      const same = String(fp.preset) === spec.name;
      pill.hidden = false;
      pill.className = "pill " + (same ? "ok" : "warn");
      pill.textContent = same ? "HF ckpt preset ✓ " + fp.preset : "HF ckpt preset differs: " + fp.preset;
      pill.title = same
        ? "The newest HF cloud checkpoint's run fingerprint names the same preset as this spec."
        : "The newest HF cloud checkpoint was trained from a different preset than the built-in spec shown here.";
    } else {
      pill.hidden = true;
    }
  }

  const el = $("modelRecipe");
  // The markup depends only on the checkpoint fingerprint, so it is rebuilt when that changes
  // and not on every poll; the per-poll run-state values are written with textContent below.
  const key = JSON.stringify(fp);
  if (key !== lastRecipeKey) {
    lastRecipeKey = key;
    const groups = [specGroup("Run state", [
      liveRow("Tokens seen", "tokens"),
      liveRow("Tokens / param", "tokPerParam"),
      liveRow("Latest val_bpb", "valBpb"),
    ])];
    if (tf) {
      // Tokens per step needs all three factors; a missing grad_accum is not assumed to be 1.
      const tokPerStep = num(tf.seq_len) && num(tf.batch_size) && num(tf.grad_accum) ? tf.seq_len * tf.batch_size * tf.grad_accum : null;
      const rows = [];
      if (tf.optimizer != null) rows.push(specRow("Optimizer", tf.optimizer));
      if (tf.lr != null) rows.push(specRow("Learning rate", tf.muon_lr != null ? `${tf.lr} · muon ${tf.muon_lr}` : tf.lr));
      if (tf.schedule != null) rows.push(specRow("Schedule", `${tf.schedule}${tf.warmup != null ? " · warmup " + tf.warmup : ""}${tf.decay_frac != null ? " · decay " + tf.decay_frac : ""}`));
      if (tf.seq_len != null) rows.push(specRow("Trained seq", fmtNum(tf.seq_len, 0), "", "Sequence length the checkpoint was trained with (seq_len)"));
      if (tf.batch_size != null) rows.push(specRow("Batch × accum", `${tf.batch_size} × ${orDash(tf.grad_accum)}`));
      if (tokPerStep !== null) rows.push(specRow("Tokens per step", fmtNum(tokPerStep, 0)));
      if (tf.fp8 != null) rows.push(specFlag("FP8", !!tf.fp8));
      if (tf.seed != null) rows.push(specRow("Seed", tf.seed));
      if (tf.staging_family != null) rows.push(specRow("Data family", tf.staging_family));
      if (rows.length) groups.push(specGroup("HF checkpoint recipe", rows));
    }
    if (cliFlags.length) {
      groups.push(
        `<div class="spec-group"><h4>${escHtml("Trainer flags (" + cliFlags.length + ")")}</h4><div class="flag-list">` +
        cliFlags.map((f) => `<code>${escHtml(f)}</code>`).join("") + "</div></div>"
      );
    }
    if (!tf && !cliFlags.length) {
      groups.push('<div class="spec-empty">No run fingerprint yet — it appears once an HF cloud checkpoint has been uploaded.</div>');
    }
    if (el) el.innerHTML = groups.join("");
    setText("modelRecipeNote", tf || cliFlags.length ? "· from the newest HF checkpoint" : "");

    // Model hero: trained sequence length next to the architectural position limit.
    const hero = $("modelHero");
    const sub = hero ? hero.querySelector('[data-stat="positions"] i') : null;
    if (sub) {
      const txt = tf && num(tf.seq_len) !== null ? `trained seq ${fmtNum(tf.seq_len, 0)}` : `vocab ${fmtNum(spec.vocab_size, 0)}`;
      sub.textContent = txt;
      sub.title = txt;
    }
  }

  const tokens = num(m.global_tokens_est);
  const le = m.last_eval || {};
  setLive(el, "tokens", tokens !== null ? fmtTok(tokens) : "—");
  setLive(el, "tokPerParam", tokens !== null && params > 0 ? (tokens / params).toFixed(2) : "—");
  setLive(el, "valBpb", num(le.val_bpb) !== null ? Number(le.val_bpb).toFixed(4) + (le.step != null ? " @ s" + le.step : "") : "—");
}

/* ───────────────────────── status ───────────────────────── */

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
    brandSub.textContent = brandModeText(MODEL_SPEC_FALLBACK, isCloud);
  }
  document.getElementById("activeRunId").textContent = isCloud ? (cr.job_id || "hf-relay") : (m.active_run_id || "none");
  const brandLine = $("brandLine");
  if (brandLine) {
    brandLine.title = (brandSub ? brandSub.textContent + " · " : "") + (isCloud ? "HF job " : "run ") +
      document.getElementById("activeRunId").textContent;
  }
  const dot = document.getElementById("liveDot");
  const fresh = relayFreshness(cr, Date.now());
  dot.className = "brand-dot" + (isCloud ? (cr.job_live && !fresh.warn ? " cloud" : " stopped") : (c.running ? "" : " stopped"));

  const phaseBadge = document.getElementById("phaseBadge");
  if (isCloud) {
    phaseBadge.textContent = `HF CLOUD · ${cr.job_stage || "STANDBY"} · ${fmtUsd(cr.live_spent_usd)}/${fmtUsd(cr.budget_cap_usd)}`;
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
  document.getElementById("progPct").textContent = num(m.progress_pct) !== null ? fmtNum(m.progress_pct, 2) + "%" : "—";
  document.getElementById("progFill").style.width = Math.max(0.6, Math.min(100, m.progress_pct || 0)) + "%";
  renderMilestones(data.milestones_b, num(m.global_tokens_est) || 0, num(m.total_tokens_budget));
  safe("progress extras", () => renderProgressExtras(m, cr));

  // KPIs
  const kpiCLbl = document.getElementById("kpiCommittedLbl");
  const kpiSLbl = document.getElementById("kpiStepLbl");
  if (isCloud) {
    if (kpiCLbl) kpiCLbl.textContent = "HF GPU Speed";
    if (kpiSLbl) kpiSLbl.textContent = "Global Step";
    const tpsVal = cr.recent_tok_s || cr.session_tok_s;
    if (tpsVal) setKpi("kpiCommitted", fmtNum(tpsVal, 0), "tok/s");
    else setKpi("kpiCommitted", cr.job_stage || "STARTING…");
    document.getElementById("kpiSplit").textContent =
      cr.tok_per_usd
        ? `${(cr.tok_per_usd / 1e6).toFixed(1)}M tok/$ · ${orDash(cr.flavor)} (${fmtUsd(cr.hourly_usd)}/hr)`
        : (cr.last_phase_line || "Booting container / downloading shards…");
    document.getElementById("kpiStep").textContent = fmtNum(m.step, 0);
    document.getElementById("kpiVersion").textContent =
      `HF Burst #${orDash(cr.burst_index)} (s+${fmtNum(cr.cloud_step, 0)}) · +${fmtTok(cr.cloud_tokens)} cloud tok`;
  } else {
    if (kpiCLbl) kpiCLbl.textContent = "2-GPU Speed";
    if (kpiSLbl) kpiSLbl.textContent = "Global Step";
    if (m.steady_committed_tok_s) setKpi("kpiCommitted", fmtNum(m.steady_committed_tok_s, 0), "tok/s");
    else setKpi("kpiCommitted", "—");
    document.getElementById("kpiSplit").textContent =
      `Main ${fmtNum(m.steady_main_tok_s, 0)} + Node1 ${fmtNum(m.steady_node1_tok_s, 0)} (${fmtNum(m.node1_share_pct, 1)}%)`;
    document.getElementById("kpiStep").textContent = fmtNum(m.step, 0);
    document.getElementById("kpiVersion").textContent =
      `DiLoCo v${orDash(m.diloco_version)} · ${orDash(m.active_run_peer_lost)} PeerLost (30s bound)`;
  }

  const le = m.last_eval || {};
  document.getElementById("kpiValBpb").textContent = le.val_bpb ? fmtNum(le.val_bpb, 4) : "—";
  document.getElementById("kpiValLoss").textContent =
    le.val_loss ? `val_loss ${fmtNum(le.val_loss, 4)} @ step ${orDash(le.step)}` : "no eval yet";

  document.getElementById("kpiLoss").textContent = m.loss ? fmtNum(m.loss, 4) : "—";
  document.getElementById("kpiGrad").textContent = isCloud
    ? `lr_mult ${fmtNum(m.lr_mult, 4)} · ep ${orDash(cr.epoch)} · ${orDash(cr.staging_family)}`
    : `grad_norm ${fmtNum(m.grad_norm, 4)} · lr_mult ${fmtNum(m.lr_mult, 4)}`;

  // Run-disk free space (disk_free_gib). A server that does not report that field shows "—".
  const hm = g.host_mem || {};
  const diskFree = g.disk_free_gib;
  if (diskFree != null) setKpi("kpiDisk", String(diskFree), "GiB free");
  else setKpi("kpiDisk", "—");
  document.getElementById("kpiCommit").textContent =
    hm.ram_free_gib != null || hm.commit_free_gib != null
      ? `RAM ${orDash(hm.ram_free_gib)}G · Commit ${orDash(hm.commit_free_gib)}G (${orDash(hm.commit_free_pct)}%)`
      : "—";

  document.getElementById("kpiSyncAge").textContent = new Date().toLocaleTimeString();
  document.getElementById("kpiLastSync").textContent = isCloud
    ? fresh.sub
    : (m.last_sync_utc ? "Sync " + new Date(m.last_sync_utc).toLocaleTimeString() : "—");

  // HF Cloud GPU card (always visible with Connect / Auto-Detect / Local View)
  const hfCard = document.getElementById("hfCloudCard");
  if (hfCard) {
    hfCard.style.display = "block";
    if (cr.configured && cr.job_id) {
      // Short flavour in the heading; the full GPU name goes in the tooltip and the meta line.
      document.getElementById("hfCloudTitle").textContent = `HF Cloud · ${orDash(cr.flavor || cr.gpu_name)}`;
      document.getElementById("hfCloudTitle").title = String(cr.gpu_name || cr.flavor || "");
      const sp = document.getElementById("hfStatusPill");
      const stg = cr.job_stage || "STANDBY";
      sp.textContent = (cr.active ? stg : `${stg} (LOCAL VIEW)`) + fresh.pillSuffix;
      sp.title = fresh.title;
      sp.className = "pill " + (cr.job_live ? "warn" : (stg === "COMPLETED" ? "ok" : (stg === "STANDBY" ? "info" : "bad")));
      document.getElementById("hfSpeed").textContent =
        cr.recent_tok_s
          ? `${fmtNum(cr.recent_tok_s, 0)} tok/s · ${num(cr.tok_per_usd) !== null ? (cr.tok_per_usd / 1e6).toFixed(1) + "M" : "—"}/$` +
            // an old throughput sample carries its age
            (fresh.status !== "running" && fresh.stepAge !== null ? ` · sample ${fmtAge(fresh.stepAge)}` : "")
          : "warming up…";
      document.getElementById("hfTokens").textContent =
        `+${fmtTok(cr.cloud_tokens)} · B#${orDash(cr.burst_index)} (${fmtNum(cr.elapsed_minutes, 0)}/${fmtNum(cr.max_minutes, 0)}m)`;
      document.getElementById("hfBudget").textContent =
        `${fmtUsd(cr.live_spent_usd)} / ${fmtUsd(cr.budget_cap_usd)} (${fmtUsd(cr.budget_remaining_usd)} left)`;
      document.getElementById("hfBudgetBar").style.width =
        num(cr.budget_pct) !== null ? `${Math.max(1, Math.min(100, num(cr.budget_pct)))}%` : "0%";
      const burstBar = $("hfBurstBar");
      const el = num(cr.elapsed_minutes), mx = num(cr.max_minutes);
      if (burstBar) burstBar.style.width = el !== null && mx ? Math.max(0, Math.min(100, (el / mx) * 100)).toFixed(1) + "%" : "0%";
      setText("hfBurstClock", el !== null && mx ? `${fmtNum(el, 0)} / ${fmtNum(mx, 0)} min` : "—");
      const remStep = cr.remote_latest && cr.remote_latest.step ? `HF ckpt s${cr.remote_latest.step}` : "no ckpt uploaded yet";
      const snapTxt = cr.pulling_snapshot ? " · pulling 3D snapshot…" : (cr.last_snapshot_pull_msg ? ` · ${cr.last_snapshot_pull_msg}` : "");
      const errTxt = cr.api_error ? ` · API err: ${cr.api_error}` : "";
      document.getElementById("hfMetaLine").textContent =
        `Job ${cr.job_id}${cr.gpu_name ? " · " + cr.gpu_name : ""} · ${remStep}${snapTxt}${errTxt}`;
      const lnk = document.getElementById("hfJobLink");
      const safeUrl = safeHfUrl(cr.job_url);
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
      document.getElementById("hfCloudTitle").textContent = "HF Cloud · " + (cr.flavor || cr.gpu_name || "no job attached");
      const sp = document.getElementById("hfStatusPill");
      sp.textContent = "STANDBY";
      sp.className = "pill info";
      document.getElementById("hfSpeed").textContent = "—";
      document.getElementById("hfTokens").textContent = "Waiting for Burst 1";
      // No job attached: spend and cap are whatever the server reports, "—" when it reports none.
      document.getElementById("hfBudget").textContent = `${fmtUsd(cr.live_spent_usd)} / ${fmtUsd(cr.budget_cap_usd)}`;
      document.getElementById("hfBudgetBar").style.width = "0%";
      const burstBar = $("hfBurstBar");
      if (burstBar) burstBar.style.width = "0%";
      setText("hfBurstClock", "—");
      document.getElementById("hfMetaLine").textContent =
        "Auto-connects when HF burst launches (or paste a Job ID / click Auto-Detect).";
      const lnk = document.getElementById("hfJobLink");
      if (lnk) lnk.style.display = "none";
    }
  }

  // Hardware panels
  const cp = document.getElementById("coordStatusPill");
  cp.title = !c.running && isCloud ? "Paused while the HF cloud relay trains" : "";
  if (c.running) {
    cp.textContent = "RUNNING";
    cp.className = "pill ok";
  } else if (isCloud) {
    cp.textContent = "PAUSED · RELAY";
    cp.className = "pill info";
  } else {
    cp.textContent = "STOPPED";
    cp.className = "pill bad";
  }
  document.getElementById("mainUtil").textContent = g.ok ? `${orDash(g.util_pct)}% · ${orDash(g.clock_sm_mhz)} MHz` : "—";
  document.getElementById("mainVram").textContent = g.ok ? `${fmtNum(g.mem_used_mib, 0)} / ${fmtNum(g.mem_total_mib, 0)} MiB` : "—";
  document.getElementById("mainTherm").textContent = g.ok ? `${orDash(g.temp_c)}°C · ${fmtNum(g.power_w, 0)} W` : "—";
  if (g.ok && g.mem_total_mib > 0) {
    document.getElementById("mainVramBar").style.width = ((g.mem_used_mib / g.mem_total_mib) * 100).toFixed(1) + "%";
  }

  const np = document.getElementById("node1StatusPill");
  const nv = node1CardView(n1, m.sync_series, isCloud, Date.now());
  np.textContent = nv.pill;
  np.className = nv.cls;
  np.title = nv.pillTitle;
  const nNote = $("node1Note"), nEvidence = $("node1Evidence");
  if (nNote) {
    nNote.textContent = nv.note;
    nNote.title = nv.noteTitle;
    nNote.hidden = !nv.note;
  }
  if (nEvidence) {
    nEvidence.textContent = nv.evidence;
    nEvidence.hidden = !nv.evidence;
  }
  ["node1StartBtn", "node1RestartBtn", "node1StopBtn", "node1HealthBtn"].forEach((id) => {
    const b = $(id);
    if (!b) return;
    b.disabled = nv.controlsOff;
    b.title = nv.controlsTitle;
  });
  document.getElementById("node1Share").textContent = m.steady_node1_tok_s ? `${fmtNum(m.steady_node1_tok_s, 0)} tok/s (${fmtNum(m.node1_share_pct, 1)}%)` : "—";
  document.getElementById("node1Ram").textContent = n1.free_ram_gb != null ? `${n1.free_ram_gb} / ${orDash(n1.total_ram_gb)} GB` : "—";
  document.getElementById("node1Whea").textContent = n1.display_whea_4h != null ? `${n1.display_whea_4h} events` : "—";
  const mainCard = $("mainCard"), node1Card = $("node1Card");
  if (mainCard) mainCard.classList.toggle("idle", !c.running);
  if (node1Card) node1Card.classList.toggle("idle", !n1.worker_running);

  // Charts
  const lossData = safe("loss chart", () => renderLossChart(m.train_series, m.eval_series, cr));
  const tpsTitle = document.getElementById("tpsChartTitle");
  const tpsLeg = document.getElementById("tpsChartLegend");
  if (isCloud) {
    if (tpsTitle) tpsTitle.textContent = "HF Cloud GPU Speed" + (cr.flavor ? ` (${cr.flavor})` : "");
    if (tpsLeg) tpsLeg.innerHTML =
      '<span><i class="swatch line" style="background:var(--c-cloud)"></i>Warm tok/s</span>' +
      '<span><i class="swatch dash" style="color:var(--c-local)"></i>Session avg</span>' +
      '<span><i class="swatch dash" style="color:var(--c-cloud)"></i>Median</span>' +
      '<span><i class="swatch dash" style="color:var(--c-node1)"></i>Local 2-GPU baseline</span>' +
      '<span><i class="swatch dot" style="background:var(--rose)"></i>Dip &gt;6%</span>';
    safe("cloud tps chart", () => renderCloudTpsChart(m.cloud_tps_series || cr.tps_series || [], m.sync_series));
  } else {
    if (tpsTitle) tpsTitle.textContent = "Committed tok/s per DiLoCo Sync Round";
    if (tpsLeg) tpsLeg.innerHTML =
      '<span><i class="swatch" style="background:var(--c-local)"></i>Main 5070 Ti</span>' +
      '<span><i class="swatch" style="background:var(--c-node1)"></i>Node1 9060 XT</span>' +
      '<span><i class="swatch dash" style="color:var(--text)"></i>Median</span>';
    safe("sync tps chart", () => renderTpsChart(m.sync_series));
  }
  safe("kpi extras", () => renderKpiExtras(data, isCloud, lossData || null));
  safe("model live", () => updateModelLive(data));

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

/* ───────────────────────── log tinting ───────────────────────── */

// Field name -> CSS class for `key=value` cells of a trainer step line. A Map, so a field
// called e.g. "constructor" can never resolve to an inherited Object property.
const LOG_FIELD_CLASS = new Map([
  ["loss", "lg-loss"],
  ["ce", "lg-ce"],
  ["tok", "lg-tok"],
  ["lr_mult", "lg-lr"],
  ["wall", "lg-wall"],
  ["seq", "lg-dim"],
  ["ep", "lg-dim"],
]);

function logSpan(cls, text) {
  return `<span class="${cls}">${escHtml(text)}</span>`;
}

function tintStepFields(rest) {
  return rest.split(/( \| )/).map((part) => {
    if (part === " | ") return logSpan("lg-dim", part);
    let m = /^(\s*)([A-Za-z_]+)=(.*)$/.exec(part);
    if (m) {
      const cls = LOG_FIELD_CLASS.get(m[2]) || "lg-kw";
      return escHtml(m[1]) + logSpan("lg-dim", m[2] + "=") + logSpan(cls, m[3]);
    }
    m = /^(\s*)([\d,.]+)(\s*tok\/s)(.*)$/.exec(part);
    if (m) return escHtml(m[1]) + logSpan("lg-speed", m[2]) + logSpan("lg-dim", m[3]) + escHtml(m[4]);
    return escHtml(part);
  }).join("");
}

// Returns HTML for one log line. Every piece of the raw line passes through escHtml (directly
// or via logSpan); class names come only from the literals in this file.
function tintLogLine(raw) {
  const line = String(raw ?? "");
  let m = /^(\s*step\s+)(\d+)(\/\d+)?(.*)$/.exec(line);
  if (m) {
    return logSpan("lg-kw", m[1]) + logSpan("lg-step", m[2]) + logSpan("lg-dim", m[3] || "") + tintStepFields(m[4]);
  }
  if (/^\s*EVAL\b/.test(line)) {
    const html = line.split(/('val_bpb':\s*[-+.\deE]+|'val_loss':\s*[-+.\deE]+)/).map((part, i) =>
      i % 2 ? logSpan("lg-eval-val", part) : escHtml(part)
    ).join("");
    return `<span class="lg-eval">${html}</span>`;
  }
  m = /^(\s*)(\[DiLoCo[^\]]*\])(.*)$/.exec(line);
  if (m) return escHtml(m[1]) + logSpan("lg-sync-tag", m[2]) + logSpan("lg-kw", m[3]);
  if (/^\s*\{/.test(line)) {
    const html = line.split(/("(?:[^"\\]|\\.)*"\s*:)/).map((part, i) =>
      i % 2 ? logSpan("lg-key", part) : escHtml(part)
    ).join("");
    return /"event"\s*:\s*"eval"/.test(line) ? `<span class="lg-eval">${html}</span>` : html;
  }
  if (/\b(traceback|error|exception|failed|fatal|peerlost|out of memory)\b/i.test(line)) return logSpan("lg-err", line);
  if (/\b(warn|warning|retry|retrying|timeout|timed out)\b/i.test(line)) return logSpan("lg-warn", line);
  return escHtml(line);
}

async function fetchLogs(force) {
  const src = document.getElementById("logSource").value;
  const lines = document.getElementById("logLines").value;
  const q = encodeURIComponent(document.getElementById("logFilter").value.trim());
  try {
    const res = await apiGet(`/api/logs?source=${encodeURIComponent(src)}&lines=${lines}&q=${q}`);
    const con = document.getElementById("logConsole");
    const rows = Array.isArray(res.lines) ? res.lines : [];
    const tintBox = document.getElementById("logTint");
    const tint = !tintBox || tintBox.checked;
    // Skip the DOM rewrite when nothing changed, so a text selection survives the 3 s poll.
    const key = src + "\u0000" + (tint ? "1" : "0") + "\u0000" + rows.join("\n");
    if (force === true || key !== lastLogKey) {
      lastLogKey = key;
      if (!rows.length) {
        con.textContent = "(no matching lines)";
      } else if (tint) {
        con.innerHTML = rows.map(tintLogLine).join("\n");
      } else {
        con.textContent = rows.join("\n");
      }
      if (document.getElementById("logAutoScroll").checked) {
        con.scrollTop = con.scrollHeight;
      }
    }
    const matched = num(res.total_matched);
    document.getElementById("logMeta").textContent = res.exists
      ? `${rows.length} shown${matched !== null && matched > rows.length ? " of " + fmtNum(matched, 0) + " matched" : ""}` +
        `${res.size_bytes ? " · " + (res.size_bytes / 1024).toFixed(1) + " KB" : ""}`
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
    pgExports = Array.isArray(d.exports) ? d.exports : [];
    syncPlaygroundGuard();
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
  if (lastStatus && lastStatus.node1 && lastStatus.node1.status === "unconfigured") {
    toast(NODE1_UNCONFIGURED_NOTE, "bad");
    return;
  }
  if ((action === "stop" || action === "restart") && !confirm(`Really ${action.toUpperCase()} the live Node1 RX 9060 XT Worker?`)) {
    return;
  }
  const r = await apiPost("/api/control/node1", { action });
  if (action === "health") {
    const failed = r.status === "unconfigured" ? (r.error || NODE1_UNCONFIGURED_NOTE) : "Node1 unreachable";
    toast(r.ok ? `Node1 healthy · Free RAM ${r.node1.free_ram_gb} GB · WHEA 4h=${r.node1.display_whea_4h}` : failed, r.ok ? "ok" : "bad");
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

/* ───────────────────────── playground ───────────────────────── */

// Decides whether the selected source/engine pair may run. The Sonder-Inference engine needs a
// GGUF. An export without one is blocked here because an older server would quietly run a
// different stage's GGUF instead; the latest .pt state has no GGUF either, and the server then
// runs the newest exported GGUF, which is allowed but announced. Pure: `exports` is the
// /api/checkpoints list (newest first).
function playgroundGuard(source, engine, exports) {
  if (engine !== "sonder_infer_cpu") return { block: false, note: "" };
  const list = Array.isArray(exports) ? exports.filter(Boolean) : [];
  const src = String(source || "");
  if (src === "latest_pt") {
    const newest = list.find((e) => e.gguf_rel);
    return newest
      ? { block: false, note: `The latest .pt state has no GGUF. This engine will run the newest exported GGUF instead: ${newest.gguf_name || newest.id}.` }
      : { block: true, note: "No exported GGUF exists yet. Pick the PyTorch CPU engine, or run the CPU GGUF export first." };
  }
  if (/\.gguf$/i.test(src)) return { block: false, note: "" };
  const exp = list.find((e) => e.hf_rel === src);
  if (exp && !exp.gguf_rel) {
    return { block: true, note: `${exp.id} has no exported GGUF, so the Sonder-Inference engine cannot run it. Pick the PyTorch CPU engine, or run the CPU GGUF export for this stage first.` };
  }
  return { block: false, note: "" };
}

function syncPlaygroundGuard() {
  const src = $("pgSource"), eng = $("pgEngine");
  if (!src || !eng) return { block: false, note: "" };
  const g = playgroundGuard(src.value, eng.value, pgExports);
  const warn = $("pgWarn"), btn = $("pgRunBtn");
  if (warn) {
    warn.textContent = g.note;
    warn.hidden = !g.note;
    warn.className = "pg-warn" + (g.block ? " block" : "");
  }
  if (btn && !pgBusy) btn.disabled = g.block;
  return g;
}

function initPlaygroundGuard() {
  ["pgSource", "pgEngine"].forEach((id) => {
    const el = $(id);
    if (el) el.addEventListener("change", syncPlaygroundGuard);
  });
  syncPlaygroundGuard();
}

// Stats line for a finished generation: the engine, the model the server says it ran, any
// fallback it reports, and the rate. Only a response with its own generation time (gen_s, the
// PyTorch path) carries a generation-only rate; the Sonder-Inference path divides the
// requested token count by a wall time that includes loading the model, and is labelled so.
function playgroundStats(r, requestedLabel) {
  const ran = r.model_file || r.model || r.source || r.model_source;
  const parts = [orDash(r.engine), ran ? "ran " + ran : "requested " + orDash(requestedLabel) + " (server did not name the model it ran)"];
  if (r.fallback_note) parts.push("note: " + r.fallback_note);
  if (num(r.gen_s) !== null) {
    parts.push(`${orDash(r.generated_tokens)} tok @ ${orDash(r.tok_per_s)} tok/s (gen ${r.gen_s}s · load ${orDash(r.load_s)}s)`);
  } else {
    parts.push(`up to ${orDash(r.generated_tokens)} tok · ≈ ${orDash(r.tok_per_s)} tok/s incl. load (wall ${orDash(r.wall_s != null ? r.wall_s : r.load_s)}s)`);
  }
  parts.push("0 MB GPU");
  return parts.join(" · ");
}

function setPreset(key) {
  document.getElementById("pgPrompt").value = PRESETS[key] || "";
}

async function runPlayground() {
  const btn = document.getElementById("pgRunBtn");
  const out = document.getElementById("pgOutput");
  const stats = document.getElementById("pgStats");
  const srcSel = document.getElementById("pgSource");
  if (syncPlaygroundGuard().block) return; // the inline warning says why
  const requestedLabel = srcSel.options && srcSel.selectedIndex >= 0 && srcSel.options[srcSel.selectedIndex]
    ? srcSel.options[srcSel.selectedIndex].textContent
    : srcSel.value;
  pgBusy = true;
  btn.disabled = true;
  stats.textContent = "Loading model on CPU (0 MB GPU)…";
  out.textContent = "Generating on CPU — first load of a 1B checkpoint takes ~10-20s on CPU, zero GPU VRAM touched…";
  try {
    const r = await apiPost("/api/playground/generate", {
      source: srcSel.value,
      engine: document.getElementById("pgEngine").value,
      prompt: document.getElementById("pgPrompt").value,
      max_new_tokens: Number(document.getElementById("pgMaxTok").value || 48),
      temperature: Number(document.getElementById("pgTemp").value || 0),
    });
    if (r.ok) {
      out.textContent = document.getElementById("pgPrompt").value + (r.output || "");
      stats.textContent = playgroundStats(r, requestedLabel);
      stats.title = stats.textContent;
      toast("CPU generation complete (0 MB GPU VRAM).", "ok");
    } else {
      out.textContent = "ERROR: " + (r.error || "Generation failed");
      stats.textContent = "Failed";
      toast(r.error || "Generation failed", "bad");
    }
  } finally {
    pgBusy = false;
    btn.disabled = false;
    syncPlaygroundGuard();
  }
}

function setLinkState(ok) {
  const badge = $("connBadge");
  if (badge) badge.hidden = ok;
}

// The "live" mark: the two orbit rings step once for every answered /api/status poll and stand still otherwise
// (styles.css gives the step a short transform transition). They used to spin for ever, which made the browser
// draw a frame at every vsync on the GPU the training job is using. A hidden tab does not step.
let liveTicks = 0;
function tickLiveMark() {
  if (document.hidden) return;
  liveTicks += 1;
  const a = $("orbitA");
  const b = $("orbitB");
  if (a) a.style.transform = `rotate(${liveTicks * 12}deg)`;
  if (b) b.style.transform = `rotate(${liveTicks * -20}deg)`;
}

// One poll at a time. A second call while a poll is in flight (the "Refresh Now" button, the
// follow-up after a control action) does not start an overlapping request; it asks for one
// more poll after the current one. Timer ticks go through pollTick, which simply skips.
async function refreshAll() {
  if (pollInFlight) {
    pollRerunWanted = true;
    return;
  }
  pollInFlight = true;
  try {
    await pollOnce();
  } finally {
    pollInFlight = false;
    if (pollRerunWanted) {
      pollRerunWanted = false;
      refreshAll();
    }
  }
}

function pollTick() {
  if (!pollPaused && !pollInFlight) refreshAll();
}

async function pollOnce() {
  let data;
  try {
    const t0 = performance.now();
    data = await apiGet("/api/status");
    const ms = performance.now() - t0;
    pollHistory.push(ms);
    if (pollHistory.length > 40) pollHistory.shift();
    setText("kpiPollMs", Math.round(ms) + " ms");
    setLinkState(true);
    tickLiveMark();
  } catch (e) {
    // Only a failed fetch/parse of /api/status counts as a lost link; a render error does not.
    setLinkState(false);
    console.error("poll error", e);
    return;
  }
  try {
    applyStatus(data);
    if (currentTab === "logs") await fetchLogs();
    if (currentTab === "checkpoints") await fetchCheckpoints();
  } catch (e) {
    console.error("render error", e);
  }
}

function initCathedralLinks() {
  // Same machine, neighbouring port; keep whichever loopback name the dashboard was opened with.
  const host = window.location.hostname === "localhost" ? "localhost" : "127.0.0.1";
  ["cathedralLink", "cathedralLink2"].forEach((id) => {
    const a = $(id);
    if (a) a.href = `http://${host}:8789/`;
  });
}

safe("cathedral links", initCathedralLinks);
safe("chart controls", initChartControls);
safe("model panel", () => renderModelPanel(MODEL_SPEC_FALLBACK));
safe("brand line", () => setText("brandModeSub", brandModeText(MODEL_SPEC_FALLBACK, null)));
safe("playground guard", initPlaygroundGuard);
refreshAll();
fetchCheckpoints();
pollTimer = setInterval(pollTick, 3000);
