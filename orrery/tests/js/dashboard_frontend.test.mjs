// Unit tests for the Orrery Command Center frontend (orrery-zero/ops/dashboard/static/app.js).
//
// app.js is a classic browser script, so it is loaded into a node:vm context with a small fake
// DOM and its top-level functions are handed out through an epilogue appended to the source.
// Nothing here touches the network: fetch is a stub the tests control.
//
// Run:  node --test orrery/tests/js/dashboard_frontend.test.mjs
// ORRERY_DASHBOARD_APP_JS=<path> points the suite at another copy of app.js (used to prove the
// assertions fail against a deliberately broken copy).

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const APP_JS = process.env.ORRERY_DASHBOARD_APP_JS
  || path.resolve(HERE, "..", "..", "..", "orrery-zero", "ops", "dashboard", "static", "app.js");
const SOURCE = fs.readFileSync(APP_JS, "utf8");

const EXPORTED = [
  "escHtml", "safeHttpsUrl", "safeHfUrl", "orDash", "fmtUsd", "fmtNum", "fmtTok", "specRow", "specFlag",
  "tintLogLine", "computeParamBreakdown", "prepLossData", "relayRangeAvailable", "activeLossRange",
  "lossSummary", "tpsSummary", "paintLoss", "renderLossChart", "savePrefs", "syncRounds",
  "brandModeText", "fmtParamsShort", "applyStatus", "refreshAll", "pollTick",
  "playgroundGuard", "syncPlaygroundGuard", "playgroundStats", "runPlayground",
  "relayFreshness", "node1SyncEvidence", "node1EvidenceText", "node1CardView", "controlNode1",
  "MODEL_SPEC_FALLBACK", "prefs",
];
const EPILOGUE = `
;globalThis.__t = { ${EXPORTED.join(", ")},
  setPgExports: (v) => { pgExports = v; },
  setRangeChosen: (v) => { rangeChosen = v; },
  state: () => ({ pollInFlight, pollRerunWanted, rangeChosen }),
};`;

class FakeEl {
  constructor(id) {
    this.id = id || "";
    this._text = "";
    this._html = "";
    this.htmlWrites = 0;
    this.children = [];
    this.className = "";
    this.hidden = false;
    this.title = "";
    this.style = {};
    this.dataset = {};
    this.attrs = {};
    this.value = "";
    this.checked = false;
    this.disabled = false;
    this.options = [];
    this.selectedIndex = -1;
    this.listeners = {};
    this._q = new Map();
    this.classList = { toggle() {}, add() {}, remove() {}, contains: () => false };
  }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  set textContent(v) { this._text = String(v); this.children = []; }
  get innerHTML() { return this._html; }
  set innerHTML(v) { this._html = String(v); this.htmlWrites += 1; this._text = ""; this.children = []; }
  appendChild(c) { this.children.push(c); return c; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  querySelector(sel) {
    if (!this._q.has(sel)) this._q.set(sel, new FakeEl());
    return this._q.get(sel);
  }
  querySelectorAll() { return []; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 0, height: 0 }; }
  remove() {}
  get clientWidth() { return 0; }
  get clientHeight() { return 0; }
  get offsetWidth() { return 0; }
  get offsetHeight() { return 0; }
  get scrollHeight() { return 0; }
}

// Loads a fresh copy of app.js. opts.stored: the saved prefs JSON string (or null);
// opts.fetch(url, init): the fetch implementation (default: always rejects).
function load(opts = {}) {
  const els = new Map();
  const fetchCalls = [];
  const intervalFns = [];
  const errors = [];
  const stored = { value: opts.stored === undefined ? null : opts.stored };
  const el = (id) => {
    if (!els.has(id)) els.set(id, new FakeEl(id));
    return els.get(id);
  };
  const ctx = {
    console: { log() {}, warn() {}, error: (...a) => errors.push(a.map(String).join(" ")) },
    document: {
      getElementById: el,
      querySelectorAll: () => [],
      createElement: (tag) => { const e = new FakeEl(); e.tagName = String(tag).toUpperCase(); return e; },
      documentElement: {},
    },
    getComputedStyle: () => ({ getPropertyValue: () => "" }),
    fetch: (url, init) => {
      fetchCalls.push({ url: String(url), method: (init && init.method) || "GET" });
      return opts.fetch ? opts.fetch(String(url), init) : Promise.reject(new Error("no network in tests"));
    },
    setInterval: (fn) => { intervalFns.push(fn); return intervalFns.length; },
    setTimeout: () => 0,
    performance: { now: () => 0 },
    requestAnimationFrame: () => 0,
    navigator: {},
  };
  ctx.window = {
    localStorage: { getItem: () => stored.value, setItem: (_k, v) => { stored.value = String(v); } },
    location: { hostname: "127.0.0.1" },
    devicePixelRatio: 1,
    addEventListener() {},
  };
  vm.runInNewContext(SOURCE + EPILOGUE, ctx, { filename: APP_JS });
  return { t: ctx.__t, el, els, fetchCalls, intervalFns, errors, stored };
}

// Values built inside the vm context have that realm's prototypes; compare them as plain data.
const plain = (v) => JSON.parse(JSON.stringify(v));
const unescapeHtml = (s) =>
  s.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, "&");
const tick = () => new Promise((r) => setImmediate(r));
const settle = async () => { for (let i = 0; i < 8; i++) await tick(); };
const statusCalls = (app) => app.fetchCalls.filter((c) => c.url === "/api/status").length;
const renderErrors = (app) => app.errors.filter((e) => /\[orrery\]|render error/.test(e));

const HOSTILE_LINES = [
  "step 12/99 | loss=<img src=x onerror=alert(1)> | 5,000 tok/s <b>x</b>",
  "EVAL {'val_bpb': 0.7<script>alert(1)</script>}",
  "[DiLoCo <i>] merged <svg onload=1>",
  '{"event":"eval","k<x>":"</span><script>1</script>"}',
  '{"a\\"b<i>": 1, "c": "</span>"}',
  "error <script>alert(1)</script>",
  'warning "onmouseover=alert(1) x="',
  "<plain onclick=1> & 'single' \"double\"",
  'step 5 a="><img src=x onerror=alert(1)>=1',
  "</pre><script>alert(document.cookie)</script>",
  "timeout &lt;already-escaped&gt; &amp;",
];

test("escHtml escapes every HTML-significant character", () => {
  const { t } = load();
  assert.equal(t.escHtml(`<a href="x" onclick='y'>&`), "&lt;a href=&quot;x&quot; onclick=&#39;y&#39;&gt;&amp;");
  assert.equal(t.escHtml("&lt;"), "&amp;lt;");
  assert.equal(t.escHtml(null), "");
  assert.equal(t.escHtml(undefined), "");
  assert.equal(t.escHtml(0), "0");
  for (const ch of ["<", ">", '"', "'"]) assert.ok(!t.escHtml(`a${ch}b`).includes(ch), `raw ${ch} survived`);
});

test("specRow escapes label, value, class and title", () => {
  const { t } = load();
  const html = t.specRow("<b>l</b>", "<i>v</i>", '"><x', '"tip"<script>');
  assert.ok(html.includes("&lt;b&gt;l&lt;/b&gt;"));
  assert.ok(html.includes("&lt;i&gt;v&lt;/i&gt;"));
  assert.ok(html.includes('class="&quot;&gt;&lt;x"'));
  assert.ok(html.includes('title="&quot;tip&quot;&lt;script&gt;"'));
  // Only the six structural tags remain: div, span, /span, b, /b, /div.
  assert.equal((html.match(/</g) || []).length, 6);
  assert.equal((html.match(/>/g) || []).length, 6);
  const lowerHtml = html.toLowerCase();
  assert.ok(!lowerHtml.includes("<script") && !lowerHtml.includes("<i>") && !lowerHtml.includes("<x"));
  // The label's title defaults to the label itself, the value's title to the value.
  const row = t.specRow("MTP heads", "off", "off");
  assert.equal(row, '<div class="spec-row"><span title="MTP heads">MTP heads</span><b class="off" title="off">off</b></div>');
});

test("tintLogLine never emits markup taken from a log line", () => {
  const { t } = load();
  for (const line of HOSTILE_LINES) {
    const html = t.tintLogLine(line);
    const stripped = html.replace(/<span class="lg-[a-z-]+">|<\/span>/g, "");
    assert.ok(!/[<>"']/.test(stripped), `unescaped character left in: ${html}`);
    assert.ok(!/<(?!span class="lg-[a-z-]+">|\/span>)/.test(html), `foreign tag in: ${html}`);
    // Only the literal class names from app.js appear, and the text round-trips exactly.
    assert.equal(unescapeHtml(stripped), line);
    const opens = (html.match(/<span /g) || []).length, closes = (html.match(/<\/span>/g) || []).length;
    assert.equal(opens, closes, `unbalanced spans in: ${html}`);
  }
  assert.equal(t.tintLogLine(null), "");
  assert.ok(t.tintLogLine("step 7/9 | loss=1.5 | 1,000 tok/s").includes('<span class="lg-loss">1.5</span>'));
});

test("safeHttpsUrl accepts only well-formed https URLs", () => {
  const { t } = load();
  assert.equal(t.safeHttpsUrl("https://huggingface.co/jobs/a/b"), "https://huggingface.co/jobs/a/b");
  assert.equal(t.safeHttpsUrl("  https://ok.example/x  "), "https://ok.example/x");
  for (const bad of [
    "http://huggingface.co/x", "javascript:alert(1)", "JaVaScRiPt:alert(1)", "data:text/html,<script>1</script>",
    "//huggingface.co/x", "https://a b", 'https://x"onclick=1', "https://x'y", "https://x<y", "vbscript:x",
    "", null, undefined, "https://", "file:///c:/x", " javascript:https://huggingface.co/",
  ]) {
    assert.equal(t.safeHttpsUrl(bad), "", `accepted ${String(bad)}`);
  }
});

test("safeHfUrl pins the job link to https://huggingface.co/", () => {
  const { t } = load();
  assert.equal(t.safeHfUrl("https://huggingface.co/jobs/a/b"), "https://huggingface.co/jobs/a/b");
  assert.equal(t.safeHfUrl("HTTPS://HuggingFace.co/jobs/a"), "HTTPS://HuggingFace.co/jobs/a");
  for (const bad of [
    "https://evil.example/huggingface.co/", "https://huggingface.co.evil.example/x", "https://huggingface.co@evil.example/x",
    "https://evil.example/?https://huggingface.co/", "https://huggingface.co", "https://huggingface.co:8443/x",
    "https://xhuggingface.co/x", "https://sub.huggingface.co/x", "https://huggingface.co\\@evil.example/",
    "https://huggingface.co/\\evil", "http://huggingface.co/x", "javascript:alert(1)", "data:text/html,x", "", null,
  ]) {
    assert.equal(t.safeHfUrl(bad), "", `accepted ${String(bad)}`);
  }
});

test("computeParamBreakdown reproduces the reported 968,973,331 and its parts", () => {
  const { t } = load();
  const spec = t.MODEL_SPEC_FALLBACK;
  const pb = t.computeParamBreakdown(spec);
  assert.equal(pb.total, 968973331);
  assert.equal(pb.total, spec.reported_params);
  const counts = Object.fromEntries(plain(pb.rows).map((r) => [r.key, r.count]));
  assert.deepEqual(counts, { embed: 67108864, attn: 209715200, mlp: 692060160, norm: 89088, vres: 19 });
  assert.equal(pb.attnPerLayer, 10485760);
  assert.equal(pb.mlpPerLayer, 34603008);
  assert.equal(pb.perLayer, 45088768);
  // Variants: an untied head adds vocab*d; no value residual drops the L-1 scalars; no QK norm
  // drops L*2*head_dim gains.
  const untied = t.computeParamBreakdown({ ...plain(spec), tie_word_embeddings: false });
  assert.equal(untied.total, 968973331 + 32768 * 2048);
  assert.equal(t.computeParamBreakdown({ ...plain(spec), attn_value_residual: false }).total, 968973331 - 19);
  assert.equal(t.computeParamBreakdown({ ...plain(spec), qk_norm: false }).total, 968973331 - 20 * 2 * 128);
});

test("the header parameter count is derived from the spec", () => {
  const { t, el } = load();
  assert.equal(t.fmtParamsShort(968973331), "969M");
  assert.equal(t.fmtParamsShort(1234567890), "1.23B");
  assert.equal(t.fmtParamsShort(null), "—");
  assert.equal(el("brandModeSub").textContent, "zero-core-1b-gqa · 969M");
  const other = { ...plain(t.MODEL_SPEC_FALLBACK), name: "other", reported_params: 123400000 };
  assert.equal(t.brandModeText(other, true), "other · 123M · HF CLOUD RELAY");
  assert.equal(t.brandModeText(other, false), "other · 123M · 2-GPU DiLoCo v2.1");
  assert.equal(t.brandModeText(other, null), "other · 123M");
});

const TRAIN = [
  ...Array.from({ length: 10 }, (_, i) => ({ step: 10 * (i + 1), loss: 2 - i * 0.05, tokens: 1000 * (i + 1) })),
  ...Array.from({ length: 8 }, (_, i) => ({ step: 110 + 10 * i, loss: 1.4 - i * 0.02, tokens: 20000 + i, source: "hf_cloud" })),
];
const EVALS = [
  { step: 30, val_bpb: 0.9, val_loss: 1.9 }, { step: 60, val_bpb: 0.85 }, { step: 90, val_bpb: 0.8 },
  { step: 120, val_bpb: 0.95, source: "hf_cloud" }, { step: 140, val_bpb: 0.9, source: "hf_cloud" },
  { step: 160, val_bpb: 0.84, source: "hf_cloud" }, { step: 180, val_bpb: 0.8, source: "hf_cloud" },
];
const RELAY = { configured: true, handoff_step: 100, handoff_tokens: 10000 };

test("prepLossData splits local and cloud series and reads the relay range", () => {
  const { t } = load();
  const shuffled = [...TRAIN].reverse().concat([null, { step: null, loss: 1 }, { step: 5, loss: "nan" }, { step: 7 }]);
  const D = plain(t.prepLossData(shuffled, [...EVALS].reverse().concat([{ step: 1 }, null]), RELAY));
  assert.equal(D.local.length, 10);
  assert.equal(D.cloud.length, 8);
  assert.equal(D.all.length, 18);
  assert.deepEqual(D.local.map((p) => p.step), [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]);
  assert.ok(D.local.every((p) => p.cloud === false) && D.cloud.every((p) => p.cloud === true));
  assert.deepEqual(D.evals.map((e) => e.step), [30, 60, 90, 120, 140, 160, 180]);
  assert.deepEqual(D.evalsLocal.map((e) => e.step), [30, 60, 90]);
  assert.deepEqual(D.evalsCloud.map((e) => e.step), [120, 140, 160, 180]);
  assert.equal(D.evals[0].valLoss, 1.9);
  assert.equal(D.evals[1].valLoss, null);
  assert.equal(D.minStep, 10);
  assert.equal(D.maxStep, 180);
  assert.equal(D.handoff, 100);
  assert.equal(D.handoffTokens, 10000);
  assert.equal(D.cloudStart, 100);
  // EMA restarts per segment: the first point of each segment equals its raw loss.
  assert.ok(Math.abs(D.local[0].ema - D.local[0].loss) < 1e-12);
  assert.ok(Math.abs(D.cloud[0].ema - D.cloud[0].loss) < 1e-12);
  assert.equal(t.relayRangeAvailable(t.prepLossData(TRAIN, EVALS, RELAY)), true);

  // No configured relay: no handoff, the cloud band starts at the first cloud point.
  const U = plain(t.prepLossData(TRAIN, EVALS, { configured: false, handoff_step: 100 }));
  assert.equal(U.handoff, null);
  assert.equal(U.cloudStart, 110);
  assert.equal(t.relayRangeAvailable(t.prepLossData(TRAIN, EVALS, {})), false);
  // A handoff at or beyond the newest step is not a usable range.
  assert.equal(t.relayRangeAvailable(t.prepLossData(TRAIN, EVALS, { configured: true, handoff_step: 180 })), false);
  const E = plain(t.prepLossData(undefined, undefined, undefined));
  assert.deepEqual([E.all.length, E.evals.length, E.handoff, E.cloudStart], [0, 0, null, null]);
});

test("the loss chart opens on the relay range unless a range was saved", () => {
  const fresh = load({ stored: null });
  const withRelay = fresh.t.prepLossData(TRAIN, EVALS, RELAY);
  const noRelay = fresh.t.prepLossData(TRAIN, EVALS, {});
  assert.equal(fresh.t.state().rangeChosen, false);
  assert.equal(fresh.t.activeLossRange(withRelay), "relay");
  assert.equal(fresh.t.activeLossRange(noRelay), "all");
  assert.equal(fresh.t.activeLossRange(null), "all");
  // Saving another preference must not freeze the default range.
  fresh.t.savePrefs();
  assert.equal("range" in JSON.parse(fresh.stored.value), false);

  // A saved range is respected, including a saved "all" while a relay range exists.
  for (const range of ["all", "recent", "relay"]) {
    const saved = load({ stored: JSON.stringify({ range }) });
    assert.equal(saved.t.state().rangeChosen, true);
    assert.equal(saved.t.activeLossRange(saved.t.prepLossData(TRAIN, EVALS, RELAY)), range);
    saved.t.savePrefs();
    assert.equal(JSON.parse(saved.stored.value).range, range);
  }
  const savedRelay = load({ stored: JSON.stringify({ range: "relay" }) });
  assert.equal(savedRelay.t.activeLossRange(savedRelay.t.prepLossData(TRAIN, EVALS, {})), "all");
  // Prefs saved before this change that hold only ema/log count as "no range chosen".
  assert.equal(load({ stored: JSON.stringify({ ema: false }) }).t.state().rangeChosen, false);
  assert.equal(load({ stored: "{not json" }).t.state().rangeChosen, false);
});

// A canvas 2D context that records every stroked polyline as a list of [x, y] points.
function recordingContext() {
  const paths = [];
  let cur = [];
  const target = {
    beginPath: () => { cur = []; },
    moveTo: (x, y) => { cur.push([x, y]); },
    lineTo: (x, y) => { cur.push([x, y]); },
    stroke: () => { paths.push(cur.slice()); },
    measureText: (s) => ({ width: String(s).length * 6 }),
    createLinearGradient: () => ({ addColorStop() {} }),
  };
  const ctx = new Proxy(target, {
    get: (obj, k) => (k in obj ? obj[k] : () => {}),
    set: (obj, k, v) => { obj[k] = v; return true; },
  });
  return { ctx, paths };
}

test("local and cloud evals are drawn as separate traces", () => {
  const { t } = load();
  const D = t.prepLossData(TRAIN, EVALS, RELAY);
  for (const range of ["all", "relay"]) {
    t.prefs.range = range;
    t.setRangeChosen(true);
    const { ctx, paths } = recordingContext();
    const res = t.paintLoss({ data: D, hover: null }, ctx, 900, 420);
    assert.ok(res && !res.empty, "chart painted");
    const lengths = paths.map((p) => p.length);
    // Train traces (raw + EMA per segment), so the recorder demonstrably sees polylines.
    assert.equal(lengths.filter((n) => n === 10).length, 2, `local train traces (${range})`);
    assert.equal(lengths.filter((n) => n === 8).length, 2, `cloud train traces (${range})`);
    const localEval = paths.filter((p) => p.length === 3), cloudEval = paths.filter((p) => p.length === 4);
    assert.equal(localEval.length, 1, `one local eval trace (${range})`);
    assert.equal(cloudEval.length, 1, `one cloud eval trace (${range})`);
    assert.equal(lengths.filter((n) => n === 7).length, 0, `no joined 7-point eval line (${range})`);
    const maxLocalX = Math.max(...localEval[0].map((p) => p[0])), minCloudX = Math.min(...cloudEval[0].map((p) => p[0]));
    assert.ok(maxLocalX < minCloudX, "the two eval traces do not overlap in x");
  }
});

test("chart canvases carry role=img and a data summary as aria-label", () => {
  const { t, el } = load();
  assert.match(t.lossSummary(null), /waiting for training steps/);
  const D = t.prepLossData(TRAIN, EVALS, RELAY);
  const summary = t.lossSummary(D);
  assert.match(summary, /steps 10 to 180/);
  assert.match(summary, /latest loss 1\.2600 at step 180 on the HF cloud relay/);
  assert.match(summary, /7 held-out evals, latest val_bpb 0\.8000 at step 180/);
  assert.match(summary, /HF relay handoff at step 100/);
  assert.match(t.lossSummary(t.prepLossData(TRAIN.slice(0, 10), [], {})), /local 2-GPU run; no held-out evals yet\.$/);

  t.renderLossChart(TRAIN, EVALS, RELAY);
  const canvas = el("lossChart").children[0];
  assert.equal(canvas.tagName, "CANVAS");
  assert.equal(canvas.getAttribute("role"), "img");
  assert.equal(canvas.getAttribute("aria-label"), summary);

  assert.match(t.tpsSummary(null), /waiting/);
  assert.match(t.tpsSummary({ mode: "cloud", points: [{ tok: 50000 }, { tok: 52000 }], median: 51000, localBaseline: 12700 }),
    /over 2 samples: median 51.000, latest 52.000; local 2-GPU baseline 12.700\.$/);
  assert.match(t.tpsSummary({ mode: "local", rounds: [{ total: 12000 }, { total: 13000 }], median: 12500 }),
    /last 2 DiLoCo sync rounds: median 12.500, latest 13.000\.$/);
  assert.match(t.tpsSummary({ mode: "local", rounds: [] }), /waiting for sync rounds/);
});

test("missing telemetry renders as an em dash, never 0 or a built-in default", () => {
  const { t, el, errors } = load();
  assert.equal(t.orDash(undefined), "—");
  assert.equal(t.orDash(null), "—");
  assert.equal(t.orDash(""), "—");
  assert.equal(t.orDash(NaN), "—");
  assert.equal(t.orDash(0), "0");
  assert.equal(t.fmtUsd(undefined), "—");
  assert.equal(t.fmtUsd(0), "$" + (0).toLocaleString(undefined, { minimumFractionDigits: 2 }));
  assert.equal(t.fmtNum(""), "—");
  assert.equal(t.fmtNum(Infinity), "—");

  // Local view, empty payload.
  t.applyStatus({});
  assert.deepEqual(errors.filter((e) => /\[orrery\]|render error/.test(e)), []);
  assert.equal(el("hfBudget").textContent, "— / —");
  assert.equal(el("progTotal").textContent, "—");
  assert.equal(el("progPct").textContent, "—");
  assert.equal(el("progTokens").textContent, "—");
  assert.equal(el("kpiDisk").textContent, "—");
  assert.equal(el("kpiCommit").textContent, "—");
  assert.equal(el("kpiVersion").textContent, "DiLoCo v— · — PeerLost (30s bound)");
  assert.equal(el("milestoneTicks").children.length, 0);
  for (const id of ["hfBudget", "kpiSplit", "kpiVersion", "hfTokens", "hfSpeed", "progTotal", "kpiGrad", "hfCloudTitle"]) {
    assert.ok(!/49\.8|2\.75|15\.00B|rtx-pro-6000|RTX PRO 6000/.test(el(id).textContent), `${id} shows a built-in default: ${el(id).textContent}`);
  }
  const sync = plain(t.syncRounds([{ committed_tok_s: 12000, version: 3 }, { committed_tok_s: 0 }]));
  assert.deepEqual(sync, [{ version: 3, step: null, total: 12000, main: null, node1: null }]);

  // Cloud view where the server reports a rate but no price, burst, epoch or family.
  t.applyStatus({ mode: "hf_cloud", cloud_relay: { configured: true, active: true, job_id: "j1", tok_per_usd: 5e7, recent_tok_s: 50000 } });
  assert.deepEqual(errors.filter((e) => /\[orrery\]|render error/.test(e)), []);
  assert.equal(el("kpiSplit").textContent, "50.0M tok/$ · — (—/hr)");
  assert.match(el("kpiVersion").textContent, /^HF Burst #— \(s\+—\) · \+— cloud tok$/);
  assert.match(el("kpiGrad").textContent, /ep — · —$/);
  assert.equal(el("hfBudget").textContent, "— / — (— left)");
  assert.match(el("hfTokens").textContent, /B#— \(—\/—m\)$/);
  assert.equal(el("hfBudgetBar").style.width, "0%");
  assert.match(el("phaseBadge").textContent, /—\/—$/);
  assert.equal(el("hfCloudTitle").textContent, "HF Cloud · —");
  assert.equal(el("hfMetaLine").textContent, "Job j1 · no ckpt uploaded yet");

  // Reported values pass straight through.
  t.applyStatus({
    mode: "hf_cloud",
    main_gpu: { disk_free_gib: 412.5 },
    cloud_relay: { configured: true, active: true, job_id: "j1", tok_per_usd: 5e7, recent_tok_s: 50000, hourly_usd: 3.5, flavor: "a100", burst_index: 2, budget_cap_usd: 20, live_spent_usd: 5, budget_remaining_usd: 15, budget_pct: 25 },
  });
  assert.match(el("kpiSplit").textContent, /· a100 \(\$3[.,]50\/hr\)$/);
  assert.match(el("kpiVersion").textContent, /^HF Burst #2 /);
  assert.match(el("hfBudget").textContent, /^\$5[.,]00 \/ \$20[.,]00 \(\$15[.,]00 left\)$/);
  assert.equal(el("hfBudgetBar").style.width, "25%");
  assert.equal(el("kpiDisk").textContent, "412.5 GiB free");
});

test("the HF job link only ever points at huggingface.co", () => {
  const { t, el } = load();
  const relay = (job_url) => ({ mode: "hf_cloud", cloud_relay: { configured: true, active: true, job_id: "j1", job_url } });
  t.applyStatus(relay("https://huggingface.co/jobs/u/j1"));
  assert.equal(el("hfJobLink").href, "https://huggingface.co/jobs/u/j1");
  assert.equal(el("hfJobLink").style.display, "inline-flex");
  for (const bad of ["https://evil.example/jobs/u/j1", "javascript:alert(1)", "https://huggingface.co.evil.example/", undefined]) {
    t.applyStatus(relay(bad));
    assert.equal(el("hfJobLink").href, "#", `link kept for ${String(bad)}`);
    assert.equal(el("hfJobLink").style.display, "none");
  }
});

test("the training recipe is rebuilt only when the fingerprint changes", () => {
  const { t, el, errors } = load();
  const fp = { preset: "zero-core-1b-gqa", optimizer: "muon", lr: 0.0006, seq_len: 2048, batch_size: 32, grad_accum: 4, train_flags: ["--a", "<b>--x</b>"] };
  const status = (tokens, fingerprint) => ({
    mode: "hf_cloud",
    metrics: { global_tokens_est: tokens, last_eval: { val_bpb: 0.75846, step: 13600 } },
    cloud_relay: { configured: true, active: true, job_id: "j1", remote_latest: { step: 826, run_fingerprint: fingerprint } },
  });
  const recipe = el("modelRecipe");
  const live = (key) => recipe.querySelector(`[data-live="${key}"]`).textContent;

  t.applyStatus(status(2538471424, fp));
  assert.deepEqual(errors.filter((e) => /\[orrery\]|render error/.test(e)), []);
  assert.equal(recipe.htmlWrites, 1);
  assert.equal(live("tokens"), "2.538B");
  assert.equal(live("tokPerParam"), (2538471424 / 968973331).toFixed(2));
  assert.equal(live("valBpb"), "0.7585 @ s13600");
  assert.ok(recipe.innerHTML.includes("Trained seq"));
  assert.ok(recipe.innerHTML.includes(`>${(262144).toLocaleString()}</b>`), "tokens per step = 2048 * 32 * 4");
  assert.ok(recipe.innerHTML.includes("&lt;b&gt;--x&lt;/b&gt;") && !recipe.innerHTML.includes("<b>--x</b>"));

  // New tokens and a new eval: values change in place, the markup is not rebuilt.
  const next = status(2600000000, { ...fp });
  next.metrics.last_eval = { val_bpb: 0.7, step: 13800 };
  t.applyStatus(next);
  assert.equal(recipe.htmlWrites, 1, "recipe markup rebuilt on a poll that only changed tokens");
  assert.equal(live("tokens"), "2.600B");
  assert.equal(live("valBpb"), "0.7000 @ s13800");

  t.applyStatus(status(2600000000, { ...fp, seq_len: 4096 }));
  assert.equal(recipe.htmlWrites, 2);

  // Missing run-state values are dashes; a missing grad_accum is not assumed to be 1.
  const { grad_accum: _dropped, ...noAccum } = fp;
  const bare = status(undefined, noAccum);
  bare.metrics = {};
  t.applyStatus(bare);
  assert.equal(live("tokens"), "—");
  assert.equal(live("tokPerParam"), "—");
  assert.equal(live("valBpb"), "—");
  assert.ok(recipe.innerHTML.includes("32 × —"));
  assert.ok(!recipe.innerHTML.includes("Tokens per step"));
});

test("the model hero separates max positions from the trained sequence length", () => {
  const { t, el } = load();
  const hero = el("modelHero");
  assert.ok(hero.innerHTML.includes("<span>Max positions</span>"));
  assert.ok(!hero.innerHTML.includes("<span>Context</span>"));
  assert.ok(hero.innerHTML.includes('data-stat="positions"'));
  const sub = hero.querySelector('[data-stat="positions"] i');
  const cloud = (fingerprint) => ({ cloud_relay: { configured: true, job_id: "j1", remote_latest: { run_fingerprint: fingerprint } } });
  t.applyStatus(cloud({ preset: "zero-core-1b-gqa", optimizer: "muon", seq_len: 2048 }));
  assert.equal(sub.textContent, "trained seq " + (2048).toLocaleString());
  t.applyStatus({});
  assert.equal(sub.textContent, "vocab " + (32768).toLocaleString());
});

test("model panel wording: MTP heads, value residual from layer 0, static consistency check", () => {
  const { el } = load();
  const grid = el("modelSpecGrid").innerHTML;
  assert.ok(grid.includes('<span title="Multi-token prediction heads (mtp_steps)">MTP heads</span><b class="off" title="off">off</b>'));
  assert.ok(!grid.includes("Multi-token prediction heads</span>"));
  assert.ok(grid.includes("v = λ·v + (1−λ)·v₀, v₀ from layer 0, mixed into layers 1–19"));
  const diagram = el("modelDiagram").innerHTML;
  assert.ok(diagram.includes("v₀ from layer 0"));
  assert.ok(diagram.includes("(layers 1–19, λ learned)"));
  assert.ok(!/v₁|block 1\b|blocks 2/.test(diagram));
  const table = el("modelParamTable").innerHTML;
  assert.ok(table.includes("Consistency check ✓"));
  assert.ok(table.includes("formula total = the export's reported count"));
  assert.ok(!/matches<\/b> the reported/.test(table));
  assert.ok(table.includes(">Attention × 20</td>"));
});

test("status polls never overlap", async () => {
  const pending = [];
  const app = load({
    fetch: (url) => (url === "/api/status"
      ? new Promise((resolve, reject) => pending.push({ resolve, reject }))
      : Promise.reject(new Error("no network in tests"))),
  });
  assert.equal(app.intervalFns.length, 1, "one poll timer");
  const timerTick = app.intervalFns[0];
  assert.equal(statusCalls(app), 1, "the initial poll");
  assert.equal(app.t.state().pollInFlight, true);

  // Timer ticks while a poll is in flight are skipped outright.
  timerTick(); timerTick(); timerTick();
  await settle();
  assert.equal(statusCalls(app), 1);
  assert.equal(app.t.state().pollRerunWanted, false);

  // Explicit refreshes do not overlap either; together they ask for exactly one follow-up.
  app.t.refreshAll(); app.t.refreshAll();
  await settle();
  assert.equal(statusCalls(app), 1);
  assert.equal(app.t.state().pollRerunWanted, true);

  pending.shift().resolve({ json: async () => ({}) });
  await settle();
  assert.equal(statusCalls(app), 2, "one follow-up poll after the first finished");
  assert.equal(app.t.state().pollInFlight, true);
  timerTick();
  await settle();
  assert.equal(statusCalls(app), 2);

  // A failed poll releases the guard as well.
  pending.shift().reject(new Error("link lost"));
  await settle();
  assert.equal(app.t.state().pollInFlight, false);
  assert.equal(app.el("connBadge").hidden, false);
  timerTick();
  await settle();
  assert.equal(statusCalls(app), 3);
  assert.equal(pending.length, 1);
});

test("the live mark steps once per answered poll and stands still otherwise", async () => {
  const pending = [];
  const app = load({
    fetch: (url) => (url === "/api/status"
      ? new Promise((resolve, reject) => pending.push({ resolve, reject }))
      : Promise.reject(new Error("no network in tests"))),
  });
  const a = app.el("orbitA"), b = app.el("orbitB");
  assert.equal(a.style.transform, undefined, "no step before the first answer");
  pending.shift().resolve({ json: async () => ({}) });
  await settle();
  assert.equal(a.style.transform, "rotate(12deg)");
  assert.equal(b.style.transform, "rotate(-20deg)");
  // no answer, no step: a ring that stopped stepping means the page is not receiving data
  app.intervalFns[0]();
  await settle();
  pending.shift().reject(new Error("link lost"));
  await settle();
  assert.equal(a.style.transform, "rotate(12deg)");
  app.intervalFns[0]();
  await settle();
  pending.shift().resolve({ json: async () => ({}) });
  await settle();
  assert.equal(a.style.transform, "rotate(24deg)");
  assert.equal(b.style.transform, "rotate(-40deg)");
  // nothing in app.js draws on a timer or a self-scheduling animation frame: the one interval is the poll
  assert.equal(app.intervalFns.length, 1);
  assert.equal((SOURCE.match(/requestAnimationFrame\(/g) || []).length, 1, "only the coalesced chart redraw");
});

// Shape of /api/checkpoints "exports" on the live server (newest first).
const EXPORTS = [
  { id: "1b-stage-2.25B-relay", has_hf: true, hf_rel: "exports/1b-stage-2.25B-relay/hf", gguf_name: null, gguf_rel: null },
  { id: "1b-stage-1.00B", has_hf: true, hf_rel: "exports/1b-stage-1.00B/hf", gguf_name: "orrery-1b-optb-stage-1.00B-f16.gguf", gguf_rel: "exports/1b-stage-1.00B/orrery-1b-optb-stage-1.00B-f16.gguf" },
];

test("playground blocks the Sonder engine for an export that has no GGUF", async () => {
  const app = load();
  const { t, el } = app;
  const guard = (source, engine, exports = EXPORTS) => plain(t.playgroundGuard(source, engine, exports));

  const blocked = guard("exports/1b-stage-2.25B-relay/hf", "sonder_infer_cpu");
  assert.equal(blocked.block, true);
  assert.match(blocked.note, /1b-stage-2\.25B-relay has no exported GGUF/);
  assert.deepEqual(guard("exports/1b-stage-2.25B-relay/hf", "pytorch_cpu"), { block: false, note: "" });
  assert.deepEqual(guard("exports/1b-stage-1.00B/hf", "sonder_infer_cpu"), { block: false, note: "" });
  assert.deepEqual(guard(EXPORTS[1].gguf_rel, "sonder_infer_cpu"), { block: false, note: "" });
  // latest .pt has no GGUF: allowed, but the substitution is announced by name.
  const latest = guard("latest_pt", "sonder_infer_cpu");
  assert.equal(latest.block, false);
  assert.match(latest.note, /newest exported GGUF instead: orrery-1b-optb-stage-1\.00B-f16\.gguf/);
  assert.equal(guard("latest_pt", "sonder_infer_cpu", [EXPORTS[0]]).block, true);
  assert.equal(guard("latest_pt", "sonder_infer_cpu", null).block, true);
  assert.deepEqual(guard("latest_pt", "pytorch_cpu", []), { block: false, note: "" });

  // DOM: the warning shows and Generate is disabled, and a click cannot reach the server.
  await settle();
  t.setPgExports(EXPORTS);
  el("pgSource").value = "exports/1b-stage-2.25B-relay/hf";
  el("pgEngine").value = "sonder_infer_cpu";
  el("pgPrompt").value = "def f():";
  t.syncPlaygroundGuard();
  assert.equal(el("pgRunBtn").disabled, true);
  assert.equal(el("pgWarn").hidden, false);
  assert.match(el("pgWarn").textContent, /has no exported GGUF/);
  assert.equal(el("pgWarn").className, "pg-warn block");
  el("pgRunBtn").disabled = false; // as if re-enabled by hand in devtools
  await t.runPlayground();
  await settle();
  assert.equal(app.fetchCalls.filter((c) => c.method === "POST").length, 0, "a blocked generation was sent");
  assert.equal(el("pgRunBtn").disabled, true);

  // Changing the engine (the registered change handler) clears the block.
  el("pgEngine").value = "pytorch_cpu";
  assert.ok(el("pgEngine").listeners.change && el("pgSource").listeners.change, "change handlers registered");
  el("pgEngine").listeners.change[0]();
  assert.equal(el("pgRunBtn").disabled, false);
  assert.equal(el("pgWarn").hidden, true);

  el("pgSource").value = "latest_pt";
  el("pgEngine").value = "sonder_infer_cpu";
  t.syncPlaygroundGuard();
  assert.equal(el("pgRunBtn").disabled, false);
  assert.equal(el("pgWarn").hidden, false);
  assert.equal(el("pgWarn").className, "pg-warn");
});

test("playground stats name the model that ran and label the rate honestly", () => {
  const { t } = load();
  const sonder = t.playgroundStats({
    ok: true, engine: "sonder_infer_cpu", model_file: "orrery-1b-optb-stage-1.00B-f16.gguf",
    fallback_note: "latest training state has no GGUF; ran newest exported GGUF 1b-stage-1.00B",
    wall_s: 12.5, load_s: 12.5, generated_tokens: 48, tok_per_s: 3.84,
  }, "Latest Saved Checkpoint");
  assert.match(sonder, /^sonder_infer_cpu · ran orrery-1b-optb-stage-1\.00B-f16\.gguf · note: latest training state has no GGUF/);
  assert.match(sonder, /up to 48 tok · ≈ 3\.84 tok\/s incl\. load \(wall 12\.5s\)/);
  assert.ok(!/48 tok @/.test(sonder));

  const torch = t.playgroundStats({ ok: true, engine: "pytorch_cpu_orrery", load_s: 9.1, gen_s: 4.2, generated_tokens: 40, tok_per_s: 9.52 }, "Exported Stage: 1b-stage-2.25B-relay (HF)");
  assert.match(torch, /requested Exported Stage: 1b-stage-2\.25B-relay \(HF\) \(server did not name the model it ran\)/);
  assert.match(torch, /40 tok @ 9\.52 tok\/s \(gen 4\.2s · load 9\.1s\)/);
  assert.ok(!/incl\. load/.test(torch));
  assert.match(t.playgroundStats({}, undefined), /^— · requested — /);
});

// ---- freshness of the HF relay: polling is not progress ---------------------------------------------

const NOW = Date.parse("2026-01-02T12:10:00Z");
const ago = (sec) => new Date(NOW - sec * 1000).toISOString();
// applyStatus reads the wall clock of its own vm realm, so page-level cases count back from the real now.
const wallAgo = (sec) => new Date(Date.now() - sec * 1000).toISOString();
const relayAt = (over) => ({
  configured: true, active: true, job_live: true, job_id: "j1", job_stage: "RUNNING",
  last_poll_at: ago(4), polled_utc: ago(4), last_backend_success_at: ago(4), last_step_advanced_at: ago(20),
  progress_status: "running", progress_status_reason: "step advanced 20 s ago", backend_ok: true, api_error: null,
  recent_tok_s: 29000, tok_per_usd: 5e7,
  ...over,
});

test("relayFreshness reports the step advance, not the poll", () => {
  const { t } = load();
  const ok = plain(t.relayFreshness(relayAt({}), NOW));
  assert.equal(ok.status, "running");
  assert.equal(ok.backendDown, false);
  assert.equal(ok.warn, false);
  assert.equal(ok.sub, "Step advanced 20s ago");
  assert.equal(ok.pillSuffix, "");

  // The page and the bridge both polled 4 s ago, but the step last moved 12 minutes ago.
  const stale = plain(t.relayFreshness(relayAt({
    last_step_advanced_at: ago(720), progress_status: "stale", progress_status_reason: "the job is RUNNING but no step advanced for 720 s",
  }), NOW));
  assert.equal(stale.status, "stale");
  assert.equal(stale.warn, true);
  assert.equal(stale.sub, "No new step · 12m ago");
  assert.equal(stale.pillSuffix, " · STALE");
  assert.match(stale.title, /Training progress: stale \(the job is RUNNING but no step advanced for 720 s\)/);
  assert.match(stale.title, /Last step advance: .*12m ago/);
  assert.match(stale.title, /Last poll attempt: .*4s ago/);
  assert.ok(!/4s ago/.test(stale.sub), "the poll age must not be shown as the training age");

  const stopped = plain(t.relayFreshness(relayAt({ job_live: false, job_stage: "COMPLETED", progress_status: "stopped", last_step_advanced_at: ago(7200) }), NOW));
  assert.equal(stopped.status, "stopped");
  assert.equal(stopped.sub, "Job stopped · last step 2.0h ago");
  assert.equal(stopped.pillSuffix, "");            // the stage pill already says COMPLETED

  // A payload from an older server has none of the fields: nothing is claimed.
  const old = plain(t.relayFreshness({ configured: true, active: true, job_live: true, polled_utc: ago(4) }, NOW));
  assert.equal(old.status, "unknown");
  assert.equal(old.sub, "HF poll 4s ago · no step observed");
  for (const junk of [null, undefined, {}, { progress_status: "<img src=x>", last_step_advanced_at: "nope" }]) {
    const f = plain(t.relayFreshness(junk, NOW));
    assert.equal(f.status, "unknown");
    assert.ok(!/[<>]/.test(f.sub + f.title));
  }
});

test("a backend failure stays visible although the local poll works", () => {
  const { t, el, errors } = load();
  const down = relayAt({
    job_stage: "UNKNOWN", job_live: false, api_error: "ConnectionError: hub unreachable", backend_ok: false,
    last_backend_success_at: ago(180), last_step_advanced_at: ago(200), progress_status: "unknown",
    progress_status_reason: "the HF backend has not answered for 180 s",
  });
  const f = plain(t.relayFreshness(down, NOW));
  assert.equal(f.backendDown, true);
  assert.equal(f.warn, true);
  assert.equal(f.sub, "HF backend failing · last OK 3m ago");
  assert.equal(f.pillSuffix, " · NO BACKEND");
  assert.match(f.title, /Backend error: ConnectionError: hub unreachable/);
  assert.equal(plain(t.relayFreshness(relayAt({ api_error: "boom", backend_ok: false, last_backend_success_at: null }), NOW)).sub,
    "HF backend failing · never answered");

  // Through the page: the local /api/status answered fine, the tile still says the backend is failing.
  t.applyStatus({
    mode: "hf_cloud", metrics: {},
    cloud_relay: { ...down, last_poll_at: wallAgo(4), last_backend_success_at: wallAgo(180), last_step_advanced_at: wallAgo(200) },
  });
  assert.deepEqual(renderErrors({ errors }), []);
  assert.equal(el("kpiLastSync").textContent, "HF backend failing · last OK 3m ago");
  assert.match(el("kpiTileSync").title, /Backend error: ConnectionError: hub unreachable/);
  assert.match(el("hfStatusPill").textContent, /NO BACKEND$/);
  assert.match(el("hfMetaLine").textContent, /API err: ConnectionError: hub unreachable/);
});

test("ETA chips are suspended while progress is stale, and say why", () => {
  const { t, el, errors } = load();
  const chips = () => el("progEta").children.map((c) => c.textContent);
  t.applyStatus({
    mode: "hf_cloud",
    metrics: { eta_next_stage_h: 2.5, eta_pre_decay_h: 30, eta_15b_h: 100, eta_suspended: false, next_stage_b: 3, total_tokens_budget: 15e9 },
    cloud_relay: relayAt({ last_poll_at: wallAgo(4), last_backend_success_at: wallAgo(4), last_step_advanced_at: wallAgo(20) }),
  });
  assert.deepEqual(renderErrors({ errors }), []);
  assert.deepEqual(chips(), ["Next stage · 3B2.5 h", "Pre-decay · 12.75B30.0 h", "Budget · 15B4.2 d"]);
  assert.equal(el("progEta").title, "");
  assert.equal(el("kpiLastSync").textContent, "Step advanced 20s ago");
  assert.equal(el("hfStatusPill").textContent, "RUNNING");
  assert.ok(!/sample/.test(el("hfSpeed").textContent));

  t.applyStatus({
    mode: "hf_cloud",
    metrics: {
      eta_next_stage_h: null, eta_pre_decay_h: null, eta_15b_h: null, next_stage_b: 3, total_tokens_budget: 15e9,
      eta_suspended: true, eta_suspended_reason: "the job is RUNNING but no step advanced for 720 s",
    },
    cloud_relay: relayAt({
      last_poll_at: wallAgo(4), last_backend_success_at: wallAgo(4), last_step_advanced_at: wallAgo(720), progress_status: "stale",
    }),
  });
  assert.deepEqual(chips(), ["Next stage · 3Bpaused", "Pre-decay · 12.75Bpaused", "Budget · 15Bpaused"]);
  assert.equal(el("progEta").title, "ETA suspended: the job is RUNNING but no step advanced for 720 s");
  assert.match(el("hfStatusPill").textContent, /^RUNNING · STALE$/);
  assert.match(el("hfSpeed").textContent, /tok\/s .* · sample 12m ago$/);
  assert.equal(el("kpiLastSync").textContent, "No new step · 12m ago");

  // A missing ETA without the suspended flag is just unknown, as before.
  t.applyStatus({ mode: "hf_cloud", metrics: { next_stage_b: 3 }, cloud_relay: relayAt({}) });
  assert.deepEqual(chips().map((c) => c.slice(-1)), ["—", "—", "—"]);
  assert.equal(el("progEta").title, "");
});

const NODE1_BUTTONS = ["node1StartBtn", "node1RestartBtn", "node1StopBtn", "node1HealthBtn"];
// Five DiLoCo sync rows as /api/status reports them; `remote_tokens` is Node1's part of each round.
const syncRows = (remote, lastAgoSec) => remote.map((rt, i) => ({
  version: 100 + i, step: 1000 + i * 10, main_tokens: 1_310_720, remote_tokens: rt,
  committed_tok_s: 12000, main_tok_s: 9000, node1_tok_s: rt ? 3000 : 0,
  time_utc: new Date(Date.now() - (lastAgoSec + (remote.length - 1 - i) * 120) * 1000).toISOString(),
}));

test("Node1 without an SSH host reads as not configured, never as unreachable or stopped", async () => {
  const app = load();
  const { t, el, errors } = app;
  t.applyStatus({
    metrics: { steady_node1_tok_s: 3000, node1_share_pct: 25, sync_series: syncRows([655360, 655360, 0, 655360, 655360], 180) },
    node1: { reachable: false, worker_running: false, status: "unconfigured" },
  });
  assert.deepEqual(renderErrors({ errors }), []);
  const pill = el("node1StatusPill");
  assert.equal(pill.textContent, "STATUS NOT CONFIGURED");
  assert.equal(pill.className, "pill");
  assert.equal(el("node1Note").hidden, false);
  assert.match(el("node1Note").textContent, /^Node1 status not configured: set ORRERY_NODE1_SSH_HOST \(see start_dashboard\.ps1\)\./);
  assert.match(el("node1Note").textContent, /Controls are off until then\.$/);
  for (const id of ["node1StatusPill", "node1Note", "node1Evidence"]) {
    assert.ok(!/unreachable|not connected|offline|stopped|disconnected/i.test(el(id).textContent), `${id}: ${el(id).textContent}`);
  }
  // The card repeats what the token view shows from the same sync rows.
  assert.equal(el("node1Evidence").hidden, false);
  assert.equal(el("node1Evidence").textContent,
    "From metrics: Node1 contributed tokens in 4 of the last 5 DiLoCo syncs (latest v104, 3m ago).");
  assert.match(el("node1Share").textContent, /tok\/s \(25[.,]0%\)$/);
  for (const id of NODE1_BUTTONS) {
    assert.equal(el(id).disabled, true, id);
    assert.match(el(id).title, /ORRERY_NODE1_SSH_HOST is not set/, id);
  }
  // A click that still gets through sends nothing and explains itself.
  for (const action of ["start", "stop", "restart", "health"]) await t.controlNode1(action);
  assert.equal(app.fetchCalls.filter((c) => c.url === "/api/control/node1").length, 0);
  const toasts = el("toastBar").children.map((c) => c.textContent);
  assert.equal(toasts.length, 4);
  assert.ok(toasts.every((x) => /^Node1 status not configured: set ORRERY_NODE1_SSH_HOST/.test(x)), toasts.join(" | "));

  // The server's own wording (an invalid host name, say) is shown when it sends one.
  t.applyStatus({ node1: { reachable: false, status: "unconfigured", status_detail: "Node1 status not configured: bad host." } });
  assert.equal(el("node1Note").textContent, "Node1 status not configured: bad host. Controls are off until then.");
  assert.equal(el("node1Evidence").hidden, true);
  assert.equal(el("node1Evidence").textContent, "");
});

test("a configured Node1 that does not answer stays UNREACHABLE and keeps its controls", () => {
  const { t, el, errors } = load();
  t.applyStatus({ node1: { reachable: false, status: "unconfigured" } });
  t.applyStatus({
    metrics: { sync_series: syncRows([0, 0, 0], 600) },
    node1: { reachable: false, worker_running: false, status: "unreachable", ssh_err: "ssh: connect to host node1 port 22: Connection timed out" },
  });
  assert.deepEqual(renderErrors({ errors }), []);
  assert.equal(el("node1StatusPill").textContent, "UNREACHABLE");
  assert.equal(el("node1StatusPill").className, "pill warn");
  assert.equal(el("node1Note").hidden, false);
  assert.equal(el("node1Note").textContent, "SSH probe of Node1 failed: the configured host did not answer.");
  assert.match(el("node1Note").title, /Connection timed out/);
  assert.ok(!/not configured|ORRERY_NODE1_SSH_HOST/.test(el("node1Note").textContent + el("node1StatusPill").textContent));
  assert.equal(el("node1Evidence").textContent, "From metrics: no Node1 tokens in the last 3 DiLoCo syncs.");
  for (const id of NODE1_BUTTONS) {
    assert.equal(el(id).disabled, false, id);
    assert.equal(el(id).title, "", id);
  }
  // An older server that sends no status field for a failed probe reads the same way.
  t.applyStatus({ node1: { reachable: false, ssh_err: "boom" } });
  assert.equal(el("node1StatusPill").textContent, "UNREACHABLE");
  assert.equal(el("node1Evidence").hidden, true);

  // The other states are unchanged and carry no note.
  const states = [
    [{ node1: { status: "initializing" } }, "PROBING…", "pill warn"],
    [{ node1: { reachable: true, worker_running: true, status: "ok" } }, "CONNECTED", "pill ok"],
    [{ node1: { reachable: true, worker_running: false, status: "ok" } }, "STOPPED", "pill bad"],
    [{ mode: "hf_cloud", node1: { reachable: true, worker_running: false, status: "ok" } }, "PAUSED · RELAY", "pill info"],
  ];
  for (const [payload, text, cls] of states) {
    t.applyStatus(payload);
    assert.equal(el("node1StatusPill").textContent, text);
    assert.equal(el("node1StatusPill").className, cls);
    assert.equal(el("node1Note").hidden, true, text);
    assert.equal(el("node1Evidence").hidden, true, text);
    for (const id of NODE1_BUTTONS) assert.equal(el(id).disabled, false, `${text} ${id}`);
  }
  assert.equal(el("node1StatusPill").title, "Paused while the HF cloud relay trains");
});

test("node1SyncEvidence counts Node1 tokens in the last sync rows and invents nothing", () => {
  const { t } = load();
  const T0 = Date.parse("2026-12-10T12:00:00Z");
  const row = (version, remote, time_utc) => ({ version, remote_tokens: remote, time_utc });
  assert.equal(t.node1SyncEvidence(undefined, T0), null);
  assert.equal(t.node1SyncEvidence([], T0), null);
  assert.equal(t.node1EvidenceText(null), "");
  // Only the last five rows count; the latest contributing one gives the version and the age.
  const rows = [row(1, 9, "2026-12-10T11:00:00Z"), row(2, 9, "2026-12-10T11:10:00Z"), row(3, 0, "2026-12-10T11:20:00Z"),
    row(4, 9, "2026-12-10T11:30:00+00:00"), row(5, null, "2026-12-10T11:40:00Z"), row(6, 0, "2026-12-10T11:50:00Z"), null];
  assert.deepEqual(plain(t.node1SyncEvidence(rows, T0)), { rounds: 5, contributing: 2, version: 4, ageSec: 1800 });
  assert.equal(t.node1EvidenceText(t.node1SyncEvidence(rows, T0)),
    "From metrics: Node1 contributed tokens in 2 of the last 5 DiLoCo syncs (latest v4, 30m ago).");
  // No timestamp or version: the sentence drops them rather than guessing.
  assert.deepEqual(plain(t.node1SyncEvidence([{ remote_tokens: 5 }], T0)), { rounds: 1, contributing: 1, version: null, ageSec: null });
  assert.equal(t.node1EvidenceText(t.node1SyncEvidence([{ remote_tokens: 5 }], T0)),
    "From metrics: Node1 contributed tokens in the last DiLoCo sync.");
  assert.equal(t.node1EvidenceText(t.node1SyncEvidence([row(7, 0, "2026-12-10T11:50:00Z")], T0)),
    "From metrics: no Node1 tokens in the last DiLoCo sync.");
  // An old run is reported with its age, not as live.
  assert.match(t.node1EvidenceText(t.node1SyncEvidence([row(8, 3, "2026-12-07T12:00:00Z"), row(9, 3, "2026-12-07T12:10:00Z")], T0)),
    /in 2 of the last 2 DiLoCo syncs \(latest v9, 71\.8h ago\)\.$/);
});


test("a restart without a sync clears token readouts until a real count arrives", () => {
  const { t, el } = load();
  const live = key => el("modelRecipe").querySelector('[data-live="' + key + '"]').textContent;
  t.applyStatus({ metrics: { global_tokens_est: 2500000000, progress_pct: 16.67 } });
  assert.equal(el("progTokens").textContent, "2.500B");
  t.applyStatus({ metrics: { global_tokens_est: null, global_tokens_committed: null, progress_pct: null } });
  assert.equal(el("progTokens").textContent, "—");
  assert.equal(el("progPct").textContent, "—");
  assert.equal(live("tokens"), "—");
  assert.equal(live("tokPerParam"), "—");
  t.applyStatus({ metrics: { global_tokens_est: 0, progress_pct: 0 } });
  assert.equal(el("progTokens").textContent, "0");
});
