// Page-level tests of prompt mode (orrery-zero/ops/neural_map/prompt_mode.js): boot() runs against a small DOM,
// three.js and fetch stub, so the behaviour that matters to a user is exercised without a browser:
// what Exit puts back, what a failed or replaced read leaves on screen, the Tab key in the editor, head colours
// per lens, and the server-unreachable state. The tests share one booted page and run in order.
//
// Run: node --test orrery/tests/js/prompt_mode_page.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(HERE, '..', '..', '..', 'orrery-zero', 'ops', 'neural_map', 'prompt_mode.js');
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'orrery-prompt-page-'));
const tmpFile = path.join(tmpDir, 'prompt_mode.mjs');
fs.writeFileSync(tmpFile, fs.readFileSync(SRC, 'utf8'));
const P = await import(pathToFileURL(tmpFile).href);
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

// ---- DOM stub -------------------------------------------------------------------------------------------
const ctxStub = new Proxy({}, {
  get: (_t, k) => {
    if (k === 'measureText') return () => ({ width: 10 });
    if (k === 'createImageData') return (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) });
    return () => {};
  },
  set: () => true,
});

class FakeEl {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.children = []; this.parent = null; this.attrs = {}; this.dataset = {}; this.style = { cssText: '' };
    this.listeners = {}; this._text = ''; this.className = ''; this._value = ''; this.checked = false;
    this.disabled = false; this.tabIndex = 0; this.title = ''; this.clientWidth = 360; this.id = '';
    this.selectionStart = 0; this.selectionEnd = 0; this.inserted = [];
  }
  get classList() {
    const get = () => this.className.split(/\s+/).filter(Boolean);
    const set = (a) => { this.className = a.join(' '); };
    return {
      add: (...c) => set([...new Set([...get(), ...c])]),
      remove: (...c) => set(get().filter((x) => !c.includes(x))),
      toggle: (c, force) => {
        const has = get().includes(c), want = force === undefined ? !has : !!force;
        if (want && !has) set([...get(), c]);
        if (!want && has) set(get().filter((x) => x !== c));
        return want;
      },
      contains: (c) => get().includes(c),
    };
  }
  // a <select> reports its first option until one is chosen, as in a browser
  get value() {
    if (this.tagName !== 'SELECT') return this._value;
    const opts = this.children.filter((c) => c instanceof FakeEl).map((c) => c.attrs.value);
    return opts.includes(this._value) ? this._value : (opts[0] ?? '');
  }
  set value(v) { this._value = String(v); }
  get textContent() { return this._text + this.children.map((c) => (typeof c === 'string' ? c : c.textContent)).join(''); }
  set textContent(v) { this._text = String(v); this.children = []; }
  append(...kids) { for (const k of kids) { if (k instanceof FakeEl) k.parent = this; this.children.push(k); } }
  prepend(...kids) { for (const k of kids.reverse()) { if (k instanceof FakeEl) k.parent = this; this.children.unshift(k); } }
  replaceChildren(...kids) { this.children = []; this._text = ''; this.append(...kids); }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
    if (k.startsWith('data-')) this.dataset[k.slice(5)] = String(v);
    if (k === 'id') this.id = String(v);
    if (k === 'tabindex') this.tabIndex = Number(v);
  }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  addEventListener(t, fn) { (this.listeners[t] ||= []).push(fn); }
  fire(t, ev = {}) {
    const e = { target: this, key: '', prevented: false, preventDefault() { this.prevented = true; }, stopPropagation() {}, ...ev };
    for (const fn of this.listeners[t] || []) fn(e);
    return e;
  }
  click() {
    if (this.tagName === 'INPUT') { this.checked = !this.checked; this.fire('change'); }
    this.fire('click');
  }
  focus() { document.activeElement = this; }
  scrollIntoView() {}
  getContext() { return ctxStub; }
  getBoundingClientRect() { return { top: 0, left: 0, width: 100, height: 100 }; }
  setRangeText(t) { this.inserted.push(t); }
  all() {
    const out = [];
    const walk = (n) => { for (const c of n.children) if (c instanceof FakeEl) { out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  matches(sel) {
    const m = sel.match(/^([a-z]+)?(#[\w-]+)?((?:\.[\w-]+)*)((?:\[[^\]]+\])*)$/i);
    if (!m) throw new Error(`selector not supported by the stub: ${sel}`);
    if (m[1] && this.tagName !== m[1].toUpperCase()) return false;
    if (m[2] && this.id !== m[2].slice(1)) return false;
    for (const c of m[3].split('.').filter(Boolean)) if (!this.classList.contains(c)) return false;
    for (const a of m[4].match(/\[[^\]]+\]/g) || []) {
      const [, name, value] = a.match(/^\[([\w-]+)="([^"]*)"\]$/);
      if (this.attrs[name] !== value) return false;
    }
    return true;
  }
  querySelectorAll(sel) { return this.all().filter((e) => e.matches(sel)); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  closest(sel) { for (let n = this; n; n = n.parent) if (n.matches(sel)) return n; return null; }
  get firstElementChild() { return this.children.find((c) => c instanceof FakeEl) || null; }
}

const checkbox = (id) => { const c = new FakeEl('input'); c.id = id; c.checked = true; return c; };
const pageEls = { 'chk-neurons': checkbox('chk-neurons'), 'chk-circuits': checkbox('chk-circuits'), 'chk-pulses': checkbox('chk-pulses') };
const topActions = new FakeEl('div'), leftBody = new FakeEl('div'), weightLenses = new FakeEl('div');
leftBody.append(weightLenses);
const body = new FakeEl('body'), head = new FakeEl('head');
const roots = [body, head, topActions, leftBody];
const document = {
  head, body, activeElement: null,
  createElement: (t) => new FakeEl(t),
  getElementById: (id) => pageEls[id] || roots.flatMap((r) => r.all()).find((e) => e.id === id) || null,
  querySelector: (sel) => ({ '#topbar .top-actions': topActions, '#left-dock .dock-body': leftBody }[sel] || null),
};
const byId = (id) => { const e = document.getElementById(id); assert.ok(e, `#${id} exists`); return e; };
const textOf = () => body.textContent + leftBody.textContent;

// ---- three.js and host stubs ----------------------------------------------------------------------------
const materials = [];
const THREE = {
  DynamicDrawUsage: 1, AdditiveBlending: 2, SRGBColorSpace: 'srgb',
  BufferAttribute: class { constructor(a, n) { this.array = a; this.itemSize = n; this.needsUpdate = false; } setUsage() {} },
  ShaderMaterial: class { constructor(o) { Object.assign(this, o); materials.push(this); } },
  Points: class { constructor(g, m) { this.geometry = g; this.material = m; this.visible = true; } },
  Group: class { constructor() { this.children = []; this.visible = true; } add(o) { this.children.push(o); } remove(o) { this.children = this.children.filter((x) => x !== o); } },
  Vector3: class { set() { return this; } copy() { return this; } project() { return this; } setFromMatrixColumn() { return this; } lengthSq() { return 1; } normalize() { return this; } },
  CanvasTexture: class { dispose() {} },
  SpriteMaterial: class { constructor(o) { Object.assign(this, o); } dispose() {} },
  Sprite: class { constructor(m) { this.material = m; this.scale = { set() {} }; this.center = { set() {} }; this.position = { set() {} }; } },
  MathUtils: { degToRad: (d) => d * Math.PI / 180 },
};

const L = 2, H = 4, KV = 2, I = 8, T = 3;
let curT = T;                            // tokens of the run the stub server holds (prompt + output)
let outMode = null;                      // null: a run without output; else { n, mode, stop } for makeMeta
const u = () => ({ value: 0 });
const log = { redraw: 0, restored: [], paused: 0, selected: [], renders: 0 };
const qBase = new Float32Array(L * H * 3), kvBase = new Float32Array(L * KV * 3);
const state = { selected: null, index: [{ id: 'export_ck' }, { id: 'hf_new' }], scrubT: 1, playing: true };
const host = {
  THREE, scene: { add() {} }, camera: { matrixWorld: {}, fov: 46 },
  neuronGeo: { setAttribute() {} }, neuronPoints: { visible: true },
  neuronUniforms: { uPx: u(), uFogD: u(), uMorph: u(), uAlpha: u(), uDensity: u(), uLMin: u(), uLMax: u(), uFocusLayer: u(), uFocusDim: u(), uEnergyMin: u(), uEnergyMax: u() },
  state, layerY: (l) => l,
  selectTarget: (sel) => { log.selected.push(sel); state.selected = sel; },
  consts: { NUM_LAYERS: L, INTERMEDIATE: I, NUM_Q: H, NUM_KV: KV, MLP_R_MIN: 14.5, MLP_R_MAX: 27, LAYER_Y0: -20, LAYER_DY: 2.85, TWIST: 0.045, Q_RADIUS: 10.4 },
  redraw: () => { log.redraw++; qBase.fill(-1); if (host.headColorHook) host.headColorHook(qBase, kvBase); },
  headColorHook: null,
  canvasTexture: (cv) => { log.textures = (log.textures || 0) + 1; return { image: cv, dispose() {} }; },      // the page's pixel-held texture
  repaint: null,
  requestRender: () => { log.renders++; },      // the page draws on demand: prompt mode asks for each frame
  onFrame: null,
  timeline: {
    save: () => ({ scrubT: state.scrubT, atEnd: state.scrubT >= state.index.length - 1, playing: state.playing, pin: null }),
    restore: (s) => { log.restored.push(s); state.scrubT = s.scrubT; state.playing = s.playing; },
    pause: () => { log.paused++; state.playing = false; },
  },
};

// ---- server stub ------------------------------------------------------------------------------------------
const fail = {};                         // route name -> HTTP status, or 'network'
let holdRun = null;                      // when set, the POST waits for this promise
let runSeq = 0;
const calls = [];
const urls = [];
const bodies = [];                       // parsed JSON bodies of the POSTs
let statusProgress = null;               // what /api/prompt/status reports for a run in flight
const gate = {};                         // route name -> promise the answer waits for (a slow server)
let snapDelay = 0, snapCalls = 0;        // the page's setSnapshot really awaits when snapDelay > 0
const resp = (status, bodyValue) => ({ ok: status >= 200 && status < 300, status, json: async () => bodyValue, arrayBuffer: async () => bodyValue, text: async () => '' });
const half = (n) => new ArrayBuffer(n * 2);
function makeOutMeta(o) {
  const base = makeMeta(null);
  const P0 = base.n_tokens, n = o.n;
  const sampled = o.mode === 'sampled';
  for (let k = 0; k < n; k++) {
    const i = P0 + k;
    const top = [0, 1, 2, 3, 4].map((j) => ({ id: 60 + j, text: `o${j}`, p: 0.4 / (j + 1), p_sampling: sampled ? 0.5 / (j + 1) : null, chosen: !sampled && j === 0 }));
    base.tokens.push({
      i, id: sampled ? 99 : 60, text: `o${k}`, shown: `o${k}`, doc: 0, pos: i, doc_start: false, output: true,
      gen: { from_pos: i - 1, p: sampled ? 0.02 : 0.4, rank: sampled ? 7 : 0, mode: sampled ? 'sampled' : 'greedy', p_sampling: sampled ? 0.03 : null, top },
    });
  }
  Object.assign(base, {
    n_tokens: P0 + n, prompt_len: P0, output_len: n, stop_reason: o.stop || 'max_new_tokens',
    docs: [{ doc: 0, start: 0, end: P0 + n - 1, pos_first: 0, pos_last: P0 + n - 1 }],
    generation: {
      max_new_tokens: o.asked ?? n, budget: n, temperature: sampled ? 0.8 : 0, top_p: sampled ? 0.95 : 1, seed: sampled ? 1234 : null,
      mode: sampled ? 'sampled' : 'greedy', decode: 'kv_cache', context_start: 0, trace_check: n ? { top1_match: true, max_abs_dp: 0.000001 } : null,
    },
    output: { start: P0, text: Array.from({ length: n }, (_, k) => `o${k}`).join(' '), ids: [], stop_token_included: false },
  });
  base.timing = { ...base.timing, generate_s: 0.5, trace_s: 0.2, tokens_per_s: n / 0.5 };
  return base;
}
function makeMeta(o = outMode) {
  if (o) { const m = makeOutMeta(o); curT = m.n_tokens; return m; }
  curT = T;
  return {
    schema: 'orrery-prompt-run-v1', run_id: `run${++runSeq}`, n_tokens: T, n_tokens_full: T, truncated: false,
    checkpoint: { name: 'ck', snapshot_id: 'export_ck' },
    tokens: [
      { i: 0, id: 5, text: 'def', shown: 'def', doc: 0, pos: 0, doc_start: false },
      { i: 1, id: 6, text: ' ', shown: '·', doc: 0, pos: 1, doc_start: false },
      { i: 2, id: 7, text: ' f', shown: '·f', doc: 0, pos: 2, doc_start: false },
    ],
    docs: [{ doc: 0, start: 0, end: 2, pos_first: 0, pos_last: 2 }],
    mask: { intra_doc_active: true, regime: 'packed', matches_doc_ids: true, doc_start_id: 15, doc_start_token: '<|file_sep|>' },
    shapes: { layers: L, intermediate: I, q_heads: H, streams: L + 1, top_k: 5 },
    act_scale: { p50: 0.2, p99: 30, p999: 98.5, max: 1984, mean_abs_p999: 46, sampled: 48, of: 48 },
    timing: { load_s: 0, tokenize_s: 0, forward_s: 0.1, lens_s: 0.1, post_s: 0, total_s: 0.2, threads: 4, device: 'cpu', precision: 'bf16' },
  };
}
function makeInfo(pos) {
  const top = [0, 1, 2, 3, 4].map((k) => ({ id: 40 + k, text: `t${k}`, p: 0.5 / (k + 1) }));
  return {
    run_id: `run${runSeq}`, pos, allowed_sources: pos + 1, entropy_max_bits: pos ? Math.log2(pos + 1) : 0,
    entropy_bits: Array.from({ length: L }, () => Array.from({ length: H }, () => (pos ? 0.5 : 0))),
    lens: Array.from({ length: L + 1 }, (_, s) => ({ stream: s, after_layer: s - 1, top, final_p: 0.5, final_rank: s === 0 ? 3 : 0 })),
    final: { id: 40, text: 't0', p: 0.5, first_top1_stream: 1, stable_top1_stream: 1 },
  };
}
globalThis.fetch = async (url, opts = {}) => {
  const method = opts.method || 'GET';
  const name = url.split('?')[0].replace('/api/prompt/', '');
  calls.push(`${method} ${name}`);
  urls.push(url);
  if (method === 'POST') bodies.push(JSON.parse(opts.body));
  if (gate[name]) await gate[name];
  if (fail[name] === 'network') throw new TypeError('fetch failed');
  if (fail[name]) return resp(fail[name], { error: `stub ${fail[name]}` });
  if (name === 'status') return resp(200, { available: true, checkpoints: [{ name: 'ck', global_tokens: 1e9, val_loss: 1.2 }], limits: { threads: 4, precision: 'bf16', max_prompt_tokens: 512, idle_unload_s: 300 }, loaded: null, busy: !!statusProgress, progress: statusProgress });
  if (name === 'run') { assert.equal(method, 'POST'); if (holdRun) await holdRun; return resp(200, makeMeta()); }
  if (name === 'token') return resp(200, makeInfo(Number(new URL(url, 'http://x').searchParams.get('pos'))));
  if (name === 'attn') return resp(200, half(L * H * curT));
  if (name === 'acts') return resp(200, half(L * I));
  if (name === 'attn_head') return resp(200, half(curT * curT));
  return resp(404, { error: 'unknown' });
};

const winListeners = {};
// Settings stored by an earlier visit: boot must read them (the "controls persist" test below).
const GEN_KEY = 'orrery.prompt.generation.v1';
const OUT_KEY = 'orrery.prompt.output.open.v1';
const stored = { [GEN_KEY]: JSON.stringify({ max_new_tokens: 12, temperature: 0, top_p: 1, seed: null, rate: 4 }), [OUT_KEY]: '0' };
const localStorage = { getItem: (k) => (k in stored ? stored[k] : null), setItem: (k, v) => { stored[k] = String(v); } };
globalThis.document = document;
globalThis.window = {
  innerWidth: 1600, __ORRERY_CSRF__: 'tok', localStorage,
  addEventListener: (t, fn) => { (winListeners[t] ||= []).push(fn); },
  __orreryCam: {
    snapshots: () => state.index,
    setSnapshot: async (id) => {
      snapCalls++;
      if (snapDelay) await new Promise((r) => setTimeout(r, snapDelay));
      state.scrubT = state.index.findIndex((e) => e.id === id); state.playing = false;
      return { id };
    },
  },
};
const frames = [];
globalThis.requestAnimationFrame = (fn) => { frames.push(fn); };
const realSetInterval = globalThis.setInterval;
globalThis.setInterval = (fn, ms) => { const t = realSetInterval(fn, ms); t.unref(); return t; };     // never keeps the test alive

const source = () => fs.readFileSync(SRC, 'utf8');
const flush = async () => { for (let i = 0; i < 12; i++) await new Promise((r) => setImmediate(r)); };
const GREY_Q = 0.30;
const near = (a, b) => Math.abs(a - b) < 1e-5;

P.boot(host);
const pp = window.__orreryPrompt;

test('prompt mode has no frame loop of its own: it hooks the page\'s frame and asks for renders', async () => {
  assert.equal(frames.length, 0, 'boot must not call requestAnimationFrame');
  assert.equal(typeof host.onFrame, 'function');
  assert.ok(log.renders >= 1, 'boot asks the page for a frame');
  host.onFrame(); host.onFrame();
  assert.equal(frames.length, 0, 'the frame hook does not schedule itself');
  const src = fs.readFileSync(SRC, 'utf8');
  assert.doesNotMatch(src, /requestAnimationFrame|setInterval\([^)]*frame/);
  const before = log.renders;
  pp.open();
  await flush();
  assert.ok(log.renders > before, 'entering prompt mode changes the scene, so it asks for a frame');
  const mid = log.renders;
  pp.close();
  assert.ok(log.renders > mid, 'so does leaving it');
  assert.equal(frames.length, 0);
});

test('boot adds the entry button and leaves the page as it was', () => {
  assert.equal(byId('pm-open').textContent, '▶ Prompt');
  assert.equal(host.headColorHook, null);
  assert.equal(host.neuronPoints.visible, true);
  assert.equal(body.classList.contains('pm-on'), false);
  assert.equal(weightLenses.classList.contains('pm-weights-only'), true);
});

test('open then Exit with no run restores every switch, and a second Exit does nothing', async () => {
  state.selected = { kind: 'LAYER', layer: 1 };
  pp.open();
  await flush();
  assert.equal(body.classList.contains('pm-on'), true);
  assert.equal(typeof host.headColorHook, 'function');
  assert.equal(host.neuronPoints.visible, false);
  assert.equal(pageEls['chk-circuits'].checked, false);
  assert.equal(pageEls['chk-pulses'].checked, false);
  assert.equal(byId('pm-run').disabled, false);
  assert.equal(document.activeElement, byId('pm-text'));
  pp.open();                                              // already on: no second entry (the checkboxes stay remembered)
  pp.close();
  assert.equal(body.classList.contains('pm-on'), false);
  assert.equal(host.headColorHook, null);
  assert.equal(host.neuronPoints.visible, true);
  assert.equal(pageEls['chk-circuits'].checked, true);
  assert.equal(pageEls['chk-pulses'].checked, true);
  assert.deepEqual(log.restored, [], 'the timeline was never moved, so it is not touched');
  assert.deepEqual(log.selected, [], 'the selection did not change, so it is not touched');
  assert.deepEqual(state.selected, { kind: 'LAYER', layer: 1 });
  assert.equal(document.activeElement, byId('pm-open'));
  const redraws = log.redraw;
  pp.close();
  assert.equal(log.redraw, redraws, 'Exit while off is a no-op');
  state.selected = null;
});

test('a run moves the timeline to its checkpoint; Exit puts the timeline and the selection back', async () => {
  state.scrubT = 1; state.playing = true;
  pp.open();
  pp.setText('def f');
  await pp.run();
  await flush();
  assert.equal(state.scrubT, 0, 'the playhead is on the snapshot of the checkpoint that ran');
  assert.equal(state.playing, false);
  assert.match(textOf(), /Neuron positions: weight snapshot of this checkpoint \(export_ck\)\. The timeline was moved to it; Exit puts the timeline back\./);
  assert.equal(byId('pm-run').textContent, 'Run');
  assert.equal(byId('pm-text').classList.contains('collapsed'), true);
  const chips = byId('pm-strip').querySelectorAll('.pm-tok');
  assert.deepEqual(chips.map((c) => c.textContent), ['def', '␣', '·f'], 'a lone space is drawn as ␣');
  assert.equal(pp.state().pos, 2);
  assert.equal(document.activeElement.dataset.i, '2', 'after a run the focus is on the selected chip');
  assert.equal(byId('pm-hint').textContent, 'Ctrl+Enter runs · Tab indents · Esc then Tab leaves the box');
  // the note follows the timeline: stepping away from the checkpoint is reported on the next frame
  state.scrubT = 1;
  host.onFrame();
  assert.match(textOf(), /come from the timeline's weight snapshot \(hf_new\), not from the checkpoint that ran \(export_ck\)/);
  state.scrubT = 0.5;
  host.onFrame();
  assert.match(textOf(), /being morphed between two weight snapshots/);
  state.scrubT = 0;
  state.selected = { kind: 'Q', layer: 1, head: 2 };       // a head picked while in prompt mode
  pp.close();
  assert.equal(log.restored.length, 1);
  assert.equal(log.restored[0].scrubT, 1);
  assert.equal(log.restored[0].playing, true);
  assert.equal(log.restored[0].pin, null, 'the hold is released: live follow resumes');
  assert.equal(state.scrubT, 1);
  assert.deepEqual(log.selected, [null]);
  assert.equal(state.selected, null);
  assert.equal(state.playing, true);
  pp.open();                                               // the run is still on show: Morph is paused while it is
  assert.equal(log.paused, 1);
  assert.equal(state.playing, false);
  pp.close();
  assert.equal(log.restored.length, 2);
  assert.equal(state.playing, true, 'playback resumes on Exit');
  assert.equal(state.scrubT, 1);
});

test('B2: heads are grey in the Activations lens and entropy-coloured in Attention, and the legend says so', async () => {
  pp.open();
  await flush();
  pp.setLens('acts');
  assert.ok(Array.from(qBase).every((v) => near(v, GREY_Q) || near(v, 0.33) || near(v, 0.42)), 'all Q heads grey in Activations');
  assert.match(leftBody.textContent, /Heads are grey in this lens \(see Attention\)/);
  pp.setLens('attn');
  assert.ok(!near(qBase[0], GREY_Q), 'Q heads take the entropy ramp in Attention');
  assert.match(leftBody.textContent, /Q-head spheres: entropy of each head's attention from token 2/);
  // 1 / 2 / 3 switch lenses from the page, never from a text field
  winListeners.keydown.forEach((fn) => fn({ key: '3', target: { tagName: 'DIV' }, preventDefault() {} }));
  assert.equal(pp.state().lens, 'lens');
  winListeners.keydown.forEach((fn) => fn({ key: '1', target: { tagName: 'TEXTAREA' }, preventDefault() {} }));
  assert.equal(pp.state().lens, 'lens');
  winListeners.keydown.forEach((fn) => fn({ key: '1', target: { tagName: 'BUTTON' }, preventDefault() {} }));
  assert.equal(pp.state().lens, 'acts');
  // a token that sees only itself: grey heads and no ramp in the legend
  await pp.selectToken(0);
  pp.setLens('attn');
  assert.ok(near(qBase[0], GREY_Q));
  assert.match(leftBody.textContent, /there is no scale to show/);
  assert.equal(byId('pm-heads').querySelectorAll('.pm-hd.none').length, L * H, 'unmeasured cells are hollow');
  pp.close();
});

test('B1: a failed token read keeps the old token selected and labelled', async () => {
  pp.open();
  await pp.selectToken(1);
  assert.equal(pp.state().pos, 1);
  fail.token = 500;
  await pp.selectToken(2);
  assert.equal(pp.state().pos, 1, 'the selection goes back to the token whose data is on screen');
  assert.match(pp.state().status, /Could not read token 2: stub 500\. Still showing token 1\./);
  const pressed = byId('pm-strip').querySelectorAll('.pm-tok[aria-pressed="true"]');
  assert.deepEqual(pressed.map((b) => b.dataset.i), ['1']);
  assert.match(textOf(), /Selected: token 1 /);
  delete fail.token;
  // the same for a scope whose data cannot be read: the toggle does not move
  fail.acts = 500;
  await pp.setScope('mean');
  assert.equal(pp.state().scope, 'token');
  assert.match(pp.state().status, /Could not read activations: stub 500\. Still showing “This token”\./);
  delete fail.acts;
  await pp.setScope('mean');
  assert.equal(pp.state().scope, 'mean');
  assert.match(pp.state().status, /^3 tokens · forward/, 'a read that works again replaces the stale red line');
  assert.equal(byId('pm-status').getAttribute('role'), 'status');
  assert.equal(byId('pm-status').classList.contains('err'), false);
  await pp.setScope('token');
  pp.close();
});

test('B1: a run replaced on the server (410) clears everything and sends the user to Run', async () => {
  pp.open();
  const act = materials[0].uniforms;
  assert.equal(act.uHasData.value, 1);
  fail.token = 410;
  await pp.selectToken(0);
  assert.equal(pp.state().run_id, null);
  assert.equal(pp.state().status, 'This run was replaced on the server. Run again.');
  assert.equal(act.uHasData.value, 0, 'the activation field goes dark');
  assert.equal(byId('pm-strip').querySelectorAll('.pm-tok').length, 0);
  assert.equal(document.activeElement, byId('pm-run'));
  assert.equal(byId('pm-status').getAttribute('role'), 'alert');
  delete fail.token;
  pp.close();
});

test('B3: Tab indents, Esc then Tab leaves the editor once, typing disarms it', () => {
  const txt = byId('pm-text');
  assert.match(txt.getAttribute('placeholder'), /Esc then Tab leaves the box/);
  let e = txt.fire('keydown', { key: 'Tab' });
  assert.equal(e.prevented, true);
  assert.deepEqual(txt.inserted, ['    ']);
  txt.fire('keydown', { key: 'Escape' });
  e = txt.fire('keydown', { key: 'Tab' });
  assert.equal(e.prevented, false, 'the browser moves focus');
  assert.equal(txt.inserted.length, 1);
  e = txt.fire('keydown', { key: 'Tab' });
  assert.equal(e.prevented, true, 'the release is one-shot');
  txt.fire('keydown', { key: 'Escape' });
  txt.fire('input');
  assert.equal(txt.fire('keydown', { key: 'Tab' }).prevented, true);
  txt.fire('keydown', { key: 'Escape' });
  txt.fire('blur');
  assert.equal(txt.fire('keydown', { key: 'Tab' }).prevented, true);
  assert.equal(txt.fire('keydown', { key: 'Tab', shiftKey: true }).prevented, false, 'Shift+Tab always leaves');
});

test('an unreachable server and a 503 read differently, never overwrite the run status, and re-enable Run', async () => {
  fail.status = 'network';
  pp.open();
  await flush();
  assert.match(textOf(), /Cannot reach the viewer server \(network error\)\. Checking again every 5 s/);
  assert.equal(byId('pm-run').disabled, true);
  assert.equal(pp.state().status, 'This run was replaced on the server. Run again.', 'the status line keeps its message');
  pp.close();
  fail.status = 503;
  pp.open();
  await flush();
  assert.match(textOf(), /Prompt mode is not available on this server \(HTTP 503\): stub 503/);
  assert.doesNotMatch(textOf(), /Cannot reach the viewer server/);
  assert.equal(byId('pm-run').disabled, true);
  pp.close();
  delete fail.status;
  pp.open();
  await flush();
  assert.equal(byId('pm-run').disabled, false, 'Run is back once the server answers');
  assert.match(textOf(), /Runs on the server CPU: 4 threads/);
  // a run that cannot reach the server says so and leaves Run usable
  fail.run = 'network';
  pp.setText('x');
  let answer;
  gate.status = new Promise((r) => { answer = r; });
  await pp.run();
  assert.match(pp.state().status, /Run failed: cannot reach the viewer server \(network error\)\. Nothing ran\./);
  assert.equal(byId('pm-status').classList.contains('err'), true);
  answer();
  delete gate.status;
  await flush();
  assert.equal(pp.state().status, 'The server answers again. The last run did not go through: run again.', 'the stale red line is replaced');
  assert.equal(byId('pm-status').classList.contains('err'), false);
  assert.equal(byId('pm-run').disabled, false);
  delete fail.run;
  pp.close();
});

test('while a run is in flight the button says so; a run that ends after Exit does not move the timeline', async () => {
  state.scrubT = 1; state.playing = true;
  const restoredBefore = log.restored.length;
  let release;
  holdRun = new Promise((r) => { release = r; });
  pp.open();
  await flush();
  const running = pp.run();
  await flush();
  assert.equal(byId('pm-run').textContent, 'Running…');
  assert.equal(byId('pm-run').disabled, true);
  assert.equal(byId('pm-strip').getAttribute('aria-busy'), 'true');
  assert.equal(byId('pm-detail').getAttribute('aria-busy'), 'true');
  assert.match(pp.state().status, /Running on the CPU \(loading the model first, about 7–10 s, then 0\.2–4 s\)/);
  pp.close();
  release();
  holdRun = null;
  await running;
  await flush();
  assert.equal(state.scrubT, 1, 'the timeline stayed where the user left it');
  assert.equal(state.playing, true);
  assert.equal(log.restored.length, restoredBefore);
  assert.equal(byId('pm-run').textContent, 'Run');
  assert.equal(byId('pm-strip').getAttribute('aria-busy'), 'false');
});

test('a truncated run says so on its own line and in the strip heading', async () => {
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (url, opts) => {
    const r = await realFetch(url, opts);
    if (url.startsWith('/api/prompt/run')) { const m = await r.json(); m.truncated = true; m.n_tokens_full = 900; return resp(200, m); }
    return r;
  };
  pp.open();
  await pp.run();
  await flush();
  globalThis.fetch = realFetch;
  assert.equal(byId('pm-trunc').textContent, 'TRUNCATED: the prompt is 900 tokens; only the first 3 ran. Everything shown is for those 3.');
  assert.equal(byId('pm-trunc').classList.contains('pm-warn'), true);
  assert.match(byId('pm-strip').textContent, /^TRUNCATED to 3 of 900 tokens · document 0/);
  assert.doesNotMatch(pp.state().status, /TRUNCATED/);
  pp.close();
});

const pressedChips = () => byId('pm-strip').querySelectorAll('.pm-tok[aria-pressed="true"]').map((b) => b.dataset.i);

test('Exit while the snapshot move is still loading: the timeline ends where the user had it', async () => {
  state.scrubT = 1; state.playing = true;
  pp.open();
  await flush();
  const restored = log.restored.length, snaps = snapCalls;
  snapDelay = 30;
  const running = pp.run();
  while (snapCalls === snaps) await new Promise((r) => setImmediate(r));       // setSnapshot is now awaiting
  assert.equal(state.scrubT, 1, 'the move has not landed yet');
  pp.close();                                                                   // Exit lands inside the window
  assert.equal(log.restored.length, restored + 1, 'Exit found what to put back');
  await running;
  await flush();
  snapDelay = 0;
  assert.equal(log.restored.length, restored + 2, 'the move that landed after Exit was undone');
  assert.equal(state.scrubT, 1);
  assert.equal(state.playing, true);
});

test('B1 race: the highlight moves at once, the selection only when its data arrives', async () => {
  pp.open();
  await flush();
  await pp.selectToken(2);
  let release;
  gate.token = new Promise((r) => { release = r; });
  const reading = pp.selectToken(0);
  await flush();
  assert.equal(pp.state().pos, 2, 'the data on screen is still token 2');
  assert.deepEqual(pressedChips(), ['0'], 'the chip being read is highlighted');
  assert.match(textOf(), /Selected: token 2 /);
  fail.token = 500;                                       // the slow read fails
  release();
  delete gate.token;
  await reading;
  delete fail.token;
  assert.equal(pp.state().pos, 2);
  assert.deepEqual(pressedChips(), ['2']);
  assert.match(pp.state().status, /Could not read token 0: stub 500\. Still showing token 2\./);
  assert.match(textOf(), /Selected: token 2 /);
  // a slow read that is superseded never lands
  gate.token = new Promise((r) => { release = r; });
  const slow = pp.selectToken(0);
  await flush();
  delete gate.token;
  await pp.selectToken(1);
  release();
  await slow;
  await flush();
  assert.equal(pp.state().pos, 1);
  assert.deepEqual(pressedChips(), ['1']);
  assert.match(pp.state().status, /^3 tokens · forward/, 'the next successful read clears the red line');
  assert.equal(byId('pm-status').getAttribute('role'), 'status');
  pp.close();
});

test('B1 race: a scope change and a token read in flight never leave one labelled as the other', async () => {
  pp.open();
  await flush();
  const act = materials[0].uniforms;
  // 1. the token read is slow, the scope changes meanwhile: the read is issued again in the new scope
  let release;
  gate.token = new Promise((r) => { release = r; });
  const reading = pp.selectToken(0);
  await flush();
  const scoping = pp.setScope('peak');
  await flush();
  assert.equal(pp.state().scope, 'peak');
  assert.equal(pp.state().pos, 1, 'token 0 has not arrived yet');
  release();
  delete gate.token;
  await Promise.all([reading, scoping]);
  await flush();
  assert.equal(pp.state().pos, 0);
  assert.equal(pp.state().scope, 'peak');
  assert.deepEqual(pressedChips(), ['0']);
  assert.match(urls.filter((u) => u.includes('/acts')).pop(), /scope=peak/);
  assert.ok(act.uSizeK.value < 1 && act.uAlphaK.value < 1, 'Max over prompt draws smaller, fainter points');
  assert.equal(act.uSigned.value, 1);
  // 2. the scope read is slow, a token is selected meanwhile: it is not cancelled, and ends in the new scope
  gate.acts = new Promise((r) => { release = r; });
  const scoping2 = pp.setScope('mean');
  await flush();
  assert.equal(pp.state().scope, 'peak', 'the toggle waits for its data');
  await pp.selectToken(2);                                // peak activations are already here: commits at once
  assert.equal(pp.state().pos, 2, 'the scope change did not cancel the selection');
  release();
  delete gate.acts;
  await scoping2;
  await flush();
  assert.equal(pp.state().pos, 2);
  assert.equal(pp.state().scope, 'mean');
  assert.equal(act.uSigned.value, 0, 'the field is drawn as the mean');
  assert.equal(act.uSizeK.value, 1);
  assert.match(urls.filter((u) => u.includes('/acts')).pop(), /scope=mean/);
  assert.equal(byId('pm-status').classList.contains('err'), false);
  await pp.setScope('token');
  pp.close();
});

test('after a run the two read-once paragraphs fold to a summary line; a warning opens them', async () => {
  pp.open();
  await flush();
  const folds = [byId('pm-limits-fold'), byId('pm-mask-fold')];
  assert.deepEqual(body.querySelectorAll('details').map((d) => d.id), ['pm-effective', 'pm-sampling', 'pm-limits-fold', 'pm-cmp', 'pm-cmp-ckfold', 'pm-mask-fold', 'pm-output', 'pm-out-about']);
  assert.equal(folds[0].open, false, 'server limits are folded once a run is shown');
  assert.equal(folds[1].open, false);
  assert.match(folds[1].textContent, /^Mask: intra-document, 1 document · checked/);
  fail.status = 503;
  pp.close();
  pp.open();
  await flush();
  assert.equal(byId('pm-limits-fold').open, true, 'a warning is never folded away');
  delete fail.status;
  pp.close();
});

// ---- generated output ---------------------------------------------------------------------------------------
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const chipsOf = () => byId('pm-strip').querySelectorAll('.pm-tok');
const posOfLast = (route) => Number(new URL(urls.filter((u) => u.includes(`/api/prompt/${route}?`)).pop(), 'http://x').searchParams.get('pos'));

test('the generation controls persist: boot reads the stored settings, a change is stored, and Run sends them', async () => {
  // boot ran with { max_new_tokens: 12, rate: 4 } in localStorage (see the window stub)
  assert.equal(byId('pm-gen-n').value, '12');
  assert.equal(byId('pm-gen-n-num').value, '12');
  assert.equal(byId('pm-play-rate').value, '4');
  assert.equal(byId('pm-gen-n').getAttribute('max'), '256');
  assert.equal(byId('pm-gen-n').getAttribute('min'), '0');
  assert.equal(byId('pm-sampling').tagName, 'DETAILS');
  assert.equal(byId('pm-sampling').querySelector('summary').textContent, 'Sampling: greedy (temperature 0)');
  assert.equal(byId('pm-gen-p').disabled, true, 'top-p and seed do nothing in a greedy run');
  assert.equal(byId('pm-gen-seed').disabled, true);
  // every run so far carried the stored output length, and no sampling fields (greedy)
  assert.ok(bodies.length > 0);
  assert.deepEqual(bodies[0], { checkpoint: 'ck', text: 'def f', max_new_tokens: 12, temperature: 0 });
  // the slider
  const slider = byId('pm-gen-n');
  slider.value = '20';
  slider.fire('input');
  assert.equal(byId('pm-gen-n-num').value, '20');
  assert.equal(JSON.parse(stored[GEN_KEY]).max_new_tokens, 20);
  // the number box, out of range: clamped to the server's cap, in the control and in storage
  const num = byId('pm-gen-n-num');
  num.value = '999';
  num.fire('change');
  assert.equal(num.value, '256');
  assert.equal(slider.value, '256');
  assert.equal(JSON.parse(stored[GEN_KEY]).max_new_tokens, 256);
  // sampling
  byId('pm-gen-t').value = '0.8'; byId('pm-gen-t').fire('change');
  assert.equal(byId('pm-gen-p').disabled, false);
  byId('pm-gen-p').value = '0.95'; byId('pm-gen-p').fire('change');
  byId('pm-gen-seed').value = '1234'; byId('pm-gen-seed').fire('change');
  byId('pm-play-rate').value = '8'; byId('pm-play-rate').fire('change');
  assert.equal(byId('pm-sampling').querySelector('summary').textContent, 'Sampling: T=0.8 · top-p=0.95 · seed 1234');
  assert.deepEqual(JSON.parse(stored[GEN_KEY]), { max_new_tokens: 256, temperature: 0.8, top_p: 0.95, seed: 1234, rate: 8 });
  assert.deepEqual(pp.state().gen, { max_new_tokens: 256, temperature: 0.8, top_p: 0.95, seed: 1234, rate: 8 });
  // a key typed into a control does not reach the page's shortcuts
  let leaked = 0;
  num.fire('keydown', { key: '1', stopPropagation() { leaked--; } });
  assert.equal(leaked, -1, 'the control stops the key');
  pp.open();
  pp.setText('def f');
  await pp.run();
  await flush();
  assert.deepEqual(bodies[bodies.length - 1], { checkpoint: 'ck', text: 'def f', max_new_tokens: 256, temperature: 0.8, top_p: 0.95, seed: 1234 });
  // an empty seed means "server's choice": stored as null and not sent
  byId('pm-gen-seed').value = ''; byId('pm-gen-seed').fire('change');
  assert.equal(JSON.parse(stored[GEN_KEY]).seed, null);
  await pp.run();
  await flush();
  assert.equal('seed' in bodies[bodies.length - 1], false);
  // back to a short greedy run for the tests below
  pp.setGen({ max_new_tokens: 3, temperature: 0, rate: 2 });
  assert.equal(byId('pm-gen-n').value, '3');
  assert.equal(JSON.parse(stored[GEN_KEY]).temperature, 0);
  pp.close();
});

test('a run without output shows no Output box, no divider and no Play', async () => {
  pp.open();
  await pp.run();
  await flush();
  assert.equal(pp.state().output_len, 0);
  assert.equal(byId('pm-output').style.display, 'none');
  assert.equal(byId('pm-play-row').style.display, 'none');
  assert.equal(byId('pm-chosen').style.display, 'none');
  assert.equal(byId('pm-strip').querySelectorAll('.pm-out-div').length, 0);
  assert.equal(byId('pm-strip').querySelectorAll('.pm-tok.out').length, 0);
  assert.equal(byId('pm-strip').querySelectorAll('.pm-stop').length, 0);
  assert.equal(byId('pm-play').disabled, true);
  assert.equal(await pp.playOutput(50), false, 'nothing to play');
  assert.equal(pp.state().playing, false);
  pp.close();
});

test('the token strip shows output tokens after the prompt, drawn differently, with the divider, the stop reason and the Output box', async () => {
  outMode = { n: 3, mode: 'greedy', stop: 'max_new_tokens' };
  pp.open();
  await pp.run();
  await flush();
  assert.equal(pp.state().prompt_len, 3);
  assert.equal(pp.state().output_len, 3);
  const chips = chipsOf();
  assert.deepEqual(chips.map((c) => c.textContent), ['def', '␣', '·f', 'o0', 'o1', 'o2']);
  assert.deepEqual(chips.map((c) => c.classList.contains('out')), [false, false, false, true, true, true], 'only the generated tokens carry the output style');
  // order inside the strip: prompt chips, the divider, output chips, the stop reason
  const kids = byId('pm-strip').children.filter((c) => typeof c !== 'string');
  const kinds = kids.map((c) => (c.classList.contains('pm-out-div') ? 'div' : c.classList.contains('pm-stop') ? 'stop' : c.classList.contains('pm-doc') ? 'doc' : c.classList.contains('out') ? 'out' : 'tok'));
  assert.deepEqual(kinds, ['doc', 'tok', 'tok', 'tok', 'div', 'out', 'out', 'out', 'stop']);
  assert.equal(byId('pm-strip').querySelector('.pm-out-div').textContent, 'output ▸ 3 tokens generated by ck, greedy');
  assert.equal(byId('pm-strip').querySelector('.pm-stop').textContent, '■ stopped at the cap of 3 output tokens');
  assert.match(source(), /\.pm-tok\.out \{ border: 1px dashed/, 'the output style is a visible one');
  // the Output box: plain text, the honest note, Copy. Who generated it and why it stopped is said once, on the strip.
  assert.equal(byId('pm-output').style.display, '');
  assert.equal(byId('pm-output').tagName, 'DETAILS');
  assert.equal(byId('pm-out-head').textContent, 'Output as text · 3 tokens');
  assert.equal(byId('pm-out-text').textContent, 'o0 o1 o2');
  const count = (needle) => textOf().split(needle).length - 1;
  assert.equal(count('generated by ck, greedy'), 1, 'the label is shown once (the strip divider)');
  assert.equal(count('stopped at the cap of 3 output tokens'), 1, 'the stop reason is shown once (the end of the strip)');
  assert.match(source(), /#pm-out-text \{ margin: 0; max-height: 104px; overflow: auto;/, 'about six lines, then it scrolls');
  // it folds, and stays as it was left: boot found "closed" in localStorage (see the window stub)
  assert.equal(byId('pm-output').open, false);
  byId('pm-output').open = true;
  byId('pm-output').fire('toggle');
  assert.equal(stored[OUT_KEY], '1');
  byId('pm-output').open = false;
  byId('pm-output').fire('toggle');
  assert.equal(stored[OUT_KEY], '0');
  pp.setOutputOpen(true);
  assert.equal(byId('pm-output').open, true);
  assert.equal(stored[OUT_KEY], '1');
  // Play is outside the box, so folding the text never hides it; the lens tabs ride with the sticky strip
  assert.equal(byId('pm-play').closest('#pm-output'), null);
  assert.ok(byId('pm-play').closest('#pm-tokens'), 'Play sits in the sticky tokens head, next to the strip it steps');
  assert.equal(byId('pm-play-row').style.display, '');
  assert.equal(byId('pm-tokens').querySelectorAll('.pm-seg').length, 1, 'the lens tabs are in the sticky tokens block');
  assert.deepEqual(byId('pm-tokens').querySelector('.pm-seg').querySelectorAll('button').map((b) => b.textContent), ['1Activations', '2Attention', '3Logit lens']);
  assert.match(byId('pm-out-note').textContent, /Output tokens are generated, not typed\. Each one was chosen from the model's output at the token before it\./);
  assert.match(byId('pm-out-note').textContent, /measured like the prompt's: one forward pass over prompt \+ output, run after generation/);
  assert.match(byId('pm-out-note').textContent, /Checked: at every step that pass gives the same top token as generation did/);
  assert.equal(byId('pm-out-about').querySelector('summary').textContent, 'Generated, then measured in one pass · checked');
  assert.equal(byId('pm-out-about').open, false, 'read once: folded unless the check failed');
  assert.match(pp.state().status, /^3 prompt \+ 3 output tokens · generate 0\.50 s \(6\.0 tokens\/s\) · forward/);
  let copied = null;
  Object.defineProperty(globalThis, 'navigator', { value: { clipboard: { writeText: async (t) => { copied = t; } } }, configurable: true });
  byId('pm-out-copy').click();
  await flush();
  assert.equal(copied, 'o0 o1 o2');
  assert.equal(byId('pm-out-copy').textContent, 'Copied');
  Object.defineProperty(globalThis, 'navigator', { value: {}, configurable: true });       // no clipboard: say so, keep the text selectable
  byId('pm-out-copy').click();
  await flush();
  assert.equal(byId('pm-out-copy').textContent, 'Copy failed: select the text');
  assert.equal(document.activeElement, byId('pm-out-text'));
  // the whole-run scopes say that they include the output
  assert.deepEqual(body.querySelectorAll('button').filter((b) => /over /.test(b.textContent)).map((b) => b.textContent), ['Max over prompt + output', 'Mean over prompt + output']);
  pp.close();
});

test('stepping crosses the prompt/output boundary with the same keys, and an output token says how it was chosen', async () => {
  pp.open();
  await flush();
  const strip = byId('pm-strip');
  await pp.selectToken(2);                                  // the last prompt token
  assert.equal(pp.state().pos, 2);
  assert.equal(byId('pm-chosen').style.display, 'none', 'a prompt token was typed, not chosen');
  assert.doesNotMatch(textOf(), /Selected: token 2 [^.]*output \(generated\)/);
  let e = strip.fire('keydown', { key: 'ArrowRight' });      // → : onto the first output token
  assert.equal(e.prevented, true);
  await flush();
  assert.equal(pp.state().pos, 3);
  assert.deepEqual(pressedChips(), ['3']);
  assert.equal(posOfLast('token'), 3);
  assert.equal(posOfLast('attn'), 3);
  assert.equal(posOfLast('acts'), 3, 'activations, attention and lens are read for the output position like any other');
  assert.match(textOf(), /Selected: token 3 “o0” · document 0 · RoPE position 3 · output \(generated\)\./);
  const chosen = byId('pm-chosen');
  assert.equal(chosen.style.display, '');
  assert.match(chosen.textContent, /Output token 3 “o0” \(id 60\): chosen with p = 40% \(greedy: the most likely token\) from the model's output at token 2\./);
  // screen readers: the box is not a live region (it is rebuilt at every step); the selection the user made is announced
  assert.equal(chosen.getAttribute('role'), null);
  assert.equal(byId('pm-live').getAttribute('role'), 'status');
  assert.match(byId('pm-live').textContent, /^Output token 3 “o0” \(id 60\): chosen with p = 40%/);
  const alts = chosen.querySelectorAll('.chip');
  assert.equal(alts.length, 5, 'the top-5 alternatives of the step that produced it');
  assert.deepEqual(alts.map((c) => c.textContent), ['o0 40%', 'o1 20%', 'o2 13%', 'o3 10%', 'o4 8.0%']);
  assert.deepEqual(alts.map((c) => c.classList.contains('ans')), [true, false, false, false, false]);
  assert.equal(chosen.querySelector('.alts').getAttribute('role'), 'list');
  assert.deepEqual(alts.map((c) => c.getAttribute('role')), Array(5).fill('listitem'));
  assert.equal(alts[0].getAttribute('aria-label'), 'o0, token id 60, probability 40%, chosen', 'the token id is in the accessible name');
  assert.equal(alts[1].getAttribute('aria-label'), 'o1, token id 61, probability 20%');
  assert.match(chosen.textContent, /Lenses below: token 3 itself\./);
  // all three lenses work at an output position
  for (const lens of ['acts', 'attn', 'lens']) {
    pp.setLens(lens);
    assert.equal(pp.state().lens, lens);
    assert.equal(byId('pm-chosen').style.display, '', `the chosen-token line stays in the ${lens} lens`);
  }
  assert.match(textOf(), /After token 3 “o0” the model's output is/);
  assert.equal(byId('pm-lens-table').querySelectorAll('.row').length, L + 1);
  pp.setLens('attn');
  assert.equal(byId('pm-heads').querySelectorAll('.pm-hd').length, L * H);
  // more keys: End, ←, Home, and back over the boundary
  strip.fire('keydown', { key: 'End' });
  await flush();
  assert.equal(pp.state().pos, 5);
  strip.fire('keydown', { key: 'ArrowLeft' });
  await flush();
  assert.equal(pp.state().pos, 4);
  strip.fire('keydown', { key: 'Home' });
  await flush();
  assert.equal(pp.state().pos, 0);
  assert.equal(byId('pm-chosen').style.display, 'none');
  assert.equal(byId('pm-live').textContent, '', 'a prompt token has nothing to announce');
  await pp.selectToken(3);
  strip.fire('keydown', { key: 'ArrowLeft' });               // ← : back into the prompt
  await flush();
  assert.equal(pp.state().pos, 2);
  assert.equal(byId('pm-chosen').style.display, 'none');
  // "Show token t-1 in the logit lens": the step that produced an output token
  await pp.selectToken(4);
  pp.setLens('acts');
  const go = byId('pm-chosen').querySelectorAll('button')[0];
  assert.equal(go.textContent, 'Show token 3 in the logit lens');
  go.click();
  await flush();
  assert.equal(pp.state().pos, 3);
  assert.equal(pp.state().lens, 'lens');
  pp.setLens('acts');
  pp.close();
});

test('Play output is finite: it visits each output token once, asks for frames only while stepping, and returns to idle', async () => {
  pp.open();
  await flush();
  await pp.selectToken(0);
  const tokenCalls = () => urls.filter((u) => u.includes('/api/prompt/token?')).length;
  const before = tokenCalls(), rendersBefore = log.renders;
  assert.equal(byId('pm-play').disabled, false);
  assert.equal(byId('pm-play').textContent, '▶ Play output');
  const done = pp.playOutput(50);                            // 20 ms a step
  assert.equal(pp.state().playing, true);
  assert.equal(byId('pm-play').textContent, '■ Stop');
  assert.equal(byId('pm-play').getAttribute('aria-pressed'), 'true');
  assert.equal(await done, true, 'the play reached the last output token');
  assert.equal(pp.state().playing, false);
  assert.equal(pp.state().pos, 5);
  assert.equal(byId('pm-play').textContent, '▶ Play output');
  assert.equal(byId('pm-play').getAttribute('aria-pressed'), 'false');
  const visited = urls.filter((u) => u.includes('/api/prompt/token?')).slice(before).map((u) => Number(new URL(u, 'http://x').searchParams.get('pos')));
  assert.deepEqual(visited, [3, 4, 5], 'each output token once, in order, starting at the first');
  assert.ok(log.renders > rendersBefore, 'each step asked the page for a frame');
  // idle afterwards: no timer fires, nothing is fetched, no frame is asked for, and there never was a frame loop
  const renders = log.renders, fetched = calls.length;
  await sleep(120);
  assert.equal(log.renders, renders, 'no frame is requested after the play ended');
  assert.equal(calls.length, fetched, 'nothing is read after the play ended');
  assert.equal(pp.state().pos, 5);
  assert.equal(frames.length, 0, 'no requestAnimationFrame, ever');
  // the button plays too, at the stored rate, and a second press stops it
  await pp.selectToken(0);
  byId('pm-play').click();
  assert.equal(pp.state().playing, true);
  await flush();
  assert.equal(pp.state().pos, 3, 'the first step is taken at once');
  byId('pm-play').click();
  assert.equal(pp.state().playing, false);
  assert.equal(byId('pm-play').textContent, '▶ Play output');
  pp.close();
});

test('Play output stops when the user selects a token, when a read fails, on a new run and on Exit; nothing fires later', async () => {
  pp.open();
  await flush();
  // 1. a manual selection ends the play
  await pp.selectToken(0);
  let done = pp.playOutput(20);                              // 50 ms a step
  await flush();
  assert.equal(pp.state().pos, 3);
  await pp.selectToken(1);
  assert.equal(await done, false, 'interrupted, not finished');
  assert.equal(pp.state().playing, false);
  let fetched = calls.length;
  await sleep(130);
  assert.equal(calls.length, fetched, 'the pending step was cancelled');
  assert.equal(pp.state().pos, 1);
  // 2. a failed read ends it and leaves the token on screen selected
  done = pp.playOutput(50);
  await flush();
  fail.token = 500;
  assert.equal(await done, false);
  delete fail.token;
  assert.equal(pp.state().playing, false);
  assert.equal(pp.state().pos, 3, 'the last token that was read');
  assert.match(pp.state().status, /Could not read token 4/);
  // 3. Exit ends it
  await pp.selectToken(0);
  done = pp.playOutput(20);
  await flush();
  pp.close();
  assert.equal(await done, false);
  assert.equal(pp.state().playing, false);
  fetched = calls.length;
  const renders = log.renders;
  await sleep(130);
  assert.equal(calls.length, fetched);
  assert.equal(log.renders, renders, 'no frame after Exit');
  // 4. a new run ends it, and Play is disabled while the run is in flight
  pp.open();
  await flush();
  await pp.selectToken(0);
  done = pp.playOutput(20);
  await flush();
  let release;
  holdRun = new Promise((r) => { release = r; });
  const running = pp.run();
  assert.equal(await done, false);
  assert.equal(byId('pm-play').disabled, true);
  assert.match(pp.state().status, /Running on the CPU \([^)]*\) \+ up to 3 output tokens… 0 s/);
  assert.equal(await pp.playOutput(50), false, 'no play during a run');
  release();
  holdRun = null;
  await running;
  await flush();
  assert.equal(byId('pm-play').disabled, false);
  assert.equal(pp.state().pos, 5, 'after a run the last token is selected');
  pp.close();
});

test('a sampled run is labelled with its temperature, top-p and seed, and a chosen token outside the top 5 is still shown', async () => {
  outMode = { n: 2, mode: 'sampled', stop: 'file_sep' };
  pp.open();
  await pp.run();
  await flush();
  assert.equal(byId('pm-out-head').textContent, 'Output as text · 2 tokens');
  assert.equal(byId('pm-strip').querySelector('.pm-out-div').textContent, 'output ▸ 2 tokens generated by ck, sampled, T=0.8, top-p=0.95, seed=1234');
  assert.equal(byId('pm-strip').querySelector('.pm-stop').textContent, '■ stopped at <|file_sep|> (document boundary)');
  await pp.selectToken(3);
  const chosen = byId('pm-chosen');
  assert.match(chosen.textContent, /Output token 3 “o0” \(id 99\): chosen with p = 2\.0% in the model's distribution \(rank 8\), 3\.0% in the one sampled from \(T=0\.8, top-p=0\.95, seed=1234\) from the model's output at token 2\./);
  const alts = chosen.querySelectorAll('.chip');
  assert.equal(alts.length, 6, 'the top 5 plus the chosen token, which is not among them');
  assert.match(alts[5].textContent, /^… rank 8: o0 2\.0%$/);
  assert.deepEqual(alts.map((c) => c.classList.contains('ans')), [false, false, false, false, false, true]);
  assert.equal(alts[0].getAttribute('aria-label'), 'o0, token id 60, probability 40%, sampling probability 0.5');
  assert.equal(alts[5].getAttribute('aria-label'), 'o0, token id 99, probability 2.0%, sampling probability 0.03, chosen, rank 8, outside the top 5');
  pp.close();
});

test('a run that could not generate (the window is full) says so instead of showing an empty output', async () => {
  outMode = { n: 0, mode: 'greedy', stop: 'window', asked: 48 };
  pp.open();
  await pp.run();
  await flush();
  assert.equal(pp.state().output_len, 0);
  assert.equal(byId('pm-output').style.display, 'none', 'no empty box: the strip says why there is no output');
  assert.equal(byId('pm-play-row').style.display, 'none');
  assert.equal(byId('pm-play').disabled, true);
  assert.equal(byId('pm-strip').querySelector('.pm-stop').textContent, '■ no output: the prompt already fills the token window');
  assert.equal(byId('pm-strip').querySelectorAll('.pm-out-div').length, 0);
  // a run whose measured pass disagrees with generation opens the note as a warning
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (url, opts) => {
    const r = await realFetch(url, opts);
    if (url.startsWith('/api/prompt/run')) { const m = await r.json(); m.generation.trace_check = { top1_match: false, max_abs_dp: 0.25 }; return resp(200, m); }
    return r;
  };
  outMode = { n: 3, mode: 'greedy', stop: 'max_new_tokens' };
  await pp.run();
  await flush();
  globalThis.fetch = realFetch;
  assert.equal(byId('pm-out-about').open, true);
  assert.equal(byId('pm-out-about').querySelector('summary').textContent, 'WARNING: generation and the measured pass disagree');
  assert.match(byId('pm-out-note').textContent, /WARNING: at some step that pass and generation disagree on the top token \(largest probability difference 0\.250000\)/);
  assert.equal(byId('pm-out-note').classList.contains('pm-warn'), true);
  // a replaced run clears the output with everything else
  await pp.run();
  await flush();
  assert.equal(byId('pm-output').style.display, '');
  assert.equal(byId('pm-out-about').open, false);
  fail.token = 410;
  await pp.selectToken(0);
  delete fail.token;
  assert.equal(byId('pm-output').style.display, 'none');
  assert.equal(byId('pm-chosen').style.display, 'none');
  assert.equal(byId('pm-play').disabled, true);
  outMode = null;
  pp.close();
});

test('while a run generates, the status line shows the server\'s progress, and no frame is requested for it', async () => {
  outMode = { n: 3, mode: 'greedy', stop: 'max_new_tokens' };
  pp.open();
  await flush();
  let release;
  holdRun = new Promise((r) => { release = r; });
  statusProgress = { phase: 'generate', generated: 2, max_new_tokens: 3 };
  const running = pp.run();
  await flush();
  assert.match(pp.state().status, /\+ up to 3 output tokens… 0 s$/, 'before the first poll there is nothing to report');
  const renders = log.renders, statusCalls = calls.filter((c) => c === 'GET status').length;
  await sleep(2250);                                         // two one-second ticks: a poll, then the line that shows it
  assert.match(pp.state().status, /Running on the CPU \([^)]*\) \+ up to 3 output tokens… 2 s · generating: 2 of 3 tokens$/);
  const polls = calls.filter((c) => c === 'GET status').length - statusCalls;
  assert.ok(polls >= 1 && polls <= 3, `about one status read a second, got ${polls}`);
  assert.equal(log.renders, renders, 'waiting for the server draws nothing');
  statusProgress = null;
  release();
  holdRun = null;
  await running;
  await flush();
  assert.match(pp.state().status, /^3 prompt \+ 3 output tokens · generate/);
  const after = calls.filter((c) => c === 'GET status').length;
  await sleep(1200);
  assert.equal(calls.filter((c) => c === 'GET status').length, after, 'the progress poll ends with the run');
  outMode = null;
  pp.close();
});

test('Play stops on a failed read even when the token it plays is the one already selected', async () => {
  outMode = { n: 1, mode: 'greedy', stop: 'max_new_tokens' };       // one output token: after the run it is selected
  pp.open();
  await pp.run();
  await flush();
  assert.equal(pp.state().pos, 3);
  assert.equal(pp.state().output_len, 1);
  fail.token = 500;
  const result = await Promise.race([pp.playOutput(50), sleep(1500).then(() => 'never stopped')]);
  delete fail.token;
  assert.equal(result, false, 'the play ended, and not as "finished"');
  assert.equal(pp.state().playing, false);
  assert.equal(byId('pm-play').textContent, '▶ Play output');
  assert.match(pp.state().status, /Could not read token 3: stub 500\. Still showing token 3\./);
  // and with the read working, playing the single (already selected) token finishes
  assert.equal(await pp.playOutput(50), true);
  assert.equal(pp.state().playing, false);
  outMode = null;
  pp.close();
});

test('Play does not flood screen readers: nothing is announced per step, one announcement when it ends', async () => {
  outMode = { n: 3, mode: 'greedy', stop: 'max_new_tokens' };
  pp.open();
  await pp.run();
  await flush();
  const live = byId('pm-live');
  // count every write to the live region
  let writes = 0, text = live.textContent;
  Object.defineProperty(live, 'textContent', { configurable: true, get: () => text, set: (v) => { writes++; text = String(v); } });
  await pp.selectToken(0);
  assert.equal(writes, 1, 'a manual selection writes once');
  assert.equal(text, '');
  writes = 0;
  assert.equal(await pp.playOutput(50), true);
  assert.equal(pp.state().pos, 5);
  assert.equal(writes, 1, 'three steps were played; the live region was written once, at the end');
  assert.match(text, /^Play finished\. Output token 5 “o2” \(id 60\): chosen with p = 40%/);
  assert.equal(byId('pm-chosen').style.display, '', 'the visible box still followed every step');
  assert.match(byId('pm-chosen').textContent, /Output token 5/);
  // stopped by hand: also one announcement
  await pp.selectToken(0);
  writes = 0;
  const done = pp.playOutput(20);
  await flush();
  pp.stopPlay();
  assert.equal(await done, false);
  assert.equal(writes, 1);
  assert.match(text, /^Play stopped\. Output token 3 /);
  delete live.textContent;
  outMode = null;
  pp.close();
});

test('the slow path, a tiny sampling probability and a document start that is not <|file_sep|> are all shown', async () => {
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (url, opts) => {
    const r = await realFetch(url, opts);
    if (!url.startsWith('/api/prompt/run')) return r;
    const m = await r.json();
    m.generation.decode = 'recompute';
    m.generation.decode_reason = 'the model returned no cache';
    m.tokens[3].gen.top[1].p_sampling = 3.2e-9;         // kept by the server as a tiny positive number
    m.tokens[3].gen.top[2].p_sampling = 0;              // outside the nucleus: exactly 0
    m.checkpoint.arch = { intra_doc_mask: true, doc_start_id: 15, file_sep_id: 16, doc_start_is_file_sep: false };
    return resp(200, m);
  };
  outMode = { n: 2, mode: 'sampled', stop: 'max_new_tokens' };
  pp.open();
  await pp.run();
  await flush();
  globalThis.fetch = realFetch;
  // slow path: in the status line, and the Output note opens with it
  assert.match(pp.state().status, /generate 0\.50 s \(4\.0 tokens\/s\) · slow path: no KV cache \(the model returned no cache\) · forward/);
  assert.equal(byId('pm-out-about').open, true);
  assert.equal(byId('pm-out-about').querySelector('summary').textContent, 'Generated on the slow path: no KV cache (the model returned no cache)');
  assert.equal(byId('pm-out-about').querySelector('summary').classList.contains('pm-warn'), true);
  assert.match(byId('pm-out-note').textContent, /every step recomputed the whole forward pass instead of one token/);
  // tiny and zero sampling probabilities
  await pp.selectToken(3);
  const alts = byId('pm-chosen').querySelectorAll('.chip');
  assert.match(alts[1].getAttribute('title'), /sampling p = <1e-6$/);
  assert.match(alts[1].getAttribute('aria-label'), /sampling probability <1e-6$/);
  assert.match(alts[2].getAttribute('title'), /sampling p = 0 \(outside the top-p nucleus\)$/);
  assert.doesNotMatch(alts[1].getAttribute('title'), /sampling p = (0|3\.2e-9)$/);
  // the mask paragraph opens with the mismatch
  assert.equal(byId('pm-mask-fold').open, true);
  assert.match(byId('pm-mask-fold').textContent, /WARNING: this checkpoint starts a document at token id 15 \(<\|file_sep\|>\), which is not the tokenizer's <\|file_sep\|> \(id 16\)\./);
  // an ordinary run afterwards: cache, no warning
  outMode = { n: 2, mode: 'greedy', stop: 'max_new_tokens' };
  await pp.run();
  await flush();
  assert.doesNotMatch(pp.state().status, /slow path/);
  assert.equal(byId('pm-out-about').open, false);
  assert.equal(byId('pm-mask-fold').open, false);
  outMode = null;
  pp.close();
});

test('context preview, generation and typed comparison agree and earlier results keep their labels', async () => {
  pp.open();
  await flush();
  pp.setText('Hello');
  pp.setGen({ temperature: 0.6, top_p: 1, max_new_tokens: 70, seed: 1337 });
  const preview = byId('pm-effective-text');
  assert.equal(preview.textContent, 'Hello');
  pp.setContext('chat');
  const chat = 'User: Hello\nAssistant:';
  assert.equal(preview.textContent, chat);
  await pp.run();
  await flush();
  assert.equal(bodies.at(-1).text, chat);
  assert.equal(bodies.at(-1).seed, 1337);
  assert.equal(byId('pm-text').value, 'Hello');
  pp.setContext('code');
  assert.match(byId('pm-run-context').textContent, /Chat/);
  const code = 'Hello\n\n```csharp\n';
  assert.equal(preview.textContent, code);
  pp.compare.setForm({ mode: 'probe', target: ' world' });
  await pp.compare.start();
  await flush();
  assert.equal(bodies.at(-1).text, code);
  assert.equal(bodies.at(-1).target, ' world');
  pp.setContext('raw');
  assert.equal(preview.textContent, 'Hello');
  assert.equal(byId('pm-text').value, 'Hello');
  pp.close();
});
