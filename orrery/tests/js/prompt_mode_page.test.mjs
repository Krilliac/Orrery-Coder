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
const gate = {};                         // route name -> promise the answer waits for (a slow server)
let snapDelay = 0, snapCalls = 0;        // the page's setSnapshot really awaits when snapDelay > 0
const resp = (status, bodyValue) => ({ ok: status >= 200 && status < 300, status, json: async () => bodyValue, arrayBuffer: async () => bodyValue, text: async () => '' });
const half = (n) => new ArrayBuffer(n * 2);
function makeMeta() {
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
  if (gate[name]) await gate[name];
  if (fail[name] === 'network') throw new TypeError('fetch failed');
  if (fail[name]) return resp(fail[name], { error: `stub ${fail[name]}` });
  if (name === 'status') return resp(200, { available: true, checkpoints: [{ name: 'ck', global_tokens: 1e9, val_loss: 1.2 }], limits: { threads: 4, precision: 'bf16', max_prompt_tokens: 512, idle_unload_s: 300 }, loaded: null });
  if (name === 'run') { assert.equal(method, 'POST'); if (holdRun) await holdRun; return resp(200, makeMeta()); }
  if (name === 'token') return resp(200, makeInfo(Number(new URL(url, 'http://x').searchParams.get('pos'))));
  if (name === 'attn') return resp(200, half(L * H * T));
  if (name === 'acts') return resp(200, half(L * I));
  if (name === 'attn_head') return resp(200, half(T * T));
  return resp(404, { error: 'unknown' });
};

const winListeners = {};
globalThis.document = document;
globalThis.window = {
  innerWidth: 1600, __ORRERY_CSRF__: 'tok',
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
  const folds = body.querySelectorAll('details');
  assert.equal(folds.length, 2);
  assert.equal(folds[0].open, false, 'server limits are folded once a run is shown');
  assert.equal(folds[1].open, false);
  assert.match(folds[1].textContent, /^Mask: intra-document, 1 document · checked/);
  fail.status = 503;
  pp.close();
  pp.open();
  await flush();
  assert.equal(body.querySelectorAll('details')[0].open, true, 'a warning is never folded away');
  delete fail.status;
  pp.close();
});
