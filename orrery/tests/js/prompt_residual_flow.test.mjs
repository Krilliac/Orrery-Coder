import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(HERE, '..', '..', '..', 'orrery-zero', 'ops', 'neural_map', 'prompt_mode.js');
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'orrery-residual-ui-'));
fs.writeFileSync(path.join(tmp, 'prompt.mjs'), fs.readFileSync(SRC, 'utf8'));
const P = await import(pathToFileURL(path.join(tmp, 'prompt.mjs')).href);
test.after(() => fs.rmSync(tmp, { recursive: true, force: true }));

const layer = (more = {}) => ({ input_rms: 1, post_attn_rms: 2, output_rms: 3, attn_update_rms: 2,
  mlp_update_rms: 4, update_cosine: -.25, ...more });
const info = (rows = [layer(), layer({ attn_update_rms: 1, mlp_update_rms: .5 })]) => ({
  run_id: 'trace-123', pos: 5, residual_flow: { layers: rows, output_entropy_bits: 1.25, top1_margin: .125 },
});
const selected = { layers: 2, pos: 5, runId: 'trace-123' };

test('shared scale is linear and uses both writes across the selected token only', () => {
  const input = info(), before = structuredClone(input);
  const result = P.residualFlowModel(input, selected);
  assert.equal(result.status, 'ok');
  assert.equal(result.scale, 4);
  assert.equal(result.entropy, 1.25);
  assert.equal(result.margin, .125);
  assert.deepEqual(result.rows[0], { layer: 0, input: 1, postAttn: 2, output: 3, attn: 2, mlp: 4, cosine: -.25 });
  assert.deepEqual(input, before);
});

test('run and token identity mismatches cannot display previous measurements', () => {
  for (const opts of [{ ...selected, pos: 6 }, { ...selected, runId: 'other' }]) {
    const m = P.residualFlowModel(info(), opts);
    assert.equal(m.status, 'stale');
    assert.deepEqual(m.rows, []);
    assert.equal(m.scale, null);
  }
});

test('null, nonnumeric, negative and nonfinite RMS values stay missing, never zero', () => {
  for (const bad of [null, undefined, NaN, Infinity, -Infinity, -1, '2', true]) {
    const r = P.residualFlowModel(info([layer({ attn_update_rms: bad })]), { ...selected, layers: 1 });
    assert.equal(r.rows[0].attn, null);
    assert.equal(r.status, 'partial');
    assert.equal(P.fmtResidual(r.rows[0].attn), '—');
  }
});

test('cosine must be signed, finite and defined only for two nonzero writes', () => {
  for (const bad of [null, NaN, Infinity, -1.01, 1.01, '0']) {
    assert.equal(P.residualFlowModel(info([layer({ update_cosine: bad })]), { ...selected, layers: 1 }).rows[0].cosine, null);
  }
  assert.equal(P.residualFlowModel(info([layer({ attn_update_rms: 0, update_cosine: 1 })]), { ...selected, layers: 1 }).rows[0].cosine, null);
  assert.equal(P.fmtResidual(-.25, true), '−0.250');
  assert.equal(P.fmtResidual(.25, true), '+0.250');
});

test('partial and variable-depth traces preserve row identity without truncating extra layers', () => {
  const m = P.residualFlowModel(info([layer()]), { ...selected, layers: 3 });
  assert.equal(m.rows.length, 3);
  assert.equal(m.status, 'partial');
  assert.equal(m.rows[1].input, null);
  assert.equal(m.rows[2].layer, 2);
  assert.match(m.message, /1 of 3 layers/);
  assert.equal(P.residualFlowModel(info(), { ...selected, layers: 1 }).rows.length, 0);
  for (const layers of [null, 0, -1, 1.5, 9999]) assert.equal(P.residualFlowModel(info(), { ...selected, layers }).status, 'unavailable');
});

test('output metrics enforce probability and entropy domains', () => {
  for (const bad of [null, undefined, NaN, '0.1', -1, Infinity]) {
    const input = info(); input.residual_flow.output_entropy_bits = bad; input.residual_flow.top1_margin = bad;
    const m = P.residualFlowModel(input, selected);
    assert.equal(m.entropy, null); assert.equal(m.margin, null);
  }
  const input = info(); input.residual_flow.top1_margin = 1.0001;
  assert.equal(P.residualFlowModel(input, selected).margin, null);
  input.residual_flow.output_entropy_bits = 0; input.residual_flow.top1_margin = 0;
  const m = P.residualFlowModel(input, selected);
  assert.equal(m.entropy, 0); assert.equal(m.margin, 0);
});

class Element {
  constructor(tag) { this.tagName = tag; this.children = []; this.attributes = {}; this.style = {}; this.events = {}; }
  setAttribute(k, v) { this.attributes[k] = String(v); if (k === 'tabindex') this.tabIndex = +v; }
  append(...children) { this.children.push(...children); }
  addEventListener(k, fn) { this.events[k] = fn; }
  focus() { globalThis.document.activeElement = this; }
  get textContent() { return this._text || this.children.map((c) => typeof c === 'string' ? c : c.textContent).join(''); }
  set textContent(value) { this._text = String(value); }
  set innerHTML(_) { throw new Error('Markup insertion is forbidden'); }
}
function dom(fn) {
  const prior = globalThis.document;
  globalThis.document = { createElement: (tag) => new Element(tag) };
  try { fn(); } finally { if (prior === undefined) delete globalThis.document; else globalThis.document = prior; }
}
function find(root, className) {
  const matches = [];
  const walk = (node) => { if (!(node instanceof Element)) return; if ((node.className || '').split(' ').includes(className)) matches.push(node); node.children.forEach(walk); };
  walk(root); return matches;
}

test('rendered row widths share a zero baseline and maintain distinct missing values', () => dom(() => {
  const input = info([layer(), layer({ attn_update_rms: null, mlp_update_rms: 1 })]);
  const root = P.residualFlowElement(P.residualFlowModel(input, selected));
  const tracks = find(root, 'pm-rf-track');
  assert.equal(tracks[0].children[0].style.cssText, 'width:50.0000%');
  assert.equal(tracks[1].children[0].style.cssText, 'width:100.0000%');
  assert.equal(tracks[2].children.length, 0);
  assert.ok(tracks[2].className.includes('missing'));
  assert.equal(tracks[3].children[0].style.cssText, 'width:25.0000%');
  assert.match(root.textContent, /12.50 pp/);
  assert.match(root.textContent, /1.250 bits/);
  assert.match(root.textContent, /Attention entropy/);
  assert.match(root.textContent, /causal importance/);
}));

test('zero writes draw zero width and an unavailable cosine', () => dom(() => {
  const m = P.residualFlowModel(info([layer({ attn_update_rms: 0, mlp_update_rms: 0 })]), { ...selected, layers: 1 });
  const root = P.residualFlowElement(m);
  assert.ok(find(root, 'pm-rf-track').every((t) => t.children[0].style.cssText === 'width:0.0000%'));
  assert.match(root.textContent, /All measured writes are zero/);
  assert.equal(find(root, 'pm-rf-cos')[0].textContent, '—');
}));

test('layer selection supports keyboard, named buttons and roving focus', () => dom(() => {
  let picked = null;
  const root = P.residualFlowElement(P.residualFlowModel(info(), selected), { selectedLayer: 1, onLayer: (i) => { picked = i; } });
  const buttons = find(root, 'pm-rf-layer');
  assert.equal(buttons[0].tabIndex, -1); assert.equal(buttons[1].tabIndex, 0);
  assert.equal(buttons[1].attributes['aria-pressed'], 'true');
  assert.match(buttons[0].attributes['aria-label'], /after attention 2.000/);
  buttons[0].events.click(); assert.equal(picked, 0);
  let prevented = 0;
  const key = (i, k) => buttons[i].events.keydown({ key: k, preventDefault() { prevented++; } });
  key(1, 'Home'); assert.equal(document.activeElement, buttons[0]);
  key(0, 'ArrowDown'); assert.equal(document.activeElement, buttons[1]);
  key(1, 'ArrowUp'); assert.equal(document.activeElement, buttons[0]);
  key(0, 'End'); assert.equal(document.activeElement, buttons[1]);
  assert.equal(prevented, 4);
  assert.equal(buttons.filter((b) => b.tabIndex === 0).length, 1);
}));

test('missing data supplies readable text and no measurement bars', () => dom(() => {
  const model = P.residualFlowModel({ ...info(), residual_flow: null }, selected);
  const root = P.residualFlowElement(model);
  assert.match(root.textContent, /not recorded/);
  assert.equal(find(root, 'pm-rf-layer').length, 0);
  assert.equal(find(root, 'pm-rf-track').length, 0);
}));
