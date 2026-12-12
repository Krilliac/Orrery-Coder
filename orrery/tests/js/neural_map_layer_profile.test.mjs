import test from 'node:test';
import assert from 'node:assert/strict';
import { layerProfile, renderLayerProfile } from '../../../orrery-zero/ops/neural_map/layer_profile.mjs';

function snapshot() {
  return {
    id: 'current', label: '7.09B (s30697)', delta_baseline_id: 'previous', delta_baseline_label: '7.03B',
    arch: { model: 'zero-core-1b-gqa', params: 968973331, num_layers: 20, hidden_size: 2048,
      intermediate_size: 5632, num_q_heads: 16, num_kv_heads: 4, head_dim: 128, vocab_size: 32768,
      attn_value_residual: true },
    layers: Array.from({ length: 20 }, (_, layer) => ({
      layer, q_heads: Array.from({ length: 16 }, (_, h) => ({ h, rk: 40 + layer + h })),
      mlp: { mean_energy: layer / 2, mean_delta: layer / 100, mean_cos: (layer - 10) / 20 },
      value_resid_gain: layer === 0 ? 1 : (layer - 5) / 4,
    })),
  };
}

test('all 20 layers run crown first with full-head means and common absolute rank scale', () => {
  const s = snapshot(), copy = structuredClone(s);
  const m = layerProfile(s);
  assert.equal(m.status, 'ok');
  assert.equal(m.measured, 20);
  assert.deepEqual(m.rows.map(r => r.layer), Array.from({ length: 20 }, (_, i) => 19 - i));
  assert.equal(m.rows[0].value, 66.5);
  assert.equal(m.rows[19].value, 47.5);
  assert.deepEqual([m.lower, m.upper], [0, 128]);
  assert.equal(m.rows[0].size, 66.5 / 128);
  assert.deepEqual(m.minimumLayers, [0]);
  assert.deepEqual(m.maximumLayers, [19]);
  assert.deepEqual(s, copy);
  m.rows[0].value = 0;
  assert.equal(layerProfile(s).rows[0].value, 66.5);
});

test('a missing or invalid query value invalidates that layer mean without averaging the other heads', () => {
  for (const bad of [null, undefined, NaN, Infinity, -1, 129, '50']) {
    const s = snapshot();
    s.layers[19].q_heads[4].rk = bad;
    const m = layerProfile(s);
    assert.equal(m.status, 'partial');
    assert.equal(m.rows[0].value, null);
    assert.equal(m.measured, 19);
    assert.equal(m.rows[0].size, 0);
  }
  const s = snapshot();
  s.layers[19].q_heads.pop();
  assert.equal(layerProfile(s).rows[0].value, null);
});

test('weight change requires a distinct baseline and handles all-zero recorded changes', () => {
  for (const baseline of [null, undefined, '', '  ', 'current']) {
    const s = snapshot();
    s.delta_baseline_id = baseline;
    const m = layerProfile(s, 'delta');
    assert.equal(m.status, 'unavailable');
    assert.ok(m.rows.every(r => r.value === null));
    assert.equal(m.min, null);
    assert.match(m.note, /No measured/);
  }
  const s = snapshot();
  s.layers.forEach(l => { l.mlp.mean_delta = 0; });
  const m = layerProfile(s, 'delta');
  assert.equal(m.status, 'ok');
  assert.equal(m.max, 0);
  assert.ok(m.rows.every(r => r.size === 0 && Number.isFinite(r.start)));
  assert.equal(m.maximumLayers.length, 20);
});

test('signed alignment and value coefficients keep a common zero position and source rows unmeasured', () => {
  const s = snapshot();
  const alignment = layerProfile(s, 'alignment');
  assert.deepEqual([alignment.lower, alignment.upper], [-1, 1]);
  const positive = alignment.rows[0], negative = alignment.rows[19];
  assert.equal(positive.start, 0.5);
  assert.ok(Math.abs(positive.size - 0.225) < 1e-12);
  assert.equal(negative.start, 0.25);
  assert.equal(negative.size, 0.25);
  const value = layerProfile(s, 'value');
  assert.equal(value.measured, 19);
  assert.equal(value.expected, 19);
  assert.equal(value.rows[19].source, true);
  assert.equal(value.rows[19].value, null);
  assert.equal(value.lower, -1);
  assert.equal(value.upper, 3.5);
  assert.equal(value.status, 'ok');
});

test('incompatible architecture and mismatched identities have no measurements', () => {
  for (const s of [null, {}, { ...snapshot(), layers: [] }]) {
    assert.equal(layerProfile(s).status, 'unavailable');
  }
  const s = snapshot();
  s.layers[10].layer = 9;
  assert.deepEqual(layerProfile(s).rows, []);
  s.arch.num_layers = 21;
  assert.deepEqual(layerProfile(s).rows, []);
  assert.equal(layerProfile(snapshot(), '__proto__').metric, 'rank');
});

class Element {
  constructor(tag) {
    this.tagName = tag.toUpperCase(); this.children = []; this.attributes = {}; this.events = {};
    this.style = {}; this.dataset = {}; this.className = ''; this.textContent = '';
    this.classList = { add: c => { this.className += ' ' + c; } };
  }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  addEventListener(name, fn) { this.events[name] = fn; }
  focus() { document.activeElement = this; }
  contains(n) { return this === n || this.children.some(c => c.contains?.(n)); }
  querySelector(selector) {
    const cls = selector.slice(1);
    for (const child of this.children) {
      if (child.className?.split(' ').includes(cls)) return child;
      const found = child.querySelector?.(selector);
      if (found) return found;
    }
    return null;
  }
}

test('DOM uses text, retains measurement selection and routes selected layer IDs with keyboard navigation', () => {
  const old = globalThis.document;
  const body = new Element('body');
  globalThis.document = { activeElement: body, createElement: tag => new Element(tag) };
  try {
    const container = new Element('div'), s = snapshot(), settings = {}, picks = [];
    s.label = '<img src=x onerror=alert(1)>';
    renderLayerProfile(container, s, layer => picks.push(layer), settings);
    assert.equal(container.querySelector('.lp-source').textContent, s.label);
    const choice = container.querySelector('.lp-metric');
    choice.focus();
    choice.value = 'delta';
    choice.events.change();
    assert.equal(settings.metric, 'delta');
    assert.equal(document.activeElement, container.querySelector('.lp-metric'));
    const buttons = container.querySelector('.lp-rows').children;
    assert.equal(buttons.length, 20);
    buttons[3].events.click();
    assert.deepEqual(picks, [16]);
    assert.equal(settings.layer, 16);
    assert.equal(buttons[3].attributes['aria-pressed'], 'true');
    let prevented = false, stopped = false;
    buttons[3].events.keydown({ key: 'ArrowDown', preventDefault() { prevented = true; }, stopPropagation() { stopped = true; } });
    assert.ok(prevented && stopped);
    assert.equal(document.activeElement, buttons[4]);
    assert.deepEqual(picks, [16]);
    buttons[4].events.keydown({ key: 'End', preventDefault() {}, stopPropagation() {} });
    assert.equal(document.activeElement, buttons[19]);
    assert.equal(buttons[19].tabIndex, 0);
    assert.equal(buttons[3].tabIndex, -1);
    renderLayerProfile(container, s, layer => picks.push(layer), settings);
    const refreshed = container.querySelector('.lp-rows').children;
    assert.equal(document.activeElement, refreshed[19]);
    assert.equal(refreshed[19].tabIndex, 0);
    assert.equal(refreshed[3].attributes['aria-pressed'], 'true');
  } finally { globalThis.document = old; }
});
