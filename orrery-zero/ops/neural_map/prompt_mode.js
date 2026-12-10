// Prompt mode for the Neural Cathedral: type code, run it through a checkpoint on the server's CPU and see the
// measured SwiGLU activations, attention and logit lens drawn on the tower. Backend: inference.py (/api/prompt/*).
//
// This file is the whole frontend. index.html only exposes window.__orreryPromptHost (scene objects) and calls
// headColorHook from updateAttentionHeads. The first half is pure (no DOM, no WebGL) and unit-tested in node
// (orrery/tests/js/prompt_mode.test.mjs); boot() at the end runs only in the page.
//
// Honesty rules: every number shown comes from the run the server holds. Anything that is not measured by the
// run (KV diamonds, rings, circuits, the neuron positions) is labelled as such in the panel.

// =====================================================================================================
// Pure helpers
// =====================================================================================================

/** IEEE 754 binary16 -> float32 lookup. Non-finite values decode to 0 (they cannot be drawn). */
export function makeHalfTable() {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = (h & 0x8000) ? -1 : 1;
    const e = (h & 0x7C00) >> 10;
    const f = h & 0x03FF;
    if (e === 0) t[h] = s * Math.pow(2, -14) * (f / 1024);
    else if (e === 0x1F) t[h] = 0;
    else t[h] = s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  return t;
}
let _half = null;

/** Decode a little-endian float16 buffer of exactly `expect` values. A wrong size is an error, never padded. */
export function decodeHalf(buf, expect) {
  if (!(buf instanceof ArrayBuffer)) throw new Error('expected binary data');
  if (buf.byteLength !== expect * 2) throw new Error(`expected ${expect * 2} bytes, got ${buf.byteLength}`);
  if (!_half) _half = makeHalfTable();
  const dv = new DataView(buf);
  const out = new Float32Array(expect);
  for (let i = 0; i < expect; i++) out[i] = _half[dv.getUint16(i * 2, true)];
  return out;
}

// Colour ramps: [t, r, g, b] stops, shared by the shader (glslRamp) and the CSS legends (cssRamp).
export const RAMPS = {
  pos: [[0, 0.07, 0.10, 0.20], [0.35, 0.78, 0.33, 0.10], [0.7, 1.0, 0.72, 0.26], [1, 1.0, 0.97, 0.82]],   // a > 0
  neg: [[0, 0.07, 0.10, 0.20], [0.35, 0.22, 0.30, 0.86], [0.7, 0.38, 0.72, 1.0], [1, 0.85, 0.97, 1.0]],   // a < 0
  mag: [[0, 0.06, 0.11, 0.18], [0.35, 0.10, 0.52, 0.50], [0.7, 0.36, 0.90, 0.70], [1, 0.90, 1.0, 0.92]],  // mean |a|
  // attention entropy as a fraction of its maximum: 0 = all weight on one token, 1 = uniform over visible tokens
  ent: [[0, 1.0, 0.96, 0.78], [0.25, 1.0, 0.70, 0.24], [0.6, 0.80, 0.30, 0.56], [1, 0.20, 0.26, 0.62]],
  att: [[0, 0.05, 0.08, 0.16], [0.4, 0.12, 0.46, 0.72], [0.75, 0.40, 0.86, 1.0], [1, 1.0, 1.0, 1.0]],     // weight
};

export function sampleRamp(stops, t, out = [0, 0, 0]) {
  const x = Number.isFinite(t) ? Math.max(0, Math.min(1, t)) : 0;
  let i = 0;
  while (i < stops.length - 2 && x > stops[i + 1][0]) i++;
  const a = stops[i], b = stops[i + 1];
  const k = Math.max(0, Math.min(1, (x - a[0]) / Math.max(1e-9, b[0] - a[0])));
  out[0] = a[1] + (b[1] - a[1]) * k;
  out[1] = a[2] + (b[2] - a[2]) * k;
  out[2] = a[3] + (b[3] - a[3]) * k;
  return out;
}

const _f = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v));
export function glslRamp(name, stops) {
  let body = `vec3 c = vec3(${_f(stops[0][1])}, ${_f(stops[0][2])}, ${_f(stops[0][3])});\n`;
  for (let i = 1; i < stops.length; i++) {
    const a = stops[i - 1], b = stops[i];
    body += `  c = mix(c, vec3(${_f(b[1])}, ${_f(b[2])}, ${_f(b[3])}), clamp((t - ${_f(a[0])}) / ${_f(b[0] - a[0])}, 0.0, 1.0));\n`;
  }
  return `vec3 ${name}(float t) {\n  ${body}  return c;\n}`;
}

export function rgbCss(c, alpha = 1) {
  const b = (v) => Math.round(Math.max(0, Math.min(1, v)) * 255);
  return alpha >= 1 ? `rgb(${b(c[0])}, ${b(c[1])}, ${b(c[2])})` : `rgba(${b(c[0])}, ${b(c[1])}, ${b(c[2])}, ${alpha})`;
}

export function cssRamp(stops, reverse = false) {
  const parts = stops.map((s) => `${rgbCss([s[1], s[2], s[3]])} ${((reverse ? 1 - s[0] : s[0]) * 100).toFixed(0)}%`);
  if (reverse) parts.reverse();
  return `linear-gradient(90deg, ${parts.join(', ')})`;
}

/** Colour position of an activation: sqrt(|a| / scale), clamped. The shader uses the same formula. */
export function actT(value, scale) {
  if (!(scale > 0) || !Number.isFinite(value)) return 0;
  return Math.sqrt(Math.min(1, Math.abs(value) / scale));
}

/** Entropy as a fraction of its maximum, or null when it is not a measurement (one visible token: 0 by construction). */
export function entropyFrac(bits, maxBits) {
  if (!Number.isFinite(bits) || !(maxBits > 0)) return null;
  return Math.max(0, Math.min(1, bits / maxBits));
}

/** The k neurons of largest |value| in a [layers * inter] array: [{ layer, index, value }], largest first. */
export function topNeurons(arr, inter, k) {
  const best = [];
  let floor = 0;
  for (let i = 0; i < arr.length; i++) {
    const m = Math.abs(arr[i]);
    if (best.length === k && m <= floor) continue;
    best.push({ layer: Math.floor(i / inter), index: i % inter, value: arr[i] });
    best.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
    if (best.length > k) best.pop();
    floor = best.length === k ? Math.abs(best[k - 1].value) : 0;
  }
  return best;
}

/** Share of neurons per layer with |value| > threshold: Float32Array(layers) in 0..1. */
export function activeShare(arr, layers, inter, threshold) {
  const out = new Float32Array(layers);
  for (let l = 0; l < layers; l++) {
    let n = 0;
    for (let i = l * inter, e = i + inter; i < e; i++) if (Math.abs(arr[i]) > threshold) n++;
    out[l] = n / inter;
  }
  return out;
}

/** Why key `j` is invisible to query `q` under causal AND same-document masking; null when it is visible. */
export function blockReason(tokens, q, j) {
  if (j > q) return 'future';
  if (tokens[j].doc !== tokens[q].doc) return 'other document';
  return null;
}

/** Which heads a selection covers. Q head h reads KV head h >> 2 (4 query heads per KV head). */
export function headsForSelection(sel, layers, heads, kvHeads) {
  const group = heads / kvHeads;
  if (sel && Number.isInteger(sel.layer) && sel.layer >= 0 && sel.layer < layers) {
    if (sel.kind === 'Q' && Number.isInteger(sel.head) && sel.head >= 0 && sel.head < heads) {
      return { label: `L${sel.layer} · head ${sel.head}`, single: { layer: sel.layer, head: sel.head }, list: [[sel.layer, sel.head]] };
    }
    if (sel.kind === 'KV' && Number.isInteger(sel.head) && sel.head >= 0 && sel.head < kvHeads) {
      const list = [];
      for (let h = sel.head * group; h < (sel.head + 1) * group; h++) list.push([sel.layer, h]);
      return { label: `L${sel.layer} · mean of the ${group} query heads on KV ${sel.head}`, single: null, list };
    }
    const list = [];
    for (let h = 0; h < heads; h++) list.push([sel.layer, h]);
    return { label: `L${sel.layer} · mean of its ${heads} heads`, single: null, list };
  }
  const list = [];
  for (let l = 0; l < layers; l++) for (let h = 0; h < heads; h++) list.push([l, h]);
  return { label: `mean of all ${layers * heads} heads`, single: null, list };
}

/** Mean attention row over a list of [layer, head] from rows [layers, heads, T]. */
export function meanAttention(rows, heads, T, list) {
  const out = new Float32Array(T);
  if (!list.length) return out;
  for (const [l, h] of list) {
    const o = (l * heads + h) * T;
    for (let j = 0; j < T; j++) out[j] += rows[o + j];
  }
  for (let j = 0; j < T; j++) out[j] /= list.length;
  return out;
}

export function fmtP(p) {
  if (!Number.isFinite(p)) return '?';
  const v = p * 100;
  if (v >= 99.95) return '100%';
  if (v >= 10) return `${v.toFixed(0)}%`;
  if (v >= 0.1) return `${v.toFixed(1)}%`;
  return '<0.1%';
}

/** Whole percent for the 3-D labels, where width is scarce; the panel table has the finer figure. */
export function fmtPShort(p) {
  if (!Number.isFinite(p)) return '?';
  const v = p * 100;
  if (v >= 99.5) return '100%';
  return v < 1 ? '<1%' : `${v.toFixed(0)}%`;
}

export function fmtAct(v) {
  if (!Number.isFinite(v)) return '?';
  const a = Math.abs(v);
  return (v < 0 ? '−' : '') + (a >= 100 ? a.toFixed(0) : a >= 10 ? a.toFixed(1) : a.toFixed(2));
}

export function clip(text, max) {
  const s = String(text ?? '');
  const chars = Array.from(s);
  return chars.length <= max ? s : chars.slice(0, Math.max(1, max - 1)).join('') + '…';
}

export function streamLabel(stream) {
  return stream === 0 ? 'emb' : `L${stream - 1}`;
}

/**
 * Rows of the logit lens for one position, last layer first. `info` is the /api/prompt/token payload.
 * firstTop1: the first stream whose top-1 is the final answer; stableFrom: the stream from which it stays top-1.
 */
export function lensRows(info) {
  const answer = info.final.id;
  return info.lens.map((s) => ({
    stream: s.stream,
    label: streamLabel(s.stream),
    top: s.top.map((t) => ({ id: t.id, text: t.text, p: t.p, isAnswer: t.id === answer })),
    answerRank: s.final_rank,
    answerP: s.final_p,
    firstTop1: s.stream === info.final.first_top1_stream,
    stableFrom: s.stream === info.final.stable_top1_stream,
  })).reverse();
}

/**
 * Greedy label thinning on projected heights. ys[i] is NaN for an off-screen label. Labels in `prio` are placed
 * first, then the rest in index order; a label is shown only if it is at least `gap` away from every shown one.
 */
export function declutter(ys, gap, prio = []) {
  const show = new Array(ys.length).fill(false);
  const placed = [];
  const tryPlace = (i) => {
    if (!(i >= 0 && i < ys.length) || show[i] || !Number.isFinite(ys[i])) return;
    for (const y of placed) if (Math.abs(y - ys[i]) < gap) return;
    show[i] = true;
    placed.push(ys[i]);
  };
  prio.forEach(tryPlace);
  for (let i = ys.length - 1; i >= 0; i--) tryPlace(i);
  return show;
}

export const SAMPLE_PROMPTS = {
  function: 'def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\nprint(',
  twoFiles: (sep) => `def area(w, h):\n    return w * h\n${sep}def perimeter(w, h):\n    return 2 * (w + `,
};

export function timingText(meta) {
  const t = meta.timing;
  const load = t.load_s > 0 ? `, model load ${t.load_s.toFixed(1)} s` : ', model already in memory';
  return `${meta.n_tokens} tokens · forward ${t.forward_s.toFixed(2)} s · lens ${t.lens_s.toFixed(2)} s · total ${t.total_s.toFixed(1)} s${load} · ${t.device}, ${t.threads} threads, ${t.precision}`;
}

/** Structural check of a run's metadata before anything is drawn from it. Returns '' or what is wrong. */
export function validateRun(meta, arch) {
  if (!meta || typeof meta !== 'object' || typeof meta.run_id !== 'string') return 'no run id';
  if (!Array.isArray(meta.tokens) || meta.tokens.length !== meta.n_tokens || meta.n_tokens < 1) return 'token list does not match n_tokens';
  const s = meta.shapes || {};
  if (s.layers !== arch.layers || s.intermediate !== arch.intermediate || s.q_heads !== arch.qHeads) {
    return `this checkpoint is ${s.layers} layers × ${s.q_heads} heads × ${s.intermediate} neurons; the tower draws ${arch.layers} × ${arch.qHeads} × ${arch.intermediate}`;
  }
  if (s.streams !== arch.layers + 1) return 'logit lens stream count does not match the layers';
  return '';
}

// =====================================================================================================
// Page (runs only when index.html has published its host hook)
// =====================================================================================================
const CSS = `
  body.pm-on #right-dock { visibility: hidden; pointer-events: none; }      /* not display:none: its charts size themselves from layout */
  body.pm-on .pm-weights-only { display: none; }
  #pm-panel { position: fixed; top: 68px; right: 12px; bottom: 112px; width: 388px; z-index: 16; display: none; flex-direction: column; overflow: hidden; }
  body.pm-on #pm-panel { display: flex; }
  #pm-panel .dock-head { color: var(--gold); }
  #pm-panel .dock-body { gap: 10px; }
  #pm-panel .dock-body > * { flex: none; }
  #pm-exit, #pm-exit2 { border-color: rgba(255, 107, 127, 0.6); color: #ffb3bd; font-weight: 700; }
  #pm-exit:hover, #pm-exit2:hover { background: rgba(255, 107, 127, 0.2); color: #fff; }
  #pm-open.active { border-color: var(--gold); color: var(--gold); background: rgba(255, 198, 107, 0.14); }
  .pm-row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .pm-row label { font-size: 10px; color: var(--muted); }
  #pm-ckpt { flex: 1; min-width: 0; background: rgba(14, 22, 44, 0.9); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 4px 6px; font-family: var(--mono); font-size: 10.5px; }
  #pm-text { width: 100%; height: 118px; resize: vertical; background: rgba(4, 8, 20, 0.9); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 8px; font-family: var(--mono); font-size: 11px; line-height: 1.4; user-select: text; tab-size: 4; white-space: pre; font-variant-ligatures: none; }
  #pm-text:focus-visible, #pm-ckpt:focus-visible, .pm-tok:focus-visible, .pm-hd:focus-visible, .pm-seg button:focus-visible { outline: 2px solid var(--cyan); outline-offset: 1px; }
  #pm-run { border-color: var(--gold); color: var(--gold); font-weight: 700; padding: 5px 14px; }
  #pm-run[disabled] { opacity: 0.5; cursor: progress; }
  #pm-status { font-family: var(--mono); font-size: 10px; color: var(--muted); line-height: 1.45; min-height: 14px; user-select: text; }
  #pm-status.err { color: var(--red); }
  .pm-note { font-size: 10px; color: var(--muted); line-height: 1.45; }
  .pm-note b { color: var(--text); font-weight: 600; }
  .pm-warn { color: var(--gold); }
  .pm-seg { display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; gap: 4px; }
  .pm-seg button { background: rgba(14, 22, 44, 0.8); color: var(--muted); border: 1px solid var(--border); border-radius: 6px; padding: 4px 4px; font-size: 10px; cursor: pointer; }
  .pm-seg button[aria-pressed="true"] { border-color: var(--cyan); color: var(--cyan); background: rgba(79, 216, 255, 0.14); }
  .pm-seg button[disabled] { opacity: 0.45; cursor: default; }
  #pm-strip { display: flex; flex-wrap: wrap; gap: 2px; row-gap: 3px; max-height: 150px; overflow-y: auto; padding: 5px; background: rgba(4, 8, 20, 0.7); border: 1px solid var(--border); border-radius: 8px; align-content: flex-start; }
  .pm-doc { flex-basis: 100%; font-family: var(--mono); font-size: 9px; color: var(--violet); letter-spacing: 0.04em; padding: 1px 1px 0; }
  .pm-doc:not(:first-child) { border-top: 1px dashed rgba(240, 107, 255, 0.6); margin-top: 3px; padding-top: 4px; }
  .pm-tok { font-family: var(--mono); font-size: 10.5px; line-height: 1.5; padding: 0 3px; border-radius: 3px; border: 1px solid rgba(120, 170, 255, 0.14); background: rgba(14, 22, 44, 0.8); color: var(--text); cursor: pointer; white-space: pre; max-width: 100%; overflow: hidden; text-overflow: ellipsis; font-variant-ligatures: none; }
  .pm-tok.sep { border-color: rgba(240, 107, 255, 0.7); color: var(--magenta); }
  .pm-tok[aria-pressed="true"] { outline: 2px solid var(--gold); outline-offset: 0; color: #fff; }
  .pm-tok.blocked { background: repeating-linear-gradient(135deg, rgba(240, 107, 255, 0.20) 0 3px, rgba(8, 12, 26, 0.9) 3px 6px); color: var(--faint); border-color: rgba(240, 107, 255, 0.35); }
  .pm-tok.future { background: repeating-linear-gradient(135deg, rgba(120, 140, 180, 0.14) 0 3px, rgba(8, 12, 26, 0.9) 3px 6px); color: var(--faint); }
  #pm-heads { display: grid; grid-template-columns: 24px repeat(4, 1fr); gap: 2px 7px; align-items: center; }
  #pm-heads .lab { font-family: var(--mono); font-size: 8.5px; color: var(--muted); text-align: right; }
  #pm-heads .grp { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1px; }
  .pm-hd { height: 9px; border: 0; border-radius: 2px; padding: 0; cursor: pointer; background: #2a3044; }
  .pm-hd[aria-pressed="true"] { outline: 2px solid #fff; outline-offset: 0; position: relative; z-index: 1; }
  #pm-matrix { width: 100%; aspect-ratio: 1; image-rendering: pixelated; border: 1px solid var(--border); border-radius: 6px; background: #05070f; cursor: crosshair; display: block; }
  .pm-key { display: flex; flex-wrap: wrap; gap: 3px 10px; font-size: 9.5px; color: var(--muted); }
  .pm-key i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }
  #pm-lens-table { display: grid; grid-template-columns: 30px 1fr; gap: 2px 6px; font-family: var(--mono); font-size: 10px; }
  #pm-lens-table .lab { color: var(--muted); text-align: right; padding-top: 1px; }
  #pm-lens-table .row { display: flex; flex-wrap: wrap; gap: 2px 3px; padding: 1px 3px; border-radius: 4px; border: 1px solid transparent; min-width: 0; }
  #pm-lens-table .row.first { border-color: var(--gold); background: rgba(255, 198, 107, 0.10); }
  #pm-lens-table .chip { white-space: pre; color: var(--muted); max-width: 100%; overflow: hidden; text-overflow: ellipsis; }
  #pm-lens-table .chip.top { color: var(--text); font-weight: 700; }
  #pm-lens-table .chip.ans { color: var(--gold); }
  #pm-lens-table .chip small { font-size: 8.5px; opacity: 0.8; }
  #pm-lens-table .mark { color: var(--gold); font-size: 9px; flex-basis: 100%; }
  #pm-top-neurons { display: grid; grid-template-columns: auto auto 1fr; gap: 1px 10px; font-family: var(--mono); font-size: 10px; }
  #pm-top-neurons button { all: unset; cursor: pointer; color: var(--cyan); }
  #pm-top-neurons button:focus-visible { outline: 2px solid var(--cyan); }
  #pm-share { display: grid; grid-template-columns: 24px 1fr 38px; gap: 1px 6px; font-family: var(--mono); font-size: 8.5px; color: var(--muted); align-items: center; }
  #pm-share .bar { height: 5px; border-radius: 2px; background: rgba(120, 170, 255, 0.12); overflow: hidden; }
  #pm-share .bar i { display: block; height: 100%; background: var(--gold); }
  @media (max-width: 1180px) { #pm-panel { width: 320px; } }
`;

function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;
    else if (k === 'style') n.style.cssText = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) n.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids) if (kid != null) n.append(kid);       // strings become text nodes: never parsed as HTML
  return n;
}

function boot(host) {
  const { THREE, scene, camera, neuronGeo, neuronPoints, neuronUniforms, layerY, consts } = host;
  const L = consts.NUM_LAYERS, I = consts.INTERMEDIATE, H = consts.NUM_Q, KV = consts.NUM_KV;
  const ARCH = { layers: L, intermediate: I, qHeads: H };

  const pm = {
    on: false,
    lens: 'acts',            // 'acts' | 'attn' | 'lens'
    scope: 'token',          // 'token' | 'peak' | 'mean' (activations only)
    status: null,            // /api/prompt/status
    meta: null,              // the run the server holds
    pos: 0,
    info: null,              // /api/prompt/token for pos
    attn: null,              // Float32Array [L, H, T] for pos
    acts: null,              // Float32Array [L * I] for (scope, pos)
    actsKey: '',
    headMatrix: null,        // { key, data: Float32Array [T, T] }
    busy: false,
    seq: 0,
    selKey: '',
    geometryNote: '',
  };

  document.head.append(el('style', { text: CSS }));

  // ---- 3-D: activation points (same positions as the weight field, colour and size from the activation) -----
  const actAttr = new THREE.BufferAttribute(new Float32Array(L * I), 1);
  actAttr.setUsage(THREE.DynamicDrawUsage);
  neuronGeo.setAttribute('aAct', actAttr);
  const fx = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v));
  const actUniforms = {
    uPx: neuronUniforms.uPx, uFogD: neuronUniforms.uFogD, uMorph: neuronUniforms.uMorph,
    uAlpha: neuronUniforms.uAlpha, uDensity: neuronUniforms.uDensity,
    uLMin: neuronUniforms.uLMin, uLMax: neuronUniforms.uLMax,
    uFocusLayer: neuronUniforms.uFocusLayer, uFocusDim: neuronUniforms.uFocusDim,
    uEnergyMin: neuronUniforms.uEnergyMin, uEnergyMax: neuronUniforms.uEnergyMax,
    uActScale: { value: 1.0 }, uSigned: { value: 1.0 }, uHasData: { value: 0.0 }, uLensDim: { value: 1.0 },
  };
  const actMat = new THREE.ShaderMaterial({
    uniforms: actUniforms,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    // The position block repeats the weight field's layout (index.html, neuron vertex shader) so that a neuron
    // sits where it does in the weight lenses; only the wobble animations are left out.
    vertexShader: /* glsl */ `
      attribute vec3 aMeta;
      attribute vec4 aDataA;
      attribute vec4 aDataB;
      attribute float aAct;
      uniform float uPx, uFogD, uMorph, uAlpha, uDensity, uLMin, uLMax, uFocusLayer, uFocusDim;
      uniform float uEnergyMin, uEnergyMax, uActScale, uSigned, uHasData, uLensDim;
      varying vec3 vColor;
      varying float vAlpha;
      float lerpAngle(float a, float b, float t) {
        float diff = mod(b - a + 3.14159265, 6.2831853) - 3.14159265;
        return a + diff * t;
      }
      ${glslRamp('rampPos', RAMPS.pos)}
      ${glslRamp('rampNeg', RAMPS.neg)}
      ${glslRamp('rampMag', RAMPS.mag)}
      void main() {
        float layer = aMeta.x;
        vColor = vec3(0.0);
        vAlpha = 0.0;
        gl_PointSize = 0.0;
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        if (layer < uLMin - 0.1 || layer > uLMax + 0.1) return;

        float energy = mix(aDataA.x, aDataB.x, uMorph);
        float gcos   = mix(aDataA.y, aDataB.y, uMorph);
        float ang    = lerpAngle(aDataA.z, aDataB.z, uMorph);
        float eNorm = clamp((energy - uEnergyMin) / max(0.05, uEnergyMax - uEnergyMin), 0.0, 1.0);

        float t = sqrt(clamp(abs(aAct) / max(uActScale, 1e-6), 0.0, 1.0)) * uHasData;
        float h2 = fract(aMeta.y * 0.61803398875 + layer * 0.137);
        if (h2 > uDensity && t < 0.45) return;          // the strongly active neurons are always drawn

        float rBase = ${fx(consts.MLP_R_MIN)} + ${fx(consts.MLP_R_MAX - consts.MLP_R_MIN)} * (0.05 + 0.75 * eNorm + 0.20 * aMeta.z);
        float aFinal = ang + (aMeta.z - 0.5) * 0.30 + layer * ${fx(consts.TWIST)};
        float y = ${fx(consts.LAYER_Y0)} + layer * ${fx(consts.LAYER_DY)} + clamp(gcos, -0.8, 0.8) * 0.95 + (h2 - 0.5) * 0.10;
        vec4 mvPos = modelViewMatrix * vec4(cos(aFinal) * rBase, y, sin(aFinal) * rBase, 1.0);
        gl_Position = projectionMatrix * mvPos;
        float dist = max(8.0, -mvPos.z);

        vec3 col = uSigned > 0.5 ? (aAct >= 0.0 ? rampPos(t) : rampNeg(t)) : rampMag(t);
        float focus = 1.0;
        if (uFocusLayer > -0.5) focus = abs(layer - uFocusLayer) < 0.5 ? 1.5 : uFocusDim;
        float fog = exp(-uFogD * uFogD * dist * dist);
        gl_PointSize = clamp((1.3 + 7.0 * pow(t, 1.5)) * uPx * (112.0 / dist), 1.0, 12.0 * uPx);
        vColor = col;
        vAlpha = clamp((0.04 + 1.1 * pow(t, 1.2)) * uAlpha * uLensDim * focus * fog, 0.0, 0.95);
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec3 vColor;
      varying float vAlpha;
      void main() {
        vec2 uv = gl_PointCoord - vec2(0.5);
        float d = dot(uv, uv);
        if (d > 0.25) discard;
        float core = exp(-d * 18.0);
        gl_FragColor = vec4(vColor * (0.85 + 0.55 * core), vAlpha * core);
      }
    `,
  });
  const actPoints = new THREE.Points(neuronGeo, actMat);
  actPoints.frustumCulled = false;
  actPoints.raycast = () => {};
  actPoints.visible = false;
  scene.add(actPoints);

  const chkNeurons = document.getElementById('chk-neurons');
  function syncNeuronVisibility() {
    const want = chkNeurons ? chkNeurons.checked : true;
    neuronPoints.visible = want && !pm.on;
    actPoints.visible = want && pm.on;
  }
  if (chkNeurons) chkNeurons.addEventListener('change', syncNeuronVisibility);   // runs after the page's own handler

  // Circuits and photons are weight statistics drawn as moving light; they would read as "the prompt flowing".
  // They are switched off on entry through their own checkboxes (the user can switch them back) and restored on exit.
  const QUIET = ['chk-circuits', 'chk-pulses'];
  let quieted = [];
  function quietWeightLayers(on) {
    if (on) {
      quieted = QUIET.map((id) => document.getElementById(id)).filter((c) => c && c.checked);
      quieted.forEach((c) => c.click());
    } else {
      quieted.forEach((c) => { if (!c.checked) c.click(); });
      quieted = [];
    }
  }

  // ---- 3-D: head colours (called from updateAttentionHeads) -----------------------------------------------
  const GREY_Q = [0.30, 0.33, 0.42], GREY_KV = [0.20, 0.22, 0.30];
  const _c = [0, 0, 0];
  function headColorHook(qBase, kvBase) {
    const sel = host.state.selected;
    const ent = pm.info ? pm.info.entropy_bits : null;
    const maxBits = pm.info ? pm.info.entropy_max_bits : 0;
    for (let l = 0; l < L; l++) {
      for (let h = 0; h < H; h++) {
        const i = l * H + h;
        if (sel && sel.kind === 'Q' && sel.layer === l && sel.head === h) continue;      // keep the page's white
        const f = ent ? entropyFrac(ent[l][h], maxBits) : null;
        qBase.set(f == null ? GREY_Q : sampleRamp(RAMPS.ent, f, _c), i * 3);
      }
      for (let k = 0; k < KV; k++) {
        if (sel && sel.kind === 'KV' && sel.layer === l && sel.head === k) continue;
        kvBase.set(GREY_KV, (l * KV + k) * 3);      // no per-KV number is recorded by a run
      }
    }
  }

  // ---- 3-D: logit-lens labels, one per residual stream ------------------------------------------------------
  const lensGroup = new THREE.Group();
  lensGroup.visible = false;
  scene.add(lensGroup);
  const LABEL_H = 0.018, LABEL_R = 6.0;      // just right of the KV diamonds: five entries must fit beside the panel
  let lensSprites = [];           // index = stream

  function makeLensSprite(row) {
    const px = 40, font = `${px}px 'Cascadia Code', Consolas, monospace`;
    const segs = [{ text: `${row.label} `, color: '#8496b8', bold: true }];
    row.top.forEach((t, k) => {
      const color = t.isAnswer ? '#ffc66b' : (k === 0 ? '#f2f6ff' : '#93a3c4');
      segs.push({ text: `${clip(t.text, 8) || '∅'}`, color, bold: k === 0 });
      segs.push({ text: ` ${fmtPShort(t.p)}${k < row.top.length - 1 ? ' ' : ''}`, color: k === 0 ? color : '#6f7f9f', bold: false });
    });
    if (row.firstTop1) segs.push({ text: ' ◆', color: '#ffc66b', bold: true });
    const cv = document.createElement('canvas');
    let ctx = cv.getContext('2d');
    let w = 0;
    for (const s of segs) { ctx.font = `${s.bold ? 700 : 500} ${font}`; s.w = ctx.measureText(s.text).width; w += s.w; }
    cv.width = Math.ceil(w) + 44;
    cv.height = px + 24;
    ctx = cv.getContext('2d');
    ctx.fillStyle = 'rgba(4, 8, 20, 0.88)';
    ctx.strokeStyle = row.firstTop1 ? 'rgba(255, 198, 107, 0.95)' : 'rgba(130, 180, 255, 0.36)';
    ctx.lineWidth = row.firstTop1 ? 4 : 2;
    ctx.beginPath();
    ctx.roundRect(2, 2, cv.width - 4, cv.height - 4, 14);
    ctx.fill();
    ctx.stroke();
    ctx.textBaseline = 'middle';
    let x = 22;
    for (const s of segs) {
      ctx.font = `${s.bold ? 700 : 500} ${font}`;
      ctx.fillStyle = s.color;
      ctx.fillText(s.text, x, cv.height / 2 + 2);
      x += s.w;
    }
    const tex = new THREE.CanvasTexture(cv);
    tex.colorSpace = THREE.SRGBColorSpace;
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, depthTest: false, sizeAttenuation: false }));
    sp.scale.set(LABEL_H * cv.width / cv.height, LABEL_H, 1);
    sp.center.set(0, 0.5);
    sp.renderOrder = 11;
    sp.raycast = () => {};
    return sp;
  }

  function clearLensSprites() {
    for (const sp of lensSprites) {
      lensGroup.remove(sp);
      sp.material.map.dispose();
      sp.material.dispose();
    }
    lensSprites = [];
  }

  function rebuildLensSprites() {
    clearLensSprites();
    if (!pm.info) return;
    const rows = lensRows(pm.info).reverse();          // index = stream
    lensSprites = rows.map((row) => {
      const sp = makeLensSprite(row);
      sp.userData = { stream: row.stream, first: row.firstTop1 };
      lensGroup.add(sp);
      return sp;
    });
  }

  const _right = new THREE.Vector3(), _proj = new THREE.Vector3();
  function placeLensSprites() {
    if (!lensGroup.visible || !lensSprites.length) return;
    _right.setFromMatrixColumn(camera.matrixWorld, 0);
    _right.y = 0;
    if (_right.lengthSq() < 1e-6) _right.set(1, 0, 0);
    _right.normalize();
    const ys = [];
    for (const sp of lensSprites) {
      const s = sp.userData.stream;
      const y = s === 0 ? layerY(0) - consts.LAYER_DY : layerY(s - 1);
      sp.position.set(_right.x * LABEL_R, y, _right.z * LABEL_R);
      _proj.copy(sp.position).project(camera);
      ys.push(_proj.z > -1 && _proj.z < 1 ? _proj.y : NaN);
    }
    const gap = 1.08 * LABEL_H / Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
    const prio = [lensSprites.findIndex((sp) => sp.userData.first), lensSprites.length - 1];
    const sel = host.state.selected;
    if (sel && Number.isInteger(sel.layer)) prio.push(sel.layer + 1);
    const show = declutter(ys, gap, prio);
    lensSprites.forEach((sp, i) => { sp.visible = show[i]; });
  }

  function frame() {
    if (pm.on) {
      placeLensSprites();
      const sel = host.state.selected;
      const key = sel ? `${sel.kind}:${sel.layer}:${sel.head}` : '';
      if (key !== pm.selKey) { pm.selKey = key; onSelectionChanged(); }
    }
    requestAnimationFrame(frame);
  }

  // ---- DOM ------------------------------------------------------------------------------------------------
  const btnOpen = el('button', { class: 'btn', id: 'pm-open', 'aria-pressed': 'false', title: 'Prompt mode: run code through a checkpoint and see activations, attention and the logit lens', text: '▶ Prompt', onclick: () => setOn(!pm.on) });
  const actions = document.querySelector('#topbar .top-actions');
  if (actions) actions.prepend(btnOpen);

  const selCkpt = el('select', { id: 'pm-ckpt', 'aria-label': 'Checkpoint' });
  const txt = el('textarea', { id: 'pm-text', spellcheck: 'false', autocomplete: 'off', 'aria-label': 'Prompt (code)', placeholder: 'Type code here, then Run (Ctrl+Enter)' });
  const btnRun = el('button', { class: 'btn', id: 'pm-run', text: 'Run', title: 'Run the prompt on the CPU (Ctrl+Enter)', onclick: () => run() });
  const statusEl = el('div', { id: 'pm-status', role: 'status', 'aria-live': 'polite' });
  const limitsEl = el('div', { class: 'pm-note' });
  const stripEl = el('div', { id: 'pm-strip', role: 'group', 'aria-label': 'Prompt tokens. Arrow keys move between tokens.' });
  const stripCap = el('div', { class: 'pm-note' });
  const maskEl = el('div', { class: 'pm-note' });
  const detailEl = el('div', { id: 'pm-detail', style: 'display:flex;flex-direction:column;gap:8px;' });
  const scopeSeg = el('div', { class: 'pm-seg', role: 'group', 'aria-label': 'Activation scope' });
  const SCOPES = [['token', 'This token'], ['peak', 'Max over prompt'], ['mean', 'Mean over prompt']];
  const scopeBtns = SCOPES.map(([id, label]) => {
    const b = el('button', { 'aria-pressed': 'false', text: label, onclick: () => setScope(id) });
    scopeSeg.append(b);
    return b;
  });
  const scopeBlock = el('div', {}, el('div', { class: 'sec-title' }, el('span', { text: 'Activation scope' })), scopeSeg);
  const sampleRow = el('div', { class: 'pm-row' },
    el('label', { text: 'Examples:' }),
    el('button', { class: 'btn', style: 'padding:2px 8px;font-size:10px;', text: 'Python function', onclick: () => { txt.value = SAMPLE_PROMPTS.function; txt.focus(); } }),
    el('button', { class: 'btn', style: 'padding:2px 8px;font-size:10px;', text: 'Two files', title: 'Two documents separated by the document-start token, to see the intra-document mask', onclick: () => { txt.value = SAMPLE_PROMPTS.twoFiles(sepToken()); txt.focus(); } }),
  );
  const panel = el('aside', { id: 'pm-panel', class: 'glass hud-el', 'aria-label': 'Prompt mode' },
    el('div', { class: 'dock-head' },
      el('span', { text: 'Prompt mode · the model running' }),
      el('button', { class: 'btn', id: 'pm-exit', style: 'padding:3px 10px;font-size:10px;', text: '✕ Exit prompt mode', onclick: () => setOn(false) })),
    el('div', { class: 'dock-body' },
      el('div', { class: 'pm-row' }, el('label', { for: 'pm-ckpt', text: 'Checkpoint' }), selCkpt),
      txt,
      el('div', { class: 'pm-row', style: 'justify-content:space-between;' }, sampleRow, btnRun),
      statusEl, limitsEl,
      el('div', {}, el('div', { class: 'sec-title' }, el('span', { text: 'Tokens' })), stripEl, stripCap, maskEl),
      scopeBlock,
      detailEl));
  document.body.append(panel);

  // left dock: prompt lenses take the place of the weight lenses while prompt mode is on
  const LENSES = [['acts', 'Activations', 'neurons'], ['attn', 'Attention', 'heads, mask'], ['lens', 'Logit lens', 'per layer']];
  const lensBtns = LENSES.map(([id, a, b]) => el('button', { class: 'lens-btn', 'aria-pressed': 'false', onclick: () => setLens(id) },
    el('span', { class: 'lt', text: a }), el('span', { class: 'ls', text: b })));
  const legTitle = el('span', { class: 'legend-title' }), legUnit = el('span', { class: 'legend-unit' });
  const legBody = el('div', {});
  const lensBlock = el('div', { id: 'pm-lens-block', style: 'display:none;' },
    el('div', { class: 'sec-title' }, el('span', { text: 'Prompt lens (measured run)' })),
    el('div', { class: 'lens-grid', style: 'grid-template-columns:1fr 1fr 1fr;' }, ...lensBtns),
    el('div', { class: 'legend-card' }, el('div', { class: 'legend-head' }, legTitle, legUnit), legBody),
    el('button', { class: 'btn', id: 'pm-exit2', style: 'width:100%;margin-top:8px;', text: '✕ Exit prompt mode · back to weight lenses', onclick: () => setOn(false) }));
  const leftBody = document.querySelector('#left-dock .dock-body');
  if (leftBody) {
    if (leftBody.firstElementChild) leftBody.firstElementChild.classList.add('pm-weights-only');
    leftBody.prepend(lensBlock);
  }

  txt.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); }
    if (e.key === 'Tab' && !e.shiftKey && !e.ctrlKey && !e.altKey && !e.metaKey) {      // Tab indents; Shift+Tab leaves
      e.preventDefault();
      const a = txt.selectionStart, b = txt.selectionEnd;
      txt.setRangeText('    ', a, b, 'end');
    }
    e.stopPropagation();
  });

  function sepToken() {
    return (pm.meta && pm.meta.mask.doc_start_token) || (pm.status && pm.status.doc_start_token) || '<|file_sep|>';
  }
  function setStatus(text, isErr = false) {
    statusEl.textContent = text;
    statusEl.classList.toggle('err', isErr);
    statusEl.setAttribute('role', isErr ? 'alert' : 'status');
  }

  // ---- network --------------------------------------------------------------------------------------------
  async function errorOf(res) {
    try { const j = await res.json(); if (j && j.error) return String(j.error); } catch (_) { /* not JSON */ }
    return `HTTP ${res.status}`;
  }
  async function getJson(url) {
    const res = await fetch(url, { cache: 'no-store' });
    if (!res.ok) throw new Error(await errorOf(res));
    return res.json();
  }
  async function getHalf(url, expect) {
    const res = await fetch(url, { cache: 'no-store' });
    if (!res.ok) throw new Error(await errorOf(res));
    return decodeHalf(await res.arrayBuffer(), expect);
  }
  async function freshToken() {
    const html = await (await fetch('/', { cache: 'no-store' })).text();
    const m = html.match(/window\.__ORRERY_CSRF__\s*=\s*"([^"]+)"/);
    if (m && m[1] !== '__ORRERY_CSRF_TOKEN__') window.__ORRERY_CSRF__ = m[1];
    return window.__ORRERY_CSRF__ || '';
  }
  async function postRun(body) {
    const send = (tok) => fetch('/api/prompt/run', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Orrery-Token': tok }, body: JSON.stringify(body) });
    let res = await send(window.__ORRERY_CSRF__ || '');
    if (res.status === 403) res = await send(await freshToken());        // the server restarted: its token changed
    if (!res.ok) throw new Error(await errorOf(res));
    return res.json();
  }

  async function loadStatus() {
    try {
      pm.status = await getJson('/api/prompt/status');
    } catch (err) {
      pm.status = null;
      setStatus(`Prompt mode is not available on this server: ${err.message}`, true);
      btnRun.disabled = true;
      return;
    }
    const keep = selCkpt.value;
    selCkpt.replaceChildren();
    for (const c of pm.status.checkpoints) {
      const tok = Number.isFinite(c.global_tokens) ? `${(c.global_tokens / 1e9).toFixed(2)}B tokens` : 'tokens unknown';
      const loss = Number.isFinite(c.val_loss) ? ` · val ${c.val_loss.toFixed(3)}` : '';
      selCkpt.append(el('option', { value: c.name, text: `${c.name} · ${tok}${loss}` }));
    }
    if (keep && pm.status.checkpoints.some((c) => c.name === keep)) selCkpt.value = keep;
    const lim = pm.status.limits;
    limitsEl.textContent = `Runs on the server CPU: ${lim.threads} threads, ${lim.precision}, at most ${lim.max_prompt_tokens} tokens, one run at a time. `
      + (pm.status.loaded ? `In memory: ${pm.status.loaded.name}.` : `No model in memory: the first run loads one (it is dropped after ${Math.round(lim.idle_unload_s / 60)} min idle).`);
    btnRun.disabled = pm.busy || !pm.status.checkpoints.length;
    if (!pm.status.checkpoints.length) setStatus('No HF export found on the server (exports/<name>/hf): nothing to run.', true);
  }

  async function run() {
    if (pm.busy) return;
    const text = txt.value;
    if (!text) { setStatus('Type a prompt first.', true); txt.focus(); return; }
    if (!selCkpt.value) { setStatus('No checkpoint to run.', true); return; }
    pm.busy = true;
    btnRun.disabled = true;
    const t0 = performance.now();
    const loaded = pm.status && pm.status.loaded && pm.status.loaded.name === selCkpt.value;
    const tick = () => setStatus(`Running on the CPU… ${((performance.now() - t0) / 1000).toFixed(0)} s${loaded ? '' : ' (loading the model first)'}`);
    tick();
    const timer = setInterval(tick, 1000);
    try {
      const meta = await postRun({ checkpoint: selCkpt.value, text });
      const bad = validateRun(meta, ARCH);
      if (bad) throw new Error(`the run cannot be drawn: ${bad}`);
      pm.meta = meta;
      pm.info = null; pm.attn = null; pm.acts = null; pm.actsKey = ''; pm.headMatrix = null;
      pm.pos = meta.n_tokens - 1;
      await alignGeometry(meta);
      setStatus(timingText(meta) + (meta.truncated ? ` · TRUNCATED: the prompt is ${meta.n_tokens_full} tokens, only the first ${meta.n_tokens} ran` : ''));
      renderStrip();
      renderMask();
      await selectToken(pm.pos, false);
    } catch (err) {
      setStatus(`Run failed: ${err.message}`, true);
    } finally {
      clearInterval(timer);
      pm.busy = false;
      btnRun.disabled = false;
      loadStatus();
    }
  }

  // The neuron positions come from the weight snapshot on the timeline. Put the timeline on the snapshot of the
  // checkpoint that ran when the viewer has it; otherwise say that the positions belong to another checkpoint.
  async function alignGeometry(meta) {
    const cam = window.__orreryCam;
    const want = meta.checkpoint.snapshot_id;
    let ok = false;
    try {
      if (cam && want && cam.snapshots().some((s) => s.id === want)) ok = !!(await cam.setSnapshot(want));
    } catch (_) { ok = false; }
    pm.geometryNote = ok
      ? `Neuron positions: weight snapshot of this checkpoint (${want}); the timeline was moved to it.`
      : `Neuron positions come from the timeline's weight snapshot, which is not this checkpoint (no snapshot ${want || 'id'} is loaded). Colours are still this run's activations.`;
  }

  async function selectToken(pos, focus = true) {
    if (!pm.meta) return;
    const T = pm.meta.n_tokens;
    pm.pos = Math.max(0, Math.min(T - 1, pos));
    const seq = ++pm.seq, run = pm.meta.run_id, at = pm.pos;
    markStrip(focus);
    try {
      const [info, attn] = await Promise.all([
        getJson(`/api/prompt/token?run=${run}&pos=${at}`),
        getHalf(`/api/prompt/attn?run=${run}&pos=${at}`, L * H * T),
      ]);
      if (seq !== pm.seq) return;                       // a newer selection superseded this one
      pm.info = info;
      pm.attn = attn;
      await loadActs(seq);
      if (seq !== pm.seq) return;
      rebuildLensSprites();
      refresh();
    } catch (err) {
      if (seq === pm.seq) setStatus(`Could not read token ${at}: ${err.message}`, true);
    }
  }

  async function loadActs(seq) {
    const key = pm.scope === 'token' ? `token:${pm.pos}` : pm.scope;
    if (key === pm.actsKey && pm.acts) return;
    const url = `/api/prompt/acts?run=${pm.meta.run_id}&scope=${pm.scope}${pm.scope === 'token' ? `&pos=${pm.pos}` : ''}`;
    const arr = await getHalf(url, L * I);
    if (seq !== pm.seq) return;
    pm.acts = arr;
    pm.actsKey = key;
    actAttr.array.set(arr);
    actAttr.needsUpdate = true;
    actUniforms.uHasData.value = 1.0;
    actUniforms.uSigned.value = pm.scope === 'mean' ? 0.0 : 1.0;
    actUniforms.uActScale.value = actScale();
  }

  function actScale() {
    if (!pm.meta) return 1;
    const s = pm.meta.act_scale;
    return Math.max(1e-6, pm.scope === 'mean' ? s.mean_abs_p999 : s.p999);
  }

  // ---- rendering --------------------------------------------------------------------------------------------
  function renderStrip() {
    stripEl.replaceChildren();
    const meta = pm.meta;
    if (!meta) { stripCap.textContent = 'No run yet: the token strip appears after Run.'; return; }
    let doc = -1;
    for (const t of meta.tokens) {
      if (t.doc !== doc) {
        doc = t.doc;
        const d = meta.docs.find((x) => x.doc === doc);
        stripEl.append(el('div', { class: 'pm-doc', text: `document ${doc} · tokens ${d.start}–${d.end} · RoPE positions ${d.pos_first}–${d.pos_last}` }));
      }
      stripEl.append(el('button', {
        class: `pm-tok${t.doc_start ? ' sep' : ''}`, 'data-i': t.i, tabindex: '-1', 'aria-pressed': 'false',
        text: t.shown || '∅', onclick: () => selectToken(t.i),
      }));
    }
  }
  stripEl.addEventListener('keydown', (e) => {
    if (!pm.meta) return;
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -8, ArrowDown: 8 }[e.key];
    let to = null;
    if (step) to = pm.pos + step;
    else if (e.key === 'Home') to = 0;
    else if (e.key === 'End') to = pm.meta.n_tokens - 1;
    if (to == null) return;
    e.preventDefault();
    e.stopPropagation();
    selectToken(to);
  });

  function tokButtons() { return stripEl.querySelectorAll('.pm-tok'); }

  function markStrip(focus) {
    tokButtons().forEach((b) => {
      const on = Number(b.dataset.i) === pm.pos;
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
      b.tabIndex = on ? 0 : -1;
      if (on) {
        if (focus) b.focus({ preventScroll: true });
        b.scrollIntoView({ block: 'nearest' });
      }
    });
  }

  function paintStrip() {
    const meta = pm.meta;
    if (!meta) return;
    const q = pm.pos, tq = meta.tokens[q];
    const showAttn = pm.lens === 'attn' && pm.attn;
    let agg = null, cover = null;
    if (showAttn) {
      cover = headsForSelection(host.state.selected, L, H, KV);
      agg = meanAttention(pm.attn, H, meta.n_tokens, cover.list);
    }
    tokButtons().forEach((b) => {
      const j = Number(b.dataset.i), t = meta.tokens[j];
      b.classList.remove('blocked', 'future');
      b.style.background = '';
      b.style.color = '';
      let title = `token ${j} · id ${t.id} · document ${t.doc} · RoPE position ${t.pos}${t.doc_start ? ' · document start' : ''}`;
      if (showAttn) {
        const why = blockReason(meta.tokens, q, j);
        if (why === 'other document') { b.classList.add('blocked'); title += `\nmasked for token ${q}: other document`; }
        else if (why === 'future') { b.classList.add('future'); title += `\nmasked for token ${q}: future token`; }
        else {
          const w = agg[j];
          sampleRamp(RAMPS.att, Math.sqrt(w), _c);
          b.style.background = rgbCss(_c);
          b.style.color = (0.30 * _c[0] + 0.59 * _c[1] + 0.11 * _c[2]) > 0.45 ? '#04101c' : '#e8effc';
          title += `\nattention from token ${q}: ${fmtP(w)} (${cover.label})`;
        }
      }
      b.title = title;
    });
    const base = `Selected: token ${q} “${clip(tq.shown, 24)}” · document ${tq.doc} · RoPE position ${tq.pos}.`;
    stripCap.textContent = showAttn
      ? `${base} Fill = where it attends (${cover.label}); hatched = masked.`
      : `${base} ←/→ steps, Home/End jump.`;
  }

  function renderMask() {
    const meta = pm.meta;
    maskEl.replaceChildren();
    if (!meta) return;
    const m = meta.mask;
    if (!m.intra_doc_active) {
      maskEl.append('Mask: plain causal. This checkpoint\'s config has no intra-document mask, so every earlier token is visible.');
      return;
    }
    const n = meta.docs.length;
    maskEl.append(el('b', { text: `Intra-document mask on: ${n} document${n === 1 ? '' : 's'}. ` }),
      `A ${m.doc_start_token || 'document-start'} token starts a new document; attention never crosses it and RoPE positions restart at 0. `,
      m.matches_doc_ids
        ? 'Checked: the mask the model applied equals causal ∧ same document.'
        : el('span', { class: 'pm-warn', text: 'WARNING: the mask the model applied does not equal causal ∧ same document; the hatching shown here is not reliable for this run.' }));
    if (n === 1) maskEl.append(` Put ${m.doc_start_token} between two files to see it.`);
  }

  function legendBar(stops, ticks, reverse = false) {
    const bar = el('div', { class: 'legend-bar', style: `background:${cssRamp(stops, reverse)}` });
    const row = el('div', { class: 'legend-ticks' });
    for (const [t, label] of ticks) row.append(el('span', { style: `left:${t * 100}%`, text: label }));
    return [bar, row];
  }
  const tagMeas = () => el('span', { class: 'tag meas', text: 'measured' });
  const tagStruct = () => el('span', { class: 'tag struct', text: 'structural' });

  function dimNote() {
    const what = pm.scope === 'token' ? `token ${pm.pos}` : pm.scope === 'peak' ? 'the max over the prompt' : 'the mean over the prompt';
    return `The dimmed neuron field still shows activations (${what}).`;
  }

  function renderLegend() {
    lensBtns.forEach((b, i) => {
      const on = LENSES[i][0] === pm.lens;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    legBody.replaceChildren();
    const meta = pm.meta;
    const none = el('div', { class: 'legend-desc', text: 'No run yet. Nothing prompt-driven is drawn: neurons are dark and heads are grey until you run a prompt.' });
    if (pm.lens === 'acts') {
      legTitle.textContent = 'SwiGLU activation';
      legUnit.textContent = 'silu(gate)·up';
      if (!meta) { legBody.append(none); return; }
      const sc = actScale();
      const ticks = [0, 0.5, 1].map((t) => [t, fmtAct(sc * t * t)]);
      if (pm.scope === 'mean') {
        legBody.append(...legendBar(RAMPS.mag, ticks),
          el('div', { class: 'legend-desc' }, tagMeas(), `Mean |activation| of each neuron over the ${meta.n_tokens} prompt tokens. Colour and size ∝ √(value / ${fmtAct(sc)}); ${fmtAct(sc)} is the 99.9th percentile of the per-neuron means.`));
      } else {
        legBody.append(
          el('div', { class: 'legend-desc', text: 'positive' }), ...legendBar(RAMPS.pos, ticks),
          el('div', { class: 'legend-desc', text: 'negative' }), ...legendBar(RAMPS.neg, ticks.map(([t, s]) => [t, t ? `−${s}` : s])),
          el('div', { class: 'legend-desc' }, tagMeas(), pm.scope === 'token'
            ? `Input of down_proj at token ${pm.pos}, all ${(L * I).toLocaleString('en-US')} neurons. `
            : `For each neuron, its activation of largest magnitude over the ${meta.n_tokens} tokens (sign kept). `,
          `Colour and size ∝ √(|a| / ${fmtAct(sc)}); ${fmtAct(sc)} is the 99.9th percentile of |a| over the whole run, so stepping tokens keeps one scale. Largest |a| in the run: ${fmtAct(meta.act_scale.max)}.`));
      }
      legBody.append(el('div', { class: 'legend-desc' }, tagStruct(), 'Where a neuron sits (radius, angle, height) is still its weight statistics, not its activation. The density slider subsamples weak neurons; strong ones are always drawn.'));
    } else if (pm.lens === 'attn') {
      legTitle.textContent = 'Attention entropy';
      legUnit.textContent = 'bits / max';
      if (!meta || !pm.info) { legBody.append(none); return; }
      const mb = pm.info.entropy_max_bits;
      legBody.append(...legendBar(RAMPS.ent, [[0, '0 · one token'], [1, `${mb.toFixed(2)} b · uniform`]]),
        el('div', { class: 'legend-desc' }, tagMeas(), mb > 0
          ? `Q-head spheres: entropy of each head's attention from token ${pm.pos}, as a fraction of the maximum log₂(${pm.info.allowed_sources}) = ${mb.toFixed(2)} bits (${pm.info.allowed_sources} visible tokens). Pale gold = focused on one token, indigo = spread evenly.`
          : `Token ${pm.pos} can see only itself (first token of its document), so every head has entropy 0 by construction: heads are drawn grey, not coloured.`),
        el('div', { class: 'legend-desc' }, tagStruct(), `KV diamonds are grey: a run records nothing per KV head. Head sizes, rings and rails still show weight statistics. ${dimNote()}`));
    } else {
      legTitle.textContent = 'Logit lens';
      legUnit.textContent = 'top-5 per layer';
      if (!meta || !pm.info) { legBody.append(none); return; }
      legBody.append(el('div', { class: 'legend-desc' }, tagMeas(),
        `Labels on the storeys: the 5 most likely next tokens if the model stopped after that layer (final RMSNorm, then the tied LM head, on the residual stream at token ${pm.pos}). Gold = the model's final answer; ◆ and a gold frame mark the first layer where it is top-1. The last layer is the model's real output. Labels show whole percents; the panel table has the finer figures.`),
        el('div', { class: 'legend-desc' }, tagStruct(), `Reading middle layers this way is an approximation: only the last layer was trained to feed the head. Head colours still show attention entropy for this token. ${dimNote()}`));
    }
  }

  function renderDetail() {
    detailEl.replaceChildren();
    const meta = pm.meta;
    scopeBtns.forEach((b, i) => b.setAttribute('aria-pressed', SCOPES[i][0] === pm.scope ? 'true' : 'false'));
    if (!meta) {
      detailEl.append(el('div', { class: 'pm-note', text: 'Pick a checkpoint, type or load a prompt, then Run. Until then the tower shows no prompt data.' }));
      return;
    }
    if (pm.lens === 'acts') renderActsDetail();
    else if (pm.lens === 'attn') renderAttnDetail();
    else renderLensDetail();
    detailEl.append(el('div', { class: 'pm-note', text: pm.geometryNote }));
  }

  function renderActsDetail() {
    if (!pm.acts) return;
    const sc = actScale();
    const what = pm.scope === 'token' ? `at token ${pm.pos}` : pm.scope === 'peak' ? 'peak over the prompt' : 'mean |a| over the prompt';
    const grid = el('div', { id: 'pm-top-neurons' });
    for (const n of topNeurons(pm.acts, I, 8)) {
      grid.append(
        el('button', { text: `L${n.layer}`, title: `Select storey L${n.layer}`, onclick: () => host.selectTarget({ kind: 'LAYER', layer: n.layer }, false) }),
        el('span', { text: `#${n.index}` }), el('span', { text: fmtAct(n.value) }));
    }
    const thr = 0.25 * sc;
    const share = activeShare(pm.acts, L, I, thr);
    const bars = el('div', { id: 'pm-share' });
    const top = Math.max(...share, 1e-9);
    for (let l = L - 1; l >= 0; l--) {
      bars.append(el('span', { text: `L${l}` }),
        el('span', { class: 'bar' }, el('i', { style: `width:${(share[l] / top * 100).toFixed(1)}%` })),
        el('span', { text: `${(share[l] * 100).toFixed(2)}%` }));
    }
    detailEl.append(
      el('div', {}, el('div', { class: 'sec-title' }, el('span', { text: `Strongest neurons · ${what}` })), grid),
      el('div', {}, el('div', { class: 'sec-title' }, el('span', { text: `Neurons with |a| > ${fmtAct(thr)} per layer` })), bars,
        el('div', { class: 'pm-note', text: `Share of each layer's ${I.toLocaleString('en-US')} neurons above a quarter of the colour scale. Bars are relative to the largest layer.` })));
  }

  function renderAttnDetail() {
    const meta = pm.meta, info = pm.info;
    if (!info || !pm.attn) return;
    const sel = host.state.selected;
    const cover = headsForSelection(sel, L, H, KV);
    const mb = info.entropy_max_bits;
    const grid = el('div', { id: 'pm-heads', role: 'group', 'aria-label': 'Query heads by layer. Arrow keys move, Enter selects.' });
    for (let l = L - 1; l >= 0; l--) {
      grid.append(el('span', { class: 'lab', text: `L${l}` }));
      for (let k = 0; k < KV; k++) {
        const grp = el('span', { class: 'grp' });
        for (let h = k * (H / KV); h < (k + 1) * (H / KV); h++) {
          const bits = info.entropy_bits[l][h], f = entropyFrac(bits, mb);
          const on = !!(sel && sel.kind === 'Q' && sel.layer === l && sel.head === h);
          grp.append(el('button', {
            class: 'pm-hd', 'data-l': l, 'data-h': h, tabindex: on || (!cover.single && l === L - 1 && h === 0) ? '0' : '-1',
            'aria-pressed': on ? 'true' : 'false',
            'aria-label': `Layer ${l} head ${h}, entropy ${bits.toFixed(2)} bits`,
            title: `L${l} head ${h} (KV ${k}) · entropy ${bits.toFixed(2)} of ${mb.toFixed(2)} bits`,
            style: f == null ? '' : `background:${rgbCss(sampleRamp(RAMPS.ent, f, _c))}`,
            onclick: () => host.selectTarget(on ? null : { kind: 'Q', layer: l, head: h }, false),
          }));
        }
        grid.append(grp);
      }
    }
    grid.addEventListener('keydown', (e) => {
      const b = e.target.closest('.pm-hd');
      const d = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [1, 0], ArrowDown: [-1, 0] }[e.key];
      if (!b || !d) return;
      e.preventDefault();
      e.stopPropagation();
      const l = Math.max(0, Math.min(L - 1, Number(b.dataset.l) + d[0])), h = Math.max(0, Math.min(H - 1, Number(b.dataset.h) + d[1]));
      const to = grid.querySelector(`.pm-hd[data-l="${l}"][data-h="${h}"]`);
      if (to) { b.tabIndex = -1; to.tabIndex = 0; to.focus(); }
    });

    const cv = el('canvas', { id: 'pm-matrix', role: 'img' });
    const matCap = el('div', { class: 'pm-note' });
    drawMatrix(cv, matCap, cover);
    cv.addEventListener('click', (e) => {
      const r = cv.getBoundingClientRect();
      selectToken(Math.floor((e.clientY - r.top) / r.height * meta.n_tokens));
    });
    detailEl.append(
      el('div', {}, el('div', { class: 'sec-title' }, el('span', { text: `Head entropy at token ${pm.pos}` })), grid,
        el('div', { class: 'pm-note', text: mb > 0
          ? `One cell per query head (4 groups of 4 share a KV head). Colour = entropy / ${mb.toFixed(2)} bits. Click a cell or a sphere to pick a head; click again to clear.`
          : 'Grey: this token sees only itself, so entropy is 0 by construction. Pick a later token.' })),
      el('div', {}, el('div', { class: 'sec-title' }, el('span', { text: cover.single ? `Attention matrix · ${cover.label}` : 'Mask the model applied' })), cv, matCap,
        el('div', { class: 'pm-key' },
          el('span', {}, el('i', { style: `background:${cssRamp(RAMPS.att)}` }), 'weight (√ scale)'),
          el('span', {}, el('i', { style: 'background:#3d1440' }), 'masked: other document'),
          el('span', {}, el('i', { style: 'background:#0b0f1c;border:1px solid #2a3350' }), 'masked: future'),
          el('span', {}, el('i', { style: 'background:#8a6a3a' }), 'selected row, masked part'))));
  }

  async function drawMatrix(cv, cap, cover) {
    const meta = pm.meta, T = meta.n_tokens, toks = meta.tokens;
    let data = null;
    if (cover.single) {
      const key = `${meta.run_id}:${cover.single.layer}:${cover.single.head}`;
      if (!pm.headMatrix || pm.headMatrix.key !== key) {
        try {
          const arr = await getHalf(`/api/prompt/attn_head?run=${meta.run_id}&layer=${cover.single.layer}&head=${cover.single.head}`, T * T);
          pm.headMatrix = { key, data: arr };
        } catch (err) {
          cap.textContent = `Could not read the head's matrix: ${err.message}`;
          return;
        }
      }
      if (pm.headMatrix.key === key) data = pm.headMatrix.data;
    }
    cv.width = T;
    cv.height = T;
    const ctx = cv.getContext('2d');
    const img = ctx.createImageData(T, T);
    for (let i = 0; i < T; i++) {
      for (let j = 0; j < T; j++) {
        const o = (i * T + j) * 4;
        const why = blockReason(toks, i, j);
        let r, g, b;
        if (why === 'future') { r = 11; g = 15; b = 28; }
        else if (why === 'other document') { r = 61; g = 20; b = 64; }
        else if (data) { sampleRamp(RAMPS.att, Math.sqrt(data[i * T + j]), _c); r = _c[0] * 255; g = _c[1] * 255; b = _c[2] * 255; }
        else { r = 30; g = 74; b = 110; }
        if (i === pm.pos && why) { r = r * 0.55 + 115; g = g * 0.55 + 89; b = b * 0.55 + 48; }       // gold wash on the masked part of the selected row
        img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    cv.setAttribute('aria-label', `Attention ${T} by ${T}: rows are the reading token, columns the token read. ${meta.docs.length} document block${meta.docs.length === 1 ? '' : 's'} on the diagonal.`);
    cap.textContent = `${T} × ${T}: row = the token reading, column = the token read (0 at top-left). `
      + (data ? 'Each row sums to 1 over its visible columns. ' : 'Blue = visible. Pick a head to fill it with that head\'s weights. ')
      + (meta.docs.length > 1 ? 'The purple blocks below the diagonal are earlier documents the mask hides. ' : '')
      + 'Click a row to select that token.';
  }

  function renderLensDetail() {
    const info = pm.info;
    if (!info) return;
    const tq = pm.meta.tokens[pm.pos];
    const f = info.final;
    const table = el('div', { id: 'pm-lens-table' });
    for (const row of lensRows(info)) {
      const cells = el('div', { class: `row${row.firstTop1 ? ' first' : ''}` });
      row.top.forEach((t, k) => {
        cells.append(el('span', { class: `chip${k === 0 ? ' top' : ''}${t.isAnswer ? ' ans' : ''}`, title: `token id ${t.id} · p = ${t.p}` },
          clip(t.text, 14) || '∅', ' ', el('small', { text: fmtP(t.p) })));
      });
      if (row.firstTop1) cells.append(el('span', { class: 'mark', text: `◆ the final answer is top-1 here for the first time${row.stableFrom ? ' and stays top-1' : ''}` }));
      else if (row.stableFrom) cells.append(el('span', { class: 'mark', text: '◇ stays top-1 from here to the output' }));
      table.append(el('span', { class: 'lab', text: row.label, title: row.stream === 0 ? 'token embedding, before layer 0' : `residual stream after layer ${row.stream - 1}` }), cells);
    }
    detailEl.append(
      el('div', { class: 'pm-note' }, `After token ${pm.pos} “${clip(tq.shown, 20)}” the model's output is `, el('b', { text: `“${clip(f.text, 24) || '∅'}” (${fmtP(f.p)})` }),
        `. It first becomes top-1 at ${streamLabel(f.first_top1_stream)}`
        + (f.stable_top1_stream === f.first_top1_stream ? ' and stays there.' : `, drops out again, and stays top-1 from ${streamLabel(f.stable_top1_stream)}.`)),
      el('div', {}, el('div', { class: 'sec-title' }, el('span', { text: 'Top-5 after each layer (output at the top)' })), table,
        el('div', { class: 'pm-note', text: 'emb = the token embedding before layer 0. Gold = the final answer wherever it appears. ⏎ newline, · space, ⇥ tab.' })));
  }

  function refresh() {
    lensGroup.visible = pm.on && pm.lens === 'lens' && !!pm.info;
    actUniforms.uLensDim.value = pm.lens === 'acts' ? 1.0 : 0.3;      // the field steps back behind heads / labels
    scopeBlock.style.display = pm.lens === 'acts' ? '' : 'none';
    renderLegend();
    paintStrip();
    renderDetail();
    host.redraw();                 // re-runs updateAttentionHeads, which calls headColorHook
  }

  function onSelectionChanged() {
    if (pm.lens === 'attn') { paintStrip(); renderDetail(); }
  }

  function setLens(id) {
    pm.lens = id;
    refresh();
  }

  async function setScope(id) {
    pm.scope = id;
    if (pm.meta) {
      const seq = ++pm.seq;
      try { await loadActs(seq); } catch (err) { setStatus(`Could not read activations: ${err.message}`, true); }
    }
    refresh();
  }

  function setOn(on) {
    pm.on = !!on;
    document.body.classList.toggle('pm-on', pm.on);
    lensBlock.style.display = pm.on ? '' : 'none';
    btnOpen.classList.toggle('active', pm.on);
    btnOpen.setAttribute('aria-pressed', pm.on ? 'true' : 'false');
    btnOpen.textContent = pm.on ? '✕ Exit prompt' : '▶ Prompt';
    host.headColorHook = pm.on ? headColorHook : null;
    syncNeuronVisibility();
    quietWeightLayers(pm.on);
    if (pm.on) {
      pm.selKey = '';
      loadStatus();
      renderStrip();
      markStrip(false);
      refresh();
      txt.focus();
    } else {
      lensGroup.visible = false;
      host.redraw();
      btnOpen.focus();
    }
  }

  // Scripted access for screenshots and tests of the page (the page itself does not use it).
  window.__orreryPrompt = {
    open: () => setOn(true), close: () => setOn(false),
    setText: (s) => { txt.value = String(s); }, run, selectToken: (i) => selectToken(i, false),
    setLens, setScope, state: () => ({ on: pm.on, lens: pm.lens, scope: pm.scope, pos: pm.pos, busy: pm.busy, run_id: pm.meta ? pm.meta.run_id : null, status: statusEl.textContent }),
  };

  renderLegend();
  renderDetail();
  requestAnimationFrame(frame);
}

if (typeof window !== 'undefined' && window.__orreryPromptHost) boot(window.__orreryPromptHost);
