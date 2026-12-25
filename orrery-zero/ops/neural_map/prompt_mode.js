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

/** Pure prompt cue; derives a fresh string from the original editor value on each call. */
export function contextualPrompt(text, mode = 'raw') {
  const s = String(text ?? '');
  if (!s.trim()) return s;
  if (mode === 'chat') return `User: ${s}\nAssistant:`;
  if (mode === 'code') return s + '\n\n```csharp\n';
  return s;
}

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
  // the two signed ramps keep their hue all the way up: a saturated end would read the same for + and -
  pos: [[0, 0.07, 0.10, 0.20], [0.35, 0.78, 0.33, 0.10], [0.7, 1.0, 0.58, 0.18], [1, 1.0, 0.78, 0.30]],   // a > 0
  neg: [[0, 0.07, 0.10, 0.20], [0.35, 0.22, 0.30, 0.86], [0.7, 0.30, 0.54, 1.0], [1, 0.40, 0.72, 1.0]],   // a < 0
  mag: [[0, 0.06, 0.11, 0.18], [0.35, 0.10, 0.52, 0.50], [0.7, 0.36, 0.90, 0.70], [1, 0.90, 1.0, 0.92]],  // mean |a|
  // attention entropy as a fraction of its maximum: 0 = all weight on one token, 1 = uniform over visible tokens
  ent: [[0, 1.0, 0.96, 0.78], [0.25, 1.0, 0.70, 0.24], [0.6, 0.80, 0.30, 0.56], [1, 0.38, 0.50, 0.98]],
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


/** Per-token residual measurements. Missing and invalid scalars stay unavailable, including on partial traces. */
export function residualFlowModel(info, { layers, pos, runId } = {}) {
  const count = Number.isInteger(layers) && layers > 0 && layers <= 512 ? layers : 0;
  const empty = (status, message) => ({ status, message, rows: [], scale: null, entropy: null, margin: null });
  if (!info || !count) return empty('unavailable', 'Run a prompt to measure its residual stream.');
  if ((pos !== undefined && info.pos !== pos) || (runId !== undefined && info.run_id !== runId)) {
    return empty('stale', 'Residual measurements belong to another token or run. Select the token again.');
  }
  const flow = info.residual_flow;
  if (!flow || !Array.isArray(flow.layers)) return empty('unavailable', 'Residual flow was not recorded for this trace. Run the prompt again with a compatible checkpoint.');
  if (flow.layers.length > count) return empty('unavailable', 'Residual layer count differs from this model. Run the prompt again.');
  const number = (n, signed = false) => typeof n === 'number' && Number.isFinite(n)
    && (signed ? n >= -1 && n <= 1 : n >= 0) ? n : null;
  let scale = null, complete = 0;
  const rows = Array.from({ length: count }, (_, layer) => {
    const item = flow.layers[layer] || {};
    const row = { layer, input: number(item.input_rms), postAttn: number(item.post_attn_rms), output: number(item.output_rms),
      attn: number(item.attn_update_rms), mlp: number(item.mlp_update_rms), cosine: number(item.update_cosine, true) };
    // The angle has no direction when either update is zero. Do not imply cancellation or alignment there.
    if (row.attn === 0 || row.mlp === 0) row.cosine = null;
    if ([row.input, row.postAttn, row.output, row.attn, row.mlp].every((n) => n !== null)) complete++;
    for (const value of [row.attn, row.mlp]) if (value !== null) scale = scale === null ? value : Math.max(scale, value);
    return row;
  });
  const entropy = number(flow.output_entropy_bits), rawMargin = number(flow.top1_margin);
  return { status: complete === count ? 'ok' : 'partial', rows, scale, entropy,
    margin: rawMargin !== null && rawMargin <= 1 ? rawMargin : null,
    message: complete === count ? '' : `${complete} of ${count} layers have all five RMS measurements. Missing values are shown as —.` };
}

export function fmtResidual(value, signed = false) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  const abs = Math.abs(value), sign = value < 0 ? '−' : signed && value > 0 ? '+' : '';
  return sign + (abs > 0 && (abs < 0.001 || abs >= 10000) ? abs.toExponential(2) : abs.toFixed(3));
}

/** DOM text and CSS only. Both write bars use one linear scale starting at zero for this token. */
export function residualFlowElement(model, { selectedLayer = null, onLayer, open = true, onToggle } = {}) {
  const root = el('details', { class: 'pm-rf', open });
  const badge = model.status === 'ok' ? 'measured · selected token' : model.status === 'partial' ? 'partial trace' : 'not recorded';
  root.append(el('summary', {}, 'Residual flow ', el('span', { class: 'pm-rf-badge', text: badge })));
  if (onToggle) root.addEventListener('toggle', () => onToggle(root.open));
  if (!model.rows.length) { root.append(el('p', { class: 'pm-note', text: model.message })); return root; }
  const metric = (label, value, explanation) => el('div', { class: 'pm-rf-metric' },
    el('span', { text: label }), el('strong', { text: value, title: explanation }));
  root.append(el('div', { class: 'pm-rf-output' },
    metric('Output uncertainty', model.entropy === null ? '—' : `${fmtResidual(model.entropy)} bits`, 'Shannon entropy over the full next-token vocabulary.'),
    metric('Top-two gap', model.margin === null ? '—' : `${(model.margin * 100).toFixed(2)} pp`, 'Probability of the most likely next token minus the second most likely token, in percentage points.')),
  el('p', { class: 'pm-note', text: 'Output uncertainty concerns the next-token distribution. Attention entropy in the Attention lens concerns positions in the input.' }));
  if (model.message) root.append(el('p', { class: 'pm-note pm-warn', text: model.message }));
  root.append(el('div', { class: 'pm-rf-columns', 'aria-hidden': 'true' },
    el('span', { text: 'Layer' }), el('span', { class: 'pm-rf-attn-key', text: 'Attention write' }),
    el('span', { class: 'pm-rf-mlp-key', text: 'MLP write' }), el('span', { text: 'cos' })));
  const list = el('div', { class: 'pm-rf-rows', role: 'group', 'aria-label': 'Residual measurements by layer' });
  const width = (value) => value === null || model.scale === null ? null : model.scale === 0 ? 0 : value / model.scale * 100;
  const bar = (value, kind) => {
    const pct = width(value);
    return el('span', { class: `pm-rf-write ${kind}` }, el('span', { class: 'pm-rf-value', text: fmtResidual(value) }),
      el('span', { class: `pm-rf-track${pct === null ? ' missing' : ''}`, 'aria-hidden': 'true' },
        ...(pct === null ? [] : [el('i', { style: `width:${pct.toFixed(4)}%` })])));
  };
  const buttons = [];
  const focusRow = Number.isInteger(selectedLayer) && selectedLayer >= 0 && selectedLayer < model.rows.length ? selectedLayer : 0;
  for (const row of model.rows) {
    const label = `Layer ${row.layer}. Attention write RMS ${fmtResidual(row.attn)}. MLP write RMS ${fmtResidual(row.mlp)}. `
      + `Stream RMS input ${fmtResidual(row.input)}, after attention ${fmtResidual(row.postAttn)}, output ${fmtResidual(row.output)}. `
      + `Update cosine ${row.cosine === null ? 'undefined or not recorded' : fmtResidual(row.cosine, true)}. Select this storey.`;
    const button = el('button', { type: 'button', class: 'pm-rf-layer', 'data-layer': row.layer,
      tabindex: row.layer === focusRow ? 0 : -1, 'aria-label': label, 'aria-pressed': row.layer === selectedLayer ? 'true' : 'false',
      onclick: () => onLayer?.(row.layer) },
      el('span', { class: 'pm-rf-layer-id', text: `L${row.layer}` }), bar(row.attn, 'attn'), bar(row.mlp, 'mlp'),
      el('span', { class: 'pm-rf-cos', text: fmtResidual(row.cosine, true), title: 'Cosine between the attention update and MLP update; positive aligns, negative opposes, zero is orthogonal.' }),
      el('span', { class: 'pm-rf-norm', text: `Stream RMS  ${fmtResidual(row.input)} → ${fmtResidual(row.postAttn)} → ${fmtResidual(row.output)}` }));
    button.addEventListener('keydown', (event) => {
      let next;
      if (event.key === 'ArrowDown') next = Math.min(buttons.length - 1, row.layer + 1);
      else if (event.key === 'ArrowUp') next = Math.max(0, row.layer - 1);
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = buttons.length - 1;
      else return;
      event.preventDefault();
      buttons.forEach((b, index) => { b.tabIndex = index === next ? 0 : -1; });
      buttons[next].focus();
    });
    buttons.push(button); list.append(button);
  }
  root.append(list,
    el('p', { class: 'pm-note', text: model.scale === null ? 'No write magnitudes were recorded.'
      : model.scale === 0 ? 'All measured writes are zero. Both bar scales start at zero.'
        : `Both bars use a linear scale from 0 to ${fmtResidual(model.scale)} RMS for this token.` }),
    el('p', { class: 'pm-note', text: 'Each write is the RMS of the realised change to the residual stream. Stream RMS follows input → after attention → output. Cosine compares the two write directions. Large writes alone do not establish causal importance. Click a row to select its storey; use ↑/↓, Home or End to move between rows.' }));
  return root;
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

/** A failed HTTP answer; `status` lets callers tell a replaced run (410) from other failures. */
export class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.name = 'HttpError';
    this.status = status;
  }
}

/** What went wrong, for the status line: an HTTP answer, no answer at all (fetch rejects with a TypeError), or other. */
export function describeError(err) {
  if (err instanceof HttpError) return { kind: 'http', status: err.status, text: err.message };
  if (err && err.name === 'TypeError') return { kind: 'network', status: 0, text: 'cannot reach the viewer server (network error)' };
  return { kind: 'other', status: 0, text: String((err && err.message) || err) };
}

/** Text of a token chip. A token that is exactly one space is drawn as an open box, not a lone middle dot. */
export function chipText(shown) {
  const s = String(shown ?? '');
  if (s === '') return '∅';
  return s === '·' ? '␣' : s;
}

/** The q-quantile (0..1) of |x| over a typed array, nearest rank; 0 for an empty array. Allocates one copy. */
export function quantileAbs(arr, q) {
  const n = arr.length;
  if (!n) return 0;
  const mag = Float32Array.from(arr, Math.abs).sort();
  return mag[Math.min(n - 1, Math.max(0, Math.ceil(q * n) - 1))];
}

/** How many entries a 3-D logit-lens label carries: five need about 1500 px of window beside the panel. */
export function lensLabelCount(windowWidth) {
  return Number.isFinite(windowWidth) && windowWidth < 1500 ? 3 : 5;
}

/** The gold line shown when the prompt was cut at the token cap; '' when it was not. */
export function truncationText(meta) {
  if (!meta || !meta.truncated) return '';
  const n = promptLen(meta);
  return `TRUNCATED: the prompt is ${meta.n_tokens_full} tokens; only the first ${n} ran. Everything shown is for those ${n}.`;
}

// ---- generated output ---------------------------------------------------------------------------------
// A run may continue the prompt: meta.tokens then holds prompt_len prompt tokens followed by output_len output
// tokens, all traced in one forward pass. A server without generation sends neither field: everything is prompt.

/** Number of prompt tokens of a run (all of them when the server sent no prompt_len). */
export function promptLen(meta) {
  return meta && Number.isInteger(meta.prompt_len) ? meta.prompt_len : (meta ? meta.n_tokens : 0);
}
export function outputLen(meta) {
  return meta ? meta.n_tokens - promptLen(meta) : 0;
}
export function isOutput(meta, i) {
  return !!meta && i >= promptLen(meta) && i < meta.n_tokens;
}

export const GEN_LIMITS = { maxNew: 256, maxTemperature: 5, maxSeed: 4294967295, rates: [1, 2, 4, 8] };
export const GEN_DEFAULTS = { max_new_tokens: 48, temperature: 0, top_p: 1, seed: null, rate: 2 };
export const GEN_STORE_KEY = 'orrery.prompt.generation.v1';
export const OUT_OPEN_KEY = 'orrery.prompt.output.open.v1';

/** Whether the Output box is open: as the user left it, open when nothing (readable) is stored. */
export function loadOutOpen(storage) {
  try {
    return storage.getItem(OUT_OPEN_KEY) !== '0';
  } catch (_) {
    return true;
  }
}
export function saveOutOpen(storage, open) {
  try {
    storage.setItem(OUT_OPEN_KEY, open ? '1' : '0');
    return true;
  } catch (_) {
    return false;
  }
}

/** A raw probability for a tooltip or an accessible name. A positive value too small to print is not shown as 0. */
export function fmtProb(p) {
  if (!Number.isFinite(p)) return '?';
  if (p > 0 && p < 5e-7) return '<1e-6';
  return String(p);
}

/** '' for a run that used the KV cache; else the visible note that generation took the slow path, and why. */
export function slowPathText(meta) {
  const g = meta && meta.generation;
  if (!g || g.decode !== 'recompute' || !(outputLen(meta) > 0)) return '';
  return `slow path: no KV cache (${g.decode_reason || 'the server gave no reason'})`;
}

/** Accessible name of one alternative of a generation step: the token, its id, its probability, whether chosen. */
export function altLabel(alt) {
  const samp = alt.p_sampling != null ? `, sampling probability ${alt.p_sampling === 0 ? '0, outside the top-p nucleus' : fmtProb(alt.p_sampling)}` : '';
  return `${chipText(alt.text)}, token id ${alt.id}, probability ${fmtP(alt.p)}${samp}${alt.chosen ? ', chosen' : ''}`;
}

/** Generation settings from anything (a control's strings, stored JSON): every field in range, or its default. */
export function normalizeGen(raw) {
  const r = raw && typeof raw === 'object' ? raw : {};
  const num = (v) => (typeof v === 'number' ? v : (typeof v === 'string' && v.trim() !== '' ? Number(v) : NaN));
  const out = { ...GEN_DEFAULTS };
  const n = num(r.max_new_tokens);
  if (Number.isFinite(n)) out.max_new_tokens = Math.max(0, Math.min(GEN_LIMITS.maxNew, Math.round(n)));
  const t = num(r.temperature);
  if (Number.isFinite(t)) out.temperature = Math.max(0, Math.min(GEN_LIMITS.maxTemperature, Math.round(t * 100) / 100));
  const p = num(r.top_p);
  if (Number.isFinite(p)) out.top_p = Math.max(0.01, Math.min(1, Math.round(p * 100) / 100));
  const s = num(r.seed);
  if (Number.isFinite(s)) out.seed = Math.max(0, Math.min(GEN_LIMITS.maxSeed, Math.round(s)));
  const rate = num(r.rate);
  if (GEN_LIMITS.rates.includes(rate)) out.rate = rate;
  return out;
}

/** Stored settings, or the defaults when there is no storage, nothing stored or something unreadable. */
export function loadGen(storage) {
  try {
    return normalizeGen(JSON.parse(storage.getItem(GEN_STORE_KEY) || 'null'));
  } catch (_) {
    return { ...GEN_DEFAULTS };
  }
}
export function saveGen(storage, gen) {
  try {
    storage.setItem(GEN_STORE_KEY, JSON.stringify(normalizeGen(gen)));
    return true;
  } catch (_) {
    return false;       // private mode, a full quota or no storage: the settings still apply to this page
  }
}

/** The generation fields of a run request. A greedy run sends no top-p or seed: the server would not use them. */
export function genRequest(gen) {
  const g = normalizeGen(gen);
  const body = { max_new_tokens: g.max_new_tokens, temperature: g.temperature };
  if (g.temperature > 0) {
    body.top_p = g.top_p;
    if (g.seed != null) body.seed = g.seed;
  }
  return body;
}

/** One line for the sampling disclosure. */
export function samplingText(gen) {
  const g = normalizeGen(gen);
  if (!(g.temperature > 0)) return 'Sampling: greedy (temperature 0)';
  return `Sampling: T=${g.temperature} · top-p=${g.top_p} · seed ${g.seed == null ? 'random' : g.seed}`;
}

/** Who produced the output and how: the label every output display carries. */
export function outputLabel(meta) {
  const g = (meta && meta.generation) || {};
  const name = (meta && meta.checkpoint && meta.checkpoint.name) || 'the checkpoint';
  if (g.mode === 'sampled') return `generated by ${name}, sampled, T=${g.temperature}, top-p=${g.top_p}, seed=${g.seed}`;
  return `generated by ${name}, greedy`;
}

/** Why generation ended, or '' when the run generated nothing because nothing was asked for. */
export function stopText(meta) {
  if (!meta) return '';
  const g = meta.generation || {};
  switch (meta.stop_reason) {
    case 'eos': return 'stopped at the end-of-sequence token';
    case 'file_sep': return `stopped at ${(meta.mask && meta.mask.doc_start_token) || '<|file_sep|>'} (document boundary)`;
    case 'max_new_tokens': return `stopped at the cap of ${g.max_new_tokens} output tokens`;
    case 'window': return outputLen(meta) > 0
      ? `stopped at the token window (${meta.n_tokens} tokens: prompt + output)`
      : 'the prompt already fills the token window';
    default: return '';
  }
}

/** The sentence shown for a selected output token: how it was chosen and from which position's output. */
export function chosenText(tok, generation) {
  const g = tok && tok.gen;
  if (!g) return '';
  const head = `Output token ${tok.i} “${clip(chipText(tok.shown), 20)}” (id ${tok.id}): chosen with p = ${fmtP(g.p)}`;
  const from = ` from the model's output at token ${g.from_pos}.`;
  if (g.mode !== 'sampled') return `${head} (greedy: the most likely token)${from}`;
  const s = generation || {};
  return `${head} in the model's distribution (rank ${g.rank + 1}), ${fmtP(g.p_sampling)} in the one sampled from (T=${s.temperature}, top-p=${s.top_p}, seed=${s.seed})${from}`;
}

/**
 * The positions "Play output" visits, in order: from the token after the selected one when the selection is inside
 * the output and not at its end, else from the first output token; always up to the last output token. Finite.
 */
export function playSteps(meta, pos) {
  const P = promptLen(meta), T = meta ? meta.n_tokens : 0;
  if (!(T > P)) return [];
  const from = pos >= P && pos < T - 1 ? pos + 1 : P;
  const out = [];
  for (let i = from; i < T; i++) out.push(i);
  return out;
}

/** Milliseconds between two Play steps at `rate` tokens per second. */
export function playDelayMs(rate) {
  const r = Number(rate);
  return Math.round(1000 / (Number.isFinite(r) && r > 0 ? Math.min(100, r) : GEN_DEFAULTS.rate));
}

/** What the server says a run in flight is doing (/api/prompt/status "progress"), for the status line. */
export function progressText(progress) {
  if (!progress || typeof progress !== 'object') return '';
  if (progress.phase === 'load') return ' · loading the model';
  if (progress.phase === 'generate') return ` · generating: ${progress.generated} of ${progress.max_new_tokens} tokens`;
  if (progress.phase === 'trace') return progress.generated > 0 ? ` · ${progress.generated} tokens generated, tracing prompt + output` : ' · tracing the prompt';
  return '';
}

// Attention-matrix colours that are not weights. "future" is a neutral grey, clearly apart from the weight ramp's
// dark-blue floor, so a masked cell is never read as "weight 0".
export const MATRIX_RGB = { future: [34, 38, 48], other: [61, 20, 64], visible: [30, 74, 110] };

/**
 * Max-pool a [T, T] attention matrix (row = reading token) to [n, n], n <= T. Per pooled cell: `w` is the largest
 * weight among its visible cells (-1 when it has none; 0 when `data` is null), `kind` is 0 if any cell is visible,
 * else 2 if any is hidden by a document boundary, else 1 (all future). With n == T this is the matrix itself.
 */
export function poolMatrix(tokens, data, T, n) {
  const w = new Float32Array(n * n).fill(-1), kind = new Uint8Array(n * n).fill(1);
  for (let i = 0; i < T; i++) {
    const row = Math.min(n - 1, Math.floor(i * n / T)) * n;
    for (let j = 0; j < T; j++) {
      const o = row + Math.min(n - 1, Math.floor(j * n / T));
      const why = blockReason(tokens, i, j);
      if (!why) {
        kind[o] = 0;
        const v = data ? data[i * T + j] : 0;
        if (v > w[o]) w[o] = v;
      } else if (why === 'other document' && kind[o] === 1) kind[o] = 2;
    }
  }
  return { w, kind };
}

export const SAMPLE_PROMPTS = {
  function: 'def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\nprint(',
  twoFiles: (sep) => `def area(w, h):\n    return w * h\n${sep}def perimeter(w, h):\n    return 2 * (w + `,
};

export function timingText(meta) {
  const t = meta.timing;
  const load = t.load_s > 0 ? `, model load ${t.load_s.toFixed(1)} s` : ', model already in memory';
  const O = outputLen(meta);
  if (O > 0) {
    const rate = Number.isFinite(t.tokens_per_s) ? ` (${t.tokens_per_s >= 10 ? t.tokens_per_s.toFixed(0) : t.tokens_per_s.toFixed(1)} tokens/s)` : '';
    const slow = slowPathText(meta);
    return `${promptLen(meta)} prompt + ${O} output tokens · generate ${t.generate_s.toFixed(2)} s${rate}${slow ? ` · ${slow}` : ''} · forward ${t.forward_s.toFixed(2)} s · lens ${t.lens_s.toFixed(2)} s · total ${t.total_s.toFixed(1)} s${load} · ${t.device}, ${t.threads} threads, ${t.precision}`;
  }
  return `${meta.n_tokens} tokens · forward ${t.forward_s.toFixed(2)} s · lens ${t.lens_s.toFixed(2)} s · total ${t.total_s.toFixed(1)} s${load} · ${t.device}, ${t.threads} threads, ${t.precision}`;
}

/** Structural check of a run's metadata before anything is drawn from it. Returns '' or what is wrong. */
export function validateRun(meta, arch) {
  if (!meta || typeof meta !== 'object' || typeof meta.run_id !== 'string') return 'no run id';
  if (!Array.isArray(meta.tokens) || meta.tokens.length !== meta.n_tokens || meta.n_tokens < 1) return 'token list does not match n_tokens';
  if (meta.prompt_len !== undefined || meta.output_len !== undefined) {
    const P = meta.prompt_len, O = meta.output_len;
    if (!Number.isInteger(P) || !Number.isInteger(O) || P < 1 || O < 0 || P + O !== meta.n_tokens) return 'prompt and output lengths do not add up to n_tokens';
    for (let i = P; i < meta.n_tokens; i++) {
      const g = meta.tokens[i].gen;
      if (!g || g.from_pos !== i - 1 || !Array.isArray(g.top)) return `output token ${i} does not say which step chose it`;
    }
  }
  const s = meta.shapes || {};
  if (s.layers !== arch.layers || s.intermediate !== arch.intermediate || s.q_heads !== arch.qHeads) {
    return `this checkpoint is ${s.layers} layers × ${s.q_heads} heads × ${s.intermediate} neurons; the tower draws ${arch.layers} × ${arch.qHeads} × ${arch.intermediate}`;
  }
  if (s.streams !== arch.layers + 1) return 'logit lens stream count does not match the layers';
  return '';
}

// ---- compare checkpoints ------------------------------------------------------------------------------
// The same prompt and one scoring rule on every saved checkpoint, in training order (/api/prompt/compare). The
// server measures; everything here only words and orders what it sent. Wording rule: "first observed pass", never
// "learned at": a comparison sees the saved checkpoints and nothing between them.

export const CMP_LIMITS = { maxNew: 64, maxAccept: 16, maxAnswerChars: 512, maxWildcardChars: 200 };
export const CMP_DEFAULTS = { mode: 'probe', target: '', rule: 'contains', answer: '', max_new_tokens: 32 };
export const CMP_RULES = [['contains', 'contains any of'], ['exact', 'exact match (trimmed)'], ['wildcard', 'wildcard pattern (* and ?)']];
/** Shown wherever a scoring rule is chosen: generated code is compared as text and never run. */
export const CMP_NO_CODE = 'Scoring by running the generated code against tests is not supported yet: this machine has no sandbox, so generated code is never executed. Answers are compared as text only.';

/** Training tokens for a table cell: 4.28B, 12.5M, 340k. */
export function fmtTokens(n) {
  if (!Number.isFinite(n)) return 'unknown';
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}k`;
  return String(n);
}

/** State of one result: 'pass' | 'fail' (a verdict), or 'error' | 'running' | 'skipped' | 'pending' (none). */
export function cmpVerdict(r) {
  if (!r) return 'pending';
  if (r.state === 'done') return r.pass === true ? 'pass' : r.pass === false ? 'fail' : 'error';
  return r.state === 'error' || r.state === 'running' || r.state === 'skipped' ? r.state : 'pending';
}

/**
 * What the results (in training order) say about when the prompt starts to pass. Only a pass or a fail counts as
 * tested. first: index of the first pass, -1 without one. prev: index of the last tested fail before it, -1 when
 * nothing earlier failed. gap: checkpoints without a verdict between the two (or before the first pass when there
 * is no earlier fail). regressions: indices of the fails after the first pass.
 */
export function compareSummary(results) {
  const rs = Array.isArray(results) ? results : [];
  const v = rs.map(cmpVerdict);
  const passed = v.filter((x) => x === 'pass').length, failed = v.filter((x) => x === 'fail').length;
  const first = v.indexOf('pass');
  let prev = -1, gap = 0;
  for (let i = first - 1; i >= 0; i--) {
    if (v[i] === 'fail') { prev = i; break; }
    gap++;
  }
  const regressions = [];
  if (first >= 0) for (let i = first + 1; i < v.length; i++) if (v[i] === 'fail') regressions.push(i);
  return { total: rs.length, tested: passed + failed, passed, failed, untested: rs.length - passed - failed, first, prev, gap, regressions };
}

const cmpWhere = (r) => (Number.isFinite(r.global_tokens) ? `${fmtTokens(r.global_tokens)} tokens` : r.name);

/** The summary sentence above the results. `running`: the job has not finished, so it is worded as provisional. */
export function compareSummaryText(results, running = false) {
  const rs = Array.isArray(results) ? results : [];
  const s = compareSummary(rs);
  if (!s.tested) return running ? 'No checkpoint tested yet.' : 'No checkpoint was tested.';
  const untested = s.untested ? ` ${s.untested} of ${s.total} checkpoint${s.total === 1 ? '' : 's'} not tested${running ? ' yet' : ''}.` : '';
  if (s.first < 0) {
    return `${running ? 'So far: no' : 'No'} pass observed: ${s.tested === 1 ? 'the one tested checkpoint fails' : `all ${s.tested} tested checkpoints fail`}.${untested}`;
  }
  const a = rs[s.first];
  let text;
  if (s.prev >= 0) {
    const b = rs[s.prev];
    const both = Number.isFinite(a.global_tokens) && Number.isFinite(b.global_tokens);
    text = both
      ? `First observed pass between ${fmtTokens(b.global_tokens)} and ${fmtTokens(a.global_tokens)} tokens (fails at ${b.name}, passes at ${a.name}).`
      : `First observed pass between checkpoints ${b.name} and ${a.name} (token counts unknown).`;
    if (s.gap) text += ` ${s.gap} checkpoint${s.gap === 1 ? '' : 's'} between them ${s.gap === 1 ? 'has' : 'have'} no verdict, so the first pass may be earlier.`;
  } else {
    text = `First observed pass at ${cmpWhere(a)} (${a.name}), the earliest tested checkpoint: no earlier fail was observed.`;
    if (s.gap) text += ` ${s.gap} earlier checkpoint${s.gap === 1 ? '' : 's'} ${s.gap === 1 ? 'has' : 'have'} no verdict.`;
  }
  if (s.regressions.length) {
    text += ` Later regression${s.regressions.length === 1 ? '' : 's'}: fails again at ${s.regressions.map((i) => cmpWhere(rs[i])).join(', ')}.`;
  }
  return `${running ? 'So far: ' : ''}${text} Resolution is limited to the saved checkpoints.${untested}`;
}

/**
 * Timeline markers, one per compared checkpoint: { id (snapshot id), name, tokens, state: 'pass' | 'fail' |
 * 'untested', first, prev, regression }. Later regressions stay marked; nothing is hidden once a pass is seen.
 */
export function compareMarks(results) {
  const rs = Array.isArray(results) ? results : [];
  const s = compareSummary(rs);
  return rs.map((r, i) => {
    const v = cmpVerdict(r);
    return {
      id: r.snapshot_id, name: r.name, tokens: Number.isFinite(r.global_tokens) ? r.global_tokens : null,
      state: v === 'pass' || v === 'fail' ? v : 'untested',
      first: i === s.first, prev: i === s.prev, regression: s.regressions.includes(i),
    };
  });
}
export function marksKey(marks) {
  return (marks || []).map((m) => `${m.id}:${m.tokens}:${m.state}:${+m.first}${+m.prev}${+m.regression}`).join('|');
}

/**
 * Where the probe target first leads in the logit lens, and whether it keeps the lead to the output. A stream whose
 * lens was not finite is never a lead (the server gives it no rank); when there are any, the text says so, because
 * "never" or a late lead may then only mean that the lens could not be read there.
 */
export function leadText(probe) {
  if (!probe) return '';
  const first = probe.first_lead_stream, stable = probe.stable_lead_stream;
  const bad = Array.isArray(probe.nonfinite_streams) ? probe.nonfinite_streams : [];
  const unread = bad.length ? ` (lens not finite at ${bad.length > 3 ? `${bad.length} streams` : bad.map(streamLabel).join(', ')})` : '';
  if (first == null) return `never${unread}`;
  if (stable == null) return `${streamLabel(first)}, lost by the output${unread}`;
  return (stable === first ? streamLabel(first) : `${streamLabel(first)}, kept from ${streamLabel(stable)}`) + unread;
}

const cmpShown = (text) => String(text ?? '').replace(/\r/g, '␍').replace(/\n/g, '⏎').replace(/\t/g, '⇥');

/**
 * One row of the results table, as text: nothing here is HTML. `summary` is compareSummary of all results.
 * Everything a reader needs is in fields that are shown as text: `detail` (the numbers, the answer, or the whole
 * error), `notes` (what qualifies the verdict: a tie, a target scored on its first token only, a lens that rounds
 * differently; a prompt over the token window is an error of the checkpoint, never a cut) and `sub` (how the answer ended, timings, cache). `full` is extra precision for a
 * tooltip (ids, unrounded probabilities) and repeats nothing that is needed to read the row.
 */
export function compareRow(r, i, summary) {
  const verdict = cmpVerdict(r);
  const word = { pass: 'PASS', fail: 'FAIL', error: 'no verdict', running: 'running…', skipped: 'not run', pending: 'waiting' }[verdict];
  let detail = '', full = '', lead = '';
  const notes = [], sub = [];
  if (r.probe) {
    const p = r.probe, c = p.competitor || {};
    const tied = p.rank === 0 && p.ties > 0;
    detail = `rank ${p.rank + 1}${tied ? ' (tied)' : ''} · p ${fmtP(p.p)} · ${p.rank === 0 ? 'next' : 'top'} “${clip(chipText(c.text), 10)}” ${fmtP(c.p)}`;
    full = `target “${chipText(p.target.text)}” (id ${p.target.id}): rank ${p.rank + 1}, probability ${fmtProb(p.p)}; strongest competitor “${chipText(c.text)}” (id ${c.id}) at ${fmtProb(c.p)}`;
    if (tied) notes.push(`Tied for first with ${p.ties} other token${p.ties === 1 ? '' : 's'} at exactly this probability: a pass by the rule (nothing is more likely), not a clear lead.`);
    if (p.target.first_token_only) notes.push(`The typed target is ${p.target.n_tokens} tokens here: only its first, “${chipText(p.target.text)}”, is scored.`);
    if (p.lens_matches_output === false) notes.push('The logit lens of the last layer and the model output disagree on the rank (rounding).');
    lead = leadText(p);
  } else if (r.generated) {
    const g = r.generated;
    detail = g.n_tokens ? `“${clip(cmpShown(g.text), 30)}”` : '(no output)';
    full = g.text;
    sub.push(`${g.n_tokens} token${g.n_tokens === 1 ? '' : 's'}, stopped by ${g.stop_reason || 'nothing'}${g.matched != null ? `, matched “${clip(cmpShown(g.matched), 24)}”` : ''}`);
    lead = '—';
  } else if (r.error) {
    detail = r.error;                      // whole: the reason a checkpoint has no verdict is not left to a tooltip
  }
  const tag = i === summary.first ? 'first observed pass' : i === summary.prev ? 'last fail before it' : summary.regressions.includes(i) ? 'regression' : '';
  const t = r.timing;
  const timing = t ? `${t.total_s.toFixed(1)} s (load ${t.load_s.toFixed(1)} s${Number.isFinite(t.generate_s) ? `, generate ${t.generate_s.toFixed(2)} s` : ''}${Number.isFinite(t.forward_s) ? `, forward ${t.forward_s.toFixed(2)} s` : ''})${r.cached ? ', from the cache' : ''}` : '';
  if (timing) sub.push(timing);
  return { name: r.name, tokens: fmtTokens(r.global_tokens), verdict, word, detail, full, lead, tag, timing, notes, sub: sub.join(' · '), cached: !!r.cached };
}

/**
 * The announced line of a comparison: it changes only when a checkpoint finishes or the state changes (started,
 * cancel asked for, done, cancelled, failed), because it sits in a live region that a screen reader reads out on
 * every change. Whatever ticks (the phase, the token counter, the seconds) is compareTickText, which is not.
 */
export function compareProgressText(job) {
  if (!job) return '';
  const n = `${job.finished} of ${job.total} checkpoints`;
  if (job.state === 'running') return `Comparing: ${n} done${job.cancel_requested ? ' · cancelling after this step' : ''}`;
  const secs = Number.isFinite(job.elapsed_s) ? ` · ${job.elapsed_s.toFixed(0)} s` : '';
  const cached = job.cached ? `, ${job.cached === job.total ? 'all' : job.cached} from the cache` : '';
  if (job.state === 'cancelled') return `Cancelled: ${n} done${secs}. Finished results are kept.`;
  if (job.state === 'error') return `The comparison failed: ${job.error || 'unknown error'} (${n} done).`;
  return `Compared ${n}${cached}${secs}.`;
}

/** What a running comparison is doing right now and for how long. Rewritten on every read; never announced. */
export function compareTickText(job) {
  if (!job || job.state !== 'running') return '';
  const parts = [];
  const c = job.current;
  if (c) {
    const what = c.phase === 'load' ? 'loading the model' : c.phase === 'generate' ? `generating ${c.generated} of ${c.max_new_tokens} tokens` : c.phase === 'probe' ? 'probing' : c.phase === 'score' ? 'scoring' : 'tokenising';
    parts.push(`${c.name}: ${what}`);
  }
  if (Number.isFinite(job.elapsed_s)) parts.push(`${job.elapsed_s.toFixed(0)} s`);
  return parts.join(' · ');
}

/** Reads of a running comparison that may go unanswered in a row before the page stops following it. */
export const CMP_POLL_GIVE_UP = 5;
/** Poll ticks (1 s each) to let pass after the n-th failed read in a row: the next read comes 2, 4, 8, 16 s later. */
export function comparePollWait(fails) {
  return 2 ** Math.max(1, Math.min(6, fails)) - 1;
}

/** Form values from anything: every field in range or its default. */
export function normalizeCompare(raw) {
  const r = raw && typeof raw === 'object' ? raw : {};
  const out = { ...CMP_DEFAULTS };
  if (r.mode === 'probe' || r.mode === 'generate') out.mode = r.mode;
  if (typeof r.target === 'string') out.target = r.target.slice(0, CMP_LIMITS.maxAnswerChars);
  if (CMP_RULES.some((x) => x[0] === r.rule)) out.rule = r.rule;
  if (typeof r.answer === 'string') out.answer = r.answer;
  const n = typeof r.max_new_tokens === 'number' ? r.max_new_tokens : Number(String(r.max_new_tokens ?? '').trim() || NaN);
  if (Number.isFinite(n)) out.max_new_tokens = Math.max(1, Math.min(CMP_LIMITS.maxNew, Math.round(n)));
  return out;
}

/**
 * The body of POST /api/prompt/compare, or what is missing. form: normalizeCompare fields. ctx: { text: the
 * prompt box, sel: a token chosen in a run ({ pos, id, prefix_ids, text }) or null, subset: checkpoint names or
 * null for all, all: every checkpoint name }. Returns { body } or { error }.
 */
export function compareRequest(form, ctx) {
  const f = normalizeCompare(form);
  const c = ctx || {};
  const body = { mode: f.mode };
  if (f.mode === 'probe') {
    if (c.sel) {
      if (!(c.sel.pos >= 1) || !Array.isArray(c.sel.prefix_ids) || c.sel.prefix_ids.length !== c.sel.pos) return { error: 'The first token has no prefix: choose a later token.' };
      Object.assign(body, { prefix_ids: c.sel.prefix_ids, target_id: c.sel.id, source_pos: c.sel.pos });
      if (c.sel.text) body.source_text = c.sel.text;
    } else {
      if (!c.text) return { error: 'Type a prompt first: it is the prefix of the probe.' };
      if (!f.target.trim()) return { error: 'Type the target continuation, or select a token of a run and press “Use selected token”.' };
      Object.assign(body, { text: c.text, target: f.target });
    }
  } else {
    if (!c.text) return { error: 'Type a prompt first.' };
    Object.assign(body, { text: c.text, rule: f.rule, max_new_tokens: f.max_new_tokens });
    if (f.rule === 'exact') {
      if (!f.answer.trim()) return { error: 'Type the expected answer.' };
      if (f.answer.length > CMP_LIMITS.maxAnswerChars) return { error: `The expected answer is longer than ${CMP_LIMITS.maxAnswerChars} characters.` };
      body.expected = f.answer;
    } else if (f.rule === 'contains') {
      const accept = f.answer.split('\n').map((s) => s.replace(/\r$/, '')).filter((s) => s.trim() !== '');
      if (!accept.length) return { error: 'Type at least one accepted string (one per line).' };
      if (accept.length > CMP_LIMITS.maxAccept) return { error: `At most ${CMP_LIMITS.maxAccept} accepted strings.` };
      if (accept.some((s) => s.length > CMP_LIMITS.maxAnswerChars)) return { error: `An accepted string is longer than ${CMP_LIMITS.maxAnswerChars} characters.` };
      body.accept = accept;
    } else {
      if (!f.answer) return { error: 'Type the wildcard pattern.' };
      if (f.answer.length > CMP_LIMITS.maxWildcardChars) return { error: `The pattern is longer than ${CMP_LIMITS.maxWildcardChars} characters.` };
      body.pattern = f.answer;
    }
  }
  if (Array.isArray(c.subset)) {
    const all = Array.isArray(c.all) ? c.all : [];
    const chosen = all.filter((n) => c.subset.includes(n));
    if (!chosen.length) return { error: 'Choose at least one checkpoint.' };
    if (chosen.length < all.length) body.checkpoints = chosen;
  }
  return { body };
}

/**
 * What clicking a result does: the normal prompt run that shows that checkpoint on the tower with the same prompt.
 * Returns { text, gen (generation fields of the run), lens, pick(meta) -> the token to select, note(meta) -> a
 * caveat for the status line or '' } or { error }.
 * A generated answer is re-run greedy with the comparison's cap and its first output token is selected; a probe
 * runs the prefix alone and selects the token whose output predicts the target, in the logit lens.
 */
export function compareOpenPlan(spec) {
  if (!spec) return { error: 'No comparison to open.' };
  if (spec.mode === 'generate') {
    return {
      text: spec.text, gen: { max_new_tokens: spec.max_new_tokens, temperature: 0 }, lens: null, note: () => '',
      pick: (meta) => (outputLen(meta) > 0 ? promptLen(meta) : meta.n_tokens - 1),
    };
  }
  const gen = { max_new_tokens: 0, temperature: 0 };
  if (typeof spec.text === 'string') {
    return { text: spec.text, gen, lens: 'lens', note: () => '', pick: (meta) => promptLen(meta) - 1 };
  }
  if (typeof spec.source_text !== 'string' || !spec.source_text) {
    return { error: 'This probe was started from token ids and its prompt text was not kept: run the prompt yourself on that checkpoint.' };
  }
  const at = Number.isInteger(spec.source_pos) ? spec.source_pos - 1 : -1;
  return {
    text: spec.source_text, gen, lens: 'lens',
    // The probed prefix can reach into the output another checkpoint generated; this run has the prompt only.
    pick: (meta) => (at >= 0 && at < promptLen(meta) ? at : promptLen(meta) - 1),
    note: (meta) => (at >= 0 && at < promptLen(meta) ? '' : 'The probed prefix included generated tokens, which this run does not reproduce: the last prompt token is selected instead.'),
  };
}

// =====================================================================================================
// Page (runs only when index.html has published its host hook)
// =====================================================================================================
const CSS = `
  body.pm-on #right-dock { visibility: hidden; pointer-events: none; }      /* not display:none: its charts size themselves from layout */
  body.pm-on .pm-weights-only { display: none; }
  #pm-panel { position: fixed; top: 68px; right: 12px; bottom: 112px; width: 388px; z-index: 16; display: none; flex-direction: column; overflow: hidden; color-scheme: dark; }
  body.pm-on #pm-panel { display: flex; }
  #pm-panel .dock-head { color: var(--gold); gap: 8px; }
  #pm-panel .dock-head > span { min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  #pm-panel .dock-head > button { flex: none; white-space: nowrap; }
  #pm-panel .dock-body { gap: 10px; }
  #pm-panel .dock-body > * { flex: none; }
  #pm-exit, #pm-exit2 { border-color: rgba(255, 107, 127, 0.6); color: #ffb3bd; font-weight: 700; }
  #pm-exit:hover, #pm-exit2:hover { background: rgba(255, 107, 127, 0.2); color: #fff; }
  #pm-open.active { border-color: var(--gold); color: var(--gold); background: rgba(255, 198, 107, 0.14); }
  .pm-row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .pm-row label { font-size: 10px; color: var(--muted); }
  #pm-ckpt { flex: 1 1 100%; min-width: 0; background: rgba(14, 22, 44, 0.9); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 4px 6px; font-family: var(--mono); font-size: 10.5px; }
  #pm-text { width: 100%; height: 118px; resize: vertical; background: rgba(4, 8, 20, 0.9); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 8px; font-family: var(--mono); font-size: 11px; line-height: 1.4; user-select: text; tab-size: 4; white-space: pre; font-variant-ligatures: none; }
  #pm-text.collapsed:not(:focus) { height: 24px !important; padding-bottom: 0; overflow: hidden; resize: none; }      /* one line after a run; focus reopens it */
  #pm-hint { margin-top: -6px; }
  #pm-text.collapsed:not(:focus) + #pm-hint { display: none; }
  #pm-panel details > summary { font-size: 10px; color: var(--muted); cursor: pointer; line-height: 1.45; }
  #pm-panel details > summary:focus-visible { outline: 2px solid var(--cyan); outline-offset: 1px; }
  #pm-panel details > summary.pm-warn { color: var(--gold); }
  #pm-text:focus-visible, #pm-ckpt:focus-visible, .pm-tok:focus-visible, .pm-hd:focus-visible, .pm-seg button:focus-visible { outline: 2px solid var(--cyan); outline-offset: 1px; }
  #pm-run { border-color: var(--gold); color: var(--gold); font-weight: 700; padding: 5px 14px; }
  #pm-run[disabled] { opacity: 0.5; cursor: not-allowed; }
  #pm-run[aria-busy="true"] { cursor: progress; }
  #pm-status { font-family: var(--mono); font-size: 10px; color: var(--muted); line-height: 1.45; min-height: 14px; user-select: text; }
  #pm-status.err { color: var(--red); }
  .pm-note { font-size: 10px; color: var(--muted); line-height: 1.45; }
  .pm-note b { color: var(--text); font-weight: 600; }
  .pm-warn { color: var(--gold); }
  #pm-trunc { font-weight: 700; }
  #pm-trunc:empty { display: none; }
  .pm-seg { display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; gap: 4px; }
  .pm-seg button { background: rgba(14, 22, 44, 0.8); color: var(--muted); border: 1px solid var(--border); border-radius: 6px; padding: 4px 4px; font-size: 10px; cursor: pointer; }
  .pm-seg button[aria-pressed="true"] { border-color: var(--cyan); color: var(--cyan); background: rgba(79, 216, 255, 0.14); }
  .pm-seg button kbd { font-family: var(--mono); font-size: 9.5px; border: 1px solid var(--border); border-radius: 3px; padding: 0 3px; margin-right: 4px; }
  #pm-context { grid-template-columns: repeat(3, 1fr); margin: 4px 0; }
  #pm-effective { margin: 5px 0 7px; }
  #pm-effective summary { cursor: pointer; color: var(--muted); font-size: 10px; padding: 4px 0; }
  #pm-effective-text { margin: 4px 0; padding: 7px; max-height: 128px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; background: rgba(4, 8, 20, .7); border: 1px solid var(--border); border-radius: 6px; font: 10px var(--mono); user-select: text; }
  #pm-context button:focus-visible, #pm-effective summary:focus-visible, #pm-effective-text:focus-visible { outline: 2px solid var(--cyan); outline-offset: 2px; }
  #pm-tokens { position: sticky; top: -10px; z-index: 3; background: var(--panel-strong); padding: 6px 0 4px; margin: -6px 0 -4px; }
  #pm-strip { display: flex; flex-wrap: wrap; gap: 2px; row-gap: 3px; max-height: 112px; overflow-y: auto; padding: 5px; background: rgba(4, 8, 20, 0.7); border: 1px solid var(--border); border-radius: 8px; align-content: flex-start; scroll-snap-type: y mandatory; scroll-padding: 5px; }
  #pm-strip > * { scroll-snap-align: start; }      /* the strip always rests on a whole row: no half-clipped heading */
  #pm-strip[aria-busy="true"], #pm-detail[aria-busy="true"] { opacity: 0.4; pointer-events: none; }
  .pm-doc { flex-basis: 100%; font-family: var(--mono); font-size: 9.5px; color: var(--violet); letter-spacing: 0.04em; padding: 1px 1px 0; }
  .pm-doc:not(:first-child) { border-top: 1px dashed rgba(240, 107, 255, 0.6); margin-top: 3px; padding-top: 4px; }
  .pm-doc .pm-warn { font-weight: 700; }
  .pm-tok { font-family: var(--mono); font-size: 10.5px; line-height: 1.5; padding: 0 4px; min-width: 14px; border-radius: 8px; border: 1px solid rgba(120, 170, 255, 0.22); background: rgba(22, 32, 60, 0.9); color: var(--text); cursor: pointer; white-space: pre; max-width: 100%; overflow: hidden; text-overflow: ellipsis; font-variant-ligatures: none; }
  .pm-tok.sep { border-color: rgba(240, 107, 255, 0.7); color: var(--magenta); }
  .pm-tok.out { border: 1px dashed rgba(255, 198, 107, 0.75); background: rgba(58, 42, 14, 0.92); }      /* generated, not typed */
  .pm-out-div { flex-basis: 100%; font-family: var(--mono); font-size: 9.5px; color: var(--gold); letter-spacing: 0.04em; border-top: 1px dashed rgba(255, 198, 107, 0.6); margin-top: 3px; padding: 4px 1px 0; }
  .pm-stop { font-family: var(--mono); font-size: 9.5px; color: var(--gold); align-self: center; padding: 0 4px; white-space: nowrap; }
  .pm-gen input[type="number"] { width: 62px; background: rgba(14, 22, 44, 0.9); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 3px 5px; font-family: var(--mono); font-size: 10.5px; }
  .pm-gen input[type="number"][disabled] { opacity: 0.45; }
  .pm-gen input[type="range"] { flex: 1; min-width: 80px; accent-color: var(--gold); }
  .pm-gen input:focus-visible, #pm-play-rate:focus-visible, #pm-out-text:focus-visible, #pm-chosen button:focus-visible { outline: 2px solid var(--cyan); outline-offset: 1px; }
  #pm-gen-seed { width: 96px !important; }
  #pm-sampling .pm-row { margin: 5px 0 4px; }
  #pm-output, #pm-chosen { border: 1px dashed rgba(255, 198, 107, 0.45); border-radius: 8px; padding: 5px 8px; }
  #pm-chosen { display: flex; flex-direction: column; gap: 4px; }
  #pm-output > :not(summary) { margin-top: 5px; }
  #pm-output > summary { color: var(--gold); font-weight: 700; letter-spacing: 0.04em; }
  #pm-tokens .pm-seg { margin-top: 6px; }
  #pm-tokens > .pm-row { margin-bottom: 4px; min-height: 24px; }
  #pm-play-row { flex-wrap: nowrap; }      /* the lens tabs ride with the strip: both stay in view while the panel scrolls */
  .pm-sr { position: absolute; width: 1px; height: 1px; margin: -1px; padding: 0; overflow: hidden; clip-path: inset(50%); white-space: nowrap; border: 0; }
  #pm-out-text { margin: 0; max-height: 104px; overflow: auto; background: rgba(4, 8, 20, 0.9); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 7px; font-family: var(--mono); font-size: 11px; line-height: 1.4; white-space: pre-wrap; overflow-wrap: anywhere; user-select: text; tab-size: 4; font-variant-ligatures: none; }
  #pm-play-rate { background: rgba(14, 22, 44, 0.9); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 3px 4px; font-size: 10px; }
  #pm-play[aria-pressed="true"] { border-color: var(--gold); color: var(--gold); }
  #pm-play[disabled], #pm-out-copy[disabled] { opacity: 0.5; cursor: not-allowed; }
  #pm-chosen .alts { display: flex; flex-wrap: wrap; gap: 2px 3px; font-family: var(--mono); font-size: 10px; }
  #pm-chosen .chip { white-space: pre; color: var(--muted); max-width: 100%; overflow: hidden; text-overflow: ellipsis; background: rgba(120, 170, 255, 0.10); border-radius: 8px; padding: 0 5px; }
  #pm-chosen .chip.ans { color: var(--gold); font-weight: 700; box-shadow: inset 0 0 0 1px rgba(255, 198, 107, 0.7); }
  #pm-chosen .chip small { font-size: 9.5px; }
  .pm-tok[aria-pressed="true"] { outline: 2px solid var(--gold); outline-offset: 0; color: #fff; }
  .pm-tok.blocked, .pm-hatch-doc { background: repeating-linear-gradient(135deg, rgba(240, 107, 255, 0.24) 0 3px, rgba(8, 12, 26, 0.9) 3px 6px); }
  .pm-tok.future, .pm-hatch-future { background: repeating-linear-gradient(135deg, rgba(150, 160, 185, 0.26) 0 3px, rgba(8, 12, 26, 0.9) 3px 6px); }
  .pm-tok.blocked { color: var(--muted); border-color: rgba(240, 107, 255, 0.35); }
  .pm-tok.future { color: var(--muted); }
  #pm-heads { display: grid; grid-template-columns: 24px repeat(4, 1fr); gap: 2px 7px; align-items: center; }
  #pm-heads .lab { font-family: var(--mono); font-size: 9.5px; color: var(--muted); text-align: right; }
  #pm-heads .grp { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1px; }
  .pm-hd { height: 12px; border: 0; border-radius: 2px; padding: 0; cursor: pointer; background: #2a3044; }
  .pm-hd.none { background: transparent; box-shadow: inset 0 0 0 1px var(--faint); }        /* not a measurement: hollow, not grey */
  .pm-hd[aria-pressed="true"] { outline: 2px solid #fff; outline-offset: 0; position: relative; z-index: 1; }
  #pm-matrix-wrap { position: relative; margin-left: 7px; }
  #pm-matrix { width: 100%; aspect-ratio: 1; image-rendering: pixelated; border: 1px solid var(--border); border-radius: 6px; background: #05070f; cursor: crosshair; display: block; }
  #pm-matrix-tick { position: absolute; left: -7px; width: 6px; height: 3px; margin-top: -1px; background: var(--gold); border-radius: 1px; pointer-events: none; }
  .pm-key { display: flex; flex-wrap: wrap; gap: 3px 10px; font-size: 9.5px; color: var(--muted); align-items: center; }
  .pm-key i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }
  .pm-key i.wide { width: 60px; }

  .pm-rf { border-top: 1px solid var(--border); padding-top: 9px; }
  .pm-rf summary { cursor: pointer; font-size: 12px; color: var(--text); font-weight: 600; padding: 5px 0 8px; }
  .pm-rf-badge { font: 9px var(--mono); color: var(--muted); font-weight: 400; margin-left: 5px; }
  .pm-rf-output { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 5px; }
  .pm-rf-metric { display: grid; gap: 4px; padding: 8px; border: 1px solid var(--border); border-radius: 5px; font-size: 9px; color: var(--muted); }
  .pm-rf-metric strong { font: 13px var(--mono); color: var(--text); }
  .pm-rf-columns, .pm-rf-layer { display: grid; grid-template-columns: 28px minmax(0, 1fr) minmax(0, 1fr) 48px; column-gap: 8px; align-items: center; }
  .pm-rf-columns { padding: 7px 5px 4px; font: 8px var(--mono); color: var(--muted); }
  .pm-rf-columns > :last-child { text-align: right; }
  .pm-rf-attn-key { color: var(--cyan); } .pm-rf-mlp-key { color: var(--gold); }
  .pm-rf-layer { width: 100%; border: 0; border-bottom: 1px solid rgba(120,175,255,.10); border-radius: 3px; padding: 5px; background: transparent; color: var(--text); cursor: pointer; text-align: left; font: 9px var(--mono); }
  .pm-rf-layer:hover, .pm-rf-layer[aria-pressed="true"] { background: rgba(79,216,255,.07); }
  .pm-rf-layer[aria-pressed="true"] .pm-rf-layer-id { color: var(--cyan); }
  .pm-rf summary:focus-visible, .pm-rf-layer:focus-visible { outline: 2px solid var(--cyan); outline-offset: 2px; }
  .pm-rf-write { display: grid; gap: 3px; min-width: 0; }
  .pm-rf-value { font-variant-numeric: tabular-nums; }
  .pm-rf-track { height: 4px; width: 100%; background: rgba(120,175,255,.12); overflow: hidden; border-radius: 1px; }
  .pm-rf-track i { display: block; height: 100%; background: var(--cyan); }
  .pm-rf-track.missing { background: transparent; border-bottom: 1px dashed var(--faint); }
  .pm-rf-write.mlp .pm-rf-track i { background: var(--gold); }
  .pm-rf-cos { color: var(--muted); text-align: right; font-size: 8px; }
  .pm-rf-norm { grid-column: 2 / -1; font-size: 8px; color: var(--muted); padding-top: 4px; overflow-wrap: anywhere; }
  .pm-rf p { margin: 6px 0; }
  @media (max-width: 420px) { .pm-rf-badge { display: block; margin: 4px 0 0; } .pm-rf-columns, .pm-rf-layer { column-gap: 5px; grid-template-columns: 24px minmax(0,1fr) minmax(0,1fr) 44px; } }
  #pm-lens-table { display: grid; grid-template-columns: 30px 1fr; gap: 2px 6px; font-family: var(--mono); font-size: 10px; }
  #pm-lens-table .lab { color: var(--muted); text-align: right; padding-top: 2px; }
  #pm-lens-table .row { display: flex; flex-wrap: wrap; gap: 2px 3px; padding: 1px 3px; border-radius: 4px; border: 1px solid transparent; min-width: 0; }
  #pm-lens-table .row.first { border-color: var(--gold); background: rgba(255, 198, 107, 0.10); }
  #pm-lens-table .chip { white-space: pre; color: var(--muted); max-width: 100%; overflow: hidden; text-overflow: ellipsis; background: rgba(120, 170, 255, 0.10); border-radius: 8px; padding: 0 5px; }
  #pm-lens-table .chip.top { color: var(--text); font-weight: 700; }
  #pm-lens-table .chip.ans { color: var(--gold); }
  #pm-lens-table .chip small { font-size: 9.5px; }
  #pm-lens-table .mark { color: var(--gold); font-size: 9.5px; flex-basis: 100%; }
  #pm-top-neurons { display: grid; grid-template-columns: auto auto 1fr; gap: 1px 10px; font-family: var(--mono); font-size: 10px; }
  #pm-top-neurons button { all: unset; cursor: pointer; color: var(--cyan); }
  #pm-top-neurons button:focus-visible { outline: 2px solid var(--cyan); }
  #pm-share { display: grid; grid-template-columns: 24px 1fr 42px; gap: 1px 6px; font-family: var(--mono); font-size: 9.5px; color: var(--muted); align-items: center; }
  #pm-share .bar { height: 5px; border-radius: 2px; background: rgba(120, 170, 255, 0.12); overflow: hidden; }
  #pm-share .bar i { display: block; height: 100%; background: var(--gold); }
  #pm-compare { padding: 5px 9px; }
  #pm-compare[aria-expanded="true"] { border-color: var(--cyan); color: var(--cyan); }
  #pm-cmp { border: 1px solid var(--border); border-radius: 8px; padding: 5px 8px; }
  #pm-cmp > summary { color: var(--cyan); font-weight: 700; letter-spacing: 0.04em; }
  #pm-cmp > :not(summary) { margin-top: 6px; }
  #pm-cmp input[type="text"], #pm-cmp input[type="number"], #pm-cmp textarea, #pm-cmp select { background: rgba(14, 22, 44, 0.9); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 3px 6px; font-family: var(--mono); font-size: 10.5px; }
  #pm-cmp input:focus-visible, #pm-cmp textarea:focus-visible, #pm-cmp select:focus-visible, #pm-cmp-table button:focus-visible, #pm-cmp-pair pre:focus-visible { outline: 2px solid var(--cyan); outline-offset: 1px; }
  #pm-cmp input[disabled], #pm-cmp-start[disabled], #pm-cmp-cancel[disabled] { opacity: 0.5; cursor: not-allowed; }
  #pm-cmp-target { flex: 1; min-width: 80px; white-space: pre; }
  #pm-cmp-answer { width: 100%; height: 44px; resize: vertical; white-space: pre; user-select: text; font-variant-ligatures: none; }
  #pm-cmp-n { width: 54px; }
  #pm-cmp-gen > *, #pm-cmp-probe > * { margin-bottom: 4px; }
  #pm-cmp-ckpts { display: flex; flex-direction: column; gap: 2px; max-height: 92px; overflow-y: auto; margin-top: 4px; }
  #pm-cmp-ckpts label { display: flex; gap: 6px; align-items: center; color: var(--text); font-family: var(--mono); font-size: 10px; }
  #pm-cmp-start { border-color: var(--cyan); color: var(--cyan); font-weight: 700; }
  #pm-cmp-progress { font-family: var(--mono); font-size: 10px; color: var(--muted); line-height: 1.45; min-height: 14px; user-select: text; }
  #pm-cmp-progress.err { color: var(--red); }
  #pm-cmp-tick:empty { display: none; }
  #pm-cmp-tick { font-family: var(--mono); font-size: 10px; color: var(--muted); line-height: 1.45; user-select: text; }
  #pm-cmp-retry { align-self: flex-start; }
  #pm-cmp-summary { font-size: 10.5px; color: var(--text); line-height: 1.45; user-select: text; }
  #pm-cmp-summary:empty, #pm-cmp-ruletext:empty { display: none; }
  #pm-cmp-table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 10px; }
  #pm-cmp-table th { text-align: left; color: var(--muted); font-weight: 500; padding: 1px 5px 2px 0; border-bottom: 1px solid var(--border); }
  #pm-cmp-table td { padding: 2px 5px 2px 0; vertical-align: top; border-bottom: 1px solid rgba(120, 170, 255, 0.08); overflow-wrap: anywhere; white-space: pre-wrap; }
  #pm-cmp-table tr.first td { background: rgba(95, 240, 180, 0.08); }
  #pm-cmp-table button { all: unset; cursor: pointer; color: var(--cyan); text-decoration: underline dotted; }
  .pm-v { font-weight: 700; white-space: nowrap; }
  .pm-v.pass { color: var(--green); }
  .pm-v.fail { color: var(--red); }
  .pm-v.none { color: var(--muted); font-weight: 500; }
  .pm-cmp-tag { display: block; font-size: 9.5px; color: var(--gold); }
  .pm-cmp-note { display: block; color: var(--gold); line-height: 1.35; margin-top: 1px; }
  .pm-cmp-sub { display: block; color: var(--muted); font-size: 9.5px; line-height: 1.35; margin-top: 1px; }
  #pm-cmp-table td.err .pm-cmp-main { color: var(--red); }
  #pm-cmp-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  #pm-cmp-pair .cap { font-size: 9.5px; color: var(--muted); margin-bottom: 2px; line-height: 1.35; }
  #pm-cmp-pair pre { margin: 0; max-height: 124px; overflow: auto; background: rgba(4, 8, 20, 0.9); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 4px 6px; font-family: var(--mono); font-size: 10.5px; line-height: 1.4; white-space: pre-wrap; overflow-wrap: anywhere; user-select: text; font-variant-ligatures: none; }
  @media (max-width: 1180px) { #pm-panel { width: 320px; } }
  /* a short window (1366 x 768 and the like): tighter rows and a 3-row strip, so the detail pane starts above the fold */
  @media (max-height: 800px) { #pm-panel .dock-body { gap: 6px; } #pm-strip { max-height: 70px; } #pm-out-text { max-height: 72px; } }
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

/**
 * Builds prompt mode on the page. Ownership: everything created here (DOM, the activation Points, the lens sprites)
 * belongs to this closure; the host's objects are only read, except for the documented switches (headColorHook,
 * neuronPoints.visible, the two anatomy checkboxes, the selection and the timeline), all of which Exit puts back.
 * Main thread only.
 */
export function boot(host) {
  const { THREE, scene, camera, neuronGeo, neuronPoints, neuronUniforms, layerY, consts } = host;
  const L = consts.NUM_LAYERS, I = consts.INTERMEDIATE, H = consts.NUM_Q, KV = consts.NUM_KV;
  const ARCH = { layers: L, intermediate: I, qHeads: H };

  const pm = {
    on: false,
    lens: 'acts',            // 'acts' | 'attn' | 'lens'
    scope: 'token',          // 'token' | 'peak' | 'mean' (activations only)
    status: null,            // /api/prompt/status, or null while the server does not answer
    meta: null,              // the run the server holds
    pos: 0,                  // the token whose data is on screen
    pending: null,           // a token being read: the chip highlight moves there at once, pos only when its data arrives
    scopeSeq: 0,
    errKind: '',             // what the red status line is about: 'read' | 'network' | 'stale' | 'other' | ''
    info: null,              // /api/prompt/token for pos
    attn: null,              // Float32Array [L, H, T] for pos
    acts: null,              // Float32Array [L * I] for (scope, pos)
    actsKey: '',
    headMatrix: null,        // { key, data: Float32Array [T, T] }
    busy: false,
    seq: 0,
    selKey: '',
    geoKey: '',
    savedTimeline: null,     // host.timeline.save() from before this module first moved the playhead
    entrySel: null,          // the page's selection when prompt mode was opened
    peakScale: 1,            // colour scale of the "Max over prompt" scope: 99.9th percentile of the per-neuron peaks
    labelCount: lensLabelCount(window.innerWidth),
    statusTimer: 0,
    gen: null,               // generation settings of the next run (output length, sampling, play rate); set below
    play: null,              // "Play output" in progress: { timer, i, done }; null when idle
    context: 'raw', runContext: '',
    runText: '',             // the prompt text of the run in pm.meta (the box may have been edited since)
  };
  // Compare checkpoints: the form, the token chosen as a probe target (null = the typed target), the checkpoint
  // subset (null = all), and the job as the server last reported it. The timer exists only while a job runs.
  // fails: reads of the job that went unanswered in a row; wait: poll ticks still to skip (back-off); lost: the page
  // gave up following a job the server stopped answering for. rows / pairKey: what the table shows, so that a read
  // with nothing new touches no element.
  const cmp = { form: normalizeCompare(null), sel: null, subset: null, job: null, timer: 0, polling: false, starting: false, marks: '',
    fails: 0, wait: 0, lost: false, rows: [], rowsJob: '', pairKey: '' };
  // A job the page no longer follows does not hold Run: the server refuses a run itself while a comparison is on.
  const cmpRunning = () => cmp.starting || (!cmp.lost && !!(cmp.job && cmp.job.state === 'running'));
  // Settings survive a reload. No storage (private mode, a sandboxed frame) means defaults and nothing kept.
  const storage = (() => { try { return window.localStorage || null; } catch (_) { return null; } })();
  pm.gen = loadGen(storage);

  document.head.append(el('style', { text: CSS }));

  // ---- 3-D: activation points (same positions as the weight field, colour and size from the activation) -----
  const initCount = (neuronGeo.attributes && neuronGeo.attributes.position) ? neuronGeo.attributes.position.count : L * I;
  const initAct = new THREE.BufferAttribute(new Float32Array(initCount), 1);
  initAct.setUsage(THREE.DynamicDrawUsage);
  neuronGeo.setAttribute('aAct', initAct);
  const getActAttr = () => (neuronGeo.attributes && neuronGeo.attributes.aAct) || initAct;
  const fx = (n) => Number(n).toFixed(4);      // the same literal format as index.html (checked by the drift test)
  const actUniforms = {
    uPx: neuronUniforms.uPx, uFogD: neuronUniforms.uFogD, uMorph: neuronUniforms.uMorph,
    uAlpha: neuronUniforms.uAlpha, uDensity: neuronUniforms.uDensity,
    uLMin: neuronUniforms.uLMin, uLMax: neuronUniforms.uLMax,
    uFocusLayer: neuronUniforms.uFocusLayer, uFocusDim: neuronUniforms.uFocusDim,
    uEnergyMin: neuronUniforms.uEnergyMin, uEnergyMax: neuronUniforms.uEnergyMax,
    uActScale: { value: 1.0 }, uSigned: { value: 1.0 }, uHasData: { value: 0.0 }, uLensDim: { value: 1.0 },
    uSizeK: { value: 1.0 }, uAlphaK: { value: 1.0 },
  };
  const actMat = new THREE.ShaderMaterial({
    uniforms: actUniforms,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    // The position block repeats the weight field's layout (index.html, neuron vertex shader) so that a neuron
    // sits where it does in the weight lenses; only the wobble animations are left out. The lines between the
    // two markers are compared with index.html by prompt_mode.test.mjs: change both or the test fails.
    vertexShader: /* glsl */ `
      attribute vec3 aMeta;
      attribute vec4 aDataA;
      attribute vec4 aDataB;
      attribute float aAct;
      uniform float uPx, uFogD, uMorph, uAlpha, uDensity, uLMin, uLMax, uFocusLayer, uFocusDim;
      uniform float uEnergyMin, uEnergyMax, uActScale, uSigned, uHasData, uLensDim, uSizeK, uAlphaK;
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

        // position-formula:begin
        float energy = mix(aDataA.x, aDataB.x, uMorph);
        float gcos   = mix(aDataA.y, aDataB.y, uMorph);
        float ang    = lerpAngle(aDataA.z, aDataB.z, uMorph);
        float eNorm = clamp((energy - uEnergyMin) / max(0.05, uEnergyMax - uEnergyMin), 0.0, 1.0);
        float h2 = fract(aMeta.y * 0.61803398875 + layer * 0.137);
        float rBase = ${fx(consts.MLP_R_MIN)} + ${fx(consts.MLP_R_MAX - consts.MLP_R_MIN)} * (0.05 + 0.75 * eNorm + 0.20 * aMeta.z);
        float aFinal = ang + (aMeta.z - 0.5) * 0.30 + layer * ${fx(consts.TWIST)};
        float y = ${fx(consts.LAYER_Y0)} + layer * ${fx(consts.LAYER_DY)} + clamp(gcos, -0.8, 0.8) * 0.95 + (h2 - 0.5) * 0.10;
        // position-formula:end

        float t = sqrt(clamp(abs(aAct) / max(uActScale, 1e-6), 0.0, 1.0)) * uHasData;
        if (h2 > uDensity && t < 0.45) return;          // the strongly active neurons are always drawn
        vec4 mvPos = modelViewMatrix * vec4(cos(aFinal) * rBase, y, sin(aFinal) * rBase, 1.0);
        gl_Position = projectionMatrix * mvPos;
        float dist = max(8.0, -mvPos.z);

        vec3 col = uSigned > 0.5 ? (aAct >= 0.0 ? rampPos(t) : rampNeg(t)) : rampMag(t);
        float focus = 1.0;
        if (uFocusLayer > -0.5) focus = abs(layer - uFocusLayer) < 0.5 ? 1.5 : uFocusDim;
        float fog = exp(-uFogD * uFogD * dist * dist);
        gl_PointSize = clamp((1.3 + 7.0 * pow(t, 1.5)) * uSizeK * uPx * (112.0 / dist), 1.0, 12.0 * uPx);
        vColor = col;
        vAlpha = clamp((0.04 + 1.1 * pow(t, 1.2)) * uAlphaK * uAlpha * uLensDim * focus * fog, 0.0, 0.95);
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
  // The page draws on demand (index.html, "Render on demand"): every change to what prompt mode shows in the
  // 3-D scene asks the page for a frame. Prompt mode has no frame loop of its own.
  const requestRender = () => { if (host.requestRender) host.requestRender(); };
  function syncNeuronVisibility() {
    const want = chkNeurons ? chkNeurons.checked : true;
    neuronPoints.visible = want && !pm.on;
    if (host.moeGroup) host.moeGroup.visible = want && !pm.on;
    actPoints.visible = want && pm.on;
    requestRender();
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
    // Entropy colours only in the lenses whose legend explains them; the Activations lens keeps the heads grey.
    const ent = (pm.info && pm.lens !== 'acts') ? pm.info.entropy_bits : null;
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
  const LABEL_H = 0.018, LABEL_R = 6.0;      // just right of the KV diamonds: the entries must fit beside the panel
  let lensSprites = [];           // index = stream

  function makeLensSprite(row) {
    const px = 40, font = `${px}px 'Cascadia Code', Consolas, monospace`;
    const segs = [{ text: `${row.label} `, color: '#8496b8', bold: true }];
    if (row.firstTop1) segs.push({ text: '◆ ', color: '#ffc66b', bold: true });
    const top = row.top.slice(0, pm.labelCount);
    top.forEach((t, k) => {
      const color = t.isAnswer ? '#ffc66b' : (k === 0 ? '#f2f6ff' : '#93a3c4');
      segs.push({ text: chipText(clip(t.text, 8)), color, bold: k === 0 });
      segs.push({ text: ` ${fmtPShort(t.p)}${k < top.length - 1 ? ' ' : ''}`, color: k === 0 ? color : '#8496b8', bold: false });
    });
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
    const tex = host.canvasTexture(cv);        // held as pixels: a lost graphics context does not blank the label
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
    requestRender();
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
    requestRender();
  }

  const _right = new THREE.Vector3(), _proj = new THREE.Vector3();
  const NO_SPRITES = [];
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
    // a row that would run into a caption of the scene (the embedding caption under the base, in flat or close
    // views) is put away: the panel's table has every row. The mask plate moves out of the rows' way by itself.
    const covers = host.labelCoversCaption;
    lensSprites.forEach((sp, i) => { sp.visible = show[i] && !(covers && covers(sp)); });
  }
  if (host.setLabelObstacles) host.setLabelObstacles(() => (lensGroup.visible ? lensSprites : NO_SPRITES));

  // Which weight snapshot the neuron positions come from right now, compared with the checkpoint that ran.
  function geometryKey() {
    const st = host.state, idx = st.index || [];
    if (!idx.length) return 'none';
    const t = Math.max(0, Math.min(idx.length - 1, st.scrubT));
    const frac = t - Math.floor(t);
    if (frac > 0.002 && frac < 0.998) return `between:${idx[Math.floor(t)].id}:${idx[Math.ceil(t)].id}`;
    return `at:${idx[Math.round(t)].id}`;
  }
  function updateGeometryNote() {
    pm.geoKey = geometryKey();
    if (!pm.meta) { geoEl.textContent = ''; return; }
    const want = pm.meta.checkpoint.snapshot_id;
    if (pm.geoKey === `at:${want}`) {
      geoEl.className = 'pm-note';
      geoEl.textContent = `Neuron positions: weight snapshot of this checkpoint (${want}).`
        + (pm.savedTimeline ? ' The timeline was moved to it; Exit puts the timeline back.' : '');
    } else {
      geoEl.className = 'pm-note pm-warn';
      geoEl.textContent = pm.geoKey.startsWith('between:')
        ? 'Neuron positions are being morphed between two weight snapshots; colours are still this run\'s activations.'
        : `Neuron positions come from the timeline's weight snapshot (${pm.geoKey.slice(3) || 'none'}), not from the checkpoint that ran (${want || 'no snapshot id'}). Colours are still this run's activations.`;
    }
  }

  // Called by the page once per frame it draws, before the scene is rendered (host.onFrame). Everything checked
  // here changes only together with something that makes the page draw: the camera, the selection, the timeline.
  function frame() {
    if (pm.on) {
      placeLensSprites();
      const sel = host.state.selected;
      const key = sel ? `${sel.kind}:${sel.layer}:${sel.head}` : '';
      if (key !== pm.selKey) { pm.selKey = key; onSelectionChanged(); }
      if (pm.meta && geometryKey() !== pm.geoKey) updateGeometryNote();
    }
  }

  // ---- DOM ------------------------------------------------------------------------------------------------
  const btnOpen = el('button', { class: 'btn', id: 'pm-open', 'aria-pressed': 'false', title: 'Prompt mode: run code through a checkpoint and see activations, attention and the logit lens', text: '▶ Prompt', onclick: () => setOn(!pm.on) });
  const modes = document.getElementById('nc-modes');
  const actions = document.querySelector('#topbar .top-actions');
  if (modes) {
    btnOpen.textContent = 'Prompt';
    btnOpen.onclick = () => {
      if (!pm.on) setOn(true);
      openCompare(false);
      txt.focus();
    };
    modes.insertBefore(btnOpen, document.getElementById('nc-compare'));
  } else if (actions) {
    const architecture = document.getElementById('btn-arch');
    if (architecture && architecture.parentNode === actions) actions.insertBefore(btnOpen, architecture.nextSibling);
    else actions.prepend(btnOpen);
  }

  const selCkpt = el('select', { id: 'pm-ckpt', 'aria-label': 'Checkpoint' });
  const txt = el('textarea', {
    id: 'pm-text', spellcheck: 'false', autocomplete: 'off', 'aria-label': 'Prompt. Tab indents. Press Escape then Tab to leave the box.',
    placeholder: 'Type a prompt here, then Run (Ctrl+Enter). Esc then Tab leaves the box.',
  });
  const contextNames = { raw: 'Raw', chat: 'Chat', code: 'Code' };
  const contextNote = el('div', { id: 'pm-context-note', class: 'pm-note' });
  const contextButtons = Object.entries(contextNames).map(([mode, label]) => el('button', {
    type: 'button', text: label, 'aria-pressed': mode === 'raw' ? 'true' : 'false',
    'aria-describedby': 'pm-context-note', onclick: () => setContext(mode),
  }));
  const contextRow = el('div', { id: 'pm-context', class: 'pm-seg', role: 'group', 'aria-label': 'Input context for next run or comparison' }, ...contextButtons);
  const effectiveText = el('pre', { id: 'pm-effective-text', tabindex: '0', 'aria-label': 'Exact effective input for next run or typed-prompt comparison' });
  const effectiveFold = el('details', { id: 'pm-effective' }, el('summary', { text: 'Preview model input' }), effectiveText);
  const runContext = el('div', { id: 'pm-run-context', class: 'pm-note' });
  function syncContext() {
    contextButtons.forEach((button, i) => button.setAttribute('aria-pressed', Object.keys(contextNames)[i] === pm.context ? 'true' : 'false'));
    contextNote.textContent = pm.context === 'raw'
      ? 'Raw sends your text unchanged. Chat and Code add cues.'
      : pm.context === 'chat'
        ? 'Adds User and Assistant labels. The base model may still write code.'
        : 'Opens a C# code block after your task. Use Raw to continue existing code.';
    effectiveText.textContent = contextualPrompt(txt.value, pm.context);
  }
  function setContext(mode) {
    pm.context = Object.hasOwn(contextNames, mode) ? mode : 'raw';
    syncContext();
  }
  const btnRun = el('button', { class: 'btn', id: 'pm-run', text: 'Run', title: 'Run the prompt on the CPU (Ctrl+Enter)', onclick: () => run() });
  const hintEl = el('div', { id: 'pm-hint', class: 'pm-note', text: 'Ctrl+Enter runs · Tab indents · Esc then Tab leaves the box' });
  const statusEl = el('div', { id: 'pm-status', role: 'status', 'aria-live': 'polite' });
  const truncEl = el('div', { id: 'pm-trunc', class: 'pm-note pm-warn', role: 'status' });
  const limitsEl = el('div', { class: 'pm-note' });
  const stripEl = el('div', { id: 'pm-strip', role: 'group', 'aria-label': 'Prompt and output tokens. Arrow keys move between tokens.' });
  // Generation settings of the next run: output length, and (folded) how tokens are picked.
  const genN = el('input', { id: 'pm-gen-n', type: 'range', min: '0', max: String(GEN_LIMITS.maxNew), step: '1', 'aria-label': `Output tokens to generate, 0 to ${GEN_LIMITS.maxNew}; 0 generates nothing` });
  const genNum = el('input', { id: 'pm-gen-n-num', type: 'number', min: '0', max: String(GEN_LIMITS.maxNew), step: '1', 'aria-label': 'Output tokens to generate' });
  const genT = el('input', { id: 'pm-gen-t', type: 'number', min: '0', max: String(GEN_LIMITS.maxTemperature), step: '0.05', title: '0 = greedy: always the most likely token' });
  const genP = el('input', { id: 'pm-gen-p', type: 'number', min: '0.01', max: '1', step: '0.01', title: 'Nucleus sampling: draw only from the most likely tokens whose probabilities add up to this' });
  const genSeed = el('input', { id: 'pm-gen-seed', type: 'number', min: '0', max: String(GEN_LIMITS.maxSeed), step: '1', placeholder: 'random', title: 'The same seed gives the same output. Empty: the server draws one and the run reports it' });
  const samplingSum = el('summary', {});
  const samplingNote = el('div', { class: 'pm-note' });
  const samplingFold = el('details', { id: 'pm-sampling', class: 'pm-gen' }, samplingSum,
    el('div', { class: 'pm-row' },
      el('label', { for: 'pm-gen-t', text: 'Temperature' }), genT,
      el('label', { for: 'pm-gen-p', text: 'Top-p' }), genP,
      el('label', { for: 'pm-gen-seed', text: 'Seed' }), genSeed),
    samplingNote);
  const genRow = el('div', { class: 'pm-row pm-gen' }, el('label', { for: 'pm-gen-n', text: 'Output tokens' }), genN, genNum);
  // The output of the run on show: its text, who produced it and how, and the finite Play.
  const outText = el('pre', { id: 'pm-out-text', tabindex: '0', 'aria-label': 'Generated output, as plain text' });
  const btnPlay = el('button', { class: 'btn', id: 'pm-play', style: 'padding:3px 10px;font-size:10px;', 'aria-pressed': 'false', text: '▶ Play output', title: 'Step through the output tokens once, then stop', onclick: () => { if (pm.play) stopPlay(); else playOutput(); } });
  const selRate = el('select', { id: 'pm-play-rate', 'aria-label': 'Play rate' });
  for (const r of GEN_LIMITS.rates) selRate.append(el('option', { value: String(r), text: `${r} token${r === 1 ? '' : 's'}/s` }));
  const btnCopy = el('button', { class: 'btn', id: 'pm-out-copy', style: 'padding:3px 10px;font-size:10px;', text: 'Copy', title: 'Copy the output text', onclick: () => copyOutput() });
  // What "output" means here is read once: it folds to its summary line; a failed check or the slow path opens it.
  const outNote = el('div', { id: 'pm-out-note', class: 'pm-note' });
  const outSum = el('summary', {});
  const outFold = el('details', { id: 'pm-out-about' }, outSum, outNote);
  // The box itself folds too, and stays as the user left it (localStorage). Who generated the text and why it
  // stopped is said once, on the strip's "output" line and at its end, not again here.
  const outHead = el('summary', { id: 'pm-out-head', text: 'Output' });
  const outBlock = el('details', { id: 'pm-output', style: 'display:none;' }, outHead, outText,
    el('div', { class: 'pm-row' }, btnCopy), outFold);
  outBlock.open = loadOutOpen(storage);
  outBlock.addEventListener('toggle', () => saveOutOpen(storage, !!outBlock.open));
  const playRow = el('div', { id: 'pm-play-row', class: 'pm-row', style: 'display:none;' }, btnPlay, selRate);      // lives in the sticky tokens head
  // Screen readers: the "chosen" box is rebuilt at every step, so it is not a live region. This one is, and it is
  // written only for a selection the user made and once when a play ends.
  const liveEl = el('div', { id: 'pm-live', class: 'pm-sr', role: 'status', 'aria-live': 'polite' });
  const chosenEl = el('div', { id: 'pm-chosen', style: 'display:none;' });
  const stripCap = el('div', { class: 'pm-note' });
  const hatchKey = el('div', { class: 'pm-key', style: 'display:none;' },
    el('span', {}, el('i', { class: 'pm-hatch-doc' }), 'masked: other document'),
    el('span', {}, el('i', { class: 'pm-hatch-future' }), 'masked: future token'));
  const maskEl = el('div', { class: 'pm-note' });
  // Two paragraphs that are read once: after a run they fold to their summary line, so the detail pane fits a
  // 1366 x 768 window. A warning always opens its paragraph.
  const limitsSum = el('summary', { text: 'Server and limits' });
  const limitsFold = el('details', { id: 'pm-limits-fold', open: true }, limitsSum, limitsEl);
  const maskSum = el('summary', {});
  const maskFold = el('details', { id: 'pm-mask-fold', style: 'display:none;' }, maskSum, maskEl);
  const geoEl = el('div', { class: 'pm-note' });
  const detailEl = el('div', { id: 'pm-detail', style: 'display:flex;flex-direction:column;gap:8px;' });
  const scopeSeg = el('div', { class: 'pm-seg', role: 'group', 'aria-label': 'Activation scope' });
  const SCOPES = [['token', 'This token'], ['peak', 'Max over prompt'], ['mean', 'Mean over prompt']];
  const scopeBtns = SCOPES.map(([id, label]) => {
    const b = el('button', { 'aria-pressed': 'false', text: label, onclick: () => setScope(id) });
    scopeSeg.append(b);
    return b;
  });
  const scopeBlock = el('div', {}, scopeSeg);
  const LENSES = [['acts', 'Activations', 'neurons'], ['attn', 'Attention', 'heads, mask'], ['lens', 'Logit lens', 'per layer']];
  const tabSeg = el('div', { class: 'pm-seg', role: 'group', 'aria-label': 'Prompt lens. Keys 1, 2 and 3 switch.' });
  const tabBtns = LENSES.map(([id, label], i) => {
    const b = el('button', { 'aria-pressed': 'false', title: `${label} lens (key ${i + 1})`, onclick: () => setLens(id) }, el('kbd', { text: String(i + 1) }), label);
    tabSeg.append(b);
    return b;
  });
  const sampleRow = el('div', { class: 'pm-row' },
    el('label', { text: 'Examples:' }),
    el('button', { class: 'btn', style: 'padding:2px 8px;font-size:10px;', text: 'Python function', onclick: () => { txt.value = SAMPLE_PROMPTS.function; syncContext(); txt.focus(); } }),
    el('button', { class: 'btn', style: 'padding:2px 8px;font-size:10px;', text: 'Two files', title: 'Two documents separated by the document-start token, to see the intra-document mask', onclick: () => { txt.value = SAMPLE_PROMPTS.twoFiles(sepToken()); syncContext(); txt.focus(); } }),
  );
  // Compare checkpoints: a fold with the scoring form, the progress line and the results. All of it is DOM; the
  // only thing it draws elsewhere is the row of markers on the page's 2-D timeline (host.setTimelineMarks).
  const smallBtn = 'padding:3px 10px;font-size:10px;';
  const btnCompare = el('button', { class: 'btn', id: 'pm-compare', 'aria-expanded': 'false', 'aria-controls': 'pm-cmp', text: 'Compare checkpoints', title: 'Run this prompt on every saved checkpoint and see where it starts to pass', onclick: () => openCompare(!cmpFold.open) });
  const CMP_MODES = [['probe', 'Next-token probe'], ['generate', 'Generated answer']];
  const cmpModeSeg = el('div', { class: 'pm-seg', role: 'group', 'aria-label': 'What is scored' });
  const cmpModeBtns = CMP_MODES.map(([id, label]) => {
    const b = el('button', { 'aria-pressed': 'false', 'data-mode': id, text: label, onclick: () => setCompareForm({ mode: id }) });
    cmpModeSeg.append(b);
    return b;
  });
  const cmpTarget = el('input', { id: 'pm-cmp-target', type: 'text', spellcheck: 'false', autocomplete: 'off', placeholder: 'what should come next', 'aria-label': 'Probe target: the text expected right after the prompt' });
  const btnUse = el('button', { class: 'btn', id: 'pm-cmp-use', style: smallBtn, text: 'Use selected token', title: 'Probe the token selected in the strip: the tokens before it are the prefix', onclick: () => useSelected() });
  const btnClearSel = el('button', { class: 'btn', id: 'pm-cmp-clear', style: `${smallBtn}display:none;`, text: 'Type a target instead', onclick: () => { cmp.sel = null; syncCompareForm(); } });
  const cmpProbeNote = el('div', { class: 'pm-note' });
  const cmpProbe = el('div', { id: 'pm-cmp-probe' },
    el('div', { class: 'pm-row' }, el('label', { for: 'pm-cmp-target', text: 'Target' }), cmpTarget),
    el('div', { class: 'pm-row' }, btnUse, btnClearSel), cmpProbeNote);
  const cmpRule = el('select', { id: 'pm-cmp-rule', 'aria-label': 'Scoring rule for the generated answer' });
  for (const [id, label] of CMP_RULES) cmpRule.append(el('option', { value: id, text: label }));
  const cmpN = el('input', { id: 'pm-cmp-n', type: 'number', min: '1', max: String(CMP_LIMITS.maxNew), step: '1', 'aria-label': `Output tokens per checkpoint, 1 to ${CMP_LIMITS.maxNew}` });
  const cmpAnswer = el('textarea', { id: 'pm-cmp-answer', spellcheck: 'false', autocomplete: 'off', 'aria-label': 'Expected answer, accepted strings (one per line) or wildcard pattern' });
  const cmpGenNote = el('div', { class: 'pm-note' });
  const cmpGen = el('div', { id: 'pm-cmp-gen' },
    el('div', { class: 'pm-row' }, el('label', { for: 'pm-cmp-rule', text: 'Pass when the greedy answer' }), cmpRule),
    cmpAnswer,
    el('div', { class: 'pm-row' }, el('label', { for: 'pm-cmp-n', text: 'Output tokens per checkpoint (greedy)' }), cmpN),
    cmpGenNote,
    el('div', { id: 'pm-cmp-nocode', class: 'pm-note', text: CMP_NO_CODE }));
  const cmpCkSum = el('summary', {});
  const cmpCkList = el('div', { id: 'pm-cmp-ckpts', role: 'group', 'aria-label': 'Checkpoints to compare' });
  const cmpCkFold = el('details', { id: 'pm-cmp-ckfold' }, cmpCkSum, cmpCkList);
  const btnCmpStart = el('button', { class: 'btn', id: 'pm-cmp-start', text: 'Start comparison', onclick: () => startCompare() });
  const btnCmpCancel = el('button', { class: 'btn', id: 'pm-cmp-cancel', style: 'display:none;', text: 'Cancel', title: 'Stop before the next checkpoint; finished results are kept', onclick: () => cancelCompare() });
  // Two lines. cmpProgress is the live region (role and politeness never change): it is written only when its text
  // changes, which is when a checkpoint finishes, the state changes or something has to be said. cmpTick is the
  // part that moves every second (phase, token counter, seconds): plain text outside any live region.
  const cmpProgress = el('div', { id: 'pm-cmp-progress', role: 'status', 'aria-live': 'polite' });
  const cmpTick = el('div', { id: 'pm-cmp-tick', 'aria-live': 'off' });
  const btnCmpRetry = el('button', { class: 'btn', id: 'pm-cmp-retry', style: 'display:none;', text: 'Check again', title: 'Read the comparison from the server once more', onclick: () => pollCompare() });
  const cmpRuleText = el('div', { id: 'pm-cmp-ruletext', class: 'pm-note' });
  const cmpSummary = el('div', { id: 'pm-cmp-summary' });
  const cmpHeadDetail = el('th', { scope: 'col' }), cmpHeadLead = el('th', { scope: 'col' });
  const cmpBody = el('tbody', {});
  const cmpTable = el('table', { id: 'pm-cmp-table', style: 'display:none;' },
    el('caption', { class: 'pm-sr', text: 'Result per checkpoint, in training order. The checkpoint name runs the prompt on it.' }),
    el('thead', {}, el('tr', {}, el('th', { scope: 'col', text: 'Checkpoint' }), el('th', { scope: 'col', text: 'Tokens' }), el('th', { scope: 'col', text: 'Result' }), cmpHeadDetail, cmpHeadLead)),
    cmpBody);
  const cmpKey = el('div', { id: 'pm-cmp-key', class: 'pm-note', style: 'display:none;', text: 'On the timeline: ● pass · ✕ fail · ○ not tested, each at the checkpoint\'s training tokens. Click a checkpoint name to run the prompt on it.' });
  const cmpPair = el('div', { id: 'pm-cmp-pair', style: 'display:none;' });
  const cmpFold = el('details', { id: 'pm-cmp' },
    el('summary', { text: 'Compare checkpoints' }),
    el('div', { class: 'pm-note', text: 'The same prompt on every saved checkpoint, oldest first, with one rule for what counts as correct. One model is in memory at a time, so each checkpoint costs a model load.' }),
    cmpModeSeg, cmpProbe, cmpGen, cmpCkFold,
    el('div', { class: 'pm-row' }, btnCmpStart, btnCmpCancel),
    cmpProgress, cmpTick, btnCmpRetry, cmpRuleText, cmpSummary, cmpTable, cmpKey, cmpPair);
  cmpFold.addEventListener('toggle', () => btnCompare.setAttribute('aria-expanded', cmpFold.open ? 'true' : 'false'));

  const panel = el('aside', { id: 'pm-panel', class: 'glass hud-el', 'aria-label': 'Prompt mode' },
    el('div', { class: 'dock-head' },
      el('span', { text: 'Prompt mode', title: 'Prompt mode: a real run of the model' }),
      el('button', { class: 'btn', id: 'pm-exit', style: 'padding:3px 10px;font-size:10px;', text: '✕ Exit prompt mode', onclick: () => setOn(false) })),
    el('div', { class: 'dock-body' },
      el('div', { class: 'pm-row' }, el('label', { for: 'pm-ckpt', text: 'Checkpoint' }), selCkpt),
      contextRow, contextNote, txt, hintEl, effectiveFold,
      genRow, samplingFold,
      el('div', { class: 'pm-row', style: 'justify-content:space-between;' }, sampleRow,
        el('div', { class: 'pm-row', style: 'flex-wrap:nowrap;margin-left:auto;' }, btnCompare, btnRun)),
      statusEl, truncEl, limitsFold, cmpFold,
      // Sticky: the strip, Play and the lens tabs stay in view while the rest of the panel scrolls under them.
      el('div', { id: 'pm-tokens' },
        el('div', { class: 'pm-row', style: 'justify-content:space-between;flex-wrap:nowrap;' }, el('div', { class: 'sec-title', style: 'margin:0;' }, el('span', { text: 'Tokens' })), playRow),
        runContext, stripEl, tabSeg),
      el('div', {}, stripCap, hatchKey, maskFold),
      chosenEl, outBlock, liveEl,
      scopeBlock,
      detailEl,
      geoEl));
  document.body.append(panel);

  // left dock: prompt lenses take the place of the weight lenses while prompt mode is on
  const lensBtns = LENSES.map(([id, a, b]) => el('button', { class: 'lens-btn', 'aria-pressed': 'false', onclick: () => setLens(id) },
    el('span', { class: 'lt', text: a }), el('span', { class: 'ls', text: b })));
  const legTitle = el('span', { class: 'legend-title' }), legUnit = el('span', { class: 'legend-unit' });
  const legBody = el('div', {});
  const lensBlock = el('div', { id: 'pm-lens-block', style: 'display:none;' },
    el('div', { class: 'sec-title' }, el('span', { text: 'Prompt lens (measured run)' })),
    el('div', { class: 'lens-grid', style: 'grid-template-columns:1fr 1fr 1fr;', role: 'group', 'aria-label': 'Prompt lens' }, ...lensBtns),
    el('div', { class: 'legend-card' }, el('div', { class: 'legend-head' }, legTitle, legUnit), legBody),
    el('button', { class: 'btn', id: 'pm-exit2', style: 'width:100%;margin-top:8px;', text: '✕ Exit prompt mode · back to weight lenses', onclick: () => setOn(false) }));
  const leftBody = document.getElementById('weight-lenses')?.parentElement || document.querySelector('#left-dock .dock-body');
  if (leftBody) {
    if (leftBody.firstElementChild) leftBody.firstElementChild.classList.add('pm-weights-only');
    leftBody.prepend(lensBlock);
  }

  // Tab indents, which would trap a keyboard user in the box: Escape arms a one-shot release, so Esc then Tab moves
  // on (Shift+Tab always leaves). Typing or leaving the box disarms it.
  let tabReleases = false;
  txt.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); }
    else if (e.key === 'Escape' || e.key === 'Esc') tabReleases = true;
    else if (e.key === 'Tab' && !e.shiftKey && !e.ctrlKey && !e.altKey && !e.metaKey) {
      if (tabReleases) tabReleases = false;              // let the browser move focus
      else {
        e.preventDefault();
        txt.setRangeText('    ', txt.selectionStart, txt.selectionEnd, 'end');
        syncContext();
      }
    }
    e.stopPropagation();
  });
  txt.addEventListener('input', () => { tabReleases = false; syncContext(); });
  txt.addEventListener('blur', () => { tabReleases = false; });

  // Generation controls. A change is normalised, stored and shown at once; it applies to the next run only.
  function syncGenControls() {
    const g = pm.gen;
    genN.value = String(g.max_new_tokens);
    genNum.value = String(g.max_new_tokens);
    genT.value = String(g.temperature);
    genP.value = String(g.top_p);
    genSeed.value = g.seed == null ? '' : String(g.seed);
    selRate.value = String(g.rate);
    samplingSum.textContent = samplingText(g);
    const greedy = !(g.temperature > 0);
    genP.disabled = greedy;
    genSeed.disabled = greedy;
    samplingNote.textContent = greedy
      ? 'Temperature 0 is greedy: each step takes the most likely token, so the same prompt always gives the same output. Top-p and seed apply only above 0.'
      : 'Each step draws from the model\'s distribution at this temperature, cut to the top-p nucleus. The same seed reproduces the output; with no seed the server draws one and the run reports it.';
  }
  function setGen(patch) {
    pm.gen = normalizeGen({ ...pm.gen, ...patch });
    saveGen(storage, pm.gen);
    syncGenControls();
  }
  genN.addEventListener('input', () => setGen({ max_new_tokens: genN.value }));
  genNum.addEventListener('change', () => setGen({ max_new_tokens: genNum.value }));
  genT.addEventListener('change', () => setGen({ temperature: genT.value }));
  genP.addEventListener('change', () => setGen({ top_p: genP.value }));
  genSeed.addEventListener('change', () => setGen({ seed: genSeed.value === '' ? null : genSeed.value }));
  selRate.addEventListener('change', () => setGen({ rate: selRate.value }));
  // keys typed into these controls are theirs: they must not reach the page's shortcuts
  [genN, genNum, genT, genP, genSeed, selRate].forEach((c) => c.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); }
    e.stopPropagation();
  }));
  syncGenControls();

  // 1 / 2 / 3 switch the lens from anywhere except a text field or a select
  window.addEventListener('keydown', (e) => {
    if (!pm.on || e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = e.target && e.target.tagName;
    if (tag === 'TEXTAREA' || tag === 'INPUT' || tag === 'SELECT' || (e.target && e.target.isContentEditable)) return;
    const id = { 1: 'acts', 2: 'attn', 3: 'lens' }[e.key];
    if (id) { e.preventDefault(); setLens(id); }
  });
  window.addEventListener('resize', () => {
    const n = lensLabelCount(window.innerWidth);
    if (n !== pm.labelCount) { pm.labelCount = n; rebuildLensSprites(); if (pm.on) renderLegend(); }
  });

  function sepToken() {
    return (pm.meta && pm.meta.mask.doc_start_token) || '<|file_sep|>';
  }
  function setStatus(text, isErr = false, kind = 'other') {
    pm.errKind = isErr ? kind : '';
    statusEl.textContent = text;
    statusEl.classList.toggle('err', isErr);
    statusEl.setAttribute('role', isErr ? 'alert' : 'status');
  }
  // A read that works again makes an earlier "could not read" line stale: put the run's own line back.
  function clearError(kind) {
    if (pm.errKind === kind && pm.meta) setStatus(timingText(pm.meta));
  }
  function setLimits(text, warn) {
    limitsEl.className = warn ? 'pm-note pm-warn' : 'pm-note';
    limitsEl.textContent = text;
    limitsSum.className = warn ? 'pm-warn' : '';
    limitsFold.open = warn || !pm.meta;
  }
  function syncRunButton() {
    const ready = !!(pm.status && pm.status.checkpoints.length);
    btnRun.disabled = pm.busy || !ready || cmpRunning();      // the server runs one thing at a time: a comparison too
    btnRun.textContent = pm.busy ? 'Running…' : 'Run';
    btnRun.setAttribute('aria-busy', pm.busy ? 'true' : 'false');
    stripEl.setAttribute('aria-busy', pm.busy ? 'true' : 'false');
    detailEl.setAttribute('aria-busy', pm.busy ? 'true' : 'false');
    btnCmpStart.disabled = pm.busy || !ready || cmpRunning();
    btnCmpStart.textContent = cmpRunning() ? 'Comparing…' : 'Start comparison';
    btnCmpStart.setAttribute('aria-busy', cmpRunning() ? 'true' : 'false');
    btnCmpCancel.style.display = cmp.job && cmp.job.state === 'running' ? '' : 'none';
    btnCmpCancel.disabled = !!(cmp.job && cmp.job.cancel_requested);
  }

  // ---- network --------------------------------------------------------------------------------------------
  async function errorOf(res) {
    let text = `HTTP ${res.status}`;
    try { const j = await res.json(); if (j && j.error) text = String(j.error); } catch (_) { /* not JSON */ }
    return new HttpError(res.status, text);
  }
  async function getJson(url) {
    const res = await fetch(url, { cache: 'no-store' });
    if (!res.ok) throw await errorOf(res);
    return res.json();
  }
  async function getHalf(url, expect) {
    const res = await fetch(url, { cache: 'no-store' });
    if (!res.ok) throw await errorOf(res);
    return decodeHalf(await res.arrayBuffer(), expect);
  }
  async function freshToken() {
    const html = await (await fetch('/', { cache: 'no-store' })).text();
    const m = html.match(/window\.__ORRERY_CSRF__\s*=\s*"([^"]+)"/);
    if (m && m[1] !== '__ORRERY_CSRF_TOKEN__') window.__ORRERY_CSRF__ = m[1];
    return window.__ORRERY_CSRF__ || '';
  }
  async function postJson(url, body) {
    const send = (tok) => fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Orrery-Token': tok }, body: JSON.stringify(body) });
    let res = await send(window.__ORRERY_CSRF__ || '');
    if (res.status === 403) res = await send(await freshToken());        // the server restarted: its token changed
    if (!res.ok) throw await errorOf(res);
    return res.json();
  }
  const postRun = (body) => postJson('/api/prompt/run', body);

  // Availability goes to its own line (limitsEl): it never overwrites the status line, which may hold a run's error.
  // The select has a line of its own, so its label fits; the tooltip repeats it for a name that still does not.
  function syncCkptTitle() {
    const opt = selCkpt.options ? selCkpt.options[selCkpt.selectedIndex] : null;
    selCkpt.title = opt ? opt.textContent : '';
  }
  selCkpt.addEventListener('change', syncCkptTitle);
  async function loadStatus() {
    let st;
    try {
      st = await getJson('/api/prompt/status');
    } catch (err) {
      const d = describeError(err);
      pm.status = null;
      setLimits(d.kind === 'network'
        ? 'Cannot reach the viewer server (network error). Checking again every 5 s; Run comes back when it answers.'
        : `Prompt mode is not available on this server (HTTP ${d.status || '?'}): ${d.text}. Checking again every 5 s.`, true);
      syncRunButton();
      return;
    }
    pm.status = st;
    const keep = selCkpt.value;
    selCkpt.replaceChildren();
    for (const c of st.checkpoints) {
      const tok = Number.isFinite(c.global_tokens) ? `${(c.global_tokens / 1e9).toFixed(2)}B tokens` : 'tokens unknown';
      const loss = Number.isFinite(c.val_loss) ? ` · val ${c.val_loss.toFixed(3)}` : '';
      selCkpt.append(el('option', { value: c.name, text: `${c.name} · ${tok}${loss}` }));
    }
    if (keep && st.checkpoints.some((c) => c.name === keep)) selCkpt.value = keep;
    syncCkptTitle();
    renderCompareCkpts();
    // A comparison the server holds that this page has not seen in that state (a reload, another tab, one that
    // ended while prompt mode was closed): read it. Nothing is read when the server reports none.
    if (st.compare && (!cmp.job || cmp.job.job_id !== st.compare.job_id || cmp.job.state !== st.compare.state)) pollCompare();
    const lim = st.limits;
    if (!st.checkpoints.length) {
      setLimits('No HF export found on the server (exports/<name>/hf): nothing to run.', true);
    } else {
      setLimits(`Runs on the server CPU: ${lim.threads} threads, ${lim.precision}, at most ${lim.max_prompt_tokens} tokens, one run at a time. `
        + (st.loaded ? `In memory: ${st.loaded.name}.` : `No model in memory: the first run loads one, about 7–10 s (it is dropped after ${Math.round(lim.idle_unload_s / 60)} min idle).`), false);
    }
    // the server answers: a red "cannot reach the server" line from a failed run is no longer the state of things
    if (pm.errKind === 'network') setStatus('The server answers again. The last run did not go through: run again.');
    syncRunButton();
  }

  // over (optional, from a comparison result): { gen, pick(meta), lens, note(meta) } replace the generation
  // settings of this one run, choose the token selected after it and the lens, and add a caveat to the status line.
  async function run(over = null) {
    if (pm.busy) return;
    if (cmpRunning()) { setStatus('A comparison is running on the server: wait for it to finish, or cancel it.', true); return; }
    const text = over && typeof over.text === 'string' ? over.text : contextualPrompt(txt.value, pm.context);
    const contextLabel = over && typeof over.text === 'string' ? 'Saved comparison input' : `${contextNames[pm.context]}${pm.context === 'raw' ? ' completion' : ' cue'}`;
    if (!text) { setStatus('Type a prompt first.', true); txt.focus(); return; }
    if (!selCkpt.value) { setStatus('No checkpoint to run.', true); return; }
    stopPlay();
    pm.busy = true;
    syncRunButton();
    syncPlay();
    const t0 = performance.now();
    const loaded = pm.status && pm.status.loaded && pm.status.loaded.name === selCkpt.value;
    const expect = loaded ? 'usually 0.2–4 s' : 'loading the model first, about 7–10 s, then 0.2–4 s';
    const gen = over && over.gen ? over.gen : genRequest(pm.gen);
    const plus = gen.max_new_tokens > 0 ? ` + up to ${gen.max_new_tokens} output tokens` : '';
    // Generation runs on the server; the page only reports it. While the run is in flight the status route says
    // how far it is (one small read per second, never more than one at a time). Nothing here touches the scene.
    let progress = null, polling = false;
    const poll = () => {
      if (polling) return;
      polling = true;
      getJson('/api/prompt/status').then((st) => { progress = st ? st.progress : null; }, () => {}).then(() => { polling = false; });
    };
    const tick = () => setStatus(`Running on the CPU (${expect})${plus}… ${((performance.now() - t0) / 1000).toFixed(0)} s${progressText(progress)}`);
    tick();
    const timer = setInterval(() => { poll(); tick(); }, 1000);
    try {
      const meta = await postRun({ checkpoint: selCkpt.value, text, ...gen });
      const bad = validateRun(meta, ARCH);
      if (bad) throw new Error(`the run cannot be drawn: ${bad}`);
      pm.meta = meta;
      pm.runText = text;
      pm.runContext = contextLabel;
      runContext.textContent = `Shown run: ${contextLabel}`;
      pm.info = null; pm.attn = null; pm.acts = null; pm.actsKey = ''; pm.headMatrix = null;
      pm.pos = over && over.pick ? Math.max(0, Math.min(meta.n_tokens - 1, over.pick(meta))) : meta.n_tokens - 1;
      pm.pending = null;
      if (over && over.lens) pm.lens = over.lens;
      if (pm.on) await alignGeometry(meta);      // a run that finishes after Exit must not move the timeline
      setStatus(timingText(meta));
      truncEl.textContent = truncationText(meta);
      txt.classList.add('collapsed');
      renderStrip();
      renderMask();
      renderOutput();
      updateGeometryNote();
      limitsFold.open = false;
      await selectToken(pm.pos, pm.on);          // focus goes to the selected chip: the arrows step from there
      const note = over && over.note ? over.note(meta) : '';
      if (note && !pm.errKind) setStatus(`${timingText(meta)} · ${note}`);
    } catch (err) {
      const d = describeError(err);
      if (d.kind === 'network') setStatus('Run failed: cannot reach the viewer server (network error). Nothing ran.', true, 'network');
      else setStatus(`Run failed: ${d.text}`, true);
    } finally {
      clearInterval(timer);
      pm.busy = false;
      syncRunButton();
      syncPlay();
      loadStatus();
    }
  }

  // The neuron positions come from the weight snapshot on the timeline. Put the timeline on the snapshot of the
  // checkpoint that ran when the viewer has it (the note says so when it does not). What the timeline was doing
  // before the first move is kept in pm.savedTimeline and put back by Exit.
  async function alignGeometry(meta) {
    const cam = window.__orreryCam;
    const want = meta.checkpoint.snapshot_id;
    try {
      if (!(cam && want && cam.snapshots().some((s) => s.id === want))) return;
      // Saved before the move starts, not after it: Exit can land while setSnapshot is still loading, and it must
      // find what to put back.
      const saved = pm.savedTimeline || (host.timeline ? host.timeline.save() : null);
      pm.savedTimeline = saved;
      await cam.setSnapshot(want);                // moves the playhead with no morph, stops playback, holds the snapshot
      if (!pm.on) {                               // Exit came first and restored; this move landed after it: undo it
        if (saved && host.timeline) host.timeline.restore(saved);
        pm.savedTimeline = null;
      }
    } catch (_) { /* the note reports what the positions are */ }
  }

  // The server keeps one run. When another tab replaced it nothing shown here is current any more: drop it all.
  function staleRun() {
    stopPlay();
    pm.seq++;
    pm.meta = null; pm.info = null; pm.attn = null; pm.acts = null; pm.actsKey = ''; pm.headMatrix = null; pm.pos = 0;
    pm.pending = null;
    pm.scopeSeq++;
    actUniforms.uHasData.value = 0.0;
    requestRender();
    clearLensSprites();
    truncEl.textContent = '';
    renderStrip();
    renderMask();
    renderOutput();
    updateGeometryNote();
    refresh();
    setStatus('This run was replaced on the server. Run again.', true, 'stale');
    btnRun.focus();
  }

  // ---- compare checkpoints ------------------------------------------------------------------------------
  // Training order, as the server orders a comparison: by tokens, a checkpoint without a count last, by name.
  function cmpCheckpoints() {
    const list = pm.status ? [...pm.status.checkpoints] : [];
    const known = (c) => Number.isFinite(c.global_tokens);
    return list.sort((a, b) => (known(a) ? 0 : 1) - (known(b) ? 0 : 1) || (a.global_tokens || 0) - (b.global_tokens || 0) || (a.name < b.name ? -1 : 1));
  }
  function renderCompareCkpts() {
    const all = cmpCheckpoints();
    if (cmp.subset) cmp.subset = cmp.subset.filter((n) => all.some((c) => c.name === n));
    const chosen = (name) => !cmp.subset || cmp.subset.includes(name);
    cmpCkList.replaceChildren(...all.map((c) => {
      const box = el('input', { type: 'checkbox', 'data-name': c.name });
      box.checked = chosen(c.name);
      box.addEventListener('change', () => {
        const names = Array.from(cmpCkList.querySelectorAll('input')).filter((b) => b.checked).map((b) => b.dataset.name);
        cmp.subset = names.length === all.length ? null : names;
        syncCkSummary(all.length);
      });
      return el('label', {}, box, `${c.name} · ${Number.isFinite(c.global_tokens) ? `${fmtTokens(c.global_tokens)} tokens` : 'tokens unknown'}`);
    }));
    syncCkSummary(all.length);
  }
  function syncCkSummary(n) {
    const k = cmp.subset ? cmp.subset.length : n;
    cmpCkSum.textContent = k === n ? `Checkpoints: all ${n}, oldest first` : `Checkpoints: ${k} of ${n}, oldest first`;
  }
  function syncCompareForm() {
    const f = cmp.form;
    cmpModeBtns.forEach((b) => b.setAttribute('aria-pressed', b.dataset.mode === f.mode ? 'true' : 'false'));
    cmpProbe.style.display = f.mode === 'probe' ? '' : 'none';
    cmpGen.style.display = f.mode === 'generate' ? '' : 'none';
    cmpTarget.value = f.target;
    cmpTarget.disabled = !!cmp.sel;
    btnClearSel.style.display = cmp.sel ? '' : 'none';
    cmpProbeNote.textContent = cmp.sel
      ? `Probing token ${cmp.sel.pos} “${chipText(cmp.sel.shown)}” (id ${cmp.sel.id}) of the run on ${cmp.sel.ckpt}${cmp.sel.output ? ', a generated token' : ''}. Prefix: the ${cmp.sel.pos} token${cmp.sel.pos === 1 ? '' : 's'} before it, fed to every checkpoint as the same token ids (teacher-forced). Pass: no token is more likely than the target in the model's final output.`
      : 'Each checkpoint tokenises the text in Preview model input. The teacher-forced probe scores the first token of your target without generating text. It passes when no other token is more likely.';
    cmpRule.value = f.rule;
    cmpN.value = String(f.max_new_tokens);
    cmpAnswer.value = f.answer;
    cmpAnswer.placeholder = f.rule === 'exact' ? 'the expected answer' : f.rule === 'contains' ? 'accepted strings, one per line' : 'a pattern, e.g. return a ? b*';
    cmpGenNote.textContent = (f.rule === 'exact'
      ? 'Pass: the answer equals this text after trimming whitespace at both ends.'
      : f.rule === 'contains'
        ? `Pass: the answer contains any of these strings (one per line, case-sensitive, at most ${CMP_LIMITS.maxAccept}).`
        : `Pass: the pattern matches anywhere in the answer (it is not anchored to its start or end). * is any run of characters, also none and also line breaks; ? is exactly one character; every other character is literal and case-sensitive, with no escapes: ( + [ \\ . are ordinary characters. At most ${CMP_LIMITS.maxWildcardChars} characters. Regular expressions are not offered.`)
      + ` Every checkpoint generates greedy (temperature 0, no sampling), at most ${f.max_new_tokens} tokens.`;
  }
  function setCompareForm(patch) {
    cmp.form = normalizeCompare({ ...cmp.form, ...patch });
    syncCompareForm();
  }
  cmpTarget.addEventListener('input', () => { cmp.form = normalizeCompare({ ...cmp.form, target: cmpTarget.value }); });
  cmpAnswer.addEventListener('input', () => { cmp.form = normalizeCompare({ ...cmp.form, answer: cmpAnswer.value }); });
  cmpRule.addEventListener('change', () => setCompareForm({ rule: cmpRule.value }));
  cmpN.addEventListener('change', () => setCompareForm({ max_new_tokens: cmpN.value }));
  // keys typed into these controls are theirs: they must not reach the page's shortcuts
  [cmpTarget, cmpAnswer, cmpRule, cmpN].forEach((c) => c.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); startCompare(); }
    e.stopPropagation();
  }));
  function openCompare(open = true) {
    cmpFold.open = !!open;
    btnCompare.setAttribute('aria-expanded', open ? 'true' : 'false');
    if (open) { cmpFold.scrollIntoView({ block: 'nearest' }); cmpModeBtns[cmp.form.mode === 'generate' ? 1 : 0].focus(); }
  }
  const setText = (node, text) => { if (node.textContent !== text) node.textContent = text; };
  // The announced line. Unchanged text is not written again (a rewrite can be read out again); an error changes the
  // colour only, never the role.
  function setCmpProgress(text, isErr = false) {
    setText(cmpProgress, text);
    cmpProgress.classList.toggle('err', isErr);
  }
  // The token selected in the strip becomes the probe target; the tokens before it are the prefix, as ids.
  function useSelected() {
    const meta = pm.meta, pos = pm.pos;
    if (!meta) { setCmpProgress('Run the prompt first, then select the token to probe.', true); return; }
    if (!(pos >= 1)) { setCmpProgress('The first token has no prefix: select a later token.', true); return; }
    const t = meta.tokens[pos];
    cmp.sel = { pos, id: t.id, shown: t.shown, prefix_ids: meta.tokens.slice(0, pos).map((x) => x.id), text: pm.runText, ckpt: meta.checkpoint.name, output: isOutput(meta, pos) };
    setCompareForm({ mode: 'probe' });
    if (!cmpRunning()) setCmpProgress('');
  }
  // Markers on the page's timeline: handed over only when they change (a checkpoint finished), never on a tick.
  function syncMarks() {
    const marks = pm.on && cmp.job ? compareMarks(cmp.job.results) : null;
    const key = marks ? marksKey(marks) : '';
    if (key === cmp.marks) return;
    cmp.marks = key;
    if (host.setTimelineMarks) host.setTimelineMarks(marks);
  }
  function pairColumn(r, verdict) {
    const cap = `${r.name} · ${Number.isFinite(r.global_tokens) ? `${fmtTokens(r.global_tokens)} tokens` : 'tokens unknown'} · ${verdict}${r.generated ? ' · greedy' : ''}`;
    let text;
    if (r.generated) text = r.generated.n_tokens ? r.generated.text : '(no output)';
    else {
      const p = r.probe;
      const lines = p.top.map((a, k) => `${k + 1}. “${chipText(a.text)}” ${fmtP(a.p)}${a.target ? '  ◀ target' : ''}`);
      if (!p.top.some((a) => a.target)) lines.push(`…\n${p.rank + 1}. “${chipText(p.target.text)}” ${fmtP(p.p)}  ◀ target`);
      text = lines.join('\n');
    }
    return el('div', {}, el('div', { class: 'cap', text: cap }), el('pre', { tabindex: '0', 'aria-label': cap, text }));
  }
  function compareRowEl(r, row, isFirst, probe) {
    const cls = row.verdict === 'pass' ? 'pass' : row.verdict === 'fail' ? 'fail' : 'none';
    const glyph = row.verdict === 'pass' ? '● ' : row.verdict === 'fail' ? '✕ ' : '○ ';
    return el('tr', { class: isFirst ? 'first' : '', 'data-name': r.name, 'data-verdict': row.verdict },
      el('td', {},
        el('button', { title: `Run this prompt on ${r.name} and show it on the tower`, 'aria-label': `${r.name}: ${row.word}${row.tag ? `, ${row.tag}` : ''}. Run the prompt on this checkpoint`, text: r.name, onclick: () => openResult(r.name) }),
        row.tag ? el('span', { class: 'pm-cmp-tag', text: row.tag }) : null),
      el('td', { text: row.tokens }),
      el('td', {}, el('span', { class: `pm-v ${cls}`, text: glyph + row.word })),
      el('td', { class: r.error && !r.probe && !r.generated ? 'err' : '', title: row.full },
        el('span', { class: 'pm-cmp-main', text: row.detail }),
        ...row.notes.map((n) => el('span', { class: 'pm-cmp-note', text: n })),
        row.sub ? el('span', { class: 'pm-cmp-sub', text: row.sub }) : null),
      el('td', { text: probe ? row.lead : '' }));
  }
  // Draws the job. Called on every read, so it changes only what differs from what is shown: a row whose content
  // changed is replaced (and keeps the keyboard focus if it had it), every other row, the text pair and their
  // scroll positions are left alone.
  function renderCompare() {
    const job = cmp.job;
    cmpTable.style.display = job ? '' : 'none';
    cmpKey.style.display = job ? '' : 'none';
    if (!job) {
      setText(cmpRuleText, ''); setText(cmpSummary, ''); setText(cmpTick, '');
      cmpBody.replaceChildren();
      cmp.rows = []; cmp.rowsJob = ''; cmp.pairKey = '';
      cmpPair.replaceChildren();
      cmpPair.style.display = 'none';
      return;
    }
    const spec = job.spec, probe = spec.mode === 'probe';
    setCmpProgress(compareProgressText(job), job.state === 'error');
    setText(cmpTick, compareTickText(job));
    const pinned = spec.text != null ? spec.text : spec.source_text;
    const what = probe
      ? (spec.target != null ? `Target: “${cmpShown(spec.target)}”.` : `Target: token id ${spec.target_id}, after a prefix of ${spec.prefix_ids.length} token ids.`)
      : spec.rule === 'exact' ? `Expected: “${cmpShown(spec.expected)}”.`
        : spec.rule === 'contains' ? `Accepted: ${spec.accept.map((a) => `“${cmpShown(a)}”`).join(', ')}.`
          : `Pattern: “${cmpShown(spec.pattern)}”.`;
    setText(cmpRuleText, `Scoring rule: ${job.rule_text}. ${what}${pinned != null ? ` Prompt: “${clip(cmpShown(pinned), 80)}”.` : ''}`);
    setText(cmpHeadDetail, probe ? 'Target rank · p' : 'Answer (greedy)');
    setText(cmpHeadLead, probe ? 'Leads from' : '');
    const s = compareSummary(job.results);
    setText(cmpSummary, compareSummaryText(job.results, job.state === 'running'));
    const sameRows = cmp.rowsJob === job.job_id && cmp.rows.length === job.results.length && job.results.every((r, i) => cmp.rows[i].name === r.name);
    if (!sameRows) { cmpBody.replaceChildren(); cmp.rows = []; cmp.rowsJob = job.job_id; }
    job.results.forEach((r, i) => {
      const row = compareRow(r, i, s);
      const key = JSON.stringify([row, i === s.first, probe]);
      const old = cmp.rows[i];
      if (old && old.key === key) return;
      const tr = compareRowEl(r, row, i === s.first, probe);
      if (old) {
        const hadFocus = old.tr.contains(document.activeElement);
        old.tr.replaceWith(tr);
        if (hadFocus) tr.querySelector('button').focus();
      } else cmpBody.append(tr);
      cmp.rows[i] = { name: r.name, key, tr };
    });
    // The fail before the first observed pass and that pass, side by side as text.
    const pair = s.first >= 0 && s.prev >= 0 ? [[job.results[s.prev], 'FAIL, the last before'], [job.results[s.first], 'PASS, the first observed']] : null;
    const pairKey = pair ? JSON.stringify(pair.map(([r, v]) => [r.name, v, r.generated || r.probe])) : '';
    if (pairKey !== cmp.pairKey) {
      cmp.pairKey = pairKey;
      cmpPair.style.display = pair ? '' : 'none';
      cmpPair.replaceChildren(...(pair ? pair.map(([r, v]) => pairColumn(r, v)) : []));
    }
  }
  // A job the server answered with. Whatever went wrong with earlier reads is over.
  function applyJob(job) {
    cmp.job = job || null;
    cmp.fails = 0; cmp.wait = 0; cmp.lost = false;
    btnCmpRetry.style.display = 'none';
    renderCompare();
    syncMarks();
    const running = !!cmp.job && cmp.job.state === 'running';
    if (running && !cmp.timer && pm.on) cmp.timer = setInterval(() => { if (cmp.wait > 0) cmp.wait -= 1; else pollCompare(); }, 1000);
    if (!running && cmp.timer) { clearInterval(cmp.timer); cmp.timer = 0; }
    syncRunButton();
  }
  // A read of the job that was not answered. While a job is being followed: wait longer before each next read
  // (2, 4, 8, 16 s), and after CMP_POLL_GIVE_UP in a row stop following it, say so, and give Run back. The job may
  // well still be running; the server refuses a run while it is, so nothing is lost by freeing the button.
  function pollFailed(err) {
    const d = describeError(err);
    const why = d.kind === 'network' ? 'the viewer server does not answer' : d.text;
    cmp.fails += 1;
    const following = !cmp.lost && !!cmp.job && cmp.job.state === 'running';
    if (!following) {
      setCmpProgress(`Could not read the comparison: ${why}.`, true);
      btnCmpRetry.style.display = '';
      return;
    }
    if (cmp.fails < CMP_POLL_GIVE_UP) {
      cmp.wait = comparePollWait(cmp.fails);
      setCmpProgress(`Could not read the comparison (${why}). Trying again, at longer intervals.`, true);
      return;
    }
    if (cmp.timer) { clearInterval(cmp.timer); cmp.timer = 0; }
    cmp.lost = true;
    cmp.wait = 0;
    setText(cmpTick, '');
    setCmpProgress(`Stopped following the comparison: ${cmp.fails} reads in a row failed (${why}). It may still be running on the server. `
      + `The results so far are kept below; “Check again” reads it once more. Run is available again (the server refuses a run while a comparison is on).`, true);
    btnCmpRetry.style.display = '';
    syncRunButton();
  }
  // One read of the job at a time. While it runs this is the only thing the page does for it: text, table rows
  // and, when a checkpoint finishes, the timeline markers. No 3-D frame is asked for.
  async function pollCompare() {
    if (cmp.polling) return;
    cmp.polling = true;
    const was = cmpRunning();
    try {
      const st = await getJson('/api/prompt/compare/status');
      applyJob(st.job);
      if (was && !cmpRunning()) loadStatus();           // the model in memory changed: the limits line says which
    } catch (err) {
      pollFailed(err);
    } finally {
      cmp.polling = false;
    }
  }
  async function startCompare() {
    if (cmpRunning()) return;
    if (pm.busy) { setCmpProgress('A run is in progress: start the comparison when it has finished.', true); return; }
    const req = compareRequest(cmp.form, { text: contextualPrompt(txt.value, pm.context), sel: cmp.sel, subset: cmp.subset, all: cmpCheckpoints().map((c) => c.name) });
    if (req.error) { setCmpProgress(req.error, true); return; }
    stopPlay();
    cmp.starting = true;
    syncRunButton();
    setCmpProgress('Starting the comparison…');
    try {
      const st = await postJson('/api/prompt/compare', req.body);
      cmp.starting = false;
      applyJob(st.job);
      if (!cmpRunning()) loadStatus();                   // answered from the cache: nothing ran
    } catch (err) {
      cmp.starting = false;
      const d = describeError(err);
      setCmpProgress(d.kind === 'network' ? 'Comparison not started: cannot reach the viewer server (network error).' : `Comparison not started: ${d.text}`, true);
      syncRunButton();
    }
  }
  async function cancelCompare() {
    try {
      applyJob((await postJson('/api/prompt/compare/cancel', {})).job);
    } catch (err) {
      setCmpProgress(`Could not cancel: ${describeError(err).text}`, true);
    }
  }
  // A result row: run the same prompt on that checkpoint in normal prompt mode, with the token in question selected.
  async function openResult(name) {
    const job = cmp.job;
    if (!job) return false;
    if (cmpRunning() || pm.busy) { setStatus('Wait for the comparison or the run in progress to finish (or cancel the comparison) before opening a checkpoint.', true); return false; }
    const plan = compareOpenPlan(job.spec);
    if (plan.error) { setStatus(plan.error, true); return false; }
    if (!pm.status || !pm.status.checkpoints.some((c) => c.name === name)) { setStatus(`Checkpoint ${name} is not on the server any more.`, true); return false; }
    selCkpt.value = name;
    syncCkptTitle();
    // Preserve the established raw comparison workflow; cue modes retain the original task.
    if (pm.context === 'raw') { txt.value = plan.text; syncContext(); }
    await run(plan);
    return !!pm.meta && pm.meta.checkpoint.name === name;
  }

  // fromPlay: the call is a step of "Play output". Any other selection (a click, a key, the matrix) ends the play.
  // Resolves true when the token's data arrived and is on screen, false when the read failed or was superseded.
  async function selectToken(pos, focus = true, fromPlay = false) {
    if (!fromPlay) stopPlay();
    if (!pm.meta) return false;
    const T = pm.meta.n_tokens, at = Math.max(0, Math.min(T - 1, pos));
    const seq = ++pm.seq, run = pm.meta.run_id, scope = pm.scope;
    pm.pending = at;                                    // the highlight moves now; pm.pos only with the data
    markStrip(focus);
    try {
      const [info, attn] = await Promise.all([
        getJson(`/api/prompt/token?run=${run}&pos=${at}`),
        getHalf(`/api/prompt/attn?run=${run}&pos=${at}`, L * H * T),
      ]);
      if (seq !== pm.seq) return false;                 // a newer selection superseded this one
      const acts = await fetchActs(scope, at);
      if (seq !== pm.seq) return false;
      pm.pos = at;                                      // committed together: the panel never mixes two tokens
      pm.pending = null;
      pm.info = info;
      pm.attn = attn;
      applyActs(acts, scope, at);                       // scope === pm.scope: a scope change re-issues the selection
      clearError('read');
      rebuildLensSprites();
      refresh();
      if (!fromPlay) announceChosen();
      return true;
    } catch (err) {
      if (seq !== pm.seq) return false;
      const d = describeError(err);
      if (d.status === 410) { staleRun(); return false; }
      pm.pending = null;                                 // pm.pos never moved: the screen still belongs to it
      markStrip(focus);
      refresh();
      setStatus(`Could not read token ${at}: ${d.text}. `
        + (pm.info ? `Still showing token ${pm.pos}.` : 'No token is shown yet: pick one to try again.'), true, 'read');
      return false;
    }
  }
  function announceChosen(prefix = '') {
    const tok = pm.meta ? pm.meta.tokens[pm.pos] : null;
    liveEl.textContent = tok && tok.gen ? prefix + chosenText(tok, pm.meta.generation) : prefix;
  }

  const PEAK_SIZE = 0.8, PEAK_ALPHA = 0.6;
  const actsKeyOf = (scope, pos) => (scope === 'token' ? `token:${pos}` : scope);
  async function fetchActs(scope, pos) {
    if (actsKeyOf(scope, pos) === pm.actsKey && pm.acts) return pm.acts;
    return getHalf(`/api/prompt/acts?run=${pm.meta.run_id}&scope=${scope}${scope === 'token' ? `&pos=${pos}` : ''}`, L * I);
  }
  function applyActs(arr, scope, pos) {
    pm.acts = arr;
    pm.actsKey = actsKeyOf(scope, pos);
    const actAttr = getActAttr();
    if (actAttr) {
      if (arr.length < actAttr.array.length) actAttr.array.fill(0);
      actAttr.array.set(arr.length <= actAttr.array.length ? arr : arr.subarray(0, actAttr.array.length));
      actAttr.needsUpdate = true;
    }
    actUniforms.uHasData.value = 1.0;
    actUniforms.uSigned.value = scope === 'mean' ? 0.0 : 1.0;
    // Max over the prompt is a tail statistic: on the per-token scale most neurons of the upper storeys sit at the
    // top and the additive points pile up to white. It gets its own scale (the 99.9th percentile of the peaks,
    // as the mean scope has its own), and somewhat smaller, fainter points, so amber and blue stay readable.
    if (scope === 'peak') pm.peakScale = quantileAbs(arr, 0.999);
    actUniforms.uActScale.value = actScale();
    actUniforms.uSizeK.value = scope === 'peak' ? PEAK_SIZE : 1.0;
    actUniforms.uAlphaK.value = scope === 'peak' ? PEAK_ALPHA : 1.0;
    requestRender();
  }

  function actScale() {
    if (!pm.meta) return 1;
    const s = pm.meta.act_scale;
    return Math.max(1e-6, pm.scope === 'mean' ? s.mean_abs_p999 : pm.scope === 'peak' ? pm.peakScale : s.p999);
  }

  // ---- rendering --------------------------------------------------------------------------------------------
  function renderStrip() {
    stripEl.replaceChildren();
    const meta = pm.meta;
    if (!meta) { stripCap.textContent = 'No run yet: the token strip appears after Run.'; hatchKey.style.display = 'none'; return; }
    let doc = -1;
    const P = promptLen(meta), O = outputLen(meta);
    for (const t of meta.tokens) {
      // the prompt ends here: everything after this line was generated, and is drawn differently
      if (t.i === P && O > 0) stripEl.append(el('div', { class: 'pm-out-div', text: `output ▸ ${O} token${O === 1 ? '' : 's'} ${outputLabel(meta)}` }));
      if (t.doc !== doc) {
        doc = t.doc;
        const d = meta.docs.find((x) => x.doc === doc);
        const head = el('div', { class: 'pm-doc' });
        if (meta.truncated && d.start === 0) head.append(el('span', { class: 'pm-warn', text: `TRUNCATED to ${P} of ${meta.n_tokens_full} tokens · ` }));
        head.append(`document ${doc} · tokens ${d.start}–${d.end} · RoPE positions ${d.pos_first}–${d.pos_last}`);
        stripEl.append(head);
      }
      stripEl.append(el('button', {
        class: `pm-tok${t.doc_start ? ' sep' : ''}${t.i >= P ? ' out' : ''}`, 'data-i': t.i, tabindex: '-1', 'aria-pressed': 'false',
        text: chipText(t.shown), onclick: () => selectToken(t.i),
      }));
    }
    const stop = stopText(meta);
    if (stop) stripEl.append(el('span', { class: 'pm-stop', text: `■ ${O > 0 ? stop : `no output: ${stop}`}` }));
  }

  // The Output box: the continuation as plain text, labelled with the checkpoint and how tokens were picked.
  function renderOutput() {
    const meta = pm.meta;
    const O = outputLen(meta);
    outBlock.style.display = O > 0 ? '' : 'none';
    playRow.style.display = O > 0 ? '' : 'none';
    if (!(O > 0)) { outText.textContent = ''; outNote.textContent = ''; outHead.textContent = 'Output'; liveEl.textContent = ''; syncPlay(); return; }
    outHead.textContent = `Output as text · ${O} token${O === 1 ? '' : 's'}`;
    outText.textContent = meta.output ? String(meta.output.text) : '';
    const g = meta.generation || {};
    const check = g.trace_check || null;
    const warn = !!(check && !check.top1_match);
    const slow = slowPathText(meta);
    outNote.className = warn ? 'pm-note pm-warn' : 'pm-note';
    outSum.className = warn || slow ? 'pm-warn' : '';
    outSum.textContent = warn ? 'WARNING: generation and the measured pass disagree'
      : slow ? `Generated on the ${slow}`
        : `Generated, then measured in one pass${check ? ' · checked' : ''}`;
    outFold.open = warn || !!slow;
    outNote.textContent = 'Output tokens are generated, not typed. Each one was chosen from the model\'s output at the token before it. '
      + 'Activations, attention and logit lens at output tokens are measured like the prompt\'s: one forward pass over prompt + output, run after generation. '
      + (meta.output && meta.output.stop_token_included ? 'The text leaves out the stop token; the strip shows it. ' : '')
      + (slow ? `This run took the ${slow}: every step recomputed the whole forward pass instead of one token. The output is the same; it only took longer. ` : '')
      + (check ? (check.top1_match
        ? `Checked: at every step that pass gives the same top token as generation did (largest probability difference ${check.max_abs_dp.toFixed(6)}).`
        : `WARNING: at some step that pass and generation disagree on the top token (largest probability difference ${check.max_abs_dp.toFixed(6)}); the logit lens at the token before an output token may not show the distribution it was chosen from.`) : '');
    syncPlay();
  }

  function syncPlay() {
    const can = !!pm.meta && outputLen(pm.meta) > 0;
    btnPlay.disabled = !can || pm.busy;
    btnPlay.textContent = pm.play ? '■ Stop' : '▶ Play output';
    btnPlay.setAttribute('aria-pressed', pm.play ? 'true' : 'false');
  }

  // "Play output": one pass over the output tokens, a step every 1 / rate seconds, then nothing. Each step is an
  // ordinary token selection, which asks the page for the frames it needs; between steps and after the last one
  // no frame is pending, and after the last one no timer either. Returns a promise that settles when the play
  // ends (true = it reached the last output token).
  function stopPlay(finished = false) {
    const play = pm.play;
    if (!play) return;
    clearTimeout(play.timer);
    pm.play = null;
    syncPlay();
    announceChosen(finished ? 'Play finished. ' : 'Play stopped. ');      // one announcement for the whole play
    play.done(finished);
  }
  function playOutput(rate) {
    stopPlay();
    if (!pm.meta || pm.busy) return Promise.resolve(false);
    const steps = playSteps(pm.meta, pm.pending ?? pm.pos);
    if (!steps.length) return Promise.resolve(false);
    const delay = playDelayMs(rate ?? pm.gen.rate);
    return new Promise((resolve) => {
      const play = { timer: 0, i: 0, done: resolve };
      pm.play = play;
      syncPlay();
      const step = async () => {
        play.timer = 0;
        if (pm.play !== play) return;
        const at = steps[play.i++];
        const shown = await selectToken(at, false, true);
        if (pm.play !== play) return;                     // stopped while the token was being read
        // The read failed: the status line says why. (Not "pm.pos !== at": when the token to play is the one
        // already selected, a failed read leaves pm.pos equal to it.)
        if (!shown) { stopPlay(false); return; }
        if (play.i >= steps.length) { stopPlay(true); return; }
        play.timer = setTimeout(step, delay);
      };
      step();
    });
  }

  async function copyOutput() {
    const text = pm.meta && pm.meta.output ? String(pm.meta.output.text) : '';
    const board = typeof navigator !== 'undefined' && navigator ? navigator.clipboard : null;
    try {
      if (!board || !board.writeText) throw new Error('no clipboard access');
      await board.writeText(text);
      btnCopy.textContent = 'Copied';
    } catch (_) {
      btnCopy.textContent = 'Copy failed: select the text';
      outText.focus();
    }
    const t = setTimeout(() => { btnCopy.textContent = 'Copy'; }, 1500);
    if (t && t.unref) t.unref();
  }

  // The selected token, when it is an output token: how it was chosen, and the top alternatives of that step.
  function renderChosen() {
    const meta = pm.meta;
    const tok = meta ? meta.tokens[pm.pos] : null;
    chosenEl.replaceChildren();
    if (!tok || !tok.gen || !isOutput(meta, pm.pos)) { chosenEl.style.display = 'none'; return; }
    chosenEl.style.display = '';
    const g = tok.gen;
    // a list, so that each chip has an accessible name: the token, its id and its probability (not only a tooltip)
    const alts = el('div', { class: 'alts', role: 'list', 'aria-label': `Top ${g.top.length} tokens of the step that produced this token` });
    const sampTitle = (v) => (v != null ? ` · sampling p = ${fmtProb(v)}${v === 0 ? ' (outside the top-p nucleus)' : ''}` : '');
    for (const a of g.top) {
      alts.append(el('span', { class: `chip${a.chosen ? ' ans' : ''}`, role: 'listitem', 'aria-label': altLabel(a),
        title: `token id ${a.id} · p = ${fmtProb(a.p)}${sampTitle(a.p_sampling)}${a.chosen ? ' · chosen' : ''}` },
      chipText(clip(a.text, 14)), ' ', el('small', { text: fmtP(a.p) })));
    }
    if (!g.top.some((a) => a.chosen)) {
      alts.append(el('span', { class: 'chip ans', role: 'listitem',
        'aria-label': `${altLabel({ id: tok.id, text: tok.shown, p: g.p, p_sampling: g.p_sampling, chosen: true })}, rank ${g.rank + 1}, outside the top ${g.top.length}`,
        title: `token id ${tok.id} · p = ${fmtProb(g.p)}${sampTitle(g.p_sampling)} · chosen, outside the top ${g.top.length}` },
      `… rank ${g.rank + 1}: `, chipText(clip(tok.shown, 14)), ' ', el('small', { text: fmtP(g.p) })));
    }
    chosenEl.append(
      el('div', { class: 'pm-note' }, el('b', { text: chosenText(tok, meta.generation) })),
      el('div', { class: 'pm-row', style: 'gap:3px 6px;' }, el('span', { class: 'pm-note', text: `Top ${g.top.length} of that step (gold = chosen):` }), alts),
      el('div', { class: 'pm-row' },
        el('button', { class: 'btn', style: 'padding:2px 8px;font-size:10px;', text: `Show token ${g.from_pos} in the logit lens`, title: 'The step that produced this token: the logit lens of the token before it', onclick: () => { setLens('lens'); selectToken(g.from_pos); } }),
        el('span', { class: 'pm-note', text: `Lenses below: token ${pm.pos} itself.` })));
  }
  stripEl.addEventListener('keydown', (e) => {
    if (!pm.meta) return;
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -8, ArrowDown: 8 }[e.key];
    let to = null;
    if (step) to = (pm.pending ?? pm.pos) + step;
    else if (e.key === 'Home') to = 0;
    else if (e.key === 'End') to = pm.meta.n_tokens - 1;
    if (to == null) return;
    e.preventDefault();
    e.stopPropagation();
    selectToken(to);
  });

  function tokButtons() { return stripEl.querySelectorAll('.pm-tok'); }

  function markStrip(focus) {
    const mark = pm.pending ?? pm.pos;
    tokButtons().forEach((b) => {
      const on = Number(b.dataset.i) === mark;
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
    const showAttn = pm.lens === 'attn' && !!pm.attn && !!pm.info && pm.info.pos === q;
    hatchKey.style.display = showAttn ? '' : 'none';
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
      if (t.gen) title += `\noutput · ${outputLabel(meta)} · chosen with p = ${fmtP(t.gen.p)} from the output at token ${t.gen.from_pos}`;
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
    const base = `Selected: token ${q} “${clip(chipText(tq.shown), 24)}” · document ${tq.doc} · RoPE position ${tq.pos}${isOutput(meta, q) ? ' · output (generated)' : ''}.`;
    stripCap.textContent = showAttn
      ? `${base} Fill = where it attends (${cover.label}).`
      : `${base} ←/→ steps, Home/End jump. ␣ is a single space.`;
  }

  function renderMask() {
    const meta = pm.meta;
    maskEl.replaceChildren();
    maskFold.style.display = meta ? '' : 'none';
    if (!meta) return;
    const m = meta.mask;
    maskSum.className = '';
    maskFold.open = false;
    if (!m.intra_doc_active) {
      maskSum.textContent = 'Mask: plain causal';
      maskEl.append('This checkpoint\'s config has no intra-document mask, so every earlier token is visible.');
      return;
    }
    const n = meta.docs.length;
    maskSum.textContent = `Mask: intra-document, ${n} document${n === 1 ? '' : 's'}` + (m.matches_doc_ids ? ' · checked' : ' · WARNING: check failed');
    if (!m.matches_doc_ids) { maskSum.className = 'pm-warn'; maskFold.open = true; }
    maskEl.append(el('b', { text: `Intra-document mask on: ${n} document${n === 1 ? '' : 's'}. ` }),
      `A ${m.doc_start_token || 'document-start'} token starts a new document; attention never crosses it and RoPE positions restart at 0. `,
      m.matches_doc_ids
        ? 'Checked: the mask the model applied equals causal ∧ same document, with documents split at that token.'
        : el('span', { class: 'pm-warn', text: 'WARNING: the mask or the positions the model applied do not match causal ∧ same document split at that token; the hatching shown here is not reliable for this run.' }));
    if (n === 1) maskEl.append(` Put ${m.doc_start_token} between two files to see it.`);
    // The model splits documents at its config's document-start id. The server compares that with the tokenizer's
    // <|file_sep|> when it loads a checkpoint; a mismatch is said here, where the split is explained.
    const arch = meta.checkpoint ? meta.checkpoint.arch : null;
    if (arch && arch.doc_start_is_file_sep === false) {
      maskSum.className = 'pm-warn';
      maskFold.open = true;
      maskEl.append(el('span', { class: 'pm-warn', text: ` WARNING: this checkpoint starts a document at token id ${arch.doc_start_id} (${m.doc_start_token || 'no name'}), which is not the tokenizer's <|file_sep|> (id ${arch.file_sep_id}).` }));
    }
  }

  function legendBar(stops, ticks, reverse = false) {
    const bar = el('div', { class: 'legend-bar', style: `background:${cssRamp(stops, reverse)}` });
    const row = el('div', { class: 'legend-ticks' });
    for (const [t, label] of ticks) row.append(el('span', { style: `left:${t * 100}%`, text: label }));
    return [bar, row];
  }
  const tagMeas = () => el('span', { class: 'tag meas', text: 'measured' });
  const tagStruct = () => el('span', { class: 'tag struct', text: 'structural' });

  // What the two whole-run scopes cover: the prompt, or prompt + output when the run generated some.
  const spanText = () => (pm.meta && outputLen(pm.meta) > 0 ? 'prompt + output' : 'prompt');
  function dimNote() {
    const what = pm.scope === 'token' ? `token ${pm.pos}` : pm.scope === 'peak' ? `the max over the ${spanText()}` : `the mean over the ${spanText()}`;
    return `The dimmed neuron field still shows activations (${what}).`;
  }
  function entropyLegend() {
    const mb = pm.info.entropy_max_bits;
    if (!(mb > 0)) {
      return [el('div', { class: 'legend-desc' }, tagMeas(), `Token ${pm.pos} can see only itself (first token of its document), so every head has entropy 0 by construction: heads are drawn grey, not coloured, and there is no scale to show.`)];
    }
    return [...legendBar(RAMPS.ent, [[0, '0 · one token'], [1, `${mb.toFixed(2)} b · uniform`]]),
      el('div', { class: 'legend-desc' }, tagMeas(), `Q-head spheres: entropy of each head's attention from token ${pm.pos}, as a fraction of the maximum log₂(${pm.info.allowed_sources}) = ${mb.toFixed(2)} bits (${pm.info.allowed_sources} visible tokens). Pale gold = focused on one token, blue = spread evenly.`)];
  }

  function renderLegend() {
    [lensBtns, tabBtns].forEach((set) => set.forEach((b, i) => {
      const on = LENSES[i][0] === pm.lens;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    }));
    legBody.replaceChildren();
    const meta = pm.meta;
    const none = el('div', { class: 'legend-desc', text: 'No run yet. Nothing prompt-driven is drawn: neurons are dark and heads are grey until you run a prompt.' });
    if (pm.lens === 'acts') {
      legTitle.textContent = 'SwiGLU activation';
      legUnit.textContent = 'silu(gate)·up';
      if (!meta) { legBody.append(none); return; }
      const sc = actScale(), s = meta.act_scale;
      const ticks = [0, 0.5, 1].map((t) => [t, fmtAct(sc * t * t)]);
      const basis = s.sampled < s.of
        ? `estimated from an even sample of ${s.sampled.toLocaleString('en-US')} of the run's ${s.of.toLocaleString('en-US')} activations`
        : `over all ${s.of.toLocaleString('en-US')} activations of the run`;
      if (pm.scope === 'mean') {
        legBody.append(...legendBar(RAMPS.mag, ticks),
          el('div', { class: 'legend-desc' }, tagMeas(), `Mean |activation| of each neuron over the ${meta.n_tokens} ${spanText()} tokens. Colour and size ∝ √(value / ${fmtAct(sc)}); ${fmtAct(sc)} is the 99.9th percentile of the per-neuron means.`));
      } else {
        legBody.append(
          el('div', { class: 'legend-desc', text: 'positive' }), ...legendBar(RAMPS.pos, ticks),
          el('div', { class: 'legend-desc', text: 'negative' }), ...legendBar(RAMPS.neg, ticks.map(([t, v]) => [t, t ? `−${v}` : v])),
          el('div', { class: 'legend-desc' }, tagMeas(), pm.scope === 'token'
            ? `Input of down_proj at token ${pm.pos}, all ${(L * I).toLocaleString('en-US')} neurons. `
            : `For each neuron, its activation of largest magnitude over the ${meta.n_tokens} tokens (sign kept). `,
          pm.scope === 'token'
            ? `Colour and size ∝ √(|a| / ${fmtAct(sc)}); ${fmtAct(sc)} is the 99.9th percentile of |a|, ${basis}, so stepping tokens keeps one scale. Largest |a| in the run: ${fmtAct(s.max)}.`
            : `Colour and size ∝ √(|a| / ${fmtAct(sc)}); ${fmtAct(sc)} is the 99.9th percentile of these ${(L * I).toLocaleString('en-US')} peaks. This is not the scale of “This token” (${fmtAct(s.p999)}): peaks are the tail of every neuron, and on that scale the upper storeys would all be at the top. Largest |a| in the run: ${fmtAct(s.max)}.`));
      }
      legBody.append(el('div', { class: 'legend-desc' }, tagStruct(), 'Where a neuron sits (radius, angle, height) is still its weight statistics, not its activation. The density slider subsamples weak neurons; strong ones are always drawn. Heads are grey in this lens (see Attention).'));
    } else if (pm.lens === 'attn') {
      legTitle.textContent = 'Attention entropy';
      legUnit.textContent = 'bits / max';
      if (!meta || !pm.info) { legBody.append(none); return; }
      legBody.append(...entropyLegend(),
        el('div', { class: 'legend-desc' }, tagStruct(), `KV diamonds are grey: a run records nothing per KV head. Head sizes, rings and rails still show weight statistics. ${dimNote()}`));
    } else {
      legTitle.textContent = 'Logit lens';
      legUnit.textContent = `top-${pm.labelCount} per layer`;
      if (!meta || !pm.info) { legBody.append(none); return; }
      legBody.append(el('div', { class: 'legend-desc' }, tagMeas(),
        `Labels on the storeys: the ${pm.labelCount} most likely next tokens if the model stopped after that layer (final RMSNorm, then the tied LM head, on the residual stream at token ${pm.pos}). Gold = the model's final answer; ◆ and a gold frame mark the first layer where it is top-1. The last layer is the model's real output. Labels show whole percents`
        + (pm.labelCount < 5 ? ' and only the top 3 in a window this narrow' : '') + '; the panel table has all 5 with finer figures.'),
        el('div', { class: 'legend-desc', text: 'Head colours in this lens: attention entropy.' }), ...entropyLegend(),
        el('div', { class: 'legend-desc' }, tagStruct(), `Reading middle layers this way is an approximation: only the last layer was trained to feed the head. ${dimNote()}`));
    }
  }

  function renderDetail() {
    const act = document.activeElement;
    const keep = act && act.classList && act.classList.contains('pm-hd') ? { l: act.dataset.l, h: act.dataset.h } : null;
    const keepFlow = act && act.classList && act.classList.contains('pm-rf-layer') ? act.dataset.layer : null;
    detailEl.replaceChildren();
    const meta = pm.meta;
    scopeBtns.forEach((b, i) => {
      b.setAttribute('aria-pressed', SCOPES[i][0] === pm.scope ? 'true' : 'false');
      b.textContent = SCOPES[i][1].replace('prompt', spanText());        // the whole-run scopes include output tokens
    });
    if (!meta) {
      detailEl.append(el('div', { class: 'pm-note', text: 'Pick a checkpoint, type or load a prompt, then Run. Until then the tower shows no prompt data.' }));
      return;
    }
    if (pm.lens === 'acts') renderActsDetail();
    else if (pm.lens === 'attn') renderAttnDetail();
    else renderLensDetail();
    if (keepFlow !== null && /^\d+$/.test(keepFlow)) {
      const again = detailEl.querySelector(`.pm-rf-layer[data-layer="${keepFlow}"]`);
      if (again) {
        detailEl.querySelectorAll('.pm-rf-layer').forEach((b) => { b.tabIndex = -1; });
        again.tabIndex = 0; again.focus({ preventScroll: true });
      }
    }
    if (keep) {                                          // the grid was rebuilt: keep the keyboard where it was
      const again = detailEl.querySelector(`.pm-hd[data-l="${keep.l}"][data-h="${keep.h}"]`);
      if (again) {
        detailEl.querySelectorAll('.pm-hd').forEach((b) => { b.tabIndex = -1; });
        again.tabIndex = 0;
        again.focus({ preventScroll: true });
      }
    }
  }

  function renderActsDetail() {
    if (!pm.acts) return;
    const sc = actScale();
    const what = pm.scope === 'token' ? `at token ${pm.pos}` : pm.scope === 'peak' ? `peak over the ${spanText()}` : `mean |a| over the ${spanText()}`;
    const grid = el('div', { id: 'pm-top-neurons' });
    for (const n of topNeurons(pm.acts, I, 8)) {
      grid.append(
        el('button', { text: `L${n.layer}`, title: `Select storey L${n.layer}`, 'aria-label': `Select storey L${n.layer} (neuron ${n.index}, activation ${fmtAct(n.value)})`, onclick: () => host.selectTarget({ kind: 'LAYER', layer: n.layer }, false) }),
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
            class: `pm-hd${f == null ? ' none' : ''}`, 'data-l': l, 'data-h': h, tabindex: on || (!cover.single && l === L - 1 && h === 0) ? '0' : '-1',
            'aria-pressed': on ? 'true' : 'false',
            'aria-label': f == null ? `Layer ${l} head ${h}, entropy not measurable for this token` : `Layer ${l} head ${h}, entropy ${bits.toFixed(2)} bits`,
            title: f == null ? `L${l} head ${h} (KV ${k}) · one visible token: entropy is 0 by construction` : `L${l} head ${h} (KV ${k}) · entropy ${bits.toFixed(2)} of ${mb.toFixed(2)} bits`,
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
    const tick = el('div', { id: 'pm-matrix-tick', title: `token ${pm.pos}`, style: `top:${((pm.pos + 0.5) / meta.n_tokens * 100).toFixed(3)}%` });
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
          : 'Hollow cells: this token sees only itself, so entropy is 0 by construction and is not drawn as a measurement. Pick a later token.' })),
      el('div', {}, el('div', { class: 'sec-title' }, el('span', { text: cover.single ? `Attention matrix · ${cover.label}` : 'Mask the model applied' })),
        el('div', { id: 'pm-matrix-wrap' }, cv, tick), matCap,
        el('div', { class: 'pm-key' },
          el('span', {}, el('i', { class: 'wide', style: `background:${cssRamp(RAMPS.att)}` }), 'weight 0 → 1 (√ scale)'),
          el('span', {}, el('i', { style: `background:${rgbCss(MATRIX_RGB.other.map((v) => v / 255))}` }), 'masked: other document'),
          el('span', {}, el('i', { style: `background:${rgbCss(MATRIX_RGB.future.map((v) => v / 255))}` }), 'masked: future'),
          el('span', {}, el('i', { style: 'background:var(--gold);height:3px;vertical-align:3px' }), 'selected token (row)'))));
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
          const d = describeError(err);
          if (d.status === 410) { staleRun(); return; }
          cap.textContent = `Could not read the head's matrix: ${d.text}`;
          return;
        }
      }
      if (pm.headMatrix.key === key) data = pm.headMatrix.data;
    }
    // More tokens than pixels: max-pool down to the drawn size, so a single strong cell is never dropped by resampling.
    const n = Math.min(T, Math.max(64, Math.floor(detailEl.clientWidth) || 360));
    const pooled = poolMatrix(toks, data, T, n);
    const rowSel = Math.min(n - 1, Math.floor(pm.pos * n / T));
    cv.width = n;
    cv.height = n;
    const ctx = cv.getContext('2d');
    const img = ctx.createImageData(n, n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const o = i * n + j, kind = pooled.kind[o];
        let rgb;
        if (kind === 1) rgb = MATRIX_RGB.future;
        else if (kind === 2) rgb = MATRIX_RGB.other;
        else if (data) { sampleRamp(RAMPS.att, Math.sqrt(Math.max(0, pooled.w[o])), _c); rgb = [_c[0] * 255, _c[1] * 255, _c[2] * 255]; }
        else rgb = MATRIX_RGB.visible;
        const wash = i === rowSel && kind !== 0 ? 1 : 0;       // gold wash on the masked part of the selected row
        img.data[o * 4] = wash ? rgb[0] * 0.55 + 115 : rgb[0];
        img.data[o * 4 + 1] = wash ? rgb[1] * 0.55 + 89 : rgb[1];
        img.data[o * 4 + 2] = wash ? rgb[2] * 0.55 + 48 : rgb[2];
        img.data[o * 4 + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    cv.setAttribute('aria-label', `Attention ${T} by ${T}: rows are the reading token, columns the token read. ${meta.docs.length} document block${meta.docs.length === 1 ? '' : 's'} on the diagonal.`);
    cap.textContent = `${T} × ${T}: row = the token reading, column = the token read (0 at top-left). `
      + (n < T ? `Drawn at ${n} × ${n}: each pixel is the largest weight among the cells it covers. ` : '')
      + (data ? 'Each row sums to 1 over its visible columns. ' : 'Blue = visible. Pick a head to fill it with that head\'s weights. ')
      + (meta.docs.length > 1 ? 'The purple blocks below the diagonal are earlier documents the mask hides. ' : '')
      + 'The gold tick marks the selected token\'s row. Click a row to select that token.';
  }

  let residualOpen = true;
  function renderLensDetail() {
    const info = pm.info;
    if (!info) return;
    const tq = pm.meta.tokens[pm.pos];
    const f = info.final;
    const flow = residualFlowModel(info, { layers: L, pos: pm.pos, runId: pm.meta.run_id });
    const flowPanel = residualFlowElement(flow, { open: residualOpen,
      selectedLayer: Number.isInteger(host.state.selected?.layer) ? host.state.selected.layer : null,
      onLayer: (layer) => host.selectTarget({ kind: 'LAYER', layer }, false),
      onToggle: (open) => { residualOpen = open; } });
    const table = el('div', { id: 'pm-lens-table' });
    for (const row of lensRows(info)) {
      const cells = el('div', { class: `row${row.firstTop1 ? ' first' : ''}` });
      row.top.forEach((t, k) => {
        cells.append(el('span', { class: `chip${k === 0 ? ' top' : ''}${t.isAnswer ? ' ans' : ''}`, title: `token id ${t.id} · p = ${t.p}` },
          chipText(clip(t.text, 14)), ' ', el('small', { text: fmtP(t.p) })));
      });
      if (row.firstTop1) cells.append(el('span', { class: 'mark', text: `◆ the final answer is top-1 here for the first time${row.stableFrom ? ' and stays top-1' : ''}` }));
      else if (row.stableFrom) cells.append(el('span', { class: 'mark', text: '◇ stays top-1 from here to the output' }));
      table.append(el('span', { class: 'lab', text: row.label, title: row.stream === 0 ? 'token embedding, before layer 0' : `residual stream after layer ${row.stream - 1}` }), cells);
    }
    detailEl.append(
      el('div', { class: 'pm-note' }, `After token ${pm.pos} “${clip(chipText(tq.shown), 20)}” the model's output is `, el('b', { text: `“${chipText(clip(f.text, 24))}” (${fmtP(f.p)})` }),
        `. It first becomes top-1 at ${streamLabel(f.first_top1_stream)}`
        + (f.stable_top1_stream === f.first_top1_stream ? ' and stays there.' : `, drops out again, and stays top-1 from ${streamLabel(f.stable_top1_stream)}.`)),
      flowPanel,
      el('div', {}, el('div', { class: 'sec-title' }, el('span', { text: 'Top-5 after each layer (output at the top)' })), table,
        el('div', { class: 'pm-note', text: 'emb = the token embedding before layer 0. Gold = the final answer wherever it appears. ⏎ newline, · space inside a token, ␣ a single space, ⇥ tab.' })));
  }

  function refresh() {
    lensGroup.visible = pm.on && pm.lens === 'lens' && !!pm.info;
    actUniforms.uLensDim.value = pm.lens === 'acts' ? 1.0 : 0.3;      // the field steps back behind heads / labels
    requestRender();
    scopeBlock.style.display = pm.lens === 'acts' ? '' : 'none';
    renderLegend();
    paintStrip();
    renderChosen();
    renderDetail();
    host.redraw();                 // re-runs updateAttentionHeads, which calls headColorHook
  }

  function onSelectionChanged() {
    if (pm.lens === 'attn') { paintStrip(); renderDetail(); }
    else if (pm.lens === 'lens') renderDetail();
  }

  function setLens(id) {
    if (!LENSES.some((l) => l[0] === id)) return;
    pm.lens = id;
    refresh();
  }

  async function setScope(id) {
    if (!SCOPES.some((s) => s[0] === id) || id === pm.scope) return;
    if (!pm.meta) { pm.scope = id; refresh(); return; }
    // Its own counter: a scope change never cancels a token read that is in flight (and the other way round).
    const sseq = ++pm.scopeSeq, at = pm.pos;
    try {
      const arr = await fetchActs(id, at);
      if (sseq !== pm.scopeSeq) return;
      pm.scope = id;                                     // only once its data is here: label and field change together
      if (pm.pending != null || pm.pos !== at || !pm.info) {
        // a token read started or finished meanwhile with the old scope: read that token again in the new one
        refresh();
        await selectToken(pm.pending ?? pm.pos, false);
        return;
      }
      applyActs(arr, id, at);
      clearError('read');
    } catch (err) {
      if (sseq !== pm.scopeSeq) return;
      const d = describeError(err);
      if (d.status === 410) { staleRun(); return; }
      setStatus(`Could not read activations: ${d.text}. Still showing “${SCOPES.find((s) => s[0] === pm.scope)[1]}”.`, true, 'read');
    }
    refresh();
  }

  function setOn(on) {
    on = !!on;
    if (on === pm.on) return;                            // nothing to enter or to restore twice
    pm.on = on;
    document.body.classList.toggle('pm-on', on);
    lensBlock.style.display = on ? '' : 'none';
    btnOpen.classList.toggle('active', on);
    btnOpen.setAttribute('aria-pressed', on ? 'true' : 'false');
    if (!modes) btnOpen.textContent = on ? '✕ Exit prompt' : '▶ Prompt';
    host.headColorHook = on ? headColorHook : null;
    syncNeuronVisibility();
    quietWeightLayers(on);
    if (on) {
      const sel = host.state.selected;
      pm.entrySel = sel ? { ...sel } : null;
      pm.selKey = '';
      if (pm.meta && host.timeline) {                               // a run is on show: its positions must not morph away
        if (!pm.savedTimeline) pm.savedTimeline = host.timeline.save();   // so that Exit resumes playback
        host.timeline.pause();
      }
      loadStatus();
      pm.statusTimer = setInterval(() => { if (!pm.busy && !pm.status) loadStatus(); }, 5000);
      syncMarks();                                                  // a comparison's markers come back with the mode
      if (cmp.job && cmp.job.state === 'running') pollCompare();    // and its progress is followed again
      renderStrip();
      markStrip(false);
      updateGeometryNote();
      refresh();
      txt.focus();
    } else {
      stopPlay();
      clearInterval(pm.statusTimer);
      if (cmp.timer) { clearInterval(cmp.timer); cmp.timer = 0; }   // the job goes on on the server; nothing here follows it
      syncMarks();                                                  // the timeline gets its markers taken off
      lensGroup.visible = false;
      requestRender();
      // put back what prompt mode changed on the page: the selection it was opened with and the timeline
      const sel = host.state.selected;
      const same = (a, b) => (!a && !b) || (!!a && !!b && a.kind === b.kind && a.layer === b.layer && a.head === b.head);
      if (!same(sel, pm.entrySel)) host.selectTarget(pm.entrySel, false);
      if (pm.savedTimeline && host.timeline) host.timeline.restore(pm.savedTimeline);   // also releases the hold
      pm.savedTimeline = null;
      host.redraw();
      btnOpen.focus();
    }
  }

  // Scripted access for screenshots and tests of the page (the page itself does not use it).
  window.__orreryPrompt = {
    open: () => setOn(true), close: () => setOn(false),
    setText: (s) => { txt.value = String(s); syncContext(); }, setContext, run, selectToken: (i) => selectToken(i, false),
    setLens, setScope, setGen, playOutput: (rate) => playOutput(rate), stopPlay: () => stopPlay(),
    setOutputOpen: (open) => { outBlock.open = !!open; saveOutOpen(storage, !!open); },
    compare: {
      open: (open = true) => openCompare(open), setForm: setCompareForm, useSelected, start: startCompare, cancel: cancelCompare,
      poll: pollCompare, openResult,
      setSubset: (names) => { cmp.subset = Array.isArray(names) ? names.map(String) : null; renderCompareCkpts(); },
      state: () => ({ form: { ...cmp.form }, sel: cmp.sel ? { pos: cmp.sel.pos, id: cmp.sel.id } : null, subset: cmp.subset ? [...cmp.subset] : null, job: cmp.job, running: cmpRunning(), polling: !!cmp.timer, progress: cmpProgress.textContent, tick: cmpTick.textContent, lost: cmp.lost, fails: cmp.fails }),
    },
    state: () => ({
      on: pm.on, lens: pm.lens, scope: pm.scope, pos: pm.pos, busy: pm.busy, run_id: pm.meta ? pm.meta.run_id : null, status: statusEl.textContent,
      context: pm.context, effectiveText: contextualPrompt(txt.value, pm.context), runContext: pm.runContext,
      playing: !!pm.play, prompt_len: pm.meta ? promptLen(pm.meta) : 0, output_len: outputLen(pm.meta), gen: { ...pm.gen },
    }),
  };

  syncContext();
  syncRunButton();
  syncCompareForm();
  renderCompareCkpts();
  syncPlay();
  renderLegend();
  renderDetail();
  host.onFrame = frame;
  // After a lost graphics context the browser hands back empty 2-D canvases. Prompt mode has one: the attention
  // matrix, which is drawn again on a fresh canvas. Everything else in the panel (the output, the comparison
  // table, the legends) is DOM text and CSS, the lens labels are textures held as pixels, and the comparison
  // markers are redrawn by the page with its timeline. Called once per recovery by the page (repaintPanels).
  host.repaint = () => { if (pm.on && pm.meta && pm.lens === 'attn') renderDetail(); };
  requestRender();
}

if (typeof window !== 'undefined' && window.__orreryPromptHost) boot(window.__orreryPromptHost);
