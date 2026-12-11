// Unit tests for the pure half of the Neural Cathedral's prompt mode (orrery-zero/ops/neural_map/prompt_mode.js).
//
// The file is an ES module whose first half touches neither the DOM nor three.js; boot() only runs when the page
// has published window.__orreryPromptHost. It is imported here from a temporary .mjs copy so that the test does
// not depend on how a given Node version treats ES syntax in a .js file: what is tested is the code the page runs.
//
// Run: node --test orrery/tests/js/prompt_mode.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(HERE, '..', '..', '..', 'orrery-zero', 'ops', 'neural_map', 'prompt_mode.js');
const source = fs.readFileSync(SRC, 'utf8');
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'orrery-prompt-mode-'));
const tmpFile = path.join(tmpDir, 'prompt_mode.mjs');
fs.writeFileSync(tmpFile, source);
const P = await import(pathToFileURL(tmpFile).href);
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) <= eps, `${a} != ${b}`);

function halfBits(v) {                      // float32 -> binary16 for values exactly representable as a normal binary16
  const f32 = new Float32Array([v]), u = new Uint32Array(f32.buffer)[0];
  const s = (u >>> 16) & 0x8000, e = ((u >>> 23) & 0xff) - 127 + 15, m = u & 0x7fffff;
  if (v === 0) return s;
  if (e <= 0 || e >= 31 || (m & 0x1fff)) throw new Error(`${v} is not an exact normal binary16 value`);
  return s | (e << 10) | (m >>> 13);
}
function halfBuffer(values) {
  const buf = new ArrayBuffer(values.length * 2), dv = new DataView(buf);
  values.forEach((v, i) => dv.setUint16(i * 2, halfBits(v), true));
  return buf;
}

// A lost graphics context empties a canvas that a texture uses as its source, and three.js would upload it again
// blank. The page's canvasTexture() (published on the host) holds the painted pixels instead.
test('no texture of prompt mode keeps a canvas as its source', () => {
  assert.doesNotMatch(source, /new THREE\.CanvasTexture\(/);
  assert.match(source, /const tex = host\.canvasTexture\(cv\);/);
});

test('importing the module outside the page does nothing (no window, no boot)', () => {
  assert.equal(typeof globalThis.window, 'undefined');
  assert.equal(typeof P.decodeHalf, 'function');
});

test('decodeHalf: exact values, sign, little-endian, and non-finite decodes to 0', () => {
  const vals = [0, 1, -1, 0.5, -2.75, 1984, 98.5, 0.0078125];
  const out = P.decodeHalf(halfBuffer(vals), vals.length);
  vals.forEach((v, i) => assert.equal(out[i], v));
  const buf = new ArrayBuffer(4), dv = new DataView(buf);
  dv.setUint16(0, 0x7c00, true);            // +inf
  dv.setUint16(2, 0x7e00, true);            // NaN
  assert.deepEqual(Array.from(P.decodeHalf(buf, 2)), [0, 0]);
});

test('decodeHalf refuses a buffer of the wrong size instead of padding or truncating', () => {
  assert.throws(() => P.decodeHalf(new ArrayBuffer(6), 4), /expected 8 bytes, got 6/);
  assert.throws(() => P.decodeHalf(new ArrayBuffer(10), 4), /expected 8 bytes, got 10/);
  assert.throws(() => P.decodeHalf('nope', 1), /binary/);
});

test('sampleRamp hits its stops, clamps, and treats a non-number as 0', () => {
  for (const stops of Object.values(P.RAMPS)) {
    assert.equal(stops[0][0], 0);
    assert.equal(stops[stops.length - 1][0], 1);
    for (const s of stops) {
      const c = P.sampleRamp(stops, s[0]);
      near(c[0], s[1]); near(c[1], s[2]); near(c[2], s[3]);
    }
    assert.deepEqual(P.sampleRamp(stops, -3), P.sampleRamp(stops, 0));
    assert.deepEqual(P.sampleRamp(stops, 7), P.sampleRamp(stops, 1));
    assert.deepEqual(P.sampleRamp(stops, NaN), P.sampleRamp(stops, 0));
  }
  const mid = P.sampleRamp([[0, 0, 0, 0], [1, 1, 0.5, 0]], 0.5);
  near(mid[0], 0.5); near(mid[1], 0.25);
});

test('glslRamp and cssRamp are generated from the same stops', () => {
  const g = P.glslRamp('rampPos', P.RAMPS.pos);
  assert.match(g, /^vec3 rampPos\(float t\) \{/);
  assert.equal((g.match(/mix\(/g) || []).length, P.RAMPS.pos.length - 1);
  assert.doesNotMatch(g.replace('vec3 rampPos(float t)', ''), /(?<![\w.])\d+(?![\w.])/, 'GLSL float literals need a decimal point');
  const c = P.cssRamp(P.RAMPS.ent);
  assert.match(c, /^linear-gradient\(90deg, rgb\(255, 245, 199\) 0%/);
  assert.match(c, /100%\)$/);
});

test('actT is the shader mapping: sqrt(|a| / scale), clamped, 0 without a scale', () => {
  near(P.actT(25, 100), 0.5);
  near(P.actT(-25, 100), 0.5);
  assert.equal(P.actT(1e9, 100), 1);
  assert.equal(P.actT(5, 0), 0);
  assert.equal(P.actT(NaN, 100), 0);
  assert.match(source, /float t = sqrt\(clamp\(abs\(aAct\) \/ max\(uActScale, 1e-6\), 0\.0, 1\.0\)\)/);
});

test('entropyFrac: a token that sees only itself has no measurable entropy', () => {
  assert.equal(P.entropyFrac(0, 0), null);
  assert.equal(P.entropyFrac(1.5, 0), null);
  assert.equal(P.entropyFrac(NaN, 3), null);
  near(P.entropyFrac(1.5, 3), 0.5);
  assert.equal(P.entropyFrac(3.2, 3), 1);
});

test('topNeurons ranks by magnitude and keeps the sign and the layer / index', () => {
  const arr = new Float32Array(3 * 4);
  arr[1] = 2; arr[6] = -9; arr[11] = 5; arr[4] = 0.5;
  assert.deepEqual(P.topNeurons(arr, 4, 3), [
    { layer: 1, index: 2, value: -9 }, { layer: 2, index: 3, value: 5 }, { layer: 0, index: 1, value: 2 },
  ]);
  assert.equal(P.topNeurons(arr, 4, 50).length, 12);
});

test('activeShare counts |a| above the threshold per layer', () => {
  const arr = new Float32Array([0, 3, -3, 0.1, 0, 0, 0, -8]);
  assert.deepEqual(Array.from(P.activeShare(arr, 2, 4, 1)), [0.5, 0.25]);
});

const TOKS = [0, 0, 0, 1, 1].map((doc, i) => ({ i, doc }));

test('blockReason: causal AND same document', () => {
  assert.equal(P.blockReason(TOKS, 4, 4), null);
  assert.equal(P.blockReason(TOKS, 4, 3), null);
  assert.equal(P.blockReason(TOKS, 4, 2), 'other document');
  assert.equal(P.blockReason(TOKS, 3, 0), 'other document');
  assert.equal(P.blockReason(TOKS, 1, 2), 'future');
  assert.equal(P.blockReason(TOKS, 2, 3), 'future');           // future wins over "other document"
  assert.equal(P.blockReason(TOKS, 2, 0), null);
});

test('headsForSelection: one head, the 4 query heads of a KV head, a layer, or everything', () => {
  const all = P.headsForSelection(null, 20, 16, 4);
  assert.equal(all.list.length, 320);
  assert.equal(all.single, null);
  const q = P.headsForSelection({ kind: 'Q', layer: 12, head: 5 }, 20, 16, 4);
  assert.deepEqual(q.list, [[12, 5]]);
  assert.deepEqual(q.single, { layer: 12, head: 5 });
  const kv = P.headsForSelection({ kind: 'KV', layer: 3, head: 2 }, 20, 16, 4);
  assert.deepEqual(kv.list, [[3, 8], [3, 9], [3, 10], [3, 11]]);
  const lay = P.headsForSelection({ kind: 'LAYER', layer: 7 }, 20, 16, 4);
  assert.equal(lay.list.length, 16);
  assert.ok(lay.list.every(([l]) => l === 7));
  // an out-of-range selection is not trusted
  assert.equal(P.headsForSelection({ kind: 'Q', layer: 99, head: 0 }, 20, 16, 4).list.length, 320);
  assert.equal(P.headsForSelection({ kind: 'Q', layer: 2, head: 99 }, 20, 16, 4).list.length, 16);
});

test('meanAttention averages the listed heads only', () => {
  const T = 3, heads = 2;                      // rows [layers = 2, heads = 2, T = 3]
  const rows = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0.5, 0.5, 0]);
  assert.deepEqual(Array.from(P.meanAttention(rows, heads, T, [[0, 0], [0, 1]])), [0.5, 0.5, 0]);
  assert.deepEqual(Array.from(P.meanAttention(rows, heads, T, [[1, 1]])), [0.5, 0.5, 0]);
  assert.deepEqual(Array.from(P.meanAttention(rows, heads, T, [])), [0, 0, 0]);
});

test('formatters', () => {
  assert.equal(P.fmtP(1), '100%');
  assert.equal(P.fmtP(0.9996), '100%');
  assert.equal(P.fmtP(0.664), '66%');
  assert.equal(P.fmtP(0.058), '5.8%');
  assert.equal(P.fmtP(0.0004), '<0.1%');
  assert.equal(P.fmtP(undefined), '?');
  assert.equal(P.fmtPShort(0.664), '66%');
  assert.equal(P.fmtPShort(0.004), '<1%');
  assert.equal(P.fmtPShort(0.999), '100%');
  assert.equal(P.fmtPShort(NaN), '?');
  assert.equal(P.fmtAct(-532.2), '−532');
  assert.equal(P.fmtAct(24.63), '24.6');
  assert.equal(P.fmtAct(0.226), '0.23');
  assert.equal(P.fmtAct(Infinity), '?');
  assert.equal(P.clip('fibonacci', 5), 'fibo…');
  assert.equal(P.clip('ab', 5), 'ab');
  assert.equal(P.clip(null, 5), '');
  assert.equal(P.clip('😀😀😀😀', 3), '😀😀…');
  assert.equal(P.streamLabel(0), 'emb');
  assert.equal(P.streamLabel(20), 'L19');
});

const INFO = {
  final: { id: 7, text: 'x', p: 0.9, first_top1_stream: 1, stable_top1_stream: 2 },
  lens: [
    { stream: 0, top: [{ id: 3, text: 'a', p: 0.5 }, { id: 7, text: 'x', p: 0.2 }], final_p: 0.2, final_rank: 1 },
    { stream: 1, top: [{ id: 7, text: 'x', p: 0.6 }, { id: 3, text: 'a', p: 0.1 }], final_p: 0.6, final_rank: 0 },
    { stream: 2, top: [{ id: 7, text: 'x', p: 0.9 }, { id: 3, text: 'a', p: 0.05 }], final_p: 0.9, final_rank: 0 },
  ],
};

test('lensRows: output first, the answer flagged wherever it appears, first top-1 and stable-from marked', () => {
  const rows = P.lensRows(INFO);
  assert.deepEqual(rows.map((r) => r.label), ['L1', 'L0', 'emb']);
  assert.deepEqual(rows.map((r) => r.firstTop1), [false, true, false]);
  assert.deepEqual(rows.map((r) => r.stableFrom), [true, false, false]);
  assert.deepEqual(rows[2].top.map((t) => t.isAnswer), [false, true]);
  assert.equal(rows[2].answerRank, 1);
  assert.equal(INFO.lens[0].stream, 0, 'the payload is not reordered in place');
});

test('declutter: shown labels are at least a gap apart, priorities first, off-screen ones never', () => {
  const ys = [0, 0.05, 0.1, 0.15, NaN, 0.9];
  const show = P.declutter(ys, 0.08, [1]);
  assert.equal(show[1], true);
  assert.equal(show[4], false);
  assert.equal(show[5], true);
  const shown = ys.filter((_, i) => show[i]);
  for (let a = 0; a < shown.length; a++) for (let b = a + 1; b < shown.length; b++) assert.ok(Math.abs(shown[a] - shown[b]) >= 0.08);
  assert.deepEqual(P.declutter([0, 1, 2], 0.5, [-1, 99]), [true, true, true]);
});

const META = {
  run_id: 'abc', n_tokens: 2, tokens: [{}, {}], n_tokens_full: 2, truncated: false,
  shapes: { layers: 20, intermediate: 5632, q_heads: 16, streams: 21, top_k: 5 },
  timing: { load_s: 0, forward_s: 0.152, lens_s: 0.18, total_s: 0.4, threads: 4, device: 'cpu', precision: 'bf16' },
};
const ARCH = { layers: 20, intermediate: 5632, qHeads: 16 };

test('validateRun: a run of another architecture is refused with the reason', () => {
  assert.equal(P.validateRun(META, ARCH), '');
  assert.match(P.validateRun({ ...META, shapes: { ...META.shapes, layers: 4 } }, ARCH), /4 layers/);
  assert.match(P.validateRun({ ...META, shapes: { ...META.shapes, streams: 20 } }, ARCH), /stream count/);
  assert.match(P.validateRun({ ...META, n_tokens: 3 }, ARCH), /token list/);
  assert.match(P.validateRun(null, ARCH), /run id/);
  assert.match(P.validateRun({ ...META, run_id: 5 }, ARCH), /run id/);
});

test('timingText states the measured times and whether the model had to be loaded', () => {
  assert.equal(P.timingText(META), '2 tokens · forward 0.15 s · lens 0.18 s · total 0.4 s, model already in memory · cpu, 4 threads, bf16');
  assert.match(P.timingText({ ...META, timing: { ...META.timing, load_s: 6.99 } }), /model load 7\.0 s/);
});

test('sample prompts: the two-file one is split by the separator it is given', () => {
  assert.match(P.SAMPLE_PROMPTS.function, /^def fibonacci/);
  const two = P.SAMPLE_PROMPTS.twoFiles('<SEP>');
  assert.equal(two.split('<SEP>').length, 2);
});

test('page wiring: dynamic text never goes through innerHTML, and the POST carries the CSRF token', () => {
  assert.doesNotMatch(source, /innerHTML|insertAdjacentHTML|outerHTML|document\.write/);
  assert.match(source, /'X-Orrery-Token': tok/);
  assert.match(source, /method: 'POST'/);
  assert.equal((source.match(/method: '/g) || []).length, 1, 'exactly one non-GET request: the run');
  assert.match(source, /if \(typeof window !== 'undefined' && window\.__orreryPromptHost\) boot\(/);
});

test('the signed activation ramps keep their hue at the top, and the entropy ramp ends in a readable blue', () => {
  const pos = P.sampleRamp(P.RAMPS.pos, 1), neg = P.sampleRamp(P.RAMPS.neg, 1), ent = P.sampleRamp(P.RAMPS.ent, 1);
  assert.ok(pos[0] - pos[2] > 0.5, 'strong positive stays warm (not white)');
  assert.ok(neg[2] - neg[0] > 0.5, 'strong negative stays blue (not white)');
  assert.ok(ent[2] > 0.9 && ent[1] >= 0.45, 'diffuse attention is a bright blue, not near-black indigo');
});

test('chipText: a lone space is an open box, an empty token is marked, everything else is unchanged', () => {
  assert.equal(P.chipText('·'), '␣');
  assert.equal(P.chipText('··'), '··');
  assert.equal(P.chipText('·f'), '·f');
  assert.equal(P.chipText(''), '∅');
  assert.equal(P.chipText(null), '∅');
});

test('describeError tells an HTTP answer from no answer at all', () => {
  const gone = new P.HttpError(410, 'that run is no longer held');
  assert.deepEqual(P.describeError(gone), { kind: 'http', status: 410, text: 'that run is no longer held' });
  assert.equal(P.describeError(new TypeError('Failed to fetch')).kind, 'network');
  assert.equal(P.describeError(new TypeError('Failed to fetch')).status, 0);
  assert.deepEqual(P.describeError(new Error('expected 8 bytes, got 6')), { kind: 'other', status: 0, text: 'expected 8 bytes, got 6' });
  assert.equal(P.describeError('boom').text, 'boom');
});

test('lensLabelCount and truncationText', () => {
  assert.equal(P.lensLabelCount(1600), 5);
  assert.equal(P.lensLabelCount(1500), 5);
  assert.equal(P.lensLabelCount(1366), 3);
  assert.equal(P.lensLabelCount(undefined), 5);
  assert.equal(P.truncationText({ truncated: false, n_tokens: 5, n_tokens_full: 5 }), '');
  assert.equal(P.truncationText(null), '');
  assert.match(P.truncationText({ truncated: true, n_tokens: 512, n_tokens_full: 627 }), /^TRUNCATED: the prompt is 627 tokens; only the first 512 ran\./);
});

test('matrix colours: "future" is a neutral grey that cannot be mistaken for weight 0', () => {
  const [r, g, b] = P.MATRIX_RGB.future;
  assert.ok(Math.max(r, g, b) - Math.min(r, g, b) <= 16, 'neutral');
  const floor = P.sampleRamp(P.RAMPS.att, 0).map((v) => v * 255);
  const dist = Math.hypot(r - floor[0], g - floor[1], b - floor[2]);
  assert.ok(dist >= 25, `future grey must differ from the ramp floor (distance ${dist.toFixed(1)})`);
  assert.notDeepEqual(P.MATRIX_RGB.future, P.MATRIX_RGB.other);
});

test('poolMatrix: identity at full size; pooled cells keep the largest visible weight and the mask kind', () => {
  // 4 tokens, two documents of two: rows 2-3 cannot see columns 0-1
  const toks = [0, 0, 1, 1].map((doc, i) => ({ i, doc }));
  const data = new Float32Array([
    1, 0, 0, 0,
    0.25, 0.75, 0, 0,
    0, 0, 1, 0,
    0, 0, 0.1, 0.9,
  ]);
  const full = P.poolMatrix(toks, data, 4, 4);
  assert.deepEqual(Array.from(full.kind), [0, 1, 1, 1, 0, 0, 1, 1, 2, 2, 0, 1, 2, 2, 0, 0]);
  assert.equal(full.w[0], 1);
  assert.equal(full.w[4], 0.25);
  assert.equal(full.w[5], 0.75);
  assert.equal(full.w[1], -1, 'a masked cell has no weight at all');
  const half = P.poolMatrix(toks, data, 4, 2);
  assert.deepEqual(Array.from(half.kind), [0, 1, 2, 0], 'visible wins, then other-document, then future');
  assert.equal(half.w[0], 1, 'max, not mean: a single strong cell survives pooling');
  assert.equal(half.w[3], 1, "rows 2-3 x columns 2-3 hold 1, 0.1 and 0.9: the largest is kept");
  assert.equal(half.w[1], -1);
  const maskOnly = P.poolMatrix(toks, null, 4, 4);
  assert.equal(maskOnly.w[0], 0);
  assert.deepEqual(Array.from(maskOnly.kind), Array.from(full.kind));
});

test('the activation field uses the weight field\'s position formula (index.html), line for line', () => {
  const index = fs.readFileSync(path.resolve(path.dirname(SRC), 'index.html'), 'utf8');
  const a = index.indexOf('const neuronMat = new THREE.ShaderMaterial('), b = index.indexOf('const neuronPoints = new THREE.Points(');
  assert.ok(a > 0 && b > a, 'the neuron shader block of index.html was found');
  const shader = index.slice(a, b);
  const m = source.match(/\/\/ position-formula:begin\r?\n([\s\S]*?)\/\/ position-formula:end/);
  assert.ok(m, 'prompt_mode.js marks its copy of the position formula');
  const norm = (line) => line.trim().replace(/consts\./g, '').replace(/\s+/g, ' ');
  // the literals are printed by fx(): the same function on both sides, or equal formulas could still print differently
  const fxDef = 'const fx = (n) => Number(n).toFixed(4);';
  assert.ok(index.includes(fxDef), 'index.html formats shader literals with fx()');
  assert.ok(source.includes(fxDef), 'prompt_mode.js formats shader literals with the same fx()');
  const mine = m[1].split(/\r?\n/).map(norm).filter(Boolean);
  const names = ['energy', 'gcos', 'ang', 'eNorm', 'h2', 'rBase', 'aFinal', 'y'];
  assert.deepEqual(mine.map((l) => l.match(/^float (\w+) =/)[1]), names);
  for (const name of names) {
    const theirs = shader.split(/\r?\n/).map(norm).filter((l) => new RegExp(`^float ${name} =`).test(l));
    assert.equal(theirs.length, 1, `index.html defines ${name} once in the neuron shader`);
    assert.equal(mine.find((l) => l.startsWith(`float ${name} =`)), theirs[0], `${name} drifted between index.html and prompt_mode.js`);
  }
  // both draw the point at (cos(aFinal) * r, y, sin(aFinal) * r); index.html adds its wobble to r, prompt mode does not
  assert.match(shader, /vec4\(cos\(aFinal\) \* r, y, sin\(aFinal\) \* r, 1\.0\)/);
  assert.match(source, /vec4\(cos\(aFinal\) \* rBase, y, sin\(aFinal\) \* rBase, 1\.0\)/);
});

test('quantileAbs: nearest-rank quantile of magnitudes', () => {
  assert.equal(P.quantileAbs(new Float32Array([]), 0.999), 0);
  assert.equal(P.quantileAbs(new Float32Array([-4, 1, -2, 3]), 1), 4);
  assert.equal(P.quantileAbs(new Float32Array([-4, 1, -2, 3]), 0.5), 2);
  assert.equal(P.quantileAbs(new Float32Array([-4, 1, -2, 3]), 0), 1);
  const big = new Float32Array(1000).fill(1);
  big[7] = -50;                                             // one outlier in a thousand
  assert.equal(P.quantileAbs(big, 0.999), 1, 'the 99.9th percentile ignores a single outlier in 1000');
  assert.equal(P.quantileAbs(big, 1), 50);
  assert.deepEqual(Array.from(big.slice(6, 9)), [1, -50, 1], 'the input is not reordered');
});

// ---- generated output -------------------------------------------------------------------------------------
const tok = (i, extra = {}) => ({ i, id: 40 + i, text: `t${i}`, shown: `t${i}`, doc: 0, pos: i, doc_start: false, ...extra });
const genOf = (i, extra = {}) => ({
  from_pos: i - 1, p: 0.5, rank: 0, mode: 'greedy', p_sampling: null,
  top: [0, 1, 2, 3, 4].map((k) => ({ id: 40 + i + k, text: `t${i + k}`, p: 0.5 / (k + 1), p_sampling: null, chosen: k === 0 })),
  ...extra,
});
const OUT_META = {
  ...META, n_tokens: 5, prompt_len: 2, output_len: 3, stop_reason: 'max_new_tokens',
  checkpoint: { name: '1b-stage-4.28B' },
  mask: { doc_start_token: '<|file_sep|>' },
  generation: { max_new_tokens: 3, budget: 3, temperature: 0, top_p: 1, seed: null, mode: 'greedy', trace_check: { top1_match: true, max_abs_dp: 0 } },
  output: { start: 2, text: 't2 t3 t4', ids: [42, 43, 44], stop_token_included: false },
  tokens: [tok(0), tok(1), tok(2, { output: true, gen: genOf(2) }), tok(3, { output: true, gen: genOf(3) }), tok(4, { output: true, gen: genOf(4) })],
  timing: { ...META.timing, generate_s: 1.234, trace_s: 0.33, tokens_per_s: 2.43, total_s: 1.9 },
};

test('promptLen / outputLen / isOutput: a run without the fields is all prompt', () => {
  assert.equal(P.promptLen(META), 2);
  assert.equal(P.outputLen(META), 0);
  assert.equal(P.isOutput(META, 1), false);
  assert.equal(P.promptLen(OUT_META), 2);
  assert.equal(P.outputLen(OUT_META), 3);
  assert.deepEqual([0, 1, 2, 3, 4, 5].map((i) => P.isOutput(OUT_META, i)), [false, false, true, true, true, false]);
  assert.equal(P.promptLen(null), 0);
  assert.equal(P.outputLen(null), 0);
});

test('normalizeGen: defaults, clamping to the server limits, strings from controls, junk ignored', () => {
  assert.deepEqual(P.GEN_DEFAULTS, { max_new_tokens: 48, temperature: 0, top_p: 1, seed: null, rate: 2 });
  assert.deepEqual(P.normalizeGen(null), P.GEN_DEFAULTS);
  assert.deepEqual(P.normalizeGen({}), P.GEN_DEFAULTS);
  assert.deepEqual(P.normalizeGen({ max_new_tokens: '120', temperature: '0.8', top_p: '0.95', seed: '7', rate: '4' }),
    { max_new_tokens: 120, temperature: 0.8, top_p: 0.95, seed: 7, rate: 4 });
  assert.equal(P.normalizeGen({ max_new_tokens: 999 }).max_new_tokens, 256);
  assert.equal(P.normalizeGen({ max_new_tokens: -5 }).max_new_tokens, 0);
  assert.equal(P.normalizeGen({ max_new_tokens: 12.6 }).max_new_tokens, 13);
  assert.equal(P.normalizeGen({ max_new_tokens: 'abc' }).max_new_tokens, 48);
  assert.equal(P.normalizeGen({ max_new_tokens: 0 }).max_new_tokens, 0, '0 is a value, not "missing"');
  assert.equal(P.normalizeGen({ temperature: 9 }).temperature, 5);
  assert.equal(P.normalizeGen({ temperature: -1 }).temperature, 0);
  assert.equal(P.normalizeGen({ temperature: NaN }).temperature, 0);
  assert.equal(P.normalizeGen({ top_p: 0 }).top_p, 0.01);
  assert.equal(P.normalizeGen({ top_p: 3 }).top_p, 1);
  assert.equal(P.normalizeGen({ seed: '' }).seed, null);
  assert.equal(P.normalizeGen({ seed: null }).seed, null);
  assert.equal(P.normalizeGen({ seed: -3 }).seed, 0);
  assert.equal(P.normalizeGen({ seed: 2 ** 40 }).seed, 4294967295);
  assert.equal(P.normalizeGen({ rate: 3 }).rate, 2, 'only the offered rates');
});

test('loadGen / saveGen: settings round-trip through storage; no storage or bad JSON gives the defaults', () => {
  const data = {};
  const storage = { getItem: (k) => (k in data ? data[k] : null), setItem: (k, v) => { data[k] = String(v); } };
  assert.deepEqual(P.loadGen(storage), P.GEN_DEFAULTS);
  assert.equal(P.saveGen(storage, { max_new_tokens: 96, temperature: 0.7, top_p: 0.9, seed: 11, rate: 8 }), true);
  assert.deepEqual(JSON.parse(data[P.GEN_STORE_KEY]), { max_new_tokens: 96, temperature: 0.7, top_p: 0.9, seed: 11, rate: 8 });
  assert.deepEqual(P.loadGen(storage), { max_new_tokens: 96, temperature: 0.7, top_p: 0.9, seed: 11, rate: 8 });
  data[P.GEN_STORE_KEY] = '{not json';
  assert.deepEqual(P.loadGen(storage), P.GEN_DEFAULTS);
  data[P.GEN_STORE_KEY] = '{"max_new_tokens":100000,"temperature":"x"}';
  assert.deepEqual(P.loadGen(storage), { ...P.GEN_DEFAULTS, max_new_tokens: 256 }, 'a stored value is normalised like any other');
  assert.deepEqual(P.loadGen(null), P.GEN_DEFAULTS);
  assert.equal(P.saveGen(null, P.GEN_DEFAULTS), false);
  assert.equal(P.saveGen({ setItem() { throw new Error('quota'); } }, P.GEN_DEFAULTS), false);
});

test('genRequest: greedy sends no top-p or seed; a sampled run sends them, and no seed when it is left to the server', () => {
  assert.deepEqual(P.genRequest(P.GEN_DEFAULTS), { max_new_tokens: 48, temperature: 0 });
  assert.deepEqual(P.genRequest({ max_new_tokens: 0, temperature: 0, top_p: 0.5, seed: 9 }), { max_new_tokens: 0, temperature: 0 });
  assert.deepEqual(P.genRequest({ max_new_tokens: 10, temperature: 0.8, top_p: 0.95, seed: 9 }), { max_new_tokens: 10, temperature: 0.8, top_p: 0.95, seed: 9 });
  assert.deepEqual(P.genRequest({ max_new_tokens: 10, temperature: 0.8 }), { max_new_tokens: 10, temperature: 0.8, top_p: 1 });
  assert.equal('rate' in P.genRequest({ rate: 8 }), false, 'the play rate is the page\'s business');
  assert.equal(P.samplingText(P.GEN_DEFAULTS), 'Sampling: greedy (temperature 0)');
  assert.equal(P.samplingText({ temperature: 0.8, top_p: 0.95, seed: 9 }), 'Sampling: T=0.8 · top-p=0.95 · seed 9');
  assert.equal(P.samplingText({ temperature: 1 }), 'Sampling: T=1 · top-p=1 · seed random');
});

test('outputLabel names the checkpoint and says greedy or sampled with its settings', () => {
  assert.equal(P.outputLabel(OUT_META), 'generated by 1b-stage-4.28B, greedy');
  const sampled = { ...OUT_META, generation: { ...OUT_META.generation, mode: 'sampled', temperature: 0.8, top_p: 0.95, seed: 1234 } };
  assert.equal(P.outputLabel(sampled), 'generated by 1b-stage-4.28B, sampled, T=0.8, top-p=0.95, seed=1234');
  assert.equal(P.outputLabel({}), 'generated by the checkpoint, greedy');
});

test('stopText: one sentence per stop reason; nothing when no output was asked for', () => {
  assert.equal(P.stopText({ ...OUT_META, stop_reason: 'eos' }), 'stopped at the end-of-sequence token');
  assert.equal(P.stopText({ ...OUT_META, stop_reason: 'file_sep' }), 'stopped at <|file_sep|> (document boundary)');
  assert.equal(P.stopText(OUT_META), 'stopped at the cap of 3 output tokens');
  assert.equal(P.stopText({ ...OUT_META, stop_reason: 'window' }), 'stopped at the token window (5 tokens: prompt + output)');
  assert.equal(P.stopText({ ...OUT_META, n_tokens: 2, output_len: 0, stop_reason: 'window' }), 'the prompt already fills the token window');
  assert.equal(P.stopText({ ...META, stop_reason: null }), '');
  assert.equal(P.stopText(META), '');
  assert.equal(P.stopText(null), '');
});

test('chosenText: the probability, greedy or sampled, and the position whose output chose the token', () => {
  assert.equal(P.chosenText(OUT_META.tokens[3], OUT_META.generation),
    'Output token 3 “t3” (id 43): chosen with p = 50% (greedy: the most likely token) from the model\'s output at token 2.');
  const sampledTok = tok(3, { gen: genOf(3, { mode: 'sampled', p: 0.031, rank: 6, p_sampling: 0.052 }) });
  assert.equal(P.chosenText(sampledTok, { temperature: 0.8, top_p: 0.95, seed: 7 }),
    'Output token 3 “t3” (id 43): chosen with p = 3.1% in the model\'s distribution (rank 7), 5.2% in the one sampled from (T=0.8, top-p=0.95, seed=7) from the model\'s output at token 2.');
  assert.equal(P.chosenText(OUT_META.tokens[0], OUT_META.generation), '', 'a prompt token was not chosen by the model');
});

test('playSteps is finite: the output tokens once, from the first or from after the selection', () => {
  assert.deepEqual(P.playSteps(OUT_META, 0), [2, 3, 4], 'from a prompt token: the whole output');
  assert.deepEqual(P.playSteps(OUT_META, 1), [2, 3, 4]);
  assert.deepEqual(P.playSteps(OUT_META, 2), [3, 4], 'from inside the output: carry on after the selection');
  assert.deepEqual(P.playSteps(OUT_META, 3), [4]);
  assert.deepEqual(P.playSteps(OUT_META, 4), [2, 3, 4], 'from the last token: play again from the start');
  assert.deepEqual(P.playSteps(META, 0), [], 'no output, nothing to play');
  assert.deepEqual(P.playSteps(null, 0), []);
  assert.equal(P.playDelayMs(2), 500);
  assert.equal(P.playDelayMs(8), 125);
  assert.equal(P.playDelayMs('4'), 250);
  assert.equal(P.playDelayMs(0), 500);
  assert.equal(P.playDelayMs(NaN), 500);
  assert.equal(P.playDelayMs(1e9), 10, 'never a zero-delay loop');
});

test('progressText follows the server\'s phases', () => {
  assert.equal(P.progressText(null), '');
  assert.equal(P.progressText({ phase: 'load', generated: 0, max_new_tokens: 48 }), ' · loading the model');
  assert.equal(P.progressText({ phase: 'generate', generated: 17, max_new_tokens: 48 }), ' · generating: 17 of 48 tokens');
  assert.equal(P.progressText({ phase: 'trace', generated: 48, max_new_tokens: 48 }), ' · 48 tokens generated, tracing prompt + output');
  assert.equal(P.progressText({ phase: 'trace', generated: 0, max_new_tokens: 0 }), ' · tracing the prompt');
  assert.equal(P.progressText({ phase: 'other' }), '');
});

test('timingText with output: prompt and output counts, generation time and rate, then the trace', () => {
  assert.equal(P.timingText(OUT_META),
    '2 prompt + 3 output tokens · generate 1.23 s (2.4 tokens/s) · forward 0.15 s · lens 0.18 s · total 1.9 s, model already in memory · cpu, 4 threads, bf16');
  assert.match(P.timingText({ ...OUT_META, timing: { ...OUT_META.timing, tokens_per_s: 911.8 } }), /\(912 tokens\/s\)/);
  // a run that generated nothing reads as before, whether or not the server knows about generation
  const none = { ...META, prompt_len: 2, output_len: 0, timing: { ...META.timing, generate_s: 0, tokens_per_s: null } };
  assert.equal(P.timingText(none), P.timingText(META));
});

test('validateRun with output: the lengths must add up and every output token must name the step that chose it', () => {
  assert.equal(P.validateRun(OUT_META, ARCH), '');
  assert.equal(P.validateRun({ ...META, prompt_len: 2, output_len: 0 }, ARCH), '');
  assert.match(P.validateRun({ ...OUT_META, output_len: 2 }, ARCH), /do not add up/);
  assert.match(P.validateRun({ ...OUT_META, prompt_len: 0, output_len: 5 }, ARCH), /do not add up/);
  assert.match(P.validateRun({ ...OUT_META, prompt_len: 2, output_len: undefined }, ARCH), /do not add up/);
  const noGen = { ...OUT_META, tokens: OUT_META.tokens.map((t, i) => (i === 3 ? tok(3) : t)) };
  assert.match(P.validateRun(noGen, ARCH), /output token 3 does not say which step chose it/);
  const shifted = { ...OUT_META, tokens: OUT_META.tokens.map((t, i) => (i === 3 ? tok(3, { gen: genOf(3, { from_pos: 3 }) }) : t)) };
  assert.match(P.validateRun(shifted, ARCH), /output token 3/, 'the token at t must come from position t - 1');
});

test('truncationText counts the prompt, not prompt + output', () => {
  const cut = { ...OUT_META, truncated: true, n_tokens_full: 900 };
  assert.equal(P.truncationText(cut), 'TRUNCATED: the prompt is 900 tokens; only the first 2 ran. Everything shown is for those 2.');
});

test('Play output is built on a timeout chain, never on a frame loop or an interval', () => {
  const play = source.slice(source.indexOf('function playOutput('), source.indexOf('async function copyOutput('));
  assert.ok(play.length > 200, 'the play code was found');
  assert.match(play, /setTimeout\(step, delay\)/);
  assert.doesNotMatch(play, /setInterval|requestAnimationFrame|requestRender/, 'frames come only from the token selection each step makes');
  assert.doesNotMatch(source, /requestAnimationFrame/);
});

test('the Output box remembers whether it was left open', () => {
  const data = {};
  const storage = { getItem: (k) => (k in data ? data[k] : null), setItem: (k, v) => { data[k] = String(v); } };
  assert.equal(P.loadOutOpen(storage), true, 'open until the user folds it');
  assert.equal(P.saveOutOpen(storage, false), true);
  assert.equal(data[P.OUT_OPEN_KEY], '0');
  assert.equal(P.loadOutOpen(storage), false);
  P.saveOutOpen(storage, true);
  assert.equal(P.loadOutOpen(storage), true);
  assert.equal(P.loadOutOpen(null), true);
  assert.equal(P.saveOutOpen(null, false), false);
});

test('fmtProb: a positive probability too small to print is "<1e-6", never 0; an exact 0 stays 0', () => {
  assert.equal(P.fmtProb(0.25), '0.25');
  assert.equal(P.fmtProb(0.000001), '0.000001');
  assert.equal(P.fmtProb(4.9e-7), '<1e-6');
  assert.equal(P.fmtProb(3.2e-9), '<1e-6');
  assert.equal(P.fmtProb(0), '0');
  assert.equal(P.fmtProb(null), '?');
  assert.equal(P.fmtProb(NaN), '?');
});

test('altLabel: the accessible name of an alternative carries the token id, not only the tooltip', () => {
  assert.equal(P.altLabel({ id: 43, text: 't3', p: 0.5, p_sampling: null, chosen: true }), 't3, token id 43, probability 50%, chosen');
  assert.equal(P.altLabel({ id: 44, text: '·', p: 0.031, p_sampling: 0.052, chosen: false }), '␣, token id 44, probability 3.1%, sampling probability 0.052');
  assert.equal(P.altLabel({ id: 45, text: 'x', p: 0.001, p_sampling: 3.2e-9, chosen: false }), 'x, token id 45, probability 0.1%, sampling probability <1e-6');
  assert.equal(P.altLabel({ id: 46, text: 'y', p: 0.001, p_sampling: 0, chosen: false }), 'y, token id 46, probability 0.1%, sampling probability 0, outside the top-p nucleus');
});

test('the slow path (no KV cache) is said in the status line, with the reason', () => {
  assert.equal(P.slowPathText(OUT_META), '', 'a run without the field, or with the cache, says nothing');
  assert.equal(P.slowPathText({ ...OUT_META, generation: { ...OUT_META.generation, decode: 'kv_cache', decode_reason: null } }), '');
  const slow = { ...OUT_META, generation: { ...OUT_META.generation, decode: 'recompute', decode_reason: 'the model returned no cache' } };
  assert.equal(P.slowPathText(slow), 'slow path: no KV cache (the model returned no cache)');
  assert.match(P.timingText(slow), /generate 1\.23 s \(2\.4 tokens\/s\) · slow path: no KV cache \(the model returned no cache\) · forward/);
  assert.equal(P.slowPathText({ ...slow, generation: { ...slow.generation, decode_reason: null } }), 'slow path: no KV cache (the server gave no reason)');
  assert.equal(P.slowPathText({ ...META, generation: { decode: 'recompute' } }), '', 'nothing was generated: nothing was slow');
});
