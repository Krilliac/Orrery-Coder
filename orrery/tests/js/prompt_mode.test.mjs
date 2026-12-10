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
