// Unit tests for the pure helpers of the Neural Cathedral overlays (orrery-zero/ops/neural_map/overlays.mjs).
//
// The module's exported functions touch neither the DOM nor three.js; its browser part starts only when index.html
// has published window.__orreryOverlayHost, so importing it in node runs nothing. What is tested here is the code
// the browser runs.
//
// Run: node --test orrery/tests/js/neural_map_overlays.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const MODULE = path.resolve(HERE, '..', '..', '..', 'orrery-zero', 'ops', 'neural_map', 'overlays.mjs');
const O = await import(pathToFileURL(MODULE).href);

const HOSTILE = ['<img src=x onerror=1>', '</code><script>alert(1)</script>', '"q" & \'s\'', '<|file_sep|>'];
const noRawMarkup = (html, s) => {
  assert.ok(!html.includes(s) || !/[<>"'&]/.test(s), `raw text leaked: ${s}`);
  assert.ok(!/<script|onerror=1>/.test(html), 'markup from data reached the output');
};

test('importing the module in node starts nothing', () => {
  assert.equal(typeof globalThis.window, 'undefined');
  for (const name of ['esc', 'fmtTokens', 'fmtSig', 'fmtPct', 'ropeRingIndex', 'interpCurve', 'precisionOf', 'optLensRange',
    'optLensT', 'optLensValue', 'clusterTooltip', 'groupNearby', 'nearestWithin', 'snapshotLrStripHtml',
    'combineOptChannels', 'undertrainedTooltip', 'undertrainedSummary', 'benchmarkHtml', 'optimizerHtml', 'fp8Html',
    'tokensHtml', 'scheduleFactsHtml', 'ropeFactsHtml']) assert.equal(typeof O[name], 'function', name);
});

test('formatting', () => {
  assert.equal(O.fmtTokens(12_750_000_000), '12.75B');
  assert.equal(O.fmtTokens(15_000_000_000), '15B');
  assert.equal(O.fmtTokens(2_224_160_768), '2.224B');
  assert.equal(O.fmtTokens(52_428_800), '52.4M');
  assert.equal(O.fmtTokens(2048), '2K');
  assert.equal(O.fmtTokens(null), '—');
  assert.equal(O.fmtSig(0.00012345), '1.23e-4');
  assert.equal(O.fmtSig(0.6529704), '0.653');
  assert.equal(O.fmtSig(NaN), '—');
  assert.equal(O.fmtPct(0.04878), '4.9%');
  assert.equal(O.fmtPct(undefined), '—');
  assert.equal(O.esc('<a href="x">&\'</a>'), '&lt;a href=&quot;x&quot;&gt;&amp;&#39;&lt;/a&gt;');
});

test('ropeRingIndex: pair 0 at the inner edge, 64 rings, outside the band is -1', () => {
  assert.equal(O.ropeRingIndex(6.7, 6.7, 8.5, 64), 0);
  assert.equal(O.ropeRingIndex(8.5, 6.7, 8.5, 64), 63);
  assert.equal(O.ropeRingIndex(7.61, 6.7, 8.5, 64), 32);
  assert.equal(O.ropeRingIndex(6.69, 6.7, 8.5, 64), -1);
  assert.equal(O.ropeRingIndex(8.51, 6.7, 8.5, 64), -1);
  assert.equal(O.ropeRingIndex(NaN, 6.7, 8.5, 64), -1);
  assert.equal(O.ropeRingIndex(7, 6.7, 8.5, 0), -1);
});

test('interpCurve is exact on the piecewise-linear WSD curve', () => {
  const curve = [[0, 0.02], [50, 1], [12750, 1], [15000, 0]];
  assert.equal(O.interpCurve(curve, -5), 0.02);
  assert.equal(O.interpCurve(curve, 50), 1);
  assert.equal(O.interpCurve(curve, 6000), 1);
  assert.equal(O.interpCurve(curve, 13875), 0.5);
  assert.equal(O.interpCurve(curve, 99999), 0);
  assert.equal(O.interpCurve([], 1), null);
});

test('precisionOf mirrors the server rule', () => {
  const fp8 = { ocp_fp8_linear: true, switch_tokens: 12_750_000_000 };
  assert.equal(O.precisionOf(12_749_999_999, fp8), 'fp8');
  assert.equal(O.precisionOf(12_750_000_000, fp8), 'bf16');
  assert.equal(O.precisionOf(1, { ocp_fp8_linear: true, switch_tokens: null }), 'fp8');
  assert.equal(O.precisionOf(1, { ocp_fp8_linear: false, switch_tokens: 5 }), 'bf16');
  assert.equal(O.precisionOf(1, null), null);
});

test('optimizer lens: 1x at the palette centre, each side on its own scale, channel combination', () => {
  assert.deepEqual(O.optLensRange({ p05: 0.25, p95: 2 }), [-2, 1]);
  assert.deepEqual(O.optLensRange({ p05: 0.5, p95: 8 }), [-1, 3]);
  assert.deepEqual(O.optLensRange({ p05: 1.2, p95: 0.9 }), [-0.05, 0.05]);   // never a zero-width side
  assert.deepEqual(O.optLensRange(null), [-0.5, 0.5]);
  const range = [-2, 1];
  assert.equal(O.optLensT(1, range), 0.5);
  assert.equal(O.optLensT(0.25, range), 0);
  assert.equal(O.optLensT(0.5, range), 0.25);
  assert.equal(O.optLensT(2, range), 1);
  assert.equal(O.optLensT(64, range), 1);
  assert.equal(O.optLensT(0.001, range), 0);
  assert.equal(O.optLensT(0, range), -1);
  assert.equal(O.optLensT(NaN, range), -1);
  assert.equal(O.optLensT(-1, range), -1);
  for (const t of [0, 0.25, 0.5, 0.75, 1]) assert.ok(Math.abs(O.optLensT(O.optLensValue(t, range), range) - t) < 1e-12, `round trip ${t}`);
  assert.equal(O.optLensValue(0, range), 0.25);
  assert.equal(O.optLensValue(0.5, range), 1);
  assert.equal(O.optLensValue(1, range), 2);
  const out = new Float32Array(4);
  O.combineOptChannels(new Float32Array([4, 1, NaN, 2, 2, 0, 0.5, 0.5]), out);
  assert.deepEqual(Array.from(out), [2, -1, -1, 0.5]);
});

test('under-trained tooltip: token text, score, kind; hostile text is escaped', () => {
  const never = O.undertrainedTooltip({ id: 15, t: '<|file_sep|>', k: 'never', cos: 0.96412, count: 0, rank: 3, n: 0.71 });
  assert.equal(never.title, 'Never-trained token · id 15');
  assert.ok(never.html.includes('<code>&lt;|file_sep|&gt;</code>'));
  assert.ok(never.html.includes('<b>0.9641</b>') && never.html.includes('rank 3') && never.html.includes('never seen in training data'));
  const weak = O.undertrainedTooltip({ id: 32486, t: ' UDPHS ', k: 'weak', cos: 0.9581, count: 1234567, rank: 9 });
  assert.equal(weak.title, 'Weakly-trained token · id 32486');
  assert.ok(weak.html.includes('<code>␣UDPHS␣</code>') && weak.html.includes('1,234,567') && !weak.html.includes('never seen'));
  for (const s of HOSTILE) noRawMarkup(O.undertrainedTooltip({ id: 1, t: s, k: 'weak', cos: 0.5, count: 1 }).html, s);
});

test('cluster tooltip: counts, highest scores first, the rest counted; grouping by distance', () => {
  const ms = [];
  for (let i = 0; i < 14; i++) ms.push({ id: i, t: i === 3 ? HOSTILE[1] : `<t${i}>`, k: i < 11 ? 'never' : 'weak', cos: 0.9 + i / 1000 });
  const tt = O.clusterTooltip(ms, 5);
  assert.equal(tt.title, 'Under-trained tokens · 14 at this point');
  assert.ok(tt.html.includes('<b>11</b> never-trained') && tt.html.includes('<b>3</b> weakly trained'));
  assert.ok(tt.html.includes('+ 9 more') && tt.html.includes('nearly identical'));
  assert.ok(tt.html.indexOf('id 13 ') < tt.html.indexOf('id 12 ') && !tt.html.includes('id 8 '), 'sorted by score, cut at the limit');
  assert.ok(tt.html.includes('id 13 · weak · 0.9130'));
  noRawMarkup(O.clusterTooltip(ms, 14).html, HOSTILE[1]);
  assert.ok(!O.clusterTooltip(ms.slice(0, 2)).html.includes('more'));
  const groups = O.groupNearby([[0, 0, 0], [0.5, 0, 0], [10, 0, 0], [0, 1.4, 0], [10.2, 0, 0]], 1.5);
  assert.deepEqual(groups, [[0, 1, 3], [2, 4]]);
  assert.deepEqual(O.groupNearby([], 1), []);
  const scr = [[100, 100], null, [108, 100], [300, 300]];
  assert.equal(O.nearestWithin(scr, 105, 100, 10), 2);
  assert.equal(O.nearestWithin(scr, 101, 101, 10), 0);
  assert.equal(O.nearestWithin(scr, 200, 200, 10), -1);
  assert.equal(O.nearestWithin([], 1, 1, 10), -1);
});

test('logged LR strip: a chip per snapshot, and "not logged" where there is no record', () => {
  const html = O.snapshotLrStripHtml([
    { id: 'a', label: 'A <x>', global_tokens: 514_457_600, lr_mult: 1, at_tokens: 514_457_600 },
    { id: 'b', label: 'B', global_tokens: 2_224_422_912, lr_mult: 0.05, at_tokens: 2_224_422_912 },
    { id: 'c', label: 'C', global_tokens: 9_000_000_000, lr_mult: null, at_tokens: null },
  ], 'b');
  assert.ok(html.includes('514.5M <b>×1</b>') && html.includes('2.224B <b>×0.05</b>'));
  assert.ok(html.includes('9B <span class="ov-dim">not logged</span>'));
  assert.equal((html.match(/ov-sel/g) || []).length, 1);
  assert.ok(html.includes('A &lt;x&gt;') && !html.includes('A <x>'));
  assert.ok(O.snapshotLrStripHtml([], 'a').includes('no snapshots') && O.snapshotLrStripHtml(null).includes('no snapshots'));
});

test('under-trained summary and table: ok and not-recorded', () => {
  assert.deepEqual(O.undertrainedSummary(null), { has: false, text: 'not recorded', reason: 'no overlay data' });
  assert.equal(O.undertrainedSummary({ status: 'not_recorded', reason: 'no histogram' }).reason, 'no histogram');
  const ut = { status: 'ok', never_trained_count: 65, weak_count: 7, fim_rate: 0, cosine_median_all: 0.08, cosine_median_never: 0.96,
    definition: { never: 'zero count', weak: 'top 50', score: 'cosine' }, histogram: { parent: 'shards', file: 'token_histogram.npy' },
    markers: [{ id: 0, t: '<pad>', k: 'never', cos: 0.96, rank: 12, count: 0 }, { id: 9, t: HOSTILE[1], k: 'weak', cos: 0.95, rank: 40, count: 7 }] };
  const s = O.undertrainedSummary(ut);
  assert.equal(s.has, true); assert.equal(s.never, 65); assert.equal(s.weak, 7); assert.equal(s.text, '65 never · 7 weak');
  const html = O.tokensHtml(ut);
  assert.ok(html.includes('<b>65</b> never-trained') && html.includes('class="ov-never"') && html.includes('class="ov-weak"'));
  assert.ok(html.includes('&lt;pad&gt;') && html.includes('measured'));
  noRawMarkup(html, HOSTILE[1]);
  assert.ok(O.tokensHtml({ status: 'not_recorded', reason: 'no token histogram was supplied' }).includes('no token histogram was supplied'));
  assert.ok(O.tokensHtml(null).includes('not recorded'));
});

const RECEIPT = {
  file: '1b-stage-2.25B-relay.baseline.json', label: '1b-stage-2.25B-relay', mode: 'full', device: 'cpu', dtype: 'float32',
  created_utc: '2026-12-10T16:09:34+00:00', max_new_tokens: 512,
  anchor: { bpb: 0.65297, macro_bpb: 0.70124, languages_scored: 5 },
  suites: [
    { suite: 'humaneval_plus', passed: 8, n: 164, rate: 8 / 164, ci_lo: 0.025, ci_hi: 0.093, valid: true, validity_reason: 'references passed',
      repetition_rate: 0.018, output_limit_rate: 0.146, eos_rate: 0.61, stop_string_rate: 0.244 },
    { suite: 'multipl_e_cpp', passed: 2, n: 100, rate: 0.02, ci_lo: 0.005, ci_hi: 0.07, valid: false, validity_reason: 'negative controls only',
      repetition_rate: 0.3, output_limit_rate: 0.9, eos_rate: 0.1, stop_string_rate: 0 },
    { suite: 'bash_suite', status: 'UNMEASURED', valid: false },
  ],
};

test('benchmark panel: empty states say that nothing is recorded', () => {
  for (const bm of [null, undefined, { status: 'no_receipts', reason: 'none supplied' }]) {
    const html = O.benchmarkHtml(bm);
    assert.ok(html.includes('No benchmark receipt for this snapshot'));
    assert.ok(html.includes('ov-empty') && !html.includes('<table'));
    assert.ok(!/\d+(\.\d+)?%/.test(html), 'an empty state must not show a rate');
  }
  assert.ok(O.benchmarkHtml({ status: 'no_receipt_for_snapshot', reason: '3 receipt(s) loaded, none matches' }).includes('3 receipt(s) loaded, none matches'));
  const withRun = O.benchmarkHtml({ status: 'no_receipts' }, { receipts: 0, baseline_dir_configured: false, matching: 'weights SHA-256 first, else checkpoint label = snapshot tag' });
  assert.ok(withRun.includes('Receipts loaded: 0 (the server was started without --baseline-dir)') && withRun.includes('weights SHA-256 first'));
  assert.ok(O.benchmarkHtml({ status: 'no_receipt_for_snapshot', reason: 'none matches' }, { receipts: 3, baseline_dir_configured: true }).includes('Receipts loaded: 3.'));
  // the empty-state text is plain text: no markup of its own leaks through escaping
  assert.ok(O.benchmarkHtml(null).includes('&lt;label&gt;.baseline.json'));
});

test('benchmark panel: BPB, pass@1 with validity, repetition / output limit / EOS / stop', () => {
  const html = O.benchmarkHtml({ status: 'ok', matched_by: 'sha256', receipt: RECEIPT });
  assert.ok(html.includes('0.6530') && html.includes('0.7012') && html.includes('5 language(s)'));
  assert.ok(html.includes('matched by <b>sha256</b>') && html.includes('measured'));
  assert.ok(html.includes('4.9% <span class="ov-dim">8/164</span>') && html.includes('3%–9%'));
  assert.ok(html.includes('<span class="ov-ok">valid</span>') && html.includes('<span class="ov-bad">invalid</span>'));
  assert.ok(html.includes('14.6%') && html.includes('61.0%') && html.includes('24.4%') && html.includes('1.8%'));
  assert.ok(html.includes('title="negative controls only"'));
  const unmeasured = html.split('<tr').find((r) => r.includes('bash_suite'));
  assert.ok(unmeasured.includes('UNMEASURED') && !/\d%/.test(unmeasured), 'an unmeasured suite shows no rate');
  const hostile = structuredClone(RECEIPT);
  hostile.file = HOSTILE[0]; hostile.suites[0].suite = HOSTILE[1]; hostile.suites[0].validity_reason = HOSTILE[2];
  const h2 = O.benchmarkHtml({ status: 'ok', matched_by: 'label', receipt: hostile });
  for (const s of HOSTILE.slice(0, 3)) noRawMarkup(h2, s);
  assert.ok(O.benchmarkHtml({ status: 'ok', matched_by: 'label', receipt: { ...RECEIPT, anchor: null, suites: [] } }).includes('no pass@1 suites'));
});

const OPT = {
  status: 'ok', state_file: 'training_state.pt', state_step: 12600, matched_by: 'step',
  weights_check: { compared: 60, max_abs_diff: 0.000049, consistent: true },
  optimizer_options: { normuon: true, normuon_beta2: 0.95, ns_mode: 'turbo4', state_dtype: 'torch.float32' },
  layers: [
    { layer: 0, momentum_norm: { o_proj: 0.04, qkv_proj: 0.07, down_proj: 0.01, gate_up_proj: 0.02 }, neuron_step_mult: { min: 0.21, p05: 0.275, median: 0.78, p95: 1.75, max: 2.6 } },
    { layer: 1, momentum_norm: { o_proj: 0.02, qkv_proj: 0.035, down_proj: 0.005, gate_up_proj: 0.01 } },
  ],
  tensors: [
    { kind: 'adamw', role: 'embed_tokens', exp_avg_sq: { mean: 3.2e-10, max: 1e-3, zero_frac: 0 } },
    { kind: 'adamw', role: 'attn_norm', exp_avg_sq: { mean: 2e-7, max: 1e-4, zero_frac: 0 } },
    { kind: 'adamw', role: 'attn_norm', exp_avg_sq: { mean: 4e-7, max: 3e-4, zero_frac: 0 } },
    { kind: 'muon', role: 'o_proj', momentum_norm: 0.04 },
  ],
  neuron_field: { available: true, definition: 'NorMuon relative step multiplier' },
  embedding_rows_never_updated: { count: 0, ids: [] },
};

test('optimizer panel: momentum per layer, AdamW second moments, and the three missing states', () => {
  const html = O.optimizerHtml(OPT);
  assert.ok(html.includes('measured') && html.includes('state step 12600') && html.includes('NorMuon on (β₂ 0.95)'));
  assert.ok(html.includes('<td>L0</td>') && html.includes('<td>L1</td>') && html.includes('0.275 – 1.75'));
  assert.ok(html.includes('width:100.0%') && html.includes('width:50.0%'));
  assert.ok(html.includes('<td>embed_tokens</td><td>1</td>') && html.includes('<td>attn_norm</td><td>2</td>'));
  assert.ok(html.includes('exp_avg_sq') && html.includes('<b>0</b>'));
  const none = O.optimizerHtml({ status: 'not_recorded', reason: 'no optimizer state for this snapshot (HF weights only)' });
  assert.ok(none.includes('No optimizer state for this snapshot') && none.includes('HF weights only') && !none.includes('<table'));
  assert.ok(O.optimizerHtml(null).includes('No optimizer state for this snapshot'));
  assert.ok(O.optimizerHtml({ status: 'state_mismatch', reason: 'x' }).includes('does not match this snapshot'));
  assert.ok(O.optimizerHtml({ status: 'mapping_failed', reason: 'x' }).includes('could not be mapped'));
});

test('FP8 panel: on-the-fly note, regime per snapshot, state facts or their absence', () => {
  const run = { fp8: { note: 'computed on the fly', source: 'orrery/lowprec_training.py', configured: { ocp_fp8_linear: true, switch_tokens: 12_750_000_000, decay_to_bf16_frac: 0.15 } } };
  const index = [{ label: 'a', global_tokens: 2_250_000_000 }, { label: 'b', global_tokens: 13_000_000_000 }];
  const snap = { precision: { status: 'ok', regime: 'fp8', reason: 'before the configured switch', recipe: 'tensorwise', switch_tokens: 12_750_000_000 },
    fp8_state: { status: 'ok', run_id: 'r1', scales_stored: false, scale_tensors_stored: [], lowprec_opts: { ocp_fp8_linear: true, ocp_fp8_recipe: 'tensorwise', fp8_decay_to_bf16_frac: 0.15, sr_bf16_weights: true } } };
  const html = O.fp8Html(run, snap, index);
  assert.ok(html.includes('computed on the fly') && html.includes('structural') && html.includes('>FP8<'));
  assert.ok(html.includes('12.75B') && html.includes('tensorwise') && html.includes('no FP8 scale or amax tensor'));
  assert.ok(html.includes('2.25B FP8') && html.includes('13B BF16'));
  assert.ok(!html.includes('Configs disagree'));
  const cloud = structuredClone(snap);
  cloud.fp8_state.lowprec_opts.fp8_decay_to_bf16_frac = 0;
  const warned = O.fp8Html(run, cloud, index);
  assert.ok(warned.includes('Configs disagree') && warned.includes('fp8_decay_to_bf16_frac = 0;') && warned.includes('has 0.15'));
  assert.ok(warned.includes('no FP8 → BF16 switch is scheduled'));
  const bare = O.fp8Html(run, { precision: { status: 'not_recorded', reason: 'no run_start record' }, fp8_state: { status: 'not_recorded' } }, []);
  assert.ok(bare.includes('Precision regime not recorded') && bare.includes('no run_start record'));
  assert.ok(bare.includes('No training state for this snapshot') && bare.includes('no snapshots'));
  const unknown = O.fp8Html({ fp8: {} }, null, index);
  assert.ok(unknown.includes('2.25B ?'), 'without a run config the strip must not guess a regime');
});

const SCHED = {
  status: 'ok', config_source: 'metrics.jsonl run_start r1',
  config: { kind: 'wsd', warmup_steps: 200, warmup_tokens: 52_428_800, stable_end_tokens: 12_750_000_000, total_tokens: 15_000_000_000,
    min_lr_ratio: 0, base_lr: { muon: 0.001, adam: 0.0006 }, fp8: { switch_tokens: 12_750_000_000 } },
};

test('schedule facts: configured phases, the recorded LR of the snapshot, live or no live', () => {
  const snap = { global_tokens: 2_224_160_768, lr: { status: 'ok', lr_mult: 1, at_tokens: 2_224_160_768, muon_lr: 0.001, adam_lr: 0.0006, scheduled_lr_mult: 1 } };
  const html = O.scheduleFactsHtml(SCHED, snap, 4_300_000_000);
  assert.ok(html.includes('WSD') && html.includes('200 steps') && html.includes('52.4M') && html.includes('12.75B') && html.includes('15B'));
  assert.ok(html.includes('FP8 → BF16 at 12.75B') && html.includes('recorded lr_mult <b>1</b>') && html.includes('live</b> 4.3B'));
  const missing = O.scheduleFactsHtml(SCHED, { global_tokens: 5, lr: { status: 'not_recorded', reason: 'no lr_mult record within 40M tokens' } }, 0);
  assert.ok(missing.includes('LR not logged at this snapshot') && missing.includes('no lr_mult record within 40M tokens') && missing.includes('no live telemetry'));
  assert.ok(O.scheduleFactsHtml({ status: 'not_recorded', reason: 'no run_start' }, null, 0).includes('Schedule not recorded'));
});

test('RoPE facts: wavelengths, the structural tag and the document-mask note', () => {
  const wl = Array.from({ length: 64 }, (_, i) => 2 * Math.PI * 10000 ** (2 * i / 128));
  const rope = { status: 'ok', theta: 10000, head_dim: 128, pairs: 64, window_tokens: 2048, source: 'cfg', wavelength_tokens: wl };
  const mask = { status: 'ok', intra_doc_mask: true, document_start_id: 15, document_start_text: '<|file_sep|>',
    note: 'On packed training rows RoPE positions restart at 0 at every document-start token; attention is blocked across files.' };
  const html = O.ropeFactsHtml(rope, mask);
  assert.ok(html.top.includes('structural') && html.top.includes('θ = 10,000') && html.top.includes('64 dimension pairs'));
  assert.ok(html.top.includes('6.28 tokens') && html.top.includes('54,410 tokens'));
  assert.ok(html.mask.includes('restart') && html.mask.includes('blocked across files') && html.mask.includes('&lt;|file_sep|&gt;') && html.mask.includes('id 15'));
  assert.ok(O.ropeFactsHtml(rope, { status: 'not_recorded', reason: 'no config.json' }).mask.includes('no config.json'));
});
