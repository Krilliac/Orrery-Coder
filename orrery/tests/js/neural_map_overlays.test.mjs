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
  const lowerHtml = html.toLowerCase();
  assert.ok(!lowerHtml.includes('<script') && !lowerHtml.includes('onerror=1>'), 'markup from data reached the output');
};

test('importing the module in node starts nothing', () => {
  assert.equal(typeof globalThis.window, 'undefined');
  for (const name of ['esc', 'fmtTokens', 'fmtSig', 'fmtPct', 'ropeRings', 'ropeRingPairs', 'ropeRingSource', 'interpCurve', 'optLensRange', 'fmtGain', 'retryDelayMs', 'makeSnapshotLoader', 'avoidOverlap', 'chipLabel', 'availableHtml',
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

test('RoPE rings: pair 0 at the inner edge, one ring per pair up to 64, runs of pairs above', () => {
  const at = (r, pairs) => O.ropeRingPairs(r, 6.7, 8.5, pairs);
  assert.deepEqual(at(6.7, 64), { ring: 0, rings: 64, first: 0, last: 0 });
  assert.deepEqual(at(8.5, 64), { ring: 63, rings: 64, first: 63, last: 63 });
  assert.deepEqual(at(7.61, 64), { ring: 32, rings: 64, first: 32, last: 32 });
  for (const [r, pairs] of [[6.69, 64], [8.51, 64], [NaN, 64], [7, 0]]) assert.equal(at(r, pairs), null);
  // 128 pairs (head_dim 256): the band still has 64 rings, each standing for two pairs and drawn with the first
  assert.equal(O.ropeRings(128), 64);
  assert.equal(O.ropeRings(32), 32);
  assert.equal(O.ropeRings(0), 0);
  assert.deepEqual(at(6.7, 128), { ring: 0, rings: 64, first: 0, last: 1 });
  assert.deepEqual(at(7.61, 128), { ring: 32, rings: 64, first: 64, last: 65 });
  assert.deepEqual(at(8.5, 128), { ring: 63, rings: 64, first: 126, last: 127 });
  // 96 pairs: uneven runs, and still every pair belongs to exactly one ring
  const seen = [];
  for (let ring = 0; ring < 64; ring++) {
    const hit = at(6.7 + (ring + 0.5) * 1.8 / 64, 96);
    assert.equal(hit.ring, ring);
    assert.equal(hit.first, O.ropeRingSource(ring, 96));
    for (let p = hit.first; p <= hit.last; p++) seen.push(p);
  }
  assert.deepEqual(seen, Array.from({ length: 96 }, (_, i) => i));
  assert.equal(O.ropeRingSource(5, 64), 5);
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

test('row-gain lens: one symmetric log range, 1x at the centre, tick labels are the true values', () => {
  assert.deepEqual(O.optLensRange({ p05: 0.25, p95: 2 }), [-2, 2]);          // the wider side sets both ends
  assert.deepEqual(O.optLensRange({ p05: 0.5, p95: 8 }), [-3, 3]);
  assert.deepEqual(O.optLensRange({ p05: 1.01, p95: 0.99 }), [-0.05, 0.05]); // never a zero-width range
  assert.deepEqual(O.optLensRange(null), [-0.5, 0.5]);
  assert.deepEqual(O.optLensRange({}), [-0.5, 0.5]);
  const range = [-2, 2];
  assert.equal(O.optLensT(1, range), 0.5);
  assert.equal(O.optLensT(0.25, range), 0);
  assert.equal(O.optLensT(0.5, range), 0.25);
  assert.equal(O.optLensT(2, range), 0.75);
  assert.equal(O.optLensT(4, range), 1);
  assert.equal(O.optLensT(64, range), 1);
  assert.equal(O.optLensT(0.001, range), 0);
  assert.equal(O.optLensT(0, range), -1);
  assert.equal(O.optLensT(NaN, range), -1);
  assert.equal(O.optLensT(-1, range), -1);
  for (const t of [0, 0.25, 0.5, 0.75, 1]) assert.ok(Math.abs(O.optLensT(O.optLensValue(t, range), range) - t) < 1e-12, `round trip ${t}`);
  // equal distances from the centre are equal ratios, and the labels say what is drawn there
  assert.equal(O.optLensValue(0.25, range) * O.optLensValue(0.75, range), 1);
  assert.deepEqual([0, 0.25, 0.5, 0.75, 1].map((t) => O.fmtGain(O.optLensValue(t, range))), ['0.25×', '0.5×', '1×', '2×', '4×']);
  assert.equal(O.fmtGain(0.204), '0.2×');
  assert.equal(O.fmtGain(4.87), '4.9×');
  assert.equal(O.fmtGain(12.3), '12×');
  assert.equal(O.fmtGain(NaN), '—');
  const out = new Float32Array(4);
  O.combineOptChannels(new Float32Array([4, 1, NaN, 2, 2, 0, 0.5, 0.5]), out);
  assert.deepEqual(Array.from(out), [2, -1, -1, 0.5]);
});

// The page's 250 ms tick, against a stub clock: want(id) on every tick, as start() does.
async function tickFor(loader, id, clock, ms) {
  for (let t = 0; t < ms; t += 250) {
    clock.now += 250;
    loader.want(id);
    await new Promise((r) => setImmediate(r));       // let the fetch of this tick settle
  }
}

test('snapshot overlay loader: a snapshot with no overlay document is not fetched on every tick, and draws nothing', async () => {
  for (const failure of [async () => null, async () => { throw new Error('network down'); }]) {
    const clock = { now: 1000 };
    const fetched = [];
    let redraws = 0;
    const loader = O.makeSnapshotLoader({
      fetchJson: (id) => { fetched.push(clock.now); return failure(id); },
      now: () => clock.now,
      onData: () => { redraws += 1; },
    });
    await tickFor(loader, 'pt_step_1', clock, 10 * 60 * 1000);      // ten minutes on one snapshot: 2,400 ticks
    assert.equal(fetched.length, O.SNAPSHOT_RETRY_LIMIT, 'a bounded number of fetches, then it gives up');
    assert.equal(O.SNAPSHOT_RETRY_LIMIT, 6);
    const gaps = fetched.slice(1).map((t, i) => t - fetched[i]);
    assert.deepEqual(gaps, [2000, 4000, 8000, 16000, 30000], 'each wait is retryDelayMs of the failures so far');
    assert.equal(redraws, 0, 'a failure is not data: nothing is redrawn');
    assert.equal(loader.failures('pt_step_1'), 6);
    assert.equal(loader.gaveUp('pt_step_1'), true);
    assert.equal(loader.cache.size, 0);
    // another snapshot is not held back by this one
    await tickFor(loader, 'pt_step_2', clock, 1000);
    assert.equal(fetched.length, 7);
    // Rescan / a reloaded index: looked for again, from the first wait
    loader.reset();
    assert.equal(loader.gaveUp('pt_step_1'), false);
    await tickFor(loader, 'pt_step_1', clock, 3000);
    assert.equal(fetched.length, 9, 'one at once, one after 2 s');
  }
});

test('snapshot overlay loader: a document is fetched once, cached, and reported once', async () => {
  const clock = { now: 0 };
  let answers = [null, null, { lr: 1 }];
  let fetches = 0;
  const seen = [];
  const loader = O.makeSnapshotLoader({ fetchJson: async () => { fetches += 1; return answers.shift(); }, now: () => clock.now, onData: (id) => seen.push(id) });
  await tickFor(loader, 'a', clock, 60000);
  assert.equal(fetches, 3, 'two failures, then the document');
  assert.deepEqual(seen, ['a'], 'reported when it was cached, once');
  assert.deepEqual(loader.cache.get('a'), { lr: 1 });
  assert.equal(loader.failures('a'), 0);
  await tickFor(loader, 'a', clock, 60000);
  assert.equal(fetches, 3, 'cached: never fetched again');
  // one fetch at a time per id, however often the tick asks while it is in flight
  let release;
  fetches = 0;
  const slow = O.makeSnapshotLoader({ fetchJson: () => { fetches += 1; return new Promise((r) => { release = r; }); }, now: () => clock.now, onData: (id) => seen.push(id) });
  for (let i = 0; i < 50; i++) slow.want('b');
  assert.equal(fetches, 1);
  // a reset while it is in flight: that failure does not count against the fresh start
  slow.reset();
  release(null);
  await new Promise((r) => setImmediate(r));
  assert.equal(slow.failures('b'), 0);
  assert.equal(await slow.want(''), false, 'no snapshot on screen: nothing to fetch');
  assert.equal(fetches, 1);
});

test('snapshot overlay loader: the page asks through it, and a failure leaves the optimizer back-off alone', async () => {
  const fs = await import('node:fs');
  const src = fs.readFileSync(MODULE, 'utf8').replace(/\r\n/g, '\n');
  const page = src.slice(src.indexOf('function start(host) {'));
  assert.equal((src.match(/\/api\/overlays\/snapshot\//g) || []).length, 1, 'one place fetches a snapshot overlay');
  assert.match(page, /const snapLoader = makeSnapshotLoader\(\{\s*fetchJson: async \(id\) => \{\s*const res = await fetch\(`\/api\/overlays\/snapshot\/\$\{encodeURIComponent\(id\)\}`\);\s*return res\.ok \? res\.json\(\) : null;\s*\},\s*now: \(\) => performance\.now\(\),\s*onData: \(id\) => \{ if \(ui\.snapId === id\) onSnapshotData\(\); \},/);
  assert.doesNotMatch(page, /function loadSnapshot|ui\.pending/);
  // the tick: a new snapshot on screen is shown once; the load is asked for, never forced
  const tick = page.slice(page.indexOf('setInterval(() => {'), page.indexOf('}, 250);'));
  assert.match(tick, /if \(id !== ui\.snapId\) \{\s*ui\.snapId = id;\s*onSnapshotData\(\);\s*\}\s*snapLoader\.want\(id\);/);
  assert.match(tick, /if \(host\.state\.indexVersion !== seenIndexVersion\) \{ seenIndexVersion = host\.state\.indexVersion; snapLoader\.reset\(\); \}/);
  assert.equal((page.match(/\bonSnapshotData\(\)/g) || []).length, 3, 'defined, called for a new snapshot, called when its document arrived');
  // the only code that clears the optimizer back-off runs for a new snapshot or new data, not for a failed load
  assert.equal((page.match(/ui\.optRetryAt = 0;/g) || []).length, 1);
  assert.match(page, /host\.resetOverlayRetries = \(\) => snapLoader\.reset\(\);/);
  const html = fs.readFileSync(path.resolve(path.dirname(MODULE), 'index.html'), 'utf8').replace(/\r\n/g, '\n');
  assert.match(html, /b\.textContent = 'Scanning\.\.\.';\n\s*overlayHost\.resetOverlayRetries\(\);/);
  assert.match(html, /escape: \(\) => false,\n\s*resetOverlayRetries: \(\) => \{\},\n\};/);
});

test('retry delay grows and is capped; overlap avoidance pulls one edge in', () => {
  assert.deepEqual([0, 1, 2, 3, 4, 5, 9].map(O.retryDelayMs), [2000, 2000, 4000, 8000, 16000, 30000, 30000]);
  const mine = { left: 296, top: 500, right: 1500, bottom: 900 };
  assert.equal(O.avoidOverlap(mine, { left: 1600, top: 0, right: 1900, bottom: 900 }), null);
  assert.equal(O.avoidOverlap(mine, null), null);
  assert.deepEqual(O.avoidOverlap(mine, { left: 296, top: 848, right: 1500, bottom: 960 }), { bottom: 60 });   // a bar 52 px into our lower edge
  assert.deepEqual(O.avoidOverlap(mine, { left: 1448, top: 100, right: 1800, bottom: 880 }), { right: 60 });   // a side panel 52 px in from the right
  assert.deepEqual(O.avoidOverlap(mine, { left: 0, top: 100, right: 348, bottom: 880 }), { left: 60 });
});

test('chips: "· HF" only on a cloud pull that shares its token count; available-on buttons jump to a snapshot', () => {
  const snaps = [
    { id: 'export_x', label: 'X <b>', kind: 'export', global_tokens: 2_895_249_408 },
    { id: 'hf_x', label: 'X HF', kind: 'hf_cloud', global_tokens: 2_895_249_408 },
    { id: 'hf_y', label: 'Y HF', kind: 'hf_cloud', global_tokens: 3_916_038_144 },
  ];
  assert.deepEqual(snaps.map((e) => O.chipLabel(e, snaps)), ['2.895B', '2.895B · HF', '3.916B']);
  const html = O.availableHtml(['hf_x', 'export_x', 'gone'], snaps);
  assert.ok(html.startsWith('<span class="ov-avail">Available on: '));
  assert.equal((html.match(/<button type="button" class="ov-chip ov-jump"/g) || []).length, 2);
  assert.ok(html.includes('data-snap="export_x"') && html.includes('data-snap="hf_x"') && html.includes('>2.895B · HF</button>'));
  assert.ok(html.includes('X &lt;b&gt;') && !html.includes('X <b>'));
  assert.equal(O.availableHtml([], snaps), '<span>Available on: no snapshot yet.</span>');
  assert.equal(O.availableHtml(undefined, undefined), '<span>Available on: no snapshot yet.</span>');
});

test('under-trained tooltip: token text, score, kind; hostile text is escaped', () => {
  const never = O.undertrainedTooltip({ id: 15, t: '<|file_sep|>', k: 'never', cos: 0.96412, count: 0, rank: 3, n: 0.71 });
  assert.equal(never.title, 'Never seen in training data · id 15');
  assert.ok(never.html.includes('<code>&lt;|file_sep|&gt;</code>'));
  assert.ok(never.html.includes('<b>0.9641</b>') && never.html.includes('rank 3') && never.html.includes('shard count 0'));
  const weak = O.undertrainedTooltip({ id: 32486, t: ' UDPHS ', k: 'weak', cos: 0.9581, count: 1234567, rank: 9 });
  assert.equal(weak.title, 'Weak token · id 32486');
  assert.ok(weak.html.includes('<code>␣UDPHS␣</code>') && weak.html.includes('1,234,567') && weak.html.includes('seen, but its embedding sits with the never-seen rows'));
  for (const s of HOSTILE) noRawMarkup(O.undertrainedTooltip({ id: 1, t: s, k: 'weak', cos: 0.5, count: 1 }).html, s);
});

test('cluster tooltip: counts, highest scores first, the rest counted; grouping by distance', () => {
  const ms = [];
  for (let i = 0; i < 14; i++) ms.push({ id: i, t: i === 3 ? HOSTILE[1] : `<t${i}>`, k: i < 11 ? 'never' : 'weak', cos: 0.9 + i / 1000 });
  const tt = O.clusterTooltip(ms, 5);
  assert.equal(tt.title, 'Under-trained tokens · 14 at this point');
  assert.ok(tt.html.includes('<b>11</b> never seen in training data') && tt.html.includes('<b>3</b> weak<br>'));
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
  const dup = O.snapshotLrStripHtml([{ id: 'e', kind: 'export', side: 'cloud', global_tokens: 2_895_249_408, lr_mult: 1, at_tokens: 1 },
    { id: 'h', kind: 'hf_cloud', side: 'cloud', global_tokens: 2_895_249_408, lr_mult: 1, at_tokens: 1 }], 'e');
  assert.ok(dup.includes('2.895B <b>×1</b>') && dup.includes('2.895B · HF <b>×1</b>') && dup.includes('cloud relay'));
  assert.ok(O.snapshotLrStripHtml([], 'a').includes('no snapshots') && O.snapshotLrStripHtml(null).includes('no snapshots'));
});

test('under-trained summary and table: ok and not-recorded', () => {
  assert.deepEqual(O.undertrainedSummary(null), { has: false, text: 'not recorded', reason: 'no overlay data' });
  assert.equal(O.undertrainedSummary({ status: 'not_recorded', reason: 'no histogram' }).reason, 'no histogram');
  const ut = { status: 'ok', never_trained_count: 65, weak_count: 7, fim_rate: 0, cosine_median_all: 0.08, cosine_median_never: 0.96,
    definition: { never: 'zero count', weak: 'top 50', score: 'cosine' }, histogram: { parent: 'shards', file: 'token_histogram.npy' },
    markers: [{ id: 0, t: '<pad>', k: 'never', cos: 0.96, rank: 12, count: 0 }, { id: 9, t: HOSTILE[1], k: 'weak', cos: 0.95, rank: 40, count: 7 }] };
  const s = O.undertrainedSummary(ut);
  assert.equal(s.has, true); assert.equal(s.never, 65); assert.equal(s.weak, 7); assert.equal(s.text, '65 never seen · 7 weak');
  const html = O.tokensHtml(ut);
  assert.ok(html.includes('<b>7</b> weak ids') && html.includes('<b>65</b> ids never seen in training data'));
  assert.ok(html.includes('measured · weights + shard histogram'));
  // weak first, each group under its own header; no "never-trained" / "weakly" spellings left
  const weakAt = html.indexOf('Weak: seen in training'), neverAt = html.indexOf('Never seen in training data: zero count');
  assert.ok(weakAt > 0 && neverAt > weakAt && html.indexOf('ov-group ov-weak') < html.indexOf('ov-group ov-never'));
  assert.ok(!/never-trained|weakly/i.test(html));
  assert.ok(html.includes('&lt;pad&gt;'));
  noRawMarkup(html, HOSTILE[1]);
  const snaps = [{ id: 'a', label: 'A', kind: 'export', global_tokens: 2_000_000_000 }];
  const empty = O.tokensHtml({ status: 'not_recorded', reason: 'no token histogram was supplied (--token-histogram)' }, ['a'], snaps);
  assert.ok(empty.includes('No under-trained token scan for this snapshot') && empty.includes('Reason: no token histogram was supplied'));
  assert.ok(empty.includes('Available on: ') && empty.includes('data-snap="a"') && !empty.includes('<table'));
  const none = O.tokensHtml(null);
  assert.ok(none.includes('No under-trained token scan for this snapshot') && none.includes('--token-histogram') && none.includes('Available on: no snapshot yet.'));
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
  // a label match says whether the training progress was cross-checked
  assert.ok(O.benchmarkHtml({ status: 'ok', matched_by: 'label', progress_checked: ['global_tokens', 'step'], receipt: RECEIPT }).includes('global_tokens and step agree'));
  assert.ok(O.benchmarkHtml({ status: 'ok', matched_by: 'label', progress_checked: [], receipt: RECEIPT }).includes('no step or tokens to cross-check'));
});

const OPT = {
  status: 'ok', state_file: 'training_state.pt', state_step: 12600, matched_by: 'step',
  weights_check: { compared: 60, max_abs_diff: 0.000049, consistent: true },
  optimizer_options: { normuon: true, normuon_beta2: 0.95, ns_mode: 'turbo4', state_dtype: 'torch.float32' },
  layers: [
    { layer: 0, momentum_norm: { o_proj: 0.04, qkv_proj: 0.07, down_proj: 0.01, gate_up_proj: 0.02 }, neuron_row_gain: { min: 0.21, p05: 0.275, median: 0.78, p95: 1.75, max: 2.6 } },
    { layer: 1, momentum_norm: { o_proj: 0.02, qkv_proj: 0.035, down_proj: 0.005, gate_up_proj: 0.01 } },
  ],
  tensors: [
    { kind: 'adamw', role: 'embed_tokens', exp_avg_sq: { mean: 3.2e-10, max: 1e-3, zero_frac: 0 } },
    { kind: 'adamw', role: 'attn_norm', exp_avg_sq: { mean: 2e-7, max: 1e-4, zero_frac: 0 } },
    { kind: 'adamw', role: 'attn_norm', exp_avg_sq: { mean: 4e-7, max: 3e-4, zero_frac: 0 } },
    { kind: 'muon', role: 'o_proj', momentum_norm: 0.04 },
  ],
  neuron_field: { available: true, definition: 'NorMuon row gain: relative to the block' },
  embedding_rows_never_updated: { count: 0, ids: [] },
};

test('optimizer panel: momentum per layer, row gain (never called a step), AdamW second moments, missing states', () => {
  const html = O.optimizerHtml(OPT);
  assert.ok(html.includes('measured') && html.includes('state step 12600') && html.includes('NorMuon on (β₂ 0.95)'));
  assert.ok(html.includes('<td>L0</td>') && html.includes('<td>L1</td>') && html.includes('0.275 – 1.75'));
  assert.ok(html.includes('>row gain × p05–p95<') && html.includes('NorMuon row gain: relative to the block'));
  assert.ok(!/neuron step|step ×|step multiplier|smaller steps|larger steps/i.test(html), 'the gain must not be called a step');
  assert.ok(html.includes('width:100.0%') && html.includes('width:50.0%'));
  assert.ok(html.includes('<td>embed_tokens</td><td>1</td>') && html.includes('<td>attn_norm</td><td>2</td>'));
  assert.ok(html.includes('exp_avg_sq') && html.includes('<b>0</b>') && html.includes('different test from the Under-trained tokens tab'));
  const snaps = [{ id: 'a', label: 'A', kind: 'export', global_tokens: 2_000_000_000 }];
  const none = O.optimizerHtml({ status: 'not_recorded', reason: 'no optimizer state for this snapshot (HF weights only, no training state supplied)' }, ['a'], snaps);
  assert.equal((none.match(/o optimizer state for this snapshot/gi) || []).length, 1, 'the reason must not repeat the title');
  assert.ok(none.includes('--train-state [SNAPSHOT_ID=]PATH') && none.includes('Available on: ') && none.includes('data-snap="a"') && !none.includes('<table'));
  const bare = O.optimizerHtml(null);
  assert.ok(bare.includes('No optimizer state for this snapshot') && bare.includes('--train-state') && bare.includes('Available on: no snapshot yet.'));
  const mismatch = O.optimizerHtml({ status: 'state_mismatch', reason: 'x', check: { compared: 60, max_abs_diff: 0.25 } });
  assert.ok(mismatch.includes('does not match this snapshot') && mismatch.includes('largest gap 0.25 over 60 norm gains') && mismatch.includes('--train-state'));
  assert.ok(O.optimizerHtml({ status: 'mapping_failed', reason: 'order and shape' }).includes('could not be mapped'));
});

const FP8_RUN = { fp8: { note: 'computed on the fly', source: 'orrery/lowprec_training.py', configured: { ocp_fp8_linear: true, switch_tokens: 12_750_000_000, decay_to_bf16_frac: 0.15 } } };
const FP8_SNAPS = [
  { id: 'a', label: 'a', kind: 'export', side: 'local', global_tokens: 2_250_000_000, regime: 'fp8' },
  { id: 'b', label: 'b', kind: 'export', side: 'cloud', global_tokens: 2_895_249_408, regime: null, relay_regime: 'fp8' },
  { id: 'c', label: 'c', kind: 'hf_cloud', side: 'cloud', global_tokens: 2_895_249_408, regime: 'fp8' },
];
const STATE_OK = { status: 'ok', run_id: 'r1', scales_stored: false, scale_tensors_stored: [],
  lowprec_opts: { ocp_fp8_linear: true, ocp_fp8_recipe: 'tensorwise', fp8_decay_to_bf16_frac: 0.15, sr_bf16_weights: true } };

test('FP8 panel, local snapshot: cards first, the switch names its config, regimes per snapshot from the server', () => {
  const snap = { precision: { status: 'ok', kind: 'structural', side: 'local', regime: 'fp8', reason: 'before the configured switch at 12,750,000,000 tokens',
    recipe: 'tensorwise', switch_tokens: 12_750_000_000, switch_source: 'config', config_source: 'local run_start record' }, fp8_state: STATE_OK };
  const html = O.fp8Html(FP8_RUN, snap, FP8_SNAPS);
  assert.ok(html.includes('>FP8<') && html.includes('12.75B') && html.includes('tensorwise') && html.includes('no FP8 scale or amax tensor'));
  assert.ok(html.includes('configured, from local run_start record'));
  assert.ok(html.indexOf('ov-cards') < html.indexOf('computed on the fly'), 'the cards lead; the long structural note follows');
  assert.ok(html.includes('2.25B FP8') && html.includes('2.895B not recorded') && html.includes('2.895B · HF FP8'));
  assert.ok(html.includes('another relay state records FP8'));
  assert.ok(!html.includes('Configs disagree') && !html.includes('Two runs'));
  const logged = structuredClone(snap);
  Object.assign(logged.precision, { kind: 'measured', regime: 'bf16', switch_tokens: 12_600_000_000, switch_source: 'logged event' });
  const lh = O.fp8Html(FP8_RUN, logged, FP8_SNAPS);
  assert.ok(lh.includes('>BF16<') && lh.includes('12.6B') && lh.includes('logged by the trainer'));
  // a local state whose own config differs from run_start: the notice sits above the cards
  const odd = structuredClone(snap);
  odd.fp8_state.lowprec_opts.fp8_decay_to_bf16_frac = 0;
  const warned = O.fp8Html(FP8_RUN, odd, FP8_SNAPS);
  assert.ok(warned.includes('Configs disagree') && warned.includes('fp8_decay_to_bf16_frac = 0;') && warned.includes('has 0.15'));
  assert.ok(warned.indexOf('Configs disagree') < warned.indexOf('ov-cards'));
});

test('FP8 panel, cloud snapshot: never the local switch; its own state, or "not recorded"', () => {
  const own = { precision: { status: 'ok', kind: 'structural', side: 'cloud', side_reason: 'its training state counts tokens from the hand-off', regime: 'fp8',
    reason: 'FP8 linears with no scheduled switch (fp8_decay_to_bf16_frac = 0)', recipe: 'tensorwise', switch_tokens: null, switch_source: 'config',
    config_source: "this snapshot's training state (run c1)" },
    fp8_state: { ...STATE_OK, run_id: 'c1', lowprec_opts: { ...STATE_OK.lowprec_opts, fp8_decay_to_bf16_frac: 0 } } };
  const html = O.fp8Html(FP8_RUN, own, FP8_SNAPS);
  assert.ok(html.includes('Two runs, two configs') && html.indexOf('Two runs, two configs') < html.indexOf('ov-cards'));
  assert.ok(html.includes('The FP8 → BF16 switch at 12.75B comes from the local run_start config') && html.includes('applies to the local run only'));
  assert.ok(html.includes('Its own training state records no FP8 → BF16 switch'));
  assert.ok(html.includes('<div class="v">none</div>') && html.includes('this snapshot&#39;s training state (run c1)'));
  assert.ok(!html.includes('Configs disagree'));
  const unknown = { precision: { status: 'not_recorded', side: 'cloud', side_reason: 'pulled from the cloud relay\'s checkpoints',
    reason: 'not recorded (cloud relay runs its own schedule)', assume: 'Do not assume the local run\'s FP8 -> BF16 switch: it belongs to the local run_start config.' },
    fp8_state: { status: 'not_recorded' } };
  const nh = O.fp8Html(FP8_RUN, unknown, FP8_SNAPS);
  assert.ok(nh.includes('not recorded (cloud relay runs its own schedule)') && nh.includes('Do not assume the local run'));
  assert.ok(nh.includes('<div class="v ov-dim">not recorded</div>') && !/class="v ov-(fp8|bf16)"/.test(nh), 'no regime may be shown for it');
  assert.ok(nh.includes('the 12.75B switch is the local run&#39;s') && nh.includes('No training state for this snapshot'));
  const hinted = structuredClone(unknown);
  hinted.precision.relay = { regime: 'fp8', reason: 'FP8 linears with no scheduled switch', config_source: 'extra.run_config of the training state of hf_x (run c1)' };
  const hh = O.fp8Html(FP8_RUN, hinted, FP8_SNAPS);
  assert.ok(hh.includes('>FP8?<') && hh.includes('training state of hf_x') && hh.includes('<div class="v ov-dim">not recorded</div>'));
  const bare = O.fp8Html({ fp8: {} }, null, []);
  assert.ok(bare.includes('no snapshots') && bare.includes('not recorded') && !/class="v ov-(fp8|bf16)"/.test(bare));
});

const SCHED = {
  status: 'ok', config_source: 'metrics.jsonl run_start r1', handoff: { global_tokens: 2_224_160_768, step: 12600 },
  config: { kind: 'wsd', warmup_steps: 200, warmup_tokens: 52_428_800, stable_end_tokens: 12_750_000_000, total_tokens: 15_000_000_000,
    min_lr_ratio: 0, base_lr: { muon: 0.001, adam: 0.0006 }, fp8: { switch_tokens: 12_750_000_000 } },
  cloud: { status: 'not_recorded', reason: 'not recorded (cloud relay runs its own schedule): no cloud training state has been supplied' },
};
const CLOUD_OK = { status: 'ok', origin_tokens: 2_224_160_768, end_tokens: 8_224_160_768, config_source: 'extra.run_config of the training state of hf_x (run c1)', differing_snapshots: [],
  config: { kind: 'wsd', warmup_steps: 20, warmup_tokens: 5_242_880, stable_end_tokens: 6_000_000_000, total_tokens: 6_000_000_000,
    min_lr_ratio: 0, base_lr: { muon: 0.001, adam: 0.0006 }, fp8: { switch_tokens: null } } };

test('schedule facts: the local schedule is labelled as such; the cloud relay has its own or is "not recorded"', () => {
  const snap = { global_tokens: 2_224_160_768, side: { side: 'local' }, lr: { status: 'ok', lr_mult: 1, at_tokens: 2_224_160_768, muon_lr: 0.001, adam_lr: 0.0006, scheduled_lr_mult: 1, config_source: 'local run_start record' } };
  const html = O.scheduleFactsHtml(SCHED, snap, 4_300_000_000);
  assert.ok(html.includes('<b>Local run_start schedule</b>') && html.includes('WSD') && html.includes('200 steps') && html.includes('52.4M') && html.includes('15B'));
  assert.ok(html.includes('FP8 → BF16 at 12.75B (local run only)') && html.includes('recorded lr_mult <b>1</b>') && html.includes('live</b> 4.3B'));
  assert.ok(html.includes('<b>Cloud relay schedule</b> · starts at the hand-off, 2.224B') && html.includes('not recorded (cloud relay runs its own schedule)'));
  assert.ok(html.includes('(local run)') && html.includes('→ Muon 0.001 · AdamW 6.00e-4') && html.includes('(local run_start record)'));
  const withCloud = O.scheduleFactsHtml({ ...SCHED, cloud: CLOUD_OK }, snap, 0);
  assert.ok(withCloud.includes('warmup 20 steps (5.2M tokens)') && withCloud.includes('no decay phase, ends at 8.224B') && withCloud.includes('No FP8 → BF16 switch.'));
  assert.ok(withCloud.includes('training state of hf_x') && !withCloud.includes('not recorded (cloud relay'));
  // a cloud snapshot with no relay config: the logged multiplier is shown, no peak LR and no scheduled value are made up
  const cloudSnap = { global_tokens: 3_916_038_144, side: { side: 'cloud' }, lr: { status: 'ok', lr_mult: 1, at_tokens: 3_915_907_072,
    config_note: 'peak LR and scheduled value not recorded (cloud relay runs its own schedule)' } };
  const ch = O.scheduleFactsHtml(SCHED, cloudSnap, 0);
  assert.ok(ch.includes('(cloud relay)') && ch.includes('peak LR and scheduled value not recorded') && !ch.includes('→ Muon') && !ch.includes('· scheduled'));
  // ... and when another relay state's config exists it is a hint on its own line, after the measured sentence
  const hinted = O.scheduleFactsHtml(SCHED, { global_tokens: 3_916_038_144, side: { side: 'cloud' }, lr: { status: 'ok', lr_mult: 1, at_tokens: 3_915_907_072,
    log: 'cloud', log_source: 'cloud relay log', log_matches_side: true, config_note: 'peak LR and scheduled multiplier: not recorded for this snapshot',
    relay: { config_source: 'extra.run_config of the training state of hf_x', base_lr: { muon: 0.001, adam: 0.0006 }, scheduled_lr_mult: 1 },
    assume: 'The relay state of hf_x records this configuration. It applies here only if this snapshot comes from the same relay run.' } }, 0);
  const [measured, hintLine] = hinted.split('<div class="ov-facts ov-hintline">');
  const sentence = measured.slice(measured.lastIndexOf('<b>Selected snapshot</b>'));
  assert.ok(sentence.includes('in the cloud relay log') && sentence.includes('peak LR and scheduled multiplier: not recorded for this snapshot'));
  assert.ok(!sentence.includes('Muon') && !sentence.includes('scheduled 1') && !sentence.includes('hf_x'));
  assert.ok(hintLine.includes('relay config seen elsewhere') && hintLine.includes('applies here only if') && hintLine.includes('Muon 0.001') && hintLine.includes('hf_x'));
  // a multiplier borrowed from the other run's log says so and carries no absolute LR
  const borrowed = O.scheduleFactsHtml(SCHED, { global_tokens: 2_224_160_768, side: { side: 'local' }, lr: { status: 'ok', lr_mult: 0.25, at_tokens: 2_224_000_000,
    log: 'cloud', log_source: 'cloud relay log (no record in the local run log (metrics.jsonl) near this export)', log_matches_side: false,
    config_note: "peak LR not computed: the multiplier comes from the other run's log", scheduled_lr_mult: 1, config_source: 'local run_start record' } }, 0);
  assert.ok(borrowed.includes('class="ov-bad">in the cloud relay log (no record in the local run log') && !borrowed.includes('→ Muon'));
  const missing = O.scheduleFactsHtml(SCHED, { global_tokens: 5, lr: { status: 'not_recorded', reason: 'no lr_mult record within 40M tokens' } }, 0);
  assert.ok(missing.includes('LR not logged at this snapshot') && missing.includes('no lr_mult record within 40M tokens') && missing.includes('no live telemetry'));
  assert.ok(O.scheduleFactsHtml({ status: 'not_recorded', reason: 'no run_start' }, null, 0).includes('Schedule not recorded'));
  // no hand-off and no relay records: the cloud line is left out
  assert.ok(!O.scheduleFactsHtml({ ...SCHED, handoff: null }, snap, 0).includes('Cloud relay schedule'));
});

test('RoPE facts: wavelengths, the structural tag and the document-mask note', () => {
  const wl = Array.from({ length: 64 }, (_, i) => 2 * Math.PI * 10000 ** (2 * i / 128));
  const rope = { status: 'ok', theta: 10000, head_dim: 128, pairs: 64, window_tokens: 2048, source: 'cfg', wavelength_tokens: wl };
  const mask = { status: 'ok', intra_doc_mask: true, document_start_id: 15, document_start_text: '<|file_sep|>',
    note: 'On packed training rows RoPE positions restart at 0 at every document-start token; attention is blocked across files.' };
  const html = O.ropeFactsHtml(rope, mask);
  assert.ok(html.top.includes('structural') && html.top.includes('θ = 10,000') && html.top.includes('64 dimension pairs'));
  assert.ok(html.top.includes('RoPE (rotary position embedding)'));
  assert.ok(html.top.includes('6.28 tokens') && html.top.includes('54,410 tokens'));
  assert.ok(html.mask.includes('restart') && html.mask.includes('blocked across files') && html.mask.includes('&lt;|file_sep|&gt;') && html.mask.includes('id 15'));
  assert.ok(O.ropeFactsHtml(rope, { status: 'not_recorded', reason: 'no config.json' }).mask.includes('no config.json'));
});
