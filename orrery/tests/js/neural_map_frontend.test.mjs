// Unit tests for the pure helpers of the Orrery neural map (orrery-zero/ops/neural_map/index.html).
//
// The page keeps its formatting / escaping / validation / keyboard-guard code in one classic script block
// (<script id="orrery-map-pure">) that touches neither the DOM nor three.js. This file evaluates exactly that
// block out of index.html in a node:vm context and tests it: what is tested is the code the browser runs.
//
// Run: node --test orrery/tests/js/neural_map_frontend.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const INDEX = path.resolve(HERE, '..', '..', '..', 'orrery-zero', 'ops', 'neural_map', 'index.html');
const html = fs.readFileSync(INDEX, 'utf8');

function pureBlock() {
  const m = html.match(/<script id="orrery-map-pure">\r?\n([\s\S]*?)<\/script>/);
  assert.ok(m, 'index.html must contain <script id="orrery-map-pure">');
  return m[1];
}
function moduleBlock() {
  const m = html.match(/<script type="module">\r?\n([\s\S]*?)<\/script>/);
  assert.ok(m, 'index.html must contain the inline module');
  return m[1];
}
const sandbox = { window: {} };
vm.runInNewContext(pureBlock(), sandbox, { filename: 'orrery-map-pure.js' });
const P = sandbox.window.__orreryMapTest;
// Objects made inside the vm context have another realm's prototypes: compare by value.
const plain = (v) => JSON.parse(JSON.stringify(v));

const HOSTILE = ['<pad>', '<im_start>', '<img src=x onerror=1>', '"quoted"', "it's", 'a & b', '</code><script>alert(1)</script>', '&lt;already&gt;'];
// The only markup the tooltip templates may emit themselves.
const stripOwnTags = (s) => s.replace(/<\/?code>|<br>|<span class="tt-hint">|<\/span>/g, '');

test('the pure block exposes the helpers the module imports', () => {
  assert.equal(typeof P, 'object');
  const m = moduleBlock().match(/const \{([\s\S]*?)\} = window\.__orreryMapTest;/);
  assert.ok(m, 'module must destructure window.__orreryMapTest');
  const names = m[1].split(',').map((s) => s.trim()).filter(Boolean);
  assert.ok(names.length >= 15, `expected the module to import many helpers, got ${names.length}`);
  for (const n of names) assert.ok(n in P, `module imports ${n} but the pure block does not export it`);
  // the module must not carry a second, untested copy of the escaping / labelling helpers
  assert.doesNotMatch(moduleBlock(), /function escapeHtml\s*\(/);
  assert.doesNotMatch(moduleBlock(), /const kindLabel\s*=/);
});

test('escapeHtml neutralises every HTML metacharacter', () => {
  assert.equal(P.escapeHtml('<pad>'), '&lt;pad&gt;');
  assert.equal(P.escapeHtml('<im_start>'), '&lt;im_start&gt;');
  assert.equal(P.escapeHtml('<img src=x onerror=1>'), '&lt;img src=x onerror=1&gt;');
  assert.equal(P.escapeHtml('a & b'), 'a &amp; b');
  assert.equal(P.escapeHtml('"q" \'s\''), '&quot;q&quot; &#39;s&#39;');
  assert.equal(P.escapeHtml('&lt;'), '&amp;lt;');
  assert.equal(P.escapeHtml(null), 'null');
  assert.equal(P.escapeHtml(12), '12');
  for (const s of HOSTILE) assert.doesNotMatch(P.escapeHtml(s), /[<>"']/);
});

test('embedding tooltip: hostile token text, category and numbers cannot inject markup', () => {
  for (const t of HOSTILE) {
    for (const c of ['special', 'general', t]) {
      const tt = P.embedTooltip({ id: 7, t, c, n: 1.23456, d: 0.0123 });
      assert.doesNotMatch(tt.title, /[<>]/, `title leaked markup for ${t} / ${c}`);
      assert.doesNotMatch(stripOwnTags(tt.html), /[<>]/, `html leaked markup for ${t}`);
      assert.ok(tt.html.includes(P.escapeHtml(t)), 'the escaped token text is shown');
    }
  }
  const bad = P.embedTooltip({ id: '<b>1</b>', t: 'x', c: 'ident', n: '<img src=x onerror=1>', d: { toString: () => '<i>' } });
  assert.equal(bad.title, 'Token #? [identifier]');
  assert.doesNotMatch(stripOwnTags(bad.html), /[<>]/);
  assert.ok(bad.html.includes('‖e‖ — · Δe —'));
  const ok = P.embedTooltip({ id: 4, t: '<im_start>', c: 'special', n: 0.98765, d: 0.0312 });
  assert.equal(ok.title, 'Token #4 [special]');
  assert.ok(ok.html.startsWith('<code>&lt;im_start&gt;</code><br>‖e‖ 0.988 · Δe 3.1%'));
  assert.doesNotThrow(() => P.embedTooltip(undefined));
});

test('visibleToken draws leading / trailing spaces and control characters', () => {
  assert.equal(P.visibleToken(' if'), '␣if');
  assert.equal(P.visibleToken('  x '), '␣␣x␣');
  assert.equal(P.visibleToken('a b'), 'a b');
  assert.equal(P.visibleToken('   '), '␣␣␣');
  assert.equal(P.visibleToken('a\nb\t'), 'a↵b⇥');
  assert.equal(P.visibleToken(null), '');
  assert.ok(P.embedTooltip({ id: 1, t: ' if', c: 'keyword', n: 1, d: 0 }).html.includes('<code>␣if</code>'));
});

test('embedding categories: general has its own colour and a legend entry', () => {
  assert.notEqual(P.embedCatHex('general'), P.EMBED_CAT_OTHER_HEX);
  const hexes = ['special', 'keyword', 'syntax', 'ident', 'general'].map(P.embedCatHex);
  assert.equal(new Set(hexes).size, 5, 'five categories, five colours');
  assert.equal(P.embedCatHex('__proto__'), P.EMBED_CAT_OTHER_HEX);
  assert.equal(P.embedCatHex('constructor'), P.EMBED_CAT_OTHER_HEX);
  assert.equal(P.embedCatHex(undefined), P.EMBED_CAT_OTHER_HEX);
  const legend = P.embedLegendHtml();
  assert.equal((legend.match(/<span>/g) || []).length, 5);
  assert.ok(legend.includes('general text'));
  assert.match(legend, /background:#[0-9a-f]{6}/);
});

test('kindLabel maps known kinds and passes unknown ones through as plain text', () => {
  assert.equal(P.kindLabel('export'), 'stage export');
  assert.equal(P.kindLabel('hf_cloud'), 'HF cloud checkpoint');
  assert.equal(P.kindLabel('live_pt'), 'hourly checkpoint');
  assert.equal(P.kindLabel(undefined), 'checkpoint');
  assert.equal(P.kindLabel(''), 'checkpoint');
  assert.equal(P.kindLabel({}), 'checkpoint');
  assert.equal(P.kindLabel('toString'), 'toString');
  // unknown kinds are returned raw: every HTML call site wraps kindLabel in escapeHtml
  assert.equal(P.escapeHtml(P.kindLabel('<img src=x onerror=1>')), '&lt;img src=x onerror=1&gt;');
  assert.equal(P.kindLabel('x'.repeat(100)).length, 40);
  for (const m of moduleBlock().matchAll(/\$\{[^}]*kindLabel\([^`]*?\)/g)) {
    const line = m[0];
    if (line.includes('escapeHtml(kindLabel(')) continue;
    // the only unescaped use is the timeline label, which is written with textContent
    assert.ok(line.includes('kindLabel(entA.kind)'), `unescaped kindLabel in a template: ${line}`);
  }
});

test('number formatters never pass a non-number through', () => {
  assert.equal(P.fmtNum(1.23456, 2), '1.23');
  assert.equal(P.fmtNum('2.5', 1), '2.5');
  assert.equal(P.fmtNum(0, 3), '0.000');
  for (const bad of [null, undefined, '', ' ', NaN, Infinity, '<b>', {}, [], true, '1e999']) {
    assert.equal(P.fmtNum(bad, 2), '—', `fmtNum(${String(bad)})`);
    assert.equal(P.fmtPct(bad), '—', `fmtPct(${String(bad)})`);
  }
  assert.equal(P.fmtNum(null, 2, ''), '');
  assert.equal(P.fmtPct(0.2109), '21.1%');
  assert.equal(P.safeInt(12), '12');
  assert.equal(P.safeInt('3'), '3');
  for (const bad of [1.5, '<i>', null, undefined, {}, NaN]) assert.equal(P.safeInt(bad), '?');
  assert.equal(P.circKind('Q2'), 'Q2');
  for (const bad of ['"><img>', 'q', undefined, 3, 'constructor']) assert.equal(P.circKind(bad), '?');
});

const CLOUD = {
  ok: true, mode: 'hf_cloud', server_utc: '2026-12-10T08:42:12+00:00', step: 13967,
  global_tokens_committed: 2582511616, global_tokens_est: 2582511616, total_tokens_budget: 15000000000,
  progress_pct: 17.217, loss: 1.3323, grad_norm: 0.108485, steady_committed_tok_s: 51025.6,
  last_train_utc: '2026-12-10T08:42:02+00:00', diloco_version: 254, node1_share_pct: 23.9, active_run_peer_lost: 0,
  last_eval: { step: 13800, val_loss: 1.5604, val_bpb: 0.73307 },
  cloud_relay: {
    active: true, job_stage: 'RUNNING', flavor: 'rtx-pro-6000', gpu_name: 'NVIDIA RTX PRO 6000 Blackwell Server Edition',
    burst_index: 2, cloud_tokens: 358350848, recent_tok_s: 51025.6, live_spent_usd: 6.86, budget_cap_usd: 49.8,
    elapsed_minutes: 109.7, max_minutes: 348.0, remote_ckpt_step: 1174,
  },
  main_gpu: { name: 'NVIDIA GeForce RTX 5070 Ti', util_pct: 4.0, mem_used_mib: 2650.0, mem_total_mib: 16303.0, temp_c: 35.0 },
};
const LOCAL = { ...CLOUD, mode: 'local_2gpu', cloud_relay: null, steady_committed_tok_s: 12730.8 };
// Widest strings the top bar may show: 5 pills must fit 1440 px and 4 pills 1280 px (measured in a browser at
// 12 px mono, about 7.3 px per character). Longer text belongs in the title.
const MAX_VALUE_CHARS = 19;
const MAX_LABEL_CHARS = 20;

test('HUD strings in HF-cloud mode are short, complete in the title, and say nothing about DiLoCo', () => {
  const h = P.hudStrings(CLOUD);
  assert.equal(h.isCloud, true);
  assert.equal(h.tokens.text, '2.583B · 17.2%');
  assert.equal(h.tokens.title, '2.583B tokens committed of 15.0B (17.2%)');
  assert.equal(h.speed.text, 's13967 · 51.0k/s');
  assert.equal(h.speed.title, 'HF cloud · step 13967 · 51026 tok/s');
  assert.equal(h.loss.label, 'Loss / BPB s13800');
  assert.equal(h.loss.text, '1.332 / 0.7331');
  assert.equal(h.a.label, 'HF Cloud · RUNNING');
  assert.equal(h.a.text, '$6.86 / $49.80');
  assert.ok(h.a.title.includes('rtx-pro-6000') && h.a.title.includes('NVIDIA RTX PRO 6000'));
  assert.equal(h.b.text, 'B2 +0.358B · s1174');
  assert.ok(h.b.title.includes('cloud step 1174') && h.b.title.includes('110/348m'));
  assert.equal(h.speedTok, 51025.6);
  for (const part of [h.tokens, h.speed, h.loss, h.a, h.b]) {
    assert.ok(part.text.length <= MAX_VALUE_CHARS, `"${part.text}" is too long for a pill`);
    assert.ok(part.title.length >= part.text.length);
    assert.doesNotMatch(part.text + (part.label || ''), /DiLoCo/i);
  }
  for (const part of [h.loss, h.a, h.b]) assert.ok(part.label.length <= MAX_LABEL_CHARS, `label "${part.label}" is too long`);
});

test('HUD strings in local 2-GPU mode', () => {
  const h = P.hudStrings(LOCAL);
  assert.equal(h.isCloud, false);
  assert.equal(h.speed.text, 's13967 · 12.7k/s');
  assert.equal(h.a.label, 'DiLoCo 2-GPU');
  assert.equal(h.a.text, 'v254 · N1 23.9%');
  assert.equal(P.hudStrings({ ...LOCAL, active_run_peer_lost: 2 }).a.text, 'v254 · N1 23.9% · lost 2');
  assert.equal(h.b.label, 'Main GPU');
  assert.equal(h.b.text, '4% · 35°C · 2.6G');
  assert.ok(h.b.title.startsWith('NVIDIA GeForce RTX 5070 Ti'));
  for (const part of [h.tokens, h.speed, h.loss, h.a, h.b]) assert.ok(part.text.length <= MAX_VALUE_CHARS + 6, part.text);
  // an inactive relay in hf_cloud mode is not "cloud"
  assert.equal(P.hudStrings({ ...CLOUD, cloud_relay: { ...CLOUD.cloud_relay, active: false } }).isCloud, false);
});

test('missing telemetry is shown as a dash, never as zero or a hard-coded default', () => {
  for (const d of [{}, null, undefined, { ok: true, mode: 'local_2gpu' }, { mode: 'hf_cloud', cloud_relay: { active: true } }]) {
    const h = P.hudStrings(d);
    for (const part of [h.tokens, h.speed, h.loss, h.a, h.b]) {
      assert.ok(part.text.includes('—'), `expected a dash in "${part.text}"`);
      assert.doesNotMatch(part.text, /\d/, `"${part.text}" invents a number`);
      assert.doesNotMatch(part.title, /49\.8|15\.0B|18000|rtx-pro-6000/, `"${part.title}" carries a hard-coded default`);
    }
    assert.equal(h.speedTok, null);
  }
  const h = P.hudStrings({ mode: 'hf_cloud', cloud_relay: { active: true, live_spent_usd: 1.5 } });
  assert.equal(h.a.text, '$1.50 / —');
  assert.equal(h.a.label, 'HF Cloud · —');
  assert.equal(P.hudStrings({ loss: 1.5 }).loss.text, '1.500 / —');
  assert.equal(P.hudStrings({ step: 12 }).speed.text, 's12 · —');
  // progress is derived when both parts exist, but not invented
  assert.equal(P.hudStrings({ global_tokens_est: 3e9, total_tokens_budget: 15e9 }).tokens.text, '3.000B · 20.0%');
  assert.equal(P.hudStrings({ global_tokens_est: 3e9 }).tokens.text, '3.000B');
  // hostile strings in telemetry stay plain text of bounded length (they are set with textContent / .title)
  const hx = P.hudStrings({ mode: 'hf_cloud', cloud_relay: { active: true, job_stage: '<img src=x onerror=1>'.repeat(5) } });
  assert.ok(hx.a.label.length <= 'HF Cloud · '.length + 14);
});

test('gradNormWobble: only a fresh local gradient norm moves the neurons', () => {
  assert.equal(P.gradNormWobble(LOCAL, false), 0.108485);
  assert.equal(P.gradNormWobble(CLOUD, true), 0, 'cloud mode: no wobble even though a (stale local) grad_norm is present');
  assert.equal(P.gradNormWobble({ ...LOCAL, grad_norm: null }, false), 0);
  assert.equal(P.gradNormWobble({ ...LOCAL, grad_norm: '0.5' }, false), 0);
  assert.equal(P.gradNormWobble({ ...LOCAL, last_train_utc: '2026-12-10T06:00:00+00:00' }, false), 0, 'stale');
  assert.equal(P.gradNormWobble({ ...LOCAL, last_train_utc: null }, false), 0, 'freshness unknown');
  assert.equal(P.gradNormWobble({ ...LOCAL, grad_norm: 9 }, false), 1.5);
  assert.equal(P.gradNormWobble(null, false), 0);
});

test('link status chip', () => {
  assert.deepEqual(plain(P.linkStatus({ lost: false })), { lost: false, text: '', title: '' });
  const never = P.linkStatus({ lost: true, everOk: false, error: 'HTTP 502' });
  assert.equal(never.text, 'LINK LOST · no telemetry yet');
  assert.ok(never.title.includes('HTTP 502'));
  const stale = P.linkStatus({ lost: true, everOk: true, lastOkMs: 1000, nowMs: 43000, error: 'timed out' });
  assert.equal(stale.text, 'LINK LOST · stats 42s old');
  assert.ok(stale.title.includes('timed out') && stale.title.includes('42s'));
  assert.equal(P.fmtAge(125000), '2m');
  assert.equal(P.fmtAge(3 * 3600 * 1000), '3.0h');
  assert.equal(P.fmtAge(-5), '0s');
});

test('pulse wording is mode-aware: no DiLoCo merge is claimed in HF-cloud mode', () => {
  assert.equal(P.pulseButton(true).label, '⚡ Pulse');
  assert.match(P.pulseButton(true).title, /no DiLoCo merge/);
  assert.equal(P.pulseButton(false).label, '⚡ Sync Wave');
  assert.doesNotMatch(P.pulseButton(null).title, /DiLoCo/);
  assert.match(P.toastText('replay', { isCloud: true }), /Checkpoint pulse · replay/);
  assert.match(P.toastText('replay', { isCloud: false }), /DiLoCo merge wave · replay/);
  assert.doesNotMatch(P.toastText('replay', { isCloud: null }), /DiLoCo|Checkpoint/);
  assert.equal(P.toastText('boot', { isCloud: true, count: 29 }), 'Orrery 1B Neural Cathedral · weights of 29 checkpoints loaded · HF cloud run (no DiLoCo merge)');
  assert.match(P.toastText('boot', { isCloud: false, count: 1 }), /1 checkpoint loaded · local 2-GPU DiLoCo run$/);
  assert.doesNotMatch(P.toastText('boot', { isCloud: null, count: 3 }), /DiLoCo|HF/);
  assert.equal(P.toastText('hf_ckpt', { count: 1174, gpu: 'NVIDIA RTX PRO 6000' }), '⚡ HF cloud checkpoint saved · cloud step 1174 · NVIDIA RTX PRO 6000');
  assert.equal(P.toastText('diloco', { count: 255 }), '⚡ DiLoCo outer sync v255 merged (main + node1)');
  assert.equal(P.toastText('new_keep', { label: '2.6B' }), 'New checkpoint 2.6B is on the timeline · your position is kept · ↩ Live (L) goes to it');
  assert.match(P.toastText('new_follow', { label: '2.6B' }), /following live/);
  for (const k of ['boot', 'replay', 'hf_ckpt', 'diloco']) assert.doesNotMatch(P.toastText(k, {}), /Real Weights Active|5070|9060/);
});

test('ΔW baseline wording names the baseline checkpoint', () => {
  const b = P.deltaBaselineText({ delta_baseline_label: '2.224B (s12600)', delta_baseline_id: 'export_x', delta_tokens: 233570304 });
  assert.deepEqual(plain(b), { has: true, label: '2.224B (s12600)', short: 'vs 2.224B (s12600)', long: 'vs 2.224B (s12600) (+234M tok)' });
  assert.equal(P.deltaBaselineText({ delta_baseline_id: 'export_x' }).short, 'vs export_x');
  const none = P.deltaBaselineText({ delta_baseline_label: null, delta_baseline_id: null });
  assert.equal(none.has, false);
  assert.equal(none.short, 'no earlier checkpoint');
  assert.equal(P.deltaBaselineText(undefined).has, false);
  // the old fixed wording is gone from the page
  assert.doesNotMatch(html, /vs previous checkpoint|since the previous checkpoint/);
});

const VIEWER = { layers: 20, qHeads: 16, kvHeads: 4, intermediate: 5632 };
function goodSnapshot() {
  const layers = [];
  for (let l = 0; l < 20; l++) {
    layers.push({
      layer: l, attn_norm_mean: 1, ffn_norm_mean: 1, value_resid_gain: 0.5,
      q_heads: Array.from({ length: 16 }, (_, h) => ({ h, kv: h >> 2, qn: 10 + h, on: 9, qd: 0.01, od: 0.02, rk: 60 })),
      kv_heads: Array.from({ length: 4 }, (_, kv) => ({ kv, kn: 5, vn: 6, kd: 0.01, vd: 0.02, krk: 50, vrk: 70 })),
      mlp: { mean_energy: 2, hist: [1, 2], hist_range: [0, 1] },
    });
  }
  return {
    id: 'snap_a', label: '1.000B (s1)', kind: 'export',
    arch: { num_layers: 20, num_q_heads: 16, num_kv_heads: 4, intermediate_size: 5632 },
    global_stats: { neuron_energy_mean: 2, neuron_energy_p99: 3, neuron_delta_mean: 0.1, neuron_delta_p95: 0.2 },
    layers,
    circuits: [{ sl: 0, sh: 1, dl: 1, dk: 'Q', dh: 2, s: 0.04, ds: 0.001 }],
    embeddings: [{ id: 0, t: '<pad>', c: 'special', x: 0, y: 0, z: 0, n: 1, d: 0 }],
  };
}

test('validateSnapshot accepts a well-formed snapshot and names what is wrong with a bad one', () => {
  assert.equal(P.validateSnapshot(goodSnapshot(), VIEWER), null);
  const noArch = goodSnapshot(); delete noArch.arch;
  assert.equal(P.validateSnapshot(noArch, VIEWER), null, 'arch is optional: the viewer counts are used');

  const cases = [
    [(s) => null, /not a JSON object/],
    [(s) => [], /not a JSON object/],
    [(s) => 'x', /not a JSON object/],
    [(s) => { s.layers.pop(); return s; }, /expected 20 layers, got 19/],
    [(s) => { delete s.layers; return s; }, /layers is missing/],
    [(s) => { s.layers[3].q_heads.pop(); return s; }, /layer 3: expected 16 q_heads/],
    [(s) => { s.layers[5].kv_heads.push({}); return s; }, /layer 5: expected 4 kv_heads/],
    [(s) => { s.layers[2] = null; return s; }, /layer 2 is not an object/],
    [(s) => { s.layers[1].q_heads[4].on = 'NaN'; return s; }, /layer 1 q_head 4: on is not a finite number/],
    [(s) => { s.layers[1].q_heads[4] = null; return s; }, /q_head 4 is not an object/],
    [(s) => { s.layers[7].kv_heads[0].vrk = null; return s; }, /layer 7 kv_head 0: vrk/],
    [(s) => { delete s.layers[0].mlp; return s; }, /layer 0: mlp is missing/],
    [(s) => { delete s.global_stats; return s; }, /global_stats is missing/],
    [(s) => { s.global_stats.neuron_delta_p95 = Infinity; return s; }, /global_stats\.neuron_delta_p95/],
    [(s) => { s.arch.num_layers = 12; return s; }, /arch\.num_layers is 12 but this viewer draws 20/],
    [(s) => { s.arch.num_q_heads = 8; return s; }, /arch\.num_q_heads is 8/],
    [(s) => { s.arch.num_kv_heads = '4'; return s; }, /arch\.num_kv_heads is not a positive integer/],
    [(s) => { s.arch.intermediate_size = 4096; return s; }, /intermediate_size is 4096/],
  ];
  for (const [mutate, re] of cases) {
    const why = P.validateSnapshot(mutate(goodSnapshot()), VIEWER);
    assert.equal(typeof why, 'string', `expected a refusal matching ${re}`);
    assert.match(why, re);
  }
});

test('sanitizeSnapshot drops rows the renderer cannot index and takes its id from the index entry', () => {
  const s = goodSnapshot();
  s.circuits.push(
    { sl: 0, sh: 1, dl: 1, dk: 'V', dh: 3, s: 0.02 },                    // ok; no delta is "no prior score", not 0
    { sl: 0, sh: 1, dl: 1, dk: 'V', dh: 4, s: 0.02, ds: 0 },             // KV head out of range
    { sl: 0, sh: 16, dl: 1, dk: 'Q', dh: 0, s: 0.02, ds: 0 },            // source head out of range
    { sl: 20, sh: 0, dl: 1, dk: 'Q', dh: 0, s: 0.02, ds: 0 },            // layer out of range
    { sl: 0, sh: 0, dl: 1, dk: '<img src=x onerror=1>', dh: 0, s: 0.02, ds: 0 },
    { sl: 0, sh: 0, dl: 1, dk: 'Q', dh: 0, s: 'big', ds: 0 },
    { sl: '0', sh: 0, dl: 1, dk: 'Q', dh: 0, s: 0.02, ds: 0 },
    null,
  );
  const out = P.sanitizeSnapshot(s, VIEWER, { id: 'entry_id', delta_baseline_label: '0.9B' });
  assert.deepEqual(plain(out), { droppedCircuits: 7, droppedEmbeddings: 0 });
  assert.equal(s.circuits.length, 2);
  assert.equal(s.circuits[1].ds, null);
  assert.equal(s.circuits[0].ds, 0.001);
  assert.equal(s.id, 'entry_id');
  assert.equal(s.delta_baseline_label, '0.9B');
  assert.equal(s.embeddings.length, 1);

  const e = goodSnapshot();
  e.embeddings.push({ id: 1, t: 'x', c: 'ident', x: 'nope', y: 0, z: 0 });
  e.label = null;
  assert.equal(P.sanitizeSnapshot(e, VIEWER, {}).droppedEmbeddings, 2);
  assert.deepEqual(plain(e.embeddings), []);
  assert.equal(e.label, 'snap_a');
  const n = goodSnapshot(); n.circuits = 'x'; n.embeddings = undefined;
  assert.doesNotThrow(() => P.sanitizeSnapshot(n, VIEWER));
  assert.deepEqual(plain([n.circuits, n.embeddings]), [[], []]);
});

test('validIndexEntry only accepts same-server snapshot URLs', () => {
  const ok = { id: 'hf_step_0013426', json_url: '/api/snapshot/hf_step_0013426.json', bin_url: '/api/snapshot/hf_step_0013426.bin', global_tokens: 2457731072 };
  assert.equal(P.validIndexEntry(ok), true);
  assert.equal(P.validIndexEntry({ ...ok, id: 'export_1b-stage-2_25B-relay', json_url: '/api/snapshot/export_1b-stage-2_25B-relay.json' }), true);
  for (const bad of [
    null, 'x', {}, { ...ok, id: '<img>' }, { ...ok, id: '' }, { ...ok, json_url: 'https://evil.example/x.json' },
    { ...ok, json_url: '//evil.example/api/snapshot/x.json' }, { ...ok, bin_url: '/api/snapshot/../../x.bin' },
    { ...ok, bin_url: '/api/rescan' }, { ...ok, global_tokens: '1' }, { ...ok, global_tokens: NaN }, { ...ok, global_tokens: -1 },
  ]) assert.equal(P.validIndexEntry(bad), false, JSON.stringify(bad));
});

test('remapScrub: a new checkpoint is followed only from the newest snapshot', () => {
  const prev = ['a', 'b', 'c'];
  assert.deepEqual(plain(P.remapScrub([], ['a', 'b'], 0)), { t: 1, follow: true }, 'first load opens on the newest');
  assert.deepEqual(plain(P.remapScrub(prev, ['a', 'b', 'c', 'd'], 2)), { t: 3, follow: true }, 'on the newest: follow live');
  assert.deepEqual(plain(P.remapScrub(prev, ['a', 'b', 'c', 'd'], 0.25)), { t: 0.25, follow: false }, 'mid-morph position kept');
  assert.deepEqual(plain(P.remapScrub(prev, ['a', 'b', 'c', 'd'], 1)), { t: 1, follow: false });
  assert.deepEqual(plain(P.remapScrub(prev, ['z', 'a', 'b', 'c'], 1)), { t: 2, follow: false }, 'same snapshot after an insert before it');
  assert.deepEqual(plain(P.remapScrub(prev, ['a', 'x', 'b', 'c'], 0.25)), { t: 0, follow: false }, 'pair split: snap to the nearer one');
  assert.deepEqual(plain(P.remapScrub(prev, ['a', 'x', 'b', 'c'], 0.75)), { t: 2, follow: false });
  assert.deepEqual(plain(P.remapScrub(prev, ['b', 'c'], 0)), { t: 0, follow: false }, 'the shown snapshot vanished: stay near');
  assert.deepEqual(plain(P.remapScrub(prev, ['q'], 1)), { t: 0, follow: false });
});

const el = (tagName, attrs = {}, parentElement = null, extra = {}) => ({
  tagName, parentElement, getAttribute: (n) => (n in attrs ? attrs[n] : null), ...extra,
});
const key = (k, target, extra = {}) => ({ key: k, target, ...extra });

test('keyboard guard: keys on interactive elements never start Morph', () => {
  const body = el('BODY');
  const canvas = el('CANVAS', {}, body);
  assert.equal(P.keyAction(key(' ', body)), 'play');
  assert.equal(P.keyAction(key(' ', canvas)), 'play');
  assert.equal(P.keyAction(key('ArrowLeft', body)), 'prev');
  assert.equal(P.keyAction(key('ArrowRight', body)), 'next');
  assert.equal(P.keyAction(key('h', body)), 'hud');
  assert.equal(P.keyAction(key('A', body)), 'arch');
  assert.equal(P.keyAction(key('t', body)), 'signals');
  assert.equal(P.keyAction(key('T', canvas)), 'signals');
  assert.equal(P.keyAction(key('x', body)), null);

  const typing = [
    el('INPUT', { type: 'checkbox' }, body), el('INPUT', { type: 'range' }, body), el('INPUT', { type: 'text' }, body),
    el('TEXTAREA', {}, body), el('SELECT', {}, body), el('DIV', { contenteditable: '' }, body),
    el('DIV', { contenteditable: 'true' }, body), el('DIV', {}, body, { isContentEditable: true }),
    el('SPAN', {}, el('DIV', { contenteditable: 'plaintext-only' }, body)), el('DIV', { role: 'textbox' }, body),
  ];
  for (const t of typing) {
    assert.equal(P.classifyTarget(t), 'typing');
    for (const k of [' ', 'ArrowLeft', 'ArrowRight', 'h', 'H', 'a', 'A', 'Enter']) {
      assert.equal(P.keyAction(key(k, t)), null, `${k} on ${t.tagName} must be left to the element`);
    }
    assert.equal(P.keyAction(key('Escape', t)), 'escape');
  }

  const interactive = [
    el('BUTTON', {}, body), el('A', { href: '#' }, body), el('DIV', { role: 'button', tabindex: '0' }, body),
    el('DIV', { role: 'slider' }, body), el('DIV', { tabindex: '0' }, body), el('SUMMARY', {}, body),
    el('SPAN', {}, el('BUTTON', {}, body)), el('DIV', { role: 'BUTTON' }, body),
  ];
  for (const t of interactive) {
    assert.equal(P.classifyTarget(t), 'interactive');
    for (const k of [' ', 'Spacebar', 'Enter', 'ArrowLeft', 'ArrowRight']) {
      assert.equal(P.keyAction(key(k, t)), null, `${k} on an interactive element must not be a global shortcut`);
    }
    assert.equal(P.keyAction(key('h', t)), 'hud', 'letters cannot activate a button, so H / A stay available');
    assert.equal(P.keyAction(key('Escape', t)), 'escape');
  }
  assert.equal(P.classifyTarget(el('DIV', { contenteditable: 'false' }, body)), 'none');
  assert.equal(P.classifyTarget(el('DIV', { tabindex: '-1' }, body)), 'none');
  assert.equal(P.classifyTarget(el('A', {}, body)), 'none', 'an anchor without href is not interactive');
  assert.equal(P.classifyTarget(null), 'none');

  for (const mod of ['ctrlKey', 'metaKey', 'altKey', 'isComposing']) assert.equal(P.keyAction(key(' ', body, { [mod]: true })), null);
  assert.equal(P.keyAction(key(' ', body, { repeat: true })), null, 'holding Space does not flicker play / pause');
  assert.equal(P.keyAction(key('ArrowRight', body, { repeat: true })), 'next');
  assert.equal(P.keyAction(null), null);
});

test('the page uses the guard and marks its custom controls as buttons', () => {
  const mod = moduleBlock();
  assert.match(mod, /switch \(keyAction\(e\)\)/);
  assert.doesNotMatch(mod, /getElementById\('btn-play'\)\.click\(\)/, 'Space must not synthesise a click on Morph');
  assert.match(mod, /class="circuit-item" role="button" tabindex="0"/);
  assert.match(mod, /class="gqa-q\$\{qSel \? ' sel' : ''\}" role="button" tabindex="0"/);
  assert.match(mod, /class="gqa-kv\$\{kvSel \? ' sel' : ''\}" role="button" tabindex="0"/);
  assert.equal((html.match(/class="lens-btn[^"]*" data-lens="\d" aria-pressed="(true|false)"/g) || []).length, 4);
  assert.equal((html.match(/class="q-btn[^"]*" data-q="\w+" aria-pressed="(true|false)"/g) || []).length, 4);
  assert.match(html, /id="arch-overlay"[^>]*role="dialog"[^>]*aria-modal="true"/);
});

test('half-float decode table', () => {
  const T = P.makeHalfTable();
  assert.equal(T.length, 65536);
  assert.equal(T[0x0000], 0);
  assert.equal(T[0x3C00], 1);
  assert.equal(T[0xC000], -2);
  assert.equal(T[0x3800], 0.5);
  assert.equal(T[0x7BFF], 65504);
  assert.equal(T[0x0001], Math.pow(2, -24));
  assert.ok(Math.abs(T[0x3555] - 1 / 3) < 1e-4);
  assert.equal(T[0x7C00], 0, '+inf decodes to 0');
  assert.equal(T[0xFC00], 0, '-inf decodes to 0');
  assert.equal(T[0x7E00], 0, 'NaN decodes to 0');
  const out = new Float32Array(4).fill(9);
  P.decodeHalfInto(new Uint16Array([0x3C00, 0xC000, 0x7C00]), out, T);
  assert.deepEqual(Array.from(out), [1, -2, 0, 9]);
});

// ---- view geometry: camera-hook fov, storey-label anchor, tied-weight ribbons ---------------------------

test('resolveFov: an omitted or unusable fov falls back, a usable one is kept', () => {
  assert.equal(P.resolveFov(undefined, 46), 46);
  assert.equal(P.resolveFov(null, 46), 46);
  assert.equal(P.resolveFov(NaN, 46), 46);
  assert.equal(P.resolveFov('80', 46), 46);
  assert.equal(P.resolveFov(0, 46), 46);
  assert.equal(P.resolveFov(1, 46), 46);
  assert.equal(P.resolveFov(170, 46), 46);
  assert.equal(P.resolveFov(Infinity, 46), 46);
  assert.equal(P.resolveFov(80, 46), 80);
  assert.equal(P.resolveFov(12.5, 46), 12.5);
});

test('the camera hook: setView and applyPreset restore the default fov, setCamera keeps the current one', () => {
  const m = moduleBlock();
  assert.match(m, /const DEFAULT_FOV = 46;/);
  assert.match(m, /new THREE\.PerspectiveCamera\(DEFAULT_FOV,/);
  const hook = m.slice(m.indexOf('window.__orreryCam = {'));
  assert.match(hook, /return camPlace\(pos, tgt, resolveFov\(v\.fov, DEFAULT_FOV\)\);/);
  assert.match(hook, /setCamera: \(c = \{\}\) => camPlace\([^\n]*, c\.fov\),/);
  assert.match(hook, /camPlace\(new THREE\.Vector3\(\.\.\.p\.pos\), new THREE\.Vector3\(\.\.\.p\.tgt\), DEFAULT_FOV\)/);
  assert.match(hook, /defaultFov: DEFAULT_FOV/);
  // camPlace resolves against the current fov, so only an explicit, usable setCamera fov changes it
  assert.match(m, /const f = resolveFov\(fov, camera\.fov\);/);
  // setLens (and the other redraw-only calls) must not run the orbit controls, which can shift a hand-placed pose
  const lens = hook.slice(hook.indexOf('  setLens:'), hook.indexOf('  setChrome:'));
  assert.match(lens, /renderOnce\(false\)/);
  assert.doesNotMatch(lens, /renderOnce\(\)|camPlace|controls\./);
  assert.match(m, /function renderOnce\(moveCamera = true\) \{[\s\S]{0,400}?if \(moveCamera\) controls\.update\(\);/);
});

test('ringSilhouetteXZ: the label anchor is the tangent point on the camera\'s left, at every azimuth', () => {
  const R = 13;
  for (const D of [30, 46, 96, 210]) {
    for (let az = 0; az < 360; az += 15) {
      const a = (az * Math.PI) / 180;
      const cam = { x: D * Math.sin(a), z: D * Math.cos(a) };           // azimuth 0 = +Z, 90 = +X (hook convention)
      const right = { x: Math.cos(a), z: -Math.sin(a) };                // camera right when it looks at the axis
      const p = P.ringSilhouetteXZ(cam.x, cam.z, right.x, right.z, R);
      assert.ok(Math.abs(Math.hypot(p.x, p.z) - R) < 1e-9, 'anchor lies on the ring');
      // tangent: the sight line camera -> anchor is perpendicular to the ring radius at the anchor
      assert.ok(Math.abs((p.x - cam.x) * p.x + (p.z - cam.z) * p.z) < 1e-6, `tangent at az ${az}, D ${D}`);
      assert.ok(p.x * right.x + p.z * right.z < 0, `on the camera's left at az ${az}`);
      // it is the silhouette: no ring point projects further left (smaller right-coordinate / depth)
      const fwd = { x: -Math.sin(a), z: -Math.cos(a) };
      const screenX = (q) => ((q.x - cam.x) * right.x + (q.z - cam.z) * right.z) / ((q.x - cam.x) * fwd.x + (q.z - cam.z) * fwd.z);
      const sx = screenX(p);
      for (let k = 0; k < 72; k++) {
        const q = { x: R * Math.cos(k * Math.PI / 36), z: R * Math.sin(k * Math.PI / 36) };
        assert.ok(screenX(q) >= sx - 1e-9, `ring point ${k} is left of the anchor at az ${az}, D ${D}`);
      }
    }
  }
  // the anchor does not depend on the length of the right vector, and reuses the out object
  const out = { x: 0, z: 0 };
  assert.equal(P.ringSilhouetteXZ(0, 96, 5, 0, R, out), out);
  assert.deepEqual(plain(out), plain(P.ringSilhouetteXZ(0, 96, 1, 0, R)));
  assert.ok(out.x < 0);
});

test('ringSilhouetteXZ: a camera inside the ring or on the axis still gets a finite anchor away from itself', () => {
  const R = 13;
  for (const [cx, cz] of [[0, 0], [0, 0.3], [5, -2], [0, 13], [9.2, 9.2], [0, 14]]) {
    const p = P.ringSilhouetteXZ(cx, cz, 1, 0, R);
    assert.ok(Number.isFinite(p.x) && Number.isFinite(p.z));
    assert.ok(Math.abs(Math.hypot(p.x, p.z) - R) < 1e-9);
    assert.ok(Math.hypot(p.x - cx, p.z - cz) > 0.5 * R, `anchor too close to a camera at ${cx},${cz}`);
  }
  assert.deepEqual(plain(P.ringSilhouetteXZ(0, 0, 1, 0, R)), { x: -R, z: 0 });
  // degenerate right vector (camera looking straight down): still finite
  const d = P.ringSilhouetteXZ(0, 50, 0, 0, R);
  assert.ok(Number.isFinite(d.x) && Number.isFinite(d.z));
});

test('tieStrand: the ribbons leave the base, hug the stack and close on the crown', () => {
  const m = moduleBlock().match(/const TIE_SHAPE = \{ rBase: ([\d.]+), rBody: Q_RADIUS \+ ([\d.]+), rTop: ([\d.]+), turns: ([\d.]+) \};/);
  assert.ok(m, 'module must define TIE_SHAPE');
  const qR = Number(moduleBlock().match(/const Q_RADIUS = ([\d.]+);/)[1]);
  const mlpMin = Number(moduleBlock().match(/const MLP_R_MIN = ([\d.]+);/)[1]);
  const cfg = { rBase: Number(m[1]), rBody: qR + Number(m[2]), rTop: Number(m[3]), turns: Number(m[4]) };
  assert.ok(cfg.rBody > qR && cfg.rBody < mlpMin, 'the body rides between the query heads and the neuron field');
  assert.ok(cfg.rBase <= mlpMin, 'compact: the ribbons never leave the stack silhouette');
  assert.ok(Math.abs(P.tieStrand(0, 0.55, cfg).r - cfg.rBase) < 1e-9);
  assert.ok(Math.abs(P.tieStrand(1, 0.55, cfg).r - cfg.rTop) < 1e-9);
  assert.ok(Math.abs(P.tieStrand(0.5, 0.55, cfg).r - cfg.rBody) < 1e-9);
  assert.ok(Math.abs(P.tieStrand(0, 0.55, cfg).phi - 0.55) < 1e-12);
  assert.ok(Math.abs(P.tieStrand(1, 0.55, cfg).phi - (0.55 + cfg.turns * 2 * Math.PI)) < 1e-12);
  let prev = null;
  for (let i = 0; i <= 200; i++) {
    const s = P.tieStrand(i / 200, 0, cfg);
    assert.ok(s.r <= Math.max(cfg.rBase, cfg.rBody) + 1e-9 && s.r >= cfg.rTop - 1e-9, `radius out of range at ${i}`);
    if (prev) assert.ok(Math.abs(s.r - prev.r) < 0.6 && s.phi > prev.phi, `strand jumps at ${i}`);
    prev = { r: s.r, phi: s.phi };
  }
  // out-of-range t is clamped, and the out object is reused
  const out = { r: 0, phi: 0 };
  assert.equal(P.tieStrand(-3, 0, cfg, out), out);
  assert.ok(Math.abs(out.r - cfg.rBase) < 1e-9);
  assert.ok(Math.abs(P.tieStrand(7, 0, cfg).r - cfg.rTop) < 1e-9);
});

test('tieGlow and tieViewFade: bright ends, faint body, faded (not gone) in plan views', () => {
  assert.ok(Math.abs(P.tieGlow(0) - 1) < 1e-9 && Math.abs(P.tieGlow(1) - 1) < 1e-9);
  assert.ok(P.tieGlow(0.5) < 0.6 && P.tieGlow(0.5) > 0.2);
  for (let i = 0; i <= 20; i++) assert.ok(P.tieGlow(i / 20) > 0 && P.tieGlow(i / 20) <= 1);
  assert.equal(P.tieViewFade(0), 1);
  assert.equal(P.tieViewFade(0.5), 1);                 // elevation 30 degrees: untouched
  assert.equal(P.tieViewFade(-0.5), 1);
  assert.ok(Math.abs(P.tieViewFade(1) - 0.3) < 1e-9);  // straight down
  assert.ok(Math.abs(P.tieViewFade(-1) - 0.3) < 1e-9); // straight up
  assert.ok(Math.abs(P.tieViewFade(Math.sin(89 * Math.PI / 180)) - 0.3) < 1e-9);
  let prev = 1;
  for (let y = 0; y <= 1.0001; y += 0.02) { const f = P.tieViewFade(y); assert.ok(f <= prev + 1e-12 && f >= 0.3 - 1e-9); prev = f; }
  assert.equal(P.tieViewFade(NaN), 1);
});

test('scene wiring: labels pinned to the storey silhouette, mask plate parked beside the base caption', () => {
  const m = moduleBlock();
  // labels: right edge on the head ring's left silhouette, inside the neuron field's inner radius
  const lr = m.match(/const LABEL_R = Q_RADIUS \+ ([\d.]+);/);
  assert.ok(lr, 'LABEL_R must hang off the query-head radius, not the neuron field');
  const qR = Number(m.match(/const Q_RADIUS = ([\d.]+);/)[1]);
  assert.ok(qR + Number(lr[1]) < Number(m.match(/const MLP_R_MIN = ([\d.]+);/)[1]));
  assert.match(m, /sp\.center\.set\(1, 0\.5\);/);
  const place = m.slice(m.indexOf('function placeLabels()'), m.indexOf('// Automation hook for screenshot surveys'));
  assert.match(place, /ringSilhouetteXZ\(camera\.position\.x, camera\.position\.z, _right\.x, _right\.z, LABEL_R, _anchor\)/);
  assert.match(place, /labelGroup\.visible = state\.showLabels && !steep;/);
  assert.match(place, /captionGroup\.visible = !steep;/);
  assert.match(place, /maskPlate\.position\.copy\(capE\.position\)\.addScaledVector\(_right, step\)/);
  assert.match(place, /tieMat\.opacity = TIE_OPACITY \* tieFade;/);
  // the plate is no longer a free-standing world-space board beside the stack
  assert.doesNotMatch(m, /polar\(33\.0,/);
  assert.match(m, /captionGroup\.add\(maskPlate\);/);
  assert.match(m, /sizeAttenuation: false \}\)\);\r?\nmaskPlate\.scale/);
  // hidden with the captions in plan views, so it must not be hoverable there
  assert.match(m, /if \(tieGroup\.visible && captionGroup\.visible && first\(maskPlate\)\) return \{ type: 'MASK' \};/);
  // annotations are not depth-tested: geometry in front must not punch holes in the caption, plate or labels
  for (const who of ['maskPlate', 'capE', 'capL', 'sp']) {
    assert.match(m, new RegExp(`\\b${who}\\.material\\.depthTest = false;\\r?\\n\\s*(?:capL\\.material\\.depthTest = false;\\r?\\n\\s*)?(?:capE|${who})\\.renderOrder = 10;`), `${who} must be drawn on top`);
  }
  // the column is thinned through the pure helper, selected / hovered storey first, then the two ends
  assert.match(place, /const k = labelFitScale\(_labelY, gap, LABEL_MIN_SCALE\);/);
  assert.match(place, /declutterLabels\(_labelY, gap \* k, _labelPrio, _labelShow\);/);
  assert.match(m, /const _labelPrio = \[-1, -1, 0, NUM_LAYERS - 1\];/);
  // the tie keeps its meaning in the tooltip and the architecture legend
  assert.match(m, /lm_head\.weight is the same tensor as embed_tokens\.weight<br>\(32768 × 2048\)/);
  assert.match(html, /the same 32768 × 2048 weights are used at the input and at the output/);
  // bounds(): nothing stands outside the neuron field any more
  assert.match(m, /outerRadius: MLP_R_MAX \+ 1,/);
});

// ---- camera hook: snapshot selection ----------------------------------------------------------------------

test('resolveSnapshotRef: integers are timeline indices, strings are ids, everything else is unknown', () => {
  const ids = ['s100', 's200', '7', 's300'];
  assert.equal(P.resolveSnapshotRef(0, ids), 0);
  assert.equal(P.resolveSnapshotRef(3, ids), 3);
  assert.equal(P.resolveSnapshotRef('s200', ids), 1);
  assert.equal(P.resolveSnapshotRef('7', ids), 2);          // a numeric string is an id, not index 7
  assert.equal(P.resolveSnapshotRef('1', ids), -1);
  for (const bad of [4, -1, 1.5, NaN, Infinity, 'nope', '', null, undefined, {}, [], true]) {
    assert.equal(P.resolveSnapshotRef(bad, ids), -1, `accepted ${String(bad)}`);
  }
  assert.equal(P.resolveSnapshotRef(0, []), -1);
  assert.equal(P.resolveSnapshotRef(0, null), -1);
});

test('remapScrubPinned: a pinned snapshot is held when a newer checkpoint arrives, and released when it is gone', () => {
  const prev = ['a', 'b', 'c'];
  const next = ['a', 'b', 'c', 'd'];
  // unpinned, on the newest: follows (the behaviour the pin exists to stop)
  assert.deepEqual(plain(P.remapScrubPinned(prev, next, 2, null)), { t: 3, follow: true, pinned: false });
  // pinned on the newest: stays on it
  assert.deepEqual(plain(P.remapScrubPinned(prev, next, 2, 'c')), { t: 2, follow: false, pinned: true });
  // pinned on an older one whose index shifts
  assert.deepEqual(plain(P.remapScrubPinned(prev, ['x', 'a', 'b', 'c'], 0, 'a')), { t: 1, follow: false, pinned: true });
  // the pin wins over a stale scrub position
  assert.deepEqual(plain(P.remapScrubPinned(prev, next, 0.4, 'b')), { t: 1, follow: false, pinned: true });
  // pinned id dropped from the index: falls back to remapScrub and reports the pin as gone
  const gone = plain(P.remapScrubPinned(prev, ['a', 'c', 'd'], 1, 'b'));
  assert.equal(gone.pinned, false);
  assert.deepEqual({ t: gone.t, follow: gone.follow }, plain(P.remapScrub(prev, ['a', 'c', 'd'], 1)));
  assert.equal(P.remapScrubPinned(prev, next, 1, undefined).pinned, false);
});

test('the camera hook: snapshots() and setSnapshot() are wired to the pin, without morph or playback', () => {
  const m = moduleBlock();
  const hook = m.slice(m.indexOf('window.__orreryCam = {'));
  assert.match(hook, /^  snapshots: \(\) => state\.index\.map\(snapInfo\),$/m);
  assert.match(m, /const snapInfo = \(e\) => \(\{\s*id: e\.id, label: String\(e\.label \?\? e\.id\), global_tokens: e\.global_tokens, kind: /);
  const body = hook.slice(hook.indexOf('  setSnapshot:'), hook.indexOf('  setChrome:'));
  assert.match(body, /resolveSnapshotRef\(ref, state\.index\.map\(\(e\) => e\.id\)\)/);
  assert.match(body, /if \(i < 0\) return false;/);
  assert.match(body, /glide = null;\s*state\.playing = false;\s*updatePlayBtn\(\);\s*snapPin = entry\.id;\s*setScrub\(i, false\);/);
  assert.doesNotMatch(body, /glideTo|camPlace|controls\.|renderOnce\(\)/);     // no easing, camera untouched
  // the index reload honours the pin; every user timeline action releases it
  assert.match(m, /const pos = remapScrubPinned\(prevIds, nextIds, state\.scrubT, snapPin\);\r?\n\s*if \(!pos\.pinned\) snapPin = null;/);
  // every playhead move goes through setScrub, which keeps the pin only on the pinned snapshot (keepPin)
  const scrub = m.slice(m.indexOf('function setScrub('), m.indexOf('let glide = null;'));
  assert.match(scrub, /if \(snapPin !== null\) snapPin = keepPin\(snapPin, state\.index\.map\(\(e\) => e\.id\), state\.scrubT\);/);
  // the post-wait verdict is by id (an index reload replaces the entry objects)
  assert.match(body, /const at = snapshotHeld\(state\.index\.map\(\(e\) => e\.id\), state\.scrubT, snapPin, entry\.id\);\s*if \(at < 0\) return false;/);
  assert.match(body, /return \{ index: at, \.\.\.snapInfo\(state\.index\[at\]\) \};/);
  assert.doesNotMatch(body, /!== entry\b|indexOf\(entry\)/);
  assert.doesNotMatch(m, /\bremapScrub\(/, 'the module must go through remapScrubPinned');
});

test('keepPin: the hold survives only while the playhead is exactly on the pinned snapshot', () => {
  const ids = ['a', 'b', 'c', 'd'];
  assert.equal(P.keepPin('c', ids, 2), 'c');                 // setSnapshot itself, or an index reload landing on it
  assert.equal(P.keepPin('c', ids, 2.0000001), 'c');
  assert.equal(P.keepPin('c', ids, 2.01), null);             // first frame of a drag, glide or playback step
  assert.equal(P.keepPin('c', ids, 1.99), null);
  assert.equal(P.keepPin('c', ids, 3), null);                // dragged to another snapshot
  assert.equal(P.keepPin('c', ids, 0), null);
  assert.equal(P.keepPin('gone', ids, 2), null);             // the pinned snapshot left the index
  assert.equal(P.keepPin(null, ids, 2), null);
  assert.equal(P.keepPin('c', null, 2), null);
  assert.equal(P.keepPin('c', ids, NaN), null);
  // a drag away then an index reload: the released pin no longer pulls the playhead back
  const afterDrag = P.keepPin('c', ids, 0.4);
  assert.deepEqual(plain(P.remapScrubPinned(ids, [...ids, 'e'], 0.4, afterDrag)), { t: 0.4, follow: false, pinned: false });
  // no drag: the same reload keeps the playhead on the pinned snapshot
  assert.deepEqual(plain(P.remapScrubPinned(ids, [...ids, 'e'], 2, P.keepPin('c', ids, 2))), { t: 2, follow: false, pinned: true });
});

test('snapshotHeld: setSnapshot succeeds by id, also across an index reload, and fails when displaced', () => {
  const ids = ['a', 'b', 'c'];
  assert.equal(P.snapshotHeld(ids, 1, 'b', 'b'), 1);
  // index reloaded during the wait (fresh entry objects, a newer checkpoint appended, one prepended): still held
  assert.equal(P.snapshotHeld([...ids, 'd'], 1, 'b', 'b'), 1);
  assert.equal(P.snapshotHeld(['x', ...ids], 2, 'b', 'b'), 2);
  assert.equal(P.snapshotHeld(ids, 2, 'c', 'c'), 2);         // the newest, with nothing newer
  // displaced: pin released or re-pointed, playhead moved, snapshot gone
  assert.equal(P.snapshotHeld(ids, 1, null, 'b'), -1);
  assert.equal(P.snapshotHeld(ids, 1, 'c', 'b'), -1);
  assert.equal(P.snapshotHeld(ids, 1.4, 'b', 'b'), -1);
  assert.equal(P.snapshotHeld(ids, 2, 'b', 'b'), -1);
  assert.equal(P.snapshotHeld(['a', 'c'], 1, 'b', 'b'), -1);
  assert.equal(P.snapshotHeld(ids, 1, undefined, undefined), -1);
  assert.equal(P.snapshotHeld(null, 1, 'b', 'b'), -1);
});

test('declutterLabels: no two shown labels overprint, priorities and the ends are kept', () => {
  const overlaps = (ys, show, gap) => {
    const on = ys.map((y, i) => [y, i]).filter(([, i]) => show[i]).sort((a, b) => a[0] - b[0]);
    return on.some(([y], k) => k > 0 && y - on[k - 1][0] < gap - 1e-12);
  };
  // roomy column: everything is shown
  const roomy = Array.from({ length: 20 }, (_, i) => i * 3);
  assert.deepEqual(plain(P.declutterLabels(roomy, 2, [-1, -1, 0, 19])), new Array(20).fill(true));
  // spacing just under one label: every 2nd label, both ends kept
  const tight = Array.from({ length: 20 }, (_, i) => i * 1.2);
  let show = plain(P.declutterLabels(tight, 2, [-1, -1, 0, 19]));
  assert.ok(show[0] && show[19] && !overlaps(tight, show, 2));
  assert.ok(show.filter(Boolean).length >= 9, `thinned too far: ${show.filter(Boolean).length}`);
  // very tight: every 4th or so, ends still kept
  const vtight = Array.from({ length: 20 }, (_, i) => i * 0.55);
  show = plain(P.declutterLabels(vtight, 2, [-1, -1, 0, 19]));
  assert.ok(show[0] && show[19] && !overlaps(vtight, show, 2));
  assert.ok(show.filter(Boolean).length >= 4);
  // the selected and the hovered storey are always among the shown ones, even next to an end
  show = plain(P.declutterLabels(tight, 2, [7, 18, 0, 19]));
  assert.ok(show[7] && show[18] && show[0] && !overlaps(tight, show, 2));
  assert.equal(show[19], false, 'L19 gives way to the hovered L18 beside it');
  show = plain(P.declutterLabels(tight, 2, [1, -1, 0, 19]));
  assert.ok(show[1] && !show[0] && show[19]);
  // foreshortened perspective column (spacing shrinks down the column, as in a close elevated view)
  const persp = []; let y = 0;
  for (let i = 0; i < 20; i++) { persp.push(y); y += 0.4 + 0.25 * i; }
  show = plain(P.declutterLabels(persp, 2, [-1, -1, 0, 19]));
  assert.ok(show[0] && show[19] && !overlaps(persp, show, 2));
  assert.ok(show.slice(10).filter(Boolean).length > show.slice(0, 10).filter(Boolean).length, 'the roomy end keeps more labels');
  // descending ys (screen y grows upward or downward: either way) and non-finite entries
  const desc = tight.map((v) => -v);
  show = plain(P.declutterLabels(desc, 2, [-1, -1, 0, 19]));
  assert.ok(show[0] && show[19] && !overlaps(desc, show, 2));
  const holes = roomy.slice(); holes[0] = NaN; holes[5] = Infinity;
  show = plain(P.declutterLabels(holes, 2, [-1, -1, 0, 19]));
  assert.ok(!show[0] && !show[5] && show[1] && show[19]);
  // bad priorities and a bad gap are ignored; the out array is reused
  const out = new Array(20).fill(true);
  assert.equal(P.declutterLabels(roomy, NaN, [99, -3, 1.5, null], out), out);
  assert.deepEqual(plain(out), new Array(20).fill(true));
  assert.deepEqual(plain(P.declutterLabels([], 2, [0])), []);
});

// ---- artifact identity of a snapshot (which Hub commit and weight file it was read from) ----------------
test('identityText: bound only with a commit sha and a weight hash; old HF snapshots say identity incomplete', () => {
  const rev = 'c'.repeat(40), sha = 'd'.repeat(64);
  const bound = P.identityText({ kind: 'hf_cloud', identity: { status: 'bound', hub_revision: rev, weight_sha256: sha, step: 13400 } });
  assert.equal(bound.status, 'bound');
  assert.match(bound.long, /revision cccccccccccc/);
  assert.match(bound.long, /sha256 dddddddddddd/);
  assert.doesNotMatch(bound.short + bound.long, /incomplete|unverified/);

  // an index written before the binding existed has no identity field at all
  for (const old of [
    { kind: 'hf_cloud' },
    { kind: 'hf_cloud', identity: null },
    { kind: 'hf_cloud', identity: { status: 'incomplete', missing: ['hub_revision', 'weight_sha256'] } },
    { kind: 'hf_cloud', identity: { status: 'bound', hub_revision: 'main', weight_sha256: sha } },   // a branch is not immutable
    { kind: 'hf_cloud', identity: { status: 'bound', hub_revision: rev } },
    { kind: 'hf_cloud', identity: { status: '<img src=x onerror=1>' } },
  ]) {
    const t = P.identityText(old);
    assert.equal(t.status, 'incomplete', JSON.stringify(old));
    assert.equal(t.short, 'unverified source');
    assert.match(t.long, /^pulled before the Hub revision and weight hash were recorded/);
    assert.doesNotMatch(t.long, /[<>]/);
  }
  assert.equal(P.identityText({ kind: 'hf_cloud', identity: { status: 'incomplete', missing: ['hub_revision', '<b>'] } }).long,
    'pulled before the Hub revision and weight hash were recorded (missing: hub_revision)');

  // checkpoints read from the run directory were never downloaded: nothing to say
  for (const local of [{ kind: 'export' }, { kind: 'live_pt', identity: { status: 'local' } }, null, undefined, 'x']) {
    assert.deepEqual(plain(P.identityText(local)), { status: 'local', short: '', long: '' });
  }
});

test('the module shows the identity status in the timeline label and tick tooltip', () => {
  const m = moduleBlock();
  assert.match(m, /identityText\(entA\)/);
  assert.match(m, /escapeHtml\(identityText\(en\)\.long\)/);
});

// ---- circuit deltas: an edge that was not tracked before is "new", never "+0.0000" -------------------
const edge = (sl, sh, dl, dk, dh, s, extra) => ({ sl, sh, dl, dk, dh, s, ...(extra || {}) });

test('sanitizeSnapshot keeps a missing circuit delta missing', () => {
  const s = goodSnapshot();
  s.circuits = [
    edge(0, 1, 1, 'Q', 2, 0.04, { ds: null, dstate: 'untracked' }),
    edge(0, 2, 1, 'Q', 3, 0.05, { ds: 'NaN' }),
    edge(0, 3, 1, 'K', 0, 0.06, { ds: -0.002 }),
    edge(0, 4, 1, 'V', 1, 0.07, { ds: 0 }),
  ];
  P.sanitizeSnapshot(s, VIEWER, {});
  assert.deepEqual(plain(s.circuits.map((c) => c.ds)), [null, null, -0.002, 0]);
});

test('circuitDeltaInfo: extractor deltas are used as sent; untracked edges are counted, not zeroed', () => {
  const snap = {
    id: 'b',
    global_stats: { circuit_delta_basis: 'retained_topk', circuit_selection_new: 2, circuit_selection_dropped: 1 },
    circuits: [
      edge(0, 1, 1, 'Q', 2, 0.07, { ds: 0.02 }),
      edge(0, 3, 1, 'K', 0, 0.06, { ds: -0.03 }),
      edge(0, 5, 1, 'V', 3, 0.20, { ds: null, dstate: 'untracked' }),
      edge(0, 2, 1, 'Q', 5, 0.05, { ds: 0 }),
    ],
  };
  // the previous snapshot is deliberately misleading: the extractor's answer wins when it states a basis
  const prev = { id: 'a', circuits: [edge(0, 5, 1, 'V', 3, 0.19)] };
  const info = plain(P.circuitDeltaInfo(snap, prev));
  assert.deepEqual(info.list.map((c) => c.ds), [0.02, -0.03, null, 0]);
  assert.deepEqual([info.matched, info.untracked, info.basis], [3, 1, 'retained_topk']);
  assert.deepEqual([info.selectionNew, info.selectionDropped], [2, 1]);
  assert.equal(snap.circuits[2].ds, null, 'the snapshot itself is not modified');

  const full = plain(P.circuitDeltaInfo({ global_stats: { circuit_delta_basis: 'full_table' }, circuits: [edge(0, 5, 1, 'V', 3, 0.2, { ds: 0.075 })] }, null));
  assert.deepEqual([full.matched, full.untracked, full.basis], [1, 0, 'full_table']);
});

test('circuitDeltaInfo: a snapshot from an older extractor is matched here, and the unmatched stay unknown', () => {
  // the old extractor wrote ds = 0 for edges it could not match; those zeros must not be believed
  const snap = { id: 'b', global_stats: {}, circuits: [
    edge(0, 1, 1, 'Q', 2, 0.07, { ds: 0.02 }),
    edge(0, 5, 1, 'V', 3, 0.20, { ds: 0 }),
    edge(1, 2, 3, 'Q2', 4, 0.11, { ds: 0 }),
  ] };
  const prev = { id: 'a', circuits: [edge(0, 1, 1, 'Q', 2, 0.05), edge(0, 9, 1, 'Q', 9, 0.3)] };
  const info = plain(P.circuitDeltaInfo(snap, prev));
  assert.equal(info.basis, 'retained_topk');
  assert.ok(Math.abs(info.list[0].ds - 0.02) < 1e-9);
  assert.deepEqual(info.list.slice(1).map((c) => c.ds), [null, null]);
  assert.deepEqual([info.matched, info.untracked, info.selectionNew, info.selectionDropped], [1, 2, 2, 1]);

  // no previous snapshot loaded (or the first one): nothing is known
  for (const none of [null, undefined, {}]) {
    const first = plain(P.circuitDeltaInfo(snap, none));
    assert.deepEqual(first.list.map((c) => c.ds), [null, null, null]);
    assert.deepEqual([first.matched, first.untracked, first.basis], [0, 3, 'none']);
  }
  assert.deepEqual(plain(P.circuitDeltaInfo(null, null)), { list: [], matched: 0, untracked: 0, basis: 'none', selectionNew: null, selectionDropped: null });
});

test('growingCircuits: only measured positive deltas, largest first; untracked edges never appear', () => {
  const list = [
    edge(0, 1, 1, 'Q', 2, 0.07, { ds: 0.02 }),
    edge(0, 5, 1, 'V', 3, 0.90, { ds: null }),          // strongest edge, but no prior score
    edge(0, 3, 1, 'K', 0, 0.06, { ds: -0.03 }),
    edge(0, 2, 1, 'Q', 5, 0.05, { ds: 0 }),
    edge(0, 6, 1, 'Q', 6, 0.05, { ds: 0.0004 }),        // below the 0.0005 floor
    edge(0, 7, 1, 'Q', 7, 0.05, { ds: 0.3 }),
    edge(0, 8, 1, 'Q', 8, 0.05, {}),
  ];
  assert.deepEqual(plain(P.growingCircuits(list)).map((c) => c.sh), [7, 1]);
  assert.deepEqual(plain(P.growingCircuits([])), []);
  assert.deepEqual(plain(P.growingCircuits(null)), []);
});

test('circuitDeltaLabel: signed number for a measured delta, the word "new" for an untracked edge', () => {
  assert.deepEqual(plain(P.circuitDeltaLabel({ ds: 0.0123 })), { text: '+0.0123', tone: 'up', title: 'score change against the previous snapshot' });
  assert.equal(P.circuitDeltaLabel({ ds: -0.5 }).text, '-0.5000');
  assert.equal(P.circuitDeltaLabel({ ds: -0.5 }).tone, 'down');
  assert.equal(P.circuitDeltaLabel({ ds: 0 }).text, '+0.0000');           // a measured zero is still a number
  for (const c of [{ ds: null }, { ds: null, dstate: 'untracked' }, {}, { ds: 'x' }, null]) {
    const l = P.circuitDeltaLabel(c);
    assert.equal(l.text, 'new');
    assert.equal(l.tone, 'new');
    assert.match(l.title, /no prior score/);
  }
  assert.equal(P.circuitDeltaLabel({ ds: null, dstate: 'first' }).text, P.DASH);
  assert.match(P.circuitDeltaLabel({ ds: null, dstate: 'first' }).title, /first snapshot/);
  // the summary line names how many were measured and how many were not
  assert.equal(P.circuitDeltaSummary({ matched: 60, untracked: 12, basis: 'retained_topk', selectionNew: 12, selectionDropped: 9 }).short, '60 measured · 12 new');
  assert.match(P.circuitDeltaSummary({ matched: 60, untracked: 12, basis: 'retained_topk', selectionNew: 12, selectionDropped: 9 }).long,
    /12 of 72 retained circuits have no prior score .* excluded .* 12 entered and 9 left the retained set/);
  assert.equal(P.circuitDeltaSummary({ matched: 72, untracked: 0, basis: 'full_table', selectionNew: 5, selectionDropped: 5 }).short, '72 measured');
  assert.match(P.circuitDeltaSummary({ matched: 72, untracked: 0, basis: 'full_table', selectionNew: 5, selectionDropped: 5 }).long, /full edge table/);
  assert.equal(P.circuitDeltaSummary({ matched: 0, untracked: 72, basis: 'none' }).short, 'no baseline');
});

test('the module takes circuit deltas from the pure helpers, with no zero default left', () => {
  const m = moduleBlock();
  assert.match(m, /circuitDeltaInfo\(/);
  assert.match(m, /growingCircuits\(/);
  assert.match(m, /circuitDeltaLabel\(/);
  assert.match(m, /circuitDeltaSummary\(/);
  assert.doesNotMatch(m, /prevCircMap/);
  assert.doesNotMatch(m, /c\.ds > 0\.0005/);
  assert.doesNotMatch(pureBlock(), /if \(!isNum\(c\.ds\)\) c\.ds = 0;/);
});

// ---- the HUD says when the cloud numbers are not current ---------------------------------------------
test('hudStrings: a stale, stopped or unreachable cloud job is named in words', () => {
  const cloud = (over) => ({ mode: 'hf_cloud', step: 13426, cloud_relay: { active: true, recent_tok_s: 50000, ...over } });
  const fresh = P.hudStrings(cloud({ progress_status: 'running', backend_ok: true }));
  assert.equal(fresh.speed.text, 's13426 · 50.0k/s');
  assert.equal(fresh.progressNote, '');
  // an older server sends no status: nothing is claimed either way
  assert.equal(P.hudStrings(cloud({})).speed.text, 's13426 · 50.0k/s');

  const stale = P.hudStrings(cloud({ progress_status: 'stale', progress_status_reason: 'the job is RUNNING but no step advanced for 720 s', backend_ok: true }));
  assert.equal(stale.speed.text, 's13426 · 50.0k/s · stale');
  assert.equal(stale.progressNote, 'stale');
  assert.match(stale.speed.title, /not current: the job is RUNNING but no step advanced for 720 s$/);

  assert.equal(P.hudStrings(cloud({ progress_status: 'stopped' })).speed.text, 's13426 · 50.0k/s · stopped');
  const down = P.hudStrings(cloud({ progress_status: 'unknown', backend_ok: false, progress_status_reason: '<b>x</b>' }));
  assert.equal(down.speed.text, 's13426 · 50.0k/s · no backend');
  assert.doesNotMatch(down.speed.title, /[<>]/);
  // local mode never gets the note
  assert.equal(P.hudStrings({ mode: 'local_2gpu', step: 5, cloud_relay: { active: false, progress_status: 'stale' } }).progressNote, '');
});

test('the circuit rebuild key notices when the previous snapshot finishes loading', () => {
  assert.match(moduleBlock(), /const key = `\$\{ref\.id\}\|[^`]*prevSnapshotOf\(ref\)\.json \? 1 : 0/);
});

// =========================================================================
// Render on demand: the page's own scheduler (requestRender / animate / scheduleNext), cut out of the inline
// module and run against a stub clock, stub animation frames and a stub drawFrame. What is tested is the code the
// browser runs; only what it calls is replaced.
// =========================================================================
function loadLoop(opts = {}) {
  const m = moduleBlock().replace(/\r\n/g, '\n');
  const cut = (from, to) => {
    const a = m.indexOf(from), b = m.indexOf(to, a);
    assert.ok(a >= 0 && b > a, `the module no longer contains ${from} ... ${to}`);
    return m.slice(a, b);
  };
  const setup = cut('const AMBIENT_RATES = ', '\nconst QUALITY = {');
  const frame = cut('function animate() {', 'function drawFrame(dt) {');
  // "Light Up Changes": what picks the circuits to light and starts the light (the buffers it fills are stubbed)
  const lightGlue = cut('const MAX_LIGHT_EDGES = ', 'const lightsU = {')
    + cut('function lightable(c) {', '// Embedding cloud (created on first snapshot)')
    + cut('function prevSnapshotOf(snap) {', 'function updateCircuits(jA, jB, frac) {')
    + cut('function markLinkLost(why) {', 'function setPill(valId, part, lblId) {')
    // Brain ↔ Model: the dialog, its live values and "Show me" (the lens, prompt mode and overlays are stubbed)
    + cut("const brainEl = document.getElementById('brain-overlay');", '// Global shortcuts. keyAction() (pure, unit-tested)');
  const env = {
    nowMs: 1000, rafs: new Map(), nextId: 1, timers: new Map(), docListeners: {}, winListeners: {},
    adapt: [], draws: [], onDraw: null, els: {}, fills: [], lit: [], calls: [],
    // localStorage: opts.stored is the ambient frame rate key, opts.storedSpeed the ambient speed key
    store: { 'orrery.neuralMap.ambientMotion': opts.stored ?? null, 'orrery.neuralMap.ambientSpeed': opts.storedSpeed ?? null,
      'orrery.neuralMap.lightChanges': opts.storedLights ?? null, 'orrery.neuralMap.lightIntensity': opts.storedLightGain ?? null,
      'orrery.neuralMap.circuitRank': opts.storedRank ?? null },
  };
  const stubEl = () => {
    const el = { textContent: '', value: '', attrs: {}, classes: new Set(), oninput: null, setAttribute(k, val) { el.attrs[k] = val; } };
    el.classList = { toggle(c, on) { if (on === undefined) on = !el.classes.has(c); if (on) el.classes.add(c); else el.classes.delete(c); return on; },
      contains: (c) => el.classes.has(c) };
    el.isConnected = true; el.checked = false; el.listeners = {};
    el.focus = () => { ctx.document.activeElement = el; };
    el.contains = (other) => other === el || (el.kids || []).includes(other);
    el.addEventListener = (type, fn) => { (el.listeners[type] ||= []).push(fn); };
    return el;
  };
  const byId = (id) => (env.els[id] ||= stubEl());
  env.readout = byId('fps-readout');
  env.rate = byId('rng-amb-fps');
  env.speed = byId('rng-amb-speed');
  env.ticks = [0, 1, 2, 3, 4, 5].map(stubEl);
  // what the browser does when the user moves a slider: the new value, then the input event
  env.slide = (el, value) => { el.value = String(value); el.oninput({ target: el }); };
  const ctx = {
    env,
    circuitChangeEvents: P.circuitChangeEvents, brainLiveValues: P.brainLiveValues, deltaBaselineText: P.deltaBaselineText,
    parseCircuitRank: P.parseCircuitRank, selectCircuits: P.selectCircuits, spreadByStorey: P.spreadByStorey, circuitBoost: P.circuitBoost,
    performance: { now: () => env.nowMs },
    requestAnimationFrame: (fn) => { const id = env.nextId++; env.rafs.set(id, fn); return id; },
    cancelAnimationFrame: (id) => { env.rafs.delete(id); },
    setTimeout: (fn, ms) => { const id = env.nextId++; env.timers.set(id, { fn, ms }); return id; },
    clearTimeout: (id) => { env.timers.delete(id); },
    document: {
      hidden: false, activeElement: null, body: stubEl(),
      hasFocus: () => opts.focused !== false,
      querySelectorAll: (sel) => (sel === '#amb-fps-ticks span' ? env.ticks : []),
      getElementById: byId,
      addEventListener: (type, fn) => { (env.docListeners[type] ||= []).push(fn); },
    },
    window: {
      localStorage: { getItem: (k) => env.store[k] ?? null, setItem: (k, v) => { env.store[k] = String(v); } },
      addEventListener: (type, fn) => { (env.winListeners[type] ||= []).push(fn); },
    },
  };
  const prelude = `
    const state = { reduceMotion: false, playing: false, index: [1, 2, 3], shockStrength: 0, quality: 'auto', density: 0.35,
      selected: null, lMin: 0, lMax: 19, circCurves: [], cacheJson: new Map(), scrubT: 0, circPct: 5, circRank: 'storey' };
    // the page's applyTimelinePosition starts with requestRender() and rebuilds the circuits when their key changed
    function applyTimelinePosition(tVal, forceRebuild = false) { env.calls.push('apply:' + state.circRank); requestRender(); }
    const perf = { frames: 0, acc: 0, skip: false, good: 0, maxDpr: 2 };
    const controls = { autoRotate: false };
    const emph = { dirty: false };
    let camTween = null, glide = null, pendingHover = null, currentDpr = 1;
    const setTextIfChanged = (el, s) => { if (el.textContent !== s) el.textContent = s; };
    function adaptQuality(fps) { env.adapt.push(fps); if (env.adaptThrows) throw new Error('adaptQuality failed'); }
    // the stub frame records what the real one hands to the shaders: is a light drawn, and how far along it is
    function drawFrame(dt) {
      env.draws.push(dt);
      env.lit.push(lights.kind === '' ? null : { kind: lights.kind, still: lights.still, p: lights.still ? 1 : lights.t / lights.dur });
      if (env.onDraw) env.onDraw();
    }
    // stand-ins for the scene the change lights are drawn into
    const NUM_LAYERS = 20;
    const circuitGroup = { visible: true };
    const link = { lost: false, error: '' };
    const shared = { uGradNorm: { value: 0 } };
    const renderLink = () => {};
    const COL = { Q: [0, 0, 1], K: [1, 0, 0], V: [1, 0, 1], Q2: [0, 1, 0] };
    const lin = (r, g, b) => ({ clone: () => ({ r, g, b }) });
    const THREE = { Color: function Color(hex) { this.hex = hex; } };      // the page's LIGHT_COL is built from LIGHT_HEX
    // the stub writes every item, like the page does for circuits whose heads it draws (env.fillWrites overrides)
    function lightsFill(items) { env.fills.push(items); return env.fillWrites === undefined ? items.length : env.fillWrites; }
    // stand-ins for what a Brain ↔ Model "Show me" calls. The page's setLens ends in applyTimelinePosition,
    // whose first statement is requestRender(); its checkbox handler asks for a frame too (both checked below).
    const LENSES = [{ pal: 'plasticity' }, { pal: 'energy' }, { pal: 'cos' }];
    const curSnap = () => state.cacheJson.get((state.index[state.index.length - 1] || {}).id);
    function setLens(i) { env.calls.push('lens:' + (LENSES[i] || {}).pal); requestRender(); return true; }
    function toggleArch(force) { env.calls.push('arch:' + force); }
    function showToast(text) { env.calls.push('toast:' + text); }
    document.getElementById('chk-circuits').onchange = (e) => { circuitGroup.visible = e.target.checked; requestRender(); };
    window.toggleHUD = () => { env.calls.push('hud'); document.body.classList.toggle('hud-hidden'); };
  `;
  const epilogue = `
    ;globalThis.__t = { loop, state, controls, emph, perf, requestRender, setAmbientFps, setAmbientSpeed, ambientStep,
      AMBIENT_RATES, AMBIENT_DISPLAY_FPS, FINISH_FPS, AMBIENT_SPEED, sceneInputEvent,
      lights, LIGHTS, lightsStart, lightsStop, lightUp, setLightsOn, setLightsGain, lightsMoving,
      noteTimelineRef, flashSnapshotChanges, lightUpLive, markLinkLost, circuitGroup, link, LIGHT_HEX, LIGHT_COL,
      setCircuitRank, renderCircuitRank, CIRC_RANK_KEY, CIRC_RANK_NOTE, MAX_LIGHT_EDGES,
      lightsMode, pulseAlone, toggleBrain, brainIsOpen, renderBrain, brainShow, BRAIN_SHOW, brainContext,
      setDpr: (d) => { currentDpr = d; requestRender(); },
      set: (k, v) => { if (k === 'camTween') camTween = v; else if (k === 'glide') glide = v; else pendingHover = v; } };
  `;
  vm.runInNewContext(prelude + setup + frame + lightGlue + epilogue, ctx, { filename: 'orrery-map-loop.js' });
  const t = ctx.__t;
  const api = {
    t, env, doc: ctx.document, win: ctx.window,
    pendingRafs: () => env.rafs.size,
    pendingTimers: () => env.timers.size,
    // run the one pending animation frame, `ms` later
    frame(ms = 16) {
      assert.equal(env.rafs.size, 1, `expected exactly one pending animation frame, found ${env.rafs.size}`);
      env.nowMs += ms;
      const [id, fn] = [...env.rafs.entries()][0];
      env.rafs.delete(id);
      fn(env.nowMs);
    },
    // let the one pending low-rate timer fire
    timer() {
      assert.equal(env.timers.size, 1, `expected exactly one pending timer, found ${env.timers.size}`);
      const [id, tm] = [...env.timers.entries()][0];
      env.timers.delete(id);
      env.nowMs += tm.ms;
      tm.fn();
      return tm.ms;
    },
    fire(target, type, ev = {}) { for (const fn of (target === 'window' ? env.winListeners : env.docListeners)[type] || []) fn(ev); },
    idle: () => env.rafs.size === 0 && env.timers.size === 0,
  };
  return api;
}

test('render loop: one frame per request, then nothing is scheduled', () => {
  const L = loadLoop();
  assert.ok(L.idle(), 'loading the page schedules nothing by itself');
  L.t.requestRender(); L.t.requestRender(); L.t.requestRender();
  assert.equal(L.pendingRafs(), 1, 'several requests before a frame are one frame');
  L.frame();
  assert.equal(L.env.draws.length, 1);
  assert.equal(L.env.draws[0], 0, 'a frame after an idle stretch starts from standstill (dt 0)');
  assert.ok(L.idle(), 'nothing moves: no animation frame and no timer is pending');
  assert.match(L.env.readout.textContent, /^idle · 1\.00× · 35%$/);
});

test('render loop: animate() never schedules itself unconditionally', () => {
  const m = moduleBlock().replace(/\r\n/g, '\n');
  const body = m.slice(m.indexOf('function animate() {'), m.indexOf('\n}\n', m.indexOf('function animate() {')));
  assert.doesNotMatch(body, /requestAnimationFrame/);
  assert.match(body, /finally \{\s*loop\.inFrame = false;\s*scheduleNext\(\);/);
  assert.match(body, /loop\.inFrame = true;[^\n]*\n\s*loop\.again = false;\n(?:\s*\/\/[^\n]*\n)*\s*try \{/, 'nothing between inFrame = true and the try');
  // every requestAnimationFrame(animate) in the page: requestRender, the low-rate tick, and scheduleNext's 'run'
  assert.equal((m.match(/requestAnimationFrame\(animate\)/g) || []).length, 3);
  assert.match(m, /if \(next === 'run'\) loop\.raf = requestAnimationFrame\(animate\);/);
  assert.doesNotMatch(m, /^animate\(\);/m, 'boot must ask for a frame, not start a loop');
  assert.match(m, /\}\);\nrequestRender\(\);\nObject\.assign\(overlayHost,/);
  assert.doesNotMatch(m, /THREE\.Clock/, 'wall-clock time would make the shaders jump after an idle stretch');
});

test('render loop: finite motion runs every frame while attended and stops when it ends', () => {
  const L = loadLoop();
  for (const [name, on, off] of [
    ['camera tween', () => L.t.set('camTween', {}), () => L.t.set('camTween', null)],
    ['timeline glide', () => L.t.set('glide', {}), () => L.t.set('glide', null)],
    ['shock wave', () => { L.t.state.shockStrength = 1; }, () => { L.t.state.shockStrength = 0; }],
    ['emphasis easing', () => { L.t.emph.dirty = true; }, () => { L.t.emph.dirty = false; }],
    ['pending hover', () => L.t.set('pendingHover', { x: 1, y: 1 }), () => L.t.set('pendingHover', null)],
  ]) {
    on();
    L.t.requestRender();
    for (let i = 0; i < 5; i++) { L.frame(); assert.equal(L.pendingRafs(), 1, `${name}: frame ${i} schedules the next`); }
    assert.equal(L.pendingTimers(), 0);
    off();
    L.frame();
    assert.ok(L.idle(), `${name}: the loop stops with the motion`);
  }
  // a change made while a frame is drawn (orbit damping reports 'change' from controls.update) gets one more frame
  let left = 3;
  L.env.onDraw = () => { if (left-- > 0) L.t.requestRender(); };
  L.t.requestRender();
  L.frame(); L.frame(); L.frame();
  assert.equal(L.pendingRafs(), 1);
  L.frame();
  assert.ok(L.idle(), 'damping at rest: stop');
  L.env.onDraw = null;
});

test('render loop: Morph playback and Auto-Orbit run while attended; unfocused they follow the idle policy', () => {
  for (const start of [(L) => { L.t.state.playing = true; }, (L) => { L.t.controls.autoRotate = true; }]) {
    const L = loadLoop();
    start(L);
    L.t.requestRender();
    for (let i = 0; i < 4; i++) L.frame();
    assert.equal(L.pendingRafs(), 1, 'runs at the display rate while the window is focused');
    L.fire('window', 'blur');
    L.frame();
    assert.ok(L.idle(), 'Ambient motion Off: an unfocused window draws nothing, even with playback running');
    assert.match(L.env.readout.textContent, /^waiting for focus/);
    // new data still draws its one frame, and does not restart the motion
    L.t.requestRender();
    L.frame();
    assert.equal(L.env.draws.at(-1), 0, 'no animation time passes on that frame');
    assert.ok(L.idle());
    L.fire('window', 'focus');
    assert.equal(L.pendingRafs(), 1, 'focus resumes');
    L.frame(); L.frame();
    assert.equal(L.pendingRafs(), 1);
    // 12 fps: unfocused motion continues at that rate, through a timer and never frame-to-frame
    L.t.setAmbientFps(12);
    L.fire('window', 'blur');
    L.frame();
    assert.equal(L.pendingRafs(), 0);
    const ms = L.timer();
    assert.ok(ms >= 1000 / 15, `the idle rate is at most 15 fps (timer ${ms} ms)`);
    assert.equal(L.pendingRafs(), 1);
    L.frame();
    assert.equal(L.pendingRafs(), 0);
    assert.equal(L.pendingTimers(), 1);
    assert.match(L.env.readout.textContent, /^≤12 fps/);
  }
});

test('render loop: finite motion in an unfocused window finishes at the low rate, then stops', () => {
  const L = loadLoop({ focused: false });
  L.t.set('camTween', {});
  L.t.requestRender();
  L.frame();
  assert.equal(L.pendingRafs(), 0, 'not frame-to-frame');
  assert.equal(L.pendingTimers(), 1);
  L.timer(); L.frame();
  assert.equal(L.pendingTimers(), 1);
  L.t.set('camTween', null);
  L.timer(); L.frame();
  assert.ok(L.idle());
  // pointer or keyboard use on the page counts as attention for a moment, focused or not
  L.t.set('glide', {});
  L.fire('document', 'wheel');
  L.frame(); L.frame();
  assert.equal(L.pendingRafs(), 1, 'attended: display rate');
  L.frame(5000);
  assert.equal(L.pendingRafs(), 0, 'attention lapsed: back to the low rate');
  assert.equal(L.pendingTimers(), 1);
});

const AMBIENT_STORE = 'orrery.neuralMap.ambientMotion';
const AMBIENT_SPEED_STORE = 'orrery.neuralMap.ambientSpeed';
// Runs a timer-paced loop for `seconds` on a display that refreshes every `vsyncMs`: each timer fires when it is
// due, and its animation frame is drawn at the next refresh. Returns the number of frames drawn.
function runSlow(L, seconds, vsyncMs) {
  const t0 = L.env.nowMs;
  let frames = 0;
  while (L.env.nowMs - t0 < seconds * 1000) {
    assert.equal(L.pendingRafs(), 0, 'a timer-paced rate never has a frame pending next to its timer');
    L.timer();
    assert.equal(L.pendingTimers(), 0);
    L.frame(Math.ceil(L.env.nowMs / vsyncMs) * vsyncMs - L.env.nowMs);
    frames++;
  }
  return frames;
}

test('render loop: ambient frame rate is Off by default, and Off draws no idle frames', () => {
  const L = loadLoop();
  assert.equal(L.t.loop.ambientFps, 0);
  assert.deepEqual([...L.t.AMBIENT_RATES], [0, 6, 12, 24, 30, 60]);
  assert.equal(L.env.rate.value, '0');
  assert.equal(L.env.els['val-amb-fps'].textContent, 'Off');
  assert.equal(L.env.rate.attrs['aria-valuetext'], 'Off');
  assert.deepEqual(L.env.ticks.map((el) => el.classes.has('on')), [true, false, false, false, false, false]);
  assert.ok(L.idle(), 'loading the page schedules nothing');
  L.t.requestRender(); L.frame();
  assert.ok(L.idle(), 'Off: one frame for the request, then no animation frame and no timer');
  L.env.nowMs += 60000;
  assert.ok(L.idle());
  assert.equal(L.env.draws.length, 1);
  assert.equal(L.env.store[AMBIENT_STORE], null, 'nothing is stored until the user chooses');
  // back to Off from a running rate: the loop stops after the frame that was pending
  L.env.slide(L.env.rate, 5);
  L.frame(); L.frame();
  L.env.slide(L.env.rate, 0);
  assert.equal(L.env.store[AMBIENT_STORE], 'off');
  L.frame();
  assert.ok(L.idle());
  assert.match(L.env.readout.textContent, /^idle/);
});

test('render loop: each ambient frame rate maps to its schedule, timer interval and readout', () => {
  for (const [stop, fps] of [[1, 6], [2, 12], [3, 24], [4, 30]]) {
    const L = loadLoop();
    L.env.slide(L.env.rate, stop);
    assert.equal(L.t.loop.ambientFps, fps);
    assert.equal(L.env.store[AMBIENT_STORE], String(fps), 'the choice is remembered');
    assert.equal(L.env.els['val-amb-fps'].textContent, `${fps} fps`);
    assert.equal(L.env.rate.attrs['aria-valuetext'], `${fps} fps`);
    assert.deepEqual(L.env.ticks.map((el) => el.classes.has('on')), [0, 1, 2, 3, 4, 5].map((i) => i === stop));
    L.frame();
    assert.equal(L.t.loop.sched, 'slow');
    assert.equal(L.pendingRafs(), 0, `${fps} fps never runs frame-to-frame`);
    assert.equal(L.pendingTimers(), 1);
    assert.equal(L.env.readout.textContent, `≤${fps} fps · 1.00× · 35%`);
    const ms = [...L.env.timers.values()][0].ms;
    assert.ok(ms <= 1000 / fps && ms >= 1000 / fps - 5, `${fps} fps: first tick after ${ms} ms`);
    // on a 60 Hz and on a 144 Hz display: close to the chosen rate, never above it
    for (const vsync of [1000 / 60, 1000 / 144]) {
      const frames = runSlow(L, 10, vsync);
      assert.ok(frames / 10 <= fps + 0.11, `${fps} fps on ${Math.round(1000 / vsync)} Hz: drew ${frames / 10} fps`);
      assert.ok(frames / 10 >= fps * 0.9, `${fps} fps on ${Math.round(1000 / vsync)} Hz: drew ${frames / 10} fps`);
    }
    assert.equal(L.env.adapt.length, 0, 'timer-paced frames are never read as GPU speed');
    // a real change is drawn at once, not at the next tick, and the tick is not doubled
    L.t.requestRender();
    assert.equal(L.pendingTimers(), 0);
    assert.equal(L.pendingRafs(), 1);
    L.frame();
    assert.equal(L.pendingTimers(), 1);
    assert.equal(L.pendingRafs(), 0);
    // a display slower than the chosen rate: every tick still waits for its one frame, nothing stacks up
    for (let i = 0; i < 20; i++) {
      L.timer();
      assert.equal(L.pendingRafs(), 1);
      assert.equal(L.pendingTimers(), 0, 'no second timer while the frame is pending');
      L.frame(400);
    }
    assert.equal(L.pendingTimers(), 1);
    // prefers-reduced-motion: no ambient frames at any rate
    L.t.state.reduceMotion = true;
    L.timer(); L.frame();
    assert.ok(L.idle(), `prefers-reduced-motion: no ambient frames at ${fps} fps`);
  }
});

test('render loop: ambient frame rate 60 is drawn by requestAnimationFrame, never by a timer', () => {
  const L = loadLoop();
  L.env.slide(L.env.rate, 5);
  assert.equal(L.t.loop.ambientFps, 60);
  assert.equal(L.env.store[AMBIENT_STORE], '60');
  assert.equal(L.env.els['val-amb-fps'].textContent, '60 fps (display rate)');
  L.frame();
  for (let i = 0; i < 200; i++) {
    assert.equal(L.t.loop.sched, 'run');
    assert.equal(L.pendingRafs(), 1);
    assert.equal(L.pendingTimers(), 0, 'the display paces the frames: no timer');
    L.frame(1000 / 144);
  }
  assert.equal(L.env.readout.textContent, '144 fps · 1.00× · 35%', 'the readout is the measured display rate');
  assert.ok(L.env.adapt.length >= 1, 'attended display-rate frames are a GPU measurement');
  // unfocused: still every display frame (the user chose it), shown in the readout, never steering the quality
  L.fire('window', 'blur');
  const before = L.env.adapt.length;
  for (let i = 0; i < 400; i++) { L.frame(1000 / 30); assert.equal(L.pendingRafs(), 1); assert.equal(L.pendingTimers(), 0); }
  assert.equal(L.env.adapt.length, before, 'frames of an unattended window are never read as GPU speed');
  assert.equal(L.env.readout.textContent, '30 fps · 1.00× · 35%');
  // ... including the second in which the window is focused again
  L.fire('window', 'focus');
  for (let i = 0; i < 20; i++) L.frame(1000 / 30);
  assert.equal(L.env.adapt.length, before, 'a second that began unattended is not used');
  for (let i = 0; i < 70; i++) L.frame(1000 / 60);
  assert.ok(L.env.adapt.length > before, 'the next full attended second is');
  // reduced motion: nothing to keep moving
  L.t.state.reduceMotion = true;
  L.frame();
  assert.ok(L.idle(), 'prefers-reduced-motion: no ambient frames at 60 either');
  // hidden: nothing pending
  L.t.state.reduceMotion = false;
  L.t.requestRender(); L.frame(); L.frame();
  L.doc.hidden = true; L.fire('document', 'visibilitychange');
  assert.ok(L.idle());
  assert.match(L.env.readout.textContent, /^paused/);
});

test('render loop: an unattended window follows the ambient frame rate, for motion that ends and motion that does not', () => {
  // [stored value, Morph playback or Auto-Orbit unattended, motion that ends by itself unattended]
  for (const [stored, openEnded, finite] of [
    [null, 'waiting for focus', '≤12 fps'],
    ['6', '≤6 fps', '≤12 fps'],
    ['12', '≤12 fps', '≤12 fps'],
    ['24', '≤24 fps', '≤24 fps'],
    ['30', '≤30 fps', '≤30 fps'],
    ['60', '— fps', '— fps'],
  ]) {
    const state = (L) => L.env.readout.textContent.split(' · ')[0];
    const timerOnly = (L, text) => {
      assert.equal(L.pendingRafs(), text.startsWith('≤') ? 0 : text === '— fps' ? 1 : 0, `${stored}: ${text}`);
      assert.equal(L.pendingTimers(), text.startsWith('≤') ? 1 : 0, `${stored}: ${text}`);
    };
    let L = loadLoop({ stored, focused: false });
    L.t.state.playing = true;
    L.t.requestRender(); L.frame();
    if (openEnded === '— fps') L.frame();
    assert.equal(state(L), openEnded, `stored ${stored}, playback in an unfocused window`);
    timerOnly(L, openEnded);
    L = loadLoop({ stored, focused: false });
    L.t.set('camTween', {});
    L.t.requestRender(); L.frame();
    if (finite === '— fps') L.frame();
    assert.equal(state(L), finite, `stored ${stored}, camera travel in an unfocused window`);
    timerOnly(L, finite);
    // ... and when it ends, what is left is the idle policy
    L.t.set('camTween', null);
    if (L.pendingTimers()) L.timer();
    L.frame();
    const idleText = stored === null ? 'idle' : stored === '60' ? '— fps' : `≤${stored} fps`;
    assert.equal(state(L), idleText, `stored ${stored}, after the camera arrived`);
    timerOnly(L, idleText);
  }
});

test('render loop: the stored ambient frame rate is read back, and the old "low" becomes 12', () => {
  const L = loadLoop({ stored: 'low' });
  assert.equal(L.t.loop.ambientFps, 12);
  assert.equal(L.env.store[AMBIENT_STORE], '12', 'the old value is rewritten once');
  assert.equal(L.env.rate.value, '2', 'the slider stands on the 12 stop');
  assert.equal(L.env.els['val-amb-fps'].textContent, '12 fps');
  L.t.requestRender(); L.frame();
  assert.equal(L.env.readout.textContent, '≤12 fps · 1.00× · 35%');
  for (const [stored, fps] of [['off', 0], ['6', 6], ['12', 12], ['24', 24], ['30', 30], ['60', 60],
    ['garbage', 0], ['7', 0], ['120', 0], ['-12', 0], ['', 0], ['0', 0]]) {
    assert.equal(loadLoop({ stored }).t.loop.ambientFps, fps, `stored ${JSON.stringify(stored)}`);
  }
  assert.equal(loadLoop({ stored: 'garbage' }).env.store[AMBIENT_STORE], 'garbage', 'reading never writes, except the migration');
  // storage that throws (private mode): Off, normal speed, and the sliders still work for this page load
  const m = moduleBlock().replace(/\r\n/g, '\n');
  assert.match(m, /const readAmbientFps = \(\) => \{\s*try \{[\s\S]{0,300}?\} catch \(err\) \{ return 0; \}/);
  assert.match(m, /const readAmbientSpeed = \(\) => \{\s*try \{[^\n]*\} catch \(err\) \{ return 1; \}/);
  assert.equal((m.match(/try \{ window\.localStorage\.setItem\(AMBIENT_(?:SPEED_)?KEY, /g) || []).length, 2);
});

test('ambient speed: default 1×, stored, clamped, and applied to the ambient clock only', () => {
  const L = loadLoop();
  assert.equal(L.t.loop.ambientSpeed, 1);
  assert.equal(L.env.speed.value, '1');
  assert.equal(L.env.els['val-amb-speed'].textContent, '1×');
  assert.equal(L.t.ambientStep(0.5), 0.5);
  assert.ok(L.idle(), 'the speed draws nothing by itself');
  L.env.slide(L.env.speed, 1.5);
  assert.equal(L.t.loop.ambientSpeed, 1.5);
  assert.equal(L.env.store[AMBIENT_SPEED_STORE], '1.5', 'the choice is remembered');
  assert.equal(L.env.els['val-amb-speed'].textContent, '1.5×');
  assert.equal(L.env.speed.attrs['aria-valuetext'], '1.5×');
  assert.equal(L.t.ambientStep(0.5), 0.75);
  assert.equal(L.pendingRafs(), 1, 'one frame shows the change');
  L.frame();
  assert.ok(L.idle(), 'a speed is not a frame rate: with the rate Off nothing keeps drawing');
  assert.equal(L.t.loop.ambientFps, 0);
  assert.equal(L.env.store[AMBIENT_STORE], null, 'the two settings are stored separately');
  L.env.slide(L.env.speed, 0.25);
  assert.equal(L.env.els['val-amb-speed'].textContent, '0.25×');
  assert.equal(L.t.ambientStep(1), 0.25);
  L.env.slide(L.env.speed, 3);
  assert.equal(L.t.ambientStep(1), 3);
  // reduced motion still means no motion, at any speed
  L.t.state.reduceMotion = true;
  assert.equal(L.t.ambientStep(1), 0);
  // read back, snapped to the slider's steps and kept inside its range
  for (const [stored, speed] of [[null, 1], ['2', 2], ['0.25', 0.25], ['3', 3], ['1.6', 1.5], ['0', 0.25], ['-4', 0.25],
    ['99', 3], ['fast', 1], ['', 1], ['NaN', 1], ['Infinity', 1]]) {
    const S = loadLoop({ storedSpeed: stored });
    assert.equal(S.t.loop.ambientSpeed, speed, `stored ${JSON.stringify(stored)}`);
    assert.equal(S.env.speed.value, String(speed));
  }
  assert.deepEqual({ ...L.t.AMBIENT_SPEED }, { min: 0.25, max: 3, step: 0.25 });
  // the frame: one scaled clock drives the shaders' uTime, the rotations and both photon fields, on top of the
  // throughput-driven uPulseSpeed, which the slider never writes
  const m = moduleBlock().replace(/\r\n/g, '\n');
  assert.match(m, /const adt = ambientStep\(dt\);[^\n]*\n\s*loop\.ambientT \+= adt;\s*const now = loop\.ambientT;\s*shared\.uTime\.value = motion \? now : 0;/);
  assert.match(m, /corePhotonPhase\[i\] = \(corePhotonPhase\[i\] \+ adt \* corePhotonSpeed\[i\] \* spd\) % 1\.0;/);
  assert.match(m, /photonPhase\[i\] = \(photonPhase\[i\] \+ adt \* photonSpeed\[i\] \* spd\) % 1\.0;/);
  assert.equal((m.match(/shared\.uPulseSpeed\.value = /g) || []).length, 1, 'only the live poll sets uPulseSpeed');
  assert.match(m, /shared\.uPulseSpeed\.value = hs\.speedTok === null \? 1\.0 : /);
  // playback, the sync wave and the orbit keep real time
  assert.match(m, /let t = state\.scrubT \+ dt \* 1\.2 \* state\.playRate;/);
  assert.match(m, /state\.shockY \+= dt \* 34\.0;/);
  assert.match(m, /controls\.update\(dt\);/);
});

// =========================================================================
// "Light Up Changes": what is lit (pure), and how many frames each light costs (the real scheduler)
// =========================================================================
const cEdge = (sl, sh, dl, dk, dh, s, ds) => ({ sl, sh, dl, dk, dh, s, ...(ds === undefined ? {} : { ds }) });
// two snapshots of an older extractor (no stated basis: deltas are matched against the previous retained set)
const SNAP_A = { id: 'a', circuits: [cEdge(0, 0, 1, 'Q', 0, 0.20), cEdge(0, 1, 1, 'K', 0, 0.30), cEdge(1, 0, 2, 'V', 1, 0.10), cEdge(2, 2, 3, 'Q2', 2, 0.25), cEdge(3, 0, 4, 'Q', 1, 0.15)] };
const SNAP_B = { id: 'b', circuits: [
  cEdge(0, 0, 1, 'Q', 0, 0.26),      // rose by 0.06
  cEdge(0, 1, 1, 'K', 0, 0.303),     // rose by 0.003: under a tenth of the largest rise
  cEdge(1, 0, 2, 'V', 1, 0.04),      // fell by 0.06
  cEdge(3, 0, 4, 'Q', 1, 0.15),      // unchanged
  cEdge(5, 3, 6, 'Q', 2, 0.40),      // new in the retained set
  cEdge(6, 1, 7, 'K', 3, 0.10),      // new in the retained set, weaker
] };                                // ... and 2:2 -> 3:Q2:2 left it

test('change lights: circuitChangeEvents sorts a snapshot pair into new, up, down and dropped', () => {
  const r = P.circuitChangeEvents(SNAP_B, SNAP_A);
  assert.equal(r.basis, 'retained_topk');
  assert.deepEqual(plain({ ...r.counts }), { new: 2, up: 2, down: 1, dropped: 1 });
  const brief = r.events.map((e) => `${e.kind} ${e.sl}:${e.sh}>${e.dl}:${e.dk}:${e.dh} ${e.amount.toFixed(2)}`);
  assert.deepEqual(plain(brief), [
    'new 5:3>6:Q:2 1.00', 'new 6:1>7:K:3 0.63',
    'up 0:0>1:Q:0 1.00', 'up 0:1>1:K:0 0.05',
    'down 1:0>2:V:1 1.00',
    'dropped 2:2>3:Q2:2 1.00',
  ]);
  // the unchanged edge is not an event, and nothing is invented without a baseline
  assert.ok(!r.events.some((e) => e.sl === 3));
  assert.deepEqual(plain(P.circuitChangeEvents(SNAP_B, null).events), []);
  assert.equal(P.circuitChangeEvents(SNAP_B, null).basis, 'none');
  assert.deepEqual(plain(P.circuitChangeEvents(SNAP_A, SNAP_A).events), [], 'a snapshot against itself: no change');
  assert.deepEqual(plain(P.circuitChangeEvents(null, null).events), []);
  assert.deepEqual(plain(P.circuitChangeEvents({ circuits: 'x' }, { circuits: [null, 3] }).events), []);
  // caps keep the largest of each kind
  const capped = P.circuitChangeEvents(SNAP_B, SNAP_A, { caps: { new: 1, up: 1, down: 0, dropped: 0 } });
  assert.deepEqual(plain(capped.events.map((e) => `${e.kind} ${e.sl}`)), ['new 5', 'up 0']);
  assert.deepEqual(plain({ ...capped.counts }), { new: 2, up: 2, down: 1, dropped: 1 }, 'counts are what was found, not what was kept');
  // a floor: a move this small is no event
  assert.deepEqual(plain(P.circuitChangeEvents(SNAP_B, SNAP_A, { floor: 0.01 }).counts.up), 1);
  // an extractor that states its basis: ds is used as sent; "new" still means absent from the previous retained set
  const stated = { id: 'c', global_stats: { circuit_delta_basis: 'full_table' }, circuits: [cEdge(0, 0, 1, 'Q', 0, 0.26, 0.01), cEdge(9, 0, 10, 'Q', 0, 0.5, 0.2)] };
  assert.deepEqual(plain(P.circuitChangeEvents(stated, SNAP_A, { caps: { dropped: 0 } }).events.map((e) => `${e.kind} ${e.sl}`)), ['new 9', 'up 0']);
  // ... and without the previous snapshot, a full-table basis cannot say what is new: both are measured rises
  assert.deepEqual(plain(P.circuitChangeEvents(stated, null).events.map((e) => `${e.kind} ${e.sl}`)), ['up 9', 'up 0']);
  const topk = { id: 'd', global_stats: { circuit_delta_basis: 'retained_topk' }, circuits: [cEdge(0, 0, 1, 'Q', 0, 0.26, -0.02), { ...edge(9, 0, 10, 'Q', 0, 0.5), ds: null }] };
  assert.deepEqual(plain(P.circuitChangeEvents(topk, null).events.map((e) => `${e.kind} ${e.sl}`)), ['new 9', 'down 0']);
  const none = { id: 'e', global_stats: { circuit_delta_basis: 'none' }, circuits: [cEdge(0, 0, 1, 'Q', 0, 0.26)] };
  assert.deepEqual(plain(P.circuitChangeEvents(none, SNAP_A).events), [], 'the extractor said there is no baseline');
});

test('change lights: livePulseStrength is 0 without a new step and grows with grad norm or loss change', () => {
  const f = P.livePulseStrength;
  assert.equal(f({ step: 10 }, null), 0, 'the first answered poll is a baseline, not a step');
  assert.equal(f({ step: 10 }, { step: 10 }), 0);
  assert.equal(f({ step: 9 }, { step: 10 }), 0, 'a restart is not a step');
  assert.equal(f({}, { step: 10 }), 0);
  assert.equal(f({ step: 'x' }, { step: 10 }), 0);
  assert.equal(f(null, null), 0);
  assert.equal(f({ step: 11 }, { step: 10 }), 0.3, 'a step with no other reading: the quiet pulse');
  assert.equal(f({ step: 11, gradNorm: 1.5 }, { step: 10 }), 1);
  assert.equal(f({ step: 11, gradNorm: 9 }, { step: 10 }), 1);
  assert.ok(Math.abs(f({ step: 11, gradNorm: 0.75 }, { step: 10 }) - 0.65) < 1e-9);
  assert.ok(Math.abs(f({ step: 11, loss: 2.05 }, { step: 10, loss: 2.0 }) - 0.65) < 1e-9, 'a loss change of 0.05');
  assert.equal(f({ step: 11, loss: 1.5 }, { step: 10, loss: 2.0 }), 1);
  assert.ok(f({ step: 11, gradNorm: 1.2, loss: 2.0 }, { step: 10, loss: 2.0 }) > f({ step: 11, gradNorm: 0.2, loss: 2.0 }, { step: 10, loss: 2.0 }),
    'a big update is brighter than a quiet one');
  assert.equal(f({ step: 11, gradNorm: NaN, loss: NaN }, { step: 10, loss: 2 }), 0.3);
});

// Draws until nothing is pending, at `ms` per frame; returns how many frames that took. Fails after `limit`.
function runToIdle(L, ms = 1000 / 60, limit = 2000) {
  let n = 0;
  while (L.pendingRafs() || L.pendingTimers()) {
    assert.ok(n < limit, `still drawing after ${limit} frames: the light never ended`);
    // a timer-paced frame is drawn at the display refresh after its timer; a display-rate frame one refresh later
    if (L.pendingTimers()) { L.timer(); L.frame(Math.ceil(L.env.nowMs / ms - 1e-9) * ms - L.env.nowMs); } else L.frame(ms);
    n++;
  }
  return n;
}
// which legend entry an item's colour is: 'new' | 'up' | 'down' | 'live'
const lightName = (L, it) => Object.keys(L.t.LIGHT_COL).find((k) => L.t.LIGHT_COL[k] === it.col);
function withTimeline(L) {
  L.t.state.index = [{ id: 'a' }, { id: 'b' }];
  L.t.state.cacheJson.set('a', SNAP_A);
  L.t.state.cacheJson.set('b', SNAP_B);
  L.t.state.circCurves = SNAP_A.circuits.map((c, i) => ({ c, strength: i / 4 }));
  L.t.noteTimelineRef(SNAP_A);
  return L;
}

test('change lights: a move to a newer snapshot flashes what changed, for a bounded number of frames', () => {
  const L = withTimeline(loadLoop());
  assert.ok(L.idle(), 'the first snapshot shown is not a change');
  assert.equal(L.env.fills.length, 0);
  L.t.noteTimelineRef(SNAP_B);
  assert.equal(L.env.fills.length, 1);
  const lit = L.env.fills[0].map((it) => `${it.c.kind} ${it.c.sl} mode${it.mode} ${lightName(L, it)}`);
  assert.deepEqual(plain(lit), [
    'new 5 mode0 new', 'new 6 mode0 new',          // travelling flash, source to target
    'up 0 mode1 up',                                 // glow in the one colour of a rise; the 0.003 rise is left out
    'down 1 mode1 down', 'dropped 2 mode1 down',     // brief cool dim glow
  ]);
  const amp = L.env.fills[0].map((it) => it.amp);
  assert.ok(amp[0] === Math.max(...amp) && Math.min(amp[0], amp[1], amp[2]) > Math.max(amp[3], amp[4]) * 1.5,
    `the strongest new circuit is brightest, a fall or a departure clearly dimmer than any gain: ${amp}`);
  assert.ok(L.env.fills[0].every((it) => it.t0 >= 0 && it.t0 <= 0.4));
  assert.equal(L.t.lights.kind, 'flash');
  assert.equal(L.pendingRafs(), 1);
  const frames = runToIdle(L);
  // 1.4 s at 60 Hz, plus the first frame (which starts from standstill) and the one that takes the light down
  assert.ok(frames >= 84 && frames <= 88, `a flash took ${frames} frames`);
  assert.ok(L.idle());
  assert.equal(L.t.lights.kind, '');
  assert.equal(L.env.lit.at(-1), null, 'the last frame is drawn without the light');
  const p = L.env.lit.filter(Boolean).map((x) => x.p);
  assert.ok(p[0] === 0 && p.at(-1) > 0.95 && p.at(-1) < 1 && p.every((v, i) => i === 0 || v > p[i - 1]), 'progress runs 0 to 1');
  assert.match(L.env.readout.textContent, /^idle/);
  L.env.nowMs += 60000;
  assert.ok(L.idle(), 'and nothing draws afterwards');
  // back to the older snapshot: no flash; the same snapshot again: no flash; forward again: a flash
  L.t.noteTimelineRef(SNAP_A);
  L.t.noteTimelineRef(SNAP_A);
  assert.equal(L.env.fills.length, 1);
  assert.ok(L.idle());
  L.t.noteTimelineRef(SNAP_B);
  assert.equal(L.env.fills.length, 2);
  runToIdle(L);
  // three snapshots: back from the third to the second is a move to an older one, and stays dark
  const SNAP_C = { id: 'c', circuits: [cEdge(0, 0, 1, 'Q', 0, 0.5), cEdge(8, 0, 9, 'Q', 0, 0.3)] };
  L.t.state.index = [{ id: 'a' }, { id: 'b' }, { id: 'c' }];
  L.t.state.cacheJson.set('c', SNAP_C);
  L.t.noteTimelineRef(SNAP_C);
  assert.equal(L.env.fills.length, 3);
  assert.equal(L.env.fills.at(-1)[0].c.sl, 8, 'the edge that is new against the second snapshot');
  runToIdle(L);
  L.t.noteTimelineRef(SNAP_B);
  assert.equal(L.env.fills.length, 3, 'older: no flash, though the second snapshot does differ from the first');
  assert.ok(L.idle());
  L.t.state.index = [{ id: 'a' }, { id: 'b' }];
  // only circuits inside the storey window, or of the selection, are lit
  L.t.noteTimelineRef(SNAP_A);
  L.t.state.lMin = 5;
  L.t.noteTimelineRef(SNAP_B);
  assert.deepEqual(plain(L.env.fills.at(-1).map((it) => it.c.sl)), [5, 6]);
  runToIdle(L);
  L.t.noteTimelineRef(SNAP_A);
  L.t.state.lMin = 0;
  L.t.state.selected = { kind: 'LAYER', layer: 6 };
  L.t.noteTimelineRef(SNAP_B);
  assert.deepEqual(plain(L.env.fills.at(-1).map((it) => it.c.sl)), [5, 6]);
  runToIdle(L);
  L.t.state.selected = null;
  // nothing changed between the two: no light, no frame
  L.t.state.index = [{ id: 'a' }, { id: 'a2' }];
  L.t.state.cacheJson.set('a2', { ...SNAP_A, id: 'a2' });
  L.t.noteTimelineRef(SNAP_A);
  const fills = L.env.fills.length;
  L.t.noteTimelineRef(L.t.state.cacheJson.get('a2'));
  assert.equal(L.env.fills.length, fills);
  assert.ok(L.idle());
});

test('change lights: the toggle, the circuits toggle and a hidden tab switch the lights off', () => {
  let L = withTimeline(loadLoop());
  assert.equal(L.t.lights.on, true, 'on by default');
  assert.equal(L.env.els['chk-lights'].checked, true);
  L.env.els['chk-lights'].checked = false;
  L.env.els['chk-lights'].onchange({ target: L.env.els['chk-lights'] });
  assert.equal(L.t.lights.on, false);
  assert.equal(L.env.store['orrery.neuralMap.lightChanges'], 'off');
  assert.equal(L.env.els['rng-lights'].disabled, true);
  assert.ok(L.env.els['lights-legend'].classes.has('off'));
  L.frame();
  L.t.noteTimelineRef(SNAP_B);
  assert.equal(L.t.lightUpLive('pulse', 1), false);
  assert.equal(L.t.lightUpLive('sync', 1), false);
  assert.equal(L.env.fills.length, 0);
  assert.ok(L.idle(), 'off: no light, no frame');
  // switching it off while a light runs ends the light with the next frame
  L = withTimeline(loadLoop());
  L.t.noteTimelineRef(SNAP_B);
  L.frame(); L.frame(); L.frame();
  L.t.setLightsOn(false);
  L.frame();
  assert.ok(L.idle());
  assert.equal(L.env.lit.at(-1), null);
  assert.equal(loadLoop({ storedLights: 'off' }).t.lights.on, false);
  assert.equal(loadLoop({ storedLights: 'on' }).t.lights.on, true);
  assert.equal(loadLoop({ storedLights: 'junk' }).t.lights.on, true);
  // circuits hidden: nothing to light
  L = withTimeline(loadLoop());
  L.t.circuitGroup.visible = false;
  L.t.noteTimelineRef(SNAP_B);
  assert.equal(L.t.lightUpLive('pulse', 1), false);
  assert.ok(L.idle());
  // hidden tab: nothing starts
  L = withTimeline(loadLoop());
  L.doc.hidden = true;
  L.t.noteTimelineRef(SNAP_B);
  assert.equal(L.t.lightUpLive('sync', 1), false);
  assert.ok(L.idle());
  assert.equal(L.t.lights.kind, '');
  // the intensity slider: stored, clamped, one frame, no light of its own
  L = loadLoop();
  assert.equal(L.t.lights.gain, 1);
  L.env.slide(L.env.els['rng-lights'], 1.75);
  assert.equal(L.t.lights.gain, 1.75);
  assert.equal(L.env.store['orrery.neuralMap.lightIntensity'], '1.75');
  assert.equal(L.env.els['val-lights'].textContent, '1.75×');
  L.frame();
  assert.ok(L.idle());
  for (const [stored, gain] of [[null, 1], ['0.25', 0.25], ['2', 2], ['9', 2], ['0', 0.25], ['x', 1], ['1.3', 1.25]]) {
    assert.equal(loadLoop({ storedLightGain: stored }).t.lights.gain, gain, `stored ${JSON.stringify(stored)}`);
  }
});

test('change lights: a live step is a short pulse, a sync a stronger one, and neither is read as a slow GPU', () => {
  const L = withTimeline(loadLoop());
  assert.equal(L.t.lightUpLive('pulse', 0.3), true);
  assert.equal(L.t.lights.kind, 'pulse');
  const quiet = L.env.fills.at(-1);
  assert.equal(quiet.length, 5, 'the circuits on screen');
  assert.ok(quiet.every((it) => it.mode === 0 && lightName(L, it) === 'live'), 'a travelling light in the telemetry colour');
  assert.ok(quiet.every((it, i) => i === 0 || it.amp <= quiet[i - 1].amp), 'brightest first');
  // it runs up the tower: a circuit starting higher starts later
  const bySl = [...quiet].sort((a, b) => a.c.sl - b.c.sl);
  assert.ok(bySl.every((it, i) => i === 0 || it.t0 >= bySl[i - 1].t0) && bySl.at(-1).t0 > bySl[0].t0);
  // nothing else moves: the pulse is paced by the timer at 30 fps, on any display
  L.frame();
  assert.equal(L.t.pulseAlone(), true);
  assert.equal(L.pendingRafs(), 0, 'not frame-to-frame');
  assert.equal(L.pendingTimers(), 1);
  assert.equal(L.env.readout.textContent, '≤30 fps · 1.00× · 35%');
  const frames = 1 + runToIdle(L);
  assert.ok(frames >= 19 && frames <= 21, `a step pulse took ${frames} frames (0.6 s at 30 fps)`);
  assert.ok(L.idle());
  for (const hz of [60, 120, 144, 240]) {
    L.t.lightUpLive('pulse', 0.3);
    const t0 = L.env.nowMs;
    const n = runToIdle(L, 1000 / hz);
    assert.ok(n >= 19 && n <= 22, `${hz} Hz: a step pulse took ${n} frames`);
    assert.ok(L.env.nowMs - t0 < 750, `${hz} Hz: and ${L.env.nowMs - t0} ms`);
  }
  // with other motion on screen the pulse rides on its display-rate frames
  L.t.set('camTween', {});
  L.t.lightUpLive('pulse', 0.3);
  L.frame(); L.frame();
  assert.equal(L.t.pulseAlone(), false);
  assert.equal(L.pendingRafs(), 1);
  assert.equal(L.pendingTimers(), 0);
  L.t.set('camTween', null);
  runToIdle(L);
  // a step during a step pulse does not restart it: the light ends when it was going to
  L.t.lightUpLive('pulse', 0.3);
  L.frame(); for (let i = 0; i < 8; i++) { L.timer(); L.frame(0); }
  const fillsBefore = L.env.fills.length, tBefore = L.t.lights.t;
  assert.equal(L.t.lightUpLive('pulse', 1), false);
  assert.equal(L.env.fills.length, fillsBefore, 'the buffers of the running pulse are left alone');
  assert.equal(L.t.lights.t, tBefore);
  assert.ok(runToIdle(L) <= 12);
  // a bigger update is brighter, not longer
  L.t.lightUpLive('pulse', 1);
  const loud = L.env.fills.at(-1);
  assert.ok(loud[0].amp > quiet[0].amp * 3);
  { const n = runToIdle(L); assert.ok(n >= 19 && n <= 22, `the loud pulse took ${n} frames`); }
  // a pulse on every poll (2.5 s) for a minute: each one ends, and no burst is taken for GPU speed
  for (let i = 0; i < 24; i++) {
    L.env.nowMs += 2500;
    assert.equal(L.t.lightUpLive('pulse', 0.5), true);
    const n = runToIdle(L);
    assert.ok(n >= 19 && n <= 22);
  }
  assert.deepEqual(plain(L.env.adapt), [], 'timer-paced pulses are never measured');
  assert.equal(L.t.perf.frames, 0);
  // a sync: longer and stronger, and the circuits that changed most in the latest snapshot stand out
  L.t.noteTimelineRef(SNAP_B);            // the timeline shows the latest snapshot
  runToIdle(L);
  L.t.state.circCurves = SNAP_B.circuits.map((c, i) => ({ c, strength: i / 5 }));
  L.t.lightUpLive('pulse', 1);
  const stepB = L.env.fills.at(-1);
  runToIdle(L);
  assert.equal(L.t.lightUpLive('sync', 1), true);
  const sync = L.env.fills.at(-1);
  assert.deepEqual(plain(sync.slice(0, 3).map((it) => it.c.sl).sort()), [0, 5, 6], 'the new and the risen circuits lead');
  assert.ok(sync[0].amp >= 1.7 && sync[0].amp > stepB[0].amp * 1.5);
  assert.ok(sync.every((it) => lightName(L, it) === 'live'), 'still telemetry: one colour');
  const syncFrames = runToIdle(L);
  assert.ok(syncFrames >= 72 && syncFrames <= 76, `a sync took ${syncFrames} frames (1.2 s at 60 Hz)`);
  // with an older snapshot on screen a sync is only the stronger pulse: nothing of the latest one is drawn over it
  L.t.noteTimelineRef(SNAP_A);
  L.t.state.circCurves = SNAP_A.circuits.map((c, i) => ({ c, strength: i / 4 }));
  L.t.lightUpLive('sync', 1);
  assert.equal(L.env.fills.at(-1).length, 5);
  assert.ok(L.env.fills.at(-1)[0].amp < 1.5);
  // a step does not interrupt a sync or a flash; a flash takes over from telemetry
  assert.equal(L.t.lightUpLive('pulse', 1), false);
  assert.equal(L.t.lights.kind, 'sync');
  L.t.noteTimelineRef(SNAP_B);
  assert.equal(L.t.lights.kind, 'flash');
  assert.equal(L.t.lightUpLive('sync', 1), false);
  assert.equal(L.t.lightUpLive('pulse', 1), false);
  runToIdle(L);
  // no circuits on screen: nothing to run through
  L.t.state.circCurves = [];
  assert.equal(L.t.lightUpLive('pulse', 1), false);
  assert.ok(L.idle());
});

test('change lights: a lost link lights nothing and puts a running telemetry light out', () => {
  const L = withTimeline(loadLoop());
  L.t.lightUpLive('pulse', 1);
  L.frame(); L.timer(); L.frame(0); L.timer(); L.frame(0);
  assert.equal(L.t.lights.kind, 'pulse');
  L.t.lights.lastLive = { step: 10, loss: 2 };
  L.t.markLinkLost('no answer within 8 s');
  assert.equal(L.t.lights.kind, '', 'the pulse goes out');
  assert.equal(L.t.lights.lastLive, null, 'the next answered poll is a baseline, not a step');
  L.frame();
  assert.ok(L.idle());
  assert.equal(L.env.lit.at(-1), null);
  // while it is lost: nothing
  const fills = L.env.fills.length;
  assert.equal(L.t.lightUpLive('pulse', 1), false);
  assert.equal(L.t.lightUpLive('sync', 1), false);
  assert.equal(L.env.fills.length, fills);
  assert.ok(L.idle());
  // a weight-change flash is not telemetry: it is measured from the snapshots and keeps running
  L.t.noteTimelineRef(SNAP_B);
  L.frame(); L.frame();
  L.t.markLinkLost('still lost');
  assert.equal(L.t.lights.kind, 'flash');
  runToIdle(L);
  // answered again: lights again
  L.t.link.lost = false;
  assert.equal(L.t.lightUpLive('pulse', 1), true);
  runToIdle(L);
  // the page: a pulse needs an answered poll with a newer step than the previous answered poll
  const m = moduleBlock().replace(/\r\n/g, '\n');
  const live = m.slice(m.indexOf('function applyLive(d) {'), m.indexOf('let pollBusy = false;'));
  assert.match(live, /const liveNow = \{ step: num\(d\.step, null\), loss: num\(d\.loss, null\), gradNorm: wobble \};\s*const stepStrength = livePulseStrength\(liveNow, lights\.lastLive\);\s*lights\.lastLive = liveNow;\s*if \(synced\) lightUpLive\('sync', 1\);\s*else if \(stepStrength > 0\) lightUpLive\('pulse', stepStrength\);/);
  assert.equal((live.match(/synced = true;/g) || []).length, 2, 'a DiLoCo sync and a saved cloud checkpoint');
  assert.equal((m.match(/\bapplyLive\(d\)/g) || []).length, 2, 'defined once, called once: only for an answered poll');
  assert.match(m, /link\.lost = false; link\.everOk = true;[^\n]*\n\s*renderLink\(\);\n[^\n]*\n\s*try \{ applyLive\(d\); \}/);
  // the manual replay button is the wave only: it is not training data
  assert.match(m, /document\.getElementById\('btn-sync-wave'\)\.onclick = \(\) => triggerPulse\(toastText\('replay', \{ isCloud: state\.isCloud \}\)\);/);
  assert.doesNotMatch(m.slice(m.indexOf('function triggerPulse(text) {'), m.indexOf('const link = {')), /light/i);
});

test('change lights: reduced motion shows one still highlight frame, and no step pulses', () => {
  const L = withTimeline(loadLoop());
  L.t.state.reduceMotion = true;
  L.t.noteTimelineRef(SNAP_B);
  assert.equal(L.t.lights.still, true);
  assert.equal(L.pendingRafs(), 1);
  L.frame();
  assert.deepEqual(plain(L.env.lit.at(-1)), { kind: 'flash', still: true, p: 1 }, 'the highlight, with no travel');
  assert.equal(L.env.draws.length, 1, 'one frame');
  assert.equal(L.pendingRafs(), 0, 'no frame follows it');
  assert.equal(L.pendingTimers(), 1, 'one timer waits to take it down');
  assert.match(L.env.readout.textContent, /^idle/);
  const ms = L.timer();
  assert.ok(Math.abs(ms - L.t.LIGHTS.holdMs + 16) < 1, `held for ${ms} ms`);
  L.frame(0);
  assert.equal(L.env.draws.length, 2, 'and one frame to take it down');
  assert.equal(L.env.lit.at(-1), null);
  assert.ok(L.idle());
  assert.equal(L.env.draws[1], 0, 'no animation time passed while it was held');
  // a step pulse is not shown at all; a sync is one still highlight
  assert.equal(L.t.lightUpLive('pulse', 1), false);
  assert.ok(L.idle());
  assert.equal(L.t.lightUpLive('sync', 1), true);
  L.frame();
  assert.equal(L.env.lit.at(-1).still, true);
  assert.equal(L.pendingRafs(), 0);
  // a frame drawn for another reason while it is held keeps it, and keeps the one timer
  L.env.nowMs += 500;
  L.t.requestRender();
  assert.equal(L.pendingTimers(), 0);
  L.frame();
  assert.equal(L.env.lit.at(-1).still, true);
  assert.equal(L.pendingTimers(), 1);
  assert.ok([...L.env.timers.values()][0].ms < L.t.LIGHTS.holdMs - 500, 'only the time that is left');
  L.timer(); L.frame(0);
  assert.ok(L.idle());
  assert.equal(L.env.lit.at(-1), null);
  // hidden while held: nothing pending; shown again after the hold: the frame that shows the page takes it down
  L.t.noteTimelineRef(SNAP_A);
  L.t.noteTimelineRef(SNAP_B);
  L.frame();
  L.doc.hidden = true; L.fire('document', 'visibilitychange');
  assert.ok(L.idle());
  L.env.nowMs += 5000;
  L.doc.hidden = false; L.fire('document', 'visibilitychange');
  L.frame();
  assert.equal(L.env.lit.at(-1), null);
  assert.ok(L.idle());
  // motion switched off while a light is moving: it ends with the next frame instead of running on
  const M = withTimeline(loadLoop());
  M.t.noteTimelineRef(SNAP_B);
  M.frame(); M.frame();
  M.t.state.reduceMotion = true;
  M.frame();
  assert.ok(M.idle());
  assert.equal(M.t.lights.kind, '');
});

test('change lights: an unattended window gets one still frame with Ambient Off, the ambient rate otherwise', () => {
  // Off: a weight change is one highlight frame and one take-down frame; step pulses draw nothing
  let L = withTimeline(loadLoop({ focused: false }));
  for (let i = 0; i < 10; i++) { L.env.nowMs += 2500; assert.equal(L.t.lightUpLive('pulse', 1), false); }
  assert.ok(L.idle());
  assert.equal(L.env.draws.length, 0, 'ten polls in an unfocused window: no frame');
  L.t.noteTimelineRef(SNAP_B);
  assert.equal(L.t.lights.still, true);
  L.frame();
  assert.equal(L.pendingRafs(), 0);
  L.timer(); L.frame(0);
  assert.ok(L.idle());
  assert.equal(L.env.draws.length, 2);
  // focus arrives while it is held: the highlight stays until its time is up, and nothing loops
  L.t.noteTimelineRef(SNAP_A);
  L.t.noteTimelineRef(SNAP_B);
  L.frame();
  L.fire('window', 'focus');
  L.frame();
  assert.equal(L.pendingRafs(), 0);
  assert.equal(L.pendingTimers(), 1);
  L.timer(); L.frame(0);
  assert.ok(L.idle());
  // 24 fps: the light moves, paced by the timer at that rate, and ends
  L = withTimeline(loadLoop({ focused: false, stored: '24' }));
  L.t.state.reduceMotion = false;
  L.t.lightUpLive('pulse', 1);
  assert.equal(L.t.lights.still, false);
  L.frame();
  assert.equal(L.pendingRafs(), 0);
  assert.equal(L.pendingTimers(), 1);
  assert.match(L.env.readout.textContent, /^≤24 fps/);
  let n = 0;
  while (L.t.lights.kind !== '') { L.timer(); L.frame(0); n++; assert.ok(n < 100); }
  assert.ok(n >= 13 && n <= 17, `a 0.6 s pulse at 24 fps took ${n} frames`);
  assert.deepEqual(plain(L.env.adapt), []);
  // Off, and the window loses focus while a light moves: it finishes at the low rate like any motion that ends
  L = withTimeline(loadLoop());
  L.t.noteTimelineRef(SNAP_B);
  L.frame(); L.frame();
  L.fire('window', 'blur');
  L.frame();
  assert.equal(L.pendingRafs(), 0);
  assert.equal(L.pendingTimers(), 1);
  assert.match(L.env.readout.textContent, /^≤12 fps/);
  n = 0;
  while (L.pendingTimers()) { L.timer(); L.frame(0); n++; assert.ok(n < 100); }
  assert.ok(L.idle());
  assert.equal(L.t.lights.kind, '');
});

test('change lights: a light takes the same time at every ambient speed', () => {
  const frames = {}, ms = {};
  for (const speed of [0.25, 1, 3]) {
    for (const kind of ['flash', 'pulse', 'sync']) {
      const L = withTimeline(loadLoop({ storedSpeed: String(speed) }));
      assert.equal(L.t.loop.ambientSpeed, speed);
      const t0 = L.env.nowMs;
      if (kind === 'flash') L.t.noteTimelineRef(SNAP_B); else L.t.lightUpLive(kind, 1);
      (frames[kind] ||= []).push(runToIdle(L));
      (ms[kind] ||= []).push(Math.round(L.env.nowMs - t0));
      assert.ok(L.idle());
    }
  }
  for (const kind of ['flash', 'pulse', 'sync']) {
    assert.equal(new Set(frames[kind]).size, 1, `${kind}: the same number of frames at 0.25×, 1× and 3×: ${frames[kind]}`);
    assert.equal(new Set(ms[kind]).size, 1, `${kind}: the same time at 0.25×, 1× and 3×: ${ms[kind]} ms`);
  }
  assert.ok(frames.flash[0] >= 84 && frames.flash[0] <= 88, JSON.stringify(frames));
  assert.ok(frames.sync[0] >= 72 && frames.sync[0] <= 76, JSON.stringify(frames));
  assert.ok(frames.pulse[0] >= 19 && frames.pulse[0] <= 22, JSON.stringify(frames));
  // the slowest speed and a poll every 2.5 s: a pulse is long over before the next one, and the page is idle between
  const L = withTimeline(loadLoop({ storedSpeed: '0.25' }));
  let drawing = 0;
  for (let i = 0; i < 20; i++) {
    const t0 = L.env.nowMs;
    assert.equal(L.t.lightUpLive('pulse', 1), true, `poll ${i}: the previous pulse has ended`);
    runToIdle(L);
    drawing += L.env.nowMs - t0;
    assert.ok(L.idle());
    L.env.nowMs = t0 + 2500;
  }
  assert.ok(drawing / (20 * 2500) < 0.3, `drawing ${(100 * drawing / (20 * 2500)).toFixed(0)}% of the time at 0.25×`);
  // the frame: lightsStep before the draw, and the buffers are written only when a light starts
  const m = moduleBlock().replace(/\r\n/g, '\n');
  assert.match(m, /lightsStep\(dt\);\s*drawFrame\(dt\);\s*\} finally \{/);
  assert.match(m, /function finiteMotion\(\) \{\s*return sceneMotion\(\) \|\| lightsMoving\(\);/);
  assert.match(m, /lights\.t \+= dt;/);
  assert.doesNotMatch(m.slice(m.indexOf('const LIGHTS = {'), m.indexOf('function setLightsOn(on) {')), /=[^\n]*ambientSpeed/, 'the ambient speed is not applied to lights');
  const draw = m.slice(m.indexOf('function drawFrame(dt) {'));
  assert.doesNotMatch(draw.slice(0, draw.indexOf('renderer.render(scene, camera);')), /lightsFill|needsUpdate = true;[^\n]*light/i);
  assert.match(draw, /const lit = lights\.kind !== '' && circuitGroup\.visible;\s*lightLines\.visible = lit;\s*lightNodes\.visible = lit;/);
  assert.match(draw, /lightsU\.uP\.value = lights\.still \? 1 : lights\.t \/ lights\.dur;\s*lightsU\.uStill\.value = lights\.still \? 1 : 0;\s*lightsU\.uGain\.value = lights\.gain;/);
  assert.equal((m.match(/\blightsFill\(items\)/g) || []).length, 2, 'defined once, called once (from lightUp)');
  assert.equal((m.match(/new THREE\.BufferAttribute\(new Float32Array\(n(?: \* 3)?\)/g) || []).length, 6, 'the light buffers are allocated once, at load');
  assert.match(m, /noteTimelineRef\(frac < 0\.5 \? jA : jB\);/);
});

test('change lights: the legend swatches are the colours the code lights with, and no two are alike', () => {
  const legend = html.slice(html.indexOf('<div class="lights-legend" id="lights-legend"'));
  const swatch = Object.fromEntries([...legend.slice(0, legend.indexOf('</div>')).matchAll(/<i data-light="([a-z]+)" style="background:(#[0-9a-f]{6})"><\/i>([^<]+)</g)]
    .map((x) => [x[1], { hex: x[2], label: x[3] }]));
  assert.deepEqual(Object.keys(swatch), ['new', 'up', 'down', 'live'], 'four entries, each with a literal colour');
  assert.deepEqual(Object.values(swatch).map((x) => x.label), ['entered top set', 'score rose', 'fell or left', 'step pulse, stronger on a sync']);
  const L = withTimeline(loadLoop());
  assert.deepEqual(plain(L.t.LIGHT_HEX), Object.fromEntries(Object.entries(swatch).map(([k, v]) => [k, v.hex])), 'the page\'s colour table');
  // what each kind of event is actually lit with, for every kind of circuit
  const prev = { id: 'a', circuits: [] }, next = { id: 'b', circuits: [] };
  let n = 0;
  for (const dk of ['Q', 'K', 'V', 'Q2']) {
    const dh = () => (dk === 'K' || dk === 'V' ? n % 4 : n % 16);
    n++; prev.circuits.push(cEdge(n, n % 16, n + 1, dk, dh(), 0.2)); next.circuits.push(cEdge(n, n % 16, n + 1, dk, dh(), 0.3));   // rose
    n++; prev.circuits.push(cEdge(n, n % 16, n + 1, dk, dh(), 0.3)); next.circuits.push(cEdge(n, n % 16, n + 1, dk, dh(), 0.2));   // fell
    n++; next.circuits.push(cEdge(n, n % 16, n + 1, dk, dh(), 0.3));                                                               // entered
    n++; prev.circuits.push(cEdge(n, n % 16, n + 1, dk, dh(), 0.3));                                                               // left
  }
  L.t.state.cacheJson.set('a', prev); L.t.state.cacheJson.set('b', next);
  L.t.lights.refId = 'a';
  L.t.noteTimelineRef(next);
  const used = {};
  for (const it of L.env.fills.at(-1)) (used[`${it.c.kind}`] ||= new Set()).add(`${it.c.dk}:${it.col.hex}`);
  for (const [kind, key] of [['new', 'new'], ['up', 'up'], ['down', 'down'], ['dropped', 'down']]) {
    assert.deepEqual([...used[kind]].sort(), ['K', 'Q', 'Q2', 'V'].map((dk) => `${dk}:${swatch[key].hex}`).sort(),
      `${kind}: every kind of circuit is lit in the legend's "${swatch[key].label}" colour`);
  }
  runToIdle(L);
  L.t.state.circCurves = next.circuits.map((c) => ({ c, strength: 0.5 }));
  for (const kind of ['pulse', 'sync']) {
    L.t.lightUpLive(kind, 1);
    assert.deepEqual([...new Set(L.env.fills.at(-1).map((it) => it.col.hex))], [swatch.live.hex], `${kind}: the telemetry colour only`);
    runToIdle(L);
  }
  // distinct at a glance: every pair of swatches is far apart in RGB
  const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  const keys = Object.keys(swatch);
  for (let i = 0; i < keys.length; i++) for (let j = i + 1; j < keys.length; j++) {
    const a = rgb(swatch[keys[i]].hex), b = rgb(swatch[keys[j]].hex);
    const d = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    assert.ok(d > 90, `${keys[i]} ${swatch[keys[i]].hex} and ${keys[j]} ${swatch[keys[j]].hex} are only ${d.toFixed(0)} apart`);
  }
  // the colour of a rise is not one of the circuit colours (a K rise would read as "entered")
  const m = moduleBlock().replace(/\r\n/g, '\n');
  assert.doesNotMatch(m.slice(m.indexOf('function flashSnapshotChanges(ref) {'), m.indexOf('function lightUpLive(kind, strength) {')), /COL\[/);
  assert.match(m, /const LIGHT_COL = Object\.fromEntries\(Object\.entries\(LIGHT_HEX\)\.map\(\(\[k, hex\]\) => \[k, new THREE\.Color\(hex\)\]\)\);/);
  assert.match(html, /<span class="ll-note">A sync pulse is brightest on the circuits that changed most in the latest weights\.<\/span>/);
});

test('change lights: a move to another snapshot ends the running light; nothing written means no light', () => {
  // back to an older snapshot while the newer one's flash runs: it goes out with the frame of the move
  let L = withTimeline(loadLoop());
  L.t.noteTimelineRef(SNAP_B);
  L.frame(); L.frame(); L.frame();
  assert.equal(L.t.lights.kind, 'flash');
  L.t.noteTimelineRef(SNAP_A);
  assert.equal(L.t.lights.kind, '', 'the flash of the newer snapshot is not shown over the older one');
  L.frame();
  assert.equal(L.env.lit.at(-1), null);
  assert.ok(L.idle());
  // ... a still one too, and its timer with it
  L.t.state.reduceMotion = true;
  L.t.noteTimelineRef(SNAP_B);
  L.frame();
  assert.equal(L.pendingTimers(), 1);
  L.t.noteTimelineRef(SNAP_A);
  L.frame();
  assert.equal(L.env.lit.at(-1), null);
  assert.ok(L.idle(), 'no hold timer is left behind');
  L.t.state.reduceMotion = false;
  // ... and a pulse that was running along the circuits of the snapshot that was shown
  L.t.lightUpLive('pulse', 1);
  L.frame();
  L.t.noteTimelineRef(SNAP_B);
  assert.equal(L.t.lights.kind, 'flash', 'forward: the flash takes over');
  runToIdle(L);
  // lightsFill could draw none of the items: no light starts, and no frame is asked for
  L = withTimeline(loadLoop());
  L.env.fillWrites = 0;
  L.t.noteTimelineRef(SNAP_B);
  assert.equal(L.env.fills.length, 1, 'it was tried');
  assert.equal(L.t.lights.kind, '');
  assert.ok(L.idle());
  assert.equal(L.t.lightUpLive('sync', 1), false);
  assert.equal(L.t.lightUpLive('pulse', 1), false);
  assert.ok(L.idle());
  // ... and when that happens to the light that replaces a running one, the running one ends (its buffers are gone)
  L.env.fillWrites = undefined;
  L.t.lightUpLive('pulse', 1);
  L.frame();
  L.env.fillWrites = 0;
  assert.equal(L.t.lightUpLive('sync', 1), false);
  assert.equal(L.t.lights.kind, '');
  L.frame();
  assert.ok(L.idle());
});

// =========================================================================
// Brain ↔ Model
// =========================================================================
const BRAIN_IDS = ['carrier', 'strength', 'propagation', 'learning', 'change', 'state', 'substrate', 'scale', 'energy', 'memory',
  'balance', 'neuromodulation', 'development', 'unused'];
const BRAIN_LIVE_IDS = BRAIN_IDS.filter((id) => id !== 'balance');
const BRAIN_CTX = {
  arch: { params: 968973331, num_layers: 20, hidden_size: 2048, total_mlp_neurons: 112640 },
  stats: { neuron_delta_mean: 0.2479 },
  baseline: 'step 24,000',
  sel: { kind: 'Q', layer: 3, head: 5 },
  layer: { q_heads: [{ h: 4, qn: 50, on: 30 }, { h: 5, qn: 51.2635, on: 38.4921 }], kv_heads: [{ kv: 1, kn: 56.644, vn: 52.5668 }] },
  live: { mode: 'local_2gpu', step: 25110, loss: 2.71234, phase: 'stable', lr_mult: 1, main_gpu: { name: 'RTX 5070 Ti', util_pct: 97.6, power_w: 281.4 } },
  prompt: { run_id: 'r1' },
  undertrained: { never: 12, weak: 30 },
  windowTokens: 4096,
};

test('brain panel: every live value comes from the page\'s data, and a missing one is a dash', () => {
  const v = plain(P.brainLiveValues(BRAIN_CTX));
  assert.deepEqual(Object.keys(v).sort(), [...BRAIN_LIVE_IDS].sort());
  assert.deepEqual(v, {
    carrier: '2,048 numbers per token position',
    propagation: '20 layers per token',
    scale: '969M parameters · 112,640 MLP units',
    strength: 'L3·Q5: ‖W_Q‖ 51.26 · ‖W_O‖ 38.49',
    change: '24.8% mean ΔW vs step 24,000',
    learning: 'step 25110 · loss 2.712 · phase stable',
    neuromodulation: 'learning rate × 1.000',
    development: 'phase: stable',
    substrate: 'RTX 5070 Ti · 98% busy',
    energy: '281 W now',
    memory: '4,096 tokens of context in training',
    state: 'a prompt run is loaded',
    unused: '12 tokens never seen · 30 weak',
  });
  // nothing known: every row is a dash (the strength row says what to do), and no number appears anywhere
  for (const empty of [undefined, null, {}, { arch: 'x', stats: 7, live: 'no', sel: null, layer: [], prompt: null, undertrained: null },
    { arch: { params: 'many', num_layers: NaN, hidden_size: null, total_mlp_neurons: -1 }, stats: { neuron_delta_mean: 'x' }, live: {}, windowTokens: 0 }]) {
    const e = P.brainLiveValues(empty);
    assert.deepEqual(Object.keys(e).sort(), [...BRAIN_LIVE_IDS].sort());
    for (const [id, text] of Object.entries(e)) {
      assert.ok(id === 'strength' ? text.startsWith('—') : text === '—', `${id}: "${text}"`);
      assert.doesNotMatch(text, /\d|NaN|undefined|null/, `${id}: "${text}"`);
    }
  }
  // the parameter count is the snapshot's, whatever it is
  assert.equal(P.brainLiveValues({ arch: { params: 1234567890 } }).scale, '1.23B parameters');
  assert.equal(P.brainLiveValues({ arch: { params: 41000000, total_mlp_neurons: 9216 } }).scale, '41M parameters · 9,216 MLP units');
  // the selection decides the weight norms: a KV head, a storey, an element the snapshot has no record of
  assert.equal(P.brainLiveValues({ ...BRAIN_CTX, sel: { kind: 'KV', layer: 3, head: 1 } }).strength, 'L3·KV1: ‖W_K‖ 56.64 · ‖W_V‖ 52.57');
  assert.equal(P.brainLiveValues({ ...BRAIN_CTX, sel: { kind: 'LAYER', layer: 3 } }).strength, 'L3: mean ‖W_Q‖ 50.63 over 2 heads');
  assert.equal(P.brainLiveValues({ ...BRAIN_CTX, sel: { kind: 'Q', layer: 3, head: 9 } }).strength, '—');
  assert.equal(P.brainLiveValues({ ...BRAIN_CTX, sel: { kind: 'Q', layer: 3, head: 5 }, layer: null }).strength, '—');
  assert.equal(P.brainLiveValues({ ...BRAIN_CTX, sel: null }).strength, '— · select a head or a storey');
  // the first snapshot has nothing to be compared with: no ΔW
  assert.equal(P.brainLiveValues({ ...BRAIN_CTX, baseline: '' }).change, '—');
  // a lost link: every telemetry row is a dash, the rows measured from weights stay
  const lost = P.brainLiveValues({ ...BRAIN_CTX, live: null });
  for (const id of ['learning', 'neuromodulation', 'development', 'substrate', 'energy']) assert.equal(lost[id], '—', id);
  assert.equal(lost.scale, v.scale); assert.equal(lost.change, v.change);
  // a partial payload shows what it has and dashes for the rest
  assert.equal(P.brainLiveValues({ live: { step: 7 } }).learning, 'step 7 · loss — · phase —');
  assert.equal(P.brainLiveValues({ live: { main_gpu: { name: 'RTX 5070 Ti' } } }).substrate, 'RTX 5070 Ti');
  assert.equal(P.brainLiveValues({ live: { main_gpu: { name: 'RTX 5070 Ti' } } }).energy, '—');
  // cloud training: the GPU is the cloud job's, and its power is not reported (the local card's is not shown instead)
  const cloud = P.brainLiveValues({ live: { mode: 'hf_cloud', cloud_relay: { active: true, gpu_name: 'Nvidia L40S' }, main_gpu: { name: 'RTX 5070 Ti', util_pct: 3, power_w: 40 } } });
  assert.equal(cloud.substrate, 'Nvidia L40S');
  assert.equal(cloud.energy, '—');
  assert.equal(P.brainLiveValues({ live: { mode: 'hf_cloud', cloud_relay: { active: true } } }).substrate, '—');
  // prompt mode: not loaded, loaded with no run, loaded with a run
  assert.equal(P.brainLiveValues({ prompt: null }).state, '—');
  assert.equal(P.brainLiveValues({ prompt: { run_id: null } }).state, 'no prompt run loaded');
  assert.equal(P.brainLiveValues({ undertrained: { never: 0, weak: 0 } }).unused, '0 tokens never seen · 0 weak');
});

function withBrain(L) {
  withTimeline(L);
  L.t.state.index = [{ id: 'a' }, { id: 'b' }];
  L.t.noteTimelineRef(SNAP_B);            // the newest snapshot is on screen (its flash is run to the end)
  runToIdle(L);
  L.env.fills.length = 0; L.env.calls.length = 0; L.env.draws.length = 0;
  L.vals = () => Object.fromEntries(BRAIN_LIVE_IDS.map((id) => [id, L.env.els[`bm-live-${id}`].textContent]));
  return L;
}

test('brain panel: opening, closing and live updates draw nothing', () => {
  const L = withBrain(loadLoop());
  const btn = L.env.els['btn-brain'], dlg = L.env.els['brain-overlay'], close = L.env.els['btn-brain-close'];
  dlg.kids = [close];
  L.doc.activeElement = btn;
  btn.onclick();
  assert.equal(L.t.brainIsOpen(), true);
  assert.equal(btn.attrs['aria-expanded'], 'true');
  assert.equal(L.doc.activeElement, close, 'focus moves into the dialog');
  assert.deepEqual(plain(L.env.calls), ['arch:false'], 'the Architecture dialog is closed first: one dialog at a time');
  // nothing is known yet (no arch in the test snapshots, no poll answered, no prompt mode, no overlays): dashes
  for (const [id, text] of Object.entries(L.vals())) assert.ok(text.startsWith('—'), `${id}: "${text}"`);
  // a live poll while it is open
  L.t.state.live = BRAIN_CTX.live;
  L.t.state.cacheJson.get('b').arch = BRAIN_CTX.arch;
  L.t.renderBrain();
  assert.equal(L.vals().learning, 'step 25110 · loss 2.712 · phase stable');
  assert.equal(L.vals().energy, '281 W now');
  assert.equal(L.vals().scale, '969M parameters · 112,640 MLP units');
  // prompt mode and the overlays, once they are loaded
  L.win.__orreryPrompt = { state: () => ({ run_id: null }), open() { L.env.calls.push('prompt'); } };
  L.win.__orreryOverlays = { current: () => ({ undertrained: { status: 'ok', markers: [{ k: 'never' }, { k: 'weak' }, { k: 'weak' }] } }),
    state: { run: { rope: { status: 'ok', window_tokens: 4096 } } }, open(tab) { L.env.calls.push(`overlay:${tab}`); } };
  L.t.renderBrain();
  assert.equal(L.vals().state, 'no prompt run loaded');
  assert.equal(L.vals().unused, '1 tokens never seen · 2 weak');
  assert.equal(L.vals().memory, '4,096 tokens of context in training');
  // the link is lost: telemetry rows go back to dashes, the others stay
  L.t.markLinkLost('no answer within 8 s');
  assert.equal(L.vals().learning, '—');
  assert.equal(L.vals().energy, '—');
  assert.equal(L.vals().scale, '969M parameters · 112,640 MLP units');
  // Esc / Close
  close.onclick();
  assert.equal(L.t.brainIsOpen(), false);
  assert.equal(btn.attrs['aria-expanded'], 'false');
  assert.equal(L.doc.activeElement, btn, 'focus goes back to the button that opened it');
  // closed: a poll writes nothing
  L.t.link.lost = false;
  const before = L.vals();
  L.t.state.live = { ...BRAIN_CTX.live, step: 99999 };
  assert.deepEqual(L.vals(), before);
  assert.equal(L.env.draws.length, 0, 'not one frame for any of it');
  assert.ok(L.idle(), 'and nothing scheduled');
  // the page's wiring: the poll and the lost link update an open panel and nothing else; no timer or rAF of its own
  const m = moduleBlock().replace(/\r\n/g, '\n');
  assert.match(m, /drawTimeline\(\);\n  if \(brainIsOpen\(\)\) renderBrain\(\);[^\n]*\n\}\n\nlet pollBusy = false;/);
  assert.match(m, /renderLink\(\);\n  if \(brainIsOpen\(\)\) renderBrain\(\);[^\n]*\n\}\nfunction setPill\(/);
  const code = m.slice(m.indexOf("const brainEl = document.getElementById('brain-overlay');"), m.indexOf('// Global shortcuts. keyAction() (pure, unit-tested)'));
  assert.doesNotMatch(code, /setTimeout|setInterval|requestAnimationFrame|requestRender\(/, 'the panel has no timer, no rAF and no frame request of its own');
  assert.match(m, /if \(e\.key === 'Tab' && brainIsOpen\(\)\) \{ archTrapTab\(e, brainEl\); return; \}/);
  assert.match(m, /case 'escape':\n\s*if \(brainIsOpen\(\)\) toggleBrain\(false\);/);
  assert.match(m, /if \(hidden\) \{ toggleArch\(false\); toggleBrain\(false\); \}/);
});

test('brain panel: "Show me" closes the panel and costs at most one frame, plus the bounded flash replay', () => {
  const html0 = html.replace(/\r\n/g, '\n');
  const rows = [...html0.matchAll(/<tr data-brain-row="([a-z]+)">/g)].map((x) => x[1]);
  assert.deepEqual(rows, BRAIN_IDS);
  const buttons = [...html0.matchAll(/data-brain-go="([a-z]+)"/g)].map((x) => x[1]);
  const fresh = () => {
    const L = withBrain(loadLoop());
    L.win.__orreryPrompt = { state: () => ({ run_id: null }), open() { L.env.calls.push('prompt'); } };
    L.win.__orreryOverlays = { current: () => null, state: { run: null }, open(tab) { L.env.calls.push(`overlay:${tab}`); } };
    L.env.els['btn-brain'].onclick();
    L.env.calls.length = 0;
    return L;
  };
  assert.deepEqual(Object.keys(fresh().t.BRAIN_SHOW).sort(), [...buttons].sort(), 'every button has an action and every action a button');
  const click = (L, id) => L.env.els['brain-rows'].listeners.click[0]({ target: { closest: (sel) => (sel === '[data-brain-go]' ? { dataset: { brainGo: id } } : null) } });
  const frames = {};
  for (const id of buttons) {
    const L = fresh();
    click(L, id);
    assert.equal(L.t.brainIsOpen(), false, `${id}: the panel is out of the way`);
    assert.ok(L.pendingRafs() <= 1 && L.pendingTimers() === 0, `${id}: at most one frame asked for`);
    frames[id] = runToIdle(L);
    assert.ok(L.idle(), `${id}: and the page is idle again`);
    L.calls = plain(L.env.calls);
    frames[`${id}:calls`] = L.calls;
  }
  assert.deepEqual(frames['strength:calls'], ['lens:energy']);
  assert.equal(frames.strength, 1);
  assert.deepEqual(frames['propagation:calls'], ['prompt']);
  assert.deepEqual(frames['state:calls'], ['prompt']);
  assert.equal(frames.propagation, 0, 'prompt mode draws for itself');
  assert.deepEqual(frames['unused:calls'], ['overlay:tokens']);
  assert.equal(frames.unused, 0);
  assert.deepEqual(frames['learning:calls'], []);
  assert.equal(frames.learning, 0);
  // plasticity: the lens, and the change light of the snapshot on screen against the one before it, once
  assert.deepEqual(frames['change:calls'], ['lens:plasticity']);
  assert.ok(frames.change >= 84 && frames.change <= 88, `the flash replay took ${frames.change} frames (1.4 s at 60 Hz)`);
  {
    const L = fresh();
    click(L, 'change');
    assert.equal(L.env.fills.length, 1);
    assert.deepEqual(plain(L.env.fills[0].map((it) => `${it.c.kind} ${it.c.sl}`)), ['new 5', 'new 6', 'up 0', 'down 1', 'dropped 2']);
    // reduced motion: the lens frame and a held highlight, no motion
    const R = fresh();
    R.t.state.reduceMotion = true;
    click(R, 'change');
    R.frame();
    assert.equal(R.env.lit.at(-1).still, true);
    assert.equal(R.pendingRafs(), 0);
    R.timer(); R.frame(0);
    assert.ok(R.idle());
    assert.equal(R.env.draws.length, 2);
    // lights off, or nothing to compare with: the lens changes, a toast says why nothing lit, one frame
    const O = fresh();
    O.t.setLightsOn(false);
    click(O, 'change');
    assert.deepEqual(plain(O.env.calls).filter((c) => c.startsWith('toast:')), ['toast:No change light to replay: Light Up Changes is off']);
    assert.equal(runToIdle(O), 1);
    // each of the other reasons the replay can light nothing has its own words
    const why = (prep) => { const W = fresh(); prep(W); click(W, 'change'); runToIdle(W); return plain(W.env.calls).filter((c) => c.startsWith('toast:')); };
    assert.deepEqual(why((W) => { W.t.circuitGroup.visible = false; }), ['toast:No change light to replay: Inter-Layer Circuits are hidden']);
    assert.deepEqual(why((W) => { W.t.state.index = [{ id: 'b' }]; }), ['toast:No change light to replay: this snapshot has no earlier one loaded to compare with']);
    assert.deepEqual(why((W) => { W.t.state.cacheJson.delete('a'); }), ['toast:No change light to replay: this snapshot has no earlier one loaded to compare with']);
    assert.deepEqual(why((W) => { W.t.state.cacheJson.set('a', W.t.state.cacheJson.get('b')); }),
      ['toast:No change light to replay: no circuit in the layer window or selection changed enough to light']);
    assert.deepEqual(why((W) => { W.t.state.lMin = 18; W.t.state.lMax = 19; }),
      ['toast:No change light to replay: no circuit in the layer window or selection changed enough to light']);
    assert.deepEqual(why((W) => { W.t.state.index = []; }), ['toast:No change light to replay: no snapshot is loaded']);
    assert.deepEqual(why(() => {}), [], 'and when it lights, no toast');
  }
  // strength with the circuits switched off: they come back through the page's own checkbox handler, still one frame
  {
    const L = fresh();
    const chk = L.env.els['chk-circuits'];
    chk.checked = false; L.t.circuitGroup.visible = false;
    click(L, 'strength');
    assert.equal(chk.checked, true);
    assert.equal(L.t.circuitGroup.visible, true);
    assert.equal(runToIdle(L), 1);
    chk.checked = true;
  }
  // learning: the HUD comes back if it was hidden, and focus lands on the telemetry strip
  {
    const L = fresh();
    L.doc.body.classList.toggle('hud-hidden', true);
    click(L, 'learning');
    assert.deepEqual(plain(L.env.calls), ['hud']);
    assert.equal(L.doc.activeElement, L.env.els['metrics-strip']);
    assert.ok(L.idle());
  }
  // prompt mode or the overlays did not load: a toast, no error, no frame
  {
    const L = withBrain(loadLoop());
    L.env.els['btn-brain'].onclick(); L.env.calls.length = 0;
    click(L, 'state'); L.env.els['btn-brain'].onclick(); click(L, 'unused');
    assert.equal(plain(L.env.calls).filter((c) => c.startsWith('toast:')).length, 2);
    assert.ok(L.idle());
    // a click that is not on a button, and an id that is not a row, do nothing
    L.env.els['btn-brain'].onclick();
    L.env.els['brain-rows'].listeners.click[0]({ target: { closest: () => null } });
    assert.equal(L.t.brainIsOpen(), true);
    assert.equal(L.t.brainShow('toString'), false);
    assert.equal(L.t.brainIsOpen(), true);
  }
  // what the stubs stand for: the real lens change and the real checkbox handler each ask for the frame themselves
  const m = moduleBlock().replace(/\r\n/g, '\n');
  assert.match(m, /function setLens\(i\) \{[\s\S]{0,500}?applyTimelinePosition\(state\.scrubT, false\);\n  return true;\n\}/);
  assert.match(m, /function applyTimelinePosition\(tVal, forceRebuild = false\) \{\n  requestRender\(\);/);
  assert.match(m, /const bindToggle = \(id, fn\) => \{ const el = document\.getElementById\(id\); el\.onchange = \(e\) => \{ fn\(e\.target\.checked\); requestRender\(\); \}; \};/);
  assert.match(m, /bindToggle\('chk-circuits', \(on\) => \{ circuitGroup\.visible = on; \}\);/);
  assert.ok(m.includes("LENSES.findIndex((l) => l.pal === 'energy')") && m.includes("LENSES.findIndex((l) => l.pal === 'plasticity')"));
  assert.match(m, /pal: 'plasticity'/); assert.match(m, /pal: 'energy'/);
});

test('render loop: a hidden tab has nothing scheduled, and draws one frame when shown', () => {
  const L = loadLoop({ stored: '12' });
  L.t.state.playing = true;
  L.t.requestRender();
  L.frame(); L.frame();
  assert.equal(L.pendingRafs(), 1);
  L.doc.hidden = true;
  L.fire('document', 'visibilitychange');
  assert.ok(L.idle(), 'the pending frame is cancelled');
  L.t.requestRender();
  assert.ok(L.idle(), 'a request while hidden schedules nothing');
  L.doc.hidden = false;
  L.fire('document', 'visibilitychange');
  assert.equal(L.pendingRafs(), 1);
  L.frame();
  assert.equal(L.env.draws.at(-1), 0, 'the hidden time is not animation time');
  // hidden while the low-rate timer is pending
  L.fire('window', 'blur');
  L.frame();
  assert.equal(L.pendingTimers(), 1);
  L.doc.hidden = true;
  L.fire('document', 'visibilitychange');
  assert.ok(L.idle());
});

test('render loop: Auto quality reads only display-rate frames, never idle or throttled ones', () => {
  // 3 s of low-rate frames in an unfocused window: ~10 fps, which must not look like a slow GPU
  let L = loadLoop({ focused: false, stored: '12' });
  L.t.requestRender();
  L.frame();
  for (let i = 0; i < 40; i++) { L.timer(); L.frame(16); }
  assert.deepEqual(L.env.adapt, []);
  assert.equal(L.t.perf.frames, 0);
  // single frames a few seconds apart (live polls): no reading
  L = loadLoop();
  for (let i = 0; i < 5; i++) { L.t.requestRender(); L.frame(2500); }
  assert.deepEqual(L.env.adapt, []);
  // a real 30 fps second while the user is at the page: that is a reading
  L.t.state.playing = true;
  L.t.requestRender();
  for (let i = 0; i < 40; i++) L.frame(33.3);
  assert.equal(L.env.adapt.length, 1);
  assert.ok(Math.abs(L.env.adapt[0] - 30) < 1.5, `measured ${L.env.adapt[0]}`);
  assert.match(L.env.readout.textContent, /^30 fps · /);
  // the measuring window does not survive a stop: 0.5 s at 60, idle, then 0.6 s at 60 is not "1.1 s"
  L = loadLoop();
  L.t.set('camTween', {});
  L.t.requestRender();
  for (let i = 0; i < 30; i++) L.frame(16.7);
  L.t.set('camTween', null);
  L.frame(16.7);
  assert.ok(L.idle());
  L.t.set('camTween', {});
  L.t.requestRender();
  for (let i = 0; i < 36; i++) L.frame(16.7);
  assert.deepEqual(L.env.adapt, []);
  // and frames drawn at the display rate without attention (attention lapsing mid-window) are not used either
  L = loadLoop({ focused: false });
  L.t.set('glide', {});
  L.fire('document', 'pointerdown');
  for (let i = 0; i < 50; i++) L.frame(25);
  for (let i = 0; i < 30; i++) { if (L.pendingRafs()) L.frame(25); else { L.timer(); L.frame(0); } }
  assert.deepEqual(L.env.adapt.filter((f) => f < 20), []);
});

// A lost graphics context (the browser's GPU process restarting) empties every GPU-backed canvas. Seen in a tab left
// open beside a training run: the scene's background texture came back transparent, so each additive halo cut a
// black disc out of the page background; the labels were blank; the panel charts stayed empty.
test('lost graphics context: scene textures are held as pixels, not as canvases', () => {
  const m = moduleBlock().replace(/\r\n/g, '\n');
  // no texture of the page keeps a canvas as its source: three.js would upload the emptied canvas again
  assert.doesNotMatch(m, /new THREE\.CanvasTexture\(/);
  const src = m.match(/\nfunction canvasTexture\(cv\) \{\n[\s\S]*?\n\}\n/);
  assert.ok(src, 'function canvasTexture(cv) not found');
  const made = [];
  const THREE = { Texture: class { constructor(image) { this.image = image; this.needsUpdate = false; made.push(this); } } };
  const canvasTexture = new Function('THREE', `${src[0]}; return canvasTexture;`)(THREE);
  const pixels = { width: 8, height: 4, data: new Uint8ClampedArray(8 * 4 * 4) };
  const calls = [];
  const cv = { width: 8, height: 4, getContext: (kind) => ({ getImageData: (...a) => { calls.push([kind, ...a]); return pixels; } }) };
  const tex = canvasTexture(cv);
  assert.deepEqual(calls, [['2d', 0, 0, 8, 4]], 'the whole canvas is read once');
  assert.equal(tex.image, pixels, 'the texture holds the pixels');
  assert.notEqual(tex.image, cv);
  assert.equal(tex.needsUpdate, true);
  assert.equal(made.length, 1);
  // every painted texture of the page goes through it: background, glow dots, labels, the mask plate
  assert.match(m, /const bgTex = canvasTexture\(cv\);\s*bgTex\.colorSpace = THREE\.SRGBColorSpace;\s*scene\.background = bgTex;/);
  assert.match(m, /function makeGlowTexture\(inner\) \{[\s\S]{0,700}?return canvasTexture\(cv\);\n\}/);
  assert.match(m, /function makeLabel\(text, opts = \{\}\) \{[\s\S]{0,1800}?const tex = canvasTexture\(cv\);/);
  assert.match(m, /function makeMaskPlateTexture\(\) \{[\s\S]{0,1800}?const tex = canvasTexture\(cv\);/);
  // overlays.mjs paints its marker rings and count labels the same way
  assert.match(m, /Object\.assign\(overlayHost, \{[\s\S]{0,400}?\bcanvasTexture,/);
  const ov = fs.readFileSync(path.join(path.dirname(INDEX), 'overlays.mjs'), 'utf8');
  assert.doesNotMatch(ov, /new THREE\.CanvasTexture\(/);
  assert.equal((ov.match(/host\.canvasTexture\(cv\)/g) || []).length, 2);
  // prompt mode paints its logit-lens labels the same way, through the helper its host publishes
  assert.match(m, /window\.__orreryPromptHost = \{[\s\S]{0,300}?\bcanvasTexture,/);
  const pmSrc = fs.readFileSync(path.join(path.dirname(INDEX), 'prompt_mode.js'), 'utf8');
  assert.doesNotMatch(pmSrc, /new THREE\.CanvasTexture\(/);
  assert.equal((pmSrc.match(/host\.canvasTexture\(cv\)/g) || []).length, 1);
});

test('lost graphics context: the 2-D panels are drawn again, once per recovery', () => {
  const m = moduleBlock().replace(/\r\n/g, '\n');
  // the WebGL canvas, any 2-D canvas (the event does not bubble: capture), and a tab that is shown again
  assert.match(m, /renderer\.domElement\.addEventListener\('webglcontextrestored', repaintAfterContextLoss\);/);
  assert.match(m, /document\.addEventListener\('contextrestored', repaintAfterContextLoss, true\);/);
  assert.match(m, /document\.addEventListener\('visibilitychange', \(\) => \{ if \(!document\.hidden\) queuePanelRepaint\(\); \}\);/);
  const body = (name) => { const f = m.match(new RegExp(`\\nfunction ${name}\\(\\) \\{\\n[\\s\\S]*?\\n\\}\\n`)); assert.ok(f, `function ${name} not found`); return f[0]; };
  // run the two functions against stand-ins: several canvases reporting one loss give one redraw of everything
  const log = [];
  const timers = [];
  const env = {
    requestRender: () => log.push('frame'),
    drawTimeline: () => log.push('timeline'),
    renderInspector: (snap) => log.push(`inspector:${snap}:${JSON.stringify(env.key())}`),
    curSnap: () => 'snap',
    overlayHost: { repaint: () => log.push('overlays') },
    window: { __orreryPromptHost: { repaint: () => log.push('prompt') } },
    setTimeout: (fn, ms) => { timers.push({ fn, ms, live: true }); return timers.length; },
    clearTimeout: (id) => { if (id) timers[id - 1].live = false; },
  };
  const make = new Function(...Object.keys(env).filter((k) => k !== 'key'), `let inspectorKey = 'stale'; let panelRepaintTimer = 0;
    ${body('repaintPanels')} ${body('queuePanelRepaint')} ${body('repaintAfterContextLoss')}
    return { repaintAfterContextLoss, queuePanelRepaint, key: () => inspectorKey };`);
  const made = make(...Object.keys(env).filter((k) => k !== 'key').map((k) => env[k]));
  env.key = made.key;
  for (let i = 0; i < 5; i++) made.repaintAfterContextLoss();
  assert.deepEqual(log, ['frame', 'frame', 'frame', 'frame', 'frame'], 'requestRender() coalesces the frames itself');
  const live = timers.filter((t) => t.live);
  assert.equal(live.length, 1, 'one pending panel redraw');
  live[0].fn();
  // the inspector is rebuilt (its key is cleared first), so its charts are drawn on fresh canvases
  assert.deepEqual(log.slice(5), ['timeline', 'inspector:snap:""', 'overlays', 'prompt']);
  // no loop: the redraw schedules nothing
  assert.equal(timers.length, 5);
  // a tab shown again: the panels only (the render loop's own handler asks for the frame)
  made.queuePanelRepaint();
  assert.equal(log.length, 9);
  assert.equal(timers.length, 6);
  assert.equal(timers[5].live, true);
  timers[5].fn();
  assert.deepEqual(log.slice(9), ['timeline', 'inspector:snap:""', 'overlays', 'prompt']);
  // prompt mode hands over its redraw the same way; until it boots the hook is null and is not called
  env.window.__orreryPromptHost.repaint = null;
  made.queuePanelRepaint();
  timers[6].fn();
  assert.deepEqual(log.slice(13), ['timeline', 'inspector:snap:""', 'overlays']);
  assert.match(m, /window\.__orreryPromptHost = \{[\s\S]{0,500}?\brepaint: null,/);
  const pmSrc = fs.readFileSync(path.join(path.dirname(INDEX), 'prompt_mode.js'), 'utf8');
  assert.match(pmSrc, /host\.repaint = \(\) => \{ if \(pm\.on && pm\.meta && pm\.lens === 'attn'\) renderDetail\(\); \};/);
  // overlays.mjs hands over its panel redraw; until it loads the hook is a no-op
  assert.match(m, /const overlayHost = window\.__orreryOverlayHost = \{[\s\S]{0,600}?\brepaint: \(\) => \{\},/);
  const ov = fs.readFileSync(path.join(path.dirname(INDEX), 'overlays.mjs'), 'utf8');
  assert.match(ov, /host\.repaint = renderPanel;/);
});

test('render loop: every scene-changing entry point of the page asks for a frame', () => {
  const m = moduleBlock().replace(/\r\n/g, '\n');
  const fnBody = (src, name) => {
    const at = src.search(new RegExp(`(?:^|\\n)\\s*(?:async )?function ${name}\\(`));
    assert.ok(at >= 0, `function ${name} not found`);
    const open = src.indexOf('{', src.indexOf(')', at));
    let depth = 0;
    for (let i = open; i < src.length; i++) {
      if (src[i] === '{') depth++;
      else if (src[i] === '}' && --depth === 0) return src.slice(open, i + 1);
    }
    assert.fail(`unbalanced braces in ${name}`);
  };
  for (const name of ['applyTimelinePosition', 'applyEmphasis', 'setHover', 'glideTo', 'triggerPulse', 'togglePlay',
    'flyTo', 'setDpr', 'setDensity', 'applyPhotonBudget', 'setAmbientFps', 'setAmbientSpeed', 'setLightsOn', 'setLightsGain', 'lightsStart', 'markLinkLost', 'applyLive']) {
    assert.match(fnBody(m, name), /requestRender\(\)/, `${name}() changes the scene and must call requestRender()`);
  }
  // ... and the ones that are not plain functions
  assert.match(fnBody(m, 'applyTimelinePosition'), /^\{\s*requestRender\(\);/, 'before the early return for an empty index');
  assert.equal((fnBody(m, 'flyTo').match(/requestRender\(\)/g) || []).length, 2, 'both the eased and the reduced-motion path');
  assert.match(m, /const bindToggle = \(id, fn\) => \{[^\n]*fn\(e\.target\.checked\); requestRender\(\);/);
  assert.match(m, /controls\.addEventListener\('start', \(\) => \{[^}]*\}\s*requestRender\(\);\s*\}\);/);
  assert.match(m, /controls\.addEventListener\('change', requestRender\);/);
  assert.match(m, /controls\.addEventListener\('end', requestRender\);/);
  assert.match(m, /window\.toggleAutoOrbit = \(\) => \{[\s\S]{0,600}?requestRender\(\);\n\};/);
  assert.match(m, /getElementById\('rng-alpha'\)\.oninput = \(e\) => \{[\s\S]{0,300}?requestRender\(\);\n\};/);
  assert.match(m, /window\.addEventListener\('resize', \(\) => \{[\s\S]{0,300}?requestRender\(\);/);
  assert.match(m, /const onRM = \(e\) => \{[\s\S]{0,400}?requestRender\(\);/);
  assert.match(m, /addEventListener\('webglcontextrestored', repaintAfterContextLoss\)/);
  assert.match(m, /function repaintAfterContextLoss\(\) \{\s*requestRender\(\);/);
  assert.match(m, /addEventListener\('pointermove', \(e\) => \{\s*pointerInside = true;\s*noteAttention\(\);/);
  assert.match(m, /for \(const type of \['pointerdown', 'pointerup', 'wheel', 'keydown', 'input', 'change', 'click'\]\) \{\s*document\.addEventListener\(type, noteAttention,/);
  assert.match(m, /const noteAttention = \(e\) => \{\s*if \(!sceneInputEvent\(e\)\) return;\s*loop\.attendUntil = performance\.now\(\) \+ ATTEND_MS;\s*requestRender\(\);\s*\};/);
  // the setters that go through applyTimelinePosition
  for (const name of ['setScrub', 'setLens', 'refreshStateDependent', 'syncLayerRange']) {
    assert.match(fnBody(m, name), /applyTimelinePosition\(/, name);
  }
  assert.match(fnBody(m, 'selectTarget'), /refreshStateDependent\(\)/);
  // both add-on modules get the call, and use it
  const hostAt = m.indexOf('window.__orreryPromptHost = {');
  assert.match(m.slice(hostAt, hostAt + 1200), /\n {2}requestRender,[^\n]*\n {2}onFrame: null,/);
  assert.match(m.slice(m.indexOf('Object.assign(overlayHost, {')), /\n {2}requestRender,\n/);
  assert.match(fnBody(m, 'drawFrame'), /const promptFrame = window\.__orreryPromptHost\.onFrame;[^\n]*\n\s*if \(promptFrame\) promptFrame\(\);\s*settleLabels\(\);[^\n]*\n\s*renderer\.render\(scene, camera\);/);
  const dir = path.dirname(INDEX);
  const ov = fs.readFileSync(path.join(dir, 'overlays.mjs'), 'utf8').replace(/\r\n/g, '\n');
  assert.doesNotMatch(ov, /requestAnimationFrame/);
  assert.match(ov, /old\.dispose\(\);\s*requestRender\(\);/, 'overlays.mjs installRopeBand(): the new band material');
  for (const name of ['updateMarkers', 'refreshLens', 'onSnapshotData']) {
    assert.match(fnBody(ov, name), /requestRender\(\)/, `overlays.mjs ${name}()`);
  }
  assert.match(ov, /if \(sceneChanged \|\| ropeBefore !== `\$\{ropeFocus\.value\}\|\$\{ropeHover\.value\}`\) requestRender\(\);/);
  const pm = fs.readFileSync(path.join(dir, 'prompt_mode.js'), 'utf8').replace(/\r\n/g, '\n');
  assert.doesNotMatch(pm, /requestAnimationFrame/);
  assert.match(pm, /host\.onFrame = frame;/);
  for (const name of ['syncNeuronVisibility', 'clearLensSprites', 'rebuildLensSprites', 'staleRun', 'applyActs', 'refresh']) {
    assert.match(fnBody(pm, name), /requestRender\(\)/, `prompt_mode.js ${name}()`);
  }
});

test('render loop: visibility, blur and focus handlers; auto-orbit is opt-in', () => {
  const m = moduleBlock().replace(/\r\n/g, '\n');
  assert.match(m, /document\.addEventListener\('visibilitychange', \(\) => \{\s*if \(document\.hidden\) \{[\s\S]{0,300}?cancelAnimationFrame\(loop\.raf\)[\s\S]{0,200}?clearTimeout\(loop\.timer\)[\s\S]{0,300}?\} else \{\s*requestRender\(\);/);
  assert.match(m, /window\.addEventListener\('blur', \(\) => \{[\s\S]{0,200}?loop\.focused = false;/);
  assert.match(m, /window\.addEventListener\('focus', \(\) => \{ loop\.focused = true; requestRender\(\); \}\);/);
  // Auto-Orbit: off unless this browser's user turned it on; only the user's toggle is stored
  assert.match(m, /const readAutoOrbit = \(\) => \{\s*try \{ return window\.localStorage\.getItem\(AUTO_ORBIT_KEY\) === 'on'; \} catch \(err\) \{ return false; \}/);
  assert.match(m, /\n {2}autoOrbit: readAutoOrbit\(\),/);
  assert.match(m, /if \(state\.reduceMotion\) state\.autoOrbit = false;/);
  assert.match(m, /window\.toggleAutoOrbit = \(\) => \{\s*state\.autoOrbit = !state\.autoOrbit;[^\n]*\n[^\n]*\n\s*try \{ window\.localStorage\.setItem\(AUTO_ORBIT_KEY, state\.autoOrbit \? 'on' : 'off'\); \}/);
  assert.equal((m.match(/AUTO_ORBIT_KEY/g) || []).length, 3, 'defined, read once, written once (never by camStop or reduced motion)');
  assert.match(html, /id="btn-orbit"[^>]*aria-pressed="false"[^>]*>⟳ Auto-Orbit: OFF</);
  // the ambient sliders: Off and normal speed in the markup, six labelled stops, no Off / Low buttons left
  assert.match(html, /<input type="range" id="rng-amb-fps" min="0" max="5" value="0" step="1" aria-label="[^"]+" aria-valuetext="Off" \/>/);
  assert.match(html, /<input type="range" id="rng-amb-speed" min="0\.25" max="3" value="1" step="0\.25" aria-label="[^"]+" aria-valuetext="1×" \/>/);
  assert.deepEqual([...html.slice(html.indexOf('id="amb-fps-ticks"'), html.indexOf('</div>', html.indexOf('id="amb-fps-ticks"'))).matchAll(/<span[^>]*>([^<]+)<\/span>/g)].map((x) => x[1]),
    ['Off', '6', '12', '24', '30', '60']);
  assert.doesNotMatch(html, /amb-btn|data-ambient/);
  // ambient time is animation time, and reduced motion pins it to 0
  assert.match(m, /const ambientStep = \(dt\) => \(state\.reduceMotion \? 0 : dt \* loop\.ambientSpeed\);/);
  assert.match(m, /loop\.ambientT \+= adt;\s*const now = loop\.ambientT;\s*shared\.uTime\.value = motion \? now : 0;/);
  assert.match(m, /controls\.update\(dt\);\s*if \(controls\.autoRotate\) loop\.again = againBeforeControls;/);
});

test('idle page: no endless CSS animation keeps the compositor drawing', () => {
  const css = html.slice(html.indexOf('<style>'), html.indexOf('</style>')).replace(/\/\*[\s\S]*?\*\//g, '');
  const endless = [...css.matchAll(/([^{}]+)\{[^{}]*animation:[^;}]*infinite[^;}]*[;}]/g)].map((x) => x[1].trim());
  // the loading spinner is the only one, and it is switched off with the loader
  assert.deepEqual(endless, ['.spinner']);
  assert.match(css, /#loader\.done \.spinner \{ animation: none; \}/);
  // the live orb beats once per answered poll instead of pulsing for ever
  assert.doesNotMatch(css, /pulse-orb/);
  assert.match(css, /\.brand-orb \{[^}]*transition: transform 0\.5s steps\(5, end\), opacity 0\.5s steps\(5, end\);/);
  assert.match(css, /\.brand-orb\.beat \{ transform: scale\(1\.25\); opacity: 1; \}/);
  const m = moduleBlock().replace(/\r\n/g, '\n');
  const ok = m.slice(m.indexOf("link.lost = false; link.everOk = true;"), m.indexOf('try { applyLive(d); }'));
  assert.match(ok, /if \(!document\.hidden\) liveOrbEl\.classList\.toggle\('beat'\);/);
  assert.equal((m.match(/classList\.toggle\('beat'\)/g) || []).length, 1, 'only an answered poll beats');
  // reduced motion: no animation, no transition, no beat
  const reduced = css.slice(css.indexOf('@media (prefers-reduced-motion: reduce)'));
  assert.match(reduced, /animation: none !important; transition: none !important;/);
  assert.match(reduced, /\.brand-orb \{ transform: none !important; opacity: 1 !important; \}/);
});

test('render readout: never stale after hide and show, or after a quality or density change', () => {
  // A: hide, then show, with nothing moving
  let L = loadLoop();
  L.t.requestRender(); L.frame();
  assert.equal(L.env.readout.textContent, 'idle · 1.00× · 35%');
  L.doc.hidden = true; L.fire('document', 'visibilitychange');
  assert.equal(L.env.readout.textContent, 'paused · 1.00× · 35%');
  L.doc.hidden = false; L.fire('document', 'visibilitychange');
  L.frame();
  assert.ok(L.idle());
  assert.equal(L.env.readout.textContent, 'idle · 1.00× · 35%', 'a visible idle page must not keep saying paused');
  // B: resolution and density change while idle
  L.t.setDpr(2); L.t.state.density = 0.6;
  L.frame();
  assert.ok(L.idle());
  assert.equal(L.env.readout.textContent, 'idle · 2.00× · 60%');
  // ... and at the low rate, where the loop state does not change either
  L = loadLoop({ stored: '24' });
  L.t.requestRender(); L.frame();
  assert.equal(L.env.readout.textContent, '≤24 fps · 1.00× · 35%');
  L.timer(); L.frame();
  L.t.state.density = 0.15;
  L.timer(); L.frame();
  assert.equal(L.env.readout.textContent, '≤24 fps · 1.00× · 15%');
});

test('render readout: "— fps" until a second is measured, then the last measured fps while the run lasts', () => {
  const L = loadLoop();
  L.t.state.playing = true;
  L.t.requestRender();
  L.frame(); L.frame(20);
  assert.equal(L.env.readout.textContent, '— fps · 1.00× · 35%');
  for (let i = 0; i < 55; i++) L.frame(20);
  assert.equal(L.env.readout.textContent, '50 fps · 1.00× · 35%');
  // frames inside the next second keep the number (and pick up a resolution change at once)
  L.t.setDpr(0.75);
  for (let i = 0; i < 10; i++) { L.frame(20); assert.equal(L.env.readout.textContent, '50 fps · 0.75× · 35%'); }
  for (let i = 0; i < 250; i++) L.frame(10);
  assert.equal(L.env.readout.textContent, '100 fps · 0.75× · 35%');
  // the number does not outlive the run
  L.t.state.playing = false;
  L.frame(10);
  assert.equal(L.env.readout.textContent, 'idle · 0.75× · 35%');
  L.t.state.playing = true;
  L.t.requestRender(); L.frame(); L.frame(10);
  assert.equal(L.env.readout.textContent, '— fps · 0.75× · 35%');
});

test('render readout: playback or Auto-Orbit paused by an unfocused window says "waiting for focus"', () => {
  for (const start of [(L) => { L.t.state.playing = true; }, (L) => { L.t.controls.autoRotate = true; }]) {
    const L = loadLoop();
    start(L);
    L.t.requestRender(); L.frame(); L.frame();
    L.fire('window', 'blur');
    L.frame();
    assert.ok(L.idle());
    assert.equal(L.env.readout.textContent, 'waiting for focus · 1.00× · 35%');
    L.t.requestRender(); L.frame();                   // a data frame meanwhile does not change that
    assert.equal(L.env.readout.textContent, 'waiting for focus · 1.00× · 35%');
    L.fire('window', 'focus');
    L.frame(); L.frame();
    assert.match(L.env.readout.textContent, /^— fps/);
    // with a frame rate they keep going, so there is nothing to wait for
    L.t.setAmbientFps(12);
    L.fire('window', 'blur');
    L.frame();
    assert.match(L.env.readout.textContent, /^≤12 fps/);
  }
  // nothing running: an unfocused idle page is just idle, and a blur with no frame pending still updates the text
  const L = loadLoop();
  L.t.requestRender(); L.frame();
  L.fire('window', 'blur');
  assert.equal(L.env.readout.textContent, 'idle · 1.00× · 35%');
  // a page opened in a background window with Auto-Orbit remembered as on
  const B = loadLoop({ focused: false });
  B.t.controls.autoRotate = true;
  B.t.requestRender(); B.frame();
  assert.ok(B.idle());
  assert.equal(B.env.readout.textContent, 'waiting for focus · 1.00× · 35%');
});

test('render loop: a throw inside a frame does not freeze the page', () => {
  // the quality step throws in the frame that completes a measured second
  let L = loadLoop();
  L.t.state.playing = true;
  L.t.requestRender();
  L.env.adaptThrows = true;
  let threw = 0;
  for (let i = 0; i < 80; i++) { try { L.frame(16.7); } catch (err) { threw++; assert.match(String(err), /adaptQuality failed/); } }
  assert.equal(threw, 1);
  assert.equal(L.t.loop.inFrame, false);
  assert.equal(L.pendingRafs(), 1, 'the loop went on after the throw');
  L.env.adaptThrows = false;
  // a draw that throws while idle: the next request still gets its frame
  L = loadLoop();
  L.env.onDraw = () => { throw new Error('draw failed'); };
  L.t.requestRender();
  assert.throws(() => L.frame(), /draw failed/);
  assert.equal(L.t.loop.inFrame, false);
  L.env.onDraw = null;
  L.t.requestRender();
  assert.equal(L.pendingRafs(), 1);
  L.frame();
  assert.equal(L.env.draws.length, 2);
  assert.ok(L.idle());
});

test('safety net: typing in a text field or scrolling a panel does not draw the 3-D scene', () => {
  const L = loadLoop();
  const el = (tagName, extra = {}) => ({ tagName, isContentEditable: false, closest: () => null, ...extra });
  const canvas = el('CANVAS', { closest: (sel) => (sel === '#canvas-wrap' ? {} : null) });
  const quiet = [
    ['keydown', el('TEXTAREA')], ['input', el('TEXTAREA')], ['click', el('TEXTAREA')],
    ['keydown', el('INPUT', { type: 'text' })], ['input', el('INPUT', { type: 'search' })], ['keydown', el('INPUT', {})],
    ['keydown', el('DIV', { isContentEditable: true })],
    ['wheel', el('DIV')], ['wheel', el('ASIDE', { closest: (sel) => (sel === '.dock-body' ? {} : null) })],
  ];
  for (const [type, target] of quiet) {
    assert.equal(L.t.sceneInputEvent({ type, target }), false, `${type} on ${target.tagName}`);
    L.fire('document', type, { type, target });
    assert.ok(L.idle(), `${type} on ${target.tagName} must not ask for a frame`);
    assert.equal(L.t.loop.attendUntil, 0);
  }
  const loud = [
    ['wheel', canvas], ['pointerdown', canvas], ['click', el('BUTTON')], ['keydown', el('BODY')], ['keydown', el('BUTTON')],
    ['input', el('INPUT', { type: 'range' })], ['change', el('INPUT', { type: 'checkbox' })], ['change', el('SELECT')],
    ['pointerdown', el('DIV')],
  ];
  for (const [type, target] of loud) {
    assert.equal(L.t.sceneInputEvent({ type, target }), true, `${type} on ${target.tagName}`);
    L.fire('document', type, { type, target });
    assert.equal(L.pendingRafs(), 1, `${type} on ${target.tagName} asks for a frame`);
    L.frame();
    assert.ok(L.idle());
  }
  // the canvas's own pointermove calls it with no event; an event without a usable target counts
  assert.equal(L.t.sceneInputEvent(undefined), true);
  assert.equal(L.t.sceneInputEvent({ type: 'click', target: null }), true);
  // the prompt box asks for its own frames when it changes the scene (its handlers go through these)
  const dir = path.dirname(INDEX);
  const pm = fs.readFileSync(path.join(dir, 'prompt_mode.js'), 'utf8');
  assert.match(pm, /const requestRender = \(\) => \{ if \(host\.requestRender\) host\.requestRender\(\); \};/);
});

// =========================================================================
// Top bar fit: the states (pure), and fitTopbar() with the More menu and the stats pop-up, cut out of the inline
// module and run against stub elements whose widths follow the page's fit classes. The stub context has no
// requestAnimationFrame, no timers and no requestRender: a header change that asked for one would throw.
// =========================================================================
test('top bar fit states: every level keeps what the levels before it did', () => {
  assert.equal(P.TOPBAR_FIT_MAX, 10);
  assert.deepEqual(plain(P.topbarFitState(0)), { level: 0, tight: false, more: false, icons: false, short: false, brief: false, drop: 0, squeeze: false });
  const order = ['tight', 'more', 'icons', 'short', 'brief'];
  let prev = P.topbarFitState(0);
  for (let n = 1; n <= P.TOPBAR_FIT_MAX; n++) {
    const st = P.topbarFitState(n);
    assert.equal(st.level, n);
    for (const k of [...order, 'squeeze']) assert.ok(st[k] || !prev[k], `level ${n} dropped ${k}`);
    assert.ok(st.drop >= prev.drop && st.drop <= 4);
    order.forEach((k, i) => assert.equal(st[k], n >= i + 1, `level ${n}: ${k}`));
    assert.notDeepEqual(plain(st), plain(prev), `level ${n} changes nothing`);
    prev = st;
  }
  // buttons give way before any stat does: values are shortened at 4, the first pill leaves the bar at 6
  assert.deepEqual([4, 5, 6, 9, 10].map((n) => P.topbarFitState(n).drop), [0, 0, 1, 4, 4]);
  assert.equal(P.topbarFitState(9).squeeze, false);
  assert.equal(P.topbarFitState(10).squeeze, true);
  // the "Compact header" toggle: tight, More menu and icons, with every stat still in full
  assert.deepEqual(plain(P.topbarFitState(P.TOPBAR_COMPACT_LEVEL)), { level: 3, tight: true, more: true, icons: true, short: false, brief: false, drop: 0, squeeze: false });
  for (const bad of [undefined, null, NaN, 'x', -3]) assert.equal(P.topbarFitState(bad).level, 0);
  assert.equal(P.topbarFitState(99).level, P.TOPBAR_FIT_MAX);
});

test('splitBtnLabel: icon and label of a button text, and the text is unchanged when they are put together', () => {
  for (const [text, icon] of [['▶ Prompt', '▶'], ['✕ Exit prompt', '✕'], ['◔ Training signals', '◔'], ['◈ Architecture', '◈'],
    ['🧠 Brain ↔ Model', '🧠'], ['⚡ Sync Wave', '⚡'], ['↻ Rescan', '↻'], ['⋯ More', '⋯']]) {
    const s = P.splitBtnLabel(text);
    assert.ok(s, text);
    assert.equal(s.icon, icon);
    assert.equal(s.icon + s.label, text);
    assert.match(s.label, /^\s\S/);
  }
  for (const text of ['HUD', 'Scanning...', 'Show HUD (H)', 'Exit prompt', '', '▶', '▶ ', 'A b', '12 items', null, undefined, 3]) {
    assert.equal(P.splitBtnLabel(text), null, String(text));
  }
});

test('HUD strings: the compact form of the last pill drops its secondary part, and only that', () => {
  const l = P.hudStrings(LOCAL), c = P.hudStrings(CLOUD);
  assert.equal(l.b.text, '4% · 35°C · 2.6G');
  assert.equal(l.b.compact, '4% · 2.6G');
  assert.ok(l.b.title.includes('35°C'), 'the temperature stays in the long form');
  assert.equal(c.b.text, 'B2 +0.358B · s1174');
  assert.equal(c.b.compact, 'B2 · s1174');
  assert.ok(c.b.title.includes('+0.358B cloud tokens'));
  for (const h of [l, c]) {
    assert.ok(h.b.compact.length < h.b.text.length);
    for (const part of [h.tokens, h.speed, h.loss, h.a]) assert.equal(part.compact, undefined, 'the stats that come first are never shortened');
  }
  for (const d of [{}, { mode: 'hf_cloud', cloud_relay: { active: true } }]) assert.equal(P.hudStrings(d).b.compact, P.DASH);
  // one missing reading stays a dash in the compact form too
  assert.equal(P.hudStrings({ main_gpu: { temp_c: 61 } }).b.compact, `${P.DASH} · ${P.DASH}`);
});

// fitTopbar(), the More menu and the stats pop-up of the page, on stub elements. The stub bar is as wide as
// opts.width; what it needs follows the fit classes the code sets, the way the page's CSS does.
function loadTopbar(opts = {}) {
  const m = moduleBlock().replace(/\r\n/g, '\n');
  const a = m.indexOf('function setPill(valId, part, lblId) {'), b = m.indexOf('function renderPulseButton() {');
  assert.ok(a >= 0 && b > a, 'the module no longer has setPill ... renderPulseButton');
  const env = { width: opts.width ?? 2560, els: {}, docListeners: {}, winListeners: {}, observers: [], store: { 'orrery.neuralMap.compactHeader': opts.stored ?? null }, measured: 0,
    timers: new Map(), nextTimer: 1 };
  let ctx = null;
  const stubEl = (tagName = 'DIV', id = '') => {
    const el = { tagName, id, textContent: '', className: '', title: '', hidden: false, attrs: {}, dataset: {}, classes: new Set(), kids: [], listeners: {}, onclick: null, onchange: null, checked: false, parent: null };
    el.classList = { toggle(c, on) { if (on === undefined) on = !el.classes.has(c); if (on) el.classes.add(c); else el.classes.delete(c); return on; },
      add: (c) => el.classes.add(c), contains: (c) => el.classes.has(c) };
    el.setAttribute = (k, v) => { el.attrs[k] = String(v); };
    el.getAttribute = (k) => (k in el.attrs ? el.attrs[k] : null);
    el.removeAttribute = (k) => { delete el.attrs[k]; if (k === 'tabindex') delete el.tabIndex; };
    el.addEventListener = (type, fn) => { (el.listeners[type] ||= []).push(fn); };
    el.fire = (type, ev = {}) => { for (const fn of el.listeners[type] || []) fn({ target: el, ...ev }); };
    el.focus = () => { const was = ctx.document.activeElement; if (was === el) return; ctx.document.activeElement = el; if (was && was.fire) was.fire('blur'); el.fire('focus'); };
    el.contains = (o) => { for (let p = o; p; p = p.parent) if (p === el) return true; return false; };
    el.closest = (sel) => (sel === 'button' && el.tagName === 'BUTTON' ? el : null);
    el.replaceChildren = (...kids) => { el.kids = kids; for (const k of kids) k.parent = el; };
    Object.defineProperty(el, 'children', { get: () => el.kids });
    Object.defineProperty(el, 'firstElementChild', { get: () => el.kids[0] || null });
    return el;
  };
  const byId = (id) => (env.els[id] ||= stubEl(id.startsWith('btn-') || id === 'pm-open' ? 'BUTTON' : 'DIV', id));
  const add = (parent, ...kids) => { for (const k of kids) { parent.kids.push(k); k.parent = parent; } return parent; };
  const topbar = byId('topbar'), strip = byId('metrics-strip'), actions = stubEl('DIV'), wrap = byId('more-wrap'), menu = byId('more-menu');
  const more = byId('btn-more');
  add(more, Object.assign(stubEl('SPAN'), { textContent: '⋯' }), Object.assign(stubEl('SPAN'), { textContent: ' More' }));
  // the buttons the page has at this point: two added by prompt_mode.js / overlays.mjs, two of its own, the menu
  const mains = [['pm-open', '▶ Prompt'], ['btn-signals', '◔ Training signals'], ['btn-arch', '◈ Architecture'], ['btn-brain', '🧠 Brain ↔ Model']].map(([id, text]) => Object.assign(byId(id), { textContent: text }));
  const items = [['btn-sync-wave', '⚡ Sync Wave'], ['btn-rescan', '↻ Rescan'], ['btn-hud', 'HUD']].map(([id, text]) => Object.assign(byId(id), { textContent: text }));
  add(menu, ...items); add(wrap, more, menu); add(actions, ...mains, wrap); add(topbar, strip, actions, byId('stat-pop'));
  byId('stat-pop').hidden = true;
  add(byId('stat-pop'), byId('stat-pop-box'));
  const mainText = (bt) => (bt.kids.length ? bt.kids.map((k) => k.textContent).join('') : bt.textContent);
  Object.defineProperty(actions, 'textContent', { get: () => [...mains.map(mainText), '⋯ More', ...items.map((i) => i.textContent)].join(' ') });
  const PRIO = { 'm-tokens': 3, 'm-speed': 1, 'm-loss': 2, 'm-diloco': 4, 'm-gpu': 5 };
  const shown = (id) => PRIO[id] <= 5 - Number(topbar.dataset.drop || 0);
  for (const id of Object.keys(PRIO)) {
    const v = byId(id); v.className = 'm-val'; v.textContent = '—';
    v.previousElementSibling = Object.assign(stubEl('SPAN'), { textContent: `label of ${id}` });
    Object.defineProperty(v, 'offsetParent', { get: () => (shown(id) ? strip : null) });
    add(strip, v);
  }
  add(strip, Object.assign(byId('btn-stats'), { textContent: '▾' }));       // as in the page's markup
  // what the bar needs, from the classes fitTopbar() set (the same dependencies as the page's CSS)
  const has = (c) => topbar.classes.has(c);
  env.need = () => {
    const brand = has('fit-brief') ? 110 : (has('fit-tight') ? 260 : 420);
    let pills = has('fit-short') ? 36 : 0;
    for (const id of Object.keys(PRIO)) if (shown(id)) pills += byId(id).textContent.length * 7.5 + (has('fit-tight') ? 13 : 17) + 40;
    let acts = has('fit-more') ? (has('fit-icons') ? 34 : 62) : 250;
    for (const bt of mains) acts += has('fit-icons') && bt.classes.has('b-split') && bt.kids.length ? 34 : mainText(bt).length * 6.4 + 22;
    return Math.round(brand + pills + acts + 60);
  };
  Object.defineProperty(topbar, 'clientWidth', { get: () => env.width });
  // the last resort always "fits": there the title gives way
  Object.defineProperty(topbar, 'scrollWidth', { get: () => { env.measured++; return has('fit-squeeze') ? env.width : Math.max(env.width, env.need()); } });
  strip.clientWidth = 100; strip.scrollWidth = 100;
  topbar.querySelector = (sel) => (sel === '.top-actions' ? actions : null);
  ctx = {
    env, TOPBAR_FIT_MAX: P.TOPBAR_FIT_MAX, TOPBAR_COMPACT_LEVEL: P.TOPBAR_COMPACT_LEVEL, topbarFitState: P.topbarFitState, splitBtnLabel: P.splitBtnLabel,
    document: { activeElement: null, getElementById: byId, createElement: (tag) => stubEl(tag.toUpperCase()),
      addEventListener: (type, fn) => { (env.docListeners[type] ||= []).push(fn); } },
    window: { localStorage: { getItem: (k) => env.store[k] ?? null, setItem: (k, v) => { env.store[k] = String(v); } },
      addEventListener: (type, fn, cap) => { (env.winListeners[type] ||= []).push({ fn, cap }); } },
    setTimeout: (fn, ms) => { const id = env.nextTimer++; env.timers.set(id, { fn, ms }); return id; },
    clearTimeout: (id) => { env.timers.delete(id); },
    ResizeObserver: opts.noObserver ? undefined : function ResizeObserver(fn) { const o = { fn, targets: [], observe(t) { o.targets.push(t); } }; env.observers.push(o); return o; },
  };
  vm.runInNewContext(`const topbarEl = document.getElementById('topbar');\n${m.slice(a, b)}\n;globalThis.__t = { fit, fitTopbar, setPill, setMoreOpen, moreIsOpen, setStatPop, statPopIsOpen, renderStatPop, pillParts };`, ctx, { filename: 'orrery-map-topbar.js' });
  const api = {
    t: ctx.__t, env, doc: ctx.document, topbar, strip, actions, wrap, menu, more, mains, items, byId,
    resize(w) { env.width = w; for (const o of env.observers) o.fn([]); },
    live(d) {            // what applyLive() does with one poll
      const hs = P.hudStrings(d);
      ctx.__t.setPill('m-tokens', hs.tokens); ctx.__t.setPill('m-speed', hs.speed); ctx.__t.setPill('m-loss', hs.loss);
      ctx.__t.setPill('m-diloco', hs.a); ctx.__t.setPill('m-gpu', hs.b);
      ctx.__t.fitTopbar();
      if (ctx.__t.statPopIsOpen()) ctx.__t.renderStatPop();
      return hs;
    },
    // a key press: the window's capture listeners first, then the listeners of the More wrap
    key(target, k, extra = {}) {
      const ev = { key: k, target, prevented: false, stopped: false, preventDefault() { ev.prevented = true; }, stopPropagation() { ev.stopped = true; }, stopImmediatePropagation() { ev.stopped = true; }, ...extra };
      for (const l of env.winListeners.keydown || []) if (l.cap === true && !ev.stopped) l.fn(ev);
      if (!ev.stopped && wrap.contains(target)) for (const fn of wrap.listeners.keydown || []) fn(ev);
      return ev;
    },
    // a click: the button's own handler, then the listeners of its ancestors
    click(bt) { if (bt.onclick) bt.onclick({ target: bt }); for (let p = bt.parent; p; p = p.parent) for (const fn of p.listeners.click || []) fn({ target: bt }); },
    press(target) { for (const fn of env.docListeners.pointerdown || []) fn({ target }); },
    // let every pending timer fire; returns their delays
    runTimers() { const due = [...env.timers.values()]; env.timers.clear(); for (const tm of due) tm.fn(); return due.map((tm) => tm.ms); },
    level: () => ctx.__t.fit.state.level,
    fits: () => env.need() <= env.width,
  };
  return api;
}

test('top bar fit: a wide bar is untouched, a narrower one steps down until it fits, and it comes back', () => {
  const T = loadTopbar({ width: 2560 });
  assert.equal(T.env.observers.length, 1, 'one ResizeObserver');
  assert.deepEqual(T.env.observers[0].targets, [T.topbar, T.actions], 'it watches the bar and its button row');
  T.resize(2560);
  const hs = T.live(LOCAL);
  assert.equal(T.level(), 0);
  assert.equal(T.topbar.classes.size, 0, 'no fit class on a wide bar');
  assert.equal(T.menu.getAttribute('role'), null, 'in the wide bar the three actions are plain buttons');
  let last = 0;
  const seen = new Set();
  for (let w = 2560; w >= 300; w -= 10) {
    T.resize(w);
    const st = T.t.fit.state;
    assert.ok(st.level >= last, `a narrower bar got a milder state at ${w}`);
    assert.ok(T.fits() || st.level === P.TOPBAR_FIT_MAX, `${w}px: level ${st.level} still overflows by ${T.env.need() - w}`);
    assert.deepEqual([...T.topbar.classes].sort(), ['tight', 'more', 'icons', 'short', 'brief', 'squeeze'].filter((k) => st[k]).map((k) => `fit-${k}`).sort());
    assert.equal(T.topbar.dataset.drop, st.drop ? String(st.drop) : undefined);
    // pills show the compact string exactly while the state says so
    assert.equal(T.byId('m-gpu').textContent, st.short ? hs.b.compact : hs.b.text, `${w}px`);
    assert.equal(T.byId('m-tokens').textContent, hs.tokens.text);
    assert.equal(T.byId('btn-stats').textContent, st.drop ? `+${st.drop} ▾` : '▾');
    // More menu semantics follow the state
    assert.equal(T.menu.getAttribute('role'), st.more ? 'menu' : null);
    for (const it of T.items) { assert.equal(it.getAttribute('role'), st.more ? 'menuitem' : null); assert.equal(it.tabIndex, st.more ? -1 : undefined); }
    // icon-only: the buttons other scripts added are split too
    if (st.icons) for (const bt of T.mains) { assert.ok(bt.classes.has('b-split'), bt.id); assert.deepEqual(bt.kids.map((k) => k.className), ['b-ico', 'b-lbl']); }
    seen.add(st.level);
    last = st.level;
  }
  assert.deepEqual([...seen].sort((x, y) => x - y), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 'every state is reachable by width alone');
  assert.equal(T.actions.textContent, '▶ Prompt ◔ Training signals ◈ Architecture 🧠 Brain ↔ Model ⋯ More ⚡ Sync Wave ↻ Rescan HUD', 'splitting a label leaves its text as it was');
  T.resize(2560);
  assert.equal(T.level(), 0, 'the fit is not sticky');
  assert.equal(T.topbar.classes.size, 0);
  assert.equal(T.topbar.dataset.drop, undefined);
  assert.equal(T.byId('m-gpu').textContent, hs.b.text);
  assert.equal(T.menu.getAttribute('role'), null);
  assert.ok(T.items.every((it) => it.getAttribute('role') === null && it.tabIndex === undefined));
});

test('top bar fit: a poll re-fits only when a string changed length, and a button another script rewrites is split again', () => {
  const T = loadTopbar({ width: 1500 });
  T.resize(1500);
  T.live(LOCAL);
  assert.ok(T.fits());
  // the same strings again, and a new step of the same length: one measurement each, no class touched
  const touched = [];
  const toggle = T.topbar.classList.toggle;
  T.topbar.classList.toggle = (c, on) => { touched.push(c); return toggle(c, on); };
  T.env.measured = 0;
  T.live(LOCAL);
  T.live({ ...LOCAL, step: LOCAL.step + 1 });
  assert.equal(touched.length, 0, 'no class was touched');
  assert.equal(T.env.measured, 2, 'each poll measures the bar once');
  // a longer string on a bar with no slack: fitted again, one step further, and taken back afterwards
  let w = 1500;
  while (T.fits() && T.level() === 0 && w > 400) { w -= 10; T.resize(w); }
  const base = T.level();
  assert.ok(base > 0 && base < P.TOPBAR_FIT_MAX);
  while (T.level() === base) { w -= 2; T.resize(w); }         // the narrowest width of that state
  w += 2; T.resize(w);
  assert.equal(T.level(), base);
  T.live({ ...LOCAL, active_run_peer_lost: 12 });
  assert.ok(T.fits());
  assert.ok(T.level() > base, 'ten more characters on a bar with no slack need a further step');
  T.live(LOCAL);
  assert.equal(T.level(), base, 'and the step is taken back when the string is short again');
  // icon-only, then prompt_mode.js writes a new text into its button: the observer fires (the row changed width)
  while (!T.t.fit.state.icons) { w -= 10; T.resize(w); }
  const pm = T.byId('pm-open');
  assert.deepEqual(pm.kids.map((k) => k.textContent), ['▶', ' Prompt']);
  pm.kids = []; pm.textContent = '✕ Exit prompt';
  T.resize(w);
  assert.deepEqual(pm.kids.map((k) => k.textContent), ['✕', ' Exit prompt']);
  assert.ok(T.fits() || T.level() === P.TOPBAR_FIT_MAX);
});

test('top bar fit: the Compact header choice starts at the compact state, is stored and read back', () => {
  const T = loadTopbar({ width: 2560 });
  const chk = T.byId('chk-compact');
  assert.equal(chk.checked, false);
  T.resize(2560);
  assert.equal(T.level(), 0);
  chk.checked = true; chk.onchange({ target: chk });
  assert.equal(T.level(), P.TOPBAR_COMPACT_LEVEL);
  assert.deepEqual([...T.topbar.classes].sort(), ['fit-icons', 'fit-more', 'fit-tight']);
  assert.equal(T.env.store['orrery.neuralMap.compactHeader'], 'on');
  T.resize(700);
  assert.ok(T.level() > P.TOPBAR_COMPACT_LEVEL, 'a narrow window still goes further');
  T.resize(2560);
  assert.equal(T.level(), P.TOPBAR_COMPACT_LEVEL, 'and never comes back below the compact state');
  chk.checked = false; chk.onchange({ target: chk });
  assert.equal(T.level(), 0);
  assert.equal(T.env.store['orrery.neuralMap.compactHeader'], 'off');
  const again = loadTopbar({ width: 2560, stored: 'on' });
  assert.equal(again.byId('chk-compact').checked, true);
  again.resize(2560);
  assert.equal(again.level(), P.TOPBAR_COMPACT_LEVEL);
  // without ResizeObserver the page falls back to the window's resize event, and fits once at load
  const old = loadTopbar({ width: 1200, noObserver: true });
  assert.equal(old.env.observers.length, 0);
  assert.equal((old.env.winListeners.resize || []).length, 1);
  assert.ok(old.level() > 0);
});

test('More menu: keyboard, Esc, focus and roles', () => {
  const T = loadTopbar({ width: 1300 });
  T.resize(1300);
  T.live(LOCAL);
  assert.ok(T.t.fit.state.more, 'this width has the menu');
  const [pulse, rescan, hud] = T.items;
  const active = () => T.doc.activeElement;
  const expanded = () => T.more.getAttribute('aria-expanded');
  // click (Enter and Space are a click on a button): open, first item focused
  T.more.focus();
  T.click(T.more);
  assert.ok(T.t.moreIsOpen()); assert.equal(expanded(), 'true'); assert.equal(active(), pulse);
  assert.ok(T.menu.classes.has('open') && T.more.classes.has('active'));
  // arrows wrap, Home and End jump; the keys are consumed
  let ev = T.key(active(), 'ArrowDown'); assert.equal(active(), rescan); assert.ok(ev.prevented && ev.stopped);
  T.key(active(), 'ArrowDown'); assert.equal(active(), hud);
  T.key(active(), 'ArrowDown'); assert.equal(active(), pulse);
  T.key(active(), 'ArrowUp'); assert.equal(active(), hud);
  T.key(active(), 'Home'); assert.equal(active(), pulse);
  T.key(active(), 'End'); assert.equal(active(), hud);
  // other keys are left alone (the page's shortcuts and the button's own Enter / Space)
  for (const k of ['Enter', ' ', 'a', 'ArrowLeft']) { ev = T.key(active(), k); assert.ok(!ev.prevented && !ev.stopped, k); assert.ok(T.t.moreIsOpen()); }
  ev = T.key(active(), 'ArrowDown', { ctrlKey: true }); assert.ok(!ev.prevented); assert.equal(active(), hud);
  // Esc: closed, focus back on the button, and the page's own Esc handler does not see the key
  ev = T.key(active(), 'Escape');
  assert.ok(!T.t.moreIsOpen()); assert.equal(expanded(), 'false'); assert.equal(active(), T.more); assert.ok(ev.prevented && ev.stopped);
  // with nothing open, Esc is not touched
  ev = T.key(active(), 'Escape'); assert.ok(!ev.prevented && !ev.stopped);
  // ArrowDown / ArrowUp on the button open on the first / last item
  T.key(T.more, 'ArrowDown'); assert.ok(T.t.moreIsOpen()); assert.equal(active(), pulse);
  T.key(active(), 'Escape');
  T.key(T.more, 'ArrowUp'); assert.ok(T.t.moreIsOpen()); assert.equal(active(), hud);
  // Home / End on the closed button are not the menu's
  T.key(active(), 'Escape');
  ev = T.key(T.more, 'End'); assert.ok(!ev.prevented && !T.t.moreIsOpen());
  // Tab closes without moving the focus itself: the browser moves it
  T.click(T.more);
  ev = T.key(active(), 'Tab'); assert.ok(!T.t.moreIsOpen() && !ev.prevented); assert.equal(active(), pulse);
  // activating an item: its own handler runs first, then the menu closes and the button has the focus
  const ran = [];
  rescan.onclick = () => { ran.push(T.t.moreIsOpen()); };
  T.click(T.more); T.key(active(), 'ArrowDown');
  T.click(rescan);
  assert.deepEqual(ran, [true]); assert.ok(!T.t.moreIsOpen()); assert.equal(active(), T.more);
  // focus leaving the wrap, or a pointer press elsewhere, closes it; inside, it stays
  T.click(T.more);
  T.wrap.fire('focusout', { relatedTarget: rescan }); assert.ok(T.t.moreIsOpen());
  T.wrap.fire('focusout', { relatedTarget: T.byId('btn-arch') }); assert.ok(!T.t.moreIsOpen());
  T.click(T.more);
  T.press(hud); assert.ok(T.t.moreIsOpen());
  T.press(T.byId('btn-arch')); assert.ok(!T.t.moreIsOpen());
  // the bar gets wide while the menu is open: no menu any more, nothing left open
  T.click(T.more); assert.ok(T.t.moreIsOpen());
  T.resize(2560);
  assert.ok(!T.t.moreIsOpen()); assert.equal(expanded(), 'false'); assert.equal(T.menu.getAttribute('role'), null);
  T.click(T.more); assert.ok(!T.t.moreIsOpen(), 'the wide bar has no menu to open');
  T.key(T.more, 'ArrowDown'); assert.ok(!T.t.moreIsOpen());
});

test('stats pop-up: every stat in full, opened by focus, hover or click, closed by Esc, blur or leaving the bar', () => {
  const T = loadTopbar({ width: 760 });
  T.resize(760);
  const hs = T.live({ ...LOCAL, main_gpu: { ...LOCAL.main_gpu, name: '<img src=x onerror=1>' } });
  const st = T.t.fit.state;
  assert.ok(st.short && st.drop >= 1, `760px drops a pill (level ${st.level})`);
  const btn = T.byId('btn-stats'), pop = T.byId('stat-pop'), box = T.byId('stat-pop-box');
  assert.match(btn.getAttribute('aria-label'), new RegExp(`^Show all telemetry: ${st.drop} stats? (is|are) not in the bar$`));
  assert.equal(pop.hidden, true);
  btn.focus();
  assert.equal(pop.hidden, false); assert.equal(btn.getAttribute('aria-expanded'), 'true');
  // five stats: label, the unshortened value, the long form
  const rows = box.kids;
  assert.equal(rows.length, 15);
  const parts = [hs.tokens, hs.speed, hs.loss, hs.a, hs.b];
  ['m-tokens', 'm-speed', 'm-loss', 'm-diloco', 'm-gpu'].forEach((id, i) => {
    const [lbl, val, full] = rows.slice(i * 3, i * 3 + 3);
    assert.equal(lbl.textContent, `label of ${id}`);
    assert.equal(val.textContent, parts[i].text, 'the value in full, never the compact one');
    assert.equal(full.textContent, parts[i].title);
    assert.equal(lbl.classes.has('sp-off'), T.byId(id).offsetParent === null, `${id}: marked exactly when it is not in the bar`);
    assert.equal(val.className, 'm-val sp-val');
  });
  assert.equal(rows.filter((r) => r.classes.has('sp-off')).length, st.drop);
  assert.ok(rows[14].textContent.startsWith('<img src=x onerror=1>'), 'hostile text is written as text');
  const m = moduleBlock();
  assert.doesNotMatch(m.slice(m.indexOf('function renderStatPop() {'), m.indexOf('function setStatPop(open, pinned) {')), /innerHTML/);
  // a poll while it is open rewrites it
  T.live({ ...LOCAL, step: 99 });
  assert.equal(box.kids[4].textContent, 's99 · 12.7k/s');
  // Esc closes it and is consumed; blur closes it; the pointer leaving the bar closes it unless the button has the focus
  const ev = T.key(btn, 'Escape');
  assert.equal(pop.hidden, true); assert.equal(btn.getAttribute('aria-expanded'), 'false'); assert.ok(ev.stopped);
  T.click(btn); assert.equal(pop.hidden, false);
  T.topbar.fire('mouseleave'); assert.equal(pop.hidden, false, 'focused: it stays');
  // a click toggles: the second one closes it, the third opens it again
  T.click(btn); assert.equal(pop.hidden, true, 'a click on the open (pinned) pop-up closes it'); assert.equal(btn.getAttribute('aria-expanded'), 'false');
  T.click(btn); assert.equal(pop.hidden, false);
  T.byId('btn-arch').focus(); assert.equal(pop.hidden, true, 'blur closes it');
  btn.fire('mouseenter'); assert.equal(pop.hidden, false);
  T.topbar.fire('mouseleave'); assert.equal(pop.hidden, true);
  // a hover is a preview: it closes once the pointer has left the button and the pop-up, not the whole bar
  btn.fire('mouseenter');
  btn.fire('mouseleave', { relatedTarget: T.topbar });
  assert.equal(pop.hidden, false, 'not at once: the pointer may be on its way to the pop-up');
  pop.fire('mouseenter');
  assert.deepEqual(T.runTimers(), [], 'reaching the pop-up cancels the close');
  assert.equal(pop.hidden, false);
  pop.fire('mouseleave', { relatedTarget: box });
  assert.equal(T.env.timers.size, 0, 'moving inside the pop-up is not leaving it');
  pop.fire('mouseleave', { relatedTarget: T.byId('btn-arch') });
  assert.equal(pop.hidden, false);
  assert.deepEqual(T.runTimers(), [250]);
  assert.equal(pop.hidden, true, 'the pointer left both: closed, though it is still inside the bar');
  // back on the button before the time is up: it stays
  btn.fire('mouseenter'); btn.fire('mouseleave', { relatedTarget: T.strip }); btn.fire('mouseenter');
  assert.deepEqual(T.runTimers(), []); assert.equal(pop.hidden, false);
  // a click pins a preview: leaving does not close it, a second click does
  T.click(btn);
  btn.fire('mouseleave', { relatedTarget: T.topbar }); T.runTimers(); T.topbar.fire('mouseleave');
  assert.equal(pop.hidden, false, 'pinned by the click');
  T.click(btn); assert.equal(pop.hidden, true);
  // Esc: a pinned or focused pop-up takes the key; one the pointer opened in passing closes and lets it through
  T.click(btn);
  { const e = T.key(T.byId('btn-arch'), 'Escape'); assert.equal(pop.hidden, true); assert.ok(e.stopped && e.prevented, 'pinned: Esc belongs to the pop-up'); }
  btn.fire('mouseenter'); assert.equal(pop.hidden, false);
  { const e = T.key(T.byId('btn-arch'), 'Escape'); assert.equal(pop.hidden, true); assert.ok(!e.stopped && !e.prevented, 'hovered open: closed, and the page still gets its Esc'); }
  // a keyboard user: focus opens it, Enter (a click) pins, Enter again closes, and it does not reopen by itself
  btn.focus(); assert.equal(pop.hidden, false);
  T.click(btn); assert.equal(pop.hidden, false);
  T.click(btn); assert.equal(pop.hidden, true);
  T.byId('btn-arch').focus();
  btn.fire('mouseenter');
  T.press(box); assert.equal(pop.hidden, false, 'a press on the pop-up keeps it');
  T.press(T.byId('btn-arch')); assert.equal(pop.hidden, true);
  // a wide bar has no pop-up
  btn.fire('mouseenter'); assert.equal(pop.hidden, false);
  T.resize(2560);
  assert.equal(pop.hidden, true);
  T.t.setStatPop(true); assert.equal(pop.hidden, true);
});

test('top bar markup, styles and wiring: nothing clips, nothing polls, nothing draws', () => {
  const m = moduleBlock().replace(/\r\n/g, '\n');
  const page = html.replace(/\r\n/g, '\n');
  const css = page.slice(page.indexOf('<style>'), page.indexOf('</style>')).replace(/\/\*[\s\S]*?\*\//g, '');
  const bar = page.slice(page.indexOf('<header id="topbar"'), page.indexOf('</header>'));
  // the less-used actions sit in the menu container, in this order, behind a real menu button
  assert.match(bar, /<div class="more-wrap" id="more-wrap">\s*<button class="btn b-split" id="btn-more" title="[^"]+" aria-haspopup="menu" aria-expanded="false" aria-controls="more-menu"><span class="b-ico">⋯<\/span><span class="b-lbl"> More<\/span><\/button>\s*<div class="more-menu" id="more-menu">\s*<button class="btn gold-btn" id="btn-sync-wave"[^>]*>[^<]+<\/button>\s*<button class="btn" id="btn-rescan"[^>]*>[^<]+<\/button>\s*<button class="btn" id="btn-hud" onclick="toggleHUD\(\)"[^>]*>HUD<\/button>\s*<\/div>\s*<\/div>/);
  for (const id of ['btn-arch', 'btn-brain', 'btn-more', 'btn-sync-wave', 'btn-rescan', 'btn-hud']) {
    assert.match(bar, new RegExp(`<button [^>]*id="${id}"[^>]* title="[^"]{8,}"`), `${id} has a tooltip`);
  }
  // priorities: step, loss and committed are the last to leave the bar, the GPU the first
  assert.deepEqual([...bar.matchAll(/<div class="metric-pill" data-prio="(\d)"><span class="m-label"[^>]*>[^<]*<\/span><span class="m-val[^"]*" id="([^"]+)">/g)].map((x) => `${x[2]}:${x[1]}`),
    ['m-tokens:3', 'm-speed:1', 'm-loss:2', 'm-diloco:4', 'm-gpu:5']);
  assert.match(bar, /<button class="btn" id="btn-stats" aria-expanded="false" aria-controls="stat-pop" aria-label="[^"]+">▾<\/button>\s*<\/div>\s*<div class="stat-pop" id="stat-pop" role="group" aria-label="[^"]+" hidden><div class="stat-pop-box" id="stat-pop-box"><\/div><\/div>/);
  assert.match(bar, /<div class="brand-title">Neural<span class="brand-tail"> Cathedral<\/span><\/div>/);
  assert.match(bar, /<svg class="nc-logo"[^>]+aria-hidden="true">/);
  assert.match(bar, /<nav id="nc-modes" aria-label="Viewer modes">/);
  assert.match(bar, /id="nc-explore" aria-current="page"/);
  assert.match(bar, /id="nc-compare" aria-expanded="false" title="[^"]+" disabled/);
  assert.match(bar, /id="btn-arch" aria-label="Orrery 1B architecture"/);
  // every state has its rule, and each hidden thing has somewhere to go
  for (const rule of [
    /#topbar\.fit-tight #arch-sub \{ display: none; \}/, /#topbar\.fit-more #btn-more \{ display: inline-flex; \}/,
    /#topbar\.fit-more \.more-menu \{\s*display: none; position: absolute;/, /#topbar\.fit-more \.more-menu\.open \{ display: flex; \}/,
    /#topbar\.fit-icons \.b-split \.b-lbl \{\s*position: absolute; width: 1px; height: 1px; overflow: hidden;/,
    /#topbar\.fit-short #btn-stats \{ display: inline-flex;/, /#topbar\.fit-brief \.brand-tail \{ display: none; \}/,
    /#topbar\[data-drop\] \.metric-pill\[data-prio="5"\],\s*#topbar:is\(\[data-drop="2"\], \[data-drop="3"\], \[data-drop="4"\]\) \.metric-pill\[data-prio="4"\],\s*#topbar:is\(\[data-drop="3"\], \[data-drop="4"\]\) \.metric-pill\[data-prio="3"\],\s*#topbar\[data-drop="4"\] \.metric-pill\[data-prio="2"\] \{ display: none; \}/,
    /#btn-more, #btn-stats \{ display: none; \}/, /\.stat-pop\[hidden\] \{ display: none; \}/,
  ]) assert.match(css, rule);
  // the icon-only label is hidden from view only: not display:none, so it is still the button's name
  assert.doesNotMatch(css, /\.b-lbl \{[^}]*display: none/);
  // pills never shrink, no width breakpoint hides one, and text is cut with an ellipsis in the last state only
  assert.match(css, /\.metric-pill \{[^}]*flex: 0 0 auto;/);
  assert.match(css, /\.metric-pill > span \{ white-space: nowrap; \}/);
  assert.match(css, /\.metrics-strip \{[^}]*justify-content: center; justify-content: safe center;/);
  assert.equal((css.match(/#topbar[^{}]*\{[^}]*text-overflow: ellipsis/g) || []).length, 1);
  assert.match(css, /#topbar\.fit-squeeze \.brand-title \{ overflow: hidden; text-overflow: ellipsis; \}/);
  assert.doesNotMatch(css, /@media \((?:max|min)-width[^{]*\{[^@]*\.metric-pill/);
  // wiring: one observer on the bar and its button row, a re-fit after a poll, the Compact header choice
  const fitCode = m.slice(m.indexOf('// ---- Top bar fit'), m.indexOf('function renderPulseButton() {'));
  assert.ok(fitCode.length > 2000);
  assert.match(fitCode, /const fitObserver = new ResizeObserver\(\(\) => fitTopbar\(\)\);\n {2}fitObserver\.observe\(topbarEl\);\n {2}fitObserver\.observe\(actionsEl\);/);
  const fitBare = fitCode.replace(/\/\/[^\n]*/g, '');
  assert.doesNotMatch(fitBare, /requestRender|requestAnimationFrame|setInterval|MutationObserver|innerHTML/, 'header layout is DOM only: no frame, nothing that repeats');
  // the one timer: the stats pop-up's 250 ms before a hover preview closes (one shot, DOM only, cleared by setStatPop)
  assert.deepEqual(fitBare.match(/setTimeout\([^\n]*/g), ['setTimeout(() => {']);
  assert.match(fitBare, /statPop\.leaveTimer = setTimeout\(\(\) => \{\n\s*statPop\.leaveTimer = 0;\n\s*if \(!statPop\.pinned && document\.activeElement !== statBtnEl\) setStatPop\(false\);\n\s*\}, STAT_POP_GRACE_MS\);/);
  const live = m.slice(m.indexOf('function applyLive(d) {'), m.indexOf('let pollBusy = false;'));
  assert.match(live, /renderPulseButton\(\);\n {2}fitTopbar\(\);[^\n]*\n {2}if \(statPopIsOpen\(\)\) renderStatPop\(\);/);
  assert.match(m, /if \(hidden\) \{ setMoreOpen\(false\); setStatPop\(false\); \}/, 'hiding the HUD leaves no menu or pop-up open');
  assert.match(page, /<label title="[^"]+"><input type="checkbox" id="chk-compact">Compact header<\/label>/);
  assert.match(fitCode, /const COMPACT_KEY = 'orrery\.neuralMap\.compactHeader';/);
  // the pulse button's label is still compared and written as one text (a split button reads the same)
  assert.match(m, /if \(b\.textContent !== pb\.label\) b\.textContent = pb\.label;/);
});

// =========================================================================
// Scene label layout: the labels of the 3-D scene never cover each other (storey labels, captions, the mask
// plate, prompt mode's logit-lens rows, the under-trained token count on its leader line).
// =========================================================================
test('spriteRectNdc and rectsOverlap: the screen box of a fixed-size sprite', () => {
  const tan = Math.tan((23 * Math.PI) / 180), aspect = 1700 / 960;
  // a storey label: right edge on its position, centred vertically (sprite.center = (1, 0.5))
  const r = plain(P.spriteRectNdc(0.1, -0.2, 0.046, 0.023, 1, 0.5, tan, aspect));
  const h = 0.023 / tan, w = 0.046 / (tan * aspect);
  assert.ok(Math.abs(r.x1 - 0.1) < 1e-12 && Math.abs(r.x0 - (0.1 - w)) < 1e-12);
  assert.ok(Math.abs(r.y0 - (-0.2 - h / 2)) < 1e-12 && Math.abs(r.y1 - (-0.2 + h / 2)) < 1e-12);
  // on a 960 px high view that label is 26 px high (the number placeLabels' gap is built on)
  assert.ok(Math.abs((h / 2) * 960 - 26.0) < 0.1);
  // a bottom-centre anchored label (center = (0.5, 0)) stands on its position
  const f = plain(P.spriteRectNdc(0, 0, 0.3, 0.02, 0.5, 0, tan, aspect));
  assert.ok(Math.abs(f.x0 + f.x1) < 1e-12 && f.y0 === 0 && f.y1 > 0);
  const out = {};
  assert.equal(P.spriteRectNdc(0, 0, 1, 1, 0, 0, 1, 1, out), out);
  const a = { x0: 0, y0: 0, x1: 1, y1: 1 };
  assert.equal(P.rectsOverlap(a, { x0: 0.5, y0: 0.5, x1: 2, y1: 2 }), true);
  assert.equal(P.rectsOverlap(a, { x0: 1, y0: 0, x1: 2, y1: 1 }), false, 'touching edges are not an overlap');
  assert.equal(P.rectsOverlap(a, { x0: 1.05, y0: 0, x1: 2, y1: 1 }, 0.1, 0), true, 'closer than the padding counts');
  assert.equal(P.rectsOverlap(a, { x0: 1.05, y0: 0, x1: 2, y1: 1 }, 0, 0.1), false);
  assert.equal(P.rectsOverlap(a, { x0: 0, y0: 1.05, x1: 1, y1: 2 }, 0, 0.1), true);
  assert.equal(P.rectsOverlap(a, { x0: 3, y0: 3, x1: 4, y1: 4 }, 0.1, 0.1), false);
});

test('viewBoundsNdc: the part of the view between the panels', () => {
  // 1700 x 960 with the top bar (63), the timeline (100 from the bottom), the left dock (284) and the prompt panel (400)
  const b = plain(P.viewBoundsNdc(1700, 960, 63, 100, 284, 400, 6));
  const px = [(b.x0 + 1) / 2 * 1700, (1 - b.y1) / 2 * 960, (b.x1 + 1) / 2 * 1700, (1 - b.y0) / 2 * 960].map(Math.round);
  assert.deepEqual(px, [290, 69, 1294, 854]);
  // no panels (HUD hidden): the view less the margin
  assert.deepEqual(plain(P.viewBoundsNdc(1000, 500, 0, 0, 0, 0, 0)), { x0: -1, x1: 1, y0: -1, y1: 1 });
  // panels that leave next to nothing: the whole view, so a label is still placed somewhere
  assert.deepEqual(plain(P.viewBoundsNdc(700, 500, 63, 100, 284, 400, 0)), { x0: -1, x1: 1, y0: -1, y1: 1 });
  assert.deepEqual(plain(P.viewBoundsNdc(0, 0, 1, 1, 1, 1, 0)), { x0: -1, x1: 1, y0: -1, y1: 1 });
});

test('pickFloatSpot: home when it is free, else the nearest free spot, held while it stays free', () => {
  const S = P.FLOAT_SPOTS;
  assert.deepEqual(plain(S[0]), [0, 0], 'the first spot is home');
  assert.equal(new Set(S.map((s) => s.join(','))).size, S.length, 'no spot twice');
  const cost = (s) => Math.hypot(s[0] * 12, s[1]);
  for (let i = 1; i < S.length; i++) assert.ok(cost(S[i]) >= cost(S[i - 1]) - 1e-9, 'nearest first');
  assert.ok(S.length >= 100 && S.length <= 400, 'enough spots to find a strip, few enough to test every frame');
  const w = 0.3, h = 0.05, home = { x: 0, y: 0 }, bounds = { x0: -1, y0: -1, x1: 1, y1: 1 };
  const rectAt = (i) => ({ x0: S[i][0] * w - w / 2, x1: S[i][0] * w + w / 2, y0: S[i][1] * h, y1: S[i][1] * h + h });
  const pick = (obs, prev, bnd = bounds, out = {}) => [P.pickFloatSpot(home, w, h, obs, obs.length, bnd, prev, 0, 0, out), out];
  // nothing in the way: home, whatever it had before
  assert.equal(pick([], 0)[0], 0);
  assert.equal(pick([], 7)[0], 0, 'home wins as soon as it is free again');
  // a label on home: the nearest free spot, and the rectangle written is that spot's
  const onHome = [{ x0: -0.05, x1: 0.05, y0: 0, y1: 0.05 }];
  const [i1, r1] = pick(onHome, 0);
  assert.ok(i1 > 0);
  assert.deepEqual(plain(r1), rectAt(i1));
  assert.equal(P.rectsOverlap(r1, onHome[0]), false);
  for (let i = 1; i < i1; i++) assert.equal(P.rectsOverlap(rectAt(i), onHome[0]), true, `spot ${i} is nearer and was free`);
  // the spot it had is kept while it is free, even when a nearer one is free too
  const far = S.findIndex((s, i) => i > i1 && !P.rectsOverlap(rectAt(i), onHome[0]));
  assert.equal(pick(onHome, far)[0], far);
  // ... and given up when something moves onto it
  assert.notEqual(pick([...onHome, rectAt(far)], far)[0], far);
  // only obstacles[0..n) count
  assert.equal(P.pickFloatSpot(home, w, h, [onHome[0], onHome[0]], 0, bounds, 0, 0, 0, {}), 0);
  // a spot outside the bounds is never taken: a column of labels on the left, the panel edge on the right
  const column = [{ x0: -0.2, x1: -0.1, y0: -1, y1: 1 }];
  const tight = { x0: -1, y0: -1, x1: 0.2, y1: 1 };
  const [i2, r2] = pick([...onHome, ...column], 0, tight);
  assert.ok(r2.x0 >= tight.x0 && r2.x1 <= tight.x1 && !P.rectsOverlap(r2, column[0]) && !P.rectsOverlap(r2, onHome[0]), `spot ${i2}`);
  assert.ok(r2.x1 <= column[0].x0, 'it went to the far side of the column: there is no room between the column and the panel');
  // padding keeps it clear of a neighbour, not only off it
  const [, r3] = [P.pickFloatSpot(home, w, h, onHome, 1, bounds, 0, 0.02, 0.02, r1), r1];
  assert.equal(P.rectsOverlap(r3, onHome[0], 0.02, 0.02), false);
  // nowhere free: the spot that covers the fewest labels, never a spot outside the bounds
  const wall = [{ x0: -2, x1: 2, y0: -2, y1: 2 }];
  assert.equal(pick(wall, 0)[0], 0);
  const two = [wall[0], { x0: -0.01, x1: 0.01, y0: 0, y1: 0.05 }];
  const [i4, r4] = pick(two, 0);
  assert.ok(i4 > 0 && !P.rectsOverlap(r4, two[1]), 'one label covered instead of two');
  // bad previous spots are ignored
  for (const prev of [-1, 1.5, NaN, undefined, 99999]) assert.equal(pick(onHome, prev)[0], i1);
});

test('scene label layout is wired: one owner of a storey label\'s visibility, labels settled inside the frame', () => {
  const m = moduleBlock().replace(/\r\n/g, '\n');
  // a storey label is drawn when the declutter and the layer window agree; neither writes .visible alone
  assert.match(m, /layerLabels\[l\]\.userData\.lit = e > 0\.01;\n\s*layerLabels\[l\]\.visible = layerLabels\[l\]\.userData\.lit && _labelShow\[l\];/);
  assert.doesNotMatch(m, /layerLabels\[l\]\.visible = e > 0\.01;/);
  assert.doesNotMatch(m, /layerLabels\[l\]\.visible = _labelShow\[l\];/);
  const place = m.slice(m.indexOf('function placeLabels()'), m.indexOf('// Labels of the scene that must not cover each other'));
  assert.match(place, /layerLabels\[l\]\.visible = _labelShow\[l\] && layerLabels\[l\]\.userData\.lit;/);
  assert.match(place, /_labelY\[l\] = _cap\.z > -1 && _cap\.z < 1 && layerLabels\[l\]\.userData\.lit \? _cap\.y : NaN;/, 'a storey outside the layer window takes no room');
  // labels may come as close as their boxes allow: the old 8% margin thinned the default view's lowest storeys
  assert.match(m, /const LABEL_GAP = 1\.0;/);
  assert.match(place, /const gap = LABEL_GAP \* LABEL_H \/ Math\.tan\(/);
  assert.ok(m.indexOf('const _labelShow = new Array(NUM_LAYERS).fill(true);') < m.indexOf('function writeEmphasis() {'), '_labelShow exists before writeEmphasis can run');
  // settled once per drawn frame, after prompt mode placed its rows and before the scene is rendered; no frame of its own
  assert.match(m, /if \(promptFrame\) promptFrame\(\);\n\s*settleLabels\(\);[^\n]*\n\s*renderer\.render\(scene, camera\);/);
  const settle = m.slice(m.indexOf('function settleLabels() {'), m.indexOf('// ====', m.indexOf('function settleLabels() {')));
  assert.doesNotMatch(settle, /requestRender|requestAnimationFrame|setTimeout|setInterval/);
  assert.match(settle, /f\.spot = pickFloatSpot\(L\.home, w, h, L\.rects, L\.n, L\.bounds, f\.spot, padX, padY, f\.rect\);/);
  assert.match(settle, /maskPlate\.position\.copy\(capE\.position\)\.sub\(_lp\);/, 'the plate goes to the caption\'s other side');
  assert.match(settle, /if \(!L\.floaters\.some\(\(f\) => f\.sprite\.visible\)\) return;\n\s*readLabelBounds\(\);/, 'the panels are measured only when a label is to be placed');
  // the hooks the other two scripts use, and the read-only report for surveys
  assert.match(m, /floatLabel: \(sprite, line\) => \{ labelLayout\.floaters\.push\(/);
  assert.match(m, /unfloatLabel: \(sprite\) => \{/);
  assert.match(m, /setLabelObstacles: \(fn\) => \{ labelLayout\.obstacles = typeof fn === 'function' \? fn : null; \},/);
  assert.match(m, /labelCoversCaption: \(sp\) => \{/);
  assert.match(m, /\n {2}labelRects: \(\) => \{/);
  const dir = path.dirname(INDEX);
  const ov = fs.readFileSync(path.join(dir, 'overlays.mjs'), 'utf8');
  assert.match(ov, /if \(host\.floatLabel\) host\.floatLabel\(full, line\);/);
  assert.match(ov, /for \(const c of clusters\) if \(host\.unfloatLabel\) host\.unfloatLabel\(c\.full\);/);
  assert.match(ov, /sp\.userData\.ink = Math\.min\(1, \(width \+ 28\) \/ cv\.width\);/);
  const pm = fs.readFileSync(path.join(dir, 'prompt_mode.js'), 'utf8');
  assert.match(pm, /if \(host\.setLabelObstacles\) host\.setLabelObstacles\(\(\) => \(lensGroup\.visible \? lensSprites : NO_SPRITES\)\);/);
  assert.match(pm, /lensSprites\.forEach\(\(sp, i\) => \{ sp\.visible = show\[i\] && !\(covers && covers\(sp\)\); \}\);/);
  // the checkpoint select has a line of its own and says its full label in a tooltip
  assert.match(pm, /#pm-ckpt \{ flex: 1 1 100%; min-width: 0;/);
  assert.match(pm, /selCkpt\.title = opt \? opt\.textContent : '';/);
  assert.match(pm, /selCkpt\.addEventListener\('change', syncCkptTitle\);/);
  assert.match(pm, /selCkpt\.value = keep;\r?\n\s*syncCkptTitle\(\);/);
  // the left dock: a scrollbar that can be seen, and a fade where more follows (no second scroll control)
  const css = html.slice(html.indexOf('<style>'), html.indexOf('</style>')).replace(/\r\n/g, '\n').replace(/\/\*[\s\S]*?\*\//g, '');
  const thumb = css.match(/\.dock-body::-webkit-scrollbar-thumb \{ background: rgba\(\d+, \d+, \d+, ([\d.]+)\);/);
  assert.ok(thumb && Number(thumb[1]) >= 0.45, 'the thumb is not a faint line');
  const fade = css.match(/#left-dock \.dock-body \{\s*padding-bottom: (\d+)px;\s*-webkit-mask-image: linear-gradient\(to bottom, #000 calc\(100% - (\d+)px\), transparent 100%\);\s*mask-image: linear-gradient\(to bottom, #000 calc\(100% - (\d+)px\), transparent 100%\);/);
  assert.ok(fade, 'the left dock fades out at its bottom edge');
  assert.ok(Number(fade[1]) >= Number(fade[2]) && fade[2] === fade[3], 'the padding is at least as high as the fade: the last row is whole at the end of the scroll');
});

// =========================================================================
// "Rank links": the top-% of the circuits is taken per destination storey (default) or over the whole model.
// The fixture has the shape measured on pt_step_0025379: 76 links into every storey (72 into L1), and scores
// in the storeys from L14 up that stay under the whole-model cutoff, so that ranking leaves them without a link.
// =========================================================================
function storeySnapshot(id = 'storeys', seed = 7) {
  let x = seed >>> 0;
  const rnd = () => { x = (Math.imul(x, 1664525) + 1013904223) >>> 0; return x / 4294967296; };
  const circuits = [];
  for (let dl = 1; dl <= 19; dl++) {
    const n = dl === 1 ? 72 : 76;
    for (let i = 0; i < n; i++) {
      const dk = i < 72 ? ['Q', 'K', 'V'][i % 3] : 'Q2';
      const sl = dk === 'Q2' ? dl - 2 : dl - 1;
      const s = dl >= 14 ? 0.020 + 0.010 * rnd() : 0.024 + 0.044 * rnd() * rnd();
      circuits.push(cEdge(sl, i % 16, dl, dk, i % (dk === 'K' || dk === 'V' ? 4 : 16), Number(s.toFixed(5))));
    }
  }
  return { id, circuits };
}
const perStorey = (list, of = (c) => c.dl) => {
  const n = {};
  for (const c of list) n[of(c)] = (n[of(c)] || 0) + 1;
  return n;
};
// what the page did before the control existed
const legacyTop = (list, pct) => list.slice().sort((a, b) => b.s - a.s).slice(0, Math.max(16, Math.floor((list.length * pct) / 100)));
const STOREYS_1_19 = Array.from({ length: 19 }, (_, i) => String(i + 1));

test('rank links: per storey gives every storey in the window its own strongest links', () => {
  const all = storeySnapshot().circuits;
  assert.equal(all.length, 1440);
  const sorted = all.slice().sort((a, b) => b.s - a.s);
  const before = JSON.stringify(sorted);
  // the fixture reproduces the fault: the whole-model top 5 % has nothing from L14 up
  const model = plain(P.selectCircuits(sorted, 5, 'model'));
  assert.equal(model.length, 72);
  assert.equal(model.filter((c) => c.dl >= 14).length, 0);
  const storey = plain(P.selectCircuits(sorted, 5, 'storey'));
  assert.deepEqual(Object.keys(perStorey(storey)), STOREYS_1_19);
  assert.ok(Object.values(perStorey(storey)).every((n) => n === 4), `round(76 * 5 %) = 4 per storey: ${JSON.stringify(perStorey(storey))}`);
  // ... each storey's own strongest, in the order they came in (strongest first overall)
  for (let dl = 1; dl <= 19; dl++) {
    assert.deepEqual(storey.filter((c) => c.dl === dl), sorted.filter((c) => c.dl === dl).slice(0, 4), `L${dl}`);
  }
  assert.ok(storey.every((c, i) => i === 0 || c.s <= storey[i - 1].s));
  assert.equal(JSON.stringify(sorted), before, 'the input is not modified');
  // the percentage is per storey at every setting; 100 % is everything
  for (const pct of [5, 10, 25, 50, 100]) {
    const got = perStorey(plain(P.selectCircuits(sorted, pct, 'storey')));
    for (let dl = 1; dl <= 19; dl++) assert.equal(got[dl], Math.max(1, Math.round(((dl === 1 ? 72 : 76) * pct) / 100)), `${pct} % of L${dl}`);
  }
  assert.equal(P.selectCircuits(sorted, 100, 'storey').length, 1440);
  // a layer window: the storeys inside it, and no others
  const win = sorted.filter((c) => c.sl >= 12 && c.dl <= 17);
  assert.deepEqual(Object.keys(perStorey(plain(P.selectCircuits(win, 5, 'storey')))), ['13', '14', '15', '16', '17']);
  // a storey with few links keeps at least one; a small set is filled up to the 16 the whole-model ranking shows
  const few = [cEdge(0, 0, 1, 'Q', 0, 0.9), cEdge(0, 1, 1, 'Q', 1, 0.8), cEdge(17, 0, 18, 'Q', 0, 0.01)];
  assert.deepEqual(plain(P.selectCircuits(few, 5, 'storey')), few);
  const two = sorted.filter((c) => c.dl === 18 || c.dl === 19);
  const filled = plain(P.selectCircuits(two, 5, 'storey'));
  assert.equal(filled.length, 16);
  assert.ok(perStorey(filled)[18] >= 4 && perStorey(filled)[19] >= 4);
  assert.deepEqual(plain(P.selectCircuits([], 5, 'storey')), []);
  assert.deepEqual(plain(P.selectCircuits(null, 5, 'storey')), []);
  // the growing view hands in its own order (largest rise first): the same rule, on that order
  const growing = P.growingCircuits(all.map((c, i) => ({ ...c, ds: c.dl >= 14 ? 0.001 + 0.00001 * (i % 50) : 0.01 + 0.0001 * (i % 50) })));
  assert.equal(plain(P.selectCircuits(growing, 5, 'model')).filter((c) => c.dl >= 14).length, 0);
  const grown = plain(P.selectCircuits(growing, 5, 'storey'));
  assert.deepEqual(Object.keys(perStorey(grown)), STOREYS_1_19);
  assert.ok(grown.every((c, i) => i === 0 || c.ds <= grown[i - 1].ds));
});

test('rank links: whole model is exactly the selection the page made before', () => {
  for (const seed of [7, 11, 2025]) {
    const all = storeySnapshot('s', seed).circuits;
    for (const pct of [5, 10, 35, 100]) {
      for (const [lMin, lMax] of [[0, 19], [3, 9], [17, 19], [18, 19]]) {
        const filtered = all.filter((c) => c.sl >= lMin && c.dl <= lMax);
        const sorted = filtered.slice().sort((a, b) => b.s - a.s);
        assert.deepEqual(plain(P.selectCircuits(sorted, pct, 'model')), legacyTop(filtered, pct), `seed ${seed}, ${pct} %, L${lMin}-L${lMax}`);
      }
    }
  }
  assert.equal(P.selectCircuits(storeySnapshot().circuits, 0, 'model').length, 16);
  // the stored value: 'model' only when it says so, per storey otherwise (also for a first visit)
  assert.deepEqual(plain(P.CIRCUIT_RANKS), ['storey', 'model']);
  for (const [raw, want] of [['model', 'model'], ['storey', 'storey'], [null, 'storey'], [undefined, 'storey'], ['', 'storey'], ['MODEL', 'storey'], [1, 'storey']]) {
    assert.equal(P.parseCircuitRank(raw), want, String(raw));
  }
  assert.equal(P.selectCircuits(storeySnapshot().circuits, 5, 'nonsense').length, P.selectCircuits(storeySnapshot().circuits, 5, 'storey').length);
});

test('rank links: the choice is stored, read back, and costs one rebuild and one frame', () => {
  const KEY = 'orrery.neuralMap.circuitRank';
  const L = loadLoop();
  const sel = L.env.els['sel-circ-rank'], note = L.env.els['circ-rank-note'];
  assert.equal(L.t.CIRC_RANK_KEY, KEY);
  assert.equal(L.t.state.circRank, 'storey', 'per storey is the default');
  assert.equal(sel.value, 'storey');
  assert.match(note.textContent, /^per storey: each storey's strongest links; brightness is the real score/);
  assert.equal(L.env.store[KEY], null, 'nothing is written until the user chooses');
  assert.ok(L.idle(), 'reading the stored choice draws nothing');
  // the user picks "whole model": the browser sets the value, then fires change
  sel.value = 'model';
  sel.onchange({ target: sel });
  assert.equal(L.t.state.circRank, 'model');
  assert.equal(L.env.store[KEY], 'model');
  assert.match(note.textContent, /^whole model: /);
  assert.deepEqual(L.env.calls.filter((c) => c.startsWith('apply')), ['apply:model'], 'one re-apply, with the new rank already set');
  assert.equal(L.pendingRafs(), 1);
  L.frame();
  assert.equal(L.env.draws.length, 1, 'one frame for the change');
  assert.ok(L.idle(), 'and nothing is scheduled after it');
  // the same choice again: nothing to rebuild, nothing drawn
  L.t.setCircuitRank('model');
  assert.equal(L.env.calls.filter((c) => c.startsWith('apply')).length, 1);
  assert.ok(L.idle());
  L.t.setCircuitRank('storey');
  assert.equal(L.env.store[KEY], 'storey');
  assert.deepEqual(L.env.calls.filter((c) => c.startsWith('apply')), ['apply:model', 'apply:storey']);
  L.frame();
  assert.ok(L.idle());
  // read back on the next load; an unknown stored value is the default
  const M = loadLoop({ storedRank: 'model' });
  assert.equal(M.t.state.circRank, 'model');
  assert.equal(M.env.els['sel-circ-rank'].value, 'model');
  assert.match(M.env.els['circ-rank-note'].textContent, /^whole model: /);
  assert.equal(loadLoop({ storedRank: 'global' }).t.state.circRank, 'storey');
  // a browser that refuses storage: the choice still applies, for this page load
  const N = loadLoop();
  N.win.localStorage.setItem = () => { throw new Error('denied'); };
  N.t.setCircuitRank('model');
  assert.equal(N.t.state.circRank, 'model');
});

test('rank links: the rebuild key, the selection and the brightness floor are wired to the mode', () => {
  const m = moduleBlock().replace(/\r\n/g, '\n');
  const at = m.indexOf('function updateCircuits(jA, jB, frac) {');
  const body = m.slice(at, m.indexOf('// Emphasis: hover / selection focus', at));
  const keyLine = body.match(/const key = `([^`]*)`;/);
  assert.ok(keyLine, 'updateCircuits builds its cache key from a template');
  assert.match(keyLine[1], /\|\$\{state\.circPct\}\|\$\{state\.circRank\}\|/, 'the cache key changes with the mode');
  // the same template, evaluated for both modes, gives two keys
  const keyFor = (circRank) => vm.runInNewContext(`\`${keyLine[1]}\``, {
    ref: { id: 'snap' }, sel: null, prevSnapshotOf: () => ({ json: null }),
    state: { formingOnly: false, lMin: 0, lMax: 19, circPct: 5, circRank },
  });
  assert.notEqual(keyFor('storey'), keyFor('model'));
  assert.equal(keyFor('storey'), keyFor('storey'));
  // one selection rule for the plain and the growing view, after the window filter; a selection is not ranked
  assert.match(body, /if \(state\.formingOnly\) filtered = growingCircuits\([^\n]*\n\s*else filtered\.sort\(\(a, b\) => b\.s - a\.s\);\n[^\n]*\n\s*filtered = selectCircuits\(filtered, state\.circPct, state\.circRank\);/);
  assert.equal((body.match(/selectCircuits\(/g) || []).length, 1);
  assert.doesNotMatch(body, /filtered\.slice\(0, Math\.max\(16/);
  // brightness: one score scale over everything drawn, and a floor that is higher per storey
  assert.match(body, /for \(const c of filtered\) \{ maxS = Math\.max\(maxS, c\.s\); minS = Math\.min\(minS, c\.s\); \}/);
  assert.match(body, /const str = \(c\.s - minS\) \/ spanS;\n\s*const boost = circuitBoost\(str, state\.circRank, !!sel\);/);
  const L = loadLoop();
  assert.equal(P.CIRC_MIN_BOOST.model, 0.16, 'whole model draws as it did');
  assert.ok(P.CIRC_MIN_BOOST.storey > 0.16 && P.CIRC_MIN_BOOST.storey <= 0.3, 'per storey: visible, still clearly the dim end');
  // the control: next to the cutoff slider, per storey first; the note under it is the text the code writes
  const row = html.match(/id="rng-circ"[^\n]*\n\s*<\/div>\s*<div class="slider-row"[^>]* title="([^"]+)">\s*<div class="sr-head"><label for="sel-circ-rank">Rank links<\/label><select id="sel-circ-rank"[^>]*><option value="storey" selected>per storey<\/option><option value="model">whole model<\/option><\/select><\/div>\s*<div class="circ-note" id="circ-rank-note">([^<]+)<\/div>/);
  assert.ok(row, 'the Rank links control follows the Circuit Top-% Cutoff slider');
  assert.equal(row[2], L.t.CIRC_RANK_NOTE.storey);
  for (const phrase of ['Per storey', 'Whole model', 'real score on one scale for the whole model', 'never rescaled per storey', 'a minimum so it stays visible',
    'The scale is relative to the links drawn', 'is not an absolute score']) {
    assert.ok(row[1].includes(phrase), `the tooltip no longer says: ${phrase}`);
  }
  assert.match(m, /document\.getElementById\('sel-circ-rank'\)\.onchange = \(e\) => setCircuitRank\(e\.target\.value\);/);
});

test('change lights: more circuits than the light can hold are shared out over the storeys', () => {
  const all = storeySnapshot().circuits;
  const lo = Math.min(...all.map((c) => c.s)), hi = Math.max(...all.map((c) => c.s));
  const curves = all.map((c) => ({ c, strength: (c.s - lo) / (hi - lo) }));
  const L = loadLoop();
  const CAP = L.t.MAX_LIGHT_EDGES;
  assert.equal(CAP, 128);
  L.t.state.index = [{ id: 'storeys' }];
  L.t.state.circCurves = curves;                    // Circuit Top-% Cutoff at 100 %
  assert.equal(L.t.lightUpLive('pulse', 1), true);
  const items = L.env.fills.at(-1);
  assert.equal(items.length, 1440, 'nothing is dropped before the buffers: the first 128 that can be drawn are lit');
  const lit = items.slice(0, CAP);
  const n = perStorey(lit, (it) => it.c.dl);
  assert.deepEqual(Object.keys(n), STOREYS_1_19, 'the light reaches every storey');
  assert.ok(Object.values(n).every((v) => v === 6 || v === 7), `128 places over 19 storeys: ${JSON.stringify(n)}`);
  assert.ok(lit.every((it, i) => i === 0 || it.amp <= lit[i - 1].amp), 'strongest first');
  for (let dl = 1; dl <= 19; dl++) {                // each storey's own strongest
    const own = items.filter((it) => it.c.dl === dl).map((it) => it.amp).sort((a, b) => b - a);
    assert.deepEqual(lit.filter((it) => it.c.dl === dl).map((it) => it.amp), own.slice(0, n[dl]), `L${dl}`);
  }
  // the brightest 128 alone, which is what was lit before, stop under L14
  const brightest = [...items].sort((a, b) => b.amp - a.amp).slice(0, CAP);
  assert.equal(brightest.filter((it) => it.c.dl >= 14).length, 0);
  runToIdle(L);
  // with a selection the light is the selection's own circuits, brightest first, as before
  L.t.state.selected = { kind: 'LAYER', layer: 3 };
  L.t.lightUpLive('pulse', 1);
  const sel = L.env.fills.at(-1);
  assert.ok(sel.every((it, i) => i === 0 || it.amp <= sel[i - 1].amp));
  assert.equal(sel.slice(0, CAP).filter((it) => it.c.dl >= 14).length, 0);
  L.t.state.selected = null;
  runToIdle(L);
  // no more circuits than places: every one is lit, in the old order
  L.t.state.circCurves = curves.slice(0, 100);
  L.t.lightUpLive('pulse', 1);
  const small = L.env.fills.at(-1);
  assert.equal(small.length, 100);
  assert.ok(small.every((it, i) => i === 0 || it.amp <= small[i - 1].amp));
  runToIdle(L);
  // per storey at the default 5 %: 76 circuits on screen, all lit, four in every storey
  L.t.state.circCurves = curves.filter((cv) => plain(P.selectCircuits(all.slice().sort((a, b) => b.s - a.s), 5, 'storey')).some((c) => c.sl === cv.c.sl && c.sh === cv.c.sh && c.dl === cv.c.dl && c.dk === cv.c.dk && c.dh === cv.c.dh));
  L.t.lightUpLive('pulse', 1);
  assert.ok(Object.values(perStorey(L.env.fills.at(-1), (it) => it.c.dl)).every((v) => v >= 4));
  assert.deepEqual(Object.keys(perStorey(L.env.fills.at(-1), (it) => it.c.dl)), STOREYS_1_19);
  runToIdle(L);
});

test('spreadByStorey: round by round over the storeys, strongest first, nothing lost', () => {
  const it = (dl, amp) => ({ dl, amp });
  const items = [it(1, 9), it(1, 8), it(1, 7), it(2, 6), it(1, 5), it(3, 4), it(2, 3), it(3, 2)];
  assert.deepEqual(plain(P.spreadByStorey(items, 8)), items);
  assert.deepEqual(plain(P.spreadByStorey(items, 99)), items);
  assert.notEqual(P.spreadByStorey(items, 99), items, 'a copy');
  // 3 places, 3 storeys: one each
  assert.deepEqual(plain(P.spreadByStorey(items, 3)).slice(0, 3), [it(1, 9), it(2, 6), it(3, 4)]);
  // 5 places: one each, then the round that does not fit gives its two places to its strongest
  assert.deepEqual(plain(P.spreadByStorey(items, 5)).slice(0, 5), [it(1, 9), it(1, 8), it(2, 6), it(3, 4), it(2, 3)]);
  // the rest follow, in their old order, and every item is still there once
  const out = plain(P.spreadByStorey(items, 5));
  assert.deepEqual(out.slice(5), [it(1, 7), it(1, 5), it(3, 2)]);
  assert.equal(out.length, items.length);
  // a storey that runs out gives its places to the others
  assert.deepEqual(plain(P.spreadByStorey([it(1, 9), it(1, 8), it(1, 7), it(2, 1)], 3)).slice(0, 3), [it(1, 9), it(1, 8), it(2, 1)]);
  assert.deepEqual(plain(P.spreadByStorey(items, 0)).length, items.length);
  assert.deepEqual(plain(P.spreadByStorey(null, 4)), []);
  // another key
  assert.deepEqual(plain(P.spreadByStorey(items, 2, (x) => (x.amp > 5 ? 'hi' : 'lo'))).slice(0, 2), [it(1, 9), it(1, 5)]);
});

test('change lights: the caps of a flash are shared out over the storeys, on one brightness scale', () => {
  const prev = storeySnapshot('prev');
  // every edge moved to another source head (all 1,440 are new, all 1,440 old ones left)
  const moved = { id: 'now', circuits: prev.circuits.map((c) => ({ ...c, sh: c.sh + 16 })) };
  const ev = P.circuitChangeEvents(moved, prev);
  assert.deepEqual(plain(ev.counts), { new: 1440, up: 0, down: 0, dropped: 1440 });
  for (const [kind, cap] of [['new', 48], ['dropped', 16]]) {
    const got = plain(ev.events.filter((e) => e.kind === kind));
    assert.equal(got.length, cap);
    const n = perStorey(got);
    if (cap >= 19) {
      assert.deepEqual(Object.keys(n), STOREYS_1_19, `${kind}: every storey has events`);
      assert.ok(Object.values(n).every((v) => v === 2 || v === 3), `${kind}: ${JSON.stringify(n)}`);
    } else {
      assert.ok(Object.values(n).every((v) => v === 1) && Object.keys(n).length === cap, `${kind}: one storey each, ${JSON.stringify(n)}`);
    }
    assert.ok(got.every((e, i) => i === 0 || e.amount <= got[i - 1].amount), `${kind}: strongest first`);
  }
  // the amount is still measured against the largest of the whole model: the upper storeys are dimmer, not rescaled
  const fresh = plain(ev.events.filter((e) => e.kind === 'new'));
  assert.equal(fresh[0].amount, 1);
  assert.ok(Math.max(...fresh.filter((e) => e.dl >= 14).map((e) => e.amount)) < 0.8);
  // before: the 48 largest of the whole model, none of them above L13
  const top48 = prev.circuits.slice().sort((a, b) => b.s - a.s).slice(0, 48);
  assert.equal(top48.filter((c) => c.dl >= 14).length, 0);
  // rises and falls (a stated basis, ds as sent): larger below L14, and still found above it
  const stated = (sign) => ({ id: 'd', global_stats: { circuit_delta_basis: 'full_table' },
    circuits: prev.circuits.map((c, i) => ({ ...c, ds: sign * (c.dl >= 14 ? 0.001 : 0.004) * (1 + (i % 7) / 7) })) });
  for (const [kind, sign, cap] of [['up', 1, 32], ['down', -1, 16]]) {
    const got = plain(P.circuitChangeEvents(stated(sign), null).events);
    assert.ok(got.every((e) => e.kind === kind));
    assert.equal(got.length, cap);
    assert.ok(got.some((e) => e.dl >= 14) && got.some((e) => e.dl === 19) === (cap >= 19), `${kind}: ${JSON.stringify(perStorey(got))}`);
    assert.ok(Object.values(perStorey(got)).every((v) => v <= 2));
  }
  // caps that are not exceeded change nothing (the small pair above keeps its order), and opts.caps still applies
  const sync = plain(P.circuitChangeEvents(moved, prev, { caps: { new: 16, up: 16, down: 0, dropped: 0 } }).events);
  assert.equal(sync.length, 16);
  assert.ok(sync.every((e) => e.kind === 'new') && Object.values(perStorey(sync)).every((v) => v === 1));
  // and the page's flash lights them: nothing of the window is lost on the way
  const L = loadLoop();
  L.t.state.index = [{ id: 'prev' }, { id: 'now' }];
  L.t.state.cacheJson.set('prev', prev);
  L.t.state.cacheJson.set('now', moved);
  L.t.noteTimelineRef(prev);
  L.t.noteTimelineRef(moved);
  const flash = L.env.fills.at(-1);
  assert.ok(flash.length <= L.t.MAX_LIGHT_EDGES);
  assert.deepEqual(Object.keys(perStorey(flash.filter((x) => x.c.kind === 'new'), (x) => x.c.dl)), STOREYS_1_19);
  runToIdle(L);
});

// =========================================================================
// Polish after review: what is filtered before the light caps, the per-storey brightness curve, labels that shrink
// before any is hidden, the label layout run for real, and the Live control of the timeline.
// =========================================================================
test('change lights: what will not be lit is left out before the caps are shared out', () => {
  const prev = storeySnapshot('prev');
  // rises: large under L14, under a tenth of the largest above it (a stated basis, ds as sent)
  const risen = { id: 'now', global_stats: { circuit_delta_basis: 'full_table' },
    circuits: prev.circuits.map((c, i) => ({ ...c, ds: (c.dl >= 14 ? 0.0006 : 0.01) * (1 + (i % 5) / 5) })) };
  const plainEv = plain(P.circuitChangeEvents(risen, null).events);
  assert.equal(plainEv.length, 32);
  // the fault: the cap was shared out first, and the small rises that took places were thrown away afterwards
  assert.equal(plainEv.filter((e) => e.amount >= 0.1).length, 26, 'six of the 32 places went to rises the flash then dropped');
  const strict = P.circuitChangeEvents(risen, null, { minRel: { up: 0.1 } });
  const up = plain(strict.events);
  assert.equal(up.length, 32, 'the whole cap goes to rises that count');
  assert.ok(up.every((e) => e.kind === 'up' && e.amount >= 0.1 && e.dl < 14));
  assert.ok(Object.values(perStorey(up)).every((v) => v === 2 || v === 3), `still storey by storey: ${JSON.stringify(perStorey(up))}`);
  assert.equal(strict.counts.up, 1440, 'counts are the totals of the snapshot');
  assert.equal(up[0].amount, 1, 'and the scale is still the largest rise of the whole model');
  // keep: one storey gets the whole of each cap
  const moved = { id: 'moved', circuits: prev.circuits.map((c) => ({ ...c, sh: c.sh + 16 })) };
  const one = P.circuitChangeEvents(moved, prev, { keep: (c) => c.dl === 18 });
  assert.deepEqual(plain(one.counts), { new: 1440, up: 0, down: 0, dropped: 1440 });
  assert.deepEqual(perStorey(plain(one.events.filter((e) => e.kind === 'new'))), { 18: 48 });
  assert.deepEqual(perStorey(plain(one.events.filter((e) => e.kind === 'dropped'))), { 18: 16 });
  assert.ok(plain(one.events)[0].amount < 1, 'L18 is not rescaled to its own largest');
  assert.equal(P.circuitChangeEvents(moved, prev, { keep: () => false }).events.length, 0);
  // without options nothing changed
  assert.deepEqual(plain(P.circuitChangeEvents(moved, prev, {}).events), plain(P.circuitChangeEvents(moved, prev).events));

  // the page's flash: the threshold and the window / selection are applied before the caps
  const L = loadLoop();
  const show = (a, b) => {
    L.t.state.index = [{ id: a.id }, { id: b.id }];
    L.t.state.cacheJson.set(a.id, a); L.t.state.cacheJson.set(b.id, b);
    L.t.noteTimelineRef(a); L.t.noteTimelineRef(b);
    const items = L.env.fills.at(-1);
    runToIdle(L);
    return items;
  };
  const flashUp = show(prev, risen);
  assert.equal(flashUp.filter((it) => it.c.kind === 'up').length, 32, 'a flash lights 32 risers, not the 26 left after the threshold');
  L.t.state.selected = { kind: 'LAYER', layer: 18 };
  const flashSel = show(prev, moved);
  assert.equal(flashSel.filter((it) => it.c.kind === 'new').length, 48, 'one storey selected: the whole cap is its own');
  assert.equal(flashSel.filter((it) => it.c.kind === 'dropped').length, 16);
  assert.ok(flashSel.every((it) => it.c.sl === 18 || it.c.dl === 18));
  L.t.state.selected = null;
  L.t.state.lMin = 14;
  const flashWin = show(prev, moved);
  assert.equal(flashWin.filter((it) => it.c.kind === 'new').length, 48);
  assert.ok(flashWin.every((it) => it.c.sl >= 14));
  // a sync: its 16 + 16 are taken inside the window too
  L.t.state.circCurves = moved.circuits.filter((c) => c.sl >= 14).slice(0, 5).map((c) => ({ c, strength: 0.2 }));
  assert.equal(L.t.lightUpLive('sync', 1), true);
  const sync = L.env.fills.at(-1);
  assert.ok(sync.every((it) => it.c.sl >= 14));
  assert.ok(sync.filter((it) => it.amp >= 1.2).length >= 16, `the 16 that entered stand out: ${sync.filter((it) => it.amp >= 1.2).length}`);
  runToIdle(L);
  const m = moduleBlock().replace(/\r\n/g, '\n');
  assert.match(m, /circuitChangeEvents\(ref, prevSnapshotOf\(ref\)\.json, \{ keep: lightable, minRel: FLASH_MIN_REL \}\);/);
  assert.match(m, /const FLASH_MIN_REL = \{ up: 0\.1 \};/);
  assert.match(m, /caps: \{ new: 16, up: 16, down: 0, dropped: 0 \}, keep: lightable \}\)\.events\) \{/);
  const flash = m.slice(m.indexOf('function flashSnapshotChanges(ref) {'), m.indexOf('function lightUpLive(kind, strength) {'));
  assert.doesNotMatch(flash, /continue;/, 'nothing is thrown away after the caps');
});

test('circuitBoost: whole model as before; per storey the weak links can be told apart', () => {
  for (const str of [0, 0.01, 0.1, 0.25, 0.5, 0.9, 1]) {
    assert.equal(P.circuitBoost(str, 'model', false), 0.16 + 0.84 * str * str, `whole model, ${str}: the formula the page always used`);
    assert.equal(P.circuitBoost(str, 'storey', true), 0.22 + 0.6 * str, 'a selection is drawn the same in both modes');
    assert.equal(P.circuitBoost(str, 'model', true), 0.22 + 0.6 * str);
  }
  assert.equal(P.circuitBoost(0, 'storey', false), P.CIRC_MIN_BOOST.storey);
  assert.equal(P.circuitBoost(1, 'storey', false), 1);
  let prev = -1;
  for (let i = 0; i <= 100; i++) { const b = P.circuitBoost(i / 100, 'storey', false); assert.ok(b > prev, 'a higher score is never dimmer'); prev = b; }
  // the dim range (where the upper storeys of pt_step_0025379 lie: str 0 to about 0.1)
  const step = P.circuitBoost(0.1, 'storey', false) - P.circuitBoost(0.02, 'storey', false);
  const stepSquared = 0.74 * (0.1 * 0.1 - 0.02 * 0.02);
  assert.ok(step > 0.1 && stepSquared < 0.01, `a visible step where str squared gave ${stepSquared.toFixed(4)}: ${step.toFixed(3)}`);
  // still the dim end: a weak link stays well under a strong one
  assert.ok(P.circuitBoost(0.1, 'storey', false) < 0.55 && P.circuitBoost(0.6, 'storey', false) > 0.8);
  for (const bad of [NaN, undefined, null, -3]) assert.equal(P.circuitBoost(bad, 'storey', false), P.CIRC_MIN_BOOST.storey);
  assert.equal(P.circuitBoost(7, 'storey', false), 1);
  assert.equal(P.circuitBoost(0.5, 'nonsense', false), P.circuitBoost(0.5, 'storey', false));
});

test('labelFitScale: the labels shrink before any is hidden, in steps, and never below the floor', () => {
  const col = (n, spacing) => Array.from({ length: n }, (_, i) => i * spacing);
  assert.equal(P.labelFitScale(col(20, 30), 26, 0.75), 1);
  assert.equal(P.labelFitScale(col(20, 26), 26, 0.75), 1, 'boxes that touch are not too close');
  // the surveyed case: 25.1 px between storeys, 26 px labels
  const k = P.labelFitScale(col(20, 25.1), 26, 0.75);
  assert.equal(k, 0.95);
  assert.ok(P.declutterLabels(col(20, 25.1), 26 * k, [-1, -1, 0, 19]).every(Boolean), 'all 20 stay');
  assert.equal(P.declutterLabels(col(20, 25.1), 26, [-1, -1, 0, 19]).filter(Boolean).length, 10, 'what the same view showed before: every other one');
  // every spacing down to the floor keeps every label; the size moves in twentieths
  for (let sp = 26; sp >= 19.5; sp -= 0.1) {
    const s = P.labelFitScale(col(20, sp), 26, 0.75);
    assert.ok(s <= sp / 26 + 1e-12 && s >= 0.75 && Math.abs(s * 20 - Math.round(s * 20)) < 1e-9, `${sp.toFixed(1)} px: ${s}`);
    assert.ok(P.declutterLabels(col(20, sp), 26 * s - 1e-9, null).every(Boolean), `${sp.toFixed(1)} px: none hidden`);
  }
  // closer than the floor allows: the floor, and the thinning takes over
  assert.equal(P.labelFitScale(col(20, 12), 26, 0.75), 0.75);
  const thin = P.declutterLabels(col(20, 12), 26 * 0.75, [-1, -1, 0, 19]);
  assert.ok(thin.filter(Boolean).length < 20 && thin.filter(Boolean).length >= 10 && thin[0] && thin[19]);
  // storeys outside the window or the view take no room; one label alone is full size
  assert.equal(P.labelFitScale([NaN, 0, NaN, NaN, 60, 90], 26, 0.75), 1);
  assert.equal(P.labelFitScale([NaN, 0, NaN, 25, NaN], 26, 0.75), 0.95);
  assert.equal(P.labelFitScale([5, NaN], 26, 0.75), 1);
  assert.equal(P.labelFitScale([], 26, 0.75), 1);
  for (const gap of [0, NaN, -1]) assert.equal(P.labelFitScale(col(5, 1), gap, 0.75), 1);
  assert.equal(P.labelFitScale(col(5, 10), 26, NaN), 1, 'no usable floor: no shrinking');
});

// The label layout as the page runs it: placeLabels(), settleLabels(), renderOnce() and the labelRects() hook, cut
// out of the module and run against a pinhole camera (at (0, eyeY, dist), looking down -z) and plain objects in
// place of the three.js sprites. Only what three.js and the DOM would do is replaced.
function loadLabels(opts = {}) {
  const m = moduleBlock().replace(/\r\n/g, '\n');
  const cut = (from, to) => {
    const a = m.indexOf(from), b = m.indexOf(to, a);
    assert.ok(a >= 0 && b > a, `the module no longer contains ${from} ... ${to}`);
    return m.slice(a, b);
  };
  const layout = cut('const _anchor = { x: 0, z: 0 };', '// =========================================================================\n// Automation hook for screenshot surveys');
  const once = cut('function renderOnce(moveCamera = true) {', 'function camStop() {');
  const rects = cut('  labelRects: () => {', '  setChrome: (on) => {');
  const obstacles = cut('  setLabelObstacles: (fn) =>', '  labelCoversCaption: (sp) => {');
  const floats = cut('  floatLabel: (sprite, line) =>', '  dims: {');
  const num = (re) => { const mm = m.match(re); assert.ok(mm, `the module no longer has ${re}`); return Number(mm[1]); };
  const env = { W: opts.width ?? 1700, H: opts.height ?? 960, calls: [], lineMoves: 0, minScale: num(/const LABEL_MIN_SCALE = ([\d.]+);/) };
  const ctx = {
    env, Math, Number, Array,
    LABEL_H: num(/const LABEL_H = ([\d.]+);/), LABEL_GAP: num(/const LABEL_GAP = ([\d.]+);/), LABEL_MIN_SCALE: num(/const LABEL_MIN_SCALE = ([\d.]+);/),
    MASK_PLATE_GAP: num(/const MASK_PLATE_GAP = ([\d.]+);/),
    tieViewFade: P.tieViewFade, ringSilhouetteXZ: P.ringSilhouetteXZ, declutterLabels: P.declutterLabels, labelFitScale: P.labelFitScale,
    spriteRectNdc: P.spriteRectNdc, rectsOverlap: P.rectsOverlap, viewBoundsNdc: P.viewBoundsNdc, pickFloatSpot: P.pickFloatSpot, FLOAT_SPOTS: P.FLOAT_SPOTS,
    window: { get innerWidth() { return env.W; }, get innerHeight() { return env.H; }, __orreryPromptHost: { onFrame: null } },
    document: { body: { classList: { contains: () => false } }, getElementById: () => null },
  };
  const prelude = `
    const NUM_LAYERS = 20, LABEL_R = 14, DY = 4, TIE_OPACITY = 1, TIE_PHOTON_OPACITY = 1;
    const layerY = (l) => l * DY;
    class V3 {
      constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
      set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
      copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; return this; }
      clone() { return new V3(this.x, this.y, this.z); }
      sub(v) { this.x -= v.x; this.y -= v.y; this.z -= v.z; return this; }
      dot(v) { return this.x * v.x + this.y * v.y + this.z * v.z; }
      addScaledVector(v, k) { this.x += v.x * k; this.y += v.y * k; this.z += v.z * k; return this; }
      equals(v) { return this.x === v.x && this.y === v.y && this.z === v.z; }
      setFromMatrixColumn(mat, i) { return this.set(i === 0 ? 1 : 0, i === 1 ? 1 : 0, 0); }       // camera right / up
      project(cam) {                                                                                // pinhole, looking down -z
        const depth = cam.position.z - this.z, tanH = Math.tan(cam.fov * Math.PI / 360);
        if (depth <= 0) return this.set(0, 0, 2);
        return this.set((this.x - cam.position.x) / (depth * tanH * cam.aspect), (this.y - cam.position.y) / (depth * tanH), 0);
      }
    }
    const THREE = { Vector3: V3, MathUtils: { degToRad: (d) => d * Math.PI / 180 } };
    const camera = { fov: 46, aspect: env.W / env.H, position: new V3(0, 38, 150), matrixWorld: {}, quaternion: {},
      getWorldDirection: (v) => v.set(0, 0, -1), updateMatrixWorld() {} };
    const root = { visible: true, parent: null, localToWorld: (v) => v, worldToLocal: (v) => v };
    const group = () => ({ visible: true, parent: root, children: [], localToWorld: (v) => v, worldToLocal: (v) => v });
    const sprite = (w, h, cx, cy, parent) => { const sp = { position: new V3(), scale: { x: w, y: h, set(x, y) { sp.scale.x = x; sp.scale.y = y; } },
      center: { x: cx, y: cy }, visible: true, parent, userData: {}, material: { opacity: 1 } }; if (parent.children) parent.children.push(sp); return sp; };
    const labelGroup = group(), captionGroup = group(), embedGroup = group();
    const _labelShow = new Array(NUM_LAYERS).fill(true);
    const layerLabels = [];
    for (let l = 0; l < NUM_LAYERS; l++) {
      const sp = sprite(LABEL_H * 2.4, LABEL_H, 1, 0.5, labelGroup);
      sp.userData.lit = true; sp.userData.w = sp.scale.x; sp.userData.h = sp.scale.y;
      layerLabels.push(sp);
    }
    const capE = sprite(0.3, 0.026, 0.5, 0.5, captionGroup), capL = sprite(0.3, 0.026, 0.5, 0.5, captionGroup), maskPlate = sprite(0.05, 0.05, 0.5, 0.5, captionGroup);
    capE.position.set(0, -6, 0); capL.position.set(0, 84, 0);
    const tieMat = { opacity: 1 }, tiePhotons = { material: { opacity: 1 } };
    const state = { showLabels: true, selected: null, hover: null };
    const _pt = new V3(), _right = new V3(), _cap = new V3();
    const scene = {}, emph = { primed: true };
    const controls = { update() { env.calls.push('controls'); } };
    const stepEmphasis = () => { env.calls.push('emphasis'); };
    const renderer = { render() { env.calls.push('render'); } };
    const line = () => ({ geometry: { attributes: { position: { needsUpdate: false, end: null, setXYZ(i, x, y, z) { this.end = [i, x, y, z]; env.lineMoves++; } } } } });
  `;
  const epilogue = `
    ;const cam = { ${rects} };
    const promptHost = { ${obstacles} };
    const overlayHost = { ${floats} };
    globalThis.__t = { camera, layerLabels, labelGroup, captionGroup, embedGroup, capE, capL, maskPlate, state, sprite, line, V3,
      placeLabels, settleLabels, renderOnce, labelLayout, labelRects: cam.labelRects, setLabelObstacles: promptHost.setLabelObstacles,
      floatLabel: overlayHost.floatLabel, unfloatLabel: overlayHost.unfloatLabel, promptHost: window.__orreryPromptHost, DY, LABEL_R };
  `;
  vm.runInNewContext(prelude + layout + once + epilogue, ctx, { filename: 'orrery-map-labels.js' });
  const t = ctx.__t;
  return {
    t, env,
    // put the camera `dist` in front of the stack and draw one frame through the hook
    view(dist, eyeY = 38) { t.camera.position.set(0, eyeY, dist); env.calls.length = 0; t.renderOnce(); return plain(t.labelRects()); },
  };
}
// do two [left, top, right, bottom] px rectangles overlap?
const pxOverlap = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
const shownStoreys = (r) => r.storeys.filter((s) => s.shown);
const storeyOverlaps = (r) => { const sh = shownStoreys(r); let n = 0; for (let i = 0; i < sh.length; i++) for (let j = i + 1; j < sh.length; j++) if (pxOverlap(sh[i].rect, sh[j].rect)) n++; return n; };

test('label layout, run: every storey label stays through the normal range, smaller where the storeys are close', () => {
  for (const [W, H] of [[1700, 960], [1920, 1080], [1280, 720]]) {
    const L = loadLabels({ width: W, height: H });
    const full = 0.023 / Math.tan(23 * Math.PI / 180) * 0.5 * H;        // one full-size label, px
    const floor = L.env.minScale;
    assert.ok(floor >= 0.6 && floor <= 0.8, 'the smallest label is still a readable size');
    let sawFull = false, sawShrunk = false, sawThinned = false;
    for (let dist = 120; dist <= 420; dist += 5) {
      const r = L.view(dist);
      const sh = shownStoreys(r);
      const spacing = Math.abs(r.storeys[1].y - r.storeys[0].y);
      assert.equal(storeyOverlaps(r), 0, `${W}x${H}, distance ${dist}: no two shown storey labels overlap`);
      assert.ok(Math.abs(r.gap - full * r.labelScale) < 0.11, 'the reported gap is the height of a label as drawn');
      for (const s of sh) assert.ok(Math.abs((s.rect[3] - s.rect[1]) - full * r.labelScale) < 0.21, 'the sprites really are that size');
      // (0.2 px either side of a boundary is rounding of the reported positions)
      if (spacing >= full + 0.2) { assert.equal(r.labelScale, 1, `distance ${dist}: room for full-size labels`); sawFull = true; }
      if (spacing >= full * floor + 0.2) {
        assert.equal(sh.length, 20, `${W}x${H}, distance ${dist} (${spacing.toFixed(1)} px apart, labels ${full.toFixed(1)} px): all 20 labels, at ${r.labelScale}`);
        if (r.labelScale < 1) sawShrunk = true;
      } else if (spacing < full * floor - 0.2) {
        assert.equal(r.labelScale, floor);
        assert.ok(sh.length < 20 && sh.length >= 10 && r.storeys[0].shown && r.storeys[19].shown, `distance ${dist}: thinned to ${sh.length}`);
        sawThinned = true;
      }
    }
    assert.ok(sawFull && sawShrunk && sawThinned, 'the sweep covers full size, shrunk and thinned views');
    // back to a close view: full size again (the size is not sticky)
    assert.equal(L.view(120).labelScale, 1);
  }
  // one step from the default view, as surveyed: 25.1 px between storeys against 26 px labels at 1700 x 960
  const L = loadLabels();
  const spacingAt = (d) => { const r = L.view(d); return Math.abs(r.storeys[1].y - r.storeys[0].y); };
  let dist = 150;
  while (spacingAt(dist) > 25.1) dist += 0.25;
  const r = L.view(dist);
  assert.equal(shownStoreys(r).length, 20);
  assert.equal(r.labelScale, 0.95);
  // a storey outside the layer window takes no room and is not shown
  for (let l = 0; l < 20; l++) L.t.layerLabels[l].userData.lit = l >= 5 && l <= 9;
  // (the page's writeEmphasis() sets .visible from lit as well; placeLabels() does it here)
  assert.deepEqual(shownStoreys(L.view(dist)).map((s) => s.layer), [5, 6, 7, 8, 9]);
  // labels off: none is shown, and nothing throws
  for (let l = 0; l < 20; l++) L.t.layerLabels[l].userData.lit = true;
  L.t.state.showLabels = false;
  assert.equal(shownStoreys(L.view(dist)).length, 0);
});

test('label layout, run: a floating label and the count badge step aside; the hook frame settles them too', () => {
  const L = loadLabels();
  const t = L.t;
  L.view(150);
  // a label on a leader line whose home is on the L3 storey label, and a badge (no line) on L0
  const on = (l) => { const sp = t.layerLabels[l]; return [sp.position.x - 3, l * t.DY - 0.6, sp.position.z]; };
  const full = t.sprite(0.25, 0.021, 0.5, 0, t.embedGroup), badge = t.sprite(0.03, 0.02, 0.5, 0, t.embedGroup);
  full.position.set(...on(3)); badge.position.set(...on(0));
  full.userData.ink = 0.9;
  const ln = t.line();
  t.floatLabel(full, ln);
  t.floatLabel(badge);                       // overlays.mjs registers the badge like this: no line
  badge.visible = false;
  const clear = (rect, r) => shownStoreys(r).every((s) => !pxOverlap(rect, s.rect)) && r.captions.every((c) => !c || !pxOverlap(rect, c));
  let r = L.view(150);
  assert.deepEqual(L.env.calls, ['controls', 'emphasis', 'render'], 'renderOnce: camera, emphasis, then the frame');
  assert.equal(r.floaters.length, 2);
  assert.ok(r.floaters[0].shown && r.floaters[0].spot > 0, 'home is on a storey label: it moved');
  assert.ok(clear(r.floaters[0].rect, r), `the label covers no storey label or caption: ${JSON.stringify(r.floaters[0])}`);
  assert.ok(L.env.lineMoves >= 1 && ln.geometry.attributes.position.end[0] === 1 && ln.geometry.attributes.position.needsUpdate, 'the leader line ends at the label');
  assert.ok(!r.floaters[1].shown && r.floaters[1].spot === 0, 'a hidden badge is not placed');
  // something is selected: overlays.mjs swaps the label for the badge
  full.visible = false; badge.visible = true;
  const home = badge.position.clone();
  // where it would be drawn without the layout: on the L0 label
  const l0 = r.storeys[0].rect;
  r = L.view(150);
  assert.ok(r.floaters[1].shown && r.floaters[1].spot > 0, 'the badge was on L0: it stepped aside');
  assert.ok(clear(r.floaters[1].rect, r), `the badge covers no storey label: ${JSON.stringify(r.floaters[1])} L0 ${JSON.stringify(l0)}`);
  assert.ok(!badge.position.equals(home));
  assert.ok(Math.hypot(badge.position.x - home.x, badge.position.y - home.y) < 25, 'and it stays near its cluster');
  // with the storey labels off its home is free again
  t.state.showLabels = false;
  r = L.view(150);
  assert.equal(r.floaters[1].spot, 0);
  assert.ok(Math.hypot(badge.position.x - home.x, badge.position.y - home.y) < 1e-9);
  t.state.showLabels = true;
  // prompt mode's hand-over: its frame callback runs inside the hook frame, before the labels are settled, and a
  // row it places on the mask plate sends the plate to the caption's other side
  const row = t.sprite(0.2, 0.021, 0.5, 0.5, t.embedGroup);
  t.setLabelObstacles(() => [row]);
  t.promptHost.onFrame = () => { L.env.calls.push('prompt'); row.position.copy(t.maskPlate.position); };
  r = L.view(150);
  assert.deepEqual(L.env.calls, ['controls', 'emphasis', 'prompt', 'render'], 'the hook frame runs prompt mode\'s frame like a page frame');
  assert.equal(r.plateSide, -1, 'settled in the same frame: the plate gave way');
  assert.equal(r.others.length, 1);
  assert.ok(!pxOverlap(r.mask, r.others[0].rect));
  t.promptHost.onFrame = null;
  t.setLabelObstacles(null);
  row.visible = false;
  assert.equal(L.view(150).plateSide, 1);
  // unfloat: gone from the layout
  t.unfloatLabel(badge); t.unfloatLabel(full);
  assert.equal(L.view(150).floaters.length, 0);
  // the page's two frame paths settle in the same order
  const m = moduleBlock().replace(/\r\n/g, '\n');
  const once = m.slice(m.indexOf('function renderOnce(moveCamera = true) {'), m.indexOf('function camStop() {'));
  assert.match(once, /placeLabels\(\);[\s\S]*stepEmphasis\(0\);[\s\S]*if \(promptFrame\) promptFrame\(\);\n\s*settleLabels\(\);\n\s*renderer\.render\(scene, camera\);/);
  const ov = fs.readFileSync(path.join(path.dirname(INDEX), 'overlays.mjs'), 'utf8').replace(/\r\n/g, '\n');
  assert.match(ov, /if \(host\.floatLabel\) host\.floatLabel\(badge\);/);
  assert.match(ov, /for \(const c of clusters\) if \(host\.unfloatLabel\) host\.unfloatLabel\(c\.badge\);/);
});
// The timeline's playhead code (setScrub, glideTo, togglePlay, the Live control), cut out of the module. There is
// no timer and no animation frame in the context: anything that tried to start one would throw.
function loadTimeline(opts = {}) {
  const m = moduleBlock().replace(/\r\n/g, '\n');
  const cut = (from, to) => {
    const a = m.indexOf(from), b = m.indexOf(to, a);
    assert.ok(a >= 0 && b > a, `the module no longer contains ${from} ... ${to}`);
    return m.slice(a, b);
  };
  const head = cut('const tlScrubEl = ', "{\n  const cv = document.getElementById('tl-canvas');");
  const play = cut('function updatePlayBtn() {', "document.getElementById('tl-speed').onchange");
  const env = { els: {}, applies: 0, renders: 0, writes: 0, nowMs: 0 };
  const byId = (id) => (env.els[id] ||= (() => {
    const el = { id, value: '', title: '', disabled: false, attrs: {}, classes: new Set(), onclick: null, _text: '' };
    Object.defineProperty(el, 'textContent', { get: () => el._text, set: (v) => { el._text = String(v); env.writes++; } });
    el.classList = { toggle(c, on) { if (on) el.classes.add(c); else el.classes.delete(c); } };
    el.setAttribute = (k, v) => { el.attrs[k] = String(v); };
    return el;
  })());
  const ctx = {
    env, liveFollowState: P.liveFollowState, keepPin: P.keepPin,
    performance: { now: () => env.nowMs }, document: { getElementById: byId },
  };
  const ids = opts.ids || ['a', 'b', 'c'];
  const prelude = `
    const state = { index: ${JSON.stringify(ids.map((id) => ({ id })))}, scrubT: ${ids.length - 1}, playing: false, reduceMotion: ${!!opts.reduceMotion}, playRate: 1 };
    function applyTimelinePosition() { env.applies++; }
    function requestRender() { env.renders++; }
  `;
  const epilogue = `
    ;globalThis.__t = { state, setScrub, glideTo, togglePlay, goLive, renderLiveBtn, updatePlayBtn, stepPrev, stepNext, liveState, LIVE_BTN,
      get glide() { return glide; }, get pin() { return snapPin; },
      hold(id) { snapPin = id; setScrub(state.index.findIndex((e) => e.id === id)); },      // what __orreryCam.setSnapshot does
      // the frame loop's glide step at progress u (drawFrame): the last one clears the glide first
      glideStep(u) { const g = glide; if (u >= 1) glide = null; setScrub(g.from + (g.to - g.from) * u); },
      // what the snapshot loader does when the index is rebuilt with nextIds
      reload(nextIds, remap) {
        const prevIds = state.index.map((e) => e.id);
        if (glide) { state.scrubT = glide.to; glide = null; }
        const pos = remap(prevIds, nextIds, state.scrubT, snapPin);
        if (!pos.pinned) snapPin = null;
        state.index = nextIds.map((id) => ({ id }));
        setScrub(pos.t, true);
        return pos;
      } };
  `;
  vm.runInNewContext(prelude + head + play + epilogue, ctx, { filename: 'orrery-map-timeline.js' });
  const t = ctx.__t;
  const btn = byId('btn-live');
  return { t, env, btn, chip: () => ({ text: btn.textContent, pressed: btn.attrs['aria-pressed'], lit: btn.classes.has('active'), title: btn.title }) };
}
const LIVE_ON = { text: '● Live', pressed: 'true', lit: true }, LIVE_OFF = { text: '↩ Live', pressed: 'false', lit: false };
const chipIs = (L, want, why) => { const c = L.chip(); assert.deepEqual({ text: c.text, pressed: c.pressed, lit: c.lit }, want, why); };

test('liveFollowState: live only on the newest snapshot, not playing and not held', () => {
  assert.equal(P.liveFollowState(3, 2, false, false), 'live');
  assert.equal(P.liveFollowState(3, 2 - 5e-4, false, false), 'live', "remapScrub's tolerance: this position is followed");
  assert.equal(P.liveFollowState(3, 1.99, false, false), 'away');
  assert.equal(P.liveFollowState(3, 0, false, false), 'away');
  assert.equal(P.liveFollowState(3, 2, true, false), 'away', 'Morph is playing');
  assert.equal(P.liveFollowState(3, 2, false, true), 'away', 'held by setSnapshot, also on the newest');
  assert.equal(P.liveFollowState(1, 0, false, false), 'live', 'one snapshot: it is the newest');
  for (const n of [0, null, undefined, NaN, -1]) assert.equal(P.liveFollowState(n, 0, false, false), 'none');
  assert.equal(P.liveFollowState(3, NaN, false, false), 'away');
  // agreement with the loader: whatever is 'live' is followed when a checkpoint arrives, whatever is 'away' is not
  for (const t of [0, 0.5, 1, 1.5, 1.9985, 1.9995, 2]) {
    assert.equal(P.remapScrubPinned(['a', 'b', 'c'], ['a', 'b', 'c', 'd'], t, null).follow, P.liveFollowState(3, t, false, false) === 'live', `position ${t}`);
  }
});

test('Live control: the chip says following, playing, scrubbed back or held', () => {
  const L = loadTimeline();
  chipIs(L, LIVE_ON, 'the page opens on the newest snapshot');
  assert.match(L.chip().title, /^Following the newest snapshot.*\(L\)$/);
  // Morph playback (it restarts from the first snapshot, as before)
  L.t.togglePlay();
  assert.equal(L.t.state.playing, true); assert.equal(L.t.state.scrubT, 0);
  chipIs(L, LIVE_OFF, 'playing');
  assert.match(L.chip().title, /^Back to the newest snapshot.*stops Morph playback \(L\)$/);
  L.t.setScrub(1.4);
  chipIs(L, LIVE_OFF);
  L.t.togglePlay();                          // paused in the middle
  chipIs(L, LIVE_OFF, 'paused away from the newest');
  // scrubbed: back is away, the last snapshot is live again
  L.t.setScrub(2); chipIs(L, LIVE_ON, 'dragged to the newest');
  L.t.setScrub(1); chipIs(L, LIVE_OFF, 'scrubbed back');
  L.t.stepNext(); chipIs(L, LIVE_ON, 'gliding to the newest: following already');
  L.t.glideStep(1);
  chipIs(L, LIVE_ON);
  L.t.stepPrev(); chipIs(L, LIVE_OFF, 'gliding away from it');
  L.t.glideStep(1);
  // held on the newest snapshot (setSnapshot): a new checkpoint would not be followed, and the chip says so
  L.t.hold('c');
  assert.equal(L.t.state.scrubT, 2);
  chipIs(L, LIVE_OFF, 'held');
  L.t.setScrub(1.5);                         // moving off it releases the hold
  assert.equal(L.t.pin, null);
  L.t.setScrub(2); chipIs(L, LIVE_ON);
  // the chip is rewritten only when its state changes
  const writes = L.env.writes;
  L.t.setScrub(2); L.t.renderLiveBtn(); L.t.updatePlayBtn(); L.t.renderLiveBtn();
  assert.equal(L.env.writes - writes, 1, 'only the play button rewrote its own text');
  // no snapshot at all
  const E = loadTimeline({ ids: [] });
  assert.equal(E.btn.disabled, true); assert.equal(E.chip().pressed, 'false');
  assert.equal(E.t.goLive(), false);
});

test('Live control: pressing it stops Morph, releases the hold and glides to the newest snapshot', () => {
  const L = loadTimeline();
  // already live: nothing happens, nothing is drawn
  assert.equal(L.btn.onclick, L.t.goLive, 'the chip is the button');
  assert.equal(L.t.goLive(), false);
  assert.deepEqual([L.env.applies, L.env.renders], [0, 0]);
  // while Morph plays
  L.t.togglePlay(); L.t.setScrub(0.7);
  const before = [L.env.applies, L.env.renders];
  assert.equal(L.btn.onclick(), true);
  assert.equal(L.t.state.playing, false, 'Morph stopped');
  assert.equal(L.env.els['btn-play'].textContent, '▶ Morph');
  assert.deepEqual({ from: L.t.glide.from, to: L.t.glide.to }, { from: 0.7, to: 2 }, 'the page\'s own glide, to the last index');
  assert.deepEqual([L.env.applies - before[0], L.env.renders - before[1]], [0, 1], 'one frame request: the glide draws the rest');
  chipIs(L, LIVE_ON, 'on its way: following');
  L.t.glideStep(0.5); chipIs(L, LIVE_ON);
  L.t.glideStep(1);
  assert.equal(L.t.state.scrubT, 2); assert.equal(L.t.glide, null);
  // a second press during the glide does not restart it
  L.t.setScrub(0); L.t.goLive();
  const g = L.t.glide;
  assert.equal(L.t.goLive(), false); assert.equal(L.t.glide, g);
  L.t.glideStep(1);
  // from a held snapshot: the hold goes
  L.t.hold('a'); chipIs(L, LIVE_OFF);
  L.t.goLive();
  assert.equal(L.t.pin, null);
  assert.equal(L.t.glide.to, 2);
  L.t.glideStep(1);
  // held on the newest itself: no distance to glide, the hold still goes, and it is live
  L.t.hold('c'); chipIs(L, LIVE_OFF);
  assert.equal(L.t.goLive(), true);
  assert.equal(L.t.pin, null); assert.equal(L.t.glide, null);
  chipIs(L, LIVE_ON);
  // reduced motion: a jump
  const R = loadTimeline({ reduceMotion: true });
  R.t.setScrub(0);
  R.t.goLive();
  assert.equal(R.t.glide, null); assert.equal(R.t.state.scrubT, 2);
  chipIs(R, LIVE_ON);
});

test('Live control: after Live a new checkpoint is followed; away or held it is not', () => {
  // pressed, and the glide has landed
  let L = loadTimeline();
  L.t.togglePlay(); L.t.setScrub(1.2);
  L.t.goLive(); L.t.glideStep(1);
  let pos = L.t.reload(['a', 'b', 'c', 'd'], P.remapScrubPinned);
  assert.deepEqual(plain(pos), { t: 3, follow: true, pinned: false });
  assert.equal(L.t.state.scrubT, 3); chipIs(L, LIVE_ON, 'still following, on the new one');
  // pressed, and the checkpoint arrives while the glide is in flight
  L = loadTimeline();
  L.t.setScrub(0); L.t.goLive(); L.t.glideStep(0.3);
  pos = L.t.reload(['a', 'b', 'c', 'd'], P.remapScrubPinned);
  assert.equal(pos.follow, true); assert.equal(L.t.state.scrubT, 3); chipIs(L, LIVE_ON);
  // and a second one after that
  assert.equal(L.t.reload(['a', 'b', 'c', 'd', 'e'], P.remapScrubPinned).follow, true);
  assert.equal(L.t.state.scrubT, 4);
  // not pressed: scrubbed back keeps its place, and the toast names the way back
  L = loadTimeline();
  L.t.setScrub(1);
  pos = L.t.reload(['a', 'b', 'c', 'd'], P.remapScrubPinned);
  assert.deepEqual(plain(pos), { t: 1, follow: false, pinned: false });
  chipIs(L, LIVE_OFF);
  assert.match(P.toastText('new_keep', { label: 'd' }), /↩ Live \(L\)/);
  L.t.goLive(); L.t.glideStep(1);
  assert.equal(L.t.state.scrubT, 3);
  // held on what was the newest: stays, until Live
  L = loadTimeline();
  L.t.hold('c');
  pos = L.t.reload(['a', 'b', 'c', 'd'], P.remapScrubPinned);
  assert.equal(pos.pinned, true); assert.equal(L.t.state.scrubT, 2); chipIs(L, LIVE_OFF);
  L.t.goLive(); L.t.glideStep(1);
  assert.equal(L.t.reload(['a', 'b', 'c', 'd', 'e'], P.remapScrubPinned).follow, true);
});

test('Live control: the L key, the markup and the wiring', () => {
  const body = el('BODY'), canvas = el('CANVAS', {}, body);
  assert.equal(P.keyAction(key('l', body)), 'live');
  assert.equal(P.keyAction(key('L', canvas)), 'live');
  assert.equal(P.keyAction(key('l', el('BUTTON', {}, body))), 'live', 'a letter cannot activate a button');
  // never while typing
  for (const t of [el('INPUT', { type: 'text' }, body), el('TEXTAREA', {}, body), el('SELECT', {}, body), el('DIV', { contenteditable: 'true' }, body),
    el('DIV', {}, body, { isContentEditable: true }), el('SPAN', {}, el('DIV', { role: 'textbox' }, body))]) {
    assert.equal(P.keyAction(key('l', t)), null, `L in ${t.tagName} is a letter`);
    assert.equal(P.keyAction(key('L', t)), null);
  }
  assert.equal(P.keyAction(key('l', body, { repeat: true })), null, 'holding L does nothing more');
  for (const mod of ['ctrlKey', 'metaKey', 'altKey', 'isComposing']) assert.equal(P.keyAction(key('l', body, { [mod]: true })), null, `${mod}+L is the browser's`);
  // the other keys are what they were
  assert.equal(P.keyAction(key('h', body)), 'hud'); assert.equal(P.keyAction(key('a', body)), 'arch'); assert.equal(P.keyAction(key('t', body)), 'signals');
  assert.equal(P.keyAction(key(' ', body)), 'play');
  const m = moduleBlock().replace(/\r\n/g, '\n');
  assert.match(m, /case 'live': if \(!archIsOpen\(\) && !brainIsOpen\(\)\) goLive\(\); break;/);   // not under an open dialog
  // markup: in the timeline's controls, under ▶ Morph, drawn live before the script runs
  const page = html.replace(/\r\n/g, '\n');
  const bar = page.slice(page.indexOf('<footer id="timeline-bar"'), page.indexOf('</footer>'));
  assert.match(bar, /id="btn-play"[\s\S]*<div class="row">\s*<select id="tl-speed"[\s\S]*<\/select>\s*<button class="btn active" id="btn-live" aria-pressed="true" title="Following the newest snapshot[^"]*\(L\)">● Live<\/button>\s*<\/div>/);
  const L = loadTimeline();
  assert.equal(L.chip().title, bar.match(/id="btn-live"[^>]* title="([^"]+)"/)[1], 'the title in the markup is the one the code writes');
  for (const st of ['live', 'away', 'none']) assert.match(L.t.LIVE_BTN[st].title, /\(L\)$/, 'every state names the key');
  // every place the state can change rewrites the chip: playhead moves, a glide starting, play / pause, the slider
  const fnBody = (name) => { const a = m.indexOf(`function ${name}(`); return m.slice(a, m.indexOf('\n}\n', a)); };
  for (const name of ['setScrub', 'glideTo', 'updatePlayBtn']) assert.match(fnBody(name), /renderLiveBtn\(\);/, name);
  assert.match(m, /getElementById\('tl-scrub'\)\.oninput = \(e\) => \{[\s\S]{0,400}?applyTimelinePosition\(state\.scrubT, false\);\n\s*renderLiveBtn\(\);\n\};/);
  // no loop of its own
  const live = m.slice(m.indexOf('const LIVE_BTN = {'), m.indexOf('function glideTo(target) {')) + fnBody('goLive');
  assert.doesNotMatch(live, /setInterval|setTimeout|requestAnimationFrame|requestRender/);
  // it fits: the second row of the controls is the select and the chip, and the select gives way
  const css = page.slice(page.indexOf('<style>'), page.indexOf('</style>'));
  assert.match(css, /#tl-speed \{[^}]*flex: 1 1 0; width: 0; min-width: 0;\s*\}/, 'the select takes what the chip leaves: the controls are no wider than the row above');
  assert.match(css, /\.tl-controls #btn-live \{ flex: none; min-width: 62px;[^}]*white-space: nowrap; \}/);
});

test('pickFloatSpot: a label whose home is out of view is not pulled in on top of another label', () => {
  const bounds = { x0: -1, y0: -0.8, x1: 1, y1: 1 };            // a panel covers the bottom tenth of the view
  const w = 0.03, h = 0.04, out = {};
  const home = { x: 0, y: -0.99 };                              // under the panel
  // the only spots inside the bounds (7 heights up) all lie on a caption: stay home
  const caption = [{ x0: -0.4, y0: -0.78, x1: 0.4, y1: -0.6 }];
  assert.equal(P.pickFloatSpot(home, w, h, caption, 1, bounds, 0, 0.005, 0.005, out), 0);
  assert.ok(out.y0 === home.y && Math.abs(out.x0 - (home.x - w / 2)) < 1e-12, 'the rectangle is the one at home');
  // a previous spot that is blocked now does not hold it there either
  const blocked = P.FLOAT_SPOTS.findIndex((sp) => sp[0] === 0 && sp[1] === 7);
  assert.ok(blocked > 0);
  assert.equal(P.pickFloatSpot(home, w, h, caption, 1, bounds, blocked, 0.005, 0.005, out), 0);
  // with room in view (a narrower caption) it does come into view, clear of the caption
  const narrow = [{ x0: -0.4, y0: -0.78, x1: -0.01, y1: -0.6 }];
  const spot = P.pickFloatSpot(home, w, h, narrow, 1, bounds, 0, 0.005, 0.005, out);
  assert.ok(spot > 0 && out.y0 >= bounds.y0 && !P.rectsOverlap(out, narrow[0], 0.005, 0.005));
  // a home in view with no free spot still takes the spot that covers the fewest (unchanged)
  const wall = [{ x0: -1, y0: -1, x1: 1, y1: 1 }];
  const inView = P.pickFloatSpot({ x: 0, y: 0 }, w, h, wall, 1, bounds, 0, 0.005, 0.005, out);
  assert.equal(inView, 0);
});

test('A positive rolling share cannot conceal a current solo sync or override a missing counter', () => {
  const data = { ...LOCAL, global_tokens_committed: 700, recent_syncs: [
    { version: 254, global_tokens_seen: 700, main_tokens: 10, remote_tokens: 0 },
  ] };
  assert.equal(P.hudStrings(data).a.text, 'v254 · Main only');
  for (const changes of [{version:253}, {global_tokens_seen:600}, {remote_tokens:null}, {remote_tokens:5}]) {
    assert.doesNotMatch(P.hudStrings({...data, recent_syncs:[{...data.recent_syncs[0],...changes}]}).a.text, /Main only/);
  }
});

test('parseScaleMode normalises auto vs global locked timeline modes', () => {
  assert.equal(P.parseScaleMode(undefined), 'auto');
  assert.equal(P.parseScaleMode(null), 'auto');
  assert.equal(P.parseScaleMode('auto'), 'auto');
  assert.equal(P.parseScaleMode(''), 'auto');
  assert.equal(P.parseScaleMode('global'), 'global');
  assert.equal(P.parseScaleMode('LOCKED'), 'global');
  assert.equal(P.parseScaleMode(true), 'global');
  assert.equal(P.parseScaleMode(false), 'auto');
});

test('computeTimelineScaleRanges locks energy, delta, head, tap, and rib scales across snapshots', () => {
  assert.equal(P.computeTimelineScaleRanges([]), null);
  const mkSnap = (eMean, eP95, eP99, dMean, dP95, deltaTok, qNorm, vGain, ribNorm) => ({
    delta_tokens: deltaTok,
    global_stats: {
      neuron_energy_mean: eMean,
      neuron_energy_p95: eP95,
      neuron_energy_p99: eP99,
      neuron_delta_mean: dMean,
      neuron_delta_p95: dP95,
    },
    layers: [
      {
        value_resid_gain: 1.0,
        mlp: { gate_norm_mean: ribNorm, up_norm_mean: ribNorm, down_norm_mean: ribNorm },
        q_heads: [{ on: qNorm, qn: qNorm, qd: dMean, od: dMean }],
        kv_heads: [{ kn: qNorm, vn: qNorm, kd: dMean, vd: dMean }],
      },
      {
        value_resid_gain: vGain,
        mlp: { gate_norm_mean: ribNorm * 1.2, up_norm_mean: ribNorm, down_norm_mean: ribNorm },
        q_heads: [{ on: qNorm * 2, qn: qNorm * 2, qd: dP95, od: dP95 }],
        kv_heads: [{ kn: qNorm * 2, vn: qNorm * 2, kd: dP95, vd: dP95 }],
      },
    ],
  });
  // Snapshot 0 has delta_tokens=0 (no prior baseline): its tiny proxy delta must not drag down global deltaMin/qdLo.
  const s0 = mkSnap(4.2, 4.6, 4.8, 0.01, 0.02, 0, 1.0, 1.5, 2.0);
  const s1 = mkSnap(6.8, 7.6, 8.0, 0.50, 0.70, 500_000_000, 3.0, 4.25, 5.0);
  const r = P.computeTimelineScaleRanges([s0, s1]);
  assert.ok(r);
  assert.ok(Math.abs(r.energyMin - (4.2 - 2.5 * 0.4)) < 1e-9);
  assert.equal(r.energyMax, 8.0);
  assert.ok(Math.abs(r.deltaMin - (0.50 - 2.2 * 0.20)) < 1e-9, 'deltaMin excludes baseline-less snapshot 0');
  assert.ok(Math.abs(r.deltaMax - (0.50 + 2.0 * 0.20)) < 1e-9);
  assert.equal(r.headRange.onLo, 1.0);
  assert.equal(r.headRange.onHi, 6.0);
  assert.equal(r.tapMaxGain, 4.25);
  assert.ok(Math.abs(r.ribHi - 6.0) < 1e-9);
  assert.ok(r.headRange.qdLo >= 0.50 - 1e-9, 'head qdLo excludes baseline-less snapshot 0');
});
