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
  assert.match(P.toastText('new_keep', { label: '2.6B' }), /position is kept/);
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
    { sl: 0, sh: 1, dl: 1, dk: 'V', dh: 3, s: 0.02 },                    // ok, ds defaults to 0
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
  assert.equal(s.circuits[1].ds, 0);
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
