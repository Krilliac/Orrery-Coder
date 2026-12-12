// Tests of "Compare checkpoints" in prompt mode (orrery-zero/ops/neural_map/prompt_mode.js): the pure wording and
// ordering helpers, and the page itself booted against a small DOM, three.js and server stub. What matters to a
// user is exercised without a browser: the table and timeline-marker states, the "first observed pass" label with
// later regressions kept, what a click on a result runs, cancel, and that following a job draws no 3-D frame.
// Timers are captured, not run: a test fires the poll itself, so nothing here waits on a clock.
//
// Run: node --test orrery/tests/js/prompt_mode_compare.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(HERE, '..', '..', '..', 'orrery-zero', 'ops', 'neural_map', 'prompt_mode.js');
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'orrery-prompt-compare-'));
const tmpFile = path.join(tmpDir, 'prompt_mode.mjs');
fs.writeFileSync(tmpFile, fs.readFileSync(SRC, 'utf8'));
const P = await import(pathToFileURL(tmpFile).href);
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

// ---- results as the server sends them -----------------------------------------------------------------------
const probeBody = (rank, p) => ({
  prompt_tokens: 3, prompt_tokens_full: 3, truncated: false,
  target: { id: 9, text: '·a', n_tokens: 1, first_token_only: false },
  rank, p, ties: 0, nonfinite_streams: [], competitor: { id: 4, text: '·b', p: rank === 0 ? 0.2 : 0.6 },
  top: [{ id: rank === 0 ? 9 : 4, text: rank === 0 ? '·a' : '·b', p: rank === 0 ? p : 0.6, target: rank === 0 }, { id: 7, text: 'x', p: 0.05, target: false }],
  streams: [{ stream: 0, after_layer: -1, rank: 5, p: 0.01, top_id: 1, top_text: 'q', top_p: 0.2 }],
  first_lead_stream: rank === 0 ? 1 : null, stable_lead_stream: rank === 0 ? 2 : null, lens_matches_output: true,
});
const genBody = (text, matched = null) => ({
  prompt_tokens: 3, prompt_tokens_full: 3, truncated: false, text, n_tokens: text ? text.split(' ').length : 0,
  stop_reason: 'max_new_tokens', stop_token_included: false, decoding: 'greedy', decode: 'kv_cache', decode_reason: null, matched,
});
const TIMING = { load_s: 7.1, tokenize_s: 0.001, forward_s: 0.4, lens_s: 0.1, total_s: 7.6, threads: 4, device: 'cpu', precision: 'bf16' };
const TOKENS = { a: 1e6, b: 2e6, c: 3e6, d: 4e6, e: 5e6 };
function result(name, how, extra = {}) {
  const base = { name, snapshot_id: `export_${name}`, global_tokens: name in TOKENS ? TOKENS[name] : null, step: 1, val_loss: 2, state: 'pending', cached: false, pass: null, error: null };
  if (how === 'pass') Object.assign(base, { state: 'done', pass: true, probe: probeBody(0, 0.7), timing: TIMING });
  else if (how === 'fail') Object.assign(base, { state: 'done', pass: false, probe: probeBody(3, 0.04), timing: TIMING });
  else if (how === 'error') Object.assign(base, { state: 'error', error: 'not enough free RAM to load it' });
  else base.state = how;                       // pending | running | skipped
  return Object.assign(base, extra);
}
const results = (spec) => Object.entries(spec).map(([name, how]) => result(name, how));

// ---- pure helpers ---------------------------------------------------------------------------------------------
test('token counts and verdicts are worded once', () => {
  assert.equal(P.fmtTokens(4.28e9), '4.28B');
  assert.equal(P.fmtTokens(12.5e6), '12.5M');
  assert.equal(P.fmtTokens(340e6), '340M');
  assert.equal(P.fmtTokens(34000), '34k');
  assert.equal(P.fmtTokens(12), '12');
  assert.equal(P.fmtTokens(null), 'unknown');
  assert.equal(P.cmpVerdict(result('a', 'pass')), 'pass');
  assert.equal(P.cmpVerdict(result('a', 'fail')), 'fail');
  assert.equal(P.cmpVerdict(result('a', 'error')), 'error');
  assert.equal(P.cmpVerdict(result('a', 'running')), 'running');
  assert.equal(P.cmpVerdict(result('a', 'skipped')), 'skipped');
  assert.equal(P.cmpVerdict(result('a', 'pending')), 'pending');
  assert.equal(P.cmpVerdict({ state: 'done', pass: null }), 'error', 'done without a verdict is not a fail');
  assert.equal(P.cmpVerdict(undefined), 'pending');
});

test('the first observed pass is bracketed by the fail before it', () => {
  const rs = results({ a: 'fail', b: 'fail', c: 'pass', d: 'pass' });
  assert.deepEqual(P.compareSummary(rs), { total: 4, tested: 4, passed: 2, failed: 2, untested: 0, first: 2, prev: 1, gap: 0, regressions: [] });
  const text = P.compareSummaryText(rs);
  assert.equal(text, 'First observed pass between 2.0M and 3.0M tokens (fails at b, passes at c). Resolution is limited to the saved checkpoints.');
});

test('a later regression stays in the summary, the marks and the rows', () => {
  const rs = results({ a: 'fail', b: 'pass', c: 'fail', d: 'pass', e: 'fail' });
  const s = P.compareSummary(rs);
  assert.equal(s.first, 1);
  assert.equal(s.prev, 0);
  assert.deepEqual(s.regressions, [2, 4]);
  const text = P.compareSummaryText(rs);
  assert.match(text, /^First observed pass between 1\.0M and 2\.0M tokens \(fails at a, passes at b\)\./);
  assert.match(text, /Later regressions: fails again at 3\.0M tokens, 5\.0M tokens\./);
  const marks = P.compareMarks(rs);
  assert.deepEqual(marks.map((m) => m.state), ['fail', 'pass', 'fail', 'pass', 'fail'], 'no fail is hidden once a pass was seen');
  assert.deepEqual(marks.map((m) => m.first), [false, true, false, false, false]);
  assert.deepEqual(marks.map((m) => m.prev), [true, false, false, false, false]);
  assert.deepEqual(marks.map((m) => m.regression), [false, false, true, false, true]);
  assert.deepEqual(marks.map((m) => [m.id, m.tokens]), [['export_a', 1e6], ['export_b', 2e6], ['export_c', 3e6], ['export_d', 4e6], ['export_e', 5e6]]);
  assert.deepEqual(rs.map((r, i) => P.compareRow(r, i, s).tag), ['last fail before it', 'first observed pass', 'regression', '', 'regression']);
});

test('the summary never claims more than was observed', () => {
  // a pass at the earliest tested checkpoint: no bracket
  assert.equal(P.compareSummaryText(results({ a: 'pass', b: 'pass' })),
    'First observed pass at 1.0M tokens (a), the earliest tested checkpoint: no earlier fail was observed. Resolution is limited to the saved checkpoints.');
  // nothing passes
  assert.equal(P.compareSummaryText(results({ a: 'fail', b: 'fail', c: 'fail' })), 'No pass observed: all 3 tested checkpoints fail.');
  assert.equal(P.compareSummaryText(results({ a: 'fail' })), 'No pass observed: the one tested checkpoint fails.');
  // a checkpoint without a verdict between the fail and the pass widens the bracket, and says so
  const gap = results({ a: 'fail', b: 'error', c: 'pass' });
  assert.deepEqual([P.compareSummary(gap).first, P.compareSummary(gap).prev, P.compareSummary(gap).gap], [2, 0, 1]);
  assert.match(P.compareSummaryText(gap), /between 1\.0M and 3\.0M tokens \(fails at a, passes at c\)\. 1 checkpoint between them has no verdict, so the first pass may be earlier\./);
  assert.match(P.compareSummaryText(gap), /1 of 3 checkpoints not tested\.$/);
  // untested checkpoints before a first pass with no fail
  assert.match(P.compareSummaryText(results({ a: 'error', b: 'skipped', c: 'pass' })), /no earlier fail was observed\. 2 earlier checkpoints have no verdict\./);
  // a job still running is provisional
  assert.equal(P.compareSummaryText(results({ a: 'pending', b: 'pending' }), true), 'No checkpoint tested yet.');
  assert.match(P.compareSummaryText(results({ a: 'fail', b: 'running', c: 'pending' }), true), /^So far: no pass observed: the one tested checkpoint fails\. 2 of 3 checkpoints not tested yet\.$/);
  assert.match(P.compareSummaryText(results({ a: 'fail', b: 'pass', c: 'pending' }), true), /^So far: First observed pass between/);
  assert.equal(P.compareSummaryText([], false), 'No checkpoint was tested.');
  // checkpoints without a token count are named instead
  const named = [result('x', 'fail'), result('y', 'pass')];
  assert.match(P.compareSummaryText(named), /^First observed pass between checkpoints x and y \(token counts unknown\)\./);
  // wording: "first observed pass", never "learned"
  for (const spec of [{ a: 'fail', b: 'pass' }, { a: 'pass' }, { a: 'fail', b: 'pass', c: 'fail' }]) {
    const text = P.compareSummaryText(results(spec));
    assert.match(text, /[Ff]irst observed pass/);
    assert.doesNotMatch(text, /learn/i);
    assert.match(text, /Resolution is limited to the saved checkpoints\./);
  }
});

test('timeline marks: green pass, red fail, grey for everything without a verdict', () => {
  const rs = results({ a: 'fail', b: 'error', c: 'running', d: 'pending', e: 'skipped' });
  assert.deepEqual(P.compareMarks(rs).map((m) => m.state), ['fail', 'untested', 'untested', 'untested', 'untested']);
  assert.ok(P.compareMarks(rs).every((m) => !m.first && !m.prev && !m.regression));
  const none = [result('x', 'pass')];
  assert.deepEqual(P.compareMarks(none), [{ id: 'export_x', name: 'x', tokens: null, state: 'pass', first: true, prev: false, regression: false }]);
  assert.deepEqual(P.compareMarks(null), []);
  // the key changes exactly when a mark does: a poll that brings nothing new redraws nothing
  const k0 = P.marksKey(P.compareMarks(rs));
  assert.equal(P.marksKey(P.compareMarks(results({ a: 'fail', b: 'error', c: 'pending', d: 'running', e: 'pending' }))), k0, 'untested is untested');
  assert.notEqual(P.marksKey(P.compareMarks(results({ a: 'fail', b: 'error', c: 'pass', d: 'pending', e: 'skipped' }))), k0);
  assert.equal(P.marksKey(null), '');
});

test('table rows: probe numbers, a greedy answer, an error', () => {
  const rs = [result('a', 'fail'), result('b', 'pass', { cached: true }), result('c', 'error'), result('d', 'running'), result('e', 'skipped')];
  const s = P.compareSummary(rs);
  const [fail, pass, err, running, skipped] = rs.map((r, i) => P.compareRow(r, i, s));
  assert.deepEqual([fail.name, fail.tokens, fail.verdict, fail.word], ['a', '1.0M', 'fail', 'FAIL']);
  assert.equal(fail.detail, 'rank 4 · p 4.0% · top “·b” 60%');
  assert.equal(fail.lead, 'never');
  assert.match(fail.full, /target “·a” \(id 9\): rank 4, probability 0\.04; strongest competitor “·b” \(id 4\) at 0\.6/);
  assert.equal(pass.detail, 'rank 1 · p 70% · next “·b” 20%');
  assert.equal(pass.lead, 'L0, kept from L1');
  assert.equal(pass.word, 'PASS');
  assert.match(pass.timing, /^7\.6 s \(load 7\.1 s, forward 0\.40 s\), from the cache$/);
  // timings and the cache are text of the row (sub), not a tooltip; a plain result has no notes
  assert.equal(pass.sub, '7.6 s (load 7.1 s, forward 0.40 s), from the cache');
  assert.deepEqual([fail.notes, pass.notes, fail.sub], [[], [], '7.6 s (load 7.1 s, forward 0.40 s)']);
  assert.deepEqual([err.verdict, err.word, err.detail, err.lead], ['error', 'no verdict', 'not enough free RAM to load it', '']);
  // an error is shown whole, however long: it is the only reason the checkpoint has no verdict
  const long = `the prompt is 600 tokens for this checkpoint's tokenizer; the limit is 512. It is not cut for a comparison (the cut would remove the end of the prompt): shorten the prompt`;
  const longRow = P.compareRow(result('c', 'error', { error: long }), 2, s);
  assert.deepEqual([longRow.detail, longRow.full, longRow.notes, longRow.sub], [long, '', [], '']);
  assert.deepEqual([running.word, skipped.word, P.compareRow(result('x', 'pending'), 9, s).word], ['running…', 'not run', 'waiting']);
  // generated answers: clipped in the cell, whole in the tooltip, and labelled greedy
  const g = P.compareRow(result('a', 'pending', { state: 'done', pass: true, generated: genBody('line one\nreturn a + b and more and more and more', 'return a + b'), timing: { ...TIMING, generate_s: 2, forward_s: undefined } }), 0, s);
  assert.equal(g.detail, '“line one⏎return a + b and mor…”');
  assert.equal(g.full, 'line one\nreturn a + b and more and more and more');
  assert.equal(g.sub, '11 tokens, stopped by max_new_tokens, matched “return a + b” · 7.6 s (load 7.1 s, generate 2.00 s)');
  assert.match(g.timing, /generate 2\.00 s/);
  assert.equal(P.compareRow(result('a', 'pending', { state: 'done', pass: false, generated: genBody('') }), 0, s).detail, '(no output)');
  // a typed target of several tokens and a lens that rounds differently are both said
  const odd = result('a', 'fail');
  Object.assign(odd.probe, { lens_matches_output: false, target: { id: 9, text: '·a', n_tokens: 3, first_token_only: true } });
  const oddRow = P.compareRow(odd, 0, s);
  // ... as text of the row (notes), not in the tooltip
  assert.deepEqual(oddRow.notes, [
    'The typed target is 3 tokens here: only its first, “·a”, is scored.',
    'The logit lens of the last layer and the model output disagree on the rank (rounding).',
  ]);
  assert.doesNotMatch(oddRow.full, /tokens|cut|disagree/);
  // a prompt over the token window never reaches a row as a cut result: the server makes it an error of the checkpoint
  assert.doesNotMatch(fs.readFileSync(SRC, 'utf8').match(/export function compareRow[\s\S]*?\r?\n}\r?\n/)[0], /truncated/);
  // a target that ties the most likely token passes by the rule, and the row says it is a tie
  const tie = result('b', 'pass');
  tie.probe.ties = 2;
  const tieRow = P.compareRow(tie, 1, s);
  assert.equal(tieRow.detail, 'rank 1 (tied) · p 70% · next “·b” 20%');
  assert.deepEqual(tieRow.notes, ['Tied for first with 2 other tokens at exactly this probability: a pass by the rule (nothing is more likely), not a clear lead.']);
  tie.probe.ties = 1;
  assert.match(P.compareRow(tie, 1, s).notes[0], /^Tied for first with 1 other token at/);
  // equal probability below first place is not "tied for the lead"
  const low = result('a', 'fail');
  low.probe.ties = 4;
  assert.deepEqual([P.compareRow(low, 0, s).detail, P.compareRow(low, 0, s).notes], ['rank 4 · p 4.0% · top “·b” 60%', []]);
});

test('where the target takes the lead', () => {
  assert.equal(P.leadText({ first_lead_stream: null, stable_lead_stream: null }), 'never');
  assert.equal(P.leadText({ first_lead_stream: 0, stable_lead_stream: 0 }), 'emb');
  assert.equal(P.leadText({ first_lead_stream: 4, stable_lead_stream: 4 }), 'L3');
  assert.equal(P.leadText({ first_lead_stream: 2, stable_lead_stream: 9 }), 'L1, kept from L8');
  assert.equal(P.leadText({ first_lead_stream: 2, stable_lead_stream: null }), 'L1, lost by the output');
  assert.equal(P.leadText(null), '');
  // streams whose lens was not finite are never a lead, and the cell says where the lens could not be read
  assert.equal(P.leadText({ first_lead_stream: null, stable_lead_stream: null, nonfinite_streams: [0, 3] }), 'never (lens not finite at emb, L2)');
  assert.equal(P.leadText({ first_lead_stream: 5, stable_lead_stream: 5, nonfinite_streams: [4] }), 'L4 (lens not finite at L3)');
  assert.equal(P.leadText({ first_lead_stream: 2, stable_lead_stream: null, nonfinite_streams: [1, 2, 3, 4] }), 'L1, lost by the output (lens not finite at 4 streams)');
  assert.equal(P.leadText({ first_lead_stream: 2, stable_lead_stream: 9, nonfinite_streams: [] }), 'L1, kept from L8');
});

test('the request is built from the form, or says what is missing', () => {
  const all = ['a', 'b', 'c'];
  const ctx = { text: 'def add(a, b):\n    return', sel: null, subset: null, all };
  assert.deepEqual(P.compareRequest({ mode: 'probe', target: ' a' }, ctx), { body: { mode: 'probe', text: ctx.text, target: ' a' } });
  assert.match(P.compareRequest({ mode: 'probe', target: '  ' }, ctx).error, /target/);
  assert.match(P.compareRequest({ mode: 'probe', target: 'x' }, { ...ctx, text: '' }).error, /prompt/);
  // a token chosen in a run: its ids are sent, with where it came from
  const sel = { pos: 3, id: 9, prefix_ids: [5, 6, 7], text: 'def f' };
  assert.deepEqual(P.compareRequest({ mode: 'probe', target: 'ignored' }, { ...ctx, sel }),
    { body: { mode: 'probe', prefix_ids: [5, 6, 7], target_id: 9, source_pos: 3, source_text: 'def f' } });
  assert.match(P.compareRequest({ mode: 'probe' }, { ...ctx, sel: { pos: 0, id: 9, prefix_ids: [] } }).error, /first token/);
  // generated answer, one body per rule; never a sampling field
  assert.deepEqual(P.compareRequest({ mode: 'generate', rule: 'exact', answer: ' a + b', max_new_tokens: 8 }, ctx),
    { body: { mode: 'generate', text: ctx.text, rule: 'exact', max_new_tokens: 8, expected: ' a + b' } });
  assert.deepEqual(P.compareRequest({ mode: 'generate', rule: 'contains', answer: 'a + b\r\n\n  \nb + a', max_new_tokens: 999 }, ctx),
    { body: { mode: 'generate', text: ctx.text, rule: 'contains', max_new_tokens: 64, accept: ['a + b', 'b + a'] } });
  // a wildcard pattern goes out as typed: nothing in it is escaped, trimmed or interpreted by the page
  assert.deepEqual(P.compareRequest({ mode: 'generate', rule: 'wildcard', answer: ' return a ? b* (x+[1]) ' }, ctx),
    { body: { mode: 'generate', text: ctx.text, rule: 'wildcard', max_new_tokens: 32, pattern: ' return a ? b* (x+[1]) ' } });
  // the regex rule does not exist any more: a form value left over from before falls back to the default rule
  assert.equal(P.normalizeCompare({ mode: 'generate', rule: 'regex', answer: 'a+' }).rule, P.CMP_DEFAULTS.rule);
  assert.deepEqual(P.CMP_RULES.map((r) => r[0]), ['contains', 'exact', 'wildcard']);
  assert.doesNotMatch(JSON.stringify(P.CMP_RULES) + JSON.stringify(P.CMP_LIMITS), /regex/i);
  for (const [form, why] of [
    [{ mode: 'generate', rule: 'exact', answer: ' ' }, /expected answer/],
    [{ mode: 'generate', rule: 'contains', answer: '\n \n' }, /at least one/],
    [{ mode: 'generate', rule: 'contains', answer: Array.from({ length: 17 }, (_, i) => `s${i}`).join('\n') }, /At most 16/],
    [{ mode: 'generate', rule: 'contains', answer: 'x'.repeat(513) }, /longer than 512/],
    [{ mode: 'generate', rule: 'wildcard', answer: '' }, /wildcard pattern/],
    [{ mode: 'generate', rule: 'wildcard', answer: 'x'.repeat(201) }, /longer than 200/],
    [{ mode: 'generate', rule: 'exact', answer: 'x'.repeat(513) }, /longer than 512/],
  ]) assert.match(P.compareRequest(form, ctx).error, why);
  assert.match(P.compareRequest({ mode: 'generate', rule: 'exact', answer: 'x' }, { ...ctx, text: '' }).error, /prompt/);
  // a subset is sent in training order; "all" sends no list
  assert.deepEqual(P.compareRequest({ mode: 'probe', target: 'x' }, { ...ctx, subset: ['c', 'a'] }).body.checkpoints, ['a', 'c']);
  assert.equal('checkpoints' in P.compareRequest({ mode: 'probe', target: 'x' }, { ...ctx, subset: ['a', 'b', 'c'] }).body, false);
  assert.match(P.compareRequest({ mode: 'probe', target: 'x' }, { ...ctx, subset: [] }).error, /at least one checkpoint/);
  // the form itself
  assert.deepEqual(P.normalizeCompare(null), P.CMP_DEFAULTS);
  assert.deepEqual(P.normalizeCompare({ mode: 'code', rule: 'python', max_new_tokens: '0', target: 5 }), { ...P.CMP_DEFAULTS, max_new_tokens: 1 });
  assert.equal(P.normalizeCompare({ max_new_tokens: '12' }).max_new_tokens, 12);
  assert.match(P.CMP_NO_CODE, /not supported yet/);
  assert.match(P.CMP_NO_CODE, /never executed/);
  assert.equal(P.CMP_RULES.some(([id]) => /code|exec|python|test/.test(id)), false);
});

test('opening a result: what is run and which token is selected', () => {
  const meta = (P0, O) => ({ n_tokens: P0 + O, prompt_len: P0 });
  const gen = P.compareOpenPlan({ mode: 'generate', text: 'p', rule: 'exact', expected: 'x', max_new_tokens: 20 });
  assert.deepEqual([gen.text, gen.gen, gen.lens], ['p', { max_new_tokens: 20, temperature: 0 }, null]);
  assert.equal(gen.pick(meta(5, 3)), 5, 'the first output token');
  assert.equal(gen.pick(meta(5, 0)), 4, 'no output: the last prompt token');
  assert.equal(gen.note(meta(5, 3)), '');
  const typed = P.compareOpenPlan({ mode: 'probe', text: 'p q', target: ' a' });
  assert.deepEqual([typed.text, typed.gen, typed.lens], ['p q', { max_new_tokens: 0, temperature: 0 }, 'lens']);
  assert.equal(typed.pick(meta(7, 0)), 6, 'the token whose output predicts the target');
  const ids = P.compareOpenPlan({ mode: 'probe', prefix_ids: [1, 2, 3], target_id: 9, source_text: 'src', source_pos: 3 });
  assert.equal(ids.text, 'src');
  assert.equal(ids.pick(meta(7, 0)), 2);
  assert.equal(ids.note(meta(7, 0)), '');
  const deep = P.compareOpenPlan({ mode: 'probe', prefix_ids: new Array(9).fill(1), target_id: 9, source_text: 'src', source_pos: 9 });
  assert.equal(deep.pick(meta(7, 0)), 6, 'the probed token was generated: the last prompt token instead');
  assert.match(deep.note(meta(7, 0)), /included generated tokens/);
  assert.match(P.compareOpenPlan({ mode: 'probe', prefix_ids: [1], target_id: 2 }).error, /not kept/);
  assert.match(P.compareOpenPlan(null).error, /No comparison/);
});

test('the announced line holds only what changes with a checkpoint or the state; the rest is the tick text', () => {
  const job = { state: 'running', finished: 1, total: 5, cached: 0, elapsed_s: 9.4, cancel_requested: false, current: { index: 1, name: 'b', phase: 'load', generated: 0, max_new_tokens: 0 } };
  assert.equal(P.compareProgressText(job), 'Comparing: 1 of 5 checkpoints done');
  assert.equal(P.compareTickText(job), 'b: loading the model · 9 s');
  // everything that moves between two reads of one checkpoint leaves the announced line alone
  const moving = [
    { ...job, elapsed_s: 10.2 }, { ...job, elapsed_s: 55 },
    { ...job, current: { ...job.current, phase: 'tokenize' } }, { ...job, current: { ...job.current, phase: 'probe' } },
    { ...job, current: { ...job.current, phase: 'generate', generated: 7, max_new_tokens: 32 } },
    { ...job, current: { ...job.current, phase: 'generate', generated: 8, max_new_tokens: 32 } },
    { ...job, current: { ...job.current, phase: 'score', generated: 32, max_new_tokens: 32 } }, { ...job, current: null },
  ];
  assert.deepEqual([...new Set(moving.map(P.compareProgressText))], ['Comparing: 1 of 5 checkpoints done']);
  assert.deepEqual(moving.map(P.compareTickText), ['b: loading the model · 10 s', 'b: loading the model · 55 s', 'b: tokenising · 9 s', 'b: probing · 9 s',
    'b: generating 7 of 32 tokens · 9 s', 'b: generating 8 of 32 tokens · 9 s', 'b: scoring · 9 s', '9 s']);
  // a checkpoint finishing and a cancel being asked for do change it
  assert.equal(P.compareProgressText({ ...job, finished: 2 }), 'Comparing: 2 of 5 checkpoints done');
  assert.equal(P.compareProgressText({ ...job, cancel_requested: true }), 'Comparing: 1 of 5 checkpoints done · cancelling after this step');
  assert.equal(P.compareProgressText({ ...job, state: 'done', finished: 5, current: null, elapsed_s: 38 }), 'Compared 5 of 5 checkpoints · 38 s.');
  assert.equal(P.compareProgressText({ ...job, state: 'done', finished: 5, cached: 5, current: null, elapsed_s: 0 }), 'Compared 5 of 5 checkpoints, all from the cache · 0 s.');
  assert.equal(P.compareProgressText({ ...job, state: 'done', finished: 5, cached: 2, current: null, elapsed_s: 20 }), 'Compared 5 of 5 checkpoints, 2 from the cache · 20 s.');
  assert.equal(P.compareProgressText({ ...job, state: 'cancelled', finished: 2, current: null }), 'Cancelled: 2 of 5 checkpoints done · 9 s. Finished results are kept.');
  assert.match(P.compareProgressText({ ...job, state: 'error', error: 'internal error (X)', current: null }), /^The comparison failed: internal error \(X\)/);
  assert.equal(P.compareProgressText(null), '');
  // nothing ticks once the job has ended
  assert.deepEqual([P.compareTickText({ ...job, state: 'done' }), P.compareTickText({ ...job, state: 'cancelled' }), P.compareTickText(null)], ['', '', '']);
  // unanswered reads: the next one 2, 4, 8, 16 s later (ticks skipped), then the page gives up
  assert.deepEqual([1, 2, 3, 4].map(P.comparePollWait), [1, 3, 7, 15]);
  assert.equal(P.CMP_POLL_GIVE_UP, 5);
});

// =================================================================================================================
// The page
// =================================================================================================================
const ctxStub = new Proxy({}, {
  get: (_t, k) => {
    if (k === 'measureText') return () => ({ width: 10 });
    if (k === 'createImageData') return (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) });
    return () => {};
  },
  set: () => true,
});

class FakeEl {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.children = []; this.parent = null; this.attrs = {}; this.dataset = {}; this.style = { cssText: '' };
    this.listeners = {}; this._text = ''; this.className = ''; this._value = ''; this.checked = false;
    this.disabled = false; this.tabIndex = 0; this.title = ''; this.clientWidth = 360; this.id = ''; this.open = false;
    this.selectionStart = 0; this.selectionEnd = 0;
  }
  get classList() {
    const get = () => this.className.split(/\s+/).filter(Boolean);
    const set = (a) => { this.className = a.join(' '); };
    return {
      add: (...c) => set([...new Set([...get(), ...c])]),
      remove: (...c) => set(get().filter((x) => !c.includes(x))),
      toggle: (c, force) => {
        const has = get().includes(c), want = force === undefined ? !has : !!force;
        if (want && !has) set([...get(), c]);
        if (!want && has) set(get().filter((x) => x !== c));
        return want;
      },
      contains: (c) => get().includes(c),
    };
  }
  get value() {
    if (this.tagName !== 'SELECT') return this._value;
    const opts = this.children.filter((c) => c instanceof FakeEl).map((c) => c.attrs.value);
    return opts.includes(this._value) ? this._value : (opts[0] ?? '');
  }
  set value(v) { this._value = String(v); }
  get options() { return this.children.filter((c) => c instanceof FakeEl); }
  get selectedIndex() { return this.options.findIndex((o) => o.attrs.value === this.value); }
  get textContent() { return this._text + this.children.map((c) => (typeof c === 'string' ? c : c.textContent)).join(''); }
  set textContent(v) { this._text = String(v); this.children = []; }
  append(...kids) { for (const k of kids) { if (k instanceof FakeEl) k.parent = this; this.children.push(k); } }
  prepend(...kids) { for (const k of kids.reverse()) { if (k instanceof FakeEl) k.parent = this; this.children.unshift(k); } }
  replaceChildren(...kids) { this.children = []; this._text = ''; this.append(...kids); }
  setAttribute(k, v) {
    this.attrs[k] = String(v);
    if (k.startsWith('data-')) this.dataset[k.slice(5)] = String(v);
    if (k === 'id') this.id = String(v);
    if (k === 'title') this.title = String(v);
  }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  addEventListener(t, fn) { (this.listeners[t] ||= []).push(fn); }
  fire(t, ev = {}) {
    const e = { target: this, key: '', prevented: false, preventDefault() { this.prevented = true; }, stopPropagation() {}, ...ev };
    for (const fn of this.listeners[t] || []) fn(e);
    return e;
  }
  click() {
    if (this.disabled) return;
    if (this.tagName === 'INPUT' && this.attrs.type === 'checkbox') { this.checked = !this.checked; this.fire('change'); }
    this.fire('click');
  }
  type(v, event = 'input') { this.value = v; this.fire(event); }
  focus() { document.activeElement = this; }
  replaceWith(n) { const p = this.parent, i = p.children.indexOf(this); p.children[i] = n; n.parent = p; this.parent = null; }
  contains(n) { for (let x = n; x; x = x.parent) if (x === this) return true; return false; }
  scrollIntoView() {}
  getContext() { return ctxStub; }
  getBoundingClientRect() { return { top: 0, left: 0, width: 100, height: 100 }; }
  setRangeText() {}
  all() {
    const out = [];
    const walk = (n) => { for (const c of n.children) if (c instanceof FakeEl) { out.push(c); walk(c); } };
    walk(this);
    return out;
  }
  matches(sel) {
    const m = sel.match(/^([a-z]+)?(#[\w-]+)?((?:\.[\w-]+)*)((?:\[[^\]]+\])*)$/i);
    if (!m) throw new Error(`selector not supported by the stub: ${sel}`);
    if (m[1] && this.tagName !== m[1].toUpperCase()) return false;
    if (m[2] && this.id !== m[2].slice(1)) return false;
    for (const c of m[3].split('.').filter(Boolean)) if (!this.classList.contains(c)) return false;
    for (const a of m[4].match(/\[[^\]]+\]/g) || []) {
      const [, name, value] = a.match(/^\[([\w-]+)="([^"]*)"\]$/);
      if (this.attrs[name] !== value) return false;
    }
    return true;
  }
  querySelectorAll(sel) { return this.all().filter((e) => e.matches(sel)); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  closest(sel) { for (let n = this; n; n = n.parent) if (n.matches(sel)) return n; return null; }
  get firstElementChild() { return this.children.find((c) => c instanceof FakeEl) || null; }
}

const checkbox = (id) => { const c = new FakeEl('input'); c.id = id; c.checked = true; return c; };
const pageEls = { 'chk-neurons': checkbox('chk-neurons'), 'chk-circuits': checkbox('chk-circuits'), 'chk-pulses': checkbox('chk-pulses') };
const topActions = new FakeEl('div'), leftBody = new FakeEl('div');
leftBody.append(new FakeEl('div'));
const body = new FakeEl('body'), head = new FakeEl('head');
const roots = [body, head, topActions, leftBody];
const document = {
  head, body, activeElement: null,
  createElement: (t) => new FakeEl(t),
  getElementById: (id) => pageEls[id] || roots.flatMap((r) => r.all()).find((e) => e.id === id) || null,
  querySelector: (sel) => ({ '#topbar .top-actions': topActions, '#left-dock .dock-body': leftBody }[sel] || null),
};
const byId = (id) => { const e = document.getElementById(id); assert.ok(e, `#${id} exists`); return e; };

const THREE = {
  DynamicDrawUsage: 1, AdditiveBlending: 2, SRGBColorSpace: 'srgb',
  BufferAttribute: class { constructor(a, n) { this.array = a; this.itemSize = n; this.needsUpdate = false; } setUsage() {} },
  ShaderMaterial: class { constructor(o) { Object.assign(this, o); } },
  Points: class { constructor(g, m) { this.geometry = g; this.material = m; this.visible = true; } },
  Group: class { constructor() { this.children = []; this.visible = true; } add(o) { this.children.push(o); } remove(o) { this.children = this.children.filter((x) => x !== o); } },
  Vector3: class { set() { return this; } copy() { return this; } project() { return this; } setFromMatrixColumn() { return this; } lengthSq() { return 1; } normalize() { return this; } },
  CanvasTexture: class { dispose() {} },
  SpriteMaterial: class { constructor(o) { Object.assign(this, o); } dispose() {} },
  Sprite: class { constructor(m) { this.material = m; this.scale = { set() {} }; this.center = { set() {} }; this.position = { set() {} }; } },
  MathUtils: { degToRad: (d) => d * Math.PI / 180 },
};

const L = 2, H = 4, KV = 2, I = 8, T = 3;
const u = () => ({ value: 0 });
const log = { renders: 0, marks: [], redraw: 0 };
const state = { selected: null, index: [{ id: 'export_a' }, { id: 'export_b' }], scrubT: 1, playing: false };
const host = {
  THREE, scene: { add() {} }, camera: { matrixWorld: {}, fov: 46 },
  neuronGeo: { setAttribute() {} }, neuronPoints: { visible: true },
  neuronUniforms: { uPx: u(), uFogD: u(), uMorph: u(), uAlpha: u(), uDensity: u(), uLMin: u(), uLMax: u(), uFocusLayer: u(), uFocusDim: u(), uEnergyMin: u(), uEnergyMax: u() },
  state, layerY: (l) => l, selectTarget: (sel) => { state.selected = sel; },
  consts: { NUM_LAYERS: L, INTERMEDIATE: I, NUM_Q: H, NUM_KV: KV, MLP_R_MIN: 14.5, MLP_R_MAX: 27, LAYER_Y0: -20, LAYER_DY: 2.85, TWIST: 0.045, Q_RADIUS: 10.4 },
  redraw: () => { log.redraw++; },
  headColorHook: null,
  canvasTexture: (cv) => { log.textures = (log.textures || 0) + 1; return { image: cv, dispose() {} }; },      // the page's pixel-held texture
  repaint: null,
  requestRender: () => { log.renders++; },      // a 3-D frame: following a comparison must never ask for one
  onFrame: null,
  timeline: { save: () => ({ scrubT: state.scrubT, playing: state.playing }), restore: () => {}, pause: () => {} },
  setTimelineMarks: (marks) => { log.marks.push(marks); },       // the 2-D timeline canvas of the page
};

// ---- server stub --------------------------------------------------------------------------------------------
const CKPTS = ['d', 'c', 'b', 'a'].map((name) => ({ name, global_tokens: TOKENS[name], val_loss: 2, snapshot_id: `export_${name}` }));   // newest first, as the server lists them
const server = { job: null, next: [], reportCompare: false, fail: {}, runs: 0 };
const calls = [], bodies = [];
const resp = (status, value) => ({ ok: status >= 200 && status < 300, status, json: async () => value, arrayBuffer: async () => value, text: async () => '' });
const half = (n) => new ArrayBuffer(n * 2);
let lastT = T;
function makeMeta(req) {
  const n = req.max_new_tokens || 0;
  const tokens = [
    { i: 0, id: 5, text: 'def', shown: 'def', doc: 0, pos: 0, doc_start: false },
    { i: 1, id: 6, text: ' f', shown: '·f', doc: 0, pos: 1, doc_start: false },
    { i: 2, id: 7, text: ':', shown: ':', doc: 0, pos: 2, doc_start: false },
  ];
  for (let k = 0; k < n; k++) {
    tokens.push({ i: T + k, id: 60 + k, text: `o${k}`, shown: `o${k}`, doc: 0, pos: T + k, doc_start: false, output: true,
      gen: { from_pos: T + k - 1, p: 0.4, rank: 0, mode: 'greedy', p_sampling: null, top: [{ id: 60 + k, text: `o${k}`, p: 0.4, p_sampling: null, chosen: true }] } });
  }
  lastT = T + n;
  return {
    schema: 'orrery-prompt-run-v1', run_id: `run${++server.runs}`, n_tokens: T + n, n_tokens_full: T, truncated: false, prompt_len: T, output_len: n,
    stop_reason: n ? 'max_new_tokens' : null,
    checkpoint: { name: req.checkpoint, snapshot_id: `export_${req.checkpoint}` }, tokens,
    docs: [{ doc: 0, start: 0, end: T + n - 1, pos_first: 0, pos_last: T + n - 1 }],
    generation: { max_new_tokens: n, budget: n, temperature: 0, top_p: 1, seed: null, mode: 'greedy', decode: n ? 'kv_cache' : null, context_start: 0, trace_check: n ? { top1_match: true, max_abs_dp: 0 } : null },
    output: { start: T, text: Array.from({ length: n }, (_, k) => `o${k}`).join(' '), ids: [], stop_token_included: false },
    mask: { intra_doc_active: true, regime: 'packed', matches_doc_ids: true, doc_start_id: 15, doc_start_token: '<|file_sep|>' },
    shapes: { layers: L, intermediate: I, q_heads: H, streams: L + 1, top_k: 5 },
    act_scale: { p50: 0.2, p99: 30, p999: 98.5, max: 1984, mean_abs_p999: 46, sampled: 48, of: 48 },
    timing: { load_s: 7.1, tokenize_s: 0, forward_s: 0.1, lens_s: 0.1, generate_s: n ? 0.5 : 0, trace_s: 0.2, tokens_per_s: n ? n / 0.5 : null, post_s: 0, total_s: 7.4, threads: 4, device: 'cpu', precision: 'bf16' },
  };
}
function makeInfo(pos) {
  const top = [0, 1, 2, 3, 4].map((k) => ({ id: 40 + k, text: `t${k}`, p: 0.5 / (k + 1) }));
  return {
    run_id: `run${server.runs}`, pos, allowed_sources: pos + 1, entropy_max_bits: pos ? Math.log2(pos + 1) : 0,
    entropy_bits: Array.from({ length: L }, () => Array.from({ length: H }, () => 0.5)),
    lens: Array.from({ length: L + 1 }, (_, s) => ({ stream: s, after_layer: s - 1, top, final_p: 0.5, final_rank: s === 0 ? 3 : 0 })),
    final: { id: 40, text: 't0', p: 0.5, first_top1_stream: 1, stable_top1_stream: 1 },
  };
}
const RULE_TEXT = 'next-token probe (teacher-forced): pass when no token is more likely than the target right after the prefix, in the model\'s final output';
function makeJob(spec, how, extra = {}) {
  const rs = results(how);
  const finished = rs.filter((r) => r.state === 'done' || r.state === 'error').length;
  const running = rs.findIndex((r) => r.state === 'running');
  return {
    job_id: 'job1', state: 'running', utc: '2026-12-11T00:00:00Z', spec, rule_text: RULE_TEXT, precision: 'bf16', total: rs.length, finished,
    cached: 0, cancel_requested: false, error: null, elapsed_s: 3,
    current: running >= 0 ? { index: running, name: rs[running].name, phase: 'load', generated: 0, max_new_tokens: 0 } : null,
    results: rs, ...extra,
  };
}
globalThis.fetch = async (url, opts = {}) => {
  const method = opts.method || 'GET';
  const name = url.split('?')[0].replace('/api/prompt/', '');
  calls.push(`${method} ${name}`);
  if (method === 'POST') bodies.push({ name, body: JSON.parse(opts.body) });
  if (server.fail[name] === 'network') throw new TypeError('fetch failed');
  if (server.fail[name]) return resp(server.fail[name].status, { error: server.fail[name].error });
  if (name === 'status') {
    return resp(200, {
      available: true, checkpoints: CKPTS, loaded: null, busy: false, progress: null,
      limits: { threads: 4, precision: 'bf16', max_prompt_tokens: 512, idle_unload_s: 300 },
      compare: server.reportCompare && server.job ? { job_id: server.job.job_id, state: server.job.state } : null,
    });
  }
  if (name === 'compare') {
    const req = JSON.parse(opts.body);
    const { checkpoints: _c, ...spec } = req;
    const order = ['a', 'b', 'c', 'd'].filter((n) => !req.checkpoints || req.checkpoints.includes(n));
    server.job = makeJob(spec, Object.fromEntries(order.map((n, i) => [n, i === 0 ? 'running' : 'pending'])));
    return resp(202, { schema: 'orrery-prompt-compare-v1', job: server.job });
  }
  if (name === 'compare/status') {
    if (server.next.length) server.job = server.next.shift();
    return resp(200, { schema: 'orrery-prompt-compare-v1', job: server.job });
  }
  if (name === 'compare/cancel') {
    if (server.job && server.job.state === 'running') server.job = { ...server.job, cancel_requested: true };
    return resp(200, { schema: 'orrery-prompt-compare-v1', job: server.job });
  }
  if (name === 'run') return resp(200, makeMeta(JSON.parse(opts.body)));
  if (name === 'token') return resp(200, makeInfo(Number(new URL(url, 'http://x').searchParams.get('pos'))));
  if (name === 'attn') return resp(200, half(L * H * lastT));
  if (name === 'acts') return resp(200, half(L * I));
  if (name === 'attn_head') return resp(200, half(lastT * lastT));
  return resp(404, { error: 'unknown' });
};

const stored = {};
globalThis.document = document;
globalThis.window = {
  innerWidth: 1600, __ORRERY_CSRF__: 'tok',
  localStorage: { getItem: (k) => (k in stored ? stored[k] : null), setItem: (k, v) => { stored[k] = String(v); } },
  addEventListener: () => {},
  __orreryCam: { snapshots: () => state.index, setSnapshot: async (id) => ({ id }) },
};
const frames = [];
globalThis.requestAnimationFrame = (fn) => { frames.push(fn); };
// Captured timers: nothing fires unless a test fires it.
const timers = new Map();
let timerSeq = 0;
globalThis.setInterval = (fn, ms) => { const id = ++timerSeq; timers.set(id, { fn, ms }); return id; };
globalThis.clearInterval = (id) => { timers.delete(id); };
const pollTimers = () => [...timers.values()].filter((t) => t.ms === 1000);
const flush = async () => { for (let i = 0; i < 16; i++) await new Promise((r) => setImmediate(r)); };
const tick = async () => { for (const t of pollTimers()) t.fn(); await flush(); };

P.boot(host);
const pp = window.__orreryPrompt;
const rows = () => byId('pm-cmp-table').querySelectorAll('tbody')[0].children;
// the text of each cell; for the detail cell its main line (notes and the timing line are read with notesOf / subOf)
const cells = (tr) => tr.children.map((td) => (td.querySelector('span.pm-cmp-main') || td).textContent);
const notesOf = (tr) => tr.querySelectorAll('span.pm-cmp-note').map((n) => n.textContent);
const subOf = (tr) => (tr.querySelector('span.pm-cmp-sub') || { textContent: '' }).textContent;
const posts = (name) => bodies.filter((b) => b.name === name).map((b) => b.body);
const lastMarks = () => log.marks[log.marks.length - 1];
const PROMPT = 'def f:';

test('the Compare checkpoints button sits beside Run and opens the scoring form', async () => {
  pp.open();
  await flush();
  const btn = byId('pm-compare'), run = byId('pm-run'), fold = byId('pm-cmp');
  assert.equal(btn.textContent, 'Compare checkpoints');
  assert.equal(btn.parent, run.parent, 'the two buttons share a row');
  assert.equal(fold.open, false);
  assert.equal(btn.attrs['aria-expanded'], 'false');
  btn.click();
  assert.equal(fold.open, true);
  assert.equal(btn.attrs['aria-expanded'], 'true');
  // two scoring modes; the probe is the default and its block is the one shown
  const modes = fold.querySelectorAll('button').filter((b) => b.dataset.mode);
  assert.deepEqual(modes.map((b) => [b.dataset.mode, b.textContent, b.attrs['aria-pressed']]), [['probe', 'Next-token probe', 'true'], ['generate', 'Generated answer', 'false']]);
  assert.equal(byId('pm-cmp-probe').style.display, '');
  assert.equal(byId('pm-cmp-gen').style.display, 'none');
  assert.match(byId('pm-cmp-probe').textContent, /teacher-forced/);
  modes[1].click();
  assert.equal(byId('pm-cmp-probe').style.display, 'none');
  assert.equal(byId('pm-cmp-gen').style.display, '');
  assert.deepEqual(byId('pm-cmp-rule').options.map((o) => o.attrs.value), ['contains', 'exact', 'wildcard']);
  // honesty: greedy is said, and code-test scoring is said not to exist
  assert.match(byId('pm-cmp-gen').textContent, /greedy \(temperature 0, no sampling\)/);
  assert.match(byId('pm-cmp-nocode').textContent, /not supported yet/);
  assert.match(byId('pm-cmp-nocode').textContent, /never executed/);
  modes[0].click();
  // every checkpoint is chosen by default, listed oldest first
  const boxes = byId('pm-cmp-ckpts').querySelectorAll('input');
  assert.deepEqual(boxes.map((b) => [b.dataset.name, b.checked]), [['a', true], ['b', true], ['c', true], ['d', true]]);
  assert.match(byId('pm-cmp-ckfold').textContent, /^Checkpoints: all 4, oldest first/);
  assert.equal(rows().length, 0, 'no results yet');
  assert.deepEqual(log.marks, [], 'no comparison, no markers');
});

test('what is missing is said in the form and nothing is posted', async () => {
  const before = calls.length;
  byId('pm-cmp-start').click();
  await flush();
  assert.match(byId('pm-cmp-progress').textContent, /Type a prompt first/);
  // an error is red text in the same live region: the role does not flip to "alert" and back
  assert.equal(byId('pm-cmp-progress').attrs.role, 'status');
  assert.equal(byId('pm-cmp-progress').classList.contains('err'), true);
  pp.setText(PROMPT);
  byId('pm-cmp-start').click();
  await flush();
  assert.match(byId('pm-cmp-progress').textContent, /Type the target continuation/);
  assert.equal(calls.length, before);
  // a refusal of the server is shown as it came, and the page is usable again
  byId('pm-cmp-target').type(' a');
  server.fail.compare = { status: 409, error: 'a prompt run or a comparison is already in progress; one at a time' };
  byId('pm-cmp-start').click();
  await flush();
  assert.equal(byId('pm-cmp-progress').textContent, 'Comparison not started: a prompt run or a comparison is already in progress; one at a time');
  assert.equal(byId('pm-cmp-start').disabled, false);
  assert.equal(byId('pm-run').disabled, false);
  server.fail.compare = 'network';
  byId('pm-cmp-start').click();
  await flush();
  assert.match(byId('pm-cmp-progress').textContent, /cannot reach the viewer server/);
  delete server.fail.compare;
  assert.equal(pollTimers().length, 0);
  assert.equal(pp.compare.state().job, null);
});

test('a running comparison: rows and grey markers at once, progress as DOM text, and no 3-D frame', async () => {
  const renders = log.renders, redraws = log.redraw;
  byId('pm-cmp-start').click();
  await flush();
  assert.deepEqual(posts('compare').pop(), { mode: 'probe', text: PROMPT, target: ' a' });
  assert.equal(pp.compare.state().running, true);
  // one-at-a-time is visible: Run and Start are off, Cancel is offered
  assert.equal(byId('pm-run').disabled, true);
  assert.equal(byId('pm-cmp-start').disabled, true);
  assert.equal(byId('pm-cmp-start').textContent, 'Comparing…');
  assert.equal(byId('pm-cmp-cancel').style.display, '');
  assert.equal(byId('pm-cmp-table').style.display, '');
  assert.deepEqual(rows().map((tr) => [tr.dataset.name, tr.dataset.verdict]), [['a', 'running'], ['b', 'pending'], ['c', 'pending'], ['d', 'pending']]);
  assert.deepEqual(cells(rows()[0]).slice(0, 3), ['a', '1.0M', '○ running…']);
  assert.equal(byId('pm-cmp-progress').textContent, 'Comparing: 0 of 4 checkpoints done');
  assert.equal(byId('pm-cmp-tick').textContent, 'a: loading the model · 3 s');
  assert.equal(byId('pm-cmp-progress').classList.contains('err'), false);
  assert.equal(byId('pm-cmp-summary').textContent, 'No checkpoint tested yet.');
  assert.match(byId('pm-cmp-ruletext').textContent, /^Scoring rule: next-token probe \(teacher-forced\)/);
  assert.match(byId('pm-cmp-ruletext').textContent, /Target: “ a”\. Prompt: “def f:”\./);
  assert.equal(log.marks.length, 1);
  assert.deepEqual(lastMarks().map((m) => [m.id, m.tokens, m.state]), [['export_a', 1e6, 'untested'], ['export_b', 2e6, 'untested'], ['export_c', 3e6, 'untested'], ['export_d', 4e6, 'untested']]);
  assert.equal(pollTimers().length, 1, 'one poll timer while the job runs');

  // a poll with nothing new: text may change, the markers are not handed over again
  const spec = server.job.spec;
  server.next.push(makeJob(spec, { a: 'running', b: 'pending', c: 'pending', d: 'pending' }, { elapsed_s: 4, current: { index: 0, name: 'a', phase: 'probe', generated: 0, max_new_tokens: 0 } }));
  await tick();
  assert.equal(byId('pm-cmp-progress').textContent, 'Comparing: 0 of 4 checkpoints done');
  assert.equal(byId('pm-cmp-tick').textContent, 'a: probing · 4 s');
  assert.equal(log.marks.length, 1);
  // a checkpoint finishes: its row and its marker change
  server.next.push(makeJob(spec, { a: 'fail', b: 'running', c: 'pending', d: 'pending' }, { elapsed_s: 8 }));
  await tick();
  assert.deepEqual(rows().map((tr) => tr.dataset.verdict), ['fail', 'running', 'pending', 'pending']);
  assert.deepEqual(cells(rows()[0]), ['a', '1.0M', '✕ FAIL', 'rank 4 · p 4.0% · top “·b” 60%', 'never']);
  assert.equal(log.marks.length, 2);
  assert.deepEqual(lastMarks().map((m) => m.state), ['fail', 'untested', 'untested', 'untested']);
  assert.match(byId('pm-cmp-summary').textContent, /^So far: no pass observed/);
  server.next.push(makeJob(spec, { a: 'fail', b: 'pass', c: 'running', d: 'pending' }, { elapsed_s: 16 }));
  await tick();
  assert.deepEqual(lastMarks().map((m) => [m.state, m.first, m.prev]), [['fail', false, true], ['pass', true, false], ['untested', false, false], ['untested', false, false]]);
  assert.match(byId('pm-cmp-summary').textContent, /^So far: First observed pass between 1\.0M and 2\.0M tokens/);
  // all of that was DOM and the 2-D timeline: no 3-D frame, no animation frame, no redraw of the scene
  assert.equal(log.renders, renders, 'following a comparison never asks the page for a frame');
  assert.equal(log.redraw, redraws);
  assert.equal(frames.length, 0);
  assert.doesNotMatch(fs.readFileSync(SRC, 'utf8'), /requestAnimationFrame/);
});

test('the finished table labels the first observed pass, the fail before it, and a later regression', async () => {
  const spec = server.job.spec;
  const polls = calls.filter((c) => c === 'GET compare/status').length;
  server.next.push(makeJob(spec, { a: 'fail', b: 'pass', c: 'fail', d: 'pass' }, { state: 'done', elapsed_s: 30.4 }));
  await tick();
  assert.equal(byId('pm-cmp-progress').textContent, 'Compared 4 of 4 checkpoints · 30 s.');
  assert.equal(byId('pm-cmp-summary').textContent,
    'First observed pass between 1.0M and 2.0M tokens (fails at a, passes at b). Later regression: fails again at 3.0M tokens. Resolution is limited to the saved checkpoints.');
  assert.doesNotMatch(byId('pm-cmp').textContent, /learned at/i);
  const table = rows();
  assert.deepEqual(table.map((tr) => tr.dataset.verdict), ['fail', 'pass', 'fail', 'pass']);
  assert.deepEqual(table.map((tr) => tr.children[0].textContent), ['alast fail before it', 'bfirst observed pass', 'cregression', 'd']);
  assert.deepEqual(table.map((tr) => tr.className), ['', 'first', '', '']);
  assert.deepEqual(cells(table[1]), ['bfirst observed pass', '2.0M', '● PASS', 'rank 1 · p 70% · next “·b” 20%', 'L0, kept from L1']);
  assert.deepEqual(table.map((tr) => tr.querySelectorAll('span.pm-v')[0].className), ['pm-v fail', 'pm-v pass', 'pm-v fail', 'pm-v pass']);
  assert.match(table[1].children[3].title, /target “·a” \(id 9\): rank 1/);
  assert.equal(subOf(table[1]), '7.6 s (load 7.1 s, forward 0.40 s)', 'the timing of each checkpoint is text of its row');
  assert.equal(table[1].title, '', 'and not a tooltip of the row');
  assert.equal(byId('pm-cmp-tick').textContent, '', 'nothing ticks after the job');
  assert.deepEqual(byId('pm-cmp-table').querySelectorAll('th').map((th) => th.textContent), ['Checkpoint', 'Tokens', 'Result', 'Target rank · p', 'Leads from']);
  // the regression stays on the timeline
  assert.deepEqual(lastMarks().map((m) => [m.state, m.first, m.prev, m.regression]),
    [['fail', false, true, false], ['pass', true, false, false], ['fail', false, false, true], ['pass', false, false, false]]);
  // the fail before the first pass and that pass, side by side as text
  const pair = byId('pm-cmp-pair');
  assert.equal(pair.style.display, '');
  assert.equal(pair.children.length, 2);
  assert.match(pair.children[0].textContent, /^a · 1\.0M tokens · FAIL, the last before/);
  assert.match(pair.children[0].textContent, /4\. “·a” 4\.0% {2}◀ target/);
  assert.match(pair.children[1].textContent, /^b · 2\.0M tokens · PASS, the first observed1\. “·a” 70% {2}◀ target/);
  // the job ended: the page is usable again and nothing polls any more
  assert.equal(byId('pm-run').disabled, false);
  assert.equal(byId('pm-cmp-start').disabled, false);
  assert.equal(byId('pm-cmp-cancel').style.display, 'none');
  assert.equal(pollTimers().length, 0, 'the poll timer ends with the job');
  await tick();
  assert.equal(calls.filter((c) => c === 'GET compare/status').length, polls + 1);
});

test('clicking a result runs that checkpoint in prompt mode with the same prompt and the token selected', async () => {
  pp.setLens('acts');
  pp.setText('something else typed since');
  const link = rows()[1].querySelectorAll('button')[0];
  assert.match(link.attrs['aria-label'], /^b: PASS, first observed pass\. Run the prompt on this checkpoint$/);
  link.click();
  await flush();
  assert.deepEqual(posts('run').pop(), { checkpoint: 'b', text: PROMPT, max_new_tokens: 0, temperature: 0 });
  const st = pp.state();
  assert.equal(byId('pm-ckpt').value, 'b');
  assert.equal(byId('pm-text').value, PROMPT, 'the pinned prompt, not what the box held');
  assert.equal(st.pos, T - 1, 'the token whose output predicts the target');
  assert.equal(st.lens, 'lens', 'in the logit lens, where the target\'s rise shows');
  assert.equal(st.output_len, 0);
  assert.match(st.status, /^3 tokens · forward/);
  // the comparison stays on show beside the run
  assert.equal(rows().length, 4);
  assert.equal(pp.compare.state().job.job_id, 'job1');
});

test('a generated-answer comparison: the answers are labelled greedy and a click re-runs greedy with the same cap', async () => {
  pp.compare.setForm({ mode: 'generate', rule: 'wildcard', answer: 'o0?o1*', max_new_tokens: 2 });
  pp.compare.setSubset(['a', 'c', 'd']);
  assert.match(byId('pm-cmp-ckfold').textContent, /^Checkpoints: 3 of 4, oldest first/);
  // the form says what the pattern language is and how it is matched, and that there is no regex
  const help = byId('pm-cmp-gen').textContent;
  assert.match(help, /Pass: the pattern matches anywhere in the answer \(it is not anchored to its start or end\)/);
  assert.match(help, /\* is any run of characters, also none and also line breaks; \? is exactly one character; every other character is literal and case-sensitive, with no escapes/);
  assert.match(help, /At most 200 characters\. Regular expressions are not offered\./);
  assert.equal(byId('pm-cmp-answer').placeholder, 'a pattern, e.g. return a ? b*');
  assert.deepEqual(byId('pm-cmp-rule').options.map((o) => o.textContent), ['contains any of', 'exact match (trimmed)', 'wildcard pattern (* and ?)']);
  await pp.compare.start();
  await flush();
  assert.deepEqual(posts('compare').pop(), { mode: 'generate', text: PROMPT, rule: 'wildcard', max_new_tokens: 2, pattern: 'o0?o1*', checkpoints: ['a', 'c', 'd'] });
  const spec = server.job.spec;
  const done = (name, pass, text) => result(name, 'pending', { state: 'done', pass, generated: genBody(text, pass ? text : null), timing: { ...TIMING, forward_s: undefined, generate_s: 0.12, tokens_per_s: 16 } });
  server.next.push({ ...makeJob(spec, { a: 'pending' }), state: 'done', total: 3, finished: 3, rule_text: 'generated answer (greedy, at most 2 tokens, compared as text, never executed): pass when it contains a match of the wildcard pattern anywhere in it (* any run of characters, ? one character, everything else literal, case-sensitive)', results: [done('a', false, 'x y'), done('c', true, 'o0 o1'), done('d', true, 'o0 o1')] });
  await tick();
  assert.deepEqual(byId('pm-cmp-table').querySelectorAll('th').map((th) => th.textContent), ['Checkpoint', 'Tokens', 'Result', 'Answer (greedy)', '']);
  assert.deepEqual(rows().map(cells), [
    ['alast fail before it', '1.0M', '✕ FAIL', '“x y”', ''],
    ['cfirst observed pass', '3.0M', '● PASS', '“o0 o1”', ''],
    ['d', '4.0M', '● PASS', '“o0 o1”', ''],
  ]);
  assert.match(byId('pm-cmp-ruletext').textContent, /greedy, at most 2 tokens, compared as text, never executed/);
  assert.match(byId('pm-cmp-ruletext').textContent, /Pattern: “o0\?o1\*”\./);
  assert.equal(byId('pm-cmp-summary').textContent, 'First observed pass between 1.0M and 3.0M tokens (fails at a, passes at c). Resolution is limited to the saved checkpoints.');
  const pair = byId('pm-cmp-pair');
  assert.match(pair.children[0].textContent, /^a · 1\.0M tokens · FAIL, the last before · greedyx y$/);
  assert.match(pair.children[1].textContent, /^c · 3\.0M tokens · PASS, the first observed · greedyo0 o1$/);
  assert.deepEqual(lastMarks().map((m) => [m.id, m.state]), [['export_a', 'fail'], ['export_c', 'pass'], ['export_d', 'pass']]);
  // click: the same greedy generation on that checkpoint, first output token selected
  assert.equal(await pp.compare.openResult('c'), true);
  assert.deepEqual(posts('run').pop(), { checkpoint: 'c', text: PROMPT, max_new_tokens: 2, temperature: 0 });
  assert.deepEqual([pp.state().pos, pp.state().output_len, byId('pm-ckpt').value], [T, 2, 'c']);
  // A saved input is already formatted. Replaying it must leave the next task intact.
  pp.setText('Say hello');
  pp.setContext('chat');
  assert.equal(await pp.compare.openResult('c'), true);
  assert.deepEqual(posts('run').pop(), { checkpoint: 'c', text: PROMPT, max_new_tokens: 2, temperature: 0 });
  assert.equal(byId('pm-text').value, 'Say hello');
  assert.equal(byId('pm-effective-text').textContent, 'User: Say hello\nAssistant:');
  assert.equal(pp.state().runContext, 'Saved comparison input');
  pp.setContext('raw');
  pp.setText(PROMPT);
  pp.compare.setSubset(null);
});

test('a token selected in a run becomes the probe target, with the tokens before it as the prefix', async () => {
  // the run on show is "def f:" + o0 o1 on checkpoint c; select the second output token
  await pp.selectToken(T + 1);
  byId('pm-cmp-use').click();
  assert.equal(pp.compare.state().form.mode, 'probe');
  assert.deepEqual(pp.compare.state().sel, { pos: T + 1, id: 61 });
  assert.match(byId('pm-cmp-probe').textContent, /Probing token 4 “o1” \(id 61\) of the run on c, a generated token\. Prefix: the 4 tokens before it, fed to every checkpoint as the same token ids/);
  assert.equal(byId('pm-cmp-target').disabled, true);
  await pp.compare.start();
  await flush();
  assert.deepEqual(posts('compare').pop(), { mode: 'probe', prefix_ids: [5, 6, 7, 60], target_id: 61, source_pos: 4, source_text: PROMPT });
  server.next.push(makeJob(server.job.spec, { a: 'fail', b: 'pass', c: 'pass', d: 'pass' }, { state: 'done' }));
  await tick();
  assert.match(byId('pm-cmp-ruletext').textContent, /Target: token id 61, after a prefix of 4 token ids\. Prompt: “def f:”\./);
  // opening a result of it runs the prompt alone; the probed token was generated, and the status line says so
  assert.equal(await pp.compare.openResult('a'), true);
  assert.deepEqual(posts('run').pop(), { checkpoint: 'a', text: PROMPT, max_new_tokens: 0, temperature: 0 });
  assert.equal(pp.state().pos, T - 1);
  assert.match(pp.state().status, /The probed prefix included generated tokens/);
  // the first token has no prefix
  await pp.selectToken(0);
  byId('pm-cmp-use').click();
  assert.match(byId('pm-cmp-progress').textContent, /first token has no prefix/);
  assert.deepEqual(pp.compare.state().sel, { pos: T + 1, id: 61 }, 'the earlier choice stays');
  byId('pm-cmp-clear').click();
  assert.equal(pp.compare.state().sel, null);
  assert.equal(byId('pm-cmp-target').disabled, false);
});

test('Cancel stops between checkpoints and keeps what finished', async () => {
  byId('pm-cmp-target').type(' b');
  await pp.compare.start();
  await flush();
  const spec = server.job.spec;
  server.next.push(makeJob(spec, { a: 'pass', b: 'running', c: 'pending', d: 'pending' }));
  await tick();
  // a result cannot be opened while the server is busy with the comparison
  const runsBefore = posts('run').length;
  assert.equal(await pp.compare.openResult('a'), false);
  assert.equal(posts('run').length, runsBefore);
  assert.match(pp.state().status, /Wait for the comparison/);
  byId('pm-cmp-cancel').click();
  await flush();
  assert.equal(calls[calls.length - 1], 'POST compare/cancel');
  assert.match(byId('pm-cmp-progress').textContent, /cancelling after this step$/);
  assert.equal(byId('pm-cmp-cancel').disabled, true);
  assert.equal(pollTimers().length, 1, 'still following until the server says it stopped');
  server.next.push(makeJob(spec, { a: 'pass', b: 'fail', c: 'skipped', d: 'skipped' }, { state: 'cancelled', cancel_requested: true }));
  await tick();
  assert.equal(byId('pm-cmp-progress').textContent, 'Cancelled: 2 of 4 checkpoints done · 3 s. Finished results are kept.');
  assert.deepEqual(rows().map((tr) => cells(tr)[2]), ['● PASS', '✕ FAIL', '○ not run', '○ not run']);
  assert.deepEqual(lastMarks().map((m) => [m.state, m.first, m.regression]), [['pass', true, false], ['fail', false, true], ['untested', false, false], ['untested', false, false]]);
  assert.match(byId('pm-cmp-summary').textContent, /^First observed pass at 1\.0M tokens \(a\), the earliest tested checkpoint: no earlier fail was observed\. Later regression: fails again at 2\.0M tokens\. .* 2 of 4 checkpoints not tested\.$/);
  assert.equal(byId('pm-cmp-pair').style.display, 'none', 'no fail before the first pass: nothing to set side by side');
  assert.equal(pollTimers().length, 0);
  assert.equal(byId('pm-run').disabled, false);
  assert.equal(byId('pm-cmp-cancel').style.display, 'none');
});

test('Exit takes the markers off the timeline; opening again puts them back and reads a job the server holds', async () => {
  const n = log.marks.length;
  pp.close();
  assert.equal(log.marks.length, n + 1);
  assert.equal(lastMarks(), null, 'the timeline is the page\'s again');
  assert.equal(pollTimers().length, 0);
  pp.open();
  await flush();
  assert.equal(log.marks.length, n + 2);
  assert.deepEqual(lastMarks().map((m) => m.state), ['pass', 'fail', 'untested', 'untested']);
  assert.equal(rows().length, 4, 'the results are still in the panel');
  // another comparison finished on the server meanwhile (a reload, another tab): the status route names it and
  // the page reads it once, without a timer
  pp.close();
  server.job = makeJob({ mode: 'probe', text: 'other', target: 'z' }, { a: 'fail', b: 'fail', c: 'pass', d: 'pass' }, { job_id: 'job9', state: 'done', cached: 4 });
  server.reportCompare = true;
  const reads = calls.filter((c) => c === 'GET compare/status').length;
  pp.open();
  await flush();
  assert.equal(calls.filter((c) => c === 'GET compare/status').length, reads + 1);
  assert.equal(pp.compare.state().job.job_id, 'job9');
  assert.equal(byId('pm-cmp-progress').textContent, 'Compared 4 of 4 checkpoints, all from the cache · 3 s.');
  assert.match(byId('pm-cmp-summary').textContent, /^First observed pass between 2\.0M and 3\.0M tokens \(fails at b, passes at c\)\./);
  assert.deepEqual(lastMarks().map((m) => m.state), ['fail', 'fail', 'pass', 'pass']);
  assert.equal(pollTimers().length, 0, 'a finished job needs no poll');
  // a second status read with the same job reads nothing more
  pp.close();
  pp.open();
  await flush();
  assert.equal(calls.filter((c) => c === 'GET compare/status').length, reads + 1);
  // and one that is still running when the page opens is followed, and left alone again on Exit
  server.job = makeJob({ mode: 'probe', text: 'other', target: 'z' }, { a: 'fail', b: 'running', c: 'pending', d: 'pending' }, { job_id: 'job10' });
  pp.close();
  pp.open();
  await flush();
  assert.equal(pp.compare.state().running, true);
  assert.equal(pollTimers().length, 1);
  assert.equal(byId('pm-run').disabled, true);
  pp.close();
  assert.equal(pollTimers().length, 0, 'no timer survives Exit');
  assert.equal(lastMarks(), null);
  assert.equal(frames.length, 0);
});

test('after a lost graphics context: the attention matrix is drawn again, once; labels are pixel-held textures', async () => {
  let canvases = 0;
  const create = document.createElement;
  document.createElement = (t) => { if (String(t).toLowerCase() === 'canvas') canvases++; return create(t); };
  try {
    assert.equal(typeof host.repaint, 'function', 'prompt mode hands the page its redraw');
    host.repaint();
    assert.equal(canvases, 0, 'prompt mode is closed: nothing to draw');
    server.job = null;
    server.reportCompare = false;
    pp.open();
    await flush();
    // the logit-lens labels of the run on show were made through the host's canvasTexture, never from a live canvas
    pp.setLens('lens');
    await pp.selectToken(1);
    assert.ok(log.textures >= L + 1, `one pixel-held texture per lens label, got ${log.textures}`);
    canvases = 0;
    host.repaint();
    assert.equal(canvases, 0, 'the lens pane has no 2-D canvas: its labels survive as pixels');
    pp.setLens('acts');
    host.repaint();
    assert.equal(canvases, 0, 'neither has the activations pane');
    pp.setLens('attn');
    await flush();
    const renders = log.renders;
    canvases = 0;
    host.repaint();
    await flush();
    assert.equal(canvases, 1, 'the matrix is drawn again on a fresh canvas');
    assert.equal(byId('pm-detail').querySelectorAll('canvas#pm-matrix').length, 1);
    assert.equal(log.renders, renders, 'the page asks for the scene frame itself (repaintAfterContextLoss)');
    assert.equal(frames.length, 0);
    pp.close();
    host.repaint();
    assert.equal(canvases, 1);
  } finally {
    document.createElement = create;
  }
});

// ---- review items: live region, focus, visible notes, a server that stops answering ---------------------------
const RICH = () => {
  const a = result('a', 'fail');
  Object.assign(a.probe, { target: { id: 9, text: '·a', n_tokens: 3, first_token_only: true } });
  const b = result('b', 'pass');
  b.probe.ties = 1;
  return [a, b, result('c', 'running'), result('d', 'error', { error: 'the prompt is 600 tokens for this checkpoint\'s tokenizer; the limit is 512. It is not cut for a comparison (the cut would remove the end of the prompt): shorten the prompt' })];
};
const richJob = (spec, extra = {}) => ({ ...makeJob(spec, { a: 'fail', b: 'pass', c: 'running', d: 'pending' }), results: RICH(), finished: 3, ...extra });
async function startFresh() {
  server.job = null; server.reportCompare = false; server.next.length = 0;
  for (const k of Object.keys(server.fail)) delete server.fail[k];
  if (!pp.state().on) { pp.open(); await flush(); }
  pp.compare.setForm({ mode: 'probe', target: ' a' });
  pp.setText(PROMPT);
  await pp.compare.start();
  await flush();
  assert.equal(pp.compare.state().running, true);
  return server.job.spec;
}

test('screen readers: the live region is written only when a checkpoint finishes or the state changes; its role never changes', async () => {
  const live = byId('pm-cmp-progress'), tickEl = byId('pm-cmp-tick');
  // every write to the live region and every change of its announcing attributes, from before the job starts
  const writes = [], attrs = [];
  Object.defineProperty(live, 'textContent', { configurable: true, get() { return this._text; }, set(v) { writes.push(String(v)); this._text = String(v); this.children = []; } });
  const setAttribute = live.setAttribute;
  live.setAttribute = function set(k, v) { attrs.push([k, v]); return setAttribute.call(this, k, v); };
  try {
    const spec = await startFresh();
    assert.deepEqual(writes.slice(-2), ['Starting the comparison…', 'Comparing: 0 of 4 checkpoints done']);
    const base = writes.length;
    // ten reads, one a second, during which only the clock, the phase and the token counter move
    const ticks = [];
    for (let k = 0; k < 10; k++) {
      server.next.push(makeJob(spec, { a: 'running', b: 'pending', c: 'pending', d: 'pending' },
        { elapsed_s: 4 + k, current: { index: 0, name: 'a', phase: k < 2 ? 'load' : 'generate', generated: k, max_new_tokens: 32 } }));
      await tick();
      ticks.push(tickEl.textContent);
    }
    assert.equal(writes.length, base, `the live region was rewritten while nothing finished: ${JSON.stringify(writes.slice(base))}`);
    assert.equal(new Set(ticks).size, 10, 'the ticking line did change on every read');
    assert.equal(ticks[9], 'a: generating 9 of 32 tokens · 13 s');
    // a checkpoint finishes: one announcement
    server.next.push(makeJob(spec, { a: 'fail', b: 'running', c: 'pending', d: 'pending' }, { elapsed_s: 14 }));
    await tick();
    assert.deepEqual(writes.slice(base), ['Comparing: 1 of 4 checkpoints done']);
    // the same job read again: nothing
    server.next.push(makeJob(spec, { a: 'fail', b: 'running', c: 'pending', d: 'pending' }, { elapsed_s: 15 }));
    await tick();
    assert.equal(writes.length, base + 1);
    // cancel asked for: a state change, one announcement; then the end: one more
    byId('pm-cmp-cancel').click();
    await flush();
    server.next.push({ ...makeJob(spec, { a: 'fail', b: 'running', c: 'pending', d: 'pending' }, { elapsed_s: 16 }), cancel_requested: true });
    await tick();
    server.next.push(makeJob(spec, { a: 'fail', b: 'pass', c: 'skipped', d: 'skipped' }, { state: 'cancelled', cancel_requested: true, elapsed_s: 17 }));
    await tick();
    assert.deepEqual(writes.slice(base + 1), ['Comparing: 1 of 4 checkpoints done · cancelling after this step', 'Cancelled: 2 of 4 checkpoints done · 17 s. Finished results are kept.']);
    assert.equal(tickEl.textContent, '');
    // an error message goes to the same region with the same role
    pp.setText('');
    byId('pm-cmp-start').click();
    await flush();
    assert.match(live.textContent, /Type a prompt first/);
    assert.equal(live.classList.contains('err'), true);
    pp.setText(PROMPT);
    // the region is polite status text from start to end; the ticking line is no live region at all
    assert.deepEqual(attrs, [], `the live region's attributes were changed: ${JSON.stringify(attrs)}`);
    assert.deepEqual([live.attrs.role, live.attrs['aria-live']], ['status', 'polite']);
    assert.deepEqual([tickEl.attrs.role, tickEl.attrs['aria-live']], [undefined, 'off']);
    assert.equal(tickEl.closest('[role="status"]'), null);
    assert.equal(tickEl.closest('[aria-live="polite"]'), null);
  } finally {
    delete live.textContent;
    delete live.setAttribute;
  }
});

test('a read with nothing new touches no row: keyboard focus and the text pair stay; a changed row keeps the focus it had', async () => {
  const spec = await startFresh();
  server.next.push(richJob(spec));
  await tick();
  const before = rows().slice();
  const pres = byId('pm-cmp-pair').querySelectorAll('pre');
  assert.equal(pres.length, 2);
  // what qualifies a verdict is text of the row, not a tooltip
  assert.deepEqual(notesOf(before[0]), ['The typed target is 3 tokens here: only its first, “·a”, is scored.']);
  assert.match(cells(before[1])[3], /^rank 1 \(tied\) · p 70%/);
  assert.match(notesOf(before[1])[0], /^Tied for first with 1 other token/);
  assert.match(cells(before[3])[3], /^the prompt is 600 tokens for this checkpoint's tokenizer; the limit is 512\. .* shorten the prompt$/);
  assert.equal(before[3].children[3].className, 'err');
  assert.equal(subOf(before[0]), '7.6 s (load 7.1 s, forward 0.40 s)');
  // focus on the first-pass row's button, then on a pair column; five reads in which only the clock moves
  const btnB = before[1].querySelector('button');
  btnB.focus();
  for (let k = 0; k < 5; k++) {
    server.next.push(richJob(spec, { elapsed_s: 5 + k, current: { index: 2, name: 'c', phase: k % 2 ? 'probe' : 'load', generated: 0, max_new_tokens: 0 } }));
    await tick();
    assert.equal(document.activeElement, btnB, 'the focused button is still the element in the table');
    assert.equal(btnB.closest('tbody'), byId('pm-cmp-table').querySelector('tbody'));
  }
  rows().forEach((tr, i) => assert.equal(tr, before[i], `row ${i} was rebuilt by a read with nothing new`));
  byId('pm-cmp-pair').querySelectorAll('pre').forEach((pre, i) => assert.equal(pre, pres[i], 'the text pair was rebuilt'));
  pres[0].focus();
  server.next.push(richJob(spec, { elapsed_s: 11 }));
  await tick();
  assert.equal(document.activeElement, pres[0]);
  assert.equal(pres[0].closest('#pm-cmp-pair'), byId('pm-cmp-pair'));
  // the running row finishes while its button has the focus: only that row is replaced, and its new button is focused
  const btnC = before[2].querySelector('button');
  btnC.focus();
  const done = RICH();
  done[2] = result('c', 'fail');
  server.next.push(richJob(spec, { results: done, finished: 4, state: 'done', current: null }));
  await tick();
  const after = rows();
  assert.deepEqual([after[0] === before[0], after[1] === before[1], after[2] === before[2], after[3] === before[3]], [true, true, false, true]);
  assert.equal(after[2].dataset.verdict, 'fail');
  assert.equal(document.activeElement, after[2].querySelector('button'));
  assert.notEqual(document.activeElement, btnC);
  assert.equal(document.activeElement.closest('tbody'), byId('pm-cmp-table').querySelector('tbody'));
  byId('pm-cmp-pair').querySelectorAll('pre').forEach((pre, i) => assert.equal(pre, pres[i]));
});

test('a server that stops answering: longer waits, then the page gives up, says so and gives Run back', async () => {
  const spec = await startFresh();
  const reads = () => calls.filter((c) => c === 'GET compare/status').length;
  const live = byId('pm-cmp-progress'), retry = byId('pm-cmp-retry');
  assert.equal(retry.style.display, 'none');
  // one unanswered read, then an answer: back to one read a second, nothing lost
  server.fail['compare/status'] = 'network';
  let r0 = reads();
  await tick();
  assert.equal(reads(), r0 + 1);
  assert.match(live.textContent, /^Could not read the comparison \(the viewer server does not answer\)\. Trying again/);
  assert.deepEqual([pp.compare.state().fails, pp.compare.state().lost, byId('pm-run').disabled], [1, false, true]);
  delete server.fail['compare/status'];
  await tick();                                       // the wait after one failure: this tick is skipped
  assert.equal(reads(), r0 + 1);
  await tick();
  assert.equal(reads(), r0 + 2);
  assert.deepEqual([pp.compare.state().fails, live.textContent, live.classList.contains('err')], [0, 'Comparing: 0 of 4 checkpoints done', false]);
  await tick();
  assert.equal(reads(), r0 + 3, 'one read a second again');

  // the server is gone (a 500 counts like no answer): reads at ticks 1, 3, 7, 15 and 31, then no more
  server.fail['compare/status'] = { status: 500, error: 'internal error (X)' };
  r0 = reads();
  const readAt = [];
  let writes = 0, last = live.textContent;
  for (let t = 1; t <= 31; t++) {
    const n = reads();
    await tick();
    if (reads() > n) readAt.push(t);
    if (live.textContent !== last) { writes++; last = live.textContent; }
    if (t < 31) assert.deepEqual([pp.compare.state().lost, byId('pm-run').disabled, pollTimers().length], [false, true, 1], `tick ${t}`);
  }
  assert.deepEqual(readAt, [1, 3, 7, 15, 31], 'the next read comes 2, 4, 8 and 16 s after a failed one');
  assert.equal(writes, 2, 'said once that it is trying again, once that it stopped');
  const st = pp.compare.state();
  assert.deepEqual([st.lost, st.running, st.polling, st.fails], [true, false, false, 5]);
  assert.equal(pollTimers().length, 0, 'nothing polls any more');
  assert.match(live.textContent, /^Stopped following the comparison: 5 reads in a row failed \(internal error \(X\)\)\. It may still be running on the server\./);
  assert.match(live.textContent, /Run is available again/);
  assert.equal(live.classList.contains('err'), true);
  assert.equal(byId('pm-cmp-tick').textContent, '');
  assert.equal(retry.style.display, '');
  // the page is not stuck: Run and Start work again, and what was read so far is still shown
  assert.equal(byId('pm-run').disabled, false);
  assert.equal(byId('pm-cmp-start').disabled, false);
  assert.equal(byId('pm-cmp-start').textContent, 'Start comparison');
  assert.equal(rows().length, 4);
  for (let k = 0; k < 5; k++) await tick();
  assert.equal(reads(), r0 + 5);
  // "Check again" while the server is still away: said, still not stuck
  retry.click();
  await flush();
  assert.equal(reads(), r0 + 6);
  assert.match(live.textContent, /^Could not read the comparison: internal error \(X\)\.$/);
  assert.deepEqual([pp.compare.state().lost, byId('pm-run').disabled, pollTimers().length], [true, false, 0]);
  // the server is back and the job is still running: followed again, Run held again
  delete server.fail['compare/status'];
  server.next.push(makeJob(spec, { a: 'fail', b: 'running', c: 'pending', d: 'pending' }));
  retry.click();
  await flush();
  assert.deepEqual([pp.compare.state().lost, pp.compare.state().fails, byId('pm-run').disabled, pollTimers().length], [false, 0, true, 1]);
  assert.equal(retry.style.display, 'none');
  assert.equal(live.textContent, 'Comparing: 1 of 4 checkpoints done');
  server.next.push(makeJob(spec, { a: 'fail', b: 'pass', c: 'fail', d: 'pass' }, { state: 'done' }));
  await tick();
  assert.equal(pollTimers().length, 0);
  assert.equal(byId('pm-run').disabled, false);
  pp.close();
});
