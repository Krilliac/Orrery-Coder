// Neural Cathedral overlays: under-trained tokens, the RoPE spectrum band, the NorMuon row-gain lens and the
// training-signal panels (schedule, optimizer state, FP8 precision, benchmark receipts).
//
// Every number shown here comes from /api/overlays/* (overlays.py). This file only formats and draws; where the
// server says "not_recorded" the page says so. The exported functions are pure and are unit-tested in node
// (orrery/tests/js/neural_map_overlays.test.mjs); the browser part starts only when index.html has published
// window.__orreryOverlayHost.

const TAU = Math.PI * 2;

// ---------------------------------------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------------------------------------
export function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
export const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

export function fmtTokens(n) {
  if (!isNum(n)) return '—';
  const a = Math.abs(n);
  if (a >= 1e9) return `${(n / 1e9).toFixed(a >= 1e10 ? 2 : 3).replace(/\.?0+$/, '')}B`;
  if (a >= 1e6) return `${(n / 1e6).toFixed(1).replace(/\.0$/, '')}M`;
  if (a >= 1e3) return `${(n / 1e3).toFixed(1).replace(/\.0$/, '')}K`;
  return String(Math.round(n));
}
export function fmtSig(v, digits = 3) {
  if (!isNum(v)) return '—';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(Math.max(0, digits - 1));
  return String(Number(v.toPrecision(digits)));
}
export function fmtPct(v, digits = 1) {
  return isNum(v) ? `${(v * 100).toFixed(digits)}%` : '—';
}

// The band draws at most `maxRings` rings. Up to that many RoPE pairs each pair has its own ring; above it a ring
// stands for a run of consecutive pairs and is drawn with the first one's turns.
export function ropeRings(pairs, maxRings = 64) {
  return pairs > 0 ? Math.min(maxRings, Math.floor(pairs)) : 0;
}
// Which ring a radius inside the band falls on (ring 0 = fastest pairs, at the inner edge) and the pairs it stands
// for: { ring, rings, first, last }, or null outside the band.
export function ropeRingPairs(radius, r0, r1, pairs, maxRings = 64) {
  const rings = ropeRings(pairs, maxRings);
  if (!isNum(radius) || !rings || !(r1 > r0)) return null;
  const u = (radius - r0) / (r1 - r0);
  if (u < 0 || u > 1) return null;
  const ring = Math.min(rings - 1, Math.floor(u * rings));
  const first = Math.floor(ring * pairs / rings);
  const last = Math.max(first, Math.floor((ring + 1) * pairs / rings) - 1);
  return { ring, rings, first, last };
}
// The pair whose turns ring `ring` is drawn with.
export function ropeRingSource(ring, pairs, maxRings = 64) {
  const rings = ropeRings(pairs, maxRings);
  return rings ? Math.floor(ring * pairs / rings) : -1;
}

// Linear interpolation on a sorted polyline [[x, y], ...]; exact for the piecewise-linear WSD curve.
export function interpCurve(points, x) {
  if (!Array.isArray(points) || !points.length) return null;
  if (x <= points[0][0]) return points[0][1];
  for (let i = 1; i < points.length; i++) {
    const [x1, y1] = points[i];
    if (x <= x1) {
      const [x0, y0] = points[i - 1];
      return x1 === x0 ? y1 : y0 + (y1 - y0) * (x - x0) / (x1 - x0);
    }
  }
  return points[points.length - 1][1];
}

// log2 colour range of the row-gain lens: one symmetric range [-m, m] with m = max(|log2 p05|, |log2 p95|), so a
// gain of 1x sits at the centre and equal distances from the centre are equal ratios on both sides.
export function optLensRange(stats) {
  const mag = (v) => (isNum(v) && v > 0 ? Math.abs(Math.log2(v)) : 0);
  const m = stats ? Math.max(mag(stats.p05), mag(stats.p95)) : 0;
  const half = m > 0 ? Math.max(0.05, m) : 0.5;
  return [-half, half];
}
// Palette position of a gain: 0 = range[0] or below, 0.5 = exactly 1x, 1 = range[1] or above; -1 = no data.
// The neuron shader in index.html computes the same expression from uOvMin / uOvMax.
export function optLensT(v, range) {
  if (!(v > 0)) return -1;
  const l = Math.log2(v);
  const t = l < 0 ? 0.5 - 0.5 * l / range[0] : 0.5 + 0.5 * l / range[1];
  return Math.max(0, Math.min(1, t));
}
// The gain drawn at palette position t (inverse of optLensT): the true value, used for the tick labels.
export function optLensValue(t, range) {
  return t < 0.5 ? 2 ** (range[0] * (1 - 2 * t)) : 2 ** (range[1] * (2 * t - 1));
}
export function fmtGain(v) {
  if (!isNum(v)) return '—';
  return `${v >= 10 ? v.toFixed(0) : v >= 1 ? Number(v.toFixed(1)) : Number(v.toFixed(2))}×`;
}

// [layers, neurons, 2] gate/up row gains -> one value per neuron (geometric mean); NaN or <= 0 -> -1 (no data).
export function combineOptChannels(pairs, out) {
  const n = out.length;
  for (let i = 0; i < n; i++) {
    const g = pairs[i * 2], u = pairs[i * 2 + 1];
    out[i] = g > 0 && u > 0 ? Math.sqrt(g * u) : -1;
  }
  return out;
}

// Wait before the next try of a failed fetch: 2 s, 4 s, 8 s ... capped at 30 s.
export function retryDelayMs(failures) {
  return Math.min(30000, 2000 * 2 ** Math.max(0, Math.min(10, failures - 1)));
}

// Loads the overlay document of a snapshot, at most once at a time per id, and backs off when it fails: the server
// answers 404 for a snapshot that has no overlay document, and that answer does not change from one tick to the
// next. want(id) is safe to call on every tick. It fetches when the id is not cached, not in flight, has failed
// fewer than `limit` times and its wait (retryDelayMs) is over. onData(id) is called only when a document was
// cached: a failure changes nothing that is shown, so it must not redraw anything. reset() forgets the failures
// (Rescan, or a reloaded snapshot index), not the documents.
//   fetchJson(id) -> Promise of the document, or of null / a rejection when there is none
export const SNAPSHOT_RETRY_LIMIT = 6;
export function makeSnapshotLoader({ fetchJson, now, onData, limit = SNAPSHOT_RETRY_LIMIT }) {
  const cache = new Map();
  const pending = new Set();
  const failed = new Map();        // id -> { failures, retryAt }
  let epoch = 0;                   // reset() while a fetch is in flight: its failure belongs to the old count
  const ready = (id) => {
    const f = failed.get(id);
    return !f || (f.failures < limit && now() >= f.retryAt);
  };
  async function want(id) {
    if (!id || cache.has(id) || pending.has(id) || !ready(id)) return false;
    pending.add(id);
    const started = epoch;
    let doc = null;
    try { doc = await fetchJson(id); } catch (e) { doc = null; }
    pending.delete(id);
    if (doc !== null && doc !== undefined) {
      cache.set(id, doc);
      failed.delete(id);
      onData(id);
    } else if (started === epoch) {
      const failures = (failed.get(id) ? failed.get(id).failures : 0) + 1;
      failed.set(id, { failures, retryAt: now() + retryDelayMs(failures) });
    }
    return true;
  }
  return {
    cache, want,
    reset() { failed.clear(); epoch += 1; },
    failures: (id) => (failed.get(id) ? failed.get(id).failures : 0),
    gaveUp: (id) => !!failed.get(id) && failed.get(id).failures >= limit,
  };
}

// Where to move a panel so it no longer covers `other` (rects are { left, top, right, bottom } in CSS pixels).
// Returns null when they do not overlap, else one of { bottom }, { left } or { right }: how far to pull that edge in.
export function avoidOverlap(mine, other, gap = 8) {
  if (!mine || !other) return null;
  const w = Math.min(mine.right, other.right) - Math.max(mine.left, other.left);
  const h = Math.min(mine.bottom, other.bottom) - Math.max(mine.top, other.top);
  if (!(w > 0 && h > 0)) return null;
  if (h <= w && other.bottom >= mine.bottom) return { bottom: h + gap };      // the other panel sits along our lower edge
  if (other.left <= mine.left) return { left: w + gap };
  if (other.right >= mine.right) return { right: w + gap };
  return { bottom: mine.bottom - other.top + gap };
}

const shownText = (t) => String(t ?? '').replace(/^ +| +$/g, (sp) => '␣'.repeat(sp.length));
const FLAG = { never: 'never seen in training data', weak: 'weak' };

export function undertrainedTooltip(m) {
  const never = m.k === 'never';
  const title = `${never ? 'Never seen in training data' : 'Weak token'} · id ${esc(m.id)}`;
  const html = `<code>${esc(shownText(m.t))}</code><br>`
    + `score (cosine to the mean of the never-seen rows) <b>${isNum(m.cos) ? m.cos.toFixed(4) : '—'}</b>`
    + `${isNum(m.rank) ? ` · rank ${m.rank}` : ''}<br>`
    + `shard count ${isNum(m.count) ? m.count.toLocaleString('en-US') : '—'}${never ? '' : ' <span class="tt-hint">(seen, but its embedding sits with the never-seen rows)</span>'}`
    + `${isNum(m.n) ? `<br>‖e‖ ${m.n.toFixed(3)}` : ''}`;
  return { title, html };
}

// Several flagged tokens on one point of the base (never-seen rows are nearly identical): one tooltip for all.
export function clusterTooltip(ms, limit = 10) {
  const never = ms.filter((m) => m.k === 'never').length;
  const show = [...ms].sort((a, b) => (isNum(b.cos) ? b.cos : -2) - (isNum(a.cos) ? a.cos : -2)).slice(0, limit);
  const rows = show.map((m) => `<code>${esc(shownText(m.t))}</code> <span class="tt-hint">id ${esc(m.id)} · ${m.k === 'never' ? 'never seen' : 'weak'} · ${isNum(m.cos) ? m.cos.toFixed(4) : '—'}</span>`).join('<br>');
  const html = `<b>${never}</b> never seen in training data · <b>${ms.length - never}</b> weak<br>`
    + `<span class="tt-hint">Their embedding rows are nearly identical, so they land on one point of the PCA base. Highest scores (cosine to the mean of the never-seen rows):</span><br>${rows}`
    + `${ms.length > limit ? `<br><span class="tt-hint">+ ${ms.length - limit} more · full list: Training signals → Under-trained tokens</span>` : ''}`;
  return { title: `Under-trained tokens · ${ms.length} at this point`, html };
}

// Index of the point of [[x, y], ...] nearest to (px, py) within `radius`, or -1. Null entries are skipped.
export function nearestWithin(points, px, py, radius) {
  let best = -1, bestD = radius;
  for (let i = 0; i < points.length; i++) {
    const q = points[i];
    if (!q) continue;
    const d = Math.hypot(q[0] - px, q[1] - py);
    if (d <= bestD) { bestD = d; best = i; }
  }
  return best;
}

// Greedy grouping of points [[x, y, z], ...] that lie within `radius` of a group's first member.
export function groupNearby(points, radius) {
  const groups = [];
  const used = new Uint8Array(points.length);
  for (let i = 0; i < points.length; i++) {
    if (used[i]) continue;
    const g = [i];
    used[i] = 1;
    for (let j = i + 1; j < points.length; j++) {
      if (used[j]) continue;
      const dx = points[j][0] - points[i][0], dy = points[j][1] - points[i][1], dz = points[j][2] - points[i][2];
      if (dx * dx + dy * dy + dz * dz <= radius * radius) { g.push(j); used[j] = 1; }
    }
    groups.push(g);
  }
  return groups;
}

export function undertrainedSummary(ut) {
  if (!ut || ut.status !== 'ok') return { has: false, text: 'not recorded', reason: (ut && ut.reason) || 'no overlay data' };
  return { has: true, never: ut.never_trained_count, weak: ut.weak_count,
    text: `${ut.never_trained_count} never seen · ${ut.weak_count} weak` };
}

const tag = (kind, extra) => kind === 'meas' ? `<span class="tag meas">measured${extra ? ` · ${esc(extra)}` : ''}</span>` : '<span class="tag struct">structural</span>';
const lead = (text) => `<div class="ov-lead">${esc(text)}</div>`;
// An empty state: a title, one line per fact (escaped text), then trusted html (chips).
const missing = (title, lines, html = '') => `<div class="ov-empty"><b>${esc(title)}</b>${(Array.isArray(lines) ? lines : [lines]).filter(Boolean).map((l) => `<span>${esc(l)}</span>`).join('')}${html}</div>`;

// Chip text of a snapshot: its token count, with "· HF" on a cloud pull that shares the count with another snapshot.
export function chipLabel(e, list) {
  const dup = (list || []).some((o) => o !== e && o.id !== e.id && o.global_tokens === e.global_tokens);
  return `${fmtTokens(e.global_tokens)}${dup && e.kind === 'hf_cloud' ? ' · HF' : ''}`;
}

// "Available on: [chips]" for an empty state: buttons that jump to a snapshot which has the data.
export function availableHtml(ids, snaps) {
  const list = (snaps || []).filter((e) => (ids || []).includes(e.id));
  if (!list.length) return '<span>Available on: no snapshot yet.</span>';
  return `<span class="ov-avail">Available on: ${list.map((e) => `<button type="button" class="ov-chip ov-jump" data-snap="${esc(e.id)}" title="Show ${esc(e.label ?? e.id)}">${esc(chipLabel(e, snaps))}</button>`).join(' ')}</span>`;
}

export function benchmarkHtml(bm, runBm) {
  const top = lead('Held-out scores recorded for exactly this checkpoint.');
  if (!bm || bm.status !== 'ok' || !bm.receipt) {
    const why = bm && bm.status === 'no_receipt_for_snapshot'
      ? bm.reason : 'No quality-baseline receipt has been recorded for this checkpoint.';
    const loaded = runBm
      ? `Receipts loaded: ${isNum(runBm.receipts) ? runBm.receipts : 0}${runBm.baseline_dir_configured ? '' : ' (the server was started without --baseline-dir)'}. Matching: ${runBm.matching || 'weights SHA-256 first, else checkpoint label = snapshot tag'}.`
      : '';
    return top + missing('No benchmark receipt for this snapshot', [why, 'Receipts are <label>.baseline.json files written by orrery/quality_baseline.py and read from --baseline-dir.', loaded]);
  }
  const r = bm.receipt;
  const a = r.anchor;
  const rows = (r.suites || []).map((s) => {
    if (s.status && s.status !== 'ok') {
      return `<tr><td>${esc(s.suite)}</td><td colspan="7"><span class="ov-bad">${esc(s.status)}</span> <span class="ov-dim">not measured in this receipt</span></td></tr>`;
    }
    const valid = s.valid === true ? '<span class="ov-ok">valid</span>' : s.valid === false ? '<span class="ov-bad">invalid</span>' : '<span class="ov-dim">unknown</span>';
    const rate = isNum(s.rate) ? `${fmtPct(s.rate)} <span class="ov-dim">${esc(s.passed)}/${esc(s.n)}</span>` : '—';
    const ci = isNum(s.ci_lo) && isNum(s.ci_hi) ? `${fmtPct(s.ci_lo, 0)}–${fmtPct(s.ci_hi, 0)}` : '—';
    return `<tr title="${esc(s.validity_reason || '')}"><td>${esc(s.suite)}</td><td>${rate}</td><td>${ci}</td><td>${valid}</td>`
      + `<td>${fmtPct(s.repetition_rate)}</td><td>${fmtPct(s.output_limit_rate)}</td><td>${fmtPct(s.eos_rate)}</td><td>${fmtPct(s.stop_string_rate)}</td></tr>`;
  }).join('');
  const how = bm.matched_by === 'label'
    ? `label <span class="ov-dim">(${Array.isArray(bm.progress_checked) && bm.progress_checked.length ? `${esc(bm.progress_checked.join(' and '))} agree` : 'the receipt records no step or tokens to cross-check'}; weaker than a hash match)</span>`
    : esc(bm.matched_by);
  return top + `<div class="ov-facts">${tag('meas')} receipt <code>${esc(r.file)}</code> · matched by <b>${how}</b>`
    + ` · mode ${esc(r.mode ?? '—')} · ${esc(r.device ?? '—')}/${esc(r.dtype ?? '—')} · ${esc(r.created_utc ?? '')}</div>`
    + `<div class="ov-cards">`
    + `<div class="kv-card"><div class="k">Anchor BPB</div><div class="v">${a && isNum(a.bpb) ? a.bpb.toFixed(4) : '—'}</div><div class="s">bits per byte, held-out anchor</div></div>`
    + `<div class="kv-card"><div class="k">Macro BPB</div><div class="v">${a && isNum(a.macro_bpb) ? a.macro_bpb.toFixed(4) : '—'}</div><div class="s">${a && isNum(a.languages_scored) ? `${a.languages_scored} language(s)` : ''}</div></div>`
    + `</div>`
    + `<table class="ov-table"><thead><tr><th>suite</th><th>pass@1</th><th>95% CI</th><th>validity</th><th>repetition</th><th>output limit</th><th>EOS</th><th>stop string</th></tr></thead><tbody>${rows || '<tr><td colspan="8">no pass@1 suites in this receipt</td></tr>'}</tbody></table>`
    + `<div class="ov-note">Repetition = share of generations with rep4 ≥ 0.5; output limit = share stopped by max_new_tokens${isNum(r.max_new_tokens) ? ` (${r.max_new_tokens})` : ''}; EOS / stop string = share ended that way. A suite marked invalid failed its reference or negative controls.</div>`;
}

const SUPPLY_STATE = 'Supply the training state with --train-state [SNAPSHOT_ID=]PATH (server.py or overlays.py) to see momentum and second-moment statistics.';

export function optimizerHtml(opt, avail, snaps) {
  const top = lead('What the optimizer was carrying at this snapshot: Muon momentum, the second moments of NorMuon (Muon with a per-row normaliser) and of AdamW.');
  if (!opt || opt.status !== 'ok') {
    const chips = availableHtml(avail, snaps);
    if (opt && opt.status === 'state_mismatch') {
      const gap = opt.check && isNum(opt.check.max_abs_diff) ? ` (largest gap ${fmtSig(opt.check.max_abs_diff, 2)} over ${opt.check.compared} norm gains)` : '';
      return top + missing('The supplied training state does not match this snapshot', [`Its weights differ from the snapshot's${gap}, so its optimizer state is not shown.`, SUPPLY_STATE], chips);
    }
    if (opt && opt.status === 'mapping_failed') {
      return top + missing('Optimizer state could not be mapped to parameter names', [opt.reason, SUPPLY_STATE], chips);
    }
    return top + missing('No optimizer state for this snapshot', ['Its weights were read without a training state.', SUPPLY_STATE], chips);
  }
  const o = opt.optimizer_options || {};
  const head = `<div class="ov-facts">${tag('meas')} <code>${esc(opt.state_file)}</code> · state step ${esc(opt.state_step)} · matched by ${esc(opt.matched_by)}`
    + `${opt.weights_check && isNum(opt.weights_check.max_abs_diff) ? ` · weights check: max gap ${fmtSig(opt.weights_check.max_abs_diff, 2)} over ${opt.weights_check.compared} gains` : ''}`
    + ` · NorMuon ${o.normuon ? `on (β₂ ${esc(o.normuon_beta2)})` : 'off'} · Newton–Schulz ${esc(o.ns_mode ?? '—')} · state ${esc(String(o.state_dtype ?? '—').replace('torch.', ''))}</div>`;
  const roles = ['o_proj', 'qkv_proj', 'down_proj', 'gate_up_proj'];
  const maxByRole = {};
  for (const role of roles) maxByRole[role] = Math.max(1e-12, ...(opt.layers || []).map((l) => (l.momentum_norm || {})[role] || 0));
  const rows = (opt.layers || []).map((l) => {
    const cells = roles.map((role) => {
      const v = (l.momentum_norm || {})[role];
      return `<td class="ov-bar"><i style="width:${isNum(v) ? (100 * v / maxByRole[role]).toFixed(1) : 0}%"></i><span>${fmtSig(v)}</span></td>`;
    }).join('');
    const ns = l.neuron_row_gain;
    return `<tr><td>L${esc(l.layer)}</td>${cells}<td>${ns ? `${fmtSig(ns.p05)} – ${fmtSig(ns.p95)}` : '—'}</td><td>${ns ? `${fmtSig(ns.min, 2)} / ${fmtSig(ns.max, 2)}` : '—'}</td></tr>`;
  }).join('');
  const adam = {};
  for (const t of opt.tensors || []) {
    if (t.kind !== 'adamw' || !t.exp_avg_sq) continue;
    const g = adam[t.role] || (adam[t.role] = { n: 0, mean: [], max: 0, zero: [] });
    g.n += 1; g.mean.push(t.exp_avg_sq.mean); g.max = Math.max(g.max, t.exp_avg_sq.max || 0); g.zero.push(t.exp_avg_sq.zero_frac);
  }
  const med = (a) => { const s = a.filter(isNum).sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : null; };
  const adamRows = Object.keys(adam).map((role) => `<tr><td>${esc(role)}</td><td>${adam[role].n}</td><td>${fmtSig(med(adam[role].mean))}</td><td>${fmtSig(adam[role].max)}</td><td>${fmtPct(med(adam[role].zero), 2)}</td></tr>`).join('');
  const ez = opt.embedding_rows_never_updated || {};
  return top + head
    + `<div class="ov-cols"><div><div class="ov-h">Muon / NorMuon tensors · momentum ‖m‖<sub>F</sub> per layer</div>`
    + `<table class="ov-table"><thead><tr><th></th><th>o_proj</th><th>qkv_proj</th><th>down_proj</th><th>gate_up_proj</th><th title="NorMuon row gain of the layer's neurons, 5th–95th percentile. Above 1: rows whose orthogonalised update has been small. Not a step size.">row gain × p05–p95</th><th>min / max</th></tr></thead><tbody>${rows}</tbody></table></div>`
    + `<div><div class="ov-h">AdamW tensors · second moment <code>exp_avg_sq</code></div>`
    + `<table class="ov-table"><thead><tr><th>tensor</th><th title="number of tensors in the group">n</th><th title="mean of exp_avg_sq per tensor; median over the tensors of the group">mean</th><th title="largest entry of exp_avg_sq">max</th><th title="share of entries that are exactly zero">zero</th></tr></thead><tbody>${adamRows}</tbody></table>`
    + `<div class="ov-note">Embedding rows the optimizer never updated (all-zero <code>exp_avg_sq</code>): <b>${isNum(ez.count) ? ez.count : '—'}</b>${Array.isArray(ez.ids) && ez.ids.length ? ` · ids ${esc(ez.ids.slice(0, 24).join(', '))}${ez.ids.length > 24 ? ', …' : ''}` : ''}. This is a different test from the Under-trained tokens tab: a row can receive gradient (for example through the tied output head) without its token ever appearing in the training data.</div>`
    + `<div class="ov-note">${esc((opt.neuron_field || {}).definition || '')} NorMuon stores one second moment per output row: for <code>gate_up_proj</code> those are the neurons' gate and up rows (the lens shows √(gate×up)); for <code>o_proj</code> and <code>down_proj</code> the rows are residual dimensions, so they are summarised here only.</div></div></div>`;
}

// `snaps` is run.schedule.snapshots: each entry carries the side it belongs to and the regime the server derived
// from that side's own config (never from the other run's).
export function fp8Html(run, snapOverlay, snaps) {
  const fp8 = (run && run.fp8) || {};
  const local = fp8.configured;
  const prec = snapOverlay && snapOverlay.precision;
  const st = snapOverlay && snapOverlay.fp8_state;
  const lp = (st && st.status === 'ok' && st.lowprec_opts) || null;
  const localSwitch = local && isNum(local.switch_tokens)
    ? `The FP8 → BF16 switch at ${fmtTokens(local.switch_tokens)} comes from the local run_start config (fp8_decay_to_bf16_frac ${local.decay_to_bf16_frac}) and applies to the local run only.`
    : '';
  let notice = '';
  if (prec && prec.side === 'cloud') {
    const own = prec.status === 'ok'
      ? `Its own training state records ${isNum(prec.switch_tokens) ? `a switch at ${fmtTokens(prec.switch_tokens)}` : 'no FP8 → BF16 switch'}; that is what is shown.`
      : `Its precision regime is ${prec.reason}. ${prec.assume || ''}`;
    notice = `<div class="ov-warn"><b>Two runs, two configs.</b> This snapshot was trained by the cloud relay, a separate run started with its own arguments (${esc(prec.side_reason || 'after the hand-off')}). ${esc(localSwitch)} ${esc(own)}</div>`;
  } else if (lp && local && isNum(lp.fp8_decay_to_bf16_frac) && isNum(local.decay_to_bf16_frac) && lp.fp8_decay_to_bf16_frac !== local.decay_to_bf16_frac) {
    notice = `<div class="ov-warn"><b>Configs disagree.</b> This snapshot's training state has fp8_decay_to_bf16_frac = ${esc(lp.fp8_decay_to_bf16_frac)}; `
      + `the local run_start record has ${esc(local.decay_to_bf16_frac)}. The regime and switch point below follow the run_start record; `
      + `${lp.fp8_decay_to_bf16_frac > 0 ? 'the state would put the switch elsewhere.' : 'under the state\'s own config no switch is scheduled.'}</div>`;
  }
  const relay = prec && prec.relay;
  const src = prec && prec.config_source ? `from ${prec.config_source}` : '';
  let cards;
  if (prec && prec.status === 'ok') {
    cards = `<div class="kv-card"><div class="k">Selected snapshot</div><div class="v ${prec.regime === 'fp8' ? 'ov-fp8' : 'ov-bf16'}">${prec.regime === 'fp8' ? 'FP8' : 'BF16'}</div><div class="s">${esc(prec.reason)}</div></div>`
      + `<div class="kv-card"><div class="k">Recipe</div><div class="v">${esc(prec.recipe ?? 'none')}</div><div class="s">scale = amax / fp8_max, per tensor, per matmul</div></div>`
      + `<div class="kv-card"><div class="k">FP8 → BF16 switch</div><div class="v">${isNum(prec.switch_tokens) ? fmtTokens(prec.switch_tokens) : 'none'}</div><div class="s">${esc(prec.switch_source === 'logged event' ? 'logged by the trainer' : `configured, ${src}`)}</div></div>`;
  } else {
    cards = `<div class="kv-card"><div class="k">Selected snapshot</div><div class="v ov-dim">not recorded</div><div class="s">${esc((prec && prec.reason) || 'no overlay data')}</div></div>`
      + `<div class="kv-card"><div class="k">Relay config seen elsewhere</div><div class="v ${relay ? (relay.regime === 'fp8' ? 'ov-fp8' : 'ov-bf16') : 'ov-dim'}">${relay ? `${relay.regime === 'fp8' ? 'FP8' : 'BF16'}?` : '—'}</div><div class="s">${esc(relay ? `${relay.config_source}: ${relay.reason}` : 'no cloud training state has been supplied')}</div></div>`
      + `<div class="kv-card"><div class="k">FP8 → BF16 switch</div><div class="v ov-dim">not recorded</div><div class="s">${esc(local && isNum(local.switch_tokens) ? `the ${fmtTokens(local.switch_tokens)} switch is the local run's` : '')}</div></div>`;
  }
  const strip = (snaps || []).map((e) => {
    const name = esc(chipLabel(e, snaps));
    const where = e.side === 'cloud' ? 'cloud relay' : 'local run';
    if (e.regime) return `<span class="ov-chip ${e.regime === 'fp8' ? 'ov-fp8' : 'ov-bf16'}" title="${esc(e.label)} · ${where}">${name} ${e.regime.toUpperCase()}</span>`;
    return `<span class="ov-chip ov-dim" title="${esc(e.label)} · ${where} · ${e.relay_regime ? `another relay state records ${esc(e.relay_regime.toUpperCase())}` : 'no relay config recorded'}">${name} not recorded</span>`;
  }).join('');
  let stateHtml;
  if (lp) {
    stateHtml = `<div class="ov-note">${tag('meas')} This snapshot's training state (run ${esc(st.run_id ?? '—')}) stores `
      + `<b>${st.scales_stored ? `${st.scale_tensors_stored.length} scale tensor(s)` : 'no FP8 scale or amax tensor'}</b>. `
      + `Its run_config records ocp_fp8_linear = ${esc(lp.ocp_fp8_linear)}, recipe ${esc(lp.ocp_fp8_recipe)}, fp8_decay_to_bf16_frac = ${esc(lp.fp8_decay_to_bf16_frac)}, sr_bf16_weights = ${esc(lp.sr_bf16_weights)}.</div>`;
  } else {
    stateHtml = `<div class="ov-note">No training state for this snapshot, so there is no state file to check for stored scales.</div>`;
  }
  return lead('Which number format the linear layers computed in at each snapshot.')
    + notice
    + `<div class="ov-cards">${cards}</div>`
    + stateHtml
    + `<div><div class="ov-h">Precision regime of every snapshot</div><div class="ov-strip">${strip || '<span class="ov-dim">no snapshots</span>'}</div>`
    + `<div class="ov-note">Local snapshots: the local run_start config${fp8.event ? ' and the trainer\'s logged switch record' : ''}. Cloud snapshots: their own training state when one was supplied, otherwise not recorded.</div></div>`
    + `<div class="ov-facts">${tag('struct')} ${esc(fp8.note || '')} <span class="ov-dim">Source: ${esc(fp8.source || '')}.</span></div>`;
}

export function tokensHtml(ut, avail, snaps) {
  const top = lead('Token ids whose embedding rows look untrained in this snapshot.');
  if (!ut || ut.status !== 'ok') {
    return top + missing('No under-trained token scan for this snapshot',
      [ut && ut.reason ? `Reason: ${ut.reason}.` : '', 'The scan needs the snapshot\'s weight file on disk and the shard token histogram (--token-histogram).'],
      availableHtml(avail, snaps));
  }
  const row = (m) => `<tr class="${m.k === 'never' ? 'ov-never' : 'ov-weak'}"><td>${esc(m.id)}</td><td><code>${esc(shownText(m.t))}</code></td><td>${isNum(m.cos) ? m.cos.toFixed(4) : '—'}</td><td>${isNum(m.rank) ? m.rank : '—'}</td><td>${isNum(m.count) ? m.count.toLocaleString('en-US') : '—'}</td></tr>`;
  const byScore = (a, b) => (isNum(b.cos) ? b.cos : -2) - (isNum(a.cos) ? a.cos : -2);
  const weak = (ut.markers || []).filter((m) => m.k !== 'never').sort(byScore);
  const never = (ut.markers || []).filter((m) => m.k === 'never').sort(byScore);
  const group = (cls, title, list) => list.length ? `<tr class="ov-group ${cls}"><th colspan="5">${esc(title)} · ${list.length}</th></tr>${list.map(row).join('')}` : '';
  const h = ut.histogram || {};
  return top + `<div class="ov-facts">${tag('meas', 'weights + shard histogram')} <b>${ut.weak_count}</b> weak ids (${esc(ut.definition.weak)}) and <b>${ut.never_trained_count}</b> ids never seen in training data (${esc(ut.definition.never)}). `
    + `Score: ${esc(ut.definition.score)}; median over the whole vocabulary ${fmtSig(ut.cosine_median_all)}, over the never-seen rows ${fmtSig(ut.cosine_median_never)}. `
    + `<span class="ov-dim">Histogram ${esc(h.parent ?? '')}/${esc(h.file ?? '')} · FIM rate ${esc(ut.fim_rate)}${ut.fim_ids_treated_as_trained ? ' (ids 10–12 treated as trained)' : ''}.</span></div>`
    + `<table class="ov-table"><thead><tr><th>id</th><th>token</th><th>score</th><th>rank</th><th>shard count</th></tr></thead><tbody>`
    + group('ov-weak', 'Weak: seen in training, but the embedding sits with the never-seen rows', weak)
    + group('ov-never', 'Never seen in training data: zero count in the shard histogram', never)
    + `</tbody></table>`;
}

// One chip per snapshot with the learning-rate multiplier logged at it, or "not logged".
export function snapshotLrStripHtml(list, selectedId) {
  if (!Array.isArray(list) || !list.length) return '<span class="ov-dim">no snapshots</span>';
  return list.map((e) => {
    const logged = isNum(e.lr_mult);
    return `<span class="ov-chip${e.id === selectedId ? ' ov-sel' : ''}" title="${esc(e.label ?? e.id)} · ${e.side === 'cloud' ? 'cloud relay' : 'local run'}${logged ? ` · logged at ${esc(fmtTokens(e.at_tokens))}` : ''}">`
      + `${esc(chipLabel(e, list))} ${logged ? `<b>×${fmtSig(e.lr_mult, 3)}</b>` : '<span class="ov-dim">not logged</span>'}</span>`;
  }).join('');
}

const wsdText = (c, origin) => `warmup ${c.warmup_steps} steps (${fmtTokens(c.warmup_tokens)} tokens), stable to ${fmtTokens(origin + c.stable_end_tokens)}, `
  + `${c.stable_end_tokens >= c.total_tokens ? `no decay phase, ends at ${fmtTokens(origin + c.total_tokens)}` : `linear decay to ${fmtSig(c.min_lr_ratio)}× at ${fmtTokens(origin + c.total_tokens)}`}. `
  + `Peak LR: Muon ${fmtSig(c.base_lr.muon)} · AdamW ${fmtSig(c.base_lr.adam)}.`;

export function scheduleFactsHtml(sched, snapOverlay, liveTok) {
  const top = lead('The planned learning-rate multiplier of each run against what its trainer logged. WSD = warmup, stable, decay.');
  if (!sched || sched.status !== 'ok') return top + missing('Schedule not recorded', sched && sched.reason);
  const c = sched.config;
  const cloud = sched.cloud;
  const lr = snapOverlay && snapOverlay.lr;
  const side = snapOverlay && snapOverlay.side && snapOverlay.side.side;
  const peak = lr && isNum(lr.muon_lr) ? ` → Muon ${fmtSig(lr.muon_lr)} · AdamW ${fmtSig(lr.adam_lr)}` : '';
  const note = lr && lr.config_note ? ` · <span class="ov-dim">${esc(lr.config_note)}</span>` : '';
  const logSrc = lr && lr.log_source ? ` <span class="${lr.log_matches_side === false ? 'ov-bad' : 'ov-dim'}">in the ${esc(lr.log_source)}</span>` : '';
  const lrTxt = lr && lr.status === 'ok'
    ? `${tag('meas')} recorded lr_mult <b>${fmtSig(lr.lr_mult, 4)}</b> at ${fmtTokens(lr.at_tokens)}${logSrc}${peak}${note}`
    : (snapOverlay ? `<span class="ov-dim">LR not logged at this snapshot${lr && lr.reason ? ` (${esc(lr.reason)})` : ''}</span>${note}` : '<span class="ov-dim">loading…</span>');
  // Another relay state's config is a hint on its own line, never part of the measured sentence.
  const relay = lr && lr.relay;
  const hint = relay
    ? `<div class="ov-facts ov-hintline"><span class="tag">relay config seen elsewhere</span> ${esc(lr.assume || '')} `
      + `${relay.base_lr && isNum(relay.base_lr.muon) ? `It records peak LR Muon ${fmtSig(relay.base_lr.muon)} · AdamW ${fmtSig(relay.base_lr.adam)}` : 'It records no peak LR'}`
      + `${isNum(relay.scheduled_lr_mult) ? ` and a scheduled multiplier of ${fmtSig(relay.scheduled_lr_mult, 4)} at this token count` : ''}. `
      + `<span class="ov-dim">${esc(relay.config_source || '')}</span></div>`
    : '';
  const sch = lr && isNum(lr.scheduled_lr_mult) ? ` · scheduled ${fmtSig(lr.scheduled_lr_mult, 4)} <span class="ov-dim">(${esc(lr.config_source || 'local run_start record')})</span>` : '';
  let cloudHtml = '';
  if (cloud && (sched.handoff || cloud.status === 'ok' || ((sched.recorded || {}).cloud || {}).count)) {
    const at = sched.handoff ? ` · starts at the hand-off, ${fmtTokens(sched.handoff.global_tokens)}` : '';
    cloudHtml = cloud.status === 'ok'
      ? `<div class="ov-facts">${tag('struct')} <b>Cloud relay schedule</b>${at} · ${esc(String(cloud.config.kind).toUpperCase())}: ${wsdText(cloud.config, cloud.origin_tokens)} `
        + `${isNum(cloud.config.fp8.switch_tokens) ? `FP8 → BF16 at ${fmtTokens(cloud.origin_tokens + cloud.config.fp8.switch_tokens)}.` : 'No FP8 → BF16 switch.'} <span class="ov-dim">${esc(cloud.config_source)}</span>`
        + `${(cloud.differing_snapshots || []).length ? ` <span class="ov-bad">Other relay states record a different schedule: ${esc(cloud.differing_snapshots.join(', '))}.</span>` : ''}</div>`
      : `<div class="ov-facts"><span class="tag">not recorded</span> <b>Cloud relay schedule</b>${at} · ${esc(cloud.reason || 'not recorded (cloud relay runs its own schedule)')}. The curve below is the local run's only; the relay's logged multiplier is drawn as measured.</div>`;
  }
  return top + `<div class="ov-facts">${tag('struct')} <b>Local run_start schedule</b> · ${esc(String(c.kind).toUpperCase())}: ${wsdText(c, 0)} `
    + `${isNum(c.fp8.switch_tokens) ? `FP8 → BF16 at ${fmtTokens(c.fp8.switch_tokens)} (local run only).` : 'No FP8 → BF16 switch configured.'} <span class="ov-dim">${esc(sched.config_source)}</span></div>`
    + cloudHtml
    + `<div class="ov-facts"><b>Selected snapshot</b> ${snapOverlay ? fmtTokens(snapOverlay.global_tokens) : '—'}${side ? ` <span class="ov-dim">(${side === 'cloud' ? 'cloud relay' : 'local run'})</span>` : ''}: ${lrTxt}${sch}`
    + `${liveTok > 0 ? ` · <b style="color:var(--green)">live</b> ${fmtTokens(liveTok)}` : ' · <span class="ov-dim">no live telemetry</span>'}</div>`
    + hint;
}

export function ropeFactsHtml(rope, mask) {
  const wl = rope.wavelength_tokens;
  const top = lead('How position reaches attention: every pair of head dimensions turns at its own fixed rate.')
    + `<div class="ov-facts">${tag('struct')} RoPE (rotary position embedding), θ = ${esc(rope.theta.toLocaleString('en-US'))}, head_dim ${esc(rope.head_dim)} → ${esc(rope.pairs)} dimension pairs. `
    + `Pair i turns by θ<sup>−2i/${esc(rope.head_dim)}</sup> rad per token: wavelengths from ${fmtSig(wl[0])} tokens (pair 0) to ${Math.round(wl[wl.length - 1]).toLocaleString('en-US')} tokens (pair ${wl.length - 1}). `
    + `Computed from the checkpoint config; nothing here is learned. <span class="ov-dim">Source: ${esc(rope.source)}.</span></div>`;
  const maskHtml = `<div class="ov-facts">${tag('struct')} <b>Document mask.</b> ${mask && mask.status === 'ok'
    ? `${esc(mask.note)} Document-start token: <code>${esc(mask.document_start_text ?? '?')}</code> (id ${esc(mask.document_start_id)}).`
      + `${mask.checkpoint_config_note ? ` <span class="ov-dim">Note: ${esc(mask.checkpoint_config_note)}</span>` : ''}`
    : esc((mask && mask.reason) || 'not recorded')}</div>`;
  return { top, mask: maskHtml };
}

// ---------------------------------------------------------------------------------------------------------
// Browser part
// ---------------------------------------------------------------------------------------------------------
const COL = { localCfg: '#b9a8ff', localRec: '#4fd8ff', cloudCfg: '#ff7ac8', cloudRec: '#ff7ac8', fp8: '#ffb347', live: '#5ff0b4', handoff: '#9fb0cf' };
const CSS = `
#ov-panel { position: fixed; left: 296px; right: 348px; bottom: 112px; height: min(46vh, 430px); z-index: 17; display: none;
  container-type: inline-size; container-name: ovp;
  flex-direction: column; overflow: hidden; background: var(--panel-strong, rgba(8,13,28,.94)); }
#ov-panel.open { display: flex; }
#ov-panel .dock-head { gap: 8px; }
#ov-title { flex: none; width: 250px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#ov-tabs { display: flex; gap: 4px; flex: 1; min-width: 0; flex-wrap: nowrap; overflow-x: auto; padding: 3px 2px;
  scrollbar-width: thin; scrollbar-color: rgba(120,175,255,.32) transparent; }
#ov-tabs .btn { padding: 3px 9px; font-size: 10px; flex: none; white-space: nowrap; }
#ov-tabs .btn:focus-visible, .ov-card:focus-visible, .ov-jump:focus-visible, #ov-body:focus-visible { outline: 2px solid var(--cyan, #4fd8ff); outline-offset: 1px; }
#ov-body { flex: 1; overflow: auto; padding: 0 14px 12px; font-size: 11px; line-height: 1.5; display: flex; flex-direction: column; gap: 9px; user-select: text; }
/* the top inset is a spacer, not padding, so a sticky table header rests flush against the top edge */
#ov-body::before { content: ""; flex: none; height: 1px; }
#ov-body::-webkit-scrollbar { width: 5px; height: 5px; }
#ov-body::-webkit-scrollbar-thumb { background: rgba(120,175,255,.25); border-radius: 3px; }
#ov-body code { font-family: var(--mono); font-variant-ligatures: none; }
.ov-lead { font-size: 11.5px; color: #e8eefc; }
.ov-facts { font-family: var(--mono); font-size: 10.5px; color: var(--text); line-height: 1.65; }
.ov-note { font-family: var(--mono); font-size: 10px; color: var(--muted); line-height: 1.6; margin-top: 6px; }
.ov-h { font-size: 10px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--cyan); margin: 2px 0 5px; }
.ov-dim { color: var(--muted) !important; }
.ov-ok { color: var(--green); } .ov-bad { color: #ff6b7d; }
.ov-fp8 { color: #ffb347 !important; } .ov-bf16 { color: #7fd4ff !important; }
.ov-empty { border: 1px dashed rgba(132,150,184,.45); border-radius: 8px; padding: 14px 16px; display: flex; flex-direction: column; gap: 4px; font-family: var(--mono); }
.ov-empty b { color: #e8eefc; font-size: 12px; } .ov-empty span { color: var(--muted); font-size: 10.5px; line-height: 1.6; }
.ov-avail { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; margin-top: 4px; }
.ov-jump { cursor: pointer; color: #e8eefc; }
.ov-jump:hover { border-color: var(--cyan, #4fd8ff); }
.ov-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 6px; }
.ov-cards .kv-card .s { white-space: normal; }
button.ov-card { font: inherit; color: inherit; text-align: left; cursor: pointer; display: block; width: 100%; }
button.ov-card span { display: block; }
.ov-table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 10px; }
.ov-table th { text-align: left; color: var(--muted); font-weight: 600; padding: 3px 8px 3px 0; border-bottom: 1px solid rgba(120,175,255,.18); white-space: nowrap; position: sticky; top: 0; z-index: 1; background: #080d1c; }
.ov-table td { padding: 2px 8px 2px 0; border-bottom: 1px solid rgba(120,175,255,.06); white-space: nowrap; }
.ov-table td code, #tooltip, #tooltip code { font-variant-ligatures: none; }
.ov-table td.ov-bar { position: relative; min-width: 74px; }
.ov-table td.ov-bar i { position: absolute; left: 0; top: 3px; bottom: 3px; background: rgba(79,216,255,.22); border-radius: 2px; }
.ov-table td.ov-bar span { position: relative; }
.ov-table tr.ov-group th { position: static; padding-top: 8px; font-size: 10px; }
.ov-table tr.ov-group.ov-never th { color: #ff5c7a; } .ov-table tr.ov-group.ov-weak th { color: #ffb02e; }
.ov-cols { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr); gap: 18px; }
/* no overflow on the columns: an overflow box would become the scroll container of the sticky table headers */
.ov-cols > div { min-width: 0; }
.ov-strip { display: flex; flex-wrap: wrap; gap: 4px; }
.ov-chip { font-family: var(--mono); font-size: 9.5px; padding: 2px 6px; border-radius: 5px; background: rgba(14,22,44,.72); border: 1px solid rgba(120,175,255,.13); }
.ov-chip.ov-sel { border-color: #fff; }
.ov-chip b { color: #e8eefc; font-weight: 600; }
.ov-warn { font-family: var(--mono); font-size: 10.5px; line-height: 1.6; color: #ffd9a0; border: 1px solid rgba(255,179,71,.55); background: rgba(255,179,71,.08); border-radius: 7px; padding: 7px 10px; }
.ov-warn b { color: #ffb347; }
.ov-charts { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 2.4fr); gap: 12px; }
.ov-chart { position: relative; height: 170px; background: rgba(14,22,44,.55); border: 1px solid rgba(120,175,255,.13); border-radius: 8px; }
.ov-chart canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
.ov-chart-title { font-family: var(--mono); font-size: 9.5px; color: var(--muted); margin-bottom: 3px; }
.ov-key { display: flex; flex-wrap: wrap; gap: 3px 12px; font-family: var(--mono); font-size: 9.5px; color: var(--muted); }
.ov-key i { display: inline-block; width: 18px; height: 0; border-top: 2px solid; margin-right: 5px; vertical-align: middle; }
.ov-key i.dash { border-top-style: dashed; } .ov-key i.dot { border-top-style: dotted; }
.ov-key i.band { border-top-width: 6px; opacity: .4; }
.ov-key i.dia { width: 7px; height: 7px; border: 1px solid #fff; background: #0a1020; transform: rotate(45deg); }
.gk.ring { background: transparent !important; border: 2px solid; border-radius: 50%; box-sizing: border-box; box-shadow: 0 0 0 1px rgba(4,8,18,.9); }
.gk.ring.weak { border-style: dashed; }
.glyph-key .gk-sub { grid-column: 1 / -1; margin-top: 4px; font-size: 9px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
#legend-bar.ov-nodata { filter: grayscale(1) opacity(.4); }
.ov-hintline { color: var(--muted); }
/* Layout follows the panel's own width, not the window's: the side panels take a fixed 644 px. */
@container ovp (max-width: 900px) { .ov-cols, .ov-charts { grid-template-columns: 1fr; } }
@container ovp (max-width: 860px) { #ov-title { width: auto; max-width: 170px; } #ov-title .ov-tpre { display: none; } }
@media (max-width: 1440px) { #ov-panel { left: 12px; right: 12px; z-index: 22; } }
`;
const NEVER_HEX = 0xff3b6b, WEAK_HEX = 0xffb02e;
const MARKER_PX = 19;     // ring diameter of an under-trained marker, in CSS pixels at any distance
const TABS = [['schedule', 'Schedule'], ['optimizer', 'Optimizer state'], ['fp8', 'FP8 precision'], ['benchmark', 'Benchmark'], ['tokens', 'Under-trained tokens'], ['rope', 'RoPE & mask']];

function start(host) {
  const { THREE } = host;
  const D = host.dims;
  const ui = { tab: 'schedule', open: false, run: null, snapId: '', cache: null, optBound: '', optFailures: 0, optRetryAt: 0, optBusy: false, lensIndex: -1 };
  const cur = () => ui.cache.get(ui.snapId) || null;
  // The page draws on demand: every change to something in the 3-D scene has to ask for a frame.
  const requestRender = () => { if (host.requestRender) host.requestRender(); };

  document.head.appendChild(Object.assign(document.createElement('style'), { textContent: CSS }));

  // ---- panel -------------------------------------------------------------
  const panel = document.createElement('section');
  panel.id = 'ov-panel';
  panel.className = 'glass hud-el';
  panel.setAttribute('aria-label', 'Training signals');
  panel.innerHTML = `<div class="dock-head"><span id="ov-title">Training signals</span><div id="ov-tabs" role="tablist" aria-label="Training signal views"></div>`
    + `<button class="btn" id="ov-close" style="padding:2px 8px;font-size:10px;flex:none;" title="Close (Esc)">Close</button></div><div id="ov-body" role="tabpanel" tabindex="0"></div>`;
  document.body.appendChild(panel);
  const tabsEl = panel.querySelector('#ov-tabs');
  const bodyEl = panel.querySelector('#ov-body');
  const tabBtn = (key) => tabsEl.querySelector(`[data-tab="${key}"]`);
  for (const [key, label] of TABS) {
    const b = document.createElement('button');
    b.className = 'btn'; b.dataset.tab = key; b.id = `ov-tab-${key}`; b.textContent = label;
    b.setAttribute('role', 'tab'); b.setAttribute('aria-controls', 'ov-body');
    b.onclick = () => { ui.tab = key; renderPanel(); bodyEl.scrollTop = 0; };
    tabsEl.appendChild(b);
  }
  // Arrow keys move along the tab row (the page's own shortcuts leave keys on a focused button alone).
  tabsEl.addEventListener('keydown', (e) => {
    const i = TABS.findIndex(([key]) => key === ui.tab);
    const to = e.key === 'ArrowRight' ? (i + 1) % TABS.length : e.key === 'ArrowLeft' ? (i + TABS.length - 1) % TABS.length
      : e.key === 'Home' ? 0 : e.key === 'End' ? TABS.length - 1 : -1;
    if (to < 0) return;
    e.preventDefault(); e.stopPropagation();
    ui.tab = TABS[to][0];
    renderPanel();
    bodyEl.scrollTop = 0;
    tabBtn(ui.tab).focus();
    tabBtn(ui.tab).scrollIntoView({ inline: 'nearest', block: 'nearest' });
  });
  bodyEl.addEventListener('click', (e) => {
    const chip = e.target.closest && e.target.closest('.ov-jump');
    if (chip && window.__orreryCam && window.__orreryCam.setSnapshot) window.__orreryCam.setSnapshot(chip.dataset.snap);
  });
  const openBtn = document.createElement('button');
  openBtn.className = 'btn'; openBtn.id = 'btn-signals'; openBtn.textContent = '◔ Training signals';
  openBtn.title = 'Schedule, optimizer state, FP8 precision, benchmark receipts, under-trained tokens, RoPE (T)';
  openBtn.setAttribute('aria-expanded', 'false'); openBtn.setAttribute('aria-controls', 'ov-panel');
  const actions = document.querySelector('.top-actions');
  const modes = document.getElementById('nc-modes');
  if (modes) {
    openBtn.textContent = 'Training';
    modes.append(openBtn);
  } else if (actions) actions.insertBefore(openBtn, document.getElementById('btn-brain'));
  const setOpen = (on, tab, focus = false, openerTab = null) => {
    const had = panel.contains(document.activeElement);
    const tabChanged = !!tab && tab !== ui.tab;
    ui.open = on; if (tab) ui.tab = tab;
    if (on) ui.openerTab = openerTab;
    panel.classList.toggle('open', on);
    openBtn.classList.toggle('active', on);
    openBtn.setAttribute('aria-expanded', String(on));
    if (on) { renderPanel(); if (tabChanged) bodyEl.scrollTop = 0; avoidOtherPanels(); if (focus) tabBtn(ui.tab).focus(); }
    else if (had || focus) {
      // back to whatever opened the panel: an anatomy card (re-created on every refresh, so found again by tab) or the button
      const card = ui.openerTab && document.querySelector(`.ov-card[data-tab="${ui.openerTab}"]`);
      (card || openBtn).focus();
    }
  };
  openBtn.onclick = () => setOpen(!ui.open, null, true);
  panel.querySelector('#ov-close').onclick = () => setOpen(false, null, true);
  // T and Esc arrive through the page's keyAction(): never while typing, on key repeat or under an open dialog.
  host.toggleSignals = () => setOpen(!ui.open, null, true);
  host.escape = () => { if (!ui.open) return false; setOpen(false, null, true); return true; };

  // The prompt-mode panel (#pm-panel, another module) may occupy the same corner: pull our edge in instead of covering it.
  function avoidOtherPanels() {
    panel.style.left = panel.style.right = panel.style.bottom = '';
    const other = document.getElementById('pm-panel');
    if (!ui.open || !other) return;
    const o = other.getBoundingClientRect();
    if (!(o.width > 0 && o.height > 0) || getComputedStyle(other).visibility === 'hidden') return;
    const m = panel.getBoundingClientRect();
    const fix = avoidOverlap(m, o);
    if (!fix) return;
    if (fix.bottom) panel.style.bottom = `${Math.round(window.innerHeight - m.bottom + fix.bottom)}px`;
    if (fix.left) panel.style.left = `${Math.round(m.left + fix.left)}px`;
    if (fix.right) panel.style.right = `${Math.round(window.innerWidth - m.right + fix.right)}px`;
  }

  // ---- charts ------------------------------------------------------------
  function drawSchedule(cv, sched, x0, x1, snapTok, liveTok, opts) {
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) return;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    const g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const box = { l: 34, r: w - 10, t: 16, b: h - 22 };
    const X = (t) => box.l + (box.r - box.l) * (t - x0) / (x1 - x0);
    const Y = (m) => box.b - (box.b - box.t) * Math.max(0, Math.min(1.05, m)) / 1.05;
    const inX = (t) => isNum(t) && t >= x0 && t <= x1;
    const c = sched.config;
    const cloud = sched.cloud && sched.cloud.status === 'ok' ? sched.cloud : null;
    const handoff = sched.handoff ? sched.handoff.global_tokens : null;
    g.font = "9px 'Cascadia Code', Consolas, monospace";
    // phase shading of the local schedule (structural)
    const phases = [[0, c.warmup_tokens, 'rgba(95,240,180,0.10)', 'warmup'], [c.warmup_tokens, c.stable_end_tokens, 'rgba(79,216,255,0.05)', 'stable'], [c.stable_end_tokens, c.total_tokens, 'rgba(255,179,71,0.11)', 'decay']];
    for (const [a, b, fill, name] of phases) {
      const xa = Math.max(box.l, X(a)), xb = Math.min(box.r, X(b));
      if (xb <= xa) continue;
      g.fillStyle = fill; g.fillRect(xa, box.t, xb - xa, box.b - box.t);
      if (xb - xa > 34) { g.fillStyle = 'rgba(180,200,235,0.55)'; g.textAlign = 'center'; g.fillText(name, (xa + xb) / 2, box.b - 30); }
    }
    // axes
    g.strokeStyle = 'rgba(150,185,245,0.35)'; g.lineWidth = 1;
    g.beginPath(); g.moveTo(box.l, box.t); g.lineTo(box.l, box.b); g.lineTo(box.r, box.b); g.stroke();
    g.fillStyle = '#8496b8'; g.textAlign = 'right';
    for (const m of [0, 0.5, 1]) { g.fillText(m.toFixed(1), box.l - 4, Y(m) + 3); g.strokeStyle = 'rgba(130,175,255,0.10)'; g.beginPath(); g.moveTo(box.l, Y(m)); g.lineTo(box.r, Y(m)); g.stroke(); }
    g.textAlign = 'center';
    opts.ticks.forEach((t, i) => { g.textAlign = i === opts.ticks.length - 1 ? 'right' : 'center'; g.fillText(fmtTokens(t), i === opts.ticks.length - 1 ? box.r : X(t), box.b + 12); });
    g.save(); g.beginPath(); g.rect(box.l, box.t - 4, box.r - box.l, box.b - box.t + 5); g.clip();
    const poly = (curve, a, b) => {
      const N = 240; let started = false;
      g.beginPath();
      for (let i = 0; i <= N; i++) { const t = a + (b - a) * i / N; if (t < x0 || t > x1) continue; const y = Y(interpCurve(curve, t)); if (started) g.lineTo(X(t), y); else { g.moveTo(X(t), y); started = true; } }
      g.stroke();
    };
    // cloud relay schedule (structural, from a relay state's config): a wide translucent band under the lines
    if (cloud) { g.strokeStyle = 'rgba(255,122,200,0.38)'; g.lineWidth = 6; poly(cloud.curve, Math.max(x0, cloud.origin_tokens), Math.min(x1, cloud.end_tokens)); }
    // local run_start schedule (structural)
    g.strokeStyle = COL.localCfg; g.lineWidth = 1.6; g.setLineDash([5, 3]); poly(sched.curve, x0, x1); g.setLineDash([]);
    // recorded points (measured)
    for (const [key, color] of [['local', COL.localRec], ['cloud', COL.cloudRec]]) {
      const pts = ((sched.recorded || {})[key] || {}).points || [];
      g.strokeStyle = color; g.fillStyle = color; g.lineWidth = 1.4; g.beginPath();
      let started = false;
      for (const [t, m] of pts) { if (t < x0 || t > x1) continue; if (started) g.lineTo(X(t), Y(m)); else { g.moveTo(X(t), Y(m)); started = true; } }
      g.stroke();
      if (opts.dots) for (const [t, m] of pts) { if (t < x0 || t > x1) continue; g.beginPath(); g.arc(X(t), Y(m), 1.6, 0, TAU); g.fill(); }
    }
    // logged LR at every snapshot (measured): a diamond on the recorded value
    for (const e of sched.snapshots || []) {
      if (!isNum(e.lr_mult) || e.global_tokens < x0 || e.global_tokens > x1) continue;
      const x = X(e.global_tokens), y = Y(e.lr_mult);
      g.fillStyle = '#0a1020'; g.strokeStyle = '#ffffff'; g.lineWidth = 1.2;
      g.beginPath(); g.moveTo(x, y - 4.5); g.lineTo(x + 4.5, y); g.lineTo(x, y + 4.5); g.lineTo(x - 4.5, y); g.closePath(); g.fill(); g.stroke();
    }
    // hand-off to the cloud relay, and the local config's FP8 -> BF16 switch
    if (inX(handoff)) { const xh = X(handoff); g.strokeStyle = COL.handoff; g.lineWidth = 1; g.setLineDash([1, 3]); g.beginPath(); g.moveTo(xh, box.t); g.lineTo(xh, box.b); g.stroke(); g.setLineDash([]); }
    if (inX(c.fp8.switch_tokens)) {
      const xs = X(c.fp8.switch_tokens);
      g.strokeStyle = COL.fp8; g.lineWidth = 1.4; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(xs, box.t); g.lineTo(xs, box.b); g.stroke(); g.setLineDash([]);
    }
    g.restore();
    if (opts.labels) {
      // every line is named where it runs
      const yl = Y(1) + 16;
      g.textAlign = 'left'; g.fillStyle = COL.localRec; g.fillText('logged, local', box.l + 6, yl);
      g.textAlign = 'right'; g.fillStyle = COL.localCfg; g.fillText('local run_start schedule', Math.min(box.r - 4, X(c.stable_end_tokens) - 6), yl);
      if (inX(handoff)) {
        // the cloud labels start right of the hand-off, or right of a marker line that would cut through them
        const bandLabel = cloud ? 'cloud relay schedule (band)' : 'cloud relay schedule: not recorded';
        const wLab = g.measureText(bandLabel).width;
        let xh = X(handoff) + 9;
        for (const t of [snapTok, liveTok].filter((v) => isNum(v) && v >= x0 && v <= x1).sort((a, b) => a - b)) {
          if (X(t) > xh - 6 && X(t) < xh + wLab + 4) xh = X(t) + 7;
        }
        xh = Math.max(box.l + 4, Math.min(xh, box.r - wLab - 4));
        g.textAlign = 'left';
        if (((sched.recorded || {}).cloud || {}).count) { g.fillStyle = COL.cloudRec; g.fillText('logged, cloud', xh, yl + 12); }
        g.fillStyle = 'rgba(255,122,200,0.75)';
        g.fillText(bandLabel, xh, yl + 24);
      }
    }
    if (inX(c.fp8.switch_tokens)) {
      g.fillStyle = COL.fp8; g.textAlign = 'right';
      g.fillText(`local config: decay starts, FP8→BF16 · ${fmtTokens(c.fp8.switch_tokens)}`, X(c.fp8.switch_tokens) - 4, box.b - 6);
    }
    // markers: selected snapshot and live
    const mark = (t, color, label, dy, align) => {
      if (!(t >= x0 && t <= x1)) return;
      const x = X(t);
      g.strokeStyle = color; g.lineWidth = 1.2; g.beginPath(); g.moveTo(x, box.t + 2); g.lineTo(x, box.b); g.stroke();
      g.fillStyle = color; g.beginPath(); g.moveTo(x, box.t + 2); g.lineTo(x - 4, box.t - 5); g.lineTo(x + 4, box.t - 5); g.closePath(); g.fill();
      const w = g.measureText(label).width + 8;
      let side = align || (x > (box.l + box.r) / 2 ? 'right' : 'left');
      if (side === 'right' && x - w < box.l) side = 'left';
      if (side === 'left' && x + w > box.r) side = 'right';
      // a dark plate keeps the label readable where another line runs behind it
      g.fillStyle = 'rgba(8,13,28,0.86)';
      g.fillRect(side === 'right' ? x - w - 1 : x + 3, box.t + dy - 9, w - 2, 12);
      g.fillStyle = color; g.textAlign = side;
      g.fillText(label, x + (side === 'right' ? -6 : 6), box.t + dy);
    };
    // When the two marker lines are close their labels go to opposite sides, away from each other.
    const hereLabel = `you are here ${fmtTokens(snapTok)}`, liveLabel = `live ${fmtTokens(liveTok)}`;
    const bothIn = liveTok > 0 && isNum(snapTok) && liveTok >= x0 && liveTok <= x1 && snapTok >= x0 && snapTok <= x1;
    const near = bothIn && Math.abs(X(liveTok) - X(snapTok)) < Math.max(g.measureText(hereLabel).width, g.measureText(liveLabel).width) + 16;
    // ... unless that would push "you are here" across the hand-off line; then it stays on the live side, on its plate
    const hw = g.measureText(hereLabel).width + 10;
    const crossesHandoff = inX(handoff) && snapTok > handoff && X(snapTok) - hw < X(handoff) + 4;
    const hereSide = near ? (snapTok <= liveTok ? (crossesHandoff ? 'left' : 'right') : 'left') : undefined;
    const liveSide = near ? (snapTok <= liveTok ? 'left' : 'right') : undefined;
    if (liveTok > 0) mark(liveTok, COL.live, liveLabel, 76, liveSide);
    if (isNum(snapTok)) mark(snapTok, '#ffffff', hereLabel, 64, hereSide);
  }

  function drawRope(cv, rope) {
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) return;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    const g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const box = { l: 46, r: w - 10, t: 10, b: h - 22 };
    const wl = rope.wavelength_tokens;
    const lo = Math.log10(wl[0]), hi = Math.log10(wl[wl.length - 1]);
    const X = (i) => box.l + (box.r - box.l) * (i + 0.5) / wl.length;
    const Y = (v) => box.b - (box.b - box.t) * (Math.log10(v) - lo) / (hi - lo);
    g.font = "9px 'Cascadia Code', Consolas, monospace";
    g.strokeStyle = 'rgba(150,185,245,0.35)'; g.beginPath(); g.moveTo(box.l, box.t); g.lineTo(box.l, box.b); g.lineTo(box.r, box.b); g.stroke();
    g.fillStyle = '#8496b8'; g.textAlign = 'right';
    for (const v of [10, 100, 1000, 10000]) { if (v < wl[0] || v > wl[wl.length - 1]) continue; g.fillText(v.toLocaleString('en-US'), box.l - 4, Y(v) + 3); g.strokeStyle = 'rgba(130,175,255,0.10)'; g.beginPath(); g.moveTo(box.l, Y(v)); g.lineTo(box.r, Y(v)); g.stroke(); }
    g.textAlign = 'center';
    const last = wl.length - 1;
    for (const i of [...new Set([0, Math.round(last / 4), Math.round(last / 2), Math.round(3 * last / 4), last])]) { g.textAlign = i === last ? 'right' : 'center'; g.fillText(`pair ${i}`, i === last ? box.r : X(i), box.b + 12); }
    const yw = Y(rope.window_tokens);
    g.strokeStyle = '#5ff0b4'; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(box.l, yw); g.lineTo(box.r, yw); g.stroke(); g.setLineDash([]);
    g.fillStyle = '#5ff0b4'; g.textAlign = 'left'; g.fillText(`training window ${rope.window_tokens.toLocaleString('en-US')} tokens`, box.l + 6, yw - 4);
    const bw = Math.max(1, (box.r - box.l) / wl.length - 1.5);
    for (let i = 0; i < wl.length; i++) {
      const t = i / Math.max(1, wl.length - 1);
      g.fillStyle = `rgb(${Math.round(255 - 176 * t)}, ${Math.round(198 + 18 * t)}, ${Math.round(107 + 148 * t)})`;
      g.fillRect(X(i) - bw / 2, Y(wl[i]), bw, box.b - Y(wl[i]));
    }
  }

  // ---- panel rendering ---------------------------------------------------
  const canvasHtml = (id, label) => `<div class="ov-chart"><canvas id="${id}" role="img" aria-label="${esc(label)}"></canvas></div>`;
  function renderPanel() {
    if (!ui.open) return;
    tabsEl.querySelectorAll('.btn').forEach((b) => { const on = b.dataset.tab === ui.tab; b.classList.toggle('active', on); b.setAttribute('aria-selected', String(on)); b.tabIndex = on ? 0 : -1; });
    bodyEl.setAttribute('aria-labelledby', `ov-tab-${ui.tab}`);
    const snap = host.curSnap();
    const ov = cur();
    const titleEl = panel.querySelector('#ov-title');
    titleEl.innerHTML = `<span class="ov-tpre">Training signals · </span>${esc(snap ? snap.label : 'no snapshot')}`;
    titleEl.title = `Training signals · ${snap ? snap.label : 'no snapshot'}`;
    const run = ui.run;
    if (!run) { bodyEl.innerHTML = missing('Overlay data not loaded', 'The server did not answer /api/overlays/run.'); return; }
    const wait = snap && !ov ? '<div class="ov-note">loading this snapshot\'s overlay…</div>' : '';
    const snaps = (run.schedule && run.schedule.snapshots) || [];
    const avail = run.available || {};
    if (ui.tab === 'schedule') {
      const sched = run.schedule;
      const liveTok = host.liveTokens();
      if (!sched || sched.status !== 'ok') { bodyEl.innerHTML = scheduleFactsHtml(sched, ov, liveTok); return; }
      const c = sched.config;
      const cloudOk = sched.cloud && sched.cloud.status === 'ok';
      const zoomEnd = Math.max(c.warmup_tokens * 3, 1);
      const xEnd = Math.max(c.total_tokens, cloudOk ? sched.cloud.end_tokens : 0);
      const summary = `Learning-rate multiplier from 0 to ${fmtTokens(xEnd)} tokens. Local run_start schedule: warmup to ${fmtTokens(c.warmup_tokens)}, stable to ${fmtTokens(c.stable_end_tokens)}, decay to ${fmtTokens(c.total_tokens)}. `
        + `${sched.recorded.local.count} logged local values, ${sched.recorded.cloud.count} logged cloud relay values${sched.handoff ? `, hand-off at ${fmtTokens(sched.handoff.global_tokens)}` : ''}.`;
      bodyEl.innerHTML = scheduleFactsHtml(sched, ov, liveTok) + wait
        + `<div class="ov-charts"><div><div class="ov-chart-title">Local warmup, first ${fmtTokens(zoomEnd)} tokens</div>${canvasHtml('ov-cv-zoom', `Local warmup: multiplier over the first ${fmtTokens(zoomEnd)} tokens.`)}</div>`
        + `<div><div class="ov-chart-title">Both runs, 0 – ${fmtTokens(xEnd)} tokens · learning-rate multiplier</div>${canvasHtml('ov-cv-full', summary)}</div></div>`
        + `<div class="ov-key"><span><i class="dash" style="border-color:${COL.localCfg}"></i>local run_start schedule (structural)</span>`
        + `<span><i style="border-color:${COL.localRec}"></i>logged, local run · ${sched.recorded.local.count} sync records</span>`
        + `<span><i class="band" style="border-color:${COL.cloudCfg}"></i>cloud relay schedule ${cloudOk ? '(structural, from a relay state)' : '· not recorded'}</span>`
        + `<span><i style="border-color:${COL.cloudRec}"></i>logged, cloud relay · ${sched.recorded.cloud.count} train records</span>`
        + `<span><i class="dia"></i>logged LR at a snapshot</span><span><i style="border-color:#fff"></i>selected snapshot</span><span><i style="border-color:${COL.live}"></i>live</span>`
        + `<span><i class="dot" style="border-color:${COL.handoff}"></i>hand-off to the cloud relay${sched.handoff ? ` at ${fmtTokens(sched.handoff.global_tokens)}: the relay restarts its warm-up, so its logged line begins near 0` : ''}</span>`
        + `<span><i class="dot" style="border-color:${COL.fp8}"></i>local config: decay start and FP8 → BF16</span></div>`;
      bodyEl.insertAdjacentHTML('beforeend', `<div><div class="ov-h">Logged learning-rate multiplier at each snapshot ${tag('meas')}</div><div class="ov-strip">${snapshotLrStripHtml(snaps, snap && snap.id)}</div></div>`);
      const snapTok = snap ? snap.global_tokens : null;
      drawSchedule(bodyEl.querySelector('#ov-cv-zoom'), sched, 0, zoomEnd, snapTok, liveTok, { ticks: [0, c.warmup_tokens, zoomEnd], dots: true, labels: false });
      drawSchedule(bodyEl.querySelector('#ov-cv-full'), sched, 0, xEnd, snapTok, liveTok, { ticks: [0, 1, 2, 3, 4, 5].map((i) => xEnd * i / 5), dots: false, labels: true });
    } else if (ui.tab === 'optimizer') {
      bodyEl.innerHTML = wait || optimizerHtml(ov && ov.optimizer, avail.optimizer, snaps);
    } else if (ui.tab === 'fp8') {
      bodyEl.innerHTML = fp8Html(run, ov, snaps) + wait;
    } else if (ui.tab === 'benchmark') {
      bodyEl.innerHTML = wait || benchmarkHtml(ov && ov.benchmark, run.benchmark);
    } else if (ui.tab === 'tokens') {
      bodyEl.innerHTML = wait || tokensHtml(ov && ov.undertrained, avail.undertrained, snaps);
    } else {
      const rope = run.rope, mask = run.mask;
      if (!rope || rope.status !== 'ok') { bodyEl.innerHTML = missing('RoPE configuration not recorded', rope && rope.reason); return; }
      const facts = ropeFactsHtml(rope, mask);
      const rings = ropeRings(rope.pairs);
      bodyEl.innerHTML = facts.top
        + `<div class="ov-chart-title">Wavelength in tokens per pair (log scale). In the 3-D band the rings appear on the storey you select or point at: ${rings === rope.pairs ? 'one ring per pair' : `${rings} rings for ${rope.pairs} pairs`}, inner = pair 0; dashes = whole turns across the training window, a single arc = the fraction of one turn.</div>`
        + canvasHtml('ov-cv-rope', `Wavelength of each of the ${rope.pairs} RoPE pairs, from ${fmtSig(rope.wavelength_tokens[0])} to ${Math.round(rope.wavelength_tokens[rope.wavelength_tokens.length - 1])} tokens, against the ${rope.window_tokens}-token training window.`)
        + facts.mask;
      drawRope(bodyEl.querySelector('#ov-cv-rope'), rope);
    }
  }

  // ---- under-trained markers on the embedding base -------------------------
  // Two shapes, so the flag does not rest on colour: a solid ring (never seen) and a dashed ring (weak). Both carry
  // a dark outer stroke so they hold against the bright base points.
  const ringTex = (dashed) => {
    const cv = document.createElement('canvas'); cv.width = cv.height = 64;
    const g = cv.getContext('2d');
    const ring = (color, width) => { g.strokeStyle = color; g.lineWidth = width; g.beginPath(); g.arc(32, 32, 21, 0, TAU); g.stroke(); };
    if (dashed) g.setLineDash([11, 5.5]);
    ring('rgba(4,8,18,0.95)', 13);     // the outer stroke, about 1 px on screen
    ring('#ffffff', 6.5);
    const t = host.canvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace; return t;
  };
  const texNever = ringTex(false), texWeak = ringTex(true);
  let markerObjs = [], markerData = [], markerPos = new Float32Array(0), clusters = [];
  const pxUnit = () => 2 * Math.tan(THREE.MathUtils.degToRad(host.camera.fov) / 2) / Math.max(1, window.innerHeight);   // 1 px for a sizeAttenuation:false sprite
  function labelSprite(parts, wPx, hPx) {
    const cv = document.createElement('canvas'); cv.width = wPx * 2; cv.height = hPx * 2;
    const g = cv.getContext('2d');
    g.font = `600 ${Math.round(hPx * 1.1)}px 'Cascadia Code', Consolas, monospace`;
    const width = parts.reduce((w, [t]) => w + g.measureText(t).width, 0);
    let x = (cv.width - width) / 2;
    g.fillStyle = 'rgba(6,10,22,0.88)'; g.strokeStyle = 'rgba(160,180,220,0.5)'; g.lineWidth = 2;
    g.beginPath(); g.roundRect(x - 14, 4, width + 28, cv.height - 8, 12); g.fill(); g.stroke();
    g.textBaseline = 'middle';
    for (const [t, color] of parts) { g.fillStyle = color; g.fillText(t, x, cv.height / 2 + 1); x += g.measureText(t).width; }
    const tex = host.canvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace;
    // drawn over everything (depthTest off): a label that names a cluster must not be cut by the base's own points
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false, sizeAttenuation: false }));
    sp.scale.set(wPx * pxUnit(), hPx * pxUnit(), 1);
    sp.center.set(0.5, 0);
    sp.userData.ink = Math.min(1, (width + 28) / cv.width);      // the plate's share of the sprite's width (label layout)
    sp.renderOrder = 12;      // above the storey labels (10)
    return sp;
  }
  function disposeMarkers() {
    for (const o of markerObjs) { host.embedGroup.remove(o); o.geometry.dispose(); o.material.dispose(); }
    for (const c of clusters) if (host.unfloatLabel) host.unfloatLabel(c.full);
    for (const c of clusters) if (host.unfloatLabel) host.unfloatLabel(c.badge);
    for (const c of clusters) for (const o of [c.full, c.badge, c.line]) { host.embedGroup.remove(o); if (o.material.map) o.material.map.dispose(); o.material.dispose(); if (o.geometry && o.isLine) o.geometry.dispose(); }
    markerObjs = []; clusters = [];
  }
  function updateMarkers() {
    const ov = cur();
    const ms = ov && ov.undertrained && ov.undertrained.status === 'ok' ? ov.undertrained.markers.filter((m) => isNum(m.x)) : [];
    disposeMarkers();
    requestRender();
    markerData = ms;
    markerPos = new Float32Array(ms.length * 3);
    if (!ms.length) return;
    ms.forEach((m, i) => { markerPos[i * 3] = m.x * 14.0; markerPos[i * 3 + 1] = D.EMBED_Y + m.z * 2.2; markerPos[i * 3 + 2] = m.y * 14.0; });   // same mapping as the base points
    for (const [kind, tex, hex] of [['never', texNever, NEVER_HEX], ['weak', texWeak, WEAK_HEX]]) {
      const idx = ms.map((m, i) => (((m.k === 'never') === (kind === 'never')) ? i : -1)).filter((i) => i >= 0);
      if (!idx.length) continue;
      const pos = new Float32Array(idx.length * 3);
      idx.forEach((i, j) => pos.set(markerPos.subarray(i * 3, i * 3 + 3), j * 3));
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.boundingSphere = host.SCENE_SPHERE.clone();
      const obj = new THREE.Points(geo, new THREE.PointsMaterial({ size: MARKER_PX * host.renderer.getPixelRatio(), sizeAttenuation: false, map: tex, alphaTest: 0.05, color: hex, transparent: true, opacity: 0.97, depthWrite: false, depthTest: true }));
      obj.frustumCulled = false;
      obj.renderOrder = kind === 'weak' ? 7 : 6;      // the few weak rings stay on top of a never-seen cluster
      host.embedGroup.add(obj);
      markerObjs.push(obj);
    }
    // every tight group (the never-seen rows share one point of the base) gets a label on a leader line, and a
    // small count badge for the views where the full label is put away
    const pts = ms.map((m, i) => [markerPos[i * 3], markerPos[i * 3 + 1], markerPos[i * 3 + 2]]);
    for (const grp of groupNearby(pts, 1.5)) {
      if (grp.length < 5) continue;
      const never = grp.filter((i) => ms[i].k === 'never').length, weak = grp.length - never;
      const c = grp.reduce((acc, i) => [acc[0] + pts[i][0], acc[1] + pts[i][1], acc[2] + pts[i][2]], [0, 0, 0]).map((v) => v / grp.length);
      const full = labelSprite([[`${never} never seen in training`, '#ff6f8f'], [weak ? ' · ' : '', '#aab8d8'], [weak ? `${weak} weak` : '', '#ffbe4d']], 300, 24);
      const badge = labelSprite([[String(grp.length), '#ffd9e2']], 34, 20);
      full.position.set(c[0], c[1] + 1.5, c[2]);
      badge.position.set(c[0], c[1] + 0.5, c[2]);
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(c[0], c[1] + 0.1, c[2]), new THREE.Vector3(c[0], c[1] + 1.5, c[2])]),
        new THREE.LineBasicMaterial({ color: 0xff9db3, transparent: true, opacity: 0.85, depthTest: false, depthWrite: false }));
      line.renderOrder = 8; line.frustumCulled = false;
      host.embedGroup.add(line, full, badge);
      // the page moves the label (and the end of its line) aside when it would cover a storey label, a caption,
      // the mask plate or a logit-lens row; where it stands here is its home
      if (host.floatLabel) host.floatLabel(full, line);
      // the badge takes the label's place while something is selected (and in plan views): it steps aside the same
      // way, without a line (it stays within a few of its own widths of the cluster)
      if (host.floatLabel) host.floatLabel(badge);
      clusters.push({ full, badge, line });
    }
  }
  const _mv = new THREE.Vector3();
  const toScreen = (v) => (v.z > -1 && v.z < 1 ? [(v.x + 1) / 2 * window.innerWidth, (1 - v.y) / 2 * window.innerHeight] : null);
  host.pick = (raycaster) => {
    if (!markerData.length) return null;
    // The rings have a fixed size on screen, so they are picked on screen: the pointer is where the pick ray leaves
    // the camera, and a marker is hit within its ring radius.
    const ptr = toScreen(_mv.copy(raycaster.ray.direction).multiplyScalar(10).add(raycaster.ray.origin).project(host.camera));
    if (!ptr) return null;
    host.embedGroup.updateWorldMatrix(true, false);
    const scr = markerData.map((_, i) => toScreen(_mv.fromArray(markerPos, i * 3).applyMatrix4(host.embedGroup.matrixWorld).project(host.camera)));
    const hit = nearestWithin(scr, ptr[0], ptr[1], MARKER_PX / 2 + 2);
    if (hit < 0) return null;
    // every marker whose ring overlaps the one under the pointer belongs to the same tooltip
    const group = markerData.filter((_, i) => scr[i] && Math.hypot(scr[i][0] - scr[hit][0], scr[i][1] - scr[hit][1]) <= 12);
    const tt = group.length > 1 ? clusterTooltip(group) : undertrainedTooltip(markerData[hit]);
    return { type: 'OVERLAY', title: tt.title, html: tt.html, tag: 'meas' };
  };
  const key = document.getElementById('embed-key');
  if (key) key.insertAdjacentHTML('beforeend', `<span class="gk-sub">Flags · weights + shard histogram</span>`
    + `<span title="Zero count in the shard token histogram"><i class="gk ring" style="border-color:#ff3b6b"></i>never seen in training</span>`
    + `<span title="Seen in training, but its embedding sits with the never-seen rows"><i class="gk ring weak" style="border-color:#ffb02e"></i>weak</span>`);

  // ---- Global Anatomy cards ------------------------------------------------
  const inspBody = document.getElementById('insp-body');
  const inspHead = document.getElementById('insp-header');
  function injectAnatomy() {
    if (!inspBody || !inspHead || !inspHead.textContent.startsWith('Global Anatomy')) return;
    const grid = inspBody.querySelector('.kv-grid');
    if (!grid) return;
    grid.querySelectorAll('.ov-card').forEach((n) => n.remove());
    const ov = cur();
    const s = undertrainedSummary(ov && ov.undertrained);
    const p = ov && ov.precision;
    const prec = !ov ? 'loading…' : p && p.status === 'ok' ? p.regime.toUpperCase() : 'not recorded';
    const lr = !ov ? '' : ov.lr && ov.lr.status === 'ok' ? `lr × ${fmtSig(ov.lr.lr_mult, 3)}` : 'LR not logged';
    grid.insertAdjacentHTML('beforeend',
      `<button type="button" class="kv-card ov-card" data-tab="tokens" title="${esc(s.has ? 'Token ids flagged by the under-trained scan on this snapshot (opens the list)' : s.reason)}"><span class="k">Under-trained tokens</span>`
      + `<span class="v" style="color:#ff5c7a">${s.has ? s.never : '—'}</span><span class="s">${s.has ? `never seen · ${s.weak} weak` : (ov ? 'not recorded' : 'loading…')}</span></button>`
      + `<button type="button" class="kv-card ov-card" data-tab="fp8" title="${esc(p && p.status === 'ok' ? `Precision regime, ${p.config_source || ''}; recorded learning-rate multiplier (opens FP8 precision)` : (p && p.reason) || 'no overlay data')}"><span class="k">Precision · LR</span>`
      + `<span class="v ${prec === 'FP8' ? 'ov-fp8' : prec === 'BF16' ? 'ov-bf16' : 'ov-dim'}"${prec === 'not recorded' || prec === 'loading…' ? ' style="font-size:11px"' : ''}>${prec}</span><span class="s">${esc(lr)}</span></button>`);
    grid.querySelectorAll('.ov-card').forEach((n) => { n.onclick = () => setOpen(true, n.dataset.tab, true, n.dataset.tab); });
  }
  if (inspBody) new MutationObserver(() => { if (!inspBody.querySelector('.ov-card')) injectAnatomy(); }).observe(inspBody, { childList: true });

  // ---- NorMuon row-gain lens ---------------------------------------------
  const half = window.__orreryMapTest;
  const halfTable = half.makeHalfTable();
  const getOvAttr = () => host.neuronGeo.attributes.aOverlay;
  const optHeads = { q: null, kv: null, range: [-0.5, 0.5] };
  const _rgb = [0, 0, 0];
  host.headColor = (kind, layer, h, rgb) => {
    const src = kind === 'Q' ? optHeads.q : optHeads.kv;
    const v = src ? src[layer * (kind === 'Q' ? D.NUM_Q : D.NUM_KV) + h] : -1;
    if (!(v > 0)) { rgb[0] = 0.30; rgb[1] = 0.32; rgb[2] = 0.36; return; }
    host.samplePalette(host.PALETTES.rowgain, optLensT(v, optHeads.range), _rgb);
    rgb[0] = _rgb[0]; rgb[1] = _rgb[1]; rgb[2] = _rgb[2];
  };
  const hasField = (ov) => !!(ov && ov.optimizer && ov.optimizer.status === 'ok' && ov.optimizer.neuron_field && ov.optimizer.neuron_field.available);
  function refreshLens() {
    getOvAttr().needsUpdate = true;
    requestRender();
    if (host.state.lens === ui.lensIndex) { host.updateLensLegend(); host.redraw(); }
  }
  // Binds the selected snapshot's row gains to the lens. `optBound` is set only once the snapshot is settled: its
  // field is drawn, or it has none. A failed request leaves it unbound and is tried again after a growing delay.
  async function bindOptimizer() {
    const ovAttr = getOvAttr();
    const id = ui.snapId;
    if ((ui.optBound === id && ui.optBoundAttr === ovAttr) || ui.optBusy || performance.now() < ui.optRetryAt) return;
    const ov = cur();
    if (!ov) return;
    const opt = ov.optimizer;
    if (!hasField(ov)) {
      optHeads.q = null; optHeads.kv = null;
      ovAttr.array.fill(-1);
      ui.optBound = id; ui.optBoundAttr = ovAttr; ui.optFailures = 0;
      refreshLens();
      return;
    }
    ui.optBusy = true;
    let outcome = 'failed';
    try {
      const res = await fetch(`/api/overlays/opt/${encodeURIComponent(id)}.opt.f16`);
      if (res.ok) {
        const u16 = new Uint16Array(await res.arrayBuffer());
        if (u16.length !== ovAttr.array.length * 2) outcome = 'bad';          // not this model's shape: trying again cannot help
        else if (ui.snapId === id) {
          const pairs = new Float32Array(u16.length);
          half.decodeHalfInto(u16, pairs, halfTable);
          combineOptChannels(pairs, ovAttr.array);
          const range = optLensRange(opt.neuron_field.stats);
          host.neuronUniforms.uOvMin.value = range[0]; host.neuronUniforms.uOvMax.value = range[1];
          optHeads.range = range;
          optHeads.q = new Float32Array(D.NUM_LAYERS * D.NUM_Q).fill(-1);
          optHeads.kv = new Float32Array(D.NUM_LAYERS * D.NUM_KV).fill(-1);
          for (const l of opt.layers || []) {
            (l.q_gain || []).forEach((v, h) => { optHeads.q[l.layer * D.NUM_Q + h] = isNum(v) ? v : -1; });
            (l.k_gain || []).forEach((v, h) => { const vv = (l.v_gain || [])[h]; optHeads.kv[l.layer * D.NUM_KV + h] = isNum(v) && isNum(vv) ? Math.sqrt(v * vv) : -1; });
          }
          outcome = 'ok';
        }
      }
    } catch (e) { outcome = 'failed'; }
    ui.optBusy = false;
    if (ui.snapId !== id) return;                  // the tick binds the snapshot that is selected now
    if (outcome === 'ok') { ui.optBound = id; ui.optBoundAttr = ovAttr; ui.optFailures = 0; ui.optError = ''; }
    else {
      optHeads.q = null; optHeads.kv = null;
      ovAttr.array.fill(-1);
      if (outcome === 'bad') { ui.optBound = id; ui.optBoundAttr = ovAttr; ui.optError = 'the stored field does not have this model\'s shape'; }
      else { ui.optFailures += 1; ui.optRetryAt = performance.now() + retryDelayMs(ui.optFailures); ui.optError = 'the row-gain field could not be loaded; trying again'; }
    }
    refreshLens();
  }
  const optReady = () => hasField(cur()) && ui.optBound === ui.snapId && !ui.optError;
  ui.lensIndex = host.LENSES.length;
  host.LENSES.push({
    name: 'NorMuon row gain', pal: 'rowgain', unit: 'gain × · log, 1× centred',
    desc: () => {
      const ov = cur();
      if (!ov) return 'Loading this snapshot\'s overlay…';
      if (hasField(ov) && ui.optError) return `<b>Not drawn:</b> ${esc(ui.optError)}. Neurons and heads are grey.`;
      if (!optReady()) return hasField(ov) ? 'Loading the row-gain field…' : '<b>No optimizer state for this snapshot</b>, so there is nothing to colour: neurons and heads are grey. Supply its training state with <code>--train-state</code>.';
      return '<b>Neurons</b>: NorMuon (Muon with a per-row normaliser) row gain, √(gate row × up row), from the stored per-row second moment <code>normuon_v</code>. 1× is the matrix\'s RMS gain (centre). <b>Orange, above 1×</b>: rows whose orthogonalised update has been small, which NorMuon boosts toward the average. <b>Blue, below 1×</b>: rows whose update has been large, which it damps. This is not how far a row moves: after the gain the rows\' steps are about equal. The ends are the same ratio either side of 1× (the wider of the 5th and 95th percentile). <b>Heads</b>: mean gain of the head\'s rows in <code>qkv_proj</code> (Q rows, or √(K×V)). Measured from the training state, not from the weights.';
    },
    ticks: () => {
      if (!optReady()) return [[0.5, '—']];
      const range = [host.neuronUniforms.uOvMin.value, host.neuronUniforms.uOvMax.value];
      return [0, 0.25, 0.5, 0.75, 1].map((t) => [t, fmtGain(optLensValue(t, range))]);
    },
  });
  // The lens grid is the one holding the page's own lens buttons (other modules add grids of the same class).
  const anyLens = document.querySelector('.lens-grid [data-lens]');
  const lensGrid = anyLens && anyLens.closest('.lens-grid');
  const lensHeading = lensGrid && lensGrid.parentElement && lensGrid.parentElement.querySelector('.sec-title span');
  const lensHeadingText = lensHeading ? lensHeading.textContent : '';
  if (lensGrid) {
    const b = document.createElement('button');
    b.className = 'lens-btn'; b.dataset.lens = String(ui.lensIndex); b.setAttribute('aria-pressed', 'false');
    b.style.gridColumn = 'span 2';
    b.innerHTML = '<span class="lt">NorMuon row gain</span><span class="ls">per-row normaliser · optimizer state</span>';
    b.onclick = () => { host.setLens(ui.lensIndex); bindOptimizer(); };
    lensGrid.appendChild(b);
  }

  // ---- RoPE spectrum band ------------------------------------------------
  const ropeFocus = { value: -1 }, ropeHover = { value: -1 };
  let hoverLayer = -1, hoverAt = 0;
  function installRopeBand(rope) {
    const n = ropeRings(rope.turns_in_window.length);
    const turns = new Float32Array(64);
    for (let i = 0; i < n; i++) turns[i] = rope.turns_in_window[ropeRingSource(i, rope.turns_in_window.length)];
    const fx = (v) => Number(v).toFixed(4);
    const old = host.ropeMesh.material;
    host.ropeMesh.material = new THREE.ShaderMaterial({
      uniforms: { uFogD: host.shared.uFogD, uTurns: { value: turns }, uPairs: { value: n }, uFocus: ropeFocus, uHoverRing: ropeHover },
      transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
      // the page's own vertex shader, plus the storey (instance) index
      vertexShader: old.vertexShader.replace('void main() {', 'varying float vLayer;\n    void main() {\n      vLayer = float(gl_InstanceID);'),
      fragmentShader: /* glsl */ `
        uniform float uTurns[64];   // whole turns of the ring's RoPE pair across the training window (from config, not learned)
        uniform float uPairs;
        uniform float uFocus;       // storey whose rings are drawn (selected or pointed at), -1 = none
        uniform float uHoverRing;   // ring under the pointer on that storey, -1 = none
        varying vec2 vLocal;
        varying vec2 vQK;
        varying float vK;
        varying float vLayer;
        void main() {
          float r = length(vLocal);
          float u = clamp((r - ${fx(D.BAND_R0)}) / ${fx(D.BAND_R1 - D.BAND_R0)}, 0.0, 1.0);
          vec3 colK = vec3(1.00, 0.78, 0.42);
          vec3 colQ = vec3(0.31, 0.85, 1.00);
          vec3 base = mix(colK, colQ, u);
          vec3 col = base * 0.085;                                         // every other storey: a plain gradient
          float ringPos = clamp(u, 0.0, 0.9999) * uPairs;
          float dr = max(fwidth(ringPos), 1e-4);
          // angular size of a pixel, in turns, without the atan seam
          float da = (abs(dFdx(vLocal.x)) + abs(dFdy(vLocal.x)) + abs(dFdx(vLocal.y)) + abs(dFdy(vLocal.y))) / max(r, 1e-3) / 6.2831853;
          if (abs(vLayer - uFocus) < 0.5) {
            float ring = floor(ringPos);
            float fu = fract(ringPos);
            float turns = uTurns[int(ring)];
            float frac01 = fract(atan(vLocal.y, vLocal.x) / 6.2831853 + 1.0);
            float lit;
            if (turns >= 1.0) {
              float nDash = floor(turns + 0.5);
              // signed distance to the lit half of each period, smoothed over one pixel: dashes too fine to
              // resolve fade to their mean (0.5) instead of shimmering
              float d = abs(fract(frac01 * nDash - 0.25) - 0.5) - 0.25;
              float wA = max(da * nDash, 1e-4);
              lit = 1.0 - smoothstep(-wA, wA, d);
            } else {
              lit = 1.0 - smoothstep(turns - da, turns + da, frac01);       // one arc = the fraction of a turn
            }
            float edge = clamp(dr * 1.5, 0.16, 0.5);
            float gap = mix(smoothstep(0.0, edge, fu) * smoothstep(1.0, 1.0 - edge, fu), 0.62, clamp(dr * 1.2, 0.0, 1.0));
            float hov = 1.0 - step(0.5, abs(ring - uHoverRing));
            col = base * lit * gap * (0.55 + 0.9 * hov) + base * hov * 0.10;
          }
          float eIn = smoothstep(0.05, 0.0, u);
          float eOut = smoothstep(0.95, 1.0, u);
          col += colK * eIn * vQK.y * 0.85 + colQ * eOut * vQK.x * 0.85;
          gl_FragColor = vec4(col * vK, 1.0);
        }
      `,
    });
    old.dispose();
    requestRender();
    const note = document.querySelector('#chk-rope');
    const row = note && note.closest('.toggle-row');
    const tg = row && row.querySelector('.tg-note');
    if (tg) tg.textContent = 'edges measured · rings config';
    const inlineEl = document.getElementById('arch-rope-inline');
    if (inlineEl && isNum(rope.theta)) inlineEl.textContent = `RoPE θ=${rope.theta.toLocaleString('en-US')}`;
    const descEl = document.getElementById('arch-rope-desc');
    if (descEl && isNum(rope.theta) && isNum(rope.pairs) && isNum(rope.window_tokens)) {
      descEl.textContent = `θ = ${rope.theta.toLocaleString('en-US')}, ${rope.pairs} frequency pairs per head, ${rope.window_tokens.toLocaleString('en-US')}-token window, geometric spacing`;
    }
  }
  host.bandTooltip = (pk, lay, x, y) => {
    const rope = ui.run && ui.run.rope;
    if (!rope || rope.status !== 'ok') return false;
    const hit = ropeRingPairs(pk.radius, D.BAND_R0, D.BAND_R1, rope.pairs);
    hoverLayer = pk.layer; hoverAt = performance.now();
    ropeHover.value = hit ? hit.ring : -1;
    const mask = ui.run.mask;
    const i = hit ? hit.first : -1;
    const which = !hit ? `${ropeRings(rope.pairs)} rings for ${rope.pairs} RoPE pairs`
      : hit.first === hit.last ? `<b>pair ${i}</b> of ${rope.pairs}` : `<b>pairs ${hit.first}–${hit.last}</b> of ${rope.pairs} (one ring, drawn with pair ${i})`;
    const pair = hit
      ? `${which}: ${fmtSig(rope.inv_freq[i])} rad/token · wavelength <b>${fmtSig(rope.wavelength_tokens[i], 4)}</b> tokens · ${fmtSig(rope.turns_in_window[i], 3)} turns across ${rope.window_tokens.toLocaleString('en-US')} tokens`
      : which;
    host.showTooltip(x, y, `L${pk.layer} · QK-RMSNorm + RoPE`,
      `q_norm γ mean ${host.fmtNum(lay.q_norm_mean, 4)} <span class="tt-hint">(outer edge)</span><br>k_norm γ mean ${host.fmtNum(lay.k_norm_mean, 4)} <span class="tt-hint">(inner edge)</span><br>`
      + `${pair}<br><span class="tt-hint">rings: θ = ${esc(rope.theta.toLocaleString('en-US'))}, inner = pair 0 (fastest). Dashes = whole turns across the training window; one arc = a fraction of a turn. From config, not learned.</span>`
      + `${mask && mask.status === 'ok' && mask.intra_doc_mask ? `<br><span class="tt-hint">Positions restart at each ${esc(mask.document_start_text ?? 'document start')}; attention is blocked across files.</span>` : ''}`
      + `<br><span class="tt-hint">click to inspect</span>`, 'both');
    return true;
  };

  // ---- data flow ---------------------------------------------------------
  async function loadRun() {
    try {
      const res = await fetch('/api/overlays/run');
      if (!res.ok) return;
      const first = !ui.run;
      ui.run = await res.json();
      if (first && ui.run.rope && ui.run.rope.status === 'ok') installRopeBand(ui.run.rope);
      if (ui.open) renderPanel();
    } catch (e) { /* the page works without overlays */ }
  }
  // A failed load is tried again after a growing wait and given up after SNAPSHOT_RETRY_LIMIT tries; it redraws
  // nothing and leaves the optimizer field's own back-off alone (see makeSnapshotLoader).
  const snapLoader = makeSnapshotLoader({
    fetchJson: async (id) => {
      const res = await fetch(`/api/overlays/snapshot/${encodeURIComponent(id)}`);
      return res.ok ? res.json() : null;
    },
    now: () => performance.now(),
    onData: (id) => { if (ui.snapId === id) onSnapshotData(); },
  });
  ui.cache = snapLoader.cache;
  host.resetOverlayRetries = () => snapLoader.reset();       // Rescan: look again for what was missing
  let seenIndexVersion = host.state.indexVersion;
  // The snapshot on screen changed, or its overlay document arrived.
  function onSnapshotData() {
    updateMarkers();
    injectAnatomy();
    ui.optBound = ''; ui.optBoundAttr = null; ui.optFailures = 0; ui.optRetryAt = 0; ui.optError = '';
    const ovAttr = getOvAttr();
    if (host.state.lens === ui.lensIndex) bindOptimizer(); else { ovAttr.array.fill(-1); ovAttr.needsUpdate = true; requestRender(); }
    renderPanel();
  }
  let lastLive = -1;
  const legendBar = document.getElementById('legend-bar');
  setInterval(() => {
    const snap = host.curSnap();
    const id = snap ? snap.id : '';
    if (host.state.indexVersion !== seenIndexVersion) { seenIndexVersion = host.state.indexVersion; snapLoader.reset(); }
    if (id !== ui.snapId) {
      ui.snapId = id;
      onSnapshotData();
    }
    snapLoader.want(id);          // a no-op when it is cached, in flight, waiting to be retried or given up
    const lensOn = host.state.lens === ui.lensIndex;
    if (lensOn && (ui.optBound !== ui.snapId || ui.optBoundAttr !== getOvAttr())) bindOptimizer();
    if (legendBar) legendBar.classList.toggle('ov-nodata', lensOn && !optReady());
    if (lensHeading) lensHeading.textContent = lensOn ? 'Color Lens (Optimizer State)' : lensHeadingText;
    // RoPE rings: on the selected storey, else on the one under the pointer (the hover lapses when the pointer leaves)
    const sel = host.state.selected;
    const hovering = performance.now() - hoverAt < 400;
    // this tick runs whether or not frames are being drawn: ask for one only when it changed what is drawn
    const ropeBefore = `${ropeFocus.value}|${ropeHover.value}`;
    let sceneChanged = false;
    if (!hovering) ropeHover.value = -1;
    const selLayer = sel && Number.isInteger(sel.layer) ? sel.layer : -1;
    ropeFocus.value = hovering ? hoverLayer : selLayer;
    if (!hovering && selLayer < 0) ropeHover.value = -1;
    if (clusters.length) {
      host.camera.getWorldDirection(_mv);
      const showFull = !host.state.selected && Math.abs(_mv.y) <= 0.8;
      for (const c of clusters) {
        if (c.full.visible !== showFull || c.badge.visible === showFull) sceneChanged = true;
        c.full.visible = showFull; c.line.visible = showFull; c.badge.visible = !showFull;
      }
    }
    if (sceneChanged || ropeBefore !== `${ropeFocus.value}|${ropeHover.value}`) requestRender();
    if (ui.open) avoidOtherPanels();
    const lt = host.liveTokens();
    if (ui.open && ui.tab === 'schedule' && Math.abs(lt - lastLive) > 2e6) { lastLive = lt; renderPanel(); }
  }, 250);
  setInterval(loadRun, 60000);
  loadRun();
  window.addEventListener('resize', () => { renderPanel(); avoidOtherPanels(); });
  host.repaint = renderPanel;        // after a lost graphics context: the open panel's charts are drawn again

  // Automation (screenshots): unused by the page itself.
  window.__orreryOverlays = {
    open: (tab) => setOpen(true, tab), close: () => setOpen(false), state: ui, current: cur,
    markers: () => markerData, markerScreen: (i) => {
      if (!markerData[i]) return null;
      host.embedGroup.updateWorldMatrix(true, false);
      const p = new THREE.Vector3().fromArray(markerPos, i * 3).applyMatrix4(host.embedGroup.matrixWorld).project(host.camera);
      return { x: (p.x + 1) / 2 * window.innerWidth, y: (1 - p.y) / 2 * window.innerHeight };
    },
    optReady, rope: { focus: ropeFocus, hover: ropeHover },
  };
}

if (typeof window !== 'undefined' && window.__orreryOverlayHost && window.__orreryOverlayHost.THREE) {
  start(window.__orreryOverlayHost);
}
