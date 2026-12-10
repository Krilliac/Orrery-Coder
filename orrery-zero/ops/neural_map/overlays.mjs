// Neural Cathedral overlays: under-trained tokens, the RoPE spectrum band, the optimizer step-size lens and the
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

// Which RoPE pair a radius inside the band falls on: pair 0 (fastest) at the inner edge.
export function ropeRingIndex(radius, r0, r1, pairs) {
  if (!isNum(radius) || !(pairs > 0) || !(r1 > r0)) return -1;
  const u = (radius - r0) / (r1 - r0);
  if (u < 0 || u > 1) return -1;
  return Math.min(pairs - 1, Math.floor(u * pairs));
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

// Precision regime of a token position from the configured FP8 block of the run (mirrors overlays.precision_regime).
export function precisionOf(tokens, fp8) {
  if (!fp8 || typeof fp8 !== 'object') return null;
  if (!fp8.ocp_fp8_linear) return 'bf16';
  if (!isNum(fp8.switch_tokens)) return 'fp8';
  return tokens >= fp8.switch_tokens ? 'bf16' : 'fp8';
}

// log2 colour range of the optimizer lens: [log2(p05), log2(p95)], each at least 0.05 away from 0. A multiplier of
// 1.0 sits at the centre of the palette and the two sides are scaled separately (the distribution is lopsided:
// a few rows with a tiny second moment take very large steps, so most rows sit a little below 1).
export function optLensRange(stats) {
  const lo = stats && isNum(stats.p05) && stats.p05 > 0 ? Math.log2(stats.p05) : -0.5;
  const hi = stats && isNum(stats.p95) && stats.p95 > 0 ? Math.log2(stats.p95) : 0.5;
  return [Math.min(-0.05, lo), Math.max(0.05, hi)];
}
// Palette position of a multiplier: 0 = range[0] or below, 0.5 = exactly 1x, 1 = range[1] or above; -1 = no data.
// The neuron shader in index.html computes the same expression from uOvMin / uOvMax.
export function optLensT(v, range) {
  if (!(v > 0)) return -1;
  const l = Math.log2(v);
  const t = l < 0 ? 0.5 - 0.5 * l / range[0] : 0.5 + 0.5 * l / range[1];
  return Math.max(0, Math.min(1, t));
}
// The multiplier drawn at palette position t (inverse of optLensT).
export function optLensValue(t, range) {
  return t < 0.5 ? 2 ** (range[0] * (1 - 2 * t)) : 2 ** (range[1] * (2 * t - 1));
}

// [layers, neurons, 2] gate/up multipliers -> one value per neuron (geometric mean); NaN or <= 0 -> -1 (no data).
export function combineOptChannels(pairs, out) {
  const n = out.length;
  for (let i = 0; i < n; i++) {
    const g = pairs[i * 2], u = pairs[i * 2 + 1];
    out[i] = g > 0 && u > 0 ? Math.sqrt(g * u) : -1;
  }
  return out;
}

export function undertrainedTooltip(m) {
  const never = m.k === 'never';
  const title = `${never ? 'Never-trained' : 'Weakly-trained'} token · id ${esc(m.id)}`;
  const text = String(m.t ?? '').replace(/^ +| +$/g, (sp) => '␣'.repeat(sp.length));
  const html = `<code>${esc(text)}</code><br>`
    + `score (cosine to the never-trained mean) <b>${isNum(m.cos) ? m.cos.toFixed(4) : '—'}</b>`
    + `${isNum(m.rank) ? ` · rank ${m.rank}` : ''}<br>`
    + `shard count ${isNum(m.count) ? m.count.toLocaleString('en-US') : '—'}${never ? ' <span class="tt-hint">(never seen in training data)</span>' : ''}`
    + `${isNum(m.n) ? `<br>‖e‖ ${m.n.toFixed(3)}` : ''}`;
  return { title, html };
}

// Several flagged tokens on one point of the base (never-trained rows are nearly identical): one tooltip for all.
export function clusterTooltip(ms, limit = 10) {
  const never = ms.filter((m) => m.k === 'never').length;
  const show = [...ms].sort((a, b) => (isNum(b.cos) ? b.cos : -2) - (isNum(a.cos) ? a.cos : -2)).slice(0, limit);
  const rows = show.map((m) => {
    const text = String(m.t ?? '').replace(/^ +| +$/g, (sp) => '␣'.repeat(sp.length));
    return `<code>${esc(text)}</code> <span class="tt-hint">id ${esc(m.id)} · ${m.k === 'never' ? 'never' : 'weak'} · ${isNum(m.cos) ? m.cos.toFixed(4) : '—'}</span>`;
  }).join('<br>');
  const html = `<b>${never}</b> never-trained · <b>${ms.length - never}</b> weakly trained<br>`
    + `<span class="tt-hint">Their embedding rows are nearly identical, so they land on one point of the PCA base. Highest scores (cosine to the never-trained mean):</span><br>${rows}`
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
    text: `${ut.never_trained_count} never · ${ut.weak_count} weak` };
}

const tag = (kind) => kind === 'meas' ? '<span class="tag meas">measured</span>' : '<span class="tag struct">structural</span>';
const missing = (title, reason) => `<div class="ov-empty"><b>${esc(title)}</b><span>${esc(reason || '')}</span></div>`;

export function benchmarkHtml(bm, runBm) {
  if (!bm || bm.status !== 'ok' || !bm.receipt) {
    const why = bm && bm.status === 'no_receipt_for_snapshot'
      ? bm.reason : 'No quality-baseline receipt has been recorded for this checkpoint.';
    const loaded = runBm
      ? ` Receipts loaded: ${isNum(runBm.receipts) ? runBm.receipts : 0}${runBm.baseline_dir_configured ? '' : ' (the server was started without --baseline-dir)'}. Matching: ${runBm.matching || 'weights SHA-256 first, else checkpoint label = snapshot tag'}.`
      : '';
    return missing('No benchmark receipt for this snapshot', `${why} Receipts are <label>.baseline.json files written by orrery/quality_baseline.py and read from --baseline-dir.${loaded}`);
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
  return `<div class="ov-facts">${tag('meas')} receipt <code>${esc(r.file)}</code> · matched by <b>${esc(bm.matched_by)}</b>`
    + ` · mode ${esc(r.mode ?? '—')} · ${esc(r.device ?? '—')}/${esc(r.dtype ?? '—')} · ${esc(r.created_utc ?? '')}</div>`
    + `<div class="ov-cards">`
    + `<div class="kv-card"><div class="k">Anchor BPB</div><div class="v">${a && isNum(a.bpb) ? a.bpb.toFixed(4) : '—'}</div><div class="s">bits per byte, held-out anchor</div></div>`
    + `<div class="kv-card"><div class="k">Macro BPB</div><div class="v">${a && isNum(a.macro_bpb) ? a.macro_bpb.toFixed(4) : '—'}</div><div class="s">${a && isNum(a.languages_scored) ? `${a.languages_scored} language(s)` : ''}</div></div>`
    + `</div>`
    + `<table class="ov-table"><thead><tr><th>suite</th><th>pass@1</th><th>95% CI</th><th>validity</th><th>repetition</th><th>output limit</th><th>EOS</th><th>stop string</th></tr></thead><tbody>${rows || '<tr><td colspan="8">no pass@1 suites in this receipt</td></tr>'}</tbody></table>`
    + `<div class="ov-note">Repetition = share of generations with rep4 ≥ 0.5; output limit = share stopped by max_new_tokens${isNum(r.max_new_tokens) ? ` (${r.max_new_tokens})` : ''}; EOS / stop string = share ended that way. A suite marked invalid failed its reference or negative controls.</div>`;
}

export function optimizerHtml(opt) {
  if (!opt || opt.status !== 'ok') {
    const title = opt && opt.status === 'state_mismatch' ? 'The supplied training state does not match this snapshot'
      : opt && opt.status === 'mapping_failed' ? 'Optimizer state could not be mapped to parameter names'
      : 'No optimizer state for this snapshot';
    return missing(title, (opt && opt.reason) || 'This snapshot was extracted from HF weights only. Supply its training_state.pt with --train-state to see momentum and second-moment statistics.');
  }
  const o = opt.optimizer_options || {};
  const head = `<div class="ov-facts">${tag('meas')} <code>${esc(opt.state_file)}</code> · state step ${esc(opt.state_step)} · matched by ${esc(opt.matched_by)}`
    + `${opt.weights_check && isNum(opt.weights_check.max_abs_diff) ? ` · weights check: max gap ${fmtSig(opt.weights_check.max_abs_diff, 2)} over ${opt.weights_check.compared} gains` : ''}`
    + ` · NorMuon ${o.normuon ? `on (β₂ ${esc(o.normuon_beta2)})` : 'off'} · NS ${esc(o.ns_mode ?? '—')} · state ${esc(String(o.state_dtype ?? '—').replace('torch.', ''))}</div>`;
  const roles = ['o_proj', 'qkv_proj', 'down_proj', 'gate_up_proj'];
  const maxByRole = {};
  for (const role of roles) maxByRole[role] = Math.max(1e-12, ...(opt.layers || []).map((l) => (l.momentum_norm || {})[role] || 0));
  const rows = (opt.layers || []).map((l) => {
    const cells = roles.map((role) => {
      const v = (l.momentum_norm || {})[role];
      return `<td class="ov-bar"><i style="width:${isNum(v) ? (100 * v / maxByRole[role]).toFixed(1) : 0}%"></i><span>${fmtSig(v)}</span></td>`;
    }).join('');
    const ns = l.neuron_step_mult;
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
  return head
    + `<div class="ov-cols"><div><div class="ov-h">Muon / NorMuon tensors · momentum ‖m‖<sub>F</sub> per layer</div>`
    + `<table class="ov-table"><thead><tr><th></th><th>o_proj</th><th>qkv_proj</th><th>down_proj</th><th>gate_up_proj</th><th title="NorMuon relative step multiplier of the layer's neurons, 5th–95th percentile">neuron step × p05–p95</th><th>min / max</th></tr></thead><tbody>${rows}</tbody></table></div>`
    + `<div><div class="ov-h">AdamW tensors · second moment <code>exp_avg_sq</code></div>`
    + `<table class="ov-table"><thead><tr><th>tensor</th><th>count</th><th>mean (median over tensors)</th><th>max</th><th>zero entries</th></tr></thead><tbody>${adamRows}</tbody></table>`
    + `<div class="ov-note">Embedding rows never updated (all-zero <code>exp_avg_sq</code>): <b>${isNum(ez.count) ? ez.count : '—'}</b>${Array.isArray(ez.ids) && ez.ids.length ? ` · ids ${esc(ez.ids.slice(0, 24).join(', '))}${ez.ids.length > 24 ? ', …' : ''}` : ''}.</div>`
    + `<div class="ov-note">${esc((opt.neuron_field || {}).definition || '')} NorMuon stores one second moment per output row: for <code>gate_up_proj</code> those are the neurons' gate and up rows (the lens shows √(gate×up)); for <code>o_proj</code> and <code>down_proj</code> the rows are residual dimensions, so they are summarised here only.</div></div></div>`;
}

export function fp8Html(run, snapOverlay, index) {
  const fp8 = (run && run.fp8) || {};
  const cfg = fp8.configured;
  const prec = snapOverlay && snapOverlay.precision;
  const st = snapOverlay && snapOverlay.fp8_state;
  const regime = prec && prec.status === 'ok'
    ? `<div class="ov-cards"><div class="kv-card"><div class="k">Selected snapshot</div><div class="v ${prec.regime === 'fp8' ? 'ov-fp8' : 'ov-bf16'}">${prec.regime === 'fp8' ? 'FP8' : 'BF16'}</div><div class="s">${esc(prec.reason)}</div></div>`
      + `<div class="kv-card"><div class="k">Recipe</div><div class="v">${esc(prec.recipe ?? 'none')}</div><div class="s">scale = amax / fp8_max, per tensor, per matmul</div></div>`
      + `<div class="kv-card"><div class="k">FP8 → BF16 switch</div><div class="v">${isNum(prec.switch_tokens) ? fmtTokens(prec.switch_tokens) : 'none'}</div><div class="s">${cfg && isNum(cfg.decay_to_bf16_frac) ? `fp8_decay_to_bf16_frac ${cfg.decay_to_bf16_frac}` : ''}</div></div></div>`
    : missing('Precision regime not recorded', prec && prec.reason);
  const strip = (index || []).map((e) => {
    const p = precisionOf(e.global_tokens, cfg);
    return `<span class="ov-chip ${p === 'fp8' ? 'ov-fp8' : p === 'bf16' ? 'ov-bf16' : ''}" title="${esc(e.label)}">${esc(fmtTokens(e.global_tokens))} ${p ? p.toUpperCase() : '?'}</span>`;
  }).join('');
  let stateHtml;
  if (st && st.status === 'ok') {
    const lp = st.lowprec_opts || {};
    stateHtml = `<div class="ov-note">${tag('meas')} This snapshot's training state (run ${esc(st.run_id ?? '—')}) stores `
      + `<b>${st.scales_stored ? `${st.scale_tensors_stored.length} scale tensor(s)` : 'no FP8 scale or amax tensor'}</b>. `
      + `Its run_config records ocp_fp8_linear = ${esc(lp.ocp_fp8_linear)}, recipe ${esc(lp.ocp_fp8_recipe)}, fp8_decay_to_bf16_frac = ${esc(lp.fp8_decay_to_bf16_frac)}, sr_bf16_weights = ${esc(lp.sr_bf16_weights)}.</div>`;
    if (cfg && isNum(lp.fp8_decay_to_bf16_frac) && isNum(cfg.decay_to_bf16_frac) && lp.fp8_decay_to_bf16_frac !== cfg.decay_to_bf16_frac) {
      stateHtml += `<div class="ov-warn"><b>Configs disagree.</b> This state's run config has fp8_decay_to_bf16_frac = ${esc(lp.fp8_decay_to_bf16_frac)}; `
        + `the run_start record the schedule is drawn from has ${esc(cfg.decay_to_bf16_frac)}. `
        + `${lp.fp8_decay_to_bf16_frac > 0 ? 'The switch point above is the run_start record\'s.' : 'Under the state\'s own config no FP8 → BF16 switch is scheduled; the switch point above is the run_start record\'s.'}</div>`;
    }
  } else {
    stateHtml = `<div class="ov-note">No training state for this snapshot, so there is no state file to check for stored scales.</div>`;
  }
  return `<div class="ov-facts">${tag('struct')} ${esc(fp8.note || '')} <span class="ov-dim">Source: ${esc(fp8.source || '')}.</span></div>`
    + regime + stateHtml
    + `<div class="ov-h">Precision regime of every snapshot ${tag('struct')}</div><div class="ov-strip">${strip || '<span class="ov-dim">no snapshots</span>'}</div>`;
}

export function tokensHtml(ut) {
  if (!ut || ut.status !== 'ok') return missing('Under-trained token scan not recorded for this snapshot', ut && ut.reason);
  const rows = (ut.markers || []).map((m) => `<tr class="${m.k === 'never' ? 'ov-never' : 'ov-weak'}"><td>${esc(m.id)}</td><td><code>${esc(m.t)}</code></td><td>${m.k === 'never' ? 'never-trained' : 'weakly-trained'}</td><td>${isNum(m.cos) ? m.cos.toFixed(4) : '—'}</td><td>${isNum(m.rank) ? m.rank : '—'}</td><td>${isNum(m.count) ? m.count.toLocaleString('en-US') : '—'}</td></tr>`).join('');
  const h = ut.histogram || {};
  return `<div class="ov-facts">${tag('meas')} <b>${ut.never_trained_count}</b> never-trained ids (${esc(ut.definition.never)}) and <b>${ut.weak_count}</b> weakly-trained ids (${esc(ut.definition.weak)}). `
    + `Score: ${esc(ut.definition.score)}; median over the whole vocabulary ${fmtSig(ut.cosine_median_all)}, over the never-trained rows ${fmtSig(ut.cosine_median_never)}. `
    + `<span class="ov-dim">Histogram ${esc(h.parent ?? '')}/${esc(h.file ?? '')} · FIM rate ${esc(ut.fim_rate)}${ut.fim_ids_treated_as_trained ? ' (ids 10–12 treated as trained)' : ''}.</span></div>`
    + `<table class="ov-table"><thead><tr><th>id</th><th>token</th><th>flag</th><th>score</th><th>rank</th><th>shard count</th></tr></thead><tbody>${rows}</tbody></table>`;
}

// One chip per snapshot with the learning-rate multiplier logged at it, or "not logged".
export function snapshotLrStripHtml(list, selectedId) {
  if (!Array.isArray(list) || !list.length) return '<span class="ov-dim">no snapshots</span>';
  return list.map((e) => {
    const logged = isNum(e.lr_mult);
    return `<span class="ov-chip${e.id === selectedId ? ' ov-sel' : ''}" title="${esc(e.label ?? e.id)}${logged ? ` · logged at ${esc(fmtTokens(e.at_tokens))}` : ''}">`
      + `${esc(fmtTokens(e.global_tokens))} ${logged ? `<b>×${fmtSig(e.lr_mult, 3)}</b>` : '<span class="ov-dim">not logged</span>'}</span>`;
  }).join('');
}

export function scheduleFactsHtml(sched, snapOverlay, liveTok) {
  if (!sched || sched.status !== 'ok') return missing('Schedule not recorded', sched && sched.reason);
  const c = sched.config;
  const lr = snapOverlay && snapOverlay.lr;
  const lrTxt = lr && lr.status === 'ok'
    ? `${tag('meas')} recorded lr_mult <b>${fmtSig(lr.lr_mult, 4)}</b> at ${fmtTokens(lr.at_tokens)} → Muon ${fmtSig(lr.muon_lr)} · AdamW ${fmtSig(lr.adam_lr)}`
    : `<span class="ov-dim">LR not logged at this snapshot${lr && lr.reason ? ` (${esc(lr.reason)})` : ''}</span>`;
  const sch = lr && isNum(lr.scheduled_lr_mult) ? ` · scheduled ${fmtSig(lr.scheduled_lr_mult, 4)}` : '';
  return `<div class="ov-facts">${tag('struct')} ${esc(String(c.kind).toUpperCase())}: warmup ${c.warmup_steps} steps (${fmtTokens(c.warmup_tokens)} tokens), stable to ${fmtTokens(c.stable_end_tokens)}, `
    + `linear decay to ${fmtSig(c.min_lr_ratio)}× at ${fmtTokens(c.total_tokens)}. Peak LR: Muon ${fmtSig(c.base_lr.muon)} · AdamW ${fmtSig(c.base_lr.adam)}. `
    + `${isNum(c.fp8.switch_tokens) ? `FP8 → BF16 at ${fmtTokens(c.fp8.switch_tokens)}.` : 'No FP8 → BF16 switch configured.'} <span class="ov-dim">${esc(sched.config_source)}</span></div>`
    + `<div class="ov-facts"><b>Selected snapshot</b> ${snapOverlay ? fmtTokens(snapOverlay.global_tokens) : '—'}: ${lrTxt}${sch}`
    + `${liveTok > 0 ? ` · <b style="color:var(--green)">live</b> ${fmtTokens(liveTok)}` : ' · <span class="ov-dim">no live telemetry</span>'}</div>`;
}

export function ropeFactsHtml(rope, mask) {
  const wl = rope.wavelength_tokens;
  const top = `<div class="ov-facts">${tag('struct')} Rotary position embedding, θ = ${esc(rope.theta.toLocaleString('en-US'))}, head_dim ${esc(rope.head_dim)} → ${esc(rope.pairs)} dimension pairs. `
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
const CSS = `
#ov-panel { position: fixed; left: 296px; right: 348px; bottom: 112px; height: min(46vh, 430px); z-index: 17; display: none;
  flex-direction: column; overflow: hidden; background: var(--panel-strong, rgba(8,13,28,.94)); min-width: 420px; }
#ov-panel.open { display: flex; }
#ov-tabs { display: flex; gap: 4px; flex-wrap: wrap; }
#ov-tabs .btn { padding: 3px 9px; font-size: 10px; }
#ov-body { flex: 1; overflow: auto; padding: 10px 14px 12px; font-size: 11px; line-height: 1.5; display: flex; flex-direction: column; gap: 9px; user-select: text; }
#ov-body::-webkit-scrollbar { width: 5px; height: 5px; }
#ov-body::-webkit-scrollbar-thumb { background: rgba(120,175,255,.25); border-radius: 3px; }
.ov-facts { font-family: var(--mono); font-size: 10.5px; color: var(--text); line-height: 1.65; }
.ov-note { font-family: var(--mono); font-size: 10px; color: var(--muted); line-height: 1.6; margin-top: 6px; }
.ov-h { font-size: 10px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--cyan); margin: 2px 0 5px; }
.ov-dim { color: var(--muted); }
.ov-ok { color: var(--green); } .ov-bad { color: #ff6b7d; }
.ov-fp8 { color: #ffb347 !important; } .ov-bf16 { color: #7fd4ff !important; }
.ov-empty { border: 1px dashed rgba(132,150,184,.45); border-radius: 8px; padding: 14px 16px; display: flex; flex-direction: column; gap: 4px; font-family: var(--mono); }
.ov-empty b { color: #e8eefc; font-size: 12px; } .ov-empty span { color: var(--muted); font-size: 10.5px; line-height: 1.6; }
.ov-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 6px; }
.ov-cards .kv-card .s { white-space: normal; }
.ov-table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 10px; }
.ov-table th { text-align: left; color: var(--muted); font-weight: 600; padding: 3px 8px 3px 0; border-bottom: 1px solid rgba(120,175,255,.18); white-space: nowrap; position: sticky; top: -10px; background: var(--panel-strong, #080d1c); }
.ov-table td { padding: 2px 8px 2px 0; border-bottom: 1px solid rgba(120,175,255,.06); white-space: nowrap; }
.ov-table td.ov-bar { position: relative; min-width: 74px; }
.ov-table td.ov-bar i { position: absolute; left: 0; top: 3px; bottom: 3px; background: rgba(79,216,255,.22); border-radius: 2px; }
.ov-table td.ov-bar span { position: relative; }
.ov-never td:nth-child(3) { color: #ff5c7a; } .ov-weak td:nth-child(3) { color: #ffb02e; }
.ov-cols { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap: 16px; }
.ov-strip { display: flex; flex-wrap: wrap; gap: 4px; }
.ov-chip.ov-sel { border-color: #fff; }
.ov-chip b { color: #e8eefc; font-weight: 600; }
.ov-warn { font-family: var(--mono); font-size: 10.5px; line-height: 1.6; color: #ffd9a0; border: 1px solid rgba(255,179,71,.55); background: rgba(255,179,71,.08); border-radius: 7px; padding: 7px 10px; }
.ov-warn b { color: #ffb347; }
.ov-chip { font-family: var(--mono); font-size: 9.5px; padding: 2px 6px; border-radius: 5px; background: rgba(14,22,44,.72); border: 1px solid rgba(120,175,255,.13); }
.ov-charts { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 2.4fr); gap: 12px; }
.ov-chart { position: relative; height: 170px; background: rgba(14,22,44,.55); border: 1px solid rgba(120,175,255,.13); border-radius: 8px; }
.ov-chart canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
.ov-chart-title { font-family: var(--mono); font-size: 9.5px; color: var(--muted); margin-bottom: 3px; }
.ov-key { display: flex; flex-wrap: wrap; gap: 3px 12px; font-family: var(--mono); font-size: 9.5px; color: var(--muted); }
.ov-key i { display: inline-block; width: 14px; height: 3px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }
.gk.ring { background: transparent !important; border: 2px solid; border-radius: 50%; box-sizing: border-box; }
@media (max-width: 1250px) { .ov-cols, .ov-charts { grid-template-columns: 1fr; } }
`;
const NEVER_HEX = 0xff3b6b, WEAK_HEX = 0xffb02e;
const MARKER_PX = 17;     // ring diameter of an under-trained marker, in CSS pixels at any distance
const TABS = [['schedule', 'Schedule'], ['optimizer', 'Optimizer state'], ['fp8', 'FP8 precision'], ['benchmark', 'Benchmark'], ['tokens', 'Under-trained tokens'], ['rope', 'RoPE & mask']];

function start(host) {
  const { THREE } = host;
  const D = host.dims;
  const ui = { tab: 'schedule', open: false, run: null, snapId: '', cache: new Map(), pending: new Set(), optBound: '', lensIndex: -1 };
  const cur = () => ui.cache.get(ui.snapId) || null;

  document.head.appendChild(Object.assign(document.createElement('style'), { textContent: CSS }));

  // ---- panel -------------------------------------------------------------
  const panel = document.createElement('section');
  panel.id = 'ov-panel';
  panel.className = 'glass hud-el';
  panel.setAttribute('aria-label', 'Training signals');
  panel.innerHTML = `<div class="dock-head"><span id="ov-title">Training signals</span><div id="ov-tabs" role="tablist"></div>`
    + `<button class="btn" id="ov-close" style="padding:2px 8px;font-size:10px;">Close</button></div><div id="ov-body"></div>`;
  document.body.appendChild(panel);
  const tabsEl = panel.querySelector('#ov-tabs');
  const bodyEl = panel.querySelector('#ov-body');
  for (const [key, label] of TABS) {
    const b = document.createElement('button');
    b.className = 'btn'; b.dataset.tab = key; b.textContent = label; b.setAttribute('role', 'tab');
    b.onclick = () => { ui.tab = key; renderPanel(); };
    tabsEl.appendChild(b);
  }
  const openBtn = document.createElement('button');
  openBtn.className = 'btn'; openBtn.id = 'btn-signals'; openBtn.textContent = '◔ Training signals';
  openBtn.title = 'Schedule, optimizer state, FP8 precision, benchmark receipts, under-trained tokens, RoPE (T)';
  openBtn.setAttribute('aria-expanded', 'false');
  const actions = document.querySelector('.top-actions');
  if (actions) actions.insertBefore(openBtn, actions.firstChild);
  const setOpen = (on, tab) => {
    ui.open = on; if (tab) ui.tab = tab;
    panel.classList.toggle('open', on);
    openBtn.classList.toggle('active', on);
    openBtn.setAttribute('aria-expanded', String(on));
    if (on) renderPanel();
  };
  openBtn.onclick = () => setOpen(!ui.open);
  panel.querySelector('#ov-close').onclick = () => setOpen(false);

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
    const c = sched.config;
    g.font = "9px 'Cascadia Code', Consolas, monospace";
    // phase shading (structural)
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
    // configured curve (structural)
    g.strokeStyle = '#b9a8ff'; g.lineWidth = 1.6; g.setLineDash([5, 3]); g.beginPath();
    const N = 240;
    for (let i = 0; i <= N; i++) { const t = x0 + (x1 - x0) * i / N; const y = Y(interpCurve(sched.curve, t)); if (i) g.lineTo(X(t), y); else g.moveTo(X(t), y); }
    g.stroke(); g.setLineDash([]);
    // recorded points (measured)
    for (const [key, color] of [['local', '#4fd8ff'], ['cloud', '#ffc66b']]) {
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
    // FP8 -> BF16 switch
    if (isNum(c.fp8.switch_tokens) && c.fp8.switch_tokens >= x0 && c.fp8.switch_tokens <= x1) {
      const xs = X(c.fp8.switch_tokens);
      g.strokeStyle = '#ffb347'; g.lineWidth = 1; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(xs, box.t); g.lineTo(xs, box.b); g.stroke(); g.setLineDash([]);
    }
    g.restore();
    if (isNum(c.fp8.switch_tokens) && c.fp8.switch_tokens >= x0 && c.fp8.switch_tokens <= x1) {
      g.fillStyle = '#ffb347'; g.textAlign = 'right'; g.fillText(`decay + FP8→BF16 · ${fmtTokens(c.fp8.switch_tokens)}`, X(c.fp8.switch_tokens) - 4, box.b - 6);
    }
    // markers: selected snapshot and live
    const mark = (t, color, label, dy) => {
      if (!(t >= x0 && t <= x1)) return;
      const x = X(t);
      g.strokeStyle = color; g.lineWidth = 1.2; g.beginPath(); g.moveTo(x, box.t + 2); g.lineTo(x, box.b); g.stroke();
      g.fillStyle = color; g.beginPath(); g.moveTo(x, box.t + 2); g.lineTo(x - 4, box.t - 5); g.lineTo(x + 4, box.t - 5); g.closePath(); g.fill();
      g.textAlign = x > (box.l + box.r) / 2 ? 'right' : 'left';
      g.fillText(label, x + (g.textAlign === 'right' ? -6 : 6), box.t + dy);
    };
    if (liveTok > 0) mark(liveTok, '#5ff0b4', `live ${fmtTokens(liveTok)}`, 34);
    if (isNum(snapTok)) mark(snapTok, '#ffffff', `you are here ${fmtTokens(snapTok)}`, 22);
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
    for (const i of [0, 16, 32, 48, wl.length - 1]) { g.textAlign = i === wl.length - 1 ? 'right' : 'center'; g.fillText(`pair ${i}`, i === wl.length - 1 ? box.r : X(i), box.b + 12); }
    const yw = Y(rope.window_tokens);
    g.strokeStyle = '#5ff0b4'; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(box.l, yw); g.lineTo(box.r, yw); g.stroke(); g.setLineDash([]);
    g.fillStyle = '#5ff0b4'; g.textAlign = 'left'; g.fillText(`training window ${rope.window_tokens.toLocaleString('en-US')} tokens`, box.l + 6, yw - 4);
    const bw = Math.max(1, (box.r - box.l) / wl.length - 1.5);
    for (let i = 0; i < wl.length; i++) {
      const t = i / (wl.length - 1);
      g.fillStyle = `rgb(${Math.round(255 - 176 * t)}, ${Math.round(198 + 18 * t)}, ${Math.round(107 + 148 * t)})`;
      g.fillRect(X(i) - bw / 2, Y(wl[i]), bw, box.b - Y(wl[i]));
    }
  }

  // ---- panel rendering ---------------------------------------------------
  function renderPanel() {
    if (!ui.open) return;
    tabsEl.querySelectorAll('.btn').forEach((b) => { const on = b.dataset.tab === ui.tab; b.classList.toggle('active', on); b.setAttribute('aria-selected', String(on)); });
    const snap = host.curSnap();
    const ov = cur();
    panel.querySelector('#ov-title').textContent = `Training signals · ${snap ? snap.label : 'no snapshot'}`;
    const run = ui.run;
    if (!run) { bodyEl.innerHTML = missing('Overlay data not loaded', 'The server did not answer /api/overlays/run.'); return; }
    const wait = snap && !ov ? '<div class="ov-note">loading this snapshot\'s overlay…</div>' : '';
    if (ui.tab === 'schedule') {
      const sched = run.schedule;
      const liveTok = host.liveTokens();
      if (!sched || sched.status !== 'ok') { bodyEl.innerHTML = missing('Schedule not recorded', sched && sched.reason); return; }
      const c = sched.config;
      const zoomEnd = Math.max(c.warmup_tokens * 3, 1);
      bodyEl.innerHTML = scheduleFactsHtml(sched, ov, liveTok) + wait
        + `<div class="ov-charts"><div><div class="ov-chart-title">Warmup, first ${fmtTokens(zoomEnd)} tokens</div><div class="ov-chart"><canvas id="ov-cv-zoom"></canvas></div></div>`
        + `<div><div class="ov-chart-title">Whole run, 0 – ${fmtTokens(c.total_tokens)} tokens · learning-rate multiplier</div><div class="ov-chart"><canvas id="ov-cv-full"></canvas></div></div></div>`
        + `<div class="ov-key"><span><i style="background:#b9a8ff"></i>configured curve (structural)</span><span><i style="background:#4fd8ff"></i>recorded, local run · ${sched.recorded.local.count} sync records</span>`
        + `<span><i style="background:#ffc66b"></i>recorded, cloud relay · ${sched.recorded.cloud.count} train records</span><span><i style="background:#fff;height:7px;width:7px;transform:rotate(45deg);border-radius:0"></i>logged LR at a snapshot</span><span><i style="background:#fff"></i>selected snapshot</span><span><i style="background:#5ff0b4"></i>live</span><span><i style="background:#ffb347"></i>decay start and FP8 → BF16</span></div>`;
      bodyEl.insertAdjacentHTML('beforeend', `<div><div class="ov-h">Logged learning-rate multiplier at each snapshot ${tag('meas')}</div><div class="ov-strip">${snapshotLrStripHtml(sched.snapshots, snap && snap.id)}</div></div>`);
      const snapTok = snap ? snap.global_tokens : null;
      drawSchedule(bodyEl.querySelector('#ov-cv-zoom'), sched, 0, zoomEnd, snapTok, liveTok, { ticks: [0, c.warmup_tokens, zoomEnd], dots: true });
      const T = c.total_tokens;
      drawSchedule(bodyEl.querySelector('#ov-cv-full'), sched, 0, T, snapTok, liveTok, { ticks: [0, T / 5, 2 * T / 5, 3 * T / 5, 4 * T / 5, T], dots: false });
    } else if (ui.tab === 'optimizer') {
      bodyEl.innerHTML = wait || optimizerHtml(ov && ov.optimizer);
    } else if (ui.tab === 'fp8') {
      bodyEl.innerHTML = fp8Html(run, ov, host.state.index) + wait;
    } else if (ui.tab === 'benchmark') {
      bodyEl.innerHTML = wait || benchmarkHtml(ov && ov.benchmark, run.benchmark);
    } else if (ui.tab === 'tokens') {
      bodyEl.innerHTML = wait || tokensHtml(ov && ov.undertrained);
    } else {
      const rope = run.rope, mask = run.mask;
      if (!rope || rope.status !== 'ok') { bodyEl.innerHTML = missing('RoPE configuration not recorded', rope && rope.reason); return; }
      const facts = ropeFactsHtml(rope, mask);
      bodyEl.innerHTML = facts.top
        + `<div class="ov-chart-title">Wavelength in tokens per pair (log scale). In the 3-D band each ring is one pair, inner = pair 0; dashes = whole turns across the training window, a single arc = the fraction of one turn.</div>`
        + `<div class="ov-chart"><canvas id="ov-cv-rope"></canvas></div>`
        + facts.mask;
      drawRope(bodyEl.querySelector('#ov-cv-rope'), rope);
    }
  }

  // ---- under-trained markers on the embedding base -------------------------
  const ringTex = (() => {
    const cv = document.createElement('canvas'); cv.width = cv.height = 64;
    const g = cv.getContext('2d');
    g.strokeStyle = '#fff'; g.lineWidth = 7; g.beginPath(); g.arc(32, 32, 22, 0, TAU); g.stroke();
    const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace; return t;
  })();
  let markerObj = null, markerData = [], markerLabels = [];
  function clusterLabel(never, weak) {
    const cv = document.createElement('canvas'); cv.width = 512; cv.height = 64;
    const g = cv.getContext('2d');
    g.font = "600 30px 'Cascadia Code', Consolas, monospace";
    const parts = [[`${never} never-trained`, '#ff6f8f'], [weak ? ' · ' : '', '#aab8d8'], [weak ? `${weak} weak` : '', '#ffbe4d']];
    const width = parts.reduce((w, [t]) => w + g.measureText(t).width, 0);
    let x = (cv.width - width) / 2;
    g.fillStyle = 'rgba(6,10,22,0.82)'; g.beginPath(); g.roundRect(x - 14, 8, width + 28, 48, 12); g.fill();
    g.textBaseline = 'middle';
    for (const [t, color] of parts) { g.fillStyle = color; g.fillText(t, x, 33); x += g.measureText(t).width; }
    const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace;
    // constant size on screen: with sizeAttenuation off a sprite is drawn as if it stood 1 unit from the camera
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: true, depthWrite: false, sizeAttenuation: false }));
    const unit = 2 * Math.tan(THREE.MathUtils.degToRad(host.camera.fov) / 2) / Math.max(1, window.innerHeight);   // 1 px
    sp.scale.set(208 * unit, 26 * unit, 1);
    sp.center.set(0.5, 0);
    sp.renderOrder = 7;
    return sp;
  }
  function updateMarkers() {
    const ov = cur();
    const ms = ov && ov.undertrained && ov.undertrained.status === 'ok' ? ov.undertrained.markers.filter((m) => isNum(m.x)) : [];
    if (markerObj) { host.embedGroup.remove(markerObj); markerObj.geometry.dispose(); markerObj.material.dispose(); markerObj = null; }
    for (const sp of markerLabels) { host.embedGroup.remove(sp); sp.material.map.dispose(); sp.material.dispose(); }
    markerLabels = [];
    markerData = ms;
    if (!ms.length) return;
    const pos = new Float32Array(ms.length * 3), col = new Float32Array(ms.length * 3);
    const c = new THREE.Color();
    ms.forEach((m, i) => {
      pos[i * 3] = m.x * 14.0; pos[i * 3 + 1] = D.EMBED_Y + m.z * 2.2; pos[i * 3 + 2] = m.y * 14.0;   // same mapping as the base points
      c.setHex(m.k === 'never' ? NEVER_HEX : WEAK_HEX); col[i * 3] = c.r; col[i * 3 + 1] = c.g; col[i * 3 + 2] = c.b;
    });
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    geo.boundingSphere = host.SCENE_SPHERE.clone();
    // a count label over every tight group (the never-trained rows share one point of the base)
    const pts = ms.map((m, i) => [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]]);
    for (const g of groupNearby(pts, 1.5)) {
      if (g.length < 5) continue;
      const never = g.filter((i) => ms[i].k === 'never').length;
      const sp = clusterLabel(never, g.length - never);
      const c = g.reduce((acc, i) => [acc[0] + pts[i][0], acc[1] + pts[i][1], acc[2] + pts[i][2]], [0, 0, 0]).map((v) => v / g.length);
      sp.position.set(c[0], c[1] + 0.9, c[2]);
      host.embedGroup.add(sp);
      markerLabels.push(sp);
    }
    markerObj = new THREE.Points(geo, new THREE.PointsMaterial({ size: MARKER_PX * host.renderer.getPixelRatio(), sizeAttenuation: false, map: ringTex, alphaTest: 0.05, vertexColors: true, transparent: true, opacity: 0.95, depthWrite: false, depthTest: true }));
    markerObj.frustumCulled = false;
    markerObj.renderOrder = 6;
    host.embedGroup.add(markerObj);
  }
  const _mv = new THREE.Vector3();
  const toScreen = (v) => (v.z > -1 && v.z < 1 ? [(v.x + 1) / 2 * window.innerWidth, (1 - v.y) / 2 * window.innerHeight] : null);
  host.pick = (raycaster) => {
    if (!markerObj) return null;
    // The rings have a fixed size on screen, so they are picked on screen: the pointer is where the pick ray leaves
    // the camera, and a marker is hit within its ring radius.
    const ptr = toScreen(_mv.copy(raycaster.ray.direction).multiplyScalar(10).add(raycaster.ray.origin).project(host.camera));
    if (!ptr) return null;
    const attr = markerObj.geometry.attributes.position;
    const scr = markerData.map((_, i) => toScreen(_mv.fromBufferAttribute(attr, i).project(host.camera)));
    const hit = nearestWithin(scr, ptr[0], ptr[1], MARKER_PX / 2 + 2);
    if (hit < 0) return null;
    // every marker whose ring overlaps the one under the pointer belongs to the same tooltip
    const group = markerData.filter((_, i) => scr[i] && Math.hypot(scr[i][0] - scr[hit][0], scr[i][1] - scr[hit][1]) <= 12);
    const tt = group.length > 1 ? clusterTooltip(group) : undertrainedTooltip(markerData[hit]);
    return { type: 'OVERLAY', title: tt.title, html: tt.html, tag: 'meas' };
  };
  const key = document.getElementById('embed-key');
  if (key) key.insertAdjacentHTML('beforeend', `<span title="Zero count in the shard token histogram"><i class="gk ring" style="border-color:#ff3b6b"></i>never-trained</span><span title="Seen in training, but its embedding sits with the never-trained rows"><i class="gk ring" style="border-color:#ffb02e"></i>weakly trained</span>`);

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
    const prec = ov && ov.precision && ov.precision.status === 'ok' ? ov.precision.regime.toUpperCase() : '—';
    const lr = ov && ov.lr && ov.lr.status === 'ok' ? `lr × ${fmtSig(ov.lr.lr_mult, 3)}` : 'LR not logged';
    grid.insertAdjacentHTML('beforeend',
      `<div class="kv-card ov-card" data-tab="tokens" style="cursor:pointer" title="${esc(s.has ? 'Token ids flagged by the under-trained scan on this snapshot (click for the list)' : s.reason)}"><div class="k">Under-trained tokens</div>`
      + `<div class="v" style="color:#ff5c7a">${s.has ? s.never : '—'}</div><div class="s">${s.has ? `never-trained · ${s.weak} weak` : 'not recorded'}</div></div>`
      + `<div class="kv-card ov-card" data-tab="schedule" style="cursor:pointer" title="Precision regime (structural) and recorded learning-rate multiplier of this snapshot (click for the schedule)"><div class="k">Precision · LR</div>`
      + `<div class="v ${prec === 'FP8' ? 'ov-fp8' : 'ov-bf16'}">${prec}</div><div class="s">${esc(lr)}</div></div>`);
    grid.querySelectorAll('.ov-card').forEach((n) => { n.onclick = () => setOpen(true, n.dataset.tab); });
  }
  if (inspBody) new MutationObserver(() => { if (!inspBody.querySelector('.ov-card')) injectAnatomy(); }).observe(inspBody, { childList: true });

  // ---- optimizer step-size lens ------------------------------------------
  const half = window.__orreryMapTest;
  const halfTable = half.makeHalfTable();
  const ovAttr = host.neuronGeo.attributes.aOverlay;
  const optHeads = { q: null, kv: null, range: [-0.5, 0.5] };
  const _rgb = [0, 0, 0];
  host.headColor = (kind, layer, h, rgb) => {
    const src = kind === 'Q' ? optHeads.q : optHeads.kv;
    const v = src ? src[layer * (kind === 'Q' ? D.NUM_Q : D.NUM_KV) + h] : -1;
    if (!(v > 0)) { rgb[0] = 0.30; rgb[1] = 0.33; rgb[2] = 0.42; return; }
    host.samplePalette(host.PALETTES.optstep, optLensT(v, optHeads.range), _rgb);
    rgb[0] = _rgb[0]; rgb[1] = _rgb[1]; rgb[2] = _rgb[2];
  };
  async function bindOptimizer() {
    const id = ui.snapId;
    if (ui.optBound === id) return;
    const ov = cur();
    if (!ov) return;
    ui.optBound = id;
    const opt = ov.optimizer;
    optHeads.q = null; optHeads.kv = null;
    let ok = false;
    if (opt && opt.status === 'ok' && opt.neuron_field && opt.neuron_field.available) {
      try {
        const res = await fetch(`/api/overlays/opt/${encodeURIComponent(id)}.opt.f16`);
        if (res.ok) {
          const u16 = new Uint16Array(await res.arrayBuffer());
          if (u16.length === ovAttr.array.length * 2 && ui.snapId === id) {
            const pairs = new Float32Array(u16.length);
            half.decodeHalfInto(u16, pairs, halfTable);
            combineOptChannels(pairs, ovAttr.array);
            const range = optLensRange(opt.neuron_field.stats);
            host.neuronUniforms.uOvMin.value = range[0]; host.neuronUniforms.uOvMax.value = range[1];
            optHeads.range = range;
            optHeads.q = new Float32Array(D.NUM_LAYERS * D.NUM_Q).fill(-1);
            optHeads.kv = new Float32Array(D.NUM_LAYERS * D.NUM_KV).fill(-1);
            for (const l of opt.layers || []) {
              (l.q_mult || []).forEach((v, h) => { optHeads.q[l.layer * D.NUM_Q + h] = isNum(v) ? v : -1; });
              (l.k_mult || []).forEach((v, h) => { const vv = (l.v_mult || [])[h]; optHeads.kv[l.layer * D.NUM_KV + h] = isNum(v) && isNum(vv) ? Math.sqrt(v * vv) : -1; });
            }
            ok = true;
          }
        }
      } catch (e) { ok = false; }
    }
    if (ui.snapId !== id) return;
    if (!ok) ovAttr.array.fill(-1);
    ovAttr.needsUpdate = true;
    if (host.state.lens === ui.lensIndex) { host.updateLensLegend(); host.redraw(); }
  }
  const optReady = () => { const ov = cur(); return !!(ov && ov.optimizer && ov.optimizer.status === 'ok' && ov.optimizer.neuron_field && ov.optimizer.neuron_field.available && ui.optBound === ui.snapId); };
  ui.lensIndex = host.LENSES.length;
  host.LENSES.push({
    name: 'Optimizer step', pal: 'optstep', unit: 'NorMuon step × · 1× centred',
    desc: () => {
      const ov = cur();
      if (!ov) return 'Loading this snapshot\'s overlay…';
      if (!optReady()) return `<b>No optimizer state for this snapshot.</b> ${esc((ov.optimizer && ov.optimizer.reason) || '')} Neurons and heads are drawn grey.`;
      return '<b>Neurons</b>: NorMuon relative step multiplier, √(gate row × up row), from the stored per-row second moment <code>normuon_v</code>; 1× = the matrix average (centre of the scale), blue = smaller steps, orange = larger; the ends are the 5th and 95th percentile, each side scaled on its own. <b>Heads</b>: mean multiplier of the head\'s rows in <code>qkv_proj</code> (Q rows, or √(K×V)). Measured from the training state, not from the weights.';
    },
    ticks: () => {
      if (!optReady()) return [[0.5, 'no optimizer state']];
      const range = [host.neuronUniforms.uOvMin.value, host.neuronUniforms.uOvMax.value];
      return [0, 0.25, 0.5, 0.75, 1].map((t) => [t, `${optLensValue(t, range).toFixed(2)}×`]);
    },
  });
  const lensGrid = document.querySelector('.lens-grid');
  if (lensGrid) {
    const b = document.createElement('button');
    b.className = 'lens-btn'; b.dataset.lens = String(ui.lensIndex); b.setAttribute('aria-pressed', 'false');
    b.style.gridColumn = 'span 2';
    b.innerHTML = '<span class="lt">Optimizer step size</span><span class="ls">NorMuon per-neuron second moment</span>';
    b.onclick = () => { host.setLens(ui.lensIndex); bindOptimizer(); };
    lensGrid.appendChild(b);
  }

  // ---- RoPE spectrum band ------------------------------------------------
  function installRopeBand(rope) {
    const turns = new Float32Array(64);
    const n = Math.min(64, rope.turns_in_window.length);
    for (let i = 0; i < n; i++) turns[i] = rope.turns_in_window[i];
    const fx = (v) => Number(v).toFixed(4);
    const old = host.ropeMesh.material;
    host.ropeMesh.material = new THREE.ShaderMaterial({
      uniforms: { uFogD: host.shared.uFogD, uTurns: { value: turns }, uPairs: { value: n } },
      transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
      vertexShader: old.vertexShader,
      fragmentShader: /* glsl */ `
        uniform float uTurns[64];   // whole turns of RoPE pair i across the training window (from config, not learned)
        uniform float uPairs;
        varying vec2 vLocal;
        varying vec2 vQK;
        varying float vK;
        void main() {
          float r = length(vLocal);
          float u = clamp((r - ${fx(D.BAND_R0)}) / ${fx(D.BAND_R1 - D.BAND_R0)}, 0.0, 1.0);
          float ringPos = clamp(u, 0.0, 0.9999) * uPairs;
          int ring = int(floor(ringPos));
          float fu = fract(ringPos);
          float turns = uTurns[ring];
          float frac01 = fract(atan(vLocal.y, vLocal.x) / 6.2831853 + 1.0);
          // angular size of a pixel, without the atan seam
          float da = (abs(dFdx(vLocal.x)) + abs(dFdy(vLocal.x)) + abs(dFdx(vLocal.y)) + abs(dFdy(vLocal.y))) / max(r, 1e-3) / 6.2831853;
          float lit;
          if (turns >= 1.0) {
            float nDash = floor(turns + 0.5);
            float dash = step(0.5, fract(frac01 * nDash));
            lit = mix(dash, 0.5, clamp(da * nDash * 1.5, 0.0, 1.0));      // too fine to resolve: its mean
          } else {
            lit = step(frac01, turns);                                      // one arc = the fraction of a turn
          }
          float dr = fwidth(ringPos);
          float gap = mix(smoothstep(0.0, 0.22, fu) * smoothstep(1.0, 0.78, fu), 0.62, clamp(dr * 1.2, 0.0, 1.0));
          vec3 colK = vec3(1.00, 0.78, 0.42);
          vec3 colQ = vec3(0.31, 0.85, 1.00);
          vec3 col = mix(colK, colQ, u) * lit * gap * 0.55;
          float eIn = smoothstep(0.05, 0.0, u);
          float eOut = smoothstep(0.95, 1.0, u);
          col += colK * eIn * vQK.y * 0.85 + colQ * eOut * vQK.x * 0.85;
          gl_FragColor = vec4(col * vK, 1.0);
        }
      `,
    });
    old.dispose();
    const note = document.querySelector('#chk-rope');
    const row = note && note.closest('.toggle-row');
    const tg = row && row.querySelector('.tg-note');
    if (tg) tg.textContent = 'edges measured · rings config';
  }
  host.bandTooltip = (pk, lay, x, y) => {
    const rope = ui.run && ui.run.rope;
    if (!rope || rope.status !== 'ok') return false;
    const i = ropeRingIndex(pk.radius, D.BAND_R0, D.BAND_R1, rope.pairs);
    const mask = ui.run.mask;
    const pair = i >= 0
      ? `<b>pair ${i}</b> of ${rope.pairs}: ${fmtSig(rope.inv_freq[i])} rad/token · wavelength <b>${fmtSig(rope.wavelength_tokens[i], 4)}</b> tokens · ${fmtSig(rope.turns_in_window[i], 3)} turns across ${rope.window_tokens.toLocaleString('en-US')} tokens`
      : `${rope.pairs} rings, one per RoPE pair`;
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
      if (ui.open && ui.tab === 'schedule') renderPanel();
    } catch (e) { /* the page works without overlays */ }
  }
  async function loadSnapshot(id) {
    if (ui.cache.has(id) || ui.pending.has(id)) return;
    ui.pending.add(id);
    try {
      const res = await fetch(`/api/overlays/snapshot/${encodeURIComponent(id)}`);
      if (res.ok) ui.cache.set(id, await res.json());
    } catch (e) { /* retried on the next tick */ }
    ui.pending.delete(id);
    if (ui.snapId === id) onSnapshotData();
  }
  function onSnapshotData() {
    updateMarkers();
    injectAnatomy();
    ui.optBound = '';
    if (host.state.lens === ui.lensIndex) bindOptimizer(); else { ovAttr.array.fill(-1); ovAttr.needsUpdate = true; }
    renderPanel();
  }
  let lastLive = -1;
  setInterval(() => {
    const snap = host.curSnap();
    const id = snap ? snap.id : '';
    if (id !== ui.snapId) {
      ui.snapId = id;
      if (id && !ui.cache.has(id)) loadSnapshot(id);
      onSnapshotData();
    } else if (id && !ui.cache.has(id)) {
      loadSnapshot(id);
    }
    if (host.state.lens === ui.lensIndex && ui.optBound !== ui.snapId) bindOptimizer();
    if (markerLabels.length) {
      host.camera.getWorldDirection(_mv);
      const show = !host.state.selected && Math.abs(_mv.y) <= 0.8;
      for (const sp of markerLabels) sp.visible = show;
    }
    const lt = host.liveTokens();
    if (ui.open && ui.tab === 'schedule' && Math.abs(lt - lastLive) > 2e6) { lastLive = lt; renderPanel(); }
  }, 250);
  setInterval(loadRun, 60000);
  loadRun();
  window.addEventListener('resize', () => renderPanel());
  window.addEventListener('keydown', (e) => {
    if (e.key !== 't' && e.key !== 'T') return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const el = e.target;
    if (el && (el.tagName === 'INPUT' || el.tagName === 'SELECT' || el.tagName === 'TEXTAREA' || el.isContentEditable)) return;
    setOpen(!ui.open);
  });

  // Automation (screenshots): unused by the page itself.
  window.__orreryOverlays = {
    open: (tab) => setOpen(true, tab), close: () => setOpen(false), state: ui, current: cur,
    markers: () => markerData, markerScreen: (i) => {
      if (!markerObj || !markerData[i]) return null;
      const p = new THREE.Vector3().fromBufferAttribute(markerObj.geometry.attributes.position, i).project(host.camera);
      return { x: (p.x + 1) / 2 * window.innerWidth, y: (1 - p.y) / 2 * window.innerHeight };
    },
    optReady,
  };
}

if (typeof window !== 'undefined' && window.__orreryOverlayHost && window.__orreryOverlayHost.THREE) {
  start(window.__orreryOverlayHost);
}
