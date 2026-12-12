import { parameterCensus } from './model_census.mjs';

// The snapshot holds projection statistics. These values describe weights,
// not activations or the causal importance of a layer for a particular prompt.
const METRICS = Object.freeze({
  rank: { label: 'Query rank', unit: 'rank / 128', digits: 2,
    note: 'Mean participation ratio of the 16 query projections. Higher rank means the squared singular values are distributed across more directions.' },
  energy: { label: 'MLP energy', unit: 'weight norm', digits: 3,
    note: 'Mean across 5,632 units of the geometric mean of gate, up and down weight norms. This measures stored weights.' },
  delta: { label: 'Weight change', unit: 'relative change', digits: 2,
    note: 'Mean of the relative gate and down weight changes against the recorded baseline. Equal token intervals are needed to compare rates across checkpoints.' },
  alignment: { label: 'Gate / up alignment', unit: 'cosine', digits: 4,
    note: 'Mean cosine between the gate and up weight vectors of each unit. The signed scale runs from −1 to +1.' },
  value: { label: 'Value residual', unit: '1 − λ', digits: 3,
    note: 'The coefficient of layer 0 values in each later attention layer. A value above 1 accompanies a negative coefficient on that layer’s own values.' },
});
const finite = x => typeof x === 'number' && Number.isFinite(x);
const nonnegative = x => finite(x) && x >= 0 ? x : null;

function rankOf(layer, n, width) {
  if (!Array.isArray(layer.q_heads) || layer.q_heads.length !== n) return null;
  const ranks = layer.q_heads.map((q, i) => q?.h === i && finite(q.rk) && q.rk >= 0 && q.rk <= width ? q.rk : null);
  return ranks.every(x => x !== null) ? ranks.reduce((a, b) => a + b, 0) / n : null;
}

export function layerProfile(snap, metric = 'rank') {
  if (!Object.hasOwn(METRICS, metric)) metric = 'rank';
  const spec = METRICS[metric];
  const a = snap?.arch;
  if (!parameterCensus(a) || !Array.isArray(snap.layers) || snap.layers.length !== a.num_layers) {
    return { metric, ...spec, status: 'unavailable', rows: [], measured: 0,
      note: 'A complete Orrery 1B layer structure is unavailable at this position.' };
  }
  const baseline = typeof snap.delta_baseline_id === 'string' && snap.delta_baseline_id.trim().length > 0
    && snap.delta_baseline_id !== snap.id;
  const rows = [];
  for (let l = a.num_layers - 1; l >= 0; --l) {
    const row = snap.layers[l];
    if (!row || row.layer !== l) return { metric, ...spec, status: 'unavailable', rows: [], measured: 0,
      note: 'Layer identifiers do not match the architecture.' };
    let value = null;
    if (metric === 'rank') value = rankOf(row, a.num_q_heads, a.head_dim);
    else if (metric === 'energy') value = nonnegative(row.mlp?.mean_energy);
    else if (metric === 'delta') value = baseline ? nonnegative(row.mlp?.mean_delta) : null;
    else if (metric === 'alignment') value = finite(row.mlp?.mean_cos) && Math.abs(row.mlp.mean_cos) <= 1 ? row.mlp.mean_cos : null;
    else if (l > 0) value = finite(row.value_resid_gain) ? row.value_resid_gain : null;
    rows.push({ layer: l, value, source: metric === 'value' && l === 0 });
  }
  const measured = rows.filter(r => r.value !== null);
  const values = measured.map(r => r.value);
  let lower = 0, upper = 1;
  if (metric === 'rank') upper = a.head_dim;
  else if (metric === 'alignment') lower = -1;
  else if (metric === 'value') {
    lower = Math.min(0, ...values);
    upper = Math.max(1, ...values);
  } else upper = Math.max(0, ...values);
  const range = upper - lower;
  const scaled = rows.map(r => {
    const zero = range > 0 ? -lower / range : 0;
    const fraction = r.value === null || range === 0 ? zero : (r.value - lower) / range;
    return { ...r, zero, start: Math.min(zero, fraction), size: Math.abs(fraction - zero) };
  });
  const expected = a.num_layers - (metric === 'value' ? 1 : 0);
  const min = measured.length ? Math.min(...values) : null;
  const max = measured.length ? Math.max(...values) : null;
  const extrema = value => measured.filter(r => r.value === value).map(r => r.layer);
  return { metric, ...spec, rows: scaled, status: measured.length === expected ? 'ok' : measured.length ? 'partial' : 'unavailable',
    measured: measured.length, expected, lower, upper, min, max, minimumLayers: extrema(min), maximumLayers: extrema(max),
    baseline: baseline ? String(snap.delta_baseline_label || snap.delta_baseline_id) : null,
    note: metric === 'delta' && !baseline ? 'No measured weight-change baseline is recorded for this snapshot.' : spec.note };
}

const fmt = (value, model, signed = false) => {
  if (!finite(value)) return '—';
  const number = model.metric === 'delta' ? (value * 100).toFixed(model.digits) + '%' : value.toFixed(model.digits);
  return signed && value > 0 ? '+' + number : number;
};
function node(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

export function renderLayerProfile(container, snap, onSelect, settings = {}) {
  const oldSelect = container.querySelector?.('.lp-metric');
  const restoreSelect = oldSelect && oldSelect === document.activeElement;
  let focusLayer = null;
  if (container.contains(document.activeElement) && document.activeElement?.dataset?.lpLayer != null) {
    focusLayer = Number(document.activeElement.dataset.lpLayer);
  }
  if (!Object.hasOwn(METRICS, settings.metric)) settings.metric = 'rank';
  const m = layerProfile(snap, settings.metric);
  container.classList.add('layer-profile');
  container.replaceChildren();
  const top = node('div', 'lp-heading');
  top.append(node('h3', '', 'Layer profile'));
  const choice = node('select', 'lp-metric');
  choice.setAttribute('aria-label', 'Layer profile measurement');
  for (const [value, spec] of Object.entries(METRICS)) {
    const opt = node('option', '', spec.label);
    opt.value = value;
    choice.append(opt);
  }
  choice.value = m.metric;
  choice.addEventListener('change', () => {
    settings.metric = choice.value;
    renderLayerProfile(container, snap, onSelect, settings);
  });
  top.append(choice);
  container.append(top);
  const snapshot = node('p', 'lp-source', snap?.label ? String(snap.label) : 'No checkpoint selected');
  container.append(snapshot);
  if (!m.rows.length) {
    container.append(node('p', 'lp-note', m.note));
    if (restoreSelect) choice.focus({ preventScroll: true });
    return;
  }
  const summary = node('div', 'lp-summary');
  for (const [label, value, layers] of [['Lowest', m.min, m.minimumLayers], ['Highest', m.max, m.maximumLayers]]) {
    const card = node('div');
    card.append(node('span', 'lp-summary-label', label), node('b', '', fmt(value, m)),
      node('small', '', layers.length ? layers.map(l => 'L' + l).join(' · ') : 'Not recorded'));
    summary.append(card);
  }
  container.append(summary);
  const axis = node('div', 'lp-axis');
  axis.append(node('span', '', fmt(m.lower, m)), node('span', '', m.unit), node('span', '', fmt(m.upper, m)));
  container.append(axis);
  const list = node('div', 'lp-rows');
  list.setAttribute('role', 'group');
  list.setAttribute('aria-label', m.label + ' by layer, output to input');
  const buttons = [];
  const signed = m.metric === 'alignment' || m.metric === 'value';
  const requestedFocus = focusLayer !== null ? focusLayer : settings.layer;
  const initial = Number.isInteger(requestedFocus) && m.rows.some(r => r.layer === requestedFocus) ? requestedFocus : m.rows[0].layer;
  for (const [index, r] of m.rows.entries()) {
    const b = node('button', 'lp-row');
    b.type = 'button';
    b.dataset.lpLayer = r.layer;
    b.tabIndex = r.layer === initial ? 0 : -1;
    b.setAttribute('aria-label', 'Layer ' + r.layer + ', ' + (r.source ? 'reference value source' : m.label + ' ' + fmt(r.value, m, signed)) + '. Inspect layer.');
    b.setAttribute('aria-pressed', String(r.layer === settings.layer));
    const track = node('span', 'lp-track');
    track.setAttribute('aria-hidden', 'true');
    const zero = node('i', 'lp-zero');
    zero.style.left = 100 * r.zero + '%';
    track.append(zero);
    if (r.value !== null) {
      const bar = node('i', 'lp-bar' + (r.value < 0 ? ' lp-negative' : ''));
      bar.style.left = 100 * r.start + '%';
      bar.style.width = 100 * r.size + '%';
      track.append(bar);
    }
    const value = node('span', 'lp-value', r.source ? 'source' : fmt(r.value, m, signed));
    if (r.value === null) value.classList.add('lp-missing');
    b.append(node('span', 'lp-layer', 'L' + r.layer), track, value);
    b.addEventListener('click', () => {
      settings.layer = r.layer;
      for (const other of buttons) {
        other.setAttribute('aria-pressed', String(other === b));
        other.tabIndex = other === b ? 0 : -1;
      }
      if (typeof onSelect === 'function') onSelect(r.layer);
    });
    b.addEventListener('keydown', e => {
      const next = { ArrowDown: index + 1, ArrowUp: index - 1, Home: 0, End: m.rows.length - 1 }[e.key];
      if (next === undefined) return;
      e.preventDefault();
      e.stopPropagation();
      const target = buttons[Math.max(0, Math.min(buttons.length - 1, next))];
      for (const other of buttons) other.tabIndex = other === target ? 0 : -1;
      target.focus();
    });
    buttons.push(b);
    list.append(b);
  }
  container.append(list);
  const detail = m.measured + ' of ' + m.expected + ' layers measured. ' + (m.metric === 'value' ? 'L0 supplies V₀. ' : '')
    + (m.metric === 'delta' && m.baseline ? 'Baseline ' + m.baseline + '. ' : '') + 'Arrow keys move focus. Enter inspects a layer.';
  container.append(node('p', 'lp-foot', detail), node('p', 'lp-note', m.note));
  if (restoreSelect) choice.focus({ preventScroll: true });
  else if (focusLayer !== null) buttons.find(b => Number(b.dataset.lpLayer) === focusLayer)?.focus({ preventScroll: true });
}
