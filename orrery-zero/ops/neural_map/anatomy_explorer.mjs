// Read-only projections of the selected snapshot. No additional weight or network reads.
import { parameterCensus, cacheBudget } from './model_census.mjs';

const count = new Intl.NumberFormat('en-US');
const fmt = (x, digits = 2) => Number.isFinite(x) ? x.toFixed(digits) : '—';
const percent = x => Number.isFinite(x) ? fmt(100 * x) + '%' : '—';
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
};
function button(text, run) {
  const b = el('button', 'btn', text);
  b.type = 'button';
  b.addEventListener('click', run);
  return b;
}

// Q has four times the head count of either K or V. Zero deltas stored by the
// extractor before the first baseline are placeholders, not measurements.
export function headCells(snap) {
  const a = snap?.arch;
  if (!parameterCensus(a) || !Array.isArray(snap.layers) || snap.layers.length !== a.num_layers) return null;
  const cells = [];
  const scalar = x => Number.isFinite(x) && x >= 0 ? x : null;
  const baseline = typeof snap.delta_baseline_id === 'string' && snap.delta_baseline_id.length > 0
    && snap.delta_baseline_id !== snap.id;
  for (let layer = a.num_layers - 1; layer >= 0; --layer) {
    const row = snap.layers[layer];
    if (!row || row.layer !== layer) return null;
    for (const kind of ['Q', 'K', 'V']) {
      const isQ = kind === 'Q';
      const heads = isQ ? row.q_heads : row.kv_heads;
      const n = isQ ? a.num_q_heads : a.num_kv_heads;
      if (!Array.isArray(heads) || heads.length !== n) return null;
      for (let h = 0; h < n; ++h) {
        const x = heads[h];
        if (!x || (isQ ? x.h : x.kv) !== h) return null;
        const prefix = kind.toLowerCase();
        const rank = scalar(x[isQ ? 'rk' : prefix + 'rk']);
        cells.push({
          kind, layer, head: h, kv: isQ ? Math.floor(h / (a.num_q_heads / a.num_kv_heads)) : h,
          rank: rank !== null && rank <= a.head_dim ? rank : null,
          norm: scalar(x[prefix + 'n']), delta: baseline ? scalar(x[prefix + 'd']) : null,
          outNorm: isQ ? scalar(x.on) : null, outDelta: isQ && baseline ? scalar(x.od) : null,
        });
      }
    }
  }
  return cells;
}

function parameters(root, census) {
  root.append(el('h3', '', count.format(census.total) + ' unique parameters'),
    el('p', '', 'Derived from the snapshot architecture. The input embedding doubles as the output projection. Both uses share one set of weights.'));
  const strip = el('div', 'ax-strip');
  const key = el('div', 'ax-groups');
  strip.setAttribute('aria-hidden', 'true');
  for (const group of census.groups) {
    const f = group.parameters / census.total;
    const band = el('i', 'ax-' + group.key);
    band.style.width = (100 * f) + '%';
    strip.append(band);
    const label = el('span', 'ax-' + group.key);
    label.append(el('b', '', group.label), el('span', '', count.format(group.parameters)),
      el('small', '', f < 0.0001 ? '<0.01%' : percent(f)));
    key.append(label);
  }
  const wrap = el('div', 'ax-scroll');
  const table = el('table');
  table.setAttribute('aria-label', 'Logical tensor inventory');
  const top = table.createTHead().insertRow();
  for (const label of ['Tensor', 'Shape', 'Copies', 'Parameters']) top.append(el('th', '', label));
  const body = table.createTBody();
  for (const r of census.rows) {
    const tr = body.insertRow();
    const title = el('th', 'ax-' + r.group, r.label);
    title.scope = 'row';
    tr.append(title);
    for (const value of [r.shape.map(n => count.format(n)).join(' × ') || 'Scalar', r.copies, count.format(r.parameters)]) {
      tr.append(el('td', '', value));
    }
  }
  wrap.append(table);
  root.append(strip, key, wrap, el('p', '', 'Matrix dimensions are output × input. Fused matrices are shown as logical projections. The 19 value-mixing coefficients begin at L1, since L0 supplies the reference values.'));
}

function cache(root, arch) {
  const amount = el('output');
  const range = el('input');
  range.type = 'range';
  range.min = 1; range.max = 32768; range.step = 1; range.value = 2048;
  range.id = 'ax-context';
  const label = el('label', '', 'Cached sequence length');
  label.htmlFor = range.id;
  amount.setAttribute('for', range.id);
  const header = el('div', 'ax-context-label');
  header.append(label, amount);
  const options = el('div', 'ax-presets');
  const chart = el('div', 'ax-cache-chart');
  const readout = el('div', 'ax-cost');
  const note = el('p', 'ax-note');
  function refresh() {
    const t = range.valueAsNumber;
    const bill = cacheBudget(arch, t);
    if (!bill) return;
    amount.value = count.format(t) + ' tokens';
    range.setAttribute('aria-valuetext', amount.value);
    const size = bytes => bytes < 1048576 ? fmt(bytes / 1024, 1) + ' KiB' : fmt(bytes / 1048576, 2) + ' MiB';
    readout.textContent = size(bill.bytes) + ' for keys and values';
    chart.replaceChildren();
    for (const [name, bytes] of [['Orrery · 4 KV heads', bill.bytes], ['Hypothetical · 16 KV heads', bill.mhaBytes]]) {
      const line = el('div', 'ax-context-label');
      line.append(el('span', '', name), el('b', '', size(bytes)));
      const bar = el('div', 'ax-cost-bar');
      bar.style.width = 100 * bytes / bill.mhaBytes + '%';
      chart.append(line, bar);
    }
    note.textContent = (t > 2048 ? 'Beyond the trained window. This is an extrapolation only. ' : 'Within the 2,048-token training window. ')
      + 'Grouped-query attention stores one quarter of the KV data required by a 16-KV-head model at this width.';
    for (const b of options.children) b.setAttribute('aria-pressed', String(Number(b.value) === t));
  }
  for (const t of [512, 2048, 4096, 8192, 32768]) {
    const b = button(count.format(t), () => { range.value = t; refresh(); });
    b.value = t;
    options.append(b);
  }
  range.addEventListener('input', refresh);
  root.append(el('h3', '', 'KV cache by context length'),
    el('p', '', 'Theoretical storage for one sequence in BF16. Each new token adds 20 layers × 2 tensors × 4 KV heads × 128 values × 2 bytes = 40 KiB.'),
    header, range, options, readout, chart, note,
    el('p', '', 'This estimate excludes model weights, temporary activations, allocator overhead and implementation-specific buffers. It gives no evidence of accuracy at longer contexts.'));
  refresh();
}

function mapView(root, snap, inspect, choice) {
  const cells = headCells(snap);
  if (!cells) {
    root.append(el('p', '', 'This snapshot has no complete projection measurements.'));
    return;
  }
  const heading = el('div', 'ax-context-label');
  const menu = el('select');
  menu.setAttribute('aria-label', 'Head map quantity');
  for (const [value, text] of [['rank', 'Effective rank'], ['norm', 'Weight norm'], ['delta', 'Relative change']]) {
    const opt = el('option', '', text);
    opt.value = value;
    menu.append(opt);
  }
  menu.value = choice.metric;
  heading.append(el('h3', '', 'Head map'), menu);
  const summary = el('p');
  const scale = el('div', 'ax-scale');
  const frame = el('div', 'ax-scroll');
  const grid = el('div', 'ax-grid');
  frame.append(grid);
  const title = el('strong');
  const readout = el('div', 'ax-stats');
  const group = el('p');
  const jump = button('Inspect in tower', () => {
    const c = cells[choice.index];
    inspect({ layer: c.layer, head: c.head, kind: c.kind === 'Q' ? 'Q' : 'KV' });
  });
  const detail = el('div', 'ax-detail');
  const header = el('div', 'ax-context-label');
  header.append(title, jump);
  detail.append(header, readout, group);
  root.append(heading, summary, scale, frame, detail);
  const columns = snap.arch.num_q_heads + 2 * snap.arch.num_kv_heads;
  grid.style.setProperty('--ax-columns', columns);
  const buttons = [];
  const label = c => 'L' + c.layer + ' · ' + c.kind + c.head;
  function focus(i, move) {
    if (i < 0 || i >= cells.length) return;
    if (buttons[choice.index]) {
      buttons[choice.index].tabIndex = -1;
      buttons[choice.index].setAttribute('aria-pressed', 'false');
    }
    choice.index = i;
    const c = cells[i];
    buttons[i].tabIndex = 0;
    buttons[i].setAttribute('aria-pressed', 'true');
    title.textContent = label(c);
    const fields = [['Rank', fmt(c.rank)], ['‖W‖', fmt(c.norm)], ['ΔW', percent(c.delta)]];
    if (c.kind === 'Q') fields.push(['‖Wₒ‖', fmt(c.outNorm)], ['ΔWₒ', percent(c.outDelta)]);
    readout.replaceChildren(...fields.map(([name, value]) => {
      const span = el('span', '', name + ' ');
      span.append(el('b', '', value));
      return span;
    }));
    group.textContent = 'Q' + c.kv * 4 + '–Q' + (c.kv * 4 + 3) + ' share K' + c.kv + ' and V' + c.kv + '. Use the arrow keys to explore.';
    if (move) buttons[i].focus();
  }
  grid.append(el('span', '', ''));
  for (const c of cells.slice(0, columns)) grid.append(el('span', 'ax-kind-' + c.kind, c.kind + c.head));
  for (const [i, c] of cells.entries()) {
    if (!(i % columns)) grid.append(el('span', 'ax-layer', 'L' + c.layer));
    const b = button('', () => focus(i, false));
    b.className = 'ax-cell ax-kind-' + c.kind;
    b.tabIndex = -1;
    b.setAttribute('aria-pressed', 'false');
    b.addEventListener('keydown', e => {
      const next = { ArrowLeft: i - 1, ArrowRight: i + 1, ArrowUp: i - columns,
        ArrowDown: i + columns, Home: i - i % columns, End: i + columns - 1 - i % columns }[e.key];
      if (next !== undefined) { e.preventDefault(); e.stopPropagation(); focus(next, true); }
    });
    buttons.push(b);
    grid.append(b);
  }
  function paint() {
    const key = choice.metric = menu.value;
    const desc = key === 'rank' ? 'Effective rank uses the participation ratio of the projection singular values squared. The maximum is 128.'
      : key === 'norm' ? 'Frobenius norm of each projection. The scale spans this snapshot.'
        : cells.some(c => c.delta !== null) ? 'Relative Frobenius change against ' + (snap.delta_baseline_label || snap.delta_baseline_id) + '.'
          : 'No measured baseline for this snapshot. A dash indicates missing data.';
    summary.textContent = desc + ' Each row contains 16 query, four key and four value projections.';
    const max = key === 'rank' ? 128 : Math.max(0, ...cells.map(c => c[key] ?? 0));
    const format = v => key === 'delta' ? percent(v) : fmt(v);
    const measurable = cells.some(c => c[key] !== null);
    scale.replaceChildren(el('span', '', measurable ? '0' : '—'), el('i'), el('span', '', measurable ? format(max) : '—'));
    for (const [i,c] of cells.entries()) {
      const b = buttons[i], v = c[key], f = max ? (v ?? 0) / max : 0;
      b.title = label(c) + ' · ' + menu.selectedOptions[0].text + ' ' + format(v);
      b.setAttribute('aria-label', b.title);
      b.textContent = v === null ? '–' : '';
      b.style.backgroundColor = v === null ? 'transparent' : 'hsl(' + (238 - 54 * f) + ' 77% ' + (19 + 54 * f) + '%)';
    }
  }
  menu.addEventListener('change', paint);
  paint();
  focus(choice.index, false);
}

export function attachAnatomy(dialog, getSnapshot, inspect) {
  const legend = dialog.querySelector('#arch-body');
  const nav = el('div', 'ax-nav');
  nav.setAttribute('role', 'group');
  nav.setAttribute('aria-label', 'Architecture views');
  const root = el('div', 'ax-panel');
  root.tabIndex = 0;
  root.setAttribute('role', 'region');
  root.setAttribute('aria-label', 'Architecture measurements');
  const choice = { index: 0, metric: 'rank' };
  let view = 'Scene key', rendered;
  function update(force = false) {
    if (!dialog.classList.contains('open')) return;
    const snap = getSnapshot();
    if (!force && (rendered === snap || view === 'Scene key')) return;
    if (!force && view !== 'Head map' && snap?.arch?.model === rendered?.arch?.model
        && snap?.arch?.params === rendered?.arch?.params
        && Boolean(parameterCensus(snap?.arch)) === Boolean(parameterCensus(rendered?.arch))) {
      rendered = snap;
      return;
    }
    const active = document.activeElement;
    const wasCell = active?.classList.contains('ax-cell');
    const wasMenu = root.contains(active) && active.tagName === 'SELECT';
    const y = root.scrollTop;
    const x = root.querySelector('.ax-scroll')?.scrollLeft || 0;
    rendered = snap;
    root.replaceChildren();
    if (view === 'Scene key') return;
    const census = parameterCensus(snap?.arch);
    if (!census) root.append(el('p', '', 'A verified Orrery 1B architecture is unavailable at this position.'));
    else if (view === 'Parameters') parameters(root, census);
    else if (view === 'KV cache') cache(root, snap.arch);
    else {
      root.append(el('div', 'ax-source', 'Nearest saved checkpoint · ' + snap.label + ' · measured weights'));
      mapView(root, snap, inspect, choice);
    }
    if (!force) {
      if (wasCell || wasMenu) (root.querySelector(wasCell ? '.ax-cell[tabindex="0"]' : 'select') || root).focus({preventScroll:true});
      root.scrollTop = y;
      const wrap = root.querySelector('.ax-scroll');
      if (wrap) wrap.scrollLeft = x;
    } else root.scrollTop = 0;
  }
  for (const name of ['Scene key', 'Head map', 'Parameters', 'KV cache']) {
    const b = button(name, () => {
      view = name;
      for (const option of nav.children) option.setAttribute('aria-pressed', String(option === b));
      legend.hidden = view !== 'Scene key';
      root.hidden = !legend.hidden;
      update(true);
    });
    b.setAttribute('aria-pressed', String(name === view));
    nav.append(b);
  }
  root.hidden = true;
  dialog.insertBefore(nav, legend);
  dialog.append(root);
  return () => update();
}
