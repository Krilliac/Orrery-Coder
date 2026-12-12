import { renderLayerProfile } from './layer_profile.mjs';

const node = (tag, cls, text) => {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
};
const count = value => Number.isSafeInteger(value) && value >= 0 ? value.toLocaleString('en-US') : '—';
const decimal = (value, places) => Number.isFinite(value) ? value.toFixed(places) : '—';
const shortTokens = value => Number.isSafeInteger(value) && value > 0 ? (value / 1e9).toFixed(3) + 'B' : '—';
const kinds = { export:'Export', hf_cloud:'Cloud', live_pt:'Local' };

export function tabIndexForKey(key, i, n) {
  if (!Number.isInteger(i) || !Number.isInteger(n) || n <= 0 || i < 0 || i >= n) return null;
  if (key === 'Home') return 0;
  if (key === 'End') return n - 1;
  if (key === 'ArrowLeft') return (i + n - 1) % n;
  if (key === 'ArrowRight') return (i + 1) % n;
  return null;
}

export function checkpointReadout(snap) {
  const step = snap?.step;
  function age(when) {
    if (!Number.isSafeInteger(step) || !Number.isSafeInteger(when) || when < 0 || step < when) return null;
    return step - when;
  }
  const syncAge = age(snap?.sync_step);
  const evalAge = age(snap?.eval_step);
  const evalStep = evalAge === null ? 'Step unknown' : 'Step ' + count(snap.eval_step);
  const bpb = snap?.val_bpb;
  const delta = snap?.global_stats?.neuron_delta_per_100m;
  const hasBase = typeof snap?.delta_baseline_id === 'string' && snap.delta_baseline_id
    && snap.delta_baseline_id !== snap.id && Number.isSafeInteger(snap.delta_tokens) && snap.delta_tokens > 0;
  return {
    label: Object.hasOwn(kinds, snap?.kind) ? kinds[snap.kind] : 'Snapshot',
    tokens: count(snap?.global_tokens),
    sync: syncAge === null ? null : 'Sync at ' + count(snap.sync_step) + ' · ' + count(syncAge) + ' local steps since',
    validation: Number.isFinite(bpb) && bpb >= 0 ? decimal(bpb, 4) + ' BPB' : '—',
    measured: evalAge === 0 ? 'At save step' : evalStep,
    targets: evalAge !== null && Number.isSafeInteger(snap.eval_targets) && snap.eval_targets > 0
      ? count(snap.eval_targets) + ' scored targets' : null,
    rate: hasBase && Number.isFinite(delta) && delta >= 0 ? decimal(delta * 100, 2) + '%' : '—',
    gap: hasBase ? '+' + decimal(snap.delta_tokens / 1e6, 2) + 'M tokens' : 'No measured gap',
  };
}

// Preserve distinct source identities even when a saved state and an inference export share a step.
export function nearbySnapshots(index, id, limit = 10) {
  if (!Array.isArray(index) || !Number.isInteger(limit) || limit < 1) return [];
  const at = index.findIndex(entry => entry?.id === id);
  if (at < 0) return [];
  const start = Math.max(0, Math.min(index.length - limit, at - Math.floor(limit / 2)));
  return index.slice(start, start + limit).map((entry, i) => ({
    index: start + i, current: at === start + i, label: Object.hasOwn(kinds, entry.kind) ? kinds[entry.kind] : 'Other',
    step: count(entry.step), tokens: shortTokens(entry.global_tokens),
    bpb: entry.val_bpb >= 0 ? decimal(entry.val_bpb, 4) : '—',
  })).reverse();
}

function tabs(body, name, labels) {
  const bar = node('div', 'nc-tabs');
  bar.setAttribute('role', 'tablist');
  bar.setAttribute('aria-label', name === 'tools' ? 'Scene controls' : 'Checkpoint inspector');
  let selected = 0, panes = [], onShow = null;
  const id = n => 'nc-' + name + '-' + n;
  function select(i, focus = false) {
    if (!panes[i]) return;
    selected = i;
    panes.forEach((p, j) => {
      p.hidden = i !== j;
      buttons[j].tabIndex = i === j ? 0 : -1;
      buttons[j].setAttribute('aria-selected', String(i === j));
    });
    if (focus) buttons[i].focus({preventScroll:true});
    if (onShow) onShow(i);
  }
  const buttons = labels.map((label, i) => {
    const b = node('button', '', label);
    b.id = id(i) + '-tab';
    b.type = 'button';
    b.setAttribute('role', 'tab');
    b.setAttribute('aria-controls', id(i));
    b.addEventListener('click', () => { body.scrollTop = 0; select(i, true); });
    b.addEventListener('keydown', e => {
      if (e.altKey || e.metaKey || e.ctrlKey) return;
      const next = tabIndexForKey(e.key, i, buttons.length);
      if (next === null) return;
      e.preventDefault();
      e.stopPropagation();
      body.scrollTop = 0;
      select(next, true);
    });
    bar.append(b);
    return b;
  });
  body.before(bar);
  return {
    bind(groups, show) {
      const reset = bar.hidden;
      bar.hidden = false;
      panes = groups.map((nodes, i) => {
        const p = node('div', 'nc-page');
        p.id = id(i);
        p.setAttribute('role', 'tabpanel');
        p.setAttribute('aria-labelledby', buttons[i].id);
        p.append(...nodes);
        body.append(p);
        return p;
      });
      onShow = show;
      select(selected);
      if (reset) body.scrollTop = 0;
    },
    hide() { bar.hidden = true; panes = []; onShow = null; },
    select, current: () => selected,
  };
}

function checkpoint(snap, openHistory) {
  const facts = checkpointReadout(snap);
  const section = node('div', 'nc-record');
  const row = node('div', 'nc-row');
  row.append(node('span', '', facts.label + ' · saved tokens'), node('strong', '', facts.tokens));
  section.append(row);
  if (facts.sync) section.append(node('small', '', facts.sync));
  const measures = node('button', 'nc-measures');
  measures.type = 'button';
  measures.title = 'Open training history. ΔW per 100M rescales the mean neuron weight change by the token interval.';
  for (const [label,value,context] of [['Last validation', facts.validation, facts.measured],
    ['ΔW per 100M',facts.rate,facts.gap]]) {
    const stat = node('span');
    stat.append(node('small','',label),node('b','',value),node('small','',context));
    measures.append(stat);
  }
  measures.addEventListener('click', openHistory);
  section.append(measures);
  return section;
}

function history(snap, index, jump) {
  const panel = node('div', 'nc-history');
  const title = node('div','nc-row');
  title.append(node('b','','Nearby snapshots'), node('small','',count(index.length) + ' in timeline'));
  const facts = checkpointReadout(snap);
  panel.append(title);
  const list = node('div','nc-jumps');
  list.append(node('div','nc-head'));
  for (const label of ['Source','Step','Tokens','BPB']) list.firstChild.append(node('span','',label));
  for (const item of nearbySnapshots(index,snap.id)) {
    const b = node('button');
    b.type = 'button';
    b.dataset.entry = item.index;
    if (item.current) b.setAttribute('aria-current', 'true');
    for (const value of [item.label,item.step,item.tokens,item.bpb]) b.append(node('span','',value));
    b.addEventListener('click', () => jump(item.index));
    list.append(b);
  }
  panel.append(list);
  if (facts.targets) panel.append(node('small', '', 'Selected validation · ' + facts.measured + ' · ' + facts.targets));
  panel.append(node('small', '', 'BPB is the recorded validation near each save. Values can repeat. Cloud and local validation use different documents.'));
  return panel;
}

function circuitCounts(info) {
  const box = node('div', 'nc-circuit-summary');
  const known = ['full_table', 'retained_topk'].includes(info.basis);
  const list = Array.isArray(info.list) ? info.list : [];
  const stats = [['Retained',list.length],['Matched',info.matched],['Entered',info.selectionNew],['Left',info.selectionDropped]];
  for (const [i,[name,value]] of stats.entries()) {
    const column = node('span');
    column.append(node('small','',name),node('b','',i && !known ? '—' : count(value)));
    box.append(column);
  }
  return box;
}

export function installDocks() {
  const left = document.querySelector('#left-dock .dock-body');
  const right = document.getElementById('insp-body');
  const tools = tabs(left, 'tools', ['Lenses', 'Anatomy', 'View']);
  const inspector = tabs(right, 'inspect', ['Overview', 'Layers', 'Circuits', 'History']);
  const [lens, anatomy, filters, camera, quality] = left.children;
  tools.bind([[lens, filters], [anatomy], [camera, quality]]);
  const settings = {};
  let previousTool = 0, inPrompt = false;
  new MutationObserver(() => {
    const active = document.body.classList.contains('pm-on');
    if (active === inPrompt) return;
    inPrompt = active;
    if (active) previousTool = tools.current();
    tools.select(active ? 0 : previousTool);
    left.scrollTop = 0;
  }).observe(document.body, {attributes:true, attributeFilter:['class']});
  return {
    selection() { inspector.hide(); },
    layerFocus() {
      const current = document.activeElement;
      if (inspector.current() !== 1 || !right.contains(current)) return null;
      if (current.classList.contains('lp-metric')) return 'metric';
      return current.dataset?.lpLayer ?? null;
    },
    global({snap,index,info,redraw,jump,inspect,layerFocus}) {
      const [cards,value,norm,circuits,val,loss] = right.children;
      const layers = node('div', 'nc-layers');
      const record = checkpoint(snap, () => { right.scrollTop = 0; inspector.select(3, true); });
      const notes = node('small', 'nc-circuit-note',
        'Scores estimate weight composition between layers. Select a connection to inspect its source head.');
      inspector.bind([[record,cards,value,norm], [layers],
        [circuitCounts(info),circuits,notes], [val,loss,history(snap,index, n => {
          inspector.select(3, true);
          jump(n);
        })]], i => {
          if (i === 1 && !layers.childElementCount) renderLayerProfile(layers,snap,inspect,settings);
          redraw(i);
        });
      if (layerFocus !== null && inspector.current() === 1) {
        const rows = [...layers.querySelectorAll('[data-lp-layer]')];
        const target = layerFocus === 'metric' ? layers.querySelector('.lp-metric')
          : rows.find(row => row.dataset.lpLayer === layerFocus);
        if (target) {
          if (layerFocus !== 'metric') rows.forEach(row => { row.tabIndex = row === target ? 0 : -1; });
          target.focus({preventScroll:true});
        }
      }
    },
  };
}


export function activeView(prompt, comparing, training) {
  if (training) return 'training';
  if (prompt) return comparing ? 'compare' : 'prompt';
  return 'explore';
}

export function installModes(closeDialogs) {
  const nav = document.getElementById('nc-modes');
  const explore = document.getElementById('nc-explore');
  const compare = document.getElementById('nc-compare');
  const compact = window.matchMedia('(max-width: 960px)');
  const chooser = node('div', 'nc-switch hud-el');
  chooser.setAttribute('role', 'group');
  chooser.setAttribute('aria-label', 'Side panels');
  const openDock = id => {
    document.body.dataset.openDock = id;
    for (const b of chooser.children) b.setAttribute('aria-expanded', String(b.getAttribute('aria-controls') === id));
    if (id) {
      document.getElementById(id).classList.remove('dock-collapsed');
      // Recalculate chart backing pixels at the now-visible width.
      window.dispatchEvent(new Event('resize'));
    }
  };
  for (const [id, name] of [['left-dock','Scene'], ['right-dock','Inspector']]) {
    const b = node('button','btn',name);
    b.type = 'button';
    b.setAttribute('aria-controls',id);
    b.setAttribute('aria-expanded','false');
    b.addEventListener('click', () => openDock(document.body.dataset.openDock === id ? '' : id));
    // In the single-dock layout, both close controls return to the same chooser.
    const dock = document.getElementById(id);
    dock.querySelector('.dock-head button[aria-label="Collapse panel"]').addEventListener('click', () => {
      if (!compact.matches) return;
      dock.classList.remove('dock-collapsed');
      openDock('');
      b.focus({preventScroll:true});
    });
    chooser.append(b);
  }
  document.getElementById('topbar').after(chooser);
  compact.addEventListener('change', () => openDock(''));
  // A mode is a view of the existing controls. Selecting one never submits a
  // prompt, starts comparison work or changes a checkpoint by itself.
  const mount = () => {
    const prompt = window.__orreryPrompt;
    const signals = window.__orreryOverlays;
    const fold = document.getElementById('pm-cmp');
    const training = document.getElementById('btn-signals');
    const modeButtons = { explore, prompt: document.getElementById('pm-open'), compare, training };
    compare.disabled = !(prompt?.compare?.open && fold);
    if (fold) compare.setAttribute('aria-controls', fold.id);
    const refresh = () => {
      const mode = activeView(document.body.classList.contains('pm-on'), fold?.open,
        training?.getAttribute('aria-expanded') === 'true');
      for (const [name, btn] of Object.entries(modeButtons)) {
        if (!btn) continue;
        if (name === mode) btn.setAttribute('aria-current', 'page');
        else btn.removeAttribute('aria-current');
      }
      compare.setAttribute('aria-expanded', String(mode === 'compare'));
    };
    const watch = new MutationObserver(refresh);
    watch.observe(document.body, { attributes: true, attributeFilter: ['class'] });
    if (training) watch.observe(training, { attributes: true, attributeFilter: ['aria-expanded'] });
    if (fold) fold.addEventListener('toggle', refresh);
    nav.addEventListener('click', e => {
      const tab = e.target.closest('button');
      if (!tab || tab.disabled) return;
      if (compact.matches) openDock('');
      closeDialogs();
      if (tab !== training && signals?.state?.open) signals.close();
      if (tab === training || tab === explore) {
        if (document.body.classList.contains('pm-on')) prompt?.close();
        tab.focus({preventScroll:true});
      } else if (tab === compare) {
        prompt.open();
        prompt.compare.open(true);
      }
    }, true);
    refresh();
  };
  // The two optional panels are ES modules that finish before DOMContentLoaded.
  if (document.readyState === 'complete') mount();
  else window.addEventListener('DOMContentLoaded', mount, {once:true});
}
