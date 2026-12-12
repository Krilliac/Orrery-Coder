import test from 'node:test';
import assert from 'node:assert/strict';
import { tabIndexForKey, nearbySnapshots, checkpointReadout } from '../../../orrery-zero/ops/neural_map/dock_views.mjs';

test('Arrow keys wrap within a dock, Home and End go to its edges', () => {
  assert.equal(tabIndexForKey('ArrowLeft', 0, 3), 2);
  assert.equal(tabIndexForKey('ArrowRight', 3, 4), 0);
  assert.equal(tabIndexForKey('Home', 1, 4), 0);
  assert.equal(tabIndexForKey('End', 1, 4), 3);
  assert.equal(tabIndexForKey('Enter', 0, 4), null);
  assert.equal(tabIndexForKey('Home', 0, 0), null);
});

test('The snapshot counter, sync, validation and change rates have distinct sources', () => {
  const s = { id:'a', step:30697, sync_step:30681, eval_step:30500, eval_targets:1999919, val_bpb:0.636229,
    global_tokens:7091519488, kind:'live_pt', delta_baseline_id:'b', delta_tokens:62128128,
    global_stats:{ neuron_delta_per_100m:0.2456 } };
  assert.deepEqual(checkpointReadout(s), {
    label:'Local', tokens:'7,091,519,488', sync:'Sync at 30,681 · 16 local steps since',
    measured:'Step 30,500', validation:'0.6362 BPB', targets:'1,999,919 scored targets',
    rate:'24.56%', gap:'+62.13M tokens',
  });
  assert.equal(checkpointReadout({...s, eval_step:30697}).measured, 'At save step');
  assert.equal(checkpointReadout({...s, val_bpb:0}).validation, '0.0000 BPB');
  assert.equal(checkpointReadout({...s, delta_baseline_id:'a'}).rate, '—');
  assert.equal(checkpointReadout({...s, delta_tokens:0}).rate, '—');
});

test('Unknown and future records supply no invented measurements', () => {
  const view = checkpointReadout({ step:4, eval_step:5, sync_step:6, eval_targets:8, val_bpb:NaN });
  assert.equal(view.measured, 'Step unknown');
  assert.equal(view.targets, null);
  assert.equal(view.sync, null);
  assert.equal(view.validation, '—');
  assert.equal(view.tokens, '—');
  assert.equal(view.rate, '—');
});

test('History preserves distinct identities and timeline indices when steps repeat', () => {
  const data = Array.from({length:22}, (_,i) => ({id:'s'+i, step:i, val_bpb:.65, kind:'live_pt', global_tokens:i*1e7}));
  data[9].step = 8;
  data[9].kind = 'export';
  data[9].val_bpb = null;
  const view = nearbySnapshots(data, 's8');
  assert.equal(view.length, 10);
  assert.equal(view.find(r=>r.current).index, 8);
  assert.equal(view.find(r=>r.index===9).label, 'Export');
  assert.equal(view.find(r=>r.index===9).bpb, '—');
  assert.equal(nearbySnapshots(data, 's0').at(-1).index, 0);
  assert.equal(nearbySnapshots(data, 's21')[0].index, 21);
  assert.deepEqual(nearbySnapshots(data, 'other'), []);
  assert.equal(data[0].id, 's0');
});
