import assert from 'node:assert/strict';
import test from 'node:test';
import { headCells } from '../../../orrery-zero/ops/neural_map/anatomy_explorer.mjs';

function sample() {
  return {
    id: 'current', delta_baseline_id: 'before',
    arch: {model: 'zero-core-1b-gqa', params: 968973331, num_layers: 20, hidden_size: 2048,
      intermediate_size: 5632, num_q_heads: 16, num_kv_heads: 4, head_dim: 128, vocab_size: 32768,
      attn_value_residual: true},
    layers: Array.from({length: 20}, (_, layer) => ({
      layer,
      q_heads: Array.from({length: 16}, (_, h) => ({h, rk: h + 1, qn: layer, qd: 0.5, on: 3, od: 0.25})),
      kv_heads: Array.from({length: 4}, (_, kv) => ({kv, krk: 20, vrk: 70, kn: 2, vn: 4, kd: 0.15, vd: 0.33})),
    })),
  };
}
test('Projection map uses tower order and distinct Q/K/V statistics', () => {
  const cells = headCells(sample());
  assert.equal(cells.length, 480);
  assert.deepEqual(cells[15], {layer:19, kind:'Q', head:15, kv:3, rank:16, norm:19, delta:0.5, outNorm:3, outDelta:0.25});
  assert.deepEqual([cells[16].kind, cells[16].rank, cells[16].delta], ['K',20,0.15]);
  assert.deepEqual([cells[479].layer, cells[479].kind, cells[479].norm, cells[479].delta], [0,'V',4,0.33]);
});
test('Missing or self-referential baselines cannot turn placeholder zeroes into a measured delta', () => {
  for (const id of [null, undefined, '', 'current']) {
    const s = sample();
    s.delta_baseline_id = id;
    assert.ok(headCells(s).every(c => c.delta === null && c.outDelta === null));
  }
});
test('Unsupported structure and missing or invalid ranks never produce a fabricated cell', () => {
  const s = sample();
  s.layers[19].q_heads[0].rk = 130;
  s.layers[19].q_heads[1].rk = NaN;
  s.layers[19].q_heads[2].qd = Infinity;
  const cells = headCells(s);
  assert.deepEqual([cells[0].rank, cells[1].rank, cells[2].delta], [null,null,null]);
  s.layers[18].kv_heads.pop();
  assert.equal(headCells(s), null);
  assert.equal(headCells(null), null);
});
