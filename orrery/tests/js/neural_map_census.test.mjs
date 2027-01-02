import test from 'node:test';
import assert from 'node:assert/strict';
import { parameterCensus, cacheBudget } from '../../../orrery-zero/ops/neural_map/model_census.mjs';

const arch = Object.freeze({
  model: 'zero-core-1b-gqa', params: 968_973_331, num_layers: 20,
  hidden_size: 2048, intermediate_size: 5632, num_q_heads: 16,
  num_kv_heads: 4, head_dim: 128, vocab_size: 32768,
  attn_value_residual: true, total_mlp_neurons: 112640,
  total_q_heads: 320, total_kv_heads: 80,
});

test('unique parameters match the published 1B architecture exactly', () => {
  const census = parameterCensus(arch);
  assert.equal(census.total, 968_973_331);
  assert.deepEqual(Object.fromEntries(census.groups.map(row => [row.key, row.parameters])), {
    embedding: 67_108_864, attention: 209_715_200, mlp: 692_060_160,
    norm: 89_088, residual: 19,
  });
  assert.equal(census.rows.length, 14);
  assert.equal(census.rows.reduce((n, row) => n + row.parameters, 0), census.total);
  assert.equal(census.groups.reduce((n, row) => n + row.parameters, 0), census.total);
  assert.equal(new Set(census.rows.map(row => row.key)).size, census.rows.length);
});

test('matrices use output-by-input shapes, and tied weights count once', () => {
  const byKey = Object.fromEntries(parameterCensus(arch).rows.map(row => [row.key, row]));
  for (const [key, shape] of Object.entries({
    embedding: [32768, 2048], q: [2048, 2048], k: [512, 2048],
    v: [512, 2048], o: [2048, 2048], gate: [5632, 2048],
    up: [5632, 2048], down: [2048, 5632],
  })) assert.deepEqual(byKey[key].shape, shape, key);
  assert.equal(byKey.embedding.copies, 1);
  for (const key of ['q', 'k', 'v', 'o', 'gate', 'up', 'down']) {
    assert.equal(byKey[key].copies, 20, key);
  }
  assert.equal(byKey.q.parameters, 83_886_080);
  assert.equal(byKey.k.parameters, 20_971_520);
  assert.equal(byKey.gate.parameters, 230_686_720);
});

test('QK norms share head-width gains and layer zero owns no lambda', () => {
  const byKey = Object.fromEntries(parameterCensus(arch).rows.map(row => [row.key, row]));
  for (const key of ['q_norm', 'k_norm']) {
    assert.deepEqual(byKey[key].shape, [128]);
    assert.equal(byKey[key].copies, 20);
    assert.equal(byKey[key].parameters, 2560);
  }
  assert.equal(byKey.attn_norm.parameters, 40960);
  assert.equal(byKey.ffn_norm.parameters, 40960);
  assert.equal(byKey.final_norm.parameters, 2048);
  assert.deepEqual(byKey.value_lam.shape, [1]);
  assert.equal(byKey.value_lam.copies, 19);
});

test('absent, inconsistent and unsupported architecture facts are refused', () => {
  for (const value of [undefined, null, [], {}, 'zero-core-1b-gqa', 0]) {
    assert.equal(parameterCensus(value), null);
    assert.equal(cacheBudget(value, 2048), null);
  }
  const wrong = {
    model: 'different', params: 968_973_332, num_layers: 19,
    hidden_size: 2048.1, intermediate_size: '5632', num_q_heads: 15,
    num_kv_heads: 3, head_dim: NaN, vocab_size: Infinity,
    attn_value_residual: false, total_mlp_neurons: 1, total_q_heads: null,
    total_kv_heads: 81,
  };
  for (const [key, value] of Object.entries(wrong)) {
    assert.equal(parameterCensus({ ...arch, [key]: value }), null, key);
    assert.equal(cacheBudget({ ...arch, [key]: value }, 2048), null, key);
  }
  for (const key of Object.keys(arch).filter(key => !key.startsWith('total_'))) {
    const absent = { ...arch };
    delete absent[key];
    assert.equal(parameterCensus(absent), null, key);
  }
});

test('optional redundant counters are accepted only when consistent', () => {
  const sparse = { ...arch };
  for (const key of ['total_mlp_neurons', 'total_q_heads', 'total_kv_heads']) delete sparse[key];
  assert.equal(parameterCensus(sparse).total, arch.params);
  assert.deepEqual(cacheBudget(sparse, 1), cacheBudget(arch, 1));
});

test('BF16 KV storage for batch one is 80 MiB at the training context', () => {
  assert.deepEqual(cacheBudget(arch, 2048), {
    tokens: 2048, bytes: 83_886_080, bytesPerToken: 40_960,
    mhaBytes: 335_544_320, ratio: 4,
  });
  assert.deepEqual(cacheBudget(arch, 0), {
    tokens: 0, bytes: 0, bytesPerToken: 40_960, mhaBytes: 0, ratio: 4,
  });
  assert.equal(cacheBudget(arch, 1).bytes, 40960);
  assert.equal(cacheBudget(arch, 32768).bytes, 1_342_177_280);
  assert.equal(cacheBudget(arch, 32768).mhaBytes, 5_368_709_120);
});

test('cache scenarios reject invalid counts and unsafe arithmetic', () => {
  for (const tokens of [undefined, null, false, '2048', -1, 1.5, NaN, Infinity, Number.MAX_SAFE_INTEGER]) {
    assert.equal(cacheBudget(arch, tokens), null, String(tokens));
  }
  const largest = Math.floor(Number.MAX_SAFE_INTEGER / (40960 * 4));
  assert.ok(cacheBudget(arch, largest));
  assert.equal(cacheBudget(arch, largest + 1), null);
});

test('callers own results and cannot change subsequent census calculations', () => {
  const first = parameterCensus(arch);
  first.rows[0].shape[0] = 0;
  first.rows[1].parameters = 0;
  first.groups[0].parameters = 0;
  const next = parameterCensus(arch);
  assert.deepEqual(next.rows[0].shape, [32768, 2048]);
  assert.equal(next.rows[1].parameters, 83886080);
  assert.equal(next.groups[0].parameters, 67108864);
  assert.equal(arch.params, 968973331);
});

test('FlexOlmo 3x1 MoE architecture (1 shared + 3 routed experts) reconciles to 3,045,276,691 parameters', () => {
  const moe3x1 = Object.freeze({
    model: 'orrery-moe-3x1', params: 3_045_276_691, num_layers: 20,
    hidden_size: 2048, intermediate_size: 5632, shared_expert_intermediate_size: 5632,
    num_experts: 3, num_experts_per_tok: 2, num_expert_slots: 4, has_router_bias: false,
    num_q_heads: 16, num_kv_heads: 4, head_dim: 128, vocab_size: 32768,
    attn_value_residual: true, total_mlp_neurons: 450_560, total_q_heads: 320, total_kv_heads: 80,
  });
  const census = parameterCensus(moe3x1);
  assert.ok(census);
  assert.equal(census.total, 3_045_276_691);
  assert.deepEqual(Object.fromEntries(census.groups.map(r => [r.key, r.parameters])), {
    embedding: 67_108_864,
    attention: 209_715_200,
    mlp: 2_768_240_640,
    router: 122_880,
    norm: 89_088,
    residual: 19,
  });
  const withBias = { ...moe3x1, has_router_bias: true, params: 3_045_276_751 };
  assert.equal(parameterCensus(withBias).total, 3_045_276_751);
  assert.equal(parameterCensus({ ...moe3x1, params: 3_045_276_690 }), null);
  assert.equal(cacheBudget(moe3x1, 4096).bytes, 167_772_160);
});
