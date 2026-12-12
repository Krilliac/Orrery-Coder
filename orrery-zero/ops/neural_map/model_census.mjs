/**
 * Parameter accounting for the audited zero-core-1b-gqa snapshot architecture.
 * Shapes follow modeling_orrery.py: GroupedQueryAttention, SwiGLU, OrreryBlock,
 * OrreryModel and its tied output head. Projection fusion does not change counts.
 *
 * Pure functions own all returned arrays and objects. Caller input is never changed.
 * They are independent of the DOM and can run on any JavaScript thread. Work is
 * constant-sized, with a fresh small table per call and no tensor allocations.
 */

const AUDITED = Object.freeze({
  model: 'zero-core-1b-gqa',
  params: 968_973_331,
  num_layers: 20,
  hidden_size: 2048,
  intermediate_size: 5632,
  num_q_heads: 16,
  num_kv_heads: 4,
  head_dim: 128,
  vocab_size: 32768,
  attn_value_residual: true,
});

function validArchitecture(arch) {
  if (arch === null || typeof arch !== 'object' || Array.isArray(arch)) return false;
  if (!Object.entries(AUDITED).every(([key, value]) => arch[key] === value)) return false;
  const optionalTotals = {
    total_mlp_neurons: arch.num_layers * arch.intermediate_size,
    total_q_heads: arch.num_layers * arch.num_q_heads,
    total_kv_heads: arch.num_layers * arch.num_kv_heads,
  };
  return Object.entries(optionalTotals).every(([key, value]) =>
    !Object.hasOwn(arch, key) || arch[key] === value);
}

/**
 * Count independent learned scalars once. The LM head aliases the input embedding.
 * QK RMSNorm has one head_dim gain per layer, shared across that layer's heads.
 * Returns null for an unavailable or unsupported snapshot instead of a guess.
 */
export function parameterCensus(arch) {
  if (!validArchitecture(arch)) return null;
  const { num_layers: layers, hidden_size: width, intermediate_size: intermediate,
    num_q_heads: queries, num_kv_heads: kv, head_dim: head, vocab_size: vocab } = arch;
  const rows = [];
  const add = (key, label, shape, copies, group) => {
    const parameters = shape.reduce((n, d) => n * d, copies);
    rows.push({ key, label, shape, copies, parameters, group });
  };
  add('embedding', 'Token embedding and tied LM head', [vocab, width], 1, 'embedding');
  add('q', 'Query projection', [queries * head, width], layers, 'attention');
  add('k', 'Key projection', [kv * head, width], layers, 'attention');
  add('v', 'Value projection', [kv * head, width], layers, 'attention');
  add('o', 'Attention output projection', [width, queries * head], layers, 'attention');
  add('gate', 'SwiGLU gate projection', [intermediate, width], layers, 'mlp');
  add('up', 'SwiGLU up projection', [intermediate, width], layers, 'mlp');
  add('down', 'SwiGLU down projection', [width, intermediate], layers, 'mlp');
  add('attn_norm', 'Pre-attention RMSNorm gain', [width], layers, 'norm');
  add('ffn_norm', 'Pre-MLP RMSNorm gain', [width], layers, 'norm');
  add('q_norm', 'Query RMSNorm gain shared across heads', [head], layers, 'norm');
  add('k_norm', 'Key RMSNorm gain shared across heads', [head], layers, 'norm');
  add('final_norm', 'Final RMSNorm gain', [width], 1, 'norm');
  add('value_lam', 'Value residual mixing coefficient', [1], layers - 1, 'residual');
  const groups = [
    ['embedding', 'Tied embedding'], ['attention', 'Attention projections'],
    ['mlp', 'SwiGLU projections'], ['norm', 'RMSNorm gains'], ['residual', 'Value residual'],
  ].map(([key, label]) => ({
    key, label, parameters: rows.filter(row => row.group === key)
      .reduce((total, row) => total + row.parameters, 0),
  }));
  const total = rows.reduce((sum, row) => sum + row.parameters, 0);
  if (total !== arch.params || !Number.isSafeInteger(total)) return null;
  return { total, rows, groups };
}

/**
 * Theoretical dense BF16 K and V storage for one sequence, excluding allocator
 * overhead, activations, masks, scratch space, weights and value-residual state.
 * The MHA comparison uses one KV head per query head with the same head width.
 * Token lengths are arithmetic scenarios, not evidence of supported context.
 */
export function cacheBudget(arch, tokens) {
  if (!validArchitecture(arch) || !Number.isSafeInteger(tokens) || tokens < 0) return null;
  const bytesPerToken = arch.num_layers * 2 * arch.num_kv_heads * arch.head_dim * 2;
  const ratio = arch.num_q_heads / arch.num_kv_heads;
  const bytes = tokens * bytesPerToken;
  const mhaBytes = bytes * ratio;
  if (!Number.isSafeInteger(bytes) || !Number.isSafeInteger(mhaBytes)) return null;
  return { tokens, bytes, bytesPerToken, mhaBytes, ratio };
}
