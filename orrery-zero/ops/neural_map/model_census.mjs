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

const posInt = (x) => Number.isSafeInteger(x) && x > 0;

function validDenseArchitecture(arch) {
  if (!Object.entries(AUDITED).every(([key, value]) => arch[key] === value)) return false;
  if (Object.hasOwn(arch, 'num_experts') && arch.num_experts !== 1) return false;
  const optionalTotals = {
    total_mlp_neurons: arch.num_layers * arch.intermediate_size,
    total_q_heads: arch.num_layers * arch.num_q_heads,
    total_kv_heads: arch.num_layers * arch.num_kv_heads,
  };
  return Object.entries(optionalTotals).every(([key, value]) =>
    !Object.hasOwn(arch, key) || arch[key] === value);
}

function validMoEArchitecture(arch) {
  if (typeof arch.model !== 'string' || !/^orrery-(?:flexolmo-)?moe-\d+x1$/.test(arch.model)) return false;
  for (const key of ['params', 'num_layers', 'hidden_size', 'intermediate_size',
      'num_q_heads', 'num_kv_heads', 'head_dim', 'vocab_size', 'num_experts', 'num_experts_per_tok']) {
    if (!posInt(arch[key])) return false;
  }
  if (arch.num_experts < 2 || arch.num_experts_per_tok > arch.num_experts) return false;
  if (arch.num_q_heads % arch.num_kv_heads !== 0) return false;
  if (arch.attn_value_residual !== true) return false;
  const sharedInt = Object.hasOwn(arch, 'shared_expert_intermediate_size')
    ? arch.shared_expert_intermediate_size
    : 0;
  if (!Number.isSafeInteger(sharedInt) || sharedInt < 0) return false;
  if (sharedInt > 0 && sharedInt !== arch.intermediate_size) return false;
  if (Object.hasOwn(arch, 'has_router_bias') && typeof arch.has_router_bias !== 'boolean') return false;
  const slots = (sharedInt > 0 ? 1 : 0) + arch.num_experts;
  if (Object.hasOwn(arch, 'num_expert_slots') && arch.num_expert_slots !== slots) return false;
  const optionalTotals = {
    total_mlp_neurons: arch.num_layers * slots * arch.intermediate_size,
    total_q_heads: arch.num_layers * arch.num_q_heads,
    total_kv_heads: arch.num_layers * arch.num_kv_heads,
  };
  return Object.entries(optionalTotals).every(([key, value]) =>
    !Object.hasOwn(arch, key) || arch[key] === value);
}

function validArchitecture(arch) {
  if (arch === null || typeof arch !== 'object' || Array.isArray(arch)) return false;
  return validDenseArchitecture(arch) || validMoEArchitecture(arch);
}

/**
 * Count independent learned scalars once. The LM head aliases the input embedding.
 * QK RMSNorm has one head_dim gain per layer, shared across that layer's heads.
 * Supports both dense zero-core-1b-gqa and audited FlexOlmo MoE (1 shared + N routed experts).
 * Returns null for an unavailable or unsupported snapshot instead of a guess.
 */
export function parameterCensus(arch) {
  if (!validArchitecture(arch)) return null;
  const isMoE = Number.isSafeInteger(arch.num_experts) && arch.num_experts >= 2;
  const { num_layers: layers, hidden_size: width, intermediate_size: intermediate,
    num_q_heads: queries, num_kv_heads: kv, head_dim: head, vocab_size: vocab } = arch;
  const rows = [];
  const add = (key, label, shape, copies, group) => {
    const parameters = shape.reduce((n, d) => n * d, copies);
    rows.push({ key, label, shape: [...shape], copies, parameters, group });
  };
  add('embedding', 'Token embedding and tied LM head', [vocab, width], 1, 'embedding');
  add('q', 'Query projection', [queries * head, width], layers, 'attention');
  add('k', 'Key projection', [kv * head, width], layers, 'attention');
  add('v', 'Value projection', [kv * head, width], layers, 'attention');
  add('o', 'Attention output projection', [width, queries * head], layers, 'attention');
  if (!isMoE) {
    add('gate', 'SwiGLU gate projection', [intermediate, width], layers, 'mlp');
    add('up', 'SwiGLU up projection', [intermediate, width], layers, 'mlp');
    add('down', 'SwiGLU down projection', [width, intermediate], layers, 'mlp');
  } else {
    const sharedInt = arch.shared_expert_intermediate_size || 0;
    if (sharedInt > 0) {
      add('shared_gate', 'Shared expert SwiGLU gate projection', [sharedInt, width], layers, 'mlp');
      add('shared_up', 'Shared expert SwiGLU up projection', [sharedInt, width], layers, 'mlp');
      add('shared_down', 'Shared expert SwiGLU down projection', [width, sharedInt], layers, 'mlp');
    }
    add('routed_gate', `Routed expert SwiGLU gate (${arch.num_experts} experts)`, [intermediate, width], layers * arch.num_experts, 'mlp');
    add('routed_up', `Routed expert SwiGLU up (${arch.num_experts} experts)`, [intermediate, width], layers * arch.num_experts, 'mlp');
    add('routed_down', `Routed expert SwiGLU down (${arch.num_experts} experts)`, [width, intermediate], layers * arch.num_experts, 'mlp');
    add('router', 'FlexOlmo MoE router gate projection', [arch.num_experts, width], layers, 'router');
    if (arch.has_router_bias === true) {
      add('exp_probs_b', 'Aux-loss-free router bias', [arch.num_experts], layers, 'router');
    }
  }
  add('attn_norm', 'Pre-attention RMSNorm gain', [width], layers, 'norm');
  add('ffn_norm', 'Pre-MLP RMSNorm gain', [width], layers, 'norm');
  add('q_norm', 'Query RMSNorm gain shared across heads', [head], layers, 'norm');
  add('k_norm', 'Key RMSNorm gain shared across heads', [head], layers, 'norm');
  add('final_norm', 'Final RMSNorm gain', [width], 1, 'norm');
  add('value_lam', 'Value residual mixing coefficient', [1], layers - 1, 'residual');
  const groupDefs = [
    ['embedding', 'Tied embedding'],
    ['attention', 'Attention projections'],
    ['mlp', isMoE ? 'MoE SwiGLU experts' : 'SwiGLU projections'],
    ...(isMoE ? [['router', 'MoE router']] : []),
    ['norm', 'RMSNorm gains'],
    ['residual', 'Value residual'],
  ];
  const groups = groupDefs.map(([key, label]) => ({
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
