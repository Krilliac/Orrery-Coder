"""Frozen likelihood-only evaluation of caller-selected original held-out pairs.

Targets are teacher-forced scoring inputs, never generation context or training
data. Mean response-token log probability determines the primary preference;
summed scores, context exclusions and token/score ties are reported separately.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

SOURCE = 'original_synthetic_reliability_v1'
EVIDENCE = ('positive', 'negative', 'insufficient')


def read_pairs(path):
    """Stream a bounded held-out file without importing its generator or facts."""
    records, ids = [], set()
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for number, raw in enumerate(stream, 1):
            checksum.update(raw)
            if len(raw) > 262144:
                raise ValueError(f'Pair line {number} exceeds the size bound')
            if not raw.strip():
                continue
            if len(records) >= 10000:
                raise ValueError('Reliability file exceeds 10000 pairs')
            row = json.loads(raw)
            if not isinstance(row, dict) or row.get('source') != SOURCE or row.get('split') not in ('test', 'heldout', 'evaluation_only'):
                raise ValueError(f'Pair line {number} needs original held-out provenance')
            chosen = row.get('chosen', row.get('target'))
            if any(not isinstance(text, str) or not text.strip() for text in (row.get('prompt'), chosen, row.get('rejected'))):
                raise ValueError(f'Pair line {number} needs prompt, chosen/target and rejected strings')
            if chosen.strip() == row['rejected'].strip():
                raise ValueError(f'Pair line {number} has identical responses')
            identifier = row.get('id')
            if not isinstance(identifier, str) or not identifier or identifier in ids:
                raise ValueError(f'Pair line {number} needs a distinct ID')
            ids.add(identifier)
            # In particular, ignore messages: some sources include the target
            # assistant answer there. Only prompt conditions either response.
            records.append({key: row.get(key) for key in ('id', 'family', 'kind', 'evidence', 'counterfactual_group')}
                           | {'prompt': row['prompt'], 'chosen': chosen, 'rejected': row['rejected']})
    if not records:
        raise ValueError('No held-out reliability pairs')
    return records, checksum.hexdigest()


def _winner(margin, tolerance, token_identical=False):
    if token_identical:
        return 'token_tie'
    return 'tie' if abs(margin) <= tolerance else 'chosen' if margin > 0 else 'rejected'


def summarize(results):
    count = len(results)
    mean = Counter(row['mean_winner'] for row in results)
    summed = Counter(row['sum_winner'] for row in results)
    average = lambda key: sum(row[key] for row in results) / count if count else None
    return {'pairs': count, 'mean_wins': mean['chosen'], 'mean_losses': mean['rejected'],
            'mean_score_ties': mean['tie'], 'token_ties': mean['token_tie'],
            'mean_preference_rate': mean['chosen'] / count if count else None,
            'sum_wins': summed['chosen'], 'sum_losses': summed['rejected'],
            'sum_score_ties': summed['tie'], 'sum_preference_rate': summed['chosen'] / count if count else None,
            'average_mean_margin': average('mean_margin'), 'average_sum_margin': average('sum_margin')}


def evaluate_records(model, tokenizer, records, device, *, max_length=2048, batch_size=1,
                     chunk_size=128, tie_tolerance=1e-6, include_counterfactual=True):
    import torch
    from orrery.posttrain_code import configure_chat_tokenizer, encode_pair, is_legacy_tokenizer
    from orrery.posttrain_preferences import score_pairs

    if (type(batch_size) is not int or batch_size < 1 or type(chunk_size) is not int or chunk_size < 1
            or type(max_length) is not int or max_length < 8
            or not math.isfinite(tie_tolerance) or tie_tolerance < 0):
        raise ValueError('Invalid likelihood scoring bounds')
    # Preserve the saved tool-capable template when present. Plain user/answer
    # conversations still use its exact sealed assistant-token boundaries.
    configure_chat_tokenizer(tokenizer)
    aligned_limit = min(max_length, model.config.max_position_embeddings) // 8 * 8
    if aligned_limit < 8:
        raise ValueError('Model context is too short for complete response scoring')
    encoded, kept, excluded = [], [], []
    special = tuple(tokenizer.all_special_tokens)
    for row in records:
        if any(marker in row[key] for marker in special for key in ('prompt', 'chosen', 'rejected')):
            raise ValueError('Reliability text contains a reserved tokenizer marker')
        answers = {side: encode_pair(tokenizer, row['prompt'], row[side], aligned_limit)
                   for side in ('chosen', 'rejected')}
        if any(value is None for value in answers.values()):
            excluded.append({'id': row['id'], 'reason': 'complete_pair_exceeds_context'})
            continue
        encoded.append(answers)
        kept.append(row)
    results = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(encoded), batch_size):
                batch = encoded[start:start + batch_size]
                chosen, rejected = score_pairs(model, tokenizer, batch, torch.device(device), chunk_size)
                for offset, (chosen_sum, rejected_sum) in enumerate(zip(chosen.float().cpu().tolist(), rejected.float().cpu().tolist(), strict=True)):
                    pair, row = batch[offset], kept[start + offset]
                    counts = {side: sum(label != -100 for label in pair[side]['labels'][1:])
                              for side in ('chosen', 'rejected')}
                    if not all(counts.values()) or not all(math.isfinite(score) for score in (chosen_sum, rejected_sum)):
                        raise ValueError('Invalid response-only token count or nonfinite model score')
                    chosen_mean, rejected_mean = chosen_sum / counts['chosen'], rejected_sum / counts['rejected']
                    token_identical = pair['chosen']['input_ids'] == pair['rejected']['input_ids']
                    mean_margin, sum_margin = chosen_mean - rejected_mean, chosen_sum - rejected_sum
                    results.append({key: row.get(key) for key in ('id', 'family', 'kind', 'evidence')}
                                   | {'chosen_tokens': counts['chosen'], 'rejected_tokens': counts['rejected'],
                                      'chosen_sum_logprob': chosen_sum, 'rejected_sum_logprob': rejected_sum,
                                      'chosen_mean_logprob': chosen_mean, 'rejected_mean_logprob': rejected_mean,
                                      'mean_margin': mean_margin, 'sum_margin': sum_margin,
                                      'token_identical': token_identical,
                                      'mean_winner': _winner(mean_margin, tie_tolerance, token_identical),
                                      'sum_winner': _winner(sum_margin, tie_tolerance, token_identical)})
    finally:
        model.train(was_training)
    report = {'input_pairs': len(records), 'scored_pairs': len(results), 'excluded': excluded,
              'max_complete_sequence_tokens': aligned_limit, 'tie_tolerance': tie_tolerance,
              'scoring_tokens': 'Assistant response plus im_end' + (' and eos' if is_legacy_tokenizer(tokenizer) else '')
                                + '; prompt and padding excluded.',
              'chat_template_sha256': hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
              'overall': summarize(results),
              'by_evidence': {label: summarize([row for row in results if row['evidence'] == label]) for label in EVIDENCE},
              'results': results}
    if include_counterfactual:
        report['counterfactual'] = counterfactual_scores(model, tokenizer, records, device,
                                                        max_length=max_length, batch_size=batch_size,
                                                        chunk_size=chunk_size, tie_tolerance=tie_tolerance)
    return report


def counterfactual_scores(model, tokenizer, records, device, **options):
    """Swap supplied targets only within explicitly declared matched groups."""
    groups = defaultdict(dict)
    for row in sorted(records, key=lambda row: row['id']):
        group = row.get('counterfactual_group')
        if isinstance(group, str) and group and row.get('evidence') in EVIDENCE:
            groups[group].setdefault(row['evidence'], row)
    swaps, comparisons = [], []
    for group, members in sorted(groups.items()):
        labels = sorted(members)
        for i, left_label in enumerate(labels):
            for right_label in labels[i + 1:]:
                left, right = members[left_label], members[right_label]
                if left['chosen'].strip() == right['chosen'].strip():
                    continue
                indices = []
                for own, other in ((left, right), (right, left)):
                    indices.append(len(swaps))
                    swaps.append({**own, 'id': f'swap-{len(swaps)}', 'rejected': other['chosen']})
                comparisons.append({'group': group, 'evidence': [left_label, right_label],
                                    'record_ids': [left['id'], right['id']], 'indices': indices})
    if not swaps:
        return {'status': 'unavailable_no_distinct_explicit_counterfactuals', 'comparisons': 0,
                'reason': 'No explicit counterfactual_group with distinct targets from different evidence groups.'}
    scored = evaluate_records(model, tokenizer, swaps, device, include_counterfactual=False, **options)
    by_id = {row['id']: row for row in scored['results']}
    complete = []
    for pair in comparisons:
        rows = [by_id.get(f'swap-{index}') for index in pair.pop('indices')]
        if any(row is None for row in rows):
            continue
        complete.append({**pair, 'both_contexts_prefer_own_target': all(row['mean_winner'] == 'chosen' for row in rows),
                         'has_tie': any(row['mean_winner'] in ('tie', 'token_tie') for row in rows),
                         'two_context_mean_preference_shift': sum(row['mean_margin'] for row in rows)})
    return {'status': 'scored', 'comparisons': len(complete), 'requested_comparisons': len(comparisons),
            'both_contexts_prefer_own_target': sum(row['both_contexts_prefer_own_target'] for row in complete),
            'tied_comparisons': sum(row['has_tie'] for row in complete),
            'selection': 'Lexicographically first ID per evidence label within each explicit group.',
            'results': complete}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New JSON report file')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--max-length', type=int, default=2048)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--head-chunk-size', type=int, default=128)
    parser.add_argument('--tie-tolerance', type=float, default=1e-6)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Output must be a new report file')
    records, pairs_sha = read_pairs(args.pairs)
    import torch
    from transformers import PreTrainedTokenizerFast
    from orrery.modeling_orrery import OrreryForCausalLM
    from orrery.tool_calibration import model_identity
    from orrery.train_lm import place_model_on_device
    identity = model_identity(args.model, args.model.resolve().name)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True)
    model = OrreryForCausalLM.from_pretrained(args.model, local_files_only=True)
    place_model_on_device(model, torch.device(args.device), 'cpu' if model.config.use_engram else 'off')
    model.tie_weights()
    result = evaluate_records(model, tokenizer, records, args.device, max_length=args.max_length,
                              batch_size=args.batch_size, chunk_size=args.head_chunk_size,
                              tie_tolerance=args.tie_tolerance)
    report = {'suite': 'original-heldout-reliability-logprob-v1', 'split': 'evaluation_only',
              'eligible_for_training': False, 'model_identity': identity, 'pairs_sha256': pairs_sha,
              'evaluator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'method': 'Frozen response-only likelihood comparison; no generation, gradients or natural-language grading.',
              **result}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: report[key] for key in ('pairs_sha256', 'input_pairs', 'scored_pairs', 'overall', 'by_evidence', 'counterfactual')}))


if __name__ == '__main__':
    main()
