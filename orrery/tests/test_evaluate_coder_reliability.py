"""Tiny CPU likelihood checks; these synthetic fixtures are not model results."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from orrery import OrreryConfig, OrreryForCausalLM
from orrery import evaluate_coder_reliability as reliability
from orrery.posttrain_code import (LEGACY_TOOL_CHAT_TEMPLATE as TOOL_CHAT_TEMPLATE, collate_examples, configure_chat_tokenizer,
                                   encode_pair)
from orrery.posttrain_preferences import sequence_logprobs


def tiny_model():
    tokens = ['<pad>', '<bos>', '<eos>', '<unk>', '<|im_start|>', '<|im_end|>',
              '<|system|>', '<|user|>', '<|assistant|>', '<|tool|>',
              'observe', 'good', 'bad', 'unknown', 'positive', 'negative']
    raw = Tokenizer(models.WordLevel({word: index for index, word in enumerate(tokens)}, unk_token='<unk>'))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token='<bos>', eos_token='<eos>',
                                        pad_token='<pad>', unk_token='<unk>', additional_special_tokens=tokens[4:10])
    tokenizer.chat_template = TOOL_CHAT_TEMPLATE
    torch.manual_seed(731)
    model = OrreryForCausalLM(OrreryConfig(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                                          num_trunk_layers=1, num_attention_heads=4, num_key_value_heads=2,
                                          max_position_embeddings=128, use_chunked_ce=False, loop_lora_rank=0))
    return model, tokenizer


def record(identifier='one', chosen='good good', rejected='bad', evidence='positive', **extra):
    return {'id': identifier, 'prompt': 'observe', 'chosen': chosen, 'rejected': rejected,
            'evidence': evidence, 'family': 'tiny-test-only', 'kind': 'assessment', **extra}


class ReliabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='reliability-cpu-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_read_heldout_pairs_ignores_source_messages_and_facts(self):
        path = self.root / 'pairs.jsonl'
        row = {**record(), 'source': reliability.SOURCE, 'split': 'test',
               'messages': [{'role': 'assistant', 'content': 'hidden assistant response must not condition scoring'}],
               'facts': {'should_not_enter_prompt': True}}
        path.write_text(json.dumps(row) + '\n', encoding='utf-8')
        rows, digest = reliability.read_pairs(path)
        self.assertEqual(rows[0]['prompt'], 'observe')
        self.assertNotIn('messages', rows[0])
        self.assertNotIn('facts', rows[0])
        self.assertEqual(len(digest), 64)
        row['split'] = 'train'
        path.write_text(json.dumps(row), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'held-out provenance'):
            reliability.read_pairs(path)

    def test_response_only_scores_match_masked_full_logits_without_gradients(self):
        model, tokenizer = tiny_model()
        model.eval()
        configure_chat_tokenizer(tokenizer)
        row = encode_pair(tokenizer, 'observe', 'good good', 128)
        self.assertTrue(all(label == -100 for label in row['labels'][:-row['target_tokens']]))
        batch = collate_examples([row], tokenizer.pad_token_id, torch.device('cpu'))
        with torch.inference_mode():
            actual = sequence_logprobs(model, batch, chunk_size=2)
            logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                           return_logits=True, use_cache=False).logits
            expected = -F.cross_entropy(logits[:, :-1].float().transpose(1, 2), batch['labels'][:, 1:],
                                         ignore_index=-100, reduction='none').sum(1)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-6)
        result = reliability.evaluate_records(model, tokenizer, [record()], 'cpu', max_length=128, chunk_size=2)
        self.assertAlmostEqual(result['results'][0]['chosen_sum_logprob'], actual.item(), places=5)
        self.assertEqual(result['results'][0]['chosen_tokens'], row['target_tokens'])
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertEqual(tokenizer.chat_template, TOOL_CHAT_TEMPLATE)

    def test_mean_and_sum_preferences_can_differ_and_ties_are_explicit(self):
        model, tokenizer = tiny_model()
        def scores(*args):
            return torch.tensor([-4.0]), torch.tensor([-3.5])
        with patch('orrery.posttrain_preferences.score_pairs', side_effect=scores):
            result = reliability.evaluate_records(model, tokenizer, [record()], 'cpu', max_length=128)
        self.assertEqual(result['results'][0]['chosen_tokens'], 4)
        self.assertEqual(result['results'][0]['rejected_tokens'], 3)
        self.assertEqual(result['overall']['mean_wins'], 1)
        self.assertEqual(result['overall']['sum_losses'], 1)
        self.assertEqual(reliability._winner(1e-8, 1e-6), 'tie')
        self.assertEqual(reliability._winner(100, 1e-6, True), 'token_tie')

    def test_token_identical_texts_do_not_count_as_wins(self):
        model, tokenizer = tiny_model()
        result = reliability.evaluate_records(model, tokenizer, [record(chosen='alienOne', rejected='alienTwo')],
                                              'cpu', max_length=128)
        self.assertEqual(result['overall']['token_ties'], 1)
        self.assertEqual(result['overall']['mean_wins'], 0)
        self.assertEqual(result['results'][0]['mean_winner'], 'token_tie')

    def test_context_exclusions_never_truncate_either_answer(self):
        model, tokenizer = tiny_model()
        rows = [record('small'), record('oversized', chosen='good ' * 200)]
        result = reliability.evaluate_records(model, tokenizer, rows, 'cpu', max_length=64)
        self.assertEqual(result['input_pairs'], 2)
        self.assertEqual(result['scored_pairs'], 1)
        self.assertEqual(result['excluded'], [{'id': 'oversized', 'reason': 'complete_pair_exceeds_context'}])

    def test_evidence_groups_and_explicit_counterfactual_swaps(self):
        model, tokenizer = tiny_model()
        rows = [record('positive', chosen='good', rejected='bad', counterfactual_group='matching-contexts'),
                record('negative', chosen='bad', rejected='good', evidence='negative', counterfactual_group='matching-contexts'),
                record('insufficient', chosen='unknown', rejected='bad', evidence='insufficient')]
        result = reliability.evaluate_records(model, tokenizer, rows, 'cpu', max_length=128)
        self.assertEqual([result['by_evidence'][name]['pairs'] for name in reliability.EVIDENCE], [1, 1, 1])
        self.assertEqual(result['counterfactual']['comparisons'], 1)
        self.assertEqual(result['counterfactual']['results'][0]['two_context_mean_preference_shift'], 0)
        rows[0].pop('counterfactual_group'); rows[1].pop('counterfactual_group')
        without = reliability.evaluate_records(model, tokenizer, rows, 'cpu', max_length=128)
        self.assertEqual(without['counterfactual']['comparisons'], 0)

    def test_cli_scores_a_sealed_tiny_export_without_generating_answers(self):
        model, tokenizer = tiny_model()
        checkpoint = self.root / 'tiny-sealed-test-model'
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        pairs = self.root / 'artificial-heldout-pair.jsonl'
        pairs.write_text(json.dumps({**record(), 'source': reliability.SOURCE, 'split': 'test'}) + '\n', encoding='utf-8')
        output = self.root / 'score.json'
        argv = ['reliability', '--model', str(checkpoint), '--pairs', str(pairs), '--out', str(output),
                '--device', 'cpu', '--max-length', '128', '--head-chunk-size', '2']
        with patch('sys.argv', argv), redirect_stdout(io.StringIO()):
            reliability.main()
        report = json.loads(output.read_text(encoding='utf-8'))
        self.assertEqual(report['split'], 'evaluation_only')
        self.assertFalse(report['eligible_for_training'])
        self.assertEqual(report['scored_pairs'], 1)
        self.assertEqual(report['model_identity']['kind'], 'local-model')
        self.assertEqual(report['chat_template_sha256'], __import__('hashlib').sha256(TOOL_CHAT_TEMPLATE.encode()).hexdigest())
        self.assertNotIn('prompt', report['results'][0])
        self.assertNotIn('chosen', report['results'][0])


if __name__ == '__main__':
    unittest.main()
