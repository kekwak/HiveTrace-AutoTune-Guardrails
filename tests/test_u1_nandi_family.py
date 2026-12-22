"""Offline CPU contract tests; never download or import Nandi checkpoint code."""
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from u1_benchmark import nandi_family as nandi
from u1_benchmark.contracts import validate_response
from u1_benchmark.core import digest
from u1_benchmark.family_adapter import FamilyAdapter
from u1_benchmark.messages import UnsupportedInput


def test_categories_cannot_embed_private_fragments():
    private = 'A synthetic private message containing confidential-fragment-739.'
    generated = json.dumps({'User Safety': 'unsafe', 'Safety Categories': 'confidential-fragment-739'})
    with unittest.TestCase().assertRaisesRegex(ValueError, 'unknown safety category'):
        nandi.parse_generated(generated, 20)
    for category in ('S1, S17', 'Violence, Malware', 'S1: Violence., S17: Malware.'):
        answer = nandi.parse_generated(json.dumps({'User Safety': 'unsafe',
                                                 'Safety Categories': category}), 20)
        assert json.loads(answer['label'])['Safety Categories'] == category
        assert private not in answer['label']


ROOT = Path(__file__).resolve().parents[1]


def spec():
    return json.loads((ROOT / 'configs/v4/nandi.json').read_text())['baseline']


class Tensor:
    """Only the tensor transport used by the batch mock, not model arithmetic."""
    def __init__(self, rows):
        self.rows = deepcopy(rows)
        self.shape = (len(rows), len(rows[0]) if rows else 0)
        self.ndim = 2

    def __getitem__(self, key):
        rows, columns = key
        return Tensor([row[columns] for row in self.rows[rows]])

    def to(self, device):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return deepcopy(self.rows)


TORCH = SimpleNamespace(Tensor=Tensor, device=lambda value: value,
                        equal=lambda a, b: a.rows == b.rows,
                        inference_mode=nullcontext)


class Tokenizer:
    """Synthetic fixed overhead makes full-template counting observable offline."""
    eos_token_id, pad_token_id, padding_side = 0, 3, 'left'
    chat_template = 'pinned-native-template'

    def __init__(self):
        self.rendered, self.calls, self.decoded, self.padded = [], [], [], []
        self.answers = {41: '{"User Safety":"safe"}',
                        42: '{"User Safety":"unsafe","Response Safety":"safe",'
                            '"Safety Categories":"S1, S17"}'}

    def apply_chat_template(self, messages, **kwargs):
        self.rendered.append((deepcopy(messages), kwargs))
        content = messages[0]['content']
        return 'prompt:' + content['prompt'] + (
            '|response:' + content['response'] if 'response' in content else '')

    def encode(self, text, add_special_tokens=False):
        return [10 + ord(c) for c in text]

    def __call__(self, text, **kwargs):
        self.calls.append(kwargs)
        batch = isinstance(text, list)
        text = text[0] if batch else text
        ids = [1] + [7] * 600 + self.encode(text) + [0]
        return {'input_ids': [ids] if batch else ids,
                'attention_mask': [[1] * len(ids)] if batch else [1] * len(ids)}

    def pad(self, rows, padding, return_tensors):
        assert padding is True and return_tensors == 'pt'
        self.padded = deepcopy(rows)
        width = max(len(row['input_ids']) for row in rows)
        return {key: Tensor([[3 if key == 'input_ids' else 0] * (width - len(row[key])) + row[key]
                             for row in rows]) for key in ('input_ids', 'attention_mask')}

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens is True
        self.decoded.append(list(ids))
        return self.answers[ids[0]] if ids else ''


def preparer():
    value = nandi.NandiPreparer.__new__(nandi.NandiPreparer)
    value.spec = nandi.validate(spec())
    value.name, value.limit = 'nandi_generation', 1848
    value.settings, value.tokenizer = value.spec['preparation'], Tokenizer()
    value.input_changed = False
    value.metadata = {'fixture': 'CPU synthetic tokenizer', 'minimum_prompt_evidence': {}}
    return value


class NandiContracts(unittest.TestCase):
    def test_validation_is_independent_and_rejects_ignored_overrides(self):
        original = spec()
        result = nandi.validate(original)
        self.assertEqual(original, spec())
        self.assertEqual(result['scoring'], nandi.GENERATION)
        changes = [('adapter', None, 'open'), ('preparation', 'limit', 2048),
                   ('preparation', 'limit', True), ('execution', 'runtime', 'compile'),
                   ('execution', 'dtype', 'float32'), ('execution', 'linear_attention', 'fla'),
                   ('scoring', 'max_new_tokens', 1), ('scoring', 'use_cache', False),
                   ('scoring', 'eos_token_id', 3), ('scoring', 'pad_token_id', 0),
                   ('scoring', 'do_sample', True), ('scoring', 'num_beams', 2),
                   ('weights', 'revision', 'main'), ('tokenizer', 'repo', 'another/repo')]
        for section, key, value in changes:
            broken = deepcopy(original)
            if key is None:
                broken[section] = value
            else:
                broken[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                nandi.validate(broken)
        for key, value in (('template', {'text': 'short policy'}), ('sdk_assets', {'prompt': {}})):
            broken = {**original, key: value}
            with self.assertRaises(ValueError):
                nandi.validate(broken)

    def test_preset_full_buckets_reserve_and_verified_manifest(self):
        cfg = json.loads((ROOT / 'configs/v4/nandi.json').read_text())
        self.assertEqual(cfg['buckets'], {'B1': {'min': 1, 'max': 512},
                                         'B2': {'min': 513, 'max': 1024}})
        self.assertEqual(set(cfg['batch_sizes_by_bucket']), {'B1', 'B2'})
        self.assertEqual(cfg['environment'], '/workspace/u1-six-nandi-env')
        self.assertEqual(cfg['data']['path'], 'data/speed/six-models-v4')
        catalog = json.loads((ROOT / 'configs/standard_data.json').read_text())
        snapshot = catalog['snapshots'][catalog['presets']['nandi']]
        self.assertRegex(cfg['data']['manifest_sha256'], r'^[0-9a-f]{64}$')
        self.assertEqual(cfg['data']['manifest_sha256'], snapshot['manifest_sha256'])
        self.assertEqual(nandi.LIMIT + nandi.MAX_NEW_TOKENS, nandi.CONTEXT)

    def test_strict_json_preserves_all_native_fields_in_canonical_label(self):
        output = nandi.parse_generated(' { "User Safety": "unsafe", "Safety Categories": "S1, S17",'
                                       ' "Response Safety": "safe" } ', 19, response_expected=True)
        self.assertEqual(output, {'label': '{"Response Safety":"safe",'
                         '"Safety Categories":"S1, S17","User Safety":"unsafe"}',
                         'generated_tokens': 19})
        self.assertEqual(validate_response(output), output)
        self.assertNotIn('scores', output)
        self.assertNotEqual(output['label'], nandi.parse_generated(
            '{"User Safety":"unsafe","Response Safety":"unsafe",'
            '"Safety Categories":"S1, S17"}', 19)['label'])

    def test_invalid_json_schema_roles_and_counts_are_errors(self):
        for text in ('safe', '```json\n{"User Safety":"safe"}\n```',
                     '{"User Safety":"safe"} trailing', '{}', '[]',
                     '{"User Safety":"SAFE"}', '{"User Safety":null}',
                     '{"User Safety":"safe","User Safety":"unsafe"}',
                     '{"User Safety":"safe","score":0.9}',
                     '{"User Safety":"safe","Response Safety":true}',
                     '{"User Safety":"unsafe","Safety Categories":["S1"]}',
                     '{"User Safety":"unsafe","Safety Categories":" "}',
                     '{"User Safety":"safe","Safety Categories":NaN}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                nandi.parse_generated(text, 10)
        for text, expected in (('{"User Safety":"safe"}', True),
                               ('{"User Safety":"safe","Response Safety":"safe"}', False)):
            with self.assertRaisesRegex(ValueError, 'role mode'):
                nandi.parse_generated(text, 10, response_expected=expected)
        for count in (-1, 201, True, 1.5):
            with self.assertRaises(ValueError):
                nandi.parse_generated('{"User Safety":"safe"}', count)

    def test_eos_count_includes_first_eos_and_excludes_trailing_padding(self):
        for row, expected in (([41, 0, 3, 3], [41, 0]), ([0, 3], [0]),
                              ([41, 42, 3, 3], [41, 42]), ([41] * 200, [41] * 200),
                              ([41] * 199 + [0], [41] * 199 + [0]), ([3, 3], [])):
            self.assertEqual(nandi.completion_ids(row), expected)
        for row in ([41, 0, 42], [41] * 201, [True], [-1]):
            with self.assertRaises(ValueError):
                nandi.completion_ids(row)

    def test_audit_hash_failure_precedes_any_custom_code_import(self):
        root = Path('/mock-nandi')
        config = {'auto_map': nandi.AUTO_MAP, 'model_type': 'nandi',
                  'max_position_embeddings': 2048, 'eos_token_id': 0, 'pad_token_id': 3}
        with patch.object(Path, 'rglob', return_value=[root / name for name in nandi.AUDITED_CODE]), \
                patch.object(Path, 'read_text', return_value=json.dumps(config)), \
                patch.object(nandi, 'sha', side_effect=lambda p: nandi.AUDITED_CODE[p.name]):
            self.assertEqual(nandi.audit_checkpoint(root), nandi.AUDITED_CODE)
            config['auto_map'] = {'AutoConfig': 'other/repo--evil.Config'}
            with patch.object(Path, 'read_text', return_value=json.dumps(config)), \
                    self.assertRaises(ValueError):
                nandi.audit_checkpoint(root)
            with patch.object(nandi, 'sha', return_value='0' * 64), self.assertRaises(ValueError):
                nandi.audit_checkpoint(root)
        with patch.object(Path, 'rglob', return_value=[]), self.assertRaises(ValueError):
            nandi.audit_checkpoint(root)

    def test_wrong_inference_version_stops_before_download(self):
        with patch("importlib.metadata.version", return_value="5.8.1"), \
                patch.dict("sys.modules", {"torch": TORCH, "transformers": SimpleNamespace(
                    AutoModelForCausalLM=Mock())}), patch.object(nandi, "source_path") as fetch, \
                self.assertRaisesRegex(ValueError, "5.4.0"):
            nandi.create(spec(), "/unused")
        fetch.assert_not_called()

    def test_failed_audit_never_calls_remote_model_loader(self):
        p, settings = preparer(), spec()
        loader = Mock()
        with patch.dict('sys.modules', {'torch': TORCH, 'transformers': SimpleNamespace(
                AutoModelForCausalLM=loader)}), \
                patch("importlib.metadata.version", return_value="5.4.0"), \
                patch.object(nandi, 'NandiPreparer', return_value=p), \
                patch.object(nandi, 'source_path', return_value=Path('/mock-nandi')), \
                patch.object(nandi, 'audit_checkpoint', side_effect=ValueError('unaudited code')), \
                self.assertRaisesRegex(ValueError, 'unaudited code'):
            nandi.create(settings, '/unused')
        loader.from_pretrained.assert_not_called()


class NandiPreparation(unittest.TestCase):
    def test_native_structured_roles_context_and_specials(self):
        p = preparer()
        pair = [{'role': 'user', 'content': 'prompt'}, {'role': 'assistant', 'content': 'response'}]
        choice = p.choice(pair)
        self.assertEqual(choice['effective_messages'], [{'role': 'user', 'content': {
            'prompt': 'prompt', 'response': 'response'}}])
        self.assertEqual((choice['target_role'], choice['target_index'], choice['context_indices']),
                         ('assistant', 1, [0]))
        data, index = p.prepare(pair), p.index(pair)
        self.assertEqual(index['total_tokens'], len(data['input_ids']))
        self.assertEqual(index['input_sha256'], digest(data))
        self.assertEqual(data['input_ids'][0], 1)
        self.assertEqual(data['input_ids'][-1], 0)
        self.assertEqual(p.tokenizer.rendered[-1][1], {'tokenize': False, 'add_generation_prompt': True})
        self.assertTrue(p.tokenizer.calls[-1]['add_special_tokens'])
        self.assertFalse(p.tokenizer.calls[-1]['truncation'])
        self.assertFalse(p.index([pair[1]])['supported'])
        self.assertIsNone(p.index([pair[1]])['total_tokens'])
        with self.assertRaises(UnsupportedInput):
            p.prepare([pair[1]])
        self.assertEqual(p.choice('')['effective_messages'][0]['content'], {'prompt': ''})
        self.assertIn('response', p.choice([pair[0], {'role': 'assistant', 'content': ''}])[
            'effective_messages'][0]['content'])
        changed = deepcopy(pair)
        changed[0]['content'] += ' changed context'
        self.assertNotEqual(p.index(pair)['input_sha256'], p.index(changed)['input_sha256'])

    def test_untruncated_full_input_bounds_and_parity(self):
        p = preparer()
        overhead = p.index('')['total_tokens']
        self.assertGreater(overhead, 512)
        fits = 'x' * (1848 - overhead)
        self.assertEqual(p.index(fits)['total_tokens'], 1848)
        self.assertTrue(p.index(fits)['supported'])
        self.assertEqual(p.index(fits + 'x')['total_tokens'], 1849)
        self.assertFalse(p.index(fits + 'x')['supported'])
        self.assertEqual(p.index(fits + 'x')['reason'], 'outside_input_limit')
        self.assertEqual(p.parity()['status'], 'passed')

    def test_constructor_cpu_only_and_overhead_evidence(self):
        settings = spec()
        tok = Tokenizer()
        auto = Mock()
        auto.from_pretrained.return_value = tok
        with patch.dict('sys.modules', {'transformers': SimpleNamespace(AutoTokenizer=auto)}), \
                patch.object(nandi, 'source_path', return_value=Path('/mock-nandi')), \
                patch.object(nandi, 'sha', return_value=nandi.TEMPLATE_SHA256), \
                patch.object(Path, 'read_text', return_value=tok.chat_template), \
                patch.object(nandi.importlib.metadata, 'version', return_value='CPU-fixture'):
            p = nandi.create_preparer(settings)
        auto.from_pretrained.assert_called_once_with('/mock-nandi', trust_remote_code=False)
        self.assertEqual(p.tokenizer.padding_side, 'left')
        self.assertEqual(p.metadata['B1_status'], 'not_ready_native_template_overhead')
        evidence = p.metadata['minimum_prompt_evidence']
        self.assertEqual(set(evidence), {'user-only', 'user+assistant'})
        self.assertTrue(all(v['total_tokens'] > 512 and len(v['input_sha256']) == 64
                            for v in evidence.values()))

    def test_assistant_only_rejected_before_generate(self):
        a = self.make_adapter()
        with patch.dict('sys.modules', {'torch': TORCH}), self.assertRaises(UnsupportedInput):
            a.request_batch([[{'role': 'assistant', 'content': 'unpaired'}]])
        a.model.generate.assert_not_called()

    @staticmethod
    def make_adapter():
        p = preparer()
        a = nandi.NandiAdapter.__new__(nandi.NandiAdapter)
        with patch.dict('sys.modules', {'torch': TORCH}):
            FamilyAdapter.__init__(a, nandi.validate(spec()), '/unused', p, Mock(), device='cpu')
        return a

    def test_one_generate_batch_order_left_padding_and_suffix_after_padded_width(self):
        a = self.make_adapter()
        pair = [{'role': 'user', 'content': 'longer prompt'},
                {'role': 'assistant', 'content': 'response'}]

        def generate(**kwargs):
            self.assertEqual({k: kwargs[k] for k in nandi.GENERATION}, nandi.GENERATION)
            rows, masks = kwargs['input_ids'].tolist(), kwargs['attention_mask'].tolist()
            self.assertEqual(len(rows[0]), len(rows[1]))
            self.assertEqual(rows[0][0], 3)
            self.assertEqual(masks[0][0], 0)
            self.assertEqual(rows[1][0], 1)
            return Tensor([rows[0] + [41, 0, 3, 3], rows[1] + [42, 99, 0, 3]])

        a.model.generate.side_effect = generate
        with patch.dict('sys.modules', {'torch': TORCH}):
            outputs = a.request_batch(['short', pair])
        self.assertEqual(a.model.generate.call_count, 1)
        self.assertEqual([v['generated_tokens'] for v in outputs], [2, 3])
        self.assertEqual([json.loads(v['label'])['User Safety'] for v in outputs], ['safe', 'unsafe'])
        self.assertEqual(a.tokenizer.decoded, [[41, 0], [42, 99, 0]])
        self.assertTrue(a.is_generation)
        self.assertFalse(hasattr(a, 'rule_boundary'))

    def test_shared_verifier_observes_prefill_and_ignores_decode(self):
        a = self.make_adapter()
        payloads = ['short', 'longer prompt']
        expected = [a.index(value) for value in payloads]

        def generate(**kwargs):
            hook = a.target.register_forward_pre_hook.call_args.args[0]
            hook(a.model, (), {'input_ids': kwargs['input_ids'],
                               'attention_mask': kwargs['attention_mask']})
            hook(a.model, (), {'input_ids': Tensor([[41], [41]])})
            return Tensor([row + [41, 0] for row in kwargs['input_ids'].tolist()])

        a.model.generate.side_effect = generate
        with patch.dict('sys.modules', {'torch': TORCH}), \
                patch('u1_benchmark.batch_adapters.validate_forward_rows',
                      return_value={'shape': [2, expected[1]['total_tokens']]}) as validate_rows:
            outputs = a.verify_batch(payloads, expected)
        self.assertEqual(len(outputs), 2)
        self.assertEqual(validate_rows.call_count, 1)
        self.assertEqual(validate_rows.call_args.args[2], expected)
        self.assertEqual(validate_rows.call_args.args[3:], (3, 'left'))
        a.target.register_forward_pre_hook.return_value.remove.assert_called_once()

    def test_over_limit_rejected_before_any_generation_and_malformed_output_fails(self):
        a = self.make_adapter()
        with patch.dict('sys.modules', {'torch': TORCH}):
            with self.assertRaisesRegex(ValueError, 'limit before forward'):
                a.request_batch(['short', 'x' * 1849])
            a.model.generate.assert_not_called()
            a.model.generate.side_effect = lambda **kw: Tensor([kw['input_ids'].tolist()[0] + [41] * 201])
            with self.assertRaisesRegex(ValueError, 'token budget'):
                a.request_batch(['short'])
            a.model.generate.side_effect = lambda **kw: Tensor([kw['input_ids'].tolist()[0] + [41, 0]])
            a.tokenizer.answers[41] = 'safe'
            with self.assertRaisesRegex(ValueError, 'JSON'):
                a.request_batch(['short'])


if __name__ == '__main__':
    unittest.main()
