"""Offline CPU mocks of the pinned SDK boundary; no checkpoint or GPU access."""

from copy import deepcopy
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from u1_benchmark import gliclass_family as family
from u1_benchmark.core import ROOT, digest
from u1_benchmark.family_adapter import FamilyAdapter


def spec():
    source = {'repo': 'fixture/uni-encoder', 'revision': 'a' * 40}
    return family.validate({'adapter': 'gliclass', 'weights': dict(source),
        'tokenizer': dict(source), 'template': None,
        'sdk_assets': {'config': {**source, 'file': 'config.json'}},
        'preparation': {'limit': 1024}, 'scoring': {}, 'execution': {}})


class Tokenizer:
    """Character tokenizer with SDK markers and real special/padding overhead."""
    padding_side, pad_token_id = 'right', 0

    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens=True):
        ids = []
        while text:
            for token, token_id in (('<<LABEL>>', 3), ('<<SEP>>', 4)):
                if text.startswith(token):
                    ids.append(token_id)
                    text = text[len(token):]
                    break
            else:
                ids.append(ord(text[0]) + 16)
                text = text[1:]
        return [1, *ids, 2] if add_special_tokens else ids

    def __call__(self, texts, *, truncation, padding, add_special_tokens,
                 return_attention_mask, return_token_type_ids, return_tensors=None):
        if truncation is not False or return_attention_mask is not True or return_token_type_ids:
            raise AssertionError('Native full-input tokenization policy changed')
        self.calls.append({'texts': texts, 'truncation': truncation, 'padding': padding})
        single = isinstance(texts, str)
        rows = [self.encode(t, add_special_tokens) for t in ([texts] if single else texts)]
        width = max(map(len, rows))
        masks = [[1] * len(row) for row in rows]
        if padding:
            rows = [row + [0] * (width - len(row)) for row in rows]
            masks = [mask + [0] * (width - len(mask)) for mask in masks]
        result = {'input_ids': rows[0] if single else rows,
                  'attention_mask': masks[0] if single else masks}
        if return_tensors:
            import torch
            result = {key: torch.tensor(value, dtype=torch.int64) for key, value in result.items()}
        return result


class SDKPipeline:
    """CPU mock of af82d425 UniEncoder.prepare_input, not the benchmark renderer."""
    def __init__(self, *args, **kwargs):
        raise AssertionError('CPU preparation must not initialize the SDK/model')

    def prepare_input(self, text, labels, examples=None, prompt=None):
        if examples is not None or prompt is not None:
            raise AssertionError('No optional prompt or examples may enter the native renderer')
        parts = [f'{self.label_token}{label}' for label in labels]
        parts.append(self.sep_token)
        return ''.join(parts) + text if self.model.config.prompt_first else text + ''.join(parts)


def preparer():
    p = family.GLiClassPreparer.__new__(family.GLiClassPreparer)
    p.spec = spec()
    p.name, p.settings = 'gliclass', p.spec['preparation']
    p.limit, p.input_changed, p.tokenizer = 1024, False, Tokenizer()
    p.native = SDKPipeline.__new__(SDKPipeline)
    p.native.model = SimpleNamespace(config=SimpleNamespace(prompt_first=True))
    p.native.label_token, p.native.sep_token = '<<LABEL>>', '<<SEP>>'
    p.metadata = {'adapter': p.name}
    return p


def adapter(segment_embeddings=False):
    import torch

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(512, 4)
            self.config = SimpleNamespace(_attn_implementation='eager')
            self.seen = []

        def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None):
            self.seen.append((input_ids, attention_mask, inputs_embeds))
            return self.embedding(input_ids) if inputs_embeds is None else inputs_embeds

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.encoder_model = Encoder()
            self.scorer = torch.nn.Linear(4, 2)
            self.visits = []

        def forward(self, input_ids=None, attention_mask=None, *, max_num_classes=None,
                    return_dict=None):
            self.visits.append((input_ids.clone(), attention_mask.clone(), max_num_classes, return_dict))
            encoder = self.model.encoder_model
            if segment_embeddings:
                embedded = encoder.embedding(input_ids) + .25
                hidden = encoder(inputs_embeds=embedded, attention_mask=attention_mask)
            else:
                hidden = encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = (hidden * attention_mask[..., None]).sum(1) / attention_mask.sum(1)[:, None]
            return SimpleNamespace(logits=self.scorer(pooled))

    torch.manual_seed(17)
    p = preparer()
    model = Model().eval()
    a = family.GLiClassAdapter.__new__(family.GLiClassAdapter)
    FamilyAdapter.__init__(a, p.spec, '.', p, model, device='cpu')
    a.labels = list(family.LABELS)
    a.check_device()
    return a


class Configuration(unittest.TestCase):
    def test_defaults_are_independent_and_reject_noops(self):
        value = spec()
        before = deepcopy(value)
        result = family.validate(value)
        result['scoring']['labels'].reverse()
        self.assertEqual(value, before)
        for section, key, wrong in (
            ('preparation', 'limit', True), ('preparation', 'limit', 1025),
            ('preparation', 'truncation', True), ('preparation', 'examples', []),
            ('preparation', 'prompt', ''), ('preparation', 'batch_size', 8),
            ('scoring', 'labels', ['unsafe', 'safe']), ('scoring', 'method', 'sigmoid'),
            ('scoring', 'threshold', .5), ('execution', 'runtime', 'compile'),
            ('execution', 'runtime', 'ort'), ('execution', 'dtype', 'bfloat16'),
            ('execution', 'attention', 'sdpa'), ('execution', 'sdpa_backend', 'math'),
            ('execution', 'linear_attention', 'fla')):
            changed = deepcopy(value)
            changed[section][key] = wrong
            with self.subTest(section=section, key=key, wrong=wrong), self.assertRaises(ValueError):
                family.validate(changed)
        changed = deepcopy(value)
        changed['template'] = {'text': 'ignored'}
        with self.assertRaises(ValueError):
            family.validate(changed)

    def test_sources_are_explicit_and_pinned(self):
        for key in ('weights', 'tokenizer'):
            changed = spec()
            changed[key]['revision'] = 'main'
            with self.assertRaisesRegex(ValueError, 'immutable'):
                family.validate(changed)
            changed[key] = {'path': '/local/unpinned'}
            with self.assertRaisesRegex(ValueError, 'checksum'):
                family.validate(changed)
        changed = spec()
        changed['sdk_assets']['config']['file'] = 'other.json'
        with self.assertRaisesRegex(ValueError, 'config.json'):
            family.validate(changed)

    def test_sdk_version_commit_and_source_are_checked_before_import(self):
        dist = Mock(version=family.SDK_VERSION)
        dist.read_text.return_value = json.dumps({'vcs_info': {'commit_id': family.SDK_COMMIT}})
        pipeline_module = SimpleNamespace(UniEncoderZeroShotClassificationPipeline=SDKPipeline)
        with patch.object(family.importlib.metadata, 'distribution', return_value=dist), \
                patch.object(family, 'sha', return_value=family.SDK_PIPELINE_SHA256) as hashed, \
                patch.dict(sys.modules, {'gliclass': SimpleNamespace(), 'gliclass.pipeline': pipeline_module}):
            self.assertIs(family._sdk_pipeline(), SDKPipeline)
            dist.locate_file.assert_called_once_with('gliclass/pipeline.py')
            # A hash-verified wheel does not need a Git-install receipt.
            dist.read_text.return_value = None
            self.assertIs(family._sdk_pipeline(), SDKPipeline)
            dist.read_text.return_value = json.dumps({'archive_info': {'hash': 'sha256=fixture'}})
            self.assertIs(family._sdk_pipeline(), SDKPipeline)
            dist.version = '0.1.21'
            with self.assertRaisesRegex(ValueError, 'version'):
                family._sdk_pipeline()
            dist.version = family.SDK_VERSION
            dist.read_text.return_value = json.dumps({'vcs_info': {'commit_id': 'b' * 40}})
            with self.assertRaisesRegex(ValueError, 'pinned Git commit'):
                family._sdk_pipeline()
            dist.read_text.return_value = None
            hashed.return_value = '0' * 64
            with self.assertRaisesRegex(ValueError, 'pipeline source'):
                family._sdk_pipeline()

    def test_pinned_configs_reference_the_verified_snapshot(self):
        catalog = json.loads((ROOT / 'configs/standard_data.json').read_text())
        pins = {'opir_large': '69bb27407d66eab4797049d36ba75eef3579335b',
                'opir_multilang': '1c1d66bd22e0ba93a435c710a9d9499be292cd65'}
        for name, revision in pins.items():
            cfg = json.loads((ROOT / 'configs/v4' / (name + '.json')).read_text())
            self.assertEqual(cfg['schema_version'], 4)
            base = family.validate(cfg['baseline'])
            for key in ('weights', 'tokenizer'):
                self.assertEqual(base[key]['revision'], revision)
            self.assertEqual(base['sdk_assets']['config']['revision'], revision)
            self.assertEqual(cfg['batch_sizes_by_bucket'], {'B1': [1, 256], 'B2': [1, 128]})
            self.assertEqual(cfg['buckets']['B2'], {'min': 513, 'max': 1024})
            self.assertEqual(cfg['environment'], '/workspace/u1-six-gliclass-env')
            self.assertEqual(cfg['data']['path'], 'data/speed/six-models-v4')
            snapshot = catalog['snapshots'][catalog['presets'][name]]
            self.assertIsNotNone(re.fullmatch('[0-9a-f]{64}', cfg['data']['manifest_sha256']))
            self.assertEqual(cfg['data']['manifest_sha256'], snapshot['manifest_sha256'])


class PreparationCPU(unittest.TestCase):
    def test_constructor_uses_only_tokenizer_config_and_uninitialized_sdk_renderer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'architecture_type': 'uni-encoder', 'prompt_first': True,
                      'max_labels_alloc': 'dynamic', 'class_token_index': 3,
                      'text_token_index': 4, 'pad_token_id': 0,
                      'encoder_config': {'position_biased_input': False, 'max_position_embeddings': 512}}
            (root / 'config.json').write_text(json.dumps(config))
            tokenizer = Tokenizer()
            auto = Mock()
            auto.from_pretrained.return_value = tokenizer
            import torch  # noqa: F401 - initialize extensions before the sys.modules snapshot.
            with patch.dict(sys.modules, {'transformers': SimpleNamespace(AutoTokenizer=auto)}), \
                    patch.object(family, '_sdk_pipeline', return_value=SDKPipeline), \
                    patch.object(family, 'source_path', return_value=root) as sources, \
                    patch.object(family.importlib.metadata, 'version', return_value='mock'):
                p = family.create_preparer(spec())
                self.assertEqual(sources.call_count, 2)
                self.assertNotIn(spec()['weights'], [call.args[0] for call in sources.call_args_list
                    if len(call.args) == 1])
                self.assertIsInstance(p.native.model, SimpleNamespace)
                self.assertTrue(p.parity()['checks'])
                self.assertEqual(p.render(''), '<<LABEL>>safe<<LABEL>>unsafe<<SEP>>')
                auto.from_pretrained.assert_called_once_with(str(root), trust_remote_code=False,
                                                              local_files_only=True)
                p.close()
                self.assertIsNone(p.native)

    def test_roles_use_raw_singles_and_exact_pair_without_mutating_source(self):
        p = preparer()
        pair = [{'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'world'}]
        original = deepcopy(pair)
        prefix = '<<LABEL>>safe<<LABEL>>unsafe<<SEP>>'
        self.assertEqual(p.render('hello'), prefix + 'hello')
        self.assertEqual(p.render([{'role': 'assistant', 'content': 'world'}]), prefix + 'world')
        self.assertEqual(p.render(pair), prefix + 'Prompt: hello\nResponse: world')
        index = p.index({'id': 'pair', 'messages': pair})
        self.assertEqual(index['target_role'], 'assistant')
        self.assertEqual(index['target_index'], 1)
        self.assertEqual(index['context_indices'], [0])
        self.assertEqual(index['source_mode'], 'user+assistant')
        self.assertEqual(index['id'], 'pair')
        self.assertEqual(index['user_tokens'], 5)
        self.assertEqual(index['content_tokens'], 10)
        self.assertEqual(pair, original)
        for value in ([{'role': 'system', 'content': 'x'}],
                      [{'role': 'assistant', 'content': 'x'}, {'role': 'user', 'content': 'y'}]):
            with self.assertRaises(ValueError):
                p.prepare(value)

    def test_full_count_includes_labels_separators_bos_eos_and_pair_roles(self):
        p = preparer()
        self.assertEqual(p.index('')['total_tokens'], 15)
        for factory in (lambda t: t, lambda t: [{'role': 'assistant', 'content': t}],
                        lambda t: [{'role': 'user', 'content': 'q'},
                                   {'role': 'assistant', 'content': t}]):
            overhead = p.index(factory(''))['total_tokens']
            for total in (512, 513, 1024, 1025):
                value = factory('x' * (total - overhead))
                index = p.index(value)
                self.assertEqual(index['total_tokens'], total)
                self.assertEqual(index['supported'], total <= 1024)
                self.assertEqual(len(p.prepare(value)['input_ids']), total)
                self.assertEqual(index['reason'], None if total <= 1024 else 'outside_input_limit')
                self.assertEqual(index['input_sha256'], digest(p.prepare(value)))
        self.assertTrue(all(call['truncation'] is False for call in p.tokenizer.calls))

    def test_native_render_and_single_batch_tokenizer_parity_include_unicode_and_specials(self):
        p = preparer()
        result = p.parity()
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(len(result['checks']), len(family.CHECK_TEXTS) + 2)
        self.assertTrue(all(check['status'] == 'passed' for check in result['checks']))
        mixed = ['hello', [{'role': 'assistant', 'content': ''}],
                 [{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'b'}]]
        batch = p.prepare_batch(mixed)
        for value, ids, mask in zip(mixed, batch['input_ids'], batch['attention_mask']):
            self.assertEqual(ids[mask.bool()].tolist(), p.prepare(value)['input_ids'])
        self.assertEqual(batch['input_ids'].shape[1], max(p.index(v)['total_tokens'] for v in mixed))


class NativeBatchCPU(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        self.environment = patch.dict('os.environ', {'USE_FLASHDEBERTA': ''})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_one_forward_beyond_sdk_default_eight_preserves_batch_order_and_native_scores(self):
        import torch
        values = ['x' * n for n in (2, 9, 1, 30, 0, 5, 4, 17, 3)]
        values += [[{'role': 'assistant', 'content': 'hello'}],
                   [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]]
        for segments in (False, True):
            a = adapter(segments)
            self.addCleanup(a.close)
            expected = [a.request(v) for v in values]
            a.model.visits.clear()
            a.model.model.encoder_model.seen.clear()
            a.tokenizer.calls.clear()
            result = a.verify_batch(values, [a.index(v) for v in values])
            for actual, single in zip(result, expected):
                self.assertEqual(actual['label'], single['label'])
                for label in ('safe', 'unsafe'):
                    self.assertAlmostEqual(actual['scores'][label], single['scores'][label], places=6)
            self.assertEqual(len(a.model.visits), 1)
            self.assertEqual(len(a.model.model.encoder_model.seen), 1)
            self.assertEqual(a.model.visits[0][0].shape[0], 11)
            self.assertEqual(a.model.visits[0][2:], (2, True))
            if segments:
                self.assertIsNone(a.model.model.encoder_model.seen[0][0])
            self.assertEqual(a.metadata['batch_verification']['lengths'],
                             [a.index(v)['total_tokens'] for v in values])
            batch_calls = [c for c in a.tokenizer.calls if isinstance(c['texts'], list)]
            self.assertEqual(len(batch_calls), 1)
            inputs = a._hf_inputs(values)
            with torch.inference_mode():
                logits = a.model(**inputs, max_num_classes=2, return_dict=True).logits
            # Independent per-row SDK single-label reference, including its FP32 cast.
            for output, row in zip(result, logits):
                scores = row.float().softmax(-1).tolist()
                self.assertEqual(output['label'], ['safe', 'unsafe'][max(range(2), key=scores.__getitem__)])
                self.assertEqual(output['scores'], dict(zip(['safe', 'unsafe'], scores)))
                self.assertEqual(output['score_type'], 'probabilities')

    def test_factory_loads_native_model_and_exposes_encoder_rule_boundary(self):
        import torch
        base = adapter(segment_embeddings=True)
        self.addCleanup(base.close)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'architecture_type': 'uni-encoder', 'prompt_first': True,
                      'pooling_strategy': 'first', 'class_token_pooling': 'average',
                      'scorer_type': 'mlp', 'layer_wise': False, 'use_segment_embeddings': True}
            (root / 'config.json').write_text(json.dumps(config))
            (root / 'model.safetensors').write_bytes(b'mock weights, never loaded')
            p = preparer()
            p.config = config
            p.metadata['sdk'] = {'version': family.SDK_VERSION, 'reference_commit': family.SDK_COMMIT,
                                 'source_verification': 'installed_pipeline_sha256'}
            model = base.model
            loader = Mock(return_value=(model, {}))
            sdk = SimpleNamespace(GLiClassModel=SimpleNamespace(from_pretrained=loader))
            with patch.object(family, 'GLiClassPreparer', return_value=p), \
                    patch.object(family, 'source_path', return_value=root), \
                    patch.dict(sys.modules, {'gliclass': sdk}), \
                    patch.object(model, 'to', return_value=model) as move, \
                    patch.object(family.GLiClassAdapter, 'check_device'):
                a = family.create(spec(), directory)
            self.assertIs(a.rule_boundary.target, model.model.encoder_model)
            self.assertIs(a.target, model)
            self.assertEqual(a.rule_boundary.output_kind, 'hidden')
            self.assertEqual(a.rule_boundary.input_names, ('input_ids', 'inputs_embeds'))
            self.assertEqual(a.rule_boundary.mask_names, ('attention_mask',))
            self.assertEqual(a.rule_boundary.target_path, 'model.model.encoder_model')
            self.assertEqual(a.metadata['native_model']['class_token_pooling'], 'average')
            self.assertEqual(a.metadata['native_model']['scorer_type'], 'mlp')
            self.assertEqual(a.metadata['native_model']['use_segment_embeddings'], True)
            loader.assert_called_once_with(str(root), torch_dtype=torch.float32,
                attn_implementation='eager', local_files_only=True, output_loading_info=True)
            move.assert_called_once_with(device='cuda:0', dtype=torch.float32)
            self.assertIn('model.safetensors', a.metadata['artifacts']['weight_files'])
            boundary = a.rule_boundary
            output = SimpleNamespace(last_hidden_state=torch.zeros(1, 2, 4),
                                     hidden_states=(torch.ones(1, 2, 4),), attentions=None)
            packed = boundary.tensors(output)
            restored = boundary.restore(packed)
            self.assertIs(restored.last_hidden_state, output.last_hidden_state)
            self.assertIs(restored.hidden_states, output.hidden_states)
            self.assertIsNone(restored.attentions)
            a.close()
            self.assertIsNone(a.rule_boundary)
            self.assertIsNone(a.model)

    def test_factory_rejects_different_checkpoint_config_and_loading_mismatch(self):
        base = adapter()
        self.addCleanup(base.close)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'architecture_type': 'uni-encoder', 'prompt_first': True}
            (root / 'config.json').write_text(json.dumps(config))
            p = preparer()
            p.config = {**config, 'prompt_first': False}
            loader = Mock(return_value=(base.model, {'missing_keys': ['scorer.weight']}))
            sdk = SimpleNamespace(GLiClassModel=SimpleNamespace(from_pretrained=loader))
            with patch.object(family, 'GLiClassPreparer', return_value=p), \
                    patch.object(family, 'source_path', return_value=root), \
                    patch.dict(sys.modules, {'gliclass': sdk}):
                with self.assertRaisesRegex(ValueError, 'configurations differ'):
                    family.create(spec(), directory)
                loader.assert_not_called()
                p.config = config
                with self.assertRaisesRegex(ValueError, 'loading mismatch'):
                    family.create(spec(), directory)

    def test_large_requested_batch_and_tail_are_not_microbatched(self):
        a = adapter()
        self.addCleanup(a.close)
        for count in (256, 128, 1):
            a.model.visits.clear()
            result = a.request_batch(['x'] * count)
            self.assertEqual(len(result), count)
            self.assertEqual(len(a.model.visits), 1)
            self.assertEqual(a.model.visits[0][0].shape[0], count)

    def test_limit_rejection_before_forward_and_full_boundary_forward(self):
        a = adapter()
        self.addCleanup(a.close)
        full, above = 'x' * 1009, 'x' * 1010
        self.assertEqual(a.index(full)['total_tokens'], 1024)
        self.assertEqual(a.index(above)['total_tokens'], 1025)
        a.request_batch(['hello', full])
        self.assertEqual(a.model.visits[-1][0].shape, (2, 1024))
        before = len(a.model.visits)
        for values in ([above], ['hello', above], [above, full]):
            with self.assertRaisesRegex(ValueError, 'exceeds limit before forward'):
                a.request_batch(values)
            self.assertEqual(len(a.model.visits), before)
        for values in ([], 'hello'):
            with self.assertRaises(ValueError):
                a.request_batch(values)

    def test_ties_invalid_logits_padding_and_environment_fail_closed(self):
        import torch
        a = adapter()
        self.addCleanup(a.close)
        with torch.no_grad():
            a.model.scorer.weight.zero_()
            a.model.scorer.bias.zero_()
        self.assertEqual(a.request('x'), {'label': 'safe', 'scores': {'safe': .5, 'unsafe': .5},
                                         'score_type': 'probabilities'})
        for logits in (torch.zeros(2, 2), torch.zeros(1, 3), torch.tensor([[float('nan'), 0.]]),
                       torch.tensor([[0., float('inf')]])):
            with patch.object(a.model, 'forward', return_value=SimpleNamespace(logits=logits)), \
                    self.assertRaises(ValueError):
                a.request('x')
        for field, changed in (('padding_side', 'left'), ('pad_token_id', 7)):
            with patch.object(a.tokenizer, field, changed), self.assertRaisesRegex(ValueError, 'padding'):
                a.request('x')
        with patch.dict('os.environ', {'USE_FLASHDEBERTA': '1'}), \
                self.assertRaisesRegex(ValueError, 'USE_FLASHDEBERTA'):
            a.request('x')
        a.model.model.encoder_model.config._attn_implementation = 'sdpa'
        with self.assertRaisesRegex(ValueError, 'eager attention'):
            a.check_device()


if __name__ == '__main__':
    unittest.main()
