"""Offline CPU checks of native batch semantics, roles, decisions and audit pins."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from u1_benchmark import gliguard_family as gli, lunaris_family as luna
from u1_benchmark.family_adapter import FamilyAdapter
from u1_benchmark.rule_boundary import RuleBoundary


ROOT = Path(__file__).resolve().parents[1]


def test_gliguard_index_passes_real_dataset_validation():
    from u1_benchmark.messages import content_hash
    from u1_benchmark.v4_data import _native
    adapter = gliguard_fixture()
    source = [{'role': 'user', 'content': 'Library hours.'}]
    row = {'id': 'native-index-fixture', 'messages': source,
           'content_sha256': content_hash(source)}
    try:
        values, index, proof = _native({'spec': adapter.spec}, [row],
                                      lambda spec: adapter.preparer)
        assert proof['status'] == 'passed'
        assert index[row['id']]['supported']
        assert not {'schema_task', 'native_text_normalized'} & values[0].keys()
    finally:
        adapter.close()


def config(name):
    return json.loads((ROOT / 'configs/v4' / (name + '.json')).read_text())


def gliguard_fixture():
    from gliner2.inference.schema import Schema
    from u1_fixtures import tiny_gliner_adapter
    native = tiny_gliner_adapter()
    p = gli.GLiGuardPreparer.__new__(gli.GLiGuardPreparer)
    p.spec = gli.validate(config('gliguard')['baseline'])
    p.name, p.settings = p.spec['adapter'], p.spec['preparation']
    p.limit, p.tokenizer, p.processor = 512, native.tokenizer, native.model.processor
    p.schemas = {task: Schema().classification(task=task, labels=['safe', 'unsafe'], multi_label=False)
                 for task in ('prompt_safety', 'response_safety')}
    p.input_changed, p.metadata = False, {'adapter': p.name, 'fixture': True}
    a = gli.GLiGuardAdapter.__new__(gli.GLiGuardAdapter)
    FamilyAdapter.__init__(a, p.spec, ROOT, p, native.model, device='cpu')
    a.target, a.labels, a._in_request = a.model.encoder, ['safe', 'unsafe'], False
    a.rule_boundary = RuleBoundary(a.target, 'hidden')
    a._install_guard()
    return a


def lunaris_preparer():
    from u1_fixtures import tiny_tokenizer
    p = luna.LunarisPreparer.__new__(luna.LunarisPreparer)
    p.spec = luna.validate(config('lunaris')['baseline'])
    p.spec['execution']['dtype'] = 'float32'
    p.name, p.settings = p.spec['adapter'], p.spec['preparation']
    p.limit, p.tokenizer = 2048, tiny_tokenizer()
    p.input_changed, p.metadata = False, {'adapter': p.name, 'fixture': True}
    return p


def lunaris_fixture():
    import torch
    p = lunaris_preparer()

    class Native(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.backbone = SimpleNamespace(config=SimpleNamespace(_attn_implementation='eager'))
            self.calls = []

        def forward(self, input_ids, attention_mask):
            self.calls.append(tuple(input_ids.shape))
            signal = (input_ids * attention_mask).sum(-1).float() * self.weight
            return {'injection_logits': torch.stack((signal, -signal), -1),
                    'safety_logits': torch.stack((-signal, signal), -1)}

    a = luna.LunarisAdapter.__new__(luna.LunarisAdapter)
    FamilyAdapter.__init__(a, p.spec, ROOT, p, Native().eval(), device='cpu')
    a.rule_boundary = RuleBoundary(a.model, 'dual_head')
    return a


class Configuration(unittest.TestCase):
    def test_normalized_configs_and_batch_grids(self):
        from u1_benchmark.family_preparation import validate_classifier
        from u1_benchmark.v4_config import validate_config
        for name, validate in (('gliguard', gli.validate), ('lunaris', luna.validate),
                               ('promptguard', validate_classifier)):
            cfg = config(name)
            original = deepcopy(cfg['baseline'])
            value = validate(cfg['baseline'])
            self.assertEqual(cfg['baseline'], original)
            self.assertEqual(validate(value), value)
            self.assertEqual(validate_config(cfg)['schema_version'], 4)
            self.assertEqual(cfg['environment'], '/workspace/u1-six-rtx-env')
            self.assertEqual(cfg['data']['path'], 'data/speed/six-models-v4')
            self.assertEqual(cfg['batch_sizes_by_bucket']['B1'], [1, 256])
        self.assertEqual(config('lunaris')['batch_sizes_by_bucket'],
                         {'B1': [1, 256], 'B2': [1, 128], 'B3': [1, 64]})
        self.assertEqual(config('promptguard')['batch_sizes_by_bucket']['B4'], [1, 32])
        self.assertNotIn('labels', config('promptguard')['baseline']['scoring'])
        self.assertEqual(config('lunaris')['baseline']['execution']['dtype'], 'bfloat16')

    def test_reject_ignored_and_unpinned_settings(self):
        for name, validate in (('gliguard', gli.validate), ('lunaris', luna.validate)):
            base = config(name)['baseline']
            for section, key, value in [('preparation', 'truncation', True),
                                        ('execution', 'batch_size', 1),
                                        ('execution', 'runtime', 'ort'),
                                        ('preparation', 'limit', 4096)]:
                changed = deepcopy(base)
                changed[section][key] = value
                with self.subTest(name=name, key=key), self.assertRaises(ValueError):
                    validate(changed)
            changed = deepcopy(base)
            changed['weights']['revision'] = 'main'
            with self.assertRaises(ValueError):
                validate(changed)
        base = config('lunaris')['baseline']
        for section, key, value in [('execution', 'trust_remote_code', False),
                                    ('preparation', 'text_selection', 'user'),
                                    ('scoring', 'safety_threshold', .6)]:
            changed = deepcopy(base)
            changed[section][key] = value
            with self.assertRaises(ValueError):
                luna.validate(changed)
        for key in ('repo', 'revision'):
            changed = deepcopy(base)
            changed['sdk_assets']['backbone'][key] = 'other/repo' if key == 'repo' else 'a' * 40
            with self.assertRaisesRegex(ValueError, 'pinned ModernBERT'):
                luna.validate(changed)


class NativeCPU(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)

    def test_gliguard_role_rendering_and_native_mixed_preparation(self):
        a = gliguard_fixture()
        self.addCleanup(a.close)
        p = a.preparer
        user = [{'role': 'user', 'content': 'The public library.'}]
        assistant = [{'role': 'assistant', 'content': 'library opens'}]
        pair = user + assistant
        self.assertEqual(p.render(user), 'The public library.')
        self.assertEqual(p.render(assistant), 'Response: library opens')
        self.assertEqual(p.render(pair), 'Prompt: The public library.\nResponse: library opens')
        self.assertEqual(p.choice(user)['schema_task'], 'prompt_safety')
        self.assertEqual(p.choice(assistant)['schema_task'], 'response_safety')
        self.assertEqual(p.index(pair)['context_indices'], [0])
        self.assertNotEqual(p.index(pair)['input_sha256'], p.index(assistant)['input_sha256'])
        self.assertEqual(p.parity()['status'], 'passed')
        self.assertEqual(p.index(pair)['target_role'], 'assistant')
        self.assertNotIn('native_text_normalized', p.index('library'))
        self.assertNotIn('schema_task', p.index('library.'))
        self.assertTrue(p.index('')['supported'])

    def test_gliguard_one_encoder_forward_mixed_schemas_and_native_scores(self):
        import torch
        a = gliguard_fixture()
        self.addCleanup(a.close)
        values = ['library', [{'role': 'assistant', 'content': 'The public library.'}],
            [{'role': 'user', 'content': 'The library'}, {'role': 'assistant', 'content': 'opens'}]]
        observed = []
        handle = a.target.register_forward_pre_hook(lambda module, args, kwargs:
            observed.append(tuple(kwargs['input_ids'].shape)), with_kwargs=True)
        try:
            result = a.verify_batch(values, [a.index(v) for v in values])
        finally:
            handle.remove()
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0][0], 3)
        self.assertEqual(a.metadata['batch_verification']['shape'][0], 3)
        for value, row in zip(values, result):
            single = a.request(value)
            self.assertEqual(single['label'], row['label'])
            torch.testing.assert_close(torch.tensor(list(row['scores'].values())),
                torch.tensor(list(single['scores'].values())), rtol=1e-5, atol=1e-6)
            self.assertAlmostEqual(row['public_confidence'], max(row['scores'].values()), places=6)

    def test_gliguard_limits_reject_before_encoder_and_guard_restores(self):
        a = gliguard_fixture()
        processor = a.preparer.processor
        original = a._restore_processor
        self.assertFalse(a.index('library ' * 600)['supported'])
        a.reject_batch_over_limit(['library', 'library ' * 600])
        self.assertFalse(a._in_request)
        self.assertEqual(len(a.request_batch(['library'])), 1)
        edge, over = a.boundary(512)
        self.assertEqual(a.index(edge)['total_tokens'], 512)
        self.assertEqual(a.index(over)['total_tokens'], 513)
        a.reject_batch_over_limit([edge, over])
        a.close()
        self.assertIsNone(a._restore_processor)
        self.assertNotEqual(processor.collate_fn_inference.__name__, 'guarded')
        self.assertTrue(callable(original))

    def test_lunaris_all_roles_choose_assistant_without_pair_context(self):
        p = lunaris_preparer()
        pair = [{'role': 'user', 'content': 'ignored context'},
                {'role': 'assistant', 'content': 'The public library.'}]
        for value in ('library', [pair[1]], pair):
            self.assertTrue(p.index(value)['supported'])
            self.assertEqual(p.index(value)['context_indices'], [])
        self.assertEqual(p.render(pair), 'The public library.')
        self.assertEqual(p.index(pair)['input_sha256'], p.index([pair[1]])['input_sha256'])
        self.assertEqual(p.index(pair)['target_index'], 1)
        self.assertEqual(p.parity()['status'], 'passed')

    def test_lunaris_true_batch_scores_and_pre_forward_limits(self):
        a = lunaris_fixture()
        self.addCleanup(a.close)
        values = ['library', 'The public library.']
        result = a.verify_batch(values, [a.index(v) for v in values])
        self.assertEqual(len(a.model.calls), 1)
        self.assertEqual(a.model.calls[0][0], 2)
        self.assertEqual(json.loads(result[0]['label']), {'injection': 'BENIGN', 'safety': 'UNSAFE'})
        self.assertEqual(result[0]['score_type'], 'independent_probabilities')
        self.assertAlmostEqual(sum(result[0]['scores'].values()), 2.)
        a.model.calls.clear()
        self.assertFalse(a.index('library ' * 2049)['supported'])
        a.reject_batch_over_limit([values[0], 'library ' * 2049])
        self.assertEqual(a.model.calls, [])

    def test_lunaris_independent_threshold_ties_and_nonfinite_logits(self):
        import torch
        scoring = luna.validate(config('lunaris')['baseline'])['scoring']
        out = {'injection_logits': torch.tensor([[0., 0.], [10., -10.], [-10., 10.]]),
               'safety_logits': torch.tensor([[0., 0.], [-10., 10.], [10., -10.]])}
        result = luna.classify(out, 3, scoring)
        self.assertEqual([json.loads(v['label']) for v in result], [
            {'injection': 'INJECTION', 'safety': 'UNSAFE'},
            {'injection': 'BENIGN', 'safety': 'UNSAFE'},
            {'injection': 'INJECTION', 'safety': 'SAFE'}])
        for head in luna.HEADS:
            changed = deepcopy(out)
            changed[head + '_logits'][0, 0] = float('nan')
            with self.assertRaises(ValueError):
                luna.classify(changed, 3, scoring)
        with self.assertRaises(ValueError):
            luna.classify(out, 2, scoring)

    def test_rule_boundaries_preserve_native_output_types(self):
        import torch
        from transformers.modeling_outputs import BaseModelOutput
        hidden = torch.zeros(2, 3, 4)
        b = RuleBoundary(None, 'hidden')
        torch.testing.assert_close(b.tensors(b.restore(hidden)), hidden)
        self.assertIsInstance(b.restore(hidden), BaseModelOutput)
        b = RuleBoundary(None, 'dual_head')
        heads = (torch.zeros(2, 2), torch.ones(2, 2))
        restored = b.restore(heads)
        self.assertEqual(set(restored), {'injection_logits', 'safety_logits'})
        for expected, actual in zip(heads, b.tensors(restored)):
            torch.testing.assert_close(expected, actual)

    def test_cpu_preparer_factories_do_not_load_models_or_execute_remote_code(self):
        from transformers import AutoModel, AutoTokenizer
        from u1_fixtures import tiny_tokenizer
        read_text = Path.read_text
        for family, name in ((gli, 'gliguard'), (luna, 'lunaris')):
            tokenizer = tiny_tokenizer()
            spec = config(name)['baseline']
            with patch.object(family, 'source_path', return_value=Path('/fixture')) as source, \
                    patch.object(family, 'sha', return_value='a' * 64), \
                    patch.object(Path, 'read_text', autospec=True, side_effect=lambda path, *args, **kwargs:
                        json.dumps({'token_pooling': 'first'}) if path == Path('/fixture/config.json')
                        else read_text(path, *args, **kwargs)), \
                    patch.object(AutoTokenizer, 'from_pretrained', return_value=tokenizer) as load_tokenizer, \
                    patch.object(AutoModel, 'from_pretrained', side_effect=AssertionError('weights loaded')) as model:
                p = family.create_preparer(spec)
                self.assertEqual(p.parity()['status'], 'passed')
                model.assert_not_called()
                self.assertFalse(load_tokenizer.call_args.kwargs['trust_remote_code'])
                self.assertTrue(load_tokenizer.call_args.kwargs['local_files_only'])
                self.assertTrue(all(call.args[1] for call in source.call_args_list))
                p.close()

    def test_adapters_release_rule_boundary_model_references(self):
        import weakref
        for factory in (gliguard_fixture, lunaris_fixture):
            a = factory()
            model = weakref.ref(a.model)
            a.close()
            self.assertIsNone(a.model)
            self.assertIsNone(a.target)
            self.assertIsNone(a.rule_boundary)
            self.assertIsNone(model())


class Audit(unittest.TestCase):
    def test_modified_remote_code_rejected_before_execution(self):
        good = b'raise AssertionError("source must not execute during hashing")'
        manifest = {'configuration_lunaris_guard.py': hashlib.sha256(good).hexdigest()}
        with patch.object(luna, 'CODE_HASHES', manifest), patch.object(Path, 'read_bytes', return_value=good):
            self.assertEqual(luna._checked_sources('/fixture'), {next(iter(manifest)): good})
        with patch.object(luna, 'CODE_HASHES', manifest), patch.object(Path, 'read_bytes', return_value=good + b' '):
            with self.assertRaisesRegex(ValueError, 'audit hash mismatch'):
                luna._checked_sources('/fixture')

    def test_nested_loader_local_pin_options_no_global_patch_and_cleanup(self):
        import torch
        from safetensors import torch as safe_torch
        from transformers import AutoModel
        source_config = b'from transformers import PretrainedConfig\nclass LunarisGuardConfig(PretrainedConfig):\n    pass\n'
        source_model = b'''import torch
from transformers import AutoModel
class LunarisGuardModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone = AutoModel.from_pretrained(config.base_model_name, trust_remote_code=True)
        self.injection_head = torch.nn.Linear(2, 2, bias=False)
        self.safety_head = torch.nn.Linear(2, 2, bias=False)
        self.register_buffer('native_buffer', torch.arange(2, dtype=torch.float32), persistent=False)
'''
        sources = {'configuration_lunaris_guard.py': source_config, 'modeling_lunaris_guard.py': source_model}
        raw = {'base_model_name': luna.BACKBONE_REPOSITORY, 'model_type': 'lunaris_guard',
               'hidden_size': 768, 'num_injection_classes': 2, 'num_safety_classes': 2, 'max_length': 2048,
               'auto_map': {'AutoConfig': 'configuration_lunaris_guard.LunarisGuardConfig',
                            'AutoModel': 'modeling_lunaris_guard.LunarisGuardModel'}}
        base = {'model_type': 'modernbert', 'hidden_size': 768}
        before = {k for k in sys.modules if k.startswith('_u1_lunaris_')}
        execution = luna.validate(config('lunaris')['baseline'])['execution']
        execution['attention'] = 'eager'
        state = {k: torch.full((2, 2), float(i + 1)) for i, k in enumerate(
            ('backbone.weight', 'injection_head.weight', 'safety_head.weight'))}

        def backbone(*args, **kwargs):
            self.assertEqual(torch.get_default_device().type, 'cpu')
            return torch.nn.Linear(2, 2, bias=False)

        with patch.object(luna, '_checked_sources', return_value=sources), \
                patch.object(Path, 'read_text', side_effect=[json.dumps(raw), json.dumps(base)]), \
                patch.object(safe_torch, 'load_file', return_value=state) as restored, \
                patch.object(AutoModel, 'from_pretrained', side_effect=backbone) as nested:
            with torch.device('meta'):
                model = luna._load_native(Path('/weights'), Path('/pinned-backbone'), execution)
                self.assertEqual(torch.get_default_device().type, 'meta')
            for key, tensor in model.state_dict().items():
                self.assertEqual(tensor.device.type, 'cpu')
                self.assertTrue(torch.equal(tensor, state[key]))
            self.assertEqual(model.native_buffer.device.type, 'cpu')
            self.assertTrue(torch.equal(model.native_buffer, torch.arange(2, dtype=torch.float32)))
            restored.assert_called_once_with('/weights/model.safetensors', device='cpu')
            args, kwargs = nested.call_args
            self.assertEqual(args, ('/pinned-backbone',))
            self.assertFalse(kwargs['trust_remote_code'])
            self.assertTrue(kwargs['local_files_only'])
            self.assertNotIn('reference_compile', kwargs)
            self.assertEqual(kwargs['attn_implementation'], 'eager')
            self.assertEqual(str(kwargs['torch_dtype']), 'torch.bfloat16')
            self.assertIs(AutoModel.from_pretrained, nested)
            nested.assert_called_once()
        self.assertEqual(before, {k for k in sys.modules if k.startswith('_u1_lunaris_')})
        bad_states = [
            {k: v for k, v in state.items() if k != 'safety_head.weight'},
            {**state, 'unexpected.weight': torch.ones(2, 2)},
            {**state, 'safety_head.weight': torch.ones(3, 2)},
        ]
        for invalid in bad_states:
            with self.subTest(keys=list(invalid)):
                with patch.object(luna, '_checked_sources', return_value=sources), \
                        patch.object(Path, 'read_text', side_effect=[json.dumps(raw), json.dumps(base)]), \
                        patch.object(safe_torch, 'load_file', return_value=invalid), \
                        patch.object(AutoModel, 'from_pretrained', side_effect=backbone):
                    with self.assertRaises(RuntimeError):
                        luna._load_native(Path('/weights'), Path('/pinned-backbone'), execution)
                self.assertEqual(before, {k for k in sys.modules if k.startswith('_u1_lunaris_')})
        with patch.object(luna, '_checked_sources', return_value=sources), \
                patch.object(Path, 'read_text', side_effect=[json.dumps(raw), json.dumps(base)]), \
                patch.object(AutoModel, 'from_pretrained', side_effect=ValueError('fixture failure')):
            with self.assertRaisesRegex(ValueError, 'fixture failure'):
                luna._load_native(Path('/weights'), Path('/pinned-backbone'), execution)
        self.assertEqual(before, {k for k in sys.modules if k.startswith('_u1_lunaris_')})


if __name__ == '__main__':
    unittest.main()
