"""Controlled diagnostics with CPU tensors; no GPU, downloads or private data."""
from types import SimpleNamespace

import pytest

from u1_benchmark import diagnostics as d


def rows():
    return [{'id': str(i), 'text': 'PRIVATE-' + str(i),
             'index': {'total_tokens': i + 2, 'user_tokens': i + 2, 'input_sha256': str(i) * 64,
                       'ids_sha256': str(i) * 64, 'mask_sha256': 'a' * 64}}
            for i in range(4)]


def test_selection_is_explicit_deterministic_and_does_not_duplicate():
    assert [r['id'] for r in d.select_batch(rows(), 3, '0')] == ['0', '3', '2']
    assert d.select_batch(rows(), 1)[0]['id'] == '3'
    for size, key in ((0, None), (5, None), (True, None), (1, 'missing')):
        with pytest.raises(ValueError):
            d.select_batch(rows(), size, key)


class Cuda:
    def __init__(self, calls):
        self.calls = calls

    def synchronize(self):
        self.calls.append('sync')

    def reset_peak_memory_stats(self, device):
        self.calls.append('reset')

    def empty_cache(self):
        self.calls.append('empty_cache')

    def mem_get_info(self, device):
        return 70, 100

    def memory_stats(self, device):
        return {'inactive_split_bytes.all.current': 4, 'num_alloc_retries': 1, 'num_ooms': 0}

    def memory_allocated(self, device):
        return 10

    def memory_reserved(self, device):
        return 30

    def max_memory_allocated(self, device):
        return 15

    def max_memory_reserved(self, device):
        return 35


class Adapter:
    def __init__(self, calls=None):
        self.calls = calls if calls is not None else []
        self.metadata = {'precision': {'policy': 'explicit', 'parameter_dtypes': ['float32'],
                                      'autocast_enabled': False, 'autocast_dtype': None},
                         'backend_actual': 'eager', 'backend_proof': {'kernels': ['fixture']}}

    def prepare_batch_backend(self, groups):
        self.calls.append(('prepare', len(groups)))

    def request_batch(self, values):
        self.calls.append(('request', values))
        return [{'label': 'safe', 'scores': {'safe': .8}} for _ in values]

    def prove_batch_backend(self, values):
        return {'kernels': ['fixture']}

    def check_device(self):
        pass

    def diagnostic_capabilities(self):
        return {'version': 1, 'boundaries': ['encoding', 'pool', 'output']}

    def diagnostic_request(self, values, *, pad_to, instrument):
        self.calls.append((len(values), pad_to, instrument))
        return {'responses': [{'scores': {'safe': .8}} for _ in values],
                'logits': {'injection': {'sha256': 'a' * 64}},
                'boundaries': {k: [{'finite': True}] for k in self.diagnostic_capabilities()['boundaries']}
                if instrument else {},
                'inputs': [r['index'].copy() for v in values for r in rows() if r['text'] == v]}


def test_memory_and_cache_intervention_at_actual_request_boundary(monkeypatch):
    import u1_benchmark.v4_planning as planning
    monkeypatch.setattr(planning, 'smoke_plans', lambda *args: [0, 1])
    monkeypatch.setattr(planning, 'materialize', lambda plan, source: source[:2])
    calls = []
    torch = SimpleNamespace(cuda=Cuda(calls))
    job = {'batch_size': 2, 'input_id': '0', 'seed': 17, 'intervention': 'empty_cache'}
    result = d.oom_replay(Adapter(calls), rows(), job, torch)
    index = calls.index('empty_cache')
    assert calls[index + 1][0] == 'request'
    assert sum(c == 'empty_cache' for c in calls) == 1
    assert len(result['steps']) == 2
    assert result['steps'][-1]['ids'] == ['0', '3']
    memory = result['steps'][-1]['after']
    assert memory['reserved_unallocated_bytes'] == 20
    assert memory['inactive_split_bytes'] == 4
    assert memory['peak_allocated_bytes'] == 15
    assert 'PRIVATE' not in str(result)
    calls.clear()
    control = d.oom_replay(Adapter(calls), rows(), {**job, 'intervention': 'none'}, torch)
    assert 'empty_cache' not in calls
    assert control['sequence_sha256'] == result['sequence_sha256']


def test_oom_before_suspect_stops_without_retry(monkeypatch):
    import u1_benchmark.v4_planning as planning
    monkeypatch.setattr(planning, 'smoke_plans', lambda *args: [0])
    monkeypatch.setattr(planning, 'materialize', lambda plan, source: source[:2])
    class OutOfMemoryError(Exception):
        pass
    adapter = Adapter()
    def fail(values):
        raise OutOfMemoryError('PRIVATE')
    adapter.request_batch = fail
    result = d.oom_replay(adapter, rows(), {'batch_size': 2, 'seed': 17, 'intervention': 'none'},
                          SimpleNamespace(cuda=Cuda([])))
    assert len(result['steps']) == 1
    assert result['steps'][0]['status'] == 'oom'
    assert 'PRIVATE' not in str(result)


@pytest.mark.parametrize('control,cleared,hypothesis', [
    ('oom', 'passed', 'allocator_state_sensitive'),
    ('oom', 'oom', 'capacity_or_live_allocation_pressure'),
    ('passed', 'passed', 'oom_not_reproduced')])
def test_oom_conclusions_are_hypotheses_not_proof(control, cleared, hypothesis):
    results = [{'status': 'passed', 'process_id': i, 'sequence_sha256': 'same', 'runtime': {},
                'steps': [{'suspect': True, 'status': status}]} for i, status in enumerate((control, cleared))]
    assert d.compare_oom(results)['hypothesis'] == hypothesis
    assert d.compare_oom(results)['causal_proof'] is False
    results[1]['process_id'] = 0
    assert d.compare_oom(results)['status'] == 'inconclusive'


def test_numerical_order_same_id_explicit_padding_and_identical_batch():
    native, candidate = Adapter(), Adapter()
    job = {'batch_size': 3, 'input_id': '0', 'variant': 'baseline', 'instrument': False}
    a = d.numerical_replay(native, rows(), job)
    b = d.numerical_replay(candidate, rows(), {**job, 'variant': 'candidate'})
    assert native.calls[1:] == [(1, None, False), (1, 5, False), (3, None, False)]
    assert candidate.calls[1:] == [(3, None, False)]
    assert a['ids'] == b['ids'] == ['0', '3', '2']
    assert [r['stage'] for r in a['records']] == ['native_singleton', 'padded_singleton', 'native_batch']


def numerical_results():
    results = []
    for pid, variant, instrument in ((1, 'baseline', False), (2, 'candidate', False),
                                      (3, 'baseline', True), (4, 'candidate', True)):
        result = d.numerical_replay(Adapter(), rows(), {'batch_size': 3, 'input_id': '0',
                                     'variant': variant, 'instrument': instrument})
        result.update(process_id=pid, runtime={'gpu_uuid': 'fixture'})
        results.append(result)
    return results


def test_separate_instrumented_replays_must_match_unhooked_outputs():
    results = numerical_results()
    assert d.compare_numerical(results)['status'] == 'passed'
    assert len(d.compare_numerical(results)['comparisons']) == 3
    results[2]['records'][0]['logits']['injection']['sha256'] = 'changed'
    assert d.compare_numerical(results) == {'status': 'inconclusive', 'reason': 'instrumentation_changed_outputs'}


@pytest.mark.parametrize('field', ['precision', 'backend_actual', 'attention'])
def test_instrumentation_may_not_change_execution(field):
    results = numerical_results()
    results[3]['passport'][field] = 'changed'
    assert d.compare_numerical(results)['reason'] == 'instrumentation_changed_execution'


def test_passport_compares_execution_not_capture_time():
    adapter = Adapter()
    rules = adapter.metadata['team_rules'] = {'capture_seconds': 1.2, 'applied': ['u4', 'u1']}
    before = d.passport(adapter)
    rules['capture_seconds'] = 1.8
    assert d.passport(adapter) == before
    rules['applied'] = ['u4']
    assert d.passport(adapter) != before
    rules['applied'] = ['u4', 'u1']
    adapter.metadata['backend_proof']['kernels'] = ['other']
    assert d.passport(adapter) != before


def test_missing_boundaries_and_precision_are_inconclusive_inputs():
    adapter = Adapter()
    del adapter.metadata['precision']
    with pytest.raises(ValueError):
        d.numerical_replay(adapter, rows(), {'batch_size': 2, 'variant': 'baseline', 'instrument': False})
    adapter = Adapter()
    original = adapter.diagnostic_request
    def missing(*args, **kwargs):
        result = original(*args, **kwargs)
        result['boundaries'].pop('encoding')
        return result
    adapter.diagnostic_request = missing
    with pytest.raises(ValueError, match='boundaries'):
        d.numerical_replay(adapter, rows(), {'batch_size': 2, 'variant': 'baseline', 'instrument': True})


def test_launcher_uses_distinct_children_and_keeps_text_and_scores_private(monkeypatch, tmp_path):
    import u1_benchmark.v4_config as config
    import u1_benchmark.v4_data as data
    import u1_benchmark.v4_evidence as evidence
    checks = []
    monkeypatch.setattr(evidence, 'check_requested_lock', lambda cfg: checks.append(cfg), raising=False)
    cfg = {'baseline': {'adapter': 'dual_head', 'execution': {}},
           'candidate': {'adapter': 'dual_head', 'execution': {}}, 'environment': '/fixture',
           'buckets': {'B1': {'min': 1, 'max': 10}}, 'data': {'path': '/private', 'manifest_sha256': 'fixture'},
           'seed': 17, 'timeout_seconds': 30}
    monkeypatch.setattr(config, 'validate_config', lambda value: value)
    monkeypatch.setattr(data, 'load_speed', lambda *args: ({'B1': rows()}, {}))
    results = numerical_results()
    launches = []
    def launch(args, log, timeout):
        assert args[1:5] == ['-B', '-m', 'u1_benchmark.diagnostics', '--job']
        assert timeout > 0
        job = d.read(args[-1])
        assert d.sha(job['inputs_path']) == job['inputs_sha256']
        result = results[len(launches)]
        launches.append(job)
        d.write(job['result_path'], result)
    result = d.run(cfg, tmp_path / 'result', diagnose='numerical', bucket='B1',
                   batch_size=3, input_id='0', launcher=launch)
    assert result['status'] == 'passed'
    assert len(launches) == 4
    assert len(checks) == 4
    assert [j['instrument'] for j in launches] == [False, False, True, True]
    public = (tmp_path / 'result/diagnostics.json').read_text()
    assert 'PRIVATE' not in public
    assert 'selected_scores' not in public
    assert 'normal_timing": false' in public
    assert ((tmp_path / 'result/.private').stat().st_mode & 0o777) == 0o700


def test_diagnostic_padding_restores_adapter_method_without_torch():
    from u1_benchmark.family_adapter import FamilyAdapter
    adapter = object.__new__(FamilyAdapter)
    adapter.limit = 10
    adapter._hf_inputs = original = lambda values: values
    with pytest.raises(RuntimeError):
        with adapter.diagnostic_padding(8):
            assert adapter._hf_inputs is not original
            raise RuntimeError('controlled')
    assert adapter._hf_inputs is original
    with pytest.raises(ValueError):
        with adapter.diagnostic_padding(11):
            pass


def test_runtime_identity_ignores_process_fields_but_not_gpu():
    results = numerical_results()
    for i, result in enumerate(results):
        result['runtime'].update(pid=i, timestamp=i * 100, session_id=str(i))
    assert d.compare_numerical(results)['status'] == 'passed'
    results[-1]['runtime']['gpu_uuid'] = 'different'
    assert d.compare_numerical(results)['reason'] == 'process_or_environment_mismatch'


def test_boundary_differences_are_localized_in_declared_order():
    results = numerical_results()
    results[2]['records'][1]['boundaries']['pool'][0]['finite'] = False
    comparison = d.compare_numerical(results)['comparisons'][0]
    assert comparison['first_observed_difference'] == 1
    assert comparison['boundaries'][0]['changed'] is False


def test_changed_valid_ids_or_mask_invalidates_comparison():
    results = numerical_results()
    for result in (results[0], results[2]):
        result['records'][1]['selected_input'] = {'ids_sha256': 'changed'}
    assert d.compare_numerical(results)['reason'] == 'selected_valid_input_changed'


def test_actual_replay_inputs_must_match_fixed_corpus_index():
    adapter = Adapter()
    original = adapter.diagnostic_request
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        result['inputs'][0]['mask_sha256'] = 'changed'
        return result
    adapter.diagnostic_request = changed
    with pytest.raises(ValueError, match='dataset index'):
        d.numerical_replay(adapter, rows(), {'batch_size': 2, 'variant': 'baseline', 'instrument': False})


def test_public_evidence_cannot_publish_extension_metadata_or_strings():
    result = numerical_results()[0]
    result['passport']['team_rules'] = {'private': 'SECRET-TEXT'}
    result['records'][0]['selected_scores'] = {'SECRET-TEXT': .5}
    result['runtime']['private'] = 'SECRET-TEXT'
    result['boundary_order'] = ['SECRET-TEXT']
    public = d.public_run(result)
    assert 'SECRET-TEXT' not in str(public)
    assert 'team_rules' not in str(public)


def test_lunaris_real_cpu_request_padding_hooks_and_rule_wrapper(monkeypatch):
    torch = pytest.importorskip('torch')
    from u1_benchmark.lunaris_family import LunarisAdapter
    from u1_benchmark.adapters import input_index
    from u1_benchmark.team_rules import RuleAdapter
    from transformers.modeling_outputs import BaseModelOutput
    class Encoder(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return BaseModelOutput(last_hidden_state=input_ids.float()[..., None].repeat(1, 1, 2))
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = Encoder()
            self.injection_head = torch.nn.Linear(2, 2)
            self.safety_head = torch.nn.Linear(2, 2)
        def forward(self, input_ids, attention_mask):
            hidden = self.backbone(input_ids, attention_mask).last_hidden_state
            pooled = (hidden * attention_mask[..., None]).sum(1) / attention_mask.sum(1)[:, None]
            return {'injection_logits': self.injection_head(pooled), 'safety_logits': self.safety_head(pooled)}
    class Tokenizer:
        pad_token_id, padding_side = 0, 'right'
        def pad(self, values, padding, return_tensors, max_length=None):
            length = max_length or max(len(v['input_ids']) for v in values)
            return {'input_ids': torch.tensor([v['input_ids'] + [0] * (length - len(v['input_ids'])) for v in values]),
                    'attention_mask': torch.tensor([[1] * len(v['input_ids']) + [0] * (length - len(v['input_ids'])) for v in values])}
    adapter = object.__new__(LunarisAdapter)
    adapter.model = Model().eval()
    adapter.preparer = SimpleNamespace(prepare=lambda value: {'input_ids': list(value)})
    adapter.tokenizer = Tokenizer()
    adapter.device, adapter.limit, adapter.adapter = torch.device('cpu'), 10, adapter
    adapter._backend_installed = True
    adapter.batch_policy = {'padding_side': 'right', 'pad_token_id': 0}
    adapter.spec = {'execution': {'attention': 'native'}, 'scoring': {'injection_threshold': .5, 'safety_threshold': .5}}
    adapter.index = lambda value: input_index({'input_ids': torch.tensor([value]),
                                             'attention_mask': torch.ones(1, len(value), dtype=torch.long)}, len(value))
    # RuleAdapter delegates unknown APIs to native, and patches native.request_batch.
    wrapper = object.__new__(RuleAdapter)
    wrapper.native = adapter
    original = adapter.request_batch
    calls = []
    adapter.request_batch = lambda values: (calls.append(values), original(values))[1]
    quiet = wrapper.diagnostic_request([[2, 3]], pad_to=5, instrument=False)
    hooked = wrapper.diagnostic_request([[2, 3]], pad_to=5, instrument=True)
    assert quiet['inputs'] == hooked['inputs'] == [adapter.index([2, 3])]
    assert quiet['logits'] == hooked['logits']
    assert len(calls) == 2
    assert set(hooked['boundaries']) == set(adapter.diagnostic_capabilities()['boundaries'])
    assert hooked['boundaries']['encoder'][0]['shape'] == [2, 2]
    assert not adapter.model.backbone._forward_hooks
    assert adapter._diagnostic_observer is None
    from torch._dynamo.backends import registry
    from u1_benchmark.rule_boundary import RuleBoundary
    lookup = registry.lookup_backend
    monkeypatch.setattr(registry, 'lookup_backend', lambda name: (
        (lambda graph, inputs: graph.forward) if name == 'inductor' else lookup(name)))
    adapter.request_batch = original
    adapter.metadata, adapter._compile_count = {}, 0
    adapter.backend = 'eager'
    adapter.metadata['precision'] = Adapter().metadata['precision']
    adapter.check_device = lambda: None
    adapter.prove_batch_backend = lambda values: {'kernels': ['cpu-test']}
    adapter.rule_boundary = RuleBoundary(adapter.model, 'dual_head')
    adapter.close = lambda: None
    compiled = RuleAdapter(adapter, {'adapter': 'dual_head', 'execution': {'runtime': 'eager'}}, ['u4'])
    previous = torch._dynamo.config.skip_nnmodule_hook_guards
    try:
        with d.diagnostic_guards(compiled):
            job = {'batch_size': 2, 'variant': 'candidate', 'input_id': '0'}
            inputs = [{'id': str(i), 'text': ids, 'index': adapter.index(ids)}
                      for i, ids in enumerate(([2, 3], [3, 4, 5, 6, 7]))]
            first = d.numerical_replay(compiled, inputs, dict(job, instrument=False))
            traced = d.numerical_replay(compiled, inputs, dict(job, instrument=True))
        assert torch._dynamo.config.skip_nnmodule_hook_guards == previous
        assert compiled.compile_count > 0
        assert traced['passport'] == first['passport']
        assert set(traced['records'][0]['boundaries']) == set(hooked['boundaries'])
        assert traced['records'][0]['logits'] == first['records'][0]['logits']
    finally:
        compiled.close()
    assert not adapter.model.backbone._forward_hooks
    adapter.index = lambda value: {'user_tokens': len(value), 'total_tokens': 999}
    with pytest.raises((KeyError, ValueError)):
        wrapper.diagnostic_request([[2, 3]], instrument=False)
