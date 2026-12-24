"""Offline CPU routing tests; fake CUDA sessions do not establish GPU support."""
import json
import sys
from contextlib import contextmanager
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from u1_benchmark import batch_ort, onnx_artifact
from u1_benchmark.core import sha
from u1_benchmark.v4_privacy import public_onnx
from u1_benchmark.v4_worker import safe_metadata


def runtime_adapter(kind, directory):
    if kind == 'classifier':
        import test_u1_classifier_family as fixtures
        return fixtures.adapter(directory)
    import test_u1_v4_adapters as fixtures
    helper = fixtures.NativeCPU()
    helper.tmp = SimpleNamespace(name=str(directory))
    return helper.adapter('gliner')


@pytest.fixture(params=['classifier', 'gliner'])
def runtime(request, tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('transformers')
    if request.param == 'gliner':
        pytest.importorskip('gliner2')
        pytest.importorskip('laya')
    torch.set_num_threads(1)
    adapter = runtime_adapter(request.param, tmp_path)
    yield adapter
    adapter.close()


@contextmanager
def fake_sessions(adapter, tmp_path, *, fail=False, cpu_event_count=1):
    """Run native CPU arithmetic through the actual ORT preparation lifecycle."""
    from followup import onnx_service
    target = adapter.model if adapter.name == 'hf_sequence_classification' else adapter.model.encoder
    original = target.forward
    sessions, visits = [], []

    class Session:
        def __init__(self, path, sess_options, providers):
            self.path, self.profile = path, sess_options.enable_profiling
            self.profile_prefix = getattr(sess_options, 'profile_file_prefix', None)
            self.optimized = getattr(sess_options, 'optimized_model_filepath', None)
            self.disabled, self.ended = False, False
            self.ordinal = len(sessions)
            sessions.append(self)
            if self.optimized:
                Path(self.optimized).write_bytes(b'private optimized graph')
                Path(self.optimized + '.data').write_bytes(b'private optimized weights')

        def disable_fallback(self):
            self.disabled = True

        def get_providers(self):
            return ['CUDAExecutionProvider', 'CPUExecutionProvider']

        def get_inputs(self):
            return [SimpleNamespace(name=name, type='tensor(int64)', shape=['batch', 'tokens'])
                    for name in ('input_ids', 'attention_mask')]

        def get_outputs(self):
            if adapter.name == 'hf_sequence_classification':
                return [SimpleNamespace(name='logits', type='tensor(float)', shape=['batch', len(adapter.labels)])]
            return [SimpleNamespace(name='hidden', type='tensor(float)',
                                    shape=['batch', 'tokens', target.config.hidden_size])]

        def end_profiling(self):
            self.ended = True
            events = [{'cat': 'Node', 'args': {'provider': 'CUDAExecutionProvider'}}]
            cpu_event = {'cat': 'Node', 'name': 'private-node_kernel_time', 'args': {
                'provider': 'CPUExecutionProvider', 'op_name': 'MatMul' if fail else 'Shape',
                'input_type_shape': [{'int64': [2]}], 'output_type_shape': [{'int64': [2]}]}}
            events.extend([cpu_event] * cpu_event_count)
            path = Path(self.profile_prefix + '_' + str(self.ordinal) + '.json')
            path.write_text(json.dumps(events))
            return str(path)

    def forward(session, allowed=None):
        def call(input_ids=None, attention_mask=None, **kwargs):
            shape = tuple(input_ids.shape)
            if allowed is not None and shape not in allowed:
                raise ValueError('Unvalidated ORT shape')
            visits.append((shape, session.profile))
            return original(input_ids=input_ids, attention_mask=attention_mask)
        return call

    ort = SimpleNamespace(SessionOptions=lambda: SimpleNamespace(enable_profiling=False),
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99), InferenceSession=Session,
        get_available_providers=lambda: ['CUDAExecutionProvider'])
    def load(path, **kwargs):
        assert Path(path).read_bytes() == b'private optimized graph'
        return SimpleNamespace(graph=SimpleNamespace(node=[]))

    onnx = SimpleNamespace(load=load)
    with patch.dict('sys.modules', {'onnx': onnx, 'onnxruntime': ort}), \
            patch('followup.team_smoke.preload_ort'), patch('torch.cuda.synchronize'), \
            patch('torch.onnx.export') as export, \
            patch.object(onnx_service, 'prove_metadata_nodes',
                         return_value={'proven': [{'name': 'private-node'}]}), \
            patch.object(batch_ort, 'binding_forward',
                         side_effect=lambda session, encoder, allowed, checked:
                         forward(session, allowed if checked() else None)), \
            patch.object(adapter, '_binding', side_effect=forward, create=True):
        yield sessions, visits, export, target, original


def select_external(adapter, tmp_path):
    graph = tmp_path / 'private-customer-graph.onnx'
    graph.write_bytes(b'fixture graph')
    manifest = {'path': str(graph), 'sha256': sha(graph), 'size_bytes': graph.stat().st_size,
                'external_data': []}
    adapter.spec['execution'].update(runtime='ort', onnx_artifact=manifest)
    adapter.backend, adapter._backend_installed = 'ort', False
    return manifest


@contextmanager
def simulated_profiler(*, operators=(), kernels=('ort-cuda-kernel',)):
    class Profiler:
        def export_chrome_trace(self, path):
            Path(path).write_text(json.dumps({'traceEvents': [
                {'cat': 'kernel', 'name': name} for name in kernels]}))

        def key_averages(self):
            return [SimpleNamespace(key=operator) for operator in operators]

    @contextmanager
    def profile(**kwargs):
        yield Profiler()

    with patch('torch.profiler.profile', side_effect=profile), patch('torch.cuda.synchronize'):
        yield


@pytest.mark.parametrize('sdpa_backend', [None, 'math', 'efficient'])
@pytest.mark.parametrize('mode', ['ort-classifier', 'eager', 'compile', 'gliner',
                                 'uninstalled', 'no-session'])
def test_profiler_sdpa_exemption_is_only_for_replaced_classifier(tmp_path, mode, sdpa_backend):
    pytest.importorskip('torch')
    from u1_benchmark.v4_models import profile_backend

    adapter = SimpleNamespace(name='gliner' if mode == 'gliner' else 'hf_sequence_classification',
        backend=mode if mode in ('eager', 'compile') else 'ort',
        _backend_installed=mode != 'uninstalled',
        ort_session=None if mode == 'no-session' else object(),
        compile_count=0, directory=tmp_path, request_batch=lambda batch: None,
        metadata={'attention': 'sdpa', 'batch_verification': {}},
        spec={'execution': {'sdpa_backend': sdpa_backend, 'linear_attention': 'reference'}})
    adapter.spec['execution']['runtime'] = adapter.backend
    with simulated_profiler():
        if mode == 'ort-classifier':
            proof = profile_backend(adapter, ['library.'])
            assert proof['sdpa_operators'] == [] and proof['compiled_sdpa_nodes'] == []
            assert proof['kernels'] == ['ort-cuda-kernel']
            assert (tmp_path / proof['trace']).is_file()
        else:
            with pytest.raises(ValueError, match='SDPA backend|SDPA implementation'):
                profile_backend(adapter, ['library.'])


@pytest.mark.parametrize('failure', ['cuda', 'compile'])
def test_replaced_classifier_still_requires_cuda_and_stable_compile_count(tmp_path, failure):
    pytest.importorskip('torch')
    from u1_benchmark.v4_models import profile_backend

    adapter = SimpleNamespace(name='hf_sequence_classification', backend='ort',
        _backend_installed=True, ort_session=object(), compile_count=0, directory=tmp_path,
        metadata={'attention': 'sdpa', 'batch_verification': {}},
        spec={'execution': {'sdpa_backend': 'math', 'runtime': 'ort',
                            'linear_attention': 'reference'}})

    def request(batch):
        if failure == 'compile':
            adapter.compile_count += 1

    adapter.request_batch = request
    with simulated_profiler(kernels=() if failure == 'cuda' else ('ort-cuda-kernel',)):
        with pytest.raises(ValueError, match='No CUDA kernels|New compilation'):
            profile_backend(adapter, ['library.'])


@pytest.mark.parametrize('backend', ['eager', 'compile'])
def test_native_classifier_keeps_observed_sdpa_evidence(tmp_path, backend):
    pytest.importorskip('torch')
    from u1_benchmark.v4_models import profile_backend

    operator = 'aten::_scaled_dot_product_attention_math'
    adapter = SimpleNamespace(name='hf_sequence_classification', backend=backend,
        _backend_installed=backend == 'compile', ort_session=None, compile_count=0,
        directory=tmp_path, request_batch=lambda batch: None,
        metadata={'attention': 'sdpa', 'batch_verification': {}},
        spec={'execution': {'sdpa_backend': 'math', 'runtime': backend,
                            'linear_attention': 'reference'}})
    with simulated_profiler(operators=(operator,)):
        proof = profile_backend(adapter, ['library.'])
    assert proof['sdpa_operators'] == [operator]


@pytest.mark.parametrize('sdpa_backend', [None, 'math', 'efficient'])
def test_classifier_ort_proof_retains_provider_and_shape_evidence(tmp_path, sdpa_backend):
    pytest.importorskip('torch')
    pytest.importorskip('transformers')
    adapter = runtime_adapter('classifier', tmp_path)
    manifest = select_external(adapter, tmp_path)
    adapter.spec['execution']['sdpa_backend'] = sdpa_backend
    adapter.model.config._attn_implementation = 'sdpa'
    adapter.metadata['attention'] = 'sdpa'

    @contextmanager
    def verified(*args):
        yield Path(manifest['path'])

    try:
        with patch.object(onnx_artifact, 'verified_copy', verified), \
                fake_sessions(adapter, tmp_path), simulated_profiler():
            adapter.prepare_batch_backend([['library.']])
            proof = adapter.prove_batch_backend(['library.'])
            assert proof['runtime'] == 'ort' and proof['sdpa_operators'] == []
            assert proof['providers']['passed'] is True
            assert proof['providers']['executed_providers']['CUDAExecutionProvider'] > 0
            assert proof['checked_shapes'] == [list(shape) for shape in adapter._ort_shapes]
            assert proof['profile_active_during_latency'] is False
            adapter._ort_shapes.clear()
            with pytest.raises(ValueError, match='Unvalidated ORT shape'):
                adapter.prove_batch_backend(['library.'])
    finally:
        adapter.close()


def test_explicit_graph_preserves_native_outputs_and_validates_new_shapes(runtime, tmp_path):
    adapter = runtime
    texts = ['library.', 'The public library.']
    expected = adapter.request_batch(texts)
    expected_single = adapter.request_batch([texts[0]])[0]
    manifest = select_external(adapter, tmp_path)
    before = deepcopy(adapter.spec)
    staged = tmp_path / 'private-stage' / 'graph.onnx'
    entered, exited = [], []

    @contextmanager
    def verified(manifest_arg, variant, batch_sizes):
        entered.append((manifest_arg, variant, batch_sizes))
        try:
            yield staged
        finally:
            exited.append(True)

    with patch.object(onnx_artifact, 'verified_copy', verified, create=True), \
            fake_sessions(adapter, tmp_path) as (sessions, visits, export, target, original):
        batch_ort.load_artifact(adapter)
        assert entered == [(manifest, adapter.spec, [1])]
        assert exited == []
        adapter.prepare_batch_backend([texts] * 5)
        assert [profile for _, profile in visits] == [True]
        assert sessions[0].ended and not sessions[1].profile
        assert all(session.path == str(staged) and session.disabled for session in sessions)
        assert adapter.request_batch(texts) == expected
        assert visits[-1][1] is False
        count = len(sessions)
        adapter.prepare_batch_backend([texts])
        assert len(sessions) == count
        with pytest.raises(ValueError, match='Unvalidated ORT'):
            adapter.request_batch([texts[0]])
        adapter.prepare_batch_backend([[texts[0]]])
        assert len(sessions) == count + 2
        assert adapter.request_batch([texts[0]])[0] == expected_single
        assert adapter.spec == before
        export.assert_not_called()
        metadata = safe_metadata(adapter)
        assert metadata['ort']['onnx_artifact'] == public_onnx(manifest)
        validations = metadata['ort']['placement_validations']
        assert len(validations) == 2
        assert all(v['passed'] and len(v['checked_shapes']) == 1 for v in validations)
        assert all(len(v['cpu_events']) == 1 for v in validations)
        assert len(metadata['batch_ort_checked_shapes']) == 2
        assert metadata['ort_evidence'] == validations[-1]
        assert metadata['ort_profile_active_during_latency'] is False
        serialized = json.dumps(metadata['ort']) + json.dumps(validations)
        assert 'private-customer' not in serialized and 'private-node' not in serialized
        assert str(tmp_path) not in serialized and 'profile-' not in serialized
        assert not list(tmp_path.glob('profile-*.json'))
        adapter.close()
        assert target.forward == original
        assert exited == [True]


def test_infer_session_bounds_ort_evidence_and_transport_for_new_shapes(runtime, tmp_path):
    from u1_benchmark.cli_integration import infer_session
    adapter = runtime
    manifest = select_external(adapter, tmp_path)
    texts = [' '.join(['library'] * n) + '.' for n in range(1, 25)]
    requests = [{'operation': 'load'}]
    requests.extend({'operation': 'predict', 'inputs': [text]} for text in texts + texts[:1])
    sizes = []

    class BoundedOutput(StringIO):
        def write(self, line):
            sizes.append(len(line.encode('utf-8')))
            assert sizes[-1] < 64 * 1024
            return super().write(line)

    @contextmanager
    def verified(*args):
        yield Path(manifest['path'])

    def large_proof(*args):
        return {'runtime': 'ort', 'kernels': ['kernel-' + 'x' * 1024] * 5000,
                'operators': ['native-op']}

    output = BoundedOutput()
    with patch.object(onnx_artifact, 'verified_copy', verified), \
            fake_sessions(adapter, tmp_path, cpu_event_count=2000) as (sessions, visits, export, target, original), \
            patch('u1_benchmark.v4_evidence.check_requested_lock'), \
            patch('u1_benchmark.v4_evidence.configure_gpu'), \
            patch('u1_benchmark.v4_adapters.load_adapter', return_value=adapter), \
            patch('u1_benchmark.v4_models.profile_backend', side_effect=large_proof) as prove:
        infer_session({'variant': adapter.spec, 'environment': '/fixture', 'batch_size': 1},
                      StringIO(''.join(json.dumps(r) + '\n' for r in requests)), output, tmp_path)
        export.assert_not_called()
        assert prove.call_count == len(texts)
        assert sum(session.profile for session in sessions) == len(texts)
        assert target.forward == original

    values = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [value['status'] for value in values] == ['ready'] + ['passed'] * (len(texts) + 1)
    for count, value in enumerate(values[1:], 1):
        metadata = value['metadata']
        assert metadata['ort']['checked_shape_count'] == min(count, len(texts))
        assert 'placement_validations' not in metadata['ort']
        assert 'batch_ort_checked_shapes' not in metadata
        assert 'backend_proof' not in metadata and 'batch_backend_proof' not in metadata
        assert set(metadata['ort_evidence']) == {'policy', 'passed', 'executed_providers'}
        assert metadata['ort_evidence']['passed'] is True
    assert values[1]['outputs'] == values[-1]['outputs']
    assert max(sizes[1:]) - min(sizes[1:]) < 64
    assert len(adapter._ort_shapes) == len(texts)
    assert 'placement_validations' not in adapter.metadata['ort']
    assert 'batch_ort_checked_shapes' not in adapter.metadata
    for key in ('backend_proof', 'batch_backend_proof'):
        assert set(adapter.metadata[key]) == {
            'runtime', 'providers', 'checked_shape_count', 'profile_active_during_latency'}
        assert 'cpu_events' not in adapter.metadata[key]['providers']
    assert 'cpu_events' not in adapter.metadata['ort_evidence']


def test_placement_failure_rejects_without_changing_execution(runtime, tmp_path):
    adapter = runtime
    manifest = select_external(adapter, tmp_path)
    before = deepcopy(adapter.spec)

    @contextmanager
    def verified(*args):
        yield Path(manifest['path'])

    with patch.object(onnx_artifact, 'verified_copy', verified, create=True), \
            fake_sessions(adapter, tmp_path, fail=True) as (sessions, visits, export, target, original):
        with pytest.raises(ValueError, match='metadata-cpu-v1'):
            adapter.prepare_batch_backend([['library.']])
        assert adapter.spec == before
        assert target.forward == original
        assert not adapter._backend_installed
        assert getattr(adapter, 'ort_session', None) is None
        assert sessions[0].ended
        export.assert_not_called()
        with pytest.raises(ValueError, match='[Bb]ackend'):
            adapter.request_batch(['library.'])


@pytest.mark.parametrize('fail', [False, True])
def test_external_outputs_are_separate_private_and_cleaned(runtime, tmp_path, monkeypatch, fail):
    adapter = runtime
    select_external(adapter, tmp_path)
    staging = tmp_path / 'worker-private'
    staged_directory = staging / 'graph-copy'
    staged_directory.mkdir(parents=True)
    monkeypatch.setenv('GT_ONNX_STAGING', str(staging))
    monkeypatch.setenv('TMPDIR', str(adapter.directory))
    prefix = 'classifier' if adapter.name == 'hf_sequence_classification' else 'encoder'
    staged = staged_directory / (prefix + '.optimized.onnx')
    staged.write_bytes(b'staged source graph')
    data = staged_directory / (prefix + '.optimized.onnx.data')
    data.write_bytes(b'staged source weights')

    @contextmanager
    def verified(*args):
        yield staged

    output_paths = []
    read_profile = batch_ort.read_profile

    def inspect_profile(session, **kwargs):
        optimized = Path(session.optimized)
        profile_prefix = Path(session.profile_prefix)
        assert optimized.parent == profile_prefix.parent
        assert optimized.parent.parent == staging
        assert optimized.parent != staged_directory
        assert optimized.parent != adapter.directory
        assert optimized.parent.stat().st_mode & 0o777 == 0o700
        profile = Path(session.end_profiling())
        assert profile.parent == optimized.parent and profile.is_file()
        assert Path(str(optimized) + '.data').is_file()
        output_paths.extend([optimized, profile, Path(str(optimized) + '.data')])
        return read_profile(session, **kwargs)

    with (
        patch.object(onnx_artifact, 'verified_copy', verified),
        fake_sessions(adapter, tmp_path, fail=fail) as (sessions, _, export, target, original),
        patch.object(batch_ort, 'read_profile', side_effect=inspect_profile),
    ):
        if fail:
            with pytest.raises(ValueError, match='metadata-cpu-v1'):
                adapter.prepare_batch_backend([['library.']])
            assert target.forward == original
        else:
            adapter.prepare_batch_backend([['library.']])
            adapter.prepare_batch_backend([['The public library.']])
            assert len(sessions) == 4
            assert sessions[0].optimized != sessions[2].optimized
        export.assert_not_called()
    assert output_paths and all(not path.parent.exists() for path in output_paths)
    assert staged.read_bytes() == b'staged source graph'
    assert data.read_bytes() == b'staged source weights'
    assert list(staging.iterdir()) == [staged_directory]
    assert not list(adapter.directory.glob('*.optimized.onnx*'))
    assert not list(adapter.directory.glob('*-shapes_*.json'))


@pytest.mark.parametrize('kind', ['classifier', 'gliner'])
def test_timed_out_runtime_removes_generated_outputs(kind, tmp_path):
    from u1_benchmark.process import invoke

    pytest.importorskip('torch')
    pytest.importorskip('transformers')
    if kind == 'gliner':
        pytest.importorskip('gliner2')
        pytest.importorskip('laya')
    marker = tmp_path / 'private-paths.json'
    code = """
import json, os, sys, time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
sys.path[:0] = json.loads(sys.argv[-4])
from test_external_ort_runtime import fake_sessions, runtime_adapter, select_external
from u1_benchmark import batch_ort, onnx_artifact
import torch
torch.set_num_threads(1)
directory, marker, kind = Path(sys.argv[-3]), Path(sys.argv[-2]), sys.argv[-1]
adapter = runtime_adapter(kind, directory)
manifest = select_external(adapter, directory)
root = Path(os.environ['GT_ONNX_STAGING'])
staged = root / 'graph-copy' / 'graph.onnx'
staged.parent.mkdir()
staged.write_bytes(b'private staged graph')
@contextmanager
def verified(*args):
    yield staged
def pause(session, **kwargs):
    profile = Path(session.end_profiling())
    paths = [staged, Path(session.optimized), Path(session.optimized + '.data'), profile]
    assert all(path.is_file() for path in paths)
    assert all(path.is_relative_to(root) for path in paths)
    assert profile.parent != staged.parent
    marker.write_text(json.dumps([str(path) for path in paths]))
    time.sleep(60)
with patch.object(onnx_artifact, 'verified_copy', verified), \\
        fake_sessions(adapter, directory), \\
        patch.object(batch_ort, 'read_profile', side_effect=pause):
    adapter.prepare_batch_backend([['library.']])
"""
    with pytest.raises(TimeoutError):
        invoke([sys.executable, '-B', '-c', code, '_worker_v4', json.dumps(sys.path),
                tmp_path, marker, kind],
               tmp_path / 'timeout.log', 15)
    paths = [Path(path) for path in json.loads(marker.read_text())]
    assert len(paths) == 4
    assert all(not path.exists() and not path.parent.exists() for path in paths)
    receipt = json.loads((tmp_path / 'timeout.process.json').read_text())
    assert receipt['status'] == 'timeout' and receipt['returncode'] < 0
    assert not list(tmp_path.glob('*.optimized.onnx*'))
    assert not list(tmp_path.glob('*-shapes_*.json'))


def test_graph_verification_failure_never_exports_or_creates_session(runtime, tmp_path):
    adapter = runtime
    select_external(adapter, tmp_path)
    with patch.object(onnx_artifact, 'verified_copy', side_effect=ValueError('artifact changed'),
                      create=True), \
            fake_sessions(adapter, tmp_path) as (sessions, visits, export, target, original):
        with pytest.raises(ValueError, match='artifact changed'):
            adapter.prepare_batch_backend([['library.']])
        assert sessions == [] and visits == []
        assert target.forward == original
        assert not adapter._backend_installed
        export.assert_not_called()


def test_baseline_does_not_import_onnx():
    adapter = SimpleNamespace(spec={'execution': {'runtime': 'eager'}}, metadata={})
    with patch.dict('sys.modules', {'onnx': None, 'onnxruntime': None}), \
            patch.object(onnx_artifact, 'verified_copy', create=True) as verified:
        batch_ort.load_artifact(adapter)
    verified.assert_not_called()


@pytest.mark.parametrize('change', ['batch', 'tokens', 'width', 'type', 'name', 'rank'])
def test_external_session_contract_rejects_incompatible_shapes(change):
    inputs = [SimpleNamespace(name=name, type='tensor(int64)', shape=['batch', 'tokens'])
              for name in ('input_ids', 'attention_mask')]
    output = SimpleNamespace(name='hidden', type='tensor(float)', shape=['batch', 'tokens', 24])
    session = SimpleNamespace(get_inputs=lambda: inputs, get_outputs=lambda: [output])
    batch_ort.check_session_shapes(session, {(1, 7), (2, 9)}, 'hidden', 24)
    if change == 'batch':
        inputs[0].shape[0] = 1
    elif change == 'tokens':
        output.shape[1] = 7
    elif change == 'width':
        output.shape[2] = 25
    elif change == 'type':
        output.type = 'tensor(float16)'
    elif change == 'name':
        output.name = 'other'
    else:
        output.shape.insert(0, 1)
    with pytest.raises(ValueError, match='External ORT'):
        batch_ort.check_session_shapes(session, {(1, 7), (2, 9)}, 'hidden', 24)


@pytest.mark.parametrize('changed_file', ['graph', 'external_data'])
def test_real_verified_copy_cpu_execution_and_file_replacement(runtime, tmp_path, changed_file):
    onnx = pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    import torch
    adapter = runtime
    target = adapter.model if adapter.name == 'hf_sequence_classification' else adapter.model.encoder
    output_name = 'logits' if adapter.name == 'hf_sequence_classification' else 'hidden'
    texts = ['library.', 'The public library.']
    if output_name == 'logits':
        inputs = adapter._hf_inputs(texts)
    else:
        inputs = adapter.gliner.prepare(texts)

    class Export(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.target = target

        def forward(self, input_ids, attention_mask):
            return getattr(self.target(input_ids=input_ids, attention_mask=attention_mask),
                           'logits' if output_name == 'logits' else 'last_hidden_state')

    weights = tmp_path / 'checkpoint'
    config_path = weights / ('config.json' if output_name == 'logits' else 'encoder_config/config.json')
    config_path.parent.mkdir(parents=True)
    target.config.to_json_file(config_path)
    torch.save(adapter.model.state_dict(), weights / 'pytorch_model.bin')
    adapter.weight_path = weights
    adapter.spec['weights'] = {'path': str(weights)}
    graph = tmp_path / 'private-customer-graph.onnx'
    dynamic = {'input_ids': {0: 'batch', 1: 'tokens'}, 'attention_mask': {0: 'batch', 1: 'tokens'},
               output_name: {0: 'batch', **({1: 'tokens'} if output_name == 'hidden' else {})}}
    export = Export().eval()
    with torch.inference_mode():
        expected = export(inputs['input_ids'], inputs['attention_mask'])
        torch.onnx.export(export, (inputs['input_ids'], inputs['attention_mask']), str(graph),
            input_names=['input_ids', 'attention_mask'], output_names=[output_name],
            dynamic_axes=dynamic, opset_version=17, dynamo=False)
    model = onnx.load(str(graph))
    onnx.save_model(model, str(graph), save_as_external_data=True, all_tensors_to_one_file=True,
                    location='private-tensor-names.bin', size_threshold=0)
    adapter.spec['execution']['runtime'] = 'ort'
    manifest = onnx_artifact.describe(str(graph), adapter.spec, [1, 2])
    assert manifest['external_data']
    adapter.spec['execution']['onnx_artifact'] = manifest
    batch_ort.load_artifact(adapter)
    staged = adapter._ort_artifact_path
    assert staged.is_file() and staged.parent != graph.parent
    changed = graph if changed_file == 'graph' else graph.parent / manifest['external_data'][0]['path']
    changed.write_bytes(b'substituted artifact')
    session = ort.InferenceSession(str(staged), providers=['CPUExecutionProvider'])
    width = len(adapter.labels) if output_name == 'logits' else target.config.hidden_size
    batch_ort.check_session_shapes(session, {tuple(inputs['input_ids'].shape)}, output_name, width)
    actual = session.run([output_name], {name: inputs[name].numpy()
                                        for name in ('input_ids', 'attention_mask')})[0]
    torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=1e-4, atol=1e-5)
    public = json.dumps(adapter.size()) + json.dumps(safe_metadata(adapter)['ort'])
    assert str(tmp_path) not in public
    assert 'private-customer' not in public and 'private-tensor' not in public
    del session
    adapter.close()
    assert not staged.exists()
    with pytest.raises(ValueError):
        batch_ort.load_artifact(adapter)
