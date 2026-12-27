"""CPU-only tests for explicit graph inspection, identities, and staging."""

import hashlib
import os
import stat
import subprocess
import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import pytest

from u1_benchmark import onnx_artifact as artifacts


def _manifest():
    return {'path': '/unavailable/model.onnx', 'sha256': 'a' * 64, 'size_bytes': 100,
            'external_data': [{'path': 'data/weights.bin', 'sha256': 'b' * 64,
                               'size_bytes': 32}]}


def _variant(adapter='gliner'):
    return {'adapter': adapter, 'preparation': {'limit': 512},
            'scoring': {} if adapter == 'gliner' else {'labels': ['safe', 'unsafe', 'other']},
            'execution': {'runtime': 'ort', 'dtype': 'float32'}}


@pytest.fixture
def graph(tmp_path):
    onnx = pytest.importorskip('onnx')
    np = pytest.importorskip('numpy')

    def create(*, adapter='gliner', external=False, batch='batch', length='tokens',
               filename='model.onnx'):
        width = 4 if adapter == 'gliner' else 3
        embedding = np.arange(8 * width, dtype=np.float32).reshape(8, width)
        weight = onnx.numpy_helper.from_array(embedding, name='embedding')
        inputs = [onnx.helper.make_tensor_value_info(name, onnx.TensorProto.INT64, [batch, length])
                  for name in ('input_ids', 'attention_mask')]
        nodes = [onnx.helper.make_node('Gather', ['embedding', 'input_ids'],
                                     ['hidden' if adapter == 'gliner' else 'tokens'], axis=0)]
        output = ('hidden', [batch, length, width]) if adapter == 'gliner' else (
            'logits', [batch, width])
        if adapter != 'gliner':
            nodes.append(onnx.helper.make_node('ReduceMean', ['tokens'], ['logits'],
                                               axes=[1], keepdims=0))
        model = onnx.helper.make_model(onnx.helper.make_graph(nodes, 'fixture', inputs,
            [onnx.helper.make_tensor_value_info(output[0], onnx.TensorProto.FLOAT, output[1])],
            [weight]), opset_imports=[onnx.helper.make_opsetid('', 17)], ir_version=10)
        path = tmp_path / filename
        onnx.save_model(model, str(path), save_as_external_data=external,
                        all_tensors_to_one_file=True, location=filename + '.data', size_threshold=0)
        return path, _variant(adapter), embedding

    return create


def _edit(path, mutate):
    import onnx
    model = onnx.load(str(path), load_external_data=False)
    mutate(model)
    path.write_bytes(model.SerializeToString())


def _external_info(path, **changes):
    def change(model):
        tensor = model.graph.initializer[0]
        entries = {entry.key: entry.value for entry in tensor.external_data}
        entries.update(changes)
        del tensor.external_data[:]
        for key, value in entries.items():
            if value is not None:
                tensor.external_data.add(key=key, value=value)
    _edit(path, change)


def test_manifest_validation_does_not_import_onnx_or_access_files(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Manifest validation accessed the filesystem')
    monkeypatch.setattr(Path, 'resolve', forbidden)
    monkeypatch.setattr(Path, 'stat', forbidden)
    monkeypatch.setattr(Path, 'open', forbidden)
    monkeypatch.setitem(sys.modules, 'onnx', None)
    artifacts.validate_manifest(_manifest())


def test_module_import_and_schema_work_without_optional_dependencies():
    code = '''
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in ('onnx', 'onnxruntime', 'torch', 'transformers', 'numpy'):
        raise AssertionError('Optional runtime was imported')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from u1_benchmark.onnx_artifact import validate_manifest
validate_manifest({'path': '/missing/model.onnx', 'sha256': 'a' * 64,
                   'size_bytes': 1, 'external_data': []})
'''
    result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True,
                            check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(('key', 'value'), [
    ('path', 'relative.onnx'), ('path', '/tmp/../model.onnx'), ('path', '/'),
    ('path', 1), ('path', '/tmp/secret\x00.onnx'), ('sha256', 'g' * 64),
    ('sha256', 'A' * 64), ('sha256', 1), ('size_bytes', True),
    ('size_bytes', -1), ('size_bytes', 0), ('size_bytes', 3.5), ('external_data', {}),
])
def test_manifest_rejects_invalid_field_types_and_values(key, value):
    manifest = _manifest()
    manifest[key] = value
    with pytest.raises(artifacts.ONNXArtifactError):
        artifacts.validate_manifest(manifest)


@pytest.mark.parametrize('change', [
    lambda m: m.update(extra=True), lambda m: m.pop('sha256'),
    lambda m: m['external_data'][0].update(extra=True),
    lambda m: m['external_data'][0].update(size_bytes=True),
    lambda m: m['external_data'].append(deepcopy(m['external_data'][0])),
    lambda m: m['external_data'][0].update(path='model.onnx'),
    lambda m: m['external_data'].append({'path': 'data', 'sha256': 'c' * 64, 'size_bytes': 1}),
])
def test_manifest_rejects_unknown_keys_duplicates_and_layout_conflicts(change):
    manifest = _manifest()
    change(manifest)
    with pytest.raises(artifacts.ONNXArtifactError):
        artifacts.validate_manifest(manifest)


@pytest.mark.parametrize('name', ['', '../weights', 'data/../weights', '/weights', './weights',
                                 'data//weights', 'data/', 'C:/weights', r'..\weights',
                                 '\x00weights'])
def test_manifest_rejects_unsafe_external_paths(name):
    manifest = _manifest()
    manifest['external_data'][0]['path'] = name
    with pytest.raises(artifacts.ONNXArtifactError, match='relative'):
        artifacts.validate_manifest(manifest)


def test_inspection_reports_missing_extra_without_leaking_source_path(monkeypatch):
    monkeypatch.setitem(sys.modules, 'onnx', None)
    with pytest.raises(artifacts.ONNXArtifactError, match='optional onnx extra') as failure:
        artifacts.describe('/private/model.onnx', _variant(), [1])
    assert '/private' not in str(failure.value)


@pytest.mark.parametrize('adapter', ['gliner', 'hf_sequence_classification'])
@pytest.mark.parametrize('external', [False, True])
def test_describe_and_private_copy_from_another_cwd(
        graph, tmp_path, monkeypatch, adapter, external):
    path, variant, _ = graph(adapter=adapter, external=external)
    monkeypatch.chdir(path.parent)
    description = artifacts.describe(path.name, variant, [1, 4, 16])
    assert description['path'] == str(path.resolve())
    assert description['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert description['size_bytes'] == path.stat().st_size
    if external:
        data = path.with_name(path.name + '.data')
        assert description['external_data'] == [{'path': data.name,
            'sha256': hashlib.sha256(data.read_bytes()).hexdigest(),
            'size_bytes': data.stat().st_size}]
    else:
        assert description['external_data'] == []
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    variant['execution']['onnx_artifact'] = description
    with artifacts.verified_copy(description, variant, [1, 4, 16]) as copied:
        assert copied.is_absolute() and copied != path
        assert not copied.is_relative_to(tmp_path)
        assert copied.read_bytes() == path.read_bytes()
        assert stat.S_IMODE(copied.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(copied.stat().st_mode) == 0o600
        assert sorted(p.name for p in copied.parent.iterdir()) == sorted(
            [path.name] + [r['path'] for r in description['external_data']])
    assert not copied.parent.exists()


@pytest.mark.parametrize('adapter', ['gliner', 'hf_sequence_classification'])
@pytest.mark.parametrize('external', [False, True])
def test_verified_graph_executes_with_cpu_ort_only(graph, adapter, external):
    ort = pytest.importorskip('onnxruntime')
    np = pytest.importorskip('numpy')
    path, variant, embedding = graph(adapter=adapter, external=external)
    manifest = artifacts.describe(path, variant, [1, 3])
    with artifacts.verified_copy(manifest, variant, [1, 3]) as copied:
        path.write_bytes(b'original graph replaced after staging')
        if external:
            path.with_name(path.name + '.data').unlink()
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(copied), sess_options=options,
                                      providers=['CPUExecutionProvider'])
        assert session.get_providers() == ['CPUExecutionProvider']
        for batch in (1, 3):
            for length in (1, 7, variant['preparation']['limit']):
                ids = np.arange(batch * length, dtype=np.int64).reshape(batch, length) % 8
                actual, = session.run(None, {'input_ids': ids, 'attention_mask': np.ones_like(ids)})
                expected = embedding[ids]
                if adapter != 'gliner':
                    expected = expected.mean(axis=1)
                np.testing.assert_array_equal(actual, expected)
        del session


@pytest.mark.parametrize('mutate', [
    lambda m: setattr(m.opset_import[0], 'version', 18),
    lambda m: setattr(m.graph.input[0], 'name', 'wrong'),
    lambda m: setattr(m.graph.output[0], 'name', 'wrong'),
    lambda m: setattr(m.graph.input[0].type.tensor_type, 'elem_type', 6),
    lambda m: setattr(m.graph.output[0].type.tensor_type, 'elem_type', 10),
    lambda m: m.graph.input[0].type.tensor_type.shape.dim.pop(),
    lambda m: setattr(m.graph.output[0].type.tensor_type.shape.dim[-1], 'dim_value', 5),
    lambda m: setattr(m.graph.node[0], 'domain', 'custom.library'),
    lambda m: m.opset_import.add(domain='custom.library', version=1),
])
def test_incompatible_graph_contract_fails_without_runtime(graph, mutate):
    path, variant, _ = graph()
    _edit(path, mutate)
    with pytest.raises(artifacts.ONNXArtifactError):
        artifacts.describe(path, variant, [1, 8])


@pytest.mark.parametrize('adapter', ['gliner', 'hf_sequence_classification'])
def test_fixed_length_graph_is_rejected_instead_of_padding(graph, adapter):
    path, variant, _ = graph(adapter=adapter, length=512)
    with pytest.raises(artifacts.ONNXArtifactError, match='length axis must be dynamic'):
        artifacts.describe(path, variant, [1])


def test_static_batch_one_only_supports_a_singleton_grid(graph):
    path, variant, _ = graph(batch=1)
    artifacts.describe(path, variant, [1])
    for grid in ([1, 2], [2]):
        with pytest.raises(artifacts.ONNXArtifactError, match='batch axis'):
            artifacts.describe(path, variant, grid)


@pytest.mark.parametrize('grid', [[], (1,), [True], [0], [-1], [1.0]])
def test_invalid_batch_grids_are_rejected(graph, grid):
    path, variant, _ = graph()
    with pytest.raises(artifacts.ONNXArtifactError, match='batch sizes'):
        artifacts.describe(path, variant, grid)


@pytest.mark.parametrize('adapter', ['gliner', 'hf_sequence_classification'])
def test_adapter_limit_not_a_shared_hardcoded_classifier_limit(graph, adapter):
    path, variant, _ = graph(adapter=adapter)
    variant['preparation']['limit'] = 1024
    if adapter == 'gliner':
        with pytest.raises(artifacts.ONNXArtifactError, match='512'):
            artifacts.describe(path, variant, [1])
    else:
        artifacts.describe(path, variant, [1, 4])


@pytest.mark.parametrize(('key', 'value'), [('runtime', 'eager'), ('dtype', 'float16'),
    ('opset', True), ('opset', 18), ('cpu_policy', 'anything'), ('rules', [])])
def test_invalid_execution_contract_is_rejected(graph, key, value):
    path, variant, _ = graph()
    variant['execution'][key] = value
    with pytest.raises(artifacts.ONNXArtifactError, match='FP32 ORT'):
        artifacts.describe(path, variant, [1])


def test_model_metadata_checks_width_and_positional_capacity(graph, tmp_path):
    path, variant, _ = graph(adapter='hf_sequence_classification')
    config = tmp_path / 'config.json'
    variant['weights'] = {'path': str(tmp_path)}
    config.write_text('{"num_labels": 3, "max_position_embeddings": 1024}')
    artifacts.describe(path, variant, [1])
    config.write_text('{"num_labels": 2, "max_position_embeddings": 1024}')
    with pytest.raises(artifacts.ONNXArtifactError, match='labels differ'):
        artifacts.describe(path, variant, [1])
    config.write_text('{"num_labels": 3, "max_position_embeddings": 256}')
    with pytest.raises(artifacts.ONNXArtifactError, match='positional capacity'):
        artifacts.describe(path, variant, [1])


def test_gliner_encoder_metadata_checks_hidden_width(graph, tmp_path):
    path, variant, _ = graph()
    config = tmp_path / 'encoder_config' / 'config.json'
    config.parent.mkdir()
    config.write_text('{"hidden_size": 4, "max_position_embeddings": 512}')
    variant['weights'] = {'path': str(tmp_path)}
    artifacts.describe(path, variant, [1, 2])
    config.write_text('{"hidden_size": 5, "max_position_embeddings": 512}')
    with pytest.raises(artifacts.ONNXArtifactError, match='output width'):
        artifacts.describe(path, variant, [1, 2])


@pytest.mark.parametrize('field', ['offset', 'length'])
@pytest.mark.parametrize('value', ['-1', 'not-a-number', '+1', '1.0', ''])
def test_external_ranges_must_be_unsigned_decimal(graph, field, value):
    path, variant, _ = graph(external=True)
    _external_info(path, **{field: value})
    with pytest.raises(artifacts.ONNXArtifactError, match='range'):
        artifacts.describe(path, variant, [1])


@pytest.mark.parametrize('changes', [{'offset': '1000000'}, {'length': '1000000'},
                                   {'length': '0'}, {'length': '4'}, {'offset': '1'}])
def test_external_ranges_must_match_tensor_and_file_sizes(graph, changes):
    path, variant, _ = graph(external=True)
    _external_info(path, **changes)
    with pytest.raises(artifacts.ONNXArtifactError, match='range|length'):
        artifacts.describe(path, variant, [1])


def test_external_offset_and_omitted_length_are_supported(graph):
    path, variant, _ = graph(external=True)
    data = path.with_name(path.name + '.data')
    data.write_bytes(b'prefix' + data.read_bytes())
    _external_info(path, offset='6', length=None)
    artifacts.describe(path, variant, [1, 2])


@pytest.mark.parametrize('name', ['../secret.data', '/secret.data', r'..\secret.data',
                                 'C:/secret.data', './model.onnx.data'])
def test_external_graph_references_are_checked_before_reading_data(graph, name, monkeypatch):
    path, variant, _ = graph(external=True)
    _external_info(path, location=name)
    opened = []
    original = artifacts._open_file

    def observe(root, descriptor, relative):
        opened.append(relative)
        return original(root, descriptor, relative)

    monkeypatch.setattr(artifacts, '_open_file', observe)
    with pytest.raises(artifacts.ONNXArtifactError, match='relative'):
        artifacts.describe(path, variant, [1])
    assert opened == [path.name]


def test_external_symlinks_must_remain_inside_graph_directory(graph, tmp_path):
    path, variant, _ = graph(external=True)
    data = path.with_name(path.name + '.data')
    subdirectory = tmp_path / 'inside'
    subdirectory.mkdir()
    moved = subdirectory / 'weights'
    data.rename(moved)
    data.symlink_to(moved)
    artifacts.describe(path, variant, [1])
    data.unlink()
    outside = tmp_path.parent / (tmp_path.name + '-outside-private-data')
    outside.write_bytes(moved.read_bytes())
    data.symlink_to(outside)
    with pytest.raises(artifacts.ONNXArtifactError, match='stay inside'):
        artifacts.describe(path, variant, [1])


@pytest.mark.parametrize('kind', ['missing', 'directory', 'fifo'])
def test_external_data_requires_existing_regular_files(graph, kind):
    path, variant, _ = graph(external=True)
    data = path.with_name(path.name + '.data')
    data.unlink()
    if kind == 'directory':
        data.mkdir()
    elif kind == 'fifo':
        os.mkfifo(data)
    with pytest.raises(artifacts.ONNXArtifactError):
        artifacts.describe(path, variant, [1])


@pytest.mark.parametrize('part', ['graph', 'data'])
@pytest.mark.parametrize('resize', [False, True])
def test_verified_copy_detects_substitutions_and_corruption(graph, part, resize):
    path, variant, _ = graph(external=True)
    manifest = artifacts.describe(path, variant, [1, 4])
    target = path if part == 'graph' else path.with_name(path.name + '.data')
    content = bytearray(target.read_bytes())
    if resize:
        content.append(0)
    else:
        content[-1] ^= 1
    target.write_bytes(content)
    with pytest.raises(artifacts.ONNXArtifactError, match='changed since planning'):
        with artifacts.verified_copy(manifest, variant, [1, 4]):
            pytest.fail('A substituted artifact was accepted')


def test_manifest_cannot_add_unreferenced_external_files(graph, monkeypatch):
    path, variant, _ = graph()
    manifest = artifacts.describe(path, variant, [1])
    manifest['external_data'] = [{'path': 'private-unrelated-file', 'sha256': 'a' * 64,
                                  'size_bytes': 10}]
    opened = []
    original = artifacts._open_file

    def observe(root, descriptor, relative):
        opened.append(relative)
        return original(root, descriptor, relative)

    monkeypatch.setattr(artifacts, '_open_file', observe)
    with pytest.raises(artifacts.ONNXArtifactError, match='does not match the graph'):
        with artifacts.verified_copy(manifest, variant, [1]):
            pytest.fail('An unrelated manifest entry was trusted')
    assert opened == [path.name]


def test_staged_copy_is_independent_and_removed_on_body_failure(graph):
    path, variant, _ = graph(external=True)
    manifest = artifacts.describe(path, variant, [1, 2])
    with pytest.raises(RuntimeError, match='caller failure'):
        with artifacts.verified_copy(manifest, variant, [1, 2]) as copied:
            before = copied.read_bytes()
            path.write_bytes(b'replaced')
            assert copied.read_bytes() == before
            data = path.with_name(path.name + '.data')
            staged_data = copied.with_name(data.name)
            before_data = staged_data.read_bytes()
            data.write_bytes(b'replaced')
            assert staged_data.read_bytes() == before_data
            raise RuntimeError('caller failure')
    assert not copied.parent.exists()


def test_errors_hide_parser_messages_and_source_paths(graph):
    path, variant, _ = graph(filename='private-source-name.onnx')
    path.write_bytes(b'private parser failure contents')
    with pytest.raises(artifacts.ONNXArtifactError) as failure:
        artifacts.describe(path, variant, [1])
    assert str(failure.value) == 'ONNX graph protobuf is invalid'
    assert failure.value.__suppress_context__


def test_private_directory_is_removed_when_inspection_fails(graph, monkeypatch):
    path, variant, _ = graph()
    created = []
    original = artifacts.tempfile.TemporaryDirectory

    def observe(*args, **kwargs):
        temporary = original(*args, **kwargs)
        created.append(Path(temporary.name))
        return temporary

    monkeypatch.setattr(artifacts.tempfile, 'TemporaryDirectory', observe)
    _edit(path, lambda model: setattr(model.opset_import[0], 'version', 18))
    with pytest.raises(artifacts.ONNXArtifactError):
        artifacts.describe(path, variant, [1])
    assert created and all(not p.exists() for p in created)


def test_edited_manifest_hash_does_not_bypass_contract_validation(graph):
    path, variant, _ = graph()
    manifest = artifacts.describe(path, variant, [1])
    _edit(path, lambda model: setattr(model.graph.input[0].type.tensor_type.shape.dim[1],
                                      'dim_value', 512))
    manifest.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    size_bytes=path.stat().st_size)
    with pytest.raises(artifacts.ONNXArtifactError, match='length axis must be dynamic'):
        with artifacts.verified_copy(manifest, variant, [1]):
            pytest.fail('An edited graph contract was trusted')


def test_missing_manifest_external_entry_is_rejected(graph):
    path, variant, _ = graph(external=True)
    manifest = artifacts.describe(path, variant, [1])
    manifest['external_data'] = []
    with pytest.raises(artifacts.ONNXArtifactError, match='does not match the graph'):
        with artifacts.verified_copy(manifest, variant, [1]):
            pytest.fail('An incomplete inventory was accepted')


@pytest.mark.parametrize('key', ['basepath', 'foreign-library'])
def test_external_metadata_cannot_specify_alternate_base_paths(graph, key):
    path, variant, _ = graph(external=True)
    _external_info(path, **{key: '/private/source'})
    with pytest.raises(artifacts.ONNXArtifactError, match='external data metadata'):
        artifacts.describe(path, variant, [1])


def test_duplicate_external_metadata_is_rejected(graph):
    path, variant, _ = graph(external=True)
    _edit(path, lambda model: model.graph.initializer[0].external_data.add(
        key='location', value=path.name + '.data'))
    with pytest.raises(artifacts.ONNXArtifactError, match='duplicate'):
        artifacts.describe(path, variant, [1])


def test_nested_external_tensor_attributes_are_inventoried_and_executable(graph):
    import onnx
    ort = pytest.importorskip('onnxruntime')
    import numpy as np
    path, variant, embedding = graph(external=True)
    model = onnx.load(str(path), load_external_data=False)
    tensor = deepcopy(model.graph.initializer[0])
    del model.graph.initializer[:]
    model.graph.initializer.append(onnx.helper.make_tensor('condition', onnx.TensorProto.BOOL,
                                                         [], [True]))
    branches = []
    for name in ('then_branch', 'else_branch'):
        branches.append(onnx.helper.make_graph(
            [onnx.helper.make_node('Constant', [], ['branch_weight'], value=tensor)], name, [],
            [onnx.helper.make_tensor_value_info('branch_weight', onnx.TensorProto.FLOAT, [8, 4])]))
    model.graph.node.insert(0, onnx.helper.make_node('If', ['condition'], ['embedding'],
        then_branch=branches[0], else_branch=branches[1]))
    path.write_bytes(model.SerializeToString())
    manifest = artifacts.describe(path, variant, [1, 2])
    assert len(manifest['external_data']) == 1
    with artifacts.verified_copy(manifest, variant, [1, 2]) as copied:
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(copied), sess_options=options,
                                      providers=['CPUExecutionProvider'])
        ids = np.array([[0, 1]], dtype=np.int64)
        actual, = session.run(None, {'input_ids': ids, 'attention_mask': np.ones_like(ids)})
        np.testing.assert_array_equal(actual, embedding[ids])
        del session
    _edit(path, lambda graph: setattr(
        graph.graph.node[0].attribute[0].g.node[0].attribute[0].t.external_data[0],
        'value', '../outside-private-data'))
    with pytest.raises(artifacts.ONNXArtifactError, match='relative'):
        artifacts.describe(path, variant, [1, 2])


def test_all_external_references_are_validated_before_reading_any_data(
        graph, tmp_path, monkeypatch):
    import onnx
    path, variant, _ = graph(external=True)
    model = onnx.load(str(path), load_external_data=False)
    other = deepcopy(model.graph.initializer[0])
    other.name = 'other'
    other.external_data[0].value = 'outside-link'
    model.graph.initializer.append(other)
    path.write_bytes(model.SerializeToString())
    outside = tmp_path.parent / (tmp_path.name + '-outside')
    outside.write_bytes(b'private contents')
    (tmp_path / 'outside-link').symlink_to(outside)
    transferred = []
    original = artifacts._transfer

    def observe(source, destination, relative, expected=None):
        transferred.append(relative)
        return original(source, destination, relative, expected)

    monkeypatch.setattr(artifacts, '_transfer', observe)
    with pytest.raises(artifacts.ONNXArtifactError, match='stay inside'):
        artifacts.describe(path, variant, [1])
    assert transferred == [str(path.resolve())]


def test_external_file_symlink_substitution_between_resolve_and_open_is_rejected(
        graph, tmp_path, monkeypatch):
    path, variant, _ = graph(external=True)
    data = path.with_name(path.name + '.data')
    outside = tmp_path.parent / (tmp_path.name + '-outside')
    outside.write_bytes(data.read_bytes())
    original = artifacts.os.open
    swapped = []

    def substitute(name, flags, *args, **kwargs):
        if name == data.name and kwargs.get('dir_fd') is not None:
            data.unlink()
            data.symlink_to(outside)
            swapped.append(True)
        return original(name, flags, *args, **kwargs)

    monkeypatch.setattr(artifacts.os, 'open', substitute)
    with pytest.raises(artifacts.ONNXArtifactError, match='external data file'):
        artifacts.describe(path, variant, [1])
    assert swapped == [True]


def test_in_place_change_during_external_copy_is_rejected(graph, monkeypatch):
    path, variant, _ = graph(external=True)
    data = path.with_name(path.name + '.data')
    original = artifacts._open_file

    @contextmanager
    def changing(root, descriptor, relative):
        with original(root, descriptor, relative) as source:
            if relative == data.name:
                original_read = source.read

                def read(size):
                    value = original_read(size)
                    if value:
                        data.write_bytes(b'changed during copying')
                    return value

                monkeypatch.setattr(source, 'read', read)
            yield source

    monkeypatch.setattr(artifacts, '_open_file', changing)
    with pytest.raises(artifacts.ONNXArtifactError, match='changed while being copied'):
        artifacts.describe(path, variant, [1])


def test_inferred_shapes_are_checked_instead_of_only_declared_shapes(graph):
    import onnx
    path, variant, _ = graph()
    model = onnx.load(str(path))
    # A constant cannot satisfy arbitrary batch/token axes despite the output annotation.
    constant = onnx.helper.make_tensor('constant', onnx.TensorProto.FLOAT, [1, 2, 4], [0.] * 8)
    del model.graph.node[:]
    del model.graph.initializer[:]
    model.graph.node.append(onnx.helper.make_node('Constant', [], ['hidden'], value=constant))
    path.write_bytes(model.SerializeToString())
    with pytest.raises(artifacts.ONNXArtifactError, match='batch axis|length axis'):
        artifacts.describe(path, variant, [1, 2])


def test_internal_half_precision_tensors_are_rejected(graph):
    import onnx
    path, variant, _ = graph()
    _edit(path, lambda model: model.graph.initializer.append(onnx.helper.make_tensor(
        'half', onnx.TensorProto.FLOAT16, [1], [0.])))
    with pytest.raises(artifacts.ONNXArtifactError, match='FP32'):
        artifacts.describe(path, variant, [1])


@pytest.mark.parametrize('grow', [True, False])
def test_external_ranges_are_rechecked_against_the_actual_copied_size(graph, monkeypatch, grow):
    path, variant, _ = graph(external=True)
    _external_info(path, length=None)
    data = path.with_name(path.name + '.data')
    original = artifacts._transfer

    def resize(source, destination, relative, expected=None):
        if relative == data.name:
            value = data.read_bytes()
            data.write_bytes(value + b'added after range check' if grow else value[:-4])
        return original(source, destination, relative, expected)

    monkeypatch.setattr(artifacts, '_transfer', resize)
    with pytest.raises(artifacts.ONNXArtifactError, match='range'):
        artifacts.describe(path, variant, [1])


@pytest.mark.parametrize('dtype', ['uint8', 'int8'])
@pytest.mark.parametrize('cast', ['Cast', 'CastLike'])
@pytest.mark.parametrize('external', [False, True])
def test_quantized_embedding_cast_to_fp32_is_rejected(graph, dtype, cast, external):
    import numpy as np
    import onnx
    path, variant, embedding = graph()
    model = onnx.load(str(path))
    model.graph.initializer[0].CopyFrom(onnx.numpy_helper.from_array(
        embedding.astype(getattr(np, dtype)), name='embedding'))
    model.graph.node[0].output[0] = 'quantized_hidden'
    if cast == 'Cast':
        node = onnx.helper.make_node('Cast', ['quantized_hidden'], ['hidden'],
                                     to=onnx.TensorProto.FLOAT)
    else:
        model.graph.initializer.append(onnx.helper.make_tensor(
            'float_reference', onnx.TensorProto.FLOAT, [], [0.]))
        node = onnx.helper.make_node('CastLike', ['quantized_hidden', 'float_reference'],
                                     ['hidden'])
    model.graph.node.append(node)
    onnx.save_model(model, str(path), save_as_external_data=external,
                    all_tensors_to_one_file=True, location='embedding.data', size_threshold=0)
    onnx.checker.check_model(str(path), full_check=True)
    with pytest.raises(artifacts.ONNXArtifactError, match='quantized.*FP32'):
        artifacts.describe(path, variant, [1, 2])


@pytest.mark.parametrize('external', [False, True])
def test_widened_integer_matmul_cannot_masquerade_as_fp32(graph, external):
    import numpy as np
    import onnx
    path, variant, embedding = graph()
    model = onnx.load(str(path))
    model.graph.initializer[0].CopyFrom(onnx.numpy_helper.from_array(
        embedding.astype(np.uint8), name='embedding'))
    model.graph.initializer.append(onnx.numpy_helper.from_array(
        np.eye(4, dtype=np.uint8), name='projection'))
    model.graph.node[0].output[0] = 'tokens'
    model.graph.node.extend([
        onnx.helper.make_node('Cast', ['tokens'], ['tokens32'], to=onnx.TensorProto.INT32),
        onnx.helper.make_node('Cast', ['projection'], ['wide'], to=onnx.TensorProto.INT32),
        onnx.helper.make_node('Identity', ['wide'], ['weights32']),
        onnx.helper.make_node('MatMul', ['tokens32', 'weights32'], ['integer']),
        onnx.helper.make_node('Cast', ['integer'], ['hidden'], to=onnx.TensorProto.FLOAT),
    ])
    onnx.save_model(model, str(path), save_as_external_data=external,
                    all_tensors_to_one_file=True, location='weights.data', size_threshold=0)
    onnx.checker.check_model(str(path), full_check=True)
    with pytest.raises(artifacts.ONNXArtifactError, match='quantized.*FP32'):
        artifacts.describe(path, variant, [1, 2])


@pytest.mark.parametrize('dtype', ['int8', 'uint8', 'int16', 'uint16'])
@pytest.mark.parametrize('wide', ['INT32', 'INT64'])
@pytest.mark.parametrize('cast', ['Cast', 'CastLike'])
@pytest.mark.parametrize(
    'layout', ['before_gather', 'after_gather', 'captured', 'returned', 'local'])
@pytest.mark.parametrize('constant', [False, True])
def test_narrow_embedding_provenance_survives_widening(
        graph, dtype, wide, cast, layout, constant):
    import numpy as np
    import onnx
    path, variant, embedding = graph()
    model = onnx.load(str(path))
    tensor = onnx.numpy_helper.from_array(embedding.astype(getattr(np, dtype)), name='embedding')
    del model.graph.node[:]
    del model.graph.initializer[:]
    if constant:
        model.graph.node.append(onnx.helper.make_node('Constant', [], ['embedding'], value=tensor))
    else:
        model.graph.initializer.append(tensor)
    model.graph.initializer.extend([
        onnx.helper.make_tensor('wide_reference', getattr(onnx.TensorProto, wide), [], [0]),
        onnx.helper.make_tensor('float_reference', onnx.TensorProto.FLOAT, [], [0.]),
        onnx.helper.make_tensor('condition', onnx.TensorProto.BOOL, [], [True]),
    ])

    def convert(source, output, target):
        if cast == 'Cast':
            return onnx.helper.make_node('Cast', [source], [output],
                                         to=getattr(onnx.TensorProto, target))
        reference = 'float_reference' if target == 'FLOAT' else 'wide_reference'
        return onnx.helper.make_node('CastLike', [source, reference], [output])

    if layout == 'after_gather':
        model.graph.node.append(onnx.helper.make_node(
            'Gather', ['embedding', 'input_ids'], ['narrow'], axis=0))
        source = 'narrow'
    else:
        source = 'embedding'
    model.graph.node.extend([
        onnx.helper.make_node('Identity', [source], ['aliased']),
        convert('aliased', 'wide', wide),
        onnx.helper.make_node('Identity', ['wide'], ['weights']),
    ])
    if layout == 'captured':
        branch = onnx.helper.make_graph([
            onnx.helper.make_node('Gather', ['weights', 'input_ids'], ['tokens'], axis=0),
            convert('tokens', 'result', 'FLOAT'),
        ], 'captured_weights', [], [onnx.helper.make_tensor_value_info(
            'result', onnx.TensorProto.FLOAT, ['batch', 'tokens', 4])])
        model.graph.node.append(onnx.helper.make_node(
            'If', ['condition'], ['hidden'], then_branch=branch, else_branch=branch))
    else:
        if layout == 'returned':
            branch = onnx.helper.make_graph([
                onnx.helper.make_node('Identity', ['weights'], ['result']),
            ], 'returned_weights', [], [onnx.helper.make_tensor_value_info(
                'result', getattr(onnx.TensorProto, wide), [8, 4])])
            model.graph.node.append(onnx.helper.make_node(
                'If', ['condition'], ['returned'], then_branch=branch, else_branch=branch))
            source = 'returned'
        else:
            source = 'weights'
        if layout == 'after_gather':
            model.graph.node.append(convert(source, 'hidden', 'FLOAT'))
        else:
            model.graph.node.extend([
                convert(source, 'float_weights', 'FLOAT'),
                onnx.helper.make_node('Gather', ['float_weights', 'input_ids'], ['hidden'], axis=0),
            ])
    if layout == 'local':
        local_weights = [] if constant else [deepcopy(model.graph.initializer[0])]
        if not constant:
            del model.graph.initializer[0]
        branch = onnx.helper.make_graph(list(model.graph.node), 'local_weights', [],
                                         list(model.graph.output), local_weights)
        del model.graph.node[:]
        model.graph.node.append(onnx.helper.make_node(
            'If', ['condition'], ['hidden'], then_branch=branch, else_branch=branch))
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    with pytest.raises(artifacts.ONNXArtifactError, match='quantized.*FP32'):
        artifacts.describe(path, variant, [1, 2])


def test_matmul_integer_followed_by_fp32_cast_is_rejected(graph):
    import onnx
    path, variant, _ = graph()
    model = onnx.load(str(path))
    del model.graph.initializer[:]
    model.graph.initializer.extend([
        onnx.helper.make_tensor('axes', onnx.TensorProto.INT64, [1], [2]),
        onnx.helper.make_tensor('quantized_weight', onnx.TensorProto.UINT8, [1, 4], [1, 2, 3, 4]),
    ])
    del model.graph.node[:]
    model.graph.node.extend([
        onnx.helper.make_node('Cast', ['input_ids'], ['quantized_ids'], to=onnx.TensorProto.UINT8),
        onnx.helper.make_node('Unsqueeze', ['quantized_ids', 'axes'], ['quantized_input']),
        onnx.helper.make_node('MatMulInteger', ['quantized_input', 'quantized_weight'],
                              ['integer']),
        onnx.helper.make_node('Cast', ['integer'], ['hidden'], to=onnx.TensorProto.FLOAT),
    ])
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    with pytest.raises(artifacts.ONNXArtifactError, match='quantized.*FP32'):
        artifacts.describe(path, variant, [1, 2])


@pytest.mark.parametrize('operator', ['QuantizeLinear', 'DequantizeLinear', 'DynamicQuantizeLinear',
                                    'QLinearMatMul', 'QLinearConv', 'MatMulInteger', 'ConvInteger'])
def test_explicit_quantized_operators_are_rejected_even_with_fp32_outputs(graph, operator):
    import onnx
    path, variant, _ = graph()
    model = onnx.load(str(path))
    for name, dtype, shape, values in [
        ('scale', onnx.TensorProto.FLOAT, [], [1.]),
        ('zero', onnx.TensorProto.UINT8, [], [0]),
        ('float_values', onnx.TensorProto.FLOAT, [2, 2], [1., 2., 3., 4.]),
        ('integer_values', onnx.TensorProto.UINT8, [2, 2], [1, 2, 3, 4]),
        ('conv_data', onnx.TensorProto.UINT8, [1, 1, 2, 2], [1, 2, 3, 4]),
        ('conv_weight', onnx.TensorProto.UINT8, [1, 1, 1, 1], [1]),
    ]:
        model.graph.initializer.append(onnx.helper.make_tensor(name, dtype, shape, values))
    inputs = {
        'QuantizeLinear': ['float_values', 'scale', 'zero'],
        'DequantizeLinear': ['integer_values', 'scale', 'zero'],
        'DynamicQuantizeLinear': ['float_values'],
        'QLinearMatMul': ['integer_values', 'scale', 'zero', 'integer_values', 'scale', 'zero',
                         'scale', 'zero'],
        'QLinearConv': ['conv_data', 'scale', 'zero', 'conv_weight', 'scale', 'zero',
                        'scale', 'zero'],
        'MatMulInteger': ['integer_values', 'integer_values'],
        'ConvInteger': ['conv_data', 'conv_weight'],
    }[operator]
    outputs = (['quantized', 'quantized_scale', 'quantized_zero']
               if operator == 'DynamicQuantizeLinear' else ['quantized'])
    model.graph.node.append(onnx.helper.make_node(operator, inputs, outputs))
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    with pytest.raises(artifacts.ONNXArtifactError, match='quantized.*FP32'):
        artifacts.describe(path, variant, [1, 2])


def test_quantized_operators_in_nested_graphs_are_rejected(graph):
    import onnx
    path, variant, _ = graph()
    model = onnx.load(str(path))
    model.graph.initializer.extend([
        onnx.helper.make_tensor('condition', onnx.TensorProto.BOOL, [], [True]),
        onnx.helper.make_tensor('integer_values', onnx.TensorProto.UINT8, [2, 2], [1, 2, 3, 4]),
    ])
    branch = onnx.helper.make_graph([
        onnx.helper.make_node('MatMulInteger', ['integer_values', 'integer_values'], ['integer']),
        onnx.helper.make_node('Cast', ['integer'], ['result'], to=onnx.TensorProto.FLOAT),
    ], 'quantized_branch', [], [
        onnx.helper.make_tensor_value_info('result', onnx.TensorProto.FLOAT, [2, 2])])
    model.graph.node.append(onnx.helper.make_node('If', ['condition'], ['unused'],
                                                then_branch=branch, else_branch=branch))
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    with pytest.raises(artifacts.ONNXArtifactError, match='quantized.*FP32'):
        artifacts.describe(path, variant, [1, 2])


@pytest.mark.parametrize('external', [False, True])
def test_integer_metadata_and_token_ops_remain_supported_and_execute(graph, external):
    import onnx
    ort = pytest.importorskip('onnxruntime')
    import numpy as np
    path, variant, embedding = graph()
    model = onnx.load(str(path))
    model.graph.initializer.extend([
        onnx.helper.make_tensor('metadata_zero', onnx.TensorProto.UINT8, [], [0]),
        onnx.helper.make_tensor('width', onnx.TensorProto.INT32, [1], [4]),
    ])
    del model.graph.node[:]
    model.graph.node.extend([
        onnx.helper.make_node('Cast', ['metadata_zero'], ['zero'], to=onnx.TensorProto.INT64),
        onnx.helper.make_node('Cast', ['width'], ['width64'], to=onnx.TensorProto.INT64),
        onnx.helper.make_node('Cast', ['input_ids'], ['ids32'], to=onnx.TensorProto.INT32),
        onnx.helper.make_node('Cast', ['ids32'], ['ids64'], to=onnx.TensorProto.INT64),
        onnx.helper.make_node('Cast', ['attention_mask'], ['mask'], to=onnx.TensorProto.BOOL),
        onnx.helper.make_node('Where', ['mask', 'ids64', 'zero'], ['masked_ids']),
        onnx.helper.make_node('Gather', ['embedding', 'masked_ids'], ['tokens'], axis=0),
        onnx.helper.make_node('Shape', ['input_ids'], ['input_shape']),
        onnx.helper.make_node('Concat', ['input_shape', 'width64'], ['hidden_shape'], axis=0),
        onnx.helper.make_node('Reshape', ['tokens', 'hidden_shape'], ['hidden']),
    ])
    onnx.save_model(model, str(path), save_as_external_data=external,
                    all_tensors_to_one_file=True, location='integer-metadata.data',
                    size_threshold=0)
    manifest = artifacts.describe(path, variant, [1, 2])
    with artifacts.verified_copy(manifest, variant, [1, 2]) as copied:
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(copied), sess_options=options,
                                      providers=['CPUExecutionProvider'])
        for batch, length in ((1, 1), (2, 7), (1, variant['preparation']['limit'])):
            ids = np.arange(batch * length, dtype=np.int64).reshape(batch, length) % 8
            mask = (ids % 2).astype(np.int64)
            actual, = session.run(None, {'input_ids': ids, 'attention_mask': mask})
            np.testing.assert_array_equal(actual, embedding[np.where(mask, ids, 0)])
        del session


def _layout_roundtrip(op, source, output):
    import onnx
    make = onnx.helper.make_node
    if op == 'Transpose':
        return [make(op, [source], ['layout_mid'], perm=[1, 0]),
                make(op, ['layout_mid'], [output], perm=[1, 0])]
    if op in ('Unsqueeze', 'Squeeze'):
        return [make('Unsqueeze', [source, 'layout_axes'], ['layout_mid']),
                make('Squeeze', ['layout_mid', 'layout_axes'], [output])]
    if op == 'Flatten':
        return [make(op, [source], [output], axis=1)]
    return [make('Shape', [source], ['layout_shape']),
            make(op, [source, 'layout_shape'], [output])]


@pytest.mark.parametrize('layout', ['Reshape', 'Transpose', 'Unsqueeze', 'Squeeze',
                                    'Flatten', 'Expand'])
@pytest.mark.parametrize('position', ['before_widening', 'after_widening', 'after_gather'])
@pytest.mark.parametrize('wide', ['INT32', 'INT64'])
def test_narrow_embedding_provenance_survives_layout(graph, layout, position, wide):
    import numpy as np
    import onnx
    path, variant, embedding = graph()
    model = onnx.load(str(path))
    model.graph.initializer[0].CopyFrom(onnx.numpy_helper.from_array(
        embedding.astype(np.uint8), name='embedding'))
    model.graph.initializer.extend([
        onnx.helper.make_tensor('layout_axes', onnx.TensorProto.INT64, [1], [0]),
        onnx.helper.make_tensor('scale', onnx.TensorProto.FLOAT, [], [0.5]),
    ])
    del model.graph.node[:]
    source = 'embedding'
    if position == 'after_gather':
        model.graph.node.append(onnx.helper.make_node(
            'Gather', [source, 'input_ids'], ['gathered'], axis=0))
        # Keep the layout helper's rank-two input while retaining the gathered values.
        model.graph.node.append(onnx.helper.make_node(
            'Flatten', ['gathered'], ['flat'], axis=2))
        source = 'flat'
    if position != 'before_widening':
        model.graph.node.append(onnx.helper.make_node(
            'Cast', [source], ['wide'], to=getattr(onnx.TensorProto, wide)))
        source = 'wide'
    model.graph.node.extend(_layout_roundtrip(layout, source, 'laid_out'))
    source = 'laid_out'
    if position == 'before_widening':
        model.graph.node.append(onnx.helper.make_node(
            'Cast', [source], ['wide'], to=getattr(onnx.TensorProto, wide)))
        source = 'wide'
    if position != 'after_gather':
        model.graph.node.append(onnx.helper.make_node(
            'Gather', [source, 'input_ids'], ['gathered'], axis=0))
        source = 'gathered'
    else:
        model.graph.node.extend([
            onnx.helper.make_node('Shape', ['input_ids'], ['ids_shape']),
            onnx.helper.make_node('Constant', [], ['width'], value=onnx.helper.make_tensor(
                'width_value', onnx.TensorProto.INT64, [1], [4])),
            onnx.helper.make_node('Concat', ['ids_shape', 'width'], ['hidden_shape'], axis=0),
            onnx.helper.make_node('Reshape', [source, 'hidden_shape'], ['restored']),
        ])
        source = 'restored'
    model.graph.node.extend([
        onnx.helper.make_node('Cast', [source], ['floating'], to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node('Mul', ['floating', 'scale'], ['hidden']),
    ])
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    with pytest.raises(artifacts.ONNXArtifactError, match='quantized.*FP32'):
        artifacts.describe(path, variant, [1, 2])


@pytest.mark.parametrize('after_gather', [False, True])
@pytest.mark.parametrize('operator', ['Add', 'Sub', 'Mul', 'Div', 'Mod', 'Pow',
                                      'Neg', 'Abs', 'Min', 'Max'])
def test_narrow_weight_integer_arithmetic_is_rejected(graph, after_gather, operator):
    import numpy as np
    import onnx
    path, variant, embedding = graph()
    model = onnx.load(str(path))
    model.graph.initializer[0].CopyFrom(onnx.numpy_helper.from_array(
        embedding.astype(np.uint8), name='embedding'))
    model.graph.initializer.extend([
        onnx.helper.make_tensor('zero_point', onnx.TensorProto.INT32, [], [1]),
        onnx.helper.make_tensor('scale', onnx.TensorProto.FLOAT, [], [0.5]),
    ])
    make = onnx.helper.make_node
    del model.graph.node[:]
    model.graph.node.append(make('Cast', ['embedding'], ['wide'],
                                 to=onnx.TensorProto.INT32))
    source = 'wide'
    if after_gather:
        model.graph.node.append(make('Gather', [source, 'input_ids'], ['gathered'], axis=0))
        source = 'gathered'
    operands = [source] if operator in ('Neg', 'Abs') else [source, 'zero_point']
    model.graph.node.append(make(operator, operands, ['adjusted']))
    source = 'adjusted'
    if not after_gather:
        model.graph.node.append(make('Gather', [source, 'input_ids'], ['gathered'], axis=0))
        source = 'gathered'
    model.graph.node.extend([
        make('Cast', [source], ['floating'], to=onnx.TensorProto.FLOAT),
        make('Mul', ['floating', 'scale'], ['hidden']),
    ])
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    with pytest.raises(artifacts.ONNXArtifactError, match='quantized.*FP32'):
        artifacts.describe(path, variant, [1, 2])


@pytest.mark.parametrize('inferred', [False, True])
@pytest.mark.parametrize('bounds', [[], ['clip_min'], ['', 'clip_max'],
                                   ['clip_min', 'clip_max']])
def test_narrow_weight_provenance_survives_clip(graph, inferred, bounds):
    import numpy as np
    import onnx
    path, _, embedding = graph(adapter='hf_sequence_classification')
    model = onnx.load(str(path))
    model.graph.initializer[0].CopyFrom(onnx.numpy_helper.from_array(
        embedding.astype(np.uint8), name='embedding'))
    model.graph.initializer.extend([
        onnx.helper.make_tensor('zero_point', onnx.TensorProto.INT32, [], [2]),
        onnx.helper.make_tensor('clip_min', onnx.TensorProto.INT32, [], [-1]),
        onnx.helper.make_tensor('clip_max', onnx.TensorProto.INT32, [], [1]),
    ])
    make = onnx.helper.make_node
    del model.graph.node[:]
    model.graph.node.extend([
        make('Cast', ['embedding'], ['wide'], to=onnx.TensorProto.INT32),
        make('Sub', ['wide', 'zero_point'], ['adjusted']),
        make('Clip', ['adjusted', *bounds], ['clipped']),
        make('Cast', ['clipped'], ['floating'], to=onnx.TensorProto.FLOAT),
        make('Mul', ['input_ids', 'attention_mask'], ['ids']),
        make('Gather', ['floating', 'ids'], ['tokens'], axis=0),
        make('ReduceMean', ['tokens'], ['logits'], axes=[1], keepdims=0),
    ])
    onnx.checker.check_model(model, full_check=True)
    if inferred:
        model = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
    with pytest.raises(artifacts.ONNXArtifactError, match='quantized.*FP32'):
        artifacts._inspect(model, ('logits', 2, 3, {1, 2}), onnx, inferred=inferred)


@pytest.mark.parametrize('dtype', ['UINT8', 'INT16'])
@pytest.mark.parametrize('widen_first', [False, True])
@pytest.mark.parametrize('clip_bounds', [None, [], ['zero'], ['', 'one'], ['zero', 'one']])
def test_narrow_mask_integer_arithmetic_remains_metadata(graph, dtype, widen_first, clip_bounds):
    import numpy as np
    import onnx
    ort = pytest.importorskip('onnxruntime')
    path, variant, embedding = graph()
    model = onnx.load(str(path))
    model.graph.node[0].output[0] = 'tokens'
    integer_type = onnx.TensorProto.INT32 if widen_first else getattr(onnx.TensorProto, dtype)
    model.graph.initializer.extend([
        onnx.helper.make_tensor('zero', integer_type, [], [0]),
        onnx.helper.make_tensor('one', integer_type, [], [1]),
        onnx.helper.make_tensor('axes', onnx.TensorProto.INT64, [1], [2]),
    ])
    make = onnx.helper.make_node
    model.graph.node.append(make('Cast', ['attention_mask'], ['short_mask'],
                                 to=getattr(onnx.TensorProto, dtype)))
    source = 'short_mask'
    if widen_first:
        model.graph.node.append(make('Cast', [source], ['wide_mask'],
                                     to=onnx.TensorProto.INT32))
        source = 'wide_mask'
    model.graph.node.append(make('Sub', [source, 'zero' if widen_first else source],
                                 ['adjusted']))
    source = 'adjusted'
    if clip_bounds is not None:
        model.graph.node.append(make('Clip', [source, *clip_bounds], ['clipped']))
        source = 'clipped'
    model.graph.node.extend([
        make('Cast', [source], ['mask'], to=onnx.TensorProto.FLOAT),
        make('Unsqueeze', ['mask', 'axes'], ['expanded']),
        make('Mul', ['tokens', 'expanded'], ['hidden']),
    ])
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    artifacts.describe(path, variant, [1, 2])
    # ORT has no CPU Sub kernel for the narrow integer types.
    if widen_first:
        session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        ids = np.array([[0, 1, 7], [3, 2, 4]], dtype=np.int64)
        mask = ids % 2
        actual, = session.run(None, {'input_ids': ids, 'attention_mask': mask})
        np.testing.assert_array_equal(actual, embedding[ids] * mask[..., None])


@pytest.mark.parametrize('constant_node', [True, False])
@pytest.mark.parametrize('dims', [[], [1]])
def test_inverted_mask_allows_narrow_scalar_not_tensor(graph, constant_node, dims):
    import numpy as np
    import onnx
    ort = pytest.importorskip('onnxruntime')
    path, variant, embedding = graph()
    model = onnx.load(str(path))
    model.graph.node[0].output[0] = 'tokens'
    make = onnx.helper.make_node
    one = onnx.helper.make_tensor('one', onnx.TensorProto.UINT8, dims, [1])
    if constant_node:
        model.graph.node.append(make('Constant', [], ['one'], value=one))
    else:
        model.graph.initializer.append(one)
    model.graph.initializer.append(
        onnx.helper.make_tensor('axes', onnx.TensorProto.INT64, [1], [2]))
    model.graph.node.extend([
        make('Cast', ['one'], ['wide'], to=onnx.TensorProto.INT64),
        make('Sub', ['wide', 'attention_mask'], ['adjusted']),
        make('Cast', ['adjusted'], ['mask'], to=onnx.TensorProto.FLOAT),
        make('Unsqueeze', ['mask', 'axes'], ['expanded']),
        make('Mul', ['tokens', 'expanded'], ['hidden']),
    ])
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    if dims:
        with pytest.raises(artifacts.ONNXArtifactError, match='quantized.*FP32'):
            artifacts.describe(path, variant, [1, 2])
        return
    artifacts.describe(path, variant, [1, 2])
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    ids = np.array([[0, 1, 7], [3, 2, 4]], dtype=np.int64)
    mask = ids % 2
    actual, = session.run(None, {'input_ids': ids, 'attention_mask': mask})
    np.testing.assert_array_equal(actual, embedding[ids] * (1 - mask[..., None]))


@pytest.mark.parametrize('dtype', ['INT16', 'UINT16'])
@pytest.mark.parametrize('layout', ['Reshape', 'Transpose', 'Unsqueeze', 'Squeeze',
                                    'Flatten', 'Expand'])
@pytest.mark.parametrize('cast_first', [False, True])
def test_narrow_mask_conversion_is_not_a_weight(graph, dtype, layout, cast_first):
    import numpy as np
    import onnx
    ort = pytest.importorskip('onnxruntime')
    path, variant, embedding = graph()
    model = onnx.load(str(path))
    model.graph.node[0].output[0] = 'tokens'
    model.graph.initializer.extend([
        onnx.helper.make_tensor('axes', onnx.TensorProto.INT64, [1], [2]),
        onnx.helper.make_tensor('layout_axes', onnx.TensorProto.INT64, [1], [0]),
    ])
    model.graph.node.append(
        onnx.helper.make_node('Cast', ['attention_mask'], ['short_mask'],
                              to=getattr(onnx.TensorProto, dtype)))
    if cast_first:
        model.graph.node.append(onnx.helper.make_node(
            'Cast', ['short_mask'], ['float_mask'], to=onnx.TensorProto.FLOAT))
        model.graph.node.extend(_layout_roundtrip(layout, 'float_mask', 'mask'))
    else:
        model.graph.node.extend(_layout_roundtrip(layout, 'short_mask', 'laid_out'))
        model.graph.node.append(onnx.helper.make_node(
            'Cast', ['laid_out'], ['mask'], to=onnx.TensorProto.FLOAT))
    model.graph.node.extend([
        onnx.helper.make_node('Unsqueeze', ['mask', 'axes'], ['expanded']),
        onnx.helper.make_node('Mul', ['tokens', 'expanded'], ['hidden']),
    ])
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    artifacts.describe(path, variant, [1, 2])
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    ids = np.array([[0, 1, 7], [3, 2, 4]], dtype=np.int64)
    mask = ids % 2
    actual, = session.run(None, {'input_ids': ids, 'attention_mask': mask})
    np.testing.assert_array_equal(actual, embedding[ids] * mask[..., None])


def test_narrow_integer_metadata_does_not_taint_fp32_data(graph):
    import numpy as np
    import onnx
    ort = pytest.importorskip('onnxruntime')
    path, variant, embedding = graph()
    model = onnx.load(str(path))
    model.graph.initializer.extend([
        onnx.helper.make_tensor('narrow_index', onnx.TensorProto.UINT8, [1], [1]),
        onnx.helper.make_tensor('narrow_shape', onnx.TensorProto.INT8, [8, 4], [0] * 32),
        onnx.helper.make_tensor('condition', onnx.TensorProto.BOOL, [], [True]),
    ])
    branch = onnx.helper.make_graph([
        onnx.helper.make_node('Cast', ['narrow_index'], ['wide_index'], to=onnx.TensorProto.INT64),
        onnx.helper.make_node('Identity', ['wide_index'], ['result']),
    ], 'metadata_branch', [], [
        onnx.helper.make_tensor_value_info('result', onnx.TensorProto.INT64, [1])])
    del model.graph.node[:]
    model.graph.node.extend([
        onnx.helper.make_node('If', ['condition'], ['index'],
                              then_branch=branch, else_branch=branch),
        onnx.helper.make_node('Cast', ['input_ids'], ['ids8'], to=onnx.TensorProto.INT8),
        onnx.helper.make_node('Identity', ['ids8'], ['token_ids']),
        onnx.helper.make_node('CastLike', ['token_ids', 'index'], ['ids']),
        onnx.helper.make_node('CastLike', ['embedding', 'index'], ['integer_embedding']),
        onnx.helper.make_node('Cast', ['integer_embedding'], ['float_embedding'],
                              to=onnx.TensorProto.FLOAT),
        onnx.helper.make_node('Gather', ['float_embedding', 'ids'], ['tokens'], axis=0),
        onnx.helper.make_node('Shape', ['narrow_shape'], ['embedding_shape']),
        onnx.helper.make_node('Gather', ['embedding_shape', 'index'], ['width'], axis=0),
        onnx.helper.make_node('Shape', ['input_ids'], ['input_shape']),
        onnx.helper.make_node('Concat', ['input_shape', 'width'], ['hidden_shape'], axis=0),
        onnx.helper.make_node('Reshape', ['tokens', 'hidden_shape'], ['hidden']),
    ])
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    artifacts.describe(path, variant, [1, 2])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options,
                                  providers=['CPUExecutionProvider'])
    ids = np.array([[0, 1, 7], [3, 2, 4]], dtype=np.int64)
    actual, = session.run(None, {'input_ids': ids, 'attention_mask': np.ones_like(ids)})
    np.testing.assert_array_equal(actual, embedding[ids])


@pytest.mark.parametrize('router', ['Split', 'Concat', 'Where'])
@pytest.mark.parametrize('other', ['narrow', 'unknown', 'metadata'])
@pytest.mark.parametrize('reverse', [False, True])
def test_widened_narrow_weights_survive_data_routers(graph, router, other, reverse):
    import numpy as np
    import onnx
    path, variant, embedding = graph()
    model = onnx.load(str(path))
    model.graph.initializer[0].CopyFrom(onnx.numpy_helper.from_array(
        embedding.astype(np.uint8), name='embedding'))
    model.graph.initializer.extend([
        onnx.helper.make_tensor('ordinary', onnx.TensorProto.INT64, [8, 4], [0] * 32),
        onnx.helper.make_tensor('parts', onnx.TensorProto.INT64, [2], [4, 4]),
        onnx.helper.make_tensor('condition', onnx.TensorProto.BOOL, [], [True]),
    ])
    del model.graph.node[:]
    make = onnx.helper.make_node
    model.graph.node.append(make('Cast', ['embedding'], ['wide'], to=onnx.TensorProto.INT64))
    alternative = {'narrow': 'wide', 'unknown': 'ordinary', 'metadata': 'attention_mask'}[other]
    operands = ['wide', alternative]
    if reverse:
        operands.reverse()
    if router == 'Split':
        model.graph.node.extend([
            make('Split', ['wide', 'parts'], ['left', 'right'], axis=0),
            make('Concat', ['left', 'right'], ['routed'], axis=0),
        ])
    elif router == 'Where':
        model.graph.node.append(make('Where', ['condition', *operands], ['routed']))
    else:
        model.graph.node.append(make('Concat', operands, ['routed'], axis=0))
    model.graph.node.extend([
        make('Cast', ['routed'], ['floating'], to=onnx.TensorProto.FLOAT),
        make('Gather', ['floating', 'input_ids'], ['hidden'], axis=0),
    ])
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    with pytest.raises(artifacts.ONNXArtifactError, match='quantized.*FP32'):
        artifacts.describe(path, variant, [1, 2])


@pytest.mark.parametrize('router', ['Concat', 'Split', 'If'])
def test_int16_mask_routing_remains_metadata_and_executes(graph, router):
    import numpy as np
    import onnx
    ort = pytest.importorskip('onnxruntime')
    path, variant, embedding = graph()
    model = onnx.load(str(path))
    make = onnx.helper.make_node
    model.graph.node[0].output[0] = 'tokens'
    model.graph.initializer.extend([
        onnx.helper.make_tensor('axes', onnx.TensorProto.INT64, [1], [2]),
        onnx.helper.make_tensor('parts', onnx.TensorProto.INT64, [2], [1, 1]),
        onnx.helper.make_tensor('condition', onnx.TensorProto.BOOL, [], [True]),
    ])
    model.graph.node.extend([
        make('Cast', ['attention_mask'], ['short_mask'], to=onnx.TensorProto.INT16),
        make('Unsqueeze', ['short_mask', 'axes'], ['expanded']),
    ])
    if router == 'If':
        branch = onnx.helper.make_graph([
            make('Identity', ['expanded'], ['result']),
        ], 'mask_branch', [], [onnx.helper.make_tensor_value_info(
            'result', onnx.TensorProto.INT16, ['batch', 'tokens', 1])])
        model.graph.node.append(make('If', ['condition'], ['routed'],
                                     then_branch=branch, else_branch=branch))
    else:
        model.graph.node.append(make('Concat', ['expanded', 'expanded'], ['joined'], axis=2))
        if router == 'Split':
            model.graph.node.append(make('Split', ['joined', 'parts'], ['routed', 'unused'],
                                         axis=2))
        else:
            model.graph.initializer.append(
                onnx.helper.make_tensor('first', onnx.TensorProto.INT64, [1], [0]))
            model.graph.node.append(make('Gather', ['joined', 'first'], ['routed'], axis=2))
    model.graph.node.extend([
        make('Cast', ['routed'], ['mask'], to=onnx.TensorProto.FLOAT),
        make('Mul', ['tokens', 'mask'], ['hidden']),
    ])
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    artifacts.describe(path, variant, [1, 2])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options,
                                  providers=['CPUExecutionProvider'])
    ids = np.array([[0, 1, 7], [3, 2, 4]], dtype=np.int64)
    mask = ids % 2
    actual, = session.run(None, {'input_ids': ids, 'attention_mask': mask})
    np.testing.assert_array_equal(actual, embedding[ids] * mask[..., None])


@pytest.mark.parametrize('swap_else', [False, True])
@pytest.mark.parametrize('selected', [0, 1])
def test_if_origins_join_corresponding_outputs_not_whole_branches(graph, swap_else, selected):
    import onnx
    path, variant, _ = graph()
    model = onnx.load(str(path))
    make = onnx.helper.make_node
    model.graph.initializer.extend([
        onnx.helper.make_tensor('condition', onnx.TensorProto.BOOL, [], [True]),
        onnx.helper.make_tensor('short_weight', onnx.TensorProto.INT16, [1, 1], [1]),
        onnx.helper.make_tensor('axes', onnx.TensorProto.INT64, [1], [2]),
    ])
    model.graph.node[0].output[0] = 'tokens'
    model.graph.node.append(make('Cast', ['attention_mask'], ['short_mask'],
                                 to=onnx.TensorProto.INT16))

    def branch(name, swapped):
        sources = ['short_mask', 'short_weight']
        if swapped:
            sources.reverse()
        return onnx.helper.make_graph([
            make('Identity', [source], [f'result_{index}'])
            for index, source in enumerate(sources)
        ], name, [], [onnx.helper.make_tensor_value_info(
            f'result_{index}', onnx.TensorProto.INT16, ['batch', 'tokens'])
            for index in range(2)])

    model.graph.node.extend([
        make('If', ['condition'], ['first', 'second'],
             then_branch=branch('then', False), else_branch=branch('else', swap_else)),
        make('Cast', [['first', 'second'][selected]], ['mask'], to=onnx.TensorProto.FLOAT),
        make('Unsqueeze', ['mask', 'axes'], ['expanded']),
        make('Mul', ['tokens', 'expanded'], ['hidden']),
    ])
    onnx.checker.check_model(model, full_check=True)
    path.write_bytes(model.SerializeToString())
    if selected or swap_else:
        with pytest.raises(artifacts.ONNXArtifactError, match='quantized.*FP32'):
            artifacts.describe(path, variant, [1, 2])
    else:
        artifacts.describe(path, variant, [1, 2])


@pytest.mark.parametrize('version', [12, 13])
def test_ir_versions_newer_than_pinned_ort_support_are_rejected(graph, version):
    path, variant, _ = graph()
    _edit(path, lambda model: setattr(model, 'ir_version', version))
    with pytest.raises(artifacts.ONNXArtifactError, match='IR version.*11'):
        artifacts.describe(path, variant, [1, 2])


def test_ir_version_eleven_is_supported_by_validator_and_cpu_runtime(graph):
    ort = pytest.importorskip('onnxruntime')
    import numpy as np
    path, variant, embedding = graph()
    _edit(path, lambda model: setattr(model, 'ir_version', 11))
    manifest = artifacts.describe(path, variant, [1, 2])
    with artifacts.verified_copy(manifest, variant, [1, 2]) as copied:
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(copied), sess_options=options,
                                      providers=['CPUExecutionProvider'])
        ids = np.array([[1, 2]], dtype=np.int64)
        actual, = session.run(None, {'input_ids': ids, 'attention_mask': np.ones_like(ids)})
        np.testing.assert_array_equal(actual, embedding[ids])
        del session
