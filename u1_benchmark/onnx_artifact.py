"""Inspect and privately stage explicitly supplied ONNX artifacts."""

import hashlib
import json
import math
import os
import stat
import tempfile
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path, PurePosixPath, PureWindowsPath


class ONNXArtifactError(ValueError):
    """An artifact failure whose fixed message is safe to display in the CLI."""


def _relative_path(value):
    if (type(value) is not str or not value or '\x00' in value or '\\' in value
            or PurePosixPath(value).is_absolute() or PureWindowsPath(value).drive
            or any(part in ('', '.', '..') for part in value.split('/'))):
        raise ONNXArtifactError('ONNX external data requires safe relative file paths')
    return PurePosixPath(value)


def _file_record(value, *, external=False):
    if type(value) is not dict or set(value) != {'path', 'sha256', 'size_bytes'}:
        raise ONNXArtifactError('Invalid ONNX file manifest schema')
    path = value['path']
    if external:
        _relative_path(path)
    elif (type(path) is not str or '\x00' in path or not Path(path).is_absolute()
          or '..' in Path(path).parts or not Path(path).name):
        raise ONNXArtifactError('ONNX graph manifest requires an absolute file path')
    digest = value['sha256']
    if (type(digest) is not str or len(digest) != 64
            or any(c not in '0123456789abcdef' for c in digest)):
        raise ONNXArtifactError('Invalid ONNX manifest SHA256')
    if type(value['size_bytes']) is not int or value['size_bytes'] < 0:
        raise ONNXArtifactError('Invalid ONNX manifest file size')


def _layout(graph_name, names):
    paths = {PurePosixPath(graph_name), *(PurePosixPath(name) for name in names)}
    if graph_name in names or any(parent in paths for p in paths for parent in p.parents):
        raise ONNXArtifactError('ONNX graph and external data file paths conflict')


def validate_manifest(manifest):
    """Validate the exact JSON schema, without imports or filesystem access."""
    if (type(manifest) is not dict
            or set(manifest) != {'path', 'sha256', 'size_bytes', 'external_data'}):
        raise ONNXArtifactError('Invalid ONNX artifact manifest schema')
    _file_record({k: manifest[k] for k in ('path', 'sha256', 'size_bytes')})
    if manifest['size_bytes'] == 0 or type(manifest['external_data']) is not list:
        raise ONNXArtifactError('Invalid ONNX artifact manifest schema')
    names = set()
    for record in manifest['external_data']:
        _file_record(record, external=True)
        if record['path'] in names:
            raise ONNXArtifactError('Duplicate ONNX external data manifest entry')
        names.add(record['path'])
    _layout(Path(manifest['path']).name, names)


def check_separation(manifest, variant):
    """A local checkpoint inventory is public, including its relative file names."""
    graph = Path(manifest['path'])
    files = [graph, *(graph.parent / item['path'] for item in manifest['external_data'])]
    for asset in (variant.get('weights'), variant.get('tokenizer'), variant.get('template'),
                  *variant.get('sdk_assets', {}).values()):
        if asset and 'path' in asset:
            root = Path(asset['path']).expanduser().resolve()
            if any(path.is_relative_to(root) or path.resolve().is_relative_to(root)
                   for path in files):
                raise ONNXArtifactError(
                    'Keep the ONNX graph and external data outside local model directories'
                )


def _onnx():
    try:
        import onnx
    except ImportError:
        raise ONNXArtifactError('ONNX graph inspection requires the optional onnx extra') from None
    return onnx


def _model_config(variant):
    source = variant.get('weights')
    if source is None:
        return {}
    filename = ('encoder_config/config.json' if variant['adapter'] == 'gliner'
                else 'config.json')
    try:
        from .v4_preparation import source_path
        root = source_path(source, [filename])
        config = json.loads((root / filename).read_text())
        if type(config) is not dict:
            raise ValueError
        config = config.get('text_config', config)
        if type(config) is not dict:
            raise ValueError
        return config
    except Exception:
        raise ONNXArtifactError('ONNX model configuration is unavailable or invalid') from None


def _contract(variant, batch_sizes):
    if type(variant) is not dict or variant.get('adapter') not in (
            'gliner', 'hf_sequence_classification'):
        raise ONNXArtifactError('Adapter does not support an external ONNX graph')
    execution = variant.get('execution', {})
    if (type(execution) is not dict or execution.get('runtime') != 'ort'
            or execution.get('dtype') != 'float32' or 'rules' in execution
            or type(execution.get('opset', 17)) is not int
            or execution.get('opset', 17) != 17
            or execution.get('cpu_policy', 'metadata-cpu-v1') != 'metadata-cpu-v1'):
        raise ONNXArtifactError('External ONNX execution requires FP32 ORT with opset 17')
    preparation = variant.get('preparation', {})
    limit = preparation.get('limit') if type(preparation) is dict else None
    if type(limit) is not int or limit < 1:
        raise ONNXArtifactError('ONNX input limit must be a positive integer')
    if variant['adapter'] == 'gliner' and limit > 512:
        raise ONNXArtifactError('GLiNER ONNX input limit cannot exceed 512')
    if (type(batch_sizes) is not list or not batch_sizes
            or any(type(n) is not int or n < 1 for n in batch_sizes)):
        raise ONNXArtifactError('ONNX batch sizes must be a nonempty list of positive integers')
    config = _model_config(variant)
    capacity = config.get('max_position_embeddings')
    if capacity is not None:
        if type(capacity) is not int or capacity < limit:
            raise ONNXArtifactError('ONNX input limit exceeds model positional capacity')
    if variant['adapter'] == 'gliner':
        width = config.get('hidden_size', config.get('d_model'))
        output, rank = 'hidden', 3
    else:
        width = config.get('num_labels')
        id2label = config.get('id2label')
        if width is None and type(id2label) is dict:
            width = len(id2label)
        scoring = variant.get('scoring', {})
        if type(scoring) is not dict:
            raise ONNXArtifactError('Invalid ONNX classifier label contract')
        labels = scoring.get('labels')
        if labels is not None:
            if type(labels) is not list or len(labels) < 2:
                raise ONNXArtifactError('Invalid ONNX classifier label contract')
            if width is not None and width != len(labels):
                raise ONNXArtifactError('ONNX classifier labels differ from model configuration')
            width = len(labels)
        output, rank = 'logits', 2
    if width is not None and (type(width) is not int or width < (2 if rank == 2 else 1)):
        raise ONNXArtifactError('Invalid ONNX model output width')
    return output, rank, width, set(batch_sizes) | {1}


def _messages(message):
    """Visit tensors and nodes in nested subgraphs and attribute containers too."""
    yield message
    for field, value in message.ListFields():
        if field.message_type is not None:
            repeated = getattr(field, 'is_repeated', None)
            if repeated is None:
                repeated = field.label == field.LABEL_REPEATED
            values = value if repeated else [value]
            for child in values:
                yield from _messages(child)


def _shape(value, dtype, rank):
    if (not value.type.HasField('tensor_type') or value.type.tensor_type.elem_type != dtype
            or not value.type.tensor_type.HasField('shape')
            or len(value.type.tensor_type.shape.dim) != rank):
        raise ONNXArtifactError('ONNX input or output dtype or rank violates the adapter contract')
    shape = value.type.tensor_type.shape.dim
    if any(d.HasField('dim_value') and d.dim_value <= 0 for d in shape):
        raise ONNXArtifactError('ONNX input or output has an invalid dimension')
    return shape


def _batch_axis(dim, sizes):
    if dim.HasField('dim_value') and (len(sizes) != 1 or dim.dim_value not in sizes):
        raise ONNXArtifactError('ONNX batch axis does not support batch 1 and the declared grid')


def _length_axis(dim):
    if dim.HasField('dim_value'):
        raise ONNXArtifactError(
            'ONNX token length axis must be dynamic across the native input range')


def _external_reference(tensor, onnx):
    if tensor.data_location != onnx.TensorProto.EXTERNAL:
        if tensor.external_data:
            raise ONNXArtifactError('ONNX tensor has inconsistent external data metadata')
        return None
    info = {}
    for entry in tensor.external_data:
        if entry.key not in {'location', 'offset', 'length', 'checksum'} or entry.key in info:
            raise ONNXArtifactError('Unsupported or duplicate ONNX external data metadata')
        info[entry.key] = entry.value
    location = info.get('location')
    _relative_path(location)
    numbers = {}
    for key in ('offset', 'length'):
        value = info.get(key)
        if value is not None and (not value or any(c not in '0123456789' for c in value)):
            raise ONNXArtifactError('Invalid ONNX external data range')
        numbers[key] = int(value) if value is not None else None
    widths = {1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 12: 4, 13: 8}
    if tensor.data_type not in widths or any(n < 0 for n in tensor.dims):
        raise ONNXArtifactError('Unsupported ONNX external tensor dtype or dimensions')
    if any(tensor.HasField(k) if k == 'raw_data' else bool(getattr(tensor, k)) for k in (
            'raw_data', 'float_data', 'int32_data', 'int64_data', 'double_data',
            'uint64_data', 'string_data')):
        raise ONNXArtifactError('ONNX external tensor cannot also contain inline data')
    expected = math.prod(tensor.dims) * widths[tensor.data_type]
    if numbers['length'] is not None and numbers['length'] != expected:
        raise ONNXArtifactError('ONNX external data length differs from tensor dimensions')
    return location, numbers['offset'] or 0, numbers['length'], expected


def _check_quantization(graph, onnx, inherited_types=None, *, inferred,
                        inherited_origins=None):
    error = 'ONNX quantized operations or tensors are incompatible with FP32'
    quantized_ops = {'QuantizeLinear', 'DequantizeLinear', 'DynamicQuantizeLinear',
                     'QLinearMatMul', 'QLinearConv', 'MatMulInteger', 'ConvInteger'}
    if graph.quantization_annotation:
        raise ONNXArtifactError(error)
    types = dict(inherited_types or {})
    narrow_types = {onnx.TensorProto.INT8, onnx.TensorProto.UINT8,
                    onnx.TensorProto.INT16, onnx.TensorProto.UINT16}
    origins = dict(inherited_origins or {})
    # Top-level inputs are the adapter's IDs and attention mask, never weights.
    # Local definitions shadow captured values; value_info alone does not define one.
    for value in graph.input:
        origins[value.name] = 'metadata' if inherited_types is None else 'unknown'
    for node in graph.node:
        for name in node.output:
            origins.pop(name, None)
    for value in (*graph.input, *graph.output, *graph.value_info):
        if value.type.HasField('tensor_type'):
            types[value.name] = value.type.tensor_type.elem_type
    def literal_origin(tensor):
        if tensor.data_type not in narrow_types:
            return 'unknown'
        return 'narrow' if tensor.dims else 'narrow_scalar'

    for tensor in graph.initializer:
        types[tensor.name] = tensor.data_type
        origins[tensor.name] = literal_origin(tensor)
    for tensor in graph.sparse_initializer:
        types[tensor.values.name] = tensor.values.data_type
        origins[tensor.values.name] = (
            'narrow' if tensor.values.data_type in narrow_types else 'unknown')

    def origin(name):
        state = origins.get(name, 'unknown')
        if state == 'unknown' and types.get(name) in narrow_types:
            return 'narrow'
        return state

    def join(states):
        states = tuple(states)
        if 'narrow' in states or 'narrow_scalar' in states:
            return 'narrow'
        if states and all(state == 'metadata' for state in states):
            return 'metadata'
        return 'unknown'

    for node in graph.node:
        if node.op_type in quantized_ops:
            raise ONNXArtifactError(error)
        if node.op_type == 'Constant' and node.output:
            for attribute in node.attribute:
                if attribute.name == 'value' and attribute.HasField('t'):
                    types[node.output[0]] = attribute.t.data_type
                    origins[node.output[0]] = literal_origin(attribute.t)
                elif attribute.name == 'sparse_value' and attribute.HasField('sparse_tensor'):
                    types[node.output[0]] = attribute.sparse_tensor.values.data_type
                    origins[node.output[0]] = (
                        'narrow' if attribute.sparse_tensor.values.data_type in narrow_types
                        else 'unknown')
        if node.op_type == 'Cast' and node.output:
            for attribute in node.attribute:
                if attribute.name == 'to':
                    types[node.output[0]] = attribute.i
    for node in graph.node:
        # Ordinary MatMul can implement integer projections after widening uint8 weights.
        # Require actual FP32 operands after inference, not just an FP32 graph output.
        if inferred and node.op_type in ('MatMul', 'Gemm', 'Einsum', 'Conv', 'ConvTranspose'):
            if any(types.get(name) != onnx.TensorProto.FLOAT for name in node.input if name):
                raise ONNXArtifactError(error)
        target = None
        if node.op_type == 'Cast' and node.output:
            target = types.get(node.output[0])
        elif node.op_type == 'CastLike' and len(node.input) == 2:
            target = types.get(node.input[1])
        # The second inspection receives ONNX-inferred types, including Gather outputs.
        if (target == onnx.TensorProto.FLOAT and node.input
                and origin(node.input[0]) in ('narrow', 'narrow_scalar')):
            raise ONNXArtifactError(error)
        # Only the data operand carries values: indices and CastLike's type reference
        # must not turn token, shape, or otherwise floating data into narrow weights.
        state = 'unknown'
        if node.op_type == 'Constant' and node.output:
            state = origin(node.output[0])
        elif node.op_type in ('Shape', 'Size'):
            state = 'metadata'
        elif node.op_type in (
                'Gather', 'GatherElements', 'GatherND', 'Identity', 'Cast', 'CastLike',
                'Reshape', 'Transpose', 'Unsqueeze', 'Squeeze', 'Flatten', 'Expand',
                'Slice', 'Split', 'Tile', 'DepthToSpace', 'SpaceToDepth',
                'Compress') and node.input:
            state = origin(node.input[0])
            if state == 'narrow_scalar' and node.op_type not in ('Cast', 'CastLike', 'Identity'):
                state = 'narrow'
        elif node.op_type == 'Concat':
            state = join(origin(name) for name in node.input if name)
        elif node.op_type in ('Add', 'Sub', 'Mul', 'Div', 'Mod', 'Pow', 'Clip',
                              'Neg', 'Abs', 'Min', 'Max'):
            states = tuple(origin(name) for name in node.input if name)
            # A scalar in 1 - attention_mask is not a weight table. Never
            # waive a narrow tensor or a scalar used without a metadata input.
            state = 'metadata' if 'metadata' in states and 'narrow' not in states else join(states)
        elif node.op_type == 'Where':
            state = join(origin(name) for name in node.input[1:] if name)
        elif node.op_type in ('Scatter', 'ScatterElements', 'ScatterND'):
            state = join(origin(name) for name in node.input[::2] if name)
        elif node.op_type == 'Pad':
            state = join(origin(name) for name in node.input[::2] if name)
        # This is bounded value routing, not a proof for arbitrary ONNX operations.
        for name in node.output:
            origins[name] = state
        branches = []
        for attribute in node.attribute:
            if attribute.HasField('g'):
                outputs = _check_quantization(attribute.g, onnx, types, inferred=inferred,
                                              inherited_origins=origins)
                if node.op_type == 'If' and attribute.name in ('then_branch', 'else_branch'):
                    branches.append(outputs)
            for child in attribute.graphs:
                _check_quantization(child, onnx, types, inferred=inferred,
                                    inherited_origins=origins)
        if node.op_type == 'If' and len(branches) == 2:
            for index, name in enumerate(node.output):
                origins[name] = join(branch[index] if index < len(branch) else 'unknown'
                                     for branch in branches)
    return tuple(origin(value.name) for value in graph.output)


def _inspect(model, contract, onnx, *, inferred=False):
    output, rank, width, batches = contract
    if model.ir_version > 11:
        raise ONNXArtifactError('ONNX IR version exceeds the ORT 1.23.2 limit of 11')
    if (len(model.opset_import) != 1 or model.opset_import[0].domain not in ('', 'ai.onnx')
            or model.opset_import[0].version != 17):
        raise ONNXArtifactError('ONNX graph requires standard opset 17 without custom domains')
    if model.functions or model.training_info:
        raise ONNXArtifactError('ONNX local functions and training graphs are not supported')
    inputs, outputs = model.graph.input, model.graph.output
    if (len(inputs) != 2 or {v.name for v in inputs} != {'input_ids', 'attention_mask'}
            or len(outputs) != 1 or outputs[0].name != output):
        raise ONNXArtifactError('ONNX input or output names violate the adapter contract')
    for value in inputs:
        shape = _shape(value, onnx.TensorProto.INT64, 2)
        _batch_axis(shape[0], batches)
        _length_axis(shape[1])
    shape = _shape(outputs[0], onnx.TensorProto.FLOAT, rank)
    _batch_axis(shape[0], batches)
    if rank == 3:
        _length_axis(shape[1])
    if (not shape[-1].HasField('dim_value') or shape[-1].dim_value < (2 if rank == 2 else 1)
            or (width is not None and shape[-1].dim_value != width)):
        raise ONNXArtifactError('ONNX output width differs from the adapter contract')
    _check_quantization(model.graph, onnx, inferred=inferred)
    references = []
    for message in _messages(model):
        kind = message.DESCRIPTOR.full_name
        if kind == 'onnx.NodeProto' and message.domain not in ('', 'ai.onnx'):
            raise ONNXArtifactError(
                'ONNX custom operators and external libraries are not supported')
        if kind == 'onnx.TensorProto':
            if message.data_type in (10, 11, 14, 15, 16) or message.data_type >= 17:
                raise ONNXArtifactError('ONNX floating point tensors must use FP32')
            reference = _external_reference(message, onnx)
            if reference is not None:
                references.append(reference)
        if kind == 'onnx.TypeProto.Tensor' and (
                message.elem_type in (10, 11, 14, 15, 16) or message.elem_type >= 17):
            raise ONNXArtifactError('ONNX floating point tensors must use FP32')
    return references


@contextmanager
def _open_file(root, root_fd, relative):
    """Resolve in-tree links, then anchor every open to a no-follow directory fd."""
    target = (root / relative).resolve(strict=True)
    if not target.is_relative_to(root):
        raise ONNXArtifactError('ONNX external data must stay inside the graph directory')
    parts = target.relative_to(root).parts
    if not parts:
        raise ONNXArtifactError('ONNX artifacts must be regular files')
    directory = os.dup(root_fd)
    descriptor = None
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                             dir_fd=directory)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ONNXArtifactError('ONNX artifacts must be regular files')
        with os.fdopen(descriptor, 'rb') as source:
            descriptor = None
            yield source
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(directory)


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _transfer(source, destination, relative, expected=None):
    before = os.fstat(source.fileno())
    if expected is not None and before.st_size != expected['size_bytes']:
        raise ONNXArtifactError('ONNX artifact file size changed since planning')
    digest, size = hashlib.sha256(), 0
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'wb') as output:
        while block := source.read(1024 * 1024):
            output.write(block)
            digest.update(block)
            size += len(block)
    if _identity(before) != _identity(os.fstat(source.fileno())) or size != before.st_size:
        raise ONNXArtifactError('ONNX artifact file changed while being copied')
    record = {'path': relative, 'sha256': digest.hexdigest(), 'size_bytes': size}
    if expected is not None and record != expected:
        raise ONNXArtifactError('ONNX artifact SHA256 changed since planning')
    return record


def _ranges(references, size):
    for _, offset, length, expected in references:
        available = size - offset if length is None else length
        if offset > size or available != expected or offset + available > size:
            raise ONNXArtifactError(
                'ONNX external data range exceeds its file or tensor dimensions')


@contextmanager
def _staged(path, variant, batch_sizes, expected=None):
    onnx = _onnx()
    contract = _contract(variant, batch_sizes)
    try:
        path = Path(path).expanduser().resolve(strict=True)
    except Exception:
        raise ONNXArtifactError('ONNX graph file is missing, unreadable, or unsafe') from None
    try:
        # Ignore TMPDIR so an archive/output-directory override cannot capture the copy.
        parent = os.environ.get('GT_ONNX_STAGING', '/tmp') if expected is not None else '/tmp'
        temporary = tempfile.TemporaryDirectory(prefix='gt-onnx-', dir=parent)
    except Exception:
        raise ONNXArtifactError('ONNX private temporary directory is unavailable') from None
    with temporary as directory:
        staged = Path(directory) / path.name
        root_fd = None
        failure = 'ONNX graph file is missing, unreadable, or unsafe'
        try:
            root_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            graph_expected = (None if expected is None else
                              {**{k: expected[k] for k in ('sha256', 'size_bytes')},
                               'path': str(path)})
            with _open_file(path.parent, root_fd, path.name) as source:
                graph_record = _transfer(source, staged, str(path), graph_expected)
            failure = 'ONNX graph protobuf is invalid'
            model = onnx.load_model_from_string(staged.read_bytes())
            references = _inspect(model, contract, onnx)
            by_name = {}
            for reference in references:
                by_name.setdefault(reference[0], []).append(reference)
            _layout(path.name, set(by_name))
            wanted = {} if expected is None else {r['path']: r for r in expected['external_data']}
            if expected is not None and set(wanted) != set(by_name):
                raise ONNXArtifactError('ONNX external data manifest does not match the graph')
            # Validate every reference and range before reading any external tensor bytes.
            failure = 'ONNX external data file is missing, unreadable, or unsafe'
            with _external_files(path.parent, root_fd, by_name) as sources:
                inventory = []
                for name in sorted(sources):
                    record = _transfer(sources[name], Path(directory) / name, name,
                                       wanted.get(name))
                    _ranges(by_name[name], record['size_bytes'])
                    inventory.append(record)
            failure = 'ONNX graph structure or inferred shapes are invalid'
            onnx.checker.check_model(str(staged), full_check=True)
            inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
            _inspect(inferred, contract, onnx, inferred=True)
            manifest = {**graph_record, 'external_data': inventory}
        except ONNXArtifactError:
            raise
        except Exception:
            raise ONNXArtifactError(failure) from None
        finally:
            if root_fd is not None:
                os.close(root_fd)
        yield staged, manifest


@contextmanager
def _external_files(root, root_fd, by_name):
    with ExitStack() as stack:
        sources = {}
        for name, references in by_name.items():
            source = stack.enter_context(_open_file(root, root_fd, name))
            _ranges(references, os.fstat(source.fileno()).st_size)
            sources[name] = source
        yield sources


def describe(path, variant, batch_sizes: list[int]) -> dict:
    """Inspect without ORT or model loading and describe graph/data file identities."""
    with _staged(path, variant, batch_sizes) as (_, manifest):
        return manifest


@contextmanager
def verified_copy(manifest, variant, batch_sizes: list[int]):
    """Keep a verified private copy alive until all consuming sessions are closed."""
    validate_manifest(manifest)
    manifest = deepcopy(manifest)
    with _staged(manifest['path'], variant, batch_sizes, expected=manifest) as (path, _):
        yield path
