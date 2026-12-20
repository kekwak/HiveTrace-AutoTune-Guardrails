"""Offline rule contracts, plus a tiny optional real-SDK CPU integration."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest

from u1_benchmark.rule_boundary import RuleBoundary
from u1_benchmark.team_rules import RuleAdapter


class Tensor:
    def __init__(self, *shape):
        self.shape = shape


@pytest.fixture
def outputs(monkeypatch):
    module = ModuleType('transformers.modeling_outputs')
    module.BaseModelOutput = SimpleNamespace
    module.SequenceClassifierOutput = SimpleNamespace
    module.CausalLMOutputWithPast = SimpleNamespace
    monkeypatch.setitem(sys.modules, 'transformers.modeling_outputs', module)


def encoder_boundary(target=None):
    return RuleBoundary(target, 'hidden', ('input_ids', 'inputs_embeds'),
                        ('attention_mask',),
                        ('last_hidden_state', 'hidden_states', 'attentions'),
                        'model.model.encoder_model')


@pytest.mark.parametrize('name,shape', [('input_ids', (2, 7)), ('inputs_embeds', (2, 7, 4))])
def test_declared_shapes_and_masks(name, shape):
    boundary = encoder_boundary()
    assert boundary.shape({name: Tensor(*shape), 'attention_mask': Tensor(2, 7)}) == (2, 7)


@pytest.mark.parametrize('values', [
    {}, {'inputs_embeds': Tensor(2, 7)},
    {'input_ids': Tensor(2, 7), 'inputs_embeds': Tensor(2, 7, 4)},
    {'input_ids': Tensor(2, 7), 'attention_mask': Tensor(2, 6)},
    {'input_ids': Tensor(0, 7), 'attention_mask': Tensor(0, 7)},
])
def test_invalid_inputs_fail_closed(values):
    with pytest.raises(ValueError):
        encoder_boundary().shape(values)


@pytest.mark.parametrize('kind,field', [('hidden', 'last_hidden_state'), ('logits', 'logits')])
def test_old_boundary_preserves_identity(outputs, kind, field):
    boundary = RuleBoundary(None, kind)
    tensor = Tensor(1, 2)
    assert boundary.tensors(SimpleNamespace(**{field: tensor})) is tensor
    assert getattr(boundary.restore(tensor), field) is tensor


def test_dual_head_contract(outputs):
    boundary = RuleBoundary(None, 'dual_head')
    native = {'injection_logits': Tensor(2, 2), 'safety_logits': Tensor(2, 2)}
    restored = boundary.restore(boundary.tensors(native))
    assert all(restored[name] is value for name, value in native.items())


def test_hidden_states_attentions_and_tuple_restoration(outputs):
    boundary = encoder_boundary()
    native = SimpleNamespace(last_hidden_state=Tensor(2, 7, 4),
                             hidden_states=(Tensor(2, 7, 4), Tensor(2, 7, 4)),
                             attentions=None)
    packed = boundary.tensors(native)
    restored = boundary.restore(packed)
    assert restored.last_hidden_state is native.last_hidden_state
    assert restored.hidden_states is native.hidden_states
    assert restored.attentions is None
    assert boundary.restore(packed, return_dict=False) == packed[:2]
    with pytest.raises(ValueError):
        boundary.restore(packed[:1])


@pytest.mark.parametrize('embedded', [False, True])
def test_encoder_only_path_keeps_native_sdk_head_and_observes_contract(monkeypatch, outputs, embedded):
    visits = []
    hidden = Tensor(2, 7, 4)
    states = (Tensor(2, 7, 4), hidden)

    def encoder(input_ids=None, attention_mask=None, inputs_embeds=None,
                output_hidden_states=None, output_attentions=None, return_dict=None):
        visits.append(('encoder', return_dict, attention_mask))
        return SimpleNamespace(last_hidden_state=hidden, hidden_states=states, attentions=None)

    boundary = encoder_boundary(SimpleNamespace(config=SimpleNamespace(use_return_dict=True)))
    adapter = RuleAdapter.__new__(RuleAdapter)
    adapter.spec = {'adapter': 'gliclass'}
    adapter.original, adapter._signature = encoder, inspect.signature(encoder)
    adapter._rule_boundary = boundary
    adapter.diagnostic_native, adapter.preparing, adapter.prefix = False, True, None
    adapter.graph_policy, adapter.paths = 'prepared', {}
    adapter.metadata = {'team_rules': {'boundary': {'declared': boundary.declaration(),
                        'installed': True, 'observed': []}}}
    adapter._active = lambda *shape: ['u4']
    adapter._tensor_core = adapter._build_core()

    class Path:
        def __init__(self, forward, **options):
            assert options == {'compile_enabled': True, 'graph_enabled': False, 'policy': 'prepared'}
            self.forward, self.compile_count, self.capture_count = forward, 1, 0

        def __call__(self, values):
            return self.forward(values)

    monkeypatch.setattr('u1_benchmark.team_tensor.TensorPath', Path)
    mask = Tensor(2, 7)

    def sdk():
        visits.append('segmentation')
        inputs = {'inputs_embeds': Tensor(2, 7, 4)} if embedded else {'input_ids': Tensor(2, 7)}
        result = adapter._forward(**inputs, attention_mask=mask, output_hidden_states=True)
        assert result.hidden_states is states
        visits.append('head')
        return result

    assert sdk().last_hidden_state is hidden
    assert visits == ['segmentation', ('encoder', True, mask), 'head']
    observed = adapter.metadata['team_rules']['boundary']['observed']
    assert observed[0]['inputs'] == ['inputs_embeds' if embedded else 'input_ids']
    assert observed[0]['shape'] == [2, 7]
    assert observed[0]['compile_count'] == 1


def test_declared_capability_is_encoder_only_not_gpu_proof():
    from u1_benchmark.capabilities import describe
    from u1_benchmark.rule_capabilities import capability

    assert capability('gliclass').target == 'model.model.encoder_model'
    result = describe({'adapter': 'gliclass', 'execution': {'runtime': 'eager'}})
    assert result['gpu_verified'] is False
    assert any('fullgraph' in constraint for constraint in result['constraints'])


@pytest.mark.parametrize('suppressed', [False, True])
def test_tensor_path_requires_fullgraph_without_fallback(monkeypatch, suppressed):
    from u1_benchmark.team_tensor import TensorPath

    options = {}
    torch = ModuleType('torch')
    torch._dynamo = SimpleNamespace(config=SimpleNamespace(suppress_errors=suppressed))
    registry = ModuleType('torch._dynamo.backends.registry')
    registry.lookup_backend = lambda name: lambda graph, inputs: None
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'torch._dynamo.backends.registry', registry)

    def compile(forward, **kwargs):
        options.update(kwargs)
        return forward

    torch.compile = compile
    if suppressed:
        with pytest.raises(ValueError, match='fallback'):
            TensorPath(lambda values: values, compile_enabled=True, graph_enabled=False, policy='prepared')
        assert options == {}
    else:
        path = TensorPath(lambda values: values, compile_enabled=True, graph_enabled=False, policy='prepared')
        assert options['fullgraph'] is True
        assert options['dynamic'] is True
        assert callable(options['backend'])
        assert path.compile_count == 0


def test_compile_error_does_not_fall_back_to_native(monkeypatch):
    from u1_benchmark.team_tensor import TensorPath

    torch = ModuleType('torch')
    torch._dynamo = SimpleNamespace(config=SimpleNamespace(suppress_errors=False))
    registry = ModuleType('torch._dynamo.backends.registry')
    registry.lookup_backend = lambda name: None
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'torch._dynamo.backends.registry', registry)

    def fail(*args, **kwargs):
        raise RuntimeError('fullgraph rejected')

    torch.compile = fail
    with pytest.raises(RuntimeError, match='fullgraph rejected'):
        TensorPath(lambda values: pytest.fail('native fallback'),
                   compile_enabled=True, graph_enabled=False, policy='prepared')


@pytest.mark.parametrize('embedded', [False, True])
@pytest.mark.parametrize('layer_wise', [False, True])
@pytest.mark.parametrize('structural_rules', [False, True])
def test_real_sdk_minimal_encoder_fullgraph_cpu(monkeypatch, embedded, layer_wise, structural_rules):
    import socket
    from unittest.mock import Mock

    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    pytest.importorskip('gliclass')
    from gliclass import GLiClassModel
    from gliclass.config import GLiClassModelConfig
    from torch._dynamo.backends import registry

    def forbidden(*args, **kwargs):
        pytest.fail('Real SDK fixture must not load checkpoints or access the network')

    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setenv('TRANSFORMERS_OFFLINE', '1')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.delenv('USE_FLASHDEBERTA', raising=False)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(transformers.PreTrainedModel, 'from_pretrained', forbidden)
    monkeypatch.setattr(transformers.AutoConfig, 'from_pretrained', forbidden)
    torch.manual_seed(31)
    encoder_config = transformers.DebertaV2Config(
        vocab_size=32, hidden_size=8, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=16, max_position_embeddings=32,
        relative_attention=True, pos_att_type=['p2c', 'c2p'],
        position_biased_input=False, hidden_dropout_prob=0,
        attention_probs_dropout_prob=0, pad_token_id=0,
    )
    encoder_config._attn_implementation = 'eager'
    config = GLiClassModelConfig(
        encoder_config=encoder_config, encoder_model='.', vocab_size=32,
        class_token_index=3, text_token_index=4, example_token_index=5,
        max_num_classes=2, architecture_type='uni-encoder', prompt_first=True,
        scorer_type='simple', pooling_strategy='first', class_token_pooling='average',
        use_segment_embeddings=embedded, layer_wise=layer_wise,
        encoder_layer_id=0 if layer_wise else -1, dropout=0,
    )
    model = GLiClassModel(config, from_pretrained=False).eval()
    assert all(parameter.device.type == 'cpu' for parameter in model.parameters())
    ids = torch.tensor([[1, 3, 6, 3, 7, 4, 8, 2], [1, 3, 6, 3, 7, 4, 2, 0]])
    values = dict(input_ids=ids, attention_mask=(ids != 0).long(), max_num_classes=2,
                  return_dict=True, output_hidden_states=None if layer_wise else True,
                  output_attentions=True)
    with torch.inference_mode():
        expected = model(**values)

    native = SimpleNamespace(model=model, tokenizer=SimpleNamespace(pad_token_id=0),
        metadata={}, compile_count=0, request_batch=Mock(), close=Mock(),
        rule_boundary=encoder_boundary(model.model.encoder_model))
    rules = ['c12', 'c8', 'u4'] if structural_rules else ['u4']
    adapter = RuleAdapter(native, {'adapter': 'gliclass', 'execution': {'runtime': 'eager'}}, rules)
    outer_forward, sdk_forward = model.forward, model.model.forward
    original_lookup = registry.lookup_backend

    # Real Dynamo/fullgraph tracing; CPU eager codegen is not Inductor/CUDA proof.
    def lookup(name):
        return (lambda graph, inputs: graph.forward) if name == 'inductor' else original_lookup(name)

    monkeypatch.setattr(registry, 'lookup_backend', lookup)
    try:
        adapter._install()
        if structural_rules:
            assert adapter.ruled.applied == ['c12', 'c8']
            assert not adapter.structural_skipped
        assert model.forward == outer_forward and model.model.forward == sdk_forward
        with torch.inference_mode():
            actual = model(**values)
            prepared_compiles = adapter.compile_count
            repeated = model(**values)
        assert prepared_compiles > 0 and adapter.compile_count == prepared_compiles
        assert tuple(actual.logits.shape) == (2, 2)
        for result in (actual, repeated):
            torch.testing.assert_close(result.logits, expected.logits)
            assert len(result.hidden_states) == len(expected.hidden_states)
            for got, reference in zip(result.hidden_states, expected.hidden_states):
                torch.testing.assert_close(got, reference)
            assert len(result.attentions) == len(expected.attentions)
            for got, reference in zip(result.attentions, expected.attentions):
                torch.testing.assert_close(got, reference)
        evidence = adapter.metadata['team_rules']['boundary']
        assert evidence['declared']['target'] == 'model.model.encoder_model'
        assert evidence['installed'] is True
        assert evidence['fullgraph'] is True and evidence['fallback'] is False
        assert evidence['observed'][0]['inputs'] == ['inputs_embeds' if embedded else 'input_ids']
        assert evidence['observed'][0]['compile_count'] > 0
    finally:
        adapter.close()
    with torch.inference_mode():
        torch.testing.assert_close(model(**values).logits, expected.logits)
