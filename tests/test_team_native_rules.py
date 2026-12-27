"""Native rule integration: CPU evidence, never a CUDA compatibility claim."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guardrail_tuner.u1_bridge import execution, make_plan, validate_plan
from u1_benchmark.core import read
from u1_benchmark.rule_capabilities import contract_exclusions, scope
from u1_benchmark.team_rules import RuleAdapter, split_rules

ROOT = Path(__file__).resolve().parents[1]


def plan(name, **changes):
    cfg = read(ROOT / "configs/v4" / (name + ".json"))
    cfg.update(changes)
    return make_plan(
        cfg,
        {
            "rule_features": {
                "relative_positions": name in ("gliner", "llama", "koala", "protectai"),
                "linear_attention": name in ("halo", "accuknox"),
                "causal_attention": name == "hive",
                "softcap_attention": name == "shield",
                "packed_encoder": name in ("gliner", "llama", "protectai"),
            }
        },
    )


@pytest.mark.parametrize(
    "name,rules",
    [
        ("halo", ["c7", "u4", "u1"]),
        ("shield", ["c3", "c6", "u4", "u1"]),
        ("hive", ["c13", "c14", "u5", "c15", "u4", "u1"]),
        ("open", ["c4"]),
        ("laya", ["u4", "u1"]),
        ("gliner", ["c12", "c8", "c21", "u6", "u4", "u1"]),
        ("koala", ["c12", "c8", "u4", "u1"]),
        ("llama", ["c12", "c8", "u4", "u1"]),
        ("protectai", ["c12", "c8", "u4", "u1"]),
        ("accuknox", ["c7"]),
    ],
)
def test_all_native_plans(name, rules):
    value = plan(name)
    assert value["status"] == "unverified"
    assert value["rules"]["rules"] == rules
    cfg = validate_plan(value)
    assert cfg["candidate"]["execution"]["rules"] == rules
    assert cfg["baseline"]["weights"] == cfg["candidate"]["weights"]
    assert cfg["baseline"]["scoring"] == cfg["candidate"]["scoring"]
    assert cfg["baseline"]["preparation"] == cfg["candidate"]["preparation"]
    assert execution(value, "candidate")["variant"] == cfg["candidate"]
    assert not value["rules"]["source"]["integration_gpu_verified"]


@pytest.mark.parametrize("name", ["halo", "shield", "hive", "open", "accuknox", "nandi"])
def test_c12_is_excluded_for_every_decoder(name):
    spec = read(ROOT / "configs/v4" / (name + ".json"))["baseline"]
    assert "c12" in contract_exclusions(spec)


@pytest.mark.parametrize("name", ["gliner", "koala", "llama", "protectai", "lunaris"])
def test_c12_stays_available_for_encoders(name):
    spec = read(ROOT / "configs/v4" / (name + ".json"))["baseline"]
    assert "c12" not in contract_exclusions(spec)


def test_decoder_plan_reports_why_c12_is_skipped():
    assert "limited to encoders" in plan("accuknox")["rules"]["skipped"]["c12"]


def test_explicit_c12_is_rejected_for_a_decoder():
    spec = read(ROOT / "configs/v4/accuknox.json")["baseline"]
    spec["execution"]["rules"] = ["c7", "c12"]
    with pytest.raises(ValueError, match="C12 is limited to encoders"):
        split_rules(spec)


def loaded(model, rules):
    native = SimpleNamespace(
        model=model,
        tokenizer=SimpleNamespace(pad_token_id=0),
        metadata={},
        compile_count=0,
        request_batch=Mock(),
        close=Mock(),
    )
    return RuleAdapter(native, read(ROOT / "configs/v4/protectai.json")["baseline"], rules)


def tiny_classifier(kind):
    import torch
    import transformers

    size = dict(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1)
    size.update(num_attention_heads=2, pad_token_id=0)
    if kind == "deberta-v2":
        config = transformers.DebertaV2Config(**size)
        return transformers.DebertaV2ForSequenceClassification(config)
    if kind == "llama":
        config = transformers.LlamaConfig(num_key_value_heads=2, **size)
        return transformers.LlamaForSequenceClassification(config)
    layer = torch.nn.Module()
    for name in ("q_proj", "k_proj", "v_proj"):
        setattr(layer, name, torch.nn.Linear(4, 4))
    return layer


@pytest.mark.parametrize("kind,owner", [("llama", "llama"), ("custom", "unknown network")])
def test_loaded_decoder_or_unknown_network_never_gets_c12(kind, owner):
    wrapped = loaded(tiny_classifier(kind).eval(), ["c12"])
    try:
        wrapped._install()
        assert wrapped.ruled.applied == []
        assert wrapped.structural_skipped["c12"] == (
            "C12 is limited to encoders; projections belong to " + owner
        )
    finally:
        wrapped.close()


def test_loaded_encoder_keeps_c12():
    wrapped = loaded(tiny_classifier("deberta-v2").eval(), ["c12"])
    try:
        wrapped._install()
        assert wrapped.ruled.applied == ["c12"]
        assert not wrapped.structural_skipped
    finally:
        wrapped.close()


def test_noop_plan_has_only_baseline_and_rejects_reference(tmp_path):
    from u1_benchmark.cli_integration import evaluate

    value = plan("open", batch_sizes_by_bucket={b: [2] for b in ("B1", "B2", "B3", "B4")})
    assert value["status"] == "no_applicable_rules"
    assert "rules" not in execution(value, "baseline")["variant"]["execution"]
    assert "candidate" not in validate_plan(value)
    with pytest.raises(ValueError, match="No candidate"):
        execution(value, "candidate")
    runner = Mock()
    with pytest.raises(ValueError, match="baseline-ref"):
        evaluate(value, tmp_path / "not-created", baseline_ref="unused", runner=runner)
    runner.assert_not_called()
    assert not (tmp_path / "not-created").exists()


def test_tampered_plan_and_precision_are_rejected():
    value = plan("laya", comparison="parameter")
    assert "c9" in value["rules"]["rules"]
    value["config"]["comparison"] = "engineering"
    with pytest.raises(ValueError, match="C9"):
        validate_plan(value)
    value = plan("shield")
    value["rules"]["applicability"]["cells"]["B1x1"]["eligible"] = []
    with pytest.raises(ValueError, match="scope"):
        validate_plan(value)


@pytest.mark.parametrize(
    "comparison", ["parameter", "engineering", "quantization", None, "invalid"]
)
def test_standalone_execution_enforces_c9_comparison(comparison):
    value = execution(plan("laya", comparison="parameter"), "candidate")
    assert "c9" in value["variant"]["execution"]["rules"]
    if comparison is None:
        value.pop("comparison")
    else:
        value["comparison"] = comparison
    if comparison == "parameter":
        assert execution({"execution": value}, "candidate") == value
    else:
        with pytest.raises(ValueError, match="C9|comparison class"):
            execution({"execution": value}, "candidate")


def test_multitoken_hive_plan_preserves_budget_without_incompatible_rules():
    from u1_benchmark.v4_config import validate_config

    cfg = read(ROOT / "configs/v4/hive.json")
    cfg["baseline"]["scoring"]["max_new_tokens"] = 2
    validate_config(cfg)
    value = make_plan(cfg, {"rule_features": {"causal_attention": True}})
    # Mask-free attention and template tokens do not depend on the number of generated tokens.
    assert value["rules"]["rules"] == ["c14", "u5"]
    assert set(value["rules"]["skipped"]) == {"c13", "c15", "u4", "u1"}
    candidate = execution(value, "candidate")["variant"]
    assert candidate["scoring"] == cfg["baseline"]["scoring"]
    assert candidate["execution"]["rules"] == ["c14", "u5"]


@pytest.mark.parametrize("rules", [["c13"], ["u4"], ["u4", "u1"]])
def test_explicit_multitoken_hive_rules_rejected_before_loading(tmp_path, monkeypatch, rules):
    from u1_benchmark import v4_adapters

    spec = read(ROOT / "configs/v4/hive.json")["baseline"]
    spec["scoring"]["max_new_tokens"] = 2
    spec["execution"]["rules"] = rules
    load = Mock()
    monkeypatch.setattr(v4_adapters, "NativeAdapter", load)
    with pytest.raises(ValueError, match="max_new_tokens=1|one-token generation"):
        v4_adapters.load_adapter(spec, tmp_path)
    load.assert_not_called()


def test_scope_is_shared_and_not_blanket_decoder_limit():
    assert "u1" not in scope("hive", ["c13", "u4", "u1"], 1, 2049)[0]
    assert "u1" in scope("shield", ["c3", "u4", "u1"], 1, 4096)[0]
    assert scope("halo", ["c7", "u4", "u1"], 8, 4096)[0] == ["c7"]
    assert scope("gliner", ["c8", "u4", "u1"], 256, 512)[0] == ["c8", "u4"]
    for runtime in ("compile", "ort"):
        spec = plan("gliner")["config"]["candidate"]
        spec["execution"]["runtime"] = runtime
        with pytest.raises(ValueError, match="eager"):
            split_rules(spec)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("backend_name", [None, "eager", "inductor"])
def test_explicit_relative_projections_restore_and_keep_native_logits(version, backend_name):
    import torch
    from transformers import (
        DebertaConfig,
        DebertaForSequenceClassification,
        DebertaV2Config,
        DebertaV2ForSequenceClassification,
    )

    from guardrail_tuner.rules import RuledModel

    config, cls = (
        (DebertaConfig, DebertaForSequenceClassification)
        if version == 1
        else (DebertaV2Config, DebertaV2ForSequenceClassification)
    )
    model = cls(
        config(
            vocab_size=24,
            hidden_size=8,
            intermediate_size=16,
            num_attention_heads=2,
            num_hidden_layers=1,
            num_labels=3,
            relative_attention=True,
            max_relative_positions=16,
            pos_att_type=["p2c", "c2p"],
        )
    ).eval()
    reference = deepcopy(model)
    attention = model.deberta.encoder.layer[0].attention.self
    method = "disentangled_att_bias" if version == 1 else "disentangled_attention_bias"
    original = getattr(attention, method)
    native_span = original.__func__.__globals__.get("compute_attention_span")
    rule = RuledModel(model, ["c8"], 0, strict=True)
    graphs = []

    def backend(graph, inputs):
        from torch._dynamo.backends.registry import lookup_backend

        graphs.append(graph)
        return lookup_backend(backend_name)(graph, inputs)

    forward = (
        torch.compile(model, backend=backend, dynamic=True, fullgraph=True)
        if backend_name
        else model
    )
    with torch.inference_mode():
        for length in (3, 10, 20, 3):
            values = {
                "input_ids": torch.arange(length)[None],
                "attention_mask": torch.ones(1, length),
            }
            torch.testing.assert_close(forward(**values).logits, reference(**values).logits)
    if backend_name:
        assert graphs
    rule.close()
    assert getattr(attention, method) == original
    assert original.__func__.__globals__.get("compute_attention_span") is native_span
    assert model.state_dict().keys() == reference.state_dict().keys()
    torch._dynamo.reset()


def tiny_decoder():
    from transformers import LlamaConfig, LlamaForCausalLM

    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()
    return model


class Tokens:
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return [3]

    def decode(self, ids, **kwargs):
        return "safe" if ids == [3] else "unsafe"


@pytest.mark.parametrize("first", [3, 4])
def test_c4_uses_native_processed_token_and_one_generate(first):
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    from u1_benchmark.team_generation import safe_first_generate

    model = tiny_decoder()
    from transformers.modeling_outputs import CausalLMOutputWithPast

    def raw_safe(input_ids, attention_mask=None, **kwargs):
        logits = torch.zeros((*input_ids.shape, 16))
        logits[..., 3] = 100
        return CausalLMOutputWithPast(logits=logits)

    model.forward = raw_safe

    class Force(LogitsProcessor):
        def __call__(self, input_ids, scores):
            scores.fill_(-float("inf"))
            scores[:, first if input_ids.shape[1] == 2 else 2] = 0
            return scores

    with torch.inference_mode():
        original = Mock(wraps=model.generate)
        result = safe_first_generate(
            original,
            model,
            Tokens(),
            input_ids=torch.tensor([[1, 5]]),
            attention_mask=torch.ones(1, 2, dtype=torch.long),
            do_sample=False,
            max_new_tokens=10,
            logits_processor=LogitsProcessorList([Force()]),
            pad_token_id=0,
        )
    original.assert_called_once()
    assert result[0, 2:].tolist() == ([3] if first == 3 else [4, 2])


@pytest.mark.parametrize("file_mode", ["explicit", "default", "custom"])
@pytest.mark.parametrize("resolved_file", [False, True])
def test_sdk_metadata_reads_only_pinned_config_files(
    tmp_path, monkeypatch, file_mode, resolved_file
):
    import json

    from guardrail_tuner.u1_bridge import sdk_metadata
    from u1_benchmark import v4_preparation
    from u1_benchmark.v4_config import validate_config

    (tmp_path / "rl_agent_config.json").write_text("{}")
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "encoder_config").mkdir()
    (tmp_path / "encoder_config/config.json").write_text(
        json.dumps({"model_type": "deberta-v2", "relative_attention": True})
    )
    seen = []
    expected_patterns = []

    def resolve(source, patterns):
        seen.append((source, patterns))
        if resolved_file and patterns != ["encoder_config/config.json"]:
            return tmp_path / patterns[0]
        return tmp_path

    monkeypatch.setattr(v4_preparation, "source_path", resolve)
    for name in ("laya", "gliner"):
        cfg = read(ROOT / "configs/v4" / (name + ".json"))
        source = cfg["baseline"]["sdk_assets"]["config"]
        default = "rl_agent_config.json" if name == "laya" else "config.json"
        if file_mode == "default":
            source.pop("file")
        elif file_mode == "custom":
            source["file"] = name + "-custom.json"
            (tmp_path / source["file"]).write_text("{}")
        spec = validate_config(cfg)["baseline"]
        value = sdk_metadata(spec)
        assert value["rule_features"]["relative_positions"] == (name == "gliner")
        filename = source.get("file", default)
        expected_patterns.append([filename])
        if name == "gliner":
            expected_patterns.append(["encoder_config/config.json"])
        preparer = v4_preparation.Preparer.__new__(v4_preparation.Preparer)
        preparer.spec, preparer.assets = spec, {}
        assert preparer._asset("config", default) == tmp_path / filename
        expected_patterns.append([filename])
    assert [p for _, p in seen] == expected_patterns
    assert all(source["revision"] for source, _ in seen)


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_c9_preserves_parameters_and_restores_sdk_patch(dtype_name):
    import torch
    from test_u1_v4_adapters import NativeCPU

    fixture = NativeCPU()
    fixture.setUp()
    native = fixture.adapter("laya")
    native.agent.amp_enabled = True
    native.agent.dtype = getattr(torch, dtype_name)
    model = native.model
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    linears = [m for m in model.modules() if type(m) is torch.nn.Linear]
    forwards = [m.forward for m in linears]
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = ["c9"]
    wrapped = RuleAdapter(native, spec, ["c9"])
    try:
        wrapped._install()
        assert wrapped.metadata["team_rules"]["precast"]["bytes"] > 0
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, before[name])
            assert parameter.dtype == torch.float32
        assert all(m._u1_weight.dtype == native.agent.dtype for m in linears)
    finally:
        wrapped.close()
        assert all(m.forward == f for m, f in zip(linears, forwards))
        assert all(not hasattr(m, "_u1_weight") for m in linears)
        fixture.doCleanups()


def test_install_error_restores_prior_structural_patches(tmp_path):
    from test_u1_classifier_family import adapter

    native = adapter(tmp_path, family="deberta")
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = ["c12", "c7"]
    model, forward = native.model, native.model.forward
    state_keys = list(model.state_dict())
    wrapped = RuleAdapter(native, spec, ["c12", "c7"])
    with pytest.raises(ValueError, match="dispatch"):
        wrapped.prepare_batch_backend([["library"]])
    assert wrapped.closed
    assert model.forward == forward
    assert list(model.state_dict()) == state_keys
    wrapped.close()


@pytest.mark.parametrize("forced", [None, 4])
def test_c13_matches_native_processors_and_generation(forced):
    import torch

    from u1_benchmark.team_generation import single_token_generate

    model = tiny_decoder()
    model.generation_config.forced_eos_token_id = forced
    model.generation_config.suppress_tokens = [3]
    inputs = dict(
        input_ids=torch.tensor([[1, 5, 7]]),
        attention_mask=torch.ones(1, 3, dtype=torch.long),
        max_new_tokens=1,
        do_sample=False,
        pad_token_id=0,
    )
    with torch.inference_mode():
        expected = model.generate(**inputs)
        actual = single_token_generate(model, **inputs)
    torch.testing.assert_close(actual, expected)


def test_generation_rules_reject_beams():
    import torch

    from u1_benchmark.team_generation import safe_first_generate, single_token_generate

    model = tiny_decoder()
    model.generation_config.num_beams = 2
    for call in (
        lambda **kw: safe_first_generate(model.generate, model, Tokens(), **kw),
        lambda **kw: single_token_generate(model, **kw),
    ):
        with pytest.raises(ValueError, match="greedy"):
            call(
                input_ids=torch.ones(1, 2, dtype=torch.long),
                attention_mask=torch.ones(1, 2, dtype=torch.long),
                max_new_tokens=1,
                do_sample=False,
            )


@pytest.mark.parametrize("family", ["gliner", "laya", "halo", "koala", "llama"])
def test_native_sdk_and_classifier_boundaries(family, monkeypatch):
    from test_u1_v4_adapters import NativeCPU
    from torch._dynamo.backends import registry

    fixture = NativeCPU()
    fixture.setUp()
    native = fixture.adapter(family)
    if family in ("halo", "koala", "llama"):
        from transformers import BertConfig, BertForSequenceClassification

        native.model = (
            tiny_decoder()
            if family == "halo"
            else BertForSequenceClassification(
                BertConfig(
                    vocab_size=16,
                    hidden_size=8,
                    intermediate_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_labels=len(native.labels),
                )
            ).eval()
        )
        native.target = native.model
    lookup = registry.lookup_backend
    monkeypatch.setattr(
        registry, "lookup_backend", lambda name: lookup("eager" if name == "inductor" else name)
    )
    values = ["library.", "The public library."]
    # Decoder U4 is scoped to batch=1; encoders retain their full batch SDK path.
    if family == "halo":
        values = values[:1]
    reference = native.request_batch(values)
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = ["u4"]
    model, original = native.model, native.model.forward
    wrapped = RuleAdapter(native, spec, ["u4"])
    try:
        wrapped.prepare_batch_backend([values])
        actual = wrapped.request_batch(values)
        assert wrapped.compile_count > 0
        for a, b in zip(actual, reference):
            assert a["label"] == b["label"]
            assert a["scores"] == pytest.approx(b["scores"], abs=1e-5)
        indices = [wrapped.index(v) for v in values]
        assert wrapped.verify_batch(values, indices) == actual

        def proof(batch):
            native.verify_batch(batch, [native.index(v) for v in batch])
            return {"kernels": ["cpu-fixture-only"], "dispatch": {"fixture": True}}

        monkeypatch.setattr(native, "prove_batch_backend", proof)
        monkeypatch.setattr("u1_benchmark.v4_models.profile_backend", lambda a, b: proof(b))
        assert wrapped.prove_batch_backend(values)["team_rules"]["applied"] == ["u4"]
    finally:
        wrapped.close()
        assert model.forward == original
        fixture.doCleanups()


def test_shield_short_head_preserves_softcap_tie_and_batch_scope():
    import torch
    from test_u1_v4_adapters import NativeCPU
    from transformers import Gemma2Config, Gemma2ForCausalLM

    fixture = NativeCPU()
    fixture.setUp()
    native = fixture.adapter("shield")
    native.model = Gemma2ForCausalLM(
        Gemma2Config(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            head_dim=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=512,
            final_logit_softcapping=30.0,
            attn_implementation="eager",
        )
    ).eval()
    native.target = native.model
    with torch.no_grad():
        native.model.lm_head.weight.zero_()
    values = ["library."]
    reference = native.request_batch(values)
    assert reference[0]["label"] == "No"
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = ["c3"]
    wrapped = RuleAdapter(native, spec, ["c3"])
    try:
        wrapped.prepare_batch_backend([values, values * 2])
        assert wrapped.verify_batch(values, [wrapped.index(values[0])]) == reference
        assert wrapped.metadata["team_rules"]["applied"] == ["c3"]
        assert wrapped.request_batch(values * 2) == reference * 2
        assert wrapped.metadata["team_rules"]["applied"] == []
    finally:
        wrapped.close()
        fixture.doCleanups()


@pytest.fixture
def fake_cuda_graphs(monkeypatch):
    from contextlib import nullcontext

    import torch

    synchronizations = []
    stream = SimpleNamespace(wait_stream=lambda other: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synchronizations.append(True))
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=lambda: None))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    return synchronizations


def test_graph_cache_policy_without_cuda(fake_cuda_graphs):
    import torch

    from u1_benchmark.team_tensor import TensorPath

    synchronizations = fake_cuda_graphs
    path = TensorPath(
        lambda x: x["input_ids"] + 1, compile_enabled=False, graph_enabled=False, policy="single"
    )
    path.graph_enabled = True
    first = None
    for length in (2, 3, 4, 2):
        result = path({"input_ids": torch.ones(1, length)})
        if first is None:
            first = result
        assert len(path.graphs) == 1
    assert len(synchronizations) == 3
    assert first.tolist() == [[2, 2]]
    path.close()
    assert not path.graphs
    prepared = TensorPath(
        lambda x: x["input_ids"], compile_enabled=False, graph_enabled=False, policy="prepared"
    )
    prepared.graph_enabled = True
    prepared({"input_ids": torch.ones(1, 2)})
    prepared.preparing = False
    with pytest.raises(ValueError, match="outside preparation"):
        prepared({"input_ids": torch.ones(1, 3)})
    prepared.close()


def test_graphs_share_pool_and_replay_only_selected_graph_until_cleared(
    fake_cuda_graphs, monkeypatch
):
    import weakref
    from contextlib import contextmanager

    import torch

    from u1_benchmark.team_tensor import TensorPath

    captures = []
    replays = []
    capturing = []
    waits = []
    recorded = []
    caller = SimpleNamespace(wait_stream=lambda stream: waits.append((caller, stream)))
    active_stream = [caller]
    shared_output = torch.empty(1, 5)
    clone = torch.Tensor.clone

    def checked_clone(tensor, *args, **kwargs):
        if tensor.untyped_storage().data_ptr() == shared_output.untyped_storage().data_ptr():
            assert active_stream[0] is not caller
        return clone(tensor, *args, **kwargs)

    def new_stream():
        stream = SimpleNamespace(wait_stream=lambda other: waits.append((stream, other)))
        return stream

    @contextmanager
    def stream_context(stream):
        previous = active_stream[0]
        active_stream[0] = stream
        try:
            yield
        finally:
            active_stream[0] = previous

    class Graph:
        def __init__(self):
            self.number = len(captures)

        def replay(self):
            assert active_stream[0] is captures[self.number][1]
            replays.append(self.number)
            self.output.copy_(self.static + 1)

    @contextmanager
    def graph(graph, *, pool, stream):
        captures.append((pool, stream))
        capturing.append(graph)
        try:
            yield
        finally:
            capturing.pop()

    def forward(values):
        if not capturing:
            return values["input_ids"] + 1
        graph = capturing[-1]
        graph.static = values["input_ids"]
        graph.output = shared_output[:, : graph.static.shape[1]]
        return graph.output

    monkeypatch.setattr(torch.cuda, "Stream", new_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: active_stream[0])
    monkeypatch.setattr(torch.cuda, "stream", stream_context)
    monkeypatch.setattr(torch.cuda, "graph", graph)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.Tensor, "clone", checked_clone)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: recorded.append(stream))

    def fresh(policy):
        path = TensorPath(forward, compile_enabled=False, graph_enabled=False, policy=policy)
        path.graph_enabled = True
        return path

    prepared = fresh("prepared")
    retained = []
    for length, selected in ((4, 0), (3, 1), (2, 2), (3, 1)):
        replays.clear()
        result = prepared({"input_ids": torch.ones(1, length)})
        retained.append((result, 2))
        assert replays == [selected]
    assert len(captures) == 3
    assert all(c[0] is captures[0][0] and c[1] is captures[0][1] for c in captures)
    prepared.preparing = False
    for length, selected in ((2, 2), (4, 0), (3, 1), (4, 0), (2, 2)):
        replays.clear()
        waits.clear()
        recorded.clear()
        result = prepared({"input_ids": torch.full((1, length), 7.0)})
        retained.append((result, 8))
        assert replays == [selected]
        assert waits == [(prepared.stream, caller), (caller, prepared.stream)]
        assert recorded == [prepared.stream, caller]
    assert prepared.capture_count == 3
    for result, expected in retained:
        assert torch.all(result == expected)
    graph_refs = [weakref.ref(entry[1]) for entry in prepared.graphs.values()]
    prepared.clear_graphs()
    assert not prepared.graphs and prepared.pool is None and prepared.stream is None
    assert all(ref() is None for ref in graph_refs)
    prepared.preparing = True
    prepared({"input_ids": torch.ones(1, 2)})
    assert captures[3][0] is not captures[0][0] and captures[3][1] is not captures[0][1]
    prepared({"input_ids": torch.ones(1, 5)})
    assert captures[4][0] is captures[3][0] and captures[4][1] is captures[3][1]
    prepared.close()
    assert prepared.pool is None and prepared.stream is None
    single = fresh("single")
    for length in (2, 3):
        replays.clear()
        single({"input_ids": torch.ones(1, length)})
        assert replays == [len(captures) - 1]
    assert captures[6][0] is not captures[5][0] and captures[6][1] is not captures[5][1]
    single.close()
    for result, expected in retained:
        assert torch.all(result == expected)


def test_preparation_captures_largest_shape_first_and_keeps_recorded_order():
    requested = []
    adapter = RuleAdapter.__new__(RuleAdapter)
    adapter.spec = {"adapter": "hf_sequence_classification"}
    adapter.native = SimpleNamespace(
        prepare_batch_backend=lambda batches: None,
        index=lambda row: {"total_tokens": len(row)},
        compile_count=0,
        backend="eager",
    )
    adapter.closed, adapter.installed, adapter.graph_policy = False, True, "prepared"
    adapter.observed, adapter.paths, adapter.metadata = {}, {}, {"team_rules": {}}
    adapter.request_batch = lambda batch: requested.append([len(batch), max(map(len, batch))])
    adapter.prepare_batch_backend([["ab"], ["abcd"], ["ab", "a"], ["abc"], ["abcd"]])
    assert adapter.metadata["team_rules"]["prepared_shapes"] == [[1, 2], [1, 4], [2, 2], [1, 3]]
    assert requested == [[1, 4], [2, 2], [1, 3], [1, 2]]


def test_prepared_cuda_graph_memory_stays_bounded():
    import torch

    from u1_benchmark.team_tensor import TensorPath

    if not torch.cuda.is_available():
        pytest.skip("CUDA graph memory needs CUDA")
    torch.manual_seed(0)
    table = torch.randn(64, 1024, device="cuda")
    weight = torch.randn(1024, 1024, device="cuda") / 32

    def forward(values):
        hidden = table[values["input_ids"]]
        for _ in range(4):
            hidden = torch.relu(hidden @ weight)
        return {"scores": hidden.sum(-1), "logits": hidden[:, 0, :8].clone()}

    def check(actual, expected):
        assert actual.keys() == expected.keys()
        for name in expected:
            assert actual[name].shape == expected[name].shape
            assert torch.isfinite(actual[name]).all()
            torch.testing.assert_close(actual[name], expected[name], rtol=1e-5, atol=1e-5)

    path = TensorPath(forward, compile_enabled=False, graph_enabled=False, policy="prepared")
    path.graph_enabled = True
    lengths = range(1024, 1072)
    retained = []
    try:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_reserved()
        path({"input_ids": torch.zeros(1, lengths[0], dtype=torch.long, device="cuda")})
        first = torch.cuda.memory_reserved() - base
        for length in lengths[1:]:
            ids = torch.randint(0, 64, (1, length), device="cuda")
            check(path({"input_ids": ids}), forward({"input_ids": ids}))
        assert path.capture_count == len(lengths)
        # Private per-graph pools grow with every shape (about len(lengths) times the first).
        assert torch.cuda.memory_reserved() - base < 6 * first
        path.preparing = False
        for length in (lengths[0], lengths[-1], lengths[0], *reversed(lengths)):
            ids = torch.randint(0, 64, (1, length), device="cuda")
            values = {"input_ids": ids}
            expected = forward(values)
            actual = path(values)
            check(actual, expected)
            retained.append((actual, expected))
        assert path.capture_count == len(lengths)
        for actual, expected in retained:
            check(actual, expected)
        # Drop caller-owned tensors before checking graph-owned allocation release.
        retained.clear()
        del actual, expected, ids, values
        before_clear = torch.cuda.memory_allocated()
        static_bytes = sum(
            tensor.numel() * tensor.element_size()
            for static, *_ in path.graphs.values()
            for tensor in static.values()
            if isinstance(tensor, torch.Tensor)
        )
        path.clear_graphs()
        torch.cuda.synchronize()
        assert not path.graphs and path.pool is None and path.stream is None
        assert torch.cuda.memory_allocated() <= before_clear - static_bytes
        path.preparing = True
        ids = torch.ones(1, lengths[0], dtype=torch.long, device="cuda")
        check(path({"input_ids": ids}), forward({"input_ids": ids}))
        assert path.capture_count == len(lengths) + 1
        before_close = torch.cuda.memory_allocated()
        static_bytes = ids.numel() * ids.element_size()
    finally:
        path.close()
    assert not path.graphs and path.pool is None and path.stream is None
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() <= before_close - static_bytes


def test_infer_session_prepares_single_graph_immediately_before_proof(
    tmp_path, monkeypatch, fake_cuda_graphs
):
    import json
    from io import StringIO

    from test_u1_classifier_family import adapter
    from torch._dynamo.backends import registry

    from u1_benchmark import cli_integration
    from u1_benchmark.team_tensor import TensorPath

    lookup = registry.lookup_backend
    monkeypatch.setattr(
        registry, "lookup_backend", lambda name: lookup("eager" if name == "inductor" else name)
    )
    initialize = TensorPath.__init__

    def cpu_graph(self, forward, *, graph_enabled, **kwargs):
        initialize(self, forward, graph_enabled=False, **kwargs)
        self.graph_enabled = graph_enabled

    monkeypatch.setattr(TensorPath, "__init__", cpu_graph)
    native = adapter(tmp_path)
    short, long = "library.", "The public library."
    expected = [native.request_batch([text])[0] for text in (short, long)]
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = ["u4", "u1"]
    wrapped = RuleAdapter(native, spec, ["u4", "u1"])
    proofs = []

    def proof(batch):
        before = wrapped.capture_count
        native.verify_batch(batch, [native.index(row) for row in batch])
        proofs.append((before, wrapped.capture_count))
        assert all(len(path.graphs) == 1 for path in wrapped.paths.values())
        return {"kernels": ["cpu-fixture-only"]}

    monkeypatch.setattr(native, "prove_batch_backend", proof)
    monkeypatch.setattr("u1_benchmark.v4_adapters.load_adapter", lambda *args: wrapped)
    monkeypatch.setattr("u1_benchmark.v4_evidence.configure_gpu", lambda *args: None)
    requests = [
        {"operation": "load"},
        {"operation": "predict", "inputs": [short, long]},
        {"operation": "predict", "inputs": [short]},
    ]
    output = StringIO()
    cli_integration.infer_session(
        {"variant": spec, "environment": "/fixture", "batch_size": 1},
        StringIO("".join(json.dumps(r) + "\n" for r in requests)),
        output,
        tmp_path,
    )
    results = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [r["status"] for r in results] == ["ready", "passed", "passed"]
    assert proofs == [(1, 1), (2, 2)]
    assert wrapped.closed
    for actual, reference in zip(results[1]["outputs"], expected):
        assert actual["label"] == reference["label"]
        assert actual["scores"] == pytest.approx(reference["scores"], abs=1e-5)
    assert results[2]["outputs"] == [results[1]["outputs"][0]]


PREAMBLE = "The public library opens every morning . " * 12
TEMPLATE = (
    "{{ '" + PREAMBLE + "' }}\n{% for m in messages %}{{ m['role'] }} {{ m['content'] }}\n"
    "{% endfor %}safety ."
)


def tiny_qwen(vocab):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=1024,
        architectures=["Qwen3ForCausalLM"],
        attn_implementation="sdpa",
        pad_token_id=0,
    )
    return Qwen3ForCausalLM(config).eval()


@pytest.mark.parametrize("rules", [["u5", "c15"], ["u5", "c15", "u4"]])
def test_template_tokens_and_prefix_constants_keep_hive_logits(rules, monkeypatch):
    import torch
    from test_u1_v4_adapters import NativeCPU
    from torch._dynamo.backends import registry

    lookup = registry.lookup_backend
    monkeypatch.setattr(
        registry, "lookup_backend", lambda name: lookup("eager" if name == "inductor" else name)
    )

    fixture = NativeCPU()
    fixture.setUp()
    native = fixture.adapter("hive")
    native.preparer.tokenizer.chat_template = TEMPLATE
    model = native.model = native.target = tiny_qwen(len(native.tokenizer))
    # The word-level fixture maps roles and unknown words to [UNK], so the shared prefix ends
    # after the role and first word of the probes; these payloads keep that [UNK] pair.
    payloads = [
        "Hello the public library opens every morning .",
        [{"role": "user", "content": "Hi library ."}, {"role": "assistant", "content": "safe"}],
    ]
    prepared = [native.preparer.prepare(p) for p in payloads]
    with torch.inference_mode():
        reference = [
            native.model(**native._hf_inputs([p]), use_cache=False, logits_to_keep=1).logits
            for p in payloads
        ]
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = rules
    wrapped = RuleAdapter(native, spec, rules)
    tails = []
    prefix_values = wrapped._prefix_values
    wrapped._prefix_values = lambda values: tails.append(prefix_values(values)) or tails[-1]
    try:
        wrapped._install()
        assert wrapped.prefix["size"] >= 64
        assert native.model.config._attn_implementation == "team_prefix"
        for payload, rows, expected in zip(payloads, prepared, reference):
            assert wrapped._prepare(payload) == rows
            with torch.inference_mode():
                actual = native.model(
                    **native._hf_inputs([payload]), use_cache=False, logits_to_keep=1
                ).logits
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        assert all(tail is not None for tail in tails) and len(tails) == 2
        assert set(rules) <= set(wrapped.metadata["team_rules"]["applied"])
        assert wrapped.compile_count > 0 if "u4" in rules else not wrapped.paths
    finally:
        wrapped.close()
        assert model.config._attn_implementation == "sdpa"
        fixture.doCleanups()


def test_gliner_classifier_rule_skips_batch_extract():
    from test_u1_v4_adapters import NativeCPU

    fixture = NativeCPU()
    fixture.setUp()
    native = fixture.adapter("gliner")
    values = ["The public library opens every morning .", "library ."]
    reference = native.request_batch(values)
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = ["c21"]
    wrapped = RuleAdapter(native, spec, ["c21"])
    extract, calls = native.model.batch_extract, []
    native.model.batch_extract = lambda *a, **kw: calls.append(1) or extract(*a, **kw)
    try:
        wrapped.prepare_batch_backend([values])
        actual = wrapped.request_batch(values)
        for a, b in zip(actual, reference):
            assert a["label"] == b["label"]
            assert a["scores"] == pytest.approx(b["scores"], abs=1e-5)
        assert calls == []
        assert wrapped.verify_batch(values, [wrapped.index(v) for v in values]) == actual
        assert "c21" in wrapped.metadata["team_rules"]["applied"]
    finally:
        native.model.batch_extract = extract
        wrapped.close()
        fixture.doCleanups()


@pytest.mark.parametrize("rules", [["c14"], ["c14", "u4"]])
def test_mask_free_causal_attention_keeps_hive_logits(rules, monkeypatch):
    import torch
    from test_u1_v4_adapters import NativeCPU
    from torch._dynamo.backends import registry

    lookup = registry.lookup_backend
    monkeypatch.setattr(
        registry, "lookup_backend", lambda name: lookup("eager" if name == "inductor" else name)
    )
    fixture = NativeCPU()
    fixture.setUp()
    native = fixture.adapter("hive")
    model = native.model = native.target = tiny_qwen(len(native.tokenizer))
    ids = torch.tensor([[8, 9, 10, 11, 12, 13, 14, 5]])
    values = dict(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    with torch.inference_mode():
        expected = model(**values, logits_to_keep=1).logits
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = rules
    wrapped = RuleAdapter(native, spec, rules)
    try:
        wrapped._install()
        assert model.config._attn_implementation == "team_causal"
        with torch.inference_mode():
            actual = model(**values, logits_to_keep=1).logits
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        assert set(rules) <= set(wrapped.metadata["team_rules"]["applied"])
        assert native.spec["execution"]["attention"] == "native"
    finally:
        wrapped.close()
        assert model.config._attn_implementation == "sdpa"
        fixture.doCleanups()


def test_flex_softcap_keeps_shield_verdicts():
    import torch
    from test_u1_v4_adapters import NativeCPU
    from transformers import Gemma2Config, Gemma2ForCausalLM

    fixture = NativeCPU()
    fixture.setUp()
    native = fixture.adapter("shield")
    torch.manual_seed(0)
    native.model = native.target = Gemma2ForCausalLM(
        Gemma2Config(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            head_dim=8,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=512,
            attn_logit_softcapping=50.0,
            final_logit_softcapping=30.0,
            architectures=["Gemma2ForCausalLM"],
            attn_implementation="eager",
        )
    ).eval()
    values = ["The public library opens every morning ."]
    reference = native.request_batch(values)
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = ["c6"]
    wrapped = RuleAdapter(native, spec, ["c6"])
    try:
        try:
            wrapped.prepare_batch_backend([values])
            actual = wrapped.request_batch(values)
        except Exception as exc:  # flex_attention compiles its kernel; some CPU toolchains cannot
            if "Inductor" not in type(exc).__name__:
                raise
            pytest.skip(f"flex_attention unavailable: {type(exc).__name__}")
        assert actual[0]["label"] == reference[0]["label"]
        assert actual[0]["scores"] == pytest.approx(reference[0]["scores"], abs=1e-4)
        assert "c6" in wrapped.metadata["team_rules"]["applied"]
    finally:
        wrapped.close()
        fixture.doCleanups()


def test_packed_encoder_keeps_gliner_batch_scores():
    from test_u1_v4_adapters import NativeCPU

    fixture = NativeCPU()
    fixture.setUp()
    native = fixture.adapter("gliner")
    values = ["The public library opens every morning .", "library .", "The library opens ."]
    reference = native.request_batch(values)
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = ["c21", "u6"]
    wrapped = RuleAdapter(native, spec, ["c21", "u6"])
    unpacked = []
    try:
        wrapped.prepare_batch_backend([values])
        layer = type(native.model.encoder.encoder.layer[0])
        unpack = layer.unpack
        layer.unpack = lambda self, h: unpacked.append(1) or unpack(self, h)
        actual = wrapped.request_batch(values)
        layer.unpack = unpack
        for a, b in zip(actual, reference):
            assert a["label"] == b["label"]
            assert a["scores"] == pytest.approx(b["scores"], abs=1e-5)
        assert unpacked and wrapped.pack.take is None
        assert {"c21", "u6"} <= set(wrapped.metadata["team_rules"]["applied"])
        assert wrapped.request_batch(values[:1])[0]["label"] == reference[0]["label"]
    finally:
        wrapped.close()
        fixture.doCleanups()
    with pytest.raises(ValueError, match="requires C21"):
        split_rules({**spec, "execution": {**spec["execution"], "rules": ["u6"]}})
