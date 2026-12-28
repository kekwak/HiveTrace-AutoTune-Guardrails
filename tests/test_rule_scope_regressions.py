"""Request-scoped rule contracts; CPU doubles are not GPU kernel evidence."""

import sys
import warnings
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guardrail_tuner.u1_bridge import make_plan, validate_plan
from u1_benchmark import team_rules
from u1_benchmark.core import read
from u1_benchmark.rule_capabilities import contract_exclusions
from u1_benchmark.team_rules import RuleAdapter, split_rules

ROOT = Path(__file__).resolve().parents[1]


def config(name):
    return read(ROOT / "configs" / "v4" / (name + ".json"))


@pytest.fixture
def cpu_boundaries(monkeypatch):
    """Exercise adapter control flow without optional ML dependencies."""
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(_dynamo=SimpleNamespace(reset=Mock()))
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers.modeling_outputs",
        SimpleNamespace(
            BaseModelOutput=SimpleNamespace,
            CausalLMOutputWithPast=SimpleNamespace,
            SequenceClassifierOutput=SimpleNamespace,
        ),
    )
    monkeypatch.setattr(
        team_rules,
        "rules_module",
        lambda: SimpleNamespace(RuledModel=lambda *a, **kw: SimpleNamespace(close=Mock())),
    )


class AttentionModel:
    def __init__(self):
        self.config = SimpleNamespace(_attn_implementation="eager", attn_logit_softcapping=50.0)
        self.config.get_text_config = lambda: self.config
        self.calls = []
        self.fail = False

    def set_attn_implementation(self, name):
        self.config._attn_implementation = name

    def modules(self):
        return []

    def forward(self, input_ids, **kwargs):
        self.calls.append((input_ids.shape, self.config._attn_implementation))
        if self.fail:
            raise RuntimeError("attention failure")
        return SimpleNamespace(logits=input_ids)


def native_adapter(model, spec):
    native = SimpleNamespace(
        model=model,
        spec=deepcopy(spec),
        tokenizer=SimpleNamespace(pad_token_id=0),
        metadata={},
        compile_count=0,
        backend="eager",
        index=lambda row: {"total_tokens": len(row)},
        close=Mock(),
    )
    native.request_batch = lambda batch: model.forward(
        input_ids=SimpleNamespace(shape=(len(batch), max(map(len, batch)))), use_cache=False
    )
    native.prepare_batch_backend = lambda batches: [native.request_batch(b) for b in batches]
    return native


@pytest.mark.parametrize("order", [(1, 3, 1), (3, 1, 3)])
@pytest.mark.parametrize("metadata_present", [False, True])
def test_c6_tracks_live_forward_scope_and_restores(cpu_boundaries, order, metadata_present):
    model = AttentionModel()
    native = native_adapter(model, config("shield")["baseline"])
    native.spec["execution"]["attention"] = "eager"
    if metadata_present:
        native.metadata["attention"] = "eager"
    request, forward = native.request_batch, model.forward
    wrapped = RuleAdapter(native, deepcopy(native.spec), ["c6"])
    try:
        wrapped.prepare_batch_backend([["abc"] * n for n in order])
        assert model.calls
        assert all(
            name == ("flex_attention" if shape[0] == 1 else "eager") for shape, name in model.calls
        )
        restore_count = len(wrapped.restores)
        model.calls.clear()
        for n in order:
            wrapped.request_batch(["abc"] * n)
            assert ("c6" in wrapped.last_active) == (n == 1)
            assert model.config._attn_implementation == "eager"
            assert native.spec["execution"]["attention"] == "eager"
            assert ("attention" in native.metadata) == metadata_present
            if metadata_present:
                assert native.metadata["attention"] == "eager"
        assert model.calls == [((n, 3), "flex_attention" if n == 1 else "eager") for n in order]
        assert len(wrapped.restores) == restore_count
    finally:
        wrapped.close()
    assert model.forward == forward
    assert native.request_batch is request
    assert model.config._attn_implementation == "eager"
    wrapped.close()
    native.close.assert_called_once()


@pytest.mark.parametrize("during_preparation", [False, True])
def test_c6_exception_restores_attention_and_allows_recovery(cpu_boundaries, during_preparation):
    model = AttentionModel()
    native = native_adapter(model, config("shield")["baseline"])
    wrapped = RuleAdapter(native, deepcopy(native.spec), ["c6"])
    try:
        if not during_preparation:
            wrapped.prepare_batch_backend([["abc"]])
        model.fail = True
        with pytest.raises(RuntimeError, match="attention failure"):
            if during_preparation:
                wrapped.prepare_batch_backend([["abc"]])
            else:
                wrapped.request_batch(["abc"])
        assert model.calls[-1] == ((1, 3), "flex_attention")
        assert model.config._attn_implementation == "eager"
        assert "attention" not in native.metadata
        assert native.spec["execution"]["attention"] == "eager"
        assert not wrapped.preparing
        model.fail = False
        wrapped.prepare_batch_backend([["abc"], ["abc"] * 3])
        for n in (1, 3, 1):
            wrapped.request_batch(["abc"] * n)
        assert model.calls[-3:] == [
            ((1, 3), "flex_attention"),
            ((3, 3), "eager"),
            ((1, 3), "flex_attention"),
        ]
    finally:
        wrapped.close()
    assert model.config._attn_implementation == "eager"


def test_quality_singleton_tail_preserves_proven_batch_scope(cpu_boundaries, tmp_path):
    from u1_benchmark.v4_worker import quality, safe_metadata

    native = native_adapter(AttentionModel(), config("shield")["baseline"])
    native.limit = 512
    wrapped = RuleAdapter(native, deepcopy(native.spec), ["c6"])

    def prove(batch):
        wrapped.request_batch(batch)
        return {"attention": native.metadata["team_rules"]["attention"]}

    def verify(batch, indices):
        wrapped.request_batch(batch)
        return [{"label": "No"} for _ in batch]

    native.prove_batch_backend = prove
    native.verify_batch = verify
    rows = [{"id": str(i), "text": "abc", "target": "safe"} for i in range(3)]
    job = {
        "quality_batch_size": 2,
        "seed": 42,
        "label_mapping": {
            "labels": ["safe", "unsafe"],
            "targets": {"safe": "safe"},
            "verdicts": {"No": "safe"},
        },
    }
    guard = SimpleNamespace(call=lambda fn, *args: fn(*args))
    result, checkpoints = {}, []

    def checkpoint():
        checkpoints.append((deepcopy(result["backend_proof"]), safe_metadata(wrapped)))

    try:
        quality(wrapped, rows, job, guard, result, tmp_path, checkpoint)
        assert result["quality"]["overall"]["evaluated"] == 3
        first = checkpoints[0][0]
        assert first["attention"] == first["team_rules"]["attention"] == "eager"
        assert first["team_rules"]["applied"] == []
        assert first["team_rules"]["shape"] == [2, 3]
        for proof, metadata in checkpoints:
            assert proof == metadata["backend_proof"] == metadata["batch_backend_proof"] == first
        live = checkpoints[-1][1]["team_rules"]
        assert live["shape"] == [1, 3]
        assert live["attention"] == "flex_attention"
        assert live["applied"] == ["c6"]
    finally:
        wrapped.close()


def test_quality_rule_proofs_only_include_current_size_and_tail(cpu_boundaries):
    from u1_benchmark.v4_report import _rule_evidence

    native = native_adapter(AttentionModel(), config("shield")["baseline"])
    wrapped = RuleAdapter(native, deepcopy(native.spec), ["c6"])

    def prove(batch):
        wrapped.request_batch(batch)
        return {"attention": native.metadata["team_rules"]["attention"]}

    native.prove_batch_backend = prove
    records = []
    try:
        for size in (1, 2, 3):
            rows = ["abc"] * 4
            groups = [rows[i : i + size] for i in range(0, len(rows), size)]
            wrapped.prepare_batch_backend(groups)
            job = {"stage": "quality", "variant": "candidate", "quality_batch_size": size}
            records.append((job, {"backend_proof": wrapped.prove_batch_backend(groups[0])}))
        # Inference skips the proof step when this shape was already proven.
        wrapped.prepare_batch_backend([["abc", "abc"]])
        live = wrapped.metadata["team_rules"]["observed_scopes"]
        assert [scope["shape"] for scope in live] == [[2, 3]]
        assert live[0]["applied"] == []
    finally:
        wrapped.close()

    proofs = list(_rule_evidence(records))
    assert [proof["quality_batch_size"] for proof in proofs] == [1, 2, 3]
    assert [
        {scope["shape"][0]: scope["applied"] for scope in proof["observed_scopes"]}
        for proof in proofs
    ] == [{1: ["c6"]}, {2: []}, {3: [], 1: ["c6"]}]


def test_c6_structural_skip_leaves_native_attention(cpu_boundaries):
    model = AttentionModel()
    model.config.attn_logit_softcapping = None
    native = native_adapter(model, config("shield")["baseline"])
    wrapped = RuleAdapter(native, deepcopy(native.spec), ["c6"])
    try:
        wrapped.prepare_batch_backend([["abc"]])
        assert "c6" in wrapped.structural_skipped
        assert all(name == "eager" for _, name in model.calls)
    finally:
        wrapped.close()


@pytest.mark.parametrize("order", [(1, 3, 1), (3, 1, 3)])
def test_c6_reuses_tensor_path_only_for_eligible_shapes(cpu_boundaries, monkeypatch, order):
    from u1_benchmark import team_tensor

    class CPUPath:
        def __init__(self, forward, **settings):
            assert settings["compile_enabled"] and not settings["graph_enabled"]
            self.forward = forward
            self.compile_count = self.capture_count = self.calls = 0
            self.graph_targets = set()
            self.close = Mock()

        def __call__(self, values):
            self.calls += 1
            self.compile_count = 1
            return self.forward(values)

    monkeypatch.setattr(team_tensor, "TensorPath", CPUPath)
    monkeypatch.setattr(team_rules, "_flex_compile_scope", nullcontext)
    model = AttentionModel()
    native = native_adapter(model, config("shield")["baseline"])
    wrapped = RuleAdapter(native, deepcopy(native.spec), ["c6", "u4"])
    try:
        wrapped.prepare_batch_backend([["abc"] * n for n in order] + [["abcd"]])
        assert set(wrapped.paths) == {(True, False)}
        path = wrapped.paths[(True, False)]
        calls = path.calls
        for n in order:
            wrapped.request_batch(["abc"] * n)
        wrapped.request_batch(["abcd"])
        assert path.calls == calls + order.count(1) + 1
        assert wrapped.paths[(True, False)] is path
        assert wrapped.compile_count == 1
        assert all(
            name == ("flex_attention" if shape[0] == 1 else "eager") for shape, name in model.calls
        )
    finally:
        wrapped.close()
    path.close.assert_called_once()


def test_c6_attention_selection_failure_restores_state():
    model = AttentionModel()
    native = native_adapter(model, config("shield")["baseline"])
    wrapped = RuleAdapter(native, deepcopy(native.spec), ["c6"])
    setter = model.set_attn_implementation

    def fail_selection(name):
        setter(name)
        if name == "flex_attention":
            raise RuntimeError("selection failed")

    model.set_attn_implementation = fail_selection
    try:
        with pytest.raises(RuntimeError, match="selection failed"):
            with wrapped._attention_scope("flex_attention"):
                pytest.fail("failed selection must not run the model")
        assert model.config._attn_implementation == "eager"
        assert "attention" not in native.metadata
        assert native.spec["execution"]["attention"] == "eager"
    finally:
        wrapped.close()


@pytest.mark.parametrize("backend", ["native", "fla", "reference"])
def test_d3_plans_respect_the_declared_linear_backend(backend):
    cfg = config("accuknox")
    cfg["baseline"]["execution"]["linear_attention"] = backend
    original = deepcopy(cfg)
    value = make_plan(cfg, {"rule_features": {"linear_attention": True}})
    checked = validate_plan(value)
    assert cfg == original
    assert checked["baseline"]["execution"]["linear_attention"] == backend
    if backend == "reference":
        assert value["status"] == "no_applicable_rules"
        assert value["rules"]["rules"] == []
        assert "cannot enable C7" in value["rules"]["skipped"]["c7"]
        assert "candidate" not in checked
    else:
        assert value["rules"]["rules"] == ["c7"]
        native, rules = split_rules(checked["candidate"])
        assert rules == ["c7"]
        assert native["execution"]["linear_attention"] == backend


def test_legacy_d3_reference_c7_rejected_before_loading(tmp_path, monkeypatch):
    from u1_benchmark import d3_family, v4_adapters, v4_config

    cfg = config("accuknox")
    spec = deepcopy(cfg["baseline"])
    spec["execution"].update(linear_attention="reference", rules=["c7"])
    original = deepcopy(spec)
    reason = contract_exclusions(spec)["c7"]
    load = Mock(side_effect=AssertionError("must not load weights"))
    monkeypatch.setattr(d3_family, "D3Adapter", load)
    for check in (
        lambda: split_rules(spec),
        lambda: v4_adapters.load_adapter(spec, tmp_path),
        lambda: v4_config.validate_config({**cfg, "mode": "smoke", "candidate": spec}),
    ):
        with pytest.raises(ValueError, match="linear_attention=reference") as exc:
            check()
        assert reason in str(exc.value)
        assert spec == original
    load.assert_not_called()


@pytest.mark.parametrize("backend", ["native", "fla"])
def test_d3_c7_still_reports_already_active(cpu_boundaries, backend):
    spec = config("accuknox")["baseline"]
    spec["execution"].update(linear_attention=backend, rules=["c7"])
    native_spec, rules = split_rules(spec)
    native = native_adapter(AttentionModel(), native_spec)
    native.prove_batch_backend = lambda batch: {"dispatch": {"backend": backend}}
    wrapped = RuleAdapter(native, spec, rules)
    try:
        wrapped._install()
        proof = wrapped.prove_batch_backend(["abc"] * 3)
        assert proof["team_rules"]["already_active"] == ["c7"]
        assert proof["team_rules"]["applied"] == []
        assert native.spec["execution"]["linear_attention"] == backend
    finally:
        wrapped.close()


@pytest.mark.parametrize("backend", ["native", "fla"])
def test_d3_quality_proof_includes_all_prepared_scopes(cpu_boundaries, backend):
    spec = config("accuknox")["baseline"]
    spec["execution"].update(linear_attention=backend, rules=["c7"])
    native_spec, rules = split_rules(spec)
    model = AttentionModel()
    native = native_adapter(model, native_spec)
    native.index = Mock(wraps=native.index)
    native.prove_batch_backend = lambda batch: {"dispatch": {"backend": backend}}
    wrapped = RuleAdapter(native, spec, rules)
    batches = [["abc"] * 3, ["words"] * 3, ["tail"]]
    expected = {(3, 3), (3, 5), (1, 4)}
    try:
        prepared = wrapped.prepare_batch_backend(batches)
        assert len(model.calls) == len(batches) + len(expected)
        assert native.index.call_count == sum(map(len, batches))
        scopes = prepared["team_rules"]["observed_scopes"]
        assert {tuple(scope["shape"]) for scope in scopes} == expected
        proof = wrapped.prove_batch_backend(batches[0])
        evidence = deepcopy(proof["team_rules"])
        assert evidence["shape"] == [3, 3]
        assert evidence["already_active"] == ["c7"]
        assert {tuple(scope["shape"]) for scope in evidence["observed_scopes"]} == expected
        assert all(scope["already_active"] == ["c7"] for scope in scopes)
        assert all(scope["applied"] == [] for scope in scopes)
        indexed = native.index.call_count
        wrapped.request_batch(batches[-1])
        assert native.index.call_count == indexed
        wrapped.prepare_batch_backend([["next"] * 2])
        current = wrapped.metadata["team_rules"]["observed_scopes"]
        assert [scope["shape"] for scope in current] == [[2, 4]]
        assert proof["team_rules"] == evidence
    finally:
        wrapped.close()


@pytest.mark.parametrize("backend", ["native", "reference", "fla"])
def test_halo_c7_keeps_its_existing_backend_switch(backend):
    cfg = config("halo")
    cfg["baseline"]["execution"]["linear_attention"] = backend
    assert "c7" not in contract_exclusions(cfg["baseline"])
    value = make_plan(cfg, {"rule_features": {"linear_attention": True}})
    assert "c7" in value["rules"]["rules"]
    candidate = validate_plan(value)["candidate"]
    assert candidate["execution"]["linear_attention"] == "fla"
    candidate["execution"]["linear_attention"] = backend
    native, rules = split_rules(candidate)
    assert "c7" in rules
    assert native["execution"]["linear_attention"] == "fla"
    assert candidate["execution"]["linear_attention"] == backend


@pytest.mark.parametrize("baseline", ["eager", "sdpa"])
@pytest.mark.parametrize("order", [(1, 3, 1), (3, 1, 3)])
def test_profile_reports_effective_attention_after_restore(tmp_path, baseline, order):
    pytest.importorskip("torch")
    from test_external_ort_runtime import simulated_profiler

    from u1_benchmark.v4_models import profile_backend

    native = SimpleNamespace(
        name="shield",
        compile_count=0,
        directory=tmp_path,
        spec=config("shield")["baseline"],
        metadata={
            "attention": baseline,
            "batch_verification": {},
            "team_rules": {"requested": ["c6"], "attention": "stale"},
        },
    )

    def request(batch):
        evidence = native.metadata["team_rules"]
        assert "attention" not in evidence
        evidence["attention"] = "flex_attention" if len(batch) == 1 else baseline
        evidence["applied"] = ["c6"] if len(batch) == 1 else []

    native.request_batch = request
    for rows in order:
        operators = (
            ("aten::_scaled_dot_product_attention_math",)
            if (rows > 1 and baseline == "sdpa")
            else ()
        )
        with simulated_profiler(operators=operators):
            proof = profile_backend(native, ["abc"] * rows)
        assert proof["attention"] == ("flex_attention" if rows == 1 else baseline)
        assert proof["attention"] == native.metadata["team_rules"]["attention"]
        assert native.metadata["attention"] == baseline


def test_profile_does_not_reuse_stale_scoped_attention(tmp_path):
    pytest.importorskip("torch")
    from test_external_ort_runtime import simulated_profiler

    from u1_benchmark.v4_models import profile_backend

    native = SimpleNamespace(
        name="shield",
        compile_count=0,
        directory=tmp_path,
        spec=config("shield")["baseline"],
        request_batch=lambda batch: None,
        metadata={
            "attention": "eager",
            "batch_verification": {},
            "team_rules": {"requested": ["c6"], "attention": "flex_attention"},
        },
    )
    with simulated_profiler(), pytest.raises(ValueError, match="successful forward evidence"):
        profile_backend(native, ["abc"])


def test_flex_compile_scope_restores_callbacks_and_options_on_failure():
    pytest.importorskip("torch")
    from torch._dynamo import callback_handler, config
    from torch._dynamo.callback import CallbackTrigger

    starts = list(callback_handler.start_callbacks)
    ends = list(callback_handler.end_callbacks)
    with config.patch(ignore_logging_functions={print}, specialize_float=False):
        with pytest.raises(RuntimeError, match="trace failed"), team_rules._flex_compile_scope():
            assert config.ignore_logging_functions == {print}
            with callback_handler.install_callbacks(CallbackTrigger.CUDAGRAPH_RECORDING, "test"):
                assert config.ignore_logging_functions == {print}
                assert not config.specialize_float
            with callback_handler.install_callbacks(CallbackTrigger.DYNAMO, "test"):
                assert config.ignore_logging_functions == {print, warnings.warn}
                assert config.specialize_float
                raise RuntimeError("trace failed")
        assert config.ignore_logging_functions == {print}
        assert not config.specialize_float
    assert callback_handler.start_callbacks == starts
    assert callback_handler.end_callbacks == ends


@pytest.fixture
def tiny_gemma(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from torch._dynamo.backends import registry
    from transformers import Gemma2Config, Gemma2ForCausalLM
    from transformers.integrations import flex_attention as flex_integration

    lookup = registry.lookup_backend
    monkeypatch.setattr(
        registry, "lookup_backend", lambda name: lookup("eager" if name == "inductor" else name)
    )
    # macOS has no CPU Inductor flex lowering; execute the real flex HOP via Dynamo instead.
    cpu_flex = torch.compile(flex_integration.flex_attention, backend="eager", fullgraph=True)
    monkeypatch.setattr(flex_integration, "WrappedFlexAttention", lambda training: lambda: cpu_flex)
    return Gemma2ForCausalLM(
        Gemma2Config(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            head_dim=8,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            sliding_window=2,
            max_position_embeddings=32,
            attn_logit_softcapping=50.0,
            final_logit_softcapping=30.0,
            attn_implementation="eager",
        )
    ).eval()


@pytest.mark.parametrize("rules", [["c6", "u4"], ["c3", "c6", "u4"]])
def test_compiled_flex_native_masks_and_replay(tiny_gemma, rules, monkeypatch):
    import torch
    from test_u1_v4_adapters import NativeCPU
    from torch._dynamo.backends import debugging, registry
    from torch._dynamo.backends.common import aot_autograd
    from torch._inductor.compile_fx import select_decomp_table

    softcap = 41.5
    for layer in tiny_gemma.model.layers:
        layer.self_attn.attn_logit_softcapping = softcap

    # Inspect the subgraphs passed to Inductor, before the GPU-only lowering.
    scores = []

    def inspect_flex(graph, inputs):
        for node in graph.graph.nodes:
            if node.target is torch.ops.higher_order.flex_attention:
                assert isinstance(node.args[0].meta["val"].shape[2], torch.SymInt)
                scores.append(graph.get_submodule(node.args[3].target))
        return debugging.boxed_nop(graph, inputs)

    backend = aot_autograd(fw_compiler=inspect_flex, decompositions=select_decomp_table())
    lookup = registry.lookup_backend
    monkeypatch.setattr(
        registry, "lookup_backend", lambda name: backend if name == "inductor" else lookup(name)
    )

    fixture = NativeCPU()
    fixture.setUp()
    try:
        native = fixture.adapter("shield")
        native.model = native.target = tiny_gemma
        single = ["The public library opens every morning ."]
        shorter = ["The library opens ."]
        multi = [*single, "library"]
        expected = [native.request_batch(group) for group in (single, multi, shorter)]
        variant = deepcopy(native.spec)
        variant["execution"]["rules"] = rules
        wrapped = RuleAdapter(native, variant, rules)
        fixture.addCleanup(wrapped.close)
        wrapped.prepare_batch_backend([single, multi, shorter])
        assert len(scores) >= tiny_gemma.config.num_hidden_layers
        value, index = torch.tensor(100.0), torch.tensor(0, dtype=torch.int32)
        for score in scores:
            assert all(
                node.target != torch.ops.aten._local_scalar_dense.default
                for node in score.graph.nodes
            )
            torch.testing.assert_close(
                score(value, index, index, index, index), softcap * torch.tanh(value / softcap)
            )
        count = wrapped.compile_count
        assert count > 0
        for group, reference in (
            (single, expected[0]),
            (multi, expected[1]),
            (shorter, expected[2]),
            (single, expected[0]),
        ):
            actual = wrapped.verify_batch(group, [native.index(row) for row in group])
            for result, original in zip(actual, reference, strict=True):
                assert result["label"] == original["label"]
                assert result["scores"] == pytest.approx(original["scores"], abs=1e-4)
        inputs = native._hf_inputs(single)
        mask = inputs["attention_mask"]
        assert torch.all(mask == 1)
        padded = mask.clone()
        padded[0, 0] = 0
        calls = wrapped.paths[(True, False)].calls
        for invalid in (
            {"attention_mask": padded},
            {"attention_mask": mask[:, :-1]},
            {"use_cache": True},
            {"past_key_values": object()},
        ):
            with pytest.raises(ValueError, match="Compiled C6 requires"):
                tiny_gemma(**{**inputs, "use_cache": False, **invalid})
        assert wrapped.paths[(True, False)].calls == calls
        assert wrapped.compile_count == count
        assert tiny_gemma.config._attn_implementation == "eager"
    finally:
        fixture.doCleanups()


@pytest.mark.parametrize("rules", [["c6"], ["c3", "c6"], ["c6", "u4"], ["c3", "c6", "u4"]])
@pytest.mark.parametrize("order", [(1, 3, 1), (3, 1, 3)])
def test_tiny_gemma_dispatch_and_prepared_shape_reuse(monkeypatch, tiny_gemma, rules, order):
    import torch
    from transformers import AttentionInterface

    model = tiny_gemma
    dispatch = []
    track_dispatch = "u4" not in rules
    real_flex = AttentionInterface._global_mapping["flex_attention"]

    # The test uses Dynamo's eager backend, not an eager-attention replacement.
    def flex_probe(module, query, key, value, attention_mask, **kwargs):
        assert query.shape[0] == 1
        assert module.config._attn_implementation == "flex_attention"
        if track_dispatch:
            dispatch.append((query.shape[0], module.config._attn_implementation))
        return real_flex(module, query, key, value, attention_mask, **kwargs)

    monkeypatch.setitem(AttentionInterface._global_mapping, "flex_attention", flex_probe)
    spec = config("shield")["baseline"]
    native = native_adapter(model, spec)
    native.label_ids = [5, 6]
    native.request_batch = lambda batch: model(
        input_ids=torch.tensor([[1, 5, 7, 8][: len(row)] for row in batch]),
        use_cache=False,
        logits_to_keep=1,
    )
    variant = deepcopy(spec)
    variant["execution"]["rules"] = rules
    with torch.inference_mode():
        expected = {
            n: native.request_batch(["abcd"] * n).logits[:, -1, native.label_ids]
            for n in set(order)
        }
    wrapped = RuleAdapter(native, variant, rules)
    try:
        with torch.inference_mode():
            wrapped.prepare_batch_backend([["abcd"] * n for n in order] + [["abc"]])
            compile_count, paths = wrapped.compile_count, dict(wrapped.paths)
            for n in order:
                dispatch.clear()
                output = wrapped.request_batch(["abcd"] * n)
                actual = (
                    output.label_logits
                    if hasattr(output, "label_logits")
                    else output.logits[:, -1, native.label_ids]
                )
                torch.testing.assert_close(actual, expected[n], atol=1e-5, rtol=1e-5)
                if track_dispatch:
                    assert bool(dispatch) == (n == 1)
                assert all(rows == 1 and name == "flex_attention" for rows, name in dispatch)
                assert model.config._attn_implementation == "eager"
                assert wrapped.metadata["team_rules"]["attention"] == (
                    "flex_attention" if n == 1 else "eager"
                )
            wrapped.request_batch(["abc"])
            assert wrapped.compile_count == compile_count
            assert wrapped.paths == paths
    finally:
        wrapped.close()
    assert model.config._attn_implementation == "eager"
