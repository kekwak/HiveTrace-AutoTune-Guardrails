import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from guardrail_tuner.rules import RuledModel, rule_features, select_rules
from guardrail_tuner.u1_bridge import execution as native_execution
from guardrail_tuner.u1_bridge import make_plan

DEBERTA = {"architectures": ["DebertaV2ForSequenceClassification"], "relative_attention": True}
LINEAR = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "text_config": {"layer_types": ["linear_attention", "full_attention"]},
}


def execution(task: str, device: str = "cuda", runtime: str = "transformers") -> dict:
    return {"task": task, "device": device, "runtime": runtime}


NONE = {
    "relative_positions": False,
    "linear_attention": False,
    "causal_attention": False,
    "softcap_attention": False,
    "packed_encoder": False,
}
QWEN = {"architectures": ["Qwen3ForCausalLM"], "sliding_window": None, "use_sliding_window": False}
GEMMA2 = {
    "architectures": ["Gemma2ForCausalLM"],
    "attn_logit_softcapping": 50.0,
    "layer_types": ["sliding_attention", "full_attention"],
}


def test_features_come_from_config() -> None:
    assert rule_features(DEBERTA) == {**NONE, "relative_positions": True}
    assert rule_features({"model_type": "deberta"})["relative_positions"]
    assert rule_features(LINEAR) == {**NONE, "linear_attention": True}
    assert rule_features({"architectures": ["BertForSequenceClassification"]}) == NONE
    assert rule_features(QWEN) == {**NONE, "causal_attention": True}
    assert rule_features(GEMMA2) == {**NONE, "softcap_attention": True}
    mistral = {"architectures": ["MistralForCausalLM"], "sliding_window": 4096}
    assert rule_features(mistral) == NONE
    t5 = {"architectures": ["T5ForConditionalGeneration"], "is_encoder_decoder": True}
    assert rule_features(t5) == NONE
    v2 = {"architectures": ["DebertaV2ForSequenceClassification"], "model_type": "deberta-v2"}
    assert rule_features(v2)["packed_encoder"]
    assert not rule_features({**v2, "conv_kernel_size": 3})["packed_encoder"]


def test_classification_on_cuda_selects_graphs_and_compile() -> None:
    plan = select_rules(rule_features(DEBERTA), execution("sequence_classification"))
    assert plan["rules"] == ["c12", "c8", "u4", "u1"]


def test_cpu_and_generation_do_not_fall_back_to_compile() -> None:
    cpu = select_rules(rule_features(DEBERTA), execution("sequence_classification", "cpu"))
    assert cpu["rules"] == ["c12", "c8"]
    generation = select_rules(rule_features(LINEAR), execution("generation"))
    assert generation["rules"] == ["c7"]
    assert generation["requires"] == ["flash-linear-attention"]
    assert "u4" in generation["skipped"]


def test_new_rules_follow_architecture_and_device() -> None:
    assert select_rules(rule_features(QWEN), execution("generation"))["rules"] == ["c14"]
    assert select_rules(rule_features(GEMMA2), execution("generation"))["rules"] == ["c6"]
    cpu = select_rules(rule_features(QWEN), execution("generation", "cpu"))
    assert cpu["rules"] == [] and cpu["skipped"]["c14"] == "measured only on CUDA"
    v2 = rule_features({**DEBERTA, "model_type": "deberta-v2"})
    batch = {**execution("sequence_classification"), "batch_size": 4}
    assert select_rules(v2, batch)["rules"] == ["c12", "c8", "u6", "u4", "u1"]
    single = select_rules(v2, execution("sequence_classification"))
    assert "u6" not in single["rules"]
    assert single["skipped"]["u6"] == "padding needs batch_size > 1"


def test_external_runtime_gets_no_rules() -> None:
    plan = select_rules(rule_features(DEBERTA), execution("generation", runtime="onnxruntime"))
    assert plan["rules"] == []


def test_backbone_without_task_gets_module_rules() -> None:
    backbone = {**LINEAR, "architectures": ["Qwen3_5Model"], "auto_map": {"AutoModel": "m.Model"}}
    proposal = select_rules(rule_features(backbone), None)
    assert proposal["rules"] == ["c7", "c12"]
    assert proposal["requires"] == ["flash-linear-attention"]
    assert proposal["skipped"].keys() == {"u4", "u1"}


def native_plan() -> dict:
    preset = Path(__file__).resolve().parents[1] / "configs/v4/protectai.json"
    return make_plan(json.loads(preset.read_text()), {"rule_features": rule_features(DEBERTA)})


def test_native_plan_writes_rules_into_candidate_execution() -> None:
    plan = native_plan()
    selected = native_execution(plan, "candidate")
    assert selected["version"] == 2
    assert selected["variant"]["execution"]["rules"] == ["c12", "c8", "u4", "u1"]
    assert not native_execution(plan, "baseline")["variant"]["execution"].get("rules")


@pytest.mark.parametrize(
    "change,error",
    [
        ({"rules": ["c2"]}, "Invalid team rules"),
        ({"runtime": "vllm"}, "Explicit runtime required"),
    ],
)
def test_native_execution_rejects_unknown_rules_and_removed_runtime(change, error) -> None:
    plan = native_plan()
    assert native_execution(plan, "candidate")["version"] == 2
    plan["config"]["candidate"]["execution"].update(change)
    if "rules" in change:
        plan["rules"]["rules"] = change["rules"]
    with pytest.raises(ValueError, match=error):
        native_execution(plan, "candidate")


def tiny_deberta(model_dir: Path, version: int) -> None:
    import torch
    from transformers import (
        BertTokenizerFast,
        DebertaConfig,
        DebertaForSequenceClassification,
        DebertaV2Config,
        DebertaV2ForSequenceClassification,
    )

    model_dir.mkdir()
    vocab = model_dir / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(model_dir)
    options = {
        "vocab_size": 7,
        "hidden_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "intermediate_size": 16,
        "relative_attention": True,
        "max_relative_positions": 16,
        "pos_att_type": ["p2c", "c2p"],
        "num_labels": 3,
    }
    torch.manual_seed(0)
    if version == 1:
        DebertaForSequenceClassification(DebertaConfig(**options)).save_pretrained(model_dir)
    else:
        DebertaV2ForSequenceClassification(DebertaV2Config(**options)).save_pretrained(model_dir)


@pytest.mark.parametrize(("version", "fused"), [(1, False), (2, True)])
def test_rules_keep_outputs_and_skip_what_does_not_apply(
    tmp_path: Path, version: int, fused: bool
) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from guardrail_tuner.rules import RuledModel

    model_dir = tmp_path / "model"
    tiny_deberta(model_dir, version)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    inputs = tokenizer(["hello world", "world"], return_tensors="pt", padding=True)
    with torch.inference_mode():
        reference = model(**inputs).logits
        ruled = RuledModel(model, ["c12", "c8"], tokenizer.pad_token_id)
        candidate = ruled(**inputs).logits
    torch.testing.assert_close(candidate, reference, rtol=1e-5, atol=1e-5)
    assert ruled.applied == (["c12", "c8"] if fused else ["c8"])
    assert fused or ruled.skipped["c12"] == "projections are already fused"


def test_linear_attention_projections_are_fused() -> None:
    import torch

    from guardrail_tuner.rules import RuledModel

    class Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj_qkv = torch.nn.Linear(8, 12, bias=False)
            self.in_proj_z = torch.nn.Linear(8, 4, bias=False)
            self.in_proj_b = torch.nn.Linear(8, 2, bias=False)
            self.in_proj_a = torch.nn.Linear(8, 2, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            parts = (self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a)
            return torch.cat([part(x) for part in parts], -1)

    torch.manual_seed(0)
    layer = Layer().eval()
    x = torch.randn(2, 5, 8)
    with torch.inference_mode():
        reference = layer(x)
        ruled = RuledModel(layer, ["c12"], None)
        candidate = layer(x)
    torch.testing.assert_close(candidate, reference, rtol=1e-5, atol=1e-5)
    assert ruled.applied == ["c12"]


def test_linear_attention_kernels_must_import(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import torch

    from guardrail_tuner.rules import RuledModel

    monkeypatch.setitem(sys.modules, "fla", None)
    ruled = RuledModel(torch.nn.Linear(2, 2), ["c7"], None)
    assert ruled.applied == []
    assert ruled.skipped["c7"] == "flash-linear-attention does not import: ModuleNotFoundError"


def test_compiled_rules_keep_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from guardrail_tuner.rules import RuledModel

    model_dir = tmp_path / "model"
    tiny_deberta(model_dir, 2)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    calls = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: calls.append(kw) or fn)
    inputs = tokenizer(["hello world"], return_tensors="pt")
    with torch.inference_mode():
        reference = model(**inputs).logits
        ruled = RuledModel(model, ["c12", "c8", "u4", "u1"], tokenizer.pad_token_id)
        candidate = ruled(**inputs).logits
    torch.testing.assert_close(candidate, reference, rtol=1e-5, atol=1e-5)
    assert calls == [{"dynamic": False}]
    if not torch.cuda.is_available():
        assert ruled.skipped["u1"] == "CUDA is unavailable"


def test_run_predicts_once_after_enabling_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from copy import deepcopy
    from io import StringIO

    from test_u1_classifier_family import adapter

    from u1_benchmark.cli_integration import infer_session
    from u1_benchmark.team_rules import RuleAdapter

    native = adapter(tmp_path, family="deberta", pos_att_type=["p2c", "c2p"])
    # This CPU fixture exercises inference, not CUDA profiler evidence.
    proof = Mock(return_value={"runtime": "eager"})
    monkeypatch.setattr(native, "prove_batch_backend", proof)
    spec = deepcopy(native.spec)
    spec["execution"]["rules"] = ["c12", "c8"]
    runtime = RuleAdapter(native, spec, ["c12", "c8"])
    verify = Mock(wraps=runtime.verify_batch)
    monkeypatch.setattr(runtime, "verify_batch", verify)
    inputs = ["hello world", "world hello world"]
    stream = StringIO(
        json.dumps({"operation": "load"})
        + "\n"
        + json.dumps({"operation": "predict", "inputs": inputs})
        + "\n"
    )
    output = StringIO()
    with (
        patch("u1_benchmark.v4_evidence.configure_gpu"),
        patch("u1_benchmark.v4_adapters.load_adapter", return_value=runtime) as load,
    ):
        infer_session(
            {"variant": spec, "environment": "/fixture", "batch_size": 2},
            stream,
            output,
            tmp_path,
        )
    ready, result = [json.loads(line) for line in output.getvalue().splitlines()]
    assert ready["status"] == "ready"
    assert result["status"] == "passed"
    load.assert_called_once_with(spec, tmp_path)
    proof.assert_called_once_with(inputs)
    verify.assert_called_once()
    assert verify.call_args.args[0] == inputs
    assert result["metadata"]["team_rules"]["applied"] == ["c12", "c8"]
    assert len(result["outputs"]) == 2
    assert runtime.closed


def tiny_decoder(name: str) -> Any:
    import torch
    import transformers

    torch.manual_seed(0)
    options = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 128,
    }
    if name == "gemma2":
        options.update(attn_logit_softcapping=50.0, final_logit_softcapping=30.0, sliding_window=4)
        config = transformers.Gemma2Config(**options, attn_implementation="eager")
        return transformers.Gemma2ForCausalLM(config).eval()
    config = transformers.Qwen3Config(**options, attn_implementation="sdpa")
    return transformers.Qwen3ForCausalLM(config).eval()


def test_mask_free_causal_attention_keeps_logits_and_generation() -> None:
    import torch

    model = tiny_decoder("qwen3")
    ids = torch.randint(0, 64, (1, 12))
    with torch.inference_mode():
        reference = model(input_ids=ids).logits
        tokens = model.generate(ids, max_new_tokens=5, do_sample=False)
        ruled = RuledModel(model, ["c14"], None)
        assert model.config._attn_implementation == "guardrail_causal"
        candidate = model(input_ids=ids).logits
        generated = model.generate(ids, max_new_tokens=5, do_sample=False)
        batch = torch.stack([ids[0], ids[0]])
        mask = torch.ones_like(batch)
        mask[1, :3] = 0
        padded = model(input_ids=batch, attention_mask=mask).logits
    torch.testing.assert_close(candidate, reference, rtol=1e-5, atol=1e-5)
    assert torch.equal(generated, tokens)
    torch.testing.assert_close(padded[0], reference[0], rtol=1e-5, atol=1e-5)
    assert ruled.applied == ["c14"]
    ruled.close()
    assert model.config._attn_implementation == "sdpa"


def test_flex_attention_keeps_softcapped_logits() -> None:
    import torch

    model = tiny_decoder("gemma2")
    ids = torch.randint(0, 64, (1, 16))
    with torch.inference_mode():
        reference = model(input_ids=ids).logits
        ruled = RuledModel(model, ["c6"], None)
        try:
            candidate = model(input_ids=ids).logits
        except Exception as exc:  # flex_attention needs a backend that compiles it here
            pytest.skip(f"flex_attention unavailable: {type(exc).__name__}")
    torch.testing.assert_close(candidate, reference, rtol=1e-4, atol=1e-4)
    assert ruled.applied == ["c6"]
    ruled.close()
    assert model.config._attn_implementation == "eager"
    qwen = RuledModel(tiny_decoder("qwen3"), ["c6"], None)
    assert qwen.skipped["c6"] == "attention logits are not soft-capped"


def test_packed_encoder_keeps_padded_batch_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from guardrail_tuner.rules import pack_indices

    model_dir = tmp_path / "model"
    tiny_deberta(model_dir, 2)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    texts = ["hello world hello world hello", "world", "hello world"]
    inputs = tokenizer(texts, return_tensors="pt", padding=True)
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
    with torch.inference_mode():
        reference = model(**inputs).logits
        ruled = RuledModel(model, ["c12", "c8", "u6", "u4"], tokenizer.pad_token_id)
        candidate = ruled(**inputs).logits
        single = ruled(**tokenizer(texts[:1], return_tensors="pt")).logits
    torch.testing.assert_close(candidate, reference, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(single, reference[:1], rtol=1e-5, atol=1e-5)
    assert ruled.applied == ["c12", "c8", "u6", "u4"]
    total = inputs["attention_mask"].numel()
    real = int(inputs["attention_mask"].sum())
    pack = pack_indices(inputs["attention_mask"])
    assert pack.shape == (2, min(total, 64))
    assert torch.equal(pack[1, real:], torch.full((pack.shape[1] - real,), total))
    assert torch.equal(pack[0, :real], inputs["attention_mask"].reshape(-1).nonzero().squeeze(1))
    ruled.close()
    assert type(model.deberta.encoder.layer[0]).__name__ == "DebertaV2Layer"
    v1 = tmp_path / "v1"
    tiny_deberta(v1, 1)
    other = AutoModelForSequenceClassification.from_pretrained(v1).eval()
    skipped = RuledModel(other, ["u6"], 0).skipped["u6"]
    assert skipped == "needs one DeBERTa-v2 encoder without a convolution layer"
