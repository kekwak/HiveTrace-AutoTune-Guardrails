from pathlib import Path

import pytest


def test_selected_onnx_is_reused_and_inventory_is_enforced(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import time

    import torch
    from optimum.onnxruntime import ORTModelForSequenceClassification
    from transformers import BertConfig, BertForSequenceClassification
    from u1_fixtures import tiny_tokenizer

    from guardrail_tuner.exported_classifier import ExportedClassifier, save_artifacts
    from guardrail_tuner.serve_process import LocalInference, WorkerControl
    from guardrail_tuner.u1_bridge import execution

    tokenizer = tiny_tokenizer()
    model = BertForSequenceClassification(
        BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
    ).eval()
    source = tmp_path / "source"
    model.save_pretrained(source)
    tokenizer.save_pretrained(source)
    ort = ORTModelForSequenceClassification.from_pretrained(
        source, export=True, provider="CPUExecutionProvider"
    )
    saved = save_artifacts(model, ort, tokenizer, tmp_path / "artifacts")["onnxruntime"]
    saved["path"] = str(Path(saved["path"]).relative_to(tmp_path))
    document = {
        "execution": {
            "version": 2,
            "batch_size": 2,
            "variant": {
                "adapter": "exported_sequence_classification",
                "weights": saved,
                "tokenizer": dict(saved),
                "preparation": {"limit": 512, "truncation": True},
                "scoring": {"method": "multiclass", "threshold": 0.5},
                "execution": {
                    "runtime": "onnxruntime",
                    "device": "cpu",
                    "providers": ["CPUExecutionProvider"],
                    "provider_options": {"CPUExecutionProvider": {}},
                    "graph_optimization": "all",
                    "intra_op_threads": 1,
                },
            },
        }
    }
    runtime = ExportedClassifier(execution(document, "candidate", tmp_path))
    try:
        actual = runtime.predict(["library", "The public library."])
        with torch.inference_mode():
            expected = model(
                **tokenizer(["library", "The public library."], padding=True, return_tensors="pt")
            ).logits
        torch.testing.assert_close(
            torch.tensor([r["logits"] for r in actual]), expected, atol=1e-5, rtol=1e-5
        )
    finally:
        runtime.close()

    # A CLI launched from a project with a same-named package must keep its own worker.
    shadow = tmp_path / "guardrail_tuner"
    shadow.mkdir()
    (shadow / "__init__.py").write_text("raise AssertionError('cwd shadowed the CLI')")
    monkeypatch.chdir(tmp_path)

    async def check_worker():
        control = WorkerControl()
        worker = None
        try:
            worker = await control.call(
                lambda: LocalInference(execution(document, "candidate", tmp_path), control),
                time.monotonic() + 60,
            )
            result = await control.call(
                lambda: worker.predict(["library", "The public library."]), time.monotonic() + 30
            )
            assert result == actual
        finally:
            await control.stop(worker)

    asyncio.run(check_worker())
    (tmp_path / saved["path"] / "unexpected.data").write_bytes(b"changed external data")
    with pytest.raises(ValueError, match="inventory"):
        ExportedClassifier(execution(document, "candidate", tmp_path))


def test_export_execution_does_not_require_checkout(tmp_path: Path, monkeypatch) -> None:
    from guardrail_tuner import u1_bridge

    def missing_checkout():
        raise u1_bridge.CheckoutRequired("fixture")

    monkeypatch.setattr(u1_bridge, "checkout", missing_checkout)
    spec = {
        "adapter": "exported_sequence_classification",
        "weights": {"path": "weights"},
        "tokenizer": {"path": "weights"},
        "execution": {"runtime": "pytorch", "device": "cpu"},
    }
    document = {"execution": {"version": 2, "batch_size": 1, "variant": spec}}
    assert u1_bridge.execution(document, "candidate", tmp_path)["variant"]["weights"][
        "path"
    ] == str(tmp_path / "weights")
    spec["execution"]["rules"] = ["c8"]
    with pytest.raises(ValueError, match="without native rules"):
        u1_bridge.execution(document, "candidate", tmp_path)
