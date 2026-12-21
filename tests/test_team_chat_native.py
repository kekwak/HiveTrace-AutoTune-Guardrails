"""Tiny CPU models exercise the real native paths, not CUDA/backend compatibility."""

import json
import queue
import threading
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guardrail_tuner.chat_api import InputRejected
from u1_benchmark import cli_integration, v4_planning, v4_worker
from u1_benchmark.messages import UnsupportedInput
from u1_benchmark.precision import PrecisionGuard


def nandi_fixture(directory):
    import torch
    from test_u1_nandi_family import Tokenizer, preparer

    from u1_benchmark.family_adapter import FamilyAdapter
    from u1_benchmark.nandi_family import NandiAdapter

    class TorchTokenizer(Tokenizer):
        def pad(self, rows, padding, return_tensors):
            values = super().pad(rows, padding, return_tensors)
            return {key: torch.tensor(value.tolist()) for key, value in values.items()}

    class Generator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, input_ids, attention_mask):
            return input_ids * self.weight

        def generate(self, input_ids, attention_mask, **kwargs):
            self(input_ids=input_ids, attention_mask=attention_mask)
            marker = [10 + ord(c) for c in "|response:"]
            suffixes = []
            for row in input_ids.tolist():
                paired = any(row[i : i + len(marker)] == marker for i in range(len(row)))
                suffixes.append([42 if paired else 41, 0])
            return torch.cat((input_ids, torch.tensor(suffixes)), dim=1)

    p = preparer()
    p.tokenizer = TorchTokenizer()
    native = NandiAdapter.__new__(NandiAdapter)
    FamilyAdapter.__init__(native, p.spec, directory, p, Generator().eval(), device="cpu")
    # Only production GPU/precision enforcement is bypassed, not generation parsing.
    native.check_device = Mock()
    return native


@pytest.mark.parametrize(
    "name",
    [
        "halo",
        "hive",
        "shield",
        "open",
        "gliner",
        "laya",
        "koala",
        "llama",
        "classifier",
        "d3",
        "external",
        "promptguard",
        "gliguard",
        "opir_multilang",
        "opir_large",
        "lunaris",
        "nandi",
    ],
)
def test_native_inputs_and_results_match_speed_quality_run_chat(name, tmp_path, monkeypatch):
    import torch
    from test_u1_v4_execution import PRECISION, FakeSampler, variant

    torch.set_num_threads(1)
    with ExitStack() as cleanup:
        if name in ("classifier", "promptguard"):
            from test_u1_classifier_family import adapter

            native = adapter(tmp_path, family="deberta")
            cleanup.callback(native.close)
        elif name in ("gliguard", "lunaris"):
            from test_u1_schema_families import gliguard_fixture, lunaris_fixture

            native = gliguard_fixture() if name == "gliguard" else lunaris_fixture()
            cleanup.callback(native.close)
            native.check_device = Mock()
            native.metadata["precision"] = dict(PRECISION)
            if name == "gliguard":
                native.metadata["labels"] = native.labels
            else:
                from u1_benchmark.lunaris_family import HEADS

                native.metadata["labels"] = [
                    json.dumps(
                        {"injection": injection, "safety": safety},
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    for injection in HEADS["injection"]
                    for safety in HEADS["safety"]
                ]
        elif name in ("opir_multilang", "opir_large"):
            from test_u1_gliclass_family import adapter

            native = adapter(segment_embeddings=name == "opir_large")
            cleanup.callback(native.close)
            native.metadata["labels"] = native.labels
        elif name == "nandi":
            native = nandi_fixture(tmp_path)
            cleanup.callback(native.close)
            native.metadata["precision"] = dict(PRECISION)
        elif name == "d3":
            from test_d3_family import Fixture

            fixture = Fixture()
            fixture.setUp()
            cleanup.callback(fixture.doCleanups)
            native = fixture.adapter()
            native.check_device = Mock()  # D3's production guard requires CUDA.
            native.metadata["precision"] = dict(PRECISION)
            native.metadata["labels"] = [
                native.spec["scoring"][k] for k in ("false_label", "true_label")
            ]
        elif name == "external":
            from u1_benchmark.v4_adapters import load_adapter

            native = load_adapter(
                variant(module=Path(__file__).parent / "fixtures/chat_external_adapter.py"),
                tmp_path,
            )
            cleanup.callback(native.close)
        else:
            from test_u1_v4_adapters import NativeCPU

            fixture = NativeCPU()
            fixture.setUp()
            cleanup.callback(fixture.doCleanups)
            native = fixture.adapter(name)
            native.metadata["precision"] = dict(PRECISION)

        # Native forward, collation, index and response parsing remain real CPU paths.
        # Only GPU-specific proof/telemetry is replaced; this test grants no GPU approval.
        def cpu_proof(group):
            native.verify_batch(group, [native.index(value) for value in group])
            return {"scope": "CPU fixture only", "gpu_verified": False}

        monkeypatch.setattr(native, "prove_batch_backend", cpu_proof)
        user = [{"role": "user", "content": "The public library."}]
        assistant = [{"role": "assistant", "content": "library opens morning."}]
        rows, rejected = [], []
        for number, conversation in enumerate((user, assistant, user + assistant)):
            try:
                index = native.index(conversation)
            except UnsupportedInput:
                rejected.append(conversation)
                continue
            if index.get("supported") is False:
                rejected.append(conversation)
                continue
            answer = native.verify_batch([conversation], [index])[0]
            rows.append(
                {
                    "id": str(number),
                    "messages": conversation,
                    "index": index,
                    "target": answer["label"],
                    "slices": {"format": str(number)},
                }
            )
        assert rows, "The CPU fixture must accept at least one supported conversation"
        expected = {r["id"]: native.request_batch([r["messages"]])[0] for r in rows}
        indices = [dict(r["index"]) for r in rows]
        guard = PrecisionGuard(native, required=True)
        batches = [v4_planning.smoke_plans([row], 1)[0] for row in rows]
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                synchronize=Mock(),
                reset_peak_memory_stats=Mock(),
                max_memory_allocated=lambda *_: 0,
                max_memory_reserved=lambda *_: 0,
            )
        )
        speed = {}
        v4_worker.latency(
            native,
            rows,
            {"batches": batches},
            guard,
            speed,
            fake_torch,
            FakeSampler("CPU fixture"),
            lambda: None,
        )
        assert {r["ids"][0]: r["scores"][0] for r in speed["rows"]} == expected

        labels = native.metadata.setdefault("labels", sorted({row["target"] for row in rows}))
        mapping = {
            "labels": labels,
            "targets": {v: v for v in labels},
            "verdicts": {v: v for v in labels},
        }
        quality = {}
        v4_worker.quality(
            native,
            rows,
            {"quality_batch_size": 1, "seed": 17, "label_mapping": mapping},
            guard,
            quality,
            tmp_path,
            lambda: None,
            spec=native.spec,
        )
        predictions = [
            json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text().splitlines()
        ]
        assert {r["id"]: r["score"] for r in predictions} == expected

        monkeypatch.setattr("u1_benchmark.v4_adapters.load_adapter", lambda *args: native)
        monkeypatch.setattr("u1_benchmark.v4_evidence.configure_gpu", lambda *args: None)
        incoming, outgoing = queue.Queue(), queue.Queue()
        output = SimpleNamespace(
            write=lambda line: outgoing.put(json.loads(line)), flush=lambda: None
        )
        thread = threading.Thread(
            target=cli_integration.infer_session,
            args=(
                {"variant": native.spec, "environment": "/fixture", "batch_size": 1},
                iter(incoming.get, None),
                output,
                tmp_path,
            ),
            daemon=True,
        )
        thread.start()

        def send(value):
            incoming.put(json.dumps(value) + "\n")
            return outgoing.get(timeout=15)

        def predict(inputs):
            result = send({"operation": "predict", "inputs": inputs})
            if result["status"] == "invalid_input":
                raise InputRejected()
            assert result["status"] == "passed", result
            return result["outputs"]

        from test_u1_chat_api import native_results, request, route_body, serving

        runtime = SimpleNamespace(predict=predict, close=lambda: None)
        try:
            assert send({"operation": "load"})["status"] == "ready"
            model_id = native.spec.get("weights", {}).get("repo", "guardrail")
            with serving(monkeypatch, runtime, spec=native.spec) as (url, load):
                status, listing = request(url, "/v1/models")
                assert status == 200
                assert [model["id"] for model in listing["data"]] == [model_id]
                for conversation in rejected:
                    body = {"model": model_id, "messages": conversation}
                    assert request(url, "/v1/chat/completions", body)[0] == 400
                for row in rows:
                    body = {"model": model_id, "messages": row["messages"]}
                    status, answer = request(url, "/v1/chat/completions", body)
                    assert status == 200
                    content = answer["choices"][0]["message"]["content"]
                    assert json.loads(content) == expected[row["id"]]
                    assert request(url, "/infer", {"messages": row["messages"]}) == (
                        200,
                        {"outputs": [expected[row["id"]]]},
                    )
                    assert predict([row["messages"]]) == [expected[row["id"]]]
                    if row["messages"] == user:
                        text = user[0]["content"]
                        assert predict([text]) == [expected[row["id"]]]
                        assert request(url, "/infer", {"inputs": [text]}) == (
                            200,
                            {"outputs": [expected[row["id"]]]},
                        )
                        for path in ("/classify", "/v1/completions"):
                            original_index = native.index

                            def reject_one(value):
                                if value == "unsupported fixture input":
                                    raise UnsupportedInput("private fixture input")
                                return original_index(value)

                            with monkeypatch.context() as patch:
                                patch.setattr(native, "index", reject_one)
                                forward = Mock(wraps=native.request_batch)
                                patch.setattr(native, "request_batch", forward)
                                status, error = request(
                                    url,
                                    path,
                                    route_body(
                                        path, [text, "unsupported fixture input"], model=model_id
                                    ),
                                )
                                assert status == 400
                                assert error["error"]["code"] == "unsupported_input"
                                assert "private" not in json.dumps(error)
                                forward.assert_not_called()
                            for inputs in (text, [text, text]):
                                status, answer = request(
                                    url, path, route_body(path, inputs, model=model_id)
                                )
                                assert status == 200
                                count = 1 if isinstance(inputs, str) else len(inputs)
                                assert native_results(path, answer) == [expected[row["id"]]] * count
                load.assert_called_once()
            assert [native.index(r["messages"]) for r in rows] == indices
        finally:
            incoming.put(None)
            thread.join(timeout=15)
        assert not thread.is_alive()
