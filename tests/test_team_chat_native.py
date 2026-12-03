"""Tiny CPU models exercise the real native paths, not CUDA/backend compatibility."""

import json
import queue
import threading
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guardrail_tuner.chat_api import APIError, ChatAPI, InputRejected
from u1_benchmark import cli_integration, v4_planning, v4_worker
from u1_benchmark.contracts import validate_response
from u1_benchmark.messages import UnsupportedInput, messages
from u1_benchmark.precision import PrecisionGuard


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
    ],
)
def test_native_inputs_and_results_match_speed_quality_run_chat(name, tmp_path, monkeypatch):
    import torch
    from test_u1_v4_execution import PRECISION, FakeSampler, variant

    torch.set_num_threads(1)
    with ExitStack() as cleanup:
        if name == "classifier":
            from test_u1_classifier_family import adapter

            native = adapter(tmp_path, family="deberta")
            cleanup.callback(native.close)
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

        labels = native.metadata["labels"]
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

        failure = Mock()
        api = ChatAPI(
            predict=predict,
            model_id="fixture",
            enabled=True,
            messages=messages,
            response=validate_response,
            failure=failure,
        )
        try:
            assert send({"operation": "load"})["status"] == "ready"
            for conversation in rejected:
                with pytest.raises(APIError) as error:
                    api.dispatch(
                        "POST",
                        "/v1/chat/completions",
                        {
                            "model": "fixture",
                            "messages": conversation,
                        },
                    )
                assert error.value.status == 400
            for row in rows:
                body = {"model": "fixture", "messages": row["messages"]}
                answer = api.dispatch("POST", "/v1/chat/completions", body)
                assert json.loads(answer["choices"][0]["message"]["content"]) == expected[row["id"]]
                assert predict([row["messages"]]) == [expected[row["id"]]]
            assert [native.index(r["messages"]) for r in rows] == indices
            failure.assert_not_called()
        finally:
            incoming.put(None)
            thread.join(timeout=15)
        assert not thread.is_alive()
