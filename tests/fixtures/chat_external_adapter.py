"""Local CPU extension fixture; no downloaded model or GPU compatibility claim."""

from test_u1_v4_execution import CPUAdapter

from u1_benchmark.core import digest
from u1_benchmark.messages import messages


class Preparer:
    def prepare(self, value):
        ids = list(messages(value)[-1]["content"].encode("utf-8"))
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def index(self, value):
        prepared = self.prepare(value)
        return {
            "total_tokens": len(prepared["input_ids"]),
            "input_sha256": digest(prepared),
            "ids_sha256": digest(prepared["input_ids"]),
            "mask_sha256": digest(prepared["attention_mask"]),
        }


def create_preparer(spec):
    return Preparer()


def create(spec, directory):
    adapter = CPUAdapter(spec, directory)
    adapter.index = Preparer().index
    adapter.metadata["labels"] = ["safe", "unsafe"]
    adapter.metadata["batch_policy"] = {
        "padding": "longest",
        "padding_side": "right",
        "truncation": False,
        "sort_by_length": False,
        "pad_token_id": 0,
    }
    return adapter
