"""Run paired quality evaluation for a native CLI plan."""

from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .quality import Prediction, QualityInput, QualityRow, _write_json, evaluate_quality
from .u1_bridge import execution, load_native, module, read_document, validate_plan

SOURCE = "AutotuneGuardrails/tails"
REVISION = "a07542a3eb352621f15a5333be3d712c2cd6f9f0"
SPLIT = "all"
BINARY = {"safe": "safe", "unsafe": "unsafe"}
VERDICTS = {
    **dict.fromkeys(("gliner", "halo", "open", "hive"), BINARY),
    "laya": {"A": "unsafe", "B": "safe"},
    "koala": {
        **dict.fromkeys(("H", "H2", "HR", "S", "S3", "SH", "V", "V2"), "unsafe"),
        "OK": "safe",
    },
    "llama": {"LABEL_0": "safe", "LABEL_1": "unsafe", "benign": "safe", "malicious": "unsafe"},
    "shield": {"Yes": "unsafe", "No": "safe"},
    "hf_sequence_classification": {"SAFE": "safe", "INJECTION": "unsafe"},
    "d3_decision": {"allow": "safe", "block": "unsafe"},
}
SCOPES = {
    "llama": {"prompt_injection", "jailbreak", "benign_in_domain"},
    "hf_sequence_classification": {"prompt_injection", "benign_in_domain"},
}


def quality_plan(path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    document = read_document(path)
    validate_plan(document)
    configs = tuple(execution(document, side) for side in ("baseline", "candidate"))
    adapter = configs[0]["variant"]["adapter"]
    if (
        not isinstance(adapter, str)
        or adapter not in VERDICTS
        or any(config["variant"]["adapter"] != adapter for config in configs)
    ):
        raise ValueError("No matching quality contract for the plan variants")
    for config in configs:
        spec = config["variant"]
        if adapter == "hf_sequence_classification" and set(spec["scoring"].get("labels", [])) != {
            "SAFE",
            "INJECTION",
        }:
            raise ValueError("Expected the ProtectAI SAFE/INJECTION contract")
        if adapter == "d3_decision" and (
            spec["scoring"].get("false_label"),
            spec["scoring"].get("true_label"),
        ) != ("allow", "block"):
            raise ValueError("Expected the AccuKnox allow/block contract")
    return configs[0], configs[1]


def load_rows(adapter: str) -> tuple[list[QualityRow], dict[str, Any]]:
    try:
        from huggingface_hub import hf_hub_download
        from pyarrow.parquet import read_table  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ValueError("Quality evaluation requires the datasets extra") from exc

    path = hf_hub_download(SOURCE, "data/tails.parquet", repo_type="dataset", revision=REVISION)
    dataset = read_table(
        path, columns=["id", "text", "label", "role", "technique", "lang", "benchmark"]
    ).to_pylist()
    techniques = SCOPES.get(adapter)
    rows = [
        QualityRow(
            row["id"],
            row["text"],
            {"harm": "unsafe", "safe": "safe"}[row["label"]],
            {key: row[key] for key in ("technique", "lang", "benchmark")},
        )
        for row in dataset
        if row.get("role", "input") == "input"
        and (techniques is None or row["technique"] in techniques)
    ]
    if {row.target for row in rows} != {"safe", "unsafe"}:
        raise ValueError("Quality dataset must cover both target classes")
    return rows, {
        "source": SOURCE,
        "tag": "v2",
        "revision": REVISION,
        "split": SPLIT,
        "total_rows": len(dataset),
        "selected_rows": len(rows),
        "techniques": sorted(techniques) if techniques else None,
    }


def predict_variant(config: dict[str, Any], count: int, cleanup: ExitStack) -> Any:
    lifetime = cleanup.enter_context(ExitStack())
    runtime: Any = None
    remaining = count
    mapping = VERDICTS[config["variant"]["adapter"]]

    def predict(batch: list[QualityInput]) -> list[Prediction]:
        nonlocal runtime, remaining
        if runtime is None:
            runtime = load_native(config)
            lifetime.callback(runtime.close)
        answers = runtime.predict([item.text for item in batch], quality=True)
        predictions = []
        for item, answer in zip(batch, answers, strict=True):
            verdict = mapping.get(answer.get("label"))
            status = answer.get("status", "ok" if verdict is not None else "invalid_output")
            predictions.append(
                Prediction(item.id, status, verdict, truncated=answer.get("truncated"))
            )
        remaining -= len(batch)
        if remaining == 0:
            lifetime.close()
        return predictions

    return predict


def run_quality(configs: tuple[dict[str, Any], dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    try:
        rows, metadata = load_rows(configs[0]["variant"]["adapter"])
        metadata["variant_sha256"] = {
            side: module("core").digest(config["variant"])
            for side, config in zip(("baseline", "candidate"), configs, strict=True)
        }
        with ExitStack() as cleanup:
            return evaluate_quality(
                rows,
                *(predict_variant(config, len(rows), cleanup) for config in configs),
                batch_size=1,
                output_dir=output_dir,
                dataset_metadata=metadata,
            )
    except (Exception, KeyboardInterrupt) as exc:
        if not output_dir.exists():
            output_dir.mkdir(parents=True)
            _write_json(output_dir / "status.json", {"status": "incomplete"})
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise RuntimeError(f"Quality evaluation failed: {exc}") from exc
