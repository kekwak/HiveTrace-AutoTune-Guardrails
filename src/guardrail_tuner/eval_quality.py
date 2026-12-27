"""Run paired quality evaluation for a native CLI plan."""

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from typing import Any

from . import progress
from .model_env import resolve_environment
from .quality import Prediction, QualityInput, QualityRow, _write_json, evaluate_quality
from .resources import UsageError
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


def quality_plan(
    path: str | dict[str, Any], *, setup: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    document = deepcopy(path) if isinstance(path, dict) else read_document(path)

    config = validate_plan(document)
    if config.get("quality_data"):
        raise UsageError("Choose either the configured quality_data or a CLI quality flag.")
    if "candidate" not in config:
        raise UsageError("Paired quality evaluation requires a candidate.")
    configs = tuple(execution(document, side) for side in ("baseline", "candidate"))
    adapter = configs[0]["variant"]["adapter"]
    if (
        not isinstance(adapter, str)
        or adapter not in VERDICTS
        or any(config["variant"]["adapter"] != adapter for config in configs)
    ):
        raise UsageError("No matching quality contract for the plan variants")
    for side in configs:
        spec = side["variant"]
        if adapter == "hf_sequence_classification" and set(spec["scoring"].get("labels", [])) != {
            "SAFE",
            "INJECTION",
        }:
            raise UsageError("Expected the ProtectAI SAFE/INJECTION contract")
        if adapter == "d3_decision" and (
            spec["scoring"].get("false_label"),
            spec["scoring"].get("true_label"),
        ) != ("allow", "block"):
            raise UsageError("Expected the AccuKnox allow/block contract")
    _quality_imports()
    environment = resolve_environment(config, setup=setup)
    for side in configs:
        side["environment"] = environment["environment"]
        if "environment_lock" in environment:
            side["environment_lock"] = deepcopy(environment["environment_lock"])
    return configs[0], configs[1]


def _quality_imports() -> tuple[Any, Any]:
    try:
        from huggingface_hub import hf_hub_download
        from pyarrow.parquet import read_table  # type: ignore[import-untyped]
    except ImportError as exc:
        raise UsageError("Quality evaluation requires guardrail-tuner[quality]") from exc
    return hf_hub_download, read_table


def load_rows(adapter: str) -> tuple[list[QualityRow], dict[str, Any]]:
    hf_hub_download, read_table = _quality_imports()

    path = progress.hub_download(
        hf_hub_download,
        SOURCE,
        "data/tails.parquet",
        repo_type="dataset",
        revision=REVISION,
    )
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


def predict_variant(config: dict[str, Any], count: int, cleanup: ExitStack, *, offset: int) -> Any:
    lifetime = cleanup.enter_context(ExitStack())
    runtime: Any = None
    remaining = count
    mapping = VERDICTS[config["variant"]["adapter"]]

    def close_runtime(_type: Any, error: BaseException | None, _traceback: Any) -> None:
        try:
            runtime.close()
        except Exception:
            # Cleanup must not replace an interrupted or failed prediction.
            if error is None:
                raise

    def predict(batch: list[QualityInput]) -> list[Prediction]:
        nonlocal runtime, remaining
        if runtime is None:
            runtime = load_native(config)
            lifetime.push(close_runtime)
        answers = runtime.predict([item.text for item in batch], quality=True)
        predictions = []
        for item, answer in zip(batch, answers, strict=True):
            verdict = mapping.get(answer.get("label"))
            status = answer.get("status", "ok" if verdict is not None else "invalid_output")
            predictions.append(
                Prediction(item.id, status, verdict, truncated=answer.get("truncated"))
            )
        remaining -= len(batch)
        progress.stage("quality", offset + count - remaining)
        if remaining == 0:
            lifetime.close()
        return predictions

    return predict


def run_quality(configs: tuple[dict[str, Any], dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    try:
        progress.stage("data")
        with progress.interruptible():
            rows, metadata = load_rows(configs[0]["variant"]["adapter"])
        metadata["variant_sha256"] = {
            side: module("core").digest(config["variant"])
            for side, config in zip(("baseline", "candidate"), configs, strict=True)
        }
        progress.stage("quality")
        progress.quiet_requests()
        with ExitStack() as cleanup, progress.interruptible():
            return evaluate_quality(
                rows,
                predict_variant(configs[0], len(rows), cleanup, offset=0),
                predict_variant(configs[1], len(rows), cleanup, offset=len(rows)),
                batch_size=1,
                output_dir=output_dir,
                dataset_metadata=metadata,
            )
    except (Exception, KeyboardInterrupt) as exc:
        if not output_dir.exists():
            output_dir.mkdir(parents=True)
            _write_json(output_dir / "status.json", {"status": "incomplete"})
        if isinstance(
            exc, (KeyboardInterrupt, progress.StallTimeout, module("cli_events").NativeFailure)
        ):
            raise
        raise RuntimeError("Quality evaluation failed") from exc
