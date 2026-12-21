"""Plan optimizations, evaluate their effect, and run guardrail models."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from .application import compare_applications
from .benchmark import run_benchmark
from .datasets import SPEED_PRESET, DatasetSource, load_source
from .generation import check_generation
from .manifest import Recorder, write_manifest
from .model_tuning import tune_model
from .optimize import optimize
from .rules import rule_features
from .serving import ServeError
from .workload import DEFAULT_BATCH_SIZES, DEFAULT_BUCKETS, Workload


def read_model(model: str, revision: str | None) -> tuple[Path, str | None]:
    path = Path(model).expanduser()
    if path.is_dir():
        if revision is not None:
            raise ValueError("--revision applies only to Hugging Face models")
        return path / "config.json", None

    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
        from huggingface_hub.utils import HFValidationError
    except ImportError as exc:
        raise ValueError("Install guardrail-tuner[hub] to inspect a Hugging Face model") from exc

    try:
        config = Path(hf_hub_download(model, "config.json", revision=revision))
    except (HfHubHTTPError, LocalEntryNotFoundError, HFValidationError) as exc:
        raise ValueError(f"Could not read config.json for {model}: {exc}") from exc
    return config, config.parent.name


def inspect_model(model: str, revision: str | None) -> dict[str, Any]:
    path, resolved_revision = read_model(model, revision)
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config.json must contain a JSON object")
    architectures = config.get("architectures")
    if architectures is None:
        architectures = []
    if not isinstance(architectures, list) or not all(
        isinstance(name, str) for name in architectures
    ):
        raise ValueError("architectures must be a list of strings")

    auto_map = config.get("auto_map")
    auto_model = auto_map.get("AutoModel") if isinstance(auto_map, dict) else None
    is_d3 = isinstance(auto_model, str) and auto_model.rsplit("--", 1)[-1] == "modeling_d3.D3Model"

    return {
        "model": model,
        "resolved_revision": resolved_revision,
        "model_type": config.get("model_type"),
        "architectures": architectures,
        "id2label": config.get("id2label"),
        "problem_type": config.get("problem_type"),
        "custom_code_declared": bool(config.get("auto_map")),
        "rule_features": rule_features(config),
        **({"inference_contract": "system_one"} if is_d3 else {}),
    }


def _plan(args: argparse.Namespace) -> int:
    from .report_view import plan_view
    from .u1_bridge import (
        PresetUnavailable,
        checkout,
        make_plan,
        read_document,
        resolve_preset,
        sdk_metadata,
        write_document,
    )

    root = checkout()
    if args.config:
        raw = read_document(args.config)
    else:
        try:
            preset, raw = resolve_preset(root, args.model, args.revision)
        except PresetUnavailable as error:
            action = (
                "Specify the adapter, weights, tokenizer, preparation, scoring and environment "
                "with gt plan --config <baseline.json> (example: configs/v4/protectai.json)."
            )
            print(
                json.dumps(
                    {"status": "needs_inference_contract", "reason": str(error), "action": action}
                )
            )
            print(f"guardrail-tuner: {error}. {action}", file=sys.stderr)
            return 1
        baseline = raw["baseline"]
        print(
            f"guardrail-tuner: {preset.relative_to(root)} "
            f"revision={baseline['weights']['revision']} environment={raw['environment']}",
            file=sys.stderr,
        )

    spec = raw["baseline"]
    if not isinstance(spec, dict):
        raise ValueError("Expected a baseline object")
    source = spec["weights"]
    runtime = spec["execution"]
    if not isinstance(source, dict) or not isinstance(runtime, dict):
        raise ValueError("Expected weights and execution objects")
    model = source.get("repo", source.get("path"))
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Expected a weights repo or path")
    if runtime.get("trust_remote_code") is True or spec.get("adapter") == "nandi_generation":
        print(
            "guardrail-tuner: inference requires trust_remote_code=true; "
            "review the pinned code before execution.",
            file=sys.stderr,
        )
    try:
        metadata = (
            sdk_metadata(spec)
            if spec.get("adapter")
            in ("gliner", "laya", "gliclass", "gliner2_schema", "dual_head", "nandi_generation")
            else inspect_model(model, source.get("revision"))
        )
    except Exception as error:
        # SDK metadata and plain config.json use different Hub clients across environments.
        # Only report sanitized upstream errors; malformed local contracts are not auth failures.
        from .u1_bridge import module

        if isinstance(error.__cause__, ImportError):
            raise error.__cause__ from None
        upstream = next(
            (
                exc
                for exc in (error, error.__cause__)
                if type(exc).__module__.split(".")[0]
                in {"huggingface_hub", "requests", "httpx", "httpcore", "httpx2", "httpcore2"}
            ),
            None,
        )
        if upstream is None:
            raise
        events = module("cli_events")
        raise events.NativeFailure(
            events.error_record(upstream, code="checkpoint_access", phase="startup")
        ) from error
    result = make_plan(raw, metadata)
    if not args.config and result["status"] == "needs_inference_contract":
        print(json.dumps(plan_view(result, None)))
        print(
            "guardrail-tuner: incomplete adapter contract; use gt plan --config <baseline.json>.",
            file=sys.stderr,
        )
        return 1
    if not args.config:
        manifest = raw.get("data", {}).get("manifest_sha256", "")
        if not re.fullmatch("[0-9a-f]{64}", manifest) or manifest == "0" * 64:
            print(
                "guardrail-tuner: eval requires an indexed dataset. Set manifest_sha256 "
                "in a local config and rebuild the plan with --config.",
                file=sys.stderr,
            )
        else:
            print(
                "guardrail-tuner: environment and evaluation data have not been verified.",
                file=sys.stderr,
            )
    if args.output:
        write_document(args.output, result)
    shown = result if args.debug else plan_view(result, args.output)
    print(json.dumps(shown, indent=2, ensure_ascii=False))
    return 0


def _print_run_result(result: dict[str, Any], debug: bool) -> None:
    output = result if debug else {"outputs": result["outputs"]}
    print(json.dumps(output, indent=2, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(prog="guardrail-tuner", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("inspect", "Read model metadata"),
        ("plan", "Create a native v2 plan from a pinned HF preset or --config (checkout)"),
    ):
        subparser = commands.add_parser(command, help=help_text)
        subparser.add_argument(
            "model",
            nargs="?" if command == "plan" else None,
            help=(
                "Exact Hugging Face ID of a checked-in baseline preset"
                if command == "plan"
                else "Hugging Face model ID or local model directory"
            ),
        )
        subparser.add_argument("--revision", help="Hugging Face branch, tag or commit")
        if command == "plan":
            subparser.add_argument("--config", help="Complete U1 baseline configuration")
            subparser.add_argument("--output", help="Write an executable version 2 plan")
            subparser.add_argument(
                "--debug", action="store_true", help="Print the full executable plan JSON"
            )
    evaluation = commands.add_parser("eval", help="Measure a plan with the U1 protocol")
    evaluation.add_argument("--config", required=True)
    evaluation.add_argument("--output", required=True)
    evaluation.add_argument("--baseline-ref")
    quality_mode = evaluation.add_mutually_exclusive_group()
    quality_mode.add_argument("--quality", action="store_true", help="Also evaluate tails_v2")
    quality_mode.add_argument("--quality-only", action="store_true", help="Evaluate only tails_v2")
    evaluation.add_argument("--debug", action="store_true", help="Print the full saved report JSON")
    evaluation.add_argument(
        "--quiet", action="store_true", help="Hide progress, not warnings or errors"
    )
    offline = commands.add_parser("report", help="Rebuild a saved U1 report without model loading")
    offline.add_argument("input")
    offline.add_argument("--debug", action="store_true", help="Print the full saved report JSON")
    run = commands.add_parser("run", help="Run inference with the plan configuration")
    run.add_argument("--config", required=True)
    run.add_argument("--debug", action="store_true", help="Include inference metadata in JSON")
    run.add_argument("--text", action="append", help="Input text; repeat for multiple inputs")
    run.add_argument("--messages", help="JSON file containing one ordered conversation")
    variant_help = "Select a plan variant (default: candidate). Baseline requires a full v2 plan."
    run.add_argument(
        "--variant", choices=("baseline", "candidate"), default="candidate", help=variant_help
    )
    api = commands.add_parser(
        "serve",
        help="Serve native inference via /infer, /classify and text or chat completions",
        description="Native v2 exposes /infer, /classify, /v1/completions, "
        "/v1/chat/completions and /v1/models. Completions return native guardrail verdicts. "
        "Exported classifiers retain /infer only. "
        "Execution settings come from --config; HTTP requests cannot override them.",
    )
    api.add_argument("--config", required=True)
    api.add_argument("--port", type=int, default=8000)
    api.add_argument("--host", default="127.0.0.1", help="HTTP bind address")
    api.add_argument("--queue-size", type=int, default=8, help="Maximum waiting inference requests")
    api.add_argument("--timeout", type=float, default=30, help="HTTP request deadline in seconds")
    api.add_argument(
        "--inference-timeout",
        type=float,
        default=30,
        help="Worker deadline in seconds from dispatch; expiry stops serve",
    )
    api.add_argument(
        "--load-timeout",
        type=float,
        default=600,
        help="Model loading deadline in seconds including warmup, excluding DNS and port binding",
    )
    api.add_argument("--warmup-text", help="Run one text input before accepting requests")
    api.add_argument(
        "--variant", choices=("baseline", "candidate"), default="candidate", help=variant_help
    )
    datasets_parser = commands.add_parser(
        "datasets", help="Load and inspect quality and performance datasets"
    )
    model_parser = commands.add_parser("tune-model", help="Tune text-to-logits model forward")
    model_parser.add_argument("model")
    model_parser.add_argument("--revision")
    model_parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    model_parser.add_argument("--text-column", default="text")
    model_parser.add_argument("--quality-text-column")
    model_parser.add_argument("--performance-text-column")
    model_parser.add_argument("--max-length", type=int, default=512)
    model_parser.add_argument("--buckets", nargs="+", type=int, help="Token-length upper bounds")
    model_parser.add_argument("--batch-sizes", nargs="+", type=int, help="Batch sizes to test")
    model_parser.add_argument("--warmup", type=int, default=5)
    model_parser.add_argument("--max-logit-error", type=float, default=0.001)
    model_parser.add_argument("--output-dir", required=True)
    add_run_options(model_parser)
    generation_parser = commands.add_parser(
        "check-generation", help="Compare cached and uncached greedy generation"
    )
    generation_parser.add_argument("model")
    generation_parser.add_argument("--revision")
    generation_parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    generation_parser.add_argument("--text-column", default="text")
    generation_parser.add_argument("--max-length", type=int, default=512)
    generation_parser.add_argument("--max-new-tokens", type=int, default=8)
    generation_parser.add_argument("--max-score-error", type=float, default=0.001)
    generation_parser.add_argument("--compile", action="store_true")
    add_dataset_options(generation_parser, "quality")
    add_run_options(generation_parser)
    application_parser = commands.add_parser(
        "compare-app", help="Compare JSONL application commands"
    )
    application_parser.add_argument("--reference-command", required=True, help="JSON argv array")
    application_parser.add_argument("--candidate-command", required=True, help="JSON argv array")
    application_parser.add_argument(
        "--model", required=True, help="Model identity reported by user"
    )
    application_parser.add_argument(
        "--model-revision", required=True, help="Model revision or digest"
    )
    application_parser.add_argument("--reference-runtime", required=True)
    application_parser.add_argument("--candidate-runtime", required=True)
    application_parser.add_argument("--exact-field", action="append", default=[])
    application_parser.add_argument("--numeric-field", action="append", default=[])
    application_parser.add_argument("--warmup", type=int, default=1)
    application_parser.add_argument("--timeout", type=float, default=60)
    application_parser.add_argument(
        "--batch-tokenizer", help="Enable inputs/outputs JSONL batch protocol"
    )
    application_parser.add_argument("--batch-tokenizer-revision")
    application_parser.add_argument("--batch-text-column", default="text")
    application_parser.add_argument("--buckets", nargs="+", type=int)
    application_parser.add_argument("--batch-sizes", nargs="+", type=int)
    application_parser.add_argument(
        "--process-mode", choices=("persistent", "fresh"), default="persistent"
    )
    application_parser.add_argument("--output-dir", required=True)
    add_run_options(application_parser)
    for role in ("quality", "performance"):
        add_dataset_options(model_parser, role)
        add_dataset_options(application_parser, role)
    for name in ("benchmark", "optimize"):
        run_parser = commands.add_parser(
            name, help="Compare PyTorch and ONNX Runtime sequence classification"
        )
        run_parser.add_argument("model", help="Hugging Face model ID or local model directory")
        run_parser.add_argument("--revision", help="Hugging Face model revision")
        run_parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
        run_parser.add_argument("--ort-provider", choices=("auto", "tensorrt"), default="auto")
        run_parser.add_argument(
            "--output-mode", choices=("multiclass", "multilabel", "logits"), required=True
        )
        run_parser.add_argument("--threshold", type=float, default=0.5)
        run_parser.add_argument("--text-column", default="text")
        run_parser.add_argument("--quality-text-column")
        run_parser.add_argument("--quality-label-column")
        run_parser.add_argument("--performance-text-column")
        run_parser.add_argument("--max-length", type=int, default=512)
        run_parser.add_argument("--buckets", nargs="+", type=int)
        run_parser.add_argument("--batch-sizes", nargs="+", type=int)
        run_parser.add_argument("--warmup", type=int, default=5)
        run_parser.add_argument("--max-logit-error", type=float, default=0.001)
        if name == "optimize":
            run_parser.add_argument("--output-dir", required=True)
        for role in ("quality", "performance"):
            add_dataset_options(run_parser, role)
        add_run_options(run_parser)
    for role in ("quality", "performance"):
        add_dataset_options(datasets_parser, role)
    args = parser.parse_args()

    diagnostic_phase = "startup"
    recorder = None
    observation = None
    output_dir_was_usable = False
    native_command = args.command in ("plan", "eval", "report")
    try:
        if args.command == "plan":
            if args.config and (args.model is not None or args.revision is not None):
                parser.error("Use either MODEL [--revision REF] or --config, not both")
            if not args.config and not args.model:
                parser.error("Provide MODEL or --config")
            try:
                return _plan(args)
            except ImportError as exc:
                if not (exc.name or "").startswith("huggingface_hub"):
                    raise
                action = "Install the CLI Hub dependencies: uv sync --locked --extra hub"
                print(json.dumps({"status": "failed", "code": "hub_missing", "action": action}))
                print("guardrail-tuner: " + action, file=sys.stderr)
                return 1
        if args.command == "eval":
            from .u1_bridge import display_report, evaluate, module

            quality_configs = None
            if args.quality or args.quality_only:
                from .eval_quality import quality_plan, run_quality

                if args.quality_only and args.baseline_ref:
                    raise ValueError("--baseline-ref applies only to speed evaluation")
                quality_configs = quality_plan(args.config)
            if args.quality_only and quality_configs is not None:
                destination = Path(args.output).expanduser().resolve()
                destination.mkdir(parents=True, exist_ok=False)
                diagnostic_phase = "quality"
                run_quality(quality_configs, destination / "quality")
                print(
                    json.dumps({"quality_report": str(destination / "quality/quality_report.json")})
                )
                return 0
            with module("cli_events").Observation(quiet=args.quiet) as observation:
                result = evaluate(args.config, args.output, args.baseline_ref)
            for diagnostic in observation.diagnostics():
                print(json.dumps(diagnostic), file=sys.stderr)
            shown = result if args.debug else display_report(result, args.output)
            if quality_configs is not None and (
                result.get("complete") or result.get("status") == "partial_oom"
            ):
                quality_dir = Path(args.output).expanduser().resolve() / "quality"
                diagnostic_phase = "quality"
                run_quality(quality_configs, quality_dir)
                shown = {**shown, "quality_report": str(quality_dir / "quality_report.json")}
            print(json.dumps(shown, indent=2, ensure_ascii=False))
            return (
                0
                if (
                    result.get("complete")
                    and result.get("status") not in ("partial_oom", "rejected")
                )
                else 1
            )
        if args.command == "report":
            from .u1_bridge import display_report, offline_report

            result = offline_report(args.input)
            print(
                json.dumps(
                    result if args.debug else display_report(result, args.input),
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
        if args.command in ("run", "serve"):
            from .u1_bridge import (
                BaselineUnavailable,
                execution,
                read_document,
                run_native,
                serve_native,
            )

            document = read_document(args.config)
            execution_config = document.get("execution")
            if isinstance(execution_config, dict) and execution_config.get("version") == 1:
                raise ValueError(
                    "execution.version=1 is no longer supported. "
                    "Rebuild with gt plan MODEL --output plan.json or "
                    "gt plan --config <baseline.json> --output plan.json"
                )
            if document.get("plan_version") != 2 and not (
                isinstance(execution_config, dict) and execution_config.get("version") == 2
            ):
                raise ValueError("Expected a native v2 plan or execution.version=2")
            native_command = True
            try:
                selected = execution(document, args.variant, Path(args.config).resolve().parent)
            except BaselineUnavailable as error:
                # Exported classifiers also run from a wheel without checkout diagnostics.
                print(
                    json.dumps(
                        {
                            "status": "failed",
                            "code": "invalid_configuration",
                            "command": args.command,
                            "action": str(error),
                        }
                    )
                )
                parser.exit(1, f"guardrail-tuner: {error}\n")
            if args.command == "serve":
                if not 0 <= args.port <= 65535:
                    raise ValueError("Invalid port")
                serve_native(
                    selected,
                    args.port,
                    queue_size=args.queue_size,
                    host=args.host,
                    timeout=args.timeout,
                    inference_timeout=args.inference_timeout,
                    load_timeout=args.load_timeout,
                    warmup_text=args.warmup_text,
                )
            else:
                if args.messages and args.text:
                    raise ValueError("Use --messages or --text, not both")
                inputs = (
                    [json.loads(Path(args.messages).read_text())]
                    if args.messages
                    else args.text
                    if args.text is not None
                    else [sys.stdin.read()]
                )
                _print_run_result(run_native(selected, inputs), args.debug)
            return 0
        run_commands = (
            "benchmark",
            "optimize",
            "tune-model",
            "compare-app",
            "check-generation",
        )
        if args.command in run_commands:
            if hasattr(args, "output_dir"):
                output_dir = Path(args.output_dir).expanduser()
                output_dir_was_usable = not output_dir.exists() or (
                    output_dir.is_dir() and not any(output_dir.iterdir())
                )
            if args.manifest and Path(args.manifest).expanduser().exists():
                raise ValueError("Manifest path already exists")
            roles = (
                ("quality",) if args.command == "check-generation" else ("quality", "performance")
            )
            manifest_sources = {role: dataset_source(args, role) for role in roles}
            recorder = Recorder(args.command, args.seed, manifest_sources, manifest_options(args))
            destinations = (
                [Path(args.output_dir).expanduser()] if hasattr(args, "output_dir") else []
            )
            if args.manifest:
                destinations.append(Path(args.manifest).expanduser())
            protected = [p for p in (recorder.local_model_path, recorder.local_tokenizer_path) if p]
            if any(
                path.resolve().is_relative_to(root) for path in destinations for root in protected
            ):
                raise ValueError(
                    "Output and manifest paths must be outside local model "
                    "and tokenizer directories"
                )
            recorder.__enter__()
            if args.command == "compare-app":
                recorder.model = {
                    "source": "user_declared",
                    "id": args.model,
                    "resolved_revision": args.model_revision,
                    "verified": False,
                }
        if args.command == "check-generation":
            result = check_generation(
                args.model,
                args.revision,
                args.device,
                dataset_source(args, "quality"),
                args.text_column,
                args.max_length,
                args.max_new_tokens,
                args.max_score_error,
                args.compile,
            )
        elif args.command in ("datasets", "benchmark", "optimize", "tune-model", "compare-app"):
            sources = {role: dataset_source(args, role) for role in ("quality", "performance")}
            if args.command == "datasets":
                result = {role: load_source(source)[1] for role, source in sources.items()}
            elif args.command == "tune-model":
                result = tune_model(
                    args.model,
                    args.revision,
                    args.device,
                    sources["quality"],
                    sources["performance"],
                    args.text_column,
                    args.max_length,
                    args.warmup,
                    args.max_logit_error,
                    args.output_dir,
                    Workload(
                        tuple(args.buckets or DEFAULT_BUCKETS),
                        tuple(args.batch_sizes or DEFAULT_BATCH_SIZES),
                    ),
                    args.quality_text_column,
                    args.performance_text_column,
                )
            elif args.command == "compare-app":
                if not args.batch_tokenizer and (
                    args.buckets or args.batch_sizes or args.batch_tokenizer_revision
                ):
                    raise ValueError("--batch-tokenizer is required for JSONL buckets and batches")
                result = compare_applications(
                    args.reference_command,
                    args.candidate_command,
                    sources["quality"],
                    sources["performance"],
                    args.exact_field,
                    args.numeric_field,
                    args.warmup,
                    args.timeout,
                    args.output_dir,
                    {
                        "model": args.model,
                        "model_revision": args.model_revision,
                        "reference_runtime": args.reference_runtime,
                        "candidate_runtime": args.candidate_runtime,
                    },
                    args.process_mode,
                    Workload(
                        tuple(args.buckets or DEFAULT_BUCKETS),
                        tuple(args.batch_sizes or DEFAULT_BATCH_SIZES),
                    )
                    if args.batch_tokenizer
                    else None,
                    args.batch_tokenizer,
                    args.batch_tokenizer_revision,
                    args.batch_text_column,
                )
            else:
                import math

                if args.max_length < 1 or args.warmup < 0:
                    raise ValueError("--max-length must be positive; --warmup must be non-negative")
                if args.ort_provider == "tensorrt" and args.device != "cuda":
                    raise ValueError("TensorRT execution provider requires CUDA")
                if not math.isfinite(args.max_logit_error) or args.max_logit_error < 0:
                    raise ValueError("--max-logit-error must be finite and non-negative")
                if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1:
                    raise ValueError("--threshold must be finite and between 0 and 1")
                if args.quality_label_column and args.output_mode == "logits":
                    raise ValueError(
                        "--quality-label-column requires multiclass or multilabel output"
                    )
                runner = optimize if args.command == "optimize" else run_benchmark
                options = {
                    "label_column": args.quality_label_column,
                    "ort_provider": args.ort_provider,
                    "workload": Workload(
                        tuple(args.buckets or DEFAULT_BUCKETS),
                        tuple(args.batch_sizes or DEFAULT_BATCH_SIZES),
                    ),
                }
                if args.command == "optimize":
                    options["output_dir"] = args.output_dir
                result = runner(
                    args.model,
                    args.revision,
                    args.device,
                    sources["quality"],
                    sources["performance"],
                    args.quality_text_column or args.text_column,
                    args.performance_text_column or args.text_column,
                    args.max_length,
                    args.warmup,
                    args.max_logit_error,
                    args.output_mode,
                    args.threshold,
                    **options,
                )
        else:
            if not args.model:
                raise ValueError("Provide a model or plan --config")
            result = inspect_model(args.model, args.revision)
        if recorder is not None:
            manifest = recorder.build(result)
            if args.manifest or hasattr(args, "output_dir"):
                manifest_path = (
                    Path(args.manifest).expanduser()
                    if args.manifest
                    else Path(args.output_dir).expanduser() / "run_manifest.json"
                )
                write_manifest(manifest_path, manifest)
                result["manifest_path"] = str(manifest_path)
            else:
                result["run_manifest"] = manifest
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, KeyboardInterrupt) as exc:
        if isinstance(exc, ServeError):
            parser.exit(1, f"guardrail-tuner: {exc}\n")
        if native_command:
            from .u1_bridge import module

            try:
                events = module("cli_events")
                diagnostic = (
                    observation.errors[0]
                    if observation and observation.errors
                    else events.error_record(exc, phase=diagnostic_phase)
                )
                path = events.persist(diagnostic)
            except (OSError, ValueError, ImportError):
                diagnostic = {
                    "error_type": "CheckoutRequired",
                    "code": "checkout_required",
                    "phase": "startup",
                    "action": "Run from the repository checkout.",
                }
                path = None
            action = diagnostic["action"]
            print(
                json.dumps(
                    {
                        "status": "failed",
                        **{k: diagnostic[k] for k in ("error_type", "code", "phase")},
                        "command": args.command,
                        "action": action,
                        "diagnostic_path": path,
                    }
                ),
                file=sys.stdout,
            )
            parser.exit(
                1,
                "guardrail-tuner: " + action + "\n",
            )
        if isinstance(exc, (RuntimeError, KeyboardInterrupt)):
            raise
        if recorder is not None and recorder.token is not None:
            try:
                failed_path = (
                    Path(args.manifest).expanduser()
                    if args.manifest
                    else Path(args.output_dir).expanduser() / "run_manifest.json"
                    if hasattr(args, "output_dir") and output_dir_was_usable
                    else None
                )
                if (
                    failed_path is not None
                    and failed_path.parent.is_dir()
                    and not failed_path.exists()
                ):
                    failed_manifest = recorder.build({"status": "failed"})
                    failed_manifest["error_type"] = type(exc).__name__
                    write_manifest(failed_path, failed_manifest)
            except (OSError, ValueError):
                pass
        parser.exit(1, f"guardrail-tuner: {exc}\n")
    finally:
        if recorder is not None and recorder.token is not None:
            recorder.__exit__(None, None, None)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.command == "optimize" and result["status"] != "selected":
        return 1
    if args.command == "benchmark" and not result["quality"]["passed"]:
        return 1
    if args.command == "compare-app" and not result["quality"]["passed"]:
        return 1
    if args.command == "check-generation" and (
        not result["cache"]["passed"] or (args.compile and not result["candidate"]["passed"])
    ):
        return 1
    return 0


def add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest", help="Write run manifest to this new file")


def manifest_options(args: argparse.Namespace) -> dict[str, Any]:
    """Allowlist configuration; never serialize raw command lines or environment variables."""
    keys = (
        "model",
        "revision",
        "model_revision",
        "device",
        "text_column",
        "quality_text_column",
        "performance_text_column",
        "quality_label_column",
        "batch_text_column",
        "batch_tokenizer",
        "batch_tokenizer_revision",
        "buckets",
        "batch_sizes",
        "max_length",
        "max_new_tokens",
        "warmup",
        "timeout",
        "threshold",
        "max_logit_error",
        "max_score_error",
        "output_mode",
        "ort_provider",
        "process_mode",
        "task",
        "compile",
        "exact_field",
        "numeric_field",
        "reference_runtime",
        "candidate_runtime",
    )
    options = {key: getattr(args, key) for key in keys if hasattr(args, key)}
    if args.command in ("benchmark", "optimize", "tune-model") or (
        args.command == "compare-app" and args.batch_tokenizer
    ):
        options["buckets"] = list(args.buckets or DEFAULT_BUCKETS)
        options["batch_sizes"] = list(args.batch_sizes or DEFAULT_BATCH_SIZES)
    if args.command in ("benchmark", "optimize", "tune-model"):
        options["quality_text_column"] = args.quality_text_column or args.text_column
        options["performance_text_column"] = args.performance_text_column or args.text_column
    for name in ("reference_command", "candidate_command"):
        if hasattr(args, name):
            options[f"{name}_sha256"] = hashlib.sha256(getattr(args, name).encode()).hexdigest()
    return options


def add_dataset_options(parser: argparse.ArgumentParser, role: str) -> None:
    group = parser.add_mutually_exclusive_group(required=role != "performance")
    group.add_argument(f"--{role}-hf", help="Hugging Face dataset ID")
    group.add_argument(f"--{role}-file", help="Local JSON, JSONL, CSV or Parquet file")
    if role == "performance":
        group.add_argument(
            "--performance-preset",
            choices=(SPEED_PRESET,),
            help="Built-in speed corpus (default: role-v4)",
        )
    parser.add_argument(f"--{role}-split", help="Hugging Face split (default: train)")
    parser.add_argument(f"--{role}-revision", help="Hugging Face revision")
    parser.add_argument(f"--{role}-config", help="Hugging Face dataset configuration")


def dataset_source(args: argparse.Namespace, role: str) -> DatasetSource:
    hub_id = getattr(args, f"{role}_hf")
    file_path = getattr(args, f"{role}_file")
    split = getattr(args, f"{role}_split")
    revision = getattr(args, f"{role}_revision")
    config = getattr(args, f"{role}_config")
    if role == "performance" and not hub_id and not file_path:
        if any(value is not None for value in (split, revision, config)):
            raise ValueError("Dataset split, revision and config apply only to --performance-hf")
        return DatasetSource(
            kind="preset", path=getattr(args, "performance_preset") or SPEED_PRESET
        )
    if file_path and any(value is not None for value in (split, revision, config)):
        raise ValueError(
            f"--{role}-split, --{role}-revision and --{role}-config apply only to --{role}-hf"
        )
    return DatasetSource(
        kind="hub" if hub_id else "file",
        path=hub_id or file_path,
        split=split,
        revision=revision,
        config=config,
    )


if __name__ == "__main__":
    raise SystemExit(main())
