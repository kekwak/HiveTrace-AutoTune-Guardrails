"""Plan optimizations, evaluate their effect, and run guardrail models."""

import argparse
import json
import re
import shlex
import sys
import zlib
from importlib import import_module
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from . import progress
from .model_env import EnvironmentError as ModelEnvironmentError
from .model_env import resolve_environment
from .resources import UsageError, module
from .resources import root as runtime_root
from .rules import rule_features
from .serving import ServeError
from .standard_data import StandardDataError


def _launch_info(
    args: argparse.Namespace, result: dict[str, Any], *, interrupted: bool = False
) -> dict[str, Any]:
    from .u1_bridge import execution, read_document

    output = Path(args.output).expanduser().resolve()
    path = output / ".private/evaluated_plan.json"
    candidate = result.get("candidate", {})
    accepted = (
        result.get("complete") is True
        and not result.get("onnx")
        and result.get("status") in {"reference_pass", "confirm_pass"}
        and candidate.get("optimization_status") == "applied"
        and result.get("verdict_status") in {"unchanged", "within_tolerance"}
    )
    side = "candidate" if accepted else "baseline"
    try:
        if args.baseline_ref and not accepted:
            # The outer worker may be interrupted before it records the stage.
            # Only the candidate worker checks the reference against the actual GPU.
            evidence = candidate.get("reference_compatibility")
            if evidence is None:
                evidence = read_document(output / "candidate/status.json").get(
                    "reference_compatibility"
                )
            if not isinstance(evidence, dict) or evidence.get("status") != "compatible":
                return {}
        if not path.is_file():
            return {}
        if interrupted:
            # Only completed measurements can justify recovery of the private snapshot.
            if not args.baseline_ref and not any(
                stage["name"] == "baseline"
                and stage["status"] in {"baseline_complete", "baseline_partial_oom"}
                for stage in read_document(output / "status.json")["stages"]
            ):
                return {}
        elif (
            not accepted
            and not args.baseline_ref
            and result.get("baseline", {}).get("status")
            not in {"baseline_complete", "baseline_partial_oom"}
        ):
            return {}
        document = read_document(path)
        execution(document, side)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {}
    return {
        "plan_file": str(path),
        "launch": {
            "variant": side,
            **({"provenance": "provenance_unverified"} if result.get("onnx") else {}),
            "reason": result.get("status", "evaluation_interrupted"),
            "command": shlex.join(["gt", "serve", "--config", str(path), "--variant", side]),
        },
    }


def _setup_hint(args: argparse.Namespace) -> str | None:
    # Never echo prompts or replace a supplied input with a blocking stdin read.
    if args.command == "run" or (args.command == "serve" and args.warmup_text is not None):
        return None
    options = ["gt", args.command, "--config", str(Path(args.config).expanduser().resolve())]
    if args.command == "eval":
        options += ["--output", str(Path(args.output).expanduser().resolve())]
        if args.baseline_ref:
            options += ["--baseline-ref", str(Path(args.baseline_ref).expanduser().resolve())]
        for flag in ("quality", "quality_only", "debug"):
            if getattr(args, flag):
                options.append("--" + flag.replace("_", "-"))
    elif args.command == "serve":
        if args.variant:
            options += ["--variant", args.variant]
        for flag in ("host", "port", "queue_size", "timeout", "inference_timeout", "load_timeout"):
            options += ["--" + flag.replace("_", "-"), str(getattr(args, flag))]
    else:
        return None
    if args.quiet:
        options.append("--quiet")
    if args.stall_timeout is not None:
        options += ["--stall-timeout", str(args.stall_timeout)]
    return shlex.join([*options, "--setup-env"])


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
        raise ValueError("Reinstall guardrail-tuner with its Hub dependencies") from exc

    try:
        config = Path(hf_hub_download(model, "config.json", revision=revision))
    except (HfHubHTTPError, LocalEntryNotFoundError, HFValidationError) as exc:
        raise ValueError(
            "Could not read config.json; verify repository, revision and access"
        ) from exc
    return config, config.parent.name


def inspect_model(model: str, revision: str | None) -> dict[str, Any]:
    path, resolved_revision = read_model(model, revision)
    return _inspect_config(path, model, resolved_revision)


def _inspect_config(path: Path, model: str, resolved_revision: str | None) -> dict[str, Any]:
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
        make_onnx_plan,
        make_plan,
        read_document,
        require_full_run,
        resolve_preset,
        sdk_metadata,
        write_document,
    )

    root = runtime_root()
    if args.config:
        raw = read_document(args.config)
    else:
        try:
            preset, raw = resolve_preset(root, args.model, args.revision)
        except PresetUnavailable as error:
            action = (
                "Specify the adapter, weights, tokenizer, preparation and scoring "
                "with gt plan --config <baseline.json>."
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

    require_full_run(raw)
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
        if args.onnx is not None:
            result = make_onnx_plan(raw, args.onnx)
        elif isinstance(spec.get("adapter"), dict):
            # An external adapter owns its artifact format, not necessarily HF.
            metadata: dict[str, Any] = {"rule_features": {}}
        elif spec.get("adapter") in (
            "gliner",
            "laya",
            "gliclass",
            "gliner2_schema",
            "dual_head",
            "nandi_generation",
        ):
            metadata = sdk_metadata(spec)
        elif "subfolder" in source:
            folder = module("v4_preparation").source_path(source, ["config.json"])
            metadata = _inspect_config(folder / "config.json", model, source["revision"])
        else:
            metadata = inspect_model(model, source.get("revision"))
    except Exception as error:
        # SDK metadata and plain config.json use different Hub clients across environments.
        # Only report sanitized upstream errors; malformed local contracts are not auth failures.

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
    if args.onnx is None:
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
        ("plan", "Create a native v2 plan from a pinned HF preset or --config"),
    ):
        subparser = commands.add_parser(command, help=help_text)
        subparser.add_argument(
            "model",
            nargs="?" if command == "plan" else None,
            help=(
                "Exact Hugging Face ID of a packaged baseline preset"
                if command == "plan"
                else "Hugging Face model ID or local model directory"
            ),
        )
        subparser.add_argument("--revision", help="Hugging Face branch, tag or commit")
        if command == "plan":
            subparser.add_argument(
                "--config", help="Schema 4 baseline; speed data optional for plan, run and serve"
            )
            subparser.add_argument(
                "--onnx",
                metavar="MODEL.onnx",
                help="Compare a trusted local ONNX graph with --config instead of tuning rules",
            )
            subparser.add_argument("--output", help="Write an executable version 2 plan")
            subparser.add_argument(
                "--debug", action="store_true", help="Print the full executable plan JSON"
            )
    evaluation = commands.add_parser("eval", help="Measure a plan with the U1 protocol")
    evaluation.add_argument(
        "--config", required=True, help="Saved v2 plan; indexed data required unless --quality-only"
    )
    evaluation.add_argument("--output", required=True)
    evaluation.add_argument("--baseline-ref")
    quality_mode = evaluation.add_mutually_exclusive_group()
    quality_mode.add_argument("--quality", action="store_true", help="Also evaluate tails_v2")
    quality_mode.add_argument("--quality-only", action="store_true", help="Evaluate only tails_v2")
    evaluation.add_argument("--debug", action="store_true", help="Print the full saved report JSON")
    offline = commands.add_parser("report", help="Rebuild a saved U1 report without model loading")
    offline.add_argument("input")
    offline.add_argument("--debug", action="store_true", help="Print the full saved report JSON")
    run = commands.add_parser("run", help="Run inference with the plan configuration")
    run.add_argument("--config", required=True)
    run.add_argument("--debug", action="store_true", help="Include inference metadata in JSON")
    run.add_argument("--text", action="append", help="Input text; repeat for multiple inputs")
    run.add_argument("--messages", help="JSON file containing one ordered conversation")
    variant_help = "Required for plans. A saved standalone execution has no separate baseline."
    run.add_argument("--variant", choices=("baseline", "candidate"), help=variant_help)
    api = commands.add_parser(
        "serve",
        help="Serve native inference via /infer, /classify and text or chat completions",
        description="Native v2 exposes /infer, /classify, /v1/completions, "
        "/v1/chat/completions and /v1/models. Completions return native guardrail verdicts. "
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
    api.add_argument("--variant", choices=("baseline", "candidate"), help=variant_help)
    for command_parser in (evaluation, run, api):
        command_parser.add_argument(
            "--stall-timeout",
            type=progress.seconds,
            metavar="SECONDS",
            help="Stop active work after this many seconds without progress (default: warn only)",
        )
        command_parser.add_argument(
            "--quiet", action="store_true", help="Hide progress, not warnings or errors"
        )
        command_parser.add_argument(
            "--setup-env",
            action="store_true",
            help="Resolve package changes and create a missing isolated model environment",
        )
    args = parser.parse_args()
    if args.command in ("eval", "run", "serve"):
        with progress.session(args.stall_timeout, args.quiet):
            return _dispatch(parser, args)
    return _dispatch(parser, args)


def _dispatch(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    diagnostic_phase = "startup"
    observation = None
    fresh_output = False
    speed_result = None
    speed_shown = None
    native_command = args.command in ("plan", "eval", "report")
    try:
        if args.command == "plan":
            if args.onnx is not None and not args.config:
                parser.error("--onnx requires --config with a native baseline")
            if args.config and (args.model is not None or args.revision is not None):
                parser.error("Use either MODEL [--revision REF] or --config, not both")
            if not args.config and not args.model:
                parser.error("Provide MODEL or --config")
            try:
                return _plan(args)
            except ImportError as exc:
                if not (exc.name or "").startswith("huggingface_hub"):
                    raise
                action = "Reinstall guardrail-tuner with its Hub dependencies"
                print(json.dumps({"status": "failed", "code": "hub_missing", "action": action}))
                print("guardrail-tuner: " + action, file=sys.stderr)
                return 1
        if args.command == "eval":
            from .u1_bridge import display_report, evaluate, evaluation_destination, read_document

            quality_configs = None
            plan = args.config
            if args.quality or args.quality_only:
                from .eval_quality import quality_plan, run_quality

                if args.quality_only and args.baseline_ref:
                    raise UsageError("--baseline-ref applies only to speed evaluation")
                destination = evaluation_destination(args.output, quality_only=args.quality_only)
                from .u1_bridge import speed_plan

                with progress.interruptible():
                    plan = read_document(args.config)
                    if not args.quality_only:
                        speed_plan(plan)
                quality_configs = (
                    quality_plan(plan, setup=True) if args.setup_env else quality_plan(plan)
                )
            if args.quality_only and quality_configs is not None:
                destination.mkdir(parents=True, exist_ok=False)
                diagnostic_phase = "quality"
                run_quality(quality_configs, destination / "quality")
                print(
                    json.dumps({"quality_report": str(destination / "quality/quality_report.json")})
                )
                return 0
            # A timeout during validation must never recover another run's evidence.
            fresh_output = not Path(args.output).expanduser().resolve().exists()
            with module("cli_events").Observation(
                quiet=args.quiet,
                on_stage=progress.evaluation_event,
                on_warning=progress.diagnostic,
                stall_timeout=args.stall_timeout,
            ) as observation:
                result = (
                    evaluate(plan, args.output, args.baseline_ref, setup=True)
                    if args.setup_env
                    else evaluate(plan, args.output, args.baseline_ref)
                )
            for diagnostic in observation.diagnostics():
                progress.diagnostic(json.dumps(diagnostic))
            progress.stage("report")
            with progress.interruptible():
                shown = result if args.debug else display_report(result, args.output)
            speed_result = result
            speed_shown = shown
            if quality_configs is not None and (
                result.get("complete") or result.get("status") == "partial_oom"
            ):
                quality_dir = Path(args.output).expanduser().resolve() / "quality"
                diagnostic_phase = "quality"
                run_quality(quality_configs, quality_dir)
                shown = {**shown, "quality_report": str(quality_dir / "quality_report.json")}
            if not args.debug:
                shown.update(_launch_info(args, result))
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

            try:
                result = offline_report(args.input)
                shown = result if args.debug else display_report(result, args.input)
            except (ValueError, KeyError, TypeError, BadZipFile, zlib.error, EOFError) as error:
                events = module("cli_events")
                raise events.NativeFailure(
                    events.error_record(error, phase="report", code="invalid_archive")
                ) from error
            print(json.dumps(shown, indent=2, ensure_ascii=False))
            return 0
        if args.command in ("run", "serve"):
            from .u1_bridge import (
                BaselineUnavailable,
                execution,
                read_document,
                run_native,
                serve_native,
            )

            with progress.interruptible():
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
            if args.command == "run" and args.messages is not None:
                if args.text is not None:
                    raise UsageError("Use --messages or --text, not both")
                if not args.messages.strip():
                    raise UsageError("--messages requires a non-empty JSON file path")
            if "plan_version" in document and args.variant is None:
                parser.error("Select --variant baseline or --variant candidate for a plan")
            try:
                with progress.interruptible():
                    selected = execution(document, args.variant or "candidate")
            except BaselineUnavailable as error:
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
                try:
                    import_module("fastapi")
                    import_module("uvicorn")
                except ImportError as exc:
                    raise UsageError("HTTP serving requires guardrail-tuner[serve]") from exc
            selected = resolve_environment(selected, setup=args.setup_env)
            progress.check_stall()
            if args.command == "serve":
                progress.idle()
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
                if args.messages is not None:
                    with progress.interruptible():
                        inputs = [json.loads(Path(args.messages).read_text())]
                elif args.text is not None:
                    inputs = args.text
                else:
                    progress.idle()
                    progress.notice("Waiting for input on stdin (finish with EOF)")
                    inputs = [sys.stdin.read()]
                _print_run_result(run_native(selected, inputs), args.debug)
            return 0
        print(json.dumps(inspect_model(args.model, args.revision), indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, KeyboardInterrupt) as exc:
        if isinstance(exc, ServeError):
            parser.exit(1, None if exc.reported else f"guardrail-tuner: {exc}\n")
        if native_command or isinstance(exc, progress.StallTimeout):
            try:
                events = module("cli_events")
                diagnostic = (
                    observation.errors[0]
                    if observation
                    and observation.errors
                    and diagnostic_phase != "quality"
                    and not isinstance(exc, progress.StallTimeout)
                    else events.error_record(exc, phase=diagnostic_phase)
                )
                if isinstance(exc, progress.StallTimeout):
                    # Keep the worker's structured cell fields, not the rendered log label.
                    diagnostic = events.sanitize(
                        {
                            **exc.event,
                            **diagnostic,
                            "phase": exc.event["phase"],
                            "elapsed_seconds": exc.elapsed,
                            "stall_timeout_seconds": exc.limit,
                        }
                    )
                path = events.persist(diagnostic, progress.diagnostic)
            except (OSError, ValueError, ImportError):
                diagnostic = {
                    "error_type": "RuntimeError",
                    "code": "runtime_failure",
                    "phase": "startup",
                    "action": "Check the guardrail-tuner installation.",
                }
                path = None
            action = diagnostic["action"]
            hint = {}
            if diagnostic_phase == "quality" and speed_result is not None:
                hint = {
                    "speed": {
                        **(speed_shown or {}),
                        "status": speed_result.get("status", "unknown"),
                        "complete": speed_result.get("complete", False),
                        "report_file": str(
                            Path(args.output).expanduser().resolve() / "report.json"
                        ),
                    },
                    "quality": {"status": "failed", "code": diagnostic["code"]},
                    **_launch_info(args, speed_result),
                }
            if (
                args.command == "eval"
                and diagnostic_phase != "quality"
                and observation
                and fresh_output
                and diagnostic["code"] in ("timeout", "stall_timeout", "worker_exit", "interrupted")
            ):
                hint = _launch_info(args, {}, interrupted=True)
            if isinstance(exc, progress.StallTimeout):
                action = str(exc)
                hint.update(elapsed_seconds=exc.elapsed, stall_timeout_seconds=exc.limit)
            elif isinstance(exc, ModelEnvironmentError):
                action = exc.action
                diagnostic["code"] = exc.code
                if exc.can_setup and not args.setup_env:
                    try:
                        setup_command = _setup_hint(args)
                    except (OSError, RuntimeError, ValueError):
                        pass  # A path in the optional hint may not resolve.
                    else:
                        if setup_command:
                            hint["setup_command"] = setup_command
                        else:
                            action = (
                                "Repeat the original command with --setup-env and the same input."
                            )
            elif isinstance(exc, StandardDataError):
                diagnostic["code"] = "standard_data_unavailable"
                action = {
                    "preload_local_release": (
                        "Preload the pinned snapshot or supply prepared local data."
                    ),
                    "supply_verified_snapshot": (
                        "No verified standard snapshot yet; use gt plan --config with indexed data."
                    ),
                    "check_access": "Verify access to the pinned Hugging Face dataset.",
                }.get(exc.action, "Verify the prepared dataset and checksums.")
            elif isinstance(exc, UsageError):
                action = str(exc)
            print(
                json.dumps(
                    {
                        "status": "failed",
                        **{k: diagnostic[k] for k in ("error_type", "code", "phase")},
                        **(
                            {"precision_error_type": "PrecisionError"}
                            if diagnostic.get("precision_error_type") == "PrecisionError"
                            else {}
                        ),
                        **(
                            {"returncode": diagnostic["returncode"]}
                            if type(diagnostic.get("returncode")) is int
                            else {}
                        ),
                        "command": args.command,
                        "action": action,
                        "diagnostic_path": path,
                        **hint,
                    }
                ),
                file=sys.stdout,
            )
            progress.diagnostic("guardrail-tuner: " + action)
            parser.exit(1)
        if isinstance(exc, (RuntimeError, KeyboardInterrupt)):
            raise
        parser.exit(1, f"guardrail-tuner: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
