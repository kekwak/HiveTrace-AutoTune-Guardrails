"""Explicit v4 contracts; no checkpoint-name inference or legacy dispatch."""
from copy import deepcopy
from pathlib import Path
import re

from .core import digest, read, sha

SCHEMA_VERSION = 4
RESULT_VERSION = 6
ACCEPTANCE_VERSION = 2
ACCEPTANCE_VERSIONS = (1, ACCEPTANCE_VERSION)
LEGACY_PROTOCOL_VERSION = "u1-static-batch-v4"
PROTOCOL_VERSION = "u1-static-batch-v4-reuse-v1"
MONITOR_VERSION = "nvidia-smi-stream-100ms-v2"
PROFILE_TRACES = ("short.trace.json.gz", "long.trace.json.gz")
ONNX_PLACEMENT_FORMAT = "sha256-v1"
QUALITY_EXCLUSIONS = frozenset({"target_mismatch", "over_limit", "not_applicable", "error"})
CACHE_POLICY = {"runtime": "retain_within_worker", "request_state": "independent",
                "disk_compiler": "worker_private", "filesystem": "uncontrolled",
                "empty_cache_between_stages": False}


def supported_acceptance(version):
    return type(version) is int and version in ACCEPTANCE_VERSIONS


def supported_policy(value):
    version = value.get("result_version")
    if type(version) is not int:
        return False
    if version in (4, 5):
        return "acceptance_version" not in value
    return version == RESULT_VERSION and supported_acceptance(value.get("acceptance_version"))


def supported_result(value):
    if value.get("schema_version", 4) != 4 or not supported_policy(value):
        return False
    protocol = LEGACY_PROTOCOL_VERSION if value["result_version"] == 4 else PROTOCOL_VERSION
    return value.get("protocol_version") == protocol


class ConfigurationError(ValueError):
    pass


def positive(value):
    return type(value) is int and value > 0


def sizes(value):
    if not isinstance(value, list) or not value or not all(positive(v) for v in value) or len(set(value)) != len(value):
        raise ConfigurationError("Batch sizes must be unique positive integers")
    return list(value)


def source(value, *, template=False):
    if template and value is None:
        return
    if not isinstance(value, dict):
        raise ConfigurationError("Explicit source required")
    if template and set(value) == {"text"} and isinstance(value["text"], str):
        return
    if "repo" in value:
        allowed = {"repo", "revision", "subfolder", "file", "files"}
        if set(value) - allowed or "path" in value or not isinstance(value["repo"], str):
            raise ConfigurationError("Invalid HF source")
        if not re.fullmatch(r"[0-9a-f]{40}", value.get("revision", "")):
            raise ConfigurationError("HF sources require a full pinned commit")
    elif "path" in value:
        if set(value) - {"path", "inventory", "sha256", "file"}:
            raise ConfigurationError("Unknown local source setting")
        if not value.get("inventory") and not value.get("sha256"):
            raise ConfigurationError("Local sources require an inventory or SHA256")
    else:
        raise ConfigurationError("Missing source location")
    if template and not value.get("file"):
        raise ConfigurationError("Template source requires a file")


def local_path_fields(spec):
    """Yield declared local locations, not inventory names or adapter settings."""
    adapter = spec.get("adapter")
    if isinstance(adapter, dict):
        yield adapter, "module"
    values = [spec.get(k) for k in ("weights", "tokenizer", "template")]
    values.extend(value for key, value in spec.get("sdk_assets", {}).items()
                  if not (adapter == "d3_decision" and key == "manifest"))
    for value in values:
        if isinstance(value, dict) and "path" in value:
            yield value, "path"


def resolve_local_spec(spec, root, *, private_paths=None):
    """Resolve a loading-only copy; declared identities keep their original paths."""
    result = deepcopy(spec)
    root = Path(root)
    for value, key in local_path_fields(result):
        path = value[key]
        if not isinstance(path, str) or not path.strip():
            raise ConfigurationError("Expected local source path")
        expanded = Path(path).expanduser()
        value[key] = path if expanded.is_absolute() and not path.startswith("~") else str((root / expanded).resolve())
        if private_paths is not None:
            location = Path(value[key])
            canonical = location.resolve()
            if location.parent != location:
                private_paths.add(value[key])
            # Loaders canonicalize absolute aliases too, without changing the
            # declared identity. Protect both spellings and exposed parents.
            for candidate in (location, canonical):
                if candidate.parent != candidate:
                    private_paths.add(str(candidate))
                if ((not Path(path).is_absolute() or canonical != location)
                        and candidate.parent != candidate.parent.parent):
                    private_paths.add(str(candidate.parent))
            if not expanded.is_absolute():
                for candidate in (root, root.resolve()):
                    if candidate != candidate.parent:
                        private_paths.add(str(candidate))
    return result


def variant(spec):
    required = {"adapter", "weights", "tokenizer", "template", "preparation", "scoring", "execution"}
    if not isinstance(spec, dict) or not required <= spec.keys() or set(spec) - required - {"sdk_assets", "quantization"}:
        raise ConfigurationError("Every variant must be complete; candidate inheritance is not supported")
    adapter = spec["adapter"]
    if isinstance(adapter, dict):
        if set(adapter) != {"module", "source_sha256", "dependencies"}:
            raise ConfigurationError("External adapter requires module, hash and dependencies")
        if not re.fullmatch(r"[0-9a-f]{64}", adapter["source_sha256"]):
            raise ConfigurationError("Invalid adapter hash")
    elif adapter not in {"halo", "gliner", "koala", "llama", "laya", "hive", "open", "shield",
                         "hf_sequence_classification", "d3_decision", "gliclass",
                         "gliner2_schema", "dual_head", "nandi_generation"}:
        raise ConfigurationError("Unknown explicit adapter")
    source(spec["weights"])
    source(spec["tokenizer"])
    source(spec["template"], template=True)
    for key, asset in spec.get("sdk_assets", {}).items():
        if adapter == 'd3_decision' and key == 'manifest':
            continue  # The family validates this explicit filename -> SHA256 inventory.
        source(asset)
    if not positive(spec["preparation"].get("limit")):
        raise ConfigurationError("Explicit positive input limit required")
    execution = spec["execution"]
    if "onnx_artifact" in execution:
        from .onnx_artifact import check_separation, validate_manifest
        if (adapter not in ("gliner", "hf_sequence_classification")
                or execution.get("runtime") != "ort" or execution.get("rules")
                or execution.get("dtype") != "float32"):
            raise ConfigurationError("An external graph requires a supported FP32 ORT adapter without rules")
        validate_manifest(execution["onnx_artifact"])
        check_separation(execution["onnx_artifact"], spec)
    if execution.get("runtime") not in {"eager", "compile", "ort"}:
        raise ConfigurationError("Explicit runtime required")
    if execution.get("dtype") not in {"float16", "float32", "bfloat16", "native_sdk"}:
        raise ConfigurationError("Explicit precision required")
    return spec


def preparation_identity(spec):
    keys = ("adapter", "tokenizer", "sdk_assets", "template", "preparation")
    return digest({k: spec[k] for k in keys if k in spec})


def declared_inputs(spec):
    # Different adapters can implement the same input contract. Actual IDs/masks
    # are checked against the baseline index before any comparison is timed.
    return {k: spec[k] for k in ("tokenizer", "sdk_assets", "template", "preparation") if k in spec}


def variant_identity(spec):
    return digest(spec)


def validate_rule_comparison(spec, comparison):
    if comparison not in {"engineering", "parameter", "quantization"}:
        raise ConfigurationError("Unknown comparison class")
    if comparison != "parameter" and "c9" in spec["execution"].get("rules", []):
        raise ConfigurationError("C9 requires comparison=parameter")


def normalize_environment(cfg):
    """Resolve only the *declaration*. Never access an installer while planning."""
    value = cfg.get("environment", {})
    if isinstance(value, str) and value.strip():
        return
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.utils import canonicalize_name
    from .environment import RTX_PROFILES
    from .env_lock import immutable
    if not isinstance(value, dict) or value.keys() - {"profile", "packages"}:
        raise ConfigurationError("Expected environment path or profile/packages")
    profile, packages = value.get("profile", "team-rtx"), value.get("packages", {})
    if not isinstance(profile, str) or profile not in RTX_PROFILES or not isinstance(packages, dict):
        raise ConfigurationError("Invalid environment profile or packages")
    if packages and "environment_lock" in cfg:
        raise ConfigurationError("Choose package changes or an explicit environment_lock")
    normalized = {}
    for name, constraint in packages.items():
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9]+(?:[-_.]+[a-zA-Z0-9]+)*", name):
            raise ConfigurationError("Expected package name")
        key = canonicalize_name(name)
        if immutable(key) or key in normalized or not isinstance(constraint, str):
            raise ConfigurationError("Protected, duplicate or invalid package")
        try:
            spec = str(SpecifierSet(constraint))
        except InvalidSpecifier:
            raise ConfigurationError("Expected a package version constraint") from None
        if not spec or "===" in spec:
            raise ConfigurationError("Expected a nonempty package version constraint")
        normalized[key] = spec
    cfg["environment"] = {"profile": profile, **({"packages": normalized} if normalized else {})}


def validate_config(raw, *, require_data=True):
    cfg = deepcopy(read(raw) if isinstance(raw, (str, Path)) else raw)
    allowed = {"schema_version", "baseline", "candidate", "buckets", "batch_sizes_by_bucket", "quality_batch_sizes",
               "mode", "pilot", "profile_trace", "comparison", "seed", "timeout_seconds", "environment", "data",
               "quality_data", "label_mapping", "baseline_ref", "monitor_validation", "environment_lock"}
    if not isinstance(cfg, dict) or cfg.get("schema_version") != 4:
        raise ConfigurationError("Unsupported schema; v4 requires explicit migration")
    if set(cfg) - allowed:
        raise ConfigurationError("Unknown configuration fields")
    from .v4_privacy import validate_public_metadata
    if not require_data:
        normalize_environment(cfg)
    validate_public_metadata(cfg)
    if "environment_lock" in cfg:
        lock = cfg["environment_lock"]
        if (not isinstance(lock, dict) or set(lock) != {"path", "sha256"}
                or not isinstance(lock["path"], str) or not lock["path"].strip()
                or not isinstance(lock["sha256"], str) or not re.fullmatch("[a-f0-9]{64}", lock["sha256"])):
            raise ConfigurationError("Expected environment_lock with path and sha256")
    variant(cfg.get("baseline"))
    if "onnx_artifact" in cfg["baseline"]["execution"]:
        raise ConfigurationError("An external ONNX graph must be the candidate")
    if cfg.get("candidate") is not None:
        variant(cfg["candidate"])
    else:
        cfg.pop("candidate", None)
    from .v4_preparation import validate_settings
    from .team_rules import split_rules
    for name in ("baseline", "candidate"):
        if name in cfg:
            native, rules = split_rules(cfg[name])
            cfg[name] = validate_settings(native)
            if rules:
                cfg[name]['execution']['rules'] = rules
    defaults = {"mode": "search" if "candidate" in cfg else "baseline", "pilot": False,
                "profile_trace": False, "comparison": "engineering", "seed": 17,
                "timeout_seconds": 36000, "quality_batch_sizes": [1]}
    cfg = {**defaults, **cfg}
    if cfg["mode"] not in {"baseline", "search", "confirm", "smoke", "quality"}:
        raise ConfigurationError("Unknown mode")
    if cfg["pilot"] and cfg["mode"] in {"smoke", "quality"}:
        raise ConfigurationError("Pilot applies only to baseline/search/confirm")
    if type(cfg["seed"]) is not int or not positive(cfg["timeout_seconds"]) or cfg["timeout_seconds"] > 36000:
        raise ConfigurationError("Invalid seed or timeout")
    if any(type(cfg[k]) is not bool for k in ("pilot", "profile_trace")):
        raise ConfigurationError("Boolean flags required")
    for side in ("baseline", "candidate"):
        if side in cfg:
            validate_rule_comparison(cfg[side], cfg["comparison"])
    if cfg["mode"] == "baseline" and "candidate" in cfg:
        raise ConfigurationError("Baseline mode cannot contain a candidate")
    if cfg["mode"] in {"search", "confirm"} and "candidate" not in cfg:
        raise ConfigurationError("Comparison requires a complete candidate")
    if cfg.get("baseline_ref") and cfg["mode"] != "search":
        raise ConfigurationError("baseline-ref is only supported in search")
    if cfg["mode"] == "search" and not cfg.get("baseline_ref"):
        raise ConfigurationError("Search requires baseline-ref; baseline will not be rerun")
    if cfg["mode"] == "quality" and not cfg.get("quality_data"):
        raise ConfigurationError("Quality requires labeled data")
    if require_data and cfg["mode"] != "quality" and not cfg.get("data"):
        raise ConfigurationError("Speed mode requires data")
    cfg["quality_batch_sizes"] = sizes(cfg["quality_batch_sizes"])
    if not require_data and "buckets" not in cfg and "data" not in cfg:
        from .rule_capabilities import inference_buckets
        cfg["buckets"] = inference_buckets(cfg["baseline"])
    bounds = cfg.get("buckets", {})
    if cfg["mode"] != "quality" and not bounds:
        raise ConfigurationError("Explicit required buckets missing")
    for name, bound in bounds.items():
        if not isinstance(name, str) or set(bound) != {"min", "max"} or not positive(bound["min"]) or not positive(bound["max"]) or bound["min"] > bound["max"]:
            raise ConfigurationError("Invalid bucket bounds")
        if bound["max"] > cfg["baseline"]["preparation"]["limit"]:
            raise ConfigurationError("Bucket exceeds input contract")
    grid = cfg.get("batch_sizes_by_bucket", {b: [1] for b in bounds})
    if set(grid) != set(bounds):
        raise ConfigurationError("Batch grid must cover exactly the configured buckets")
    cfg["batch_sizes_by_bucket"] = {b: sizes(v) for b, v in grid.items()}
    if "candidate" in cfg:
        a, b = cfg["baseline"], cfg["candidate"]
        if "onnx_artifact" in b["execution"]:
            if (cfg["comparison"] != "engineering" or a["adapter"] != b["adapter"]
                    or a["execution"]["runtime"] != "eager" or a["execution"].get("rules")):
                raise ConfigurationError("Expected a native eager baseline and matching external ORT candidate")
        if declared_inputs(a) != declared_inputs(b) or a["scoring"] != b["scoring"]:
            raise ConfigurationError("Comparison requires identical preparation and task/scoring")
        if cfg["comparison"] == "engineering" and (a["weights"] != b["weights"] or a["execution"]["dtype"] != b["execution"]["dtype"]):
            raise ConfigurationError("Engineering must preserve weights and precision")
        if cfg["comparison"] == "quantization" and b.get("quantization", {}).get("baseline_identity") != variant_identity(a):
            raise ConfigurationError("Quantized artifact must identify its exact baseline")
    return cfg


def resolve_options(raw, *, mode=None, environment=None, baseline_ref=None, pilot=False, profile_trace=False):
    cfg = deepcopy(read(raw) if isinstance(raw, (str, Path)) else raw)
    for k, v in (("mode", mode), ("environment", environment), ("baseline_ref", baseline_ref)):
        if v is not None:
            cfg[k] = v
    if pilot:
        cfg["pilot"] = True
    if profile_trace:
        cfg["profile_trace"] = True
    return validate_config(cfg)


def verify_local_sources(spec):
    for value, key in local_path_fields(spec):
        if key == "module":  # external_module verifies the Python source before import.
            continue
        root = Path(value["path"]).expanduser().resolve()
        if not root.exists():
            raise ConfigurationError("Local artifact missing")
        if "sha256" in value:
            actual = sha(root) if root.is_file() else digest({str(p.relative_to(root)): sha(p)
                for p in sorted(root.rglob("*")) if p.is_file()})
            if actual != value["sha256"]:
                raise ConfigurationError("Local artifact checksum mismatch")
        if "inventory" in value and set(value["inventory"]) != {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}:
            raise ConfigurationError("Local artifact inventory is incomplete")
        for name, expected in value.get("inventory", {}).items():
            target = (root / name).resolve()
            if not target.is_relative_to(root) or not target.is_file() or sha(target) != expected:
                raise ConfigurationError("Local artifact inventory mismatch")
