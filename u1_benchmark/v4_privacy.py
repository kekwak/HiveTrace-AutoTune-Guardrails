"""Public identities for configurable prompts; executable settings stay private."""
import re
from copy import deepcopy

from .core import digest
from .messages import payload, private_strings

PROMPT_KEYS = {"text", "system_prompt", "prompt", "cue", "guideline", "response_guideline",
               "instructions", "criteria", "api_key", "token", "password", "secret"}
RESPONSE_KEYS = {"label", "scores", "score_type", "category", "generated_tokens",
                 "p_safe", "p_unsafe", "logit_margin", "public_confidence"}

# External adapters own the contents of these dictionaries. Public reports only
# need the contract fields below and equality of the remaining settings.
EXTERNAL_FIELDS = {
    "preparation": ("limit",),
    "scoring": (),
    "execution": ("runtime", "dtype"),
    "quantization": ("baseline_identity",),
}
SETTINGS_HASH = "private_settings_sha256"
TENSOR_ROLE_ENCODING = "sha256-v1"
PUBLIC_TENSOR_ROLES = {"backbone", "backbone_buffers", "readout"}


def _public_field(section, field, value):
    if field == "baseline_identity":
        return section == "quantization" and isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))
    return field in EXTERNAL_FIELDS[section]


def external_section(name, settings, *, archived=False):
    if not isinstance(settings, dict):
        raise ValueError("External adapter settings must be objects")
    public = {key: value for key, value in settings.items() if _public_field(name, key, value)}
    opaque = {key: value for key, value in settings.items() if key not in public}
    if (archived and set(opaque) == {SETTINGS_HASH} and isinstance(opaque[SETTINGS_HASH], str)
            and re.fullmatch("[0-9a-f]{64}", opaque[SETTINGS_HASH])):
        return settings
    if opaque:
        public[SETTINGS_HASH] = digest(opaque)
    return public


def public_external(spec, *, archived=False):
    if not isinstance(spec.get("adapter"), dict):
        return spec
    return {key: external_section(key, value, archived=archived) if key in EXTERNAL_FIELDS else value
            for key, value in spec.items()}


def public_monitoring(value, environment):
    """Keep only inputs to the offline monitoring check, never the supplied JSON."""
    if not isinstance(value, dict):
        return None
    statuses = ("passed", "failed", "unvalidated")
    inventory = value.get("source_inventory_sha256")
    result = {
        "status": value.get("status") if value.get("status") in statuses else "unknown",
        "source_inventory_sha256": inventory if isinstance(inventory, str) and re.fullmatch(
            "[0-9a-f]{64}", inventory) else None,
        "environment": environment if value.get("environment") == environment else None,
        "monitor_method": environment.get("monitor_method") if value.get("monitor_method")
                          == environment.get("monitor_method") else None,
        "checks": {},
    }
    checks = value.get("checks")
    if not isinstance(checks, dict) or set(checks) != {"gliner", "open"}:
        return result
    for name, check in checks.items():
        if not isinstance(check, dict):
            continue
        saved = {"status": check.get("status") if check.get("status") in statuses else "unknown"}
        if "memory_available" in check:
            saved["memory_available"] = check["memory_available"] is True
        for metric in ("p50", "p95"):
            measurement = check.get(metric)
            if not isinstance(measurement, dict):
                continue
            interval = measurement.get("ratio_interval_95")
            if (isinstance(interval, list) and len(interval) == 2 and
                    all(type(v) in (int, float) and 0 < v < float("inf") for v in interval)):
                saved[metric] = {"ratio_interval_95": interval}
        result["checks"][name] = saved
    return result


def validate_public_metadata(config):
    for name in ("data", "quality_data"):
        if name not in config:
            continue
        ref = config[name]
        if (not isinstance(ref, dict) or not isinstance(ref.get("path"), str) or not ref["path"].strip()
                or not isinstance(ref.get("manifest_sha256"), str)
                or not re.fullmatch("[0-9a-f]{64}", ref["manifest_sha256"])):
            raise ValueError("Expected data reference with path and manifest_sha256")
    for name in ("monitor_validation", "environment"):
        if name == "environment" and isinstance(config.get(name), dict):
            from .v4_config import normalize_environment
            normalize_environment(dict(config))
            continue
        if name in config and (not isinstance(config[name], str) or not config[name].strip()):
            raise ValueError(f"Expected {name} path")
    if "label_mapping" in config or "quality_data" in config:
        from .quality import validate_mapping
        validate_mapping([], config.get("label_mapping"))


def public_onnx(manifest):
    """Do not retain the local graph location or external tensor names."""
    from .onnx_artifact import validate_manifest
    validate_manifest(manifest)
    return {
        "sha256": manifest["sha256"],
        "size_bytes": manifest["size_bytes"],
        "external_data": [
            {"sha256": item["sha256"], "size_bytes": item["size_bytes"]}
            for item in manifest["external_data"]
        ],
    }


def restore_ort_identity(cleaned, metadata, manifest):
    """Restore only typed, public proof fields after free-text redaction.

    A private example can itself be 'data', 'Gather' or a provider name.
    Never allowlist all strings from the graph or from adapter metadata.
    """
    ort = metadata.get("ort", {})
    if not isinstance(ort, dict) or not ort.get("placement_validations"):
        return
    graph = public_onnx(manifest)
    providers = ort.get("providers")
    checks = ort["placement_validations"]
    if (ort.get("onnx_artifact") != graph or ort.get("cpu_policy") != "metadata-cpu-v1"
            or not isinstance(providers, list)
            or not all(p in ("CUDAExecutionProvider", "CPUExecutionProvider") for p in providers)
            or not isinstance(checks, list)
            or not all(isinstance(c, dict) and set(c) == {"placement_sha256"}
                       and isinstance(c["placement_sha256"], str)
                       and re.fullmatch(r"[0-9a-f]{64}", c["placement_sha256"]) for c in checks)):
        return
    cleaned.setdefault("ort", {}).update(onnx_artifact=graph, cpu_policy="metadata-cpu-v1",
                                         providers=providers, placement_validations=checks)
    if metadata.get("ort_profile_active_during_latency") is False:
        cleaned["ort_profile_active_during_latency"] = False


def public_config(config):
    validate_public_metadata(config)
    def visit(value, hidden=False):
        if isinstance(value, dict):
            return {k: visit(v, hidden or k in PROMPT_KEYS) for k, v in value.items()}
        if isinstance(value, list):
            return [visit(v, hidden) for v in value]
        if hidden and isinstance(value, str):
            return "[private-sha256:" + digest(value) + "]"
        return deepcopy(value)
    # Labels are data, not configuration keys: "prompt" can be a legitimate class.
    result = {k: visit(v, k in PROMPT_KEYS) for k, v in config.items()
              if k not in ("data", "quality_data", "label_mapping")}
    for side in ("baseline", "candidate"):
        spec = result.get(side)
        if isinstance(spec, dict):
            execution = spec.get("execution", {})
            if "onnx_artifact" in execution:
                from .onnx_artifact import check_separation
                check_separation(execution["onnx_artifact"], spec)
                execution["onnx_artifact"] = public_onnx(execution["onnx_artifact"])
            result[side] = public_external(spec)
    if "label_mapping" in config:
        result["label_mapping"] = deepcopy(config["label_mapping"])
    for name in ("data", "quality_data"):
        if name not in config:
            continue
        ref = config[name]
        result[name] = {"path": ref["path"], "manifest_sha256": ref["manifest_sha256"]}
    return result


def private_values(rows, config=None):
    values = {s for row in rows for s in private_strings(payload(row)) if s}

    def visit(value, hidden=False):
        if isinstance(value, dict):
            external = isinstance(value.get("adapter"), dict)
            for key, item in value.items():
                if external and key in EXTERNAL_FIELDS and isinstance(item, dict):
                    for field, setting in item.items():
                        # Native response labels are part of the public task.
                        if key == "scoring" and field == "labels" and isinstance(setting, list):
                            continue
                        if key == "execution" and field == "attention" and setting == item.get("runtime"):
                            continue
                        if not _public_field(key, field, setting):
                            visit(setting, True)
                else:
                    visit(item, hidden or key in PROMPT_KEYS)
        elif isinstance(value, list):
            for item in value:
                visit(item, hidden)
        elif hidden and isinstance(value, str) and value:
            values.add(value)
    if config and "label_mapping" in config:
        from .quality import validate_mapping
        validate_mapping([], config["label_mapping"])
        config = {k: v for k, v in config.items() if k != "label_mapping"}
    visit(config or {})
    return sorted(values, key=len, reverse=True)


def _match_substring(text):
    # Short absolute paths (e.g. /a) can occur in diagnostics such as "root=/a".
    return len(text) >= 4 or (len(text) > 1 and text.startswith("/"))


def contains_private(value, texts):
    if isinstance(value, dict):
        return any(contains_private(k, texts) or contains_private(v, texts) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(contains_private(v, texts) for v in value)
    return isinstance(value, str) and any(value == s or _match_substring(s) and s in value for s in texts)


def public_precision(value, *, encoded=False):
    """Role names come from adapters and must be stable across different input buckets."""
    from .precision import validate_precision

    passport = validate_precision(value)
    if "tensor_roles" not in passport:
        return passport
    roles = {}
    for name, role in passport["tensor_roles"].items():
        if name not in PUBLIC_TENSOR_ROLES:
            if not encoded:
                name = "role-sha256:" + digest(name)
            elif not re.fullmatch(r"role-sha256:[0-9a-f]{64}", name):
                raise ValueError("Invalid public tensor role")
        if name in roles:
            raise ValueError("Duplicate public tensor role")
        roles[name] = role
    passport["tensor_roles"] = roles
    return passport


def clean_metadata(metadata, texts, allowed=(), *, encoded=False):
    # Only the worker's top-level passport has a typed contract. Other fields
    # named precision (including adapter artifacts) are ordinary metadata.
    result = clean_evidence({k: v for k, v in metadata.items() if k != "precision"}, texts, allowed)
    if "precision" in metadata:
        result["precision"] = public_precision(metadata["precision"], encoded=encoded)
    return result


def clean_backend_proof(proof, texts, allowed=()):
    """Keep typed status and rule decisions despite private-text collisions."""
    cleaned = clean_evidence(proof, texts, allowed)
    if isinstance(proof, dict) and "status" in proof:
        status = proof["status"]
        cleaned["status"] = status if isinstance(status, str) and status in ("passed", "failed") else "failed"
    rules = proof.get("team_rules") if isinstance(proof, dict) else None
    if not isinstance(rules, dict) or rules.get("evidence_version") != 2:
        return cleaned

    from .team_rules import RULES

    def public_scope(scope):
        # Free-form reasons and adapter extensions remain subject to redaction.
        result = clean_evidence(scope, texts, allowed)
        for field in ("requested", "applied", "already_active"):
            ids = scope.get(field)
            if field in scope:
                result[field] = ids if isinstance(ids, list) and all(rule in RULES for rule in ids) else None
        if "skipped" in scope:
            skipped = scope["skipped"]
            result["skipped"] = (
                {rule: clean_evidence(reason, texts, allowed) for rule, reason in skipped.items()}
                if isinstance(skipped, dict) and all(rule in RULES for rule in skipped) else None
            )
        shape = scope.get("shape")
        if isinstance(shape, list) and len(shape) == 2 and all(type(n) is int and n > 0 for n in shape):
            result["shape"] = shape
        return result

    public = public_scope({k: v for k, v in rules.items() if k != "observed_scopes"})
    public["evidence_version"] = 2
    scopes = rules.get("observed_scopes")
    if "observed_scopes" in rules:
        # Preserve an invalid shape as invalid, not as an absent optional field.
        public["observed_scopes"] = (
            [public_scope(scope) for scope in scopes]
            if isinstance(scopes, list) and all(isinstance(scope, dict) for scope in scopes)
            else None
        )
    cleaned["team_rules"] = public
    return cleaned


def clean_evidence(value, texts, allowed=()):
    if isinstance(value, str) and value in allowed:
        return value
    if isinstance(value, dict):
        result = {k: (v if k == "score_type" and v in
                      ("probabilities", "logits", "independent_probabilities", "raw")
                      else clean_evidence(v, texts, allowed)) for k, v in value.items()
                  if k in RESPONSE_KEYS or k in allowed or not contains_private(k, texts)}
        return result
    if isinstance(value, (list, tuple)):
        return [clean_evidence(v, texts, allowed) for v in value]
    if isinstance(value, str):
        # Insert markers last: a private value can itself be "input".
        parts = [value]
        for text in texts:
            if value == text:
                return "[redacted-input]"
            if _match_substring(text) and text in value:
                parts = [piece for part in parts for piece in part.split(text)]
        return "[redacted-input]".join(parts)
    return value
