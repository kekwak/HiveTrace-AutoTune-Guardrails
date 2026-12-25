"""Read one baseline with the installed Guardrail Tuner validators, without planning."""

import argparse
import json
from pathlib import Path


def check_pins(document):
    """Reject all-zero placeholders, including file inventories, without opening sources."""
    for field, value in document.items():
        if field == "revision" and value == "0" * 40:
            raise ValueError
        if field in ("sha256", "manifest_sha256") and value == "0" * 64:
            raise ValueError
        if isinstance(value, dict):
            if field in ("inventory", "manifest", "files") and "0" * 64 in value.values():
                raise ValueError
            check_pins(value)


def check(path):
    stage = "cli_unavailable"
    try:
        from guardrail_tuner.resources import module

        read = module("v4_data")._read
        bounds = module("v4_data")._bounds
        validate = module("v4_config").validate_config
        stage = "invalid_json"
        raw = read(path)
        # A string passed to validate_config would be opened as a second file.
        stage = "expected_native_baseline"
        if not isinstance(raw, dict) or not isinstance(raw.get("baseline"), dict):
            raise ValueError
        variant = raw["baseline"]
        mode = raw.get("mode", "baseline")
        if (
            mode not in ("baseline", "quality")
            or "candidate" in raw
            or "baseline_ref" in raw
            or not isinstance(variant.get("adapter"), str)
            or not isinstance(variant.get("execution"), dict)
            or {"rules", "onnx_artifact"}.intersection(variant["execution"])
        ):
            raise ValueError

        stage = "check_workload"
        fields = {"data", "buckets", "batch_sizes_by_bucket"}
        declared = fields.intersection(raw)
        quality = "quality_data" in raw
        if quality != ("label_mapping" in raw):
            raise ValueError
        if mode == "quality":
            if not quality or declared or not isinstance(raw.get("environment", ""), str):
                raise ValueError
        elif quality and "data" not in raw:
            raise ValueError
        if "buckets" in raw:
            bounds(raw["buckets"])
        stage = "check_source_pins"
        check_pins(raw)
        stage = "check_schema_and_adapter"
        validate(raw, require_data=mode == "quality")
    except Exception:
        # Validator/project exceptions can include private paths or input values.
        return {"status": "not_verified", "reason": stage}

    return {
        "status": "schema_valid",
        "mode": mode,
        "speed": "declared" if declared == fields else "incomplete" if declared else "absent",
        "quality_data_declared": quality,
        "data_verified": False,
        "runtime_verified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    result = check(parser.parse_args().config)
    print(json.dumps(result))
    return 0 if result["status"] == "schema_valid" else 1


if __name__ == "__main__":
    raise SystemExit(main())
