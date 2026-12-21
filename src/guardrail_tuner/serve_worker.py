"""Private persistent JSONL entry point for models loaded from the installed CLI."""

import json
import os
import sys
from pathlib import Path
from typing import Any


def _load(config: dict[str, Any]) -> Any:
    adapter = config.get("variant", {}).get("adapter")
    if config.get("version") != 2 or adapter != "exported_sequence_classification":
        raise ValueError("The packaged worker requires an exported v2 classifier")
    from guardrail_tuner.exported_classifier import ExportedClassifier

    return ExportedClassifier(config)


def main() -> None:
    # Both Python prints and native libraries may write to stdout during import.
    with os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1) as output:
        os.dup2(2, 1)
        runtime = None
        try:
            for line in sys.stdin:
                request = json.loads(line)
                if request["operation"] == "load" and runtime is None:
                    runtime = _load(request["config"])
                    result = {"status": "ready"}
                elif request["operation"] == "predict" and runtime is not None:
                    result = {"status": "passed", "outputs": runtime.predict(request["inputs"])}
                else:
                    raise ValueError("Unexpected worker operation")
                report = getattr(runtime, "rule_report", None)
                if callable(report):
                    result["rules"] = report()
                output.write(json.dumps(result, allow_nan=False) + "\n")
        finally:
            close = getattr(runtime, "close", None)
            if callable(close):
                close()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
