"""Local release preloading and inventory; not an additional public gt command."""

import argparse
import json
from pathlib import Path

from guardrail_tuner.standard_data import (
    StandardDataError,
    _catalog,
    _presets,
    preload_data,
    prepare_data,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root", type=Path, help="Local directory containing the named snapshot directories"
    )
    args = parser.parse_args()
    catalog = _catalog()
    snapshots = {}
    if args.source_root:
        for name in catalog["snapshots"]:
            try:
                path = preload_data(name, args.source_root / name)
                snapshots[name] = {"status": "verified", "path": str(path)}
            except StandardDataError as exc:
                snapshots[name] = {"status": "blocked", "reason": str(exc), "action": exc.action}
    presets = {}
    documents = _presets()
    for name in catalog["presets"]:
        config = documents[name]
        try:
            effective = prepare_data(config, offline=True)
            presets[name] = {"status": "ready", "data": effective["data"]}
        except StandardDataError as exc:
            presets[name] = {"status": "blocked", "reason": str(exc), "action": exc.action}
    ready = sum(item["status"] == "ready" for item in presets.values())
    print(
        json.dumps(
            {
                "status": "ready" if ready == len(presets) else "partial",
                "ready": ready,
                "total": len(presets),
                "snapshots": snapshots,
                "presets": presets,
                "published": catalog["status"] == "published"
                and all(s["revision"] for s in catalog["snapshots"].values()),
                "gpu_checked": False,
            },
            indent=2,
        )
    )
    return 0 if ready == len(presets) else 1


if __name__ == "__main__":
    raise SystemExit(main())
