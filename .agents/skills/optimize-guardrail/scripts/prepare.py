"""Подготовить baseline schema 4 для gt plan, без запуска модели или eval."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from guardrail_tuner import model_env, resources, standard_data
from guardrail_tuner.u1_bridge import write_document


class Blocked(ValueError):
    """Safe diagnostic without subprocess output, paths or records."""


def check_checkout(root):
    if not (root / "tools/benchmark.py").is_file():
        raise Blocked("Нужен checkout с tools/benchmark.py")
    runtime = resources.root()
    if runtime == root:
        return  # Editable install or CLI running from the checkout itself.
    if sys.version_info < (3, 11):
        raise Blocked("Для Python 3.10 запустите CLI из самого checkout")
    import tomllib

    with (root / "pyproject.toml").open("rb") as f:
        project = tomllib.load(f)["project"]
    if project["name"] != "guardrail-tuner" or project["version"] != version("guardrail-tuner"):
        raise Blocked("Версии CLI и checkout не совпадают")
    for file in (
        "tools/benchmark.py",
        "u1_benchmark/v4_data.py",
        "u1_benchmark/v4_config.py",
        "u1_benchmark/rule_capabilities.py",
        "configs/standard_data.json",
    ):
        if (root / file).read_bytes() != (runtime / file).read_bytes():
            raise Blocked("Контракт CLI отличается от checkout")


def baseline(raw, plan_only):
    from u1_benchmark.rule_capabilities import inference_buckets
    from u1_benchmark.v4_config import validate_config, variant
    from u1_benchmark.v4_data import _bounds
    from u1_benchmark.v4_preparation import validate_settings

    if raw.get("candidate") is not None or raw.get("mode", "baseline") != "baseline":
        raise Blocked("Нужен исходный baseline, не план и не конфиг сравнения")
    if "buckets" not in raw and plan_only and "data" not in raw:
        spec = validate_settings(variant(raw["baseline"]))
        raw["buckets"] = inference_buckets(spec)
    if not plan_only and not (raw.get("buckets") and raw.get("batch_sizes_by_bucket")):
        raise Blocked("Укажите согласованные buckets и batch_sizes_by_bucket для скорости")
    cfg = validate_config(raw, require_data=False)
    if not plan_only:
        _bounds(cfg["buckets"])
    return cfg


def source(cfg, import_spec):
    from u1_benchmark.core import sha
    from u1_benchmark.v4_config import preparation_identity
    from u1_benchmark.v4_data import _read, verified

    if import_spec is not None:
        if "data" in cfg:
            raise Blocked("Выберите один источник: data или --import-spec")
        spec = _read(import_spec)
        required = {"schema_version", "kind", "source", "fields", "version", "provenance"}
        if (
            not required <= spec.keys()
            or spec.keys() - required - {"seed"}
            or spec["schema_version"] != 4
            or spec["kind"] != "speed"
            or not spec["version"]
        ):
            raise Blocked("Нужен импорт speed v4 без configs, preparations и operation")
        spec["source"] = str(Path(spec["source"]).resolve(strict=True))
        return spec, None

    if "data" not in cfg:
        # Other shipped snapshots index the same pool for different preparations.
        key = preparation_identity(cfg["baseline"])
        for preset in standard_data._presets().values():
            if preparation_identity(preset["baseline"]) == key and all(
                preset["buckets"].get(name) == bounds for name, bounds in cfg["buckets"].items()
            ):
                cfg = standard_data.prepare_data({**cfg, "data": preset["data"]})
                break
    if "data" in cfg:
        path = Path(cfg["data"]["path"]).resolve(strict=True)
        checksum = cfg["data"]["manifest_sha256"]
        if not checksum:
            raise Blocked("Нужен SHA256 манифеста")
    else:
        path = standard_data.standard_source()
        # standard_source has already verified the pinned catalog entry and all files.
        checksum = sha(path / "manifest.json")
    rows, manifest = verified(path, checksum)
    if manifest["kind"] != "speed" or not manifest["version"]:
        raise Blocked("Нужен версионированный корпус speed v4")
    fields = {"id": "id", "messages": "messages"}
    for name in ("language", "source", "provenance"):
        if any(name in row for row in rows):
            fields[name] = name
    spec = {
        "schema_version": 4,
        "kind": "speed",
        "source": str(path / "corpus.jsonl"),
        "fields": fields,
        "version": manifest["version"],
        "provenance": manifest["provenance"],
        "seed": manifest["seed"],
    }
    return spec, (path, checksum, manifest)


def require_ready(cfg, path, checksum, manifest):
    from u1_benchmark.v4_config import preparation_identity
    from u1_benchmark.v4_data import load_speed

    key = preparation_identity(cfg["baseline"])
    if key in manifest["blockers"]:
        raise Blocked("not_ready: проверьте CPU-подготовку, parity, tokenizer и SDK")
    actual = manifest["model_buckets"][key]
    deficits = {
        b: 400 - actual[b]["selected"] for b in cfg["buckets"] if actual[b]["selected"] < 400
    }
    if deficits:
        raise Blocked(f"not_ready: не хватает уникальных входов до 400: {deficits}")
    if manifest["status"] != "ready" or any(actual[b]["status"] != "ready" for b in cfg["buckets"]):
        raise Blocked("not_ready: проверьте статус и blockers манифеста")
    load_speed(path, cfg["baseline"], cfg["buckets"], "baseline", manifest_sha256=checksum)
    return {"path": str(path), "manifest_sha256": checksum}


def build(args, cfg, spec, directory):
    from u1_benchmark.core import write

    effective = model_env.resolve_environment(cfg, setup=args.setup_env)
    python = Path(effective["environment"]) / "venv/bin/python"
    request = directory / "import.json"
    write(
        request,
        {
            **spec,
            "preparations": [
                {"name": "baseline", "spec": cfg["baseline"], "buckets": cfg["buckets"]}
            ],
        },
    )
    result = subprocess.run(
        [
            python,
            "-I",
            "-B",
            args.checkout / "tools/benchmark.py",
            "prepare-data",
            "--spec",
            request,
            "--output",
            directory / "data",
        ],
        capture_output=True,
        timeout=cfg["timeout_seconds"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "TOKENIZERS_PARALLELISM": "false"},
    )
    request.unlink()
    # Only consume the runner's final JSON, never relay tokenizer/SDK logs.
    summary = json.loads(result.stdout.splitlines()[-1])
    if summary["status"] not in ("ready", "not_ready") or (
        result.returncode and summary["status"] != "not_ready"
    ):
        raise Blocked("Ошибка prepare-data: проверьте импорт, поля JSONL и среду модели")
    return summary["manifest_sha256"]


def speed(args, cfg):
    from u1_benchmark.core import digest, sha
    from u1_benchmark.role_data import import_rows
    from u1_benchmark.v4_config import preparation_identity
    from u1_benchmark.v4_data import verified

    spec, existing = source(cfg, args.import_spec)
    key = preparation_identity(cfg["baseline"])
    cache = (args.cache_dir or args.output.parent / ".gt-indices").resolve()
    if existing:
        path, checksum, manifest = existing
        if args.output.resolve().is_relative_to(path) or cache.is_relative_to(path):
            raise Blocked("Храните конфиг и кеш вне исходного снимка")
        actual = manifest["model_buckets"].get(key, {})
        if key in manifest["blockers"] or all(
            b in actual and all(actual[b][k] == v for k, v in bounds.items())
            for b, bounds in cfg["buckets"].items()
        ):
            return require_ready(cfg, path, checksum, manifest), "reused"

    source_sha = sha(spec["source"])
    if existing and source_sha != manifest["files"]["corpus.jsonl"]:
        raise Blocked("Изменился исходный корпус")
    target = cache / digest([{**spec, "source": source_sha}, key, cfg["buckets"]])

    def checked(directory, checksum):
        rows, saved = verified(directory / "data", checksum)
        if (
            saved["source_sha256"] != source_sha
            or saved["version"] != spec["version"]
            or saved["seed"] != spec.get("seed", 42)
            or saved["provenance"] != spec["provenance"]
            or rows != import_rows(spec["source"], spec["fields"], "speed")
        ):
            raise Blocked("Индекс не соответствует исходному пулу или версии")
        return require_ready(cfg, directory / "data", checksum, saved)

    if target.is_symlink() or (target / "data").is_symlink():
        raise Blocked("Недопустимая ссылка в кеше")
    if target.exists():
        checksum = (target / "manifest.sha256").read_text()
        return checked(target, checksum), "reused"

    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        staging = Path(tmp)
        checksum = build(args, cfg, spec, staging)
        checked(staging, checksum)
        (staging / "manifest.sha256").write_text(checksum)
        staging.rename(target)
    return {"path": str(target / "data"), "manifest_sha256": checksum}, "created"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plan-only", action="store_true", help="Только область правил")
    parser.add_argument("--cache-dir", type=Path, help="Локальный кеш новых индексов")
    parser.add_argument("--import-spec", type=Path, help="Описание собственного JSONL speed v4")
    parser.add_argument("--setup-env", action="store_true", help="Разрешить установку среды")
    args = parser.parse_args(argv)
    if args.plan_only and (args.import_spec or args.setup_env or args.cache_dir):
        parser.error("--plan-only несовместим с параметрами подготовки данных или среды")
    stage = "checkout"
    try:
        args.checkout = args.checkout.resolve()
        check_checkout(args.checkout)
        sys.path.insert(0, str(args.checkout))
        from u1_benchmark.v4_config import validate_config
        from u1_benchmark.v4_data import _read

        stage = "baseline"
        if args.output.exists() or args.output.is_symlink():
            raise Blocked("Укажите новый файл --output")
        cfg = baseline(_read(args.config), args.plan_only)
        status = "scope_only"
        if not args.plan_only:
            stage = "speed"
            cfg["data"], status = speed(args, cfg)
            cfg = validate_config(cfg)
        stage = "output"
        write_document(args.output, cfg)
        print(json.dumps({"status": status, "config": str(args.output)}))
        return 0
    except (Blocked, model_env.EnvironmentError, standard_data.StandardDataError) as exc:
        print(f"{stage}: {exc}", file=sys.stderr)
    except (
        ValueError,
        OSError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        ImportError,
        subprocess.TimeoutExpired,
    ) as exc:
        print(
            f"{stage}: {type(exc).__name__}; проверьте пути, схему и SHA256 файлов", file=sys.stderr
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
