"""Pinned speed-data delivery. No tokenization, weights, or implicit publication."""

import os
import re
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path, PurePosixPath

from . import progress


class StandardDataError(ValueError):
    """Unavailable, incompatible, or corrupt standard data (safe for CLI output)."""

    def __init__(self, message, *, action="check_data"):
        super().__init__(message)
        self.action = action


def _module(name):
    from .resources import module

    return module(name)


def _presets():
    from .u1_bridge import _preset_documents

    try:
        # Hash the same effective defaults as inference (notably Laya and Shield).
        validate = _module("v4_config").validate_config
        return {path.stem: validate(doc) for path, doc in _preset_documents(_root()).items()}
    except (ValueError, OSError) as exc:
        raise StandardDataError("Standard preset release metadata is missing or invalid") from exc


def _root():
    from .resources import root

    return root()


def _catalog():
    try:
        return _module("v4_data")._read(_root() / "configs/standard_data.json")
    except (ValueError, OSError) as exc:
        raise StandardDataError("Standard data release metadata is missing or invalid") from exc


def _cache():
    return (
        Path(
            os.environ.get(
                "GUARDRAIL_TUNER_DATA_CACHE",
                str(
                    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
                    / "guardrail-tuner"
                    / "data"
                ),
            )
        )
        .expanduser()
        .absolute()
    )


def _name(name):
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or PurePosixPath(name).is_absolute()
        or any(not p or p.startswith(".") for p in name.split("/"))
    ):
        raise StandardDataError("Unsafe standard data path")
    return name


def _validate(path, snapshot, configs=()):
    try:
        if Path(path).is_symlink():
            raise StandardDataError("Standard data symlinks are forbidden")
        if not isinstance(snapshot.get("manifest_sha256"), str):
            raise StandardDataError(
                "Standard snapshot is unverified", action="supply_verified_snapshot"
            )
        data = _module("v4_data")
        _, manifest = data.verified(path, snapshot["manifest_sha256"])
        if (
            manifest.get("status") != "ready"
            or manifest.get("kind") != "speed"
            or manifest.get("count") != snapshot["count"]
        ):
            raise StandardDataError("Incomplete standard data manifest")
        for config in configs:
            for side in ("baseline", "candidate"):
                if side in config:
                    data.load_speed(
                        path,
                        config[side],
                        config["buckets"],
                        "baseline",
                        manifest_sha256=snapshot["manifest_sha256"],
                    )
    except (StandardDataError, progress.StallTimeout):
        raise
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise StandardDataError(
            "Standard data integrity or preparation compatibility failed"
        ) from exc


def _materialize(source, staging, snapshot):
    sha = _module("core").sha
    _read = _module("v4_data")._read

    if sha(source / "manifest.json") != snapshot["manifest_sha256"]:
        raise StandardDataError("Standard data manifest checksum mismatch")
    manifest = _read(source / "manifest.json")
    for name, checksum in {
        **manifest["files"],
        "manifest.json": snapshot["manifest_sha256"],
    }.items():
        _name(name)
        origin = source / name
        # HF cache symlinks are materialized; only pinned bytes enter our cache.
        if sha(origin) != checksum:
            raise StandardDataError("Standard data file checksum mismatch")
        destination = staging / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, destination)


def _download(snapshot, offline):
    revision = snapshot.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise StandardDataError(
            "Standard input snapshot is not published/pinned; preload verified local data",
            action="preload_local_release",
        )
    from huggingface_hub import hf_hub_download

    sha = _module("core").sha
    _read = _module("v4_data")._read

    prefix = _name(snapshot["remote_path"])
    progress.stage("download")
    kwargs = {
        "repo_id": snapshot["repo"],
        "repo_type": "dataset",
        "revision": revision,
        "local_files_only": offline,
        "token": False,
        **progress.hub_options(hf_hub_download),
    }
    manifest = Path(hf_hub_download(filename=f"{prefix}/manifest.json", **kwargs))
    if sha(manifest) != snapshot["manifest_sha256"]:
        raise StandardDataError("Standard data manifest checksum mismatch")
    files = _read(manifest)["files"]
    for name in files:
        _name(name)
    return manifest, files, kwargs, prefix


def _install(snapshot, configs, *, source=None, offline=False):
    checksum = snapshot.get("manifest_sha256")
    if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise StandardDataError(
            "Standard snapshot is unverified; full source files are required",
            action="supply_verified_snapshot",
        )
    target = _cache() / checksum
    if target.exists() or target.is_symlink():
        if target.is_symlink():
            raise StandardDataError("Standard cache symlinks are forbidden")
        _validate(target, snapshot, configs)
        return target
    if source is None and offline:
        raise StandardDataError(
            "Standard data is absent from the offline cache; preload it locally",
            action="preload_local_release",
        )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".standard-data-", dir=target.parent) as tmp:
            staging = Path(tmp) / "snapshot"
            staging.mkdir()
            if source is not None:
                _materialize(Path(source), staging, snapshot)
            else:
                manifest, files, kwargs, prefix = _download(snapshot, offline)
                from huggingface_hub import hf_hub_download

                shutil.copyfile(manifest, staging / "manifest.json")
                for name in files:
                    progress.stage("download")
                    origin = hf_hub_download(filename=f"{prefix}/{name}", **kwargs)
                    progress.stage("data")
                    destination = staging / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(origin, destination)
            _validate(staging, snapshot, configs)
            if target.exists() or target.is_symlink():
                _validate(target, snapshot, configs)
            else:
                try:
                    staging.rename(target)
                except OSError:
                    if not target.is_dir() or target.is_symlink():
                        raise
                    _validate(target, snapshot, configs)
        return target
    except (StandardDataError, progress.StallTimeout):
        raise
    except Exception as exc:
        raise StandardDataError(
            "Cannot prepare standard data; check local files or Hugging Face access",
            action="check_access",
        ) from exc


def preload_data(snapshot_id: str, source: Path) -> Path:
    """Install a verified local release into the same cache used by eval."""
    catalog = _catalog()
    if snapshot_id not in catalog["snapshots"]:
        raise StandardDataError("Unknown standard snapshot")
    snapshot = catalog["snapshots"][snapshot_id]
    return _install(snapshot, (), source=source)


def standard_source() -> Path:
    """Return the verified common pool for building a new local preparation index."""
    return _install(_catalog()["snapshots"]["role-corpus-v4-20261112"], ())


def prepare_data(config: dict, *, offline: bool = False) -> dict:
    """Resolve only shipped standard references; preserve explicit custom data."""
    effective = deepcopy(config)
    if config.get("mode") == "quality":
        return effective
    catalog = _catalog()
    preparation_identity = _module("v4_config").preparation_identity
    documents = _presets()
    standard_reference = False
    for preset, snapshot_id in catalog["presets"].items():
        declared = documents[preset]
        if config.get("data") is not None and config["data"] != declared["data"]:
            continue
        standard_reference = True
        if preparation_identity(config["baseline"]) != preparation_identity(declared["baseline"]):
            continue
        snapshot = catalog["snapshots"][snapshot_id]
        # A preset path is a logical identifier, not a path relative to the caller.
        path = _install(snapshot, (config,), offline=offline)
        effective["data"] = {"path": str(path), "manifest_sha256": snapshot["manifest_sha256"]}
        return effective
    if config.get("data") is not None and not standard_reference:
        return effective
    raise StandardDataError("No standard data contract; supply explicit prepared data")
