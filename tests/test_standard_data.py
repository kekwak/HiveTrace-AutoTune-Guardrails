"""Local synthetic delivery fixtures; no Hub access, weights, or GPU."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_u1_v4_data import BOUNDS, NativeFixture, variant

from guardrail_tuner import standard_data as delivery
from u1_benchmark import v4_data
from u1_benchmark.core import sha


@pytest.fixture
def release(tmp_path, monkeypatch):
    source = tmp_path / "rows.jsonl"
    v4_data._jsonl(source, [{"id": f"row-{i}", "text": f"synthetic input {i}"} for i in range(512)])
    spec = variant()
    prepared = v4_data.prepare(
        {
            "schema_version": 4,
            "kind": "speed",
            "source": str(source),
            "fields": {"id": "id", "text": "text"},
            "version": "synthetic",
            "provenance": "fixture",
            "preparations": [{"spec": spec, "buckets": BOUNDS, "name": "fixture"}],
        },
        tmp_path / "source",
        NativeFixture,
    )
    config = {
        "baseline": spec,
        "buckets": deepcopy(BOUNDS),
        "mode": "baseline",
        "data": {"path": "data/standard", "manifest_sha256": prepared["manifest_sha256"]},
    }
    snapshot = {
        "manifest_sha256": prepared["manifest_sha256"],
        "count": 512,
        "revision": "a" * 40,
        "repo": "fixture/data",
        "remote_path": "snapshots/fixture",
    }
    catalog = {"presets": {"fixture": "fixture"}, "snapshots": {"fixture": snapshot}}
    preset = tmp_path / "configs/v4/fixture.json"
    preset.parent.mkdir(parents=True)
    preset.write_text(json.dumps(config))
    monkeypatch.setattr(delivery, "_root", lambda: tmp_path)
    monkeypatch.setattr(delivery, "_catalog", lambda: catalog)
    monkeypatch.setattr(
        delivery, "_presets", lambda document=deepcopy(config): {"fixture": document}
    )
    monkeypatch.setenv("GUARDRAIL_TUNER_DATA_CACHE", str(tmp_path / "cache"))
    return config, snapshot, Path(prepared["path"]), tmp_path / "cache"


def test_local_preload_and_offline_reuse(release):
    config, snapshot, source, cache = release
    before = deepcopy(config)
    installed = delivery.preload_data("fixture", source)
    assert installed == cache / snapshot["manifest_sha256"]
    result = delivery.prepare_data(config, offline=True)
    assert result["data"]["path"] == str(installed)
    assert config == before
    assert sha(installed / "manifest.json") == snapshot["manifest_sha256"]
    assert not list(cache.glob(".standard-data-*"))


def test_custom_data_preserved_even_when_missing(release, monkeypatch):
    config, _, _, _ = release
    config["data"] = {"path": "private/not-downloaded", "manifest_sha256": "b" * 64}
    monkeypatch.setattr(delivery, "_install", lambda *a, **k: pytest.fail("custom data fetched"))
    result = delivery.prepare_data(config)
    assert result == config and result is not config


def test_quality_does_not_read_catalog(monkeypatch):
    monkeypatch.setattr(delivery, "_catalog", lambda: pytest.fail("quality read speed catalog"))
    assert delivery.prepare_data({"mode": "quality"}) == {"mode": "quality"}


def test_unrelated_cwd_does_not_shadow_preloaded_data(release, monkeypatch):
    config, snapshot, source, cache = release
    monkeypatch.chdir(source.parent)
    local = source.parent / config["data"]["path"]
    local.mkdir(parents=True)
    (local / "manifest.json").write_text("{}")
    snapshot["revision"] = None
    delivery.preload_data("fixture", source)
    result = delivery.prepare_data(config, offline=True)
    assert result["data"]["path"] == str(cache / snapshot["manifest_sha256"])
    assert (local / "manifest.json").read_text() == "{}"


def test_unverified_snapshot_has_action(release):
    config, snapshot, _, _ = release
    snapshot["manifest_sha256"] = None
    with pytest.raises(delivery.StandardDataError) as error:
        delivery.prepare_data(config)
    assert error.value.action == "supply_verified_snapshot"


def test_offline_empty_cache(release):
    with pytest.raises(delivery.StandardDataError, match="offline cache"):
        delivery.prepare_data(release[0], offline=True)


def test_unpublished_snapshot(release):
    release[1]["revision"] = None
    with pytest.raises(delivery.StandardDataError, match="not published/pinned"):
        delivery.prepare_data(release[0])
    assert not list(release[3].glob(".standard-data-*"))


@pytest.mark.parametrize("name", ["manifest.json", "corpus.jsonl"])
def test_wrong_hash_never_installs(release, name):
    _, snapshot, source, cache = release
    (source / name).write_text("corrupted")
    with pytest.raises(delivery.StandardDataError):
        delivery.preload_data("fixture", source)
    assert not (cache / snapshot["manifest_sha256"]).exists()


def test_corrupt_cache_not_repaired_or_overwritten(release):
    config, _, source, _ = release
    installed = delivery.preload_data("fixture", source)
    (installed / "corpus.jsonl").write_text("corrupted")
    with pytest.raises(delivery.StandardDataError):
        delivery.prepare_data(config)
    assert (installed / "corpus.jsonl").read_text() == "corrupted"


def test_candidate_preparation_must_exist(release):
    config, _, source, _ = release
    delivery.preload_data("fixture", source)
    config["candidate"] = deepcopy(config["baseline"])
    config["candidate"]["preparation"]["limit"] = 511
    with pytest.raises(delivery.StandardDataError, match="compatibility"):
        delivery.prepare_data(config, offline=True)


def test_index_substitution_is_rejected_even_with_rehashed_manifest(release):
    _, snapshot, source, cache = release
    manifest = json.loads((source / "manifest.json").read_text())
    name = next(iter(manifest["indices"].values()))["index_file"]
    rows = v4_data._lines(source / name)
    rows[0]["source_sha256"] = "f" * 64
    v4_data._jsonl(source / name, rows)
    manifest["files"][name] = sha(source / name)
    (source / "manifest.json").write_text(json.dumps(manifest))
    snapshot["manifest_sha256"] = sha(source / "manifest.json")
    with pytest.raises(delivery.StandardDataError, match="compatibility"):
        delivery.preload_data("fixture", source)
    assert not (cache / snapshot["manifest_sha256"]).exists()


def test_cache_symlink_rejected(release):
    config, snapshot, source, cache = release
    cache.mkdir()
    (cache / snapshot["manifest_sha256"]).symlink_to(source, target_is_directory=True)
    with pytest.raises(delivery.StandardDataError, match="symlinks"):
        delivery.prepare_data(config)


def test_missing_data_uses_preparation_contract(release):
    config, _, source, _ = release
    delivery.preload_data("fixture", source)
    del config["data"]
    assert Path(delivery.prepare_data(config, offline=True)["data"]["path"]).is_dir()


def test_standard_data_requires_full_buckets(release):
    config, snapshot, source, cache = release
    snapshot["count"] = 513
    with pytest.raises(delivery.StandardDataError, match="Incomplete"):
        delivery.preload_data("fixture", source)
    assert not (cache / snapshot["manifest_sha256"]).exists()
    assert not list(cache.glob(".standard-data-*"))


def test_remote_download_pinned_and_atomic(release, monkeypatch):
    config, _, source, _ = release
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return source / kwargs["filename"].removeprefix("snapshots/fixture/")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    result = delivery.prepare_data(config)
    assert Path(result["data"]["path"]).is_dir()
    assert all(call["revision"] == "a" * 40 and call["token"] is False for call in calls)
    count = len(calls)
    delivery.prepare_data(config)
    assert len(calls) == count


@pytest.mark.parametrize("failure", [PermissionError, ConnectionError])
def test_interrupted_or_inaccessible_download_leaves_no_snapshot(release, monkeypatch, failure):
    config, snapshot, source, cache = release
    calls = []

    def download(**kwargs):
        calls.append(kwargs["filename"])
        if failure is ConnectionError and len(calls) <= 2:
            return source / kwargs["filename"].removeprefix("snapshots/fixture/")
        raise failure("not displayed")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    with pytest.raises(delivery.StandardDataError, match="Cannot prepare"):
        delivery.prepare_data(config)
    assert len(calls) == (3 if failure is ConnectionError else 1)
    assert not (cache / snapshot["manifest_sha256"]).exists()
    assert not list(cache.glob(".standard-data-*"))


@pytest.mark.parametrize("name", ["../escape", "/escape", "a/../escape", "a\\escape", "a//b"])
def test_unsafe_paths(name):
    with pytest.raises(delivery.StandardDataError, match="Unsafe"):
        delivery._name(name)


def test_shipped_release_uses_normalized_preparation_identities():
    from u1_benchmark.v4_config import preparation_identity

    documents = delivery._presets()
    assert set(documents) == set(delivery._catalog()["presets"])
    catalog = delivery._catalog()
    assert catalog["status"] == "published"
    assert len(documents) == 16 and len(catalog["snapshots"]) == 3
    assert set(catalog["presets"].values()) == set(catalog["snapshots"])
    for key, snapshot in catalog["snapshots"].items():
        assert snapshot["repo"] == "vXofi/guardrails-speed-en-ru"
        assert snapshot["remote_path"] == f"snapshots/{key}"
        assert snapshot["revision"] == "cfba7373eda9ec65f59a48d50e15f866c0572b6c"
    for name, doc in documents.items():
        snapshot = catalog["snapshots"][catalog["presets"][name]]
        assert len(snapshot["manifest_sha256"]) == 64
        assert doc["data"]["manifest_sha256"] == snapshot["manifest_sha256"]
    expected = {
        "laya": "73f269117e6c5c72a4cc6c71f9fccfee8757acdb8ff4e66ea2459d9d2d54f900",
        "shield": "e2388826355ddf5122d7ded538827a5c575ef6feac31b512c471a1d6bb4d3e7b",
    }
    for name, identity in expected.items():
        assert preparation_identity(documents[name]["baseline"]) == identity
