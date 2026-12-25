"""Offline profile resolution: real wheel bytes, no index or installation."""

import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

from u1_benchmark import env_lock as api


@pytest.fixture
def index(tmp_path, monkeypatch):
    wheels, files, calls = [], {}, []

    def wheel(name, version, *dependencies, extra=None, python=">=3.10"):
        stem = name.replace("-", "_") + "-" + version
        url = "https://files.pythonhosted.org/" + stem + "-py3-none-any.whl"
        headers = [
            "Metadata-Version: 2.1",
            "Name: " + name,
            "Version: " + version,
            "Requires-Python: " + python,
            *["Requires-Dist: " + dep for dep in dependencies],
        ]
        if extra:
            headers.append("Provides-Extra: " + extra)
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr(stem + ".dist-info/METADATA", "\n".join(headers) + "\n\n")
        files[url] = data.getvalue()
        checksum = hashlib.sha256(files[url]).hexdigest()
        row = dict(name=name, version=version, url=url, sha256=checksum)
        wheels.append(row)
        return row

    def download(url, timeout):
        response = io.BytesIO(files[url])
        response.url = url
        return response

    def pip(command, **kwargs):
        assert {"--isolated", "--dry-run", "--no-deps", "--only-binary=:all:"} <= set(command)
        assert command[command.index("--index-url") + 1] == "https://pypi.org/simple"
        assert kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        req = Requirement(command[-1])
        assert not req.url
        calls.append(req)
        options = [r for r in wheels if r["name"] == req.name and r["version"] in req.specifier]
        if not options:
            return subprocess.CompletedProcess(command, 1)
        row = max(options, key=lambda r: Version(r["version"]))
        item = {
            # Never trust the report's dependency claims.
            "metadata": dict(name=row["name"], version=row["version"], requires_dist=["bogus"]),
            "download_info": {
                "url": row["url"],
                "archive_info": {"hashes": {"sha256": row["sha256"]}},
            },
        }
        api.write(Path(command[command.index("--report") + 1]), {"install": [item]})
        return subprocess.CompletedProcess(command, 0)

    nandi = api.read(api._profile_path("team-nandi"))
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "target_host", lambda: True)
    monkeypatch.setattr(api, "urlopen", download)
    monkeypatch.setattr(api.subprocess, "run", pip)
    api.write(api._profile_path("team-nandi"), nandi)
    base = [
        wheel("torch", "1"),
        wheel("transformers", "1", "tokenizers>=1"),
        wheel("tokenizers", "1"),
        wheel("unrelated", "1"),
        wheel("shared", "1"),
    ]
    api.write(api._profile_path("team-rtx"), {"packages": base})
    return wheel, files, calls


def resolve(tmp_path, packages, *, profile="team-rtx"):
    output = tmp_path / "result"
    state = api.resolve_delta(profile, packages, output)
    assert api.read(output / "status.json") == state
    if state["status"] != "resolved":
        assert not (output / "lock.json").exists()
        return state
    assert api.sha(state["lock_path"]) == state["lock_sha256"]
    return api.validate_lock(api.read(output / "lock.json"))


def test_transitive_delta_and_progress(tmp_path, index, capsys):
    wheel, _, calls = index
    wheel("transformers", "5.4.0", "tokenizers[fast]>=2", "shared>=1")
    wheel("tokenizers", "2", 'bridge; extra == "fast"', extra="fast")
    wheel("bridge", "1", 'codec; sys_platform == "linux"', 'other; sys_platform == "win32"')
    wheel("codec", "1", "shared>=2")
    wheel("shared", "2")
    wheel("unrelated", "2")
    lock = resolve(tmp_path, {"transformers": "==5.4.0"})
    assert lock["status"] == "resolved", lock
    assert {r["name"]: r["version"] for r in lock["packages"]} == {
        "transformers": "5.4.0",
        "tokenizers": "2",
        "bridge": "1",
        "codec": "1",
        "shared": "2",
        "unrelated": "1",
        "torch": "1",
    }
    assert not {"unrelated", "torch", "other", "bogus"} & {req.name for req in calls}
    assert capsys.readouterr().out.splitlines() == [
        "GT_PROGRESS " + json.dumps({"phase": "resolve", "completed": i}) for i in range(1, 11)
    ]


def test_first_pass_keeps_compatible_pins_and_backtracks_sdk(tmp_path, index):
    wheel, _, calls = index
    wheel("sdk", "2", "shared>=2")
    wheel("sdk", "1", "shared>=1")
    wheel("shared", "2")
    lock = resolve(tmp_path, {"sdk": ">=1"})
    rows = api.inventory(lock["packages"])
    assert rows["sdk"]["version"] == rows["shared"]["version"] == "1"
    assert [req.name for req in calls] == ["sdk", "sdk"]


def test_frozen_consumer_conflict(tmp_path, index):
    wheel, _, calls = index
    path = api._profile_path("team-rtx")
    base = api.read(path)
    base["packages"].append(wheel("consumer", "1", "tokenizers<2"))
    api.write(path, base)
    wheel("consumer", "2")
    wheel("transformers", "2", "tokenizers>=2")
    wheel("tokenizers", "2")
    state = resolve(tmp_path, {"transformers": "==2"})
    assert "conflict" in state["error"]
    assert "consumer" not in {req.name for req in calls}


def test_related_consumer_can_backtrack_if_its_own_pin_conflicts(tmp_path, index):
    wheel, _, _ = index
    path = api._profile_path("team-rtx")
    base = api.read(path)
    base["packages"].append(wheel("client", "1", "shared<2"))
    api.write(path, base)
    wheel("client", "2", "shared>=2")
    wheel("shared", "2")
    wheel("sdk", "1", "client>=1", "shared>=2")
    lock = resolve(tmp_path, {"sdk": "==1"})
    assert lock["status"] == "resolved", lock
    assert api.inventory(lock["packages"])["client"]["version"] == "2"


@pytest.mark.parametrize(
    "packages",
    [
        {},
        {"--index-url": "==1"},
        {"a/b": "==1"},
        {"tool[extra]": "==1"},
        {"tool": "==1\n--index-url https://example.test"},
        {"tool": "@ git+https://example.test/repo"},
        {"tool": "===/tmp/script.py"},
        {"tool": "==1; sys_platform == 'linux'"},
        {"tool": 3},
        {"my.sdk": "==1", "my_sdk": "==2"},
        {"Torch": "==2"},
        {"cuda_toolkit": ">=2"},
        {"nvidia-cudnn-cu13": ">=2"},
        {"triton": ">=2"},
    ],
)
def test_invalid_inputs_precede_network(tmp_path, packages, monkeypatch):
    monkeypatch.setattr(api, "target_host", lambda: True)
    monkeypatch.setattr(api, "_Wheels", lambda *_: pytest.fail("unexpected wheel access"))
    assert resolve(tmp_path, packages)["diagnostic_code"] == "resolution_failed"


def test_non_target_host_and_fresh_output(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "target_host", lambda: False)
    state = resolve(tmp_path, {"sdk": ">=1"})
    assert state["diagnostic_code"] == "requires_linux_x86_64_cpython313"
    with pytest.raises(FileExistsError):
        resolve(tmp_path, {"sdk": ">=1"})


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("hash", "Wheel hash mismatch"),
        ("source", "Unverified wheel"),
        ("tags", "tags"),
        ("metadata", "METADATA"),
        ("python", "incompatible"),
        ("direct", "Direct dependency"),
        ("arbitrary", "Arbitrary dependency"),
        ("protected", "conflict"),
        ("extra", "conflict"),
    ],
)
def test_invalid_candidate_fails_closed(tmp_path, index, failure, reason):
    wheel, files, calls = index
    dependencies = {
        "direct": ["other @ https://evil.test/other.whl"],
        "arbitrary": ["other===../script.py"],
        "protected": ["torch>=2"],
        "extra": ["torch[unknown]"],
    }
    python = ">=3.14" if failure == "python" else ">=3"
    row = wheel("sdk", "1", *dependencies.get(failure, []), python=python)
    if failure == "hash":
        files[row["url"]] += b"tampered"
    if failure == "source":
        row["url"] = "https://evil.test/sdk-1-py3-none-any.whl"
    if failure == "tags":
        row["url"] = row["url"].replace("py3-none-any", "cp313-cp313-win_amd64")
    if failure == "metadata":
        contents = io.BytesIO()
        with zipfile.ZipFile(contents, "w"):
            pass
        files[row["url"]] = contents.getvalue()
        row["sha256"] = hashlib.sha256(contents.getvalue()).hexdigest()
    result = resolve(tmp_path, {"sdk": "==1"})
    assert reason in result["error"]
    assert {req.name for req in calls} == {"sdk"}


@pytest.mark.parametrize("profile", ["team-rtx", "team-d3", "team-gliclass", "team-nandi"])
def test_real_profile_anchors_offline(tmp_path, monkeypatch, profile):
    path = api._profile_path(profile)
    base = api.read(path)["packages"]
    audited = api.inventory(api.read(api._profile_path("team-nandi"))["packages"])
    missing = set()

    def stub_missing(row, folder):
        # Only stand in for the few v1 artifacts without audited metadata on disk.
        missing.add(row["name"])
        row.update(
            metadata_sha256="a" * 64, requires_python="", provides_extra=[], requires_dist=[]
        )

    monkeypatch.setattr(api, "target_host", lambda: True)
    monkeypatch.setattr(api, "_download_metadata", stub_missing)
    monkeypatch.setattr(api, "_pip_candidate", lambda *_: pytest.fail("unexpected index query"))
    lock = resolve(tmp_path, {"transformers": ">=1"}, profile=profile)
    assert lock["status"] == "resolved", lock
    assert missing == {
        r["name"] for r in base if audited.get(r["name"], {}).get("sha256") != r["sha256"]
    }
    assert lock["immutable_stack_lock_sha256"] == api.sha(path)
    assert lock["immutable_stack"] == api.protected_stack(base)
    assert ("torchaudio" in lock["immutable_stack"]) == (profile != "team-d3")
    if profile == "team-d3":
        forged = dict(lock, immutable_stack_lock_sha256=api.sha(api.CANONICAL_LOCK))
        with pytest.raises(ValueError, match="built-in"):
            api.validate_lock(forged)
    api.inventory(lock["packages"])["torch"]["sha256"] = "b" * 64
    lock["immutable_stack"] = api.protected_stack(lock["packages"])
    with pytest.raises(ValueError, match="Immutable stack"):
        api.validate_lock(lock)


def test_reread_rejects_unrelated_substitution_and_user_base(tmp_path, index):
    wheel, _, _ = index
    wheel("sdk", "1")
    lock = resolve(tmp_path, {"sdk": "==1"})
    with pytest.raises(ValueError, match="built-in"):
        api.validate_lock(dict(lock, profile="custom", base_lock=str(tmp_path / "base.json")))
    rows = api.inventory(lock["packages"])
    rows["unrelated"].update(wheel("unrelated", "2"))
    with pytest.raises(ValueError, match="Unpermitted"):
        api.validate_lock(lock)
