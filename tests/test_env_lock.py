"""Focused CPU-only resolver contracts; never import torch or create a venv."""
import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from u1_benchmark import env_lock
from u1_benchmark.environment import setup_lock


def package(name="demo", version="1.0", **extra):
    return {"name": name, "version": version,
            "url": f"https://files.pythonhosted.org/{name}-{version}-py3-none-any.whl",
            "sha256": "a" * 64, "metadata_sha256": "b" * 64,
            "requires_python": ">=3.10", "requires_dist": [], "provides_extra": [], **extra}


def lock():
    protected = [dict(p, metadata_sha256="b" * 64, requires_python=">=3.10",
                      requires_dist=[], provides_extra=[])
                 for p in env_lock.read(env_lock.CANONICAL_LOCK)["packages"]
                 if env_lock.immutable(p["name"])]
    packages = [package(), *protected]
    return {"format_version": 2, "status": "resolved", "target_environment": env_lock.TARGET,
            "packages": packages, "package_count": len(packages),
            "root_requirements": [p["name"] + "==" + p["version"] for p in packages],
            "target_marker_closure_verified": True, "wheel_metadata_verified": True,
            "immutable_stack": env_lock.protected_stack(packages),
            "immutable_stack_lock_sha256": env_lock.sha(env_lock.CANONICAL_LOCK),
            "run": "test", "profile": "custom"}


def test_valid_lock_and_wheel_tags():
    env_lock.validate_lock(lock())
    with pytest.raises(ValueError):
        env_lock.validate_lock(dict(lock(), run="test\n--extra-index-url"))
    with pytest.raises(ValueError):
        env_lock.artifact(package(url="https://files.pythonhosted.org/\ndemo-1.0-py3-none-any.whl"))
    row = package()
    row["url"] = "https://files.pythonhosted.org/demo-1.0-cp313-cp313-win_amd64.whl"
    with pytest.raises(ValueError, match="tags"):
        env_lock.artifact(row)


@pytest.mark.parametrize("field,value", [("sha256", "bad"), ("url", "https://evil.test/demo.whl"),
                                        ("requires_python", ">=3.14"), ("metadata_sha256", "")])
def test_invalid_artifacts(field, value):
    value_lock = lock()
    value_lock["packages"][0][field] = value
    with pytest.raises(ValueError):
        env_lock.validate_lock(value_lock)


def test_extras_linux_markers_and_reverse_dependencies():
    rows = [package("root", requires_dist=['child[feature]>=1; sys_platform == "linux"',
                                          'missing; sys_platform == "win32"']),
            package("child", provides_extra=["feature"],
                    requires_dist=['leaf==1.0; extra == "feature"']), package("leaf")]
    env_lock.closure(rows, ["root==1.0"])
    rows[-1]["version"] = "2.0"
    with pytest.raises(ValueError, match="unsatisfied"):
        env_lock.closure(rows, ["root==1.0"])


def test_duplicate_unknown_extra_and_unrequested_rejected():
    for rows, roots in [([package(), package()], ["demo"]),
                        ([package()], ["demo[missing]"]),
                        ([package(), package("other")], ["demo"])]:
        with pytest.raises(ValueError):
            env_lock.closure(rows, roots)


def test_immutable_spec_and_explicit_allowlist(tmp_path):
    base = tmp_path / "base.json"
    base.write_text(json.dumps(lock()))
    spec = {"base_lock": str(base), "packages": {"demo": "demo==2"}}
    with pytest.raises(ValueError, match="explicitly"):
        env_lock.load_spec(spec)
    spec["allow_changes"] = ["demo"]
    assert "demo==2" in env_lock.load_spec(spec)[-1]
    spec["allow_changes"] = ["torch"]
    with pytest.raises(ValueError, match="immutable"):
        env_lock.load_spec(spec)


def test_not_ready_receipt_and_output_not_overwritten(tmp_path):
    base = tmp_path / "base.json"
    base.write_text(json.dumps(lock()))
    output = tmp_path / "resolve"
    with patch.object(env_lock, "target_host", return_value=False), patch.object(env_lock.subprocess, "run") as run:
        result = env_lock.resolve({"base_lock": str(base)}, output)
    assert result["status"] == "not_ready"
    assert result["diagnostic_code"] == "requires_linux_x86_64_cpython313"
    assert json.loads((output / "status.json").read_text()) == result
    run.assert_not_called()
    assert not (output / "lock.json").exists()
    with pytest.raises(FileExistsError):
        env_lock.resolve({"base_lock": str(base)}, output)


def test_setup_requires_fresh_directory_and_no_target_no_install(tmp_path):
    source = tmp_path / "lock.json"
    source.write_text(json.dumps(lock()))
    with patch.object(env_lock, "target_host", return_value=False), patch("subprocess.run") as run:
        result = setup_lock(tmp_path / "environment", source)
    assert (tmp_path / "environment/setup/lock.json").read_bytes() == source.read_bytes()
    assert result["status"] == "not_ready"
    run.assert_not_called()
    with pytest.raises(ValueError, match="Fresh"):
        setup_lock(tmp_path / "environment", source)


def test_immutable_stack_tampering():
    value = copy.deepcopy(lock())
    value["immutable_stack"] = {"torch": {"version": "wrong"}}
    with pytest.raises(ValueError, match="Immutable"):
        env_lock.validate_lock(value)


def test_nandi_resolved_profile_is_the_audited_two_package_delta(tmp_path):
    from u1_benchmark.environment import expected_lock, rtx_requirements
    folder = env_lock.CANONICAL_LOCK.parent
    original = env_lock.read(env_lock.CANONICAL_LOCK)
    named = tmp_path / "named"
    env_lock.write(named / "setup/profile.json", {"profile": "team-nandi"})
    manifest = env_lock.validate_lock(expected_lock(named))
    assert manifest["source_install_report_sha256"] == original["source_install_report_sha256"]
    assert manifest["base_lock_sha256"] == env_lock.sha(env_lock.CANONICAL_LOCK)
    assert manifest["spec_sha256"] == env_lock.digest(env_lock.read(folder / "nandi_tf540.spec.json"))
    assert rtx_requirements(manifest) == (folder / "team_nandi.lock.txt").read_text()
    old = env_lock.inventory(original["packages"])
    current = env_lock.inventory(manifest["packages"])
    assert old.keys() == current.keys()
    assert {name: row["version"] for name, row in current.items() if
            any(row[k] != old[name][k] for k in ("url", "sha256", "version"))} == {
        "tokenizers": "0.22.2", "transformers": "5.4.0"}
    with patch.object(env_lock, "target_host", return_value=False):
        custom = tmp_path / "custom"
        setup_lock(custom, folder / "team_nandi.lock.json")
        assert expected_lock(custom) == manifest


def test_reuse_only_exact_install_report_and_matching_artifacts(tmp_path, monkeypatch):
    report = tmp_path / "install.json"
    row = package()
    item = {"metadata": {"name": "demo", "version": "1.0", "requires_dist": ["dep>=1"]},
            "download_info": {"url": row["url"], "archive_info": {"hashes": {"sha256": row["sha256"]}}}}
    env_lock.write(report, {"install": [item]})
    base = {"packages": [row], "source_install_report_sha256": env_lock.sha(report)}
    canonical = tmp_path / "base.json"
    env_lock.write(canonical, base)
    monkeypatch.setattr(env_lock, "CANONICAL_LOCK", canonical)
    assert env_lock.verified_metadata(report, base)["demo"]["requires_dist"] == ["dep>=1"]
    row["sha256"] = "b" * 64
    assert not env_lock.verified_metadata(report, base)
    env_lock.write(report, {"install": []})
    with pytest.raises(ValueError, match="Unrecognized"):
        env_lock.verified_metadata(report, base)


def test_self_asserted_protected_stack_and_custom_base_rejected(tmp_path):
    value = lock()
    torch = next(p for p in value["packages"] if p["name"] == "torch")
    torch["sha256"] = "c" * 64
    value["immutable_stack"] = env_lock.protected_stack(value["packages"])
    with pytest.raises(ValueError, match="canonical"):
        env_lock.validate_lock(value)
    base = tmp_path / "forged.json"
    base.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="canonical"):
        env_lock.load_spec({"base_lock": str(base)})


def test_all_canonical_rtx_artifacts_and_plain_linux_wheels_are_accepted():
    for row in env_lock.read(env_lock.CANONICAL_LOCK)["packages"]:
        env_lock.artifact(row)
    env_lock.artifact(package(url="https://files.pythonhosted.org/demo-1.0-cp313-cp313-linux_x86_64.whl"))
    with pytest.raises(ValueError, match="tags"):
        env_lock.artifact(package(url="https://files.pythonhosted.org/demo-1.0-cp313-cp313-linux_aarch64.whl"))


def test_pip_inputs_use_original_hashed_urls_for_unchanged_and_nvidia():
    base = env_lock.read(env_lock.CANONICAL_LOCK)
    roots = [p["name"] + "==" + p["version"] for p in base["packages"]]
    roots = ["transformers==5.4.0" if r.startswith("transformers==") else r for r in roots]
    inputs = env_lock.resolver_requirements(base, roots, {"transformers": "transformers==5.4.0"})
    assert "transformers==5.4.0" in inputs
    for row in base["packages"]:
        if row["name"] != "transformers":
            assert f"{row['name']} @ {row['url']}#sha256={row['sha256']}" in inputs
    assert any(r.startswith("nvidia-cudnn-cu13 @ https://") for r in inputs)


def test_saved_custom_lock_routes_without_named_profile_replacement(tmp_path):
    from u1_benchmark.environment import expected_lock, profile
    setup = tmp_path / "setup"
    setup.mkdir()
    (setup / "profile.json").write_text(json.dumps({"profile": "custom", "custom_lock": True}))
    (setup / "lock.json").write_text(json.dumps(lock()))
    assert profile(tmp_path) == "custom"
    assert expected_lock(tmp_path) == lock()


def test_resolver_round_trip_preserves_artifact_urls_and_canonical_anchor(tmp_path):
    base = lock()
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(base))
    observed = []
    def pip(command, **kwargs):
        inputs = Path(command[command.index("-r") + 1]).read_text().splitlines()
        observed.extend(inputs)
        rows = []
        for p in base["packages"]:
            row = package(version="2.0") if p["name"] == "demo" else p
            rows.append({"metadata": {"name": row["name"], "version": row["version"]},
                         "download_info": {"url": row["url"], "archive_info": {
                             "hashes": {"sha256": row["sha256"]}}}})
        Path(command[command.index("--report") + 1]).write_text(json.dumps({"install": rows}))
    def metadata(row, folder):
        row.update(metadata_sha256="b" * 64, requires_python=">=3.10",
                   requires_dist=[], provides_extra=[])
    with patch.object(env_lock, "target_host", return_value=True), patch.object(
            env_lock.subprocess, "run", side_effect=pip), patch.object(
            env_lock, "_download_metadata", side_effect=metadata):
        result = env_lock.resolve({"base_lock": str(base_path), "allow_changes": ["demo"],
                                  "packages": {"demo": "demo==2.0"}}, tmp_path / "resolved")
    assert result["status"] == "resolved"
    env_lock.validate_lock(env_lock.read(result["lock_path"]))
    assert "demo==2.0" in observed
    for row in base["packages"][1:]:
        assert f"{row['name']} @ {row['url']}#sha256={row['sha256']}" in observed


def test_missing_canonical_protected_package_is_rejected():
    value = lock()
    value["packages"] = [p for p in value["packages"] if p["name"] != "nvidia-cudnn-cu13"]
    value["package_count"] = len(value["packages"])
    value["immutable_stack"] = env_lock.protected_stack(value["packages"])
    with pytest.raises(ValueError, match="canonical"):
        env_lock.validate_lock(value)
