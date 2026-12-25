"""CPU-only orchestration tests; no installer or GPU runtime is executed."""

import json
import shlex
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import pytest

from guardrail_tuner import model_env as env

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(env, "_root", lambda: ROOT)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return json.loads((ROOT / "configs/v4/koala.json").read_text())


@pytest.fixture
def installer(monkeypatch):
    calls = []
    monkeypatch.setattr(env, "_installer", lambda root: "/trusted/python3.13")

    def run(command, root, timeout=120):
        assert root == ROOT
        assert Path(command[2]).is_absolute()
        assert command[1] == "-I"
        if command[3] == "verify":
            return
        assert command[3] == "install"
        calls.append(command)
        directory, lock = Path(command[4]), Path(command[5])
        assert directory.is_dir() and not any(directory.iterdir())
        (directory / "venv/bin").mkdir(parents=True)
        (directory / "venv/bin/python").touch()
        (directory / "setup").mkdir()
        (directory / "setup/lock.json").write_bytes(lock.read_bytes())
        (directory / "setup/status.json").write_text(
            json.dumps(
                {"status": "installed", "lock_sha256": command[7], "inventory_verified": True}
            )
        )
        (directory / "setup/profile.json").write_text(
            json.dumps({"profile": command[6], "custom_lock": command[8] == "custom"})
        )

    monkeypatch.setattr(env, "_run", run)
    return calls


def test_missing_does_not_install_or_create_cache(setup, tmp_path, monkeypatch):
    monkeypatch.setattr(env, "_installer", lambda _: pytest.fail("installation attempted"))
    original = deepcopy(setup)
    with pytest.raises(env.EnvironmentError, match="--setup-env") as error:
        env.resolve_environment(setup)
    assert error.value.code == "environment_missing"
    assert "--setup-env" in error.value.action
    assert str(tmp_path) not in str(error.value)
    assert setup == original
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    "command,options,retry",
    [
        ("eval", ["--quiet", "--debug", "--baseline-ref", "base sample.zip"], True),
        (
            "serve",
            [
                "--host",
                "localhost",
                "--port",
                "9123",
                "--queue-size",
                "3",
                "--timeout",
                "51",
                "--load-timeout",
                "90",
                "--inference-timeout",
                "15",
            ],
            True,
        ),
        ("serve", ["--warmup-text", "PRIVATE"], False),
        ("serve", ["--warmup-text", ""], False),
        ("run", ["--text", "PRIVATE"], False),
        ("run", ["--messages", "PRIVATE.json"], False),
        ("run", [], False),
    ],
)
def test_setup_hints_preserve_options_without_echoing_input(
    setup, tmp_path, monkeypatch, capsys, command, options, retry
):
    from guardrail_tuner import cli, u1_bridge
    from u1_benchmark import cli_events

    path = tmp_path / "plan with spaces.json"
    path.write_text(json.dumps(u1_bridge.make_plan(setup, {"rule_features": {}})))
    flags = (
        ["--output", str(tmp_path / "result")] if command == "eval" else ["--variant", "baseline"]
    )
    monkeypatch.setattr(cli_events, "persist", lambda *_: None)
    monkeypatch.setattr("sys.argv", ["gt", command, "--config", str(path), *flags, *options])
    with pytest.raises(SystemExit) as error:
        cli.main()
    captured = capsys.readouterr()
    assert error.value.code == 1 and "PRIVATE" not in captured.out + captured.err
    result = json.loads(captured.out)
    assert result["code"] == "environment_missing"
    if not retry:
        assert "setup_command" not in result and "--setup-env" in result["action"]
        return
    args = shlex.split(result["setup_command"])
    assert args[:2] == ["gt", command] and args.count("--setup-env") == 1
    assert args[args.index("--config") + 1] == str(path.resolve())
    for key in flags[::2]:
        assert args[args.index(key) + 1] == flags[flags.index(key) + 1]
    if command == "serve":
        for key, expected in zip(options[::2], options[1::2], strict=True):
            actual = args[args.index(key) + 1]
            assert actual == expected if key == "--host" else float(actual) == float(expected)
    else:
        assert "--quiet" in args and "--debug" in args
        assert args[args.index("--baseline-ref") + 1] == str(Path(options[-1]).resolve())


def test_uninstallable_environment_has_no_retry_command(setup, tmp_path, monkeypatch, capsys):
    from guardrail_tuner import cli, u1_bridge
    from u1_benchmark import cli_events

    setup["environment"] = str(tmp_path / "missing")
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(u1_bridge.make_plan(setup, {"rule_features": {}})))
    monkeypatch.setattr(cli_events, "persist", lambda *_: None)
    monkeypatch.setattr("sys.argv", ["gt", "eval", "--config", str(path), "--output", "unused"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    result = json.loads(capsys.readouterr().out)
    assert error.value.code == 1 and result["code"] == "environment_missing"
    assert "setup_command" not in result and "environment_lock" in result["action"]


def test_unresolvable_retry_path_keeps_original_error(setup, tmp_path, monkeypatch, capsys):
    from guardrail_tuner import cli, u1_bridge
    from u1_benchmark import cli_events

    path = tmp_path / "plan.json"
    path.write_text(json.dumps(u1_bridge.make_plan(setup, {"rule_features": {}})))
    monkeypatch.setattr(cli_events, "persist", lambda *_: None)
    monkeypatch.setattr(
        "sys.argv",
        [
            "gt",
            "eval",
            "--config",
            str(path),
            "--output",
            str(tmp_path / "eval"),
            "--baseline-ref",
            "~missing-gt-user-01c9b70e/ref.zip",
        ],
    )
    with pytest.raises(SystemExit) as failure:
        cli.main()
    shown = json.loads(capsys.readouterr().out)
    assert failure.value.code == 1 and shown["code"] == "environment_missing"
    assert "setup_command" not in shown and "--setup-env" in shown["action"]


def test_setup_reuse_and_roundtrip(setup, installer):
    original = deepcopy(setup)
    resolved = env.resolve_environment(setup, setup=True)
    assert setup == original
    assert resolved["baseline"] == setup["baseline"]
    directory = Path(resolved["environment"])
    assert directory.is_absolute()
    assert directory.name.endswith("-linux-x86_64-cp313")
    assert "environment_lock" not in resolved
    assert (directory / "setup/lock.json").read_bytes() == (
        ROOT / "env/team_rtx.lock.json"
    ).read_bytes()
    assert env.resolve_environment(setup) == resolved
    assert env.resolve_environment(resolved) == resolved
    assert len(installer) == 1


def test_standalone_shape(setup, installer):
    config = {"variant": setup["baseline"], "environment": setup["environment"]}
    resolved = env.resolve_environment(config, setup=True)
    assert set(resolved) == {"variant", "environment"}
    assert resolved["variant"] == config["variant"]


@pytest.mark.parametrize("setup_flag", [True, False])
def test_explicit_cpu_environment_preserved(setup, tmp_path, setup_flag):
    directory = tmp_path / "custom"
    (directory / "venv/bin").mkdir(parents=True)
    (directory / "venv/bin/python").touch()
    setup["environment"] = str(directory)
    assert env.resolve_environment(setup, setup=setup_flag) == setup


def test_unknown_model_cannot_select_profile(setup, installer):
    setup["baseline"]["weights"]["repo"] = "not/a-trusted-preset"
    with pytest.raises(env.EnvironmentError, match="Explicit environment missing"):
        env.resolve_environment(setup, setup=True)
    assert not installer


@pytest.mark.parametrize(
    "preset,lock_name",
    [
        ("accuknox", "team_d3"),
        ("opir_large", "team_gliclass"),
        ("nandi", "team_nandi"),
        ("promptguard", "team_rtx"),
    ],
)
def test_trusted_profiles(setup, installer, preset, lock_name):
    config = json.loads((ROOT / "configs/v4" / (preset + ".json")).read_text())
    resolved = env.resolve_environment(config, setup=True)
    from u1_benchmark.v4_evidence import check_requested_lock

    check_requested_lock(resolved)
    check_requested_lock(env.resolve_environment(resolved))
    assert env._sha(Path(resolved["environment"]) / "setup/lock.json") == env._sha(
        ROOT / "env" / (lock_name + ".lock.json")
    )


def test_changed_lock_never_repairs(setup, installer):
    resolved = env.resolve_environment(setup, setup=True)
    saved = Path(resolved["environment"]) / "setup/lock.json"
    saved.write_text("{}")
    with pytest.raises(env.EnvironmentError, match="lock differs"):
        env.resolve_environment(setup, setup=True)
    with pytest.raises(env.EnvironmentError, match="lock differs"):
        env.resolve_environment(resolved)
    assert saved.read_text() == "{}"
    assert len(installer) == 1


def test_inventory_failure_never_repairs(setup, installer, monkeypatch):
    env.resolve_environment(setup, setup=True)

    def fail(*args, **kwargs):
        raise env.EnvironmentError("inventory mismatch")

    monkeypatch.setattr(env, "_run", fail)
    with pytest.raises(env.EnvironmentError, match="inventory mismatch"):
        env.resolve_environment(setup, setup=True)
    assert len(installer) == 1


def test_failed_install_is_not_published(setup, installer, monkeypatch, tmp_path):
    original_run = env._run

    def fail(command, *args, **kwargs):
        original_run(command, *args, **kwargs)
        if command[3] == "install":
            raise env.EnvironmentError("interrupted")

    monkeypatch.setattr(env, "_run", fail)
    with pytest.raises(env.EnvironmentError, match="interrupted"):
        env.resolve_environment(setup, setup=True)
    assert not list((tmp_path / "cache").rglob("venv"))
    monkeypatch.setattr(env, "_run", original_run)
    assert Path(env.resolve_environment(setup, setup=True)["environment"]).is_dir()


def test_two_first_launches_install_once(setup, installer, monkeypatch):
    original_run = env._run
    entered = threading.Event()

    def slow(command, *args, **kwargs):
        if command[3] == "install":
            entered.set()
            time.sleep(0.05)
        return original_run(command, *args, **kwargs)

    monkeypatch.setattr(env, "_run", slow)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(env.resolve_environment, setup, setup=True)
        assert entered.wait(5)
        second = pool.submit(env.resolve_environment, setup, setup=True)
        assert first.result() == second.result()
    assert len(installer) == 1


def test_symlink_environment_rejected(setup, installer, tmp_path):
    resolved = env.resolve_environment(setup, setup=True)
    directory = Path(resolved["environment"])
    moved = tmp_path / "moved"
    directory.rename(moved)
    directory.symlink_to(moved, target_is_directory=True)
    with pytest.raises(env.EnvironmentError, match="unsafe"):
        env.resolve_environment(setup, setup=True)
    assert len(installer) == 1


@pytest.mark.parametrize("explicit", [False, True])
def test_lock_hash_checked_before_install(setup, installer, tmp_path, explicit):
    if explicit:
        setup["environment"] = str(tmp_path / "explicit")
    setup["environment_lock"] = {"path": str(ROOT / "env/team_rtx.lock.json"), "sha256": "0" * 64}
    with pytest.raises(env.EnvironmentError, match="SHA256"):
        env.resolve_environment(setup, setup=True)
    assert not installer


def test_incomplete_environment_not_reused(setup, installer):
    resolved = env.resolve_environment(setup, setup=True)
    (Path(resolved["environment"]) / "setup/status.json").write_text('{"status":"not_ready"}')
    with pytest.raises(env.EnvironmentError, match="incomplete"):
        env.resolve_environment(setup, setup=True)
    assert len(installer) == 1


def test_platform_rejected_before_install(monkeypatch):
    monkeypatch.setattr(env.platform, "system", lambda: "Darwin")
    with pytest.raises(env.EnvironmentError, match="Linux"):
        env._installer(ROOT)


@pytest.fixture
def installer_probes(monkeypatch):
    monkeypatch.setattr(env.platform, "system", lambda: "Linux")
    monkeypatch.setattr(env.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(env.sys, "executable", "/cli/python")
    monkeypatch.setattr(env.sys, "_base_executable", "/base/python", raising=False)
    searches = []

    def which(name, *, path):
        searches.append((name, path))
        return "/usr/bin/python3.13" if path == "/usr/bin" else None

    monkeypatch.setattr(env.shutil, "which", which)
    return searches


@pytest.mark.parametrize("selected", ["/cli/python", "/base/python", "/usr/bin/python3.13"])
def test_installer_probes_alternatives_without_install(installer_probes, monkeypatch, selected):
    calls = []

    def run(command, root, timeout=120):
        calls.append(command)
        assert root == ROOT
        assert command[1:3] == ["-I", "-B"]
        if command[3] == "-c":
            assert "import sys, platform, pip, venv" in command[4]
            assert "sys.implementation.name == 'cpython'" in command[4]
            assert "sys.version_info[:2] == (3, 13)" in command[4]
            assert "sys.platform == 'linux'" in command[4]
            assert "platform.machine() == 'x86_64'" in command[4]
            assert "venv.EnvBuilder" in command[4]
            if command[0] != selected:
                raise env.EnvironmentError("pip absent or incompatible interpreter")
        else:
            assert command[3:] == [
                "-m",
                "pip",
                "--isolated",
                "--disable-pip-version-check",
                "--python",
                selected,
                "--version",
            ]

    monkeypatch.setattr(env, "_run", run)
    assert env._installer(ROOT) == selected
    order = ["/cli/python", "/base/python", "/usr/bin/python3.13"]
    assert [command[0] for command in calls] == order[: order.index(selected) + 1] + [selected]
    assert installer_probes == [
        ("python3.13", "/usr/local/bin"),
        ("python3.13", "/usr/bin"),
        ("python3.13", "/bin"),
    ]


def test_installer_skips_pip_without_python_option(installer_probes, monkeypatch):
    calls = []

    def run(command, root, timeout=120):
        calls.append(command)
        if command[0] == "/cli/python" and command[3] == "-m":
            raise env.EnvironmentError("old pip has no --python")

    monkeypatch.setattr(env, "_run", run)
    assert env._installer(ROOT) == "/base/python"
    assert [command[0] for command in calls] == [
        "/cli/python",
        "/cli/python",
        "/base/python",
        "/base/python",
    ]


def test_installer_exhausted_is_actionable_and_deduplicated(installer_probes, monkeypatch):
    monkeypatch.setattr(env.sys, "_base_executable", "/cli/python")
    calls = []

    def run(command, root, timeout=120):
        calls.append(command)
        raise env.EnvironmentError("private probe diagnostics")

    monkeypatch.setattr(env, "_run", run)
    with pytest.raises(env.EnvironmentError, match="venv and pip --python") as error:
        env._installer(ROOT)
    assert error.value.code == "environment_setup_failed"
    assert "--setup-env" in error.value.action
    assert "/usr/bin" in error.value.action
    assert "no existing venv was changed" in str(error.value)
    assert "private" not in str(error.value)
    assert [command[0] for command in calls] == ["/cli/python", "/usr/bin/python3.13"]


def test_subprocess_isolation(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", "untrusted")
    monkeypatch.setenv("PYTHONHOME", "untrusted")
    monkeypatch.setenv("VIRTUAL_ENV", "untrusted")
    calls = []
    monkeypatch.setattr(env.subprocess, "run", lambda command, **kwargs: calls.append(kwargs))
    env._run(["python", "-I"], tmp_path)
    assert calls[0]["cwd"] == tmp_path
    assert not {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"} & calls[0]["env"].keys()
    assert calls[0]["env"]["PYTHONNOUSERSITE"] == "1"


def test_subprocess_errors_are_actionable(monkeypatch):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "python", stderr="private diagnostics")

    monkeypatch.setattr(env.subprocess, "run", fail)
    with pytest.raises(env.EnvironmentError, match="no existing venv was changed") as error:
        env._run(["python"], ROOT)
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "preset,lock_name,origin",
    [
        ("koala", "team_rtx", "bundled"),
        ("accuknox", "team_d3", "bundled"),
        ("opir_large", "team_gliclass", "bundled"),
        # An explicitly supplied v2 lock still follows the custom lock path.
        ("nandi", "team_nandi", "custom"),
    ],
)
@pytest.mark.parametrize("standalone", [False, True])
def test_preset_lock_explicit_path(
    setup, installer, tmp_path, monkeypatch, preset, lock_name, origin, standalone
):
    config = json.loads((ROOT / "configs/v4" / (preset + ".json")).read_text())
    if standalone:
        config = {"variant": config["baseline"]}
    lock = tmp_path / "audited.json"
    lock.write_bytes((ROOT / "env" / (lock_name + ".lock.json")).read_bytes())
    directory = tmp_path / "explicit"
    config["environment"] = str(directory)
    config["environment_lock"] = {"path": str(lock), "sha256": env._sha(lock)}
    original = deepcopy(config)
    monkeypatch.setenv("GT_BUILTIN_ENV", str(tmp_path / "image"))
    monkeypatch.setenv("GT_BUILD_ENV", str(tmp_path / "build"))
    monkeypatch.setattr(env, "_cache", lambda _: pytest.fail("managed cache selected"))

    result = env.resolve_environment(config, setup=True)

    assert config == original
    assert result["environment"] == str(directory)
    assert result["environment_lock"] == {
        "path": str(directory / "setup/lock.json"),
        "sha256": config["environment_lock"]["sha256"],
    }
    profile = lock_name.replace("_", "-")
    assert json.loads((directory / "setup/profile.json").read_text()) == {
        "profile": profile,
        "custom_lock": origin == "custom",
    }
    assert env.resolve_environment(config) == result
    assert env.resolve_environment(result) == result
    (directory / "setup/ready.json").unlink()
    assert env.resolve_environment(result) == result
    assert len(installer) == 1
    assert installer[0][4] == directory
    assert installer[0][6:9] == [profile, config["environment_lock"]["sha256"], origin]


def test_bundled_v1_lock_explicit_missing_without_setup(setup, installer, tmp_path, monkeypatch):
    directory = tmp_path / "explicit"
    lock = ROOT / "env/team_rtx.lock.json"
    setup["environment"] = str(directory)
    setup["environment_lock"] = {"path": str(lock), "sha256": env._sha(lock)}
    monkeypatch.setenv("GT_BUILTIN_ENV", str(tmp_path / "image"))
    monkeypatch.setattr(env, "_cache", lambda _: pytest.fail("managed cache selected"))

    with pytest.raises(env.EnvironmentError, match="--setup-env") as failure:
        env.resolve_environment(setup)

    assert failure.value.code == "environment_missing"
    assert not installer
    assert not directory.exists()
    assert not (tmp_path / "cache").exists()


@pytest.fixture
def legacy_environment(setup, tmp_path):
    lock = ROOT / "env/team_rtx.lock.json"
    checksum = env._sha(lock)
    directory = tmp_path / (checksum + "-linux-x86_64-cp313")
    (directory / "venv/bin").mkdir(parents=True)
    (directory / "venv/bin/python").touch()
    (directory / "setup").mkdir()
    (directory / "setup/lock.json").write_bytes(lock.read_bytes())
    (directory / "setup/profile.json").write_text(json.dumps({"profile": "team-rtx"}))
    (directory / "setup/status.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "profile": "team-rtx",
                "cuda_primitive_passed": True,
                "lock_sha256": checksum,
            }
        )
    )
    setup["environment"] = str(directory)
    setup["environment_lock"] = {"path": str(lock), "sha256": checksum}
    return setup


@pytest.mark.parametrize("route", ["cached", "declared", "explicit"])
def test_existing_legacy_receipt_reverified(legacy_environment, installer, monkeypatch, route):
    config = legacy_environment
    directory = Path(config["environment"])
    if route == "explicit":
        directory = directory.rename(directory.with_name("explicit"))
        config["environment"] = str(directory)
    elif route == "cached":
        config.pop("environment_lock")
    calls = []
    original_run = env._run

    def run(command, *args, **kwargs):
        calls.append(command)
        return original_run(command, *args, **kwargs)

    monkeypatch.setattr(env, "_run", run)
    result = env.resolve_environment(config)
    assert result["environment"] == str(directory)
    assert len(calls) == 1 and calls[0][3] == "verify"
    assert calls[0][4:6] == [directory, directory / "setup/lock.json"]
    assert not (directory / "setup/ready.json").exists()
    assert not installer


@pytest.mark.parametrize(
    "tamper",
    ["status", "profile", "cuda", "sha", "saved_lock", "saved_profile", "marker", "bundled"],
)
def test_legacy_receipt_mismatch_rejected(legacy_environment, installer, monkeypatch, tamper):
    config = legacy_environment
    directory = Path(config["environment"])
    folder = directory / "setup"
    state = json.loads((folder / "status.json").read_text())
    if tamper in {"status", "profile", "cuda", "sha"}:
        field, value = {
            "status": ("status", "failed"),
            "profile": ("profile", "team-d3"),
            "cuda": ("cuda_primitive_passed", False),
            "sha": ("lock_sha256", "0" * 64),
        }[tamper]
        state[field] = value
        (folder / "status.json").write_text(json.dumps(state))
    elif tamper == "saved_lock":
        (folder / "lock.json").write_text("{}")
    elif tamper == "saved_profile":
        (folder / "profile.json").write_text(json.dumps({"profile": "team-d3"}))
    elif tamper == "marker":
        (folder / "ready.json").write_text(
            json.dumps({"path": str(directory), "sha256": config["environment_lock"]["sha256"]})
        )
    else:
        data = json.loads((folder / "lock.json").read_text())
        data["run"] = "not-the-bundled-lock"
        (folder / "lock.json").write_text(json.dumps(data))
        directory = directory.rename(directory.with_name("explicit"))
        config["environment"] = str(directory)
        config["environment_lock"] = {
            "path": str(directory / "setup/lock.json"),
            "sha256": env._sha(directory / "setup/lock.json"),
        }
    monkeypatch.setattr(env, "_run", lambda *a, **kw: pytest.fail("verification attempted"))
    with pytest.raises(env.EnvironmentError):
        env.resolve_environment(config, setup=True)
    assert not installer
    assert directory.exists()


def test_legacy_receipt_still_checks_live_inventory(legacy_environment, installer, monkeypatch):
    def fail(command, *args, **kwargs):
        assert command[3] == "verify"
        raise env.EnvironmentError("inventory mismatch")

    monkeypatch.setattr(env, "_run", fail)
    with pytest.raises(env.EnvironmentError, match="inventory mismatch"):
        env.resolve_environment(legacy_environment)
    assert not installer


def test_fresh_v1_install_cannot_use_legacy_receipt(setup, installer, tmp_path, monkeypatch):
    lock = ROOT / "env/team_rtx.lock.json"
    directory = tmp_path / "fresh"
    setup["environment"] = str(directory)
    setup["environment_lock"] = {"path": str(lock), "sha256": env._sha(lock)}
    original_run = env._run

    def run(command, *args, **kwargs):
        original_run(command, *args, **kwargs)
        if command[3] == "install":
            folder = Path(command[4]) / "setup"
            (folder / "profile.json").write_text(json.dumps({"profile": command[6]}))
            (folder / "status.json").write_text(
                json.dumps(
                    {
                        "status": "passed",
                        "profile": command[6],
                        "cuda_primitive_passed": True,
                        "lock_sha256": command[7],
                    }
                )
            )

    monkeypatch.setattr(env, "_run", run)
    with pytest.raises(env.EnvironmentError, match="incomplete"):
        env.resolve_environment(setup, setup=True)
    assert len(installer) == 1
    assert not directory.exists()


@pytest.mark.parametrize("mismatch", ["lock", "profile", "model", "presets"])
def test_bundled_v1_lock_explicit_mismatch_rejected(
    setup, installer, tmp_path, monkeypatch, mismatch
):
    from guardrail_tuner import u1_bridge

    lock = tmp_path / "audited.json"
    source = ROOT / "env" / ("team_d3.lock.json" if mismatch == "profile" else "team_rtx.lock.json")
    lock.write_bytes(source.read_bytes())
    if mismatch == "lock":
        data = json.loads(lock.read_text())
        data["run"] = "not-the-bundled-lock"
        lock.write_text(json.dumps(data))
    elif mismatch == "model":
        setup["baseline"]["weights"]["revision"] = "0" * 40
    elif mismatch == "presets":
        monkeypatch.setattr(u1_bridge, "_preset_documents", lambda _: {})
    directory = tmp_path / "explicit"
    setup["environment"] = str(directory)
    setup["environment_lock"] = {"path": str(lock), "sha256": env._sha(lock)}
    monkeypatch.setattr(env, "_ensure", lambda *a, **kw: pytest.fail("environment accessed"))

    with pytest.raises(env.EnvironmentError, match="Legacy lock differs from the trusted preset"):
        env.resolve_environment(setup, setup=True)

    assert not installer
    assert not directory.exists()
    assert not (tmp_path / "cache").exists()


def test_custom_v2_lock_explicit_path(setup, installer, tmp_path, monkeypatch):
    from test_env_lock import lock as custom_lock

    monkeypatch.setenv("GT_BUILTIN_ENV", str(tmp_path / "image"))
    monkeypatch.setattr(env, "_cache", lambda _: pytest.fail("managed cache selected"))
    lock = tmp_path / "custom.json"
    lock.write_text(json.dumps(custom_lock()))
    setup["environment"] = str(tmp_path / "explicit")
    setup["environment_lock"] = {"path": str(lock), "sha256": env._sha(lock)}
    result = env.resolve_environment(setup, setup=True)
    assert result["environment"] == setup["environment"]
    assert result["environment_lock"]["sha256"] == setup["environment_lock"]["sha256"]
    assert env.resolve_environment(result) == result
    assert len(installer) == 1


def test_custom_v2_lock_cannot_redirect_runtime_keyed_cache(
    setup, installer, tmp_path, monkeypatch
):
    from test_env_lock import lock as custom_lock

    lock = tmp_path / "custom.json"
    lock.write_text(json.dumps(custom_lock()))
    checksum = env._sha(lock)
    setup["environment"] = str(tmp_path / f"{checksum}-{'a' * 64}-linux-x86_64-cp313")
    setup["environment_lock"] = {"path": str(lock), "sha256": checksum}
    monkeypatch.setattr(env, "_cache", lambda _: pytest.fail("managed cache selected"))
    with pytest.raises(env.EnvironmentError, match="explicit environment path"):
        env.resolve_environment(setup, setup=True)
    assert not installer


@pytest.mark.parametrize("tamper", [None, "digest", "name", "lock", "status", "profile", "legacy"])
def test_custom_v2_lock_historical_path(setup, installer, tmp_path, monkeypatch, tamper):
    from test_env_lock import lock as custom_lock

    lock = tmp_path / "custom.json"
    lock.write_text(json.dumps(custom_lock()))
    checksum = env._sha(lock)
    directory = tmp_path / (checksum + "-linux-x86_64-cp313")
    setup["environment"] = str(directory)
    setup["environment_lock"] = {"path": str(lock), "sha256": checksum}
    monkeypatch.setenv("GT_BUILTIN_ENV", str(tmp_path / "image"))
    monkeypatch.setenv("GT_BUILD_ENV", str(tmp_path / "build"))
    monkeypatch.setattr(env, "_cache", lambda _: pytest.fail("managed cache selected"))
    result = env.resolve_environment(setup, setup=True)
    assert result["environment"] == str(directory)
    assert (directory / "setup/lock.json").read_bytes() == lock.read_bytes()
    (directory / "setup/ready.json").unlink()
    if tamper == "digest":
        result["environment_lock"]["sha256"] = "0" * 64
    elif tamper == "name":
        directory = directory.rename(directory.with_name("0" * 64 + "-linux-x86_64-cp313"))
        result["environment"] = str(directory)
        result["environment_lock"]["path"] = str(directory / "setup/lock.json")
    elif tamper == "lock":
        data = json.loads(lock.read_text())
        data["wheel_metadata_verified"] = False
        lock.write_text(json.dumps(data))
        result["environment_lock"] = {"path": str(lock), "sha256": env._sha(lock)}
    elif tamper == "status":
        (directory / "setup/status.json").write_text(
            json.dumps({"status": "installed", "lock_sha256": checksum})
        )
    elif tamper == "profile":
        (directory / "setup/profile.json").write_text(
            json.dumps({"profile": "team-rtx", "custom_lock": True})
        )
    elif tamper == "legacy":
        (directory / "setup/profile.json").write_text(json.dumps({"profile": "custom"}))
        (directory / "setup/status.json").write_text(
            json.dumps(
                {
                    "status": "passed",
                    "profile": "custom",
                    "cuda_primitive_passed": True,
                    "lock_sha256": checksum,
                }
            )
        )
    if tamper:
        with pytest.raises(env.EnvironmentError):
            env.resolve_environment(result)
    else:
        assert env.resolve_environment(setup) == result
        assert env.resolve_environment(result) == result
    assert len(installer) == 1


def test_existing_cached_path_identity_checked(setup, installer):
    result = env.resolve_environment(setup, setup=True)
    directory = Path(result["environment"])
    result["environment"] = str(directory.with_name("0" * 64 + "-linux-x86_64-cp313"))
    with pytest.raises(env.EnvironmentError, match="identity differs"):
        env.resolve_environment(result)
    assert len(installer) == 1


def test_untrusted_preset_not_read(setup, installer, monkeypatch):
    from guardrail_tuner import u1_bridge

    calls = []

    def verified(root):
        calls.append(root)
        return {}

    monkeypatch.setattr(u1_bridge, "_preset_documents", verified)
    with pytest.raises(env.EnvironmentError, match="Explicit environment missing"):
        env.resolve_environment(setup, setup=True)
    assert calls == [ROOT]
    assert not installer


@pytest.mark.parametrize("name,profile", [("team_rtx", "team-rtx"), ("team_nandi", "team-nandi")])
def test_helper_uses_existing_tools_and_hash_only_install(tmp_path, monkeypatch, name, profile):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "model_env_worker", ROOT / "tools/model_env_worker.py"
    )
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    directory = tmp_path / "fresh"
    lock = ROOT / "env" / (name + ".lock.json")
    calls, checks = [], []
    monkeypatch.setattr(
        worker.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setattr(worker, "verify_python", lambda lock, python: checks.append(python))
    monkeypatch.setattr(
        sys,
        "argv",
        ["worker", "install", str(directory), str(lock), profile, env._sha(lock), "bundled"],
    )
    worker.main()
    assert "--without-pip" in calls[0][0]
    assert {"--isolated", "--no-deps", "--require-hashes", "--only-binary=:all:"} <= set(
        calls[1][0]
    )
    assert calls[2][0][-1] == "check"
    assert [options["timeout"] for _, options in calls] == [120, 3600, 120]
    assert all(options["cwd"] == ROOT for _, options in calls)
    assert checks == [directory / "venv/bin/python"]
    state = json.loads((directory / "setup/status.json").read_text())
    assert state["status"] == "installed" and state["inventory_verified"]
    assert state["gpu_checked"] is False
    from u1_benchmark.v4_evidence import check_requested_lock

    check_requested_lock({"environment": str(directory)})
    assert json.loads((directory / "setup/profile.json").read_text())["custom_lock"] is False
