"""Local checks only. No Docker daemon, registry access or credentials required."""

import importlib.util
import io
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKER = ROOT / "docker"
SPEC = importlib.util.spec_from_file_location("container_release", DOCKER / "release.py")
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)

REPO = {"id": 1, "owner": {"type": "Organization", "login": "Team", "id": 2}}
PACKAGE = {
    "owner": REPO["owner"],
    "name": "tuner",
    "package_type": "container",
    "repository": {"id": 1},
    "visibility": "private",
    "id": 3,
}
TAG = "v1.0.0"
DIGEST = "sha256:" + "a" * 64
VERSION = {"name": DIGEST, "metadata": {"container": {"tags": ["v0.9.0"]}}}
IMAGE_ID = "sha256:" + "b" * 64
TARGET = "ghcr.io/team/tuner:" + TAG


def registry(monkeypatch, package=PACKAGE, rows=(VERSION,)):
    monkeypatch.setattr(release, "get", lambda path, **kw: package)
    monkeypatch.setattr(release, "pages", lambda path: iter(rows))


PERSONAL = dict(REPO, owner=dict(REPO["owner"], type="User"))
LOOKUP = "/users/Team/packages/container/tuner"


def package_api(monkeypatch, responses, request_id=None):
    calls = []

    class Connection:
        def request(self, method, path, headers):
            assert method == "GET"
            calls.append(path)

        def getresponse(self):
            status, data = responses[len(calls) - 1]
            result = io.BytesIO(data if isinstance(data, bytes) else json.dumps(data).encode())
            result.status = status
            result.getheader = lambda key: request_id
            return result

        def close(self):
            pass

    monkeypatch.setattr(release.http.client, "HTTPSConnection", lambda *a, **kw: Connection())
    return calls


def test_personal_first_release_checks_only_named_package(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "test")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    calls = package_api(monkeypatch, [(404, {"message": "Package not found."})])
    release.check(PERSONAL, "tuner", TAG, "confirmed-free")
    with pytest.raises(SystemExit, match="authenticated registry"):
        release.check(PERSONAL, "tuner", TAG, "confirmed-free", pushed=DIGEST)
    assert calls == [LOOKUP]


@pytest.mark.parametrize(
    "status, data, error",
    [
        (200, PACKAGE, "unused package name"),
        (200, None, "Empty package response"),
        (404, {"message": "Not Found"}, "Ambiguous 404"),
        (404, {"message": "Unexpected response"}, "Ambiguous 404"),
        (404, [], "Ambiguous 404"),
        (404, b"private", "Invalid JSON"),
        (400, {"message": "private"}, "package lookup failed: HTTP 400"),
        (403, {}, "package lookup failed: HTTP 403"),
        (500, {}, "package lookup failed: HTTP 500"),
    ],
)
def test_personal_lookup_failure_stops_before_push(monkeypatch, status, data, error):
    commands = []

    def docker(cmd, **kwargs):
        commands.append(cmd[1])
        return subprocess.CompletedProcess(cmd, 0, stdout="")

    monkeypatch.setenv("GITHUB_EVENT_NAME", "release")
    monkeypatch.setenv("GITHUB_ACTOR", "test-actor")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("CHECKED_IMAGE_ID", IMAGE_ID)
    monkeypatch.setenv("GH_TOKEN", "private")
    monkeypatch.setattr(release.subprocess, "run", docker)
    request_id = "A0:B1:CD" if status == 400 else "private\n::error::"
    calls = package_api(monkeypatch, [(status, data)], request_id)
    with pytest.raises(SystemExit, match=error) as exc:
        release.publish(PERSONAL, "tuner", TAG, "confirmed-free", TARGET)
    assert ("A0:B1:CD" in str(exc.value)) == (status == 400)
    assert "private" not in str(exc.value)
    assert commands == ["tag", "login"]
    assert calls == [LOOKUP]


@pytest.mark.parametrize(
    "status, data, error",
    [
        (200, [], None),
        (200, [{"name": "TuNeR"}], "Conflict in package listing"),
        (200, [{"name": None}], "Invalid package listing entry"),
        (400, {}, "package listing page 2 failed: HTTP 400"),
        (200, b"private", "Invalid JSON in GitHub Packages package listing page 2"),
    ],
)
def test_org_first_release_still_checks_all_pages(monkeypatch, status, data, error):
    monkeypatch.setenv("GH_TOKEN", "test")
    responses = [
        (404, {"message": "Not Found"}),
        (200, [{"name": f"other-{n}"} for n in range(100)]),
        (status, data),
    ]
    calls = package_api(monkeypatch, responses)
    if error:
        with pytest.raises(SystemExit, match=error):
            release.check(REPO, "tuner", TAG, "confirmed-free")
    else:
        release.check(REPO, "tuner", TAG, "confirmed-free")
    assert calls == [
        "/orgs/Team/packages/container/tuner",
        "/orgs/Team/packages?package_type=container&per_page=100&page=1",
        "/orgs/Team/packages?package_type=container&per_page=100&page=2",
    ]


@pytest.mark.parametrize("attempt", [None, "", "0", "2", "01"])
def test_personal_first_release_blocks_retries_before_any_remote_check(monkeypatch, attempt):
    repo = dict(REPO, owner=dict(REPO["owner"], type="User"))
    monkeypatch.delenv("GITHUB_RUN_ATTEMPT", raising=False)
    if attempt is not None:
        monkeypatch.setenv("GITHUB_RUN_ATTEMPT", attempt)
    monkeypatch.setattr(release, "get", lambda *a, **kw: pytest.fail("Unexpected API call"))
    with pytest.raises(SystemExit, match="GITHUB_RUN_ATTEMPT == 1"):
        release.check(repo, "tuner", TAG, "confirmed-free")


def test_personal_private_identity_blocked_without_trusting_api(monkeypatch):
    repo = dict(REPO, owner=dict(REPO["owner"], type="User"))
    monkeypatch.setattr(release, "get", lambda *a, **kw: pytest.fail("Unexpected API call"))
    with pytest.raises(SystemExit, match="identity cannot be verified"):
        release.check(repo, "tuner", TAG, "private:3")


def test_personal_public_keeps_rest_verification(monkeypatch):
    owner = dict(REPO["owner"], type="User")
    registry(monkeypatch, dict(PACKAGE, owner=owner, visibility="public"))
    release.check(dict(REPO, owner=owner), "tuner", TAG, "public:3:" + DIGEST)


@pytest.mark.parametrize(
    "remote",
    [
        f"Name: {TARGET}\nDigest: {DIGEST}\n",
        f"Digest: {DIGEST}\nManifests:\n  Digest: {IMAGE_ID}\n",
        f"Digest: {IMAGE_ID}\n  Digest: {DIGEST}\n",
        f"Digest: {DIGEST}\nDigest: {DIGEST}\n",
        f"  Digest: {DIGEST}\n",
        "Digest: invalid\n",
        "",
        None,
    ],
)
def test_personal_remote_digest_and_receipt(monkeypatch, tmp_path, remote):
    summary = tmp_path / "summary"
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps({"action": "published", "release": {"tag_name": TAG}, "repository": PERSONAL})
    )
    sha = "f" * 40
    monkeypatch.setattr(release.sys, "argv", ["release.py", "--publish"])
    monkeypatch.setattr(
        release.os,
        "environ",
        {
            "CHECKED_IMAGE_ID": IMAGE_ID,
            "GITHUB_EVENT_NAME": "release",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_ACTOR": "test-actor",
            "GH_TOKEN": "test-stdin-only",
            "GITHUB_SHA": sha,
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_REF": "refs/tags/" + TAG,
            "GHCR_PACKAGE": "tuner",
            "GHCR_STATE": "confirmed-free",
            "GHCR_APPROVAL": f"{TARGET}@{sha} confirmed-free",
            "GITHUB_STEP_SUMMARY": str(summary),
        },
    )
    checks = package_api(monkeypatch, [(404, {"message": "Package not found."})])
    configs = set()
    commands = []

    def docker(cmd, *, env, input, **kw):
        assert "GH_TOKEN" not in env and "test-stdin-only" not in str(cmd)
        config = Path(env["DOCKER_CONFIG"])
        assert config.is_dir()
        configs.add(config)
        commands.append(cmd[1])
        assert input == ("test-stdin-only\n" if cmd[1] == "login" else None)
        output = ""
        if cmd[1] == "image":
            output = IMAGE_ID
        if cmd[1] == "push":
            output = f"{TAG}: digest: {DIGEST} size: 1234\n"
        if cmd[1] == "buildx":
            assert cmd == ["docker", "buildx", "imagetools", "inspect", TARGET]
            assert "Push receipt" in summary.read_text()
            if remote is None:
                raise subprocess.CalledProcessError(1, cmd)
            output = remote
        return subprocess.CompletedProcess(cmd, 0, stdout=output)

    monkeypatch.setattr(release.subprocess, "run", docker)
    success = remote is not None and remote.startswith(("Name:", f"Digest: {DIGEST}\nManifests:"))
    if success:
        release.main()
    else:
        with pytest.raises(subprocess.CalledProcessError if remote is None else SystemExit):
            release.main()
    assert commands == ["tag", "login", "image", "push", "buildx"]
    assert checks == [LOOKUP] and len(configs) == 1
    assert all(not path.exists() for path in configs)
    text = summary.read_text()
    assert all(
        value in text for value in (TARGET, DIGEST, "Pending owner manual metadata", "invalidate")
    )
    assert "Verified" not in text
    assert ("matches push receipt" in text) == success


@pytest.mark.parametrize("repo", [REPO, PERSONAL])
def test_free_name_needs_specific_approval(monkeypatch, tmp_path, capsys, repo):
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps({"action": "published", "release": {"tag_name": TAG}, "repository": repo})
    )
    sha = "f" * 40
    target = "ghcr.io/team/tuner:" + TAG
    monkeypatch.setattr(release.sys, "argv", ["release.py"])
    monkeypatch.setattr(
        release.os,
        "environ",
        {
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_REF": "refs/tags/" + TAG,
            "GITHUB_SHA": sha,
            "GHCR_PACKAGE": "tuner",
            "GHCR_STATE": "confirmed-free",
            "GHCR_APPROVAL": "",
        },
    )
    registry(monkeypatch, None, [])
    with pytest.raises(SystemExit, match="approval"):
        release.main()
    monkeypatch.setenv("GHCR_APPROVAL", f"{target}@{'a' * 40} confirmed-free")
    with pytest.raises(SystemExit, match="approval"):
        release.main()
    monkeypatch.setenv("GHCR_APPROVAL", f"{target}@{sha} confirmed-free")
    release.main()
    assert capsys.readouterr().out.strip() == target
    registry(monkeypatch, dict(PACKAGE, visibility="public"))
    with pytest.raises(SystemExit, match="unused"):
        release.main()


@pytest.mark.parametrize(
    "change",
    [
        {"name": "other"},
        {"owner": {"id": 99}},
        {"repository": {"id": 99}},
        {"id": 99},
        {"visibility": "public"},
        {"visibility": None},
        {"package_type": "npm"},
    ],
)
def test_private_gate_rejects_ambiguous_target(monkeypatch, change):
    registry(monkeypatch, PACKAGE | change)
    with pytest.raises(SystemExit):
        release.check(REPO, "tuner", TAG, "private:3")


def test_public_requires_reviewed_digest(monkeypatch):
    registry(monkeypatch, dict(PACKAGE, visibility="public"))
    release.check(REPO, "tuner", TAG, "public:3:" + DIGEST)
    with pytest.raises(SystemExit, match="missing"):
        release.check(REPO, "tuner", TAG, "public:3:sha256:" + "b" * 64)


def test_duplicate_tag_on_second_page(monkeypatch):
    def get(path, **kwargs):
        if "page=1" in path.split("&")[-1]:
            return [dict(VERSION, name=f"sha256:{i:064x}") for i in range(100)]
        if "page=2" in path:
            return [dict(VERSION, metadata={"container": {"tags": [TAG]}})]
        return PACKAGE

    monkeypatch.setattr(release, "get", get)
    with pytest.raises(SystemExit, match="already used"):
        release.check(REPO, "tuner", TAG, "private:3")
    release.check(REPO, "tuner", TAG, "private:3", pushed=DIGEST)
    with pytest.raises(SystemExit, match="digest mismatch"):
        release.check(REPO, "tuner", TAG, "private:3", pushed="sha256:" + "0" * 64)


def test_only_published_release_can_write_packages():
    workflow = yaml.safe_load((ROOT / ".github/workflows/container.yml").read_text())
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["on"]["release"] == {"types": ["published"]}
    build, job = (workflow["jobs"][key] for key in ("build", "release"))
    assert "permissions" not in build and "release.py" not in str(build)
    assert job["if"] == "github.event_name == 'release' && github.event.action == 'published'"
    assert "needs" not in job and job["environment"] == "ghcr-release"
    assert job["permissions"] == {"contents": "read", "packages": "write"}
    assert job["concurrency"]["cancel-in-progress"] is False
    smoke, publish = job["steps"][-2:]
    assert smoke["run"] == "bash docker/build.sh" and smoke["id"] == "smoke"
    assert publish["env"]["CHECKED_IMAGE_ID"] == "${{ steps.smoke.outputs.image_id }}"
    assert publish["run"] == "python3 -I docker/release.py --publish"
    assert all("GH_TOKEN" not in step.get("env", {}) for step in job["steps"][:-1])
    script = (DOCKER / "build.sh").read_text()
    assert script.index("image=$(docker image inspect") < script.index('"${run[@]}"')
    assert script.index("wheel_smoke.py") < script.index("image_id=%s")


@pytest.mark.parametrize(
    "failure, state",
    [(None, "confirmed-free")]
    + [
        (case, "private:3")
        for case in (None, "wrong_event", "occupied", "retagged", "push", "ambiguous", "mismatch")
    ],
)
def test_release_uses_checked_image_once(monkeypatch, tmp_path, failure, state):
    summary = tmp_path / "summary"
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps({"action": "published", "release": {"tag_name": TAG}, "repository": REPO})
    )
    sha = "f" * 40
    monkeypatch.setattr(release.sys, "argv", ["release.py", "--publish"])
    monkeypatch.setattr(
        release.os,
        "environ",
        {
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_EVENT_NAME": "workflow_dispatch" if failure == "wrong_event" else "release",
            "GITHUB_REF": "refs/tags/" + TAG,
            "GITHUB_ACTOR": "test-actor",
            "GITHUB_STEP_SUMMARY": str(summary),
            "GITHUB_SHA": sha,
            "GHCR_PACKAGE": "tuner",
            "GHCR_STATE": state,
            "GHCR_APPROVAL": f"{TARGET}@{sha} {state}",
            "CHECKED_IMAGE_ID": IMAGE_ID,
            "GH_TOKEN": "test-stdin-only",
        },
    )
    calls = []
    configs = set()

    def package(path, *, allow_missing):
        assert path == "/orgs/Team/packages/container/tuner"
        if state == "confirmed-free" and "push" not in calls:
            assert allow_missing
            return None
        assert not allow_missing
        return PACKAGE

    def versions(path):
        calls.append("check")
        if state == "confirmed-free" and "push" not in calls:
            assert path == "/orgs/Team/packages?package_type=container"
            return []
        assert path.endswith("/versions")
        if "push" not in calls and failure != "occupied":
            return []
        value = IMAGE_ID if failure == "mismatch" else DIGEST
        return [{"name": value, "metadata": {"container": {"tags": [TAG]}}}]

    def docker(cmd, *, env, input, **kwargs):
        assert cmd[0] == "docker" and kwargs["check"]
        assert "GH_TOKEN" not in env and "test-stdin-only" not in str(cmd)
        config = Path(env["DOCKER_CONFIG"])
        assert config.is_dir()
        configs.add(config)
        calls.append(cmd[1])
        assert (
            cmd[2:]
            == {
                "tag": [IMAGE_ID, TARGET],
                "login": ["ghcr.io", "-u", "test-actor", "--password-stdin"],
                "image": ["inspect", "--format", "{{.Id}}", TARGET],
                "push": [TARGET],
            }[cmd[1]]
        )
        assert input == ("test-stdin-only\n" if cmd[1] == "login" else None)
        output = ""
        if cmd[1] == "image":
            output = DIGEST if failure == "retagged" else IMAGE_ID
        if cmd[1] == "push":
            if failure == "push":
                raise subprocess.CalledProcessError(1, cmd)
            output = f"{TAG}: digest: {DIGEST} size: 1234\n"
            if failure == "ambiguous":
                output *= 2
        return subprocess.CompletedProcess(cmd, 0, stdout=output)

    monkeypatch.setattr(release.subprocess, "run", docker)
    monkeypatch.setattr(release, "get", package)
    monkeypatch.setattr(release, "pages", versions)
    if failure:
        with pytest.raises(subprocess.CalledProcessError if failure == "push" else SystemExit):
            release.main()
    else:
        release.main()
    steps = ["tag", "login", "check", "image", "push", "check"]
    count = {"wrong_event": 0, "occupied": 3, "retagged": 4, "push": 5, "ambiguous": 5}
    assert calls == steps[: count.get(failure, 6)]
    assert all(not path.exists() for path in configs)
    if failure in (None, "mismatch"):
        assert all(value in summary.read_text() for value in (TARGET, sha, DIGEST))
        assert ("Verified" in summary.read_text()) == (failure is None)
    else:
        assert not summary.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX container scripts")
def test_ssh_requires_opt_in_key():
    entry = DOCKER / "entrypoint.sh"
    subprocess.run(["sh", "-n", entry], check=True)
    subprocess.run(["bash", "-n", DOCKER / "build.sh"], check=True)
    failed = subprocess.run(["sh", entry, "ssh"], env={}, capture_output=True)
    assert failed.returncode != 0 and b"PUBLIC_KEY" in failed.stderr


@pytest.mark.skipif(os.name != "posix", reason="POSIX CI runner")
@pytest.mark.parametrize(
    "context, free, removed, success",
    [
        ({}, [32], 0, True),
        ({}, [13, 25, 33], 2, True),
        ({}, [13, 15, 16, 17, 18], 4, False),
        ({"RUNNER_ENVIRONMENT": "self-hosted"}, [13], 0, False),
        ({"GITHUB_ACTIONS": ""}, [13], 0, False),
        ({"ImageOS": "other"}, [13], 0, False),
        ({"RUNNER_OS": "macOS"}, [13], 0, False),
    ],
)
def test_space_guard_only_reclaims_unused_hosted_sdks(tmp_path, context, free, removed, success):
    # No real sudo, rm, or df on this test's PATH.
    (tmp_path / "tail").symlink_to(shutil.which("tail"))
    (tmp_path / "df").write_text('#!/bin/sh\nread -r amount < "$count" || exit 1\necho "$amount"\n')
    (tmp_path / "sudo").write_text(
        '#!/bin/sh\necho "$*" >> calls\nread -r first < "$count"\n'
        'tail -n +2 "$count" > next\n'
        'while read -r n; do echo "$n"; done < next > "$count"\n'
    )
    for name in ("df", "sudo"):
        (tmp_path / name).chmod(0o700)
    (tmp_path / "count").write_text("".join(f"{size * 1024**2}\n" for size in free))
    result = subprocess.run(
        [shutil.which("bash"), DOCKER / "ci-space.sh"],
        env={
            "PATH": str(tmp_path),
            "count": "count",
            "GITHUB_ACTIONS": "true",
            "RUNNER_ENVIRONMENT": "github-hosted",
            "RUNNER_OS": "Linux",
            "ImageOS": "ubuntu24",
            **context,
        },
        cwd=tmp_path,
        capture_output=True,
    )
    assert result.returncode == (0 if success else 1)
    paths = ["/usr/local/lib/android/sdk", "/usr/share/dotnet", "/usr/local/.ghcup", "/opt/ghc"]
    calls = tmp_path / "calls"
    assert (calls.read_text().splitlines() if calls.exists() else []) == [
        f"-n rm -rf --one-file-system -- {path}" for path in paths[:removed]
    ]


def test_container_context_and_isolation():
    assert (ROOT / ".dockerignore").read_text().splitlines() == [
        "**",
        "!Dockerfile",
        "!docker/entrypoint.sh",
        "!dist/container/guardrail_tuner-*.whl",
        "!dist/container/cli.txt",
    ]
    recipe = (ROOT / "Dockerfile").read_text()
    build = recipe.index("GT_BUILD_ENV=/opt/guardrail-tuner/team-rtx")
    runtime = recipe.index("ENV GT_BUILTIN_ENV=/opt/guardrail-tuner/team-rtx")
    assert build < recipe.index("setup=True") < runtime < recipe.index("--network=none")
    assert "EXPOSE" not in recipe and "COPY ." not in recipe
    assert "XDG_CACHE_HOME=/workspace/" in recipe and "HF_HOME=/workspace/" in recipe
