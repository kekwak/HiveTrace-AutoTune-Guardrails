"""Fail closed on ambiguous GHCR metadata. Only called by the protected release job."""

import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def get(path, *, allow_missing=False, operation="package lookup"):
    connection = http.client.HTTPSConnection("api.github.com", timeout=30)
    try:
        connection.request(
            "GET",
            path,
            headers={
                "User-Agent": "guardrail-tuner-release",
                "Authorization": "Bearer " + os.environ["GH_TOKEN"],
                "Accept": "application/vnd.github+json",
            },
        )
        response = connection.getresponse()
        missing = allow_missing and response.status == 404
        if response.status != 200 and not missing:
            # Never echo error bodies, URLs, or arbitrary header values into Actions logs.
            request_id = response.getheader("X-GitHub-Request-Id") or ""
            detail = ""
            if re.fullmatch(r"[0-9A-Fa-f:]{1,80}", request_id):
                detail = f" (request ID {request_id})"
            raise SystemExit(f"GitHub Packages {operation} failed: HTTP {response.status}{detail}")
        try:
            data = json.load(response)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise SystemExit(f"Invalid JSON in GitHub Packages {operation}") from None
        if missing:
            message = data.get("message") if isinstance(data, dict) else None
            require(
                message == "Package not found."
                or (path.startswith("/orgs/") and message == "Not Found"),
                "Ambiguous 404",
            )
            return None
        require(data is not None, "Empty package response")
        return data
    finally:
        connection.close()


def pages(path):
    separator = "&" if "?" in path else "?"
    listing = "version listing" if path.endswith("/versions") else "package listing"
    for page in range(1, 101):
        rows = get(
            f"{path}{separator}per_page=100&page={page}",
            operation=f"{listing} page {page}",
        )
        require(isinstance(rows, list), "Invalid package listing")
        yield from rows
        if len(rows) < 100:
            return
    raise SystemExit("Incomplete package listing")


def check(repository, name, tag, state, pushed=None):
    owner = repository["owner"]
    scope = {"User": "users", "Organization": "orgs"}[owner["type"]]
    base = f"/{scope}/{owner['login']}/packages"
    path = f"{base}/container/{name}"
    new = state == "confirmed-free"
    personal = owner["type"] == "User"
    require(
        not (personal and state.startswith("private:")),
        "Personal private package identity cannot be verified; publication blocked",
    )
    if personal and new:
        require(
            os.environ.get("GITHUB_RUN_ATTEMPT") == "1",
            "Personal first publication requires GITHUB_RUN_ATTEMPT == 1; reconcile GHCR manually",
        )
        require(
            not pushed, "Personal first publication requires authenticated registry verification"
        )
    package = get(path, allow_missing=new and not pushed)
    if new and not pushed:
        require(package is None, "Expected an unused package name")
        if personal:
            # Actions can read the named package but fails to list user containers.
            # The owner's SHA-specific approval must also cover hidden packages.
            return
        for row in pages(base + "?package_type=container"):
            require(
                isinstance(row, dict) and isinstance(row.get("name"), str) and row["name"],
                "Invalid package listing entry",
            )
            require(row["name"].lower() != name, "Conflict in package listing")
        return

    require(
        package["name"] == name
        and package["package_type"] == "container"
        and package["owner"]["id"] == owner["id"]
        and package["owner"]["login"].lower() == owner["login"].lower()
        and package["repository"]["id"] == repository["id"],
        "Unexpected package owner, name, type or repository",
    )
    public = state.startswith("public:")
    visibility = "public" if public else "private"
    require(package["visibility"] == visibility, "Wrong package visibility")
    approval = f"{visibility}:{package['id']}"
    if public:
        require(re.fullmatch(r"public:\d+:sha256:[a-f0-9]{64}", state), "Invalid public approval")
        approval += ":" + state.split(":", 2)[2]
    require(new or state == approval, "Unapproved package ID or release mode")
    versions = set()
    matches = []
    for row in pages(path + "/versions"):
        digest = row["name"]
        tags = row["metadata"]["container"]["tags"]
        require(
            re.fullmatch(r"sha256:[a-f0-9]{64}", digest)
            and digest not in versions
            and isinstance(tags, list)
            and all(isinstance(t, str) for t in tags),
            "Ambiguous package version",
        )
        versions.add(digest)
        if tag in tags:
            matches.append(digest)
    if public:
        require(state.split(":", 2)[2] in versions, "Reviewed private digest missing")
    require(matches == ([pushed] if pushed else []), "Version already used or digest mismatch")


def publish(repository, name, tag, state, target):
    env = os.environ
    image_id = env["CHECKED_IMAGE_ID"]
    require(env["GITHUB_EVENT_NAME"] == "release", "Publication requires a release")
    require(re.fullmatch(r"sha256:[a-f0-9]{64}", image_id), "Missing checked image ID")
    with tempfile.TemporaryDirectory(prefix="ghcr-") as config:
        docker_env = {k: v for k, v in env.items() if k != "GH_TOKEN"}
        docker_env["DOCKER_CONFIG"] = config

        def docker(*args, password=None):
            return subprocess.run(
                ["docker", *args],
                env=docker_env,
                input=password,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=True,
            ).stdout

        docker("tag", image_id, target)
        docker(
            "login",
            "ghcr.io",
            "-u",
            env["GITHUB_ACTOR"],
            "--password-stdin",
            password=env["GH_TOKEN"] + "\n",
        )
        # This is the final check before writing. Only this job may write the package.
        check(repository, name, tag, state)
        actual = docker("image", "inspect", "--format", "{{.Id}}", target).strip()
        require(actual == image_id, "Local release tag no longer points to the checked image")
        print(
            f"Pushing {target} from {image_id}; on failure reconcile GHCR before retrying.",
            flush=True,
        )
        output = docker("push", target)
        digests = re.findall(r"\bdigest:\s+(sha256:[a-f0-9]{64})\b", output)
        require(len(digests) == 1, "Ambiguous push result; inspect the tag manually")
        digest = digests[0]
        receipt = f"{target} ({env['GITHUB_SHA']}): {target.split(':')[0]}@{digest}"
        print(receipt, flush=True)
        with Path(env["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:
            print(f"Push receipt: {receipt}\n", file=summary, flush=True)
            print(
                "Owner must reconcile GHCR, including after failure, and manually invalidate "
                "this approval after the receipt. No automatic retry or new release/tag "
                "with stale approval.",
                file=summary,
                flush=True,
            )
            if repository["owner"]["type"] == "User" and state == "confirmed-free":
                print(
                    "Pending owner manual metadata check before making the package public: "
                    "owner, package identity, repository link, visibility and all versions/tags. "
                    "Registry digest verification does not verify package metadata.",
                    file=summary,
                    flush=True,
                )
                remote = docker("buildx", "imagetools", "inspect", target)
                # Only the unindented top-level digest, never a platform manifest digest.
                lines = re.findall(r"^Digest:.*$", remote, re.MULTILINE)
                require(
                    len(lines) == 1
                    and re.fullmatch(r"Digest:[ \t]*" + re.escape(digest) + r"[ \t]*", lines[0]),
                    "Ambiguous remote tag or digest mismatch; reconcile GHCR manually",
                )
                print(
                    "Remote tag digest matches push receipt; metadata check remains pending.",
                    file=summary,
                )
            else:
                check(repository, name, tag, state, pushed=digest)
                print("Verified package, visibility and tag digest in GHCR.", file=summary)


def main():
    env = os.environ
    event = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text())
    repository = event["repository"]
    tag = event["release"]["tag_name"]
    owner = repository["owner"]["login"].lower()
    name = env["GHCR_PACKAGE"]
    sha = env["GITHUB_SHA"]
    require(
        event["action"] == "published"
        and env["GITHUB_REF"] == "refs/tags/" + tag
        and re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag)
        and re.fullmatch(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", name),
        "Invalid release or package name",
    )
    image = f"ghcr.io/{owner}/{name}"
    target = f"{image}:{tag}"
    state = env["GHCR_STATE"]
    require(
        env["GHCR_APPROVAL"] == f"{target}@{sha} {state}" and state,
        "Owner approval for this address, SHA and state is required",
    )
    if sys.argv[1:] == ["--publish"]:
        publish(repository, name, tag, state, target)
        return
    require(len(sys.argv) == 1, "Expected no arguments (preflight) or --publish")
    check(repository, name, tag, state)
    print(target)


if __name__ == "__main__":
    main()
