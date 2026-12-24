#!/usr/bin/env bash
set -euo pipefail

changes=$(git status --porcelain)
test -z "$changes"
sha=$(git rev-parse HEAD)
test "$sha" = "${GITHUB_SHA:-$sha}"
version=$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml","rb"))["project"]["version"])')
if [[ ${GITHUB_EVENT_NAME:-} == release ]]; then
    [[ "$GITHUB_REF" == "refs/tags/v$version" && "$RELEASE_TAG" == "v$version" ]]
    test "$(git rev-parse "$GITHUB_REF^{commit}")" = "$sha"
fi

if [[ ${GITHUB_ACTIONS:-} == true ]]; then
    bash docker/ci-space.sh
fi

mkdir -p dist
mkdir dist/container
uv build --wheel --out-dir dist/container
uv export --locked --no-dev --no-emit-project --extra serve --extra quality --extra onnx \
    --output-file dist/container/cli.txt >/dev/null
image=guardrail-tuner:checked
build_args=()
if [[ -n ${DEBIAN_MIRROR:-} && -z ${GITHUB_ACTIONS:-} ]]; then
    build_args+=(--build-arg "DEBIAN_MIRROR=$DEBIAN_MIRROR")
fi
docker build --platform linux/amd64 -t "$image" \
    "${build_args[@]}" \
    --label "org.opencontainers.image.source=https://github.com/${GITHUB_REPOSITORY:?}" \
    --label "org.opencontainers.image.version=$version" \
    --label "org.opencontainers.image.revision=$sha" .
image=$(docker image inspect --format '{{.Id}}' "$image")
[[ "$image" =~ ^sha256:[0-9a-f]{64}$ ]]
docker history --format '{{.Size}}' "$image"
docker image inspect --format 'Image bytes: {{.Size}}' "$image"
docker system df
df -h .

volume=$(docker volume create)
trap 'docker volume rm "$volume" >/dev/null' EXIT
run=(docker run --rm --platform linux/amd64 --network none -v "$volume:/workspace")
"${run[@]}" "$image" --help
"${run[@]}" "$image" guardrail-tuner --help
python=/opt/guardrail-tuner/cli/bin/python
for pass in first second; do
    "${run[@]}" -i --entrypoint "$python" "$image" -I - "$version" "$pass" <<'PY'
import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path
from guardrail_tuner.model_env import resolve_environment
from guardrail_tuner.resources import root

assert importlib.metadata.version("guardrail-tuner") == sys.argv[1]
assert importlib.util.find_spec("torch") is None
importlib.metadata.version("onnx")
assert not list(Path("/etc/ssh").glob("ssh_host_*"))
assert not Path("/root/.ssh/authorized_keys").exists()
directory = Path(resolve_environment({"environment": {"profile": "team-rtx"}})["environment"])
assert str(directory) == os.environ["GT_BUILTIN_ENV"] == "/opt/guardrail-tuner/team-rtx"
assert (directory / "setup/lock.json").read_bytes() == (root() / "env/team_rtx.lock.json").read_bytes()
cache = Path(os.environ["XDG_CACHE_HOME"])
assert cache == Path("/workspace/.cache")
marker = cache / "smoke"
if sys.argv[2] == "first":
    cache.mkdir(exist_ok=True)
    marker.write_text(str(directory))
else:
    assert marker.read_text() == str(directory)
PY
done
"${run[@]}" --entrypoint "$python" \
    -v "$PWD/tests/wheel_smoke.py:/smoke/wheel_smoke.py:ro" \
    -v "$PWD/tests/fixtures/wheel/worker.py:/smoke/fixtures/wheel/worker.py:ro" \
    "$image" -I /smoke/wheel_smoke.py
if [[ ${GITHUB_EVENT_NAME:-} == release ]]; then
    printf 'image_id=%s\n' "$image" >> "$GITHUB_OUTPUT"
fi
