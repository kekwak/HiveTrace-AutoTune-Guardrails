#!/usr/bin/env bash
set -euo pipefail

required_gib=32
check_space() {
    local kb
    kb=$(df -k --output=avail /var/lib/docker | tail -1) || exit 1
    [[ "$kb" =~ ^[[:space:]]*[0-9]+$ ]] || exit 1
    echo "Docker filesystem: $((kb / 1024)) MiB free; need $required_gib GiB"
    (( kb >= required_gib * 1024 * 1024 ))
}

if check_space; then exit 0; fi

# Only disposable GitHub-hosted Ubuntu VMs. Never prune the Docker daemon or workspace.
if [[ ${GITHUB_ACTIONS:-} == true && ${RUNNER_ENVIRONMENT:-} == github-hosted &&
      ${RUNNER_OS:-} == Linux && ${ImageOS:-} == ubuntu24 ]]; then
    for sdk in /usr/local/lib/android/sdk /usr/share/dotnet /usr/local/.ghcup /opt/ghc; do
        echo "Removing unused runner SDK: $sdk"
        sudo -n rm -rf --one-file-system -- "$sdk"
        if check_space; then exit 0; fi
    done
fi

echo "::error::Insufficient space for the RTX image. Check runner capacity before retrying."
exit 1
