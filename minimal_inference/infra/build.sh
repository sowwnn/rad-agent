#!/usr/bin/env bash
set -euo pipefail

MINIMAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# The Dockerfile uses repo-root-relative paths (COPY minimal_inference/..., COPY .),
# so the build context must be the repository root, not minimal_inference/.
REPO_ROOT="$(cd "${MINIMAL_ROOT}/.." && pwd -P)"

cd "${REPO_ROOT}"

exec docker build \
  -f "${MINIMAL_ROOT}/infra/Dockerfile" \
  -t tool_box \
  "${REPO_ROOT}"
