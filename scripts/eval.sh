#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec "$EVAL_PYTHON" "$REPO_ROOT/scripts/eval_libero.py" "$@"
