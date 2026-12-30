#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/cluster_env.sh"

exec python3 -B "$root/scripts/package_results.py" --root "$results_root" "$@"
