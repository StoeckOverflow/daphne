#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 INPUT OUTPUT [DAPHNE options]" >&2
    exit 2
fi
input=$(realpath "$1")
output=$(realpath -m "$2")
shift 2
benchmark_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$benchmark_dir/../../.." && pwd)
cd "$repo_dir"
exec ./bin/daphne --timing --statistics --adaptiveAnalyze "$@" \
    "$benchmark_dir/workload.daphne" "input=\"$input\"" "output=\"$output\""
