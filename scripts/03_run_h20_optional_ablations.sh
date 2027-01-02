#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/cluster_env.sh"

usage() {
    echo "Usage: bash scripts/03_run_h20_optional_ablations.sh --list-shards | --list-pending | --ablation-arms 'ARM ...' | --scale 1|2|4|8"
}
if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then usage; exit 0; fi
if [[ "${1:-}" == --list-pending ]]; then
    shift
    exec bash "$root/scripts/04_status_and_pending.sh" "$@" --pool H20 --commands-only --include-optional
fi
select_pool H20
dir2_models
if [[ $# == 1 && "$1" == --list-shards ]]; then
    for arm in "${rate_ablations[@]}"; do
        print_command 03_run_h20_optional_ablations.sh --ablation-arms "$arm"
    done
    print_command 03_run_h20_optional_ablations.sh --scale 8
    exit 0
fi
[[ $# == 2 ]] || { usage >&2; exit 2; }
case "$1" in
    --ablation-arms)
        configure_ablations "$2"
        export MVE_SCALES=1
        variant="ablations/$ablation_tag"
        ;;
    --scale)
        [[ "$2" =~ ^[1248]$ ]] || fail "Scale must be 1, 2, 4, or 8"
        export MVE_ARMS="B1 B2 H1" MVE_SCALES="$2" MVE_SHARD_MODE=1
        variant="compute-${2}x"
        ;;
    *) usage >&2; exit 2 ;;
esac
export MVE_OUTPUT_ROOT="$results_root/dir2/h20/$variant" MVE_CHECKPOINT_ROOT="$checkpoints_root/dir2/h20/$variant"
if [[ -n "${MVE_METRICS_MIRROR:-}" ]]; then export MVE_METRICS_MIRROR="$MVE_METRICS_MIRROR/H20/$variant"; fi
run_dir2 "$MVE_OUTPUT_ROOT/.cohort.lock"
