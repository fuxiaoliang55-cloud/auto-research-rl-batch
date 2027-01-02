#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/cluster_env.sh"

usage() {
    echo "Usage: bash scripts/01_run_b300_dir2_rate_shard.sh --list-shards | --list-pending [--include-optional] | --seed SEED --scale 1|2|4|8 | --ablation-arms 'ARM ...' | --finalize"
}
if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then usage; exit 0; fi
if [[ "${1:-}" == --list-pending ]]; then
    shift
    exec bash "$root/scripts/04_status_and_pending.sh" "$@" --pool B300 --commands-only
fi
select_pool B300
dir2_models
if [[ $# == 1 && "$1" == --list-shards ]]; then
    for scale in 8 4 2 1; do
        for seed in "${seeds[@]}"; do
            print_command 01_run_b300_dir2_rate_shard.sh --seed "$seed" --scale "$scale"
        done
    done
    printf '\n# After all 12 core jobs succeed\n'
    print_command 01_run_b300_dir2_rate_shard.sh --finalize
    printf '\n# Optional B300 ablations, one 1x8 job each\n'
    for arm in "${rate_ablations[@]}"; do
        print_command 01_run_b300_dir2_rate_shard.sh --ablation-arms "$arm"
    done
    exit 0
fi

export MVE_OUTPUT_ROOT="$results_root/dir2/b300" MVE_CHECKPOINT_ROOT="$checkpoints_root/dir2/b300"
export MVE_ARMS="B1 B2 H1" MVE_SCALES="1 2 4 8"
if [[ $# == 1 && "$1" == --finalize ]]; then
    run_dir2 "$MVE_OUTPUT_ROOT/.locks/finalize.lock" --finalize-scaling "$MVE_OUTPUT_ROOT"
fi
if [[ $# == 2 && "$1" == --ablation-arms ]]; then
    configure_ablations "$2"
    export MVE_OUTPUT_ROOT="$MVE_OUTPUT_ROOT/ablations/$ablation_tag"
    export MVE_CHECKPOINT_ROOT="$MVE_CHECKPOINT_ROOT/ablations/$ablation_tag"
    if [[ -n "${MVE_METRICS_MIRROR:-}" ]]; then export MVE_METRICS_MIRROR="$MVE_METRICS_MIRROR/B300/$ablation_tag"; fi
    export MVE_SCALES=1
    run_dir2 "$MVE_OUTPUT_ROOT/.cohort.lock"
fi
seed="" scale=""
while (( $# >= 2 )); do
    case "$1" in
        --seed) [[ -z "$seed" ]] || fail "Set one seed"; seed="$2" ;;
        --scale) [[ -z "$scale" ]] || fail "Set one scale"; scale="$2" ;;
        *) usage >&2; exit 2 ;;
    esac
    shift 2
done
[[ $# == 0 && "$seed" =~ ^(0|[1-9][0-9]*)$ && "$scale" =~ ^[1248]$ ]] || { usage >&2; exit 2; }
run_dir2 "$MVE_OUTPUT_ROOT/.locks/seed-${seed}_compute-${scale}x.lock" --shard-seed "$seed" --shard-scale "$scale"
