#!/usr/bin/env bash
# Common configuration for the 1x8 launchers. Source from a top-level script.

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
results_root="${MVE_OUTPUT_ROOT:-$root/mve_outputs}"
checkpoints_root="${MVE_CHECKPOINT_ROOT:-$root/mve_checkpoints}"
models_dir="${MODELS_DIR:-$root/models}"

fail() {
    printf '%s\n' "$*" >&2
    exit 2
}

require_absolute_roots() {
    [[ "$results_root" == /* && "$checkpoints_root" == /* && "$models_dir" == /* ]] ||
        fail "Use absolute MVE_OUTPUT_ROOT, MVE_CHECKPOINT_ROOT and MODELS_DIR paths"
}

select_pool() {
    local pool="$1"
    [[ "${MVE_COMPANY:-company_b}" == company_b && "${MVE_POOL:-$pool}" == "$pool" &&
       "${MVE_ALLOCATED_POOL:-$pool}" == "$pool" ]] || fail "This command requires company_b/$pool"
    [[ "${MVE_NODES:-1}" == 1 && "${MVE_GPUS_PER_NODE:-8}" == 8 ]] ||
        fail "Each worker requires one 8-GPU node"
    require_absolute_roots
    export MVE_COMPANY=company_b MVE_POOL="$pool" MVE_NODES=1 MVE_GPUS_PER_NODE=8
    unset RAY_ADDRESS
}

print_command() {
    local script="$1" argument
    shift
    printf '%q %q' bash "scripts/$script"
    for argument in "$@"; do printf ' %q' "$argument"; done
    printf '\n'
}

dir2_models() {
    export MVE_ACTOR_MODEL="${MVE_ACTOR_MODEL:-$models_dir/Qwen3-8B}"
    export MVE_LOCAL_CUSTOMER_MODEL="${MVE_LOCAL_CUSTOMER_MODEL:-$models_dir/Qwen3-32B}"
    export MVE_STRONG_JUDGE_MODEL="${MVE_STRONG_JUDGE_MODEL:-$MVE_LOCAL_CUSTOMER_MODEL}"
    export MVE_STRONG_TP="${MVE_STRONG_TP:-4}"
    export MVE_STAGE=formal MVE_FORMAL_MODE=1
    export MVE_SEEDS="${MVE_SEEDS:-20261224 20261225 20261226}"
    MVE_SEEDS="$(python3 -B - "$MVE_SEEDS" <<'PY'
import re
import sys

seeds = sys.argv[1].split()
if len(seeds) != 3 or len(set(seeds)) != 3 or not all(re.fullmatch(r"0|[1-9][0-9]*", seed) for seed in seeds):
    raise SystemExit("Set exactly three distinct non-negative integer MVE_SEEDS")
print(" ".join(seeds))
PY
)"
    read -r -a seeds <<<"$MVE_SEEDS"
    launcher="$root/dir2_autonomous_rl_evolution/scripts/external_github_batch/run_scaling_law_company_b.sh"
    unset MVE_SHARD_MODE MVE_SCALING_SHARD_TAG
}

run_dir2() {
    local lock="$1"
    shift
    if [[ "${MVE_DRY_RUN:-0}" == 1 ]]; then
        exec bash "$launcher" "$@"
    fi
    mkdir -p "$(dirname "$lock")"
    exec flock -n "$lock" bash "$launcher" "$@"
}

rate_ablations=(
    rate_ablation_no_residual
    rate_ablation_no_h2
    rate_ablation_no_h3
)

configure_ablations() {
    local raw="$1" item arm
    local -a names
    raw="$(python3 -B -c 'import sys; print(" ".join(sorted(sys.argv[1].split())))' "$raw")"
    read -r -a names <<<"$raw"
    (( ${#names[@]} )) || fail "Supply at least one RATE ablation"
    MVE_ARMS=""
    ablation_tag=""
    for item in "${names[@]}"; do
        case "$item" in
            rate_ablation_no_residual) arm=RATE-nores ;;
            rate_ablation_no_h2) arm=RATE-noH2 ;;
            rate_ablation_no_h3) arm=RATE-noH3 ;;
            *) fail "Unknown RATE ablation: $item" ;;
        esac
        [[ " $MVE_ARMS " != *" $arm "* ]] || fail "Duplicate RATE ablation: $item"
        MVE_ARMS="${MVE_ARMS:+$MVE_ARMS }$arm"
        ablation_tag="${ablation_tag:+$ablation_tag+}$arm"
    done
    export MVE_ARMS MVE_SHARD_MODE=1
}
