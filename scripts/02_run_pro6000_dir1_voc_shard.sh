#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/cluster_env.sh"

usage() {
    echo "Usage: bash scripts/02_run_pro6000_dir1_voc_shard.sh --list-shards | --list-pending | [--phase0 | --finalize | --arms 'ARM ...'] MODEL"
    echo "A bare MODEL runs the full cohort. MVE_ARMS also selects a worker shard."
}
if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then usage; exit 0; fi
if [[ "${1:-}" == --list-pending ]]; then
    shift
    exec bash "$root/scripts/04_status_and_pending.sh" "$@" --pool pro6000 --commands-only
fi
select_pool pro6000
export MVE_COHORT_PHASE="${MVE_COHORT_PHASE:-5}"
script=02_run_pro6000_dir1_voc_shard.sh
model_names=(Qwen3-4B DeepSeek-R1-Distill-Qwen-7B)
if [[ $# == 1 && "$1" == --list-shards ]]; then
    [[ "$MVE_COHORT_PHASE" == 5 ]] || fail "The listed matrix requires MVE_COHORT_PHASE=5"
    printf '# Step A. Two 1x8 calibration and B1 jobs\n'
    for model in "${model_names[@]}"; do
        print_command "$script" --phase0 "$model"
    done
    printf '\n# Step B. Ten 1x8 training jobs, after the corresponding calibration succeeds\n'
    groups=("B0 B2" "B3_LASER_DE B4_DLER" "B5_LEASH H1_no_probe" "H1_zero_probe H1" "H1_v4")
    for model in "${model_names[@]}"; do
        for group in "${groups[@]}"; do
            print_command "$script" --arms "$group" "$model"
        done
    done
    printf '\n# Step C. One CPU finalizer per model, after its training jobs succeed\n'
    for model in "${model_names[@]}"; do
        print_command "$script" --finalize "$model"
    done
    exit 0
fi

mode=full
case "${1:-}" in
    --phase0) mode=phase0; shift ;;
    --finalize) mode=finalize; shift ;;
    --arms)
        [[ $# == 3 && -n "$2" ]] || { usage >&2; exit 2; }
        export MVE_ARMS="$2"
        shift 2 ;;
esac
[[ $# == 1 && -n "$1" && "$1" != -* ]] || { usage >&2; exit 2; }
case "$1" in
    /*) model="$1" ;;
    *) [[ "$1" != */* ]] || fail "Use an absolute path or a directory name under MODELS_DIR"; model="$models_dir/$1" ;;
esac
label="${MVE_BASE_MODEL_LABEL:-$(basename -- "${model%/}")}"
[[ "$label" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] || fail "Use a model label containing letters, digits, underscores, dots or hyphens"
export MVE_BASE_MODEL_LABEL="$label"
export MVE_CHECK_MODEL_IDENTITY=1
if [[ "${MVE_DRY_RUN:-0}" != 1 && ! -s "$model/config.json" ]]; then
    fail "Missing model weights in $model. Run the bootstrap model download or set MODELS_DIR."
fi

pool_root="$results_root/dir1"
ckpt_root="$checkpoints_root/dir1"
mirror="${MVE_DIR1_METRICS_MIRROR:-}"
phase0="$pool_root/calibration/company_b/$MVE_POOL/$label"
unset MVE_PHASE0_ONLY MVE_AGGREGATE_ONLY MVE_REUSE_PHASE0_DIR MVE_MERGE_SHARDS_ROOT MVE_SHARD_MODE
if [[ "$mode" == full && -n "${MVE_ARMS:-}" ]]; then mode=worker; fi
case "$mode" in
    phase0)
        unset MVE_ARMS
        export MVE_PHASE0_ONLY=1 MVE_SHARD_MODE=worker
        subdivision=calibration ;;
    finalize)
        export MVE_AGGREGATE_ONLY=1 MVE_MERGE_SHARDS_ROOT="$pool_root/shards"
        export MVE_REUSE_PHASE0_DIR="$phase0" MVE_REQUIRE_PHASE0_SEAL=1 MVE_SKIP_FINAL_STATS=0
        subdivision=final ;;
    worker)
        if ! key="$(python3 -B - "$MVE_ARMS" <<'PY'
import hashlib
import re
import sys
arms = sys.argv[1].split()
if not arms or len(set(arms)) != len(arms) or not all(re.fullmatch(r"[A-Za-z0-9_]+", arm) for arm in arms):
    raise SystemExit("Use distinct valid training arm names")
print(hashlib.sha256(" ".join(sorted(arms)).encode()).hexdigest()[:16])
PY
)"; then
            exit 2
        fi
        export MVE_SHARD_MODE=worker MVE_REUSE_PHASE0_DIR="$phase0" MVE_REQUIRE_PHASE0_SEAL=1
        subdivision="shards/$key" ;;
    full) subdivision=full ;;
esac
if [[ -n "$mirror" ]]; then
    export MVE_DIR1_METRICS_MIRROR="$mirror/$subdivision"
    if [[ "${MVE_DRY_RUN:-0}" != 1 ]]; then mkdir -p "$MVE_DIR1_METRICS_MIRROR"; fi
fi
export MVE_OUTPUT_ROOT="$pool_root/$subdivision" MVE_CHECKPOINT_ROOT="$ckpt_root/$subdivision"
exec bash "$root/dir1_adaptive_thinking_opt/scripts/external_github_batch/run_cohort_company_b.sh" "$model"
