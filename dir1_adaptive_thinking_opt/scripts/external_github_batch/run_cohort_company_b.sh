#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ -z "${MVE_COMPANY:-}" || "$MVE_COMPANY" == company_b ]] || { echo "Expected company_b" >&2; exit 2; }
export MVE_COMPANY=company_b
: "${MVE_POOL:?Select B300, pro6000, or H20 for the complete cohort}"
case "$MVE_POOL" in
    B300|pro6000) capacity=80 ;;
    H20) capacity=32 ;;
    *) echo "Unknown external pool: $MVE_POOL" >&2; exit 2 ;;
esac
export MVE_COHORT_PHASE="${MVE_COHORT_PHASE:-5}"
nodes="${MVE_NODES:-1}"
gpus="${MVE_GPUS_PER_NODE:-8}"
if [[ ! "$nodes" =~ ^[1-9][0-9]?$ || ! "$gpus" =~ ^[1-9][0-9]?$ ]] ||
   (( gpus < 2 || gpus % 2 != 0 || nodes * gpus > capacity )); then
    echo "Invalid ${nodes}x${gpus} allocation for company_b/$MVE_POOL (capacity $capacity, even GPUs per node required)" >&2
    exit 2
fi
if (( $# )); then
    models=("$@")
elif [[ "${MVE_DRY_RUN:-0}" == 1 ]]; then
    models=("${MODEL_1P5B:-1.5B}" "${MODEL_7B:-7B}" "${MODEL_14B:-14B}" "${MODEL_32B:-32B}")
else
    models=("${MODEL_1P5B:?Set the same-pool 1.5B base model}" "${MODEL_7B:?Set the 7B base model}"
            "${MODEL_14B:?Set the 14B base model}" "${MODEL_32B:?Set the 32B base model}")
fi
exec bash "$root/scripts/run_cohort.sh" "${models[@]}"
