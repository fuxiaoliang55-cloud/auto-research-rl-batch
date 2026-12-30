#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/cluster_env.sh"

provider=""
extra=0
verify_only=0
while (( $# )); do
    case "$1" in
        --download) [[ $# -ge 2 ]] || fail "Specify hf or modelscope"; provider="$2"; shift ;;
        --with-optional) extra=1 ;;
        --verify-only) verify_only=1 ;;
        -h|--help)
            echo "Usage: bash scripts/00_download_models_and_bootstrap.sh [--download hf|modelscope [--with-optional] | --verify-only]"
            exit 0 ;;
        *) fail "Unknown argument: $1" ;;
    esac
    shift
done
case "$provider" in ""|hf|modelscope) ;; *) fail "Select hf or modelscope";; esac
if [[ "$extra" == 1 && -z "$provider" ]] || [[ "$verify_only" == 1 && -n "$provider" ]]; then
    fail "Choose --verify-only or opt into model downloads"
fi
require_absolute_roots
for direction in dir1_adaptive_thinking_opt dir2_autonomous_rl_evolution; do
    (cd "$root/$direction" && python3 -B eval/verify_eval_lock.py)
done
if [[ "$verify_only" == 1 ]]; then exit 0; fi

for direction in dir1_adaptive_thinking_opt dir2_autonomous_rl_evolution; do
    bash "$root/$direction/scripts/bootstrap_repos.sh"
done
if [[ -z "$provider" ]]; then exit 0; fi
mkdir -p "$models_dir"
models=(Qwen/Qwen3-8B Qwen/Qwen3-32B Qwen/Qwen3-4B deepseek-ai/DeepSeek-R1-Distill-Qwen-7B)
if [[ "$extra" == 1 ]]; then
    models+=(deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B deepseek-ai/DeepSeek-R1-Distill-Qwen-14B)
fi
if [[ "$provider" == hf ]]; then command -v hf >/dev/null || fail "Install the huggingface_hub CLI (hf)"; fi
if [[ "$provider" == modelscope ]]; then command -v modelscope >/dev/null || fail "Install the modelscope CLI"; fi
for model in "${models[@]}"; do
    destination="$models_dir/${model##*/}"
    case "$provider" in
        hf) hf download "$model" --local-dir "$destination" ;;
        modelscope) modelscope download --model "$model" --local_dir "$destination" ;;
    esac
    [[ -s "$destination/config.json" ]] || fail "Model download missing config.json: $destination"
done
