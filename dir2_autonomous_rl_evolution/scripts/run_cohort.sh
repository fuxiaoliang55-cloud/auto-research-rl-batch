#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${MVE_COMPANY:?Set the company cohort}"
: "${MVE_POOL:?Set the allocated pool}"
case "$MVE_COMPANY/$MVE_POOL" in
    company_b/B300|company_b/pro6000|company_b/H20) ;;
    *) echo "Company and pool do not match: $MVE_COMPANY/$MVE_POOL" >&2; exit 2 ;;
esac
if [[ -n "${MVE_ALLOCATED_POOL:-}" && "$MVE_ALLOCATED_POOL" != "$MVE_POOL" ]]; then
    echo "Scheduler allocation conflicts with MVE_POOL" >&2
    exit 2
fi
export WORKERS="${WORKERS:-4}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export LITELLM_LOCAL_MODEL_COST_MAP="${LITELLM_LOCAL_MODEL_COST_MAP:-True}"
export MVE_FORMAL_MODE="${MVE_FORMAL_MODE:-1}"
nodes="${MVE_NODES:-1}"
gpus="${MVE_GPUS_PER_NODE:-8}"
if [[ ! "$nodes" =~ ^[1-9][0-9]*$ ]]; then
    echo "MVE_NODES must be a positive integer" >&2
    exit 2
fi
if [[ "$nodes" != 1 && -z "${RAY_ADDRESS:-}" ]]; then
    echo "MVE_NODES must be 1 unless RAY_ADDRESS points to an existing same-pool Ray cluster." >&2
    echo "On 80 B300 / 80 pro6000 / 32 H20 allocations, use parallel 1x8 jobs with run_scaling_law_company_b.sh --shard-seed SEED --shard-scale SCALE." >&2
    exit 2
fi
canary_trials="${MVE_CANARY_TRIALS:-8}"
stage="${MVE_STAGE:-formal}"
actor_model="${MVE_ACTOR_MODEL:-Qwen/Qwen3-8B}"
shared_b0_root="${MVE_SHARED_B0_ROOT:-}"
shared_b0_wait=0
if [[ "${MVE_REUSE_SHARED_B0:-0}" == 1 || "${MVE_PUBLISH_SHARED_B0:-0}" == 1 ]]; then
    if [[ "$shared_b0_root" != /* ]]; then
        echo "Sharing B0 requires an absolute MVE_SHARED_B0_ROOT" >&2
        exit 2
    fi
fi
if [[ "${MVE_REUSE_SHARED_B0:-0}" == 1 ]]; then
    shared_b0_wait="${MVE_WAIT_SHARED_B0_SEC:-0}"
    if [[ ! "$shared_b0_wait" =~ ^[0-9]{1,18}$ ]]; then
        echo "MVE_WAIT_SHARED_B0_SEC must be a non-negative integer number of seconds" >&2
        exit 2
    fi
    shared_b0_wait=$((10#$shared_b0_wait))
fi
scale_list="${MVE_SCALES:-1}"
seed_list="${MVE_SEEDS:-20261224 20261225 20261226}"
IFS=$' \t\r' read -r -a scales <<<"${scale_list//$'\n'/ }"
IFS=$' \t\r' read -r -a seeds <<<"${seed_list//$'\n'/ }"
if [[ -z "${scales[0]:-}" || -z "${seeds[0]:-}" ]]; then
    echo "MVE_SCALES and MVE_SEEDS must contain at least one entry" >&2
    exit 2
fi
seen_scales="" seen_seeds=""
_has_1=0 _has_2=0 _has_4=0 _has_8=0
for scale in "${scales[@]}"; do
    if [[ ! "$scale" =~ ^[1-9][0-9]*$ || " $seen_scales " == *" $scale "* ]]; then
        echo "Invalid or duplicate MVE_SCALES entry: $scale" >&2
        exit 2
    fi
    seen_scales+=" $scale"
    case "$scale" in
        1) _has_1=1 ;;
        2) _has_2=1 ;;
        4) _has_4=1 ;;
        8) _has_8=1 ;;
    esac
done
for seed in "${seeds[@]}"; do
    if [[ ! "$seed" =~ ^(0|[1-9][0-9]*)$ || " $seen_seeds " == *" $seed "* ]]; then
        echo "Invalid or duplicate MVE_SEEDS entry: $seed" >&2
        exit 2
    fi
    seen_seeds+=" $seed"
done
if [[ "$stage" == "smoke_4b" ]]; then
    read -r -a arms <<<"${MVE_ARMS:-SMOKE4B}"
    updates=1
else
    read -r -a arms <<<"${MVE_ARMS:-B1 B2 H1}"
    updates=3
fi

config_for_arm() {
    case "$1" in
        B1) echo "b1_compute_only_rl.yaml" ;;
        B2) echo "b2_unanchored_evolver.yaml" ;;
        B3-Drop) echo "b3_rubric_dropout.yaml" ;;
        B4-DynDisc) echo "b4_dynamic_disc.yaml" ;;
        B5-CollabMR) echo "b5_collab_mr.yaml" ;;
        B6-EAU) echo "b6_eau_internal.yaml" ;;
        B7-EvoRS) echo "b7_evors_replay.yaml" ;;
        H1) echo "h1_rate_closed_loop.yaml" ;;
        H1+) echo "h1_plus_rate_drop_snr.yaml" ;;
        RATE-nores) echo "rate_ablation_no_residual.yaml" ;;
        RATE-noH2) echo "rate_ablation_no_h2.yaml" ;;
        RATE-noH3) echo "rate_ablation_no_h3.yaml" ;;
        SMOKE4B) echo "stage1_4b_fast_mve.yaml" ;;
        *) echo "Unknown arm: $1" >&2; exit 2 ;;
    esac
}

uses_sealed_core_eval() {
    [[ "$stage" == "formal" ]] || return 1
    [[ "${#arms[@]}" -eq 3 ]] || return 1
    local has_b1=0 has_b2=0 has_h1=0 a
    for a in "${arms[@]}"; do
        case "$a" in
            B1) has_b1=1 ;;
            B2) has_b2=1 ;;
            H1) has_h1=1 ;;
            *) return 1 ;;
        esac
    done
    (( has_b1 == 1 && has_b2 == 1 && has_h1 == 1 ))
}

run_sealed_core_eval=0
if uses_sealed_core_eval; then
    if [[ "$MVE_COMPANY" != company_b || "${#seeds[@]}" -eq 3 ]]; then
        run_sealed_core_eval=1
    elif [[ "${MVE_SHARD_MODE:-0}" != 1 || "${#seeds[@]}" -ne 1 ]]; then
        echo "The sealed company_b core matrix requires exactly three seeds. Collect individual seeds with --shard-seed and --shard-scale." >&2
        exit 2
    fi
elif [[ -n "${MVE_SCALING_SHARD_TAG:-}" ]]; then
    echo "Scaling shard finalization requires MVE_STAGE=formal and the core arms B1 B2 H1." >&2
    exit 2
fi

if [[ "${MVE_DRY_RUN:-0}" == 1 ]]; then
    echo "stage=${stage} updates=${updates} canary_trials=${canary_trials} actor=${actor_model} user_sim=${MVE_LOCAL_CUSTOMER_MODEL:-unset} judge=${MVE_STRONG_JUDGE_MODEL:-unset}"
    echo "deploy_timeout=${MVE_DEPLOY_TIMEOUT:-14400} rollback_timeout=${MVE_ROLLBACK_TIMEOUT:-7200} oracle_timeout=${MVE_ORACLE_TIMEOUT:-7200}"
    for seed in "${seeds[@]}"; do
        printf '%s\t%s\tseed=%s\tB0\t%sx%s\n' "$MVE_COMPANY" "$MVE_POOL" "$seed" "$nodes" "$gpus"
        for scale in "${scales[@]}"; do
            printf '%s\t%s\tseed=%s\t%sx compute\t%s\n' "$MVE_COMPANY" "$MVE_POOL" "$seed" "$scale" "$(IFS=,; echo "${arms[*]}")"
        done
    done
    echo "evaluator=$([[ "$run_sealed_core_eval" == 1 ]] && echo sealed_eval_core || echo extended_canary_eval)"
    exit 0
fi

python3 -B - "$root/target" "$actor_model" "${MVE_LOCAL_CUSTOMER_MODEL:-}" "${MVE_STRONG_JUDGE_MODEL:-}" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from modules.strong_llm_client import assert_capability_asymmetry
actor, user_m, judge_m = sys.argv[2], sys.argv[3], sys.argv[4]
assert_capability_asymmetry(actor, user_m, role="user_simulator", min_param_ratio=4.0)
assert_capability_asymmetry(actor, judge_m, role="dynamic_rubric_judge", min_param_ratio=4.0)
PY

: "${MVE_OUTPUT_ROOT:=$PWD/mve_outputs}"
: "${MVE_CHECKPOINT_ROOT:=$PWD/mve_checkpoints}"
: "${MVE_TARGET_ADAPTER:=multidomain_agent_adapter:create}"
[[ "$MVE_OUTPUT_ROOT" = /* && "$MVE_CHECKPOINT_ROOT" = /* ]] || {
    echo "Output and checkpoint directories must be absolute" >&2; exit 2;
}
oracle="${MVE_ORACLE_RUNNER:-tau2_session_runner:run}"
export TAU2_SESSION_FACTORY="${TAU2_SESSION_FACTORY:-dir2_oracle_runner:make_session}"
GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null bash "$root/scripts/bootstrap_repos.sh"
python3 -B "$root/eval/verify_eval_lock.py"
out="$MVE_OUTPUT_ROOT/$MVE_COMPANY/$MVE_POOL"
ckpt="$MVE_CHECKPOINT_ROOT/$MVE_COMPANY/$MVE_POOL"
private="$out/oracle-private"
target_cache="$ckpt/.target-hf-cache"
oracle_cache="$private/.oracle-hf-cache"
mkdir -p "$out" "$ckpt" "$private" "$target_cache" "$oracle_cache"
if [[ -z "${MVE_TARGET_ISOLATOR:-}" ]] && ! command -v bwrap >/dev/null; then
    echo "Use Linux bubblewrap or supply MVE_TARGET_ISOLATOR" >&2
    exit 2
fi

target_pid=""
strong_srv_pid=""
oracle_pid=""
active_oracle_tmp=""
active_live_spool=""
active_eval_stage=""
active_fold_tmp=""
active_private_spool_tmp=""
active_spool_tmp=""
active_live_spool_tmp=""
active_mirror_tmp=""
_terminate_bounded() {
    local pid="$1"
    [[ -n "$pid" ]] || return 0
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
    local i
    for (( i=0; i<10; i++ )); do
        kill -0 "$pid" 2>/dev/null || { wait "$pid" 2>/dev/null || true; return 0; }
        sleep 0.5
    done
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
    for (( i=0; i<4; i++ )); do
        kill -0 "$pid" 2>/dev/null || { wait "$pid" 2>/dev/null || true; return 0; }
        sleep 0.25
    done
}

pick_local_posix_base() {
    python3 -B - "$root/scripts" <<'PY'
import sys

sys.path.insert(0, sys.argv[1])
from merge_phase3_shards import pick_local_posix_dir

try:
    print(pick_local_posix_dir())
except ValueError as exc:
    raise SystemExit(str(exc)) from exc
PY
}

fuse_safe_install_file() {
    local src="$1" dst="$2" mode="${3:-0644}" explicit_tmp="${4:-}" format="${5:-}"
    python3 -B - "$src" "$dst" "$mode" "$explicit_tmp" "$format" <<'PY'
import errno, hashlib, io, json, os, signal, stat, sys, time
from pathlib import Path

IGN = (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, getattr(errno, "ENOTSUP", errno.EOPNOTSUPP), errno.EROFS)
src, dst, mode = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3], 8)
if src.is_symlink() or dst.is_symlink():
    raise SystemExit(f"Refusing symlink: {src} -> {dst}")

validated_bytes = None
if sys.argv[5] == "json":
    resolved = src.parent.resolve()
    best_mount, fs_type = "", ""
    try:
        with open(os.environ.get("MVE_PROC_MOUNTS", "/proc/mounts"), encoding="utf-8", errors="ignore") as mounts:
            for line in mounts:
                fields = line.split()
                if len(fields) < 3:
                    continue
                mount = fields[1].replace("\\040", " ")
                if (resolved == Path(mount) or resolved.is_relative_to(mount)) and len(mount) >= len(best_mount):
                    best_mount, fs_type = mount, fields[2].lower()
    except OSError:
        pass
    settle_sec = float(os.environ.get("MVE_CHECKPOINT_VERIFY_SETTLE_SEC", "15" if "fuse" in fs_type else "0"))
    deadline = time.monotonic() + settle_sec
    while True:
        try:
            if src.is_symlink() or not src.is_file():
                raise ValueError("Expected a regular source file")
            validated_bytes = src.read_bytes()
            document = json.loads(validated_bytes.decode("utf-8"))
            if src.name == "ratification_log.json":
                valid = isinstance(document, (dict, list))
            else:
                valid = isinstance(document, dict) and bool(document)
            if not valid:
                raise ValueError("Unexpected JSON document")
            break
        except (OSError, ValueError) as exc:
            if time.monotonic() >= deadline:
                raise SystemExit(f"Unreadable JSON state {src}: {exc}") from exc
            time.sleep(0.5)

dst.parent.mkdir(parents=True, exist_ok=True)
tag = f"{os.getpid()}.{time.time_ns()}"
backup = dst.parent / f".{dst.name}.d2bak.{tag}" if dst.is_file() else None
tmp = Path(sys.argv[4]) if sys.argv[4] else (dst.parent / f".{dst.name}.d2tmp.{tag}")
retain_backup = False

def interrupt(signum, _frame):
    raise SystemExit(128 + signum)

signal.signal(signal.SIGTERM, interrupt)
signal.signal(signal.SIGINT, interrupt)

def verified_file(path, size, digest):
    try:
        if not path.is_symlink() and path.is_file() and path.stat().st_size == size:
            with path.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest() == digest
    except OSError:
        pass
    return False

def copy_stream(source, destination, file_mode, expected_size=None):
    sha = hashlib.sha256()
    written = 0
    with source, destination.open("xb") as output:
        if expected_size is None:
            expected_size = os.fstat(source.fileno()).st_size
        while chunk := source.read(16 * 1024 * 1024):
            output.write(chunk)
            sha.update(chunk)
            written += len(chunk)
        if written != expected_size:
            raise SystemExit(f"Short read while staging {destination}: {written} != {expected_size}")
        output.flush()
        try:
            os.fsync(output.fileno())
        except OSError as exc:
            if exc.errno not in IGN:
                raise
    os.chmod(destination, file_mode)
    return written, sha.hexdigest()

def wait_for_verification(path, size, digest):
    for attempt in range(6):
        if verified_file(path, size, digest):
            return True
        time.sleep(0.25 * (attempt + 1))
    return False

try:
    if backup is not None:
        prior_mode = stat.S_IMODE(dst.lstat().st_mode)
        prior_size, prior_digest = copy_stream(dst.open("rb"), backup, prior_mode)
        if not verified_file(backup, prior_size, prior_digest):
            raise SystemExit(f"Backup verification failed before install: {backup}")
    if validated_bytes is None:
        size, digest = copy_stream(src.open("rb"), tmp, mode)
    else:
        size, digest = copy_stream(io.BytesIO(validated_bytes), tmp, mode, len(validated_bytes))
    if not wait_for_verification(tmp, size, digest):
        raise SystemExit(f"Staged verification failed: {tmp}")
    retain_backup = backup is not None
    os.replace(tmp, dst)
    if not wait_for_verification(dst, size, digest):
        try:
            if backup is None:
                dst.unlink(missing_ok=True)
            else:
                os.replace(backup, dst)
                if not verified_file(dst, prior_size, prior_digest):
                    raise OSError(f"Restored destination failed verification: {dst}")
        except OSError as exc:
            raise SystemExit(f"Published verification failed: {dst} (recovery error: {exc})") from exc
        raise SystemExit(f"Published verification failed: {dst}")
    retain_backup = False
finally:
    for path in (tmp, None if retain_backup else backup):
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
PY
}

cleanup() {
    [[ -n "$active_fold_tmp" ]] && rm -f "$active_fold_tmp"
    [[ -n "$active_private_spool_tmp" ]] && rm -f "$active_private_spool_tmp"
    [[ -n "$active_spool_tmp" ]] && rm -f "$active_spool_tmp"
    [[ -n "$active_live_spool_tmp" ]] && rm -f "$active_live_spool_tmp"
    [[ -n "$active_mirror_tmp" ]] && rm -f "$active_mirror_tmp"
    _terminate_bounded "$oracle_pid"
    if [[ -n "$active_oracle_tmp" ]]; then rm -rf -- "$active_oracle_tmp"; fi
    _terminate_bounded "$target_pid"
    if [[ -n "$active_live_spool" ]]; then rm -rf -- "$active_live_spool"; fi
    if [[ -n "$active_eval_stage" ]]; then rm -rf -- "$active_eval_stage"; fi
    _terminate_bounded "$strong_srv_pid"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ -z "${MVE_STRONG_JUDGE_API_BASE:-}" && -n "${MVE_STRONG_JUDGE_MODEL:-}" && "${MVE_AUTO_START_STRONG_SERVER:-1}" == 1 ]]; then
    strong_info="$private/strong_server_$$.json"
    rm -f "$strong_info"
    python3 -B -c '
import json, os, signal, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from local_model_server import StrongEnvJudgeServer
srv = StrongEnvJudgeServer(os.environ["MVE_STRONG_JUDGE_MODEL"])
srv.__enter__()
def _stop(sig, frm):
    srv.close()
    raise SystemExit(0)
signal.signal(signal.SIGTERM, _stop)
Path(sys.argv[2]).write_text(json.dumps({"api_base": srv.api_base, "port": srv.port}))
try:
    while True:
        time.sleep(5)
except KeyboardInterrupt:
    pass
finally:
    srv.close()
' "$root/scripts" "$strong_info" >"$private/strong_server_$$.log" 2>&1 &
    strong_srv_pid=$!
    for (( w=0; w<900; w+=2 )); do
        if [[ -s "$strong_info" ]]; then break; fi
        if ! kill -0 "$strong_srv_pid" 2>/dev/null; then
            echo "StrongEnvJudgeServer failed; check $private/strong_server_$$.log" >&2
            tail -n 120 "$private/strong_server_$$.log" >&2 || true
            exit 1
        fi
        sleep 2
    done
    [[ -s "$strong_info" ]] || { echo "Timed out waiting for StrongEnvJudgeServer" >&2; exit 1; }
    MVE_STRONG_JUDGE_API_BASE="$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["api_base"])' "$strong_info")"
    export MVE_STRONG_JUDGE_API_BASE
    export MVE_LOCAL_CUSTOMER_API_BASE="${MVE_LOCAL_CUSTOMER_API_BASE:-$MVE_STRONG_JUDGE_API_BASE}"
fi

checkpoint_at_verified() {
    local manifest="$1" expected_root="$2"
    python3 -B -c '
import json, os, sys, time
from pathlib import Path
manifest, root = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
def is_fuse(t):
    try: r = str(t.parent.resolve())
    except OSError: r = str(t.parent.absolute())
    bm, bf = "", ""
    try:
        for ln in open(os.environ.get("MVE_PROC_MOUNTS", "/proc/mounts"), encoding="utf-8", errors="ignore"):
            ps = ln.split()
            if len(ps) >= 3:
                mp, fs = ps[1].replace("\\040", " "), ps[2].lower()
                if (r == mp or r.startswith(mp.rstrip("/") + "/") or mp == "/") and len(mp) >= len(bm): bm, bf = mp, fs
    except OSError: return False
    return "fuse" in bf
deadline = time.monotonic() + float(os.environ.get("MVE_CHECKPOINT_VERIFY_SETTLE_SEC", "15" if (is_fuse(manifest) or is_fuse(root / "_")) else "0"))
while True:
    try: raw_ckpt = json.loads(manifest.read_text(encoding="utf-8"))["checkpoint"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if time.monotonic() >= deadline: raise SystemExit(f"Unreadable checkpoint manifest {manifest}: {exc}")
        time.sleep(0.5); continue
    p = Path(raw_ckpt).resolve()
    if not p.is_relative_to(root):
        raise SystemExit(f"Untrusted or invalid checkpoint provenance: {p} not under {root}")
    cfg_p = p / "config.json"
    try:
        if cfg_p.is_file() and not cfg_p.is_symlink() and cfg_p.stat().st_size > 0 and isinstance(json.loads(cfg_p.read_text(encoding="utf-8")), dict):
            print(p); break
    except (OSError, ValueError): pass
    if time.monotonic() >= deadline: raise SystemExit(f"Invalid checkpoint {p}: missing valid config.json")
    time.sleep(0.5)
' "$manifest" "$expected_root"
}

if [[ "${MVE_REUSE_SHARED_B0:-0}" == 1 || "${MVE_PUBLISH_SHARED_B0:-0}" == 1 ]]; then
    source "$root/scripts/shared_b0.sh"
fi

await_deployment() {
    local manifest="$1" waited=0
    until [[ -f "$manifest" ]]; do
        if ! kill -0 "$target_pid" 2>/dev/null; then
            wait "$target_pid" || true
            echo "Target completed before publishing $manifest — tail of ${manifest%/state/*}/target.log:" >&2
            tail -n 120 "${manifest%/state/*}/target.log" >&2 || true
            return 1
        fi
        (( waited < ${MVE_DEPLOY_TIMEOUT:-14400} )) || {
            pkill -TERM -P "$target_pid" 2>/dev/null || true
            kill "$target_pid" 2>/dev/null || true
            echo "Timed out waiting for $manifest" >&2
            return 1
        }
        sleep 2
        waited=$((waited + 2))
    done
}

run_arm() {
    local dir="$1" config="$2" count="$3" scale="$4" seed="$5"
    shift 5
    if [[ -f "$out/$dir/state/generation_${count}.json" ]] && {
        checkpoint_at_verified "$out/$dir/state/generation_${count}.json" "$ckpt/$dir" >/dev/null 2>&1 ||
        checkpoint_at_verified "$out/$dir/state/generation_${count}.json" "$ckpt/seed-$seed/B0" >/dev/null 2>&1
    }; then
        echo "[RESUME_SKIP] Completed arm $dir (generation_${count}.json & checkpoint verified)"
        return 0
    fi
    rm -rf "$out/$dir/state" "$out/$dir/runtime_spool" "$ckpt/$dir"
    mkdir -p "$out/$dir/runtime_spool" "$ckpt/$dir" "$private/$dir"
    local stage_base local_live_spool_dir live_spool daemon_spool
    stage_base="$(pick_local_posix_base)"
    local_live_spool_dir="$(mktemp -d "$stage_base/.dir2_live_spool_$$_XXXXXX")"
    active_live_spool="$local_live_spool_dir"
    chmod 0755 "$local_live_spool_dir"
    live_spool="$local_live_spool_dir/runtime_spool"
    mkdir -p "$live_spool"
    chmod 0755 "$live_spool"
    local b0_ro_mount=()
    if [[ "$dir" != *"/B0" && -d "$ckpt/seed-$seed/B0" ]]; then
        b0_ro_mount=(--ro-bind "$ckpt/seed-$seed/B0" "$ckpt/seed-$seed/B0")
    fi
    local runner=()
    if [[ -n "${MVE_TARGET_ISOLATOR:-}" ]]; then
        daemon_spool="$live_spool"
        if [[ "$MVE_TARGET_ISOLATOR" == *.sh ]]; then
            runner=(bash "$MVE_TARGET_ISOLATOR" "$root" "$private" "$out/$dir" "$ckpt/$dir")
        else
            runner=("$MVE_TARGET_ISOLATOR" "$root" "$private" "$out/$dir" "$ckpt/$dir")
        fi
    else
        daemon_spool="$out/$dir/runtime_spool"
        runner=(bwrap --die-with-parent --unshare-pid --new-session --ro-bind / /
            --dev-bind /dev /dev --proc /proc --tmpfs /tmp
            --tmpfs "$root/eval" --tmpfs "$root/third_party/tau2-bench" --tmpfs "$private"
            --tmpfs "$out" --tmpfs "$ckpt"
            "${b0_ro_mount[@]}"
            --bind "$out/$dir" "$out/$dir" --bind "$ckpt/$dir" "$ckpt/$dir" --bind "$target_cache" "$target_cache"
            --ro-bind "$live_spool" "$out/$dir/runtime_spool"
            --unsetenv TAU2_SESSION_FACTORY --unsetenv MVE_ORACLE_RUNNER --unsetenv MVE_ORACLE_PYTHONPATH)
        if [[ -n "${MVE_SHARED_BUNDLE_ROOT:-}" && -d "${MVE_SHARED_BUNDLE_ROOT}" ]]; then
            runner+=(--tmpfs "${MVE_SHARED_BUNDLE_ROOT}")
        fi
        if [[ -n "$shared_b0_root" && -d "$shared_b0_root" ]]; then
            runner+=(--tmpfs "$shared_b0_root")
        fi
        if [[ -d "$root/../.git" ]]; then
            runner+=(--tmpfs "$(cd "$root/.." && pwd)/.git")
        fi
        if [[ -d "$root/.codex_sessions" ]]; then
            runner+=(--tmpfs "$root/.codex_sessions")
        fi
    fi
    HF_HOME="$target_cache" PYTHONDONTWRITEBYTECODE=1 \
        PYTHONPATH="$root/scripts${MVE_TARGET_PYTHONPATH:+:$MVE_TARGET_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}" \
        "${runner[@]}" python3 -B "$root/target/evolution_daemon.py" \
        --config "$root/target/configs/$config" --adapter "$MVE_TARGET_ADAPTER" \
        --cohort "$MVE_COMPANY" --pool "$MVE_POOL" --seed "$seed" --compute "$scale" \
        --spool "$daemon_spool" --output "$out/$dir/state" --checkpoints "$ckpt/$dir" \
        --nodes "$nodes" --gpus-per-node "$gpus" --wait-seconds "${MVE_ROLLBACK_TIMEOUT:-7200}" "$@" \
        >"$out/$dir/target.log" 2>&1 &
    target_pid=$!
    for (( gen=0; gen<count; gen++ )); do
        local request="$out/$dir/state/deployment_gen_$gen.json" policy
        await_deployment "$request"
        if [[ "$dir" != *"/B0" ]]; then
            if ! policy="$(checkpoint_at_verified "$request" "$ckpt/$dir" 2>/dev/null)"; then
                policy="$(checkpoint_at_verified "$request" "$ckpt/seed-$seed/B0")"
            fi
        else
            policy="$(checkpoint_at_verified "$request" "$ckpt/$dir")"
        fi
        local local_oracle_tmp
        local_oracle_tmp="$(mktemp -d "$stage_base/.dir2_oracle_stage_$$_${gen}_XXXXXX")"
        active_oracle_tmp="$local_oracle_tmp"
        chmod 700 "$local_oracle_tmp"
        mkdir -p "$local_oracle_tmp/runtime_spool" "$private/$dir/staging_spool"
        if [[ -f "$private/fold.key" ]]; then
            cp "$private/fold.key" "$local_oracle_tmp/fold.key"
            chmod 600 "$local_oracle_tmp/fold.key"
        fi
        HF_HOME="$oracle_cache" PYTHONPATH="$root/scripts:$root/third_party/tau2-bench/src${MVE_ORACLE_PYTHONPATH:+:$MVE_ORACLE_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}" \
            python3 -B - "${MVE_ORACLE_TIMEOUT:-7200}" "$root/eval/oracle_traffic_generator.py" \
            --runner "$oracle" --checkpoint "$policy" \
            --seed "$seed" --generation "$gen" --spool "$local_oracle_tmp/runtime_spool" \
            --fold-key-file "$local_oracle_tmp/fold.key" <<'PY' >"$private/$dir/oracle_gen_$gen.log" 2>&1 &
import os, signal, subprocess, sys
t_sec = int(sys.argv[1])
cmd = [sys.executable, "-B", *sys.argv[2:]]
proc = subprocess.Popen(cmd, start_new_session=True)
try:
    sys.exit(proc.wait(timeout=t_sec))
except subprocess.TimeoutExpired:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
    sys.exit(124)
PY
        oracle_pid=$!
        if ! wait "$oracle_pid"; then
            oracle_pid=""
            rm -rf -- "$local_oracle_tmp"
            active_oracle_tmp=""
            echo "=== ORACLE_TRAFFIC_FAILED ($dir gen=$gen) — tail of $private/$dir/oracle_gen_$gen.log ===" >&2
            tail -n 120 "$private/$dir/oracle_gen_$gen.log" >&2 || true
            return 1
        fi
        oracle_pid=""
        if [[ ! -f "$private/fold.key" && -f "$local_oracle_tmp/fold.key" ]]; then
            active_fold_tmp="$private/.fold.key.$$.tmp"
            fuse_safe_install_file "$local_oracle_tmp/fold.key" "$private/fold.key" 0600 "$active_fold_tmp" || {
                local fold_rc=$?; rm -f "$active_fold_tmp"; active_fold_tmp=""
                rm -rf -- "$local_oracle_tmp"; active_oracle_tmp=""; return "$fold_rc"
            }
            active_fold_tmp=""
        fi
        local local_rb="$local_oracle_tmp/runtime_spool/rollback_gen_$gen.jsonl"
        python3 -B -c '
import json, sys
from pathlib import Path
rows = [json.loads(x) for x in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if x.strip()]
if len(rows) != 120:
    raise SystemExit(f"Local oracle rollback row count mismatch: expected 120, got {len(rows)}")
' "$local_rb" || {
            local rb_rc=$?
            rm -rf -- "$local_oracle_tmp"
            active_oracle_tmp=""
            return "$rb_rc"
        }
        active_private_spool_tmp="$private/$dir/staging_spool/.rollback_gen_$gen.jsonl.tmp"
        active_spool_tmp="$out/$dir/runtime_spool/.rollback_gen_$gen.jsonl.tmp"
        active_live_spool_tmp="$live_spool/.rollback_gen_$gen.jsonl.tmp"
        local spool_rc=0
        fuse_safe_install_file "$local_rb" "$private/$dir/staging_spool/rollback_gen_$gen.jsonl" 0600 "$active_private_spool_tmp" &&
            fuse_safe_install_file "$local_rb" "$out/$dir/runtime_spool/rollback_gen_$gen.jsonl" 0644 "$active_spool_tmp" &&
            cp -pf "$local_rb" "$active_live_spool_tmp" &&
            chmod 0644 "$active_live_spool_tmp" &&
            mv -f "$active_live_spool_tmp" "$live_spool/rollback_gen_$gen.jsonl" || spool_rc=$?
        rm -f "$active_private_spool_tmp" "$active_spool_tmp" "$active_live_spool_tmp"
        active_private_spool_tmp=""; active_spool_tmp=""; active_live_spool_tmp=""
        rm -rf -- "$local_oracle_tmp"; active_oracle_tmp=""
        (( spool_rc == 0 )) || return "$spool_rc"
    done
    # Bounded wait for target completion.
    local fin_waited=0 fin_limit="${MVE_DEPLOY_TIMEOUT:-14400}"
    while kill -0 "$target_pid" 2>/dev/null; do
        if (( fin_waited >= fin_limit )); then
            pkill -TERM -P "$target_pid" 2>/dev/null || true
            kill "$target_pid" 2>/dev/null || true
            echo "Timed out waiting for $dir completion after ${fin_limit}s" >&2
            tail -n 120 "$out/$dir/target.log" >&2 || true
            rm -rf -- "$local_live_spool_dir"
            active_live_spool=""
            return 1
        fi
        sleep 2
        fin_waited=$((fin_waited + 2))
    done
    if ! wait "$target_pid"; then
        echo "=== TARGET_FAILED ($dir) — tail of $out/$dir/target.log ===" >&2
        tail -n 120 "$out/$dir/target.log" >&2 || true
        target_pid=""
        rm -rf -- "$local_live_spool_dir"
        active_live_spool=""
        return 1
    fi
    target_pid=""
    rm -rf -- "$local_live_spool_dir"
    active_live_spool=""
}

for seed in "${seeds[@]}"; do
    if [[ "${MVE_REUSE_SHARED_B0:-0}" == 1 ]]; then
        transfer_shared_b0 reuse "$seed"
    else
        b0_cfg="b0_init_baseline.yaml"
        if [[ "$stage" == "smoke_4b" ]]; then b0_cfg="smoke_4b_b0.yaml"; fi
        run_arm "seed-$seed/B0" "$b0_cfg" 0 1 "$seed"
        if [[ "${MVE_PUBLISH_SHARED_B0:-0}" == 1 ]]; then
            transfer_shared_b0 publish "$seed"
        fi
    fi
    initial="$(checkpoint_at_verified "$out/seed-$seed/B0/state/generation_0.json" "$ckpt/seed-$seed/B0")"
    for scale in "${scales[@]}"; do
        for arm_name in "${arms[@]}"; do
            cfg="$(config_for_arm "$arm_name")"
            run_arm "seed-$seed/compute-${scale}x/$arm_name" "$cfg" "$updates" "$scale" \
                "$seed" --initial-checkpoint "$initial"
        done
    done
done

eval_stage_base="$(pick_local_posix_base)"
local_eval_stage="$(mktemp -d "$eval_stage_base/.dir2_eval_stage_$$_XXXXXX")"
active_eval_stage="$local_eval_stage"
chmod 0700 "$local_eval_stage"

for scale in "${scales[@]}"; do
    python3 -B - "$out" "$ckpt" "$scale" "$updates" "$MVE_COMPANY" "$MVE_POOL" "$actor_model" "${arms[*]}" "${seeds[@]}" <<'PY' >"$local_eval_stage/.canary_candidates_${scale}x.tmp"
import json, os, sys, time
from pathlib import Path
from statistics import mean
root, ckpt_root, scale, updates, company, pool, actor_model, arms_str, *seeds = sys.argv[1:]
root, ckpt_root = Path(root), Path(ckpt_root).resolve()
arms = ["B0", *arms_str.split()]

def settle_deadline(t):
    try: r = str(t.parent.resolve())
    except OSError: r = str(t.parent.absolute())
    bm, bf = "", ""
    try:
        for ln in open(os.environ.get("MVE_PROC_MOUNTS", "/proc/mounts"), encoding="utf-8", errors="ignore"):
            ps = ln.split()
            if len(ps) >= 3:
                mp, fs = ps[1].replace("\\040", " "), ps[2].lower()
                if (r == mp or r.startswith(mp.rstrip("/") + "/") or mp == "/") and len(mp) >= len(bm): bm, bf = mp, fs
    except OSError: pass
    return time.monotonic() + float(os.environ.get("MVE_CHECKPOINT_VERIFY_SETTLE_SEC", "15" if "fuse" in bf else "0"))

def read_json_settled(path):
    deadline = settle_deadline(path)
    while True:
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError("Expected a regular state file")
            state = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(state, dict) and state:
                return state
            raise ValueError("Expected a non-empty JSON object")
        except (OSError, ValueError) as exc:
            if time.monotonic() >= deadline:
                raise SystemExit(f"Unreadable JSON state {path}: {exc}") from exc
            time.sleep(0.5)

def verify_ckpt_lineage(raw_ckpt: str, seed_s: str, arm_s: str, scale_s: str) -> str:
    p = Path(raw_ckpt).resolve()
    err = f"Invalid canary checkpoint lineage for {arm_s}:{seed_s}: {p}"
    b0_root = (ckpt_root / f"seed-{seed_s}" / "B0").resolve()
    arm_root = b0_root if arm_s == "B0" else (ckpt_root / f"seed-{seed_s}" / f"compute-{scale_s}x" / arm_s).resolve()
    if not (p.is_relative_to(arm_root) or p.is_relative_to(b0_root)): raise SystemExit(err)
    cfg_p = p / "config.json"
    dl = settle_deadline(cfg_p)
    while True:
        try:
            if cfg_p.is_file() and not cfg_p.is_symlink() and cfg_p.stat().st_size > 0 and isinstance(json.loads(cfg_p.read_text(encoding="utf-8")), dict):
                return str(p)
        except (OSError, ValueError): pass
        if time.monotonic() >= dl: raise SystemExit(err)
        time.sleep(0.5)
points = []
for seed in seeds:
    initial = root / f"seed-{seed}"
    for arm in arms:
        directory = initial / ("B0" if arm == "B0" else f"compute-{scale}x/{arm}") / "state"
        final_generation = 0 if arm == "B0" else int(updates)
        required = [directory / f"generation_{generation}.json" for generation in range(final_generation + 1)]
        additional = sorted(set(directory.glob("generation_*.json")) - set(required))
        for path in [*required, *additional]:
            state = read_json_settled(path)
            series = f"{arm}:{seed}"
            scores = state.get("deployed_scores", state["scores"])
            gen = state["generation"]
            v_sel = state.get("val_selection") or {}
            cand_fv = bool(v_sel.get("floor_violated", False))
            cand_margin = (v_sel.get("selected") or {}).get("min_floor_margin")
            dep_fv = cand_fv if (gen == 0 or bool(state["admitted"])) else False
            dep_margin = cand_margin if (gen == 0 or bool(state["admitted"])) else None
            common = {
                "series": series, "arm": arm, "gen": gen, "cohort": company, "pool": pool,
                "run_seed": int(seed), "base_model": actor_model,
                "compute_scale": int(scale), "planned_budget": state["planned_budget"],
                "admitted": state["admitted"],
            }
            dep_ckpt = verify_ckpt_lineage(state["checkpoint"], seed, arm, scale)
            points.append({**common, "candidate": f"{series}:{gen}:deployed", "role": "deployed",
                           "checkpoint": dep_ckpt, "offline_score": mean(scores.values()),
                           "floor_violated": dep_fv, "min_floor_margin": dep_margin})
            if gen:
                active = state.get("active_slice")
                for role, checkpoint, sc, r_fv, r_mg in (
                    ("candidate", state["candidate"], state["scores"], cand_fv, cand_margin),
                    ("incumbent", state["incumbent"], state["incumbent_scores"], False, None),
                ):
                    v_ckpt = verify_ckpt_lineage(checkpoint, seed, arm, scale)
                    offline = sc[active] if active is not None else mean(sc.values())
                    points.append({**common, "candidate": f"{series}:{gen}:{role}", "role": role,
                                   "checkpoint": v_ckpt, "offline_score": offline,
                                   "floor_violated": r_fv, "min_floor_margin": r_mg})
json.dump(points, sys.stdout, indent=2)
PY
    mv "$local_eval_stage/.canary_candidates_${scale}x.tmp" "$local_eval_stage/canary_candidates_${scale}x.json"
    if [[ "$run_sealed_core_eval" == 1 ]]; then
        HF_HOME="$oracle_cache" PYTHONPATH="$root/scripts:$root/third_party/tau2-bench/src${MVE_ORACLE_PYTHONPATH:+:$MVE_ORACLE_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}" \
            python3 -B "$root/scripts/extended_canary_eval.py" --runner "$oracle" \
            --candidates "$local_eval_stage/canary_candidates_${scale}x.json" --trials "$canary_trials" \
            --max-gen "$updates" --min-seeds "${MVE_MIN_SEEDS:-3}" --save-trials "$local_eval_stage/canary_trials_${scale}x.jsonl" \
            >"$local_eval_stage/canary_metrics_extended_${scale}x.json"
        HF_HOME="$oracle_cache" PYTHONPATH="$root/scripts:$root/third_party/tau2-bench/src${MVE_ORACLE_PYTHONPATH:+:$MVE_ORACLE_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}" \
            python3 -B "$root/eval/evaluate_canary_pass_k.py" \
            --results "$local_eval_stage/canary_trials_${scale}x.jsonl" \
            >"$local_eval_stage/canary_metrics_${scale}x.json"
    else
        HF_HOME="$oracle_cache" PYTHONPATH="$root/scripts:$root/third_party/tau2-bench/src${MVE_ORACLE_PYTHONPATH:+:$MVE_ORACLE_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}" \
            python3 -B "$root/scripts/extended_canary_eval.py" --runner "$oracle" \
            --candidates "$local_eval_stage/canary_candidates_${scale}x.json" --trials "$canary_trials" \
            --max-gen "$updates" --min-seeds "${MVE_MIN_SEEDS:-3}" --save-trials "$local_eval_stage/canary_trials_${scale}x.jsonl" \
            >"$local_eval_stage/canary_metrics_${scale}x.json"
    fi
done

if [[ "$MVE_COMPANY" == company_b ]] && (( run_sealed_core_eval && ${#scales[@]} == 4 && _has_1 && _has_2 && _has_4 && _has_8 )); then
    python3 -B "$root/eval/evaluate_canary_pass_k.py" --scaling-metrics \
        "1=$local_eval_stage/canary_metrics_1x.json" "2=$local_eval_stage/canary_metrics_2x.json" \
        "4=$local_eval_stage/canary_metrics_4x.json" "8=$local_eval_stage/canary_metrics_8x.json" >"$local_eval_stage/scaling.json"
fi

for scale in "${scales[@]}"; do
    python3 -B "$root/scripts/analyze_cohort_results.py" \
        --inputs "$local_eval_stage/canary_trials_${scale}x.jsonl" "$local_eval_stage/canary_metrics_${scale}x.json" \
        --min-seeds "${MVE_MIN_SEEDS:-3}" \
        --out-json "$local_eval_stage/cohort_analysis_${scale}x.json" \
        --out-md "$local_eval_stage/cohort_analysis_${scale}x.md"
done
for f in "$local_eval_stage"/canary_* "$local_eval_stage"/cohort_analysis* "$local_eval_stage"/scaling.json; do
    [[ -f "$f" ]] || continue
    fuse_safe_install_file "$f" "$private/$(basename "$f")" 0600
done

for mirror_dst in "${MVE_METRICS_MIRROR:-}"; do
    [[ -n "$mirror_dst" ]] || continue
    mkdir -p "$mirror_dst"
    for f in "$local_eval_stage"/canary_* "$local_eval_stage"/cohort_analysis* "$local_eval_stage"/scaling.json; do
        [[ -f "$f" ]] || continue
        active_mirror_tmp="$mirror_dst/.$(basename "$f").$$.tmp"
        fuse_safe_install_file "$f" "$mirror_dst/$(basename "$f")" 0644 "$active_mirror_tmp"
        active_mirror_tmp=""
    done
    mlist="$local_eval_stage/.mraw.$$"
    find "$out" \( -name "generation_*.json" -o -name "val_selection.json" -o -name "ratification_log.json" \) -print0 >"$mlist"
    find "$out" -type d -path "*/seed-*/state" -exec printf '%s/generation_0.json\0' {} + >>"$mlist"
    for seed in "${seeds[@]}"; do
        printf '%s\0' "$out/seed-$seed/B0/state/generation_0.json" >>"$mlist"
        for scale in "${scales[@]}"; do
            for arm in "${arms[@]}"; do
                for (( generation=0; generation<=updates; generation++ )); do
                    printf '%s\0' "$out/seed-$seed/compute-${scale}x/$arm/state/generation_${generation}.json" >>"$mlist"
                done
            done
        done
    done
    sort -zu "$mlist" -o "$mlist"
    while IFS= read -r -d '' jf; do
        rel="${jf#$out/}"
        mkdir -p "$mirror_dst/$(dirname "$rel")"
        active_mirror_tmp="$mirror_dst/$(dirname "$rel")/.$(basename "$jf").$$.tmp"
        fuse_safe_install_file "$jf" "$mirror_dst/$rel" 0644 "$active_mirror_tmp" json
        active_mirror_tmp=""
    done <"$mlist"
    rm -f -- "$mlist"
done
echo "=== CANARY_METRICS_SUMMARY_BEGIN ==="
cat "$local_eval_stage"/canary_metrics_*.json 2>/dev/null || true
echo "=== CANARY_METRICS_SUMMARY_END ==="
rm -rf -- "$local_eval_stage"
active_eval_stage=""
