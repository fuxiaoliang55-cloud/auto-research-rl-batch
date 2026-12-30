#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${MVE_COMPANY:?Set the company cohort}"
: "${MVE_POOL:?Set the allocated resource pool}"
case "$MVE_COMPANY/$MVE_POOL" in
    company_b/B300|company_b/pro6000|company_b/H20) ;;
    *) echo "Company and pool do not match: $MVE_COMPANY/$MVE_POOL" >&2; exit 2 ;;
esac
if [[ -n "${MVE_ALLOCATED_POOL:-}" && "$MVE_ALLOCATED_POOL" != "$MVE_POOL" ]]; then
    echo "Scheduler allocation conflicts with MVE_POOL" >&2
    exit 2
fi

export WORKERS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nodes="${MVE_NODES:-1}"
gpus="${MVE_GPUS_PER_NODE:-8}"
seeds="${MVE_SEEDS:-20261224 20261225 20261226}"
save_freq="${MVE_VAL_SAVE_FREQ:-25}"
arms_default="B0 B2 B3_LASER_DE B4_DLER B5_LEASH H1_no_probe H1_zero_probe H1"
case "${MVE_COHORT_PHASE:-4}" in
    4) phase_arms="$arms_default" ;;
    5) phase_arms="$arms_default H1_v4" ;;
    *) echo "MVE_COHORT_PHASE must be 4 or 5" >&2; exit 2 ;;
esac
arms="${MVE_ARMS:-$phase_arms}"
arm_yaml() {
    case "$1" in
        B0) echo "mve_b0_grpo.yaml" ;;
        B2) echo "mve_b2_cond_len.yaml" ;;
        B3_ALP) echo "mve_b3_alp_exact.yaml" ;;
        B3_LASER_DE) echo "mve_b3_laser_de.yaml" ;;
        B4_DLER) echo "mve_b4_dler.yaml" ;;
        B5_LEASH) echo "mve_b5_leash.yaml" ;;
        B5_LACONIC) echo "mve_b5_laconic.yaml" ;;
        H1_no_probe) echo "mve_h1_no_probe.yaml" ;;
        H1_zero_probe) echo "mve_h1_zero_probe.yaml" ;;
        H1) echo "mve_h1_cm_voc_rl.yaml" ;;
        H1_v4) echo "mve_h1_v4_dyadic_voc_rl.yaml" ;;
        *) echo "Unknown arm: $1" >&2; return 2 ;;
    esac
}
# Canonicalize whitespace upfront so Bash space-delimited membership matches Python .split() identically.
seeds="$(python3 -B -c 'import sys; print(" ".join(sys.argv[1].split()))' "$seeds")"
arms="$(python3 -B -c 'import sys; print(" ".join(sys.argv[1].split()))' "$arms")"
[[ -n "$arms" ]] || { echo "MVE_ARMS must specify at least one arm" >&2; exit 2; }
read -r -a arm_ids <<<"$arms"
for arm in "${arm_ids[@]}"; do
    yaml="$(arm_yaml "$arm")"
    [[ -f "$root/target/configs/$yaml" ]] || { echo "Missing arm configuration: $yaml" >&2; exit 2; }
done
models=("$@")
(( ${#models[@]} > 0 )) || { echo "Supply at least one base model" >&2; exit 2; }
if [[ "${MVE_PHASE0_ONLY:-0}" == 1 && "${MVE_AGGREGATE_ONLY:-0}" == 1 ]]; then
    echo "MVE_PHASE0_ONLY and MVE_AGGREGATE_ONLY are mutually exclusive" >&2
    exit 2
fi

# Enforce >=3 DISTINCT training seeds upfront (Audit P0.6).
python3 - "$seeds" <<'PY'
import sys
s = [int(x) for x in sys.argv[1].split()]
if len(s) < 3 or len(set(s)) != len(s):
    raise SystemExit(f"Formal cohort requires >=3 DISTINCT integer training seeds, got: {s}")
PY

if [[ "${MVE_DRY_RUN:-0}" == 1 ]]; then
    mode=cohort
    if [[ "${MVE_PHASE0_ONLY:-0}" == 1 ]]; then
        mode=calibration
    elif [[ "${MVE_AGGREGATE_ONLY:-0}" == 1 ]]; then
        mode=aggregate
    elif [[ "${MVE_SHARD_MODE:-auto}" == worker ]]; then
        mode=worker
    fi
    printf 'mode=%s output=%s checkpoints=%s reuse_phase0=%s shards=%s\n' "$mode" \
        "${MVE_OUTPUT_ROOT:-unset}" "${MVE_CHECKPOINT_ROOT:-unset}" \
        "${MVE_REUSE_PHASE0_DIR:-unset}" "${MVE_MERGE_SHARDS_ROOT:-unset}"
    for model in "${models[@]}"; do
        printf '%s\t%s\t%s\t%sx%s\tseeds=[%s]\t%s\n' \
            "$MVE_COMPANY" "$MVE_POOL" "$model" "$nodes" "$gpus" "$seeds" "$([[ "$mode" == calibration ]] && echo 'Phase-0,B1' || echo "$arms")"
    done
    exit 0
fi

: "${MVE_OUTPUT_ROOT:?Set the cohort output directory}"
: "${MVE_CHECKPOINT_ROOT:?Set the cohort checkpoint directory}"
: "${MVE_TRAIN_DATA:=$root/target/configs/train_decontaminated_4096.parquet}"
: "${MVE_VALIDATION_DATA:=$MVE_TRAIN_DATA}"
: "${MVE_VAL_3BENCH:=$root/target/configs/val_3bench_clean.jsonl}"
: "${MVE_VAL_SHA:=$root/target/configs/val_3bench_clean.sha256}"
: "${MVE_VOC_LAMBDA:=0.0001}"
: "${MVE_FLOOR_TOL:=0.015}"
[[ "$MVE_OUTPUT_ROOT" = /* && "$MVE_CHECKPOINT_ROOT" = /* ]] || {
    echo "Output and checkpoint directories must be absolute" >&2; exit 2;
}

if [[ -d "$root/third_party/verl/.git" || "${MVE_BOOTSTRAP_GITHUB:-0}" == "1" ]]; then
    bash "$root/scripts/bootstrap_repos.sh"
fi
if [[ -n "${MVE_VERL_DIR:-}" ]]; then
    [[ -d "$MVE_VERL_DIR/verl" ]] || { echo "MVE_VERL_DIR must contain the verl package" >&2; exit 2; }
    ACTIVE_VERL_DIR="$(cd -- "$MVE_VERL_DIR" && pwd -P)"
    export MVE_VERL_DIR="$ACTIVE_VERL_DIR"
elif [[ -d "/root/code/verl/verl" && ( "${MVE_USE_CONTAINER_VERL:-0}" == "1" || ! -d "$root/third_party/verl/verl" ) ]]; then
    ACTIVE_VERL_DIR="/root/code/verl"
elif [[ -d "$root/third_party/verl/verl" ]]; then
    ACTIVE_VERL_DIR="$root/third_party/verl"
else
    ACTIVE_VERL_DIR=""
fi
export PYTHONPATH="$root/target${ACTIVE_VERL_DIR:+:$ACTIVE_VERL_DIR}${PYTHONPATH:+:$PYTHONPATH}"

if [[ "${MVE_AGGREGATE_ONLY:-0}" != 1 ]]; then
if ! python3 -c "from math_verify.grader import verify; from math_verify.parser import parse" >/dev/null 2>&1; then
    MVE_WHEELS_DIR="${MVE_WHEELS_DIR:-/opt/offline_wheels}"
    if [[ -d "$MVE_WHEELS_DIR" ]]; then
        WHEEL_ARGS=(--no-index)
        WHEEL_ARGS+=(--find-links "$MVE_WHEELS_DIR")
        ANTLR_PIN=()
        EXISTING_ANTLR="$(python3 -c 'import importlib.metadata as m; print(m.version("antlr4-python3-runtime"))' 2>/dev/null || true)"
        [[ -n "${EXISTING_ANTLR}" ]] && ANTLR_PIN=("antlr4-python3-runtime==${EXISTING_ANTLR}")
        python3 -m pip install "${WHEEL_ARGS[@]}" --break-system-packages --quiet math-verify "${ANTLR_PIN[@]}"
    fi
fi

# Preflight runtime compatibility check (Audit P0.3 & P0.4: enforces version-matched verl <-> sglang).
python3 - <<'PY'
import re, sys
mods = {}
for mod in ("verl", "sglang", "math_verify", "ray", "transformers", "torch"):
    try:
        m = __import__(mod)
        mods[mod] = m
        print(f"[PREFLIGHT] {mod}={getattr(m, '__version__', 'unknown')} ({getattr(m, '__file__', '')})")
    except Exception as exc:
        raise SystemExit(f"[PREFLIGHT FAIL] Missing {mod}: {exc}")

def parse_mm(v: str) -> tuple[int, int]:
    nums = [int(x) for x in re.findall(r"\d+", v)[:2]]
    return (nums[0], nums[1]) if len(nums) >= 2 else (0, 0)

v_mm = parse_mm(str(getattr(mods["verl"], "__version__", "0.0")))
s_mm = parse_mm(str(getattr(mods["sglang"], "__version__", "0.0")))
has_cls_launch = hasattr(mods["sglang"].Engine, "_launch_subprocesses")
print(f"[PREFLIGHT] verl_mm={v_mm} sglang_mm={s_mm} Engine._launch_subprocesses={has_cls_launch}")
if v_mm >= (0, 8):
    if s_mm < (1, 0) or not has_cls_launch:
        raise SystemExit(f"[PREFLIGHT FAIL] verl {v_mm} requires sglang >= 1.0.0 with Engine._launch_subprocesses; got sglang {s_mm}")
else:
    # Container-provided veRL 0.7.x + sglang 0.5.6 container stack
    if s_mm < (0, 5):
        raise SystemExit(f"[PREFLIGHT FAIL] verl {v_mm} requires sglang >= 0.5.x; got {s_mm}")
PY
fi

python3 -B "$root/eval/verify_eval_lock.py"
python3 -B "$root/eval/build_frozen_6tier_bench.py" \
    --verify-with-public-key "$root/eval/data/decontam_public.pem" \
    --receipt "$root/eval/data/decontam_receipt.json" --output "$root/eval/data/frozen_6tier_bench.jsonl" \
    --dev "$root/target/configs/dev_calibration_256.jsonl" --clean-training "$MVE_TRAIN_DATA"
[[ -f "$MVE_VAL_3BENCH" && -f "$MVE_VAL_SHA" ]] || python3 -B "$root/target/build_val_3bench.py"
python3 -B -c "import hashlib, pathlib, sys; p=pathlib.Path(sys.argv[1]); exp=pathlib.Path(sys.argv[2]).read_text().split()[0]; act=hashlib.sha256(p.read_bytes()).hexdigest(); assert act==exp, (act, exp); print('val_3bench SHA256 OK:', act)" "$MVE_VAL_3BENCH" "$MVE_VAL_SHA"
port="${MVE_SGLANG_PORT:-31080}"
server_pids=()
active_merge_dirs=()
preserved_merge_dirs=()
preserved_tb_dirs=()
pre_ray_session_paths=()
pre_ray_inventory_ok=0
tb_local_active=""
ray_runtime_receipt_active=""
ray_runtime_token_active=""
ray_launch_pending=0
cohort_lock_pid=""
owned_cohort_lock_acquired=0
owned_sglang_active=0
owned_sglang_ever_started=0
owned_ray_runtime_active=0
caller_external_ray=0
[[ -n "${RAY_ADDRESS:-}" ]] && caller_external_ray=1
active_server_urls="http://127.0.0.1:$port"
active_server_count=1
is_preserved_merge_dir() {
    local cand="${1:-}" pm=""
    if (( ${#preserved_merge_dirs[@]} > 0 )); then
        for pm in "${preserved_merge_dirs[@]}"; do
            [[ "$pm" == "$cand" ]] && return 0
        done
    fi
    return 1
}
preserve_merge_dir_on_failure() {
    local mdir="${1:-}"
    if [[ -n "$mdir" ]] && ! is_preserved_merge_dir "$mdir"; then
        preserved_merge_dirs+=("$mdir")
    fi
}
cleanup_one_merge_dir() {
    local mdir="${1:-}"
    if [[ -n "$mdir" && -d "$mdir" ]] && ! is_preserved_merge_dir "$mdir"; then
        rm -rf "$mdir" 2>/dev/null || true
    fi
}
cleanup_merge_dirs() {
    if (( ${#active_merge_dirs[@]} > 0 )); then
        local remaining_merge_dirs=()
        for mdir in "${active_merge_dirs[@]}"; do
            if is_preserved_merge_dir "$mdir"; then
                remaining_merge_dirs+=("$mdir")
            else
                cleanup_one_merge_dir "$mdir"
            fi
        done
        active_merge_dirs=(${remaining_merge_dirs[@]+"${remaining_merge_dirs[@]}"})
    fi
}
release_cohort_lock() {
    if [[ -n "${cohort_lock_pid:-}" ]]; then
        kill -TERM "$cohort_lock_pid" 2>/dev/null || true
        local lw=0
        for (( lw=0; lw<30; lw++ )); do
            kill -0 "$cohort_lock_pid" 2>/dev/null || break
            sleep 0.1
        done
        kill -KILL "$cohort_lock_pid" 2>/dev/null || true
        wait "$cohort_lock_pid" 2>/dev/null || true
        cohort_lock_pid=""
    fi
    owned_cohort_lock_acquired=0
}
reclaim_unreferenced_tmpfs() {
    local clean_ray_tmp="${1:-0}"
    python3 -B - "$clean_ray_tmp" "$root" "${WORK:-}" "${tb_local_active:-}" \
        ${preserved_tb_dirs[@]+"${preserved_tb_dirs[@]}"} \
        ${preserved_merge_dirs[@]+"${preserved_merge_dirs[@]}"} \
        ${pre_ray_session_paths[@]+"${pre_ray_session_paths[@]}"} \
        ${active_merge_dirs[@]+"${active_merge_dirs[@]}"} <<'PY' 2>/dev/null || true
import errno, os, pathlib, shutil, stat, sys, time

clean_ray = (sys.argv[1] == "1")
protected_roots = set()
for raw_p in sys.argv[2:]:
    s = raw_p.strip()
    if s:
        protected_roots.add(os.path.abspath(s))
        protected_roots.add(os.path.realpath(s))

# Only reclaim /dev/shm and /tmp/ray on Linux when /proc/<pid>/fd + /proc/<pid>/maps give full reference visibility!
if not sys.platform.startswith("linux") or not pathlib.Path("/proc/self/fd").is_dir():
    raise SystemExit(0)

my_uid = os.getuid()
now = time.time()
referenced: set[str] = set()
proc_complete = True
try:
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid_dir = f"/proc/{entry}"
        pid_uid = -1
        try:
            pid_uid = os.stat(pid_dir).st_uid
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ESRCH):
                continue
            proc_complete = False
            break
        fd_dir = f"{pid_dir}/fd"
        try:
            for fd_name in os.listdir(fd_dir):
                try:
                    target = os.readlink(f"{fd_dir}/{fd_name}")
                    if target.endswith(" (deleted)"):
                        target = target[:-10]
                    if target.startswith(("/dev/shm/", "/tmp/")):
                        referenced.add(os.path.abspath(target))
                        referenced.add(os.path.realpath(target))
                except (FileNotFoundError, ProcessLookupError):
                    continue
                except OSError as exc:
                    if exc.errno in (errno.ENOENT, errno.ESRCH):
                        continue
                    proc_complete = False
                    break
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ESRCH):
                continue
            proc_complete = False
            break
        if not proc_complete:
            break
        try:
            with open(f"{pid_dir}/maps", "r", encoding="utf-8", errors="ignore") as mfh:
                for line in mfh:
                    if "/dev/shm/" in line or "/tmp/" in line:
                        parts = line.split(None, 5)
                        if len(parts) == 6:
                            mp = parts[5].strip()
                            if mp.endswith(" (deleted)"):
                                mp = mp[:-10]
                            if mp.startswith(("/dev/shm/", "/tmp/")):
                                referenced.add(os.path.abspath(mp))
                                referenced.add(os.path.realpath(mp))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ESRCH):
                continue
            proc_complete = False
            break
except OSError:
    proc_complete = False

if not proc_complete:
    raise SystemExit(0)

def is_path_referenced(cand_p: str) -> bool:
    if cand_p in referenced:
        return True
    pfx = cand_p.rstrip("/") + "/"
    return any(r.startswith(pfx) for r in referenced)

def is_protected(cand_p: str) -> bool:
    for pr in protected_roots:
        if cand_p == pr or cand_p.startswith(pr.rstrip("/") + "/") or pr.startswith(cand_p.rstrip("/") + "/"):
            return True
    return False

shm_dir = pathlib.Path("/dev/shm")
SHM_PREFIXES = ("ray", "plasma", "torch_", "nccl", "sglang", "vllm", "sem.mp-", "psm_", "ucx_")
if shm_dir.is_dir():
    try:
        for name in os.listdir(shm_dir):
            if not name.startswith(SHM_PREFIXES):
                continue
            sp = shm_dir / name
            try:
                st = os.lstat(sp)
            except OSError:
                continue
            if st.st_uid != my_uid or (now - st.st_mtime) < 1.0:
                continue
            abs_sp = os.path.abspath(str(sp))
            real_sp = os.path.realpath(str(sp))
            if is_protected(abs_sp) or is_protected(real_sp) or is_path_referenced(abs_sp) or is_path_referenced(real_sp):
                continue
            if stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode):
                try:
                    os.unlink(sp)
                except OSError:
                    pass
    except OSError:
        pass

if clean_ray:
    ray_root = pathlib.Path("/tmp/ray")
    if ray_root.is_dir() and not os.path.islink(ray_root):
        try:
            for name in os.listdir(ray_root):
                rp = ray_root / name
                try:
                    st = os.lstat(rp)
                except OSError:
                    continue
                if st.st_uid != my_uid or (now - st.st_mtime) < 1.0:
                    continue
                if name != "session_latest" and name.startswith("session_") and stat.S_ISDIR(st.st_mode):
                    abs_rp = os.path.abspath(str(rp))
                    real_rp = os.path.realpath(str(rp))
                    if (
                        not is_protected(abs_rp)
                        and not is_protected(real_rp)
                        and not is_path_referenced(abs_rp)
                        and not is_path_referenced(real_rp)
                    ):
                        shutil.rmtree(rp, ignore_errors=True)
            latest_link = ray_root / "session_latest"
            try:
                st_lat = os.lstat(latest_link)
            except OSError:
                st_lat = None
            if (
                st_lat is not None
                and stat.S_ISLNK(st_lat.st_mode)
                and st_lat.st_uid == my_uid
                and (now - st_lat.st_mtime) >= 1.0
                and not os.path.exists(latest_link)
            ):
                abs_lat = os.path.abspath(str(latest_link))
                real_lat = os.path.realpath(str(latest_link))
                if (
                    not is_protected(abs_lat)
                    and not is_protected(real_lat)
                    and not is_path_referenced(abs_lat)
                    and not is_path_referenced(real_lat)
                ):
                    try:
                        os.unlink(latest_link)
                    except OSError:
                        pass
        except OSError:
            pass

    tmp_root = pathlib.Path("/tmp")
    TMP_RECLAIM_PREFIXES = ("mve_tb_", "mve_merge_", "sglang_")
    NEVER_TOUCH_PREFIXES = ("mve_crossfs_locks", "dir1_", "hf")
    if tmp_root.is_dir():
        try:
            for name in os.listdir(tmp_root):
                if name == "b" or name.startswith(NEVER_TOUCH_PREFIXES) or not name.startswith(TMP_RECLAIM_PREFIXES):
                    continue
                tp = tmp_root / name
                try:
                    st = os.lstat(tp)
                except OSError:
                    continue
                if st.st_uid != my_uid or (now - st.st_mtime) < 2.0:
                    continue
                abs_tp = os.path.abspath(str(tp))
                real_tp = os.path.realpath(str(tp))
                if is_protected(abs_tp) or is_protected(real_tp) or is_path_referenced(abs_tp) or is_path_referenced(real_tp):
                    continue
                if stat.S_ISDIR(st.st_mode):
                    shutil.rmtree(tp, ignore_errors=True)
                elif stat.S_ISREG(st.st_mode):
                    try:
                        os.unlink(tp)
                    except OSError:
                        pass
        except OSError:
            pass
PY
}
cleanup_servers() {
    local had_servers=0
    if (( ${#server_pids[@]} > 0 || owned_sglang_active == 1 )); then
        had_servers=1
    fi
    if (( ${#server_pids[@]} > 0 )); then
        for spid in "${server_pids[@]}"; do
            if [[ -n "$spid" ]]; then
                kill -TERM -- -"$spid" 2>/dev/null || kill -TERM "$spid" 2>/dev/null || true
            fi
        done
        local wait_step=0
        for (( wait_step=0; wait_step<25; wait_step++ )); do
            local any_alive=0
            for spid in "${server_pids[@]}"; do
                if [[ -n "$spid" ]] && { kill -0 -- -"$spid" 2>/dev/null || kill -0 "$spid" 2>/dev/null; }; then
                    any_alive=1
                    break
                fi
            done
            (( any_alive == 0 )) && break
            sleep 0.2
        done
        for spid in "${server_pids[@]}"; do
            if [[ -n "$spid" ]]; then
                kill -KILL -- -"$spid" 2>/dev/null || kill -KILL "$spid" 2>/dev/null || true
            fi
        done
        for spid in "${server_pids[@]}"; do
            [[ -n "$spid" ]] && wait "$spid" 2>/dev/null || true
        done
        server_pids=()
    fi
    owned_sglang_active=0
    if (( had_servers == 1 || owned_cohort_lock_acquired == 1 || owned_ray_runtime_active == 1 )); then
        reclaim_unreferenced_tmpfs 0
    fi
}
snapshot_pre_existing_ray_sessions() {
    pre_ray_session_paths=()
    pre_ray_inventory_ok=0
    local snap_out=""
    if snap_out="$(python3 -B - <<'PY' 2>/dev/null
import errno, os, pathlib, stat, sys
ray_root = pathlib.Path("/tmp/ray")
try:
    st_r = os.lstat(ray_root)
except FileNotFoundError:
    raise SystemExit(0)
except OSError:
    raise SystemExit(2)
if not stat.S_ISDIR(st_r.st_mode):
    raise SystemExit(2)
try:
    names = sorted(os.listdir(ray_root))
except OSError:
    raise SystemExit(2)
for name in names:
    if name != "session_latest" and name.startswith("session_"):
        p = ray_root / name
        try:
            st_p = os.lstat(p)
        except FileNotFoundError:
            continue
        except OSError:
            raise SystemExit(2)
        if stat.S_ISDIR(st_p.st_mode):
            print(str(p))
PY
    )"; then
        pre_ray_inventory_ok=1
        if [[ -n "$snap_out" ]]; then
            while IFS= read -r sp; do
                if [[ -n "$sp" ]]; then
                    pre_ray_session_paths+=("$sp")
                fi
            done <<<"$snap_out"
        fi
    else
        pre_ray_inventory_ok=0
        pre_ray_session_paths=()
    fi
    return 0
}
confirm_owned_ray_runtime_if_started() {
    if (( owned_ray_runtime_active == 1 )); then
        return 0
    fi
    if [[ "$ray_launch_pending" != "1" || "$caller_external_ray" != "0" || "$nodes" -ne 1 || "${MVE_DISABLE_RAY_STOP:-0}" == "1" ]]; then
        return 0
    fi
    # Require positive cryptographic worker-hook evidence matching THIS launch's MVE_RAY_RUNTIME_TOKEN
    # (never fabricated by launcher finally blocks and never inferred from unrelated /tmp/ray directory deltas!).
    if [[ -n "${ray_runtime_receipt_active:-}" && -n "${ray_runtime_token_active:-}" && -s "$ray_runtime_receipt_active" ]]; then
        if python3 -B - "$ray_runtime_receipt_active" "$ray_runtime_token_active" <<'PY' >/dev/null 2>&1; then
import json, pathlib, sys
rcpt_p, exp_tok = pathlib.Path(sys.argv[1]), sys.argv[2]
matched = False
for line in rcpt_p.read_text(encoding="utf-8", errors="ignore").splitlines():
    line = line.strip()
    if not line:
        continue
    try:
        obj = json.loads(line)
    except Exception:
        continue
    if (
        isinstance(obj, dict)
        and bool(exp_tok)
        and obj.get("token") == exp_tok
        and type(obj.get("pid")) is int
        and obj["pid"] > 0
    ):
        matched = True
        break
raise SystemExit(0 if matched else 1)
PY
            owned_ray_runtime_active=1
            return 0
        fi
    fi
    return 0
}
reclaim_inter_phase_resources() {
    local stop_ray="${1:-1}"
    cleanup_servers
    confirm_owned_ray_runtime_if_started
    if [[ "$stop_ray" == "1" && "$owned_ray_runtime_active" == "1" && "$caller_external_ray" == "0" && "$nodes" -eq 1 && "${MVE_DISABLE_RAY_STOP:-0}" != "1" ]]; then
        ray stop --force >/dev/null 2>&1 || true
        sleep 0.3
        if (( pre_ray_inventory_ok == 1 )); then
            reclaim_unreferenced_tmpfs 1
        else
            reclaim_unreferenced_tmpfs 0
        fi
        owned_ray_runtime_active=0
        pre_ray_session_paths=()
        pre_ray_inventory_ok=0
    elif (( owned_cohort_lock_acquired == 1 || owned_sglang_ever_started == 1 )); then
        reclaim_unreferenced_tmpfs 0
    fi
}
cleanup() {
    reclaim_inter_phase_resources 1
    cleanup_merge_dirs
    release_cohort_lock
}
trap cleanup EXIT
trap 'exit 143' TERM INT

start_sglang() {
    local policy="$1" log_file="$2"
    cleanup_servers
    local eval_tp="${MVE_EVAL_TP:-2}"
    local sgl_help
    sgl_help="$(python3 -m sglang.launch_server --help 2>&1 || true)"
    local det_flag="" has_dist=0
    if grep -q -- "--enable-deterministic-inference" <<<"$sgl_help"; then
        det_flag="--enable-deterministic-inference"
    elif [[ "${MVE_ALLOW_NONDET_EVAL:-0}" != "1" ]]; then
        echo "SGLang lacks --enable-deterministic-inference (required for reproducible sampling_seed)" >&2
        return 1
    fi
    if grep -q -- "--dist-init-addr" <<<"$sgl_help"; then
        has_dist=1
    fi
    local gpu_plan
    gpu_plan="$(python3 -B - "$gpus" "$eval_tp" "${CUDA_VISIBLE_DEVICES:-}" "${MVE_EVAL_REPLICAS:-}" <<'PY'
import subprocess, sys
req_gpus, tp, cvd, req_rep = int(sys.argv[1]), max(1, int(sys.argv[2])), sys.argv[3].strip(), sys.argv[4].strip()
if cvd:
    ids = list(dict.fromkeys(x.strip() for x in cvd.split(",") if x.strip()))
    if req_gpus > 0:
        ids = ids[:req_gpus]
else:
    detected = 0
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True, timeout=10)
        detected = len([ln for ln in out.splitlines() if ln.strip()])
    except Exception:
        detected = 0
    avail = min(req_gpus, detected) if (detected > 0 and req_gpus > 0) else (detected if detected > 0 else req_gpus)
    ids = [str(i) for i in range(max(1, avail))]
if len(ids) < tp:
    raise SystemExit(f"Insufficient unique visible GPUs ({len(ids)}: {ids}) for MVE_EVAL_TP={tp}")
max_rep = max(1, len(ids) // tp)
rep = int(req_rep) if req_rep else max_rep
rep = max(1, min(rep, max_rep))
slices = [",".join(ids[r * tp : (r + 1) * tp]) for r in range(rep)]
print("\n".join(slices))
PY
)" || return 1
    local gpu_slices=()
    while IFS= read -r line; do
        [[ -n "$line" ]] && gpu_slices+=("$line")
    done <<<"$gpu_plan"
    local num_rep="${#gpu_slices[@]}"
    (( num_rep >= 1 )) || { echo "Failed to compute GPU replica slices for SGLang" >&2; return 1; }

    local dist_base=$(( port > 2024 ? port - 1000 : port + 1000 ))
    # Verify all target HTTP and distributed-init ports are unbound BEFORE spawning so stale listeners can never be mistaken for fresh replicas!
    python3 -B - "$port" "$dist_base" "$num_rep" "$has_dist" <<'PY' || return 1
import socket, sys
base_p, dist_p, n_rep, has_d = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "1"
ports = [base_p + r for r in range(n_rep)] + ([dist_p + r for r in range(n_rep)] if has_d else [])
for p in ports:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        if s.connect_ex(("127.0.0.1", p)) == 0:
            raise SystemExit(f"Refusing to start SGLang: 127.0.0.1:{p} already has an active listener")
PY

    local urls=() r=0
    owned_sglang_active=1
    owned_sglang_ever_started=1
    for (( r=0; r<num_rep; r++ )); do
        local r_port=$((port + r))
        local r_gpus="${gpu_slices[$r]}"
        local r_log="$log_file"
        if (( num_rep > 1 && r > 0 )); then
            r_log="${log_file%.log}.rep${r}.log"
        fi
        local extra_args=()
        [[ -n "$det_flag" ]] && extra_args+=("$det_flag")
        if [[ "$has_dist" == "1" ]]; then
            extra_args+=(--dist-init-addr "127.0.0.1:$((dist_base + r))")
        fi
        # Launch inside a dedicated session/process group so cleanup_servers() reliably terminates all SGLang child workers.
        CUDA_VISIBLE_DEVICES="$r_gpus" python3 -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
            python3 -m sglang.launch_server --model-path "$policy" --host 127.0.0.1 \
            --port "$r_port" --tp-size "$eval_tp" \
            --mem-fraction-static "${MVE_SGLANG_MEM_FRAC:-0.85}" ${extra_args[@]+"${extra_args[@]}"} >"$r_log" 2>&1 &
        server_pids+=("$!")
        urls+=("http://127.0.0.1:$r_port")
    done
    active_server_urls="$(IFS=,; echo "${urls[*]}")"
    active_server_count="$num_rep"

    for (( i=0; i<240; i++ )); do
        local all_ready=1 dead_rep=-1
        for (( r=0; r<num_rep; r++ )); do
            if ! kill -0 "${server_pids[$r]}" 2>/dev/null; then
                dead_rep="$r"
                all_ready=0
                break
            fi
            if ! python3 -B - "http://127.0.0.1:$((port + r))" "$policy" <<'PY' >/dev/null 2>&1; then
import json, os, sys
from urllib.request import urlopen
base_u, exp_policy = sys.argv[1], sys.argv[2]
with urlopen(base_u + "/health", timeout=2) as resp:
    if resp.status != 200:
        raise SystemExit(1)
with urlopen(base_u + "/get_model_info", timeout=2) as resp:
    if resp.status != 200:
        raise SystemExit(1)
    info = json.load(resp)
if not isinstance(info, dict):
    raise SystemExit(2)
got_m = info.get("model_path") or info.get("verified_model_path")
if not isinstance(got_m, str) or not got_m.strip():
    raise SystemExit(2)
exp_real = os.path.realpath(exp_policy) if os.path.exists(exp_policy) else exp_policy
got_real = os.path.realpath(got_m) if os.path.exists(got_m) else got_m
if got_real != exp_real and got_m != exp_policy:
    raise SystemExit(2)
PY
                all_ready=0
            fi
        done
        if (( dead_rep >= 0 )); then
            echo "SGLang replica ${dead_rep} exited prematurely. See $log_file" >&2
            cleanup_servers
            return 1
        fi
        if (( all_ready == 1 )); then
            return 0
        fi
        sleep 2
    done
    echo "SGLang failed to start within timeout (${num_rep} replica(s)). See $log_file" >&2
    cleanup_servers
    return 1
}

evaluate_sealed() {
    local policy="$1" baseline="$2" name="$3"
    shift 3
    start_sglang "$policy" "$out/$name.server.log" || return $?
    local eff_workers="${MVE_EVAL_WORKERS:-$((64 * active_server_count))}"
    local eval_rc=0
    python3 -B "$root/target/fast_phase0_concurrent_eval.py" --server-url "$active_server_urls" \
        --tokenizer "$policy" --base-model "$baseline" --lambda "$MVE_VOC_LAMBDA" \
        --workers "$eff_workers" --overwrite \
        --cohort "$MVE_COMPANY" --pool "$MVE_POOL" --output "$out/$name.jsonl" \
        --metrics-output "$out/$name.metrics.json" "$@" \
        >"$out/$name.eval.log" 2>&1 || eval_rc=$?
    cleanup_servers
    return "$eval_rc"
}

evaluate_val() {
    local policy="$1" tag_name="$2"
    start_sglang "$policy" "$out/$tag_name.val_server.log" || return $?
    local eff_val_workers="${MVE_VAL_WORKERS:-$((48 * active_server_count))}"
    local val_rc=0
    python3 -B "$root/target/eval_val_3bench.py" --server-url "$active_server_urls" \
        --tokenizer "$policy" --val-roster "$MVE_VAL_3BENCH" --val-sha "$MVE_VAL_SHA" \
        --workers "$eff_val_workers" \
        --output "$out/$tag_name.val.json" >"$out/$tag_name.val.log" || val_rc=$?
    cleanup_servers
    return "$val_rc"
}

verify_sealed_trace_file() {
    local trace_path="$1"
    python3 -B - "$trace_path" "$root/eval/data/frozen_6tier_bench.jsonl" "$MVE_COMPANY" "$MVE_POOL" "$base_label" <<'PY'
import json, pathlib, sys
trace_path, frozen_path, comp, pool, base_label = (
    pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
)
if not trace_path.is_file():
    raise SystemExit(f"Missing sealed trace file: {trace_path}")
budgets = (0, 256, 512, 1024, 2048, 4096, 8192)
roster = [json.loads(line) for line in frozen_path.read_text(encoding="utf-8").splitlines() if line.strip()]
roster_by_id = {row["id"]: row for row in roster}
expected = {(row["id"], trial, b) for row in roster for trial in range(int(row["samples"])) for b in budgets}
seen = set()
with trace_path.open(encoding="utf-8") as handle:
    for lineno, line in enumerate(handle, 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r, dict):
            raise SystemExit(f"Non-object JSON row in {trace_path}:{lineno}")
        ident = (r.get("cohort"), r.get("pool"), r.get("base_model"))
        if ident != (comp, pool, base_label):
            raise SystemExit(f"Identity mismatch in {trace_path}:{lineno}: {ident} != {(comp, pool, base_label)}")
        b_val, t_tok, tr_val = r.get("budget"), r.get("thinking_tokens"), r.get("trial")
        if type(b_val) is not int or type(t_tok) is not int or not (0 <= t_tok <= b_val) or type(tr_val) is not int:
            raise SystemExit(f"Invalid budget/thinking_tokens/trial types or bounds in {trace_path}:{lineno}")
        key = (r.get("prompt_id"), tr_val, b_val)
        if key not in expected:
            raise SystemExit(f"Unexpected trial/budget key in {trace_path}:{lineno}: {key}")
        if key in seen:
            raise SystemExit(f"Duplicate trial/budget key in {trace_path}:{lineno}: {key}")
        item = roster_by_id[r["prompt_id"]]
        if (
            type(r.get("tier")) is not int
            or r.get("tier") != item["tier"]
            or r.get("difficulty") != item["difficulty"]
            or r.get("source") != item["source"]
        ):
            raise SystemExit(f"Frozen roster metadata mismatch in {trace_path}:{lineno}")
        if type(r.get("correct")) is not bool:
            raise SystemExit(f"Non-boolean correctness in {trace_path}:{lineno}")
        seen.add(key)
if seen != expected:
    raise SystemExit(f"Incomplete sealed trace {trace_path}: got {len(seen)}/{len(expected)} rows")
PY
}

verify_phase0_bundle_in_dir() {
    local bundle_dir="$1" dev_cal_name="$2"
    verify_sealed_trace_file "$bundle_dir/Phase-0.jsonl"
    verify_sealed_trace_file "$bundle_dir/B1.jsonl"
    python3 -B - "$bundle_dir" "$dev_cal_name" "$MVE_VAL_SHA" <<'PY'
import json, math, pathlib, sys
d, dev_cal_name, sha_file = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
exp_sha = sha_file.read_text(encoding="utf-8").split()[0]
p0_m = json.loads((d / "Phase-0.metrics.json").read_text(encoding="utf-8"))
if not isinstance(p0_m, dict) or type(p0_m.get("kill_triggered")) is not bool:
    raise SystemExit(f"Invalid Phase-0.metrics.json kill_triggered in {d}")
b1_m_path = d / "B1.metrics.json"
import os, shutil as _shutil, stat, subprocess as _subprocess
ls_bin = _shutil.which("ls") or "/bin/ls"
d_names = set(os.listdir(d))
with os.scandir(d) as _it_d:
    for _dd in _it_d:
        d_names.add(_dd.name)
ls_raw_d = _subprocess.check_output([ls_bin, "-f", "--", str(d)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
d_names.update(os.fsdecode(x) for x in ls_raw_d.splitlines() if x not in (b"", b".", b".."))
b1_found = False
try:
    st_b1 = os.lstat(b1_m_path)
    if not stat.S_ISREG(st_b1.st_mode):
        raise SystemExit(f"Invalid non-regular B1.metrics.json in {d}")
    b1_found = True
except FileNotFoundError:
    for _pm in ("open", "rename"):
        try:
            if _pm == "open":
                _fd = os.open(str(b1_m_path), os.O_RDONLY)
                os.close(_fd)
            else:
                os.rename(b1_m_path, b1_m_path)
            b1_found = True
            break
        except FileNotFoundError:
            pass
    if "B1.metrics.json" in d_names or b1_found:
        raise SystemExit(f"Contradictory/hidden B1.metrics.json visibility in {d}")
if b1_found:
    b1_m = json.loads(b1_m_path.read_text(encoding="utf-8"))
    if not isinstance(b1_m, dict):
        raise SystemExit(f"Invalid non-dict B1.metrics.json in {d}")
val_m = json.loads((d / "base_model.val.json").read_text(encoding="utf-8"))
if not isinstance(val_m, dict) or val_m.get("val_sha256") != exp_sha:
    raise SystemExit(f"val_sha256 mismatch in {d / 'base_model.val.json'}")
scores = val_m.get("scores")
if not isinstance(scores, dict):
    raise SystemExit(f"Missing scores dict in {d / 'base_model.val.json'}")
for k in ("V1_easy_efficiency", "V2_med_hard_solvable", "V3_hard_and_unsolvable"):
    if k not in scores or type(scores[k]) is bool or type(scores[k]) not in (int, float) or not math.isfinite(float(scores[k])):
        raise SystemExit(f"Missing/non-finite validation score {k} in {d / 'base_model.val.json'}")
dev_m = json.loads((d / dev_cal_name).read_text(encoding="utf-8"))
if not isinstance(dev_m, dict):
    raise SystemExit(f"Invalid non-dict dev calibration metrics in {d / dev_cal_name}")
bt = dev_m.get("budget_target_tokens")
if dev_m.get("dev_rows") != 256 or type(bt) not in (int, float) or not math.isfinite(bt) or bt <= 0:
    raise SystemExit(f"Invalid dev calibration metrics in {d / dev_cal_name}: {dev_m}")
PY
}

validate_and_snapshot_phase0_source() {
    local src_dir="$1" src_dev_cal="$2" snap_out="$3"
    python3 -B - "$src_dir" "$src_dev_cal" "$snap_out" "$MVE_COMPANY" "$MVE_POOL" "$base_label" \
        "$MVE_VAL_SHA" "$root/eval/data/frozen_6tier_bench.jsonl" "$root/target" <<'PY'
import hashlib, json, math, pathlib, sys

src_d, dev_cal_name, snap_p, comp, pool, base_label, val_sha_p, roster_p, target_dir = (
    pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3]),
    sys.argv[4], sys.argv[5], sys.argv[6], pathlib.Path(sys.argv[7]),
    pathlib.Path(sys.argv[8]), sys.argv[9],
)
sys.path.insert(0, target_dir)
import fast_phase0_concurrent_eval as p0_mod

budgets = tuple(int(b) for b in p0_mod.official.BUDGETS)
roster = [json.loads(line) for line in roster_p.read_text(encoding="utf-8").splitlines() if line.strip()]
roster_by_id = {row["id"]: row for row in roster}
expected_keys = {(row["id"], trial, b) for row in roster for trial in range(int(row["samples"])) for b in budgets}

def validate_trace_bytes(raw_b: bytes, label_p: pathlib.Path) -> None:
    seen = set()
    lines = raw_b.decode("utf-8").splitlines(True)
    if not lines or any(not ln.endswith("\n") for ln in lines):
        raise SystemExit(f"Truncated or unterminated trace {label_p}")
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r, dict):
            raise SystemExit(f"Non-object JSON row in {label_p}:{lineno}")
        if (r.get("cohort"), r.get("pool"), r.get("base_model")) != (comp, pool, base_label):
            raise SystemExit(f"Identity mismatch in {label_p}:{lineno}")
        b_val, t_tok, tr_val = r.get("budget"), r.get("thinking_tokens"), r.get("trial")
        if type(b_val) is not int or type(t_tok) is not int or not (0 <= t_tok <= b_val) or type(tr_val) is not int:
            raise SystemExit(f"Invalid budget/thinking_tokens/trial in {label_p}:{lineno}")
        key = (r.get("prompt_id"), tr_val, b_val)
        if key not in expected_keys or key in seen:
            raise SystemExit(f"Invalid or duplicate key in {label_p}:{lineno}: {key}")
        item = roster_by_id[r["prompt_id"]]
        if (
            type(r.get("tier")) is not int
            or r.get("tier") != item["tier"]
            or r.get("difficulty") != item["difficulty"]
            or r.get("source") != item["source"]
            or type(r.get("correct")) is not bool
        ):
            raise SystemExit(f"Roster metadata mismatch in {label_p}:{lineno}")
        seen.add(key)
    if seen != expected_keys:
        raise SystemExit(f"Incomplete sealed trace {label_p}: got {len(seen)}/{len(expected_keys)} rows")

import errno, os, shutil as _shutil, stat, subprocess as _subprocess

cat_bin = _shutil.which("cat") or "/bin/cat"
ls_bin = _shutil.which("ls") or "/bin/ls"
src_names = set(os.listdir(src_d))
with os.scandir(src_d) as _it_s:
    for _ds in _it_s:
        src_names.add(_ds.name)
ls_raw = _subprocess.check_output([ls_bin, "-f", "--", str(src_d)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
src_names.update(os.fsdecode(x) for x in ls_raw.splitlines() if x not in (b"", b".", b".."))

def probe_optional_regular_file(p: pathlib.Path) -> bool:
    listed = p.name in src_names
    try:
        st_o = os.lstat(p)
        if not stat.S_ISREG(st_o.st_mode):
            raise SystemExit(f"Invalid non-regular Phase-0 source file: {p}")
        return True
    except FileNotFoundError:
        found_hidden = False
        for _pm in ("open", "rename"):
            try:
                if _pm == "open":
                    _fd = os.open(str(p), os.O_RDONLY)
                    os.close(_fd)
                else:
                    os.rename(p, p)
                found_hidden = True
                break
            except FileNotFoundError:
                pass
        if listed or found_hidden:
            raise SystemExit(f"Contradictory/hidden Phase-0 source visibility on {p}")
        return False

pairs = [
    ("Phase-0.jsonl", "Phase-0.jsonl"),
    ("Phase-0.metrics.json", "Phase-0.metrics.json"),
    ("B1.jsonl", "B1.jsonl"),
    ("base_model.val.json", "base_model.val.json"),
    (dev_cal_name, "base-dev-calibration.metrics.json"),
]
b1_m_path = src_d / "B1.metrics.json"
b1_metrics_present = probe_optional_regular_file(b1_m_path)
if b1_metrics_present:
    pairs.append(("B1.metrics.json", "B1.metrics.json"))

raw_map: dict[str, bytes] = {}
files_meta: dict[str, dict] = {}
for src_fn, dst_fn in pairs:
    sp = src_d / src_fn
    st1 = os.lstat(sp)
    if not stat.S_ISREG(st1.st_mode):
        raise SystemExit(f"Missing or non-regular Phase-0 source artifact: {sp}")
    rb = sp.read_bytes()
    st2 = os.lstat(sp)
    if len(rb) != st1.st_size or len(rb) != st2.st_size:
        raise SystemExit(f"Inconsistent source size read during Phase-0 snapshot on {sp}")
    cb = _subprocess.check_output([cat_bin, "--", str(sp)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
    if cb != rb:
        raise SystemExit(f"Inconsistent external source read during Phase-0 snapshot on {sp}")
    raw_map[dst_fn] = rb
    files_meta[dst_fn] = {"src_fn": src_fn, "len": len(rb), "sha256": hashlib.sha256(rb).hexdigest()}

exp_val_sha = val_sha_p.read_text(encoding="utf-8").split()[0]
src_gen_p = src_d / "phase0_bundle.complete.json"
srec: dict | None = None
if probe_optional_regular_file(src_gen_p):
    st_g1 = os.lstat(src_gen_p)
    gb = src_gen_p.read_bytes()
    st_g2 = os.lstat(src_gen_p)
    gcat = _subprocess.check_output([cat_bin, "--", str(src_gen_p)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
    if len(gb) != st_g1.st_size or len(gb) != st_g2.st_size or gb != gcat:
        raise SystemExit(f"Inconsistent read on source phase0_bundle.complete.json: {src_gen_p}")
    srec = json.loads(gb.decode("utf-8"))
    if not isinstance(srec, dict):
        raise SystemExit(f"Invalid non-object source phase0_bundle.complete.json in {src_d}")
    if (
        srec.get("cohort") != comp
        or srec.get("pool") != pool
        or srec.get("base_model") != base_label
        or srec.get("val_sha256") != exp_val_sha
        or type(srec.get("b1_metrics_present")) is not bool
    ):
        raise SystemExit(f"Source phase0_bundle.complete.json metadata mismatch in {src_d}")
    if srec["b1_metrics_present"] != b1_metrics_present:
        raise SystemExit(
            f"Source B1.metrics.json presence ({b1_metrics_present}) disagrees with phase0_bundle.complete.json ({srec['b1_metrics_present']})"
        )
    sfmap = srec.get("files_sha256")
    if not isinstance(sfmap, dict) or set(sfmap.keys()) != set(files_meta.keys()):
        raise SystemExit(f"Source phase0_bundle.complete.json inventory mismatch in {src_d}")
    for dst_fn, m_info in files_meta.items():
        if sfmap.get(dst_fn) != m_info["sha256"]:
            raise SystemExit(f"Phase-0 source {dst_fn} diverged from source phase0_bundle.complete.json")

validate_trace_bytes(raw_map["Phase-0.jsonl"], src_d / "Phase-0.jsonl")
validate_trace_bytes(raw_map["B1.jsonl"], src_d / "B1.jsonl")
p0_m = json.loads(raw_map["Phase-0.metrics.json"].decode("utf-8"))
if not isinstance(p0_m, dict) or type(p0_m.get("kill_triggered")) is not bool:
    raise SystemExit(f"Invalid Phase-0.metrics.json in {src_d}")
if b1_metrics_present:
    b1_m = json.loads(raw_map["B1.metrics.json"].decode("utf-8"))
    if not isinstance(b1_m, dict):
        raise SystemExit(f"Invalid B1.metrics.json in {src_d}")
val_m = json.loads(raw_map["base_model.val.json"].decode("utf-8"))
if not isinstance(val_m, dict) or val_m.get("val_sha256") != exp_val_sha or not isinstance(val_m.get("scores"), dict):
    raise SystemExit(f"Invalid base_model.val.json in {src_d}")
for k in ("V1_easy_efficiency", "V2_med_hard_solvable", "V3_hard_and_unsolvable"):
    sc = val_m["scores"]
    if k not in sc or type(sc[k]) is bool or type(sc[k]) not in (int, float) or not math.isfinite(float(sc[k])):
        raise SystemExit(f"Missing/non-finite validation score {k} in {src_d}")
dev_m = json.loads(raw_map["base-dev-calibration.metrics.json"].decode("utf-8"))
bt = dev_m.get("budget_target_tokens") if isinstance(dev_m, dict) else None
if not isinstance(dev_m, dict) or dev_m.get("dev_rows") != 256 or type(bt) not in (int, float) or not math.isfinite(bt) or bt <= 0:
    raise SystemExit(f"Invalid dev calibration metrics in {src_d}")
if srec is not None:
    if type(srec.get("kill_triggered")) is not bool or srec["kill_triggered"] is not p0_m["kill_triggered"]:
        raise SystemExit(f"Source phase0_bundle.complete.json kill_triggered disagrees with Phase-0.metrics.json in {src_d}")
    if (
        type(srec.get("budget_target_tokens")) is bool
        or type(srec.get("budget_target_tokens")) not in (int, float)
        or not math.isclose(float(srec["budget_target_tokens"]), float(bt), rel_tol=0.0, abs_tol=1e-12)
    ):
        raise SystemExit(
            f"Source phase0_bundle.complete.json budget_target_tokens disagrees with dev calibration metrics in {src_d}"
        )

snap_obj = {
    "cohort": comp,
    "pool": pool,
    "base_model": base_label,
    "val_sha256": exp_val_sha,
    "kill_triggered": bool(p0_m["kill_triggered"]),
    "budget_target_tokens": float(bt),
    "b1_metrics_present": b1_metrics_present,
    "files": files_meta,
}
snap_p.write_text(json.dumps(snap_obj, indent=2) + "\n", encoding="utf-8")
PY
}

write_phase0_generation_manifest() {
    local src_dir="$1" dst_dir="$2" src_dev_cal="$3" snap_file="${4:-}"
    local tmp_gen
    tmp_gen="$(mktemp "$dst_dir/.phase0_bundle.complete.json.tmp.XXXXXX")"
    local gen_meta gen_len gen_sha
    gen_meta="$(python3 -B - "$tmp_gen" "$src_dir" "$src_dev_cal" "$MVE_COMPANY" "$MVE_POOL" "$base_label" "$MVE_VAL_SHA" "$snap_file" <<'PY'
import hashlib, json, pathlib, sys
tmp_p, src_d, src_dev_cal, comp, pool, base_label, val_sha_p, snap_s = (
    pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3],
    sys.argv[4], sys.argv[5], sys.argv[6], pathlib.Path(sys.argv[7]), sys.argv[8].strip(),
)
if snap_s:
    snap = json.loads(pathlib.Path(snap_s).read_text(encoding="utf-8"))
    files_sha = {dst_fn: info["sha256"] for dst_fn, info in snap["files"].items()}
    payload = {
        "cohort": snap["cohort"],
        "pool": snap["pool"],
        "base_model": snap["base_model"],
        "val_sha256": snap["val_sha256"],
        "kill_triggered": bool(snap["kill_triggered"]),
        "budget_target_tokens": float(snap["budget_target_tokens"]),
        "b1_metrics_present": bool(snap["b1_metrics_present"]),
        "files_sha256": files_sha,
    }
else:
    pairs = [
        ("Phase-0.jsonl", "Phase-0.jsonl"),
        ("Phase-0.metrics.json", "Phase-0.metrics.json"),
        ("B1.jsonl", "B1.jsonl"),
        ("base_model.val.json", "base_model.val.json"),
        (src_dev_cal, "base-dev-calibration.metrics.json"),
    ]
    b1_metrics_present = (src_d / "B1.metrics.json").is_file()
    if b1_metrics_present:
        pairs.append(("B1.metrics.json", "B1.metrics.json"))
    files_sha = {dst_fn: hashlib.sha256((src_d / src_fn).read_bytes()).hexdigest() for src_fn, dst_fn in pairs}
    p0_m = json.loads((src_d / "Phase-0.metrics.json").read_text(encoding="utf-8"))
    dev_m = json.loads((src_d / src_dev_cal).read_text(encoding="utf-8"))
    payload = {
        "cohort": comp,
        "pool": pool,
        "base_model": base_label,
        "val_sha256": val_sha_p.read_text(encoding="utf-8").split()[0],
        "kill_triggered": bool(p0_m["kill_triggered"]),
        "budget_target_tokens": float(dev_m["budget_target_tokens"]),
        "b1_metrics_present": b1_metrics_present,
        "files_sha256": files_sha,
    }
raw_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
tmp_p.write_bytes(raw_bytes)
print(f"{len(raw_bytes)} {hashlib.sha256(raw_bytes).hexdigest()}")
PY
    )"
    read -r gen_len gen_sha <<<"$gen_meta"
    atomic_publish_verified_file "$tmp_gen" "$dst_dir/phase0_bundle.complete.json" "$gen_len" "$gen_sha"
}

check_phase0_generation_manifest() {
    local bundle_dir="$1"
    local gen_file="$bundle_dir/phase0_bundle.complete.json"
    [[ -s "$gen_file" ]] || return 1
    python3 -B - "$gen_file" "$bundle_dir" "$MVE_COMPANY" "$MVE_POOL" "$base_label" "$MVE_VAL_SHA" <<'PY' || return 1
import hashlib, json, math, os, pathlib, shutil as _shutil, stat, subprocess as _subprocess, sys
gen_p, d, comp, pool, base_label, val_sha_p = (
    pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], pathlib.Path(sys.argv[6])
)
ls_bin = _shutil.which("ls") or "/bin/ls"
d_names = set(os.listdir(d))
with os.scandir(d) as _it_g:
    for _dg in _it_g:
        d_names.add(_dg.name)
ls_out = _subprocess.check_output([ls_bin, "-f", "--", str(d)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
d_names.update(os.fsdecode(x) for x in ls_out.splitlines() if x not in (b"", b".", b".."))

def has_any_b1_metrics(dir_p: pathlib.Path, names_set: set[str]) -> bool:
    bp = dir_p / "B1.metrics.json"
    if "B1.metrics.json" in names_set:
        return True
    for _pm in ("lstat", "open", "rename"):
        try:
            if _pm == "lstat":
                os.lstat(bp)
            elif _pm == "open":
                _fd = os.open(str(bp), os.O_RDONLY)
                os.close(_fd)
            else:
                os.rename(bp, bp)
            return True
        except FileNotFoundError:
            pass
    return False

rec = json.loads(gen_p.read_text(encoding="utf-8"))
exp_val_sha = val_sha_p.read_text(encoding="utf-8").split()[0]
if (
    rec.get("cohort") != comp
    or rec.get("pool") != pool
    or rec.get("base_model") != base_label
    or rec.get("val_sha256") != exp_val_sha
):
    raise SystemExit(1)
req = {"Phase-0.jsonl", "Phase-0.metrics.json", "B1.jsonl", "base_model.val.json", "base-dev-calibration.metrics.json"}
allowed = set(req) | {"B1.metrics.json"}
fmap = rec.get("files_sha256")
if not isinstance(fmap, dict) or not req.issubset(fmap.keys()) or not set(fmap.keys()).issubset(allowed):
    raise SystemExit(1)
b1_m_flag = rec.get("b1_metrics_present")
if type(b1_m_flag) is not bool or b1_m_flag != ("B1.metrics.json" in fmap):
    raise SystemExit(1)
if not b1_m_flag and has_any_b1_metrics(d, d_names):
    raise SystemExit(1)
for fn, exp_digest in fmap.items():
    fp = d / fn
    st_f = os.lstat(fp)
    if not stat.S_ISREG(st_f.st_mode) or hashlib.sha256(fp.read_bytes()).hexdigest() != exp_digest:
        raise SystemExit(1)
p0_m = json.loads((d / "Phase-0.metrics.json").read_text(encoding="utf-8"))
dev_m = json.loads((d / "base-dev-calibration.metrics.json").read_text(encoding="utf-8"))
if not isinstance(p0_m, dict) or not isinstance(dev_m, dict):
    raise SystemExit(1)
if b1_m_flag and not isinstance(json.loads((d / "B1.metrics.json").read_text(encoding="utf-8")), dict):
    raise SystemExit(1)
if type(rec.get("kill_triggered")) is not bool or rec.get("kill_triggered") is not p0_m.get("kill_triggered"):
    raise SystemExit(1)
if type(rec.get("budget_target_tokens")) not in (int, float) or not math.isclose(
    float(rec["budget_target_tokens"]), float(dev_m["budget_target_tokens"]), rel_tol=0.0, abs_tol=1e-12
):
    raise SystemExit(1)
PY
    return 0
}

check_phase0_matches_source() {
    local src_dir="$1" dst_dir="$2" snap_file="${3:-}"
    check_phase0_generation_manifest "$dst_dir" || return 1
    python3 -B - "$src_dir" "$dst_dir" "$snap_file" <<'PY' || return 1
import hashlib, json, os, pathlib, shutil as _shutil, stat, subprocess as _subprocess, sys
src, dst, snap_s = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3].strip()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
ls_bin = _shutil.which("ls") or "/bin/ls"

def b1_exists_any_channel(dir_p: pathlib.Path) -> bool:
    names = set(os.listdir(dir_p))
    with os.scandir(dir_p) as _it:
        for _de in _it:
            names.add(_de.name)
    raw_ls = _subprocess.check_output([ls_bin, "-f", "--", str(dir_p)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
    names.update(os.fsdecode(x) for x in raw_ls.splitlines() if x not in (b"", b".", b".."))
    if "B1.metrics.json" in names:
        return True
    bp = dir_p / "B1.metrics.json"
    for _pm in ("lstat", "open", "rename"):
        try:
            if _pm == "lstat":
                os.lstat(bp)
            elif _pm == "open":
                _fd = os.open(str(bp), os.O_RDONLY)
                os.close(_fd)
            else:
                os.rename(bp, bp)
            return True
        except FileNotFoundError:
            pass
    return False

if snap_s:
    snap = json.loads(pathlib.Path(snap_s).read_text(encoding="utf-8"))
    if not snap.get("b1_metrics_present") and (b1_exists_any_channel(dst) or b1_exists_any_channel(src)):
        raise SystemExit(1)
    for d_fn, info in snap["files"].items():
        dp = dst / d_fn
        sp = src / info["src_fn"]
        if not stat.S_ISREG(os.lstat(dp).st_mode):
            raise SystemExit(1)
        db = dp.read_bytes()
        if len(db) != int(info["len"]) or hashlib.sha256(db).hexdigest() != info["sha256"]:
            raise SystemExit(1)
        if not stat.S_ISREG(os.lstat(sp).st_mode) or sha(sp) != info["sha256"]:
            raise SystemExit(1)
else:
    pairs = [
        ("Phase-0.jsonl", "Phase-0.jsonl"),
        ("Phase-0.metrics.json", "Phase-0.metrics.json"),
        ("B1.jsonl", "B1.jsonl"),
        ("base_model.val.json", "base_model.val.json"),
        ("dev_calibration.metrics.json", "base-dev-calibration.metrics.json"),
    ]
    if b1_exists_any_channel(src):
        pairs.append(("B1.metrics.json", "B1.metrics.json"))
    elif b1_exists_any_channel(dst):
        raise SystemExit(1)
    for s_fn, d_fn in pairs:
        if not stat.S_ISREG(os.lstat(dst / d_fn).st_mode) or sha(src / s_fn) != sha(dst / d_fn):
            raise SystemExit(1)
PY
    return 0
}

check_run_completion_record() {
    local arm="$1" seed="$2" steps_req="$3" yaml_file="$4" dual_req="$5"
    local run_id="${arm}_seed${seed}"
    local comp_file="$out/$run_id.complete.json"
    [[ -s "$comp_file" && -s "$out/$run_id.val_best.json" && -s "$out/$run_id.jsonl" && -s "$out/$run_id.metrics.json" ]] || return 1
    local step100_req=0
    if [[ "${MVE_ENABLE_SEALED_STEP100_GATE:-0}" == "1" && ( "$arm" == "H1" || "$arm" == "H1_v4" || "$arm" == "B0" ) && "$steps_req" -ge 100 ]]; then
        step100_req=1
    fi
    local step100_present_flag
    step100_present_flag="$(python3 -B - "$comp_file" "$arm" "$seed" "$steps_req" "$save_freq" "$yaml_file" \
        "$MVE_COMPANY" "$MVE_POOL" "$base_label" "$dual_req" "$MVE_VAL_SHA" \
        "$out/val_floors.json" "$out/$run_id.val_best.json" "$out/$run_id.jsonl" \
        "$out/$run_id.metrics.json" "$step100_req" "$root/target" <<'PY' || return 1
import hashlib, json, math, pathlib, sys
(
    comp_p, arm, seed, steps_req, save_freq, yaml_p,
    comp, pool, base_label, dual_req, val_sha_p,
    floors_p, val_best_p, jsonl_p, metrics_p, step100_req, target_dir,
) = sys.argv[1:18]
sys.path.insert(0, target_dir)
from select_val_best_ckpt import select_constrained_val_best
rec = json.loads(pathlib.Path(comp_p).read_text(encoding="utf-8"))
vb = json.loads(pathlib.Path(val_best_p).read_text(encoding="utf-8"))
cur_floors = json.loads(pathlib.Path(floors_p).read_text(encoding="utf-8"))
vb_floors = vb.get("floors") or {}
if set(vb_floors.keys()) != set(cur_floors.keys()) or not cur_floors:
    raise SystemExit(1)
for k, v in cur_floors.items():
    if not math.isclose(float(vb_floors[k]), float(v), rel_tol=0.0, abs_tol=1e-12):
        raise SystemExit(1)
cands_raw = vb.get("all_candidates")
if not isinstance(cands_raw, list) or not cands_raw:
    raise SystemExit(1)
for c in cands_raw:
    if not isinstance(c, dict) or type(c.get("checkpoint")) is not str or type(c.get("step")) is not int or not isinstance(c.get("scores"), dict):
        raise SystemExit(1)
recomputed = json.loads(json.dumps(select_constrained_val_best(
    [{"checkpoint": c["checkpoint"], "step": c["step"], "scores": c["scores"]} for c in cands_raw],
    cur_floors,
)))
def _strict_eq(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_strict_eq(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_strict_eq(x, y) for x, y in zip(a, b))
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a is b
    if type(a) is int and type(b) is int:
        return a == b
    if type(a) in (int, float) and type(b) in (int, float):
        return type(a) is type(b) and a == b
    return type(a) is type(b) and a == b
if not _strict_eq(vb, recomputed):
    raise SystemExit(1)
if type(rec.get("floor_violated")) is not bool or rec["floor_violated"] is not vb["floor_violated"]:
    raise SystemExit(1)
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
exp_val_sha = pathlib.Path(val_sha_p).read_text(encoding="utf-8").split()[0]
checks = [
    type(rec.get("arm")) is str and rec.get("arm") == arm,
    type(rec.get("seed")) is int and rec.get("seed") == int(seed),
    type(rec.get("steps")) is int and rec.get("steps") == int(steps_req),
    type(rec.get("save_freq")) is int and rec.get("save_freq") == int(save_freq),
    rec.get("yaml_sha256") == sha(yaml_p),
    rec.get("cohort") == comp,
    rec.get("pool") == pool,
    rec.get("base_model") == base_label,
    rec.get("val_sha256") == exp_val_sha,
    rec.get("val_floors_sha256") == sha(floors_p),
    rec.get("val_best_sha256") == sha(val_best_p),
    rec.get("jsonl_sha256") == sha(jsonl_p),
    rec.get("metrics_sha256") == sha(metrics_p),
    type(rec.get("step100_sealed_present")) is bool,
]
if not all(checks):
    raise SystemExit(1)
if dual_req != "NONE":
    if rec.get("dual_target") is None or not math.isclose(float(rec["dual_target"]), float(dual_req), rel_tol=1e-9, abs_tol=1e-9):
        raise SystemExit(1)
else:
    if rec.get("dual_target") is not None:
        raise SystemExit(1)
if step100_req == "1" and rec.get("step100_sealed_present") is not True:
    raise SystemExit(1)
if rec.get("step100_sealed_present") is True:
    s100_p = pathlib.Path(jsonl_p).with_name(f"{arm}_seed{seed}_step100.jsonl")
    s100_m = pathlib.Path(jsonl_p).with_name(f"{arm}_seed{seed}_step100.metrics.json")
    j_sha = rec.get("step100_jsonl_sha256")
    m_sha = rec.get("step100_metrics_sha256")
    if (
        type(j_sha) is not str or len(j_sha) != 64
        or type(m_sha) is not str or len(m_sha) != 64
        or not s100_p.is_file()
        or not s100_m.is_file()
        or j_sha != sha(s100_p)
        or m_sha != sha(s100_m)
    ):
        raise SystemExit(1)
else:
    if (
        "step100_jsonl_sha256" not in rec
        or "step100_metrics_sha256" not in rec
        or rec["step100_jsonl_sha256"] is not None
        or rec["step100_metrics_sha256"] is not None
    ):
        raise SystemExit(1)
print("1" if rec.get("step100_sealed_present") is True else "0")
PY
    )" || return 1
    verify_sealed_trace_file "$out/$run_id.jsonl" >/dev/null 2>&1 || return 1
    if [[ "$step100_req" == "1" || "$step100_present_flag" == "1" ]]; then
        verify_sealed_trace_file "$out/${run_id}_step100.jsonl" >/dev/null 2>&1 || return 1
    fi
    return 0
}

write_run_completion_record() {
    local arm="$1" seed="$2" steps_req="$3" yaml_file="$4" dual_req="$5" floor_violated="$6" step100_done="$7" floor_snap_file="$8"
    local run_id="${arm}_seed${seed}"
    local tmp_comp comp_meta comp_len comp_sha
    tmp_comp="$(mktemp "$out/.${run_id}.complete.json.tmp.XXXXXX")"
    comp_meta="$(python3 -B - "$tmp_comp" "$arm" "$seed" "$steps_req" "$save_freq" "$yaml_file" \
        "$MVE_COMPANY" "$MVE_POOL" "$base_label" "$dual_req" "$MVE_VAL_SHA" \
        "$floor_snap_file" "$out/$run_id.val_best.json" "$out/$run_id.jsonl" \
        "$out/$run_id.metrics.json" "$floor_violated" "$step100_done" \
        "$out/${run_id}_step100.jsonl" "$out/${run_id}_step100.metrics.json" <<'PY'
import hashlib, json, pathlib, sys
(
    tmp_p, arm, seed, steps_req, save_freq, yaml_p,
    comp, pool, base_label, dual_req, val_sha_p,
    floors_p, val_best_p, jsonl_p, metrics_p, floor_v, step100_done, s100_p, s100_m,
) = sys.argv[1:20]
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
payload = {
    "arm": arm,
    "seed": int(seed),
    "steps": int(steps_req),
    "save_freq": int(save_freq),
    "yaml_sha256": sha(yaml_p),
    "cohort": comp,
    "pool": pool,
    "base_model": base_label,
    "dual_target": None if dual_req == "NONE" else float(dual_req),
    "val_sha256": pathlib.Path(val_sha_p).read_text(encoding="utf-8").split()[0],
    "val_floors_sha256": sha(floors_p),
    "val_best_sha256": sha(val_best_p),
    "jsonl_sha256": sha(jsonl_p),
    "metrics_sha256": sha(metrics_p),
    "floor_violated": (floor_v == "True"),
    "step100_sealed_present": (step100_done == "1"),
    "step100_jsonl_sha256": sha(s100_p) if step100_done == "1" else None,
    "step100_metrics_sha256": sha(s100_m) if step100_done == "1" else None,
}
raw_bytes = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
pathlib.Path(tmp_p).write_bytes(raw_bytes)
print(f"{len(raw_bytes)} {hashlib.sha256(raw_bytes).hexdigest()}")
PY
    )"
    read -r comp_len comp_sha <<<"$comp_meta"
    atomic_publish_verified_file "$tmp_comp" "$out/$run_id.complete.json" "$comp_len" "$comp_sha"
}

atomic_publish_verified_file() {
    local src_file="$1" dst_file="$2" exp_len="${3:-}" exp_sha="${4:-}"
    if ! python3 -B - "$root/target" "$src_file" "$dst_file" "$exp_len" "$exp_sha" <<'PY'; then
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
from cm_voc.fs_lock import publish_file_fuse_safe, stream_sha256_and_size
src_s, dst_s, exp_len_s, exp_sha_s = sys.argv[2], sys.argv[3], sys.argv[4].strip(), sys.argv[5].strip()
exp_len = int(exp_len_s) if exp_len_s else None
exp_sha = exp_sha_s if exp_sha_s else None
if dst_s.endswith(".json"):
    raw_txt = pathlib.Path(src_s).read_bytes().decode("utf-8")
    json.loads(raw_txt)
elif dst_s.endswith(".jsonl"):
    raw_lines = pathlib.Path(src_s).read_bytes().decode("utf-8").splitlines(True)
    if not raw_lines or any(not ln.endswith("\n") for ln in raw_lines):
        raise RuntimeError(f"Refusing truncated/unterminated JSONL source before publication: {src_s}")
    for ln in raw_lines:
        if ln.strip():
            json.loads(ln)
publish_file_fuse_safe(
    src_s,
    dst_s,
    consume_src=True,
    expected_len=exp_len,
    expected_sha256=exp_sha,
)
PY
        echo "ERROR: Failed atomic FUSE-safe publication $src_file -> $dst_file (preserving staged file $src_file)" >&2
        return 1
    fi
}

atomic_sync_verified_file() {
    local src_file="$1" dst_file="$2" exp_len="${3:-}" exp_sha="${4:-}"
    python3 -B - "$root/target" "$src_file" "$dst_file" "$exp_len" "$exp_sha" <<'PY'
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
from cm_voc.fs_lock import publish_file_fuse_safe
src_s, dst_s, exp_len_s, exp_sha_s = sys.argv[2], sys.argv[3], sys.argv[4].strip(), sys.argv[5].strip()
exp_len = int(exp_len_s) if exp_len_s else None
exp_sha = exp_sha_s if exp_sha_s else None
if dst_s.endswith(".json"):
    raw_txt = pathlib.Path(src_s).read_bytes().decode("utf-8")
    json.loads(raw_txt)
elif dst_s.endswith(".jsonl"):
    raw_lines = pathlib.Path(src_s).read_bytes().decode("utf-8").splitlines(True)
    if not raw_lines or any(not ln.endswith("\n") for ln in raw_lines):
        raise RuntimeError(f"Refusing truncated/unterminated JSONL source before sync: {src_s}")
    for ln in raw_lines:
        if ln.strip():
            json.loads(ln)
publish_file_fuse_safe(
    src_s,
    dst_s,
    consume_src=False,
    expected_len=exp_len,
    expected_sha256=exp_sha,
)
PY
}

resolve_posix_merge_scratch_base() {
    python3 -B - "${MVE_MERGE_SCRATCH_DIR:-}" "${TMPDIR:-}" <<'PY'
import os, pathlib, subprocess, sys, tempfile

explicit_s, tmpdir_s = sys.argv[1].strip(), sys.argv[2].strip()
ALLOWED_LOCAL_FS = {
    "ext2", "ext3", "ext4", "xfs", "tmpfs", "overlay", "overlayfs",
    "btrfs", "zfs", "ramfs", "apfs", "hfs", "ufs",
}
FORBIDDEN_FS_PREFIXES = ("fuse", "nfs", "cifs", "smb", "9p", "afs", "ceph", "gluster", "lustre", "ossfs", "s3fs", "sshfs")

def unescape_kernel_mount(raw: str) -> str:
    import re
    return os.path.normpath(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), raw))

mounts: list[tuple[str, str]] = []
if sys.platform.startswith("linux"):
    proc_mountinfo = pathlib.Path("/proc/self/mountinfo")
    proc_mounts = pathlib.Path("/proc/mounts")
    if proc_mountinfo.is_file():
        for line in proc_mountinfo.read_text(encoding="utf-8", errors="strict").splitlines():
            if " - " not in line:
                continue
            lhs, rhs = line.split(" - ", 1)
            lhs_parts = lhs.split()
            rhs_parts = rhs.split()
            if len(lhs_parts) >= 5 and len(rhs_parts) >= 1:
                mounts.append((unescape_kernel_mount(lhs_parts[4]), rhs_parts[0].lower()))
    elif proc_mounts.is_file():
        for line in proc_mounts.read_text(encoding="utf-8", errors="strict").splitlines():
            parts = line.split()
            if len(parts) >= 3:
                mounts.append((unescape_kernel_mount(parts[1]), parts[2].lower()))
    if not mounts:
        sys.stderr.write("ERROR: Unable to read Linux mount table (/proc/self/mountinfo or /proc/mounts) to verify non-FUSE local scratch\n")
        raise SystemExit(1)
elif sys.platform == "darwin":
    out = subprocess.check_output(["/sbin/mount"], text=True, timeout=5)
    for line in out.splitlines():
        # Format: "<dev> on <mp> (<fstype>, ...)"
        if " on " in line and " (" in line and line.endswith(")"):
            after_on = line.split(" on ", 1)[1]
            mp, meta = after_on.rsplit(" (", 1)
            fstype = meta[:-1].split(",", 1)[0].strip().lower()
            mounts.append((os.path.realpath(mp), fstype))
    if not mounts:
        sys.stderr.write("ERROR: Unable to parse macOS mount table to verify non-FUSE local scratch\n")
        raise SystemExit(1)
else:
    sys.stderr.write(f"ERROR: Unsupported platform {sys.platform!r} for strict local POSIX scratch verification\n")
    raise SystemExit(1)

def is_verified_local_posix_fs(real_dir: str) -> bool:
    best_len = -1
    best_fs = ""
    for mp, fstype in mounts:
        if real_dir == mp or real_dir.startswith(mp.rstrip("/") + "/") or mp == "/":
            # Use >= so later overmounts on the exact same mountpoint take precedence per VFS stacking semantics!
            if len(mp) >= best_len:
                best_len = len(mp)
                best_fs = fstype
    if not best_fs:
        return False
    if any(best_fs.startswith(pfx) for pfx in FORBIDDEN_FS_PREFIXES):
        return False
    return best_fs in ALLOWED_LOCAL_FS

def probe_dir(cand: str) -> str | None:
    if not cand:
        return None
    p = pathlib.Path(cand)
    try:
        st = os.stat(p)
    except OSError:
        return None
    if not os.path.isdir(p):
        return None
    real_d = os.path.realpath(str(p))
    if not is_verified_local_posix_fs(real_d):
        return None
    fd = -1
    probe_p = None
    try:
        fd, probe_s = tempfile.mkstemp(prefix=".mve_posix_probe.", dir=real_d)
        probe_p = pathlib.Path(probe_s)
        os.write(fd, b"probe")
        os.fsync(fd)
        os.close(fd)
        fd = -1
        with open(probe_p, "r+b") as fh:
            if fh.read(5) != b"probe":
                return None
            fh.seek(0)
            fh.write(b"ok!!!")
            fh.flush()
            os.fsync(fh.fileno())
        return real_d
    except OSError:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if probe_p is not None:
            try:
                probe_p.unlink()
            except OSError:
                return None

if explicit_s:
    got = probe_dir(explicit_s)
    if not got:
        sys.stderr.write(f"ERROR: Explicit MVE_MERGE_SCRATCH_DIR={explicit_s!r} is missing, unwritable, network/FUSE-backed, or failed O_RDWR probe\n")
        raise SystemExit(1)
    print(got)
    raise SystemExit(0)

for cand in ("/tmp", "/var/tmp", tmpdir_s):
    got = probe_dir(cand)
    if got:
        print(got)
        raise SystemExit(0)

sys.stderr.write("ERROR: Could not locate any writable local POSIX non-FUSE scratch directory for verl.model_merger\n")
raise SystemExit(1)
PY
}

assert_zero_local_merged_steps() {
    local mroot="$1"
    python3 -B - "$mroot" <<'PY'
import os, sys
mroot = sys.argv[1]
rem = [name for name in os.listdir(mroot) if name.startswith("merged_step_")]
if rem:
    sys.stderr.write(f"ERROR: Stale merged checkpoints remained in {mroot}, violating single-checkpoint peak invariant: {rem}\n")
    raise SystemExit(1)
PY
}

delete_merged_step_strict() {
    local target_dir="$1" mroot="$2"
    rm -f -- "$mroot/.$(basename "$target_dir").mve_producer_inventory.json" 2>/dev/null || true
    if [[ -e "$target_dir" || -L "$target_dir" ]]; then
        rm -rf -- "$target_dir" || return 1
    fi
    python3 -B - "$target_dir" <<'PY' || return 1
import os, sys
p = sys.argv[1]
try:
    os.lstat(p)
    sys.stderr.write(f"ERROR: Failed to delete temporary merged checkpoint {p}\n")
    raise SystemExit(1)
except FileNotFoundError:
    pass
PY
    assert_zero_local_merged_steps "$mroot" || return 1
}

delete_merge_root_strict() {
    local mroot="$1"
    if [[ -e "$mroot" || -L "$mroot" ]]; then
        rm -rf -- "$mroot" || return 1
    fi
    python3 -B - "$mroot" <<'PY' || return 1
import os, sys
try:
    os.lstat(sys.argv[1])
    sys.stderr.write(f"ERROR: Merge scratch root survived deletion: {sys.argv[1]}\n")
    raise SystemExit(1)
except FileNotFoundError:
    pass
PY
}

persist_merged_checkpoint_clean() {
    local src_merged="$1" dst_merged="$2"
    python3 -B - "$src_merged" "$dst_merged" "$root/target" <<'PY'
import errno, json
import hashlib, os, pathlib, shutil, stat, sys, tempfile

src_d = pathlib.Path(sys.argv[1])
dst_d = pathlib.Path(sys.argv[2])
sys.path.insert(0, sys.argv[3])
from cm_voc.fs_lock import publish_file_fuse_safe

def raise_walk_err(err: OSError) -> None:
    raise err

def require_real_dir(p: pathlib.Path) -> None:
    st = os.lstat(p)
    if not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"Expected real directory (not symlink/file): {p}")

require_real_dir(src_d)

import subprocess as _subprocess_mc

def list_dir_find_mc(dir_p: pathlib.Path) -> set[str]:
    find_bin_mc = shutil.which("find") or "/usr/bin/find"
    find_raw = _subprocess_mc.check_output(
        [find_bin_mc, str(dir_p), "-mindepth", "1", "-maxdepth", "1", "-print0"],
        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
    )
    return {os.path.basename(os.fsdecode(x)) for x in find_raw.split(b"\0") if x}

def list_dir_subpy_mc(dir_p: pathlib.Path) -> set[str]:
    py_raw = _subprocess_mc.check_output(
        [
            sys.executable,
            "-B",
            "-S",
            "-c",
            "import os, sys; sys.stdout.buffer.write(b'\\0'.join(os.fsencode(x) for x in os.listdir(sys.argv[1])))",
            str(dir_p),
        ],
        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    return {os.fsdecode(x) for x in py_raw.split(b"\0") if x}

def list_dir_fork_exec_mc(dir_p: pathlib.Path) -> set[str]:
    r_fd, w_fd = os.pipe()
    try:
        pid = os.posix_spawn(
            sys.executable,
            [
                sys.executable,
                "-B",
                "-S",
                "-c",
                "import os, sys; sys.stdout.buffer.write(b'\\0'.join(os.fsencode(x) for x in os.listdir(sys.argv[1])))",
                str(dir_p),
            ],
            {"LC_ALL": "C", "PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
            file_actions=[
                (os.POSIX_SPAWN_CLOSE, r_fd),
                (os.POSIX_SPAWN_DUP2, w_fd, 1),
                (os.POSIX_SPAWN_CLOSE, w_fd),
            ],
        )
    except BaseException:
        os.close(r_fd)
        os.close(w_fd)
        raise
    os.close(w_fd)
    chunks_fe: list[bytes] = []
    try:
        while True:
            b_fe = os.read(r_fd, 65536)
            if not b_fe:
                break
            chunks_fe.append(b_fe)
    finally:
        os.close(r_fd)
    _, st_fe = os.waitpid(pid, 0)
    if not os.WIFEXITED(st_fe) or os.WEXITSTATUS(st_fe) != 0:
        raise RuntimeError(f"Clean posix_spawn directory enumeration failed on {dir_p}: status={st_fe}")
    return {os.fsdecode(x) for x in b"".join(chunks_fe).split(b"\0") if x}

def verify_dir_set_clean_spawn_mc(dir_p: pathlib.Path, expected_names: set[str]) -> bool:
    pid = os.posix_spawn(
        sys.executable,
        [
            sys.executable,
            "-B",
            "-S",
            "-c",
            "import json, os, sys; raise SystemExit(0 if sorted(os.listdir(sys.argv[1])) == json.loads(sys.argv[2]) else 42)",
            str(dir_p),
            json.dumps(sorted(expected_names)),
        ],
        {"LC_ALL": "C", "PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
    )
    _, st_v = os.waitpid(pid, 0)
    return os.WIFEXITED(st_v) and os.WEXITSTATUS(st_v) == 0

src_checked_dirs: list[tuple[pathlib.Path, set[str]]] = []

def list_dir_3way_strict_src(dir_p: pathlib.Path) -> list[str]:
    ld_s = set(os.listdir(dir_p))
    sd_s: set[str] = set()
    with os.scandir(dir_p) as _it_s:
        for _ds in _it_s:
            sd_s.add(_ds.name)
    ls_bin_s = shutil.which("ls") or "/bin/ls"
    ls_raw_s = _subprocess_mc.check_output(
        [ls_bin_s, "-f", "--", str(dir_p)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}
    )
    ls_s = {os.fsdecode(x) for x in ls_raw_s.splitlines() if x not in (b"", b".", b"..")}
    fd_s = list_dir_find_mc(dir_p)
    py_s = list_dir_subpy_mc(dir_p)
    fe_s = list_dir_fork_exec_mc(dir_p)
    st_src_dir = os.lstat(dir_p)
    if (
        ld_s != ls_s
        or sd_s != ls_s
        or fd_s != ls_s
        or py_s != ls_s
        or fe_s != ls_s
        or (sys.platform == "darwin" and st_src_dir.st_nlink > 2 + len(ld_s))
    ):
        raise RuntimeError(f"Inconsistent source merged-checkpoint directory traversal on {dir_p}")
    src_checked_dirs.append((dir_p, set(ld_s)))
    return sorted(ld_s)

# 1. Enumerate complete source inventory with fail-closed 4-way consensus traversal BEFORE touching dst_d!
src_files: list[tuple[pathlib.Path, pathlib.Path, int]] = []
src_rel_dirs: list[pathlib.Path] = []

def walk_src_strict(cur_src_p: pathlib.Path) -> None:
    require_real_dir(cur_src_p)
    rel_cur = cur_src_p.relative_to(src_d)
    if str(rel_cur) != ".":
        src_rel_dirs.append(rel_cur)
    for ename in list_dir_3way_strict_src(cur_src_p):
        if ename.startswith(".mve_tmp_"):
            raise RuntimeError(f"Unexpected temporary file inside source merged checkpoint: {cur_src_p / ename}")
        sp = cur_src_p / ename
        st_e = os.lstat(sp)
        if stat.S_ISDIR(st_e.st_mode):
            walk_src_strict(sp)
        elif stat.S_ISREG(st_e.st_mode):
            rel_f = (rel_cur / ename) if str(rel_cur) != "." else pathlib.Path(ename)
            src_files.append((rel_f, sp, int(st_e.st_size)))
        else:
            raise RuntimeError(f"Refusing non-regular file or symlink in merged checkpoint: {sp}")

walk_src_strict(src_d)

src_rel_file_set = {str(r) for r, _, _ in src_files}
for rel_f, sp, _ in src_files:
    if sp.name.endswith(".index.json"):
        idx_obj = json.loads(sp.read_text(encoding="utf-8"))
        wmap = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
        if not (
            isinstance(idx_obj, dict)
            and isinstance(wmap, dict)
            and len(wmap) > 0
            and all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in wmap.items())
        ):
            raise RuntimeError(f"Invalid or empty weight_map in merged checkpoint index {sp}")
        rel_parent = rel_f.parent
        for shard_fn in set(wmap.values()):
            exp_rel = str((rel_parent / str(shard_fn)) if str(rel_parent) != "." else pathlib.Path(str(shard_fn)))
            if exp_rel not in src_rel_file_set:
                raise RuntimeError(f"Source merged checkpoint missing indexed shard {exp_rel} referenced by {sp}")

# Direct metadata probe for standard HF checkpoint artifacts omitted by stale shared readdir cache!
for _std_hf in (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
):
    if _std_hf not in src_rel_file_set:
        try:
            os.lstat(src_d / _std_hf)
            raise RuntimeError(f"Source merged checkpoint artifact {src_d / _std_hf} exists on direct lookup but was omitted from directory listing")
        except FileNotFoundError:
            pass

if not src_files:
    raise RuntimeError(f"Refusing to publish empty merged checkpoint from {src_d}")
weight_files = [
    (str(rel_f), sz)
    for rel_f, _, sz in src_files
    if str(rel_f).endswith(".safetensors") or str(rel_f).endswith(".bin")
]
if not weight_files or any(sz <= 0 for _, sz in weight_files):
    raise RuntimeError(
        f"Refusing to publish merged checkpoint without non-empty model weight files (.safetensors/.bin): {weight_files}"
    )

# 2. Read-only destination collision preflight BEFORE any destination mkdir, stage write, replace, or unlink!
dst_exists = False
try:
    st_dst = os.lstat(dst_d)
    if not stat.S_ISDIR(st_dst.st_mode):
        raise RuntimeError(f"Destination merged checkpoint path exists and is not a real directory: {dst_d}")
    dst_exists = True
except FileNotFoundError:
    dst_exists = False

preflight_seen_by_dir: dict[pathlib.Path, set[str]] = {}

if dst_exists:
    # Before staging or pruning any existing destination entry absent from src_d's readdir inventory,
    # directly lstat src_d/<rel> (propagating EIO!), retain every observed destination entry across pruning/verification,
    # AND verify destination directory listing consensus BEFORE mutating dst_d!
    def _preflight_check_hidden_src_counterparts(cur_dst_p: pathlib.Path) -> None:
        rel_c = cur_dst_p.relative_to(dst_d)
        obs_d = set(os.listdir(cur_dst_p))
        preflight_seen_by_dir[cur_dst_p] = {x for x in obs_d if not x.startswith(".mve_tmp_")}
        for d_nm in sorted(obs_d):
            if d_nm.startswith(".mve_tmp_"):
                continue
            dp_e = cur_dst_p / d_nm
            rel_e = (rel_c / d_nm) if str(rel_c) != "." else pathlib.Path(d_nm)
            rel_es = str(rel_e)
            st_de = os.lstat(dp_e)
            if stat.S_ISDIR(st_de.st_mode):
                if rel_es not in {str(d) for d in src_rel_dirs}:
                    try:
                        os.lstat(src_d / rel_e)
                        raise RuntimeError(f"Source directory {src_d / rel_e} exists on direct lookup but was omitted from listing")
                    except FileNotFoundError:
                        pass
                _preflight_check_hidden_src_counterparts(dp_e)
            else:
                if rel_es not in src_rel_file_set:
                    try:
                        os.lstat(src_d / rel_e)
                        raise RuntimeError(f"Source file {src_d / rel_e} exists on direct lookup but was omitted from listing")
                    except FileNotFoundError:
                        pass

    def _preflight_verify_dst_consensus(cur_dst_p: pathlib.Path) -> None:
        ld_d = set(os.listdir(cur_dst_p))
        sd_d: set[str] = set()
        with os.scandir(cur_dst_p) as _it_dp:
            for _dd in _it_dp:
                sd_d.add(_dd.name)
        ls_bin_d = shutil.which("ls") or "/bin/ls"
        ls_raw_d = _subprocess_mc.check_output(
            [ls_bin_d, "-f", "--", str(cur_dst_p)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}
        )
        ls_d = {os.fsdecode(x) for x in ls_raw_d.splitlines() if x not in (b"", b".", b"..")}
        vis_d = ld_d | sd_d | ls_d
        fd_d = list_dir_find_mc(cur_dst_p)
        py_d = list_dir_subpy_mc(cur_dst_p)
        fe_d = list_dir_fork_exec_mc(cur_dst_p)
        prev_seen_d = preflight_seen_by_dir.get(cur_dst_p, set())
        if ((fd_d | py_d | fe_d | prev_seen_d) - vis_d) or not verify_dir_set_clean_spawn_mc(cur_dst_p, vis_d):
            raise RuntimeError(f"Hidden unlisted destination entries detected in preflight on {cur_dst_p}")
        for d_nm in sorted(vis_d):
            if d_nm.startswith(".mve_tmp_"):
                continue
            dp_sub = cur_dst_p / d_nm
            if stat.S_ISDIR(os.lstat(dp_sub).st_mode):
                _preflight_verify_dst_consensus(dp_sub)

    _preflight_check_hidden_src_counterparts(dst_d)
    _preflight_verify_dst_consensus(dst_d)
    for rel_dir in sorted(src_rel_dirs, key=lambda p: len(p.parts)):
        td = dst_d / rel_dir
        try:
            st_td = os.lstat(td)
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(st_td.st_mode):
            raise RuntimeError(f"Refusing incompatible destination non-directory colliding with source directory: {td}")
    for rel_f, _, _ in src_files:
        tf = dst_d / rel_f
        try:
            st_tf = os.lstat(tf)
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(st_tf.st_mode):
            raise RuntimeError(f"Refusing incompatible destination directory colliding with source file: {tf}")

# Verify producer inventory sidecar (when present) and independent spawn consensus BEFORE mutating dst_d!
prod_inv_env = os.environ.get("MVE_PRODUCER_INVENTORY_JSON", "").strip()
prod_inv_p = pathlib.Path(prod_inv_env) if prod_inv_env else (src_d.parent / f".{src_d.name}.mve_producer_inventory.json")
try:
    st_pinv = os.lstat(prod_inv_p)
    if not stat.S_ISREG(st_pinv.st_mode):
        raise RuntimeError(f"Producer inventory sidecar is not a regular file: {prod_inv_p}")
    pinv_obj = json.loads(prod_inv_p.read_text(encoding="utf-8"))
    if (
        not isinstance(pinv_obj, dict)
        or not isinstance(pinv_obj.get("files"), dict)
        or not isinstance(pinv_obj.get("dirs"), list)
        or {str(r): sz for r, _, sz in src_files} != {str(k): int(v) for k, v in pinv_obj["files"].items()}
        or {str(d) for d in src_rel_dirs} != {str(x) for x in pinv_obj["dirs"]}
    ):
        raise RuntimeError(f"Source merged checkpoint {src_d} disagrees with producer inventory {prod_inv_p}")
except FileNotFoundError:
    if os.environ.get("MVE_REQUIRE_PRODUCER_INVENTORY", "0") == "1":
        raise RuntimeError(f"Missing required producer inventory {prod_inv_p} for {src_d}")

for _src_chk_d, _src_chk_names in src_checked_dirs:
    if not verify_dir_set_clean_spawn_mc(_src_chk_d, _src_chk_names):
        raise RuntimeError(f"Inconsistent source merged-checkpoint directory traversal on {_src_chk_d}")

# 3. Stage ALL source files into temporary sibling files FIRST before replacing or deleting any existing destination entry!
dst_d.parent.mkdir(parents=True, exist_ok=True)
if not dst_exists:
    dst_d.mkdir(parents=True, exist_ok=True)
for rel_dir in sorted(src_rel_dirs, key=lambda p: len(p.parts)):
    (dst_d / rel_dir).mkdir(parents=True, exist_ok=True)

expected_sizes: dict[str, int] = {}
expected_digests: dict[str, str] = {}
staged_commits: list[tuple[str, pathlib.Path, pathlib.Path]] = []
staged_to_cleanup: list[pathlib.Path] = []
all_staged_ok = False
try:
    for rel_f, sp, exp_sz in sorted(src_files, key=lambda x: str(x[0])):
        rel_k = str(rel_f)
        target_p = dst_d / rel_f
        fd, tmp_s = tempfile.mkstemp(prefix=f".mve_tmp_{target_p.name}.", dir=str(target_p.parent))
        tmp_p = pathlib.Path(tmp_s)
        staged_commits.append((rel_k, tmp_p, target_p))
        h = hashlib.sha256()
        written = 0
        try:
            with open(sp, "rb") as rfh, os.fdopen(fd, "wb") as wfh:
                fd = -1
                while True:
                    chunk = rfh.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    wfh.write(chunk)
                    h.update(chunk)
                    written += len(chunk)
            if written != exp_sz:
                raise RuntimeError(f"Source file size changed during copy: {sp} ({written} != {exp_sz})")
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        expected_sizes[rel_k] = exp_sz
        expected_digests[rel_k] = h.hexdigest()
        # Validate any *.index.json directly from the exact staged copy bytes BEFORE publishing or pruning anything!
        if rel_k.endswith(".index.json"):
            with open(tmp_p, "rb") as idx_fh:
                staged_idx_b = idx_fh.read()
            if len(staged_idx_b) != exp_sz or hashlib.sha256(staged_idx_b).hexdigest() != expected_digests[rel_k]:
                raise RuntimeError(f"Staged index read-back mismatch on {tmp_p}")
            staged_idx_obj = json.loads(staged_idx_b.decode("utf-8"))
            staged_wmap = staged_idx_obj.get("weight_map") if isinstance(staged_idx_obj, dict) else None
            if not (
                isinstance(staged_idx_obj, dict)
                and isinstance(staged_wmap, dict)
                and len(staged_wmap) > 0
                and all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in staged_wmap.items())
            ):
                raise RuntimeError(f"Invalid or empty weight_map in staged merged checkpoint index {sp}")
            rel_parent = rel_f.parent
            for shard_fn in set(staged_wmap.values()):
                exp_rel = str((rel_parent / str(shard_fn)) if str(rel_parent) != "." else pathlib.Path(str(shard_fn)))
                if exp_rel not in src_rel_file_set:
                    raise RuntimeError(f"Source merged checkpoint missing indexed shard {exp_rel} referenced by {sp}")
    all_staged_ok = True

    # Commit all staged files bound to original source (expected_len, expected_sha256) BEFORE consuming staged sources!
    while staged_commits:
        rel_k, tmp_p, target_p = staged_commits[0]
        publish_file_fuse_safe(
            tmp_p,
            target_p,
            consume_src=False,
            allow_replace_symlink=True,
            expected_len=expected_sizes[rel_k],
            expected_sha256=expected_digests[rel_k],
        )
        staged_to_cleanup.append(tmp_p)
        staged_commits.pop(0)
except Exception:
    if not all_staged_ok:
        for _, tmp_p, _ in staged_commits:
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass
    raise

# Verify every expected destination against original source size & SHA256 BEFORE consuming staged sources or pruning obsolete entries!
for rel_k, exp_sz in expected_sizes.items():
    fp = dst_d / rel_k
    st_f = os.lstat(fp)
    if not stat.S_ISREG(st_f.st_mode):
        raise RuntimeError(f"Non-regular file after publication in {dst_d}: {fp}")
    h_pre = hashlib.sha256()
    sz_pre = 0
    with open(fp, "rb") as rfh:
        while True:
            chunk = rfh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h_pre.update(chunk)
            sz_pre += len(chunk)
    if sz_pre != exp_sz or h_pre.hexdigest() != expected_digests[rel_k]:
        raise RuntimeError(f"Destination SHA256/size mismatch before pruning on {fp}")

for tmp_p in staged_to_cleanup:
    tmp_p.unlink(missing_ok=True)

# 3. Only AFTER all expected files are atomically placed, remove any stale files/symlinks/dirs in dst_d not in source!
import subprocess as _subprocess_mc

def list_dir_3way_mc(dir_p: pathlib.Path) -> list[str]:
    names = set(os.listdir(dir_p))
    with os.scandir(dir_p) as _it_mc:
        for _dmc in _it_mc:
            names.add(_dmc.name)
    ls_bin_mc = shutil.which("ls") or "/bin/ls"
    ls_raw_mc = _subprocess_mc.check_output(
        [ls_bin_mc, "-f", "--", str(dir_p)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}
    )
    names.update(os.fsdecode(x) for x in ls_raw_mc.splitlines() if x not in (b"", b".", b".."))
    return sorted(names)

expected_dir_set = {str(d) for d in src_rel_dirs}

def prune_obsolete_3way(cur_p: pathlib.Path) -> None:
    rel_cur = cur_p.relative_to(dst_d)
    cand_names = sorted(set(list_dir_3way_mc(cur_p)) | preflight_seen_by_dir.get(cur_p, set()))
    for name in cand_names:
        ep = cur_p / name
        rel_s = str((rel_cur / name) if str(rel_cur) != "." else pathlib.Path(name))
        try:
            st_e = os.lstat(ep)
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(st_e.st_mode):
            prune_obsolete_3way(ep)
            if rel_s not in expected_dir_set:
                try:
                    os.lstat(src_d / rel_s)
                    raise RuntimeError(f"Refusing to prune directory {ep} whose source counterpart exists: {src_d / rel_s}")
                except FileNotFoundError:
                    pass
                os.rmdir(ep)
        else:
            if rel_s not in expected_sizes:
                try:
                    os.lstat(src_d / rel_s)
                    raise RuntimeError(f"Refusing to prune file {ep} whose source counterpart exists: {src_d / rel_s}")
                except FileNotFoundError:
                    pass
                os.unlink(ep)

prune_obsolete_3way(dst_d)

# 4. Final fail-closed read-back verification of exact destination file & directory inventory, sizes, and SHA256 digests
#    (NEVER moving published files out of dst_d so concurrent readers observe continuous atomic availability, while
#     catching any hidden unlisted obsolete entries via independent find traversal & kernel st_nlink checks)!
observed_sizes: dict[str, int] = {}
observed_dirs: set[str] = set()

def verify_inventory_3way(cur_p: pathlib.Path) -> None:
    rel_cur = cur_p.relative_to(dst_d)
    vis_3way = set(list_dir_3way_mc(cur_p))
    find_names = list_dir_find_mc(cur_p)
    subpy_names = list_dir_subpy_mc(cur_p)
    fe_names = list_dir_fork_exec_mc(cur_p)
    hidden_extra = (find_names | subpy_names | fe_names) - vis_3way
    if hidden_extra or not verify_dir_set_clean_spawn_mc(cur_p, vis_3way):
        raise RuntimeError(f"Hidden unlisted obsolete entries remained in merged checkpoint {dst_d}: {sorted(hidden_extra)}")
    for _prev_nm in sorted(preflight_seen_by_dir.get(cur_p, set())):
        _prev_rel = str((rel_cur / _prev_nm) if str(rel_cur) != "." else pathlib.Path(_prev_nm))
        if _prev_rel not in expected_sizes and _prev_rel not in expected_dir_set:
            try:
                os.lstat(cur_p / _prev_nm)
                raise RuntimeError(f"Preflight-observed obsolete entry survived in {dst_d}: {cur_p / _prev_nm}")
            except FileNotFoundError:
                pass
    all_cur_names = sorted(vis_3way | find_names | subpy_names | fe_names)
    cur_subdirs = 0
    for name in all_cur_names:
        ep = cur_p / name
        rel_s = str((rel_cur / name) if str(rel_cur) != "." else pathlib.Path(name))
        st_e = os.lstat(ep)
        if stat.S_ISDIR(st_e.st_mode):
            cur_subdirs += 1
            if rel_s not in expected_dir_set:
                raise RuntimeError(f"Obsolete directory survived pruning in {dst_d}: {ep}")
            observed_dirs.add(rel_s)
            verify_inventory_3way(ep)
        elif stat.S_ISREG(st_e.st_mode):
            h_check = hashlib.sha256()
            read_sz = 0
            with open(ep, "rb") as rfh:
                while True:
                    chunk = rfh.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    h_check.update(chunk)
                    read_sz += len(chunk)
            observed_sizes[rel_s] = read_sz
            if h_check.hexdigest() != expected_digests.get(rel_s):
                raise RuntimeError(f"Destination SHA256 mismatch after persistence on {ep}")
        else:
            raise RuntimeError(f"Non-regular file or symlink remained in {dst_d}: {ep}")
    st_cur_dir = os.lstat(cur_p)
    if sys.platform == "darwin" and st_cur_dir.st_nlink > 2 + len(all_cur_names):
        raise RuntimeError(f"Hidden unlisted obsolete entries remained in merged checkpoint {dst_d} (st_nlink={st_cur_dir.st_nlink})")
    if sys.platform.startswith("linux") and st_cur_dir.st_nlink > 2 + cur_subdirs:
        raise RuntimeError(f"Hidden unlisted obsolete directory remained in merged checkpoint {dst_d} (st_nlink={st_cur_dir.st_nlink})")

verify_inventory_3way(dst_d)

if observed_dirs != expected_dir_set or observed_sizes != expected_sizes:
    raise RuntimeError(
        f"Persisted merged checkpoint inventory mismatch in {dst_d}: "
        f"dirs={sorted(observed_dirs)}/{sorted(expected_dir_set)}, files={observed_sizes} != {expected_sizes}"
    )
PY
}

wipe_checkpoint_dir_strict() {
    local ckpt_dir="$1" skip_completed_mode="${2:-1}" out_witness="${3:-}"
    python3 -B - "$root/target" "$ckpt_dir" "$skip_completed_mode" "$out_witness" <<'PY'
_OK = object()

def _wipe_main():
    import errno, hashlib, json, os, pathlib, re, shutil, stat, subprocess, sys

    sys.path.insert(0, sys.argv[1])
    from cm_voc.fs_lock import (
        CrossFSLock,
        _highest_valid_epoch_commit,
        reconcile_interrupted_ckpt_tx,
        unlink_fenced_fuse_safe,
        verify_or_wipe_ckpt_backend_emptiness_tx,
    )

    ckpt_d = pathlib.Path(sys.argv[2])
    skip_mode = sys.argv[3]
    witness_s = sys.argv[4].strip()
    ckpt_d.parent.mkdir(parents=True, exist_ok=True)
    if os.path.islink(ckpt_d.parent) or not ckpt_d.parent.is_dir():
        sys.stderr.write(f"ERROR: Invalid checkpoint parent directory: {ckpt_d.parent}\n")
        return 2

    lock_p = ckpt_d.parent / f".{ckpt_d.name}.mve_ckpt_lifecycle.flock"

    def is_provenance_name(name: str) -> bool:
        return name.lstrip(".").startswith("mve_train_provenance")

    def is_managed_artifact(name: str) -> bool:
        if name.startswith(".mve_ckpt_lifecycle.flock"):
            return False
        return (
            name == "latest_checkpointed_iteration.txt"
            or name == "hydra_run"
            or is_provenance_name(name)
            or name.startswith("global_step_")
            or name.startswith("merged_step_")
            or name.startswith(".merged_step_")
        )

    def authoritative_consistent_entries(d: pathlib.Path, require_strict_consensus: bool) -> list[str]:
        ld_set = set(os.listdir(d))
        sd_set: set[str] = set()
        with os.scandir(d) as it:
            for dent in it:
                sd_set.add(dent.name)
        ls_bin = shutil.which("ls") or "/bin/ls"
        ls_raw = subprocess.check_output([ls_bin, "-f", "--", str(d)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
        ls_set = {os.fsdecode(x) for x in ls_raw.splitlines() if x not in (b"", b".", b"..")}
        union_all = ld_set | sd_set | ls_set
        if require_strict_consensus and (ld_set != ls_set or sd_set != ls_set):
            raise RuntimeError(f"Inconsistent/stale directory listing detected on {d}")
        return sorted(union_all)

    with CrossFSLock(lock_p, timeout_sec=240.0) as ckpt_lock:
        ckpt_lock.assert_active()
        reconcile_interrupted_ckpt_tx(ckpt_d, ckpt_lock)
        ckpt_d.mkdir(parents=True, exist_ok=True)
        if os.path.islink(ckpt_d) or not ckpt_d.is_dir():
            sys.stderr.write(f"ERROR: Invalid checkpoint directory: {ckpt_d}\n")
            return 2

        ckpt_real = os.path.realpath(str(ckpt_d))
        ckpt_scope = hashlib.sha256(ckpt_real.encode("utf-8")).hexdigest()[:16]
        parent_witness = ckpt_d.parent / f".{ckpt_d.name}.train_provenance.witness.json"
        witness_candidates = [parent_witness]
        legacy_out_witness = None
        if witness_s:
            w_arg = pathlib.Path(witness_s)
            w_dir = w_arg.parent if w_arg.name.endswith(".json") else w_arg
            scoped_out_witness = w_dir / f".{ckpt_d.name}.{ckpt_scope}.train_provenance.witness.json"
            if scoped_out_witness != parent_witness:
                witness_candidates.append(scoped_out_witness)
            if w_arg.name.endswith(".json") and w_arg not in witness_candidates:
                legacy_out_witness = w_arg

        if skip_mode == "1":
            # 1) Authoritatively verify absence of durable independent witnesses scoped to ckpt_d outside ckpt_d.
            import uuid as _uuid_w

            scoped_w_set = set(witness_candidates)
            probe_w_set = list(dict.fromkeys([*witness_candidates, *([legacy_out_witness] if legacy_out_witness else [])]))
            checked_w_dirs: dict[pathlib.Path, set[str] | None] = {}
            for w_cand in probe_w_set:
                w_par = w_cand.parent
                if w_par not in checked_w_dirs:
                    par_lstat_ok = False
                    try:
                        st_wp = os.lstat(w_par)
                        if not stat.S_ISDIR(st_wp.st_mode):
                            sys.stderr.write(f"ERROR: Refusing checkpoint wipe: non-directory witness parent {w_par}\n")
                            return 2
                        par_lstat_ok = True
                    except FileNotFoundError:
                        par_lstat_ok = False
                    except OSError as exc:
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: witness parent probe failed on {w_par}: {exc}\n")
                        return 2
                    any_dir_chan = False
                    ld_wp: set[str] | None = None
                    sd_wp: set[str] | None = None
                    ls_wp: set[str] | None = None
                    try:
                        ld_wp = set(os.listdir(w_par))
                        any_dir_chan = True
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: witness listdir failed on {w_par}: {exc}\n")
                        return 2
                    try:
                        sd_tmp: set[str] = set()
                        with os.scandir(w_par) as _it_wp:
                            for _dwp in _it_wp:
                                sd_tmp.add(_dwp.name)
                        sd_wp = sd_tmp
                        any_dir_chan = True
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: witness scandir failed on {w_par}: {exc}\n")
                        return 2
                    ls_bin_wp = shutil.which("ls") or "/bin/ls"
                    ls_proc = subprocess.run(
                        [ls_bin_wp, "-f", "--", str(w_par)],
                        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
                        capture_output=True,
                    )
                    if ls_proc.returncode == 0:
                        ls_wp = {os.fsdecode(x) for x in ls_proc.stdout.splitlines() if x not in (b"", b".", b"..")}
                        any_dir_chan = True
                    elif b"No such file" not in ls_proc.stderr and par_lstat_ok:
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: witness ls -f failed on {w_par}\n")
                        return 2
                    if par_lstat_ok or any_dir_chan:
                        if not (par_lstat_ok and ld_wp is not None and sd_wp is not None and ls_wp is not None and ld_wp == ls_wp and sd_wp == ls_wp):
                            sys.stderr.write(f"ERROR: Refusing checkpoint wipe: inconsistent witness parent visibility on {w_par}\n")
                            return 2
                        checked_w_dirs[w_par] = ld_wp
                    else:
                        checked_w_dirs[w_par] = None

                w_par_entries = checked_w_dirs[w_par]
                w_par_exists = w_par_entries is not None

                # Always run generation discovery unconditionally (never gated on w_par lstat, and preserving w_par_entries snapshot!).
                try:
                    w_win = _highest_valid_epoch_commit(
                        w_cand,
                        0,
                        lock=ckpt_lock,
                        propagate_io_errors=True,
                        extra_dir_entries=w_par_entries,
                        probe_open_on_missing=True,
                    )
                except OSError as exc:
                    sys.stderr.write(f"ERROR: Refusing checkpoint wipe: witness generation check failed on {w_cand}: {exc}\n")
                    return 2
                if w_win is not None and w_win[2].get("deleted") is not True:
                    sys.stderr.write(f"ERROR: Refusing checkpoint wipe: committed witness generation exists for {w_cand}\n")
                    return 2

                # Reconcile any interrupted 0-byte/probe-tagged witness absence probe left by a prior fstat/close EIO!
                w_cr_p = w_par / f".{w_cand.name}.mve_wprobe_creating"
                if w_par_exists and w_cand in scoped_w_set and (w_cr_p.name in (w_par_entries or set()) or os.path.lexists(w_cr_p)):
                    try:
                        raw_wcr = w_cr_p.read_bytes()
                        cat_wcr = subprocess.check_output(
                            [shutil.which("cat") or "/bin/cat", "--", str(w_cr_p)],
                            env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
                        )
                        if raw_wcr != cat_wcr:
                            return 2
                        try:
                            cr_meta = json.loads(raw_wcr.decode("utf-8")) if raw_wcr.strip() else None
                        except Exception:
                            cr_meta = None
                        if isinstance(cr_meta, dict) and isinstance(cr_meta.get("probe_id"), str):
                            if os.path.lexists(w_cand):
                                st_wc = os.lstat(w_cand)
                                raw_wc = w_cand.read_bytes()
                                cat_wc = subprocess.check_output(
                                    [shutil.which("cat") or "/bin/cat", "--", str(w_cand)],
                                    env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
                                )
                                is_our_probe = raw_wc == cat_wc and st_wc.st_size == len(raw_wc) and (
                                    len(raw_wc) == 0
                                    or (
                                        raw_wc.startswith(b'{"mve_wprobe":')
                                        and json.loads(raw_wc.decode("utf-8")).get("probe_id") == cr_meta["probe_id"]
                                    )
                                )
                                if is_our_probe:
                                    ckpt_lock.assert_active()
                                    os.unlink(w_cand)
                                    w_cr_p.unlink(missing_ok=True)
                                    w_par_entries.discard(w_cand.name)
                                    w_par_entries.discard(w_cr_p.name)
                            else:
                                ckpt_lock.assert_active()
                                w_cr_p.unlink(missing_ok=True)
                                w_par_entries.discard(w_cr_p.name)
                        else:
                            # Incomplete marker creation interrupted before witness_cand O_EXCL probe was reached!
                            ckpt_lock.assert_active()
                            w_cr_p.unlink(missing_ok=True)
                            w_par_entries.discard(w_cr_p.name)
                    except Exception:
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: unresolved witness probe state on {w_cand}\n")
                        return 2

                if w_par_entries is not None and w_cand.name in w_par_entries:
                    sys.stderr.write(f"ERROR: Refusing checkpoint wipe: witness listed in directory at {w_cand}\n")
                    return 2
                for _wpm in ("lstat", "open", "rename"):
                    try:
                        if _wpm == "lstat":
                            os.lstat(w_cand)
                        elif _wpm == "open":
                            _wfd = os.open(str(w_cand), os.O_RDONLY)
                            os.close(_wfd)
                        else:
                            os.rename(w_cand, w_cand)
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: durable provenance witness exists at {w_cand}\n")
                        return 2
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: witness probe failed on {w_cand}: {exc}\n")
                        return 2
                if w_par_exists and w_cand in scoped_w_set:
                    ckpt_lock.assert_active()
                    wp_id = _uuid_w.uuid4().hex
                    w_cr_bytes = (json.dumps({"mve_wprobe": True, "probe_id": wp_id}) + "\n").encode("utf-8")
                    try:
                        cr_fd = os.open(str(w_cr_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                        with os.fdopen(cr_fd, "wb") as cr_fh:
                            cr_fh.write(w_cr_bytes)
                    except FileExistsError:
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: concurrent witness probe marker at {w_cr_p}\n")
                        return 2
                    except OSError as exc:
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: failed creating witness probe marker {w_cr_p}: {exc}\n")
                        return 2
                    w_created = False
                    w_fd = -1
                    w_ident: tuple[int, int] | None = None
                    try:
                        w_fd = os.open(str(w_cand), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                        w_created = True
                        st_wf = os.fstat(w_fd)
                        w_ident = (st_wf.st_dev, st_wf.st_ino)
                        c_wfd = w_fd
                        w_fd = -1
                        os.close(c_wfd)
                    except FileExistsError:
                        try:
                            w_cr_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: hidden backend witness exists at {w_cand}\n")
                        return 2
                    except OSError as exc:
                        if w_fd >= 0:
                            try:
                                os.close(w_fd)
                            except OSError:
                                pass
                        if w_created and w_ident is not None:
                            try:
                                ckpt_lock.assert_active()
                                cur_ws = os.lstat(w_cand)
                                if stat.S_ISREG(cur_ws.st_mode) and (cur_ws.st_dev, cur_ws.st_ino) == w_ident and cur_ws.st_size == 0:
                                    os.unlink(w_cand)
                                    w_cr_p.unlink(missing_ok=True)
                            except BaseException:
                                pass
                        # Note: if w_created is False after os.open raised non-EEXIST OSError (e.g. lost ACK after backend create!),
                        # retain w_cr_p so next retry under ckpt_lock reconciles any 0-byte stranded probe!
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: witness absence probe failed on {w_cand}: {exc}\n")
                        return 2
                    ckpt_lock.assert_active()
                    try:
                        cur_ws_ok = os.lstat(w_cand)
                        if (
                            not stat.S_ISREG(cur_ws_ok.st_mode)
                            or (cur_ws_ok.st_dev, cur_ws_ok.st_ino) != w_ident
                            or cur_ws_ok.st_size != 0
                        ):
                            try:
                                w_cr_p.unlink(missing_ok=True)
                            except OSError:
                                pass
                            sys.stderr.write(f"ERROR: Refusing checkpoint wipe: witness substituted during absence probe at {w_cand}\n")
                            return 2
                        os.unlink(w_cand)
                        w_cr_p.unlink(missing_ok=True)
                    except OSError as exc:
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: failed cleaning witness probe {w_cand}: {exc}\n")
                        return 2
            # 2) Probe fixed provenance & staged paths directly via lstat.
            for fixed_name in (
                "mve_train_provenance.complete.json",
                ".mve_train_provenance.seal_intent",
                ".mve_train_provenance.staged.json",
                *(f".mve_train_provenance.staged.{i}" for i in range(16)),
            ):
                try:
                    os.lstat(ckpt_d / fixed_name)
                    sys.stderr.write(f"ERROR: Refusing checkpoint wipe: provenance record exists at {ckpt_d / fixed_name}\n")
                    return 2
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    sys.stderr.write(f"ERROR: Refusing checkpoint wipe: probe error on {ckpt_d / fixed_name}: {exc}\n")
                    return 2
            # 3) 3-way directory listing consensus (os.listdir + os.scandir + /bin/ls -f).
            entries = authoritative_consistent_entries(ckpt_d, require_strict_consensus=True)
            if any(is_provenance_name(name) for name in entries):
                sys.stderr.write(f"ERROR: Refusing checkpoint wipe: provenance artifact present in {ckpt_d}\n")
                return 2
            # 4) Authoritative backend O_CREAT|O_EXCL absence proof across fixed intent/final/staged.<0..15> filenames.
            iprobe_cr_p = ckpt_d.parent / f".{ckpt_d.name}.mve_iprobe_creating"
            for probe_rel in (
                "mve_train_provenance.complete.json",
                ".mve_train_provenance.seal_intent",
                ".mve_train_provenance.staged.json",
                *(f".mve_train_provenance.staged.{i}" for i in range(16)),
            ):
                ckpt_lock.assert_active()
                probe_p = ckpt_d / probe_rel
                ip_bytes = (json.dumps({"mve_iprobe": True, "rel": probe_rel, "probe_id": _uuid_w.uuid4().hex}) + "\n").encode("utf-8")
                try:
                    ip_fd = os.open(str(iprobe_cr_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                    with os.fdopen(ip_fd, "wb") as ip_fh:
                        ip_fh.write(ip_bytes)
                except (FileExistsError, OSError) as exc:
                    sys.stderr.write(f"ERROR: Refusing checkpoint wipe: internal probe marker busy/failed at {iprobe_cr_p}: {exc}\n")
                    return 2
                created_probe = False
                pfd = -1
                p_ident: tuple[int, int] | None = None
                try:
                    pfd = os.open(str(probe_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                    created_probe = True
                    st_pf = os.fstat(pfd)
                    p_ident = (st_pf.st_dev, st_pf.st_ino)
                    c_pfd = pfd
                    pfd = -1
                    os.close(c_pfd)
                except FileExistsError:
                    try:
                        iprobe_cr_p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    sys.stderr.write(f"ERROR: Refusing checkpoint wipe: backend provenance file exists at {probe_p}\n")
                    return 2
                except OSError as exc:
                    if pfd >= 0:
                        try:
                            os.close(pfd)
                        except OSError:
                            pass
                    if created_probe and p_ident is not None:
                        try:
                            ckpt_lock.assert_active()
                            cur_ps = os.lstat(probe_p)
                            if stat.S_ISREG(cur_ps.st_mode) and (cur_ps.st_dev, cur_ps.st_ino) == p_ident and cur_ps.st_size == 0:
                                os.unlink(probe_p)
                                iprobe_cr_p.unlink(missing_ok=True)
                        except BaseException:
                            pass
                    # Retain iprobe_cr_p on uncertain os.open/fstat OSError so next retry reconciles any 0-byte created probe!
                    sys.stderr.write(f"ERROR: Refusing checkpoint wipe: backend absence probe failed on {probe_p}: {exc}\n")
                    return 2
                ckpt_lock.assert_active()
                try:
                    cur_ps_ok = os.lstat(probe_p)
                    if (
                        not stat.S_ISREG(cur_ps_ok.st_mode)
                        or (cur_ps_ok.st_dev, cur_ps_ok.st_ino) != p_ident
                        or cur_ps_ok.st_size != 0
                    ):
                        try:
                            iprobe_cr_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                        sys.stderr.write(f"ERROR: Refusing checkpoint wipe: provenance file substituted during absence probe at {probe_p}\n")
                        return 2
                    os.unlink(probe_p)
                    iprobe_cr_p.unlink(missing_ok=True)
                except OSError as exc:
                    sys.stderr.write(f"ERROR: Refusing checkpoint wipe: failed cleaning absence probe {probe_p}: {exc}\n")
                    return 2
            # 5) Post-probe 3-way directory listing consensus.
            entries = authoritative_consistent_entries(ckpt_d, require_strict_consensus=True)
            if any(is_provenance_name(name) for name in entries):
                sys.stderr.write(f"ERROR: Refusing checkpoint wipe: post-probe listing uncovered provenance artifact in {ckpt_d}\n")
                return 2
            # 6) Durable-tx-journaled backend os.rmdir(ckpt_d) emptiness proof & atomic managed wipe (defeats correlated
            #    stale listings hiding arbitrary .staged.<rand> / .staged.999 names AND recovers atomically from any rename/mkdir EIO!).
            if not verify_or_wipe_ckpt_backend_emptiness_tx(ckpt_d, entries, ckpt_lock, wipe_managed_fn=is_managed_artifact):
                sys.stderr.write(f"ERROR: Refusing checkpoint wipe: hidden backend entry detected in {ckpt_d}\n")
                return 2
        else:
            entries = authoritative_consistent_entries(ckpt_d, require_strict_consensus=False)
            for name in entries:
                ckpt_lock.assert_active()
                if is_managed_artifact(name):
                    target = ckpt_d / name
                    if os.path.islink(target) or not os.path.isdir(target):
                        try:
                            os.unlink(target)
                        except FileNotFoundError:
                            pass
                    else:
                        shutil.rmtree(target)

            for w_clean in witness_candidates:
                ckpt_lock.assert_active()
                try:
                    unlink_fenced_fuse_safe(w_clean, fence_fn=ckpt_lock.assert_active, lease_lock=ckpt_lock)
                except FileNotFoundError:
                    pass
                if w_clean.parent.is_dir():
                    side_pat = re.compile(
                        rf"^\.{{1,2}}{re.escape(w_clean.name.lstrip('.'))}\.(?:mve_(?:commit|epoch|aborted)\.\d+\.\d+|mve_pruned_below\.\d+|mve_unversioned_base|mve_unversioned_raw|mve_wprobe_creating)$"
                    )
                    for s_entry in authoritative_consistent_entries(w_clean.parent, require_strict_consensus=False):
                        if side_pat.match(s_entry):
                            ckpt_lock.assert_active()
                            try:
                                os.unlink(w_clean.parent / s_entry)
                            except FileNotFoundError:
                                pass

        remaining = [name for name in authoritative_consistent_entries(ckpt_d, require_strict_consensus=False) if is_managed_artifact(name)]
        if remaining:
            sys.stderr.write(f"ERROR: Stale checkpoint artifacts survived cleanup in {ckpt_d}: {remaining}\n")
            return 2
    return _OK

_wipe_rc = 2
try:
    if _wipe_main() is _OK:
        _wipe_rc = 0
except BaseException as _exc:
    try:
        import sys as _sys
        _sys.stderr.write(f"ERROR: Checkpoint wipe failed closed: {_exc}\n")
    except BaseException:
        pass
    _wipe_rc = 2
raise SystemExit(_wipe_rc)
PY
}

write_training_provenance_record() {
    local arm="$1" seed="$2" steps_req="$3" yaml_file="$4" model_path="$5" dual_req="$6" ckpt_dir="$7" \
        step_list_str="$8" pre_yaml_sha="$9" pre_train_sha="${10}" pre_val_data_sha="${11}" pre_model_real="${12}"
    if ! python3 -B - "$root/target" "$arm" "$seed" "$steps_req" "$save_freq" "$yaml_file" \
        "$model_path" "$base_label" "$MVE_TRAIN_DATA" "$MVE_VALIDATION_DATA" "$dual_req" "$nodes" "$gpus" \
        "$ckpt_dir" "$step_list_str" "$pre_yaml_sha" "$pre_train_sha" "$pre_val_data_sha" "$pre_model_real" "${out:-}" <<'PY'; then
_OK = object()

def _seal_provenance():
    import hashlib, json, math, os, pathlib, re, stat, sys, yaml

    (
        target_dir_s, arm, seed_s, steps_s, save_freq_s, yaml_s,
        model_s, base_label, train_data_s, val_data_s, dual_req, nodes_s, gpus_s,
        ckpt_s, step_list_s, pre_yaml_sha, pre_train_sha, pre_val_data_sha, pre_model_real, out_dir_s,
    ) = sys.argv[1:21]
    sys.path.insert(0, target_dir_s)
    from cm_voc.fs_lock import CrossFSLock, publish_bytes_fuse_safe, reconcile_interrupted_ckpt_tx, unlink_fenced_fuse_safe

    seed = int(seed_s)
    steps = int(steps_s)
    save_freq = int(save_freq_s)
    nodes = int(nodes_s)
    gpus = int(gpus_s)
    exp_world = nodes * gpus
    if exp_world < 1:
        return 2
    step_list = [int(x) for x in step_list_s.split() if x.strip()]
    if not step_list:
        return 2

    yaml_p = pathlib.Path(yaml_s)
    train_p = pathlib.Path(train_data_s)
    val_p = pathlib.Path(val_data_s)
    ckpt_d = pathlib.Path(ckpt_s)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

    cur_yaml_sha = sha(yaml_p)
    cur_train_sha = sha(train_p)
    cur_val_data_sha = sha(val_p)
    cur_model_real = os.path.realpath(model_s)
    if (cur_yaml_sha, cur_train_sha, cur_val_data_sha, cur_model_real) != (
        pre_yaml_sha, pre_train_sha, pre_val_data_sha, pre_model_real
    ):
        sys.stderr.write("ERROR: Training inputs mutated during training; refusing to seal checkpoint provenance\n")
        return 2

    def require_reg_file(p: pathlib.Path) -> os.stat_result:
        st = os.lstat(p)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular non-symlink file: {p}")
        return st

    def require_real_dir(p: pathlib.Path) -> None:
        st = os.lstat(p)
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"Expected non-symlink directory: {p}")

    lock_p = ckpt_d.parent / f".{ckpt_d.name}.mve_ckpt_lifecycle.flock"
    with CrossFSLock(lock_p, timeout_sec=240.0) as ckpt_lock:
        ckpt_lock.assert_active()
        reconcile_interrupted_ckpt_tx(ckpt_d, ckpt_lock)
        require_real_dir(ckpt_d)
        ckpt_real = os.path.realpath(str(ckpt_d))
        ckpt_scope = hashlib.sha256(ckpt_real.encode("utf-8")).hexdigest()[:16]
        run_tag = f"{arm}_seed{seed}"
        require_reg_file(ckpt_d / "latest_checkpointed_iteration.txt")
        latest_raw = (ckpt_d / "latest_checkpointed_iteration.txt").read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"\d+", latest_raw) or int(latest_raw) != steps:
            sys.stderr.write(f"ERROR: latest_checkpointed_iteration.txt={latest_raw!r} != expected steps {steps}\n")
            return 2

        def reject_nonstandard_json_const(tok: str):
            raise ValueError(f"Non-standard JSON constant rejected: {tok}")

        step_manifests: dict[str, dict] = {}
        expected_shard_names = {f"model_world_size_{exp_world}_rank_{r}.pt" for r in range(exp_world)}
        for s in step_list:
            ckpt_lock.assert_active()
            actor_d = ckpt_d / f"global_step_{s}" / "actor"
            require_real_dir(ckpt_d / f"global_step_{s}")
            require_real_dir(actor_d)
            fsdp_p = actor_d / "fsdp_config.json"
            require_reg_file(fsdp_p)
            fsdp_bytes = fsdp_p.read_bytes()
            fsdp_obj = json.loads(fsdp_bytes.decode("utf-8"), parse_constant=reject_nonstandard_json_const)
            if not isinstance(fsdp_obj, dict) or type(fsdp_obj.get("world_size")) is not int or fsdp_obj["world_size"] != exp_world:
                sys.stderr.write(f"ERROR: Invalid fsdp_config.json in {actor_d}: expected world_size={exp_world}\n")
                return 2

            require_real_dir(actor_d / "huggingface")
            hf_p = actor_d / "huggingface" / "config.json"
            require_reg_file(hf_p)
            hf_bytes = hf_p.read_bytes()
            hf_obj = json.loads(hf_bytes.decode("utf-8"), parse_constant=reject_nonstandard_json_const)
            if not isinstance(hf_obj, dict) or not hf_obj:
                sys.stderr.write(f"ERROR: Invalid or empty huggingface/config.json in {actor_d}\n")
                return 2

            entries = os.listdir(actor_d)
            model_pt_entries = {name for name in entries if name.startswith("model_world_size_") and name.endswith(".pt")}
            if model_pt_entries != expected_shard_names:
                sys.stderr.write(f"ERROR: Non-canonical or incomplete FSDP model shards in {actor_d}: {sorted(model_pt_entries)}\n")
                return 2
            rank_sizes: list[int] = []
            for r in range(exp_world):
                sp = actor_d / f"model_world_size_{exp_world}_rank_{r}.pt"
                st = require_reg_file(sp)
                if st.st_size <= 0:
                    sys.stderr.write(f"ERROR: Empty FSDP model shard: {sp}\n")
                    return 2
                rank_sizes.append(int(st.st_size))

            step_manifests[str(s)] = {
                "fsdp_config_sha256": hashlib.sha256(fsdp_bytes).hexdigest(),
                "hf_config_sha256": hashlib.sha256(hf_bytes).hexdigest(),
                "rank_sizes": rank_sizes,
            }

        cfg = yaml.safe_load(yaml_p.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            return 2
        cfg["seed"] = seed
        cfg["steps"] = steps
        if arm in {"H1", "H1_v4", "H1_no_probe", "H1_zero_probe", "B5_LEASH", "B5_LACONIC"}:
            if dual_req == "NONE" or not math.isfinite(float(dual_req)) or float(dual_req) <= 0:
                return 2
            cfg["dual"]["budget"] = float(dual_req)
        else:
            if dual_req != "NONE":
                return 2
        if arm == "B5_LACONIC" and cfg["dual"].get("lambda_max") is None:
            b = float(cfg["dual"]["budget"])
            lmax = float(cfg["max_response_length"])
            cfg["dual"]["lambda_max"] = b / max(1.0, lmax - b)

        model_cfg_p = pathlib.Path(cur_model_real) / "config.json"
        try:
            st_mcfg_w = os.lstat(model_cfg_p)
        except FileNotFoundError:
            model_cfg_sha = None
        else:
            if not stat.S_ISREG(st_mcfg_w.st_mode):
                sys.stderr.write(f"ERROR: Non-regular model config.json: {model_cfg_p}\n")
                return 2
            model_cfg_sha = sha(model_cfg_p)

        payload = {
            "schema_version": 2,
            "arm": arm,
            "seed": seed,
            "steps": steps,
            "save_freq": save_freq,
            "yaml_sha256": cur_yaml_sha,
            "train_data_sha256": cur_train_sha,
            "validation_data_sha256": cur_val_data_sha,
            "model_realpath": cur_model_real,
            "model_config_sha256": model_cfg_sha,
            "base_model": base_label,
            "dual_target": None if dual_req == "NONE" else float(dual_req),
            "nodes": nodes,
            "gpus_per_node": gpus,
            "world_size": exp_world,
            "effective_config": cfg,
            "step_manifests": step_manifests,
        }
        raw_prov = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
        # 1) Create durable backend seal-intent marker (.mve_train_provenance.seal_intent) via O_CREAT|O_EXCL without double-close.
        _intent_p = ckpt_d / ".mve_train_provenance.seal_intent"
        try:
            _ifd = os.open(str(_intent_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                os.write(_ifd, (json.dumps({"arm": arm, "seed": seed, "steps": steps}) + "\n").encode("utf-8"))
                try:
                    os.close(_ifd)
                finally:
                    _ifd = -1
            finally:
                if _ifd >= 0:
                    try:
                        os.close(_ifd)
                    except OSError:
                        pass
        except FileExistsError:
            require_reg_file(_intent_p)

        # 2) Mandatory durable independent witnesses scoped to ckpt_d's realpath identity (zero cross-job epoch conflict!).
        _parent_witness_p = ckpt_d.parent / f".{ckpt_d.name}.train_provenance.witness.json"
        (ckpt_d.parent / f".{_parent_witness_p.name}.mve_wprobe_creating").unlink(missing_ok=True)
        publish_bytes_fuse_safe(_parent_witness_p, raw_prov, fence_fn=ckpt_lock.assert_active, lease_lock=ckpt_lock)
        if out_dir_s.strip():
            _witness_dir = pathlib.Path(out_dir_s.strip())
            require_real_dir(_witness_dir)
            _scoped_witness_p = _witness_dir / f".{run_tag}.{ckpt_scope}.train_provenance.witness.json"
            if _scoped_witness_p != _parent_witness_p:
                (_witness_dir / f".{_scoped_witness_p.name}.mve_wprobe_creating").unlink(missing_ok=True)
                publish_bytes_fuse_safe(_scoped_witness_p, raw_prov, fence_fn=ckpt_lock.assert_active, lease_lock=ckpt_lock)

        # 3) Write single canonical recoverable staged seal (.mve_train_provenance.staged.json) via atomic mkstemp + replace
        #    (no double-dot sidecar proliferation, and strict unchecked unlink error propagation after final seal!).
        import tempfile as _tempfile

        _staged_p = ckpt_d / ".mve_train_provenance.staged.json"
        _sfd, _stmp_s = _tempfile.mkstemp(prefix=".mve_train_provenance.staged.tmp.", dir=str(ckpt_d))
        _stmp_p = pathlib.Path(_stmp_s)
        try:
            with os.fdopen(_sfd, "wb") as _sfh:
                _sfd = -1
                _sfh.write(raw_prov)
            ckpt_lock.assert_active()
            os.replace(_stmp_p, _staged_p)
        except BaseException:
            if _sfd >= 0:
                try:
                    os.close(_sfd)
                except OSError:
                    pass
            try:
                _stmp_p.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        # 4) Atomically publish final mve_train_provenance.complete.json; retain _intent_p and witnesses permanently,
        #    and strictly propagate any OSError when removing _staged_p (universal writer rc=2 error contract!).
        publish_bytes_fuse_safe(
            ckpt_d / "mve_train_provenance.complete.json",
            raw_prov,
            fence_fn=ckpt_lock.assert_active,
            lease_lock=ckpt_lock,
        )
        ckpt_lock.assert_active()
        try:
            os.unlink(_staged_p)
        except FileNotFoundError:
            pass
    return _OK

_w_code = 2
try:
    if _seal_provenance() is _OK:
        _w_code = 0
except BaseException as _exc:
    try:
        import sys as _sys
        _sys.stderr.write(f"ERROR: Failed sealing training provenance: {_exc}\n")
    except BaseException:
        pass
    _w_code = 2
raise SystemExit(_w_code)
PY
        return 2
    fi
}

check_completed_training_checkpoints() {
    # Whitelisted return codes:
    #   0:  Valid sealed schema-v2 provenance + all checkpoints intact (safe to resume directly into merge/eval).
    #   10: Confirmed absent provenance seal (FileNotFoundError on ckpt_dir or mve_train_provenance.complete.json;
    #       safe to wipe unsealed partial directory and start fresh training).
    #   2 (or ANY other non-zero exit status, e.g. 1/3/126/127/137/143):
    #       Hard fail-closed error (provenance seal exists and failed validation, metadata I/O error, missing dependency,
    #       or unexpected signal/OOM); caller MUST abort WITHOUT wiping existing checkpoint population!
    local arm="$1" seed="$2" steps_req="$3" yaml_file="$4" model_path="$5" dual_req="$6" ckpt_dir="$7" step_list_str="$8"
    local run_id="${arm}_seed${seed}"
    local chk_rc=0
    python3 -B - "$root/target" "$out/$run_id.train.log" "$arm" "$seed" "$steps_req" "$save_freq" "$yaml_file" \
        "$model_path" "$base_label" "$MVE_TRAIN_DATA" "$MVE_VALIDATION_DATA" \
        "$dual_req" "$nodes" "$gpus" "$ckpt_dir" "$step_list_str" <<'PY' >/dev/null 2>&1 || chk_rc=$?
_OK = object()
_ABSENT = object()

def _verify_sealed_checkpoints():
    import hashlib, json, math, os, pathlib, re, shutil, stat, subprocess, sys

    (
        target_dir_s, train_log_s, arm, seed_s, steps_s, save_freq_s, yaml_s,
        model_s, base_label, train_data_s, val_data_s,
        dual_req, nodes_s, gpus_s, ckpt_s, step_list_s,
    ) = sys.argv[1:17]

    ckpt_d = pathlib.Path(ckpt_s)

    def _confirm_dir_truly_absent(d_chk: pathlib.Path) -> bool:
        try:
            os.listdir(d_chk)
            return False
        except FileNotFoundError:
            pass
        except OSError:
            return False
        try:
            with os.scandir(d_chk) as _it_abs:
                for _ in _it_abs:
                    break
            return False
        except FileNotFoundError:
            pass
        except OSError:
            return False
        ls_p_abs = subprocess.run(
            [shutil.which("ls") or "/bin/ls", "-f", "--", str(d_chk)],
            env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
            capture_output=True,
        )
        if ls_p_abs.returncode == 0 or b"No such file" not in ls_p_abs.stderr:
            return False
        return True

    try:
        st_par = os.lstat(ckpt_d.parent)
    except FileNotFoundError:
        if not _confirm_dir_truly_absent(ckpt_d.parent):
            return 2
        return _ABSENT
    if not stat.S_ISDIR(st_par.st_mode):
        return 2

    lock_p = ckpt_d.parent / f".{ckpt_d.name}.mve_ckpt_lifecycle.flock"

    def is_provenance_name(name: str) -> bool:
        return name.lstrip(".").startswith("mve_train_provenance")

    def check_directory_consensus_entries(d: pathlib.Path) -> list[str] | None:
        ld_set = set(os.listdir(d))
        sd_set: set[str] = set()
        with os.scandir(d) as it:
            for dent in it:
                sd_set.add(dent.name)
        ls_bin = shutil.which("ls") or "/bin/ls"
        ls_raw = subprocess.check_output([ls_bin, "-f", "--", str(d)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
        ls_set = {os.fsdecode(x) for x in ls_raw.splitlines() if x not in (b"", b".", b"..")}
        union_all = ld_set | sd_set | ls_set
        if any(is_provenance_name(nm) for nm in union_all):
            return None
        if ld_set != ls_set or sd_set != ls_set:
            return None
        return sorted(union_all)

    sys.path.insert(0, target_dir_s)
    from cm_voc.fs_lock import (
        CrossFSLock,
        _highest_valid_epoch_commit,
        has_any_epoch_sidecar_evidence,
        reconcile_interrupted_ckpt_tx,
        verify_or_wipe_ckpt_backend_emptiness_tx,
    )

    with CrossFSLock(lock_p, timeout_sec=240.0) as ckpt_lock:
        ckpt_lock.assert_active()
        # Reconcile any interrupted verification/wipe transaction BEFORE checking os.lstat(ckpt_d)!
        reconcile_interrupted_ckpt_tx(ckpt_d, ckpt_lock)
        try:
            st_ckpt = os.lstat(ckpt_d)
        except FileNotFoundError:
            if ckpt_d.name in set(os.listdir(ckpt_d.parent)) or not _confirm_dir_truly_absent(ckpt_d):
                return 2
            return _ABSENT
        if not stat.S_ISDIR(st_ckpt.st_mode):
            return 2

        ckpt_real = os.path.realpath(str(ckpt_d))
        ckpt_scope = hashlib.sha256(ckpt_real.encode("utf-8")).hexdigest()[:16]
        prov_p = ckpt_d / "mve_train_provenance.complete.json"
        try:
            st_prov = os.lstat(prov_p)
        except FileNotFoundError:
            import uuid as _uuid_wc

            run_tag = f"{arm}_seed{int(seed_s)}"
            out_parent = pathlib.Path(train_log_s).parent
            scoped_witnesses = {
                out_parent / f".{run_tag}.{ckpt_scope}.train_provenance.witness.json",
                ckpt_d.parent / f".{ckpt_d.name}.train_provenance.witness.json",
            }
            checked_w_dirs: dict[pathlib.Path, set[str] | None] = {}
            # 1) Authoritatively verify absence of durable independent witnesses in out_dir and ckpt_d.parent.
            for witness_cand in (
                out_parent / f".{run_tag}.{ckpt_scope}.train_provenance.witness.json",
                out_parent / f".{run_tag}.train_provenance.witness.json",
                out_parent / f".{run_tag}.train_provenance.staged.json",
                ckpt_d.parent / f".{ckpt_d.name}.train_provenance.witness.json",
            ):
                w_par = witness_cand.parent
                if w_par not in checked_w_dirs:
                    par_lstat_ok = False
                    try:
                        st_wp = os.lstat(w_par)
                        if not stat.S_ISDIR(st_wp.st_mode):
                            return 2
                        par_lstat_ok = True
                    except FileNotFoundError:
                        par_lstat_ok = False
                    except OSError:
                        return 2
                    any_dir_chan = False
                    ld_w: set[str] | None = None
                    sd_w: set[str] | None = None
                    ls_w: set[str] | None = None
                    try:
                        ld_w = set(os.listdir(w_par))
                        any_dir_chan = True
                    except FileNotFoundError:
                        pass
                    except OSError:
                        return 2
                    try:
                        sd_tmp: set[str] = set()
                        with os.scandir(w_par) as _it_w:
                            for _dw in _it_w:
                                sd_tmp.add(_dw.name)
                        sd_w = sd_tmp
                        any_dir_chan = True
                    except FileNotFoundError:
                        pass
                    except OSError:
                        return 2
                    ls_bin_w = shutil.which("ls") or "/bin/ls"
                    ls_proc_w = subprocess.run(
                        [ls_bin_w, "-f", "--", str(w_par)],
                        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
                        capture_output=True,
                    )
                    if ls_proc_w.returncode == 0:
                        ls_w = {os.fsdecode(x) for x in ls_proc_w.stdout.splitlines() if x not in (b"", b".", b"..")}
                        any_dir_chan = True
                    elif b"No such file" not in ls_proc_w.stderr and par_lstat_ok:
                        return 2
                    if par_lstat_ok or any_dir_chan:
                        if not (par_lstat_ok and ld_w is not None and sd_w is not None and ls_w is not None and ld_w == ls_w and sd_w == ls_w):
                            return 2
                        checked_w_dirs[w_par] = ld_w
                    else:
                        checked_w_dirs[w_par] = None

                w_par_entries = checked_w_dirs[w_par]
                w_par_exists = w_par_entries is not None

                try:
                    w_win = _highest_valid_epoch_commit(
                        witness_cand,
                        0,
                        lock=ckpt_lock,
                        propagate_io_errors=True,
                        extra_dir_entries=w_par_entries,
                        probe_open_on_missing=True,
                    )
                except OSError:
                    return 2
                if w_win is not None and w_win[2].get("deleted") is not True:
                    return 2

                w_cr_p = w_par / f".{witness_cand.name}.mve_wprobe_creating"
                if w_par_exists and witness_cand in scoped_witnesses and (w_cr_p.name in (w_par_entries or set()) or os.path.lexists(w_cr_p)):
                    try:
                        raw_wcr = w_cr_p.read_bytes()
                        cat_wcr = subprocess.check_output(
                            [shutil.which("cat") or "/bin/cat", "--", str(w_cr_p)],
                            env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
                        )
                        if raw_wcr != cat_wcr:
                            return 2
                        try:
                            cr_meta = json.loads(raw_wcr.decode("utf-8")) if raw_wcr.strip() else None
                        except Exception:
                            cr_meta = None
                        if isinstance(cr_meta, dict) and isinstance(cr_meta.get("probe_id"), str):
                            if os.path.lexists(witness_cand):
                                st_wc = os.lstat(witness_cand)
                                raw_wc = witness_cand.read_bytes()
                                cat_wc = subprocess.check_output(
                                    [shutil.which("cat") or "/bin/cat", "--", str(witness_cand)],
                                    env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
                                )
                                is_our_probe = raw_wc == cat_wc and st_wc.st_size == len(raw_wc) and (
                                    len(raw_wc) == 0
                                    or (
                                        raw_wc.startswith(b'{"mve_wprobe":')
                                        and json.loads(raw_wc.decode("utf-8")).get("probe_id") == cr_meta["probe_id"]
                                    )
                                )
                                if is_our_probe:
                                    ckpt_lock.assert_active()
                                    os.unlink(witness_cand)
                                    w_cr_p.unlink(missing_ok=True)
                                    w_par_entries.discard(witness_cand.name)
                                    w_par_entries.discard(w_cr_p.name)
                            else:
                                ckpt_lock.assert_active()
                                w_cr_p.unlink(missing_ok=True)
                                w_par_entries.discard(w_cr_p.name)
                        else:
                            ckpt_lock.assert_active()
                            w_cr_p.unlink(missing_ok=True)
                            w_par_entries.discard(w_cr_p.name)
                    except Exception:
                        return 2

                if w_par_entries is not None and witness_cand.name in w_par_entries:
                    return 2
                for _wpm in ("lstat", "open", "rename"):
                    try:
                        if _wpm == "lstat":
                            os.lstat(witness_cand)
                        elif _wpm == "open":
                            _wfd = os.open(str(witness_cand), os.O_RDONLY)
                            os.close(_wfd)
                        else:
                            os.rename(witness_cand, witness_cand)
                        return 2
                    except FileNotFoundError:
                        pass
                    except OSError:
                        return 2
                if w_par_exists and witness_cand in scoped_witnesses:
                    ckpt_lock.assert_active()
                    wp_id = _uuid_wc.uuid4().hex
                    w_cr_bytes = (json.dumps({"mve_wprobe": True, "probe_id": wp_id}) + "\n").encode("utf-8")
                    try:
                        cr_fd = os.open(str(w_cr_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                        with os.fdopen(cr_fd, "wb") as cr_fh:
                            cr_fh.write(w_cr_bytes)
                    except (FileExistsError, OSError):
                        return 2
                    w_created = False
                    w_fd = -1
                    w_ident: tuple[int, int] | None = None
                    try:
                        w_fd = os.open(str(witness_cand), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                        w_created = True
                        st_wf = os.fstat(w_fd)
                        w_ident = (st_wf.st_dev, st_wf.st_ino)
                        c_wfd = w_fd
                        w_fd = -1
                        os.close(c_wfd)
                    except FileExistsError:
                        try:
                            w_cr_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                        return 2
                    except OSError:
                        if w_fd >= 0:
                            try:
                                os.close(w_fd)
                            except OSError:
                                pass
                        if w_created and w_ident is not None:
                            try:
                                ckpt_lock.assert_active()
                                cur_ws = os.lstat(witness_cand)
                                if stat.S_ISREG(cur_ws.st_mode) and (cur_ws.st_dev, cur_ws.st_ino) == w_ident and cur_ws.st_size == 0:
                                    os.unlink(witness_cand)
                                    w_cr_p.unlink(missing_ok=True)
                            except BaseException:
                                pass
                        return 2
                    ckpt_lock.assert_active()
                    try:
                        cur_ws_ok = os.lstat(witness_cand)
                        if (
                            not stat.S_ISREG(cur_ws_ok.st_mode)
                            or (cur_ws_ok.st_dev, cur_ws_ok.st_ino) != w_ident
                            or cur_ws_ok.st_size != 0
                        ):
                            try:
                                w_cr_p.unlink(missing_ok=True)
                            except OSError:
                                pass
                            return 2
                        os.unlink(witness_cand)
                        w_cr_p.unlink(missing_ok=True)
                    except OSError:
                        return 2
            # 2) Directly probe deterministic seal_intent and .mve_train_provenance.staged.<0..15> via lstat.
            for probe_name in (
                ".mve_train_provenance.seal_intent",
                ".mve_train_provenance.staged.json",
                *(f".mve_train_provenance.staged.{i}" for i in range(16)),
            ):
                cand_stage = ckpt_d / probe_name
                try:
                    os.lstat(cand_stage)
                    return 2
                except FileNotFoundError:
                    pass
                except OSError:
                    return 2
            # 3) 3-way directory listing consensus (os.listdir + os.scandir + /bin/ls -f).
            try:
                if check_directory_consensus_entries(ckpt_d) is None:
                    return 2
            except Exception:
                return 2
            # 4) Authoritative backend O_CREAT|O_EXCL absence proof across fixed intent/final/staged.<0..15> filenames.
            iprobe_cr_p = ckpt_d.parent / f".{ckpt_d.name}.mve_iprobe_creating"
            for probe_rel in (
                "mve_train_provenance.complete.json",
                ".mve_train_provenance.seal_intent",
                ".mve_train_provenance.staged.json",
                *(f".mve_train_provenance.staged.{i}" for i in range(16)),
            ):
                ckpt_lock.assert_active()
                probe_p = ckpt_d / probe_rel
                ip_bytes = (json.dumps({"mve_iprobe": True, "rel": probe_rel, "probe_id": _uuid_wc.uuid4().hex}) + "\n").encode("utf-8")
                try:
                    ip_fd = os.open(str(iprobe_cr_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                    with os.fdopen(ip_fd, "wb") as ip_fh:
                        ip_fh.write(ip_bytes)
                except (FileExistsError, OSError):
                    return 2
                created_probe = False
                pfd = -1
                p_ident: tuple[int, int] | None = None
                try:
                    pfd = os.open(str(probe_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                    created_probe = True
                    st_pf = os.fstat(pfd)
                    p_ident = (st_pf.st_dev, st_pf.st_ino)
                    c_pfd = pfd
                    pfd = -1
                    os.close(c_pfd)
                except FileExistsError:
                    try:
                        iprobe_cr_p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return 2
                except OSError:
                    if pfd >= 0:
                        try:
                            os.close(pfd)
                        except OSError:
                            pass
                    if created_probe and p_ident is not None:
                        try:
                            ckpt_lock.assert_active()
                            cur_ps = os.lstat(probe_p)
                            if stat.S_ISREG(cur_ps.st_mode) and (cur_ps.st_dev, cur_ps.st_ino) == p_ident and cur_ps.st_size == 0:
                                os.unlink(probe_p)
                                iprobe_cr_p.unlink(missing_ok=True)
                        except BaseException:
                            pass
                    return 2
                ckpt_lock.assert_active()
                try:
                    cur_ps_ok = os.lstat(probe_p)
                    if (
                        not stat.S_ISREG(cur_ps_ok.st_mode)
                        or (cur_ps_ok.st_dev, cur_ps_ok.st_ino) != p_ident
                        or cur_ps_ok.st_size != 0
                    ):
                        try:
                            iprobe_cr_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                        return 2
                    os.unlink(probe_p)
                    iprobe_cr_p.unlink(missing_ok=True)
                except OSError:
                    return 2
            # 5) Post-probe 3-way directory listing consensus.
            try:
                vis_entries = check_directory_consensus_entries(ckpt_d)
            except Exception:
                return 2
            if vis_entries is None:
                return 2
            # 6) Durable-tx-journaled backend os.rmdir(ckpt_d) completeness proof (catches arbitrary .staged.<rand> /
            #    .staged.999 under correlated stale listings AND reconciles atomically across any interrupted rename/mkdir EIO!).
            if not verify_or_wipe_ckpt_backend_emptiness_tx(ckpt_d, vis_entries, ckpt_lock, wipe_managed_fn=None):
                return 2
            return _ABSENT

        if not stat.S_ISREG(st_prov.st_mode):
            return 2

        import yaml

        def require_reg_file(p: pathlib.Path) -> os.stat_result:
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("non-regular file")
            return st

        def require_real_dir(p: pathlib.Path) -> None:
            st = os.lstat(p)
            if not stat.S_ISDIR(st.st_mode):
                raise ValueError("non-real directory")

        def reject_nonstandard_json_const(tok: str):
            raise ValueError(f"Non-standard JSON constant rejected: {tok}")

        seed = int(seed_s)
        steps = int(steps_s)
        save_freq = int(save_freq_s)
        nodes = int(nodes_s)
        gpus = int(gpus_s)
        exp_world = nodes * gpus
        if exp_world < 1:
            return 2
        step_list = [int(x) for x in step_list_s.split() if x.strip()]
        if not step_list:
            return 2

        train_log_p = pathlib.Path(train_log_s)
        if require_reg_file(train_log_p).st_size <= 0:
            return 2

        prov_raw = prov_p.read_bytes()
        if len(prov_raw) != st_prov.st_size:
            return 2
        prov_win = _highest_valid_epoch_commit(prov_p, 0, lock=ckpt_lock, propagate_io_errors=True)
        if prov_win is not None:
            if (
                prov_win[2].get("deleted") is True
                or len(prov_raw) != prov_win[2].get("len")
                or hashlib.sha256(prov_raw).hexdigest() != prov_win[2].get("sha256")
            ):
                return 2
        else:
            if has_any_epoch_sidecar_evidence(prov_p, lock=ckpt_lock, propagate_io_errors=True):
                unv_prov_p = ckpt_d / ".mve_train_provenance.complete.json.mve_unversioned_base"
                unv_matches = False
                if os.path.lexists(unv_prov_p):
                    raw_unv_pv = unv_prov_p.read_bytes()
                    nl_pv = raw_unv_pv.find(b"\n")
                    if nl_pv > 0:
                        u_hdr_pv = json.loads(raw_unv_pv[:nl_pv].decode("utf-8"))
                        u_bod_pv = raw_unv_pv[nl_pv + 1 :]
                        if (
                            isinstance(u_hdr_pv, dict)
                            and u_hdr_pv.get("len") == len(u_bod_pv) == len(prov_raw)
                            and u_bod_pv == prov_raw
                        ):
                            unv_matches = True
                if not unv_matches:
                    return 2

        rec = json.loads(prov_raw.decode("utf-8"), parse_constant=reject_nonstandard_json_const)
        REQUIRED_PROV_KEYS = {
            "schema_version", "arm", "seed", "steps", "save_freq",
            "yaml_sha256", "train_data_sha256", "validation_data_sha256",
            "model_realpath", "model_config_sha256", "base_model",
            "dual_target", "nodes", "gpus_per_node", "world_size",
            "effective_config", "step_manifests",
        }
        if (
            not isinstance(rec, dict)
            or set(rec.keys()) != REQUIRED_PROV_KEYS
            or type(rec.get("schema_version")) is not int
            or rec["schema_version"] != 2
        ):
            return 2

        latest_p = ckpt_d / "latest_checkpointed_iteration.txt"
        require_reg_file(latest_p)
        latest_raw = latest_p.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"\d+", latest_raw) or int(latest_raw) != steps:
            return 2

        yaml_p = pathlib.Path(yaml_s)
        train_p = pathlib.Path(train_data_s)
        val_p = pathlib.Path(val_data_s)
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

        exp_cfg = yaml.safe_load(yaml_p.read_text(encoding="utf-8"))
        if not isinstance(exp_cfg, dict):
            return 2
        exp_cfg["seed"] = seed
        exp_cfg["steps"] = steps
        if arm in {"H1", "H1_v4", "H1_no_probe", "H1_zero_probe", "B5_LEASH", "B5_LACONIC"}:
            if dual_req == "NONE":
                return 2
            exp_cfg["dual"]["budget"] = float(dual_req)
        else:
            if dual_req != "NONE":
                return 2
        if arm == "B5_LACONIC" and exp_cfg["dual"].get("lambda_max") is None:
            b = float(exp_cfg["dual"]["budget"])
            lmax = float(exp_cfg["max_response_length"])
            exp_cfg["dual"]["lambda_max"] = b / max(1.0, lmax - b)
        exp_cfg_json = json.loads(json.dumps(exp_cfg, allow_nan=False), parse_constant=reject_nonstandard_json_const)

        def strict_eq(a, b) -> bool:
            if type(a) is not type(b):
                return False
            if isinstance(a, dict):
                return set(a.keys()) == set(b.keys()) and all(strict_eq(a[k], b[k]) for k in a)
            if isinstance(a, list):
                return len(a) == len(b) and all(strict_eq(x, y) for x, y in zip(a, b))
            if type(a) is bool:
                return a is b
            if type(a) is float:
                return math.isfinite(a) and math.isfinite(b) and a == b
            return a == b

        exp_model_real = os.path.realpath(model_s)
        model_cfg_p = pathlib.Path(exp_model_real) / "config.json"
        try:
            st_mcfg = os.lstat(model_cfg_p)
        except FileNotFoundError:
            exp_model_cfg_sha = None
        else:
            if not stat.S_ISREG(st_mcfg.st_mode):
                return 2
            exp_model_cfg_sha = sha(model_cfg_p)
        exp_dual_val = None if dual_req == "NONE" else json.loads(json.dumps(float(dual_req), allow_nan=False))

        checks = [
            type(rec["arm"]) is str and rec["arm"] == arm,
            type(rec["seed"]) is int and rec["seed"] == seed,
            type(rec["steps"]) is int and rec["steps"] == steps,
            type(rec["save_freq"]) is int and rec["save_freq"] == save_freq,
            rec["yaml_sha256"] == sha(yaml_p),
            rec["train_data_sha256"] == sha(train_p),
            rec["validation_data_sha256"] == sha(val_p),
            rec["model_realpath"] == exp_model_real,
            rec["model_config_sha256"] == exp_model_cfg_sha,
            rec["base_model"] == base_label,
            strict_eq(rec["dual_target"], exp_dual_val),
            type(rec["nodes"]) is int and rec["nodes"] == nodes,
            type(rec["gpus_per_node"]) is int and rec["gpus_per_node"] == gpus,
            type(rec["world_size"]) is int and rec["world_size"] == exp_world,
            strict_eq(rec["effective_config"], exp_cfg_json),
        ]
        if not all(checks):
            return 2

        step_manifests = rec["step_manifests"]
        exp_step_keys = {str(s) for s in step_list}
        if not isinstance(step_manifests, dict) or set(step_manifests.keys()) != exp_step_keys:
            return 2

        expected_shard_names = {f"model_world_size_{exp_world}_rank_{r}.pt" for r in range(exp_world)}
        for s in step_list:
            ckpt_lock.assert_active()
            s_rec = step_manifests.get(str(s))
            if not isinstance(s_rec, dict) or set(s_rec.keys()) != {"fsdp_config_sha256", "hf_config_sha256", "rank_sizes"}:
                return 2
            exp_sizes = s_rec["rank_sizes"]
            if not isinstance(exp_sizes, list) or len(exp_sizes) != exp_world or not all(type(x) is int and x > 0 for x in exp_sizes):
                return 2

            require_real_dir(ckpt_d / f"global_step_{s}")
            actor_d = ckpt_d / f"global_step_{s}" / "actor"
            require_real_dir(actor_d)

            fsdp_p = actor_d / "fsdp_config.json"
            require_reg_file(fsdp_p)
            fsdp_bytes = fsdp_p.read_bytes()
            if hashlib.sha256(fsdp_bytes).hexdigest() != s_rec["fsdp_config_sha256"]:
                return 2
            fsdp_obj = json.loads(fsdp_bytes.decode("utf-8"), parse_constant=reject_nonstandard_json_const)
            if not isinstance(fsdp_obj, dict) or type(fsdp_obj.get("world_size")) is not int or fsdp_obj["world_size"] != exp_world:
                return 2

            require_real_dir(actor_d / "huggingface")
            hf_p = actor_d / "huggingface" / "config.json"
            require_reg_file(hf_p)
            hf_bytes = hf_p.read_bytes()
            if hashlib.sha256(hf_bytes).hexdigest() != s_rec["hf_config_sha256"]:
                return 2
            hf_obj = json.loads(hf_bytes.decode("utf-8"), parse_constant=reject_nonstandard_json_const)
            if not isinstance(hf_obj, dict) or not hf_obj:
                return 2

            entries = os.listdir(actor_d)
            model_pt_entries = {name for name in entries if name.startswith("model_world_size_") and name.endswith(".pt")}
            if model_pt_entries != expected_shard_names:
                return 2
            for r in range(exp_world):
                sp = actor_d / f"model_world_size_{exp_world}_rank_{r}.pt"
                st = require_reg_file(sp)
                if int(st.st_size) != exp_sizes[r]:
                    return 2

        return _OK

_exit_code = 2
try:
    _outcome = _verify_sealed_checkpoints()
    if _outcome is _OK:
        _exit_code = 0
    elif _outcome is _ABSENT:
        _exit_code = 10
    else:
        _exit_code = 2
except BaseException:
    _exit_code = 2
raise SystemExit(_exit_code)
PY
    return "$chk_rc"
}

train_and_select_val_best() {
    local arm="$1" seed="$2"
    shift 2
    local yaml
    yaml="$(arm_yaml "$arm")"
    local yaml_path="$root/target/configs/$yaml"
    local run_id="${arm}_seed${seed}"
    local checkpoint="$ckpt/$run_id"
    local steps
    if [[ -n "${MVE_STEPS_OVERRIDE:-}" ]]; then
        steps="${MVE_STEPS_OVERRIDE}"
    else
        steps="$(python3 -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["steps"])' "$yaml_path")"
    fi
    local dual_req="NONE"
    if [[ "$arm" == "H1" || "$arm" == "H1_v4" || "$arm" == "H1_no_probe" || "$arm" == "H1_zero_probe" || "$arm" == "B5_LEASH" || "$arm" == "B5_LACONIC" ]]; then
        dual_req="$dual_target"
    fi
    if [[ "${MVE_AGGREGATE_ONLY:-0}" == "1" ]]; then
        if ! check_run_completion_record "$arm" "$seed" "$steps" "$yaml_path" "$dual_req"; then
            echo "ERROR: Aggregate-only mode found missing/incomplete/incompatible run ${run_id}" >&2
            return 1
        fi
        local agg_floor
        agg_floor="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["floor_violated"])' "$out/$run_id.val_best.json")"
        if [[ ( "$arm" == "H1" || "$arm" == "H1_v4" ) && "$agg_floor" == "True" ]]; then
            echo "ERROR: Completed $arm seed $seed violated validation safety floor ($run_id.val_best.json)" >&2
            return 3
        fi
        return 0
    fi
    if [[ "${MVE_SKIP_COMPLETED:-1}" == "1" ]] && check_run_completion_record "$arm" "$seed" "$steps" "$yaml_path" "$dual_req"; then
        local prev_floor
        prev_floor="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["floor_violated"])' "$out/$run_id.val_best.json")"
        if [[ ( "$arm" == "H1" || "$arm" == "H1_v4" ) && "$prev_floor" == "True" ]]; then
            echo "ERROR: Cached $arm seed $seed violated validation safety floor ($run_id.val_best.json)" >&2
            return 3
        fi
        echo "[RESUME] Verified completed ${run_id} (steps=${steps}, 39200 rows, matching provenance)"
        return 0
    fi
    rm -f "$out/$run_id.complete.json" "$out/$run_id.val_candidates.json" "$out/$run_id.val_best.json" "$out/${run_id}"_step*.val.json
    local step_list
    step_list="$(python3 -c '
import sys
steps, freq = int(sys.argv[1]), int(sys.argv[2])
vals = set(range(freq, steps + 1, freq))
vals.add(steps)
if steps >= 100:
    vals.add(100)
print(" ".join(str(v) for v in sorted(vals)))
' "$steps" "$save_freq")"
    mkdir -p "$checkpoint"
    local ckpt_resume_rc=10
    if [[ "${MVE_SKIP_COMPLETED:-1}" == "1" ]]; then
        ckpt_resume_rc=0
        check_completed_training_checkpoints "$arm" "$seed" "$steps" "$yaml_path" "$model" "$dual_req" "$checkpoint" "$step_list" || ckpt_resume_rc=$?
        if (( ckpt_resume_rc != 0 && ckpt_resume_rc != 10 )); then
            echo "ERROR: Sealed checkpoint provenance or FSDP shard verification failed (rc=${ckpt_resume_rc}) for ${run_id} in $checkpoint; aborting fail-closed without wiping checkpoints (set MVE_SKIP_COMPLETED=0 to force clean retrain)" >&2
            return 1
        fi
    fi
    if (( ckpt_resume_rc == 0 )); then
        echo "[RESUME-CKPT] Verified sealed completed training checkpoints for ${run_id} (steps=${steps}, world_size=$((nodes * gpus))); proceeding directly to local POSIX merge & validation"
    else
        wipe_checkpoint_dir_strict "$checkpoint" "${MVE_SKIP_COMPLETED:-1}" "$out/.${run_id}.train_provenance.witness.json"
        local pre_inputs_meta pre_yaml_sha pre_train_sha pre_val_data_sha pre_model_real
        pre_inputs_meta="$(python3 -B - "$yaml_path" "$MVE_TRAIN_DATA" "$MVE_VALIDATION_DATA" "$model" <<'PY'
import hashlib, os, pathlib, sys
sha = lambda s: hashlib.sha256(pathlib.Path(s).read_bytes()).hexdigest()
print(f"{sha(sys.argv[1])}\t{sha(sys.argv[2])}\t{sha(sys.argv[3])}\t{os.path.realpath(sys.argv[4])}")
PY
)"
        IFS=$'\t' read -r pre_yaml_sha pre_train_sha pre_val_data_sha pre_model_real <<<"$pre_inputs_meta"
        local step_override_args=()
        if [[ -n "${MVE_STEPS_OVERRIDE:-}" ]]; then
            step_override_args=(--steps "${MVE_STEPS_OVERRIDE}")
        fi
        local tb_base
        tb_base="$(MVE_MERGE_SCRATCH_DIR="" resolve_posix_merge_scratch_base)" || return 1
        reclaim_inter_phase_resources 1
        local tb_local train_rc=0
        tb_local="$(mktemp -d "${tb_base}/mve_tb_${run_id}.XXXXXX")"
        tb_local_active="$tb_local"
        ray_runtime_receipt_active=""
        ray_runtime_token_active=""
        ray_launch_pending=0
        if [[ "$caller_external_ray" == "0" && "$nodes" -eq 1 && "${MVE_DISABLE_RAY_STOP:-0}" != "1" ]]; then
            snapshot_pre_existing_ray_sessions
            ray_runtime_receipt_active="$tb_local/.mve_ray_runtime_started"
            ray_runtime_token_active="$(python3 -B -c 'import uuid; print(uuid.uuid4().hex)')"
            ray_launch_pending=1
        fi
        TENSORBOARD_DIR="$tb_local" \
            MVE_RAY_RUNTIME_RECEIPT="$ray_runtime_receipt_active" \
            MVE_RAY_RUNTIME_TOKEN="$ray_runtime_token_active" \
            MVE_PRE_RAY_INVENTORY_OK="$pre_ray_inventory_ok" \
            python3 "$root/target/run_target_train.py" \
            --config "$yaml_path" --model "$model" \
            --train-data "$MVE_TRAIN_DATA" --validation-data "$MVE_VALIDATION_DATA" \
            --checkpoints "$checkpoint" --seed "$seed" --save-freq "$save_freq" \
            --nodes "$nodes" --gpus-per-node "$gpus" ${step_override_args[@]+"${step_override_args[@]}"} "$@" \
            >"$out/$run_id.train.log" 2>&1 || train_rc=$?
        confirm_owned_ray_runtime_if_started
        ray_launch_pending=0
        ray_runtime_receipt_active=""
        ray_runtime_token_active=""
        rm -f "$tb_local/.mve_ray_runtime_started" 2>/dev/null || true
        if mkdir -p "$out/$run_id.tensorboard" && cp -rf "$tb_local/." "$out/$run_id.tensorboard/"; then
            rm -rf "$tb_local" 2>/dev/null || true
            tb_local_active=""
        elif (( train_rc == 0 )); then
            preserved_tb_dirs+=("$tb_local")
            tb_local_active=""
            reclaim_inter_phase_resources 1
            echo "ERROR: Failed to sync staged TensorBoard logs from $tb_local to $out/$run_id.tensorboard (preserving $tb_local)" >&2
            return 1
        else
            preserved_tb_dirs+=("$tb_local")
            tb_local_active=""
        fi
        reclaim_inter_phase_resources 1
        (( train_rc == 0 )) || return "$train_rc"
        if ! write_training_provenance_record "$arm" "$seed" "$steps" "$yaml_path" "$model" "$dual_req" "$checkpoint" \
            "$step_list" "$pre_yaml_sha" "$pre_train_sha" "$pre_val_data_sha" "$pre_model_real"; then
            echo "ERROR: Post-training FSDP checkpoint completeness/provenance seal failed for ${run_id}" >&2
            return 1
        fi
        if ! check_completed_training_checkpoints "$arm" "$seed" "$steps" "$yaml_path" "$model" "$dual_req" "$checkpoint" "$step_list"; then
            echo "ERROR: Newly written training provenance record failed read-back verification for ${run_id}" >&2
            return 1
        fi
    fi

    # Stage all verl.model_merger outputs on verified non-FUSE local POSIX scratch (never writing .safetensors
    # directly via safetensors_rust onto object-storage FUSE mounts, which raise Errno 95),
    # enforcing strict single-checkpoint deletion between merges so peak scratch usage NEVER exceeds ONE merged model!
    local merge_base merge_root
    merge_base="$(resolve_posix_merge_scratch_base)" || return 1
    merge_root="$(mktemp -d "${merge_base}/mve_merge_${run_id}.XXXXXX")"
    active_merge_dirs+=("$merge_root")

    local cand_json="$out/$run_id.val_candidates.json"
    local cand_local="$merge_root/val_candidates.json"
    printf '[\n' >"$cand_local"
    local first=1
    for s in $step_list; do
        local step_dir="$checkpoint/global_step_${s}/actor"
        if [[ ! -d "$step_dir" ]]; then
            cleanup_one_merge_dir "$merge_root"
            echo "Missing expected checkpoint directory: $step_dir" >&2
            return 1
        fi
        if ! assert_zero_local_merged_steps "$merge_root"; then
            cleanup_one_merge_dir "$merge_root"
            return 1
        fi
        local canonical_merged="$checkpoint/merged_step_${s}"
        local local_merged="$merge_root/merged_step_${s}"
        if ! python3 -m verl.model_merger merge --backend fsdp --local_dir "$step_dir" \
            --target_dir "$local_merged" >"$out/$run_id.step${s}.merge.log" 2>&1; then
            cleanup_one_merge_dir "$merge_root"
            echo "ERROR: verl.model_merger failed for ${run_id} step ${s} (see $out/$run_id.step${s}.merge.log)" >&2
            return 1
        fi
        if ! evaluate_val "$local_merged" "${run_id}_step${s}"; then
            cleanup_one_merge_dir "$merge_root"
            return 1
        fi
        if ! delete_merged_step_strict "$local_merged" "$merge_root"; then
            cleanup_one_merge_dir "$merge_root"
            return 1
        fi
        if [[ "$first" == 0 ]]; then printf ',\n' >>"$cand_local"; fi
        first=0
        python3 - "$canonical_merged" "$s" "$out/${run_id}_step${s}.val.json" >>"$cand_local" <<'PY'
import json, sys
scores = json.loads(open(sys.argv[3]).read())["scores"]
print(json.dumps({"checkpoint": sys.argv[1], "step": int(sys.argv[2]), "scores": scores}), end="")
PY
    done
    printf '\n]\n' >>"$cand_local"
    local cand_meta cand_len cand_sha
    cand_meta="$(python3 -B -c 'import hashlib,pathlib,sys; b=pathlib.Path(sys.argv[1]).read_bytes(); print(f"{len(b)} {hashlib.sha256(b).hexdigest()}")' "$cand_local")"
    read -r cand_len cand_sha <<<"$cand_meta"
    atomic_sync_verified_file "$cand_local" "$cand_json" "$cand_len" "$cand_sha"
    local selector="$root/../shared_infra/select_val_best_ckpt.py"
    [[ -f "$selector" ]] || selector="$root/target/select_val_best_ckpt.py"
    # Snapshot val_floors.json once so selection and completion record bind to the exact same immutable floor bytes!
    local floor_snap best_local best_tmp best_meta best_len best_sha
    floor_snap="$(mktemp "$out/.${run_id}.floors_snap.tmp.XXXXXX")"
    cp "$out/val_floors.json" "$floor_snap"
    best_local="$merge_root/.${run_id}.val_best.local.json"
    best_tmp="$(mktemp "$out/.${run_id}.val_best.json.tmp.XXXXXX")"
    if ! python3 -B "$selector" \
        --candidates-json "$cand_local" --floors-json "$floor_snap" \
        --output "$best_local"; then
        rm -f "$floor_snap" "$best_local" "$best_tmp"
        cleanup_one_merge_dir "$merge_root"
        return 1
    fi
    best_meta="$(python3 -B -c 'import hashlib,pathlib,sys; b=pathlib.Path(sys.argv[1]).read_bytes(); pathlib.Path(sys.argv[2]).write_bytes(b); print(f"{len(b)} {hashlib.sha256(b).hexdigest()}")' "$best_local" "$best_tmp")"
    rm -f "$best_local"
    read -r best_len best_sha <<<"$best_meta"
    atomic_publish_verified_file "$best_tmp" "$out/$run_id.val_best.json" "$best_len" "$best_sha"
    local best_ckpt best_step floor_violated
    best_ckpt="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["checkpoint"])' "$out/$run_id.val_best.json")"
    best_step="$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["selected"]["step"]))' "$out/$run_id.val_best.json")"
    floor_violated="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["floor_violated"])' "$out/$run_id.val_best.json")"
    if [[ ( "$arm" == "H1" || "$arm" == "H1_v4" ) && "$floor_violated" == "True" ]]; then
        rm -f "$floor_snap"
        cleanup_one_merge_dir "$merge_root"
        echo "ERROR: $arm seed $seed violated validation safety floor ($run_id.val_best.json)" >&2
        return 3
    fi
    # Strictly evaluate ONLY the unique val-best c* on sealed eval/ by default (FORMAL_EVAL_AND_CKPT_PROTOCOL.md §2).
    local best_step_dir="$checkpoint/global_step_${best_step}/actor"
    local local_best_merged="$merge_root/merged_step_${best_step}"
    if [[ ! -d "$best_step_dir" ]]; then
        rm -f "$floor_snap"
        cleanup_one_merge_dir "$merge_root"
        echo "ERROR: Missing winning checkpoint directory: $best_step_dir" >&2
        return 1
    fi
    if ! assert_zero_local_merged_steps "$merge_root"; then
        rm -f "$floor_snap"
        cleanup_one_merge_dir "$merge_root"
        return 1
    fi
    if ! python3 -m verl.model_merger merge --backend fsdp --local_dir "$best_step_dir" \
        --target_dir "$local_best_merged" >"$out/$run_id.best_step${best_step}.merge.log" 2>&1; then
        rm -f "$floor_snap"
        cleanup_one_merge_dir "$merge_root"
        echo "ERROR: verl.model_merger failed for winning checkpoint ${run_id} step ${best_step}" >&2
        return 1
    fi
    if ! python3 -B - "$local_best_merged" "$merge_root/.merged_step_${best_step}.mve_producer_inventory.json" <<'PY'; then
import json, os, pathlib, stat, sys
src_p, out_p = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
files, dirs = {}, []
def walk_p(cur: pathlib.Path) -> None:
    rel_c = cur.relative_to(src_p)
    if str(rel_c) != ".":
        dirs.append(str(rel_c))
    for nm in sorted(os.listdir(cur)):
        p = cur / nm
        st = os.lstat(p)
        if stat.S_ISDIR(st.st_mode):
            walk_p(p)
        elif stat.S_ISREG(st.st_mode):
            rel_f = str((rel_c / nm) if str(rel_c) != "." else pathlib.Path(nm))
            files[rel_f] = int(st.st_size)
        else:
            raise RuntimeError(f"Non-regular file in merged output: {p}")
walk_p(src_p)
out_p.write_text(json.dumps({"files": files, "dirs": sorted(dirs)}, sort_keys=True) + "\n", encoding="utf-8")
PY
        rm -f "$floor_snap"
        cleanup_one_merge_dir "$merge_root"
        echo "ERROR: Failed to record producer inventory for winning merged checkpoint ${run_id} step ${best_step}" >&2
        return 1
    fi
    rm -f "$out/$run_id.jsonl" "$out/$run_id.metrics.json"
    if ! evaluate_sealed "$local_best_merged" "$base_label" "$run_id"; then
        rm -f "$floor_snap"
        cleanup_one_merge_dir "$merge_root"
        return 1
    fi
    if ! verify_sealed_trace_file "$out/$run_id.jsonl"; then
        rm -f "$floor_snap"
        cleanup_one_merge_dir "$merge_root"
        return 1
    fi
    if [[ "${MVE_CLEAN_INTERMEDIATE_CKPTS:-0}" != "1" ]]; then
        if ! persist_merged_checkpoint_clean "$local_best_merged" "$best_ckpt"; then
            rm -f "$floor_snap"
            preserve_merge_dir_on_failure "$merge_root"
            echo "ERROR: Failed to persist winning merged checkpoint cleanly to $best_ckpt (preserving recoverable merged checkpoint at $local_best_merged)" >&2
            return 1
        fi
    fi
    local step100_done=0
    if [[ "${MVE_ENABLE_SEALED_STEP100_GATE:-0}" == "1" && ( "$arm" == "H1" || "$arm" == "H1_v4" || "$arm" == "B0" ) && "$steps" -ge 100 ]]; then
        local local_s100_merged="$merge_root/merged_step_100"
        if [[ "$best_step" != "100" ]]; then
            if ! delete_merged_step_strict "$local_best_merged" "$merge_root"; then
                rm -f "$floor_snap"
                cleanup_one_merge_dir "$merge_root"
                return 1
            fi
            if [[ ! -d "$checkpoint/global_step_100/actor" ]]; then
                rm -f "$floor_snap"
                cleanup_one_merge_dir "$merge_root"
                echo "ERROR: Missing mandatory step-100 checkpoint for collapse gate: $checkpoint/global_step_100/actor" >&2
                return 1
            fi
            if ! python3 -m verl.model_merger merge --backend fsdp --local_dir "$checkpoint/global_step_100/actor" \
                --target_dir "$local_s100_merged" >"$out/$run_id.gate_step100.merge.log" 2>&1; then
                rm -f "$floor_snap"
                cleanup_one_merge_dir "$merge_root"
                echo "ERROR: verl.model_merger failed for mandatory step-100 checkpoint on ${run_id}" >&2
                return 1
            fi
        fi
        rm -f "$out/${run_id}_step100.jsonl" "$out/${run_id}_step100.metrics.json"
        if ! evaluate_sealed "$local_s100_merged" "$base_label" "${run_id}_step100"; then
            rm -f "$floor_snap"
            cleanup_one_merge_dir "$merge_root"
            return 1
        fi
        if ! verify_sealed_trace_file "$out/${run_id}_step100.jsonl"; then
            rm -f "$floor_snap"
            cleanup_one_merge_dir "$merge_root"
            return 1
        fi
        if ! delete_merged_step_strict "$local_s100_merged" "$merge_root"; then
            rm -f "$floor_snap"
            cleanup_one_merge_dir "$merge_root"
            return 1
        fi
        step100_done=1
    else
        if ! delete_merged_step_strict "$local_best_merged" "$merge_root"; then
            rm -f "$floor_snap"
            cleanup_one_merge_dir "$merge_root"
            return 1
        fi
    fi
    if ! delete_merge_root_strict "$merge_root"; then
        rm -f "$floor_snap"
        return 1
    fi
    write_run_completion_record "$arm" "$seed" "$steps" "$yaml_path" "$dual_req" "$floor_violated" "$step100_done" "$floor_snap"
    rm -f "$floor_snap"
    if [[ "${MVE_CLEAN_INTERMEDIATE_CKPTS:-0}" == "1" ]]; then
        rm -rf "$checkpoint"/global_step_* 2>/dev/null || true
        for mdir in "$checkpoint"/merged_step_*; do
            [[ -d "$mdir" ]] || continue
            if [[ "$mdir" != "$best_ckpt" ]]; then
                rm -rf "$mdir" 2>/dev/null || true
            fi
        done
    fi
    reclaim_inter_phase_resources 1
}

publish_verified_cohort_mirror() {
    local dst="$1" include_traces="$2" allow_reports="${3:-1}"
    mkdir -p "$dst" 2>/dev/null || return 0
    [[ -w "$dst" ]] || return 0
    if [[ ! "$out" -ef "$dst" ]]; then
        local stats_rel="" purge_stats_rel=""
        if [[ "${shard_mode:-worker}" == "full" ]]; then
            if [[ "$allow_reports" == "1" && "${stats_computed:-0}" == "1" && -n "${stats_out:-}" && -f "${stats_out}" && "$(dirname "$stats_out")" -ef "$out" ]]; then
                local pub_base
                pub_base="$(basename "$stats_out")"
                if python3 -B - "$pub_base" "$is_complete_formal_arms" "$arms_hash" <<'PY' >/dev/null 2>&1; then
import re, sys
b, full_arms, a_hash = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
pat = (
    r"multiseed_significance(?:_(?!subset_)[A-Za-z0-9_.-]+)?\.json"
    if full_arms
    else rf"multiseed_significance_subset_{re.escape(a_hash)}(?:_[A-Za-z0-9_.-]+)?\.json"
)
raise SystemExit(0 if re.fullmatch(pat, b) else 1)
PY
                    stats_rel="$pub_base"
                fi
            fi
            local cand_stats="${stats_out:-${MVE_STATS_OUTPUT:-}}"
            if [[ -n "$cand_stats" && -d "$(dirname "$cand_stats")" && "$(dirname "$cand_stats")" -ef "$out" ]]; then
                local cand_base
                cand_base="$(basename "$cand_stats")"
                if python3 -B - "$cand_base" "$is_complete_formal_arms" "$arms_hash" <<'PY' >/dev/null 2>&1; then
import re, sys
b, full_arms, a_hash = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
pat = (
    r"multiseed_significance(?:_(?!subset_)[A-Za-z0-9_.-]+)?\.json"
    if full_arms
    else rf"multiseed_significance_subset_{re.escape(a_hash)}(?:_[A-Za-z0-9_.-]+)?\.json"
)
raise SystemExit(0 if re.fullmatch(pat, b) else 1)
PY
                    purge_stats_rel="$cand_base"
                fi
            fi
        fi
        local run_specs=()
        for s_id in $seeds; do
            for a_id in $arms; do
                local m_yaml="$root/target/configs/$(arm_yaml "$a_id")"
                local m_steps="${MVE_STEPS_OVERRIDE:-$(python3 -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["steps"])' "$m_yaml")}"
                local m_dual="NONE"
                if [[ "$a_id" == "H1" || "$a_id" == "H1_v4" || "$a_id" == "H1_no_probe" || "$a_id" == "H1_zero_probe" || "$a_id" == "B5_LEASH" || "$a_id" == "B5_LACONIC" ]]; then
                    m_dual="${dual_target:-}"
                fi
                local m_s100_req=0
                if [[ "${MVE_ENABLE_SEALED_STEP100_GATE:-0}" == "1" && ( "$a_id" == "H1" || "$a_id" == "H1_v4" || "$a_id" == "B0" ) && "$m_steps" -ge 100 ]]; then
                    m_s100_req=1
                fi
                run_specs+=("${a_id}|${s_id}|${m_steps}|${m_yaml}|${m_dual}|${m_s100_req}")
            done
        done
        local gen_cmp_joined=""
        if (( ${#generated_cmp_reports[@]} > 0 )); then
            gen_cmp_joined="$(printf '%s\n' "${generated_cmp_reports[@]}")"
        fi
        MVE_GENERATED_CMP_REPORTS="$gen_cmp_joined" python3 -B - "$out" "$dst" "${shard_mode:-worker}" "$include_traces" "$allow_reports" "$report_suffix" "$stats_rel" "$purge_stats_rel" \
            "$MVE_COMPANY" "$MVE_POOL" "$base_label" "$MVE_VAL_SHA" "$save_freq" "$MVE_FLOOR_TOL" \
            "$root/eval/data/frozen_6tier_bench.jsonl" "$root/target" \
            "$seeds" "$arms" "${run_specs[@]+"${run_specs[@]}"}" <<'PY'
import errno, hashlib, json, math, os, pathlib, re, sys, tempfile, time

(
    out_s, dst_s, shard_mode, include_traces_s, allow_reports_s, rep_sfx, stats_rel, purge_stats_rel,
    comp, pool, base_label, val_sha_s, save_freq_s, floor_tol_s,
    frozen_s, target_dir, seeds_s, arms_s,
) = sys.argv[1:19]
run_specs_raw = sys.argv[19:]
generated_cmp_set = {line.strip() for line in os.environ.get("MVE_GENERATED_CMP_REPORTS", "").splitlines() if line.strip()}
out_d = pathlib.Path(out_s)
dst_d = pathlib.Path(dst_s)
is_full_mode = (shard_mode == "full")
include_traces = (include_traces_s == "1")
allow_reports = (allow_reports_s == "1")
save_freq = int(save_freq_s)
floor_tol = float(floor_tol_s)
seeds = seeds_s.split()
arms = arms_s.split()

sys.path.insert(0, target_dir)
from cm_voc.fs_lock import CrossFSLock, publish_bytes_fuse_safe, stream_sha256_and_size, unlink_fenced_fuse_safe
from select_val_best_ckpt import select_constrained_val_best

exp_val_sha = pathlib.Path(val_sha_s).read_text(encoding="utf-8").split()[0]
budgets = (0, 256, 512, 1024, 2048, 4096, 8192)
roster = [json.loads(line) for line in pathlib.Path(frozen_s).read_text(encoding="utf-8").splitlines() if line.strip()]
roster_by_id = {row["id"]: row for row in roster}
expected_trace_keys = {(row["id"], trial, b) for row in roster for trial in range(int(row["samples"])) for b in budgets}

def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def sha_file(p: pathlib.Path) -> str:
    return stream_sha256_and_size(p)[1]

def _strict_eq(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_strict_eq(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_strict_eq(x, y) for x, y in zip(a, b))
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a is b
    if type(a) is int and type(b) is int:
        return a == b
    if type(a) in (int, float) and type(b) in (int, float):
        return type(a) is type(b) and a == b
    return type(a) is type(b) and a == b

def verify_trace_bytes(raw: bytes) -> bool:
    try:
        text = raw.decode("utf-8")
    except Exception:
        return False
    seen = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            return False
        if not isinstance(r, dict):
            return False
        if (r.get("cohort"), r.get("pool"), r.get("base_model")) != (comp, pool, base_label):
            return False
        b_val, t_tok, tr_val = r.get("budget"), r.get("thinking_tokens"), r.get("trial")
        if type(b_val) is not int or type(t_tok) is not int or not (0 <= t_tok <= b_val) or type(tr_val) is not int:
            return False
        key = (r.get("prompt_id"), tr_val, b_val)
        if key not in expected_trace_keys or key in seen or type(r.get("correct")) is not bool:
            return False
        item = roster_by_id[r["prompt_id"]]
        if (
            type(r.get("tier")) is not int
            or r.get("tier") != item["tier"]
            or r.get("difficulty") != item["difficulty"]
            or r.get("source") != item["source"]
        ):
            return False
        seen.add(key)
    return seen == expected_trace_keys

def publish_bytes(rel: str, data: bytes) -> None:
    mirror_lock.assert_active()
    dst_p = dst_d / rel
    publish_bytes_fuse_safe(dst_p, data, fence_fn=mirror_lock.assert_active, lease_lock=mirror_lock)

# Acquire cross-FS lock FIRST before reading any source file (kernel flock on POSIX, /tmp flock + FUSE lease on ossfs Errno 95).
with CrossFSLock(dst_d / ".mirror_publish.flock", timeout_sec=240.0) as mirror_lock:
    # Single-read in-memory snapshot cache: every source file in out_d is read AT MOST ONCE under the lock,
    # validated strictly on those in-memory bytes, and published directly from those exact bytes (0% TOCTOU / ABA)!
    mem_cache: dict[str, bytes | None] = {}

    def read_once(rel: str) -> bytes | None:
        if rel not in mem_cache:
            fp = out_d / rel
            mem_cache[rel] = fp.read_bytes() if fp.is_file() else None
        return mem_cache[rel]

    def publish_cached(rel: str, exp_sha: str) -> None:
        raw = mem_cache[rel]
        if raw is None or sha_bytes(raw) != exp_sha:
            raise RuntimeError(f"In-memory digest invariant failed on {rel}")
        publish_bytes(rel, raw)
        if not (dst_d / rel).is_file() or sha_file(dst_d / rel) != exp_sha:
            raise RuntimeError(f"Mirrored destination digest mismatch on {rel}")

    def dir_has_entry_any_channel(dir_p: pathlib.Path, entry_name: str) -> bool:
        import shutil as _sh_any, subprocess as _sp_any
        ls_b = _sh_any.which("ls") or "/bin/ls"
        nms = set(os.listdir(dir_p))
        with os.scandir(dir_p) as _it_a:
            for _da in _it_a:
                nms.add(_da.name)
        ls_o = _sp_any.check_output([ls_b, "-f", "--", str(dir_p)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
        nms.update(os.fsdecode(x) for x in ls_o.splitlines() if x not in (b"", b".", b".."))
        if entry_name in nms:
            return True
        ep_a = dir_p / entry_name
        for _pma in ("lstat", "open", "rename"):
            try:
                if _pma == "lstat":
                    os.lstat(ep_a)
                elif _pma == "open":
                    _fda = os.open(str(ep_a), os.O_RDONLY)
                    os.close(_fda)
                else:
                    os.rename(ep_a, ep_a)
                return True
            except FileNotFoundError:
                pass
        return False

    # Validate Phase-0 generation bundle strictly from single-read in-memory bytes.
    phase0_ok = False
    gen_bytes = read_once("phase0_bundle.complete.json")
    src_gen: dict = {}
    fmap: dict[str, str] = {}
    exp_floors_bytes = b""
    exp_floors_sha = ""
    cur_floors: dict[str, float] = {}
    if gen_bytes:
        try:
            src_gen = json.loads(gen_bytes.decode("utf-8"))
            req_p0 = {"Phase-0.jsonl", "Phase-0.metrics.json", "B1.jsonl", "base_model.val.json", "base-dev-calibration.metrics.json"}
            allowed_p0 = req_p0 | {"B1.metrics.json"}
            fmap_cand = src_gen.get("files_sha256")
            b1_m_flag = src_gen.get("b1_metrics_present")
            if (
                isinstance(src_gen, dict)
                and src_gen.get("cohort") == comp
                and src_gen.get("pool") == pool
                and src_gen.get("base_model") == base_label
                and src_gen.get("val_sha256") == exp_val_sha
                and isinstance(fmap_cand, dict)
                and req_p0.issubset(fmap_cand.keys())
                and set(fmap_cand.keys()).issubset(allowed_p0)
                and type(b1_m_flag) is bool
                and b1_m_flag == ("B1.metrics.json" in fmap_cand)
                and (b1_m_flag or not dir_has_entry_any_channel(out_d, "B1.metrics.json"))
            ):
                all_match = True
                for fn, exp_d in fmap_cand.items():
                    fb = read_once(fn)
                    if fb is None or type(exp_d) is not str or sha_bytes(fb) != exp_d:
                        all_match = False
                        break
                if all_match:
                    p0_m = json.loads(mem_cache["Phase-0.metrics.json"].decode("utf-8"))
                    val_m = json.loads(mem_cache["base_model.val.json"].decode("utf-8"))
                    dev_m = json.loads(mem_cache["base-dev-calibration.metrics.json"].decode("utf-8"))
                    b1_m_ok = (not b1_m_flag) or isinstance(json.loads(mem_cache["B1.metrics.json"].decode("utf-8")), dict)
                    scores = val_m.get("scores") if isinstance(val_m, dict) else None
                    bt = dev_m.get("budget_target_tokens") if isinstance(dev_m, dict) else None
                    if (
                        isinstance(p0_m, dict)
                        and b1_m_ok
                        and type(p0_m.get("kill_triggered")) is bool
                        and type(src_gen.get("kill_triggered")) is bool
                        and src_gen["kill_triggered"] is p0_m["kill_triggered"]
                        and isinstance(val_m, dict)
                        and val_m.get("val_sha256") == exp_val_sha
                        and isinstance(scores, dict)
                        and all(k in scores and math.isfinite(float(scores[k])) for k in ("V1_easy_efficiency", "V2_med_hard_solvable", "V3_hard_and_unsolvable"))
                        and isinstance(dev_m, dict)
                        and dev_m.get("dev_rows") == 256
                        and type(bt) in (int, float) and math.isfinite(bt) and bt > 0
                        and type(src_gen.get("budget_target_tokens")) in (int, float)
                        and math.isclose(float(src_gen["budget_target_tokens"]), float(bt), rel_tol=0.0, abs_tol=1e-12)
                        and verify_trace_bytes(mem_cache["Phase-0.jsonl"])
                        and verify_trace_bytes(mem_cache["B1.jsonl"])
                    ):
                        exp_floors_dict = {k: scores[k] - floor_tol for k in scores}
                        exp_floors_bytes = (json.dumps(exp_floors_dict, indent=2) + "\n").encode("utf-8")
                        exp_floors_sha = sha_bytes(exp_floors_bytes)
                        floors_b = read_once("val_floors.json")
                        if floors_b is not None and sha_bytes(floors_b) == exp_floors_sha:
                            fmap = fmap_cand
                            cur_floors = json.loads(floors_b.decode("utf-8"))
                            phase0_ok = True
        except Exception:
            phase0_ok = False

    # Validate each candidate run strictly from single-read in-memory bytes.
    verified_runs: dict[str, dict] = {}
    if phase0_ok:
        for spec_line in run_specs_raw:
            a_id, s_id, steps_s, yaml_s, dual_s, s100_req_s = spec_line.split("|", 5)
            if dual_s == "":
                continue
            run_id = f"{a_id}_seed{s_id}"
            comp_rel = f"{run_id}.complete.json"
            vb_rel = f"{run_id}.val_best.json"
            jl_rel = f"{run_id}.jsonl"
            met_rel = f"{run_id}.metrics.json"
            comp_b = read_once(comp_rel)
            vb_b = read_once(vb_rel)
            jl_b = read_once(jl_rel)
            met_b = read_once(met_rel)
            if not (comp_b and vb_b and jl_b and met_b):
                continue
            try:
                rec = json.loads(comp_b.decode("utf-8"))
                vb = json.loads(vb_b.decode("utf-8"))
                met_obj = json.loads(met_b.decode("utf-8"))
                if not (isinstance(rec, dict) and isinstance(vb, dict) and isinstance(met_obj, dict)):
                    continue
                vb_floors = vb.get("floors") or {}
                if set(vb_floors.keys()) != set(cur_floors.keys()) or not cur_floors:
                    continue
                if not all(math.isclose(float(vb_floors[k]), float(v), rel_tol=0.0, abs_tol=1e-12) for k, v in cur_floors.items()):
                    continue
                cands_raw = vb.get("all_candidates")
                if not isinstance(cands_raw, list) or not cands_raw:
                    continue
                if not all(isinstance(c, dict) and type(c.get("checkpoint")) is str and type(c.get("step")) is int and isinstance(c.get("scores"), dict) for c in cands_raw):
                    continue
                recomputed = json.loads(json.dumps(select_constrained_val_best(
                    [{"checkpoint": c["checkpoint"], "step": c["step"], "scores": c["scores"]} for c in cands_raw],
                    cur_floors,
                )))
                if not _strict_eq(vb, recomputed):
                    continue
                if type(rec.get("floor_violated")) is not bool or rec["floor_violated"] is not vb["floor_violated"]:
                    continue
                yaml_sha = sha_file(pathlib.Path(yaml_s))
                vb_sha = sha_bytes(vb_b)
                jl_sha = sha_bytes(jl_b)
                met_sha = sha_bytes(met_b)
                if not (
                    type(rec.get("arm")) is str and rec["arm"] == a_id
                    and type(rec.get("seed")) is int and rec["seed"] == int(s_id)
                    and type(rec.get("steps")) is int and rec["steps"] == int(steps_s)
                    and type(rec.get("save_freq")) is int and rec["save_freq"] == save_freq
                    and rec.get("yaml_sha256") == yaml_sha
                    and rec.get("cohort") == comp
                    and rec.get("pool") == pool
                    and rec.get("base_model") == base_label
                    and rec.get("val_sha256") == exp_val_sha
                    and rec.get("val_floors_sha256") == exp_floors_sha
                    and rec.get("val_best_sha256") == vb_sha
                    and rec.get("jsonl_sha256") == jl_sha
                    and rec.get("metrics_sha256") == met_sha
                    and type(rec.get("step100_sealed_present")) is bool
                    and "step100_jsonl_sha256" in rec
                    and "step100_metrics_sha256" in rec
                ):
                    continue
                if dual_s != "NONE":
                    if rec.get("dual_target") is None or not math.isclose(float(rec["dual_target"]), float(dual_s), rel_tol=1e-9, abs_tol=1e-9):
                        continue
                else:
                    if rec.get("dual_target") is not None:
                        continue
                if s100_req_s == "1" and rec["step100_sealed_present"] is not True:
                    continue
                if not verify_trace_bytes(jl_b):
                    continue
                s100_j_rel = f"{run_id}_step100.jsonl"
                s100_m_rel = f"{run_id}_step100.metrics.json"
                if rec["step100_sealed_present"] is True:
                    j_sha = rec["step100_jsonl_sha256"]
                    m_sha = rec["step100_metrics_sha256"]
                    if type(j_sha) is not str or len(j_sha) != 64 or type(m_sha) is not str or len(m_sha) != 64:
                        continue
                    s100_jb = read_once(s100_j_rel)
                    s100_mb = read_once(s100_m_rel)
                    if s100_jb is None or s100_mb is None or sha_bytes(s100_jb) != j_sha or sha_bytes(s100_mb) != m_sha:
                        continue
                    s100_m_obj = json.loads(s100_mb.decode("utf-8"))
                    if not isinstance(s100_m_obj, dict) or not verify_trace_bytes(s100_jb):
                        continue
                else:
                    if rec["step100_jsonl_sha256"] is not None or rec["step100_metrics_sha256"] is not None:
                        continue
                verified_runs[run_id] = rec
            except Exception:
                continue

    # 0. Purge pre-existing destination comparison reports owned by active candidate arms in this invocation
    #    that were NOT freshly generated in the current invocation (prevents stale republication on early exit).
    active_cand_arms = [c for c in ("H1", "H1_v4") if c in arms]
    stats_pat = (
        rf"multiseed_significance_subset_{re.escape(rep_sfx[len('_subset_'):])}(?:_[A-Za-z0-9_.-]+)?\.json"
        if rep_sfx.startswith("_subset_")
        else r"multiseed_significance(?:_(?!subset_)[A-Za-z0-9_.-]+)?\.json"
    )
    safe_stats_rel = stats_rel if (stats_rel and re.fullmatch(stats_pat, stats_rel)) else ""
    safe_purge_stats_rel = purge_stats_rel if (purge_stats_rel and re.fullmatch(stats_pat, purge_stats_rel)) else ""
    if is_full_mode and phase0_ok:
        for s_id in seeds:
            for cand_id in active_cand_arms:
                for a_id in [*arms, "B1"]:
                    rel_r = f"{cand_id}_vs_{a_id}_seed{s_id}{rep_sfx}.json"
                    if not allow_reports or rel_r not in generated_cmp_set:
                        stale_r = dst_d / rel_r
                        if os.path.lexists(stale_r):
                            unlink_fenced_fuse_safe(stale_r, fence_fn=mirror_lock.assert_active, lease_lock=mirror_lock)
        if not allow_reports or not safe_stats_rel:
            for stale_st_name in ({f"multiseed_significance{rep_sfx}.json"} | ({safe_purge_stats_rel} if safe_purge_stats_rel else set())):
                stale_st_p = dst_d / stale_st_name
                if os.path.lexists(stale_st_p):
                    unlink_fenced_fuse_safe(stale_st_p, fence_fn=mirror_lock.assert_active, lease_lock=mirror_lock)

    # 1. Publish verified per-run outputs directly from single-read mem_cache, rechecking ALL destination digests before complete.json!
    for run_id, comp_rec in verified_runs.items():
        comp_rel = f"{run_id}.complete.json"
        comp_bytes = mem_cache[comp_rel]
        comp_sha = sha_bytes(comp_bytes)
        dst_comp_p = dst_d / comp_rel
        if os.path.lexists(dst_comp_p):
            if not dst_comp_p.is_file() or sha_file(dst_comp_p) != comp_sha:
                unlink_fenced_fuse_safe(dst_comp_p, fence_fn=mirror_lock.assert_active, lease_lock=mirror_lock)
        vb_rel, met_rel, jl_rel = f"{run_id}.val_best.json", f"{run_id}.metrics.json", f"{run_id}.jsonl"
        publish_cached(vb_rel, comp_rec["val_best_sha256"])
        publish_cached(met_rel, comp_rec["metrics_sha256"])
        if include_traces:
            publish_cached(jl_rel, comp_rec["jsonl_sha256"])
            if comp_rec["step100_sealed_present"] is True:
                publish_cached(f"{run_id}_step100.jsonl", comp_rec["step100_jsonl_sha256"])
                publish_cached(f"{run_id}_step100.metrics.json", comp_rec["step100_metrics_sha256"])
        if sha_file(dst_d / vb_rel) != comp_rec["val_best_sha256"] or sha_file(dst_d / met_rel) != comp_rec["metrics_sha256"]:
            raise RuntimeError(f"Mirrored destination digest mismatch for {run_id}")
        if include_traces:
            if sha_file(dst_d / jl_rel) != comp_rec["jsonl_sha256"]:
                raise RuntimeError(f"Mirrored trace digest mismatch for {run_id}")
            if comp_rec["step100_sealed_present"] is True:
                if (
                    sha_file(dst_d / f"{run_id}_step100.jsonl") != comp_rec["step100_jsonl_sha256"]
                    or sha_file(dst_d / f"{run_id}_step100.metrics.json") != comp_rec["step100_metrics_sha256"]
                ):
                    raise RuntimeError(f"Mirrored step100 destination digest mismatch for {run_id}")
        publish_bytes(comp_rel, comp_bytes)
        if not dst_comp_p.is_file() or sha_file(dst_comp_p) != comp_sha:
            raise RuntimeError(f"Mirrored completion record digest mismatch for {run_id}")

    # 2. Full-mode Phase-0 & comparison/significance outputs: ONLY publish comparison/significance reports whose
    #    constituent runs passed in-memory verification above, recheck all destination digests, and publish phase0_bundle.complete.json LAST!
    if is_full_mode and phase0_ok:
        import shutil as _shutil_m, subprocess as _subprocess_m

        def has_dst_entry_any_channel(entry_name: str) -> bool:
            ls_bin_m = _shutil_m.which("ls") or "/bin/ls"
            m_names = set(os.listdir(dst_d))
            with os.scandir(dst_d) as _it_m:
                for _dm in _it_m:
                    m_names.add(_dm.name)
            ls_m = _subprocess_m.check_output(
                [ls_bin_m, "-f", "--", str(dst_d)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}
            )
            m_names.update(os.fsdecode(x) for x in ls_m.splitlines() if x not in (b"", b".", b".."))
            if entry_name in m_names:
                return True
            ep_m = dst_d / entry_name
            for _pm_m in ("lstat", "open", "rename"):
                try:
                    if _pm_m == "lstat":
                        os.lstat(ep_m)
                    elif _pm_m == "open":
                        _fd_m = os.open(str(ep_m), os.O_RDONLY)
                        os.close(_fd_m)
                    else:
                        os.rename(ep_m, ep_m)
                    return True
                except FileNotFoundError:
                    pass
            return False

        gen_sha = sha_bytes(gen_bytes)
        b1_present = src_gen.get("b1_metrics_present") is True
        dst_gen_p = dst_d / "phase0_bundle.complete.json"
        if has_dst_entry_any_channel("phase0_bundle.complete.json"):
            if not dst_gen_p.is_file() or sha_file(dst_gen_p) != gen_sha:
                unlink_fenced_fuse_safe(dst_gen_p, fence_fn=mirror_lock.assert_active, lease_lock=mirror_lock)
        for base_fn in ("Phase-0.metrics.json", "base_model.val.json", "base-dev-calibration.metrics.json"):
            publish_cached(base_fn, fmap[base_fn])
        if include_traces:
            for tr_fn in ("Phase-0.jsonl", "B1.jsonl"):
                publish_cached(tr_fn, fmap[tr_fn])
        publish_bytes("val_floors.json", mem_cache["val_floors.json"])
        if b1_present:
            publish_cached("B1.metrics.json", fmap["B1.metrics.json"])
        else:
            b1_dst = dst_d / "B1.metrics.json"
            unlink_fenced_fuse_safe(b1_dst, fence_fn=mirror_lock.assert_active, lease_lock=mirror_lock)
        report_digests: dict[str, str] = {}
        if allow_reports:
            for s_id in seeds:
                for cand_id in active_cand_arms:
                    if f"{cand_id}_seed{s_id}" not in verified_runs or f"B0_seed{s_id}" not in verified_runs:
                        continue
                    for a_id in [*arms, "B1"]:
                        if a_id == cand_id:
                            continue
                        if a_id != "B1" and f"{a_id}_seed{s_id}" not in verified_runs:
                            continue
                        rel = f"{cand_id}_vs_{a_id}_seed{s_id}{rep_sfx}.json"
                        if rel not in generated_cmp_set:
                            continue
                        rep_b = read_once(rel)
                        if rep_b is not None:
                            parsed_rep = json.loads(rep_b.decode("utf-8"))
                            if not isinstance(parsed_rep, dict):
                                raise RuntimeError(f"Refusing to mirror non-dict JSON report {rel}")
                            rep_sha = sha_bytes(rep_b)
                            publish_cached(rel, rep_sha)
                            report_digests[rel] = rep_sha
            all_expected_runs_verified = bool(arms and seeds) and all(
                f"{a_id}_seed{s_id}" in verified_runs for s_id in seeds for a_id in arms
            )
            if safe_stats_rel and all_expected_runs_verified:
                st_b = read_once(safe_stats_rel)
                if st_b is not None:
                    parsed_st = json.loads(st_b.decode("utf-8"))
                    if not isinstance(parsed_st, dict):
                        raise RuntimeError(f"Refusing to mirror non-dict JSON report {safe_stats_rel}")
                    st_sha = sha_bytes(st_b)
                    publish_cached(safe_stats_rel, st_sha)
                    report_digests[safe_stats_rel] = st_sha
        for m_fn in ("Phase-0.metrics.json", "base_model.val.json", "base-dev-calibration.metrics.json"):
            if sha_file(dst_d / m_fn) != fmap[m_fn]:
                raise RuntimeError(f"Mirrored digest mismatch on {m_fn}")
        if include_traces:
            for tr_fn in ("Phase-0.jsonl", "B1.jsonl"):
                if sha_file(dst_d / tr_fn) != fmap[tr_fn]:
                    raise RuntimeError(f"Mirrored trace digest mismatch on {tr_fn}")
        if not (dst_d / "val_floors.json").is_file() or sha_file(dst_d / "val_floors.json") != exp_floors_sha:
            raise RuntimeError("Missing or mismatched val_floors.json in shared mirror")
        if b1_present:
            if sha_file(dst_d / "B1.metrics.json") != fmap["B1.metrics.json"]:
                raise RuntimeError("Mirrored digest mismatch on B1.metrics.json")
        elif has_dst_entry_any_channel("B1.metrics.json"):
            raise RuntimeError("Stale B1.metrics.json survived deletion in shared mirror")
        for rep_rel, rep_sha in report_digests.items():
            if not (dst_d / rep_rel).is_file() or sha_file(dst_d / rep_rel) != rep_sha:
                raise RuntimeError(f"Mirrored report digest mismatch on {rep_rel}")
        publish_bytes("phase0_bundle.complete.json", gen_bytes)
        if not dst_gen_p.is_file() or sha_file(dst_gen_p) != gen_sha:
            raise RuntimeError("Mirrored generation manifest digest mismatch")
PY
    fi
}

mirror_metrics_if_shared() {
    local allow_rep="${1:-1}"
    if [[ -n "${MVE_DIR1_METRICS_MIRROR:-}" && -d "${MVE_DIR1_METRICS_MIRROR}" ]]; then
        local mirror_dst="${MVE_DIR1_METRICS_MIRROR}/dir1_${MVE_POOL}_${tag}"
        publish_verified_cohort_mirror "$mirror_dst" 1 "$allow_rep"
    fi
}

for model in "${models[@]}"; do
    if [[ -n "${MVE_BASE_MODEL_LABEL:-}" && ${#models[@]} -eq 1 ]]; then
        base_label="$MVE_BASE_MODEL_LABEL"
    elif [[ "$model" == /* || -d "$model" ]]; then
        base_label="$(basename "${model%/}")"
    else
        base_label="$model"
    fi
    tag="$(printf '%s' "$base_label" | tr -c 'A-Za-z0-9_.-' '_')"
    out="$MVE_OUTPUT_ROOT/$MVE_COMPANY/$MVE_POOL/$tag"
    ckpt="$MVE_CHECKPOINT_ROOT/$MVE_COMPANY/$MVE_POOL/$tag"
    mkdir -p "$out" "$ckpt"
    # Acquire per-cohort-directory exclusive lock across restore + training/evaluation writers
    # (kernel flock on POSIX; /tmp flock + heartbeating FUSE lease on ossfs Errno 95).
    release_cohort_lock
    cohort_lock_pid="$(python3 -B "$root/target/cm_voc/fs_lock.py" --daemon-hold --lock-file "$out/.cohort_writer.flock" --timeout 240 --parent-pid "$$")"
    [[ "$cohort_lock_pid" =~ ^[0-9]+$ ]] || { echo "ERROR: Invalid cohort lock holder PID: $cohort_lock_pid" >&2; exit 2; }
    owned_cohort_lock_acquired=1

    # Determine shard execution mode & formal report ownership upfront:
    # - worker: partial arm subset shard; trains/validates/evaluates assigned arms ONLY without touching shared cross-arm reports.
    # - full: requires (H1 or H1_v4) and B0 (unconditionally, regardless of MVE_SKIP_FINAL_STATS!).
    #   Canonical unsuffixed report filenames (H1_vs_*_seed*.json, multiseed_significance.json) are reserved STRICTLY
    #   for the exact canonical 8-arm set (got == req); any subset OR superset (e.g. 9-arm Round-2 with H1_v4) writes
    #   to distinct _subset_<hash> filenames so report namespaces never overlap.
    is_complete_formal_arms="$(python3 -c '
import sys
req = set(sys.argv[1].split())
got = set(sys.argv[2].split())
print("1" if got == req else "0")
' "$arms_default" "$arms")"
    is_superset_formal_arms="$(python3 -c '
import sys
req = set(sys.argv[1].split())
got = set(sys.argv[2].split())
print("1" if req.issubset(got) else "0")
' "$arms_default" "$arms")"
    arms_hash="$(python3 -c 'import hashlib,sys; print(hashlib.sha256(" ".join(sorted(set(sys.argv[1].split()))).encode()).hexdigest()[:10])' "$arms")"
    if [[ "$is_complete_formal_arms" == "1" ]]; then
        report_suffix=""
    else
        report_suffix="_subset_${arms_hash}"
    fi
    stats_out=""
    stats_computed=0
    generated_cmp_reports=()

    shard_mode="${MVE_SHARD_MODE:-auto}"
    if [[ "${MVE_AGGREGATE_ONLY:-0}" == "1" ]]; then
        shard_mode="full"
    elif [[ "$shard_mode" == "auto" ]]; then
        if [[ "$is_superset_formal_arms" == "1" ]]; then
            shard_mode="full"
        else
            shard_mode="worker"
        fi
    fi
    case "$shard_mode" in
        full|worker) ;;
        *) echo "Unsupported MVE_SHARD_MODE: $shard_mode (expected auto, full, or worker)" >&2; exit 2 ;;
    esac
    if [[ "$shard_mode" == "full" ]]; then
        if [[ ( " $arms " != *" H1 "* && " $arms " != *" H1_v4 "* ) || " $arms " != *" B0 "* ]]; then
            echo "ERROR: Full mode requires (H1 or H1_v4) and B0 in MVE_ARMS (got: '$arms'); use MVE_SHARD_MODE=worker for partial shards" >&2
            exit 2
        fi
        if [[ -n "${MVE_STATS_OUTPUT:-}" ]]; then
            if [[ "${MVE_SKIP_FINAL_STATS:-0}" != "1" ]]; then
                stats_out="${MVE_STATS_OUTPUT}"
            fi
            val_target="${MVE_STATS_OUTPUT}"
            python3 -B - "$val_target" "$out" "$MVE_POOL" "$tag" "${MVE_DIR1_METRICS_MIRROR:-}" <<'PY'
import os, pathlib, sys
raw_target = pathlib.Path(sys.argv[1]).expanduser()
if not raw_target.is_absolute():
    raw_target = pathlib.Path.cwd() / raw_target
stats_parent = raw_target.resolve(strict=False).parent
out_real = pathlib.Path(sys.argv[2]).resolve(strict=False)
pool, tag, mirror_root = sys.argv[3], sys.argv[4], sys.argv[5]
bases = []
if mirror_root:
    p_base = pathlib.Path(mirror_root).expanduser()
    if not p_base.is_absolute():
        p_base = pathlib.Path.cwd() / p_base
    bases.append(p_base)
for base in bases:
    b_real = base.resolve(strict=False)
    own_mirror = (b_real / f"dir1_{pool}_{tag}").resolve(strict=False)
    is_managed = (
        stats_parent == own_mirror
        or own_mirror in stats_parent.parents
        or (stats_parent.parent == b_real and stats_parent.name.startswith("dir1_"))
        or any(anc.parent == b_real and anc.name.startswith("dir1_") for anc in stats_parent.parents)
    )
    if is_managed and stats_parent != out_real:
        print(f"ERROR: MVE_STATS_OUTPUT cannot target managed mirror directory '{stats_parent}' directly (bypasses mirror publication lock)", file=sys.stderr)
        raise SystemExit(2)
PY
            mkdir -p "$(dirname "$val_target")"
            python3 -B - "$val_target" "$out" "$MVE_POOL" "$tag" "${MVE_DIR1_METRICS_MIRROR:-}" <<'PY'
import os, pathlib, sys
stats_dir_real = pathlib.Path(os.path.realpath(os.path.dirname(sys.argv[1]) or "."))
out_real = pathlib.Path(os.path.realpath(sys.argv[2]))
pool, tag, mirror_root = sys.argv[3], sys.argv[4], sys.argv[5]
bases = []
if mirror_root:
    bases.append(pathlib.Path(mirror_root).expanduser())
for base in bases:
    b_real = pathlib.Path(os.path.realpath(str(base)))
    own_mirror = b_real / f"dir1_{pool}_{tag}"
    if (
        stats_dir_real == own_mirror
        or own_mirror in stats_dir_real.parents
        or (stats_dir_real.parent == b_real and stats_dir_real.name.startswith("dir1_"))
        or any(anc.parent == b_real and anc.name.startswith("dir1_") for anc in stats_dir_real.parents)
    ) and not (stats_dir_real.exists() and out_real.exists() and os.path.samefile(stats_dir_real, out_real)):
        print(f"ERROR: MVE_STATS_OUTPUT resolved via symlink into managed mirror directory '{stats_dir_real}'", file=sys.stderr)
        raise SystemExit(2)
PY
            if [[ "$(dirname "$val_target")" -ef "$out" ]]; then
                if ! python3 -B - "$(basename "$val_target")" "$is_complete_formal_arms" "$arms_hash" <<'PY'; then
import re, sys
b, full_arms, a_hash = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
pat = (
    r"multiseed_significance(?:_(?!subset_)[A-Za-z0-9_.-]+)?\.json"
    if full_arms
    else rf"multiseed_significance_subset_{re.escape(a_hash)}(?:_[A-Za-z0-9_.-]+)?\.json"
)
if not re.fullmatch(pat, b):
    sys.stderr.write(f"ERROR: Invalid MVE_STATS_OUTPUT basename '{b}' inside cohort dir (must match {pat})\n")
    raise SystemExit(1)
PY
                    exit 2
                fi
            fi
        fi
    fi

    # Phase 0: EM-VoC law diagram + Phase-0 kill gate check + baseline val floor anchors.
    # Reuse verified same-pool Phase-0 artifacts when MVE_REUSE_PHASE0_DIR is supplied.
    phase0_src=""
    if [[ -n "${MVE_REUSE_PHASE0_DIR:-}" ]]; then
        if [[ ! -d "${MVE_REUSE_PHASE0_DIR}" ]]; then
            echo "MVE_REUSE_PHASE0_DIR does not exist: ${MVE_REUSE_PHASE0_DIR}" >&2
            exit 2
        fi
        phase0_src="${MVE_REUSE_PHASE0_DIR}"
        if [[ -f "${MVE_REUSE_PHASE0_DIR}/${base_label}/Phase-0.jsonl" ]]; then
            phase0_src="${MVE_REUSE_PHASE0_DIR}/${base_label}"
        fi
    fi
    if [[ "${MVE_CHECK_MODEL_IDENTITY:-0}" == 1 ]]; then
        python3 -B "$root/scripts/shard_artifacts.py" identity "$model" "$out" "$phase0_src"
    fi
    if [[ -n "$phase0_src" ]]; then
        phase0_dev_file="dev_calibration.metrics.json"
        if [[ -f "$phase0_src/base-dev-calibration.metrics.json" ]]; then
            phase0_dev_file="base-dev-calibration.metrics.json"
        fi
        if [[ "${MVE_REQUIRE_PHASE0_SEAL:-0}" == 1 && ! -s "$phase0_src/phase0_bundle.complete.json" ]]; then
            echo "Run Phase-0 and B1 first. Missing completion seal in $phase0_src" >&2
            exit 2
        fi
        if [[ "$phase0_src" -ef "$out" ]]; then
            echo "Phase-0 source and destination must be different directories" >&2
            exit 2
        fi
        echo "[PHASE0-REUSE] Verifying all rows and SHA256 provenance of ${phase0_src} (base_label=${base_label})"
        phase0_snap="$(mktemp "${TMPDIR:-/tmp}/.mve_phase0_src_snap.XXXXXX")"
        validate_and_snapshot_phase0_source "$phase0_src" "$phase0_dev_file" "$phase0_snap"
        # Unconditionally stage & fresh-replace every Phase-0 file onto backend (never skip on cached destination equality!)
        python3 -B - "$root/target" "${phase0_src}" "$out" "$phase0_snap" <<'PY'
import hashlib, json, os, pathlib, shutil as _shutil, subprocess as _subprocess, sys, tempfile
sys.path.insert(0, sys.argv[1])
from cm_voc.fs_lock import publish_file_fuse_safe, unlink_fenced_fuse_safe
src_d, dst_d, snap_p = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4])
snap = json.loads(snap_p.read_text(encoding="utf-8"))
cat_bin = _shutil.which("cat") or "/bin/cat"
staged: list[tuple[pathlib.Path, pathlib.Path, int, str]] = []
try:
    for dst_fn, info in snap["files"].items():
        sp = src_d / info["src_fn"]
        exp_len, exp_sha = int(info["len"]), str(info["sha256"])
        rb = sp.read_bytes()
        cb = _subprocess.check_output([cat_bin, "--", str(sp)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
        if len(rb) != exp_len or cb != rb or hashlib.sha256(rb).hexdigest() != exp_sha:
            raise RuntimeError(f"Phase-0 source mutated or stale during staging: {sp}")
        tfd, ts = tempfile.mkstemp(prefix=f".{dst_fn}.p0stage.", dir=str(dst_d))
        tp = pathlib.Path(ts)
        with os.fdopen(tfd, "wb") as wfh:
            wfh.write(rb)
        staged.append((tp, dst_d / dst_fn, exp_len, exp_sha))
    for tp, dp, exp_len, exp_sha in staged:
        publish_file_fuse_safe(tp, dp, consume_src=True, expected_len=exp_len, expected_sha256=exp_sha)
except BaseException:
    for tp, _, _, _ in staged:
        try:
            tp.unlink(missing_ok=True)
        except OSError:
            pass
    raise
if not snap.get("b1_metrics_present"):
    dst_b1_p = dst_d / "B1.metrics.json"
    unlink_fenced_fuse_safe(dst_b1_p)
    ls_bin = _shutil.which("ls") or "/bin/ls"
    rem_names = set(os.listdir(dst_d))
    with os.scandir(dst_d) as _it_rem:
        for _dr in _it_rem:
            rem_names.add(_dr.name)
    ls_rem = _subprocess.check_output([ls_bin, "-f", "--", str(dst_d)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
    rem_names.update(os.fsdecode(x) for x in ls_rem.splitlines() if x not in (b"", b".", b".."))
    still_there = "B1.metrics.json" in rem_names
    if not still_there:
        for _pm in ("lstat", "open", "rename"):
            try:
                if _pm == "lstat":
                    os.lstat(dst_b1_p)
                elif _pm == "open":
                    _fd = os.open(str(dst_b1_p), os.O_RDONLY)
                    os.close(_fd)
                else:
                    os.rename(dst_b1_p, dst_b1_p)
                still_there = True
                break
            except FileNotFoundError:
                pass
    if still_there:
        raise RuntimeError(f"Obsolete destination {dst_b1_p} survived removal before Phase-0 manifest publication")
PY
        write_phase0_generation_manifest "$phase0_src" "$out" "$phase0_dev_file" "$phase0_snap"
        verify_phase0_bundle_in_dir "$out" "base-dev-calibration.metrics.json"
        check_phase0_matches_source "${phase0_src}" "$out" "$phase0_snap" || {
            rm -f "$phase0_snap"
            echo "ERROR: Destination Phase-0 bundle failed post-sync generation check" >&2
            exit 2
        }
        rm -f "$phase0_snap"
    elif [[ "${MVE_AGGREGATE_ONLY:-0}" != "1" ]]; then
        if ! check_phase0_generation_manifest "$out"; then
            python3 -B - "$out" <<'PY'
import os, pathlib, shutil as _shutil, subprocess as _subprocess, sys
out_d = pathlib.Path(sys.argv[1])
ls_bin = _shutil.which("ls") or "/bin/ls"
names = set(os.listdir(out_d))
with os.scandir(out_d) as _it:
    for _de in _it:
        names.add(_de.name)
ls_raw = _subprocess.check_output([ls_bin, "-f", "--", str(out_d)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
names.update(os.fsdecode(x) for x in ls_raw.splitlines() if x not in (b"", b".", b".."))
for stale_fn in ("Phase-0.jsonl", "Phase-0.metrics.json", "B1.jsonl", "B1.metrics.json", "base_model.val.json", "base-dev-calibration.metrics.json"):
    found = stale_fn in names
    if not found:
        sp = out_d / stale_fn
        for _pm in ("lstat", "open", "rename"):
            try:
                if _pm == "lstat":
                    os.lstat(sp)
                elif _pm == "open":
                    _fd = os.open(str(sp), os.O_RDONLY)
                    os.close(_fd)
                else:
                    os.rename(sp, sp)
                found = True
                break
            except FileNotFoundError:
                pass
    if found:
        sys.stderr.write(
            f"ERROR: Unsealed or mixed-generation Phase-0 artifact '{out_d / stale_fn}' found without valid phase0_bundle.complete.json\n"
        )
        raise SystemExit(2)
PY
            evaluate_sealed "$model" "$base_label" Phase-0
            evaluate_val "$model" base_model
            evaluate_sealed "$model" "$base_label" B1 --budget-forcing-config "$root/target/configs/mve_b1_budget_forcing_infer.yaml"
            evaluate_sealed "$model" "$base_label" base-dev-calibration --calibrate-dev
            verify_phase0_bundle_in_dir "$out" "base-dev-calibration.metrics.json"
            phase0_fresh_snap="$(mktemp "${TMPDIR:-/tmp}/.mve_phase0_fresh_snap.XXXXXX")"
            validate_and_snapshot_phase0_source "$out" "base-dev-calibration.metrics.json" "$phase0_fresh_snap"
            write_phase0_generation_manifest "$out" "$out" "base-dev-calibration.metrics.json" "$phase0_fresh_snap"
            rm -f "$phase0_fresh_snap"
        fi
    fi
    # Unconditionally verify BOTH the generation seal AND all consumed destination Phase-0/B1/val/calibration artifacts!
    check_phase0_generation_manifest "$out" || {
        echo "ERROR: Missing or invalid Phase-0 bundle generation seal ($out/phase0_bundle.complete.json)" >&2
        exit 2
    }
    verify_phase0_bundle_in_dir "$out" "base-dev-calibration.metrics.json"
    floors_tmp="$(mktemp "$out/.val_floors.json.tmp.XXXXXX")"
    floors_meta="$(python3 -B - "$out/base_model.val.json" "$MVE_FLOOR_TOL" "$floors_tmp" <<'PY'
import hashlib, json, pathlib, sys
scores = json.loads(open(sys.argv[1]).read())["scores"]
tol = float(sys.argv[2])
raw = (json.dumps({k: v - tol for k, v in scores.items()}, indent=2) + "\n").encode("utf-8")
pathlib.Path(sys.argv[3]).write_bytes(raw)
print(f"{len(raw)} {hashlib.sha256(raw).hexdigest()}")
PY
    )"
    read -r floors_len floors_sha <<<"$floors_meta"
    atomic_publish_verified_file "$floors_tmp" "$out/val_floors.json" "$floors_len" "$floors_sha"
    kill_triggered="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["kill_triggered"])' "$out/Phase-0.metrics.json")"
    if [[ "$kill_triggered" != "False" && "${MVE_ALLOW_AFTER_PHASE0_KILL:-0}" != "1" ]]; then
        echo "Phase-0 kill criterion triggered ($kill_triggered); halting H1 cohort cleanly." >&2
        mirror_metrics_if_shared 0
        exit 2
    fi
    dual_target="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["budget_target_tokens"])' \
        "$out/base-dev-calibration.metrics.json")"

    if [[ "${MVE_PHASE0_ONLY:-0}" == 1 ]]; then
        echo "Verified Phase-0 and B1 in $out"
        mirror_metrics_if_shared 0
        reclaim_inter_phase_resources 1
        release_cohort_lock
        continue
    fi
    if [[ -n "${MVE_MERGE_SHARDS_ROOT:-}" ]]; then
        [[ "${MVE_AGGREGATE_ONLY:-0}" == 1 ]] || { echo "Shard merge requires aggregate-only mode" >&2; exit 2; }
        python3 -B "$root/scripts/shard_artifacts.py" merge "$out" "$MVE_MERGE_SHARDS_ROOT" \
            "$MVE_COMPANY/$MVE_POOL/$tag" "$seeds" "$arms"
    fi
    if [[ "${MVE_AGGREGATE_ONLY:-0}" == 1 ]]; then
        for seed in $seeds; do
            for arm in $arms; do
                train_and_select_val_best "$arm" "$seed"
            done
        done
    fi

    # Upfront cleanup of owned comparison filenames in full mode so early exits never leave stale local reports.
    if [[ "$shard_mode" == "full" ]]; then
        for s_pre in $seeds; do
            for cand_pre in H1 H1_v4; do
                [[ " $arms " == *" ${cand_pre} "* ]] || continue
                for a_pre in $arms B1; do
                    rm -f "$out/${cand_pre}_vs_${a_pre}_seed${s_pre}${report_suffix}.json"
                done
            done
        done
    fi

    # Train all arms across >=3 distinct seeds with constrained multi-bench val-best ckpt selection.
    for seed in $seeds; do
        if [[ "${MVE_AGGREGATE_ONLY:-0}" != 1 ]]; then
            for arm in $arms; do
                if [[ "$arm" == "H1" || "$arm" == "H1_v4" || "$arm" == "H1_no_probe" || "$arm" == "H1_zero_probe" || "$arm" == "B5_LEASH" || "$arm" == "B5_LACONIC" ]]; then
                    train_and_select_val_best "$arm" "$seed" --budget-target-tokens "$dual_target"
                else
                    train_and_select_val_best "$arm" "$seed"
                fi
                mirror_metrics_if_shared 0
            done
        fi
        if [[ "$shard_mode" == "full" ]]; then
            for cand_arm in H1 H1_v4; do
                [[ " $arms " == *" ${cand_arm} "* ]] || continue
                for a_del in $arms B1; do
                    rm -f "$out/${cand_arm}_vs_${a_del}_seed${seed}${report_suffix}.json"
                done
                cand_steps_chk="${MVE_STEPS_OVERRIDE:-$(python3 -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["steps"])' "$root/target/configs/$(arm_yaml "$cand_arm")")}"
                b0_steps_chk="${MVE_STEPS_OVERRIDE:-$(python3 -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["steps"])' "$root/target/configs/$(arm_yaml B0)")}"
                if ! check_run_completion_record "$cand_arm" "$seed" "$cand_steps_chk" "$root/target/configs/$(arm_yaml "$cand_arm")" "$dual_target" || \
                   ! check_run_completion_record "B0" "$seed" "$b0_steps_chk" "$root/target/configs/$(arm_yaml B0)" "NONE"; then
                    echo "ERROR: Full-mode comparison found unverified candidate or B0 completion record (${cand_arm}_seed${seed} / B0_seed${seed})" >&2
                    exit 1
                fi
                # Disjoint validation-side Step-100 anti-collapse check strictly from cryptographically verified val_best.json!
                python3 -B - "$out/${cand_arm}_seed${seed}.val_best.json" "$out/B0_seed${seed}.val_best.json" "$cand_steps_chk" "$b0_steps_chk" <<'PY'
import json, pathlib, sys
h1_vb_p, b0_vb_p = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
h1_steps, b0_steps = int(sys.argv[3]), int(sys.argv[4])

def get_verified_step100_scores(vb_p: pathlib.Path):
    vb = json.loads(vb_p.read_text(encoding="utf-8"))
    for c in vb.get("all_candidates") or []:
        if isinstance(c, dict) and c.get("step") == 100 and isinstance(c.get("scores"), dict):
            return c["scores"]
    return None

if h1_steps >= 100 and b0_steps >= 100:
    h1_s = get_verified_step100_scores(h1_vb_p)
    b0_s = get_verified_step100_scores(b0_vb_p)
    if h1_s is None or b0_s is None:
        raise SystemExit("ERROR: Missing Step-100 validation candidate scores in verified val_best.json for collapse check")
    drop_v2 = float(b0_s["V2_med_hard_solvable"]) - float(h1_s["V2_med_hard_solvable"])
    print(f"[STEP100-VAL-CHECK] V2 drop vs B0 = {drop_v2:.4f}")
    if drop_v2 > 0.05:
        raise SystemExit(f"ERROR: Validation Step-100 hard-math collapse detected (V2 drop {drop_v2:.4f} > 0.05)")
PY
                step100_args=()
                if [[ "${MVE_ENABLE_SEALED_STEP100_GATE:-0}" == "1" && "$cand_steps_chk" -ge 100 && "$b0_steps_chk" -ge 100 ]]; then
                    if [[ ! -f "$out/B0_seed${seed}_step100.jsonl" || ! -f "$out/${cand_arm}_seed${seed}_step100.jsonl" ]]; then
                        echo "ERROR: Missing step-100 sealed traces required when MVE_ENABLE_SEALED_STEP100_GATE=1 (arm=${cand_arm}, seed=${seed})" >&2
                        exit 4
                    fi
                    step100_args=(--b0-step100 "$out/B0_seed${seed}_step100.jsonl" --h1-step100 "$out/${cand_arm}_seed${seed}_step100.jsonl")
                fi
                cmp_targets="B0 B2 B3_ALP B3_LASER_DE B4_DLER B5_LEASH B5_LACONIC"
                if [[ "$cand_arm" == "H1_v4" ]]; then
                    cmp_targets="$cmp_targets H1_no_probe H1_zero_probe H1"
                fi
                for base_arm in $cmp_targets; do
                    if [[ " $arms " == *" ${base_arm} "* ]]; then
                        base_yaml_chk="$root/target/configs/$(arm_yaml "$base_arm")"
                        base_steps_chk="${MVE_STEPS_OVERRIDE:-$(python3 -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["steps"])' "$base_yaml_chk")}"
                        base_dual_chk="NONE"
                        if [[ "$base_arm" == "H1" || "$base_arm" == "H1_no_probe" || "$base_arm" == "H1_zero_probe" || "$base_arm" == "B5_LEASH" || "$base_arm" == "B5_LACONIC" ]]; then
                            base_dual_chk="$dual_target"
                        fi
                        if ! check_run_completion_record "$base_arm" "$seed" "$base_steps_chk" "$base_yaml_chk" "$base_dual_chk"; then
                            echo "ERROR: Full-mode Pareto comparison found unverified baseline run ${base_arm}_seed${seed}" >&2
                            exit 1
                        fi
                        mapped="$base_arm"
                        case "$base_arm" in B4_DLER|B5_LEASH|B5_LACONIC|B3_LASER_DE|B3_ALP|H1|H1_no_probe|H1_zero_probe) mapped="B3" ;; esac
                        cmp_rel="${cand_arm}_vs_${base_arm}_seed${seed}${report_suffix}.json"
                        cmp_dst="$out/$cmp_rel"
                        cmp_tmp="$(mktemp "$out/.${cmp_rel}.tmp.XXXXXX")"
                        cmp_meta="$(python3 -B - "$root/eval/evaluate_pareto_metrics.py" "$cmp_tmp" \
                            --candidate "$out/${cand_arm}_seed${seed}.jsonl" --baseline "$out/${base_arm}_seed${seed}.jsonl" \
                            --baseline-arm "$mapped" --b0 "$out/B0_seed${seed}.jsonl" ${step100_args[@]+"${step100_args[@]}"} <<'PY'
import hashlib, pathlib, subprocess, sys
script_p, dst_tmp, *rest = sys.argv[1:]
raw = subprocess.check_output([sys.executable, "-B", script_p, *rest])
pathlib.Path(dst_tmp).write_bytes(raw)
print(f"{len(raw)} {hashlib.sha256(raw).hexdigest()}")
PY
                        )"
                        read -r cmp_len cmp_sha <<<"$cmp_meta"
                        atomic_publish_verified_file "$cmp_tmp" "$cmp_dst" "$cmp_len" "$cmp_sha"
                        generated_cmp_reports+=("$cmp_rel")
                    fi
                done
                cmp_b1_rel="${cand_arm}_vs_B1_seed${seed}${report_suffix}.json"
                cmp_b1_dst="$out/$cmp_b1_rel"
                cmp_b1_tmp="$(mktemp "$out/.${cmp_b1_rel}.tmp.XXXXXX")"
                cmp_b1_meta="$(python3 -B - "$root/eval/evaluate_pareto_metrics.py" "$cmp_b1_tmp" \
                    --candidate "$out/${cand_arm}_seed${seed}.jsonl" --baseline "$out/B1.jsonl" \
                    --baseline-arm B1 --b0 "$out/B0_seed${seed}.jsonl" ${step100_args[@]+"${step100_args[@]}"} <<'PY'
import hashlib, pathlib, subprocess, sys
script_p, dst_tmp, *rest = sys.argv[1:]
raw = subprocess.check_output([sys.executable, "-B", script_p, *rest])
pathlib.Path(dst_tmp).write_bytes(raw)
print(f"{len(raw)} {hashlib.sha256(raw).hexdigest()}")
PY
                )"
                read -r cmp_b1_len cmp_b1_sha <<<"$cmp_b1_meta"
                atomic_publish_verified_file "$cmp_b1_tmp" "$cmp_b1_dst" "$cmp_b1_len" "$cmp_b1_sha"
                generated_cmp_reports+=("$cmp_b1_rel")
                if [[ "${MVE_ENABLE_SEALED_STEP100_GATE:-0}" == "1" && "$cand_steps_chk" -ge 100 && "$b0_steps_chk" -ge 100 ]]; then
                    collapse_kill="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["kill_flags"]["step100_collapse"])' "$out/${cand_arm}_vs_B0_seed${seed}${report_suffix}.json")"
                    if [[ "$collapse_kill" == "True" && "${MVE_ALLOW_AFTER_STEP100_COLLAPSE:-0}" != "1" ]]; then
                        echo "ERROR: Step-100 collapse kill criterion triggered on arm=${cand_arm} seed=${seed} (see ${cand_arm}_vs_B0_seed${seed}${report_suffix}.json)" >&2
                        mirror_metrics_if_shared
                        exit 4
                    fi
                fi
            done
        fi
    done

    # 3-level hierarchical paired bootstrap (seed x item x repeated trial) — ONLY in full/aggregation mode!
    if [[ "$shard_mode" == "full" && "${MVE_SKIP_FINAL_STATS:-0}" != "1" ]]; then
        if [[ -z "$stats_out" ]]; then
            stats_out="$out/multiseed_significance${report_suffix}.json"
        fi
        stats_tmp="$(mktemp "$(dirname "$stats_out")/.$(basename "$stats_out").tmp.XXXXXX")"
        stats_local="$(mktemp "${TMPDIR:-/tmp}/.mve_stats_local.XXXXXX")"
        # shellcheck disable=SC2086
        python3 -B "$root/target/multiseed_pareto_stats.py" --out-dir "$out" \
            --seeds $seeds --arms $arms --include-b1 --output "$stats_local"
        stats_meta="$(python3 -B -c 'import hashlib,pathlib,sys; b=pathlib.Path(sys.argv[1]).read_bytes(); pathlib.Path(sys.argv[2]).write_bytes(b); print(f"{len(b)} {hashlib.sha256(b).hexdigest()}")' "$stats_local" "$stats_tmp")"
        rm -f "$stats_local"
        read -r stats_len stats_sha <<<"$stats_meta"
        atomic_publish_verified_file "$stats_tmp" "$stats_out" "$stats_len" "$stats_sha"
        stats_computed=1
    fi
    mirror_metrics_if_shared
    reclaim_inter_phase_resources 1
    release_cohort_lock
done
