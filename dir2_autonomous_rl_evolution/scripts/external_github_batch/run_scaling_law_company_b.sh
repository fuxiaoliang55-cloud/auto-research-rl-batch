#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
fail() {
    echo "$*" >&2
    exit 2
}

shard_seed="" shard_scale="" finalize_root=""
while (( $# )); do
    case "$1" in
        --shard-seed)
            [[ $# -ge 2 && -z "$shard_seed" && -n "$2" ]] || fail "Provide one --shard-seed SEED"
            shard_seed="$2"
            ;;
        --shard-scale)
            [[ $# -ge 2 && -z "$shard_scale" && -n "$2" ]] || fail "Provide one --shard-scale SCALE"
            shard_scale="$2"
            ;;
        --finalize-scaling)
            [[ $# -ge 2 && -z "$finalize_root" && -n "$2" ]] || fail "Provide one --finalize-scaling OUTPUT_ROOT"
            finalize_root="$2"
            ;;
        -h|--help)
            echo "Usage: $0 [--shard-seed SEED --shard-scale SCALE | --finalize-scaling OUTPUT_ROOT]"
            exit 0
            ;;
        *) fail "Unknown argument: $1" ;;
    esac
    shift 2
done
if [[ -n "$shard_seed$shard_scale" ]]; then
    [[ -n "$shard_seed" && -n "$shard_scale" && -z "$finalize_root" ]] ||
        fail "Use --shard-seed and --shard-scale together, or use --finalize-scaling by itself"
    [[ "$shard_seed" =~ ^[0-9]+$ ]] || fail "--shard-seed must be a single digits-only token"
    [[ "$shard_scale" =~ ^[1248]$ ]] || fail "--shard-scale must be one of 1, 2, 4, or 8"
    export MVE_SHARD_MODE=1
fi
[[ -z "${MVE_COMPANY:-}" || "$MVE_COMPANY" == company_b ]] || fail "Expected company_b"
export MVE_COMPANY=company_b MVE_STAGE="${MVE_STAGE:-formal}" MVE_FORMAL_MODE="${MVE_FORMAL_MODE:-1}"
export MVE_SCALES="${MVE_SCALES:-1 2 4 8}" MVE_SEEDS="${MVE_SEEDS:-20261224 20261225 20261226}"
export MVE_CANARY_TRIALS="${MVE_CANARY_TRIALS:-8}"
export MVE_VAL_SAVE_FREQ="${MVE_VAL_SAVE_FREQ:-20}"
# Default to core sealed scaling matrix (B1 B2 H1 + B0) so evaluate_canary_pass_k.py --scaling-metrics produces scaling.json;
# override MVE_ARMS for extended 2026 baselines & H1+ scaling runs.
export MVE_ARMS="${MVE_ARMS:-B1 B2 H1}"
export MVE_ACTOR_MODEL="${MVE_ACTOR_MODEL:-Qwen/Qwen3-8B}"
# External 80-GPU clusters can scale strong local judge/user-sim up to Qwen3-235B-A22B (or Qwen3-32B)
export MVE_LOCAL_CUSTOMER_MODEL="${MVE_LOCAL_CUSTOMER_MODEL:-Qwen/Qwen3-32B}"
export MVE_STRONG_JUDGE_MODEL="${MVE_STRONG_JUDGE_MODEL:-Qwen/Qwen3-32B}"
export MVE_REQUIRE_STRONG_JUDGE="${MVE_REQUIRE_STRONG_JUDGE:-1}"
export MVE_ORACLE_RUNNER="${MVE_ORACLE_RUNNER:-tau2_session_runner:run}"
export TAU2_SESSION_FACTORY="${TAU2_SESSION_FACTORY:-dir2_oracle_runner:make_session}"
export MVE_ACTOR_GPUS="${MVE_ACTOR_GPUS:-0,1,2,3}"
export MVE_ACTOR_ROLLOUT_TP="${MVE_ACTOR_ROLLOUT_TP:-2}"
export MVE_STRONG_GPUS="${MVE_STRONG_GPUS:-4,5,6,7}"
export MVE_STRONG_TP="${MVE_STRONG_TP:-4}"
export MVE_STRONG_SERVED_NAME="${MVE_STRONG_SERVED_NAME:-mve-strong}"

: "${MVE_POOL:?Select a single B300, pro6000, or H20 pool}"
case "$MVE_POOL" in
    B300|pro6000) capacity=80 ;;
    H20) capacity=32 ;;
    *) fail "Select a single external pool: B300, pro6000, or H20" ;;
esac
nodes="${MVE_NODES:-1}"
gpus="${MVE_GPUS_PER_NODE:-8}"
if [[ ! "$nodes" =~ ^[1-9][0-9]?$ || ! "$gpus" =~ ^[1-9][0-9]?$ ]] ||
   (( gpus < 2 || gpus % 2 != 0 || nodes * gpus > capacity )); then
    fail "Invalid allocation for $MVE_POOL: use even GPUs per node and at most $capacity GPUs in total"
fi
[[ "$MVE_CANARY_TRIALS" =~ ^([89]|[1-9][0-9]+)$ ]] || fail "MVE_CANARY_TRIALS must be an integer >= 8"
[[ "$MVE_VAL_SAVE_FREQ" == 20 ]] || fail "MVE_VAL_SAVE_FREQ must be 20"

IFS=$' \t\r' read -r -a seeds <<<"${MVE_SEEDS//$'\n'/ }"
IFS=$' \t\r' read -r -a scales <<<"${MVE_SCALES//$'\n'/ }"
[[ -n "${seeds[0]:-}" && -n "${scales[0]:-}" ]] || fail "MVE_SEEDS and MVE_SCALES must be nonempty"
seed_members="" scale_members="" max_scale=0
for seed in "${seeds[@]}"; do
    [[ "$seed" =~ ^(0|[1-9][0-9]*)$ && " $seed_members " != *" $seed "* ]] ||
        fail "MVE_SEEDS must contain distinct non-negative integers (invalid or duplicate: $seed)"
    seed_members+=" $seed"
done
(( ${#seeds[@]} >= 3 )) || fail "MVE_SEEDS must contain at least three distinct integers"
for scale in "${scales[@]}"; do
    [[ "$scale" =~ ^[1248]$ && " $scale_members " != *" $scale "* ]] ||
        fail "MVE_SCALES must contain distinct values from 1, 2, 4, 8 (invalid or duplicate: $scale)"
    scale_members+=" $scale"
    if (( scale > max_scale )); then max_scale="$scale"; fi
done
if [[ "${MVE_SHARD_MODE:-0}" != 1 || -n "$finalize_root" ]]; then
    (( ${#scales[@]} == 4 )) || fail "MVE_SCALES must include 1, 2, 4, and 8"
fi

shard_tag() {
    printf 'seed-%s_compute-%sx' "$1" "$2"
}

finalize_scaling() {
    (( ${#seeds[@]} == 3 )) || fail "The sealed scaling finalizer requires exactly three MVE_SEEDS"
    local seed scale source out stage_file
    out="$finalize_root/company_b/$MVE_POOL/oracle-private"
    if [[ "${MVE_DRY_RUN:-0}" == 1 ]]; then
        for scale in 1 2 4 8; do
            for seed in "${seeds[@]}"; do
                echo "finalize_input=$finalize_root/shards/$(shard_tag "$seed" "$scale")/company_b/$MVE_POOL/oracle-private/canary_trials_${scale}x.jsonl"
            done
        done
        echo "finalize_output=$out"
        return
    fi
    for scale in 1 2 4 8; do
        for seed in "${seeds[@]}"; do
            source="$finalize_root/shards/$(shard_tag "$seed" "$scale")/company_b/$MVE_POOL/oracle-private/canary_trials_${scale}x.jsonl"
            [[ -s "$source" ]] || fail "Missing or empty shard trials: $source"
        done
    done
    python3 -B "$root/eval/verify_eval_lock.py"
    mkdir -p "$out"
    local stage_parent
    stage_parent="$(python3 -B -c '
import os, re, subprocess, sys
from pathlib import Path
LOCAL_FS = {"ext2", "ext3", "ext4", "xfs", "btrfs", "tmpfs", "ramfs", "overlay", "apfs", "hfs", "zfs", "f2fs"}
mt = os.environ.get("MVE_PROC_MOUNTS", "/proc/mounts")
def fst(p):
    try: r = str(p.resolve())
    except OSError: r = str(p.absolute())
    bmp, bfs = "", ""
    if "MVE_PROC_MOUNTS" in os.environ or (os.path.dirname(mt), os.path.basename(mt)) != ("/proc", "mounts") or Path(mt).exists() or sys.platform != "darwin":
        try:
            with open(mt, encoding="utf-8", errors="ignore") as fh:
                for ln in fh:
                    ps = ln.split()
                    if len(ps) >= 3:
                        mp, fs = ps[1].replace("\\040", " "), ps[2].lower()
                        if (r == mp or r.startswith(mp.rstrip("/") + "/") or mp == "/") and len(mp) >= len(bmp): bmp, bfs = mp, fs
        except OSError:
            return "unknown"
    else:
        try:
            proc = subprocess.run(["/sbin/mount"], capture_output=True, text=True, check=True)
        except (OSError, subprocess.SubprocessError):
            return "unknown"
        for ln in proc.stdout.splitlines():
            m = re.match(r"^.+?\s+on\s+(/.*?)\s+\(([^,\s)]+)", ln)
            if m:
                mp, fs = m.group(1), m.group(2).lower()
                if (r == mp or r.startswith(mp.rstrip("/") + "/") or mp == "/") and len(mp) >= len(bmp): bmp, bfs = mp, fs
    return bfs if (bmp and bfs) else "unknown"
for ic, c in enumerate((os.environ.get("MVE_POSIX_STAGE_DIR", "").strip(), "/tmp", "/var/tmp")):
    if not c: continue
    try:
        p = Path(c)
        if ic == 0 and p.is_symlink(): continue
        rp = p.resolve(strict=True)
        if rp.is_dir() and os.access(rp, os.W_OK | os.X_OK):
            if fst(rp) in LOCAL_FS:
                print(rp); break
    except OSError:
        continue
else:
    raise SystemExit("No verified non-FUSE local stage dir")
')"
    MVE_POSIX_STAGE_DIR="$stage_parent"
    export MVE_POSIX_STAGE_DIR
    finalize_stage="$(mktemp -d "$stage_parent/.finalize-scaling.XXXXXX")"
    trap 'rm -rf -- "$finalize_stage"' EXIT
    local inputs scaling_metrics=()
    for scale in 1 2 4 8; do
        inputs=()
        for seed in "${seeds[@]}"; do
            inputs+=("$finalize_root/shards/$(shard_tag "$seed" "$scale")/company_b/$MVE_POOL/oracle-private/canary_trials_${scale}x.jsonl")
        done
        python3 -B "$root/scripts/merge_phase3_shards.py" --core-trials "${inputs[@]}" \
            --out-core-jsonl "$finalize_stage/canary_trials_${scale}x.jsonl" \
            --expected-seeds "${seeds[@]}" --expected-pool "$MVE_POOL" --expected-scale "$scale"
        python3 -B "$root/eval/evaluate_canary_pass_k.py" --results "$finalize_stage/canary_trials_${scale}x.jsonl" \
            >"$finalize_stage/canary_metrics_${scale}x.json"
        scaling_metrics+=("$scale=$finalize_stage/canary_metrics_${scale}x.json")
    done
    python3 -B "$root/eval/evaluate_canary_pass_k.py" --scaling-metrics "${scaling_metrics[@]}" >"$finalize_stage/scaling.json"
    for scale in 1 2 4 8; do
        python3 -B "$root/scripts/analyze_cohort_results.py" --min-seeds 3 \
            --inputs "$finalize_stage/canary_trials_${scale}x.jsonl" \
            --out-json "$finalize_stage/cohort_analysis_${scale}x.json" \
            --out-md "$finalize_stage/cohort_analysis_${scale}x.md"
    done
    python3 -B - "$finalize_stage" "$out" <<'PY'
import errno, hashlib, os, stat, sys, time
from pathlib import Path
IGN = (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, getattr(errno, "ENOTSUP", errno.EOPNOTSUPP), errno.EROFS)
src_dir, dst_dir = Path(sys.argv[1]), Path(sys.argv[2])
dst_dir.mkdir(parents=True, exist_ok=True)

def _ok(p: Path, sz: int, dg: str) -> bool:
    try:
        if not p.is_symlink() and p.is_file() and p.stat().st_size == sz:
            with p.open("rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest() == dg
    except OSError:
        pass
    return False

def _copy_stream(sp: Path, dp: Path, fmode: int) -> tuple[int, str]:
    h, tot = hashlib.sha256(), 0
    with sp.open("rb") as fi, dp.open("wb") as fo:
        exp_n = os.fstat(fi.fileno()).st_size
        while buf := fi.read(16777216):
            fo.write(buf); h.update(buf); tot += len(buf)
        if tot != exp_n:
            raise SystemExit(f"Short read while copying {sp} ({tot} != {exp_n})")
        fo.flush()
        try:
            os.fsync(fo.fileno())
        except OSError as exc:
            if exc.errno not in IGN:
                raise
    os.chmod(dp, fmode)
    return tot, h.hexdigest()

for sf in sorted(src_dir.iterdir()):
    if not sf.is_file():
        continue
    df = dst_dir / sf.name
    if df.is_symlink():
        raise SystemExit(f"Refusing symlink destination: {df}")
    existed = df.is_file()
    prior_mode = stat.S_IMODE(df.lstat().st_mode) if existed else 0o644
    bak = (dst_dir / f".{sf.name}.d2bak.{os.getpid()}.{time.time_ns()}") if existed else None
    tmp = dst_dir / f".{sf.name}.d2tmp.{os.getpid()}.{time.time_ns()}"
    retain_backup = False
    try:
        if existed and bak is not None:
            bsz, bdg = _copy_stream(df, bak, prior_mode)
            if not _ok(bak, bsz, bdg):
                raise SystemExit(f"Backup verification failed before install: {bak}")
        else:
            bsz, bdg = 0, ""
        tot, exp_sha = _copy_stream(sf, tmp, 0o644)
        for a in range(6):
            if _ok(tmp, tot, exp_sha):
                break
            time.sleep(0.25 * (a + 1))
        else:
            raise SystemExit(f"Staged size mismatch: {tmp}")
        retain_backup = bak is not None
        os.replace(tmp, df)
        for a in range(6):
            if _ok(df, tot, exp_sha):
                retain_backup = False
                break
            time.sleep(0.25 * (a + 1))
        else:
            rec_err = None
            try:
                if existed and bak is not None:
                    os.replace(bak, df)
                    if not _ok(df, bsz, bdg):
                        rec_err = "restored destination failed verification"
                elif not existed:
                    df.unlink(missing_ok=True)
            except OSError as exc:
                rec_err = str(exc)
            if rec_err:
                raise SystemExit(f"Published verification failed: {df} (recovery error: {rec_err})")
            raise SystemExit(f"Published verification failed: {df}")
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        if bak is not None and not retain_backup:
            try:
                bak.unlink(missing_ok=True)
            except OSError:
                pass
PY
    echo "Finalized scaling reports in $out"
}

if [[ -n "$finalize_root" ]]; then
    finalize_scaling
    exit
fi

if [[ "$MVE_LOCAL_CUSTOMER_MODEL" == "$MVE_ACTOR_MODEL" || "$MVE_STRONG_JUDGE_MODEL" == "$MVE_ACTOR_MODEL" ]]; then
    fail "Capability asymmetry violation on company_b"
fi

if [[ -n "$shard_seed" ]]; then
    [[ " $seed_members " == *" $shard_seed "* ]] || fail "Shard seed must be listed in MVE_SEEDS"
    [[ " $scale_members " == *" $shard_scale "* ]] || fail "Shard scale must be listed in MVE_SCALES"
    [[ "$nodes" == 1 && "$gpus" == 8 ]] || fail "Each scaling shard requires a dedicated 1x8 node"
    shard="$(shard_tag "$shard_seed" "$shard_scale")"
    output_root="${MVE_OUTPUT_ROOT:-$PWD/mve_outputs}"
    checkpoint_root="${MVE_CHECKPOINT_ROOT:-$PWD/mve_checkpoints}"
    [[ "$output_root" == /* && "$checkpoint_root" == /* ]] || fail "Shard output and checkpoint roots must be absolute"
    export MVE_OUTPUT_ROOT="$output_root/shards/$shard" MVE_CHECKPOINT_ROOT="$checkpoint_root/shards/$shard"
    if [[ -n "${MVE_METRICS_MIRROR:-}" ]]; then
        export MVE_METRICS_MIRROR="$MVE_METRICS_MIRROR/$MVE_POOL/$shard"
    fi
    export MVE_SCALING_SHARD_TAG="$shard" MVE_MIN_SEEDS=1 MVE_NODES=1 MVE_GPUS_PER_NODE=8
    export MVE_SEEDS="$shard_seed" MVE_SCALES="$shard_scale"
    unset RAY_ADDRESS
    max_scale="$shard_scale"
fi

case "$max_scale" in
    8) req_timeout=172800 ;;
    4) req_timeout=86400 ;;
    *) req_timeout=43200 ;;
esac
deploy_timeout="$req_timeout"
if [[ ${MVE_DEPLOY_TIMEOUT+x} ]]; then
    [[ "$MVE_DEPLOY_TIMEOUT" =~ ^[0-9]{1,18}$ ]] || fail "MVE_DEPLOY_TIMEOUT must be an integer number of seconds"
    deploy_timeout=$((10#$MVE_DEPLOY_TIMEOUT))
    (( deploy_timeout >= req_timeout )) ||
        fail "MVE_DEPLOY_TIMEOUT=$deploy_timeout is below the minimum of ${req_timeout}s for ${max_scale}x compute"
fi
export MVE_DEPLOY_TIMEOUT="$deploy_timeout"
export MVE_ROLLBACK_TIMEOUT="${MVE_ROLLBACK_TIMEOUT:-21600}"
export MVE_ORACLE_TIMEOUT="${MVE_ORACLE_TIMEOUT:-14400}"
if [[ "${MVE_DRY_RUN:-0}" == 1 && -n "$shard_seed" ]]; then
    echo "shard_output_root=$MVE_OUTPUT_ROOT shard_checkpoint_root=$MVE_CHECKPOINT_ROOT"
fi
exec bash "$root/scripts/run_cohort.sh"
