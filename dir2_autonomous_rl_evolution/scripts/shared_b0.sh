#!/usr/bin/env bash
# Same-pool B0 publication and reuse for the cohort runner.
transfer_shared_b0() {
    local mode="$1" seed="$2" source_manifest source_root
    if [[ "$shared_b0_root" != /* ]]; then
        echo "Sharing B0 requires an absolute MVE_SHARED_B0_ROOT" >&2
        return 1
    fi
    local shared="$shared_b0_root/seed-$seed/B0" local_ckpt="$ckpt/seed-$seed/B0"
    local local_state="$out/seed-$seed/B0/state/generation_0.json"
    if [[ "$mode" == publish ]]; then
        source_manifest="$local_state"
        source_root="$local_ckpt"
    else
        source_manifest="$shared/state/generation_0.json"
        source_root="$shared/ckpt"
        if (( shared_b0_wait > 0 )); then
            local deadline=$((SECONDS + shared_b0_wait))
            while [[ ! -s "$shared/B0_READY" ]]; do
                if (( SECONDS >= deadline )); then
                    echo "Timed out after ${shared_b0_wait}s waiting for $shared/B0_READY" >&2
                    return 1
                fi
                sleep 1
            done
        fi
        if [[ ! -s "$shared/B0_READY" ]]; then
            echo "Missing B0 readiness marker: $shared/B0_READY" >&2
            return 1
        fi
    fi
    if [[ ! -f "$source_manifest" ]]; then
        echo "Missing B0 manifest: $source_manifest" >&2
        return 1
    fi
    python3 -B - "$mode" "$shared" "$local_ckpt" "$local_state" "$source_manifest" "$source_root" \
        "$MVE_COMPANY" "$MVE_POOL" "$seed" "$actor_model" "${MVE_LOCAL_CUSTOMER_MODEL:-}" \
        "${MVE_STRONG_JUDGE_MODEL:-}" <<'PY'
import errno
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

mode, *args = sys.argv[1:]
shared, local_ckpt, local_state, source_manifest, source_root = map(Path, args[:5])
cohort, pool, seed, actor_model, user_model, judge_model = args[5:]
expected_provenance = dict(cohort=cohort, pool=pool, seed=int(seed), actor_model=actor_model,
                           user_sim_model=user_model, strong_judge_model=judge_model)
if shared.is_symlink() or (shared / "ckpt").is_symlink():
    raise SystemExit(f"Symlink in shared B0 checkpoint path: {shared}")
shared = shared.resolve()
winner = shared / "ckpt" / "winner"
manifest = shared / "state" / "generation_0.json"
inventory_name = "ckpt_sha256_manifest.json"


def read_state(path, root):
    state = json.loads(path.read_text())
    if (state.get("arm") != "B0" or type(state.get("generation")) is not int
            or state["generation"] != 0 or state.get("admitted") is not True):
        raise SystemExit(f"Invalid admitted generation-0 B0 state: {path}")
    for key, expected in (("actor_model", actor_model), ("user_sim_model", user_model),
                          ("strong_judge_model", judge_model)):
        if (key == "actor_model" or expected) and state.get(key) != expected:
            raise SystemExit(f"B0 {key} mismatch: {path}")
    selection = state.get("val_selection")
    selected = selection.get("selected") if isinstance(selection, dict) else None
    if not isinstance(selected, dict) or not isinstance(selected.get("checkpoint"), str):
        raise SystemExit(f"Missing selected B0 checkpoint: {path}")
    recorded = Path(state["checkpoint"])
    checkpoint = recorded.resolve()
    cfg_path = checkpoint / "config.json"
    valid_cfg = False
    if not cfg_path.is_symlink() and cfg_path.is_file():
        try:
            valid_cfg = isinstance(json.loads(cfg_path.read_text(encoding="utf-8")), dict)
        except (OSError, ValueError):
            pass
    if (recorded.is_symlink() or not checkpoint.is_relative_to(root.resolve())
            or not valid_cfg
            or Path(selected["checkpoint"]).resolve() != checkpoint):
        raise SystemExit(f"Untrusted or invalid B0 checkpoint: {path}")
    return state, checkpoint


def checkpoint_inventory(directory):
    if directory.is_symlink() or not directory.is_dir():
        raise SystemExit(f"Invalid B0 checkpoint directory: {directory}")
    hashes = {}
    pending = [directory]
    while pending:
        for path in pending.pop().iterdir():
            if path.is_symlink():
                raise SystemExit(f"Symlink in B0 checkpoint: {path}")
            if path.is_dir():
                pending.append(path)
            elif path.is_file():
                with path.open("rb") as stream:
                    hashes[path.relative_to(directory).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
            else:
                raise SystemExit(f"Invalid B0 checkpoint member: {path}")
    if not hashes:
        raise SystemExit(f"Empty B0 checkpoint: {directory}")
    return hashes


def validate_ready_marker(marker_path: Path, inv_sha: str) -> None:
    if marker_path.is_symlink() or not marker_path.is_file():
        raise SystemExit(f"Conflicting or incomplete canonical B0 publication: {marker_path}")
    raw = marker_path.read_text(encoding="utf-8")
    if not raw.strip():
        raise SystemExit(f"Conflicting or incomplete canonical B0 publication: empty {marker_path}")
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        raise SystemExit(f"Conflicting or incomplete canonical B0 publication: {marker_path}: {exc}") from exc
    if (not isinstance(doc, dict) or doc.get("ready") is not True
            or type(doc.get("seed")) is not int or doc.get("seed") != int(seed)):
        raise SystemExit(f"Conflicting or incomplete canonical B0 publication: invalid marker {marker_path}")
    rec_sha = doc.get("inventory_sha256")
    if type(rec_sha) is not str or rec_sha != inv_sha:
        raise SystemExit(f"Conflicting or incomplete canonical B0 publication: marker inventory mismatch {marker_path}")


def read_shared():
    for path in (shared / "B0_READY", shared / inventory_name, manifest):
        if path.is_symlink() or not path.is_file():
            raise SystemExit(f"Conflicting or incomplete canonical B0 publication: {path}")
    inv_bytes = (shared / inventory_name).read_bytes()
    validate_ready_marker(shared / "B0_READY", hashlib.sha256(inv_bytes).hexdigest())
    state, checkpoint = read_state(manifest, shared / "ckpt")
    provenance = state.get("b0_provenance")
    if (provenance != expected_provenance or type(provenance["seed"]) is not int
            or winner.is_symlink() or checkpoint != winner.resolve()):
        raise SystemExit(f"Shared B0 provenance mismatch: {manifest}")
    hashes = checkpoint_inventory(winner)
    if json.loads(inv_bytes.decode("utf-8")) != hashes:
        raise SystemExit(f"Shared B0 checkpoint SHA256 mismatch: {winner}")
    return state, hashes


IGN_FSYNC = (
    errno.EINVAL,
    errno.ENOSYS,
    errno.EOPNOTSUPP,
    getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    errno.EROFS,
)


def relocate_state(destination):
    state["checkpoint"] = str(destination)
    state["val_selection"]["selected"]["checkpoint"] = str(destination)


def fuse_write_bytes(dst: Path, data: bytes, mode: int = 0o644) -> None:
    if dst.exists() and dst.is_symlink():
        raise SystemExit(f"Symlink in B0 target file: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    pre_existed = dst.is_file()
    prior_bytes = dst.read_bytes() if pre_existed else None
    tmp = dst.parent / f".{dst.name}.d2tmp.{os.getpid()}.{time.time_ns()}"
    exp_sha = hashlib.sha256(data).hexdigest()
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError as exc:
                if exc.errno not in IGN_FSYNC:
                    raise
        os.chmod(tmp, mode)
        for attempt in range(6):
            try:
                if not tmp.is_symlink() and tmp.is_file() and tmp.stat().st_size == len(data):
                    with tmp.open("rb") as fpre:
                        if hashlib.file_digest(fpre, "sha256").hexdigest() == exp_sha:
                            break
            except OSError:
                pass
            time.sleep(0.25 * (attempt + 1))
        else:
            raise SystemExit(f"FUSE staged write verification failed for {tmp}")
        os.replace(tmp, dst)
        for attempt in range(6):
            try:
                if not dst.is_symlink() and dst.is_file() and dst.stat().st_size == len(data):
                    with dst.open("rb") as fchk:
                        if hashlib.file_digest(fchk, "sha256").hexdigest() == exp_sha:
                            return
            except OSError:
                pass
            time.sleep(0.25 * (attempt + 1))
        try:
            if pre_existed and prior_bytes is not None:
                rtmp = dst.parent / f".{dst.name}.d2restore.{os.getpid()}.{time.time_ns()}"
                try:
                    rtmp.write_bytes(prior_bytes)
                    os.chmod(rtmp, mode)
                    os.replace(rtmp, dst)
                finally:
                    rtmp.unlink(missing_ok=True)
            else:
                dst.unlink(missing_ok=True)
        except OSError:
            pass
        raise SystemExit(f"FUSE write verification failed for {dst}")
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def fuse_copy_tree_verified(src_dir: Path, dst_dir: Path, expected_hashes: dict[str, str]) -> None:
    if src_dir.is_symlink() or (dst_dir.exists() and dst_dir.is_symlink()):
        raise SystemExit(f"Symlink in B0 checkpoint copy: {src_dir} -> {dst_dir}")
    for rel, exp_sha in sorted(expected_hashes.items()):
        sfile = src_dir / rel
        dfile = dst_dir / rel
        if sfile.is_symlink() or (dfile.exists() and dfile.is_symlink()):
            raise SystemExit(f"Symlink in B0 checkpoint: {sfile}")
        dfile.parent.mkdir(parents=True, exist_ok=True)
        tmp = dfile.parent / f".{dfile.name}.d2tmp.{os.getpid()}.{time.time_ns()}"
        h = hashlib.sha256()
        total = 0
        try:
            with sfile.open("rb") as fsrc, tmp.open("wb") as fdst:
                while True:
                    buf = fsrc.read(16 * 1024 * 1024)
                    if not buf:
                        break
                    fdst.write(buf)
                    h.update(buf)
                    total += len(buf)
                fdst.flush()
                try:
                    os.fsync(fdst.fileno())
                except OSError as exc:
                    if exc.errno not in IGN_FSYNC:
                        raise
            if h.hexdigest() != exp_sha:
                raise SystemExit(f"B0 checkpoint changed during copy: {sfile}")
            os.chmod(tmp, 0o644)
            for attempt in range(6):
                try:
                    if not tmp.is_symlink() and tmp.is_file() and tmp.stat().st_size == total:
                        break
                except OSError:
                    pass
                time.sleep(0.25 * (attempt + 1))
            else:
                raise SystemExit(f"Staged B0 weight size mismatch on {tmp}")
            os.replace(tmp, dfile)
            for attempt in range(6):
                try:
                    if not dfile.is_symlink() and dfile.is_file() and dfile.stat().st_size == total:
                        break
                except OSError:
                    pass
                time.sleep(0.25 * (attempt + 1))
            else:
                dfile.unlink(missing_ok=True)
                raise SystemExit(f"Published B0 weight size mismatch on {dfile}")
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    if checkpoint_inventory(dst_dir) != expected_hashes:
        raise SystemExit(f"B0 checkpoint SHA256 mismatch after FUSE-safe copy: {dst_dir}")


if mode == "publish":
    state, source_checkpoint = read_state(source_manifest, source_root)
    hashes = checkpoint_inventory(source_checkpoint)
    state["b0_provenance"] = expected_provenance
    relocate_state(winner)
    shared.parent.mkdir(parents=True, exist_ok=True)
    if shared.exists():
        if read_shared() != (state, hashes):
            raise SystemExit(f"Conflicting or incomplete canonical B0 publication: {shared}")
    else:
        try:
            (shared / "state").mkdir(parents=True, exist_ok=True)
            winner.mkdir(parents=True, exist_ok=True)
            fuse_copy_tree_verified(source_checkpoint, winner, hashes)
            inv_bytes = (json.dumps(hashes, indent=2, sort_keys=True) + "\n").encode("utf-8")
            fuse_write_bytes(shared / inventory_name, inv_bytes, 0o644)
            fuse_write_bytes(manifest, (json.dumps(state, indent=2) + "\n").encode("utf-8"), 0o644)
            subprocess.run(["chmod", "-R", "a+rX,go-w", str(shared)], check=True)
            if read_state(manifest, shared / "ckpt")[0] != state or checkpoint_inventory(winner) != hashes:
                raise SystemExit(f"Pre-marker validation failed for canonical B0 publication: {shared}")
            marker_doc = {"ready": True, "seed": int(seed), "inventory_sha256": hashlib.sha256(inv_bytes).hexdigest()}
            fuse_write_bytes(shared / "B0_READY", (json.dumps(marker_doc) + "\n").encode("utf-8"), 0o644)
            if read_shared() != (state, hashes):
                raise SystemExit(f"Conflicting or incomplete canonical B0 publication: {shared}")
        except BaseException:
            shutil.rmtree(shared, ignore_errors=True)
            raise
    print(f"[B0_PUBLISHED] {shared}")
else:
    state, hashes = read_shared()
    destination = local_ckpt / "gen0" / "candidates" / "reused_b0"
    relocate_state(destination)
    resuming = local_state.exists() or local_state.is_symlink()
    if resuming:
        if local_state.is_symlink() or not local_state.is_file():
            raise SystemExit(f"Local B0 manifest conflicts with the shared baseline: {local_state}")
        try:
            existing_local = json.loads(local_state.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Local B0 manifest conflicts with the shared baseline: {local_state}: {exc}") from exc
        if existing_local != state:
            raise SystemExit(f"Local B0 manifest conflicts with the shared baseline: {local_state}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    created_dest = not destination.exists()
    if not created_dest and checkpoint_inventory(destination) != hashes:
        raise SystemExit(f"Local checkpoint conflicts with the shared B0: {destination}")
    try:
        if created_dest:
            destination.mkdir(parents=True, exist_ok=True)
            fuse_copy_tree_verified(winner, destination, hashes)
            subprocess.run(["chmod", "-R", "a+rX,go-w", str(destination)], check=True)
        if not resuming:
            fuse_write_bytes(local_state, (json.dumps(state, indent=2) + "\n").encode("utf-8"), 0o644)
    except BaseException:
        if not resuming:
            try:
                local_state.unlink(missing_ok=True)
            except OSError:
                pass
        if created_dest:
            shutil.rmtree(destination, ignore_errors=True)
        raise

    if resuming:
        print(f"[B0_REUSE_RESUME] {destination}")
    else:
        print(f"[B0_REUSED] {destination}")
PY
}
