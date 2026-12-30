"""Cross-filesystem exclusive lock supporting both kernel flock and OSS FUSE (Errno 95) mounts.

On standard POSIX filesystems (ext4, xfs, tmpfs, APFS), acquires both a host-local /tmp kernel
flock and a direct kernel flock on the target lock file (100% OS-kernel auto-released on SIGKILL).

On FUSE object-storage mounts
where fcntl.flock raises OSError(EOPNOTSUPP / Errno 95), seamlessly falls back to:
  1) Host-local /tmp kernel flock keyed by os.path.realpath(lock_file) (always on real /tmp when
     writable, ignoring TMPDIR overrides to network/FUSE mounts), AND
  2) Cross-node Append-Only Monotonic Epoch Lease Protocol:
       - Epoch e = 0, 1, 2, ... advances strictly sequentially: epoch e is open iff .done.{0..e-1}
         all exist and .done.{e} does not exist.
       - Neither .slot.{e} nor .done.{e} is EVER unlinked, eliminating all unlink/recreate ABA and
         delayed-release/delayed-reaper races: releasing or reaping epoch e ONLY creates .done.{e}
         via atomic O_CREAT|O_EXCL, which can never affect any successor epoch e' > e.
       - Winner(e) pre-creates .hb.{token} (seq=1) BEFORE claiming .slot.{e} via O_CREAT|O_EXCL,
         checks .done.{e} post-open fence, and refreshes .hb.{token} periodically with fast retry.
       - Waiters track heartbeat progress purely via local time.monotonic() (immune to NTP skew)
         and fail closed on transient reader I/O errors (never collapsing errors to seq=0).
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import os
import signal
import socket
import stat
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

FLOCK_UNSUPPORTED_ERRNOS = {
    errno.EOPNOTSUPP,
    getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    errno.ENOSYS,
    errno.ENOLCK,
    errno.EINVAL,
    95,  # Linux EOPNOTSUPP literal for cross-OS unit tests on macOS
}


def _local_tmp_root() -> Path:
    """Prefer literal /tmp over TMPDIR so host kernel flocks stay off FUSE mounts."""
    slash_tmp = Path("/tmp")
    if slash_tmp.is_dir() and os.access(str(slash_tmp), os.W_OK | os.X_OK):
        return slash_tmp
    return Path(tempfile.gettempdir())


def _read_boot_id() -> str:
    boot_p = Path("/proc/sys/kernel/random/boot_id")
    try:
        if boot_p.is_file():
            return boot_p.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return ""


def _read_pid_ns() -> str:
    """Return Linux PID namespace inode (e.g. 'pid:[4026531836]') so containers sharing a host kernel boot_id never confuse PID namespaces."""
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return ""


def _read_proc_starttime(pid: int) -> str:
    """Return Linux /proc/<pid>/stat field 22 (starttime) when available."""
    stat_p = Path(f"/proc/{pid}/stat")
    try:
        if stat_p.is_file():
            raw = stat_p.read_text(encoding="utf-8")
            rparen = raw.rfind(")")
            if rparen > 0:
                fields = raw[rparen + 2 :].split()
                if len(fields) >= 20:
                    return fields[19]
    except OSError:
        pass
    return ""


def _is_local_pid_alive(pid: int, expected_starttime: str = "") -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return False
    if expected_starttime:
        cur_st = _read_proc_starttime(pid)
        if cur_st and cur_st != expected_starttime:
            return False
    return True


def _write_atomic_closed(dst: Path, payload: bytes) -> None:
    """Write and close via mkstemp + os.replace so FUSE mounts flush object contents immediately."""
    fd, tmp_s = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
    tmp_p = Path(tmp_s)
    try:
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(payload)
        os.replace(tmp_p, dst)
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
        raise


_STREAM_CHUNK = 4 * 1024 * 1024


def stream_sha256_and_size(path: Path | str) -> tuple[int, str]:
    """Verify regular non-symlink file via lstat and compute (streamed_bytes, sha256) without trusting FUSE getattr st_size."""
    p = Path(path)
    st = os.lstat(p)
    if stat.S_ISDIR(st.st_mode):
        raise IsADirectoryError(errno.EISDIR, f"Expected regular file, got directory: {p}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Expected regular non-symlink file: {p}")
    h = hashlib.sha256()
    total = 0
    fd = os.open(str(p), os.O_RDONLY)
    try:
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            while True:
                chunk = fh.read(_STREAM_CHUNK)
                if not chunk:
                    break
                h.update(chunk)
                total += len(chunk)
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
    return total, h.hexdigest()


def _refresh_fuse_cache_nondestructive(dst_p: Path) -> None:
    """Ask FUSE/VFS to refresh directory attribute and page caches without unlinking or truncating dst_p."""
    try:
        os.listdir(dst_p.parent)
    except OSError:
        pass
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        fd = -1
        try:
            st = os.lstat(dst_p)
            if stat.S_ISREG(st.st_mode):
                fd = os.open(str(dst_p), os.O_RDONLY | nofollow)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass


def _verify_published_stream(
    dst_p: Path,
    exp_len: int,
    exp_sha: str,
    delays: tuple[float, ...],
    *,
    refresh_cache: bool = False,
    fence_fn=None,
) -> tuple[bool, int, str]:
    last_len = -1
    last_sha = ""
    for idx, d in enumerate(delays):
        if fence_fn is not None:
            fence_fn()
        if d > 0.0:
            time.sleep(d)
            if fence_fn is not None:
                fence_fn()
        if refresh_cache and (idx > 0 or d > 0.0):
            _refresh_fuse_cache_nondestructive(dst_p)
        try:
            got_len, got_sha = stream_sha256_and_size(dst_p)
        except FileNotFoundError:
            last_len, last_sha = -1, "<missing>"
            continue
        last_len, last_sha = got_len, got_sha
        if got_len == exp_len and got_sha == exp_sha:
            return True, got_len, got_sha
    return False, last_len, last_sha


def _check_replaceable_destination(dst_p: Path, *, allow_replace_symlink: bool) -> bool:
    """Validate existing destination type before atomic os.replace; returns True iff path existed."""
    try:
        st_dst = os.lstat(dst_p)
    except FileNotFoundError:
        return False
    if stat.S_ISDIR(st_dst.st_mode):
        raise IsADirectoryError(errno.EISDIR, f"Refusing to overwrite directory with file: {dst_p}")
    if stat.S_ISLNK(st_dst.st_mode):
        if not allow_replace_symlink:
            raise RuntimeError(f"Refusing symlink destination path: {dst_p}")
    elif not stat.S_ISREG(st_dst.st_mode):
        raise RuntimeError(f"Refusing non-regular destination path: {dst_p}")
    return True


def _phase2_verify_delays(dst_p: Path, dst_existed: bool) -> tuple[float, ...]:
    base_delays = (0.0, 0.05, 0.15, 0.35)
    if (
        dst_existed
        and os.environ.get("MVE_FAST_FUSE_VERIFY_TEST") != "1"
        and any(dst_p.is_relative_to(prefix) for prefix in os.getenv("MVE_SLOW_FUSE_ROOTS", "").split(os.pathsep) if prefix)
    ):
        return base_delays + (0.75, 1.5) + (2.0,) * 31
    return base_delays


def _resolve_fenced_lease_lock(fence_fn, lease_lock) -> CrossFSLock | None:
    cand = lease_lock
    if cand is None and fence_fn is not None:
        cand = getattr(fence_fn, "__self__", None)
    if isinstance(cand, CrossFSLock) and cand.mode == "lease" and cand._epoch is not None and cand._token:
        return cand
    return None


def _epoch_blob_path(dst_p: Path, epoch: int, seq: int) -> Path:
    return dst_p.parent / f".{dst_p.name}.mve_epoch.{epoch}.{seq}"


def _epoch_commit_path(dst_p: Path, epoch: int, seq: int) -> Path:
    return dst_p.parent / f".{dst_p.name}.mve_commit.{epoch}.{seq}"


def _epoch_aborted_path(dst_p: Path, epoch: int, seq: int) -> Path:
    return dst_p.parent / f".{dst_p.name}.mve_aborted.{epoch}.{seq}"


def _probe_abort_marker_exists(
    ap: Path, *, propagate_io_errors: bool = False, check_cat: bool = False, allow_rename_probe: bool = True
) -> bool:
    import shutil as _shutil, subprocess as _subprocess

    # Never accept a bare lstat/rename positive without non-following regular-file descriptor confirmation,
    # and explicitly reject both directories and symlinks even across stale negative lstat responses!
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    symlink_errnos = {getattr(errno, "ELOOP", 40), getattr(errno, "EMLINK", 31)}
    lstat_err: OSError | None = None
    try:
        st_ap = os.lstat(ap)
        if not stat.S_ISREG(st_ap.st_mode):
            return False
    except FileNotFoundError:
        pass
    except OSError as exc:
        lstat_err = exc
        if propagate_io_errors:
            raise
    try:
        os.readlink(ap)
        return False
    except FileNotFoundError:
        pass
    except OSError as rl_exc:
        if rl_exc.errno != errno.EINVAL:
            if rl_exc.errno in (errno.EISDIR,):
                return False
            if propagate_io_errors:
                raise
    try:
        afd = os.open(str(ap), os.O_RDONLY | nofollow)
        try:
            st_afd = os.fstat(afd)
        finally:
            os.close(afd)
        if not stat.S_ISREG(st_afd.st_mode):
            return False
        try:
            st_post = os.lstat(ap)
            if not stat.S_ISREG(st_post.st_mode) or (st_post.st_dev, st_post.st_ino) != (st_afd.st_dev, st_afd.st_ino):
                return False
        except FileNotFoundError:
            pass
        return True
    except IsADirectoryError:
        return False
    except FileNotFoundError:
        pass
    except OSError as o_exc:
        if o_exc.errno in symlink_errnos:
            return False
        if propagate_io_errors:
            raise
    if check_cat:
        cat_bin = _shutil.which("cat") or "/bin/cat"
        try:
            proc = _subprocess.run(
                [cat_bin, "--", str(ap)],
                env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
                stdout=_subprocess.PIPE,
                stderr=_subprocess.PIPE,
            )
        except OSError:
            if propagate_io_errors:
                raise
            return False
        if proc.returncode == 0:
            try:
                os.readlink(ap)
                return False
            except FileNotFoundError:
                pass
            except OSError as rl2:
                if rl2.errno != errno.EINVAL and propagate_io_errors:
                    raise
            try:
                st_cat = os.lstat(ap)
                if not stat.S_ISREG(st_cat.st_mode):
                    return False
            except FileNotFoundError:
                pass
            except OSError:
                if propagate_io_errors:
                    raise
                return False
            return True
        err_low = (proc.stderr or b"").lower()
        if b"is a directory" in err_low or b"eisdir" in err_low:
            return False
        is_enoent = b"no such file" in err_low or b"enoent" in err_low
        if not is_enoent and propagate_io_errors:
            raise OSError(
                errno.EIO,
                f"Uncertain external abort-marker read on {ap} (rc={proc.returncode}, stderr={proc.stderr!r})",
            )
    elif allow_rename_probe and lstat_err is None:
        try:
            os.rename(ap, ap)
            afd2 = os.open(str(ap), os.O_RDONLY | nofollow)
            try:
                st_afd2 = os.fstat(afd2)
            finally:
                os.close(afd2)
            return stat.S_ISREG(st_afd2.st_mode)
        except (FileNotFoundError, IsADirectoryError):
            pass
        except OSError as o2_exc:
            if o2_exc.errno in symlink_errnos:
                return False
            if propagate_io_errors:
                raise
    return False


def _mark_epoch_seq_aborted(dst_p: Path, epoch: int, seq: int, bp: Path | None, cp: Path | None) -> bool:
    """Revoke uncommitted (epoch, seq) while preserving an occupancy marker (.mve_aborted or bp) so sequence scans stay gap-free."""
    if cp is not None:
        try:
            cp.unlink(missing_ok=True)
        except OSError:
            pass
    ap = _epoch_aborted_path(dst_p, epoch, seq)
    aborted_recorded = False
    try:
        _create_exclusive_closed(ap, b"aborted\n")
        aborted_recorded = True
    except OSError:
        try:
            os.lstat(ap)
            aborted_recorded = True
        except OSError:
            aborted_recorded = False
    if bp is not None and aborted_recorded:
        try:
            bp.unlink(missing_ok=True)
        except OSError:
            pass
    if aborted_recorded:
        return True
    if bp is not None:
        try:
            os.lstat(bp)
            return True
        except OSError:
            pass
    return False


def _highest_valid_epoch_commit(
    dst_p: Path,
    probe_from_epoch: int = 0,
    lock: CrossFSLock | None = None,
    *,
    propagate_io_errors: bool = False,
    require_settled_lock_epochs: bool = False,
    ignore_pending_pair: tuple[int, int] | None = None,
    settled_epoch_floor: int = -1,
    extra_dir_entries: set[str] | list[str] | None = None,
    probe_open_on_missing: bool = False,
) -> tuple[int, int, dict, Path | None] | None:
    """Locate the highest valid committed (epoch, seq) generation for dst_p with sparse-sequence & abort-aware discovery."""
    import re, shutil as _shutil_hd, subprocess as _subprocess_hd

    parent = dst_p.parent
    pat = re.compile(rf"^\.{re.escape(dst_p.name)}\.mve_(commit|aborted|epoch)\.(\d+)\.(\d+)$")
    cand_pairs: set[tuple[int, int]] = set()
    aborted_pairs: set[tuple[int, int]] = set()
    blob_only_pairs: set[tuple[int, int]] = set()
    known_epochs: set[int] = set()
    max_lock_epoch = -1
    max_e_seen = max(0, int(probe_from_epoch))
    max_s_by_e: dict[int, int] = {}

    def _absorb_dir_entry(entry: str) -> None:
        nonlocal max_e_seen
        m = pat.match(entry)
        if m:
            kind, ep_i, sq_i = m.group(1), int(m.group(2)), int(m.group(3))
            known_epochs.add(ep_i)
            if kind == "commit":
                cand_pairs.add((ep_i, sq_i))
            elif kind == "aborted":
                # Never exclude a candidate on an unverified listing entry alone (defeats stale-positive ghost abort names)!
                ap_chk = _epoch_aborted_path(dst_p, ep_i, sq_i)
                if _probe_abort_marker_exists(ap_chk, propagate_io_errors=propagate_io_errors, check_cat=True):
                    aborted_pairs.add((ep_i, sq_i))
            else:
                blob_only_pairs.add((ep_i, sq_i))
            if ep_i > max_e_seen:
                max_e_seen = ep_i
            if sq_i > max_s_by_e.get(ep_i, -1):
                max_s_by_e[ep_i] = sq_i

    if extra_dir_entries:
        for _ext_e in extra_dir_entries:
            _absorb_dir_entry(str(_ext_e))
    try:
        for entry in os.listdir(parent):
            _absorb_dir_entry(entry)
    except OSError as exc:
        if propagate_io_errors and exc.errno != errno.ENOENT:
            raise
    if probe_open_on_missing:
        try:
            with os.scandir(parent) as _it_hd:
                for _de_hd in _it_hd:
                    _absorb_dir_entry(_de_hd.name)
        except OSError as exc:
            if propagate_io_errors and exc.errno != errno.ENOENT:
                raise
        _find_bin = _shutil_hd.which("find") or "/usr/bin/find"
        if os.path.isfile(_find_bin):
            _fp_hd = _subprocess_hd.run(
                [_find_bin, str(parent), "-mindepth", "1", "-maxdepth", "1", "-print0"],
                env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
                capture_output=True,
            )
            if _fp_hd.returncode == 0:
                for _raw_fe in _fp_hd.stdout.split(b"\0"):
                    if _raw_fe:
                        _absorb_dir_entry(os.path.basename(os.fsdecode(_raw_fe)))
            elif propagate_io_errors and not (b"No such file" in _fp_hd.stderr and not os.path.lexists(parent)):
                raise OSError(errno.EIO, f"find traversal failed on {parent}: rc={_fp_hd.returncode}")

    if lock is not None:
        e_cur = 0
        miss_streak = 0
        while miss_streak < 8 or e_cur <= max_e_seen + 8:
            has_slot_e = False
            has_done_e = False
            try:
                os.lstat(lock._slot_path(e_cur))
                has_slot_e = True
            except FileNotFoundError:
                pass
            except OSError as exc:
                if propagate_io_errors:
                    raise exc
            try:
                os.lstat(lock._done_path(e_cur))
                has_done_e = True
            except FileNotFoundError:
                pass
            except OSError as exc:
                if propagate_io_errors:
                    raise exc
            if has_slot_e or has_done_e:
                known_epochs.add(e_cur)
                if has_slot_e and e_cur > max_lock_epoch:
                    max_lock_epoch = e_cur
                if has_done_e and (e_cur + 1) > max_lock_epoch:
                    # .done.<e_cur> closes epoch e_cur for successor epoch (e_cur + 1)
                    if has_slot_e and e_cur > max_lock_epoch:
                        max_lock_epoch = e_cur
                if e_cur > max_e_seen:
                    max_e_seen = e_cur
                miss_streak = 0
            else:
                miss_streak += 1
            e_cur += 1

    # Probe all candidate epochs with wide sparse-sequence tolerance (64 consecutive empty slots on known/nearby epochs).
    ep_cursor = max(0, int(probe_from_epoch))
    ep_miss_after_max = 0
    while ep_cursor <= max_e_seen or ep_miss_after_max < 12:
        found_in_epoch = False
        sq_probe = 0
        sq_miss = 0
        sq_floor = max_s_by_e.get(ep_cursor, -1)
        is_known_or_near = (ep_cursor in known_epochs) or (ep_cursor <= max_e_seen + 2)
        while sq_probe <= sq_floor or sq_miss < (64 if (is_known_or_near or found_in_epoch) else 8):
            cp = _epoch_commit_path(dst_p, ep_cursor, sq_probe)
            ap = _epoch_aborted_path(dst_p, ep_cursor, sq_probe)
            bp = _epoch_blob_path(dst_p, ep_cursor, sq_probe)
            hit_cp = False
            hit_ap = False
            hit_bp = False
            if _probe_abort_marker_exists(ap, propagate_io_errors=propagate_io_errors, allow_rename_probe=False):
                aborted_pairs.add((ep_cursor, sq_probe))
                found_in_epoch = True
                hit_ap = True
            try:
                os.lstat(cp)
                if not hit_ap:
                    cand_pairs.add((ep_cursor, sq_probe))
                found_in_epoch = True
                hit_cp = True
            except FileNotFoundError:
                if probe_open_on_missing:
                    try:
                        _cfd_p = os.open(str(cp), os.O_RDONLY)
                        os.close(_cfd_p)
                        if not hit_ap:
                            cand_pairs.add((ep_cursor, sq_probe))
                        found_in_epoch = True
                        hit_cp = True
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        if propagate_io_errors:
                            raise exc
            except OSError as exc:
                if propagate_io_errors:
                    raise exc
            if not hit_cp and not hit_ap:
                try:
                    os.lstat(bp)
                    blob_only_pairs.add((ep_cursor, sq_probe))
                    found_in_epoch = True
                    hit_bp = True
                except FileNotFoundError:
                    if probe_open_on_missing or propagate_io_errors:
                        try:
                            _bfd_p = os.open(str(bp), os.O_RDONLY)
                            os.close(_bfd_p)
                            blob_only_pairs.add((ep_cursor, sq_probe))
                            found_in_epoch = True
                            hit_bp = True
                        except FileNotFoundError:
                            pass
                        except OSError as exc:
                            if propagate_io_errors:
                                raise exc
                except OSError as exc:
                    if propagate_io_errors:
                        raise exc
            if hit_cp or hit_ap or hit_bp:
                sq_miss = 0
            else:
                sq_miss += 1
            sq_probe += 1
        if found_in_epoch:
            known_epochs.add(ep_cursor)
            if ep_cursor > max_e_seen:
                max_e_seen = ep_cursor
            ep_miss_after_max = 0
        elif ep_cursor > max_e_seen:
            ep_miss_after_max += 1
        ep_cursor += 1

    # Discover any durable epoch-pruning floor markers (.mve_pruned_below.<K>).
    pruned_pfx = f".{dst_p.name}.mve_pruned_below."
    max_pruned_below = -1
    try:
        for nm_p in os.listdir(dst_p.parent):
            if nm_p.startswith(pruned_pfx):
                t_p = nm_p[len(pruned_pfx) :]
                if t_p.isdigit():
                    max_pruned_below = max(max_pruned_below, int(t_p))
    except OSError as exc:
        if propagate_io_errors and exc.errno != errno.ENOENT:
            raise
    for ep_p in range(0, max(max_e_seen, max_lock_epoch, 0) + 4):
        try:
            os.lstat(dst_p.parent / f"{pruned_pfx}{ep_p}")
            max_pruned_below = max(max_pruned_below, ep_p)
        except FileNotFoundError:
            pass
        except OSError:
            if propagate_io_errors:
                raise

    winner: tuple[int, int, dict, Path | None] | None = None
    for ep_i, sq_i in sorted(cand_pairs - aborted_pairs, reverse=True):
        cp = _epoch_commit_path(dst_p, ep_i, sq_i)
        bp = _epoch_blob_path(dst_p, ep_i, sq_i)
        ap = _epoch_aborted_path(dst_p, ep_i, sq_i)
        # Always verify abort-marker absence across metadata, descriptor, rename, and external cat before trusting ANY commit!
        try:
            if _probe_abort_marker_exists(ap, propagate_io_errors=propagate_io_errors, check_cat=True):
                aborted_pairs.add((ep_i, sq_i))
                continue
        except OSError:
            if propagate_io_errors:
                raise
            continue

        import shutil as _shutil_c, subprocess as _subprocess_c

        def _reject_or_skip_commit(reason: str) -> bool:
            if _probe_abort_marker_exists(ap, propagate_io_errors=propagate_io_errors, check_cat=True):
                aborted_pairs.add((ep_i, sq_i))
                return True
            if propagate_io_errors:
                raise OSError(errno.EIO, reason)
            return True

        try:
            raw_cp_py = cp.read_bytes()
            if propagate_io_errors:
                cat_bin_c = _shutil_c.which("cat") or "/bin/cat"
                try:
                    raw_cp_cat = _subprocess_c.check_output(
                        [cat_bin_c, "--", str(cp)],
                        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
                        stderr=_subprocess_c.DEVNULL,
                    )
                except _subprocess_c.CalledProcessError as cpe:
                    if not os.path.lexists(cp):
                        raise FileNotFoundError(errno.ENOENT, "missing commit", str(cp)) from cpe
                    raise OSError(errno.EIO, f"External cat read failed on commit {cp}: rc={cpe.returncode}") from cpe
                if raw_cp_py != raw_cp_cat:
                    _reject_or_skip_commit(f"Inconsistent commit metadata read on {cp}")
                    continue
            try:
                rec = json.loads(raw_cp_py.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as dec_exc:
                _reject_or_skip_commit(f"Malformed or truncated commit JSON in {cp}: {dec_exc}")
                continue
            if (
                not isinstance(rec, dict)
                or type(rec.get("epoch")) is not int
                or type(rec.get("seq")) is not int
                or rec.get("epoch") != ep_i
                or rec.get("seq") != sq_i
                or not isinstance(rec.get("token"), str)
                or not rec["token"]
                or ("deleted" in rec and type(rec.get("deleted")) is not bool)
                or type(rec.get("len")) is not int
                or rec["len"] < 0
                or type(rec.get("sha256")) is not str
                or len(rec["sha256"]) != 64
            ):
                _reject_or_skip_commit(f"Invalid commit generation identity or mandatory schema in {cp}")
                continue
            if rec.get("deleted") is True:
                if _probe_abort_marker_exists(ap, propagate_io_errors=propagate_io_errors, check_cat=True):
                    aborted_pairs.add((ep_i, sq_i))
                    continue
                exp_del_b = b"DELETE\n"
                exp_del_sha = hashlib.sha256(exp_del_b).hexdigest()
                if rec["len"] != len(exp_del_b) or rec["sha256"] != exp_del_sha:
                    _reject_or_skip_commit(f"Non-canonical deletion witness metadata in {cp}")
                    continue
                b_len_d, b_sha_d = stream_sha256_and_size(bp)
                if b_len_d != rec["len"] or b_sha_d != rec["sha256"]:
                    _reject_or_skip_commit(
                        f"Incomplete or corrupt deletion witness {bp} for committed deletion {(ep_i, sq_i)}"
                    )
                    continue
                winner = (ep_i, sq_i, rec, None)
                break
            b_len, b_sha = stream_sha256_and_size(bp)
            if b_len == rec["len"] and b_sha == rec["sha256"]:
                winner = (ep_i, sq_i, rec, bp)
                break
            _reject_or_skip_commit(
                f"Incomplete or corrupt payload blob {bp} for committed generation {(ep_i, sq_i)}"
            )
            continue
        except FileNotFoundError as fnf_exc:
            # Because we scan (ep_i, sq_i) in strict descending order and break on the first valid winner,
            # reaching ep_i proves NO valid winner above ep_i was visible; therefore an un-aborted candidate
            # raising ENOENT on cp or bp MUST unconditionally raise fnf_exc under propagate_io_errors=True!
            is_now_aborted = _probe_abort_marker_exists(ap, propagate_io_errors=propagate_io_errors, check_cat=True)
            if is_now_aborted:
                aborted_pairs.add((ep_i, sq_i))
                continue
            if propagate_io_errors:
                raise fnf_exc
            continue
        except OSError:
            if propagate_io_errors:
                raise
            continue
        except Exception as exc:
            _reject_or_skip_commit(f"Unexpected commit metadata parse failure on {cp}: {exc}")
            continue

    if propagate_io_errors:
        win_ep = winner[0] if winner is not None else -1
        if max_pruned_below >= 0 and win_ep < max_pruned_below:
            raise FileNotFoundError(
                errno.ENOENT,
                f"Missing committed generation >= pruned floor {max_pruned_below} (observed {win_ep}) on {dst_p}",
            )
        win_pair = (winner[0], winner[1]) if winner is not None else (-1, -1)
        # Unresolved successor payload blobs MUST unconditionally prevent accepting an empty or older winner across all retries!
        # Exclude ONLY the exact pending pair being written (never raising win_pair floor above intermediate deletions!).
        unresolved_blobs = [
            pair
            for pair in (blob_only_pairs - aborted_pairs - cand_pairs)
            if pair > win_pair and pair != ignore_pending_pair and pair[0] >= probe_from_epoch
        ]
        if unresolved_blobs:
            raise FileNotFoundError(
                errno.ENOENT,
                f"Negative commit lookup alongside active epoch payload blob(s) {sorted(unresolved_blobs)} for {dst_p}",
            )
        own_ep_floor = max(
            int(probe_from_epoch),
            int(settled_epoch_floor),
            ignore_pending_pair[0] if ignore_pending_pair is not None else -1,
        )
        if require_settled_lock_epochs and max_lock_epoch > max(win_ep, own_ep_floor):
            raise FileNotFoundError(
                errno.ENOENT,
                f"Successor lease slot {max_lock_epoch} active without visible commit above {win_ep} for {dst_p}",
            )
    return winner


def _next_monotonic_epoch_seq(dst_p: Path, my_epoch: int, lock: CrossFSLock) -> int:
    import re

    dst_key = os.path.abspath(str(dst_p))
    seq_map: dict[tuple[int, str], int] = getattr(lock, "_epoch_pub_seqs", None)  # type: ignore[assignment]
    if seq_map is None:
        seq_map = {}
        setattr(lock, "_epoch_pub_seqs", seq_map)
    next_seq = seq_map.get((my_epoch, dst_key), 0)
    pat = re.compile(rf"^\.{re.escape(dst_p.name)}\.mve_(?:commit|epoch|aborted)\.{my_epoch}\.(\d+)$")
    try:
        for entry in os.listdir(dst_p.parent):
            m = pat.match(entry)
            if m:
                cand_s = int(m.group(1)) + 1
                if cand_s > next_seq:
                    next_seq = cand_s
    except OSError:
        pass
    while (
        _epoch_commit_path(dst_p, my_epoch, next_seq).exists()
        or _epoch_blob_path(dst_p, my_epoch, next_seq).exists()
        or _epoch_aborted_path(dst_p, my_epoch, next_seq).exists()
    ):
        next_seq += 1
    return next_seq


def _stage_and_commit_epoch_generation_bytes(
    dst_p: Path, payload: bytes, exp_len: int, exp_sha: str, lock: CrossFSLock, fence_fn
) -> tuple[int, int, Path, Path]:
    my_epoch = int(lock._epoch)  # type: ignore[arg-type]
    my_tok = str(lock._token)
    seq_map: dict[tuple[int, str], int] = getattr(lock, "_epoch_pub_seqs", None)  # type: ignore[assignment]
    if seq_map is None:
        seq_map = {}
        setattr(lock, "_epoch_pub_seqs", seq_map)
    dst_key = os.path.abspath(str(dst_p))
    while True:
        seq = _next_monotonic_epoch_seq(dst_p, my_epoch, lock)
        bp = _epoch_blob_path(dst_p, my_epoch, seq)
        cp = _epoch_commit_path(dst_p, my_epoch, seq)
        try:
            fd = os.open(str(bp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
            continue
        except OSError:
            try:
                os.lstat(bp)
            except OSError:
                pass
            if _mark_epoch_seq_aborted(dst_p, my_epoch, seq, None, None):
                seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
            raise
        try:
            with os.fdopen(fd, "wb") as wfh:
                fd = -1
                wfh.write(payload)
        except BaseException:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if _mark_epoch_seq_aborted(dst_p, my_epoch, seq, bp, None):
                seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
            raise
        break
    try:
        if fence_fn is not None:
            fence_fn()
        else:
            lock.assert_active()
        latest = _highest_valid_epoch_commit(
            dst_p, my_epoch, lock=lock, propagate_io_errors=True, ignore_pending_pair=(my_epoch, seq)
        )
        if latest is not None and (latest[0], latest[1]) > (my_epoch, seq):
            raise RuntimeError(f"FUSE lease superseded by committed epoch {latest[0]} > {my_epoch} on {dst_p}")
        meta = (
            json.dumps({"epoch": my_epoch, "seq": seq, "token": my_tok, "len": exp_len, "sha256": exp_sha}) + "\n"
        ).encode("utf-8")
        if not _create_exclusive_closed(cp, meta):
            raise RuntimeError(f"Concurrent epoch commit collision on {cp}")
        if fence_fn is not None:
            fence_fn()
        else:
            lock.assert_active()
        seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
        setattr(lock, "_epoch_pub_seqs", seq_map)
        return my_epoch, seq, bp, cp
    except BaseException:
        if _mark_epoch_seq_aborted(dst_p, my_epoch, seq, bp, cp):
            seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
        raise


def _stage_and_commit_epoch_generation_file(
    src_p: Path, dst_p: Path, exp_len: int, exp_sha: str, lock: CrossFSLock, fence_fn
) -> tuple[int, int, Path, Path]:
    my_epoch = int(lock._epoch)  # type: ignore[arg-type]
    my_tok = str(lock._token)
    seq_map: dict[tuple[int, str], int] = getattr(lock, "_epoch_pub_seqs", None)  # type: ignore[assignment]
    if seq_map is None:
        seq_map = {}
        setattr(lock, "_epoch_pub_seqs", seq_map)
    dst_key = os.path.abspath(str(dst_p))
    while True:
        seq = _next_monotonic_epoch_seq(dst_p, my_epoch, lock)
        bp = _epoch_blob_path(dst_p, my_epoch, seq)
        cp = _epoch_commit_path(dst_p, my_epoch, seq)
        try:
            fd = os.open(str(bp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
            continue
        except OSError:
            try:
                os.lstat(bp)
            except OSError:
                pass
            if _mark_epoch_seq_aborted(dst_p, my_epoch, seq, None, None):
                seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
            raise
        h = hashlib.sha256()
        written = 0
        try:
            with open(src_p, "rb") as rfh, os.fdopen(fd, "wb") as wfh:
                fd = -1
                while True:
                    chunk = rfh.read(_STREAM_CHUNK)
                    if not chunk:
                        break
                    wfh.write(chunk)
                    h.update(chunk)
                    written += len(chunk)
            if written != exp_len or h.hexdigest() != exp_sha:
                raise RuntimeError(f"Source file mutated during epoch generation copy: {src_p}")
        except BaseException:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if _mark_epoch_seq_aborted(dst_p, my_epoch, seq, bp, None):
                seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
            raise
        break
    try:
        if fence_fn is not None:
            fence_fn()
        else:
            lock.assert_active()
        latest = _highest_valid_epoch_commit(
            dst_p, my_epoch, lock=lock, propagate_io_errors=True, ignore_pending_pair=(my_epoch, seq)
        )
        if latest is not None and (latest[0], latest[1]) > (my_epoch, seq):
            raise RuntimeError(f"FUSE lease superseded by committed epoch {latest[0]} > {my_epoch} on {dst_p}")
        meta = (
            json.dumps({"epoch": my_epoch, "seq": seq, "token": my_tok, "len": exp_len, "sha256": exp_sha}) + "\n"
        ).encode("utf-8")
        if not _create_exclusive_closed(cp, meta):
            raise RuntimeError(f"Concurrent epoch commit collision on {cp}")
        if fence_fn is not None:
            fence_fn()
        else:
            lock.assert_active()
        seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
        setattr(lock, "_epoch_pub_seqs", seq_map)
        return my_epoch, seq, bp, cp
    except BaseException:
        if _mark_epoch_seq_aborted(dst_p, my_epoch, seq, bp, cp):
            seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
        raise


def _is_epoch_pair_aborted(
    dst_p: Path, epoch: int, seq: int, *, check_cat: bool = False, propagate_io_errors: bool = False
) -> bool:
    return _probe_abort_marker_exists(
        _epoch_aborted_path(dst_p, epoch, seq), propagate_io_errors=propagate_io_errors, check_cat=check_cat
    )


def _same_winner_identity(
    cand: tuple[int, int, dict, Path | None] | None,
    win_e: int,
    win_s: int,
    win_rec: dict,
) -> bool:
    if cand is None or (cand[0], cand[1]) != (win_e, win_s):
        return False
    c_rec = cand[2]
    return (
        bool(c_rec.get("deleted")) == bool(win_rec.get("deleted"))
        and c_rec.get("token") == win_rec.get("token")
        and c_rec.get("sha256") == win_rec.get("sha256")
        and c_rec.get("len") == win_rec.get("len")
    )


def _heal_destination_to_winner_after_fenced_replace(
    dst_p: Path,
    my_epoch: int,
    my_seq: int,
    bp: Path | None,
    cp: Path | None,
    lock: CrossFSLock | None = None,
    known_winner: tuple[int, int, dict, Path | None] | None = None,
    had_prior_dest: bool = True,
    expect_unversioned_base: bool = False,
    expect_unversioned_raw: bool = False,
    canonical_mutated: bool = True,
    unlink_on_empty: bool = True,
    failed_cand_sig: tuple[int, str] | None = None,
    cand_ident: tuple[int, int] | None = None,
) -> None:
    """Revoke failed/expired generation and converge dst_p to the highest remaining valid generation (older or newer)."""
    my_pair = (my_epoch, my_seq)
    _mark_epoch_seq_aborted(dst_p, my_epoch, my_seq, bp, cp)

    rec_lock: CrossFSLock | None = None
    if lock is not None:
        try:
            rec_lock = CrossFSLock(
                lock.lock_path,
                timeout_sec=min(0.6, max(0.08, 0.5 * lock.stale_lease_sec)),
                stale_lease_sec=lock.stale_lease_sec,
                heartbeat_sec=lock.heartbeat_sec,
            ).acquire(start_heartbeat=False)
        except Exception:
            rec_lock = None

    rec_ep = int(rec_lock._epoch) if (rec_lock is not None and rec_lock._epoch is not None) else -1
    eff_settled_floor = max(my_epoch, rec_ep)
    last_heal_err: OSError | None = None
    highest_seen_winner: tuple[int, int, dict, Path | None] | None = (
        known_winner if (known_winner is not None and (known_winner[0], known_winner[1]) != my_pair) else None
    )
    empty_confirm_streak = 0
    granted_unv_budget = False
    raw_restored_ok = False
    raw_rename_attempted = False
    max_attempts = 16
    attempt = 0
    try:
        while attempt < max_attempts:
            fd = -1
            heal_tmp: Path | None = None
            settled_req = attempt < max_attempts - 2
            cur_attempt = attempt
            attempt += 1
            try:
                # Re-ensure our failed generation has an abort marker if an earlier abort attempt hit transient EIO.
                if not _is_epoch_pair_aborted(dst_p, my_epoch, my_seq):
                    _mark_epoch_seq_aborted(dst_p, my_epoch, my_seq, bp, cp)
                _refresh_fuse_cache_nondestructive(dst_p)
                if highest_seen_winner is not None and (
                    (highest_seen_winner[0], highest_seen_winner[1]) == my_pair
                    or _is_epoch_pair_aborted(dst_p, highest_seen_winner[0], highest_seen_winner[1])
                ):
                    highest_seen_winner = None

                winner = _highest_valid_epoch_commit(
                    dst_p,
                    0,
                    lock=lock,
                    propagate_io_errors=True,
                    require_settled_lock_epochs=settled_req,
                    ignore_pending_pair=my_pair,
                    settled_epoch_floor=eff_settled_floor,
                )
                if winner is not None and (winner[0], winner[1]) == my_pair:
                    _mark_epoch_seq_aborted(dst_p, my_epoch, my_seq, bp, cp)
                    raise OSError(errno.EIO, f"Revoked generation {my_pair} remained un-aborted on {dst_p}")

                if highest_seen_winner is not None and _is_epoch_pair_aborted(dst_p, highest_seen_winner[0], highest_seen_winner[1]):
                    highest_seen_winner = None

                if winner is not None and (
                    highest_seen_winner is None or (winner[0], winner[1]) >= (highest_seen_winner[0], highest_seen_winner[1])
                ):
                    highest_seen_winner = winner
                elif highest_seen_winner is not None:
                    raise FileNotFoundError(
                        errno.ENOENT,
                        f"Transient negative commit read below previously observed winner "
                        f"{(highest_seen_winner[0], highest_seen_winner[1])} on {dst_p}",
                    )

                if winner is None:
                    empty_confirm_streak += 1
                    if empty_confirm_streak < 3 and attempt < max_attempts:
                        time.sleep(0.012)
                        continue
                    unv_p = dst_p.parent / f".{dst_p.name}.mve_unversioned_base"
                    unv_raw_p = dst_p.parent / f".{dst_p.name}.mve_unversioned_raw"
                    has_unv_file = expect_unversioned_base or expect_unversioned_raw
                    if not has_unv_file:
                        for cand_u in (unv_p, unv_raw_p):
                            try:
                                os.lstat(cand_u)
                                has_unv_file = True
                                break
                            except FileNotFoundError:
                                pass
                    if has_unv_file:
                        if not granted_unv_budget:
                            granted_unv_budget = True
                            max_attempts = min(30, max(max_attempts, attempt + 6))
                        unv_payload: bytes | None = None
                        if expect_unversioned_base or os.path.lexists(unv_p):
                            raw_unv = unv_p.read_bytes()
                            nl_u = raw_unv.find(b"\n")
                            if nl_u > 0:
                                try:
                                    u_meta = json.loads(raw_unv[:nl_u].decode("utf-8"))
                                except ValueError:
                                    u_meta = None
                                u_body = raw_unv[nl_u + 1 :]
                                if (
                                    isinstance(u_meta, dict)
                                    and u_meta.get("len") == len(u_body)
                                    and hashlib.sha256(u_body).hexdigest() == u_meta.get("sha256")
                                ):
                                    unv_payload = u_body
                            if unv_payload is None:
                                raise OSError(errno.EIO, f"Truncated or invalid unversioned baseline read on {unv_p}")

                        raw_is_reg = False
                        if not raw_restored_ok:
                            try:
                                st_ur = os.lstat(unv_raw_p)
                                if stat.S_ISREG(st_ur.st_mode):
                                    raw_is_reg = True
                            except FileNotFoundError:
                                raw_still_on_backend = False
                                for _raw_pm in ("open", "rename"):
                                    try:
                                        if _raw_pm == "open":
                                            _rfd_u = os.open(str(unv_raw_p), os.O_RDONLY)
                                            os.close(_rfd_u)
                                        else:
                                            os.rename(unv_raw_p, unv_raw_p)
                                        raw_still_on_backend = True
                                        break
                                    except FileNotFoundError:
                                        pass
                                if raw_still_on_backend:
                                    raw_is_reg = True
                                else:
                                    dst_still_on_backend = False
                                    try:
                                        os.rename(dst_p, dst_p)
                                        dst_still_on_backend = True
                                    except FileNotFoundError:
                                        dst_still_on_backend = False
                                    except OSError:
                                        dst_still_on_backend = os.path.lexists(dst_p)
                                    if raw_rename_attempted and dst_still_on_backend:
                                        # Verify dst_p does NOT still hold the failed candidate bytes, and attempt direct
                                        # cross-path rename unv_raw_p -> dst_p (which succeeds on backend even when lstat/self-rename are negative)!
                                        dst_matches_failed_cand = False
                                        if failed_cand_sig is not None:
                                            try:
                                                d_l, d_s = stream_sha256_and_size(dst_p)
                                                if (d_l, d_s) == failed_cand_sig and (
                                                    unv_payload is None
                                                    or (len(unv_payload), hashlib.sha256(unv_payload).hexdigest()) != failed_cand_sig
                                                ):
                                                    dst_matches_failed_cand = True
                                            except FileNotFoundError:
                                                dst_still_on_backend = False
                                        if dst_matches_failed_cand:
                                            os.rename(unv_raw_p, dst_p)
                                            raw_restored_ok = True
                                        elif dst_still_on_backend:
                                            try:
                                                os.rename(unv_raw_p, dst_p)
                                                raw_restored_ok = True
                                            except FileNotFoundError:
                                                raw_restored_ok = True
                                    elif not canonical_mutated and dst_still_on_backend:
                                        # Pre-mutation os.rename(dst_p, unv_raw_p) failed without moving dst_p!
                                        raw_restored_ok = True
                                    elif expect_unversioned_raw:
                                        # Attempt direct cross-path rename before raising retry EIO in case only metadata lookups are negative!
                                        if not os.path.lexists(unv_p) or unv_payload is not None:
                                            try:
                                                os.rename(unv_raw_p, dst_p)
                                                raw_restored_ok = True
                                            except FileNotFoundError:
                                                raise OSError(errno.EIO, f"Transient missing raw unversioned baseline {unv_raw_p}")
                                        else:
                                            raise OSError(errno.EIO, f"Transient missing raw unversioned baseline {unv_raw_p}")

                        recheck_unv = _highest_valid_epoch_commit(
                            dst_p,
                            0,
                            lock=lock,
                            propagate_io_errors=True,
                            require_settled_lock_epochs=settled_req,
                            ignore_pending_pair=my_pair,
                            settled_epoch_floor=eff_settled_floor,
                        )
                        if recheck_unv is not None and (recheck_unv[0], recheck_unv[1]) != my_pair:
                            highest_seen_winner = recheck_unv
                            empty_confirm_streak = 0
                            max_attempts = min(30, max(max_attempts, attempt + 4))
                            continue

                        restored_from_raw = raw_restored_ok
                        if not restored_from_raw and raw_is_reg:
                            # Restore the untouched authoritative backend object from unv_raw_p without trusting cached reads!
                            _no_link_errs = {
                                errno.EXDEV,
                                errno.EPERM,
                                errno.EACCES,
                                getattr(errno, "EOPNOTSUPP", 95),
                                getattr(errno, "ENOTSUP", 95),
                                getattr(errno, "ENOSYS", 38),
                            }
                            lnk_tmp = dst_p.parent / f".{dst_p.name}.unv_lnk.{os.getpid()}.{attempt}"
                            try:
                                lnk_tmp.unlink(missing_ok=True)
                            except OSError:
                                pass
                            try:
                                os.link(unv_raw_p, lnk_tmp)
                                heal_tmp = lnk_tmp
                                os.replace(heal_tmp, dst_p)
                                heal_tmp = None
                                restored_from_raw = True
                                raw_restored_ok = True
                            except OSError as lk_exc:
                                try:
                                    lnk_tmp.unlink(missing_ok=True)
                                except OSError:
                                    pass
                                heal_tmp = None
                                if lk_exc.errno not in _no_link_errs:
                                    raise
                                raw_rename_attempted = True
                                os.rename(unv_raw_p, dst_p)
                                restored_from_raw = True
                                raw_restored_ok = True

                        if not restored_from_raw:
                            if unv_payload is None:
                                raise OSError(errno.EIO, f"No unversioned baseline payload available for {dst_p}")
                            fd, tmp_u = tempfile.mkstemp(prefix=f".{dst_p.name}.tmp.", dir=str(dst_p.parent))
                            heal_tmp = Path(tmp_u)
                            with os.fdopen(fd, "wb") as ufh:
                                fd = -1
                                ufh.write(unv_payload)
                            os.replace(heal_tmp, dst_p)
                            heal_tmp = None
                        last_heal_err = None
                        restart_after_unv = False
                        for confirm_idx in range(3):
                            if confirm_idx > 0:
                                time.sleep(0.01)
                            _refresh_fuse_cache_nondestructive(dst_p)
                            after_unv = _highest_valid_epoch_commit(
                                dst_p,
                                0,
                                lock=lock,
                                propagate_io_errors=True,
                                require_settled_lock_epochs=settled_req,
                                ignore_pending_pair=my_pair,
                                settled_epoch_floor=eff_settled_floor,
                            )
                            if after_unv is not None and (after_unv[0], after_unv[1]) != my_pair:
                                highest_seen_winner = after_unv
                                empty_confirm_streak = 0
                                max_attempts = min(30, max(max_attempts, attempt + 4))
                                restart_after_unv = True
                                break
                        if restart_after_unv:
                            continue
                        return
                    if not had_prior_dest and unlink_on_empty and canonical_mutated:
                        recheck_empty = _highest_valid_epoch_commit(
                            dst_p,
                            0,
                            lock=lock,
                            propagate_io_errors=True,
                            require_settled_lock_epochs=settled_req,
                            ignore_pending_pair=my_pair,
                            settled_epoch_floor=eff_settled_floor,
                        )
                        if recheck_empty is not None and (recheck_empty[0], recheck_empty[1]) != my_pair:
                            highest_seen_winner = recheck_empty
                            empty_confirm_streak = 0
                            max_attempts = min(30, max(max_attempts, attempt + 4))
                            continue
                        can_unl_empty = True
                        try:
                            st_emp = os.lstat(dst_p)
                            if (cand_ident is not None and (st_emp.st_dev, st_emp.st_ino) != cand_ident) or (
                                lock is not None and lock.is_fenced
                            ):
                                guard_emp = _highest_valid_epoch_commit(
                                    dst_p,
                                    0,
                                    lock=lock,
                                    propagate_io_errors=True,
                                    require_settled_lock_epochs=settled_req,
                                    ignore_pending_pair=my_pair,
                                    settled_epoch_floor=eff_settled_floor,
                                    probe_open_on_missing=True,
                                )
                                if (guard_emp is not None and (guard_emp[0], guard_emp[1]) != my_pair) or (
                                    cand_ident is not None and (st_emp.st_dev, st_emp.st_ino) != cand_ident
                                ):
                                    if guard_emp is not None and (guard_emp[0], guard_emp[1]) != my_pair:
                                        highest_seen_winner = guard_emp
                                        empty_confirm_streak = 0
                                        max_attempts = min(30, max(max_attempts, attempt + 4))
                                        continue
                                    can_unl_empty = False
                        except FileNotFoundError:
                            can_unl_empty = False
                        if can_unl_empty:
                            try:
                                os.unlink(dst_p)
                            except FileNotFoundError:
                                pass
                        last_heal_err = None
                        restart_after_empty = False
                        for confirm_idx in range(3):
                            if confirm_idx > 0:
                                time.sleep(0.01)
                            _refresh_fuse_cache_nondestructive(dst_p)
                            after_empty = _highest_valid_epoch_commit(
                                dst_p,
                                0,
                                lock=lock,
                                propagate_io_errors=True,
                                require_settled_lock_epochs=settled_req,
                                ignore_pending_pair=my_pair,
                                settled_epoch_floor=eff_settled_floor,
                            )
                            if after_empty is not None and (after_empty[0], after_empty[1]) != my_pair:
                                highest_seen_winner = after_empty
                                empty_confirm_streak = 0
                                max_attempts = min(30, max(max_attempts, attempt + 4))
                                restart_after_empty = True
                                break
                        if restart_after_empty:
                            continue
                    return

                empty_confirm_streak = 0
                win_e, win_s, win_rec, win_bp = winner
                if _is_epoch_pair_aborted(dst_p, win_e, win_s):
                    highest_seen_winner = None
                    continue

                if win_rec.get("deleted") is True or win_bp is None:
                    if _is_epoch_pair_aborted(dst_p, win_e, win_s, check_cat=True, propagate_io_errors=True):
                        highest_seen_winner = None
                        continue
                    recheck_del = _highest_valid_epoch_commit(
                        dst_p,
                        0,
                        lock=lock,
                        propagate_io_errors=True,
                        require_settled_lock_epochs=settled_req,
                        ignore_pending_pair=my_pair,
                        settled_epoch_floor=eff_settled_floor,
                        probe_open_on_missing=True,
                    )
                    if _is_epoch_pair_aborted(dst_p, win_e, win_s, check_cat=True, propagate_io_errors=True) or not _same_winner_identity(recheck_del, win_e, win_s, win_rec):
                        if _is_epoch_pair_aborted(dst_p, win_e, win_s, check_cat=True, propagate_io_errors=True):
                            highest_seen_winner = (
                                recheck_del
                                if (recheck_del is not None and (recheck_del[0], recheck_del[1]) != my_pair)
                                else None
                            )
                            continue
                        if recheck_del is not None and (recheck_del[0], recheck_del[1]) > (win_e, win_s):
                            highest_seen_winner = recheck_del
                            continue
                        raise FileNotFoundError(
                            errno.ENOENT,
                            f"Pre-unlink recheck changed/lost un-aborted winner {(win_e, win_s)} -> "
                            f"{None if recheck_del is None else (recheck_del[0], recheck_del[1])} on {dst_p}",
                        )
                    restart_after_del = False
                    for _h_unl in range(4):
                        if _h_unl > 0:
                            mid_del = _highest_valid_epoch_commit(
                                dst_p,
                                0,
                                lock=lock,
                                propagate_io_errors=True,
                                require_settled_lock_epochs=settled_req,
                                ignore_pending_pair=my_pair,
                                settled_epoch_floor=eff_settled_floor,
                                probe_open_on_missing=True,
                            )
                            if _is_epoch_pair_aborted(dst_p, win_e, win_s, check_cat=True, propagate_io_errors=True) or not _same_winner_identity(
                                mid_del, win_e, win_s, win_rec
                            ):
                                highest_seen_winner = (
                                    mid_del if (mid_del is not None and (mid_del[0], mid_del[1]) != my_pair) else None
                                )
                                restart_after_del = True
                                break
                        # Final non-interrupted inode & fence sandwich immediately before os.unlink(dst_p):
                        # verify fence before and after descriptor fstat so a pause on any metadata check never deletes a successor!
                        _pre_fenced = bool(lock is not None and lock.is_fenced)
                        st_pre_u = None
                        st_fd_u = None
                        try:
                            st_pre_u = os.lstat(dst_p)
                            _ufd_g = os.open(str(dst_p), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                            try:
                                st_fd_u = os.fstat(_ufd_g)
                            finally:
                                os.close(_ufd_g)
                        except FileNotFoundError:
                            st_pre_u = None
                        except OSError as _uo_exc:
                            if _uo_exc.errno not in (getattr(errno, "ELOOP", 40), getattr(errno, "EMLINK", 31), errno.EISDIR):
                                raise
                        _post_fenced = _pre_fenced or bool(lock is not None and lock.is_fenced)
                        if not _post_fenced and lock is not None and lock._epoch is not None:
                            try:
                                _dfd_g = os.open(str(lock._done_path(int(lock._epoch))), os.O_RDONLY)
                                os.close(_dfd_g)
                                _post_fenced = True
                            except OSError:
                                pass
                        _ident_mismatch = cand_ident is not None and (
                            (st_pre_u is not None and (st_pre_u.st_dev, st_pre_u.st_ino) != cand_ident)
                            or (st_fd_u is not None and (st_fd_u.st_dev, st_fd_u.st_ino) != cand_ident)
                        )
                        if (st_pre_u is not None or st_fd_u is not None) and (_ident_mismatch or _post_fenced):
                            guard_del = _highest_valid_epoch_commit(
                                dst_p,
                                0,
                                lock=lock,
                                propagate_io_errors=True,
                                require_settled_lock_epochs=settled_req,
                                ignore_pending_pair=my_pair,
                                settled_epoch_floor=eff_settled_floor,
                                probe_open_on_missing=True,
                            )
                            if not _same_winner_identity(guard_del, win_e, win_s, win_rec) or _ident_mismatch:
                                highest_seen_winner = (
                                    guard_del if (guard_del is not None and (guard_del[0], guard_del[1]) != my_pair) else None
                                )
                                restart_after_del = True
                                break
                        try:
                            os.unlink(dst_p)
                        except FileNotFoundError:
                            pass
                        _still_h = False
                        for _hm in ("lstat", "open", "rename"):
                            try:
                                if _hm == "lstat":
                                    os.lstat(dst_p)
                                elif _hm == "open":
                                    _hfd = os.open(str(dst_p), os.O_RDONLY)
                                    os.close(_hfd)
                                else:
                                    os.rename(dst_p, dst_p)
                                _still_h = True
                                break
                            except FileNotFoundError:
                                pass
                        if not _still_h:
                            break
                        if _h_unl == 3:
                            raise OSError(errno.EIO, f"Canonical path {dst_p} remained present during delete healing")
                    last_heal_err = None
                    for confirm_idx in range(0 if restart_after_del else 3):
                        if confirm_idx > 0:
                            time.sleep(0.01)
                        _refresh_fuse_cache_nondestructive(dst_p)
                        after_del = _highest_valid_epoch_commit(
                            dst_p,
                            0,
                            lock=lock,
                            propagate_io_errors=True,
                            require_settled_lock_epochs=settled_req,
                            ignore_pending_pair=my_pair,
                            settled_epoch_floor=eff_settled_floor,
                        )
                        if _is_epoch_pair_aborted(dst_p, win_e, win_s, check_cat=True, propagate_io_errors=True):
                            highest_seen_winner = (
                                after_del if (after_del is not None and (after_del[0], after_del[1]) != my_pair) else None
                            )
                            restart_after_del = True
                            break
                        if after_del is None or (after_del[0], after_del[1]) < (win_e, win_s):
                            raise FileNotFoundError(
                                errno.ENOENT,
                                f"Transient negative post-delete commit read below {(win_e, win_s)} on {dst_p}",
                            )
                        if not _same_winner_identity(after_del, win_e, win_s, win_rec):
                            highest_seen_winner = after_del
                            restart_after_del = True
                            break
                    if restart_after_del:
                        max_attempts = min(24, max(max_attempts, attempt + 4))
                        continue
                    return

                fd, tmp_s = tempfile.mkstemp(prefix=f".{dst_p.name}.tmp.", dir=str(dst_p.parent))
                heal_tmp = Path(tmp_s)
                h = hashlib.sha256()
                w = 0
                with open(win_bp, "rb") as rfh, os.fdopen(fd, "wb") as wfh:
                    fd = -1
                    while True:
                        chunk = rfh.read(_STREAM_CHUNK)
                        if not chunk:
                            break
                        wfh.write(chunk)
                        h.update(chunk)
                        w += len(chunk)
                if w != win_rec["len"] or h.hexdigest() != win_rec["sha256"]:
                    heal_tmp.unlink(missing_ok=True)
                    heal_tmp = None
                    continue
                recheck = _highest_valid_epoch_commit(
                    dst_p,
                    0,
                    lock=lock,
                    propagate_io_errors=True,
                    require_settled_lock_epochs=settled_req,
                    ignore_pending_pair=my_pair,
                    settled_epoch_floor=eff_settled_floor,
                    probe_open_on_missing=True,
                )
                if _is_epoch_pair_aborted(dst_p, win_e, win_s) or not _same_winner_identity(recheck, win_e, win_s, win_rec):
                    heal_tmp.unlink(missing_ok=True)
                    heal_tmp = None
                    if _is_epoch_pair_aborted(dst_p, win_e, win_s):
                        highest_seen_winner = (
                            recheck if (recheck is not None and (recheck[0], recheck[1]) != my_pair) else None
                        )
                        continue
                    if recheck is not None and (recheck[0], recheck[1]) > (win_e, win_s):
                        highest_seen_winner = recheck
                        continue
                    raise FileNotFoundError(
                        errno.ENOENT,
                        f"Pre-replace recheck changed/lost un-aborted winner {(win_e, win_s)} -> "
                        f"{None if recheck is None else (recheck[0], recheck[1])} on {dst_p}",
                    )
                already_matches_win = False
                try:
                    st_live = os.lstat(dst_p)
                    if stat.S_ISREG(st_live.st_mode) and int(st_live.st_size) == int(win_rec["len"]):
                        h_cur = hashlib.sha256()
                        n_cur = 0
                        with open(dst_p, "rb") as cfh:
                            while True:
                                c_b = cfh.read(_STREAM_CHUNK)
                                if not c_b:
                                    break
                                h_cur.update(c_b)
                                n_cur += len(c_b)
                        if n_cur == int(win_rec["len"]) and h_cur.hexdigest() == win_rec["sha256"]:
                            already_matches_win = True
                except FileNotFoundError:
                    st_live = None
                if already_matches_win:
                    heal_tmp.unlink(missing_ok=True)
                    heal_tmp = None
                else:
                    if st_live is not None and (
                        (cand_ident is not None and (st_live.st_dev, st_live.st_ino) != cand_ident)
                        or (lock is not None and lock.is_fenced)
                    ):
                        guard_live = _highest_valid_epoch_commit(
                            dst_p,
                            0,
                            lock=lock,
                            propagate_io_errors=True,
                            require_settled_lock_epochs=settled_req,
                            ignore_pending_pair=my_pair,
                            settled_epoch_floor=eff_settled_floor,
                            probe_open_on_missing=True,
                        )
                        if not _same_winner_identity(guard_live, win_e, win_s, win_rec):
                            heal_tmp.unlink(missing_ok=True)
                            heal_tmp = None
                            highest_seen_winner = (
                                guard_live if (guard_live is not None and (guard_live[0], guard_live[1]) != my_pair) else None
                            )
                            continue
                    os.replace(heal_tmp, dst_p)
                    heal_tmp = None
                last_heal_err = None
                restart_after_win = False
                for confirm_idx in range(3):
                    if confirm_idx > 0:
                        time.sleep(0.01)
                    _refresh_fuse_cache_nondestructive(dst_p)
                    after_win = _highest_valid_epoch_commit(
                        dst_p,
                        0,
                        lock=lock,
                        propagate_io_errors=True,
                        require_settled_lock_epochs=settled_req,
                        ignore_pending_pair=my_pair,
                        settled_epoch_floor=eff_settled_floor,
                    )
                    if _is_epoch_pair_aborted(dst_p, win_e, win_s):
                        highest_seen_winner = (
                            after_win if (after_win is not None and (after_win[0], after_win[1]) != my_pair) else None
                        )
                        restart_after_win = True
                        break
                    if after_win is None or (after_win[0], after_win[1]) < (win_e, win_s):
                        raise FileNotFoundError(
                            errno.ENOENT,
                            f"Transient negative post-heal commit read below {(win_e, win_s)} on {dst_p}",
                        )
                    if not _same_winner_identity(after_win, win_e, win_s, win_rec):
                        highest_seen_winner = after_win
                        restart_after_win = True
                        break
                if restart_after_win:
                    max_attempts = min(24, max(max_attempts, attempt + 4))
                    continue
                return
            except OSError as exc:
                last_heal_err = exc
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                if heal_tmp is not None:
                    try:
                        heal_tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
                if attempt < max_attempts:
                    time.sleep(min(0.08, 0.012 * attempt))
        if last_heal_err is not None or highest_seen_winner is not None:
            raise RuntimeError(
                f"Expired FUSE owner failed to heal superseded destination {dst_p} after {max_attempts} attempts: {last_heal_err}"
            ) from last_heal_err
    finally:
        if rec_lock is not None:
            try:
                rec_lock.release()
            except Exception:
                pass


def has_any_epoch_sidecar_evidence(
    dst_p: Path, lock: CrossFSLock | None = None, *, propagate_io_errors: bool = True
) -> bool:
    """Detect ANY generation sidecar (.mve_commit / .mve_epoch / .mve_aborted / .mve_pruned_below) across all epochs, even if hidden from listings."""
    import re, shutil as _sh_e, subprocess as _sp_e

    pat_e = re.compile(
        rf"^\.{re.escape(dst_p.name)}\.mve_(?:commit|epoch|aborted|pruned_below)\.\d+(?:\.\d+)?$"
    )
    max_e = -1
    try:
        names_e = set(os.listdir(dst_p.parent))
        with os.scandir(dst_p.parent) as _it_e:
            for _de in _it_e:
                names_e.add(_de.name)
        ls_bin_e = _sh_e.which("ls") or "/bin/ls"
        ls_raw_e = _sp_e.check_output(
            [ls_bin_e, "-f", "--", str(dst_p.parent)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}
        )
        names_e.update(os.fsdecode(x) for x in ls_raw_e.splitlines() if x not in (b"", b".", b".."))
        for nm_e in names_e:
            if pat_e.match(nm_e):
                return True
    except FileNotFoundError:
        pass
    except OSError:
        if propagate_io_errors:
            raise

    if lock is not None:
        e_c = 0
        miss_l = 0
        while miss_l < 8 or e_c <= max_e + 8:
            hit_l = False
            for lp in (lock._slot_path(e_c), lock._done_path(e_c)):
                try:
                    os.lstat(lp)
                    hit_l = True
                except FileNotFoundError:
                    pass
                except OSError:
                    if propagate_io_errors:
                        raise
            if hit_l:
                max_e = max(max_e, e_c)
                miss_l = 0
            else:
                miss_l += 1
            e_c += 1

    ep_cur = 0
    ep_miss = 0
    while ep_cur <= max_e or ep_miss < 12:
        if _probe_abort_marker_exists(
            dst_p.parent / f".{dst_p.name}.mve_pruned_below.{ep_cur}",
            propagate_io_errors=propagate_io_errors,
            check_cat=True,
        ):
            return True
        sq_cur = 0
        sq_miss = 0
        while sq_miss < (16 if ep_cur <= max_e + 2 else 6):
            for cand_s in (
                _epoch_aborted_path(dst_p, ep_cur, sq_cur),
                _epoch_commit_path(dst_p, ep_cur, sq_cur),
                _epoch_blob_path(dst_p, ep_cur, sq_cur),
            ):
                if _probe_abort_marker_exists(cand_s, propagate_io_errors=propagate_io_errors, check_cat=True):
                    return True
            sq_miss += 1
            sq_cur += 1
        if ep_cur > max_e:
            ep_miss += 1
        ep_cur += 1
    return False


def _prune_older_epoch_generations(dst_p: Path, keep_epoch: int, keep_seq: int, lock: CrossFSLock) -> None:
    import re

    if keep_epoch > 0:
        pruned_marker = dst_p.parent / f".{dst_p.name}.mve_pruned_below.{keep_epoch}"
        try:
            _create_exclusive_closed(
                pruned_marker,
                (json.dumps({"pruned_below_epoch": keep_epoch, "by_seq": keep_seq}) + "\n").encode("utf-8"),
            )
        except OSError:
            return
    pat_all = re.compile(rf"^\.{re.escape(dst_p.name)}\.mve_(?:commit|epoch|aborted)\.(\d+)\.(\d+)$")
    try:
        entries = list(os.listdir(dst_p.parent))
    except OSError:
        return
    for entry in entries:
        m = pat_all.match(entry)
        if not m:
            continue
        ep_i = int(m.group(1))
        if ep_i < keep_epoch and lock._done_path(ep_i).exists():
            try:
                (dst_p.parent / entry).unlink(missing_ok=True)
            except OSError:
                pass


def _seed_unversioned_baseline_if_needed(
    dst_p: Path, dst_existed: bool, eff_lock: CrossFSLock | None, fence_fn
) -> tuple[bool, bool, bool]:
    """Establish unversioned predecessor baseline WITHOUT moving or overwriting dst_p or unv_raw_p."""
    import shutil as _shutil, subprocess as _subprocess

    if eff_lock is None:
        return dst_existed, False, False
    unv_p = dst_p.parent / f".{dst_p.name}.mve_unversioned_base"
    unv_raw_p = dst_p.parent / f".{dst_p.name}.mve_unversioned_raw"
    existing_gen = _highest_valid_epoch_commit(dst_p, 0, lock=eff_lock, propagate_io_errors=True)
    if existing_gen is not None:
        return dst_existed, False, False

    has_unv_p = False
    try:
        os.lstat(unv_p)
        has_unv_p = True
    except FileNotFoundError:
        has_unv_p = False

    parent_names = set(os.listdir(dst_p.parent))
    with os.scandir(dst_p.parent) as it_p:
        for dent in it_p:
            parent_names.add(dent.name)
    if unv_p.name in parent_names:
        has_unv_p = True
    listed_in_parent = dst_p.name in parent_names

    raw_exists = False
    try:
        st_ur0 = os.lstat(unv_raw_p)
        if not stat.S_ISREG(st_ur0.st_mode):
            raise OSError(errno.EIO, f"Refusing non-regular unversioned raw baseline {unv_raw_p}")
        raw_exists = True
    except FileNotFoundError:
        # Never trust a stale positive parent listing for unv_raw_p without direct backend rename confirmation!
        try:
            os.rename(unv_raw_p, unv_raw_p)
            raw_exists = True
        except FileNotFoundError:
            raw_exists = False

    if has_unv_p and raw_exists:
        return True, True, False

    _no_link_errnos = {
        errno.EXDEV,
        errno.EPERM,
        errno.EACCES,
        getattr(errno, "EOPNOTSUPP", 95),
        getattr(errno, "ENOTSUP", 95),
        getattr(errno, "ENOSYS", 38),
    }
    preserve_raw_on_mutate = False
    linked_raw = False
    if not raw_exists:
        if fence_fn is not None:
            fence_fn()
        else:
            eff_lock.assert_active()
        try:
            st_pre = os.lstat(dst_p)
            if stat.S_ISLNK(st_pre.st_mode):
                return True, False, False
            if not stat.S_ISREG(st_pre.st_mode):
                raise OSError(errno.EIO, f"Refusing non-regular unversioned destination {dst_p}")
            dst_existed = True
        except FileNotFoundError:
            pass
        try:
            os.link(dst_p, unv_raw_p)
            linked_raw = True
            raw_exists = True
            dst_existed = True
        except FileExistsError:
            raw_exists = True
            dst_existed = True
        except FileNotFoundError:
            if dst_existed or listed_in_parent or has_unv_p:
                raise OSError(errno.EIO, f"Contradictory destination visibility before baseline seeding on {dst_p}")
            # Defer final hidden-predecessor check to fenced os.rename(dst_p, unv_raw_p) at mutation time (0 placeholders at dst_p)!
            return False, False, True
        except OSError as link_exc:
            if link_exc.errno not in _no_link_errnos:
                raise
            found_dst = False
            for retry_i in range(3):
                try:
                    st_chk = os.lstat(dst_p)
                    if stat.S_ISLNK(st_chk.st_mode):
                        return True, False, False
                    if not stat.S_ISREG(st_chk.st_mode):
                        raise OSError(errno.EIO, f"Refusing non-regular unversioned destination {dst_p}")
                    found_dst = True
                    break
                except FileNotFoundError:
                    try:
                        pfd = os.open(str(dst_p), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                        os.close(pfd)
                        found_dst = True
                        break
                    except FileNotFoundError:
                        try:
                            os.rename(dst_p, dst_p)
                            found_dst = True
                            break
                        except FileNotFoundError:
                            if retry_i < 2 and (dst_existed or listed_in_parent):
                                time.sleep(0.01)
                                continue
                    except OSError as o_exc:
                        if o_exc.errno == getattr(errno, "ELOOP", 40):
                            return True, False, False
                        raise
            if not found_dst:
                if dst_existed or listed_in_parent or has_unv_p:
                    raise OSError(errno.EIO, f"Contradictory destination visibility before baseline seeding on {dst_p}")
                # Defer final hidden-predecessor preservation to fenced os.rename(dst_p, unv_raw_p) right before mutation
                # (creates ZERO placeholder files at dst_p and NEVER unlinks dst_p)!
                return False, False, True
            dst_existed = True
            preserve_raw_on_mutate = True

    if has_unv_p:
        return True, True, preserve_raw_on_mutate

    read_src_p = unv_raw_p if raw_exists else dst_p
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    st1 = None
    try:
        st1 = os.lstat(read_src_p)
        if stat.S_ISLNK(st1.st_mode):
            if linked_raw:
                unv_raw_p.unlink(missing_ok=True)
            return True, False, False
        if not stat.S_ISREG(st1.st_mode):
            raise OSError(errno.EIO, f"Refusing non-regular unversioned predecessor {read_src_p}")
    except FileNotFoundError:
        if raw_exists:
            raise
        st1 = None

    try:
        rfd = os.open(str(read_src_p), os.O_RDONLY | nofollow)
    except OSError as o_src_exc:
        if o_src_exc.errno == getattr(errno, "ELOOP", 40):
            if linked_raw:
                unv_raw_p.unlink(missing_ok=True)
            return True, False, False
        raise
    chunks_b: list[bytes] = []
    n_read = 0
    st_fd_after = None
    try:
        if st1 is None:
            st1 = os.fstat(rfd)
            if not stat.S_ISREG(st1.st_mode):
                raise OSError(errno.EIO, f"Refusing non-regular unversioned predecessor {read_src_p}")
        while True:
            chunk = os.read(rfd, _STREAM_CHUNK)
            if not chunk:
                break
            chunks_b.append(chunk)
            n_read += len(chunk)
        st_fd_after = os.fstat(rfd)
    finally:
        os.close(rfd)
    try:
        st2 = os.lstat(read_src_p)
    except FileNotFoundError:
        if raw_exists:
            raise
        st2 = st_fd_after
    if st2 is None or not stat.S_ISREG(st2.st_mode) or n_read != st1.st_size or n_read != st2.st_size:
        raise OSError(
            errno.EIO,
            f"Incomplete/inconsistent initial read seeding baseline on {read_src_p}: read={n_read}, st1={st1.st_size}, st2={st2.st_size}",
        )
    raw_b = b"".join(chunks_b)

    cat_bin = _shutil.which("cat") or "/bin/cat"
    cat_b = _subprocess.check_output([cat_bin, "--", str(read_src_p)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
    if cat_b != raw_b:
        if len(cat_b) > len(raw_b) and cat_b.startswith(raw_b):
            raw_b = cat_b
        else:
            raise OSError(errno.EIO, f"Inconsistent external baseline verification on {read_src_p}")

    hdr_b = (json.dumps({"len": len(raw_b), "sha256": hashlib.sha256(raw_b).hexdigest()}) + "\n").encode("utf-8")
    full_unv = hdr_b + raw_b
    if fence_fn is not None:
        fence_fn()
    else:
        eff_lock.assert_active()
    _create_exclusive_closed(unv_p, full_unv)
    return True, True, preserve_raw_on_mutate


def unlink_fenced_fuse_safe(
    dst: Path | str,
    *,
    fence_fn=None,
    lease_lock: CrossFSLock | None = None,
) -> None:
    """Delete dst under FUSE lease generation fencing, healing dst to any successor generation if lease expires during unlink."""
    dst_p = Path(dst)
    if fence_fn is not None:
        fence_fn()
    eff_lock = _resolve_fenced_lease_lock(fence_fn, lease_lock)
    if eff_lock is None:
        try:
            os.unlink(dst_p)
        except FileNotFoundError:
            pass
        if fence_fn is not None:
            fence_fn()
        return

    my_epoch = int(eff_lock._epoch)  # type: ignore[arg-type]
    my_tok = str(eff_lock._token)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if fence_fn is not None:
        fence_fn()
    else:
        eff_lock.assert_active()
    pre_check = _highest_valid_epoch_commit(dst_p, my_epoch, lock=eff_lock, propagate_io_errors=True)
    if pre_check is not None and pre_check[0] > my_epoch:
        raise RuntimeError(f"FUSE lease superseded before unlink by epoch {pre_check[0]} > {my_epoch} on {dst_p}")
    dst_existed = os.path.lexists(dst_p)
    dst_existed, has_unv_base, preserve_raw_on_mutate = _seed_unversioned_baseline_if_needed(
        dst_p, dst_existed, eff_lock, fence_fn
    )
    unv_raw_p = dst_p.parent / f".{dst_p.name}.mve_unversioned_raw"
    seq_map: dict[tuple[int, str], int] = getattr(eff_lock, "_epoch_pub_seqs", None)  # type: ignore[assignment]
    if seq_map is None:
        seq_map = {}
        setattr(eff_lock, "_epoch_pub_seqs", seq_map)
    dst_key = os.path.abspath(str(dst_p))
    del_witness = b"DELETE\n"
    del_len = len(del_witness)
    del_sha = hashlib.sha256(del_witness).hexdigest()
    while True:
        seq = _next_monotonic_epoch_seq(dst_p, my_epoch, eff_lock)
        bp = _epoch_blob_path(dst_p, my_epoch, seq)
        cp = _epoch_commit_path(dst_p, my_epoch, seq)
        meta = (
            json.dumps(
                {"epoch": my_epoch, "seq": seq, "token": my_tok, "deleted": True, "len": del_len, "sha256": del_sha}
            )
            + "\n"
        ).encode("utf-8")
        try:
            created_del_bp = _create_exclusive_closed(bp, del_witness)
        except BaseException:
            if _mark_epoch_seq_aborted(dst_p, my_epoch, seq, bp, None):
                seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
            raise
        if not created_del_bp:
            seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
            continue
        try:
            created_del_cp = _create_exclusive_closed(cp, meta)
        except BaseException:
            if _mark_epoch_seq_aborted(dst_p, my_epoch, seq, bp, cp):
                seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
            raise
        if created_del_cp:
            seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
            break
        _mark_epoch_seq_aborted(dst_p, my_epoch, seq, bp, cp)
        seq_map[(my_epoch, dst_key)] = max(seq_map.get((my_epoch, dst_key), 0), seq + 1)
    unlink_attempted = False
    canon_unlink_mutated = False
    unlinked = False
    raw_preserved = not preserve_raw_on_mutate and has_unv_base
    try:
        if fence_fn is not None:
            fence_fn()
        else:
            eff_lock.assert_active()
        latest_pre = _highest_valid_epoch_commit(dst_p, my_epoch, lock=eff_lock, propagate_io_errors=True)
        if latest_pre is not None and (latest_pre[0], latest_pre[1]) > (my_epoch, seq):
            raise RuntimeError(f"FUSE lease superseded before unlink by epoch {latest_pre[0]} > {my_epoch} on {dst_p}")
        unlink_attempted = True
        if preserve_raw_on_mutate and not os.path.lexists(unv_raw_p):
            moved_for_unlink = False
            try:
                os.rename(dst_p, unv_raw_p)
                moved_for_unlink = True
                dst_existed = True
                raw_preserved = True
                canon_unlink_mutated = True
            except FileNotFoundError:
                if dst_existed:
                    raise OSError(errno.EIO, f"Predecessor {dst_p} disappeared before raw preservation during unlink")
            except OSError:
                if dst_existed:
                    raw_preserved = True
                else:
                    for _chk_r in ("lstat", "open", "rename"):
                        try:
                            if _chk_r == "lstat":
                                os.lstat(unv_raw_p)
                            elif _chk_r == "open":
                                _rfd = os.open(str(unv_raw_p), os.O_RDONLY)
                                os.close(_rfd)
                            else:
                                os.rename(unv_raw_p, unv_raw_p)
                            dst_existed = True
                            raw_preserved = True
                            break
                        except FileNotFoundError:
                            pass
                raise
            if fence_fn is not None:
                fence_fn()
            else:
                eff_lock.assert_active()
            latest_mid = _highest_valid_epoch_commit(dst_p, my_epoch, lock=eff_lock, propagate_io_errors=True)
            if latest_mid is not None and (latest_mid[0], latest_mid[1]) > (my_epoch, seq):
                raise RuntimeError(f"FUSE lease superseded after raw preservation by epoch {latest_mid[0]} > {my_epoch} on {dst_p}")
        canon_unlink_mutated = True
        for _unl_try in range(4):
            try:
                os.unlink(dst_p)
            except FileNotFoundError:
                pass
            still_present = False
            for _abs_m in ("lstat", "open", "rename"):
                try:
                    if _abs_m == "lstat":
                        os.lstat(dst_p)
                    elif _abs_m == "open":
                        _ufd = os.open(str(dst_p), os.O_RDONLY)
                        os.close(_ufd)
                    else:
                        os.rename(dst_p, dst_p)
                    still_present = True
                    break
                except FileNotFoundError:
                    pass
            if not still_present:
                break
            if fence_fn is not None:
                fence_fn()
            else:
                eff_lock.assert_active()
            mid_chk = _highest_valid_epoch_commit(dst_p, my_epoch, lock=eff_lock, propagate_io_errors=True)
            if mid_chk is not None and (mid_chk[0], mid_chk[1]) > (my_epoch, seq):
                break
            if _unl_try == 3:
                raise OSError(errno.EIO, f"Canonical path {dst_p} remained present after fenced unlink")
        unlinked = True
        fence_err: BaseException | None = None
        try:
            if fence_fn is not None:
                fence_fn()
            else:
                eff_lock.assert_active()
        except BaseException as exc:
            fence_err = exc
        post_disc_err: BaseException | None = None
        latest_post = None
        try:
            latest_post = _highest_valid_epoch_commit(
                dst_p,
                my_epoch,
                lock=eff_lock,
                propagate_io_errors=True,
                require_settled_lock_epochs=True,
                ignore_pending_pair=(my_epoch, seq),
            )
        except BaseException as exc:
            post_disc_err = exc
        superseded = latest_post is not None and (latest_post[0], latest_post[1]) > (my_epoch, seq)
        if fence_err is not None or post_disc_err is not None or superseded:
            _heal_destination_to_winner_after_fenced_replace(
                dst_p,
                my_epoch,
                seq,
                bp,
                cp,
                lock=eff_lock,
                known_winner=latest_post,
                had_prior_dest=dst_existed,
                expect_unversioned_base=has_unv_base,
                expect_unversioned_raw=raw_preserved,
                canonical_mutated=True,
                unlink_on_empty=False,
            )
            if fence_err is not None:
                raise fence_err
            if post_disc_err is not None:
                raise post_disc_err
            raise RuntimeError(f"FUSE lease superseded during unlink by epoch {latest_post[0]} > {my_epoch} on {dst_p}")  # type: ignore[index]
        _prune_older_epoch_generations(dst_p, my_epoch, seq, eff_lock)
    except BaseException:
        if not unlinked:
            if unlink_attempted:
                _heal_destination_to_winner_after_fenced_replace(
                    dst_p,
                    my_epoch,
                    seq,
                    bp,
                    cp,
                    lock=eff_lock,
                    had_prior_dest=dst_existed,
                    expect_unversioned_base=has_unv_base,
                    expect_unversioned_raw=raw_preserved,
                    canonical_mutated=canon_unlink_mutated,
                    unlink_on_empty=False,
                )
            else:
                _mark_epoch_seq_aborted(dst_p, my_epoch, seq, bp, cp)
        raise


def publish_bytes_fuse_safe(
    dst: Path | str,
    payload: bytes,
    *,
    fence_fn=None,
    lease_lock: CrossFSLock | None = None,
    allow_replace_symlink: bool = False,
) -> tuple[int, str]:
    """Atomically publish payload to dst and verify via fresh byte-stream SHA256 read-back.

    Strictly non-destructive & generation-fenced:
      - NEVER relies on pre-publish cached destination equality (always commits a fresh os.replace to backend).
      - NEVER unlinks dst or opens dst with O_TRUNC (preventing missing destinations and partial/1-byte seals).
      - Under a FUSE lease lock, commits an immutable epoch-numbered generation record via O_CREAT|O_EXCL and
        self-heals dst to the highest valid successor epoch if lease ownership expires during os.replace.
    """
    dst_p = Path(dst)
    exp_len = len(payload)
    exp_sha = hashlib.sha256(payload).hexdigest()

    if fence_fn is not None:
        fence_fn()
    dst_existed = _check_replaceable_destination(dst_p, allow_replace_symlink=allow_replace_symlink)
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    eff_lock = _resolve_fenced_lease_lock(fence_fn, lease_lock)

    def _stage_tmp() -> Path:
        fd, tmp_s = tempfile.mkstemp(prefix=f".{dst_p.name}.tmp.", dir=str(dst_p.parent))
        tmp_p = Path(tmp_s)
        try:
            with os.fdopen(fd, "wb") as handle:
                fd = -1
                handle.write(payload)
            return tmp_p
        except BaseException:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    # Stage canonical temporary file BEFORE committing epoch_rec so an initial mkstemp/write EIO never creates a commit!
    tmp1 = _stage_tmp()
    epoch_rec: tuple[int, int, Path, Path] | None = None
    has_unv_base = False
    preserve_raw_on_mutate = False
    raw_preserved = [False]
    raw_move_completed = [False]
    initial_preservation_attempted = [False]
    canon_ever_replaced = [False]
    cand_ident_box: list[tuple[int, int] | None] = [None]
    unv_raw_p = dst_p.parent / f".{dst_p.name}.mve_unversioned_raw"
    dest_mutated = [False]
    dst_existed_box = [dst_existed]
    try:
        if eff_lock is not None:
            dst_existed, has_unv_base, preserve_raw_on_mutate = _seed_unversioned_baseline_if_needed(
                dst_p, dst_existed, eff_lock, fence_fn
            )
            dst_existed_box[0] = dst_existed
            raw_preserved[0] = not preserve_raw_on_mutate and has_unv_base
            epoch_rec = _stage_and_commit_epoch_generation_bytes(dst_p, payload, exp_len, exp_sha, eff_lock, fence_fn)
    except BaseException:
        try:
            tmp1.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    def _fenced_replace(tmp_p: Path) -> None:
        replaced = False
        canon_replace_attempted = raw_move_completed[0] or canon_ever_replaced[0]
        try:
            now_dst_exists = _check_replaceable_destination(dst_p, allow_replace_symlink=allow_replace_symlink)
            if not canon_ever_replaced[0] and not raw_move_completed[0] and now_dst_exists:
                dst_existed_box[0] = True
            if fence_fn is not None:
                fence_fn()
            elif eff_lock is not None:
                eff_lock.assert_active()
            if epoch_rec is not None:
                latest_pre = _highest_valid_epoch_commit(dst_p, epoch_rec[0], lock=eff_lock, propagate_io_errors=True)
                if latest_pre is not None and (latest_pre[0], latest_pre[1]) > (epoch_rec[0], epoch_rec[1]):
                    raise RuntimeError(
                        f"FUSE lease superseded before replace by epoch {latest_pre[0]} > {epoch_rec[0]} on {dst_p}"
                    )
            if preserve_raw_on_mutate and not initial_preservation_attempted[0] and not canon_ever_replaced[0]:
                raw_already_there = raw_move_completed[0] or os.path.lexists(unv_raw_p)
                if not raw_already_there:
                    try:
                        os.rename(unv_raw_p, unv_raw_p)
                        raw_already_there = True
                    except FileNotFoundError:
                        raw_already_there = False
                if raw_already_there:
                    initial_preservation_attempted[0] = True
                else:
                    try:
                        os.rename(dst_p, unv_raw_p)
                        initial_preservation_attempted[0] = True
                        dst_existed_box[0] = True
                        raw_preserved[0] = True
                        raw_move_completed[0] = True
                        dest_mutated[0] = True
                        canon_replace_attempted = True
                    except FileNotFoundError:
                        found_moved_raw_fnf = False
                        raw_probe_err_fnf = False
                        for _chk_rf in ("lstat", "open", "rename"):
                            try:
                                if _chk_rf == "lstat":
                                    os.lstat(unv_raw_p)
                                elif _chk_rf == "open":
                                    _rfd_f = os.open(str(unv_raw_p), os.O_RDONLY)
                                    os.close(_rfd_f)
                                else:
                                    os.rename(unv_raw_p, unv_raw_p)
                                found_moved_raw_fnf = True
                                break
                            except FileNotFoundError:
                                pass
                            except OSError:
                                raw_probe_err_fnf = True
                        if found_moved_raw_fnf or raw_probe_err_fnf:
                            initial_preservation_attempted[0] = True
                            dst_existed_box[0] = True
                            raw_preserved[0] = True
                            if found_moved_raw_fnf:
                                raw_move_completed[0] = True
                            dest_mutated[0] = True
                            canon_replace_attempted = False
                            raise OSError(errno.EIO, f"Uncertain post-move ENOENT preserving predecessor {dst_p}")
                        if dst_existed_box[0]:
                            initial_preservation_attempted[0] = True
                            raw_preserved[0] = True
                            raw_move_completed[0] = True
                            dest_mutated[0] = True
                            canon_replace_attempted = False
                            raise OSError(errno.EIO, f"Predecessor {dst_p} disappeared or raw sidecar temporarily invisible during preservation")
                        initial_preservation_attempted[0] = True
                    except OSError:
                        found_moved_raw = False
                        raw_probe_err = False
                        for _chk_r in ("lstat", "open", "rename"):
                            try:
                                if _chk_r == "lstat":
                                    os.lstat(unv_raw_p)
                                elif _chk_r == "open":
                                    _rfd = os.open(str(unv_raw_p), os.O_RDONLY)
                                    os.close(_rfd)
                                else:
                                    os.rename(unv_raw_p, unv_raw_p)
                                found_moved_raw = True
                                break
                            except FileNotFoundError:
                                pass
                            except OSError:
                                raw_probe_err = True
                        if found_moved_raw:
                            initial_preservation_attempted[0] = True
                            dst_existed_box[0] = True
                            raw_preserved[0] = True
                            raw_move_completed[0] = True
                            dest_mutated[0] = True
                            canon_replace_attempted = False
                        else:
                            dst_confirmed_absent_and_no_raw = False
                            if not raw_probe_err and not dst_existed_box[0]:
                                dst_probe_err = False
                                dst_found_now = False
                                for _chk_d in ("lstat", "open", "rename"):
                                    try:
                                        if _chk_d == "lstat":
                                            os.lstat(dst_p)
                                        elif _chk_d == "open":
                                            _dfd = os.open(str(dst_p), os.O_RDONLY)
                                            os.close(_dfd)
                                        else:
                                            os.rename(dst_p, dst_p)
                                        dst_found_now = True
                                        break
                                    except FileNotFoundError:
                                        pass
                                    except OSError:
                                        dst_probe_err = True
                                if dst_found_now and not dst_probe_err:
                                    dst_existed_box[0] = True
                                    dst_confirmed_absent_and_no_raw = True
                            elif not raw_probe_err and dst_existed_box[0]:
                                dst_probe_err = False
                                dst_found_now = False
                                for _chk_d in ("lstat", "open", "rename"):
                                    try:
                                        if _chk_d == "lstat":
                                            os.lstat(dst_p)
                                        elif _chk_d == "open":
                                            _dfd = os.open(str(dst_p), os.O_RDONLY)
                                            os.close(_dfd)
                                        else:
                                            os.rename(dst_p, dst_p)
                                        dst_found_now = True
                                        break
                                    except FileNotFoundError:
                                        pass
                                    except OSError:
                                        dst_probe_err = True
                                if dst_found_now and not dst_probe_err:
                                    dst_confirmed_absent_and_no_raw = True
                            if not dst_confirmed_absent_and_no_raw:
                                dst_existed_box[0] = True
                                raw_preserved[0] = True
                                dest_mutated[0] = True
                                canon_replace_attempted = False
                        raise
                    if fence_fn is not None:
                        fence_fn()
                    elif eff_lock is not None:
                        eff_lock.assert_active()
                    if epoch_rec is not None:
                        latest_mid = _highest_valid_epoch_commit(dst_p, epoch_rec[0], lock=eff_lock, propagate_io_errors=True)
                        if latest_mid is not None and (latest_mid[0], latest_mid[1]) > (epoch_rec[0], epoch_rec[1]):
                            raise RuntimeError(
                                f"FUSE lease superseded after raw preservation by epoch {latest_mid[0]} > {epoch_rec[0]} on {dst_p}"
                            )
            dest_mutated[0] = True
            canon_replace_attempted = True
            canon_ever_replaced[0] = True
            st_cand_tmp = os.lstat(tmp_p)
            cand_ident_box[0] = (st_cand_tmp.st_dev, st_cand_tmp.st_ino)
            os.replace(tmp_p, dst_p)
            replaced = True
            fence_err: BaseException | None = None
            if fence_fn is not None:
                try:
                    fence_fn()
                except BaseException as exc:
                    fence_err = exc
            elif eff_lock is not None:
                try:
                    eff_lock.assert_active()
                except BaseException as exc:
                    fence_err = exc
            if epoch_rec is not None:
                post_disc_err: BaseException | None = None
                latest_post = None
                try:
                    latest_post = _highest_valid_epoch_commit(
                        dst_p,
                        epoch_rec[0],
                        lock=eff_lock,
                        propagate_io_errors=True,
                        require_settled_lock_epochs=True,
                        ignore_pending_pair=(epoch_rec[0], epoch_rec[1]),
                    )
                except BaseException as exc:
                    post_disc_err = exc
                superseded = latest_post is not None and (latest_post[0], latest_post[1]) > (epoch_rec[0], epoch_rec[1])
                if fence_err is not None or post_disc_err is not None or superseded:
                    _heal_destination_to_winner_after_fenced_replace(
                        dst_p,
                        epoch_rec[0],
                        epoch_rec[1],
                        epoch_rec[2],
                        epoch_rec[3],
                        lock=eff_lock,
                        known_winner=latest_post,
                        had_prior_dest=dst_existed_box[0],
                        expect_unversioned_base=has_unv_base,
                        expect_unversioned_raw=raw_preserved[0],
                        canonical_mutated=True,
                        failed_cand_sig=(exp_len, exp_sha),
                        cand_ident=cand_ident_box[0],
                    )
                    if fence_err is not None:
                        raise fence_err
                    if post_disc_err is not None:
                        raise post_disc_err
                    raise RuntimeError(
                        f"FUSE lease superseded during replace by epoch {latest_post[0]} > {epoch_rec[0]} on {dst_p}"  # type: ignore[index]
                    )
            elif fence_err is not None:
                raise fence_err
        except BaseException:
            if not replaced:
                try:
                    tmp_p.unlink(missing_ok=True)
                except OSError:
                    pass
                if epoch_rec is not None:
                    if dest_mutated[0]:
                        _heal_destination_to_winner_after_fenced_replace(
                            dst_p,
                            epoch_rec[0],
                            epoch_rec[1],
                            epoch_rec[2],
                            epoch_rec[3],
                            lock=eff_lock,
                            had_prior_dest=dst_existed_box[0],
                            expect_unversioned_base=has_unv_base,
                            expect_unversioned_raw=raw_preserved[0],
                            canonical_mutated=canon_replace_attempted,
                            failed_cand_sig=(exp_len, exp_sha),
                        )
                    else:
                        _mark_epoch_seq_aborted(dst_p, epoch_rec[0], epoch_rec[1], epoch_rec[2], epoch_rec[3])
            raise

    # Phase 1: Pure POSIX atomic mkstemp + fenced os.replace (0 unlinks, 0 truncations).
    _fenced_replace(tmp1)
    dst_existed = dst_existed_box[0]

    try:
        ok, got_len, got_sha = _verify_published_stream(
            dst_p,
            exp_len,
            exp_sha,
            (0.0, 0.05) if not dst_existed else (0.0, 0.05, 0.15),
            refresh_cache=dst_existed,
            fence_fn=fence_fn,
        )
    except BaseException:
        if epoch_rec is not None:
            _heal_destination_to_winner_after_fenced_replace(
                dst_p,
                epoch_rec[0],
                epoch_rec[1],
                epoch_rec[2],
                epoch_rec[3],
                lock=eff_lock,
                had_prior_dest=dst_existed_box[0],
                expect_unversioned_base=has_unv_base,
                expect_unversioned_raw=raw_preserved[0],
                failed_cand_sig=(exp_len, exp_sha),
                cand_ident=cand_ident_box[0],
            )
        raise
    if ok:
        if epoch_rec is not None and eff_lock is not None:
            _prune_older_epoch_generations(dst_p, epoch_rec[0], epoch_rec[1], eff_lock)
        return exp_len, exp_sha

    # Phase 2: Non-destructive FUSE cache refresh + second fenced atomic os.replace (never unlinks or truncates dst_p).
    _refresh_fuse_cache_nondestructive(dst_p)
    try:
        if fence_fn is not None:
            fence_fn()
        tmp2 = _stage_tmp()
    except BaseException:
        if epoch_rec is not None:
            _heal_destination_to_winner_after_fenced_replace(
                dst_p,
                epoch_rec[0],
                epoch_rec[1],
                epoch_rec[2],
                epoch_rec[3],
                lock=eff_lock,
                had_prior_dest=dst_existed_box[0],
                expect_unversioned_base=has_unv_base,
                expect_unversioned_raw=raw_preserved[0],
                failed_cand_sig=(exp_len, exp_sha),
                cand_ident=cand_ident_box[0],
            )
        raise
    _fenced_replace(tmp2)
    dst_existed = dst_existed_box[0]

    try:
        ok, got_len, got_sha = _verify_published_stream(
            dst_p,
            exp_len,
            exp_sha,
            _phase2_verify_delays(dst_p, dst_existed),
            refresh_cache=True,
            fence_fn=fence_fn,
        )
    except BaseException:
        if epoch_rec is not None:
            _heal_destination_to_winner_after_fenced_replace(
                dst_p,
                epoch_rec[0],
                epoch_rec[1],
                epoch_rec[2],
                epoch_rec[3],
                lock=eff_lock,
                had_prior_dest=dst_existed_box[0],
                expect_unversioned_base=has_unv_base,
                expect_unversioned_raw=raw_preserved[0],
                failed_cand_sig=(exp_len, exp_sha),
                cand_ident=cand_ident_box[0],
            )
        raise
    if not ok:
        if epoch_rec is not None:
            _heal_destination_to_winner_after_fenced_replace(
                dst_p,
                epoch_rec[0],
                epoch_rec[1],
                epoch_rec[2],
                epoch_rec[3],
                lock=eff_lock,
                had_prior_dest=dst_existed_box[0],
                expect_unversioned_base=has_unv_base,
                expect_unversioned_raw=raw_preserved[0],
                failed_cand_sig=(exp_len, exp_sha),
                cand_ident=cand_ident_box[0],
            )
        raise RuntimeError(
            f"Destination content verification failed after FUSE-safe publish on {dst_p}: "
            f"got (len={got_len}, sha256={got_sha}), expected (len={exp_len}, sha256={exp_sha})"
        )
    if epoch_rec is not None and eff_lock is not None:
        _prune_older_epoch_generations(dst_p, epoch_rec[0], epoch_rec[1], eff_lock)
    return exp_len, exp_sha


def publish_file_fuse_safe(
    src: Path | str,
    dst: Path | str,
    *,
    consume_src: bool = False,
    fence_fn=None,
    lease_lock: CrossFSLock | None = None,
    allow_replace_symlink: bool = False,
    expected_len: int | None = None,
    expected_sha256: str | None = None,
) -> tuple[int, str]:
    """Stream-copy src to dst with strictly non-destructive, generation-fenced atomic publication and SHA256 read-back."""
    src_p = Path(src)
    dst_p = Path(dst)
    if os.path.abspath(str(src_p)) == os.path.abspath(str(dst_p)):
        raise ValueError(f"Refusing in-place self-publication without distinct staged source: {src_p} -> {dst_p}")
    if fence_fn is not None:
        fence_fn()
    st_src_before = os.stat(src_p)
    exp_len, exp_sha = stream_sha256_and_size(src_p)
    st_src_after = os.stat(src_p)
    if expected_len is None or expected_sha256 is None:
        import shutil as _shutil, subprocess as _subprocess

        cat_bin = _shutil.which("cat") or "/bin/cat"
        cat_b = _subprocess.check_output([cat_bin, "--", str(src_p)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
        if len(cat_b) != exp_len or hashlib.sha256(cat_b).hexdigest() != exp_sha:
            raise RuntimeError(
                f"Inconsistent external source verification before publication on {src_p}: "
                f"py_len={exp_len}, cat_len={len(cat_b)}"
            )
    if expected_len is not None and exp_len != expected_len:
        raise RuntimeError(f"Source length mismatch before publication on {src_p}: read={exp_len} != expected={expected_len}")
    if expected_sha256 is not None and exp_sha != expected_sha256:
        raise RuntimeError(f"Source SHA256 mismatch before publication on {src_p}: read={exp_sha} != expected={expected_sha256}")
    if expected_len is None and (exp_len != st_src_before.st_size or exp_len != st_src_after.st_size):
        raise RuntimeError(
            f"Incomplete/inconsistent source stream before publication on {src_p}: "
            f"read={exp_len}, st_before={st_src_before.st_size}, st_after={st_src_after.st_size}"
        )
    dst_existed = _check_replaceable_destination(dst_p, allow_replace_symlink=allow_replace_symlink)
    if not os.path.islink(dst_p) and (
        os.path.realpath(str(src_p)) == os.path.realpath(str(dst_p))
        or os.path.join(os.path.realpath(str(src_p.parent)), src_p.name)
        == os.path.join(os.path.realpath(str(dst_p.parent)), dst_p.name)
    ):
        raise ValueError(f"Refusing in-place self-publication without distinct staged source: {src_p} -> {dst_p}")

    dst_p.parent.mkdir(parents=True, exist_ok=True)

    eff_lock = _resolve_fenced_lease_lock(fence_fn, lease_lock)

    def _stage_stream_copy() -> Path:
        fd, tmp_s = tempfile.mkstemp(prefix=f".{dst_p.name}.tmp.", dir=str(dst_p.parent))
        tmp_p = Path(tmp_s)
        h = hashlib.sha256()
        written = 0
        try:
            with open(src_p, "rb") as rfh, os.fdopen(fd, "wb") as wfh:
                fd = -1
                while True:
                    chunk = rfh.read(_STREAM_CHUNK)
                    if not chunk:
                        break
                    wfh.write(chunk)
                    h.update(chunk)
                    written += len(chunk)
            if written != exp_len or h.hexdigest() != exp_sha:
                raise RuntimeError(f"Source file mutated during staged copy: {src_p}")
            return tmp_p
        except BaseException:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    # Stage canonical temporary file BEFORE committing epoch_rec so an initial mkstemp/copy EIO never creates a commit!
    tmp1 = _stage_stream_copy()
    epoch_rec: tuple[int, int, Path, Path] | None = None
    has_unv_base = False
    preserve_raw_on_mutate = False
    raw_preserved = [False]
    raw_move_completed = [False]
    initial_preservation_attempted = [False]
    canon_ever_replaced = [False]
    cand_ident_box: list[tuple[int, int] | None] = [None]
    unv_raw_p = dst_p.parent / f".{dst_p.name}.mve_unversioned_raw"
    dest_mutated = [False]
    dst_existed_box = [dst_existed]
    try:
        if eff_lock is not None:
            dst_existed, has_unv_base, preserve_raw_on_mutate = _seed_unversioned_baseline_if_needed(
                dst_p, dst_existed, eff_lock, fence_fn
            )
            dst_existed_box[0] = dst_existed
            raw_preserved[0] = not preserve_raw_on_mutate and has_unv_base
            epoch_rec = _stage_and_commit_epoch_generation_file(src_p, dst_p, exp_len, exp_sha, eff_lock, fence_fn)
    except BaseException:
        try:
            tmp1.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    def _fenced_replace(tmp_p: Path) -> None:
        replaced = False
        canon_replace_attempted = raw_move_completed[0] or canon_ever_replaced[0]
        try:
            now_dst_exists = _check_replaceable_destination(dst_p, allow_replace_symlink=allow_replace_symlink)
            if not canon_ever_replaced[0] and not raw_move_completed[0] and now_dst_exists:
                dst_existed_box[0] = True
            if fence_fn is not None:
                fence_fn()
            elif eff_lock is not None:
                eff_lock.assert_active()
            if epoch_rec is not None:
                latest_pre = _highest_valid_epoch_commit(dst_p, epoch_rec[0], lock=eff_lock, propagate_io_errors=True)
                if latest_pre is not None and (latest_pre[0], latest_pre[1]) > (epoch_rec[0], epoch_rec[1]):
                    raise RuntimeError(
                        f"FUSE lease superseded before replace by epoch {latest_pre[0]} > {epoch_rec[0]} on {dst_p}"
                    )
            if preserve_raw_on_mutate and not initial_preservation_attempted[0] and not canon_ever_replaced[0]:
                raw_already_there = raw_move_completed[0] or os.path.lexists(unv_raw_p)
                if not raw_already_there:
                    try:
                        os.rename(unv_raw_p, unv_raw_p)
                        raw_already_there = True
                    except FileNotFoundError:
                        raw_already_there = False
                if raw_already_there:
                    initial_preservation_attempted[0] = True
                else:
                    try:
                        os.rename(dst_p, unv_raw_p)
                        initial_preservation_attempted[0] = True
                        dst_existed_box[0] = True
                        raw_preserved[0] = True
                        raw_move_completed[0] = True
                        dest_mutated[0] = True
                        canon_replace_attempted = True
                    except FileNotFoundError:
                        found_moved_raw_fnf = False
                        raw_probe_err_fnf = False
                        for _chk_rf in ("lstat", "open", "rename"):
                            try:
                                if _chk_rf == "lstat":
                                    os.lstat(unv_raw_p)
                                elif _chk_rf == "open":
                                    _rfd_f = os.open(str(unv_raw_p), os.O_RDONLY)
                                    os.close(_rfd_f)
                                else:
                                    os.rename(unv_raw_p, unv_raw_p)
                                found_moved_raw_fnf = True
                                break
                            except FileNotFoundError:
                                pass
                            except OSError:
                                raw_probe_err_fnf = True
                        if found_moved_raw_fnf or raw_probe_err_fnf:
                            initial_preservation_attempted[0] = True
                            dst_existed_box[0] = True
                            raw_preserved[0] = True
                            if found_moved_raw_fnf:
                                raw_move_completed[0] = True
                            dest_mutated[0] = True
                            canon_replace_attempted = False
                            raise OSError(errno.EIO, f"Uncertain post-move ENOENT preserving predecessor {dst_p}")
                        if dst_existed_box[0]:
                            initial_preservation_attempted[0] = True
                            raw_preserved[0] = True
                            raw_move_completed[0] = True
                            dest_mutated[0] = True
                            canon_replace_attempted = False
                            raise OSError(errno.EIO, f"Predecessor {dst_p} disappeared or raw sidecar temporarily invisible during preservation")
                        initial_preservation_attempted[0] = True
                    except OSError:
                        found_moved_raw = False
                        raw_probe_err = False
                        for _chk_r in ("lstat", "open", "rename"):
                            try:
                                if _chk_r == "lstat":
                                    os.lstat(unv_raw_p)
                                elif _chk_r == "open":
                                    _rfd = os.open(str(unv_raw_p), os.O_RDONLY)
                                    os.close(_rfd)
                                else:
                                    os.rename(unv_raw_p, unv_raw_p)
                                found_moved_raw = True
                                break
                            except FileNotFoundError:
                                pass
                            except OSError:
                                raw_probe_err = True
                        if found_moved_raw:
                            initial_preservation_attempted[0] = True
                            dst_existed_box[0] = True
                            raw_preserved[0] = True
                            raw_move_completed[0] = True
                            dest_mutated[0] = True
                            canon_replace_attempted = False
                        else:
                            dst_confirmed_absent_and_no_raw = False
                            if not raw_probe_err and not dst_existed_box[0]:
                                dst_probe_err = False
                                dst_found_now = False
                                for _chk_d in ("lstat", "open", "rename"):
                                    try:
                                        if _chk_d == "lstat":
                                            os.lstat(dst_p)
                                        elif _chk_d == "open":
                                            _dfd = os.open(str(dst_p), os.O_RDONLY)
                                            os.close(_dfd)
                                        else:
                                            os.rename(dst_p, dst_p)
                                        dst_found_now = True
                                        break
                                    except FileNotFoundError:
                                        pass
                                    except OSError:
                                        dst_probe_err = True
                                if dst_found_now and not dst_probe_err:
                                    dst_existed_box[0] = True
                                    dst_confirmed_absent_and_no_raw = True
                            elif not raw_probe_err and dst_existed_box[0]:
                                dst_probe_err = False
                                dst_found_now = False
                                for _chk_d in ("lstat", "open", "rename"):
                                    try:
                                        if _chk_d == "lstat":
                                            os.lstat(dst_p)
                                        elif _chk_d == "open":
                                            _dfd = os.open(str(dst_p), os.O_RDONLY)
                                            os.close(_dfd)
                                        else:
                                            os.rename(dst_p, dst_p)
                                        dst_found_now = True
                                        break
                                    except FileNotFoundError:
                                        pass
                                    except OSError:
                                        dst_probe_err = True
                                if dst_found_now and not dst_probe_err:
                                    dst_confirmed_absent_and_no_raw = True
                            if not dst_confirmed_absent_and_no_raw:
                                dst_existed_box[0] = True
                                raw_preserved[0] = True
                                dest_mutated[0] = True
                                canon_replace_attempted = False
                        raise
                    if fence_fn is not None:
                        fence_fn()
                    elif eff_lock is not None:
                        eff_lock.assert_active()
                    if epoch_rec is not None:
                        latest_mid = _highest_valid_epoch_commit(dst_p, epoch_rec[0], lock=eff_lock, propagate_io_errors=True)
                        if latest_mid is not None and (latest_mid[0], latest_mid[1]) > (epoch_rec[0], epoch_rec[1]):
                            raise RuntimeError(
                                f"FUSE lease superseded after raw preservation by epoch {latest_mid[0]} > {epoch_rec[0]} on {dst_p}"
                            )
            dest_mutated[0] = True
            canon_replace_attempted = True
            canon_ever_replaced[0] = True
            st_cand_tmp = os.lstat(tmp_p)
            cand_ident_box[0] = (st_cand_tmp.st_dev, st_cand_tmp.st_ino)
            os.replace(tmp_p, dst_p)
            replaced = True
            fence_err: BaseException | None = None
            if fence_fn is not None:
                try:
                    fence_fn()
                except BaseException as exc:
                    fence_err = exc
            elif eff_lock is not None:
                try:
                    eff_lock.assert_active()
                except BaseException as exc:
                    fence_err = exc
            if epoch_rec is not None:
                post_disc_err: BaseException | None = None
                latest_post = None
                try:
                    latest_post = _highest_valid_epoch_commit(
                        dst_p,
                        epoch_rec[0],
                        lock=eff_lock,
                        propagate_io_errors=True,
                        require_settled_lock_epochs=True,
                        ignore_pending_pair=(epoch_rec[0], epoch_rec[1]),
                    )
                except BaseException as exc:
                    post_disc_err = exc
                superseded = latest_post is not None and (latest_post[0], latest_post[1]) > (epoch_rec[0], epoch_rec[1])
                if fence_err is not None or post_disc_err is not None or superseded:
                    _heal_destination_to_winner_after_fenced_replace(
                        dst_p,
                        epoch_rec[0],
                        epoch_rec[1],
                        epoch_rec[2],
                        epoch_rec[3],
                        lock=eff_lock,
                        known_winner=latest_post,
                        had_prior_dest=dst_existed_box[0],
                        expect_unversioned_base=has_unv_base,
                        expect_unversioned_raw=raw_preserved[0],
                        canonical_mutated=True,
                        failed_cand_sig=(exp_len, exp_sha),
                        cand_ident=cand_ident_box[0],
                    )
                    if fence_err is not None:
                        raise fence_err
                    if post_disc_err is not None:
                        raise post_disc_err
                    raise RuntimeError(
                        f"FUSE lease superseded during replace by epoch {latest_post[0]} > {epoch_rec[0]} on {dst_p}"  # type: ignore[index]
                    )
            elif fence_err is not None:
                raise fence_err
        except BaseException:
            if not replaced:
                try:
                    tmp_p.unlink(missing_ok=True)
                except OSError:
                    pass
                if epoch_rec is not None:
                    if dest_mutated[0]:
                        _heal_destination_to_winner_after_fenced_replace(
                            dst_p,
                            epoch_rec[0],
                            epoch_rec[1],
                            epoch_rec[2],
                            epoch_rec[3],
                            lock=eff_lock,
                            had_prior_dest=dst_existed_box[0],
                            expect_unversioned_base=has_unv_base,
                            expect_unversioned_raw=raw_preserved[0],
                            canonical_mutated=canon_replace_attempted,
                            failed_cand_sig=(exp_len, exp_sha),
                        )
                    else:
                        _mark_epoch_seq_aborted(dst_p, epoch_rec[0], epoch_rec[1], epoch_rec[2], epoch_rec[3])
            raise

    # Phase 1: Pure POSIX atomic mkstemp + fenced os.replace (0 unlinks, 0 truncations).
    _fenced_replace(tmp1)
    dst_existed = dst_existed_box[0]

    try:
        ok, got_len, got_sha = _verify_published_stream(
            dst_p,
            exp_len,
            exp_sha,
            (0.0, 0.05) if not dst_existed else (0.0, 0.05, 0.15),
            refresh_cache=dst_existed,
            fence_fn=fence_fn,
        )
    except BaseException:
        if epoch_rec is not None:
            _heal_destination_to_winner_after_fenced_replace(
                dst_p,
                epoch_rec[0],
                epoch_rec[1],
                epoch_rec[2],
                epoch_rec[3],
                lock=eff_lock,
                had_prior_dest=dst_existed_box[0],
                expect_unversioned_base=has_unv_base,
                expect_unversioned_raw=raw_preserved[0],
                failed_cand_sig=(exp_len, exp_sha),
                cand_ident=cand_ident_box[0],
            )
        raise
    if not ok:
        # Phase 2: Non-destructive FUSE cache refresh + second fenced atomic os.replace (never unlinks or truncates dst_p).
        _refresh_fuse_cache_nondestructive(dst_p)
        try:
            if fence_fn is not None:
                fence_fn()
            tmp2 = _stage_stream_copy()
        except BaseException:
            if epoch_rec is not None:
                _heal_destination_to_winner_after_fenced_replace(
                    dst_p,
                    epoch_rec[0],
                    epoch_rec[1],
                    epoch_rec[2],
                    epoch_rec[3],
                    lock=eff_lock,
                    had_prior_dest=dst_existed_box[0],
                    expect_unversioned_base=has_unv_base,
                    expect_unversioned_raw=raw_preserved[0],
                    failed_cand_sig=(exp_len, exp_sha),
                    cand_ident=cand_ident_box[0],
                )
            raise
        _fenced_replace(tmp2)
        dst_existed = dst_existed_box[0]
        try:
            ok, got_len, got_sha = _verify_published_stream(
                dst_p,
                exp_len,
                exp_sha,
                _phase2_verify_delays(dst_p, dst_existed),
                refresh_cache=True,
                fence_fn=fence_fn,
            )
        except BaseException:
            if epoch_rec is not None:
                _heal_destination_to_winner_after_fenced_replace(
                    dst_p,
                    epoch_rec[0],
                    epoch_rec[1],
                    epoch_rec[2],
                    epoch_rec[3],
                    lock=eff_lock,
                    had_prior_dest=dst_existed_box[0],
                    expect_unversioned_base=has_unv_base,
                    expect_unversioned_raw=raw_preserved[0],
                    failed_cand_sig=(exp_len, exp_sha),
                    cand_ident=cand_ident_box[0],
                )
            raise

    if not ok:
        if epoch_rec is not None:
            _heal_destination_to_winner_after_fenced_replace(
                dst_p,
                epoch_rec[0],
                epoch_rec[1],
                epoch_rec[2],
                epoch_rec[3],
                lock=eff_lock,
                had_prior_dest=dst_existed_box[0],
                expect_unversioned_base=has_unv_base,
                expect_unversioned_raw=raw_preserved[0],
                failed_cand_sig=(exp_len, exp_sha),
                cand_ident=cand_ident_box[0],
            )
        raise RuntimeError(
            f"Destination content verification failed after FUSE-safe file publish on {dst_p}: "
            f"got (len={got_len}, sha256={got_sha}), expected (len={exp_len}, sha256={exp_sha})"
        )
    if epoch_rec is not None and eff_lock is not None:
        _prune_older_epoch_generations(dst_p, epoch_rec[0], epoch_rec[1], eff_lock)
    if consume_src and os.path.realpath(str(src_p)) != os.path.realpath(str(dst_p)):
        src_p.unlink(missing_ok=True)
    return exp_len, exp_sha


def _retire_ckpt_tx_seq(parent_d: Path, ckpt_name: str, tx_seq: int | None, ckpt_lock: CrossFSLock) -> None:
    ckpt_lock.assert_active()
    if tx_seq is None:
        unseq_p = parent_d / f".{ckpt_name}.mve_ckpt_tx_unseq_retired"
        payload_u = b'{"unseq_retired": true}\n'
        ufd, ut_s = tempfile.mkstemp(prefix=f".{ckpt_name}.mve_ckpt_tx.tmp.", dir=str(parent_d))
        ut_p = Path(ut_s)
        try:
            with os.fdopen(ufd, "wb") as ufh:
                ufd = -1
                ufh.write(payload_u)
            os.replace(ut_p, unseq_p)
            _refresh_fuse_cache_nondestructive(unseq_p)
        except BaseException:
            if ufd >= 0:
                try:
                    os.close(ufd)
                except OSError:
                    pass
            try:
                ut_p.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return
    if type(tx_seq) is not int or tx_seq < 0:
        return
    ret_p = parent_d / f".{ckpt_name}.mve_ckpt_tx_retired.{tx_seq}"
    payload = (json.dumps({"tx_seq": tx_seq, "retired": True}) + "\n").encode("utf-8")
    rfd, rt_s = tempfile.mkstemp(prefix=f".{ckpt_name}.mve_ckpt_tx.tmp.", dir=str(parent_d))
    rt_p = Path(rt_s)
    try:
        with os.fdopen(rfd, "wb") as rfh:
            rfd = -1
            rfh.write(payload)
        os.replace(rt_p, ret_p)
        _refresh_fuse_cache_nondestructive(ret_p)
    except BaseException:
        if rfd >= 0:
            try:
                os.close(rfd)
            except OSError:
                pass
        try:
            rt_p.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _discover_max_claimed_ckpt_tx_seq(
    parent_d: Path, ckpt_name: str, par_names: set[str], *, allow_rename_probe: bool = False
) -> int:
    claim_prefix = f".{ckpt_name}.mve_ckpt_tx_claim."
    ret_prefix = f".{ckpt_name}.mve_ckpt_tx_retired."
    max_seq = -1
    for nm in par_names:
        for pfx in (claim_prefix, ret_prefix):
            if nm.startswith(pfx):
                tail = nm[len(pfx) :]
                if tail.isdigit():
                    max_seq = max(max_seq, int(tail))
    probe_k = 0
    misses = 0
    while misses < 8 or probe_k <= max_seq + 2:
        found_k = False
        for pfx in (claim_prefix, ret_prefix):
            cand_p = parent_d / f"{pfx}{probe_k}"
            try:
                os.lstat(cand_p)
                found_k = True
                break
            except FileNotFoundError:
                try:
                    ofd = os.open(str(cand_p), os.O_RDONLY)
                    os.close(ofd)
                    found_k = True
                    break
                except FileNotFoundError:
                    pass
                if allow_rename_probe:
                    try:
                        os.rename(cand_p, cand_p)
                        found_k = True
                        break
                    except FileNotFoundError:
                        pass
        if found_k:
            max_seq = max(max_seq, probe_k)
            misses = 0
        else:
            misses += 1
        probe_k += 1
        if misses >= 8 and probe_k > max_seq + 2:
            break
    return max_seq


def _is_valid_retired_marker(ret_p: Path, exp_seq: int) -> bool:
    import shutil as _shutil, subprocess as _subprocess

    for reader in ("py", "cat"):
        try:
            if reader == "py":
                raw = ret_p.read_bytes()
            else:
                cat_bin = _shutil.which("cat") or "/bin/cat"
                raw = _subprocess.check_output(
                    [cat_bin, "--", str(ret_p)],
                    env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
                    stderr=_subprocess.DEVNULL,
                )
            if not raw.strip():
                continue
            obj = json.loads(raw.decode("utf-8"))
            if isinstance(obj, dict) and obj.get("tx_seq") == exp_seq:
                return True
        except FileNotFoundError:
            continue
        except Exception:
            continue
    return False


def _is_ckpt_tx_seq_retired(parent_d: Path, ckpt_name: str, tx_seq: int | None, par_names: set[str]) -> bool:
    max_claimed = _discover_max_claimed_ckpt_tx_seq(parent_d, ckpt_name, par_names, allow_rename_probe=True)
    if tx_seq is None:
        if max_claimed >= 0:
            return True
        unseq_p = parent_d / f".{ckpt_name}.mve_ckpt_tx_unseq_retired"
        if unseq_p.name in par_names:
            return True
        try:
            os.lstat(unseq_p)
            return True
        except FileNotFoundError:
            return False
    if type(tx_seq) is not int or tx_seq < 0:
        return False
    # Any sequence strictly below the highest claimed sequence was already reconciled before the newer sequence was claimed!
    if tx_seq < max_claimed:
        return True
    ret_prefix = f".{ckpt_name}.mve_ckpt_tx_retired."
    cand_seqs = {tx_seq}
    for nm in par_names:
        if nm.startswith(ret_prefix):
            tail = nm[len(ret_prefix) :]
            if tail.isdigit() and int(tail) >= tx_seq:
                cand_seqs.add(int(tail))
    for k in sorted(cand_seqs):
        if _is_valid_retired_marker(parent_d / f"{ret_prefix}{k}", k):
            return True
    return False


def _list_ckpt_parent_names(parent_d: Path) -> set[str]:
    import shutil as _shutil, subprocess as _subprocess

    par_names = set(os.listdir(parent_d))
    with os.scandir(parent_d) as it:
        for dent in it:
            par_names.add(dent.name)
    ls_bin = _shutil.which("ls") or "/bin/ls"
    ls_raw = _subprocess.check_output([ls_bin, "-f", "--", str(parent_d)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
    par_names.update(os.fsdecode(x) for x in ls_raw.splitlines() if x not in (b"", b".", b".."))
    return par_names


def _discover_max_ckpt_probe_pseq(
    parent_d: Path, ckpt_name: str, par_names: set[str], *, allow_rename_probe: bool = False
) -> int:
    pseq_prefix = f".{ckpt_name}.mve_ckpt_tx_pseq."
    max_p = -1
    for nm in par_names:
        if nm.startswith(pseq_prefix):
            tail = nm[len(pseq_prefix) :]
            if tail.isdigit():
                max_p = max(max_p, int(tail))
    pk = 0
    misses = 0
    while misses < 8 or pk <= max_p + 2:
        cand_p = parent_d / f"{pseq_prefix}{pk}"
        found_p = False
        try:
            os.lstat(cand_p)
            found_p = True
        except FileNotFoundError:
            try:
                ofd = os.open(str(cand_p), os.O_RDONLY)
                os.close(ofd)
                found_p = True
            except FileNotFoundError:
                pass
            if not found_p and allow_rename_probe:
                try:
                    os.rename(cand_p, cand_p)
                    found_p = True
                except FileNotFoundError:
                    pass
        if found_p:
            max_p = max(max_p, pk)
            misses = 0
        else:
            misses += 1
        pk += 1
        if misses >= 8 and pk > max_p + 2:
            break
    return max_p


def _allocate_ckpt_probe_pseq(parent_d: Path, ckpt_name: str, par_names: set[str], ckpt_lock: CrossFSLock) -> int:
    pseq_prefix = f".{ckpt_name}.mve_ckpt_tx_pseq."
    p = max(0, _discover_max_ckpt_probe_pseq(parent_d, ckpt_name, par_names, allow_rename_probe=False) + 1)
    while True:
        ckpt_lock.assert_active()
        p_path = parent_d / f"{pseq_prefix}{p}"
        try:
            pfd = os.open(str(p_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            p += 1
            continue
        try:
            os.close(pfd)
        except OSError:
            pass
        return p


def _has_newer_real_ckpt_tx_pseq(
    parent_d: Path, ckpt_name: str, probe_pseq: int, max_pseq: int, par_names: set[str]
) -> bool:
    real_prefix = f".{ckpt_name}.mve_ckpt_tx_real_pseq."
    for nm in par_names:
        if nm.startswith(real_prefix):
            tail = nm[len(real_prefix) :]
            if tail.isdigit() and int(tail) > probe_pseq:
                return True
    upper = max(max_pseq, probe_pseq) + 4
    for r in range(max(0, probe_pseq + 1), upper + 1):
        rp = parent_d / f"{real_prefix}{r}"
        for _pm in ("lstat", "open", "rename"):
            try:
                if _pm == "lstat":
                    os.lstat(rp)
                elif _pm == "open":
                    rfd = os.open(str(rp), os.O_RDONLY)
                    os.close(rfd)
                else:
                    os.rename(rp, rp)
                return True
            except FileNotFoundError:
                pass
    return False


def _allocate_ckpt_tx_seq_with_pseq(
    parent_d: Path, ckpt_name: str, par_names: set[str], ckpt_lock: CrossFSLock
) -> tuple[int, int]:
    claim_prefix = f".{ckpt_name}.mve_ckpt_tx_claim."
    active_probe_prefix = f".{ckpt_name}.mve_ckpt_tx_active_probe."
    creating_prefix = f".{ckpt_name}.mve_ckpt_tx_creating."
    real_pseq_prefix = f".{ckpt_name}.mve_ckpt_tx_real_pseq."
    # Advance the backend O_CREAT|O_EXCL probe-sequence barrier AND record an explicit real-transaction barrier marker!
    p_barrier = _allocate_ckpt_probe_pseq(parent_d, ckpt_name, par_names, ckpt_lock)
    real_p = parent_d / f"{real_pseq_prefix}{p_barrier}"
    try:
        rfd = os.open(str(real_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        os.close(rfd)
    except FileExistsError:
        pass
    for pj in range(p_barrier):
        for pfx_c in (active_probe_prefix, creating_prefix):
            try:
                os.unlink(parent_d / f"{pfx_c}{pj}")
            except FileNotFoundError:
                pass
    for nm in sorted(par_names):
        if nm.startswith(active_probe_prefix) or nm.startswith(creating_prefix):
            try:
                os.unlink(parent_d / nm)
            except FileNotFoundError:
                pass
    k = max(0, _discover_max_claimed_ckpt_tx_seq(parent_d, ckpt_name, par_names) + 1)
    while True:
        ckpt_lock.assert_active()
        claim_p = parent_d / f"{claim_prefix}{k}"
        try:
            cfd = os.open(str(claim_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            k += 1
            continue
        try:
            os.close(cfd)
        except OSError:
            pass
        return k, p_barrier


def _allocate_ckpt_tx_seq(parent_d: Path, ckpt_name: str, par_names: set[str], ckpt_lock: CrossFSLock) -> int:
    k, _ = _allocate_ckpt_tx_seq_with_pseq(parent_d, ckpt_name, par_names, ckpt_lock)
    return k


def _ckpt_marker_exists_any(marker_p: Path, par_names: set[str]) -> bool:
    if marker_p.name in par_names:
        return True
    for _pm in ("lstat", "open", "rename"):
        try:
            if _pm == "lstat":
                os.lstat(marker_p)
            elif _pm == "open":
                _mfd = os.open(str(marker_p), os.O_RDONLY)
                os.close(_mfd)
            else:
                os.rename(marker_p, marker_p)
            return True
        except FileNotFoundError:
            pass
    return False


def reconcile_interrupted_ckpt_tx(ckpt_d: Path, ckpt_lock: CrossFSLock) -> None:
    """Reconcile any interrupted checkpoint emptiness-verification or wipe transaction before inspecting ckpt_d."""
    import base64 as _base64, shutil as _shutil, subprocess as _subprocess, uuid as _uuid

    ckpt_lock.assert_active()
    parent_d = ckpt_d.parent
    try:
        st_par = os.lstat(parent_d)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(st_par.st_mode):
        raise RuntimeError(f"Invalid checkpoint parent directory: {parent_d}")

    tx_p = parent_d / f".{ckpt_d.name}.mve_ckpt_tx.json"
    probe_p = parent_d / f".{ckpt_d.name}.mve_ckpt_tx.probe"
    active_probe_prefix = f".{ckpt_d.name}.mve_ckpt_tx_active_probe."
    creating_prefix = f".{ckpt_d.name}.mve_ckpt_tx_creating."
    sealed_prefix = f".{ckpt_d.name}.mve_ckpt_tx_sealed."
    tx_tmp_prefix = f".{ckpt_d.name}.mve_ckpt_tx.tmp."
    stage_prefix = f".{ckpt_d.name}.tx_stage."
    trash_prefix = f".{ckpt_d.name}.tx_trash."

    try:
        os.unlink(probe_p)
    except FileNotFoundError:
        pass

    tx_exists = False
    try:
        os.lstat(tx_p)
        tx_exists = True
    except FileNotFoundError:
        tx_exists = False

    par_names = _list_ckpt_parent_names(parent_d)
    for tmp_nm in sorted(nm for nm in par_names if nm.startswith(tx_tmp_prefix)):
        try:
            os.unlink(parent_d / tmp_nm)
        except FileNotFoundError:
            pass
    iprobe_cr_p = parent_d / f".{ckpt_d.name}.mve_iprobe_creating"
    if iprobe_cr_p.name in par_names or os.path.lexists(iprobe_cr_p):
        ip_raw = iprobe_cr_p.read_bytes()
        ip_cat = _subprocess.check_output(
            [_shutil.which("cat") or "/bin/cat", "--", str(iprobe_cr_p)],
            env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
        )
        if ip_raw != ip_cat:
            raise RuntimeError(f"Inconsistent internal probe marker read on {iprobe_cr_p}")
        try:
            ip_obj = json.loads(ip_raw.decode("utf-8")) if ip_raw.strip() else None
        except Exception:
            ip_obj = None
        allowed_ip_rels = {
            "mve_train_provenance.complete.json",
            ".mve_train_provenance.seal_intent",
            ".mve_train_provenance.staged.json",
            *(f".mve_train_provenance.staged.{i}" for i in range(16)),
        }
        ip_rel = ip_obj.get("rel") if isinstance(ip_obj, dict) else None
        if isinstance(ip_obj, dict) and ip_obj.get("mve_iprobe") is True and ip_rel in allowed_ip_rels:
            cand_ip = ckpt_d / str(ip_rel)
            if os.path.lexists(cand_ip):
                st_ip = os.lstat(cand_ip)
                raw_ip_f = cand_ip.read_bytes() if stat.S_ISREG(st_ip.st_mode) else b"NONREG"
                cat_ip_f = (
                    _subprocess.check_output(
                        [_shutil.which("cat") or "/bin/cat", "--", str(cand_ip)],
                        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
                    )
                    if stat.S_ISREG(st_ip.st_mode)
                    else b"NONREG"
                )
                if (
                    stat.S_ISREG(st_ip.st_mode)
                    and st_ip.st_size == 0
                    and raw_ip_f == b""
                    and cat_ip_f == b""
                    and not has_any_epoch_sidecar_evidence(cand_ip, lock=ckpt_lock, propagate_io_errors=True)
                ):
                    ckpt_lock.assert_active()
                    os.unlink(cand_ip)
        ckpt_lock.assert_active()
        iprobe_cr_p.unlink(missing_ok=True)
        par_names = [nm for nm in par_names if nm != iprobe_cr_p.name]
    stage_names = sorted(nm for nm in par_names if nm.startswith(stage_prefix))
    trash_names = sorted(nm for nm in par_names if nm.startswith(trash_prefix))
    if tx_p.name in par_names:
        tx_exists = True

    if not tx_exists and not stage_names and not trash_names:
        # Authoritatively prove tx_p itself is absent on backend using an O_CREAT|O_EXCL probe-sequence barrier handshake!
        probe_pseq = _allocate_ckpt_probe_pseq(parent_d, ckpt_d.name, par_names, ckpt_lock)
        probe_id = _uuid.uuid4().hex
        active_probe_p = parent_d / f"{active_probe_prefix}{probe_pseq}"
        creating_probe_p = parent_d / f"{creating_prefix}{probe_pseq}"
        probe_payload = (
            json.dumps({"probe_only": True, "probe_id": probe_id, "probe_pseq": probe_pseq}) + "\n"
        ).encode("utf-8")
        creating_payload = (
            json.dumps(
                {
                    "pseq": probe_pseq,
                    "kind": "probe",
                    "probe_id": probe_id,
                    "expected_b64": _base64.b64encode(probe_payload).decode("ascii"),
                }
            )
            + "\n"
        ).encode("utf-8")
        _create_exclusive_closed(active_probe_p, probe_payload)
        _create_exclusive_closed(creating_probe_p, creating_payload)
        pt_fd, pt_s = tempfile.mkstemp(prefix=tx_tmp_prefix, dir=str(parent_d))
        pt_p = Path(pt_s)
        linked_tx_probe = False
        link_attempted = False
        excl_open_attempted = False
        try:
            off_p = 0
            while off_p < len(probe_payload):
                wn_p = os.write(pt_fd, probe_payload[off_p:])
                if wn_p <= 0:
                    raise OSError(errno.EIO, f"Short write on transaction absence probe {pt_p}")
                off_p += wn_p
            os.close(pt_fd)
            pt_fd = -1
            ckpt_lock.assert_active()
            try:
                link_attempted = True
                os.link(pt_p, tx_p)
                linked_tx_probe = True
            except FileExistsError:
                link_attempted = False
                tx_exists = True
            except OSError as lk_err:
                if lk_err.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOTSUP, errno.EPERM, errno.ENOSYS, errno.EACCES):
                    # Uncertain os.link(pt_p, tx_p) outcome: NEVER unlink tx_p (could be a hidden real transaction journal!)
                    # and KEEP active_probe_p & creating_probe_p so if os.link completed on backend, next reconcile can verify & clean!
                    raise
                link_attempted = False
                try:
                    excl_open_attempted = True
                    xfd = os.open(str(tx_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                except FileExistsError:
                    excl_open_attempted = False
                    tx_exists = True
                else:
                    try:
                        off_x = 0
                        while off_x < len(probe_payload):
                            wn_x = os.write(xfd, probe_payload[off_x:])
                            if wn_x <= 0:
                                raise OSError(errno.EIO, f"Short write on exclusive transaction probe {tx_p}")
                            off_x += wn_x
                        os.close(xfd)
                        xfd = -1
                        linked_tx_probe = True
                    except BaseException:
                        if xfd >= 0:
                            try:
                                os.close(xfd)
                            except OSError:
                                pass
                        try:
                            os.unlink(tx_p)
                            creating_probe_p.unlink(missing_ok=True)
                            active_probe_p.unlink(missing_ok=True)
                        except FileNotFoundError:
                            creating_probe_p.unlink(missing_ok=True)
                            active_probe_p.unlink(missing_ok=True)
                        except OSError:
                            # Keep creating_probe_p & active_probe_p if empty/partial tx_p survived failed cleanup unlink!
                            pass
                        raise
        except BaseException:
            if not linked_tx_probe and not link_attempted and not excl_open_attempted:
                try:
                    creating_probe_p.unlink(missing_ok=True)
                except OSError:
                    pass
                try:
                    active_probe_p.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        finally:
            if pt_fd >= 0:
                try:
                    os.close(pt_fd)
                except OSError:
                    pass
            try:
                pt_p.unlink(missing_ok=True)
            except OSError:
                pass
        if not linked_tx_probe:
            try:
                creating_probe_p.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                active_probe_p.unlink(missing_ok=True)
            except OSError:
                pass
        else:
            ckpt_lock.assert_active()
            os.unlink(tx_p)
            clean_ap = (
                {active_probe_p.name, creating_probe_p.name}
                | {f"{active_probe_prefix}{pj}" for pj in range(probe_pseq + 1)}
                | {f"{creating_prefix}{pj}" for pj in range(probe_pseq + 1)}
                | {nm for nm in par_names if nm.startswith(active_probe_prefix) or nm.startswith(creating_prefix)}
            )
            for ap_nm in sorted(clean_ap):
                try:
                    os.unlink(parent_d / ap_nm)
                except FileNotFoundError:
                    pass
            return

    orig_mode = 0o755
    recorded_stage = ""
    recorded_trash = ""
    recorded_phase = ""
    recorded_tx_seq: int | None = None
    recorded_entries: list[str] = []
    unmanaged_entries: list[str] = []
    has_explicit_unmanaged = False
    if tx_exists:
        raw_tx_b: bytes | None = None
        cat_tx_b: bytes | None = None
        py_obj = None
        cat_obj = None
        try:
            raw_tx_b = tx_p.read_bytes()
            py_obj = json.loads(raw_tx_b.decode("utf-8")) if raw_tx_b.strip() else None
        except Exception:
            py_obj = None
        try:
            cat_bin = _shutil.which("cat") or "/bin/cat"
            cat_tx_b = _subprocess.check_output([cat_bin, "--", str(tx_p)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"})
            cat_obj = json.loads(cat_tx_b.decode("utf-8")) if cat_tx_b.strip() else None
        except Exception:
            cat_obj = None

        # Only accept a probe_only record if BOTH Python and cat agree on probe_id & probe_pseq, NO newer real transaction
        # barrier (.mve_ckpt_tx_real_pseq.<r> with r > probe_pseq) exists, and matching active_probe.<probe_pseq> is live!
        cur_max_pseq_now = _discover_max_ckpt_probe_pseq(
            parent_d, ckpt_d.name, par_names, allow_rename_probe=True
        )
        if (
            not stage_names
            and not trash_names
            and isinstance(py_obj, dict)
            and isinstance(cat_obj, dict)
            and py_obj.get("probe_only") is True
            and cat_obj.get("probe_only") is True
            and isinstance(py_obj.get("probe_id"), str)
            and len(py_obj["probe_id"]) >= 16
            and py_obj.get("probe_id") == cat_obj.get("probe_id")
            and type(py_obj.get("probe_pseq")) is int
            and py_obj.get("probe_pseq") == cat_obj.get("probe_pseq")
            and 0 <= int(py_obj["probe_pseq"]) <= cur_max_pseq_now
            and not _has_newer_real_ckpt_tx_pseq(
                parent_d, ckpt_d.name, int(py_obj["probe_pseq"]), cur_max_pseq_now, par_names
            )
        ):
            live_ap = parent_d / f"{active_probe_prefix}{int(py_obj['probe_pseq'])}"
            ap_matches = False
            for ap_reader in ("py", "cat"):
                try:
                    if ap_reader == "py":
                        ap_raw = live_ap.read_bytes()
                    else:
                        cat_bin = _shutil.which("cat") or "/bin/cat"
                        ap_raw = _subprocess.check_output(
                            [cat_bin, "--", str(live_ap)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}
                        )
                    ap_obj = json.loads(ap_raw.decode("utf-8"))
                    if (
                        isinstance(ap_obj, dict)
                        and ap_obj.get("probe_id") == py_obj["probe_id"]
                        and ap_obj.get("probe_pseq") == int(py_obj["probe_pseq"])
                    ):
                        ap_matches = True
                        break
                except Exception:
                    continue
            if ap_matches:
                ckpt_lock.assert_active()
                os.unlink(tx_p)
                clean_ap = (
                    {live_ap.name}
                    | {f"{active_probe_prefix}{pj}" for pj in range(cur_max_pseq_now + 1)}
                    | {f"{creating_prefix}{pj}" for pj in range(cur_max_pseq_now + 1)}
                    | {nm for nm in par_names if nm.startswith(active_probe_prefix) or nm.startswith(creating_prefix)}
                )
                for ap_nm in sorted(clean_ap):
                    try:
                        os.unlink(parent_d / ap_nm)
                    except FileNotFoundError:
                        pass
                return

        valid_cands: list[dict] = []
        for cand in (cat_obj, py_obj):
            if isinstance(cand, dict) and isinstance(cand.get("stage_dir"), str) and isinstance(cand.get("entries"), list):
                c_seq = cand.get("tx_seq") if type(cand.get("tx_seq")) is int else None
                if not _is_ckpt_tx_seq_retired(parent_d, ckpt_d.name, c_seq, par_names):
                    valid_cands.append(cand)
        if not valid_cands:
            # Scan ALL surviving .mve_ckpt_tx_creating.<p> markers (0 <= p <= cur_max_pseq_now) from newest to oldest,
            # testing full applicability inside the loop so a newer failed-cleanup colliding probe marker NEVER masks an earlier real/probe record!
            if cur_max_pseq_now >= 0 and not trash_names and raw_tx_b is not None and cat_tx_b is not None and raw_tx_b == cat_tx_b:
                try:
                    st_tx_cur = os.lstat(tx_p)
                except Exception:
                    st_tx_cur = None
                if st_tx_cur is not None and stat.S_ISREG(st_tx_cur.st_mode) and st_tx_cur.st_size == len(raw_tx_b):
                    max_cl_now = _discover_max_claimed_ckpt_tx_seq(
                        parent_d, ckpt_d.name, par_names, allow_rename_probe=True
                    )
                    cand_cr_pseqs = set(range(cur_max_pseq_now + 1))
                    for nm_cr in par_names:
                        if nm_cr.startswith(creating_prefix):
                            t_cr = nm_cr[len(creating_prefix) :]
                            if t_cr.isdigit():
                                cand_cr_pseqs.add(int(t_cr))
                    for p_try in sorted(cand_cr_pseqs, reverse=True):
                        if p_try < 0 or p_try > cur_max_pseq_now:
                            continue
                        cr_p = parent_d / f"{creating_prefix}{p_try}"
                        cr_obj = None
                        for cr_reader in ("py", "cat"):
                            try:
                                if cr_reader == "py":
                                    cr_raw = cr_p.read_bytes()
                                else:
                                    cat_bin = _shutil.which("cat") or "/bin/cat"
                                    cr_raw = _subprocess.check_output(
                                        [cat_bin, "--", str(cr_p)],
                                        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
                                        stderr=_subprocess.DEVNULL,
                                    )
                                cand_cr = json.loads(cr_raw.decode("utf-8"))
                                if isinstance(cand_cr, dict) and cand_cr.get("pseq") == p_try:
                                    cr_obj = cand_cr
                                    break
                            except Exception:
                                continue
                        if cr_obj is None or not isinstance(cr_obj.get("expected_b64"), str):
                            continue
                        try:
                            exp_cr_b = _base64.b64decode(cr_obj["expected_b64"].encode("ascii"))
                        except Exception:
                            continue
                        if not (
                            len(raw_tx_b) < len(exp_cr_b)
                            and exp_cr_b.startswith(raw_tx_b)
                            and not _has_newer_real_ckpt_tx_pseq(
                                parent_d, ckpt_d.name, p_try, cur_max_pseq_now, par_names
                            )
                        ):
                            continue
                        cr_kind = cr_obj.get("kind")
                        if (
                            cr_kind == "probe"
                            and not stage_names
                            and (max_cl_now < 0 or _is_ckpt_tx_seq_retired(parent_d, ckpt_d.name, max_cl_now, par_names))
                        ):
                            ckpt_lock.assert_active()
                            os.unlink(tx_p)
                            for pj in range(cur_max_pseq_now + 1):
                                for pfx_c in (active_probe_prefix, creating_prefix):
                                    try:
                                        os.unlink(parent_d / f"{pfx_c}{pj}")
                                    except FileNotFoundError:
                                        pass
                            return
                        cr_seq = cr_obj.get("tx_seq")
                        cr_stage = cr_obj.get("stage_dir")
                        if (
                            cr_kind == "real"
                            and type(cr_seq) is int
                            and cr_seq >= 0
                            and cr_seq == max_cl_now
                            and isinstance(cr_stage, str)
                            and cr_stage.startswith(stage_prefix)
                            and set(stage_names).issubset({cr_stage})
                            and not _ckpt_marker_exists_any(parent_d / f"{sealed_prefix}{cr_seq}", par_names)
                        ):
                            st_ck_cr = os.lstat(ckpt_d)
                            if stat.S_ISDIR(st_ck_cr.st_mode):
                                cr_stage_p = parent_d / cr_stage
                                stage_is_empty = True
                                try:
                                    st_sd_cr = os.lstat(cr_stage_p)
                                    if not stat.S_ISDIR(st_sd_cr.st_mode):
                                        stage_is_empty = False
                                    elif _list_ckpt_parent_names(cr_stage_p):
                                        stage_is_empty = False
                                    else:
                                        ckpt_lock.assert_active()
                                        os.rmdir(cr_stage_p)
                                except FileNotFoundError:
                                    pass
                                if stage_is_empty:
                                    ckpt_lock.assert_active()
                                    os.unlink(tx_p)
                                    _retire_ckpt_tx_seq(parent_d, ckpt_d.name, cr_seq, ckpt_lock)
                                    for pj in range(cur_max_pseq_now + 1):
                                        for pfx_c in (active_probe_prefix, creating_prefix):
                                            try:
                                                os.unlink(parent_d / f"{pfx_c}{pj}")
                                            except FileNotFoundError:
                                                pass
                                    return
            raise RuntimeError(f"Incomplete, hidden, or stale-retired read of checkpoint transaction journal {tx_p}; retaining journal")
        valid_cands.sort(key=lambda o: o.get("tx_seq") if type(o.get("tx_seq")) is int else -1, reverse=True)
        tx_obj = valid_cands[0]
        if type(tx_obj.get("tx_seq")) is int:
            recorded_tx_seq = int(tx_obj["tx_seq"])
        if isinstance(tx_obj.get("orig_mode"), int) and tx_obj["orig_mode"] > 0:
            orig_mode = int(tx_obj["orig_mode"])
        recorded_stage = tx_obj["stage_dir"]
        if isinstance(tx_obj.get("trash_dir"), str):
            recorded_trash = tx_obj["trash_dir"]
        if isinstance(tx_obj.get("phase"), str):
            recorded_phase = tx_obj["phase"]
        recorded_entries = [str(x) for x in tx_obj["entries"] if isinstance(x, str) and x]
        if isinstance(tx_obj.get("unmanaged_entries"), list):
            has_explicit_unmanaged = True
            unmanaged_entries = [str(x) for x in tx_obj["unmanaged_entries"] if isinstance(x, str) and x]
        else:
            unmanaged_entries = list(recorded_entries)

    # Check if the transaction ALREADY committed the .tx_stage.* -> .tx_trash.* transition (including r9-format records without trash_dir!)
    trash_committed = recorded_phase == "trash_committed"
    effective_trash_name = recorded_trash
    if not effective_trash_name and ".tx_stage." in recorded_stage:
        effective_trash_name = recorded_stage.replace(".tx_stage.", ".tx_trash.", 1)
    rec_trash_p = (parent_d / effective_trash_name) if effective_trash_name else None
    if not trash_committed and rec_trash_p is not None:
        stage_still_exists = False
        if recorded_stage:
            try:
                os.lstat(parent_d / recorded_stage)
                stage_still_exists = True
            except FileNotFoundError:
                stage_still_exists = recorded_stage in stage_names
        if not stage_still_exists:
            try:
                st_tr = os.lstat(rec_trash_p)
                if stat.S_ISDIR(st_tr.st_mode):
                    trash_committed = True
            except FileNotFoundError:
                if effective_trash_name in trash_names:
                    trash_committed = True

    if trash_committed:
        # In r9-format records (no explicit unmanaged_entries), os.rename(stage_d, trash_d) ran AFTER unmanaged entries were restored to ckpt_d.
        eff_unmanaged = unmanaged_entries if has_explicit_unmanaged else []
        ckpt_lock.assert_active()
        try:
            st_ck_tr = os.lstat(ckpt_d)
            if not stat.S_ISDIR(st_ck_tr.st_mode):
                raise RuntimeError(f"Non-directory at {ckpt_d} during trash reconciliation")
        except FileNotFoundError:
            os.mkdir(ckpt_d, orig_mode)
        for nm in eff_unmanaged:
            try:
                os.lstat(ckpt_d / nm)
                continue
            except FileNotFoundError:
                pass
            if rec_trash_p is not None:
                ckpt_lock.assert_active()
                os.rename(rec_trash_p / nm, ckpt_d / nm)
            os.lstat(ckpt_d / nm)
        for tr_nm in list(dict.fromkeys(([effective_trash_name] if effective_trash_name else []) + trash_names)):
            if not tr_nm:
                continue
            tp = parent_d / tr_nm
            try:
                st_tp = os.lstat(tp)
                if stat.S_ISDIR(st_tp.st_mode):
                    ckpt_lock.assert_active()
                    _shutil.rmtree(tp)
            except FileNotFoundError:
                pass
        if tx_exists:
            ckpt_lock.assert_active()
            try:
                os.unlink(tx_p)
            except FileNotFoundError:
                pass
            _retire_ckpt_tx_seq(parent_d, ckpt_d.name, recorded_tx_seq, ckpt_lock)
        return

    cand_stage_names = list(dict.fromkeys(([recorded_stage] if recorded_stage else []) + stage_names))
    stage_dirs: list[Path] = []
    missing_recorded_sp: Path | None = None
    for snm in cand_stage_names:
        if not snm:
            continue
        sp = parent_d / snm
        try:
            st_s = os.lstat(sp)
            if stat.S_ISDIR(st_s.st_mode):
                stage_dirs.append(sp)
        except FileNotFoundError:
            if snm == recorded_stage:
                missing_recorded_sp = sp

    ckpt_exists = False
    try:
        st_ck = os.lstat(ckpt_d)
        if not stat.S_ISDIR(st_ck.st_mode):
            raise RuntimeError(f"Non-directory at {ckpt_d} during transaction reconciliation")
        ckpt_exists = True
    except FileNotFoundError:
        ckpt_exists = False

    if not ckpt_exists:
        ckpt_lock.assert_active()
        if len(stage_dirs) == 1:
            os.rename(stage_dirs[0], ckpt_d)
            stage_dirs = []
            ckpt_exists = True
        elif not stage_dirs and missing_recorded_sp is not None:
            # Defeat stale-negative lstat on recorded_stage by attempting direct backend rename to ckpt_d!
            try:
                os.rename(missing_recorded_sp, ckpt_d)
                missing_recorded_sp = None
                ckpt_exists = True
            except FileNotFoundError:
                if recorded_entries:
                    raise RuntimeError(
                        f"Checkpoint transaction stage {missing_recorded_sp} invisible while {ckpt_d} is absent; retaining journal"
                    )
                os.mkdir(ckpt_d, orig_mode)
                ckpt_exists = True
        else:
            if recorded_entries and not stage_dirs:
                raise RuntimeError(
                    f"Checkpoint directory {ckpt_d} and transaction stage are unavailable; retaining journal"
                )
            os.mkdir(ckpt_d, orig_mode)
            ckpt_exists = True

    for sd in stage_dirs:
        sd_entries = set(os.listdir(sd))
        with os.scandir(sd) as it_s:
            for dent in it_s:
                sd_entries.add(dent.name)
        if sd.name == recorded_stage:
            sd_entries.update(recorded_entries)
        for nm in sorted(sd_entries):
            ckpt_lock.assert_active()
            try:
                os.rename(sd / nm, ckpt_d / nm)
            except FileNotFoundError:
                os.lstat(ckpt_d / nm)
        ckpt_lock.assert_active()
        os.rmdir(sd)

    # If recorded_stage had a stale-negative lstat while ckpt_d existed, attempt per-entry backend rename before verifying!
    if missing_recorded_sp is not None:
        for nm in recorded_entries:
            try:
                os.lstat(ckpt_d / nm)
                continue
            except FileNotFoundError:
                pass
            ckpt_lock.assert_active()
            os.rename(missing_recorded_sp / nm, ckpt_d / nm)
        ckpt_lock.assert_active()
        try:
            os.rmdir(missing_recorded_sp)
        except FileNotFoundError:
            pass

    for tr_nm in trash_names:
        tp = parent_d / tr_nm
        try:
            st_tp = os.lstat(tp)
            if stat.S_ISDIR(st_tp.st_mode):
                ckpt_lock.assert_active()
                _shutil.rmtree(tp)
        except FileNotFoundError:
            pass

    # Strictly verify ckpt_d and EVERY recorded entry at its canonical path BEFORE unlinking tx_p!
    st_final = os.lstat(ckpt_d)
    if not stat.S_ISDIR(st_final.st_mode):
        raise RuntimeError(f"Canonical checkpoint path {ckpt_d} is not a directory after reconciliation")
    for nm in recorded_entries:
        os.lstat(ckpt_d / nm)

    if tx_exists:
        ckpt_lock.assert_active()
        try:
            os.unlink(tx_p)
        except FileNotFoundError:
            pass
        _retire_ckpt_tx_seq(parent_d, ckpt_d.name, recorded_tx_seq, ckpt_lock)


def verify_or_wipe_ckpt_backend_emptiness_tx(
    ckpt_d: Path,
    entries: list[str],
    ckpt_lock: CrossFSLock,
    *,
    wipe_managed_fn=None,
) -> bool:
    """Authoritatively prove zero hidden backend entries exist in ckpt_d via durable-tx-journaled os.rmdir(ckpt_d)."""
    import base64 as _base64, shutil as _shutil, subprocess as _subprocess

    reconcile_interrupted_ckpt_tx(ckpt_d, ckpt_lock)
    st_ck = os.lstat(ckpt_d)
    if not stat.S_ISDIR(st_ck.st_mode):
        return False
    orig_mode = stat.S_IMODE(st_ck.st_mode) or 0o755
    parent_d = ckpt_d.parent
    tx_p = parent_d / f".{ckpt_d.name}.mve_ckpt_tx.json"
    tx_seq, tx_pseq = _allocate_ckpt_tx_seq_with_pseq(
        parent_d, ckpt_d.name, _list_ckpt_parent_names(parent_d), ckpt_lock
    )

    stage_d = Path(tempfile.mkdtemp(prefix=f".{ckpt_d.name}.tx_stage.", dir=str(parent_d)))
    os.chmod(stage_d, orig_mode)
    trash_name = stage_d.name.replace(".tx_stage.", ".tx_trash.", 1) if wipe_managed_fn is not None else ""
    unmanaged_list = [nm for nm in entries if not wipe_managed_fn(nm)] if wipe_managed_fn is not None else list(entries)
    creating_tx_p = parent_d / f".{ckpt_d.name}.mve_ckpt_tx_creating.{tx_pseq}"
    sealed_tx_p = parent_d / f".{ckpt_d.name}.mve_ckpt_tx_sealed.{tx_seq}"

    def _atomic_write_tx(obj: dict, *, must_not_exist: bool) -> None:
        payload = (json.dumps(obj) + "\n").encode("utf-8")
        if must_not_exist:
            cr_meta = (
                json.dumps(
                    {
                        "pseq": tx_pseq,
                        "kind": "real",
                        "tx_seq": tx_seq,
                        "stage_dir": stage_d.name,
                        "expected_b64": _base64.b64encode(payload).decode("ascii"),
                    }
                )
                + "\n"
            ).encode("utf-8")
            _create_exclusive_closed(creating_tx_p, cr_meta)
        tfd, t_s = tempfile.mkstemp(prefix=f".{ckpt_d.name}.mve_ckpt_tx.tmp.", dir=str(parent_d))
        tp = Path(t_s)
        try:
            off = 0
            while off < len(payload):
                w_n = os.write(tfd, payload[off:])
                if w_n <= 0:
                    raise OSError(errno.EIO, f"Short write ({off}/{len(payload)}) on checkpoint transaction journal {tp}")
                off += w_n
            try:
                os.close(tfd)
            finally:
                tfd = -1
            if tp.read_bytes() != payload:
                raise OSError(errno.EIO, f"Read-back mismatch on staged checkpoint transaction journal {tp}")
            ckpt_lock.assert_active()
            if must_not_exist:
                # Never overwrite a hidden existing tx_p on initial transaction creation, and clean up tx_p if exclusive write/close fails!
                try:
                    os.link(tp, tx_p)
                    tp.unlink(missing_ok=True)
                except FileExistsError as exc:
                    try:
                        creating_tx_p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise RuntimeError(f"Hidden active checkpoint transaction journal exists at {tx_p}") from exc
                except OSError as lk_err:
                    if lk_err.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOTSUP, errno.EPERM, errno.ENOSYS, errno.EACCES):
                        raise
                    try:
                        xfd = os.open(str(tx_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                    except FileExistsError as exc:
                        try:
                            creating_tx_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                        raise RuntimeError(f"Hidden active checkpoint transaction journal exists at {tx_p}") from exc
                    try:
                        off_x = 0
                        while off_x < len(payload):
                            wn_x = os.write(xfd, payload[off_x:])
                            if wn_x <= 0:
                                raise OSError(errno.EIO, f"Short write on exclusive transaction journal {tx_p}")
                            off_x += wn_x
                        os.close(xfd)
                        xfd = -1
                        cat_bin_tx = _shutil.which("cat") or "/bin/cat"
                        st_tx_v = os.lstat(tx_p)
                        py_tx_v = tx_p.read_bytes()
                        cat_tx_v = _subprocess.check_output(
                            [cat_bin_tx, "--", str(tx_p)], env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}
                        )
                        if (
                            not stat.S_ISREG(st_tx_v.st_mode)
                            or st_tx_v.st_size != len(payload)
                            or py_tx_v != payload
                            or cat_tx_v != payload
                        ):
                            raise OSError(errno.EIO, f"Canonical journal read-back mismatch before sealing on {tx_p}")
                    except BaseException:
                        if xfd >= 0:
                            try:
                                os.close(xfd)
                            except OSError:
                                pass
                        try:
                            os.unlink(tx_p)
                            creating_tx_p.unlink(missing_ok=True)
                        except FileNotFoundError:
                            try:
                                creating_tx_p.unlink(missing_ok=True)
                            except OSError:
                                pass
                        except OSError:
                            pass
                        raise
                    tp.unlink(missing_ok=True)
            else:
                os.replace(tp, tx_p)
                _refresh_fuse_cache_nondestructive(tx_p)
                rb_ok = False
                for _rb_delay in _phase2_verify_delays(tx_p, True):
                    if _rb_delay > 0.0:
                        time.sleep(_rb_delay)
                        ckpt_lock.assert_active()
                        _refresh_fuse_cache_nondestructive(tx_p)
                    if tx_p.read_bytes() == payload:
                        rb_ok = True
                        break
                if not rb_ok:
                    raise OSError(errno.EIO, f"Read-back mismatch after journal update on {tx_p}")
        except BaseException:
            if tfd >= 0:
                try:
                    os.close(tfd)
                except OSError:
                    pass
            try:
                tp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    try:
        _atomic_write_tx(
            {
                "tx_seq": tx_seq,
                "phase": "staging",
                "stage_dir": stage_d.name,
                "trash_dir": trash_name,
                "orig_mode": orig_mode,
                "entries": list(entries),
                "unmanaged_entries": unmanaged_list,
            },
            must_not_exist=True,
        )
        # Seal journal creation BEFORE moving any shard out of ckpt_d so incomplete exclusive creation is 100% disjoint!
        sfd, st_s = tempfile.mkstemp(prefix=f".{ckpt_d.name}.mve_ckpt_tx.tmp.", dir=str(parent_d))
        stp = Path(st_s)
        try:
            with os.fdopen(sfd, "wb") as sfh:
                sfd = -1
                sfh.write((json.dumps({"tx_seq": tx_seq, "pseq": tx_pseq, "stage_dir": stage_d.name}) + "\n").encode("utf-8"))
            os.replace(stp, sealed_tx_p)
            _refresh_fuse_cache_nondestructive(sealed_tx_p)
        except BaseException:
            if sfd >= 0:
                try:
                    os.close(sfd)
                except OSError:
                    pass
            try:
                stp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        try:
            creating_tx_p.unlink(missing_ok=True)
        except OSError:
            pass
    except BaseException:
        try:
            os.rmdir(stage_d)
        except OSError:
            pass
        raise

    moved: list[str] = []
    try:
        for nm in entries:
            ckpt_lock.assert_active()
            os.rename(ckpt_d / nm, stage_d / nm)
            moved.append(nm)
        ckpt_lock.assert_active()
        os.rmdir(ckpt_d)
    except BaseException:
        for nm in reversed(moved):
            ckpt_lock.assert_active()
            os.rename(stage_d / nm, ckpt_d / nm)
        ckpt_lock.assert_active()
        os.rmdir(stage_d)
        ckpt_lock.assert_active()
        os.unlink(tx_p)
        _retire_ckpt_tx_seq(parent_d, ckpt_d.name, tx_seq, ckpt_lock)
        return False

    # Kernel os.rmdir(ckpt_d) succeeded: 100% authoritative proof that ZERO hidden entries existed in ckpt_d!
    if wipe_managed_fn is None:
        ckpt_lock.assert_active()
        os.rename(stage_d, ckpt_d)
        ckpt_lock.assert_active()
        os.unlink(tx_p)
        _retire_ckpt_tx_seq(parent_d, ckpt_d.name, tx_seq, ckpt_lock)
        return True

    ckpt_lock.assert_active()
    os.mkdir(ckpt_d, orig_mode)
    for nm in moved:
        if not wipe_managed_fn(nm):
            ckpt_lock.assert_active()
            os.rename(stage_d / nm, ckpt_d / nm)
    trash_d = parent_d / trash_name
    ckpt_lock.assert_active()
    os.rename(stage_d, trash_d)
    _atomic_write_tx(
        {
            "tx_seq": tx_seq,
            "phase": "trash_committed",
            "stage_dir": stage_d.name,
            "trash_dir": trash_name,
            "orig_mode": orig_mode,
            "entries": unmanaged_list,
            "unmanaged_entries": unmanaged_list,
        },
        must_not_exist=False,
    )
    ckpt_lock.assert_active()
    os.unlink(tx_p)
    _retire_ckpt_tx_seq(parent_d, ckpt_d.name, tx_seq, ckpt_lock)
    _shutil.rmtree(trash_d)
    for p_entry in list(os.listdir(ckpt_d.parent)):
        if p_entry.startswith(f".{ckpt_d.name}.tx_trash."):
            tp = ckpt_d.parent / p_entry
            if os.path.isdir(tp) and not os.path.islink(tp):
                _shutil.rmtree(tp)
    return True


class _ExclusiveWriteError(OSError):
    """Raised when O_CREAT|O_EXCL created the file on disk, then writing/closing its payload failed."""


def _create_exclusive_closed(dst: Path, payload: bytes) -> bool:
    """Atomically create dst via O_CREAT|O_EXCL, write payload, and close fd. Returns False if dst exists."""
    import re as _re

    try:
        fd = os.open(str(dst), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    try:
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(payload)
    except BaseException as exc:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        # Never unlink append-only lease slot/done or abort markers (preserves epoch occupancy across partial_slot_abort!).
        if not _re.search(r"\.(?:slot|done|mve_aborted)\.\d+(?:\.\d+)?$", dst.name):
            try:
                dst.unlink(missing_ok=True)
            except OSError:
                pass
        if isinstance(exc, OSError):
            raise _ExclusiveWriteError(exc.errno, f"Partial write/close after creating {dst}: {exc}") from exc
        raise
    return True


class CrossFSLock:
    """Context-managed exclusive lock working across POSIX and OSS FUSE mounts."""

    def __init__(
        self,
        lock_file: str | Path,
        timeout_sec: float = 240.0,
        stale_lease_sec: float = 75.0,
        heartbeat_sec: float = 5.0,
    ) -> None:
        self.lock_path = Path(lock_file)
        self.timeout_sec = float(timeout_sec)
        self.stale_lease_sec = float(stale_lease_sec)
        self.heartbeat_sec = float(heartbeat_sec)
        self.mode: str | None = None
        self._host_fh = None
        self._target_fh = None
        self._epoch: int | None = None
        self._token: str = ""
        self._seq: int = 0
        self._last_hb_ok_mono: float = 0.0
        self._fenced: bool = False
        self._hb_stop = threading.Event()
        self._hb_thread: threading.Thread | None = None

    def _slot_path(self, epoch: int) -> Path:
        return Path(f"{self.lock_path}.slot.{epoch}")

    def _done_path(self, epoch: int) -> Path:
        return Path(f"{self.lock_path}.done.{epoch}")

    def _hb_path(self, token: str) -> Path:
        return Path(f"{self.lock_path}.hb.{token}")

    @property
    def is_fenced(self) -> bool:
        if self.mode != "lease" or self._epoch is None:
            return False
        if self._fenced:
            return True
        if self._last_hb_ok_mono > 0.0 and (time.monotonic() - self._last_hb_ok_mono) >= (0.75 * self.stale_lease_sec):
            self._fenced = True
            return True
        if self._done_path(self._epoch).exists():
            self._fenced = True
            return True
        if self._last_hb_ok_mono > 0.0 and (time.monotonic() - self._last_hb_ok_mono) >= (0.75 * self.stale_lease_sec):
            self._fenced = True
            return True
        return False

    def assert_active(self) -> None:
        """Fail closed before mutating shared state if lock is unheld or FUSE epoch lease was fenced."""
        if self.mode is None:
            raise RuntimeError(f"CrossFSLock is not currently held: {self.lock_path}")
        if self.mode == "lease":
            if self._epoch is None or not self._token:
                raise RuntimeError(f"Invalid FUSE lease state on {self.lock_path}")
            if self.is_fenced:
                raise RuntimeError(f"FUSE epoch lease lost or fenced on epoch {self._epoch}: {self.lock_path}")

    def write_heartbeat_once(self) -> None:
        if self.mode != "lease" or not self._token or self._epoch is None:
            return
        if self.is_fenced:
            raise RuntimeError(f"FUSE lease already fenced on epoch {self._epoch}: {self.lock_path}")
        hb_start_mono = time.monotonic()
        next_seq = self._seq + 1
        hb_payload = (json.dumps({"token": self._token, "epoch": self._epoch, "seq": next_seq}) + "\n").encode("utf-8")
        _write_atomic_closed(self._hb_path(self._token), hb_payload)
        now_after = time.monotonic()
        if (
            (self._last_hb_ok_mono > 0.0 and (now_after - self._last_hb_ok_mono) >= (0.75 * self.stale_lease_sec))
            or (now_after - hb_start_mono) >= (0.5 * self.stale_lease_sec)
            or self._done_path(self._epoch).exists()
        ):
            self._fenced = True
            raise RuntimeError(f"FUSE lease fenced during slow heartbeat on epoch {self._epoch}: {self.lock_path}")
        self._seq = next_seq
        self._last_hb_ok_mono = hb_start_mono

    def _start_heartbeat_thread(self) -> None:
        if self.mode != "lease" or self._hb_thread is not None:
            return
        self._hb_stop.clear()
        retry_interval = min(0.5, max(0.05, self.heartbeat_sec * 0.2))

        def _loop() -> None:
            wait_s = self.heartbeat_sec
            while not self._hb_stop.wait(wait_s):
                try:
                    self.write_heartbeat_once()
                    wait_s = self.heartbeat_sec
                except RuntimeError:
                    self._fenced = True
                    return
                except OSError:
                    if (time.monotonic() - self._last_hb_ok_mono) >= (0.75 * self.stale_lease_sec):
                        self._fenced = True
                    wait_s = retry_interval

        th = threading.Thread(target=_loop, name="mve-fuse-lock-hb", daemon=True)
        th.start()
        self._hb_thread = th

    def _find_open_epoch(self, start_epoch: int = 0) -> int:
        e = max(0, int(start_epoch))
        while self._done_path(e).exists():
            e += 1
        return e

    def _inspect_epoch(self, epoch: int, my_boot_id: str, my_pid_ns: str, my_host: str) -> tuple[tuple, bool, bool]:
        """Inspect slot.{epoch} and its heartbeat.

        Returns (obs_state, can_age, same_ns_dead):
          - can_age=True ONLY for deterministic stagnant states (valid unchanged seq, missing hb, or
            0-byte uninitialized slot). Any reader OSError or corrupt read sets can_age=False so a
            waiter experiencing transient I/O glitches NEVER evicts a healthy owner.
          - same_ns_dead=True ONLY when boot_id, Linux PID namespace inode, and hostname all match
            this process AND the recorded local PID/starttime is confirmed dead.
        """
        try:
            if self._done_path(epoch).exists():
                return (("done", epoch), False, False)
        except OSError:
            return (("done_io_err", epoch), False, False)
        sp = self._slot_path(epoch)
        try:
            raw = sp.read_bytes()
        except FileNotFoundError:
            return (("no_slot", epoch), False, False)
        except OSError:
            return (("io_err", epoch), False, False)

        if len(raw) == 0:
            return (("empty_slot", epoch), True, False)

        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return (("parse_err", epoch), False, False)

        if not (isinstance(obj, dict) and isinstance(obj.get("token"), str) and len(obj["token"]) >= 16):
            return (("bad_slot", epoch), False, False)

        tok = obj["token"]
        same_boot_dead = False
        if (
            my_boot_id
            and my_pid_ns
            and obj.get("boot_id") == my_boot_id
            and obj.get("pid_ns") == my_pid_ns
            and obj.get("host") == my_host
            and type(obj.get("pid")) is int
        ):
            st_exp = obj.get("starttime") if isinstance(obj.get("starttime"), str) else ""
            if not _is_local_pid_alive(obj["pid"], st_exp):
                same_boot_dead = True

        hbp = self._hb_path(tok)
        try:
            hb_raw = hbp.read_bytes()
        except FileNotFoundError:
            # .hb.<tok> is pre-created BEFORE .slot.<epoch> and unlinked ONLY AFTER .done.<epoch>,
            # so ENOENT without .done.<epoch> is either an in-flight release or reader FUSE glitch: fail closed!
            return (("missing_hb", epoch, tok), False, same_boot_dead)
        except OSError:
            return (("hb_io_err", epoch), False, False)

        try:
            hb_obj = json.loads(hb_raw.decode("utf-8"))
        except Exception:
            return (("hb_parse_err", epoch), False, False)

        if isinstance(hb_obj, dict) and type(hb_obj.get("seq")) is int and hb_obj["seq"] >= 1:
            return (("seq", epoch, tok, hb_obj["seq"]), True, same_boot_dead)
        return (("hb_invalid", epoch), False, False)

    def _try_reap_epoch(self, epoch: int, expected_state: tuple, my_boot_id: str, my_pid_ns: str, my_host: str) -> bool:
        """Re-verify epoch stagnation and close epoch via atomic .done.{epoch} creation (never unlinks .slot)."""
        cur_state, cur_can_age, cur_dead = self._inspect_epoch(epoch, my_boot_id, my_pid_ns, my_host)
        if cur_state == ("done", epoch):
            return True
        if not cur_dead and (not cur_can_age or cur_state != expected_state):
            return False
        payload = (
            json.dumps(
                {
                    "epoch": epoch,
                    "closed_by": "reaper",
                    "reaper_host": socket.gethostname(),
                    "reaper_pid": os.getpid(),
                    "observed_state": list(cur_state),
                }
            )
            + "\n"
        ).encode("utf-8")
        try:
            _create_exclusive_closed(self._done_path(epoch), payload)
        except OSError:
            return False
        return self._done_path(epoch).exists()

    def acquire(self, start_heartbeat: bool = True) -> CrossFSLock:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        real_target = os.path.realpath(str(self.lock_path))
        deadline = time.monotonic() + self.timeout_sec

        # 1. Host-local kernel flock on real /tmp (always supports flock on standard Linux/macOS hosts,
        #    OS-kernel auto-released on SIGKILL; if /tmp itself is ever a FUSE mount rejecting open("a+")
        #    or flock with FLOCK_UNSUPPORTED_ERRNOS, degrade gracefully to FUSE epoch lease mode).
        host_dir = _local_tmp_root() / f"mve_fslocks_{os.geteuid()}"
        host_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        digest = hashlib.sha256(real_target.encode("utf-8")).hexdigest()[:32]
        host_lock_p = host_dir / f"{digest}.flock"
        host_fh = None
        host_locked = False
        host_flock_unsupported = False
        try:
            try:
                host_fh = open(host_lock_p, "a+", encoding="utf-8")
                os.set_inheritable(host_fh.fileno(), False)
                while True:
                    try:
                        fcntl.flock(host_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        host_locked = True
                        self._host_fh = host_fh
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out acquiring host-local flock for {self.lock_path}")
                        time.sleep(0.1)
            except OSError as exc:
                if not isinstance(exc, TimeoutError) and exc.errno in FLOCK_UNSUPPORTED_ERRNOS:
                    host_flock_unsupported = True
                    if host_fh is not None:
                        try:
                            host_fh.close()
                        except OSError:
                            pass
                        host_fh = None
                else:
                    raise

            # 2. Attempt direct kernel flock on target filesystem unless FUSE lease mode is forced.
            #    NOTE: Object-storage FUSE mounts raise OSError(Errno 95 / EOPNOTSUPP) directly inside
            #    open(existing_file, "a+") as well as inside fcntl.flock(); BOTH must fall back cleanly
            #    to the append-only monotonic FUSE epoch lease protocol.
            force_lease = os.environ.get("MVE_FORCE_FUSE_LEASE_LOCK") == "1" or host_flock_unsupported
            use_lease = force_lease
            if not force_lease:
                target_fh = None
                try:
                    target_fh = open(self.lock_path, "a+", encoding="utf-8")
                    os.set_inheritable(target_fh.fileno(), False)
                    while True:
                        try:
                            fcntl.flock(target_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            self._target_fh = target_fh
                            target_fh = None
                            self.mode = "flock"
                            return self
                        except BlockingIOError:
                            if time.monotonic() >= deadline:
                                raise TimeoutError(f"Timed out acquiring flock on {self.lock_path}")
                            time.sleep(0.1)
                except OSError as exc:
                    if not isinstance(exc, TimeoutError) and exc.errno in FLOCK_UNSUPPORTED_ERRNOS:
                        use_lease = True
                    else:
                        raise
                finally:
                    if target_fh is not None:
                        try:
                            target_fh.close()
                        except OSError:
                            pass

            # 3. Append-only monotonic epoch FUSE lease fallback (for ossfs Errno 95 EOPNOTSUPP).
            assert use_lease
            my_boot_id = _read_boot_id()
            my_pid_ns = _read_pid_ns()
            my_host = socket.gethostname()
            epoch_cursor = 0
            watched_epoch: int | None = None
            last_state: tuple | None = None
            last_change_mono = time.monotonic()

            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring FUSE epoch lease lock on {self.lock_path}")

                # Always scan from 0 so the prefix invariant (.done.0 .. .done.{epoch-1} all exist) is unbreakable.
                epoch = self._find_open_epoch(0)

                if not self._slot_path(epoch).exists():
                    my_token = uuid.uuid4().hex
                    hb_init_mono = time.monotonic()
                    init_hb = (json.dumps({"token": my_token, "epoch": epoch, "seq": 1}) + "\n").encode("utf-8")
                    _write_atomic_closed(self._hb_path(my_token), init_hb)
                    slot_meta = (
                        json.dumps(
                            {
                                "epoch": epoch,
                                "token": my_token,
                                "host": my_host,
                                "boot_id": my_boot_id,
                                "pid_ns": my_pid_ns,
                                "pid": os.getpid(),
                                "starttime": _read_proc_starttime(os.getpid()),
                            }
                        )
                        + "\n"
                    ).encode("utf-8")
                    won = False
                    try:
                        won = _create_exclusive_closed(self._slot_path(epoch), slot_meta)
                    except _ExclusiveWriteError:
                        # We created .slot.{epoch} exclusively, then payload write failed: close .done.{epoch} so no partial residue blocks waiters!
                        abort_done = (json.dumps({"epoch": epoch, "token": my_token, "closed_by": "partial_slot_abort"}) + "\n").encode("utf-8")
                        done_ok = False
                        try:
                            _create_exclusive_closed(self._done_path(epoch), abort_done)
                            done_ok = self._done_path(epoch).exists()
                        except OSError:
                            done_ok = False
                        if done_ok:
                            try:
                                self._hb_path(my_token).unlink(missing_ok=True)
                            except OSError:
                                pass
                        raise
                    except Exception:
                        try:
                            self._hb_path(my_token).unlink(missing_ok=True)
                        except OSError:
                            pass
                        raise

                    if not won:
                        try:
                            self._hb_path(my_token).unlink(missing_ok=True)
                        except OSError:
                            pass
                    else:
                        self.mode = "lease"
                        self._epoch = epoch
                        self._token = my_token
                        self._seq = 1
                        self._last_hb_ok_mono = hb_init_mono
                        self._fenced = False
                        # Post-open fence check BEFORE starting background heartbeat thread (zero thread leak on EIO!).
                        if self.is_fenced:
                            retire_done = (json.dumps({"epoch": epoch, "token": my_token, "closed_by": "slow_claim_retire"}) + "\n").encode("utf-8")
                            done_ok = False
                            try:
                                _create_exclusive_closed(self._done_path(epoch), retire_done)
                                done_ok = self._done_path(epoch).exists()
                            except OSError:
                                done_ok = False
                            self.mode = None
                            self._epoch = None
                            self._token = ""
                            if done_ok:
                                try:
                                    self._hb_path(my_token).unlink(missing_ok=True)
                                except OSError:
                                    pass
                            watched_epoch = None
                            last_state = None
                            continue
                        if start_heartbeat:
                            self._start_heartbeat_thread()
                        return self

                obs_state, can_age, same_boot_dead = self._inspect_epoch(epoch, my_boot_id, my_pid_ns, my_host)
                if obs_state == ("done", epoch):
                    watched_epoch = None
                    last_state = None
                    continue
                if obs_state == ("no_slot", epoch):
                    continue

                now_mono = time.monotonic()
                if watched_epoch != epoch or not can_age or obs_state != last_state:
                    watched_epoch = epoch
                    last_state = obs_state if can_age else None
                    last_change_mono = now_mono

                if same_boot_dead or (can_age and (now_mono - last_change_mono) >= self.stale_lease_sec):
                    if self._try_reap_epoch(epoch, obs_state, my_boot_id, my_pid_ns, my_host):
                        watched_epoch = None
                        last_state = None
                        last_change_mono = time.monotonic()
                        continue

                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring FUSE epoch lease lock on {self.lock_path}")
                time.sleep(min(0.15, max(0.01, deadline - time.monotonic())))
        except Exception:
            if self._hb_thread is not None:
                self._hb_stop.set()
                if self._hb_thread.is_alive():
                    self._hb_thread.join(timeout=2.0)
                self._hb_thread = None
            if self.mode == "lease" and self._epoch is not None and self._token:
                ep_err, tok_err = self._epoch, self._token
                self._epoch = None
                self._token = ""
                err_done = (json.dumps({"epoch": ep_err, "token": tok_err, "closed_by": "acquire_cleanup"}) + "\n").encode("utf-8")
                done_ok = False
                try:
                    _create_exclusive_closed(self._done_path(ep_err), err_done)
                    done_ok = self._done_path(ep_err).exists()
                except OSError:
                    done_ok = False
                if done_ok:
                    try:
                        self._hb_path(tok_err).unlink(missing_ok=True)
                    except OSError:
                        pass
            self.mode = None
            self._epoch = None
            self._token = ""
            self._host_fh = None
            if host_fh is not None:
                try:
                    if host_locked:
                        fcntl.flock(host_fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                finally:
                    try:
                        host_fh.close()
                    except OSError:
                        pass
            raise

    def release(self) -> None:
        if self._hb_thread is not None:
            self._hb_stop.set()
            if self._hb_thread.is_alive():
                self._hb_thread.join(timeout=2.0)
            self._hb_thread = None

        if self.mode == "lease" and self._epoch is not None and self._token:
            ep = self._epoch
            tok = self._token
            self._epoch = None
            self._token = ""
            # Release ONLY closes our own epoch ep via .done.{ep} (never touches any successor epoch > ep!).
            # Keep .hb.{tok} intact if .done.{ep} creation fails so remote waiters can still age out the frozen seq!
            done_payload = (
                json.dumps({"epoch": ep, "token": tok, "closed_by": "owner"}) + "\n"
            ).encode("utf-8")
            done_ok = False
            try:
                _create_exclusive_closed(self._done_path(ep), done_payload)
                done_ok = self._done_path(ep).exists()
            except OSError:
                done_ok = False
            if done_ok:
                try:
                    self._hb_path(tok).unlink(missing_ok=True)
                except OSError:
                    pass

        if self._target_fh is not None:
            tfh = self._target_fh
            self._target_fh = None
            try:
                fcntl.flock(tfh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            finally:
                tfh.close()

        if self._host_fh is not None:
            hfh = self._host_fh
            self._host_fh = None
            try:
                fcntl.flock(hfh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            finally:
                hfh.close()

        self.mode = None

    def __enter__(self) -> CrossFSLock:
        return self.acquire(start_heartbeat=True)

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def _daemon_hold_cli(
    lock_file: Path,
    timeout_sec: float,
    parent_pid: int,
    stale_lease_sec: float,
    heartbeat_sec: float,
) -> int:
    parent_starttime = _read_proc_starttime(parent_pid) if parent_pid > 0 else ""
    # Fork FIRST while single-threaded, then acquire directly inside the child so the child's
    # true PID/starttime and open file descriptors own the lock from microsecond zero!
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            os.setsid()
        except OSError:
            pass
        stop_requested = False

        def _on_sig(_signum, _frame) -> None:
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGTERM, _on_sig)
        signal.signal(signal.SIGINT, _on_sig)
        lock = CrossFSLock(
            lock_file,
            timeout_sec=timeout_sec,
            stale_lease_sec=stale_lease_sec,
            heartbeat_sec=heartbeat_sec,
        )
        acquired = False
        try:
            try:
                lock.acquire(start_heartbeat=False)
                acquired = True
            except Exception as exc:
                msg = f"ERR:{type(exc).__name__}: {exc}\n".encode("utf-8", errors="replace")
                try:
                    os.write(w_fd, msg)
                except OSError:
                    pass
                os.close(w_fd)
                w_fd = -1
                os._exit(2)

            devnull_fd = os.open(os.devnull, os.O_RDWR)
            for std_fd in (0, 1, 2):
                try:
                    os.dup2(devnull_fd, std_fd)
                except OSError:
                    pass
            if devnull_fd > 2:
                os.close(devnull_fd)
            os.write(w_fd, b"READY\n")
            os.close(w_fd)
            w_fd = -1

            retry_interval = min(0.5, max(0.05, heartbeat_sec * 0.2))
            next_hb = time.monotonic() + heartbeat_sec
            fenced_parent = False

            def _signal_parent(sig: int) -> None:
                my_pgid = -1
                try:
                    my_pgid = os.getpgrp()
                except OSError:
                    pass
                sent = False
                try:
                    pgid = os.getpgid(parent_pid)
                    if pgid > 1 and pgid == parent_pid and pgid != my_pgid:
                        os.killpg(pgid, sig)
                        sent = True
                except OSError:
                    sent = False
                if not sent:
                    try:
                        os.kill(parent_pid, sig)
                    except OSError:
                        pass

            def _fence_and_await_parent() -> None:
                nonlocal fenced_parent
                fenced_parent = True
                if parent_pid <= 0 or not _is_local_pid_alive(parent_pid, parent_starttime):
                    return
                _signal_parent(signal.SIGTERM)
                term_deadline = time.monotonic() + min(2.0, max(0.2, 0.1 * stale_lease_sec))
                while time.monotonic() < term_deadline:
                    if not _is_local_pid_alive(parent_pid, parent_starttime):
                        return
                    time.sleep(0.05)
                # Once fencing starts, keep signaling and NEVER return while parent_pid remains alive!
                while _is_local_pid_alive(parent_pid, parent_starttime):
                    _signal_parent(signal.SIGKILL)
                    time.sleep(0.2)

            while not stop_requested:
                if parent_pid > 0 and not _is_local_pid_alive(parent_pid, parent_starttime):
                    break
                if lock.mode == "lease":
                    fenced_now = False
                    try:
                        fenced_now = lock.is_fenced
                    except OSError:
                        fenced_now = (time.monotonic() - lock._last_hb_ok_mono) >= (0.75 * stale_lease_sec)
                    if fenced_now:
                        _fence_and_await_parent()
                        break
                    now_m = time.monotonic()
                    if now_m >= next_hb:
                        try:
                            lock.write_heartbeat_once()
                            next_hb = time.monotonic() + heartbeat_sec
                        except RuntimeError:
                            _fence_and_await_parent()
                            break
                        except OSError:
                            next_hb = time.monotonic() + retry_interval
                time.sleep(0.2)
        finally:
            if w_fd >= 0:
                try:
                    os.close(w_fd)
                except OSError:
                    pass
            # Never voluntarily release a fenced lock while parent_pid remains alive!
            if acquired and (
                parent_pid <= 0
                or not _is_local_pid_alive(parent_pid, parent_starttime)
                or (stop_requested and not fenced_parent)
            ):
                lock.release()
            os._exit(0)

    # Parent waits synchronously for child's READY or ERR handshake before returning child PID.
    os.close(w_fd)
    chunks: list[bytes] = []
    while True:
        buf = os.read(r_fd, 4096)
        if not buf:
            break
        chunks.append(buf)
    os.close(r_fd)
    handshake = b"".join(chunks).decode("utf-8", errors="replace")
    if handshake != "READY\n":
        try:
            os.waitpid(pid, 0)
        except OSError:
            pass
        sys.stderr.write(handshake if handshake else f"ERROR: Lock daemon exited before READY for {lock_file}\n")
        os._exit(2)
    sys.stdout.write(f"{pid}\n")
    sys.stdout.flush()
    os._exit(0)


def _self_test() -> None:
    import subprocess

    with tempfile.TemporaryDirectory(prefix="mve_fslock_test_") as td:
        base = Path(td)
        # 1. Process-level daemon-hold contention + SIGTERM release in both flock and FUSE lease modes.
        for force_fuse in ("0", "1"):
            env = {**os.environ, "MVE_FORCE_FUSE_LEASE_LOCK": force_fuse}
            lf = base / f"lock_mode_{force_fuse}.flock"
            out = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    __file__,
                    "--daemon-hold",
                    "--lock-file",
                    str(lf),
                    "--timeout",
                    "5",
                    "--parent-pid",
                    str(os.getpid()),
                ],
                env=env,
                text=True,
            ).strip()
            holder_pid = int(out)
            try:
                if force_fuse == "1":
                    slot0 = json.loads(Path(f"{lf}.slot.0").read_text(encoding="utf-8"))
                    assert slot0["pid"] == holder_pid, (slot0["pid"], holder_pid)
                rc = subprocess.call(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        (
                            "import sys; sys.path.insert(0, sys.argv[1]); "
                            "from cm_voc.fs_lock import CrossFSLock; "
                            "CrossFSLock(sys.argv[2], timeout_sec=0.45).acquire()"
                        ),
                        str(Path(__file__).resolve().parents[1]),
                        str(lf),
                    ],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                assert rc != 0, f"Expected contention timeout under force_fuse={force_fuse}"
            finally:
                os.kill(holder_pid, signal.SIGTERM)
                for _ in range(40):
                    if not _is_local_pid_alive(holder_pid):
                        break
                    time.sleep(0.05)

            old_env = os.environ.get("MVE_FORCE_FUSE_LEASE_LOCK")
            os.environ["MVE_FORCE_FUSE_LEASE_LOCK"] = force_fuse
            try:
                with CrossFSLock(lf, timeout_sec=2.0) as lk:
                    expected_mode = "lease" if force_fuse == "1" else "flock"
                    assert lk.mode == expected_mode, (lk.mode, expected_mode)
                    if force_fuse == "1":
                        assert lk._epoch == 1, lk._epoch
            finally:
                if old_env is None:
                    os.environ.pop("MVE_FORCE_FUSE_LEASE_LOCK", None)
                else:
                    os.environ["MVE_FORCE_FUSE_LEASE_LOCK"] = old_env

        # 2. Multi-epoch FUSE lease concurrency and failure-mode unit tests:
        #    (a) Delayed owner A.release() after timeout handoff to B keeps B active and blocks C.
        #    (b) Heartbeat increment during revalidation remains retryable if owner later stops.
        #    (c) Reader heartbeat OSError fails closed without expiring an active owner.
        os.environ["MVE_FORCE_FUSE_LEASE_LOCK"] = "1"
        orig_host_tmp = globals()["_local_tmp_root"]
        node_idx = [0]
        globals()["_local_tmp_root"] = lambda: base / f"node_tmp_{node_idx[0]}"
        try:
            adv_lf = base / "adv_epoch.flock"
            node_idx[0] = 0
            a = CrossFSLock(adv_lf, timeout_sec=1.5, stale_lease_sec=0.25, heartbeat_sec=0.1).acquire(start_heartbeat=False)
            assert a._epoch == 0
            # Patch slot.0 boot_id to simulate cross-node owner A (no heartbeats).
            s0_p = Path(f"{adv_lf}.slot.0")
            s0_d = json.loads(s0_p.read_text(encoding="utf-8"))
            s0_d["boot_id"] = "remote-boot-A"
            _write_atomic_closed(s0_p, (json.dumps(s0_d) + "\n").encode("utf-8"))

            # B on node 1 reaps A after stale_lease_sec and acquires epoch 1.
            node_idx[0] = 1
            b = CrossFSLock(adv_lf, timeout_sec=1.5, stale_lease_sec=0.45, heartbeat_sec=0.1).acquire(start_heartbeat=False)
            assert b._epoch == 1
            s1_p = Path(f"{adv_lf}.slot.1")
            s1_d = json.loads(s1_p.read_text(encoding="utf-8"))
            s1_d["boot_id"] = "remote-boot-B"
            _write_atomic_closed(s1_p, (json.dumps(s1_d) + "\n").encode("utf-8"))

            # Now delayed A.release() executes AFTER B already holds epoch 1!
            a.release()
            assert not b.is_fenced, "Delayed A.release() must NEVER fence or evict B's epoch 1!"
            b.write_heartbeat_once()

            # Contender C on node 2 while B refreshes heartbeat must NOT acquire!
            node_idx[0] = 2
            c_fail = False
            try:
                CrossFSLock(adv_lf, timeout_sec=0.20, stale_lease_sec=0.50, heartbeat_sec=0.1).acquire(start_heartbeat=False)
            except TimeoutError:
                c_fail = True
            assert c_fail, "C acquired lock while B held epoch 1 after delayed A.release()!"

            # Failed reap when B advances heartbeat right before _try_reap_epoch MUST NOT block future reap!
            c_waiter = CrossFSLock(adv_lf, timeout_sec=1.5, stale_lease_sec=0.20, heartbeat_sec=0.1)
            st_before, can_age, _ = c_waiter._inspect_epoch(1, "boot-C", "pid:[3]", "node-C")
            assert can_age
            b.write_heartbeat_once()  # seq advances 2 -> 3 before reap revalidation!
            assert not c_waiter._try_reap_epoch(1, st_before, "boot-C", "pid:[3]", "node-C")
            # Now B stops heartbeating: C MUST still be able to reap epoch 1 and acquire epoch 2!
            c = c_waiter.acquire(start_heartbeat=False)
            assert c._epoch == 2

            # Reader transient OSError on heartbeat must NOT age out C!
            s2_p = Path(f"{adv_lf}.slot.2")
            s2_d = json.loads(s2_p.read_text(encoding="utf-8"))
            s2_d["boot_id"] = "remote-boot-C"
            _write_atomic_closed(s2_p, (json.dumps(s2_d) + "\n").encode("utf-8"))
            orig_read_bytes = Path.read_bytes

            def flaky_hb_read(self_p: Path) -> bytes:
                if ".hb." in self_p.name:
                    raise OSError(errno.EIO, "Simulated transient FUSE read error")
                return orig_read_bytes(self_p)

            Path.read_bytes = flaky_hb_read  # type: ignore[method-assign]
            try:
                node_idx[0] = 3
                d_timed_out = False
                try:
                    CrossFSLock(adv_lf, timeout_sec=0.35, stale_lease_sec=0.15, heartbeat_sec=0.1).acquire(start_heartbeat=False)
                except TimeoutError:
                    d_timed_out = True
                assert d_timed_out, "Reader heartbeat OSError falsely evicted healthy owner C!"
            finally:
                Path.read_bytes = orig_read_bytes  # type: ignore[method-assign]
            c.release()
        finally:
            globals()["_local_tmp_root"] = orig_host_tmp
            os.environ.pop("MVE_FORCE_FUSE_LEASE_LOCK", None)

        # 3. Regression test for ossfs Errno 95 raised directly by open(existing_lock_file, "a+")
        #    (both in-process CrossFSLock and forked --daemon-hold CLI without MVE_FORCE_FUSE_LEASE_LOCK).
        ossfs_dir = base / "ossfs_sim_mount"
        ossfs_dir.mkdir(parents=True, exist_ok=True)
        existing_flock = ossfs_dir / ".cohort_writer.flock"
        existing_flock.write_bytes(b"")  # 0-byte existing file left by prior pod on ossfs

        import builtins

        real_open = builtins.open

        def ossfs_open(file, mode="r", *args, **kwargs):
            p_str = os.fspath(file) if isinstance(file, (str, os.PathLike)) else ""
            if p_str and str(ossfs_dir.resolve()) in os.path.realpath(p_str):
                if ("+" in mode or "a" in mode) and os.path.exists(p_str):
                    raise OSError(95, "Operation not supported", p_str)
            return real_open(file, mode, *args, **kwargs)

        builtins.open = ossfs_open  # type: ignore[assignment]
        try:
            with CrossFSLock(existing_flock, timeout_sec=2.0) as lk_oss:
                assert lk_oss.mode == "lease", lk_oss.mode
                assert lk_oss._epoch == 0, lk_oss._epoch
        finally:
            builtins.open = real_open  # type: ignore[assignment]

        # Also test --daemon-hold subprocess via injected sitecustomize simulating ossfs open("a+") Errno 95.
        hook_dir = base / "ossfs_hook_pkg"
        hook_dir.mkdir(parents=True, exist_ok=True)
        (hook_dir / "sitecustomize.py").write_text(
            "import builtins, os\n"
            "_real_open = builtins.open\n"
            "_target_dir = os.environ.get('MVE_TEST_OSSFS_DIR', '')\n"
            "def _ossfs_open(file, mode='r', *a, **kw):\n"
            "    p = os.fspath(file) if isinstance(file, (str, os.PathLike)) else ''\n"
            "    if _target_dir and p and _target_dir in os.path.realpath(p) and ('+' in mode or 'a' in mode) and os.path.exists(p):\n"
            "        raise OSError(95, 'Operation not supported', p)\n"
            "    return _real_open(file, mode, *a, **kw)\n"
            "builtins.open = _ossfs_open\n",
            encoding="utf-8",
        )
        env_oss = {
            **os.environ,
            "MVE_TEST_OSSFS_DIR": str(ossfs_dir.resolve()),
            "PYTHONPATH": f"{hook_dir}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep),
        }
        env_oss.pop("MVE_FORCE_FUSE_LEASE_LOCK", None)
        daemon_pid_s = subprocess.check_output(
            [
                sys.executable,
                "-B",
                __file__,
                "--daemon-hold",
                "--lock-file",
                str(existing_flock),
                "--timeout",
                "5",
                "--parent-pid",
                str(os.getpid()),
            ],
            env=env_oss,
            text=True,
        ).strip()
        daemon_pid = int(daemon_pid_s)
        try:
            slot1 = json.loads(Path(f"{existing_flock}.slot.1").read_text(encoding="utf-8"))
            assert slot1["pid"] == daemon_pid, (slot1["pid"], daemon_pid)
        finally:
            os.kill(daemon_pid, signal.SIGTERM)
            for _ in range(40):
                if not _is_local_pid_alive(daemon_pid):
                    break
                time.sleep(0.05)
        assert Path(f"{existing_flock}.done.1").is_file()

        # Simulated ossfs FUSE stale cache tests (A1, A2, A3 non-destructive invariants):
        # 1) Zero destination unlinks and zero O_TRUNC writes across fresh, stale-first-replace, and failure paths.
        # 2) Pre-publish cached equality when backend differs MUST still execute os.replace and update backend (A1).
        # 3) Failed Phase-1 or Phase-2 replacement MUST preserve existing destination and preserve consume_src source (A2).
        # 4) Lease loss (fence_fn error) before Phase-2 replacement MUST abort before overwriting successor content (A3).
        fuse_pub_d = base / "fuse_pub_test"
        fuse_pub_d.mkdir()
        target_f = fuse_pub_d / "status.log"
        target_f.write_bytes(b"old_header\n")
        orig_replace = os.replace
        orig_unlink = os.unlink
        orig_os_open = os.open
        stale_cache: dict[str, bytes] = {}
        replace_counts: dict[str, int] = {}
        dst_unlink_calls: list[str] = []
        fail_replace_on_call: dict[str, int] = {}
        on_phase1_stale_hook = [None]

        def _sim_fuse_replace(src_s, dst_s, *a, **k):
            dst_k = os.path.abspath(str(dst_s))
            c = replace_counts.get(dst_k, 0) + 1
            replace_counts[dst_k] = c
            if fail_replace_on_call.get(dst_k) == c:
                raise OSError(errno.EIO, "Simulated FUSE replace EIO")
            existed = os.path.lexists(dst_s)
            old_b = Path(dst_s).read_bytes() if existed and os.path.isfile(dst_s) else None
            orig_replace(src_s, dst_s, *a, **k)
            if existed and old_b is not None and c == 1:
                stale_cache[dst_k] = old_b
            else:
                stale_cache.pop(dst_k, None)

        def _sim_fuse_unlink(p_s, *a, **k):
            dst_k = os.path.abspath(str(p_s))
            if not os.path.basename(dst_k).startswith("."):
                dst_unlink_calls.append(dst_k)
            return orig_unlink(p_s, *a, **k)

        def _sim_fuse_open(p_s, flags, *a, **k):
            dst_k = os.path.abspath(str(p_s))
            if (flags & os.O_TRUNC) != 0 and not os.path.basename(dst_k).startswith("."):
                raise AssertionError(f"Forbidden O_TRUNC on destination path: {dst_k}")
            if (flags & (os.O_WRONLY | os.O_RDWR)) == 0 and dst_k in stale_cache:
                if on_phase1_stale_hook[0] is not None:
                    fn = on_phase1_stale_hook[0]
                    on_phase1_stale_hook[0] = None
                    fn()
                    if dst_k not in stale_cache:
                        return orig_os_open(p_s, flags, *a, **k)
                sfd, sname = tempfile.mkstemp(dir=str(base))
                try:
                    os.write(sfd, stale_cache[dst_k])
                finally:
                    os.close(sfd)
                rfd = orig_os_open(sname, os.O_RDONLY)
                orig_unlink(sname)
                return rfd
            return orig_os_open(p_s, flags, *a, **k)

        os.replace = _sim_fuse_replace
        os.unlink = _sim_fuse_unlink
        os.open = _sim_fuse_open
        try:
            # 1) New file: 0 destination unlinks
            new_f = fuse_pub_d / "fresh.json"
            sz1, _ = publish_bytes_fuse_safe(new_f, b'{"ok": true}\n')
            assert sz1 == 13 and new_f.read_bytes() == b'{"ok": true}\n'
            assert len(dst_unlink_calls) == 0, dst_unlink_calls

            # 2) Existing file with simulated stale cache after first os.replace: recovers via Phase-2 os.replace with 0 destination unlinks!
            sz2, _ = publish_bytes_fuse_safe(target_f, b"old_header\nnew_boot_line\n")
            assert sz2 == 25 and target_f.read_bytes() == b"old_header\nnew_boot_line\n"
            assert len(dst_unlink_calls) == 0, dst_unlink_calls

            # 3) A1 regression: cached read matches requested payload while backend differs -> MUST write backend!
            a1_f = fuse_pub_d / "a1_stale_eq.json"
            a1_f.write_bytes(b"backend_old_bytes\n")
            a1_k = os.path.abspath(str(a1_f))
            replace_counts[a1_k] = 1  # next replace is c=2 so post-replace read reflects backend
            stale_cache[a1_k] = b"desired_new_bytes\n"
            publish_bytes_fuse_safe(a1_f, b"desired_new_bytes\n")
            stale_cache.pop(a1_k, None)
            assert a1_f.read_bytes() == b"desired_new_bytes\n", "A1: Backend was not updated when cache matched payload!"

            # 4) A2 regression: Phase-2 os.replace failure MUST preserve destination and MUST preserve consume_src source!
            a2_f = fuse_pub_d / "a2_preserve.json"
            a2_f.write_bytes(b"intact_v1\n")
            a2_k = os.path.abspath(str(a2_f))
            replace_counts[a2_k] = 0
            fail_replace_on_call[a2_k] = 2
            src_tmp = fuse_pub_d / ".cand_preserve.tmp"
            src_tmp.write_bytes(b"[1, 2, 3]\n")
            a2_failed = False
            try:
                publish_file_fuse_safe(src_tmp, a2_f, consume_src=True)
            except OSError:
                a2_failed = True
            fail_replace_on_call.pop(a2_k, None)
            stale_cache.pop(a2_k, None)
            assert a2_failed and a2_f.exists() and len(a2_f.read_bytes()) > 0, "A2: Destination destroyed on Phase-2 failure!"
            assert src_tmp.exists() and src_tmp.read_bytes() == b"[1, 2, 3]\n", "A2: Staged source deleted on failed publish!"
            assert len(dst_unlink_calls) == 0, dst_unlink_calls

            # 5) A3 regression: Lease loss after Phase-1 before Phase-2 replace MUST NOT overwrite successor generation!
            a3_f = fuse_pub_d / "a3_fenced.json"
            a3_f.write_bytes(b"gen0\n")
            a3_k = os.path.abspath(str(a3_f))
            replace_counts[a3_k] = 0
            lease_alive = [True]

            def _fence_chk():
                if not lease_alive[0]:
                    raise RuntimeError("Fenced lease")

            def _lose_lease_and_successor_write():
                lease_alive[0] = False
                stale_cache.pop(a3_k, None)
                orig_replace_tmp = fuse_pub_d / ".succ.tmp"
                orig_replace_tmp.write_bytes(b"successor_gen2\n")
                orig_replace(orig_replace_tmp, a3_f)

            on_phase1_stale_hook[0] = _lose_lease_and_successor_write
            a3_fenced = False
            try:
                publish_bytes_fuse_safe(a3_f, b"expired_owner_gen1\n", fence_fn=_fence_chk)
            except RuntimeError:
                a3_fenced = True
            stale_cache.pop(a3_k, None)
            assert a3_fenced and a3_f.read_bytes() == b"successor_gen2\n", "A3: Expired owner overwrote successor!"

            # 5b) D5.31 A3 regression: Lease loss DURING Phase-2 os.replace (after final pre-check!) with real CrossFSLock epochs
            #     MUST return Failure to expired owner AND preserve successor's committed content on backend!
            os.environ["MVE_FORCE_FUSE_LEASE_LOCK"] = "1"
            orig_tmp_fn = globals()["_local_tmp_root"]
            sim_node = [0]
            globals()["_local_tmp_root"] = lambda: base / f"a3_node_{sim_node[0]}"
            try:
                a3_lock_p = fuse_pub_d / ".a3_mirror.flock"
                a3_dst = fuse_pub_d / "a3_mid_replace.json"
                a3_dst.write_bytes(b"seed0\n")
                a3_dst_k = os.path.abspath(str(a3_dst))
                replace_counts[a3_dst_k] = 0

                sim_node[0] = 0
                lk_a = CrossFSLock(a3_lock_p, timeout_sec=2.5, stale_lease_sec=0.60, heartbeat_sec=0.10).acquire(start_heartbeat=False)
                s0_meta_p = Path(f"{a3_lock_p}.slot.0")
                s0_meta = json.loads(s0_meta_p.read_text(encoding="utf-8"))
                s0_meta["boot_id"] = "remote-a3-node0"
                orig_replace_s0 = fuse_pub_d / ".s0.tmp"
                orig_replace_s0.write_bytes((json.dumps(s0_meta) + "\n").encode("utf-8"))
                orig_replace(orig_replace_s0, s0_meta_p)

                injected_mid_replace = [False]
                in_race_hook = [False]
                prev_sim_replace = os.replace

                def _mid_replace_race(src_s, dst_s, *a, **k):
                    dst_abs = os.path.abspath(str(dst_s))
                    # Trigger right inside Owner A's Phase-2 os.replace (after pre-replace fence_fn already passed!)
                    if (
                        dst_abs == a3_dst_k
                        and not injected_mid_replace[0]
                        and not in_race_hook[0]
                        and replace_counts.get(a3_dst_k, 0) == 1
                    ):
                        injected_mid_replace[0] = True
                        in_race_hook[0] = True
                        try:
                            time.sleep(0.65)  # expire Owner A's epoch 0 lease inside os.replace!
                            sim_node[0] = 1
                            with CrossFSLock(a3_lock_p, timeout_sec=2.5, stale_lease_sec=0.60, heartbeat_sec=0.10) as lk_b:
                                assert lk_b._epoch == 1
                                # Exercise 3 successive publications under one lease as well!
                                publish_bytes_fuse_safe(a3_dst, b"successor_epoch1_s0\n", fence_fn=lk_b.assert_active)
                                publish_bytes_fuse_safe(a3_dst, b"successor_epoch1_s1\n", fence_fn=lk_b.assert_active)
                                publish_bytes_fuse_safe(a3_dst, b"successor_epoch1_wins\n", fence_fn=lk_b.assert_active)
                        finally:
                            in_race_hook[0] = False
                    return prev_sim_replace(src_s, dst_s, *a, **k)

                os.replace = _mid_replace_race
                a3_mid_failed = False
                try:
                    publish_bytes_fuse_safe(a3_dst, b"expired_epoch0_stale\n", fence_fn=lk_a.assert_active)
                except RuntimeError:
                    a3_mid_failed = True
                finally:
                    os.replace = prev_sim_replace
                    lk_a.release()
                stale_cache.pop(a3_dst_k, None)
                assert injected_mid_replace[0] and a3_mid_failed, "Expected mid-replace lease loss failure!"
                assert a3_dst.read_bytes() == b"successor_epoch1_wins\n", (
                    f"D5.31 A3 failed: got {a3_dst.read_bytes()!r} instead of successor!"
                )
            finally:
                globals()["_local_tmp_root"] = orig_tmp_fn
                os.environ.pop("MVE_FORCE_FUSE_LEASE_LOCK", None)

            # 6) Successful publish_file_fuse_safe with consume_src=True
            replace_counts[os.path.abspath(str(target_f))] = 0
            sz3, _ = publish_file_fuse_safe(src_tmp, target_f, consume_src=True)
            assert sz3 == 10 and not src_tmp.exists() and target_f.read_bytes() == b"[1, 2, 3]\n"
            assert len(dst_unlink_calls) == 0, dst_unlink_calls
        finally:
            os.replace = orig_replace
            os.unlink = orig_unlink
            os.open = orig_os_open

    print("CrossFSLock self-test OK (flock + existing-file ossfs Errno 95 + FUSE stale-cache publish + monotonic epoch lease verified)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daemon-hold", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--lock-file", type=Path)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--stale-lease-sec", type=float, default=75.0)
    parser.add_argument("--heartbeat-sec", type=float, default=5.0)
    parser.add_argument("--parent-pid", type=int, default=0)
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    if args.daemon_hold:
        if args.lock_file is None:
            parser.error("--daemon-hold requires --lock-file")
        _daemon_hold_cli(
            args.lock_file,
            timeout_sec=args.timeout,
            parent_pid=args.parent_pid,
            stale_lease_sec=args.stale_lease_sec,
            heartbeat_sec=args.heartbeat_sec,
        )
        return
    parser.error("Specify --daemon-hold or --self-test")


if __name__ == "__main__":
    main()
