"""Validate and merge formal canary JSONL shards for sealed or 13-arm analysis."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from extended_canary_eval import ALLOWED_EXTENDED_ARMS

CORE_ARMS = {"B0", "B1", "B2", "H1"}
EXTENDED_ARMS = ALLOWED_EXTENDED_ARMS - CORE_ARMS - {"SMOKE4B"}
ROLES = ("deployed", "candidate", "incumbent")
DEFAULT_SEEDS = (20261224, 20261225, 20261226)


def expected_groups(arms, seeds):
    return {
        (arm, seed, gen, role)
        for arm in arms
        for seed in seeds
        for gen in (range(1) if arm == "B0" else range(4))
        for role in (ROLES if gen else ("deployed",))
    }


class TrialMatrix:
    def __init__(self, groups, canary_ids):
        self.groups = groups
        self.canary_ids = canary_ids
        self.metadata = {}
        self.trials = defaultdict(lambda: defaultdict(dict))

    def add(self, row, key):
        if key not in self.groups:
            raise ValueError(f"Unexpected series {key}")
        arm, seed, gen, role = key
        task, trial = row["task_id"], row["seed"]
        if task not in self.canary_ids or type(trial) is not int or type(row["success"]) is not bool:
            raise ValueError(f"Invalid task, trial seed or success for {key}: {task!r}")
        trials = self.trials[key][task]
        if trial in trials:
            raise ValueError(f"Duplicate trial observation {(arm, gen, seed, role, task, trial)}")
        trials[trial] = row["success"]

        score = row["offline_score"]
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid offline_score for {key}")
        if row["series"] != f"{arm}:{seed}" or not row["candidate"] or not row["checkpoint"]:
            raise ValueError(f"Invalid series, candidate or checkpoint for {key}")
        meta = {field: row[field] for field in ("checkpoint", "offline_score", "candidate", "planned_budget")}
        meta["admitted"] = row.get("admitted")
        if self.metadata.setdefault(key, meta) != meta:
            raise ValueError(f"Inconsistent checkpoint or metric metadata for {key}")
        if gen and arm in CORE_ARMS:
            steps = 100 * row["compute_scale"]
            if meta["planned_budget"] != {
                "optimizer_steps": steps, "rollout_episodes": steps * 64 * 8, "rollback_sessions": 120,
            } or (role != "deployed" and type(meta["admitted"]) is not bool):
                raise ValueError(f"Invalid sealed budget or admission for {key}")

    def validate(self, references):
        missing = self.groups - self.trials.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} expected series, including {min(missing)}")
        for key, by_task in self.trials.items():
            if by_task.keys() != self.canary_ids:
                raise ValueError(f"Incomplete canary task coverage for {key}")
            counts = {len(trials) for trials in by_task.values()}
            if len(counts) != 1 or min(counts) < 8:
                raise ValueError(f"Expected a uniform count of at least 8 trials/task for {key}")
            arm, seed, gen, role = key
            trial_ids = {task: outcomes.keys() for task, outcomes in by_task.items()}
            if references.setdefault(seed, trial_ids) != trial_ids:
                raise ValueError(f"Unpaired trial seeds for {key}")
            if gen and arm in CORE_ARMS and role == "candidate":
                incumbent = self.metadata[(arm, seed, gen, "incumbent")]
                if self.metadata[key]["admitted"] != incumbent["admitted"]:
                    raise ValueError(f"Mismatched candidate/incumbent admission for {key}")


def pick_local_posix_dir() -> str:
    import os, re, subprocess
    local_fs = {"ext2", "ext3", "ext4", "xfs", "btrfs", "tmpfs", "ramfs", "overlay", "apfs", "hfs", "zfs", "f2fs"}
    mt = os.environ.get("MVE_PROC_MOUNTS", "/proc/mounts")

    def fst(p: Path) -> str:
        try:
            r = str(p.resolve())
        except OSError:
            r = str(p.absolute())
        bm, bf = "", ""
        if (
            "MVE_PROC_MOUNTS" in os.environ
            or (os.path.dirname(mt), os.path.basename(mt)) != ("/proc", "mounts")
            or Path(mt).exists()
            or sys.platform != "darwin"
        ):
            try:
                with open(mt, encoding="utf-8", errors="ignore") as fh:
                    for ln in fh:
                        ps = ln.split()
                        if len(ps) >= 3:
                            mp, fs = ps[1].replace("\\040", " "), ps[2].lower()
                            if (r == mp or r.startswith(mp.rstrip("/") + "/") or mp == "/") and len(mp) >= len(bm):
                                bm, bf = mp, fs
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
                    if (r == mp or r.startswith(mp.rstrip("/") + "/") or mp == "/") and len(mp) >= len(bm):
                        bm, bf = mp, fs
        return bf if (bm and bf) else "unknown"

    for idx_c, cand in enumerate((os.environ.get("MVE_POSIX_STAGE_DIR", "").strip(), "/tmp", "/var/tmp")):
        if not cand:
            continue
        try:
            p = Path(cand)
            if idx_c == 0 and p.is_symlink():
                continue
            rp = p.resolve(strict=True)
            if rp.is_dir() and os.access(rp, os.W_OK | os.X_OK):
                if fst(rp) in local_fs:
                    return str(rp)
        except OSError:
            continue
    raise ValueError("No verified non-FUSE local POSIX staging directory available")


def merge_trials(core_paths, extended_paths, out_core, out_all, expected_seeds, canary_ids,
                 *, expected_pool=None, expected_scale=None):
    seeds = set(expected_seeds)
    if len(seeds) < 3 or len(seeds) != len(expected_seeds) or min(seeds) < 0:
        raise ValueError("Expected at least three distinct non-negative run seeds")
    provenance_path = (out_all or out_core).with_suffix(".provenance.json")
    outputs = [out_core, provenance_path]
    if out_all is not None:
        outputs.append(out_all)
    resolved_outputs = {path.resolve() for path in outputs}
    if len(outputs) != len(resolved_outputs) or resolved_outputs & {
        path.resolve() for path in (*core_paths, *extended_paths)
    }:
        raise ValueError("Trial inputs, outputs and provenance must have distinct paths")
    if bool(extended_paths) != (out_all is not None):
        raise ValueError("--extended-trials and --out-all-jsonl must be used together")

    identity = None
    references = {}
    core = TrialMatrix(expected_groups(CORE_ARMS, seeds), canary_ids)
    expanded = TrialMatrix(expected_groups(EXTENDED_ARMS, seeds), canary_ids)
    b0_groups = expected_groups({"B0"}, seeds)
    b0_provenance = {seed: {"extended": []} for seed in sorted(seeds)}
    core_count = extended_count = discarded_count = 0
    with ExitStack() as stack:
        import errno, hashlib, os, stat, time
        IGN = (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, getattr(errno, "ENOTSUP", errno.EOPNOTSUPP), errno.EROFS)
        stage_base = pick_local_posix_dir()
        staged = {}
        for idx, path in enumerate(outputs):
            path.parent.mkdir(parents=True, exist_ok=True)
            directory = stack.enter_context(TemporaryDirectory(prefix=f".phase3-merge-{idx}-", dir=stage_base))
            staged[path] = Path(directory) / path.name
        core_out = stack.enter_context(staged[out_core].open("w", encoding="utf-8"))
        all_out = stack.enter_context(staged[out_all].open("w", encoding="utf-8")) if out_all is not None else None
        for matrix, paths in ((core, core_paths), (expanded, extended_paths)):
            for path in paths:
                extra_b0 = TrialMatrix(b0_groups, canary_ids)
                with path.open(encoding="utf-8") as fh:
                    for line_no, line in enumerate(fh, 1):
                        if not line.strip():
                            continue
                        try:
                            row = json.loads(line)
                            current = tuple(row[field] for field in ("cohort", "pool", "base_model", "compute_scale"))
                            if identity is None:
                                identity = current
                            cohort, pool, model, scale = current
                            if (current != identity or not all(isinstance(v, str) and v for v in (cohort, pool, model))
                                    or type(scale) is not int or scale not in (1, 2, 4, 8)):
                                raise ValueError(f"Inconsistent or invalid cohort/pool/model/scale {current!r}, expected {identity!r}")
                            if expected_pool is not None and (cohort, pool) != ("company_b", expected_pool):
                                raise ValueError(f"Expected company_b/{expected_pool}, received {cohort}/{pool}")
                            if expected_scale is not None and scale != expected_scale:
                                raise ValueError(f"Expected {expected_scale}x trials, received {scale}x")
                            arm, run_seed, gen = row["arm"], row["run_seed"], row["gen"]
                            if type(run_seed) is not int or type(gen) is not int:
                                raise ValueError("run_seed and gen must be integers")
                            key = arm, run_seed, gen, row.get("role", "deployed")
                            if matrix is expanded and arm == "B0":
                                extra_b0.add(row, key)
                                discarded_count += 1
                                continue
                            matrix.add(row, key)
                        except (KeyError, TypeError, ValueError, OverflowError) as exc:
                            raise ValueError(f"{path}:{line_no}: {exc}") from exc
                        output_line = line.rstrip() + "\n"
                        if matrix is core:
                            core_out.write(output_line)
                            core_count += 1
                        else:
                            extended_count += 1
                        if all_out is not None:
                            all_out.write(output_line)
                if extra_b0.trials:
                    # Multiple extended arm shards can carry separate copies of the same B0.
                    extra_b0.groups = set(extra_b0.trials)
                    extra_b0.validate(references)
                    for key, meta in extra_b0.metadata.items():
                        source = core.metadata[key]
                        score_delta = meta["offline_score"] - source["offline_score"]
                        if abs(score_delta) > 1e-9:
                            raise ValueError(f"{path}: B0 offline_score mismatch for seed {key[1]}: "
                                             f"extended={meta['offline_score']}, core={source['offline_score']}")
                        if extra_b0.trials[key] != core.trials[key]:
                            raise ValueError(f"{path}: B0 trial outcome mismatch for seed {key[1]}")
                        b0_provenance[key[1]]["extended"].append({
                            "input": str(path),
                            "checkpoint": meta["checkpoint"],
                            "offline_score": meta["offline_score"],
                            "checkpoint_path_changed": meta["checkpoint"] != source["checkpoint"],
                            "offline_score_delta": score_delta,
                        })
            if paths:
                matrix.validate(references)
        for seed, report in b0_provenance.items():
            meta = core.metadata[("B0", seed, 0, "deployed")]
            report["core"] = {field: meta[field] for field in ("checkpoint", "offline_score")}
        core_out.close()
        if all_out is not None:
            all_out.close()
        report = {
            "identity": dict(zip(("cohort", "pool", "base_model", "compute_scale"), identity)),
            "expected_seeds": sorted(seeds),
            "core_inputs": [str(path) for path in core_paths],
            "extended_inputs": [str(path) for path in extended_paths],
            "core_rows": core_count,
            "extended_rows_retained": extended_count,
            "extended_b0_rows_discarded": discarded_count,
            "b0_by_seed": b0_provenance,
        }
        staged[provenance_path].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        def _verified_file(p: Path, sz: int, dg: str) -> bool:
            try:
                if not p.is_symlink() and p.is_file() and p.stat().st_size == sz:
                    with p.open("rb") as fchk:
                        return hashlib.file_digest(fchk, "sha256").hexdigest() == dg
            except OSError:
                pass
            return False

        def _stream_copy(src_p: Path, dst_p: Path, fmode: int) -> tuple[int, str]:
            digest = hashlib.sha256()
            written = 0
            with src_p.open("rb") as fi, dst_p.open("wb") as fo:
                exp_len = os.fstat(fi.fileno()).st_size
                while chunk := fi.read(16 * 1024 * 1024):
                    fo.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
                if written != exp_len:
                    raise RuntimeError(f"Short read while copying {src_p} ({written} != {exp_len})")
                fo.flush()
                try:
                    os.fsync(fo.fileno())
                except OSError as exc:
                    if exc.errno not in IGN:
                        raise
            os.chmod(dst_p, fmode)
            return written, digest.hexdigest()

        for path, local_src in staged.items():
            if path.is_symlink():
                raise ValueError(f"Refusing symlink merge output: {path}")
            existed = path.is_file()
            prior_mode = stat.S_IMODE(path.lstat().st_mode) if existed else 0o644
            bak = (path.parent / f".{path.name}.d2bak.{os.getpid()}.{time.time_ns()}") if existed else None
            dst_tmp = path.parent / f".{path.name}.d2tmp.{os.getpid()}.{time.time_ns()}"
            retain_backup = False
            try:
                if existed and bak is not None:
                    bak_sz, bak_sha = _stream_copy(path, bak, prior_mode)
                    if not _verified_file(bak, bak_sz, bak_sha):
                        raise RuntimeError(f"Backup verification failed before merge install: {bak}")
                else:
                    bak_sz, bak_sha = 0, ""
                total, exp_sha = _stream_copy(local_src, dst_tmp, prior_mode)
                for a in range(6):
                    if _verified_file(dst_tmp, total, exp_sha):
                        break
                    time.sleep(0.25 * (a + 1))
                else:
                    raise RuntimeError(f"Staged merge output size mismatch: {dst_tmp}")
                retain_backup = bak is not None
                os.replace(dst_tmp, path)
                for a in range(6):
                    if _verified_file(path, total, exp_sha):
                        retain_backup = False
                        break
                    time.sleep(0.25 * (a + 1))
                else:
                    rec_err = None
                    try:
                        if existed and bak is not None:
                            os.replace(bak, path)
                            if not _verified_file(path, bak_sz, bak_sha):
                                rec_err = "restored file failed verification"
                        elif not existed:
                            path.unlink(missing_ok=True)
                    except OSError as exc:
                        rec_err = str(exc)
                    if rec_err:
                        raise RuntimeError(f"Published merge output verification failed: {path} (recovery error: {rec_err})")
                    raise RuntimeError(f"Published merge output verification failed: {path}")
            finally:
                try:
                    dst_tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                if bak is not None and not retain_backup:
                    try:
                        bak.unlink(missing_ok=True)
                    except OSError:
                        pass


def _self_test():
    seeds = DEFAULT_SEEDS
    canaries = {"task:0", "task:1"}

    def write_shard(path, arms, *, copied_b0=False, b0_score=0.5, corrupt=None):
        with path.open("w", encoding="utf-8") as fh:
            for arm, seed, gen, role in sorted(expected_groups(arms, seeds)):
                for task in sorted(canaries):
                    for trial in range(8):
                        steps = 100
                        row = {
                            "arm": arm, "run_seed": seed, "gen": gen, "role": role,
                            "cohort": "company_a", "pool": "pool_a", "base_model": "Qwen3-8B",
                            "compute_scale": 1, "task_id": task, "seed": trial, "success": True,
                            "series": f"{arm}:{seed}", "candidate": f"{arm}:{seed}:{gen}:{role}",
                            "checkpoint": "/other-b0" if copied_b0 and arm == "B0" else f"/ckpt/{arm}/{seed}/{gen}/{role}",
                            "offline_score": b0_score if arm == "B0" else 0.5, "admitted": True,
                            "planned_budget": {
                                "optimizer_steps": steps, "rollout_episodes": steps * 64 * 8, "rollback_sessions": 120,
                            },
                        }
                        if arm == "B0" and seed == seeds[0]:
                            if corrupt == "b0_score":
                                row["offline_score"] = 0.75
                            if corrupt == "b0_outcome" and (task, trial) == ("task:0", 7):
                                row["success"] = False
                        if (arm, seed, gen, role, task, trial) == ("H1+", seeds[0], 3, "candidate", "task:0", 7):
                            if corrupt == "missing":
                                continue
                            if corrupt == "unpaired":
                                row["seed"] = 42
                            if corrupt == "identity":
                                row["compute_scale"] = 2
                            if corrupt == "duplicate":
                                fh.write(json.dumps(row) + "\n")
                        fh.write(json.dumps(row) + "\n")

    with TemporaryDirectory(prefix="merge-phase3-self-test-", dir="/tmp") as directory:
        root = Path(directory)
        core, extended = root / "core.jsonl", root / "extended.jsonl"
        out_core, out_all = root / "merged-core.jsonl", root / "merged-all.jsonl"
        write_shard(core, CORE_ARMS)
        write_shard(extended, {"B0", *EXTENDED_ARMS}, copied_b0=True)
        merge_trials([core], [extended], out_core, out_all, seeds, canaries)
        assert out_core.read_bytes() == core.read_bytes()
        merged = [json.loads(line) for line in out_all.read_text().splitlines()]
        assert {r["arm"] for r in merged} == CORE_ARMS | EXTENDED_ARMS
        assert all(r["checkpoint"] != "/other-b0" for r in merged)
        report = json.loads(out_all.with_suffix(".provenance.json").read_text())
        assert report["extended_b0_rows_discarded"] == 48
        assert all(b0["extended"][0]["offline_score_delta"] == 0 for b0 in report["b0_by_seed"].values())
        assert all(b0["extended"][0]["checkpoint_path_changed"] for b0 in report["b0_by_seed"].values())
        write_shard(extended, {"B0", *EXTENDED_ARMS}, b0_score=0.5 + 5e-10)
        merge_trials([core], [extended], out_core, out_all, seeds, canaries)
        for corrupt, message in (
            ("missing", "at least 8 trials"), ("duplicate", "Duplicate trial observation"),
            ("unpaired", "Unpaired trial seeds"), ("identity", "Inconsistent or invalid"),
            ("b0_score", "B0 offline_score mismatch"), ("b0_outcome", "B0 trial outcome mismatch"),
        ):
            write_shard(extended, {"B0", *EXTENDED_ARMS}, corrupt=corrupt)
            try:
                merge_trials([core], [extended], out_core, out_all, seeds, canaries)
            except ValueError as exc:
                assert message in str(exc), exc
            else:
                raise AssertionError(f"Accepted {corrupt} shard")
        assert len(out_all.read_text().splitlines()) == len(merged)
    print("merge_phase3_shards self-test OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-trials", type=Path, nargs="+", required=True)
    parser.add_argument("--extended-trials", type=Path, nargs="+", default=[],
                        help="Trials for all nine extended arms across the expected seeds")
    parser.add_argument("--out-core-jsonl", type=Path, required=True)
    parser.add_argument("--out-all-jsonl", type=Path)
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--expected-pool", choices=("B300", "pro6000", "H20"), help="Require this company_b pool")
    parser.add_argument("--expected-scale", type=int, choices=(1, 2, 4, 8))
    args = parser.parse_args()

    from oracle_traffic_generator import load_splits

    canaries = set(load_splits()["canary_ids"])
    if len(canaries) != 180:
        raise SystemExit(f"Expected exactly 180 frozen canary IDs, found {len(canaries)}")
    try:
        merge_trials(args.core_trials, args.extended_trials, args.out_core_jsonl, args.out_all_jsonl,
                     args.expected_seeds, canaries, expected_pool=args.expected_pool, expected_scale=args.expected_scale)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        _self_test()
    else:
        main()
