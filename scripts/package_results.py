"""Create size-limited result archives with per-file SHA256 manifests."""

import argparse
import gzip
import hashlib
import io
import os
import re
import stat
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

LIMIT_BYTES = 50_000_000
EXCLUDED_DIRS = {"checkpoint", "checkpoints", "runtime_spool", "training_cache"}
RESULT_NAME = re.compile(
    r"(?:"
    r"(?:Phase-0|B1|base-dev-calibration)\.(?:metrics\.json|jsonl)"
    r"|(?:base_model\.val|val_floors|val_selection|model_identity|scaling|phase0_bundle\.complete)\.json"
    r"|(?:canary_(?:candidates|metrics|trials)|cohort_analysis|sealed_eval|eval_report|pareto)[-_a-zA-Z0-9.]*\.(?:jsonl?|md)"
    r"|(?:generation_|deployment_gen_)\d+\.json"
    r"|ratification_log\.jsonl?"
    r"|multiseed_significance[-_a-zA-Z0-9.]*\.json"
    r"|H1(?:_v4)?_vs_[A-Za-z0-9_]+\.json"
    r"|\.?[A-Za-z0-9_]+_seed-?\d+(?:_step\d+)?\.(?:jsonl|metrics\.json|val\.json|val_best\.json"
    r"|val_candidates\.json|complete\.json|train_provenance(?:\.witness)?\.json)"
    r"|[A-Za-z0-9_.-]*provenance[A-Za-z0-9_.-]*\.json"
    r"|metrics\.json"
    r")"
)


def collect(root):
    dir1_run = re.compile(r"^([^/]+_seed-?\d+)(?:_step\d+)?\.")
    for parent, dirs, names in os.walk(root):
        folder = Path(parent)
        dirs[:] = sorted(
            name for name in dirs
            if not name.startswith((".", "checkpoint", "merged_step_", "global_step_"))
            and not name.endswith(".tensorboard")
            and name not in EXCLUDED_DIRS
            and not (folder / name).is_symlink()
        )
        for name in sorted(names):
            path = folder / name
            if not RESULT_NAME.fullmatch(name) or not stat.S_ISREG(path.lstat().st_mode):
                continue
            relative = path.relative_to(root)
            run = dir1_run.match(name.lstrip("."))
            if run and "dir1" in relative.parts and not (folder / f"{run[1]}.complete.json").is_file():
                continue
            if any(character in relative.as_posix() for character in ("\n", "\r", "\\")):
                raise ValueError(f"Result path cannot be listed in SHA256SUMS: {relative!r}")
            yield path, relative.as_posix()


class HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def archive(path, members):
    manifest = []
    with path.open("wb") as output, gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|") as tar:
            for source, name in members:
                with source.open("rb") as stream:
                    before = os.fstat(stream.fileno())
                    member = tarfile.TarInfo(name)
                    member.size = before.st_size
                    member.mode = 0o644
                    reader = HashingReader(stream)
                    tar.addfile(member, reader)
                    after = os.fstat(stream.fileno())
                    current = source.stat()
                    key = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
                    if key(before) != key(after) or key(after) != key(current):
                        raise ValueError(f"Result changed during packaging. Wait for jobs to finish: {source}")
                manifest.append(f"{reader.digest.hexdigest()}  {name}\n")
            raw = "".join(manifest).encode("utf-8")
            member = tarfile.TarInfo("SHA256SUMS")
            member.size = len(raw)
            member.mode = 0o644
            tar.addfile(member, io.BytesIO(raw))


def fit(directory, members):
    fd, name = tempfile.mkstemp(suffix=".tar.gz", dir=directory)
    os.close(fd)
    trial = Path(name)
    archive(trial, members)
    if trial.stat().st_size < LIMIT_BYTES:
        yield trial
        return
    trial.unlink()
    if len(members) == 1:
        raise ValueError(f"A single result exceeds the 50 MB compressed limit: {members[0][1]}")
    middle = len(members) // 2
    yield from fit(directory, members[:middle])
    yield from fit(directory, members[middle:])


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=repo / "mve_outputs", help="Shared results root")
    parser.add_argument("--output", type=Path, help="Destination ending in .tar.gz")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or repo / "results_exports" / f"company_b-results-{stamp}.tar.gz"
    try:
        if not output.name.endswith(".tar.gz"):
            raise ValueError("Archive destination must end in .tar.gz")
        root = args.root.resolve(strict=True)
        members = list(collect(root))
        if not members:
            raise ValueError(f"No completed result artifacts found under {root}")
        for direction in ("dir1_adaptive_thinking_opt", "dir2_autonomous_rl_evolution"):
            manifest = repo / direction / "eval_manifest.sha256"
            members.append((manifest, f"eval_locks/{direction}/eval_manifest.sha256"))
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".results-") as temporary:
            volumes = list(fit(temporary, members))
            destinations = [output] if len(volumes) == 1 else [
                output.with_name(f"{output.name[:-7]}.part{index:03d}.tar.gz")
                for index in range(1, len(volumes) + 1)
            ]
            if any(path.exists() for path in [output, *destinations]):
                raise ValueError(f"Archive already exists at {output} or one of its volume paths")
            published = []
            try:
                for volume, destination in zip(volumes, destinations):
                    os.link(volume, destination)
                    published.append(destination)
            except OSError:
                for path in published:
                    path.unlink()
                raise
            for path in published:
                print(f"{path} ({path.stat().st_size:,} bytes)")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
