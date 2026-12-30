"""Bind calibration to its model and consolidate sealed trainer outputs."""

import argparse
import filecmp
import hashlib
import json
import stat
import sys
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "target"))
from cm_voc.fs_lock import CrossFSLock, publish_bytes_fuse_safe, publish_file_fuse_safe


def read_json(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Expected a regular file at {path}")
    return json.loads(path.read_bytes())


def bind_identity(model, out, source):
    model = model.resolve(strict=True)
    config = model / "config.json"
    expected = {"model_path": str(model), "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest()}
    identity = out / "model_identity.json"
    for record in ([source / identity.name] if source else []) + ([identity] if identity.exists() else []):
        if read_json(record) != expected:
            raise ValueError(f"Model identity differs from {record}")
    if not identity.exists():
        publish_bytes_fuse_safe(identity, (json.dumps(expected, indent=2) + "\n").encode())


def merge(out, root, cohort, seeds, arms):
    sources = sorted(path for path in root.glob(f"*/{cohort}") if path.is_dir())
    identity = read_json(out / "model_identity.json")
    phase0 = read_json(out / "phase0_bundle.complete.json")
    floors = hashlib.sha256((out / "val_floors.json").read_bytes()).hexdigest()
    inventory = {}
    with ExitStack() as locks:
        for source in sources:
            locks.enter_context(CrossFSLock(source / ".cohort_writer.flock", timeout_sec=240))
        for arm in arms:
            for seed in seeds:
                run = f"{arm}_seed{seed}"
                record_name = f"{run}.complete.json"
                owners = [source for source in sources if (source / record_name).is_file()]
                if len(owners) != 1:
                    raise ValueError(f"{run} needs one completed shard, found {len(owners)}")
                source = owners[0]
                if read_json(source / "model_identity.json") != identity:
                    raise ValueError(f"Model identity mismatch in {source}")
                if read_json(source / "phase0_bundle.complete.json") != phase0:
                    raise ValueError(f"Phase-0 bundle mismatch in {source}")
                record = read_json(source / record_name)
                if (record["arm"], record["seed"], record["val_floors_sha256"]) != (arm, int(seed), floors):
                    raise ValueError(f"Run identity or validation floor mismatch in {source / record_name}")
                required = {
                    f"{run}.jsonl": "jsonl_sha256",
                    f"{run}.metrics.json": "metrics_sha256",
                    f"{run}.val_best.json": "val_best_sha256",
                }
                if record["step100_sealed_present"]:
                    required[f"{run}_step100.jsonl"] = "step100_jsonl_sha256"
                    required[f"{run}_step100.metrics.json"] = "step100_metrics_sha256"
                optional = [f"{run}.val_candidates.json", f".{run}.train_provenance.witness.json"]
                optional.extend(path.name for path in sorted(source.glob(f"{run}_step*.val.json")))
                names = list(required) + [name for name in optional if (source / name).is_file()] + [record_name]
                for name in names:
                    path = source / name
                    if not stat.S_ISREG(path.lstat().st_mode):
                        raise ValueError(f"Expected a regular shard file at {path}")
                    if name in required:
                        with path.open("rb") as stream:
                            digest = hashlib.file_digest(stream, "sha256").hexdigest()
                        if digest != record[required[name]]:
                            raise ValueError(f"Shard artifact hash does not match its completion record: {path}")
                    destination = out / name
                    if destination.exists() and (
                        not stat.S_ISREG(destination.lstat().st_mode)
                        or not filecmp.cmp(path, destination, shallow=False)
                    ):
                        raise ValueError(f"Divergent existing artifact {destination}. Use a fresh run root.")
                    inventory[destination] = path
        # The caller holds the destination cohort lock. Each run's seal goes last.
        for destination, source in inventory.items():
            if not destination.exists():
                publish_file_fuse_safe(source, destination)
    print(f"Merged {len(arms) * len(seeds)} completed arm/seed runs into {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    identity = commands.add_parser("identity")
    identity.add_argument("model", type=Path)
    identity.add_argument("output", type=Path)
    identity.add_argument("source")
    consolidate = commands.add_parser("merge")
    consolidate.add_argument("output", type=Path)
    consolidate.add_argument("root", type=Path)
    consolidate.add_argument("cohort")
    consolidate.add_argument("seeds")
    consolidate.add_argument("arms")
    args = parser.parse_args()
    try:
        if args.command == "identity":
            bind_identity(args.model, args.output, Path(args.source) if args.source else None)
        else:
            merge(args.output, args.root, args.cohort, args.seeds.split(), args.arms.split())
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
