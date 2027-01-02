"""Read the published matrix and omit shards with all completion files."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
POOLS = ("B300", "pro6000", "H20")


def read_status(path=ROOT / "experiment_status.json"):
    return parse_status(path.read_bytes())


def parse_status(data):
    status = json.loads(data)
    if status["schema_version"] != 1:
        raise ValueError("Unsupported experiment status schema")
    seen = set()
    for shard in status["company_b_shards"]:
        if shard["id"] in seen or not set(shard["depends_on"]) <= seen:
            raise ValueError(f"Duplicate shard or out-of-order dependency: {shard['id']}")
        if shard["pool"] not in POOLS or shard["tier"] not in {"core", "optional"}:
            raise ValueError(f"Invalid pool or tier: {shard['id']}")
        if shard["status"] not in {"pending", "completed"}:
            raise ValueError(f"Invalid shard status: {shard['id']}")
        patterns = shard["local_completion_globs"]
        if not patterns or any(
            not pattern or PurePosixPath(pattern).is_absolute()
            or ".." in PurePosixPath(pattern).parts
            for pattern in patterns
        ):
            raise ValueError(f"Invalid completion paths: {shard['id']}")
        seen.add(shard["id"])
    return status


def is_done(shard, marker_exists):
    return shard["status"] == "completed" or all(
        marker_exists(pattern) for pattern in shard["local_completion_globs"]
    )


def pool_summary(shards, done):
    return " · ".join(
        f"{label} {sum(shard['id'] in done for shard in group)}/{len(group)}"
        for tier, label in (("core", "core / 核心"), ("optional", "optional / 可选"))
        if (group := [shard for shard in shards if shard["tier"] == tier])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS)
    parser.add_argument("--commands-only", action="store_true")
    parser.add_argument("--include-optional", action="store_true")
    args = parser.parse_args()

    try:
        status = read_status()
        output_root = Path(os.environ.get("MVE_OUTPUT_ROOT") or ROOT / "mve_outputs")
        has_output = output_root.is_dir()

        def marker_exists(pattern):
            return has_output and any(path.is_file() for path in output_root.glob(pattern))

        shards = status["company_b_shards"]
        done = {shard["id"] for shard in shards if is_done(shard, marker_exists)}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Cannot read experiment status: {exc}\n")

    if not args.commands_only:
        print("请勿在同事集群重复跑 / DO NOT RUN ON COMPANY_B")
        for cohort in status["internal_cohorts_do_not_run"]:
            print(f"  {cohort['direction']} {cohort['model']} — {cohort['progress_detail']}")
        print("\n仅待跑命令 / Pending-only commands")
        print("按依赖顺序提交 / Submit after prerequisites finish.")

    show_optional = args.include_optional or (not args.pool and not args.commands_only)
    for pool in (args.pool,) if args.pool else POOLS:
        group = [shard for shard in shards if shard["pool"] == pool]
        if not args.commands_only:
            print(f"\n{pool} — 已完成 / done: {pool_summary(group, done)}")
        pending = [
            shard["command"] for shard in group if shard["id"] not in done
            and (shard["tier"] == "core" or show_optional)
        ]
        if pending:
            print("\n".join(pending))
        elif not args.commands_only:
            print("  当前筛选范围内无待跑命令 / No pending commands for this selection.")


if __name__ == "__main__":
    main()
