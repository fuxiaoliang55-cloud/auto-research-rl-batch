"""Build the deterministic, domain-stratified tau2 canary and rollback rosters."""
import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED = 20261224
EXPECTED = {"retail": (114, 75), "airline": (50, 30), "telecom": (114, 75)}


def scenario_groups(tasks, count, rng):
    grouped = {}
    for task in sorted(tasks, key=lambda row: str(row["id"])):
        canonical = json.dumps(task["user_scenario"], sort_keys=True, separators=(",", ":"))
        key = hashlib.sha256(canonical.encode()).hexdigest()
        grouped.setdefault(key, []).append(str(task["id"]))
    buckets = list(sorted(grouped))
    rng.shuffle(buckets)
    subsets = {0: ()}
    for key in buckets:
        size = len(grouped[key])
        for total, subset in list(subsets.items()):
            if total + size <= count:
                subsets.setdefault(total + size, (*subset, key))
    if count not in subsets:
        raise ValueError(f"Cannot select exactly {count} tasks without splitting a scenario group")
    chosen = set(subsets[count])
    return {id_ for key in chosen for id_ in grouped[key]}, {
        "signature": "sha256(canonical user_scenario JSON)",
        "canary_groups": len(chosen), "rollback_groups": len(buckets) - len(chosen),
        "shared_groups": 0,
    }


def build(repo):
    randomizer = random.Random(SEED)
    groups, canary, rollback = {}, [], []
    for domain, (total, canary_count) in EXPECTED.items():
        path = Path("data/tau2/domains") / domain / "tasks.json"
        blob = (repo / path).read_bytes()
        split_path = path.with_name("split_tasks.json")
        split_blob = (repo / split_path).read_bytes()
        tasks = json.loads(blob)
        all_ids = [str(task["id"]) for task in tasks]
        ids = sorted(str(task_id) for task_id in json.loads(split_blob)["base"])
        if (len(all_ids) != len(set(all_ids)) or len(ids) != total or len(set(ids)) != total
                or set(ids) - set(all_ids)):
            raise ValueError(f"{domain}: expected {total} distinct upstream base IDs in {split_path}")
        grouping = {}
        if domain == "telecom":
            base = set(ids)
            chosen, grouping = scenario_groups([task for task in tasks if str(task["id"]) in base],
                                              canary_count, randomizer)
        else:
            chosen = set(randomizer.sample(ids, canary_count))
        canary.extend(f"{domain}:{id_}" for id_ in ids if id_ in chosen)
        rollback.extend(f"{domain}:{id_}" for id_ in ids if id_ not in chosen)
        groups[domain] = {"path": path.as_posix(), "sha256": hashlib.sha256(blob).hexdigest(),
                          "split_path": split_path.as_posix(),
                          "split_sha256": hashlib.sha256(split_blob).hexdigest(), "upstream_split": "base",
                          "source_file_rows": len(all_ids), "total": total,
                          "canary": canary_count, "rollback": total - canary_count, **grouping}
    assert len(canary) == len(set(canary)) == 180
    assert len(rollback) == len(set(rollback)) == 98
    assert len(set(canary) & set(rollback)) == 0
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    return {"seed": SEED, "tau2_commit": sha, "domains": groups,
            "canary_ids": canary, "rollback_ids": rollback}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tau2", type=Path, default=ROOT / "third_party/tau2-bench")
    parser.add_argument("--output", type=Path, default=HERE / "split_manifest.json")
    args = parser.parse_args()
    result = build(args.tau2)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print(f"{len(result['canary_ids'])} canary, {len(result['rollback_ids'])} rollback, overlap=0")


if __name__ == "__main__":
    main()
