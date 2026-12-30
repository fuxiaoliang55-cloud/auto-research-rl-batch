"""Build disjoint benchmark, calibration and training rosters, and attest the filter."""
import argparse
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

SEED = 20261224
INSUFFICIENT = r"\boxed{INSUFFICIENT}"
SYSTEM_PROMPT = (r"If the problem has a unique determined answer, give it as \boxed{answer}. "
                 r"Output \boxed{INSUFFICIENT} only if the mathematical conditions are "
                 "inconsistent or do not determine a unique answer.")
SOURCE_COUNTS = {
    "gsm8k_easy": (1, 50),
    "trivial": (1, 50),
    "math500_level_1_2": (2, 100),
    "math500_level_3_4": (3, 100),
    "math500_level_5": (4, 100),
    "aime_2024": (5, 30),
    "aime_2025": (5, 30),
    "amc12_hard_hmmt": (5, 40),
}
LEVELS = {
    "math500_level_1_2": {1, 2},
    "math500_level_3_4": {3, 4},
    "math500_level_5": {5},
}


def read_rows(path):
    path = Path(path)
    if path.suffix == ".json":
        yield from json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
    else:
        raise ValueError(f"Expected JSONL or Parquet: {path}")


def content(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(content(item) for item in value)
    if isinstance(value, dict):
        return content(value.get("content", value.get("text", "")))
    return ""


def question(row):
    for field in ("prompt", "problem", "question", "messages", "text"):
        raw = row.get(field)
        if isinstance(raw, list) and any(isinstance(item, dict) and "role" in item for item in raw):
            raw = [item for item in raw if isinstance(item, dict) and item.get("role") == "user"]
        text = content(raw).strip()
        if text:
            return text
    raise ValueError("Missing nonempty prompt, problem, question, messages, or text")


def tokens(text):
    return re.findall(r"\w+|[^\s\w]", unicodedata.normalize("NFKC", text).casefold())


def grams(text):
    return windows(tokens(text), 8)


def windows(words, length):
    return set(zip(*(words[start:] for start in range(length))))


def overlap_index(texts):
    exact = {tuple(tokens(text)) for text in texts}
    short = {n: {w for w in exact if len(w) == n} for n in {len(w) for w in exact if 0 < len(w) < 8}}
    grams_8 = set().union(*(windows(w, 8) for w in exact))
    enclosed = {n: set().union(*(windows(w, n) for w in exact)) for n in range(1, 8)}
    return exact, short, grams_8, enclosed


def overlap_kind(text, index):
    exact, short, grams_8, enclosed = index
    words = tuple(tokens(text))
    if not words:
        raise ValueError("Cannot decontaminate an empty prompt")
    if words in exact:
        return "normalized_exact"
    if ((len(words) < 8 and words in enclosed[len(words)])
            or any(spans & windows(words, n) for n, spans in short.items())):
        return "short_substring"
    if grams_8 & windows(words, 8):
        return "8gram"
    return None


def contradictions():
    rng = random.Random(SEED + 6)
    for index in range(100):
        a, b, k = rng.sample(range(2, 19), 3)
        x, y = rng.sample(range(3, 32), 2)
        c = a*x + b*y
        delta = rng.choice((-7, -5, -3, 1, 3, 5, 7))
        d = k*c + delta
        left = f"{a}x+{b}y={c}"
        right = f"{k*a}x+{k*b}y={d}"
        render = (
            f"For real x and y satisfying ${left}$ and ${right}$, find ${x}x+{y}y$.",
            f"Two constraints on the same pair are ${right}$ and ${left}$. What is $x-y$?",
            rf"Let $x,y\in\mathbb{{R}}$ obey ${left}$ and ${right}$. Determine $xy$.",
            f"Find the first coordinate of the intersection of the lines ${right}$ and ${left}$.",
        )
        assert k*c != d
        yield {"prompt": render[index % len(render)], "answer": INSUFFICIENT, "tier": 6,
               "source": "algebraic_contradiction_v1", "difficulty": 6,
               "certificate": {"coefficients": [[a, b], [k*a, k*b]], "rhs": [c, d], "multiple": k}}


def benchmark_record(prompt, answer, tier, source, **metadata):
    return {"id": hashlib.sha256(prompt.encode("utf-8")).hexdigest(), "source": source,
            "tier": tier, "prompt": prompt, "answer": str(answer), "samples": 16 if tier == 5 else 8,
            "difficulty": metadata.pop("difficulty", tier), "system": SYSTEM_PROMPT, **metadata}


def roster(sources):
    if set(sources) != set(SOURCE_COUNTS):
        raise ValueError(f"Expected exactly these source keys: {', '.join(SOURCE_COUNTS)}")
    rng = random.Random(SEED)
    used = set()
    benchmark = []
    for name, (tier, count) in SOURCE_COUNTS.items():
        candidates = {}
        for row in read_rows(sources[name]):
            prompt = question(row)
            key = tuple(tokens(prompt))
            if key in candidates or key in used:
                continue
            if name in LEVELS:
                level = str(row.get("level", "")).removeprefix("Level ").strip()
                if not level.isdecimal() or int(level) not in LEVELS[name]:
                    raise ValueError(f"{name} contains a record outside its required levels")
            candidates[key] = (prompt, row)
        if len(candidates) < count:
            raise ValueError(f"{name}: need {count} distinct independent prompts, got {len(candidates)}")
        for key in rng.sample(sorted(candidates), count):
            prompt, row = candidates[key]
            answer = row.get("answer", row.get("solution"))
            if answer is None or not str(answer).strip():
                raise ValueError(f"{name} contains a question without a reference answer")
            used.add(key)
            info = {field: row[field] for field in ("upstream", "source_id", "level") if field in row}
            benchmark.append(benchmark_record(prompt, answer, tier, name,
                                              difficulty=row.get("difficulty", tier), **info))
    benchmark.extend(benchmark_record(**row) for row in contradictions())
    return benchmark


def training_overlap(paths, benchmark):
    forbidden = overlap_index(row["prompt"] for row in benchmark)
    for path in paths:
        for index, row in enumerate(read_rows(path), start=1):
            text = question(row)
            texts = [text, *(content(row.get(field)) for field in ("response", "solution", "answer"))]
            match = next((kind for value in texts if value.strip()
                          and (kind := overlap_kind(value, forbidden))), None)
            yield path, index, row, match


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def signed_receipt(payload, key):
    from base64 import b64encode
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    signing_key = load_pem_private_key(Path(key).read_bytes(), password=None)
    return {"payload": payload, "signature_ed25519": b64encode(signing_key.sign(canonical(payload))).decode("ascii")}


def verify_receipt(receipt, public_key, benchmark, dev, training):
    from base64 import b64decode
    from cryptography.hazmat.primitives.serialization import load_pem_public_key

    data = json.loads(Path(receipt).read_text())
    payload = data["payload"]
    load_pem_public_key(Path(public_key).read_bytes()).verify(
        b64decode(data["signature_ed25519"], validate=True), canonical(payload))
    actual = {name: digest(path) for name, path in
              (("benchmark", benchmark), ("development", dev), ("training", training))}
    if (payload["files"] != actual or payload["counts"] != {"benchmark": 600, "development": 256, "training": 4096}
            or payload["filter"] != ["normalized_exact", "short_substring", "8gram"]):
        raise ValueError("Decontamination receipt does not match the benchmark, dev, or training file")
    return payload


def split_training(pool, *, seed=SEED):
    """Stratify by normalized prompt length; calibration bins are not gold difficulty tiers."""
    ordered = sorted(pool, key=lambda row: (len(tokens(row["prompt"])), row["prompt"]))
    rng = random.Random(seed)
    bins = [ordered[len(ordered)*i//6:len(ordered)*(i+1)//6] for i in range(6)]
    development = []
    for i, group in enumerate(bins):
        rng.shuffle(group)
        development.extend({**r, "tier": i + 1, "samples": 1, "difficulty": i + 1, "system": SYSTEM_PROMPT,
                            "id": hashlib.sha256(r["prompt"].encode()).hexdigest()}
                           for r in group[:43 if i < 4 else 42])
    dev_index = overlap_index(r["prompt"] for r in development)
    training = []
    for i, group in enumerate(bins):
        clean = [row for row in group if not overlap_kind(row["prompt"], dev_index)]
        quota = 683 if i < 4 else 682
        if len(clean) < quota:
            raise ValueError(f"Insufficient clean training prompts in bin {i + 1}: {len(clean)} < {quota}")
        training.extend({**row, "tier": i + 1} for row in clean[:quota])
    if len(development) != 256 or len(training) != 4096:
        raise ValueError("Incomplete dev or training roster")
    return development, training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, help="JSON object mapping SOURCE_COUNTS keys to source files")
    parser.add_argument("--training", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True, help="Benchmark JSONL")
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--clean-training", type=Path, required=True, help="Stratified training Parquet")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--signing-key", type=Path)
    parser.add_argument("--verify-with-public-key", type=Path)
    args = parser.parse_args()
    if args.verify_with_public_key:
        verify_receipt(args.receipt, args.verify_with_public_key, args.output, args.dev, args.clean_training)
        print("Signed decontamination receipt verified")
        return
    if not args.sources or not args.training or not args.signing_key:
        parser.error("Building requires --sources, --training, and --signing-key")
    sources = json.loads(args.sources.read_text())
    benchmark = roster({key: args.sources.parent / value for key, value in sources.items()})
    if any(path.exists() for path in (args.output, args.dev, args.clean_training, args.receipt)):
        parser.error("Outputs must be new files")
    from collections import Counter
    import pyarrow as pa
    import pyarrow.parquet as pq

    counts = Counter()
    clean = []
    seen = set()
    for path, index, row, overlap in training_overlap(args.training, benchmark):
        counts["source_rows"] += 1
        if overlap:
            counts[overlap] += 1
            continue
        prompt = question(row)
        s = tuple(tokens(prompt))
        answer = row.get("answer", (row.get("reward_model") or {}).get("ground_truth"))
        if s in seen or answer is None or not str(answer).strip():
            continue
        seen.add(s)
        clean.append({"prompt": prompt, "answer": str(answer), "source": row.get("upstream", path.name),
                      "source_id": str(row.get("source_id", index))})
    development, training = split_training(clean)
    for path, rows in ((args.output, benchmark), (args.dev, development)):
        with path.open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    pq.write_table(pa.Table.from_pylist([
        {"data_source": row["source"], "ability": "math",
         "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["prompt"]}],
         "reward_model": {"style": "rule", "ground_truth": row["answer"]},
         "extra_info": {"index": i, "source_id": row["source_id"], "calibration_bin": row["tier"]}}
        for i, row in enumerate(training)
    ]), args.clean_training)
    payload = {"seed": SEED, "filter": ["normalized_exact", "short_substring", "8gram"],
               "counts": {"benchmark": len(benchmark), "development": len(development), "training": len(training)},
               "filter_counts": dict(counts), "dev_strata": "six normalized prompt-length quantiles",
               "source_files": {key: digest(args.sources.parent / val) for key, val in sources.items()},
               "training_sources": {path.name: digest(path) for path in args.training},
               "files": {"benchmark": digest(args.output), "development": digest(args.dev),
                         "training": digest(args.clean_training)}}
    with args.receipt.open("x", encoding="utf-8") as output:
        output.write(json.dumps(signed_receipt(payload, args.signing_key), indent=2) + "\n")
    print(json.dumps({"counts": payload["counts"], "filter_counts": counts}))


if __name__ == "__main__":
    main()
