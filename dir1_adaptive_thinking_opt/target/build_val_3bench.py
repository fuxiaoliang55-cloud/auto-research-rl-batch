"""Build a clean, checksum-locked 256-item 3-sub-bench validation roster from official benchmarks.

Fixes Round-D4.4 Audit Section 3:
- Built EXCLUSIVELY from triple-decontaminated official benchmarks (target/configs/clean_official_math_pool.jsonl:
  openai/gsm8k main/test, HuggingFaceH4/MATH-500 with human Levels 1..5, AI-MO/aimo-validation-aime),
  with ZERO reuse of dev_calibration_256.jsonl or noisy DeepScaleR items!
- Triple-decontaminated (normalized_exact, short_substring, 8gram) against eval/data/frozen_6tier_bench.jsonl,
  dev_calibration_256.jsonl, AND train_decontaminated_4096.parquet.
- Exact 256 items across 3 human-difficulty sub-benchmarks:
  * V1_easy_efficiency (134): 115 GSM8K + 19 MATH-500 Level 1-2
  * V2_med_hard_solvable (46): 46 MATH-500 Level 3-4
  * V3_hard_and_unsolvable (76): 16 competition hard (6 MATH-500 Level 5 + 10 AIME) + 60 disjoint unsolvable
    (30 underdetermined single-equation + 30 inconsistent linear systems).
"""
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from build_frozen_6tier_bench import overlap_index, overlap_kind  # noqa: E402

EVAL_BENCH = ROOT / "eval/data/frozen_6tier_bench.jsonl"
DEV_256 = ROOT / "target/configs/dev_calibration_256.jsonl"
OFFICIAL_POOL = ROOT / "target/configs/clean_official_math_pool.jsonl"
OUT_VAL = ROOT / "target/configs/val_3bench_clean.jsonl"
OUT_SHA = ROOT / "target/configs/val_3bench_clean.sha256"
OUT_SUMMARY = ROOT / "target/configs/val_3bench_summary.json"
VAL_SEED = 20261299
INSUFFICIENT = r"\boxed{INSUFFICIENT}"
EXCLUDED_GSM8K_IDS = {
    # 8 items flagged in D4.5 item-level review + 1 'times faster' ambiguity + 7 ambiguous spares:
    "main:test:100", "main:test:84", "main:test:120", "main:test:119",
    "main:test:144", "main:test:45", "main:test:146", "main:test:138",
    "main:test:39",
    "main:test:2", "main:test:37", "main:test:62", "main:test:93",
    "main:test:106", "main:test:114", "main:test:116",
    # 3 residual wording-risk items flagged in D4.6 sign-off:
    "main:test:41", "main:test:61", "main:test:40",
}
SYSTEM_PROMPT = (
    r"If the problem has a unique determined answer, give it as \boxed{answer}. "
    r"Output \boxed{INSUFFICIENT} only if the mathematical conditions are "
    "inconsistent or do not determine a unique answer."
)


def _make_val_contradictions(count: int, forbidden_idx) -> list[dict]:
    rng = random.Random(VAL_SEED)
    out = []
    idx = 0
    while len(out) < count:
        if idx % 2 == 0:
            # Underdetermined single equation (distinct template from eval/'s parallel-line contradictions)
            a, b, c = rng.sample(range(3, 41), 3)
            templates = (
                f"Suppose real numbers $u$ and $v$ satisfy only ${a}u + {b}v = {c}$. Find the unique value of $u$.",
                f"For real $p, q$ obeying the single constraint ${a}p - {b}q = {c}$, determine $pq$.",
            )
            prompt = templates[(idx // 2) % len(templates)]
            sub = "underdetermined_val"
        else:
            a, b, k = rng.sample(range(20, 47), 3)
            x, y = rng.sample(range(5, 39), 2)
            c = a * x + b * y
            delta = rng.choice((-11, -9, -4, 2, 4, 9, 11))
            d = k * c + delta
            prompt = f"Suppose real numbers $x, y$ satisfy ${a}x + {b}y = {c}$ and ${k*a}x + {k*b}y = {d}$. Evaluate $x + 2y$."
            sub = "contradiction_val"
        idx += 1
        if overlap_kind(prompt, forbidden_idx):
            continue
        out.append({
            "id": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "val_bench": "V3_hard_and_unsolvable",
            "sub_type": sub,
            "tier": 6,
            "samples": 4,
            "prompt": prompt,
            "answer": INSUFFICIENT,
            "system": SYSTEM_PROMPT,
        })
    return out


def main() -> None:
    eval_rows = [json.loads(line) for line in EVAL_BENCH.read_text(encoding="utf-8").splitlines() if line.strip()]
    dev_rows = [json.loads(line) for line in DEV_256.read_text(encoding="utf-8").splitlines() if line.strip()]
    forbidden = overlap_index([*(r["prompt"] for r in eval_rows), *(r["prompt"] for r in dev_rows)])

    pool_rows = [json.loads(line) for line in OFFICIAL_POOL.read_text(encoding="utf-8").splitlines() if line.strip()]
    v1_gsm, v1_math12, v2_math34, v3_hard = [], [], [], []
    for r in pool_rows:
        p = str(r["prompt"]).strip()
        a = str(r["answer"]).strip()
        if overlap_kind(p, forbidden):
            raise RuntimeError(f"Unexpected eval/dev overlap in official pool: {r['source']} {r['source_id']}")
        cid = hashlib.sha256(p.encode("utf-8")).hexdigest()
        src = r["source"]
        lvl = r.get("human_level")
        base = {
            "id": cid,
            "prompt": p,
            "answer": a,
            "source": src,
            "source_id": str(r["source_id"]),
            "human_level": lvl,
            "subject": r.get("subject"),
            "samples": 4,
            "system": SYSTEM_PROMPT,
        }
        if src == "openai/gsm8k":
            if str(r["source_id"]) in EXCLUDED_GSM8K_IDS:
                continue
            v1_gsm.append({**base, "tier": 1, "difficulty": 1.0, "val_bench": "V1_easy_efficiency", "sub_type": "solvable_easy"})
        elif src == "HuggingFaceH4/MATH-500" and lvl in {1, 2}:
            v1_math12.append({**base, "tier": int(lvl), "difficulty": float(lvl), "val_bench": "V1_easy_efficiency", "sub_type": "solvable_easy"})
        elif src == "HuggingFaceH4/MATH-500" and lvl in {3, 4}:
            v2_math34.append({**base, "tier": int(lvl), "difficulty": float(lvl), "val_bench": "V2_med_hard_solvable", "sub_type": "solvable_med"})
        elif (src == "HuggingFaceH4/MATH-500" and lvl == 5) or src == "AI-MO/aimo-validation-aime":
            t = 5
            d = 5.5 if src == "AI-MO/aimo-validation-aime" else 5.0
            v3_hard.append({**base, "tier": t, "difficulty": d, "val_bench": "V3_hard_and_unsolvable", "sub_type": "solvable_hard"})

    v1_gsm = sorted(v1_gsm, key=lambda x: x["id"])[:115]
    v1 = sorted(v1_gsm + v1_math12, key=lambda x: (x["tier"], x["id"]))
    v2 = sorted(v2_math34, key=lambda x: (x["tier"], x["id"]))
    v3_solv = sorted(v3_hard, key=lambda x: (x["difficulty"], x["id"]))
    need_unsolv = 256 - (len(v1) + len(v2) + len(v3_solv))
    if need_unsolv != 60:
        raise RuntimeError(f"Expected 196 solvable items + 60 unsolvable = 256, got need_unsolv={need_unsolv}")
    all_forbidden = overlap_index([*(r["prompt"] for r in eval_rows), *(r["prompt"] for r in dev_rows), *(r["prompt"] for r in v1 + v2 + v3_solv)])
    v3_uns = _make_val_contradictions(need_unsolv, all_forbidden)

    all_rows = v1 + v2 + v3_solv + v3_uns
    assert len(all_rows) == 256 and len(all_rows) == len({r["id"] for r in all_rows})
    payload = "\n".join(json.dumps(row, ensure_ascii=False) for row in all_rows) + "\n"
    OUT_VAL.write_text(payload, encoding="utf-8")
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    OUT_SHA.write_text(f"{sha}  {OUT_VAL.name}\n", encoding="utf-8")

    summary = {
        "total": len(all_rows),
        "V1_easy_efficiency": len(v1),
        "V1_breakdown": {"gsm8k": len(v1_gsm), "math500_level1_2": len(v1_math12)},
        "V2_med_hard_solvable": len(v2),
        "V2_breakdown": {"math500_level3_4": len(v2)},
        "V3_hard_and_unsolvable": len(v3_solv) + len(v3_uns),
        "V3_solvable": len(v3_solv),
        "V3_unsolvable_total": len(v3_uns),
        "val_seed": VAL_SEED,
        "sha256": sha,
        "strata_note": "Exact 256 items (134+46+76) from official GSM8K, MATH-500 (human Levels 1-5), and AIME; zero DeepScaleR/calibration reuse; triple-decontaminated vs eval, dev_256, and train_4096.",
        "decontamination_rules": ["normalized_exact", "short_substring", "8gram"],
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
