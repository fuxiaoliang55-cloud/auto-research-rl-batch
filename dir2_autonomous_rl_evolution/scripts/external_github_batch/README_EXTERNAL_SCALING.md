# RATE external compute scaling for `company_b`

Run the 1×, 2×, 4× and 8× budgets within one homogeneous pool. The supported allocations are up to 80 B300 GPUs, 80 pro6000 GPUs, or 32 H20 GPUs. Use the same pool, actor, models and declared training seeds throughout a scaling run.

## Formal protocol

- The core matrix runs `B1 B2 H1` and automatically adds `B0`. B0 is evaluated at generation 0. The other arms have three updates of `100 × scale` optimizer steps each, with rollout settings 64 and 8.
- The actor defaults to Qwen3-8B. The local user simulator and rubric judge default to Qwen3-32B and must each meet the 4× parameter ratio. Each 1×8 worker reserves GPUs 0–3 for the actor and 4–7 for a node-local strong model server. The default configuration uses no paid external APIs.
- The sealed core scaling curve uses exactly three distinct training seeds. The defaults are `20261224 20261225 20261226`. Collect at least eight trials on each of the 180 frozen canaries and save validation candidates every 20 training steps.
- Validation selects the highest mean score across 120 separate multi-domain validation tasks (40 per domain) among checkpoints that meet every slice floor. Floors default to the reference score minus 0.015, clamped at zero. If no candidate meets all floors, selection maximizes the worst floor margin, then mean score and step, and logs `floor_violated=true`. H3-enabled arms separately require improvement over the incumbent on the active slice and historical-slice non-regression within the configured epsilon. A rejected H3 candidate leaves the incumbent deployed. Arms with H3 disabled or absent can deploy the flagged fallback. Candidate pruning is enabled by default.
- Core reports use the sealed evaluator. Extended baselines and ablations use `scripts/extended_canary_eval.py`. For inference on pooled trials, the analyzer reports a three-level paired bootstrap. With three training seeds, the smallest two-sided exact seed sign-flip p-value is 0.25.

## Single-node sequential execution

From the direction-2 project directory, verify the pinned third-party checkouts and evaluator seal.

```bash
GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null bash scripts/bootstrap_repos.sh
python3 -B eval/verify_eval_lock.py
```

Configure a shared run root if the results will be collected on a separate machine. Use a distinct root for each run.

```bash
export MVE_POOL=B300 MVE_NODES=1 MVE_GPUS_PER_NODE=8
export MVE_ACTOR_MODEL=/models/Qwen3-8B
export MVE_LOCAL_CUSTOMER_MODEL=/models/Qwen3-32B
export MVE_STRONG_JUDGE_MODEL=/models/Qwen3-32B
export MVE_OUTPUT_ROOT=/shared/dir2/outputs/run-sequential
export MVE_CHECKPOINT_ROOT=/shared/dir2/checkpoints/run-sequential

launcher=scripts/external_github_batch/run_scaling_law_company_b.sh
MVE_DRY_RUN=1 bash "$launcher"
bash "$launcher"
```

The default deployment timeout is based on the largest requested scale. It is 43,200 seconds for 1×/2×, 86,400 for 4×, and 172,800 for 8×. Rollback and oracle timeouts default to 21,600 and 14,400 seconds. Set `MVE_DEPLOY_TIMEOUT`, `MVE_ROLLBACK_TIMEOUT` or `MVE_ORACLE_TIMEOUT` to override them. The sequential core run writes raw trials, sealed reports, per-scale analyses, and `scaling.json` under `$MVE_OUTPUT_ROOT/company_b/$MVE_POOL/oracle-private/`.

For extended baselines, use a separate output and checkpoint root and set `MVE_ARMS` to the desired baselines or ablations. In a sequential invocation, set `MVE_SHARD_MODE=1` to allow a subset of the four scales.

## Parallel 1×8 workers and finalization

Submit one job per seed and scale to the scheduler, each with one dedicated eight-GPU node in the same pool. There are 12 jobs. Run up to 10 concurrently on 80 B300 or 80 pro6000, or up to four on 32 H20, and queue the remaining jobs as slots free up. Running all 12 simultaneously requires 96 GPUs. Each worker starts its own local services and trains its own B0 before the core arms.

Give every worker the same shared output and checkpoint roots and the same full `MVE_SEEDS` list. Set `SEED` and `SCALE` from the scheduler's job parameters. The matrix has seeds `20261224`, `20261225`, `20261226` crossed with scales `1`, `2`, `4`, `8`.

```bash
export MVE_OUTPUT_ROOT=/shared/dir2/outputs/run-sharded
export MVE_CHECKPOINT_ROOT=/shared/dir2/checkpoints/run-sharded
export MVE_SEEDS="20261224 20261225 20261226"
export MVE_SCALES="1 2 4 8"
export MVE_POOL=B300 MVE_NODES=1 MVE_GPUS_PER_NODE=8

launcher=scripts/external_github_batch/run_scaling_law_company_b.sh
# Example worker command for the (20261224, 4) job.
bash "$launcher" --shard-seed 20261224 --shard-scale 4
```

Workers write to `shards/seed-<seed>_compute-<scale>x/` under both roots. The worker's one-seed evaluation collects trials for pooling. Its collection summary omits formal significance. If a worker fails and needs to start over, clear its own partial run directories before retrying.

After all 12 jobs finish, run finalization once with the same pool and three-seed list. It validates trial identities and pairing, runs the sealed evaluator over each pooled three-seed scale, computes the sealed scaling curve, and runs the cohort analyzer for each scale.

```bash
MVE_DRY_RUN=1 bash "$launcher" --finalize-scaling "$MVE_OUTPUT_ROOT"
bash "$launcher" --finalize-scaling "$MVE_OUTPUT_ROOT"
```

The final output directory is `$MVE_OUTPUT_ROOT/company_b/$MVE_POOL/oracle-private/`. It contains `canary_trials_{1,2,4,8}x.jsonl`, per-scale provenance and sealed reports, per-scale cohort analyses, and `scaling.json` with the `delta_per_compute_doubling` results.
