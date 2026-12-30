# Company B GitHub batch

From the extracted repository root, select `B300`, `pro6000`, or `H20` for the entire cohort. Each invocation runs the four model sizes on that pool. The default allocation is one node with eight GPUs.

| `MVE_COHORT_PHASE` | Training arms |
| --- | --- |
| `4` (default) | `B0 B2 B3_LASER_DE B4_DLER B5_LEASH H1_no_probe H1_zero_probe H1` |
| `5` | All eight Phase 4 arms plus `H1_v4` (CM-VoC-RL v4) |

Both phases include Phase 0 calibration and the B1 inference baseline. The default seeds are `20261224 20261225 20261226`. `MVE_ARMS` can override the list for a partial shard. Phase 5 can reuse verified Phase 4 results when both phases use the same pool, inputs, model paths, and output and checkpoint roots.

## Preview all six cohort plans

```bash
for pool in B300 pro6000 H20; do
    for phase in 4 5; do
        MVE_POOL="$pool" MVE_COHORT_PHASE="$phase" MVE_DRY_RUN=1 \
            bash scripts/external_github_batch/run_cohort_company_b.sh
    done
done
```

## Run a cohort

Use a Linux GPU environment with Bash 4.4+, Python 3.11 or 3.12, a CUDA-compatible PyTorch build, and compatible veRL, Ray, SGLang, Transformers, Math-Verify, and data-processing dependencies. Set `MVE_VERL_DIR` to a checkout containing the `verl/` package if the environment does not already provide veRL. `MVE_BOOTSTRAP_GITHUB=1` fetches the source checkouts pinned in `repos.lock.json` when GitHub access is available. The archive includes the training data, validation roster, and sealed evaluation tree. Supply local weight directories for the four models and writable absolute output and checkpoint roots shared by the workers.

```bash
export MVE_POOL=B300 MVE_COHORT_PHASE=5
export MODEL_1P5B=/models/DeepSeek-R1-Distill-Qwen-1.5B
export MODEL_7B=/models/DeepSeek-R1-Distill-Qwen-7B
export MODEL_14B=/models/DeepSeek-R1-Distill-Qwen-14B
export MODEL_32B=/models/DeepSeek-R1-Distill-Qwen-32B
export MVE_OUTPUT_ROOT=/shared/dir1/results
export MVE_CHECKPOINT_ROOT=/shared/dir1/checkpoints
bash scripts/external_github_batch/run_cohort_company_b.sh
```

The shared runner acquires a `CrossFSLock` for each company, pool, and model output directory. The trainer's local Ray instance advertises at least 12 logical CPUs per allocated GPU, and `mve_ray_hook.setup_worker_hook` defers veRL registration until a worker imports veRL. For a separately started Ray cluster, provide `RAY_ADDRESS`, `MVE_NODES` and `MVE_GPUS_PER_NODE`, and provision at least 12 Ray logical CPUs per GPU on each training node.
