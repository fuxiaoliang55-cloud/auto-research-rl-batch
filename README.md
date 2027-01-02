> **先查进展，再提交 / Check progress before submitting jobs**
> [双语进展 / Bilingual progress](PROGRESS.md) · [权威状态 / Authoritative status](experiment_status.json)
> `git pull && bash scripts/04_status_and_pending.sh`
> 各池启动脚本支持 `--list-pending` / Use each pool launcher's `--list-pending`.

# External Cluster Research Batch (`company_b`)

**Anti-confounding rule / 防混杂规则**

Keep every seed, arm, calibration run, and scale of a cohort in the same GPU pool. Treat H20 results as a separate cohort. Never combine trials from B300, pro6000, and H20 in one finalizer.

同一实验队列的所有种子、训练组、校准及算力档位必须位于同一 GPU 资源池。H20 数据应作为独立队列。严禁把 B300、pro6000、H20 的结果混合汇总。

## 1. Prepare / 准备环境和模型

Use Linux, Bash 4.4+, Python 3.12, Git, and a CUDA-capable worker image. The pinned veRL checkout supplies the SGLang environment lock. Direction 2 also needs `bubblewrap` with working user namespaces, or a cluster-provided `MVE_TARGET_ISOLATOR` that enforces the same eval/target isolation. The launchers use `flock` and expect a shared POSIX filesystem with working cross-node file locks. Run bootstrap once before submitting jobs.

使用 Linux、Bash 4.4+、Python 3.12、Git 和支持 CUDA 的工作镜像。固定版本的 veRL 提供 SGLang 环境锁。方向 2 需要支持用户命名空间的 `bubblewrap`，或由集群提供保留同等评测隔离的 `MVE_TARGET_ISOLATOR`。启动脚本使用 `flock`，共享 POSIX 文件系统必须支持跨节点文件锁。提交任务前先在共享仓库执行一次初始化。

```bash
export MODELS_DIR=/shared/models
export MVE_OUTPUT_ROOT=/shared/research_batch/run01/results
export MVE_CHECKPOINT_ROOT=/shared/research_batch/run01/checkpoints
bash scripts/00_download_models_and_bootstrap.sh
# Download weights if needed / 按需下载权重
bash scripts/00_download_models_and_bootstrap.sh --download hf
# Or / 或
bash scripts/00_download_models_and_bootstrap.sh --download modelscope --with-optional
```

Use the same absolute paths and settings in every job. Use a fresh run directory for each campaign and keep the model directories unchanged during a campaign. With variables omitted, the scripts use this checkout's `models/`, `mve_outputs/` and `mve_checkpoints/`. The model downloader requires the `hf` or `modelscope` CLI. An existing shared model directory is sufficient.

所有任务应使用同一组绝对路径和配置。每轮实验使用新目录，并在实验期间固定模型目录。未设置变量时，使用本仓库下的 `models/`、`mve_outputs/`、`mve_checkpoints/`。下载需要 `hf` 或 `modelscope` 命令，也可直接使用现有共享模型目录。

| Pool / 资源池 | Model directories under `MODELS_DIR` / 模型目录 |
| --- | --- |
| B300 and optional H20 | `Qwen3-8B` actor on four GPUs, `Qwen3-32B` shared by the strong user and rubric judge on four GPUs (TP=4) |
| pro6000 | `Qwen3-4B` and `DeepSeek-R1-Distill-Qwen-7B` with optional `DeepSeek-R1-Distill-Qwen-1.5B` and `DeepSeek-R1-Distill-Qwen-14B` |

For a worker image that has CUDA and `uv` but lacks the Python stack, prepare a Linux environment from the pinned lock. Run the following at the repository root after bootstrap. Activate the same environment in worker jobs. CPU finalizers can use the environment without a GPU allocation.

如工作镜像已有 CUDA 和 `uv`，但缺少 Python 依赖，可在初始化后从仓库根目录执行以下命令。GPU 任务使用同一环境。CPU 汇总任务也可使用该环境。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv sync --project dir1_adaptive_thinking_opt/third_party/verl --python 3.12 --locked --extra sglang
uv pip install --python .venv/bin/python ./dir2_autonomous_rl_evolution/third_party/tau2-bench math-verify cryptography
source .venv/bin/activate
```

## 2. Queue Pool A and Pool B / 提交 A、B 两个资源池

### Pool A · 80 B300 · Direction 2 / 自主多轮 RL 演化

```bash
bash scripts/01_run_b300_dir2_rate_shard.sh --list-shards
MVE_DRY_RUN=1 bash scripts/01_run_b300_dir2_rate_shard.sh --seed 20261224 --scale 8
bash scripts/01_run_b300_dir2_rate_shard.sh --finalize
```

Submit the 12 core commands independently using Slurm, Kubernetes, or one tmux session per allocated node. Allocate eight GPUs to each job and cap concurrency at ten jobs. The remaining two jobs start when slots free up. Scales 1×, 2×, 4×, and 8× are compute budgets and all use eight GPUs per job. After all 12 succeed, run `--finalize` on a CPU node. It writes `scaling.json` and per-scale results under `results/dir2/b300/company_b/B300/oracle-private/`. The list also includes three optional RATE ablation jobs. Use `--ablation-arms 'rate_ablation_no_residual rate_ablation_no_h2 rate_ablation_no_h3'` to run the three arms in one B300 job.

将 12 条核心命令分别提交到 Slurm、Kubernetes，或在已分配节点上用 tmux 启动。每任务分配 8 张 GPU，同时最多运行 10 个，其余任务等待空闲节点。1×、2×、4×、8× 是计算预算档位，各任务仍使用 8 张 GPU。全部成功后在 CPU 节点执行 `--finalize`，生成 `scaling.json` 和各档位报告。列表还提供三个可选 RATE 消融任务，也可用上述参数合并为一个单节点任务。

### Pool B · 80 pro6000 · Direction 1 / 最优自适应思考与双通路 VoC RL

```bash
bash scripts/02_run_pro6000_dir1_voc_shard.sh --list-shards
MVE_DRY_RUN=1 bash scripts/02_run_pro6000_dir1_voc_shard.sh --arms 'B0 B2' Qwen3-4B
# Single-node complete run / 单节点完整运行
bash scripts/02_run_pro6000_dir1_voc_shard.sh Qwen3-4B
```

1. Run the two listed `--phase0` jobs, one per model. Each runs calibration and B1 once and writes a verified bundle.
2. After each model's calibration succeeds, submit its five listed `--arms` jobs. The ten jobs use 80 GPUs at peak. Each job reuses the calibration bundle and has its own output and checkpoint trees. To assign arms with the environment, use `MVE_ARMS='B0 B2' bash scripts/02_run_pro6000_dir1_voc_shard.sh Qwen3-4B`.
3. After a model's five jobs succeed, run its listed `--finalize` command on a CPU node. It verifies every arm and seed, merges completed artifacts, and generates comparisons and multiseed statistics under `results/dir1/final/company_b/pro6000/<model>/`. Keep the listed shard grouping consistent when retrying a job.

1. 先执行两条 `--phase0` 命令。每个模型校准一次并运行 B1，写出可验证的校准包。
2. 某模型已完成校准后，即可提交该模型的五条 `--arms` 命令。两种模型共十个任务，峰值使用 80 张 GPU。各分片复用校准包，分别写入自己的输出目录和检查点目录。也可用 `MVE_ARMS` 指定训练组。
3. 某模型的五个任务均完成后，在 CPU 节点执行其 `--finalize` 命令。汇总会验证每组及每个种子的产物，并生成对比报告和多种子统计。重试时沿用原来的分片分组。

The Direction 1 external entry point also accepts explicit paths such as `/models/Qwen3-4B`. With no positional arguments it uses `MODEL_1P5B`, `MODEL_7B`, `MODEL_14B`, and `MODEL_32B`. The default is `MVE_COHORT_PHASE=5`.

方向 1 的外部入口支持显式模型目录（如 `/models/Qwen3-4B`）。无位置参数时仍读取 `MODEL_1P5B`、`MODEL_7B`、`MODEL_14B` 和 `MODEL_32B`。默认运行第 5 阶段。

### Optional Pool C · 32 H20 / 可选敏感性实验

```bash
bash scripts/03_run_h20_optional_ablations.sh --list-shards
MVE_DRY_RUN=1 bash scripts/03_run_h20_optional_ablations.sh --scale 8
```

The list has four independent 1×8 jobs. Three are 1× RATE ablations and one is an 8× core sensitivity point, each with three seeds. Submit up to four jobs at once. Reports are under `results/dir2/h20/`.

列表包含四个独立的单节点八卡任务。三个是 1× RATE 消融，一个是 8× 核心敏感性实验，每项使用三个种子。最多同时提交四项，结果位于 `results/dir2/h20/`。

## 3. Export results / 打包回传

```bash
bash scripts/99_package_results_for_sync.sh
# Custom destination / 自定义归档位置
bash scripts/99_package_results_for_sync.sh --output /shared/research_batch/company_b-results.tar.gz
```

Run after the jobs finish. The archive includes metrics, sealed reports, run provenance, validation selections, and canary and Pareto JSONL traces. Raw checkpoints stay on the cluster. Every archive is under 50 MB and includes a `SHA256SUMS` manifest. Large result sets produce numbered archives that can be verified independently. Extract each archive and run `sha256sum -c SHA256SUMS` in its extraction directory before forwarding the results.

待任务完成后执行。归档包含指标、封存评测报告、运行溯源、验证集选点记录以及 canary 和 Pareto JSONL 记录。原始检查点留在集群。每个归档小于 50 MB 并附带 `SHA256SUMS`，较大的结果集拆为可独立校验的归档。转发前请解包并在解包目录执行 `sha256sum -c SHA256SUMS`。

## Verification / 离线评测锁校验

`bash scripts/00_download_models_and_bootstrap.sh --verify-only` checks both sealed evaluation locks (`dir1` & `dir2`) offline before starting GPU runs.
