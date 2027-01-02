# 实验进展与待跑队列 / Experiment Progress and Pending Queue

## 一、 我方内部集群已完成/正在收官（同事集群请勿重复跑 / DO NOT RUN ON COMPANY_B）

<!-- BEGIN INTERNAL COHORT STATUS -->
- **Dir1 · Qwen3-8B · 收官中 / In final stage**

  Phase-0（39,200 条）和 B1 已完成。最近一次汇报时，5 个八卡分片共 40 张 GPU 持续运行、零重启，覆盖 9 个 RL 训练组 × 3 个种子。请勿在同事集群重复运行 Dir1 Qwen3-8B。 最新调度状态为 4 运行、1 完成、0 待确认。

  Latest scheduler status across five shards: 4 running, 1 complete, 0 requiring review. Prior milestone report: Phase-0 (39,200 rows) + B1 completed (100%); all 5 x (1x8) GPU shards (40 GPUs) running continuously (>35h-124h, 0 restarts) covering all 9 RL arms x 3 seeds = 27 runs; H1 seed1 (best_step=175), B5_LEASH seed1, H1_no_probe seeds 1-2, H1_zero_probe seed1+ sealed, H1_v4 shard on final seed 3/3, ablations shard on final seed 6/6. DO NOT RUN Qwen3-8B for Direction 1 on company_b.
- **Dir2 · Qwen3-4B · 仅内部冒烟测试 / Internal smoke test only**

  正式 Dir2 表格统一使用同事集群 B300 上的 Qwen3-8B Actor 和 Qwen3-32B Judge。

  Internal pipeline smoke test only. All formal Direction 2 tables use Qwen3-8B Actor + Qwen3-32B Judge on company_b B300.
<!-- END INTERNAL COHORT STATUS -->

## 二、 同事集群唯一待跑实验清单（company_b Pending-Only Queue）

查询实时待跑清单时，脚本同时使用 [experiment_status.json](experiment_status.json) 和 `MVE_OUTPUT_ROOT` 下的完成文件。依赖项完成后再提交后续任务。

The queue uses published status and completion files under `MVE_OUTPUT_ROOT`. Submit each dependent job after its prerequisites finish.

<!-- BEGIN COMPANY B STATUS -->
| 资源池 / Pool | 核心已完成 / Core done | 可选已完成 / Optional done |
| --- | ---: | ---: |
| B300 | 0/13 | 0/3 |
| pro6000 | 0/14 | — |
| H20 | — | 0/4 |
<!-- END COMPANY B STATUS -->

### Pool A · 80 × B300 · Dir2

12 个核心训练分片（3 个种子 × 4 档计算预算），每个分片占用一台八卡节点。按 8× → 4× → 2× → 1× 提交给 10 台节点，空出节点后立即补位。以预算档位估计时长时，最长的 8× 任务决定总用时下界，并能在第一批启动，因此此顺序在该估计下达到最短总用时。实际时长有波动时，这种最长任务优先（LPT）的顺序也能减少长任务拖尾。核心分片全部成功后执行一次 CPU 汇总。另有三个可选 RATE 消融分片。

Queue the 12 core shards (three seeds at four compute budgets) across ten 8-GPU nodes in 8× → 4× → 2× → 1× order. Under the budget-based runtime estimates, the longest 8× jobs set the makespan lower bound and start in the first wave, so this order attains that bound. With variable runtimes, longest processing time first (LPT) helps keep long jobs from extending the tail. Run the CPU finalizer after all 12 core shards succeed. Three RATE ablations are optional.

```bash
bash scripts/01_run_b300_dir2_rate_shard.sh --list-pending
bash scripts/01_run_b300_dir2_rate_shard.sh --list-pending --include-optional
```

### Pool B · 80 × pro6000 · Dir1

Qwen3-4B 和 DeepSeek-R1-Distill-Qwen-7B 各运行一次 Phase-0 校准及 B1。某模型校准完成后，提交该模型的五个训练分片。各模型的五个分片全部完成后，分别执行 CPU 汇总。共 2 个校准 → 10 个训练分片 → 2 个汇总。

Run one Phase-0 calibration and B1 job each for Qwen3-4B and DeepSeek-R1-Distill-Qwen-7B. Once a model's calibration completes, start its five training shards. Run its CPU finalizer after all five finish. The pool has 2 calibration jobs → 10 training shards → 2 finalizers.

```bash
bash scripts/02_run_pro6000_dir1_voc_shard.sh --list-pending
```

### Pool C · 32 × H20 · Dir2 · 可选 / Optional

四个独立的八卡分片，包括三个 1× RATE 消融和一个 8× 敏感性实验。H20 使用独立队列并单独汇总。

Four independent 8-GPU shards cover three 1× RATE ablations and an 8× sensitivity run. Keep H20 in its own queue and report it separately.

```bash
bash scripts/03_run_h20_optional_ablations.sh --list-pending
```

## 三、 进展与产物同步机制（Progress & Result Sync Protocol）

1. 每次提交前运行 `git pull && bash scripts/04_status_and_pending.sh`，或在拉取后运行对应资源池的 `--list-pending`。全局报告列出所有待跑分片。单池命令可加 `--commands-only` 输出纯命令，加 `--include-optional` 纳入可选任务。H20 启动脚本的 `--list-pending` 默认列出该池的可选任务。
2. 任务完成后运行 `bash scripts/99_package_results_for_sync.sh`。每份归档小于 50 MB，包含 `SHA256SUMS`。解包后在归档根目录运行 `sha256sum -c SHA256SUMS` 校验，再通过共享 Google Drive、云端文件夹、GitHub Release 或 PR 回传。保留归档内的相对路径。
3. 将共享盘上收到的归档或解包产物放入同步接收目录。同步会核对本地产物、GitHub 主分支和协作者提交的 Release 与 PR，并将确认完成的分片写回状态文件。下次拉取后，待跑队列就会省略这些分片。

1. Before queueing jobs, run `git pull && bash scripts/04_status_and_pending.sh`, or pull and use the pool launcher's `--list-pending`. The full report lists every pending shard. Use `--pool POOL --commands-only` for a command list and add `--include-optional` to include optional work. The H20 launcher's `--list-pending` includes its optional jobs by default.
2. After jobs finish, run `bash scripts/99_package_results_for_sync.sh`. Each archive is under 50 MB and includes `SHA256SUMS`. Run `sha256sum -c SHA256SUMS` from the extraction root and share through Google Drive, a cloud folder, a GitHub Release, or a PR. Preserve the relative paths in the archive.
3. Drop archives or unpacked results from shared storage into the sync inbox. Sync checks local results, GitHub main, and collaborator Releases and PRs, then records confirmed completions. The next pull removes those shards from the pending queue.
