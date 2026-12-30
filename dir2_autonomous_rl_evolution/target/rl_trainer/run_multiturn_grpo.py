"""Invoke the pinned veRL multi-turn SGLang trainer with periodic checkpointing,
RAGEN-2 SNR / SRaR plugin hook, and immediate non-winner pruning (prevents multi-TB disk blowup).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERL = ROOT / "third_party" / "verl"


def _resolve_active_verl_root(env: dict[str, str] | None = None) -> Path:
    """Resolve active veRL source/package root without shadowing container veRL via cwd (fail-closed on bad override)."""
    env_map = env if env is not None else os.environ
    use_container = env_map.get("MVE_USE_CONTAINER_VERL", "auto").strip().lower()
    if use_container in {"0", "false", "no"}:
        return VERL
    explicit_root = env_map.get("MVE_CONTAINER_VERL_ROOT", "").strip()
    if explicit_root:
        cand = Path(explicit_root)
        if not (cand / "verl" / "__init__.py").is_file():
            raise RuntimeError(f"MVE_CONTAINER_VERL_ROOT={explicit_root!r} does not contain verl/__init__.py")
        return cand.resolve()
    search_paths = []
    for raw in (env_map.get("PYTHONPATH", "").split(os.pathsep) + list(sys.path)):
        if not raw:
            continue
        p = Path(raw).resolve()
        if p == VERL.resolve() or str(p).startswith(str(VERL.resolve()) + os.sep):
            continue
        if str(p) not in search_paths:
            search_paths.append(str(p))
    spec = importlib.machinery.PathFinder.find_spec("verl", search_paths)
    if spec and spec.origin:
        return Path(spec.origin).resolve().parent.parent
    if use_container in {"1", "true", "yes"}:
        raise RuntimeError("MVE_USE_CONTAINER_VERL=1 requested, but no container verl installation was found")
    return VERL


def _detect_verl_schema(verl_root: Path) -> dict[str, bool]:
    cfg_dir = verl_root / "verl" / "trainer" / "config"
    if not cfg_dir.is_dir():
        cfg_dir = verl_root / "trainer" / "config"
    if not (cfg_dir / "ppo_trainer.yaml").is_file():
        raise RuntimeError(f"Missing ppo_trainer.yaml under active verl root {verl_root}")
    ppo_text = (cfg_dir / "ppo_trainer.yaml").read_text() if (cfg_dir / "ppo_trainer.yaml").is_file() else ""
    rollout_text = (
        (cfg_dir / "rollout" / "rollout.yaml").read_text()
        if (cfg_dir / "rollout" / "rollout.yaml").is_file()
        else ppo_text
    )
    sft_text = (
        (cfg_dir / "sft_trainer_engine.yaml").read_text()
        if (cfg_dir / "sft_trainer_engine.yaml").is_file()
        else ""
    )
    data_text = (
        (cfg_dir / "data" / "legacy_data.yaml").read_text()
        if (cfg_dir / "data" / "legacy_data.yaml").is_file()
        else ppo_text
    )
    return {
        "has_nested_reward": (cfg_dir / "reward" / "reward.yaml").is_file() and ("reward@reward" in ppo_text),
        "has_agent_block": ("\nagent:\n" in rollout_text) or ("rollout.agent" in ppo_text),
        "has_tokenization_sanity_mode": "tokenization_sanity_check_mode:" in rollout_text,
        "has_sft_num_workers": ("\n  num_workers:" in sft_text),
        "has_apply_chat_template_kwargs": ("apply_chat_template_kwargs:" in data_text) or ("apply_chat_template_kwargs:" in ppo_text),
        "has_sft_apply_chat_template_kwargs": ("apply_chat_template_kwargs:" in sft_text),
        "has_sft_enable_thinking_default": ("enable_thinking_default:" in sft_text),
    }


def _apply_ready_verl_patches() -> None:
    for mod_name in ("verl.trainer.constants_ppo", "verl.trainer.main_ppo"):
        mod = sys.modules.get(mod_name)
        if (
            mod is not None
            and not getattr(getattr(mod, "__spec__", None), "_initializing", False)
            and not getattr(mod, "_dir2_cores_capped", False)
        ):
            mod._dir2_cores_capped = True
            mod.available_physical_cores = lambda: 1

    ca = sys.modules.get("verl.trainer.ppo.core_algos")
    if (
        ca is not None
        and not getattr(getattr(ca, "__spec__", None), "_initializing", False)
        and not getattr(ca, "_dir2_rate_hook_checked", False)
        and hasattr(ca, "compute_grpo_outcome_advantage")
    ):
        ca._dir2_rate_hook_checked = True
        from rl_trainer.rate_grpo_plugin import install_rate_grpo_hook

        install_rate_grpo_hook()


def cap_verl_worker():
    """Install lazy pure-stdlib post-import hooks WITHOUT importing torch/verl before Ray sets per-actor CUDA_VISIBLE_DEVICES."""
    import builtins

    _apply_ready_verl_patches()
    if getattr(builtins, "_dir2_lazy_import_installed", False):
        return
    orig_import = builtins.__import__

    def _dir2_import(name, globals=None, locals=None, fromlist=(), level=0):
        mod = orig_import(name, globals, locals, fromlist, level)
        if (
            "verl.trainer.main_ppo" in sys.modules
            or "verl.trainer.constants_ppo" in sys.modules
            or "verl.trainer.ppo.core_algos" in sys.modules
        ):
            _apply_ready_verl_patches()
        return mod

    builtins._dir2_lazy_import_installed = True
    builtins.__import__ = _dir2_import


def command(config, *, model, data, output, steps, nodes, gpus, seed, save_freq=None, verl_root: Path | None = None):
    output = Path(output).resolve()
    active_verl = verl_root or _resolve_active_verl_root()
    schema = _detect_verl_schema(active_verl)
    quote = lambda value: json.dumps(str(value))
    effective_save_freq = int(save_freq if save_freq is not None else config.get("val_save_freq", steps))
    effective_save_freq = max(1, min(effective_save_freq, int(steps)))
    tp_size = int(os.environ.get("MVE_ACTOR_ROLLOUT_TP", "2"))
    rollout_mem = float(os.environ.get("MVE_ACTOR_ROLLOUT_MEM_UTIL", "0.50"))
    default_loop = data.get("agent_name") or "tool_agent"
    launch = [
        sys.executable, "-m", "verl.trainer.main_ppo",
        "algorithm.adv_estimator=grpo",
        f"data.train_files={quote(data['train'])}", f"data.val_files={quote(data['validation'])}",
        f"data.seed={seed}", f"data.train_batch_size={config['batch_size']}",
        "data.dataloader_num_workers=1", "data.filter_overlong_prompts_workers=1",
        f"data.max_prompt_length={config['max_prompt_length']}",
        f"data.max_response_length={config['max_response_length']}",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        f"actor_rollout_ref.model.path={quote(model)}",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=12288",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={config['batch_size']}",
        f"actor_rollout_ref.actor.optim.lr={config['learning_rate']}",
        "actor_rollout_ref.rollout.name=sglang",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={rollout_mem}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={tp_size}",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True",
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=12288",
        "actor_rollout_ref.rollout.multi_turn.enable=True",
        f"actor_rollout_ref.rollout.multi_turn.tool_config_path={quote(data['tools'])}",
        f"actor_rollout_ref.rollout.n={config['group_size']}",
    ]
    if schema["has_tokenization_sanity_mode"]:
        launch.append("actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=ignore_strippable")
    if schema["has_apply_chat_template_kwargs"] and os.environ.get("MVE_ACTOR_DISABLE_THINKING", "1") == "1":
        launch.append("+data.apply_chat_template_kwargs.enable_thinking=False")
    agent_workers = max(1, int(os.environ.get("MVE_AGENT_NUM_WORKERS", "4")))
    if schema["has_agent_block"]:
        launch.extend([
            f"actor_rollout_ref.rollout.agent.default_agent_loop={quote(default_loop)}",
            f"actor_rollout_ref.rollout.agent.num_workers={agent_workers}",
        ])
    if schema["has_nested_reward"]:
        launch.extend([
            f"reward.custom_reward_function.path={quote(data['reward'])}",
            f"reward.custom_reward_function.name={quote(data.get('reward_function', 'compute_score'))}",
            "reward.num_workers=1",
        ])
    else:
        launch.extend([
            f"custom_reward_function.path={quote(data['reward'])}",
            f"custom_reward_function.name={quote(data.get('reward_function', 'compute_score'))}",
        ])
    launch.extend([
        f"trainer.nnodes={nodes}", f"trainer.n_gpus_per_node={gpus}",
        f"trainer.total_training_steps={steps}", f"trainer.total_epochs={steps}",
        "trainer.val_before_train=False", "trainer.test_freq=-1",
        f"trainer.save_freq={effective_save_freq}",
        "trainer.resume_mode=disable", 'trainer.logger=["console","tensorboard"]',
        f"trainer.default_local_dir={quote(output)}",
        f"hydra.run.dir={quote(output / 'hydra_run')}",
        "+ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=rl_trainer.run_multiturn_grpo.cap_verl_worker",
    ])
    if nodes == 1 and not os.environ.get("RAY_ADDRESS"):
        # Container veRL 0.7.1 reserves 1 CPU for TaskRunner + 3 CPUs per GPU bundle + AgentLoopWorkers -> need >= 3*gpus + agent_workers + 4 CPUs!
        default_ray_cpus = max(22, 4 * gpus + agent_workers + 2)
        host_cpus = os.cpu_count() or default_ray_cpus
        ray_cpus = int(os.environ.get("MVE_RAY_NUM_CPUS", str(min(host_cpus, default_ray_cpus))))
        launch.append(f"ray_kwargs.ray_init.num_cpus={max(3 * gpus + agent_workers + 2, ray_cpus)}")
    if data.get("agent_loop_config") and schema["has_agent_block"]:
        launch.append(f"actor_rollout_ref.rollout.agent.agent_loop_config_path={quote(data['agent_loop_config'])}")
    return launch


def worker_environment(output: Path, config: dict | None = None) -> dict[str, str]:
    env = dict(
        os.environ,
        WORKERS=os.environ.get("WORKERS", "4"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TENSORBOARD_DIR=str(output.resolve() / "tensorboard"),
    )
    if config is not None:
        env["MVE_SNR_KEEP_FRAC"] = str(config.get("snr_keep_frac", 1.0))
        env["MVE_SRAR_ALPHA_STEP"] = str(config.get("srar_alpha_step", 0.0))
    if env.get("MVE_ACTOR_GPUS"):
        env["CUDA_VISIBLE_DEVICES"] = env["MVE_ACTOR_GPUS"]
    active_verl = _resolve_active_verl_root(env)
    path_parts = [str(ROOT / "target"), str(ROOT / "scripts"), str(active_verl)]
    for existing in env.get("PYTHONPATH", "").split(os.pathsep):
        if not existing:
            continue
        if active_verl != VERL and Path(existing).resolve() == VERL.resolve():
            continue
        if existing not in path_parts:
            path_parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, path_parts))
    return env


def _discover_saved_steps(output: Path) -> list[tuple[int, Path]]:
    found = []
    for entry in output.iterdir():
        m = re.fullmatch(r"global_step_(\d+)", entry.name)
        if m and (entry / "actor").is_dir():
            found.append((int(m.group(1)), entry / "actor"))
    return sorted(found, key=lambda pair: pair[0])


def _sanitize_tied_merged_safetensors(merged_dir: Path) -> None:
    """Ensure tied-embedding checkpoints (e.g., Qwen3-4B) do not store duplicate lm_head.weight in safetensors."""
    cfg_path = merged_dir / "config.json"
    if not cfg_path.is_file():
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    shards = sorted(merged_dir.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"Merged checkpoint missing .safetensors files: {merged_dir}")
    tied = bool(cfg.get("tie_word_embeddings", False))
    try:
        import torch
        from safetensors.torch import load_file, save_file
    except ImportError:
        return
    idx_path = merged_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = idx.get("weight_map") or {}
        for sname in set(wmap.values()):
            if not (merged_dir / sname).is_file():
                raise RuntimeError(f"Missing safetensors shard {sname} referenced by index in {merged_dir}")
        if "model.embed_tokens.weight" not in wmap:
            raise RuntimeError(f"Merged checkpoint missing canonical model.embed_tokens.weight: {merged_dir}")
        if not tied and "lm_head.weight" not in wmap:
            raise RuntimeError(f"Untied merged checkpoint missing lm_head.weight: {merged_dir}")
        if tied and "lm_head.weight" in wmap:
            head_shard = merged_dir / wmap["lm_head.weight"]
            emb_shard = merged_dir / wmap["model.embed_tokens.weight"]
            head_sd = load_file(str(head_shard))
            emb_sd = head_sd if head_shard == emb_shard else load_file(str(emb_shard))
            if not torch.allclose(head_sd["lm_head.weight"].float(), emb_sd["model.embed_tokens.weight"].float(), atol=1e-3, rtol=1e-3):
                raise RuntimeError("Tied checkpoint lm_head.weight diverged from model.embed_tokens.weight!")
            head_sd.pop("lm_head.weight")
            save_file(head_sd, str(head_shard), metadata={"format": "pt"})
            wmap.pop("lm_head.weight")
            idx_path.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
    elif len(shards) == 1:
        sd = load_file(str(shards[0]))
        if "model.embed_tokens.weight" not in sd:
            raise RuntimeError(f"Merged checkpoint missing canonical model.embed_tokens.weight: {merged_dir}")
        if not tied and "lm_head.weight" not in sd:
            raise RuntimeError(f"Untied merged checkpoint missing lm_head.weight: {merged_dir}")
        if tied and "lm_head.weight" in sd:
            if not torch.allclose(sd["lm_head.weight"].float(), sd["model.embed_tokens.weight"].float(), atol=1e-3, rtol=1e-3):
                raise RuntimeError("Tied checkpoint lm_head.weight diverged from model.embed_tokens.weight!")
            sd.pop("lm_head.weight")
            save_file(sd, str(shards[0]), metadata={"format": "pt"})
    else:
        raise RuntimeError(f"Multi-shard checkpoint missing model.safetensors.index.json: {merged_dir}")


def _merge_fsdp_to_hf(actor_dir: Path, merged_dir: Path, env: dict[str, str]) -> str:
    if (merged_dir / "config.json").is_file() and any(merged_dir.glob("*.safetensors")):
        _sanitize_tied_merged_safetensors(merged_dir)
        return str(merged_dir)
    merged_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable, "-m", "verl.model_merger", "merge",
            "--backend", "fsdp", "--local_dir", str(actor_dir), "--target_dir", str(merged_dir),
        ],
        cwd=merged_dir.parent, env=env, check=True,
    )
    _sanitize_tied_merged_safetensors(merged_dir)
    return str(merged_dir)


def prune_non_selected_candidates(checkpoints_root: Path, winner_path: str) -> None:
    """H10 FIX: Delete rejected merged candidates and heavy FSDP optimizer shards after selecting c*."""
    winner = Path(winner_path).resolve()
    root = Path(checkpoints_root).resolve()
    if not root.is_dir():
        return
    # Remove all FSDP global_step_* optimizer shard directories
    for entry in root.iterdir():
        if re.fullmatch(r"global_step_\d+", entry.name) and entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
    # Remove non-winning merged HF candidates
    cand_dir = root / "candidates"
    if cand_dir.is_dir():
        for entry in cand_dir.iterdir():
            if entry.is_dir() and entry.resolve() != winner:
                shutil.rmtree(entry, ignore_errors=True)


def train(config, *, model, data, output, steps, nodes, gpus, seed, save_freq=None, return_all_candidates=False):
    if steps <= 0:
        raise ValueError("A training run needs positive optimizer steps")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("train", "validation", "tools", "reward"):
        if not Path(data[name]).is_absolute() or not Path(data[name]).is_file():
            raise ValueError(f"Expected a readable absolute path for {name}")
    env = worker_environment(output, config=config)
    if nodes > 1 and not env.get("RAY_ADDRESS"):
        raise ValueError("A multi-node run requires RAY_ADDRESS for its existing same-pool Ray cluster")
    if data.get("agent_loop_config"):
        agent_loop = Path(data["agent_loop_config"])
        if not agent_loop.is_absolute() or not agent_loop.is_file() or not data.get("agent_name"):
            raise ValueError("Custom multi-turn simulation requires an absolute agent-loop YAML and agent name")
    effective_gpus = len([x for x in env["MVE_ACTOR_GPUS"].split(",") if x.strip()]) if env.get("MVE_ACTOR_GPUS") else gpus
    active_verl = _resolve_active_verl_root(env)
    launch = command(
        config, model=model, data=data, output=output, steps=steps,
        nodes=nodes, gpus=effective_gpus, seed=seed, save_freq=save_freq, verl_root=active_verl,
    )
    subprocess.run(launch, cwd=output, env=env, check=True)
    saved = _discover_saved_steps(output)
    if not saved:
        raise RuntimeError(f"veRL did not create any global_step_*/actor checkpoints under {output}")

    candidates = []
    for step, actor_dir in saved:
        merged_dir = output / "candidates" / f"policy_step_{step}"
        hf_path = _merge_fsdp_to_hf(actor_dir, merged_dir, env)
        candidates.append((step, hf_path))
    return candidates if return_all_candidates else candidates[-1][1]


def fine_tune_replay(config, model, transcripts, output, nodes, gpus, seed) -> tuple[str, dict]:
    """One direct SFT/RFT epoch on observable successful sessions (returns path + accounting stats)."""
    samples = []
    for transcript in transcripts:
        messages = []
        for turn in transcript:
            role = turn.get("role")
            content = str(turn.get("content") or "").strip()
            if role not in {"user", "assistant"} or not content:
                continue
            if not messages and role != "user":
                continue
            if messages and messages[-1]["role"] == role:
                messages[-1]["content"] += "\n" + content
            else:
                messages.append({"role": role, "content": content})
        if messages and messages[-1]["role"] == "user":
            messages.pop()
        if messages:
            samples.append({"messages": messages})
    env = worker_environment(Path(output), config=config)
    effective_gpus = len([x for x in env["MVE_ACTOR_GPUS"].split(",") if x.strip()]) if env.get("MVE_ACTOR_GPUS") else gpus
    batch_size = min(len(samples), int(config["batch_size"])) // effective_gpus * effective_gpus
    if not batch_size:
        reason = f"insufficient_samples:{len(samples)}_for_{effective_gpus}_ranks"
        print(f"Skipping B1 SFT replay: {reason}", flush=True)
        return model, {"requested": len(transcripts), "used": 0, "skipped_reason": reason}
    import pyarrow as pa
    import pyarrow.parquet as pq

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    replay = output / "replay.parquet"
    pq.write_table(pa.Table.from_pylist(samples), replay)
    prefix = str(output / "checkpoints")
    steps = len(samples) // batch_size
    active_verl = _resolve_active_verl_root(env)
    subprocess.run(
        sft_command(model, replay, output, batch_size, steps, effective_gpus, seed, verl_root=active_verl),
        cwd=output, env=env, check=True,
    )
    checkpoint = Path(prefix) / f"global_step_{steps}" / "huggingface"
    if not (checkpoint / "config.json").is_file() or not any(checkpoint.glob("*.safetensors")):
        raise RuntimeError("B1 SFT did not emit a loadable Hugging Face checkpoint")
    return str(checkpoint), {"requested": len(transcripts), "used": steps * batch_size, "skipped_reason": None}


def sft_command(model, replay, output, batch_size, steps, gpus, seed, verl_root: Path | None = None):
    output = Path(output).resolve()
    schema = _detect_verl_schema(verl_root or _resolve_active_verl_root())
    cmd = [
        "torchrun", "--standalone", "--nnodes=1", f"--nproc_per_node={gpus}",
        "-m", "verl.trainer.sft_trainer",
        f"model.path={json.dumps(model)}", f"data.train_files={json.dumps(str(replay))}",
        "data.micro_batch_size_per_gpu=1",
        f"data.train_batch_size={batch_size}",
        "data.pad_mode=no_padding", "data.ignore_input_ids_mismatch=True",
        "data.max_length=16384", "data.truncation=right", "data.max_token_len_per_gpu=16384",
        f"hydra.run.dir={json.dumps(str(output / 'hydra_run'))}",
        f"trainer.default_local_dir={json.dumps(str(output / 'checkpoints'))}", "trainer.nnodes=1",
        f"trainer.n_gpus_per_node={gpus}", f"trainer.seed={seed}", "trainer.total_epochs=1",
        f"trainer.total_training_steps={steps}", "trainer.save_freq=-1", "trainer.test_freq=-1",
        'trainer.logger=["console"]', "trainer.resume_mode=disable", "checkpoint.save_contents=[hf_model]",
    ]
    if schema["has_sft_num_workers"]:
        cmd.insert(cmd.index("data.micro_batch_size_per_gpu=1"), "data.num_workers=0")
    if schema["has_sft_apply_chat_template_kwargs"] and os.environ.get("MVE_ACTOR_DISABLE_THINKING", "1") == "1":
        cmd.append("+data.apply_chat_template_kwargs.enable_thinking=False")
    if schema["has_sft_enable_thinking_default"] and os.environ.get("MVE_ACTOR_DISABLE_THINKING", "1") == "1":
        cmd.append("data.enable_thinking_default=False")
    return cmd


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--save-freq", type=int)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    inputs = json.loads(args.inputs.read_text())
    params = dict(
        model=args.model, data=inputs, output=args.output.resolve(),
        steps=args.steps, save_freq=args.save_freq, nodes=args.nodes, gpus=args.gpus_per_node, seed=args.seed,
    )
    print(json.dumps(command(cfg, **params)) if args.print_command else train(cfg, **params))


if __name__ == "__main__":
    main()
