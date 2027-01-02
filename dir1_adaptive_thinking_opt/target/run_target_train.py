"""veRL driver and runtime hooks for Direction 1 (Round-D4.1 Audit-Verified CM-VoC-RL v3 & Baselines)."""
import argparse
import hashlib
import inspect
import json
import os
import random
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean

import mve_ray_hook
from mve_ray_hook import _ADV_TLS

from cm_voc.counterfactual_probe import (
    choose_independent_anchor,
    probe_progressive_anchors,
    probe_single_anchor,
)
from cm_voc.primal_dual_controller import DualController, LaggedScaleTracker
from cm_voc.safe_math_verify import score_answer_safe
from cm_voc.voc_advantage import (
    alp_exact_rewards,
    cm_voc_v3_token_row,
    cm_voc_v4_progressive_token_row,
    conditional_length_rewards,
    detect_token_ngram_repetition_optimized_reversed,
    dler_centered_rewards,
    group_advantage,
    laconic_rewards,
    laser_de_rewards,
    leash_rewards,
    leave_one_out_means,
    masked_batch_whiten,
)

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "target"
VERL = ROOT / "third_party" / "verl"
_controller = None
_VERL_REGISTERED = False
_MISSING = object()


def resolve_verl_dir() -> Path | None:
    """Resolve active veRL checkout: MVE_VERL_DIR -> container checkout /root/code/verl -> third_party/verl -> installed package."""
    env_dir = os.environ.get("MVE_VERL_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir).resolve()
    container_verl = Path("/root/code/verl")
    if (container_verl / "verl").is_dir() and (os.environ.get("MVE_USE_CONTAINER_VERL") == "1" or not (VERL / "verl").is_dir()):
        return container_verl.resolve()
    if (VERL / "verl").is_dir():
        return VERL.resolve()
    return None
_scale_tracker = None
SUPPORTED_ARMS = {
    "B0",
    "B2",
    "B3_ALP",
    "B3_LASER_DE",
    "B4_DLER",
    "B5_LEASH",
    "B5_LACONIC",
    "H1_no_probe",
    "H1_zero_probe",
    "H1",
    "H1_v4",
}


def settings():
    return json.loads(os.environ["MVE_TRAIN_SETTINGS"])


def score_answer(text, reference):
    return score_answer_safe(text, reference)


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """veRL reward manager hook (process-isolated Math-Verify). Returns raw correctness score.

    Uses answer_text decoded directly from tokens after </think> when available (immune to
    skip_special_tokens=True stripping </think>). Requires closing </think> for credit.
    """
    metadata = rollout_metadata(extra_info or {})
    has_think = bool(metadata.get("has_thinking", True))
    has_close = bool(metadata.get("has_closing_tag", "</think>" in solution_str))
    text_to_grade = metadata.get("answer_text") if (has_think and has_close and metadata.get("answer_text") is not None) else solution_str
    ok = bool(has_think and score_answer_safe(text_to_grade, ground_truth, require_close=True, has_closing_tag=(has_think and has_close)))
    return {"score": float(ok), "mve_rollout": metadata}


def rollout_metadata(record):
    metadata = record.get("mve_rollout")
    if metadata is None:
        nested = record.get("extra_fields") or {}
        metadata = nested.get("mve_rollout")
    if not isinstance(metadata, Mapping) or "length" not in metadata:
        raise ValueError("Expected thinking-token metadata from the MVE agent loop")
    return metadata


def batch_metadata(record, count):
    top = record.get("mve_rollout")
    nested = record.get("extra_fields")
    top = [None] * count if top is None else top
    nested = [None] * count if nested is None else nested
    rows = [
        rollout_metadata({"mve_rollout": direct, "extra_fields": fields})
        for direct, fields in zip(top, nested, strict=True)
    ]
    if len(rows) != count:
        raise ValueError("Expected one rollout metadata record per sequence")
    for r in rows:
        t_start = int(r["thinking_start"])
        t_end = int(r["thinking_end"])
        r_len = int(r["response_len"])
        t_len = int(r["length"])
        if not (0 <= t_start <= t_end <= r_len and t_len == t_end - t_start):
            raise ValueError(f"Inconsistent thinking boundary metadata: {r}")
    return rows


def register_verl():
    """Register the agent loop and advantage estimator once per process."""
    global _VERL_REGISTERED
    if not getattr(mve_ray_hook._TLS, "activating", False):
        mve_ray_hook.setup_worker_hook()
        mve_ray_hook._ensure_activated()
        return
    if _VERL_REGISTERED or getattr(mve_ray_hook._TLS, "registering", False):
        return

    agent_loop, _, core_algos = (sys.modules[name] for name in mve_ray_hook._REGISTRATION_MODULES)
    entries = (
        (mve_ray_hook._module_namespace(agent_loop).get("_agent_loop_registry"), "mve_thinking"),
        (mve_ray_hook._module_namespace(core_algos).get("ADV_ESTIMATOR_REGISTRY"), "mve_group"),
        (globals(), "MVEThinkingLoop"),
    )
    previous = [(registry, key, registry.get(key, _MISSING))
                for registry, key in entries if isinstance(registry, dict)]
    mve_ray_hook._TLS.registering = True
    try:
        _register_verl()
        ray_trainer = sys.modules.get(mve_ray_hook._RAY_TRAINER)
        if ray_trainer is not None:
            install_compute_advantage_bridge(ray_trainer)
    except BaseException:
        for registry, key, value in previous:
            if value is _MISSING:
                registry.pop(key, None)
            else:
                registry[key] = value
        raise
    finally:
        mve_ray_hook._TLS.registering = False
    _VERL_REGISTERED = True


def _register_verl():
    worker_seed = int(json.loads(os.environ.get("MVE_TRAIN_SETTINGS", "{}")).get("seed", 20261224))
    agent_loop, single_turn, core_algos = (sys.modules[name] for name in mve_ray_hook._REGISTRATION_MODULES)
    SingleTurnAgentLoop = single_turn.SingleTurnAgentLoop

    # Seed worker RNGs explicitly so training seeds take effect even without full_determinism=True.
    random.seed(worker_seed)
    try:
        import numpy as np
        np.random.seed(worker_seed % (2**32 - 1))
    except Exception:
        pass
    mve_ray_hook.seed_torch_when_ready(worker_seed)

    main_ppo = sys.modules.get(mve_ray_hook._MAIN_PPO)
    namespace = mve_ray_hook._module_namespace(main_ppo)
    if namespace is not None and not mve_ray_hook._is_pending_module(main_ppo, namespace):
        if "available_physical_cores" in namespace:
            namespace["available_physical_cores"] = lambda: 1
    super_Accepts_Priority = "priority" in inspect.signature(SingleTurnAgentLoop.run).parameters
    _call_seq = 0

    class MVEThinkingLoop(SingleTurnAgentLoop):
        async def run(self, sampling_params, priority=0, **kwargs):
            nonlocal _call_seq
            mve_ray_hook._try_apply_pending_torch_seed_if_ready()
            _call_seq += 1
            conf = settings()
            base_seed = int(conf.get("seed", 20261224))
            # Explicit is-not-None lookup so session_id=0 never falls through to uuid4 uid!
            req_id = next(
                (str(kwargs[k]) for k in ("session_id", "request_id", "uid", "index") if kwargs.get(k) is not None and str(kwargs[k]) != ""),
                "default",
            )
            pre_tag = f"{kwargs.get('index', '')}:{req_id}"
            pre_anchor = None
            if conf["arm"] in {"H1", "H1_zero_probe"}:
                pre_anchor = choose_independent_anchor(
                    conf["probe_anchors"], base_seed, pre_tag
                )
            # Propagate effective per-rollout seed into SGLang sampling_params when not explicitly set.
            sp = dict(sampling_params)
            if "sampling_seed" not in sp and "seed" not in sp:
                r_seed = int.from_bytes(
                    hashlib.sha256(f"rollout:{base_seed}:{pre_tag}:{_call_seq}".encode("utf-8")).digest()[:4],
                    "big",
                ) % (2**31)
                sp["sampling_seed"] = r_seed

            if super_Accepts_Priority:
                output = await super().run(sp, priority=priority, **kwargs)
            else:
                output = await super().run(sp, **kwargs)
            tokens = output.response_ids
            closing = self.tokenizer.encode("</think>", add_special_tokens=False)
            start = self.tokenizer.encode("<think>", add_special_tokens=False)
            if len(closing) != 1:
                raise ValueError(f"CM-VoC-RL v3 requires single-token </think>; got {closing}")
            prompt_text = self.tokenizer.decode(output.prompt_ids, skip_special_tokens=False)
            opened_in_prompt = bool(re.search(r"<think>\s*$", prompt_text))
            leading = 0
            if not opened_in_prompt and start:
                ws = 0
                while ws < len(tokens) and self.tokenizer.decode([tokens[ws]], skip_special_tokens=False).strip() == "":
                    ws += 1
                if tokens[ws:ws + len(start)] == start:
                    leading = ws + len(start)
            # Strictly causal prefix-only decision (NEVER inspect future </think> to decide has_thinking):
            # for every t >= leading + anchor_len (anchor_len >= 1), tokens[0..leading-1] are already in F_{t-1}.
            has_thinking = opened_in_prompt or leading > 0
            end = next(
                (i for i in range(leading, len(tokens)) if closing and tokens[i:i + len(closing)] == closing),
                len(tokens),
            )
            has_close = bool(closing and end < len(tokens))
            if has_thinking:
                t_start, t_end = leading, end
                thinking = tokens[t_start:t_end]
            else:
                t_start, t_end, thinking = 0, 0, []
            answer_tokens_slice = tokens[end + len(closing):] if (has_thinking and has_close) else []
            answer_text = self.tokenizer.decode(answer_tokens_slice, skip_special_tokens=True) if (has_thinking and has_close) else ""
            is_rep = False
            if conf["arm"] == "B3_LASER_DE" and tokens:
                is_rep = detect_token_ngram_repetition_optimized_reversed(tokens) < len(tokens)
            metadata = {
                "length": len(thinking),
                "thinking_start": t_start,
                "thinking_end": t_end,
                "response_len": len(tokens),
                "has_thinking": has_thinking,
                "has_closing_tag": has_close,
                "answer_text": answer_text,
                "is_repeated": is_rep,
                "anchor_len": pre_anchor,
                "probe_correct": None,
                "anchor_probes": [],
                "probe_tokens": 0,
            }
            if conf["arm"] == "H1" and pre_anchor is not None and len(thinking) >= pre_anchor:
                answer = kwargs["reward_model"]["ground_truth"]
                probe = await probe_single_anchor(
                    self.server_manager.generate,
                    self.tokenizer,
                    [*output.prompt_ids, *tokens[:t_start]],
                    thinking,
                    lambda text: score_answer_safe(text, answer, require_close=True, has_closing_tag=True),
                    pre_anchor,
                    int(priority),
                    int(conf.get("probe_answer_tokens", 32)),
                )
                if probe is not None:
                    metadata["probe_correct"] = bool(probe.correct)
                    metadata["probe_tokens"] = int(probe.answer_tokens)
            elif conf["arm"] == "H1_v4" and has_thinking and len(thinking) > 0:
                answer = kwargs["reward_model"]["ground_truth"]
                probes = await probe_progressive_anchors(
                    self.server_manager.generate,
                    self.tokenizer,
                    [*output.prompt_ids, *tokens[:t_start]],
                    thinking,
                    lambda text: score_answer_safe(text, answer, require_close=True, has_closing_tag=True),
                    conf["probe_anchors"],
                    int(priority),
                    int(conf.get("probe_answer_tokens", 32)),
                )
                exp_reached = sorted({int(a) for a in conf["probe_anchors"] if int(a) <= len(thinking)})
                got_reached = [int(p.length) for p in probes]
                if got_reached != exp_reached:
                    raise RuntimeError(
                        f"H1_v4 progressive probe returned {got_reached}, expected all reached anchors {exp_reached}"
                    )
                if probes:
                    metadata["anchor_probes"] = [[int(p.length), bool(p.correct)] for p in probes]
                    metadata["probe_tokens"] = sum(int(p.answer_tokens) for p in probes)
            elif conf["arm"] == "H1_zero_probe" and pre_anchor is not None and len(thinking) >= pre_anchor:
                metadata["probe_correct"] = False
            output.extra_fields = {**dict(output.extra_fields or {}), "mve_rollout": metadata}
            return output

    MVEThinkingLoop.__qualname__ = "MVEThinkingLoop"
    globals()["MVEThinkingLoop"] = MVEThinkingLoop
    agent_loop.register("mve_thinking")(MVEThinkingLoop)
    core_algos.register_adv_est("mve_group")(verl_advantage)
    try:
        import sitecustomize as _mve_sc  # noqa: F401
        if "sglang.srt.layers.communicator" in sys.modules and hasattr(_mve_sc, "patch_sglang_communicator"):
            _mve_sc.patch_sglang_communicator(sys.modules["sglang.srt.layers.communicator"])
    except Exception:
        pass


def install_compute_advantage_bridge(ray_trainer):
    """Supply rollout metadata to veRL versions that omit the estimator keyword."""
    namespace = mve_ray_hook._module_namespace(ray_trainer)
    if namespace is not None:
        mve_ray_hook._install_function_hook(namespace, "compute_advantage")


def _batch_valid_rms(rows: list[list[float]], masks: list[list[int]]) -> float:
    sq = 0.0
    cnt = 0
    for r, m in zip(rows, masks, strict=True):
        for v, f in zip(r, m, strict=True):
            if f:
                sq += v * v
                cnt += 1
    return sqrt(sq / cnt) if cnt > 0 else 0.0


def verl_advantage(token_level_rewards, response_mask, index, non_tensor_batch=None, **kwargs):
    global _controller, _scale_tracker
    mve_ray_hook._try_apply_pending_torch_seed_if_ready()
    conf = settings()
    arm = conf["arm"]
    if non_tensor_batch is None:
        non_tensor_batch = getattr(_ADV_TLS, "non_tensor_batch", None)
    if non_tensor_batch is None:
        raise ValueError("Expected non-tensor rollout metadata for the MVE advantage estimator")
    correctness = token_level_rewards.sum(dim=-1).detach().cpu().tolist()
    if not correctness or not all(isfinite(value) for value in correctness) or len(index) != len(correctness):
        raise ValueError("Expected finite rewards and one prompt ID per rollout")
    bsz, width = response_mask.shape
    mask_list = (response_mask > 0).detach().cpu().tolist()
    metadata = batch_metadata(non_tensor_batch, bsz)
    think_lengths = [int(row["length"]) for row in metadata]
    resp_lengths = [int(row["response_len"]) for row in metadata]
    by_group = defaultdict(list)
    for i, uid in enumerate(index):
        by_group[uid].append(i)

    # Read dual price & lagged predictable scale strictly BEFORE updating on the current batch.
    price = 0.0
    scale = 1.0
    if arm in {"B5_LEASH", "B5_LACONIC", "H1_no_probe", "H1_zero_probe", "H1", "H1_v4"}:
        if _controller is None:
            _controller = DualController(**conf["dual"])
        price = _controller.value
    if arm in {"H1_no_probe", "H1_zero_probe", "H1", "H1_v4"}:
        if _scale_tracker is None:
            _scale_tracker = LaggedScaleTracker(momentum=float(conf.get("lagged_scale_momentum", 0.9)))
        scale = _scale_tracker.value
        rows = [[0.0] * width for _ in range(bsz)]
        raw_rows = [[0.0] * width for _ in range(bsz)]
        for group in by_group.values():
            utilities = [(1.0 if correctness[i] > 0.5 else 0.0) - price * think_lengths[i] for i in group]
            loo = leave_one_out_means(utilities)
            for idx_pos, i in enumerate(group):
                meta = metadata[i]
                if arm == "H1_v4":
                    if "anchor_probes" not in meta or not isinstance(meta["anchor_probes"], (list, tuple)):
                        raise ValueError("H1_v4 requires explicit list/tuple 'anchor_probes' in rollout metadata")
                    raw_rows[i] = cm_voc_v4_progressive_token_row(
                        correct=correctness[i] > 0.5,
                        loo_mean_utility=loo[idx_pos],
                        thinking_start=int(meta["thinking_start"]),
                        thinking_len=int(meta["length"]),
                        response_len=width,
                        anchor_probes=meta["anchor_probes"],
                        price=price,
                        scale=1.0,
                        expected_anchors=conf["probe_anchors"],
                    )
                else:
                    use_anchor = arm in {"H1", "H1_zero_probe"}
                    if use_anchor:
                        a_val = meta.get("anchor_len")
                        cfg_anchors = {int(x) for x in conf["probe_anchors"]}
                        if isinstance(a_val, bool) or not isinstance(a_val, int) or a_val not in cfg_anchors:
                            raise ValueError(f"{arm} requires valid pre-drawn anchor_len in {sorted(cfg_anchors)}, got {a_val!r}")
                        if int(meta["length"]) >= a_val and not isinstance(meta.get("probe_correct"), bool):
                            raise ValueError(
                                f"{arm} missing boolean probe_correct for reached anchor {a_val} (thinking_len={meta['length']})"
                            )
                    raw_rows[i] = cm_voc_v3_token_row(
                        correct=correctness[i] > 0.5,
                        loo_mean_utility=loo[idx_pos],
                        thinking_start=int(meta["thinking_start"]),
                        thinking_len=int(meta["length"]),
                        response_len=width,
                        anchor_len=meta["anchor_len"] if use_anchor else None,
                        probe_correct=meta["probe_correct"] if use_anchor else None,
                        price=price,
                        scale=1.0,
                    )
                rows[i] = [v / scale for v in raw_rows[i]]
        # Update lagged predictable scale & dual price AFTER advantage computation.
        raw_rms = _batch_valid_rms(raw_rows, mask_list)
        next_scale = _scale_tracker.observe(raw_rms)
        next_price = _controller.update(think_lengths)
        print(json.dumps({
            "arm": arm,
            "lambda_used": price,
            "lambda_next": next_price,
            "scale_used": scale,
            "scale_next": next_scale,
            "mean_thinking_tokens": mean(think_lengths),
            "probe_answer_tokens": sum(int(row["probe_tokens"]) for row in metadata),
        }), flush=True)
        adv = token_level_rewards.new_tensor(rows) * response_mask
        return adv, adv

    if arm == "B4_DLER":
        scalars = [0.0] * bsz
        for group in by_group.values():
            outcomes = [correctness[i] > 0.5 for i in group]
            vals = dler_centered_rewards(outcomes, [resp_lengths[i] for i in group], int(conf["cutoff_tokens"]))
            for i, v in zip(group, vals, strict=True):
                scalars[i] = v
        rows = [[scalars[i]] * width for i in range(bsz)]
        rows = masked_batch_whiten(rows, mask_list, eps=1e-8)
        adv = token_level_rewards.new_tensor(rows) * response_mask
        return adv, adv

    advantages = [0.0] * bsz
    for group in by_group.values():
        outcomes = [correctness[i] > 0.5 for i in group]
        g_think = [think_lengths[i] for i in group]
        g_resp = [resp_lengths[i] for i in group]
        if arm == "B2":
            values = group_advantage(conditional_length_rewards(outcomes, g_think, float(conf["alpha"])), use_std=True)
        elif arm == "B3_ALP":
            values = group_advantage(alp_exact_rewards(outcomes, g_resp, float(conf["beta"])), use_std=True)
        elif arm == "B3_LASER_DE":
            rep_flags = [bool(metadata[i]["is_repeated"]) for i in group]
            values = group_advantage(
                laser_de_rewards(outcomes, g_resp, rep_flags, conf["target_lengths"], float(conf["reward_scalar"])),
                use_std=True,
            )
        elif arm == "B5_LEASH":
            # Use thinking_len to match budget calibration parity across all dual arms (Audit P1.3).
            values = group_advantage(leash_rewards(outcomes, g_think, price, float(conf["dual"]["budget"])),
                                     use_std=True, eps=1e-8)
        elif arm == "B5_LACONIC":
            values = group_advantage(
                laconic_rewards(
                    outcomes, g_think, price, float(conf["dual"]["budget"]), int(conf["max_response_length"]),
                    penalty_cap=float(conf.get("penalty_cap", 0.4)),
                    cap_hit_penalty=float(conf.get("cap_hit_penalty", 0.1)),
                ),
                use_std=True, eps=1e-6,
            )
        else:
            raise ValueError(f"Unexpected custom estimator arm {arm}")
        for i, value in zip(group, values, strict=True):
            advantages[i] = value

    if arm in {"B5_LEASH", "B5_LACONIC"}:
        next_price = _controller.update(think_lengths)
        print(json.dumps({
            "arm": arm,
            "lambda_used": price,
            "lambda_next": next_price,
            "mean_thinking_tokens": mean(think_lengths),
        }), flush=True)

    result = token_level_rewards.new_tensor(advantages).unsqueeze(-1) * response_mask
    return result, result


def _load_verl_reference_cfg(verl_dir: Path | None) -> dict | None:
    if verl_dir is None:
        return None
    ref_file = verl_dir / "verl/trainer/config/_generated_ppo_trainer.yaml"
    if not ref_file.is_file():
        return None
    try:
        import yaml
        data = yaml.safe_load(ref_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _has_nested_key(cfg: dict | None, dotted: str) -> bool:
    if cfg is None:
        return True
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return False
        cur = cur[part]
    return True


def _hydra_override(ref_cfg: dict | None, dotted: str, value: object, default_plus: bool = False) -> str:
    if ref_cfg is None:
        prefix = "+" if default_plus else ""
    else:
        prefix = "" if _has_nested_key(ref_cfg, dotted) else "+"
    return f"{prefix}{dotted}={value}"


def trainer_command(config, args):
    arm = config["arm"]
    if arm == "B1":
        raise ValueError("B1 is an inference-only arm; run the Phase-0 budget-forcing evaluator")
    if arm not in SUPPORTED_ARMS:
        raise ValueError(f"Unsupported arm: {arm}")
    seed = int(args.seed if args.seed is not None else config.get("seed", 20261224))
    save_freq = int(args.save_freq if args.save_freq is not None else config.get("save_freq", 25))
    verl_dir = resolve_verl_dir()
    ref_cfg = _load_verl_reference_cfg(verl_dir)
    py_paths = [str(TARGET)] + ([str(verl_dir)] if verl_dir is not None else [])
    cmd = [
        sys.executable, "-m", "verl.trainer.main_ppo",
        f"data.train_files={json.dumps(str(args.train_data))}",
        f"data.val_files={json.dumps(str(args.validation_data))}",
        _hydra_override(ref_cfg, "data.seed", seed),
        _hydra_override(ref_cfg, "actor_rollout_ref.actor.data_loader_seed", seed),
        _hydra_override(ref_cfg, "actor_rollout_ref.actor.fsdp_config.seed", seed),
        _hydra_override(
            ref_cfg,
            "actor_rollout_ref.rollout.engine_kwargs.sglang.random_seed",
            seed,
            default_plus=True,
        ),
        "actor_rollout_ref.actor.shuffle=True",
        "data.dataloader_num_workers=1",
        "data.filter_overlong_prompts_workers=1",
        f"data.train_batch_size={config['batch_size']}",
        f"data.max_prompt_length={config['max_prompt_length']}",
        f"data.max_response_length={config['max_response_length']}",
        f"actor_rollout_ref.model.path={json.dumps(args.model)}",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=12288",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={config['batch_size']}",
        f"actor_rollout_ref.actor.optim.lr={config['learning_rate']}",
        f"actor_rollout_ref.actor.clip_ratio_low={config.get('clip_ratio_low', 0.2)}",
        f"actor_rollout_ref.actor.clip_ratio_high={config.get('clip_ratio_high', 0.2)}",
        f"actor_rollout_ref.actor.clip_ratio_c={config.get('clip_ratio_c', 3.0)}",
        f"actor_rollout_ref.actor.loss_agg_mode={config.get('loss_agg_mode', 'token-mean')}",
        f"actor_rollout_ref.actor.entropy_coeff={config.get('entropy_coeff', 0.0)}",
        f"actor_rollout_ref.actor.use_kl_loss={str(bool(config.get('use_kl_loss', False))).lower()}",
        f"actor_rollout_ref.actor.kl_loss_coef={config.get('kl_loss_coef', 0.0)}",
        f"actor_rollout_ref.actor.kl_loss_type={config.get('kl_loss_type', 'low_var_kl')}",
        f"actor_rollout_ref.rollout.temperature={config.get('temperature', 1.0)}",
        "actor_rollout_ref.rollout.name=sglang",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=2",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True",
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=12288",
        "actor_rollout_ref.rollout.agent.default_agent_loop=mve_thinking",
        "actor_rollout_ref.rollout.agent.num_workers=1",
        f"actor_rollout_ref.rollout.n={config['group_size']}",
        f"trainer.nnodes={args.nodes}",
        f"trainer.n_gpus_per_node={args.gpus_per_node}",
        f"trainer.total_training_steps={config['steps']}",
        "trainer.total_epochs=100",
        "trainer.val_before_train=False",
        "trainer.test_freq=-1",
        f"trainer.save_freq={save_freq}",
        "trainer.resume_mode=disable",
        _hydra_override(
            ref_cfg,
            "actor_rollout_ref.actor.checkpoint.save_contents",
            "[model]",
            default_plus=False,
        ),
        'trainer.logger=["console","tensorboard"]',
        f"trainer.default_local_dir={json.dumps(str(args.checkpoints.resolve()))}",
        f"hydra.run.dir={json.dumps(str(args.checkpoints.resolve() / 'hydra_run'))}",
        "+ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=mve_ray_hook.setup_worker_hook",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.MVE_TRAIN_SETTINGS={json.dumps(json.dumps(config))}",
        f"+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH={json.dumps(os.pathsep.join(py_paths))}",
        '+ray_kwargs.ray_init.runtime_env.env_vars.MALLOC_TRIM_THRESHOLD_="65536"',
        '+ray_kwargs.ray_init.runtime_env.env_vars.MALLOC_ARENA_MAX="2"',
        f"algorithm.adv_estimator={'grpo' if arm == 'B0' else 'mve_group'}",
        f"algorithm.norm_adv_by_std_in_grpo={str(bool(config.get('norm_adv_by_std_in_grpo', True))).lower()}",
    ]
    if bool(config.get("use_kl_loss", False)):
        # On 1x8 128GiB-RAM nodes (8x80GB GPU VRAM, ~34GiB free VRAM/GPU), loading ref in default fp32 (32.8GiB)
        # plus 8-rank simultaneous TorchInductor C++ compilation in Step-1 compute_ref_log_prob exceeds 128GiB host RAM.
        # Native bfloat16 ref load (matching checkpoint dtype) + GPU-resident FSDP shards + eager ref forward saves >30GiB host RAM.
        cmd.extend([
            _hydra_override(ref_cfg, "actor_rollout_ref.ref.fsdp_config.model_dtype", "bfloat16"),
            _hydra_override(ref_cfg, "actor_rollout_ref.ref.fsdp_config.param_offload", "False"),
            _hydra_override(ref_cfg, "actor_rollout_ref.ref.use_torch_compile", "False"),
            _hydra_override(ref_cfg, "actor_rollout_ref.ref.fsdp_config.use_torch_compile", "False"),
        ])
    if os.environ.get("MVE_RAY_RUNTIME_RECEIPT"):
        cmd.append(
            f"+ray_kwargs.ray_init.runtime_env.env_vars.MVE_RAY_RUNTIME_RECEIPT={json.dumps(os.environ['MVE_RAY_RUNTIME_RECEIPT'])}"
        )
    if os.environ.get("MVE_RAY_RUNTIME_TOKEN"):
        cmd.append(
            f"+ray_kwargs.ray_init.runtime_env.env_vars.MVE_RAY_RUNTIME_TOKEN={json.dumps(os.environ['MVE_RAY_RUNTIME_TOKEN'])}"
        )
    if _has_nested_key(ref_cfg, "actor_rollout_ref.rollout.seed"):
        cmd.append(f"actor_rollout_ref.rollout.seed={seed}")
    if _has_nested_key(ref_cfg, "reward.custom_reward_function"):
        cmd.extend([
            f"reward.custom_reward_function.path={TARGET / 'run_target_train.py'}",
            "reward.custom_reward_function.name=compute_score",
        ])
        if _has_nested_key(ref_cfg, "reward.num_workers"):
            cmd.append("reward.num_workers=1")
    else:
        cmd.extend([
            f"custom_reward_function.path={TARGET / 'run_target_train.py'}",
            "custom_reward_function.name=compute_score",
        ])
    if config.get("loss_agg_mode") == "seq-mean-token-sum-norm" and _has_nested_key(ref_cfg, "actor_rollout_ref.actor.loss_scale_factor"):
        cmd.append(f"actor_rollout_ref.actor.loss_scale_factor={config['max_response_length']}")
    if config.get("filter_groups_enable", False):
        fg_prefix = "" if _has_nested_key(ref_cfg, "algorithm.filter_groups") else "+"
        cmd.extend([
            f"{fg_prefix}algorithm.filter_groups.enable=True",
            f"{fg_prefix}algorithm.filter_groups.metric={config.get('filter_groups_metric', 'reward')}",
            f"{fg_prefix}algorithm.filter_groups.max_num_gen_batches={int(config.get('filter_groups_max_batches', 10))}",
        ])
    if arm != "B0" and _has_nested_key(ref_cfg, "algorithm.adv_extra_fields"):
        cmd.append("algorithm.adv_extra_fields=[extra_fields]")
    if args.nodes == 1 and not os.environ.get("RAY_ADDRESS"):
        # veRL RayResourcePool requests `gpus_per_node` STRICT_PACK bundles of 3..10 logical CPUs each
        # (24 CPUs for 8 GPUs at max_colocate_count=3, or 80 at max_colocate_count=10), plus detached
        # logical CPUs for TaskRunner, AgentLoopWorker, SGLang server replicas, and RewardLoopWorker.
        # 1x8 container specs (e.g., 16c.128g.8xGPU) expose os.cpu_count() == 16 (< 24 PG demand),
        # leaving STRICT_PACK placement groups INFEASIBLE if num_cpus is capped at os.cpu_count().
        # Ray num_cpus sets logical scheduling slots only; OS thread oversubscription is separately
        # prevented by OMP_NUM_THREADS=1 / MKL_NUM_THREADS=1 / available_physical_cores=1.
        min_node_cpus = 12 * max(1, int(args.gpus_per_node))
        default_ray_cpus = max(min_node_cpus, os.cpu_count() or min_node_cpus)
        ray_cpus = max(min_node_cpus, int(os.environ.get("MVE_RAY_NUM_CPUS") or default_ray_cpus))
        ray_obj_store_bytes = max(1024**3, int(os.environ.get("MVE_RAY_OBJECT_STORE_BYTES") or 4 * (1024**3)))
        cmd.append(f"ray_kwargs.ray_init.num_cpus={ray_cpus}")
        cmd.append(
            _hydra_override(
                ref_cfg,
                "ray_kwargs.ray_init.object_store_memory",
                ray_obj_store_bytes,
                default_plus=True,
            )
        )
    elif not os.environ.get("RAY_ADDRESS") and not args.print_command:
        raise ValueError("Multi-node training requires the current same-pool RAY_ADDRESS")
    return cmd


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--budget-target-tokens", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--save-freq", type=int)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.steps is not None:
        if args.steps <= 0:
            parser.error("--steps must be positive")
        config["steps"] = int(args.steps)
    if config["arm"] in {"H1", "H1_v4", "H1_no_probe", "H1_zero_probe", "B5_LEASH", "B5_LACONIC"}:
        if args.budget_target_tokens is not None:
            if not isfinite(args.budget_target_tokens) or args.budget_target_tokens <= 0:
                parser.error("--budget-target-tokens must be finite and positive")
            config["dual"]["budget"] = float(args.budget_target_tokens)
        elif config["dual"].get("budget") is None:
            parser.error(f"{config['arm']} requires --budget-target-tokens (60% of the same-cohort dev mean)")
    if config["arm"] == "B5_LACONIC" and config["dual"].get("lambda_max") is None:
        b = float(config["dual"]["budget"])
        lmax = float(config["max_response_length"])
        config["dual"]["lambda_max"] = b / max(1.0, lmax - b)
    command = trainer_command(config, args)
    if args.print_command:
        print(json.dumps(command))
        return
    for path in (args.train_data, args.validation_data):
        if not path.is_absolute() or not path.is_file():
            parser.error(f"Expected an existing absolute training/validation input: {path}")
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        MVE_TRAIN_SETTINGS=json.dumps(config),
        WORKERS="4",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MALLOC_TRIM_THRESHOLD_="65536",
        MALLOC_ARENA_MAX="2",
        TENSORBOARD_DIR=os.environ.get("TENSORBOARD_DIR", str(args.checkpoints.resolve() / "tensorboard")),
    )
    verl_dir = resolve_verl_dir()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(TARGET), str(verl_dir) if verl_dir is not None else None, env.get("PYTHONPATH")))
    )
    self_managed_local_ray = (
        int(args.nodes) == 1
        and not os.environ.get("RAY_ADDRESS")
        and os.environ.get("MVE_DISABLE_RAY_STOP") != "1"
    )
    receipt_path_s = os.environ.get("MVE_RAY_RUNTIME_RECEIPT", "").strip()
    runtime_tok_s = os.environ.get("MVE_RAY_RUNTIME_TOKEN", "").strip()
    owned_tmp_receipt: Path | None = None
    if self_managed_local_ray:
        if not runtime_tok_s:
            import uuid

            runtime_tok_s = uuid.uuid4().hex
        if not receipt_path_s:
            import tempfile

            rfd, rtmp_s = tempfile.mkstemp(prefix=".mve_ray_rcpt_", dir="/tmp" if Path("/tmp").is_dir() else None)
            os.close(rfd)
            owned_tmp_receipt = Path(rtmp_s)
            receipt_path_s = rtmp_s
        env["MVE_RAY_RUNTIME_RECEIPT"] = receipt_path_s
        env["MVE_RAY_RUNTIME_TOKEN"] = runtime_tok_s
        for kv_opt, kv_val in (
            ("MVE_RAY_RUNTIME_RECEIPT", receipt_path_s),
            ("MVE_RAY_RUNTIME_TOKEN", runtime_tok_s),
        ):
            opt_pfx = f"+ray_kwargs.ray_init.runtime_env.env_vars.{kv_opt}="
            if not any(str(arg).startswith(opt_pfx) for arg in command):
                command = [*command, f"{opt_pfx}{json.dumps(kv_val)}"]

    def _has_valid_worker_receipt(p_s: str, exp_tok: str) -> bool:
        if not p_s or not exp_tok:
            return False
        try:
            raw_txt = Path(p_s).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return False
        for ln in raw_txt.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if (
                isinstance(obj, dict)
                and bool(exp_tok)
                and obj.get("token") == exp_tok
                and type(obj.get("pid")) is int
                and obj["pid"] > 0
            ):
                return True
        return False

    try:
        subprocess.run(command, cwd=(verl_dir or ROOT), env=env, check=True)
    finally:
        try:
            if self_managed_local_ray and _has_valid_worker_receipt(receipt_path_s, runtime_tok_s):
                try:
                    subprocess.run(
                        ["ray", "stop", "--force"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=45,
                        check=False,
                    )
                except Exception:
                    pass
        finally:
            if owned_tmp_receipt is not None:
                try:
                    owned_tmp_receipt.unlink(missing_ok=True)
                except OSError:
                    pass


if __name__ == "__main__":
    main()
