"""veRL worker plugin activating RAGEN-2 SNR-Aware Filtering (arXiv:2604.06268)
and SRaR-style Cross-Rollout Step Normalization (arXiv:2605.17291) inside actual GRPO updates.

Activated via env vars set by target/rl_trainer/run_multiturn_grpo.py:
  - MVE_SNR_KEEP_FRAC   (float in (0, 1], default 1.0 -> disabled)
  - MVE_SRAR_ALPHA_STEP (float >= 0.0, default 0.0 -> disabled)
"""
from __future__ import annotations

import math
import os
from collections import defaultdict
from typing import Any

import numpy as np
import torch


def apply_snr_and_srar(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    *,
    snr_keep_frac: float = 1.0,
    srar_alpha_step: float = 0.0,
    step_rewards: list[list[float]] | None = None,
    epsilon: float = 1e-6,
    min_var: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute GRPO advantages with optional SNR-aware prompt group masking & SRaR step decoupling.

    Zero-variance / low-SNR prompt groups have their advantage masked strictly to 0.0 so KL/entropy
    cannot dominate input-agnostic updates (RAGEN-2 Theorem H.2).
    """
    scores = token_level_rewards.sum(dim=-1).float()
    bsz = scores.shape[0]
    g2idx: dict[Any, list[int]] = defaultdict(list)
    for i in range(bsz):
        g2idx[index[i]].append(i)

    # 1) RAGEN-2 SNR-aware filtering over prompt groups
    group_vars = {}
    for g, idxs in g2idx.items():
        if len(idxs) < 2:
            group_vars[g] = 0.0
            continue
        vals = scores[idxs]
        group_vars[g] = float(vals.var(unbiased=False).item())

    if snr_keep_frac < 1.0:
        eligible = sorted(
            [(v, g) for g, v in group_vars.items() if v >= min_var],
            key=lambda x: (-x[0], str(x[1])),
        )
        keep_n = max(1, math.ceil(len(eligible) * snr_keep_frac)) if eligible else 0
        kept_groups = {g for _, g in eligible[:keep_n]}
    else:
        kept_groups = set(g2idx.keys())

    # 2) Group-relative outcome advantage (sample std, matching verl core_algos.py:353)
    out_adv = torch.zeros_like(scores)
    for g, idxs in g2idx.items():
        if g not in kept_groups or len(idxs) < 2:
            continue
        vals = scores[idxs]
        mu = vals.mean()
        sd = vals.std(unbiased=True)
        for i in idxs:
            out_adv[i] = (scores[i] - mu) / (sd + epsilon) if sd.item() > epsilon else 0.0

    adv_mat = out_adv.unsqueeze(-1) * response_mask.float()

    # 3) Optional SRaR-style cross-rollout step normalization (decoupled from outcome)
    if srar_alpha_step > 0.0 and step_rewards is not None and len(step_rewards) == bsz:
        step_bonus = torch.zeros_like(scores)
        for g, idxs in g2idx.items():
            if g not in kept_groups or len(idxs) < 2:
                continue
            max_k = max((len(step_rewards[i]) for i in idxs), default=0)
            traj_acc = defaultdict(list)
            for k in range(max_k):
                owners = [i for i in idxs if k < len(step_rewards[i])]
                if len(owners) <= 1:
                    continue
                svals = torch.tensor([float(step_rewards[i][k]) for i in owners], dtype=torch.float32)
                smu = svals.mean()
                ssd = svals.std(unbiased=True)
                if ssd.item() <= epsilon:
                    continue
                for pos, i in enumerate(owners):
                    traj_acc[i].append(float((svals[pos] - smu) / (ssd + epsilon)))
            for i in idxs:
                if traj_acc[i]:
                    step_bonus[i] = float(sum(traj_acc[i]) / len(traj_acc[i]))
        adv_mat = adv_mat + (srar_alpha_step * step_bonus).unsqueeze(-1) * response_mask.float()

    stats = {
        "rate_plugin/num_groups_total": float(len(g2idx)),
        "rate_plugin/num_groups_kept": float(len(kept_groups)),
        "rate_plugin/kept_group_frac": float(len(kept_groups) / max(1, len(g2idx))),
        "rate_plugin/snr_keep_frac_cfg": float(snr_keep_frac),
        "rate_plugin/srar_alpha_cfg": float(srar_alpha_step),
    }
    return adv_mat, stats


def install_rate_grpo_hook() -> None:
    """Monkey-patch verl core_algos GRPO estimator inside each Ray worker when plugin knobs are active."""
    snr_keep = float(os.environ.get("MVE_SNR_KEEP_FRAC", "1.0"))
    srar_alpha = float(os.environ.get("MVE_SRAR_ALPHA_STEP", "0.0"))
    if snr_keep >= 1.0 and srar_alpha <= 0.0:
        return
    from verl.trainer.ppo import core_algos

    if getattr(core_algos, "_rate_plugin_installed", False):
        return

    def _rate_grpo_adv(
        token_level_rewards, response_mask, index, epsilon=1e-6, norm_adv_by_std_in_grpo=True, config=None, *args, **kwargs
    ):
        adv, _ = apply_snr_and_srar(
            token_level_rewards, response_mask, index,
            snr_keep_frac=snr_keep, srar_alpha_step=srar_alpha, epsilon=epsilon,
        )
        return adv, adv

    core_algos.compute_grpo_outcome_advantage = _rate_grpo_adv
    if hasattr(core_algos, "ADV_ESTIMATOR_REGISTRY"):
        core_algos.ADV_ESTIMATOR_REGISTRY[core_algos.AdvantageEstimator.GRPO] = _rate_grpo_adv
    core_algos._rate_plugin_installed = True


def _self_test() -> None:
    rewards = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    mask = torch.ones_like(rewards)
    idx = np.array(["dead", "dead", "live", "live"])
    adv_base, st_base = apply_snr_and_srar(rewards, mask, idx, snr_keep_frac=1.0, srar_alpha_step=0.0)
    adv_snr, st_snr = apply_snr_and_srar(rewards, mask, idx, snr_keep_frac=0.5, srar_alpha_step=0.0)
    assert st_base["rate_plugin/num_groups_kept"] == 2.0 and st_snr["rate_plugin/num_groups_kept"] == 1.0
    assert torch.all(adv_snr[:2] == 0.0) and adv_snr[2, 0] > 0.0 and adv_snr[3, 0] < 0.0
    adv_srar, _ = apply_snr_and_srar(
        rewards, mask, idx, snr_keep_frac=0.5, srar_alpha_step=0.2,
        step_rewards=[[1.0], [1.0], [1.0, 1.0], [1.0, 0.0]],
    )
    assert adv_srar[2, 0] > adv_snr[2, 0], (adv_srar, adv_snr)
    print("rate_grpo_plugin self-test OK")


if __name__ == "__main__":
    _self_test()
