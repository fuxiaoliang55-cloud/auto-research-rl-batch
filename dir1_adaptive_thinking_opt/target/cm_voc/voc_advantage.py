"""Advantage estimators and baseline reward formulations for Direction 1 (Round-D4.1 Audit Fixes).

Fixes all Round-D4 Audit P0/P1 math findings:
- P0.1: Stopping-action consistency — whenever thinking_len >= anchor_len, the F_ell-measurable
  baseline b_ell = y_hat(ell) - lambda * ell is applied UNIFORMLY to BOTH stopping (</think> at
  t = thinking_start + anchor_len) AND all continuation/answer tokens t >= thinking_start + anchor_len.
- P0.2a: Leave-one-out (RLOO) group baseline over j != i for prefix/unprobed tokens (exact factor 1.0,
  eliminating the 7/8 differential weighting between prefix and tail).
- P0.2b: Lagged predictable scale (applied via LaggedScaleTracker outside this module; never divides
  by current-batch RMS inside the estimator).
- P1.4: Official reversed adaptive n-gram repetition detector ported from third_party/Laser.
"""
from collections import defaultdict
from math import exp, isfinite, sqrt
from statistics import mean, stdev


def group_advantage(scores, use_std: bool = True, eps: float = 1e-6):
    if not scores or not all(isfinite(score) for score in scores):
        raise ValueError("Expected a nonempty group of finite scores")
    if len(scores) == 1:
        return [0.0]
    center = mean(scores)
    if not use_std:
        return [score - center for score in scores]
    scale = stdev(scores)
    return [(score - center) / (scale + eps) for score in scores]


def leave_one_out_means(values: list[float]) -> list[float]:
    """Exact RLOO baselines: mean of values[j] for j != i (0.0 when group size is 1)."""
    n = len(values)
    if n <= 1:
        return [0.0] * n
    total = sum(values)
    return [(total - v) / (n - 1) for v in values]


def conditional_length_rewards(correct, lengths, alpha: float):
    if not isfinite(alpha) or alpha < 0 or not all(isfinite(n) and n >= 0 for n in lengths):
        raise ValueError("Length penalty requires finite nonnegative parameters")
    rewarded = [length for ok, length in zip(correct, lengths, strict=True) if ok]
    if not rewarded or min(rewarded) == max(rewarded):
        return [float(ok) for ok in correct]
    low, high = min(rewarded), max(rewarded)
    return [1.0 - alpha * (length - low) / (high - low) if ok else 0.0
            for ok, length in zip(correct, lengths, strict=True)]


def alp_exact_rewards(correct, lengths, beta: float):
    """ALP (arXiv:2506.05256 Eq. 2): r = I_correct - beta * L * max(p_solved, 1/K)."""
    if not isfinite(beta) or beta < 0 or not all(isfinite(n) and n >= 0 for n in lengths):
        raise ValueError("ALP requires finite nonnegative beta and lengths")
    k = len(correct)
    if k == 0 or len(lengths) != k:
        raise ValueError("Nonempty matched correct/lengths required")
    solve_rate = mean(float(ok) for ok in correct)
    scale = max(solve_rate, 1.0 / k)
    return [float(ok) - beta * length * scale for ok, length in zip(correct, lengths, strict=True)]


def detect_token_ngram_repetition_optimized_reversed(tokens, n: int = 4) -> int:
    """Ported verbatim in logic from third_party/Laser/verl/utils/reward_score/compute_unique_tokens.py."""
    length = len(tokens)
    if length <= n * 2:
        return length
    if length < 30:
        n = 2
    elif length < 100:
        n = 3
    else:
        n = min(4, n)
    repeat_threshold = 2 if length < 200 else 3
    ngram_positions = defaultdict(list)
    seq = tuple(int(t) for t in tokens)
    for i in range(length - n, -1, -1):
        ngram = seq[i:i + n]
        if len(set(ngram)) == 1 and len(ngram) > 2:
            continue
        ngram_positions[ngram].append(i)
        if len(ngram_positions[ngram]) >= repeat_threshold:
            positions = sorted(ngram_positions[ngram])
            for j in range(len(positions) - 1):
                if positions[j + 1] - positions[j] < length // 3:
                    return min(positions)
    if length >= n * 4:
        pattern_positions = {}
        for i in range(length - n * 2, -1, -1):
            pattern = seq[i:i + n * 2]
            if pattern in pattern_positions:
                return min(i, pattern_positions[pattern])
            pattern_positions[pattern] = i
    return length


def laser_de_rewards(
    correct, lengths, is_repeated_flags, target_lengths: dict[str, int], reward_scalar: float = 0.5,
):
    """Exact LASER-DE step reward (third_party/Laser length_penalty.py L485-L533)."""
    p_solved = mean(float(ok) for ok in correct)
    if p_solved >= (2.0 / 3.0):
        tgt = target_lengths["high"]
    elif p_solved >= (1.0 / 3.0):
        tgt = target_lengths["medium"]
    else:
        tgt = target_lengths["low"]
    rewards = []
    for ok, length, rep in zip(correct, lengths, is_repeated_flags, strict=True):
        if ok:
            rewards.append(1.0 + (reward_scalar if length <= tgt else 0.0))
        else:
            base = -0.5
            if length > tgt and not rep:
                base += reward_scalar
            rewards.append(base)
    return rewards


def dler_centered_rewards(correct, response_lengths, cutoff_tokens: int):
    """DLER-inspired reward (cutoff zeroing + prompt-mean centering, NO std)."""
    if cutoff_tokens <= 0:
        raise ValueError("DLER cutoff_tokens must be positive")
    shaped = [1.0 if (ok and length <= cutoff_tokens) else 0.0
              for ok, length in zip(correct, response_lengths, strict=True)]
    center = mean(shaped)
    return [r - center for r in shaped]


def masked_batch_whiten(rows: list[list[float]], masks: list[list[int]], eps: float = 1e-8) -> list[list[float]]:
    """NVlabs/DLER torch_functional.py L188-223: masked batch whitening with Bessel variance."""
    total = 0.0
    count = 0
    for r, m in zip(rows, masks, strict=True):
        for val, flag in zip(r, m, strict=True):
            if flag:
                total += val
                count += 1
    if count <= 1:
        return [[val if flag else 0.0 for val, flag in zip(r, m, strict=True)] for r, m in zip(rows, masks, strict=True)]
    mu = total / count
    var = 0.0
    for r, m in zip(rows, masks, strict=True):
        for val, flag in zip(r, m, strict=True):
            if flag:
                diff = val - mu
                var += diff * diff
    var /= (count - 1)
    inv_std = 1.0 / sqrt(var + eps)
    return [[(val - mu) * inv_std if flag else 0.0 for val, flag in zip(r, m, strict=True)]
            for r, m in zip(rows, masks, strict=True)]


def leash_rewards(correct, lengths, lam: float, target_length: float):
    """LEASH (arXiv:2512.21540 Alg. 1): r in {-1, +1}, clipped excess hinge."""
    if target_length <= 0 or lam < 0:
        raise ValueError("LEASH requires positive target_length and nonnegative lam")
    out = []
    for ok, length in zip(correct, lengths, strict=True):
        base = 1.0 if ok else -1.0
        delta = max(0.0, length / target_length - 1.0)
        out.append(max(-1.0, min(1.0, base - lam * delta)))
    return out


def laconic_rewards(correct, lengths, lam: float, budget: float, max_length: int,
                    penalty_cap: float = 0.4, cap_hit_penalty: float = 0.1):
    """LACONIC (arXiv:2602.14468 ray_trainer.py L649-714): capped excess hinge + cap_hit penalty."""
    if budget <= 0 or lam < 0 or max_length <= 0:
        raise ValueError("LACONIC requires positive budget/max_length and nonnegative lam")
    out = []
    for ok, length in zip(correct, lengths, strict=True):
        pen = lam * max(0.0, length / budget - 1.0)
        if penalty_cap > 0:
            pen = min(pen, penalty_cap)
        if length >= max_length:
            pen += cap_hit_penalty
        out.append(float(ok) - pen)
    return out


def sgrpo_ordinal_advantages(exit_corrects: list[bool]) -> list[float]:
    """S-GRPO (arXiv:2505.07686 Eq. 1): ordinal exponential decay over chronological exits, mean-only."""
    n_right = 0
    rewards = []
    for ok in exit_corrects:
        if ok:
            n_right += 1
            rewards.append(1.0 / (2.0 ** (n_right - 1)))
        else:
            rewards.append(0.0)
    return group_advantage(rewards, use_std=False)


def brpo_interpolated_advantage(final_correct: bool, earlier_budget_correct: bool, group_mean_correct: float,
                                alpha: float = 0.5) -> float:
    """AnytimeReasoner/BRPO (arXiv:2505.13438) interpolated baseline (V1 earlier budget, V2 group mean)."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    y = 1.0 if final_correct else 0.0
    v1 = 1.0 if earlier_budget_correct else 0.0
    baseline = alpha * v1 + (1.0 - alpha) * group_mean_correct
    return y - baseline


def cm_voc_v3_token_row(
    correct: bool,
    loo_mean_utility: float,
    thinking_start: int,
    thinking_len: int,
    response_len: int,
    anchor_len: int | None,
    probe_correct: bool | None,
    price: float,
    scale: float = 1.0,
) -> list[float]:
    """Exact unbiased stopping-action-consistent CM-VoC-RL v3 advantage for one rollout.

    Utility: U_i = y_i* - price * L_i, where L_i = thinking_len.
    - For t < thinking_start + anchor_len (or ALL t if anchor_len is None or thinking_len < anchor_len):
        A_{i,t} = (U_i - loo_mean_utility) / scale
      where loo_mean_utility = mean_{j != i} U_j (RLOO baseline, independent of rollout i given prompt x).
    - For ALL t >= thinking_start + anchor_len (INCLUDING </think> at t = thinking_start + anchor_len
      when thinking_len == anchor_len, thinking continuations, AND answer tokens after </think>!):
        A_{i,t} = (U_i - (y_hat(anchor_len) - price * anchor_len)) / scale
                = ((y_i* - y_hat(anchor_len)) - price * (L_i - anchor_len)) / scale.
    Because BOTH the action-selection decision (thinking_len >= anchor_len) AND the baseline value
    b_ell = y_hat(ell) - price * ell are strictly F_{t-1}-measurable for every t >= thinking_start + ell,
    E[grad log pi(a_t | F_{t-1}) * b_t | F_{t-1}] == 0 IDENTICALLY for every t, including </think>!
    """
    if not all(isfinite(x) for x in (loo_mean_utility, price, scale)) or price < 0 or scale <= 0:
        raise ValueError("Invalid finite stats, negative price, or nonpositive scale")
    if thinking_start < 0 or thinking_len < 0 or response_len < 0:
        raise ValueError("Negative index or length")
    y = 1.0 if correct else 0.0
    total_utility = y - price * thinking_len
    prefix_adv = (total_utility - loo_mean_utility) / scale
    # Inclusive >= matches probe_single_anchor so exact stop (</think>) shares baseline b_ell!
    probed = (
        anchor_len is not None
        and probe_correct is not None
        and 0 < anchor_len <= thinking_len
    )
    if probed:
        y_hat = 1.0 if probe_correct else 0.0
        tail_adv = ((y - y_hat) - price * (thinking_len - anchor_len)) / scale
        split = min(response_len, thinking_start + int(anchor_len))
    else:
        tail_adv = prefix_adv
        split = response_len
    return [prefix_adv if t < split else tail_adv for t in range(response_len)]


def cm_voc_v4_progressive_token_row(
    correct: bool,
    loo_mean_utility: float,
    thinking_start: int,
    thinking_len: int,
    response_len: int,
    anchor_probes: list[tuple[int, bool]] | tuple[tuple[int, bool], ...],
    price: float,
    scale: float = 1.0,
    expected_anchors: list[int] | tuple[int, ...] | None = None,
) -> list[float]:
    """Exact unbiased stopping-action-consistent progressive multi-anchor CM-VoC-RL v4 advantage.

    Given pre-fixed deterministic/independent anchors 0 < ell_1 < ell_2 < ... < ell_K:
    Only anchors with ell_r <= thinking_len were reached during thinking (an event strictly in F_{t-1}
    for every token index t >= thinking_start + ell_r, INCLUDING exact stop </think> at
    t = thinking_start + ell_r AND post-</think> answer tokens even when thinking_len < ell_{r+1} <= t - thinking_start).
    For each token t in [0, response_len):
      active(t) = { r : ell_r <= thinking_len and t >= thinking_start + ell_r }
      - If active(t) is empty: A_{i,t} = (U_i - loo_mean_utility) / scale
      - Else let r*(t) = max active(t) and ell* = ell_{r*(t)}:
        A_{i,t} = (U_i - (y_hat(ell*) - price * ell*)) / scale
                = ((y_i* - y_hat(ell*)) - price * (thinking_len - ell*)) / scale.
    """
    if not all(isfinite(x) for x in (loo_mean_utility, price, scale)) or price < 0 or scale <= 0:
        raise ValueError("Invalid finite stats, negative price, or nonpositive scale")
    if thinking_start < 0 or thinking_len < 0 or response_len < 0:
        raise ValueError("Negative index or length")

    y = 1.0 if correct else 0.0
    total_utility = y - price * thinking_len
    prefix_adv = (total_utility - loo_mean_utility) / scale

    by_ell: dict[int, bool] = {}
    for pair in (anchor_probes or ()):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Expected (anchor_len, probe_correct) pair, got {pair!r}")
        ell_raw, ok_raw = pair
        if type(ell_raw) is not int or type(ok_raw) is not bool:
            raise ValueError(
                f"Anchor probe requires strict (int, bool) types, got ({type(ell_raw).__name__}, {type(ok_raw).__name__})"
            )
        ell = ell_raw
        if ell <= 0:
            raise ValueError(f"Anchor length must be positive, got {ell}")
        if ell <= thinking_len:
            ok_val = ok_raw
            if ell in by_ell and by_ell[ell] != ok_val:
                raise ValueError(f"Conflicting probe outcomes for duplicate anchor {ell}")
            by_ell[ell] = ok_val

    if expected_anchors is not None:
        exp_clean: set[int] = set()
        for a_raw in expected_anchors:
            if type(a_raw) is not int:
                raise ValueError(f"Configured anchor must be strict int, got {a_raw!r}")
            if a_raw <= 0:
                raise ValueError(f"Configured anchor must be positive, got {a_raw}")
            exp_clean.add(a_raw)
        if not exp_clean:
            raise ValueError("expected_anchors must be nonempty when provided")
        expected_reached = sorted(a for a in exp_clean if a <= thinking_len)
        if sorted(by_ell.keys()) != expected_reached:
            raise ValueError(
                f"Missing or unexpected reached probe anchors for thinking_len={thinking_len}: "
                f"got {sorted(by_ell.keys())}, expected {expected_reached}"
            )

    if not by_ell:
        return [prefix_adv] * response_len

    ordered = sorted(by_ell.items())
    row = [prefix_adv] * response_len
    for idx_r, (ell, ok) in enumerate(ordered):
        start_t = min(response_len, thinking_start + ell)
        end_t = (
            min(response_len, thinking_start + ordered[idx_r + 1][0])
            if idx_r + 1 < len(ordered)
            else response_len
        )
        tail_adv = ((y - (1.0 if ok else 0.0)) - price * (thinking_len - ell)) / scale
        for t in range(start_t, end_t):
            row[t] = tail_adv
    return row


def _verify_exact_v4_multianchor_mdp_unbiasedness() -> None:
    """Exact 5-parameter enumeration proof for multi-anchor progressive filtration (CM-VoC-RL v4)."""
    def sig(x: float) -> float:
        return 1.0 / (1.0 + exp(-x))

    params = [0.35, -0.25, 0.60, -0.40, 0.80]
    price = 0.11
    t_start = 1

    def enumerate_all(th):
        p0, p1, pans1, p2, pbr2 = (sig(x) for x in th)
        trajs = []
        for y, py in ((True, 0.15), (False, 0.85)):
            tok_scores = [
                [0.0, -p0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
            trajs.append(((1 - p0) * py, 0, 3, y, tok_scores, [(1.0, ())]))
        for p_ag, sc_ag, q_ok in ((pans1, 1 - pans1, 0.75), (1 - pans1, -pans1, 0.20)):
            for y, py in ((True, q_ok), (False, 1 - q_ok)):
                tok_scores = [
                    [0.0, 1 - p0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, -p1, 0.0, 0.0],
                    [0.0, 0.0, 0.0, sc_ag, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0],
                ]
                probe_dist = [(0.35, ((1, True),)), (0.65, ((1, False),))]
                trajs.append((p0 * (1 - p1) * p_ag * py, 1, 5, y, tok_scores, probe_dist))
        joint_probes_12 = [
            (0.10, ((1, True), (2, True))),
            (0.25, ((1, True), (2, False))),
            (0.45, ((1, False), (2, True))),
            (0.20, ((1, False), (2, False))),
        ]
        for y, py in ((True, 0.55), (False, 0.45)):
            tok_scores = [
                [0.0, 1 - p0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1 - p1, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -p2, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ]
            trajs.append((p0 * p1 * (1 - p2) * py, 2, 5, y, tok_scores, joint_probes_12))
        for p_br, sc_br, q_ok in ((pbr2, 1 - pbr2, 0.92), (1 - pbr2, -pbr2, 0.12)):
            for y, py in ((True, q_ok), (False, 1 - q_ok)):
                tok_scores = [
                    [0.0, 1 - p0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1 - p1, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1 - p2, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, sc_br],
                ]
                trajs.append((p0 * p1 * p2 * p_br * py, 3, 6, y, tok_scores, joint_probes_12))
        return trajs

    def exp_u(th):
        return sum(prob * ((1.0 if y else 0.0) - price * L) for prob, L, _, y, _, _ in enumerate_all(th))

    eps = 1e-7
    true_grad = []
    for d_i in range(len(params)):
        hi, lo = list(params), list(params)
        hi[d_i] += eps
        lo[d_i] -= eps
        true_grad.append((exp_u(hi) - exp_u(lo)) / (2 * eps))
    eu = exp_u(params)
    est_grad = [0.0] * len(params)
    for prob, L, resp_len, y, tok_scores, probe_dist in enumerate_all(params):
        for p_pr, probes in probe_dist:
            adv = cm_voc_v4_progressive_token_row(
                correct=y, loo_mean_utility=eu, thinking_start=t_start,
                thinking_len=L, response_len=resp_len, anchor_probes=probes,
                price=price, scale=1.0,
            )
            for d_i in range(len(params)):
                est_grad[d_i] += prob * p_pr * sum(s_t * a_t for s_t, a_t in zip(tok_scores[d_i], adv, strict=True))
    for d_i, (eg, tg) in enumerate(zip(est_grad, true_grad, strict=True)):
        assert abs(eg - tg) < 1e-9, f"v4 unbiasedness failed on dim {d_i}: est={eg} vs true={tg}"


def _verify_exact_mdp_unbiasedness() -> None:
    """Exact enumeration proof on a finite branching-and-stopping MDP with a biased/noisy probe."""
    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + exp(-x))

    # State 0 (t=0): choose continue (logit w0) or stop (0).
    # If stop at t=0: L=0, y*=1 w.p. q0.
    # If continue at t=0 -> state 1 (t=1 == anchor): choose continue (logit w1) or stop (0).
    #   If stop at t=1 (L=1): y*=1 w.p. q1_stop.
    #   If continue at t=1 -> emits token x1 (logit w2: branch A vs B), then stops at L=2:
    #     branch A -> y*=1 w.p. q2_a; branch B -> y*=1 w.p. q2_b.
    # Forced-exit probe at anchor=1 is DELIBERATELY BIASED/NOISY (returns 1 w.p. p_probe != q1_stop!).
    w0, w1, w2 = 0.3, -0.2, 0.7
    q0, q1_stop, q2_a, q2_b = 0.2, 0.4, 0.85, 0.1
    p_probe = 0.05  # Heavily biased downward relative to true stop accuracy 0.4!
    price = 0.12
    anchor = 1

    def enumerate_trajs(theta0: float, theta1: float, theta2: float):
        p_c0 = sigmoid(theta0)
        p_c1 = sigmoid(theta1)
        p_a = sigmoid(theta2)
        # (prob, thinking_len, y*, score_w0, score_w1, score_w2)
        return [
            # Stop at t=0: </think>
            ((1 - p_c0) * q0, 0, True, -p_c0, 0.0, 0.0),
            ((1 - p_c0) * (1 - q0), 0, False, -p_c0, 0.0, 0.0),
            # Continue at t=0, stop at t=1 (== anchor!)
            (p_c0 * (1 - p_c1) * q1_stop, 1, True, 1 - p_c0, -p_c1, 0.0),
            (p_c0 * (1 - p_c1) * (1 - q1_stop), 1, False, 1 - p_c0, -p_c1, 0.0),
            # Continue at t=0, continue at t=1, branch A (L=2)
            (p_c0 * p_c1 * p_a * q2_a, 2, True, 1 - p_c0, 1 - p_c1, 1 - p_a),
            (p_c0 * p_c1 * p_a * (1 - q2_a), 2, False, 1 - p_c0, 1 - p_c1, 1 - p_a),
            # Continue at t=0, continue at t=1, branch B (L=2)
            (p_c0 * p_c1 * (1 - p_a) * q2_b, 2, True, 1 - p_c0, 1 - p_c1, -p_a),
            (p_c0 * p_c1 * (1 - p_a) * (1 - q2_b), 2, False, 1 - p_c0, 1 - p_c1, -p_a),
        ]

    def expected_utility(theta0: float, theta1: float, theta2: float) -> float:
        return sum(p * ((1.0 if y else 0.0) - price * L) for p, L, y, *_ in enumerate_trajs(theta0, theta1, theta2))

    eps = 1e-6
    true_grad = [
        (expected_utility(w0 + eps, w1, w2) - expected_utility(w0 - eps, w1, w2)) / (2 * eps),
        (expected_utility(w0, w1 + eps, w2) - expected_utility(w0, w1 - eps, w2)) / (2 * eps),
        (expected_utility(w0, w1, w2 + eps) - expected_utility(w0, w1, w2 - eps)) / (2 * eps),
    ]
    # Exact RLOO expectation over an independent peer rollout j has mean E[U].
    eu = expected_utility(w0, w1, w2)
    est_grad = [0.0, 0.0, 0.0]
    for prob, L, y, s0, s1, s2 in enumerate_trajs(w0, w1, w2):
        if L >= anchor:
            for probe_ok, probe_p in ((True, p_probe), (False, 1 - p_probe)):
                adv = cm_voc_v3_token_row(
                    correct=y, loo_mean_utility=eu, thinking_start=0,
                    thinking_len=L, response_len=max(L + 1, 3), anchor_len=anchor,
                    probe_correct=probe_ok, price=price, scale=1.0,
                )
                est_grad[0] += prob * probe_p * s0 * adv[0]
                est_grad[1] += prob * probe_p * s1 * adv[1]
                est_grad[2] += prob * probe_p * s2 * adv[2]
        else:
            adv = cm_voc_v3_token_row(
                correct=y, loo_mean_utility=eu, thinking_start=0,
                thinking_len=L, response_len=max(L + 1, 3), anchor_len=anchor,
                probe_correct=None, price=price, scale=1.0,
            )
            est_grad[0] += prob * s0 * adv[0]
    for idx, (e, t) in enumerate(zip(est_grad, true_grad, strict=True)):
        assert abs(e - t) < 1e-9, f"Unbiasedness failed on dim {idx}: est={e} vs true={t}"


def _self_test() -> None:
    _verify_exact_mdp_unbiasedness()
    _verify_exact_v4_multianchor_mdp_unbiasedness()

    # Exact single-anchor equivalence between v3 and v4 across boundary cases.
    for t_start in (0, 2):
        for t_len in (0, 255, 256, 700):
            for pr_ok in (True, False):
                v3_row = cm_voc_v3_token_row(True, 0.42, t_start, t_len, 800, 256, pr_ok, 1e-4, 1.5)
                v4_row = cm_voc_v4_progressive_token_row(
                    True, 0.42, t_start, t_len, 800, ((256, pr_ok),), 1e-4, 1.5
                )
                assert v3_row == v4_row, f"v3/v4 mismatch at t_start={t_start}, t_len={t_len}"
    # Multi-stage breakthrough (unsolved@256 -> solved@1024 -> rambled to 3200):
    # segment [256, 1024) gets positive credit, segment [1024, 3250) gets strictly negative penalty!
    ms_row = cm_voc_v4_progressive_token_row(
        True, 0.5, 0, 3200, 3250, ((256, False), (1024, True), (4096, True)), 1e-4, 1.0,
        expected_anchors=(256, 1024, 4096),
    )
    assert ms_row[256] > 0.6 and ms_row[1023] > 0.6 and ms_row[1024] < -0.2 and ms_row[3249] < -0.2
    # Missing reached anchor MUST raise ValueError instead of silently falling back to RLOO.
    try:
        cm_voc_v4_progressive_token_row(
            True, 0.0, 0, 64, 70, (), 0.0, 1.0, expected_anchors=(64, 128)
        )
        raise AssertionError("Expected ValueError on missing reached anchor 64")
    except ValueError:
        pass
    try:
        cm_voc_v4_progressive_token_row(
            True, 0.0, 0, 64, 70, [(64, False), (None, None)], 0.0, 1.0, expected_anchors=(64, 128)
        )
        raise AssertionError("Expected ValueError on (None, None) pair")
    except ValueError:
        pass

    # Exact Astra P0.1 counterexample: anchor=256, lambda=0.00025, probe=False, both correct.
    p = 0.00025
    stop = cm_voc_v3_token_row(True, 0.9, 0, 256, 258, 256, False, p)
    go = cm_voc_v3_token_row(True, 0.9, 0, 257, 258, 256, False, p)
    assert abs(0.25 * (go[256] - stop[256]) - (-0.25 * p)) < 1e-12

    # All-correct & all-wrong groups still have strictly negative tail when probed outcome matches y*.
    r_ok = cm_voc_v3_token_row(True, 1.0 - 2000 * p, 0, 2000, 2050, 512, True, p)
    assert abs(r_ok[512] - (-p * (2000 - 512))) < 1e-12
    r_bad = cm_voc_v3_token_row(False, -8192 * p, 0, 8192, 8192, 1024, False, p)
    assert abs(r_bad[1024] - (-p * (8192 - 1024))) < 1e-12

    # RLOO exactness
    assert leave_one_out_means([1.0, 2.0, 3.0]) == [2.5, 2.0, 1.5]
    # Reversed repetition detector catches tight loop
    loop = [10, 11, 12, 13] * 10
    assert detect_token_ngram_repetition_optimized_reversed(loop) < len(loop)
    assert detect_token_ngram_repetition_optimized_reversed(list(range(50))) == 50
    # S-GRPO vanishes on all-wrong
    assert sgrpo_ordinal_advantages([False] * 8) == [0.0] * 8
    # BRPO helper sanity
    assert abs(brpo_interpolated_advantage(True, True, 0.2, alpha=0.5) - 0.4) < 1e-12
    # DLER whitening
    w = masked_batch_whiten([[1.0, 3.0, 99.0], [5.0, 7.0, 99.0]], [[1, 1, 0], [1, 1, 0]])
    vals = [w[0][0], w[0][1], w[1][0], w[1][1]]
    assert abs(mean(vals)) < 1e-9 and abs(stdev(vals) - 1.0) < 1e-6 and w[0][2] == 0.0
    print("voc_advantage self-test + exact enumerable MDP unbiasedness proof OK")


if __name__ == "__main__":
    _self_test()
