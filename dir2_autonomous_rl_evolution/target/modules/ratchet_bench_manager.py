"""Append-only task roster and Pareto non-regression gate over historical slices."""
import math


def append_only(existing, proposed):
    roster = {case["id"]: case for case in existing}
    if len(roster) != len(existing):
        raise ValueError("Duplicate ratchet case IDs")
    for case in proposed:
        current = roster.setdefault(case["id"], case)
        if current != case:
            raise ValueError(f"Cannot replace previously admitted case {case['id']}")
    return list(roster.values())


def check_non_regression(prior_best, candidate, epsilon=0.015, *, active_slice=None, incumbent=None):
    if not candidate or not 0 <= epsilon < 1 or prior_best.keys() - candidate.keys():
        raise ValueError("Candidate needs a valid score for every historical slice")
    if not all(math.isfinite(value) and 0 <= value <= 1
               for value in [*prior_best.values(), *candidate.values()]):
        raise ValueError("Slice scores must be probabilities")
    failed = sorted(key for key, best in prior_best.items() if best - candidate[key] > epsilon + 1e-9)
    if active_slice is None:
        improved = not prior_best
    else:
        if incumbent is None or active_slice not in candidate or active_slice not in incumbent:
            raise ValueError("Active slice needs scores for both candidate and incumbent on the same roster")
        old = incumbent[active_slice]
        if not math.isfinite(old) or not 0 <= old <= 1:
            raise ValueError("Invalid incumbent active-slice score")
        improved = candidate[active_slice] > old + 1e-9
    accepted = not failed and improved
    best = dict(prior_best)
    if accepted:
        best.update({key: max(prior_best.get(key, value), value) for key, value in candidate.items()})
    return {"accepted": accepted, "failed_slices": failed, "best": best,
            "active_slice": active_slice, "active_improved": improved}
