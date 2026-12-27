"""Versioned engineering/parameter verdict acceptance, not a quality claim."""

import math

from .v4_config import ACCEPTANCE_VERSION, supported_acceptance


def _binomial_cdf(k, n, p):
    """Sum in log space so exact interval inversion avoids tail underflow."""
    if p == 0:
        return 1.0
    if p == 1:
        return float(k == n)
    log_p, log_q = math.log(p), math.log1p(-p)
    terms = [n * log_q]
    for j in range(k):
        terms.append(terms[-1] + math.log(n - j) - math.log(j + 1) + log_p - log_q)
    peak = max(terms)
    return min(1.0, math.exp(peak) * math.fsum(math.exp(t - peak) for t in terms))


def clopper_pearson(changed, n):
    """Two-sided equal-tail 95% Clopper-Pearson bounds (numerical inversion)."""
    if type(n) is not int or type(changed) is not int or not 0 <= changed <= n or n < 1:
        raise ValueError("invalid_binomial_counts")

    def invert(k, target):
        low, high = 0.0, 1.0
        for _ in range(64):
            mid = (low + high) / 2
            if _binomial_cdf(k, n, mid) > target:
                low = mid
            else:
                high = mid
        return (low + high) / 2

    lower = 0.0 if changed == 0 else invert(changed - 1, .975)
    upper = 1.0 if changed == n else invert(changed, .025)
    return [lower, upper]


def assess(main_baseline, main_candidate, all_baseline, all_candidate, *, acceptance_version=ACCEPTANCE_VERSION):
    """Assess one cell using unique main IDs, with all repeats (including AA).

    Inputs follow ``v4_report.agreement``: ID -> list of native responses.
    All-evidence maps must include the main IDs. Only main evidence determines
    flip counts/directions; any within-variant label instability rejects the cell.
    Callers restrict this allowance to v6 engineering/parameter comparisons.
    """
    from .v4_report import agreement, require

    require(supported_acceptance(acceptance_version), "unsupported_acceptance_policy")
    verdict = agreement(main_baseline, main_candidate)
    require(set(main_baseline) <= set(all_baseline), "response_id_mismatch")
    complete = agreement(all_baseline, all_candidate)
    verdict["unstable_ids"] = sorted(set(verdict["unstable_ids"]) | set(complete["unstable_ids"]))
    changed, n = verdict["changed_count"], verdict["n"]
    status = ("unstable" if verdict["unstable_ids"] else "changed" if changed * 100 > n
              else "within_tolerance" if changed else "unchanged")
    verdict.update(
        status="ok" if status in ("unchanged", "within_tolerance") else "not_ok",
        acceptance_version=acceptance_version,
        max_changed_fraction=.01,
        within_tolerance=status in ("unchanged", "within_tolerance"),
        changed_fraction_ci95={
            "method": "clopper_pearson", "confidence_level": .95,
            "bounds": clopper_pearson(changed, n), "descriptive_only": True,
        },
    )
    return verdict, status
