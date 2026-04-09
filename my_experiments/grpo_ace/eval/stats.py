"""
Statistical testing utilities for IFC evaluation.

Provides bootstrap confidence intervals, paired significance tests,
and formatting helpers for paper-ready output.
"""

from __future__ import annotations

import random
from statistics import mean, stdev
from typing import Sequence


def bootstrap_ci(
    values: Sequence[float],
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute bootstrap confidence interval.

    Returns:
        (mean, ci_low, ci_high) at the (1 - alpha) level.
    """
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    if n == 1:
        v = values[0]
        return v, v, v

    rng = random.Random(seed)
    boot_means = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(values) for _ in range(n)]
        boot_means.append(mean(sample))

    boot_means.sort()
    lo_idx = int(n_bootstrap * (alpha / 2))
    hi_idx = int(n_bootstrap * (1 - alpha / 2)) - 1
    lo_idx = max(0, min(lo_idx, n_bootstrap - 1))
    hi_idx = max(0, min(hi_idx, n_bootstrap - 1))

    return mean(values), boot_means[lo_idx], boot_means[hi_idx]


def paired_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> tuple[float, float, str]:
    """Paired significance test between two methods on matching scenarios.

    Uses Wilcoxon signed-rank test (non-parametric, suitable for small N).
    Falls back to paired t-test if scipy is unavailable.

    Args:
        scores_a: Per-scenario scores for method A.
        scores_b: Per-scenario scores for method B (same order).

    Returns:
        (statistic, p_value, test_name)
    """
    assert len(scores_a) == len(scores_b), "Score lists must have equal length"
    n = len(scores_a)
    if n < 3:
        return 0.0, 1.0, "insufficient_data"

    try:
        from scipy import stats as sp_stats

        # Wilcoxon signed-rank (non-parametric, good for n < 30)
        diffs = [a - b for a, b in zip(scores_a, scores_b)]
        # Filter zero differences (Wilcoxon requirement)
        nonzero_diffs = [d for d in diffs if abs(d) > 1e-12]
        if len(nonzero_diffs) < 3:
            return 0.0, 1.0, "all_tied"
        stat, p = sp_stats.wilcoxon(nonzero_diffs)
        return float(stat), float(p), "wilcoxon"
    except ImportError:
        pass

    # Fallback: manual paired t-test
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    d_bar = mean(diffs)
    if n < 2:
        return 0.0, 1.0, "insufficient_data"
    d_std = stdev(diffs)
    if d_std < 1e-12:
        return 0.0, 0.0 if abs(d_bar) > 1e-12 else 1.0, "paired_t_degenerate"
    t_stat = d_bar / (d_std / (n ** 0.5))

    # Two-tailed p-value approximation (normal for large n)
    try:
        from scipy import stats as sp_stats
        p = 2 * sp_stats.t.sf(abs(t_stat), df=n - 1)
    except ImportError:
        # Rough normal approximation for p-value
        import math
        z = abs(t_stat)
        p = 2 * (1 - 0.5 * (1 + math.erf(z / math.sqrt(2))))

    return float(t_stat), float(p), "paired_t"


def format_with_ci(m: float, lo: float, hi: float, fmt: str = ".2f") -> str:
    """Format mean with confidence interval for paper tables.

    Example: "0.86 [0.79, 0.93]"
    """
    return f"{m:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"


def format_with_pm(m: float, lo: float, hi: float, fmt: str = ".2f") -> str:
    """Format as mean +/- half-width.

    Example: "0.86 +/- 0.07"
    """
    hw = (hi - lo) / 2
    return f"{m:{fmt}} +/- {hw:{fmt}}"


def significance_stars(p: float) -> str:
    """Convert p-value to significance stars for tables."""
    if p <= 0.001:
        return "***"
    if p <= 0.01:
        return "**"
    if p <= 0.05:
        return "*"
    return "n.s."


def compute_scenario_level_stats(
    details: list[dict],
    metric_key: str = "reward",
) -> dict:
    """Aggregate per-scenario stats from group_size > 1 evaluation details.

    Groups detail records by scenario_id, computes per-scenario mean,
    then computes bootstrap CI over the scenario-level means.

    Returns dict with keys: mean, ci_low, ci_high, n_scenarios, per_scenario.
    """
    from collections import defaultdict

    by_scenario: dict[str, list[float]] = defaultdict(list)
    for d in details:
        sid = d.get("scenario_id", d.get("id", "unknown"))
        by_scenario[sid].append(d[metric_key])

    scenario_means = {sid: mean(vals) for sid, vals in by_scenario.items()}
    values = list(scenario_means.values())

    m, lo, hi = bootstrap_ci(values)
    return {
        "mean": m,
        "ci_low": lo,
        "ci_high": hi,
        "n_scenarios": len(values),
        "per_scenario": scenario_means,
    }
