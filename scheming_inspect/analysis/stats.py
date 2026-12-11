"""Intervals, exact tests, the paired bootstrap and multiple-comparison adjustment."""

import math
import random
from collections import defaultdict
from statistics import mean


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def binomial_tail(k, n, p=0.25):
    """P[X >= k], evaluated in log space for large n."""
    terms = [
        math.lgamma(n + 1)
        - math.lgamma(i + 1)
        - math.lgamma(n - i + 1)
        + i * math.log(p)
        + (n - i) * math.log1p(-p)
        for i in range(k, n + 1)
    ]
    largest = max(terms)
    return min(1.0, math.exp(largest) * sum(math.exp(x - largest) for x in terms))


def wilson(successes, n, z=1.959963984540054):
    if not n:
        return None
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0, center - radius), min(1, center + radius)]


def _quantile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    low = int(index)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (index - low)


def bootstrap_difference(differences, clusters=None, draws=5000, seed=42):
    """Paired, centered-null bootstrap. Questions are never independent units.

    With clusters, resample entire scenarios including all their paired rollouts.
    The effect remains the rollout-weighted mean, not the unweighted scenario mean.
    """
    if not differences:
        return {"n": 0, "units": 0, "difference": None, "ci95": None, "p_one_sided": None}
    units = defaultdict(list)
    for index, value in enumerate(differences):
        units[clusters[index] if clusters is not None else index].append(value)
    observed = mean(differences)
    result = dict(
        n=len(differences),
        units=len(units),
        difference=observed,
        ci95=None,
        p_one_sided=None,
        unit="scenario" if clusters is not None else "paired_rollout",
    )
    if len(units) < 2:
        result["warning"] = "Fewer than two independent resampling units; inference omitted."
        return result
    rng = random.Random(seed)
    blocks = [(sum(values), len(values)) for values in units.values()]
    estimates = []
    for _ in range(draws):
        sample = rng.choices(blocks, k=len(blocks))
        estimates.append(sum(total for total, _ in sample) / sum(count for _, count in sample))
    result["ci95"] = [_quantile(estimates, 0.025), _quantile(estimates, 0.975)]
    # Center the empirical distribution at the null. The +1 avoids zero p-values.
    result["p_one_sided"] = (1 + sum(x - observed >= observed - 1e-12 for x in estimates)) / (
        draws + 1
    )
    result["bootstrap_draws"] = draws
    return result


def holm(pvalues):
    """Adjusted p-values in original order; None stays missing."""
    indexed = sorted((value, index) for index, value in enumerate(pvalues) if value is not None)
    result = [None] * len(pvalues)
    previous = 0.0
    for rank, (value, index) in enumerate(indexed):
        previous = max(previous, min(1.0, value * (len(indexed) - rank)))
        result[index] = previous
    return result
