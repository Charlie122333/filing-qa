"""Bootstrap intervals (by question or by filing) and McNemar's exact test."""
import numpy as np
from scipy.stats import binomtest


def _group_rows(groups):
    """For each distinct group label, the positions of its rows."""
    labels, inverse = np.unique(groups, return_inverse=True)
    return [np.flatnonzero(inverse == k) for k in range(len(labels))]


def bootstrap_ci(values, groups=None, n_boot=10_000, seed=0, level=0.95):
    """Mean of values with a bootstrap interval.

    groups=None resamples individual questions. Otherwise whole groups (filings) are
    resampled with all their questions, which allows for questions from the same filing
    succeeding or failing together. Returns (mean, low, high).
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if groups is None:
        draws = rng.integers(0, len(values), size=(n_boot, len(values)))   # (n_boot, n_questions)
        means = values[draws].mean(axis=1)                                 # (n_boot,)
    else:
        rows = _group_rows(groups)
        sums = np.array([values[r].sum() for r in rows])                   # (n_groups,)
        sizes = np.array([len(r) for r in rows])                           # (n_groups,)
        draws = rng.integers(0, len(rows), size=(n_boot, len(rows)))       # (n_boot, n_groups)
        means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)         # (n_boot,)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return values.mean(), low, high


def paired_diff_ci(correct_x, correct_y, groups=None, n_boot=10_000, seed=0, level=0.95):
    """Accuracy of y minus accuracy of x, with a bootstrap interval on the same questions."""
    diff = np.asarray(correct_y, dtype=float) - np.asarray(correct_x, dtype=float)
    return bootstrap_ci(diff, groups, n_boot, seed, level)


def mcnemar_exact(correct_x, correct_y):
    """McNemar's exact test on paired answers. Returns (lost, gained, p).

    lost: questions x got right and y got wrong. gained: the reverse.
    Only these discordant questions carry information about which condition is better.
    """
    x = np.asarray(correct_x, dtype=bool)
    y = np.asarray(correct_y, dtype=bool)
    lost, gained = int((x & ~y).sum()), int((~x & y).sum())
    p = binomtest(min(lost, gained), lost + gained, 0.5).pvalue if lost + gained else 1.0
    return lost, gained, p