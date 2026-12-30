"""Score a ranking the way adjusters would use it: check the riskiest claims first, stop when time runs out."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss

BUDGETS = (0.05, 0.10)


def frauds_found(y, scores, budget: float) -> float:
    """Frauds found by checking the top `budget` share of claims.

    A simple rule gives many claims the same score. When a tie sits on the cutoff, this returns what you'd
    find on average by picking among the tied claims at random, so row order can't change the result.
    """
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    k = math.ceil(len(y) * budget)
    cutoff = np.sort(scores)[::-1][k - 1]
    above, tied = scores > cutoff, scores == cutoff
    return float(y[above].sum() + (k - above.sum()) * y[tied].mean())


def evaluate(y, scores) -> dict[str, float]:
    y = np.asarray(y)
    out = {"average_precision": average_precision_score(y, scores)}
    for b in BUDGETS:
        found = frauds_found(y, scores, b)
        out[f"caught_at_{b:.0%}"] = found / y.sum()
        out[f"precision_at_{b:.0%}"] = found / math.ceil(len(y) * b)
    return out


def calibration(y, probabilities) -> dict[str, float]:
    """Do the scores mean what they say? Average score should be close to the real fraud rate."""
    return {
        "average_score": float(np.mean(probabilities)),
        "actual_fraud_rate": float(np.mean(y)),
        "brier": brier_score_loss(y, probabilities),
    }


def bootstrap_caught(y, scores, other=None, budget: float = 0.10, rounds: int = 2000, seed: int = 0):
    """95% range for the share of fraud caught, or for the gap over `other` if it's given."""
    y, scores = np.asarray(y), np.asarray(scores)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        value = frauds_found(y[i], scores[i], budget)
        if other is not None:
            value -= frauds_found(y[i], np.asarray(other)[i], budget)
        values.append(value / y[i].sum())
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
