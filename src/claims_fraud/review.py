"""Checks to run before anyone acts on the scores: how many claims to review, whether a score means what it
says, and who gets flagged by mistake."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .evaluate import frauds_found

SCORE_BANDS = [0, 0.03, 0.10, 0.15, 0.20, 1.0]
AGE_BANDS = {"18-25": (18, 25), "26-35": (26, 35), "36-50": (36, 50), "51-65": (51, 65), "over 65": (66, 200)}


def budget_table(y, scores, budgets=(0.05, 0.10, 0.15, 0.20, 0.30)) -> pd.DataFrame:
    """What each extra slice of reviews buys. `extra_hit_rate` is for the added claims only."""
    y, rows, last_k, last_found = np.asarray(y), [], 0, 0.0
    for b in budgets:
        k, found = math.ceil(len(y) * b), frauds_found(y, scores, b)
        rows.append({"budget": b, "reviews": k, "frauds_found": found, "caught": found / y.sum(),
                     "hit_rate": found / k, "extra_hit_rate": (found - last_found) / (k - last_k),
                     "cutoff": float(np.sort(scores)[::-1][k - 1])})
        last_k, last_found = k, found
    return pd.DataFrame(rows).set_index("budget")


def calibration_table(y, scores) -> pd.DataFrame:
    """Per score band, the average score next to the real fraud rate."""
    df = pd.DataFrame({"score": np.asarray(scores), "fraud": np.asarray(y)})
    band = pd.cut(df.score, SCORE_BANDS, include_lowest=True).astype(str)
    return df.groupby(band).agg(claims=("fraud", "size"), frauds=("fraud", "sum"),
                                average_score=("score", "mean"), actual_rate=("fraud", "mean"))


def flag_top(scores, budget: float = 0.10) -> np.ndarray:
    scores = np.asarray(scores)
    return scores >= np.sort(scores)[::-1][math.ceil(len(scores) * budget) - 1]


def age_band(df: pd.DataFrame) -> pd.Series:
    """Age is missing for every "16 to 17" row, so those form their own group."""
    out = pd.Series("16-17", index=df.index)
    for name, (low, high) in AGE_BANDS.items():
        out[df["Age"].between(low, high)] = name
    return out


def group_table(y, flagged, group) -> pd.DataFrame:
    """`wrongly_flagged`: share of honest claims sent to review. `caught`: share of frauds sent to review."""
    df = pd.DataFrame({"y": np.asarray(y), "flag": np.asarray(flagged, dtype=float), "g": np.asarray(group)})
    rows = {}
    for name, part in df.groupby("g"):
        rows[name] = {"claims": len(part), "frauds": int(part.y.sum()), "fraud_rate": part.y.mean(),
                      "flagged": part.flag.mean(), "wrongly_flagged": part.flag[part.y == 0].mean(),
                      "caught": part.flag[part.y == 1].mean()}
    return pd.DataFrame(rows).T


def gap_range(y, flagged, group, a: str, b: str, label: int, rounds: int = 2000, seed: int = 0):
    """95% range for flag rate of `a` minus `b`, among honest claims (label 0) or frauds (label 1)."""
    y, flagged, group = np.asarray(y), np.asarray(flagged, dtype=float), np.asarray(group)
    rng = np.random.default_rng(seed)
    first, second = (flagged[(y == label) & (group == g)] for g in (a, b))
    gaps = [rng.choice(first, len(first)).mean() - rng.choice(second, len(second)).mean() for _ in range(rounds)]
    return tuple(float(v) for v in np.percentile(gaps, [2.5, 97.5]))
