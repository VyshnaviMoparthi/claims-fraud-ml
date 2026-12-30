"""XGBoost, plus a search that only ever uses training data, always testing on later months."""
from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from .baseline import build_logistic, fit, predict
from .data import TARGET

# Each fold trains on everything before these months, then scores them.
FOLDS = [("1994-07", "1994-09"), ("1994-10", "1994-12"), ("1995-01", "1995-03"), ("1995-04", "1995-06")]

SEARCH_SPACE = {
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.02, 0.05, 0.1],
    "n_estimators": [100, 200, 400, 800],
    "min_child_weight": [1, 5, 10, 20],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.4, 0.7, 1.0],
    "reg_lambda": [1, 5, 20],
}


def build_xgboost(**params) -> Pipeline:
    """Same data preparation as the logistic regression, so only the model differs."""
    from xgboost import XGBClassifier

    model = XGBClassifier(objective="binary:logistic", random_state=0, n_jobs=4, **params)
    return Pipeline([("prepare", build_logistic().named_steps["prepare"]), ("model", model)])


def sample_params(n: int, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [{k: rng.choice(v).item() for k, v in SEARCH_SPACE.items()} for _ in range(n)]


def time_folds(train: pd.DataFrame) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    month = train["accident_month"]
    for start, end in FOLDS:
        yield train[month < pd.Period(start)], train[(month >= pd.Period(start)) & (month <= pd.Period(end))]


def cv_score(build: Callable[[], Pipeline], train: pd.DataFrame) -> float:
    """Average precision over the folds, weighted by frauds so near-empty quarters don't decide it."""
    scores, frauds = [], []
    for past, future in time_folds(train):
        scores.append(average_precision_score(future[TARGET], predict(fit(build(), past, TARGET), future)))
        frauds.append(future[TARGET].sum())
    return float(np.average(scores, weights=frauds))
