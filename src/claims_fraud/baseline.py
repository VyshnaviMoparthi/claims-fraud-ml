"""The two things a fancier model has to beat: a one-line rule and a logistic regression."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, NUMERIC


def simple_rule(df: pd.DataFrame) -> np.ndarray:
    """1 if the policy holder was at fault and has more than liability cover, else 0."""
    return ((df["Fault"] == "Policy Holder") & (df["BasePolicy"] != "Liability")).to_numpy(dtype=float)


def build_logistic(class_weight: str | None = None) -> Pipeline:
    """No class weighting by default: it barely changes the ranking but makes the scores far too high."""
    prepare = ColumnTransformer([
        # Values seen fewer than 20 times (a Ferrari, say) share one column, as do values never seen in training.
        ("categories", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CATEGORICAL),
        ("numbers", StandardScaler(), NUMERIC),
    ])
    return Pipeline([("prepare", prepare), ("model", LogisticRegression(class_weight=class_weight, max_iter=5000))])


def fit(model: Pipeline, df: pd.DataFrame, target: str) -> Pipeline:
    return model.fit(df[FEATURES], df[target])


def predict(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(df[FEATURES])[:, 1]


def coefficients(model: Pipeline) -> pd.Series:
    names = [n.split("__", 1)[1] for n in model.named_steps["prepare"].get_feature_names_out()]
    return pd.Series(model.named_steps["model"].coef_[0], index=names).sort_values()
