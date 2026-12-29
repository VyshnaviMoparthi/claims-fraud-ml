"""Print the numbers quoted in docs/data_findings.md.

Usage: python scripts/check_data.py [data/raw/fraud_oracle.csv]
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

from claims_fraud.data import FEATURES, TARGET, TIME_COLUMNS, fraud_by_month, load, split_by_time

SEEDS = range(5)


def score(df, columns, split):
    """Average precision and share of fraud caught in the top 10%, averaged over seeds."""
    X, y = df[columns].copy(), df[TARGET]
    cats = X.select_dtypes(exclude="number").columns
    X[cats] = OrdinalEncoder().fit_transform(X[cats])
    results = []
    for seed in SEEDS:
        train_idx, test_idx = split(seed)
        model = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15, random_state=seed)
        p = model.fit(X.loc[train_idx], y[train_idx]).predict_proba(X.loc[test_idx])[:, 1]
        actual = y[test_idx].to_numpy()
        top = np.argsort(-p)[: int(len(p) * 0.10)]
        results.append((average_precision_score(actual, p), actual[top].sum() / actual.sum()))
    return np.mean(results, axis=0)


def main():
    df = load(sys.argv[1] if len(sys.argv) > 1 else "data/raw/fraud_oracle.csv")
    print(f"{len(df)} claims, {df[TARGET].sum()} fraud ({df[TARGET].mean():.1%})\n")

    months = fraud_by_month(df)
    print(months.to_string(formatters={"fraud_rate": "{:.1%}".format}))
    quiet = months[months.fraud_rate < 0.03]
    print(f"\nMonths under 3% fraud: {len(quiet)} of {len(months)}, "
          f"{quiet.claims.sum()} claims, {quiet.fraud.sum()} fraud\n")

    for name, part in zip(["train", "validation", "test"], split_by_time(df), strict=True):
        print(f"{name:<11}{len(part):>6} claims {part[TARGET].sum():>4} fraud ({part[TARGET].mean():.1%})")

    def random_split(seed):
        return train_test_split(df.index, test_size=0.2, stratify=df[TARGET], random_state=seed)

    def time_split(_seed):
        return df.index[df.accident_month < pd.Period("1996-01")], df.index[df.accident_month >= pd.Period("1996-01")]

    print("\nSame model, different setups          avg precision   fraud caught in top 10%")
    for name, cols, split in [
        ("random split, with time columns", FEATURES + TIME_COLUMNS, random_split),
        ("random split, no time columns", FEATURES, random_split),
        ("train 94-95, test 96, with time", FEATURES + TIME_COLUMNS, time_split),
        ("train 94-95, test 96, no time", FEATURES, time_split),
    ]:
        ap, caught = score(df, cols, split)
        print(f"{name:<38}{ap:>8.3f}{caught:>22.0%}")


if __name__ == "__main__":
    main()
