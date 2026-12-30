"""Train on Jan 1994 - Jun 1995, score on Jul - Dec 1995. The 1996 test set is not touched.

Usage: python scripts/train_baseline.py [data/raw/fraud_oracle.csv]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from claims_fraud.baseline import build_logistic, coefficients, fit, predict, simple_rule
from claims_fraud.data import TARGET, load, split_by_time
from claims_fraud.evaluate import bootstrap_caught, calibration, evaluate

REPORT = Path("reports/baseline.json")


def main():
    train, val, _ = split_by_time(load(sys.argv[1] if len(sys.argv) > 1 else "data/raw/fraud_oracle.csv"))
    y = val[TARGET].to_numpy()

    plain = fit(build_logistic(), train, TARGET)
    weighted = fit(build_logistic("balanced"), train, TARGET)
    scores = {
        "random": np.zeros(len(val)),
        "simple_rule": simple_rule(val),
        "logistic": predict(plain, val),
        "logistic_balanced": predict(weighted, val),
    }

    # Jul and Aug 1995 have 1 fraud in 739 claims, so also score the months with normal labels.
    normal = (val.accident_month >= pd.Period("1995-09")).to_numpy()
    report = {
        "validation": {"claims": len(val), "frauds": int(y.sum())},
        "results": {n: evaluate(y, s) for n, s in scores.items()},
        "results_sep_to_dec": {n: evaluate(y[normal], s[normal]) for n, s in scores.items()},
        "caught_at_10%_range": {
            "simple_rule": bootstrap_caught(y, scores["simple_rule"]),
            "logistic": bootstrap_caught(y, scores["logistic"]),
            "logistic_minus_rule": bootstrap_caught(y, scores["logistic"], scores["simple_rule"]),
        },
        "calibration": {n: calibration(y, scores[n]) for n in ("logistic", "logistic_balanced")},
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, default=float) + "\n")

    for title in ("results", "results_sep_to_dec"):
        print(f"\n{title}\n{pd.DataFrame(report[title]).T.round(3).to_string()}")
    print("\n95% ranges, share of fraud caught in top 10%")
    for name, (low, high) in report["caught_at_10%_range"].items():
        print(f"  {name:<22}{low:.0%} to {high:.0%}")
    print(f"\ncalibration\n{pd.DataFrame(report['calibration']).T.round(4).to_string()}")
    c = coefficients(plain)
    print(f"\nlowers the score most\n{c.head(6).round(2).to_string()}")
    print(f"\nraises the score most\n{c.tail(6)[::-1].round(2).to_string()}")


if __name__ == "__main__":
    main()
