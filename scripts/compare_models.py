"""Tune logistic regression and XGBoost on Jan 1994 - Jun 1995, then score each once on Jul - Dec 1995.

Rule, set before looking at validation: switch to XGBoost only if the 95% range of its lead over the default
logistic regression (fraud caught in the top 10%) is entirely above zero. Otherwise keep the simpler model.

Usage: python scripts/compare_models.py [data/raw/fraud_oracle.csv]
See every run with: mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import json
import sys
from functools import partial
from pathlib import Path

import mlflow
import pandas as pd

from claims_fraud.baseline import build_logistic, fit, predict
from claims_fraud.boosted import build_xgboost, cv_score, sample_params
from claims_fraud.data import TARGET, load, split_by_time
from claims_fraud.evaluate import bootstrap_caught, calibration, evaluate

REPORT = Path("reports/model_comparison.json")
N_TRIALS = 40


def build_logistic_c(C):
    return build_logistic().set_params(model__C=C)


def search(name, build, candidates, train):
    """Score every candidate on the training folds and log each one. Returns (best score, best params, all)."""
    results = []
    for params in candidates:
        with mlflow.start_run(run_name=f"{name}-search"):
            score = cv_score(partial(build, **params), train)
            mlflow.set_tags({"stage": "search", "model": name})
            mlflow.log_params(params)
            mlflow.log_metric("cv_average_precision", score)
        results.append((score, params))
    best = max(results, key=lambda r: r[0])
    return *best, [r[0] for r in results]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/fraud_oracle.csv"
    train, val, _ = split_by_time(load(path))
    y = val[TARGET].to_numpy()
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("claims-fraud")

    log_cv, log_params, _ = search(
        "logistic", build_logistic_c, [{"C": c} for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)], train)
    xgb_cv, xgb_params, xgb_all = search("xgboost", build_xgboost, sample_params(N_TRIALS), train)

    finalists = {
        "logistic_default": (build_logistic, {}, cv_score(build_logistic, train)),
        "logistic_tuned": (build_logistic_c, log_params, log_cv),
        "xgboost_tuned": (build_xgboost, xgb_params, xgb_cv),
    }
    normal = (val.accident_month >= pd.Period("1995-09")).to_numpy()
    scores, report = {}, {"rule": __doc__.split("\n\n")[1].replace("\n", " "), "models": {}}
    for name, (build, params, cv) in finalists.items():
        with mlflow.start_run(run_name=name):
            scores[name] = predict(fit(build(**params), train, TARGET), val)
            metrics = {**evaluate(y, scores[name]), **calibration(y, scores[name])}
            mlflow.set_tags({"stage": "validation", "model": name})
            mlflow.log_params(params)
            mlflow.log_metric("cv_average_precision", cv)
            mlflow.log_metrics({f"val_{k.replace('%', 'pct')}": v for k, v in metrics.items()})
        report["models"][name] = {
            "params": params, "cv_average_precision": cv, "validation": metrics,
            "sep_to_dec": evaluate(y[normal], scores[name][normal]),
            "caught_at_10%_range": bootstrap_caught(y, scores[name]),
        }
    report["xgboost_search_cv"] = {"trials": N_TRIALS, "median": float(pd.Series(xgb_all).median()), "best": xgb_cv}
    gap = bootstrap_caught(y, scores["xgboost_tuned"], scores["logistic_default"])
    report["xgboost_minus_logistic_range"] = gap
    report["chosen"] = "xgboost_tuned" if gap[0] > 0 else "logistic_default"
    REPORT.write_text(json.dumps(report, indent=2, default=float) + "\n")

    table = pd.DataFrame({n: {"cv_ap": m["cv_average_precision"], **m["validation"]}
                          for n, m in report["models"].items()}).T
    print(table.round(3).to_string())
    print("\nSep - Dec only\n", pd.DataFrame({n: m["sep_to_dec"] for n, m in report["models"].items()}).T.round(3).to_string())
    for n, m in report["models"].items():
        print(n, m["params"], "range {:.0%} to {:.0%}".format(*m["caught_at_10%_range"]))
    print("search", report["xgboost_search_cv"])
    print("XGBoost lead over logistic at 10%: {:.1%} to {:.1%}".format(*gap))
    print("Chosen:", report["chosen"])


if __name__ == "__main__":
    main()
