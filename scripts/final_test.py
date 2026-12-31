"""Score the finished models on 1996. Run once, and report whatever comes out.

Written and committed before the first run:
  - Both models train on 1994-95 with the settings already chosen. Nothing is tuned on 1996.
  - The number that decides is fraud caught in the top 10% of all 1996 claims.
  - XGBoost replaces logistic regression only if the 95% range of its lead is entirely above zero.
  - Also reported, but not used to decide: the simple rule, 5% and 15% budgets, the year without its
    near-empty months (under 3% fraud), calibration, and wrong flags by sex and age.

One caveat: 1996 was looked at once before, in docs/data_findings.md, to show the time leak.

Usage: python scripts/final_test.py [data/raw/fraud_oracle.csv]
"""
import json
import sys
from functools import partial
from pathlib import Path

import pandas as pd

from claims_fraud.baseline import build_logistic, fit, predict, simple_rule
from claims_fraud.boosted import build_xgboost
from claims_fraud.data import TARGET, fraud_by_month, load, split_by_time
from claims_fraud.evaluate import bootstrap_caught, calibration, evaluate, frauds_found
from claims_fraud.review import age_band, calibration_table, flag_top, group_table

REPORT = Path("reports/final_test.json")


def main():
    train, val, test = split_by_time(load(sys.argv[1] if len(sys.argv) > 1 else "data/raw/fraud_oracle.csv"))
    past = pd.concat([train, val], ignore_index=True)
    y = test[TARGET].to_numpy()
    params = json.loads(Path("reports/model_comparison.json").read_text())["models"]["xgboost_tuned"]["params"]

    scores = {"simple_rule": simple_rule(test)}
    for name, build in {"logistic": build_logistic, "xgboost": partial(build_xgboost, **params)}.items():
        scores[name] = predict(fit(build(), past, TARGET), test)

    months = fraud_by_month(test)
    normal = test.accident_month.isin(months[months.fraud_rate >= 0.03].index).to_numpy()
    gap = bootstrap_caught(y, scores["xgboost"], scores["logistic"])
    report = {
        "test": {"claims": len(test), "frauds": int(y.sum()),
                 "normal_months_claims": int(normal.sum()), "normal_months_frauds": int(y[normal].sum())},
        "models": {},
        "xgboost_minus_logistic_range": gap,
        "chosen": "xgboost" if gap[0] > 0 else "logistic",
    }
    for name, s in scores.items():
        m = {"all_1996": evaluate(y, s), "normal_months": evaluate(y[normal], s[normal]),
             "found_at_10%": frauds_found(y, s, 0.10), "caught_at_15%": frauds_found(y, s, 0.15) / y.sum(),
             "caught_at_10%_range": bootstrap_caught(y, s)}
        if name != "simple_rule":
            flag = flag_top(s)
            m["calibration"] = calibration(y, s)
            m["calibration_normal_months"] = calibration(y[normal], s[normal])
            m["bands"] = calibration_table(y, s).reset_index(names="band").to_dict("records")
            m["by_sex"] = group_table(y, flag, test.Sex).to_dict("index")
            m["by_age"] = group_table(y, flag, age_band(test)).to_dict("index")
        report["models"][name] = m
    REPORT.write_text(json.dumps(report, indent=2, default=float) + "\n")

    print(report["test"])
    for name, m in report["models"].items():
        print(f"\n== {name}: found {m['found_at_10%']:.1f} at 10%, range "
              "{:.0%} to {:.0%}".format(*m["caught_at_10%_range"]), f"| 15%: {m['caught_at_15%']:.1%}")
        print(pd.DataFrame({k: m[k] for k in ("all_1996", "normal_months")}).round(3).to_string())
        if "calibration" in m:
            print(m["calibration"], "\nnormal", m["calibration_normal_months"])
            for key in ("bands", "by_sex", "by_age"):
                print(pd.DataFrame(m[key]).round(3).to_string())
    print("\nXGBoost lead at 10%: {:+.1%} to {:+.1%} -> chosen: {}".format(*gap, report["chosen"]))


if __name__ == "__main__":
    main()
