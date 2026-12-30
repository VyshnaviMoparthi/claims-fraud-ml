"""Pick a review budget, check calibration, and compare groups. Doesn't use the 1996 test set.

Usage: python scripts/review_scores.py [data/raw/fraud_oracle.csv]   (run compare_models.py first)
"""
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from claims_fraud.baseline import build_logistic, fit, predict
from claims_fraud.boosted import build_xgboost, time_folds
from claims_fraud.data import TARGET, load, split_by_time
from claims_fraud.review import age_band, budget_table, calibration_table, flag_top, gap_range, group_table

REPORT = Path("reports/review.json")


def main():
    train, val, _ = split_by_time(load(sys.argv[1] if len(sys.argv) > 1 else "data/raw/fraud_oracle.csv"))
    params = json.loads(Path("reports/model_comparison.json").read_text())["models"]["xgboost_tuned"]["params"]
    report = {}
    for name, build in {"logistic": build_logistic, "xgboost": partial(build_xgboost, **params)}.items():
        scores = predict(fit(build(), train, TARGET), val)
        budget, calib = budget_table(val[TARGET], scores), calibration_table(val[TARGET], scores)

        # Validation alone has 19 frauds by women, so add the tuning folds: each is scored by a model that
        # only saw earlier months, and the top 10% is taken within each period.
        parts = []
        for past, future in [*time_folds(train), (train, val)]:
            p = predict(fit(build(), past, TARGET), future)
            parts.append(future.assign(flag=flag_top(p)))
        pooled = pd.concat(parts, ignore_index=True)
        y, flag, sex, age = pooled[TARGET], pooled.flag, pooled.Sex, age_band(pooled)
        by_sex, by_age = group_table(y, flag, sex), group_table(y, flag, age)
        young = np.where(age == "18-25", "18-25", "other")
        gaps = {
            "men_minus_women_wrongly_flagged": gap_range(y, flag, sex, "Male", "Female", 0),
            "men_minus_women_caught": gap_range(y, flag, sex, "Male", "Female", 1),
            "18-25_minus_others_wrongly_flagged": gap_range(y, flag, young, "18-25", "other", 0),
        }
        print(f"\n===== {name} =====")
        for title, table in [("Review budget (Jul - Dec 1995)", budget), ("Calibration (Jul - Dec 1995)", calib),
                             ("By sex (Jul 1994 - Dec 1995)", by_sex), ("By age (Jul 1994 - Dec 1995)", by_age)]:
            print(f"\n{title}\n{table.round(3).to_string()}")
        for k, (low, high) in gaps.items():
            print(f"{k}: {low:+.1%} to {high:+.1%}")
        report[name] = {"budget": budget.reset_index().to_dict("records"),
                        "calibration": calib.reset_index(names="band").to_dict("records"),
                        "by_sex": by_sex.to_dict("index"), "by_age": by_age.to_dict("index"), "gaps": gaps}
    REPORT.write_text(json.dumps(report, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
