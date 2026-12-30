import pytest

from claims_fraud.baseline import build_logistic, fit, predict
from claims_fraud.boosted import SEARCH_SPACE, build_xgboost, cv_score, sample_params, time_folds
from claims_fraud.data import MONTHS, TARGET, clean

from .test_data import make


def claims_over_time():
    """10 claims a month, Jan 1994 - Jun 1995. At-fault claims are fraud."""
    rows = []
    for year, months in ((1994, list(MONTHS)), (1995, list(MONTHS)[:6])):
        for month in months:
            for i in range(10):
                fraud = i < 3
                rows.append({"Year": year, "Month": month, TARGET: int(fraud),
                             "Fault": "Policy Holder" if fraud else "Third Party"})
    return clean(make(*rows))


def test_folds_always_train_on_the_past():
    folds = list(time_folds(claims_over_time()))
    assert len(folds) == 4
    for past, future in folds:
        assert past.accident_month.max() < future.accident_month.min()


def test_sample_params_is_repeatable_and_in_range():
    a = sample_params(5)
    assert a == sample_params(5)
    assert all(p[k] in SEARCH_SPACE[k] for p in a for k in p)


def test_cv_score_finds_an_easy_signal():
    assert cv_score(build_logistic, claims_over_time()) == pytest.approx(1.0)


def test_xgboost_learns():
    df = claims_over_time()
    p = predict(fit(build_xgboost(n_estimators=20, max_depth=2), df, TARGET), df)
    assert p[df[TARGET] == 1].min() > p[df[TARGET] == 0].max()
