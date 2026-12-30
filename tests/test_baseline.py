import numpy as np
import pandas as pd
import pytest

from claims_fraud.baseline import build_logistic, coefficients, fit, predict, simple_rule
from claims_fraud.data import TARGET, clean
from claims_fraud.evaluate import bootstrap_caught, calibration, evaluate, frauds_found

from .test_data import make


def test_frauds_found_counts_the_top_claims():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    scores = np.arange(10, 0, -1)
    assert frauds_found(y, scores, 0.10) == 1
    assert frauds_found(y, scores, 0.30) == 2


def test_ties_dont_depend_on_row_order():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    tied = np.zeros(10)
    # Checking half of ten identical claims finds half of the two frauds, on average.
    assert frauds_found(y, tied, 0.5) == frauds_found(y[::-1], tied, 0.5) == pytest.approx(1.0)


def test_evaluate_perfect_ranking():
    y = np.array([1] + [0] * 19)
    out = evaluate(y, y.astype(float))
    assert out["average_precision"] == 1
    assert out["caught_at_5%"] == 1
    assert out["precision_at_10%"] == 0.5


def test_bootstrap_gap_is_zero_against_itself():
    rng = np.random.default_rng(1)
    y, s = rng.integers(0, 2, 200), rng.random(200)
    assert bootstrap_caught(y, s, s, rounds=50) == (0, 0)


def test_simple_rule():
    df = make({}, {"Fault": "Third Party"}, {"BasePolicy": "Liability"})
    assert simple_rule(df).tolist() == [1, 0, 0]


def fake_claims(n=600, seed=0):
    rng = np.random.default_rng(seed)
    at_fault = rng.random(n) < 0.5
    fraud = rng.random(n) < np.where(at_fault, 0.25, 0.02)
    return clean(make(*[{"Fault": "Policy Holder" if a else "Third Party", TARGET: int(f)}
                        for a, f in zip(at_fault, fraud, strict=True)]))


def test_logistic_learns_the_signal_and_gives_sensible_scores():
    df = fake_claims()
    model = fit(build_logistic(), df, TARGET)
    p = predict(model, df)
    assert p[df.Fault == "Policy Holder"].min() > p[df.Fault == "Third Party"].max()
    assert calibration(df[TARGET], p)["average_score"] == pytest.approx(df[TARGET].mean(), abs=0.01)
    assert coefficients(model)["Fault_Policy Holder"] > 0


def test_class_weighting_inflates_scores():
    df = fake_claims()
    weighted = predict(fit(build_logistic("balanced"), df, TARGET), df)
    assert weighted.mean() > 2 * df[TARGET].mean()


def test_unseen_category_doesnt_crash():
    model = fit(build_logistic(), fake_claims(), TARGET)
    new = clean(make({"Make": "Tesla"}))
    assert 0 <= predict(model, new)[0] <= 1
    assert isinstance(new, pd.DataFrame)
