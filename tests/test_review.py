import numpy as np
import pandas as pd
import pytest

from claims_fraud.data import clean
from claims_fraud.review import age_band, budget_table, calibration_table, flag_top, gap_range, group_table

from .test_data import make


def test_budget_table_counts_each_extra_slice():
    y = np.array([1, 0, 1, 0] + [0] * 16)
    table = budget_table(y, np.arange(20, 0, -1), budgets=(0.1, 0.2))
    assert table.frauds_found.tolist() == [1, 2]
    assert table.extra_hit_rate.tolist() == [0.5, 0.5]
    assert table.cutoff.tolist() == [19, 17]


def test_calibration_table_covers_every_claim():
    table = calibration_table([0, 0, 1, 1], [0.0, 0.05, 0.12, 0.5])
    assert table.claims.sum() == 4 and table.frauds.sum() == 2


def test_flag_top():
    assert flag_top([0.1, 0.9, 0.3, 0.2], 0.25).tolist() == [False, True, False, False]


def test_age_band_puts_missing_age_with_16_to_17():
    df = clean(make({"Age": 0}, {"Age": 25}, {"Age": 26}, {"Age": 80}))
    assert age_band(df).tolist() == ["16-17", "18-25", "26-35", "over 65"]


def test_group_table_separates_wrong_flags_from_caught_fraud():
    out = group_table([0, 0, 1, 0, 1], [1, 0, 1, 0, 0], ["a", "a", "a", "b", "b"])
    assert out.loc["a", "wrongly_flagged"] == 0.5 and out.loc["a", "caught"] == 1
    assert out.loc["b", "wrongly_flagged"] == 0 and out.loc["b", "caught"] == 0


def test_gap_range_sign():
    group = np.array(["a"] * 100 + ["b"] * 100)
    flagged = np.array([1] * 60 + [0] * 40 + [1] * 10 + [0] * 90)
    low, high = gap_range(np.zeros(200), flagged, group, "a", "b", label=0, rounds=200)
    assert low > 0 and low < 0.5 < high
    assert pd.notna(high) and high == pytest.approx(0.6, abs=0.08)
