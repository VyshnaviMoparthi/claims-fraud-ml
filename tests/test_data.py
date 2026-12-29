"""Uses made-up rows, so tests run without the Kaggle file."""
import pandas as pd
import pytest

from claims_fraud.data import (
    AUDIT_COLUMNS,
    FEATURES,
    OTHER_EXCLUDED,
    TARGET,
    TIME_COLUMNS,
    clean,
    fraud_by_month,
    split_by_time,
    validate,
)

ROW = {
    "Month": "Jan", "WeekOfMonth": 1, "DayOfWeek": "Monday", "Make": "Honda", "AccidentArea": "Urban",
    "DayOfWeekClaimed": "Tuesday", "MonthClaimed": "Jan", "WeekOfMonthClaimed": 2, "Sex": "Female",
    "MaritalStatus": "Single", "Age": 30, "Fault": "Policy Holder", "PolicyType": "Sedan - Collision",
    "VehicleCategory": "Sedan", "VehiclePrice": "20000 to 29000", TARGET: 0, "PolicyNumber": 1, "RepNumber": 1,
    "Deductible": 400, "DriverRating": 1, "Days_Policy_Accident": "more than 30",
    "Days_Policy_Claim": "more than 30", "PastNumberOfClaims": "none", "AgeOfVehicle": "3 years",
    "AgeOfPolicyHolder": "26 to 30", "PoliceReportFiled": "No", "WitnessPresent": "No", "AgentType": "External",
    "NumberOfSuppliments": "none", "AddressChange_Claim": "no change", "NumberOfCars": "1 vehicle",
    "Year": 1994, "BasePolicy": "Collision",
}


def make(*changes):
    return pd.DataFrame([{**ROW, "PolicyNumber": i, **c} for i, c in enumerate(changes, start=1)])


def test_validate_accepts_good_data():
    validate(make({}, {}))


@pytest.mark.parametrize("bad, message", [
    (make({}).drop(columns="Fault"), "Missing columns"),
    (make({}).assign(SettlementAmount=5), "Unknown columns"),
    (make({TARGET: 2}), "must be 0 or 1"),
    (make({"PolicyNumber": 7}, {"PolicyNumber": 7}), "duplicates"),
    (make({"Month": "0"}), "month names"),
])
def test_validate_rejects_bad_data(bad, message):
    with pytest.raises(ValueError, match=message):
        validate(bad)


def test_clean_fixes_known_problems():
    raw = make({"Age": 0, "Make": "Accura"}, {"DayOfWeekClaimed": "0", "MonthClaimed": "0"}, {"Age": 45})
    out = clean(raw)
    assert len(out) == 2
    assert pd.isna(out.loc[0, "Age"]) and out.loc[1, "Age"] == 45
    assert out.loc[0, "Make"] == "Acura"
    assert raw.loc[0, "Age"] == 0  # the input isn't changed


def test_split_never_trains_on_the_future():
    df = clean(make({"Year": 1994}, {"Year": 1995, "Month": "Jun"}, {"Year": 1995, "Month": "Jul"},
                    {"Year": 1995, "Month": "Dec"}, {"Year": 1996}))
    train, val, test = split_by_time(df)
    assert [len(train), len(val), len(test)] == [2, 2, 1]
    assert train.accident_month.max() < val.accident_month.min()
    assert val.accident_month.max() < test.accident_month.min()


def test_leaky_and_sensitive_columns_are_not_features():
    assert not set(FEATURES) & set(TIME_COLUMNS + AUDIT_COLUMNS + OTHER_EXCLUDED + [TARGET])


def test_fraud_by_month():
    out = fraud_by_month(clean(make({TARGET: 1}, {}, {"Month": "Feb"})))
    assert out.fraud_rate.tolist() == [0.5, 0.0]
