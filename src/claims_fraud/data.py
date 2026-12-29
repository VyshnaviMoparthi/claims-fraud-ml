"""Load, check, clean and split the Kaggle vehicle claims data (fraud_oracle.csv)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET = "FraudFound_P"
MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}

# Fraud labels come in bursts: some months have almost none. A model given these columns learns
# which months had labels, not what fraud looks like. See docs/data_findings.md.
TIME_COLUMNS = ["PolicyNumber", "Year", "Month", "MonthClaimed"]

# Not used as inputs. Kept so we can check whether the model treats groups differently.
AUDIT_COLUMNS = ["Sex", "MaritalStatus", "Age", "AgeOfPolicyHolder"]

OTHER_EXCLUDED = [
    "RepNumber",            # an employee ID, not a fact about the claim
    "NumberOfSuppliments",  # supplements are usually added later, so may be unknown when a claim is filed
]

CATEGORICAL = [
    "DayOfWeek", "Make", "AccidentArea", "DayOfWeekClaimed", "Fault", "PolicyType", "VehicleCategory",
    "VehiclePrice", "Days_Policy_Accident", "Days_Policy_Claim", "PastNumberOfClaims", "AgeOfVehicle",
    "PoliceReportFiled", "WitnessPresent", "AgentType", "AddressChange_Claim", "NumberOfCars", "BasePolicy",
]
NUMERIC = ["WeekOfMonth", "WeekOfMonthClaimed", "Deductible", "DriverRating"]
FEATURES = CATEGORICAL + NUMERIC

ALL_COLUMNS = set(FEATURES + TIME_COLUMNS + AUDIT_COLUMNS + OTHER_EXCLUDED + [TARGET])

MAKE_TYPOS = {"Accura": "Acura", "Mecedes": "Mercedes", "Nisson": "Nissan", "Porche": "Porsche"}


def validate(df: pd.DataFrame) -> None:
    """Stop early if the file isn't what we expect."""
    missing = ALL_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}. Expected Kaggle's fraud_oracle.csv.")
    unknown = set(df.columns) - ALL_COLUMNS
    if unknown:
        raise ValueError(f"Unknown columns: {sorted(unknown)}. Decide whether each is a feature first.")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"{TARGET} must be 0 or 1.")
    if df["PolicyNumber"].duplicated().any():
        raise ValueError("PolicyNumber has duplicates.")
    if not df["Month"].isin(list(MONTHS)).all():
        raise ValueError("Month has values that aren't month names.")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix known problems. Returns a new frame with an added `accident_month` (e.g. 1995-07)."""
    df = df.copy()
    # One row has "0" for both claim-date fields, meaning the date was never filled in.
    df = df[(df["DayOfWeekClaimed"] != "0") & (df["MonthClaimed"] != "0")].copy()
    # Age 0 is a missing value, not a newborn.
    df["Age"] = df["Age"].astype("float64").mask(df["Age"] == 0)
    df["Make"] = df["Make"].replace(MAKE_TYPOS)
    df["accident_month"] = pd.PeriodIndex(
        [f"{y}-{MONTHS[m]:02d}" for y, m in zip(df["Year"], df["Month"], strict=True)], freq="M")
    return df.reset_index(drop=True)


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate(df)
    return clean(df)


def split_by_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train on the past, test on the future, the way the model would really be used.

    train: Jan 1994 - Jun 1995, validation: Jul - Dec 1995, test: all of 1996.
    """
    month = df["accident_month"]
    train = df[month <= pd.Period("1995-06")]
    val = df[(month >= pd.Period("1995-07")) & (month <= pd.Period("1995-12"))]
    test = df[month >= pd.Period("1996-01")]
    return train, val, test


def fraud_by_month(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby("accident_month")[TARGET].agg(claims="size", fraud="sum")
    out["fraud_rate"] = out["fraud"] / out["claims"]
    return out
