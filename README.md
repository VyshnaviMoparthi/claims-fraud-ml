# Claims Fraud ML

Ranks auto insurance claims by fraud risk, to answer one question: if adjusters can only check 5-10% of claims,
which ones should they check first?

**Status:** data and baseline are done. Next is XGBoost.

## Results so far

Checking the riskiest 10% of claims, on months the model hadn't seen (Jul - Dec 1995):

| | Share of fraud found |
|---|---|
| Random picks | 10% |
| Simple rule | 20% |
| Logistic regression | 31% (range 25-38%) |

These are validation numbers. The 1996 test set is saved for the end. Details in [docs/baseline.md](docs/baseline.md).

## A trap in the data

With a random split, a quick model catches 64% of fraud in its top 10% of claims. Tested on the following year, the
same setup catches 18%. Fraud labels in this data come in bursts, and the model was learning the calendar.
Details in [docs/data_findings.md](docs/data_findings.md).

## Run it

```bash
pip install -e ".[dev]"
# download fraud_oracle.csv from Kaggle ("Vehicle Insurance Claim Fraud Detection") into data/raw/
python scripts/check_data.py        # data problems and the time leak
python scripts/train_baseline.py    # baseline results
pytest
```

The tests use made-up rows, so they don't need the Kaggle file.
