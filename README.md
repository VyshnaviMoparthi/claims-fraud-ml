# Claims Fraud ML

Ranks auto insurance claims by fraud risk, to answer one question: if adjusters can only check 5-10% of claims,
which ones should they check first?

**Status:** data, baseline and XGBoost comparison are done. Next is choosing a cutoff and checking fairness.

## Results so far

Checking the riskiest 10% of claims, on months the model hadn't seen (Jul - Dec 1995):

| | Share of fraud found |
|---|---|
| Random picks | 10% |
| Simple rule | 20% |
| Logistic regression | 31% (range 25-38%) |
| XGBoost | 35% (range 28-41%) |

XGBoost's lead could be luck (-3 to +10 points), so logistic regression stays for now. I set that rule before
scoring on validation. Details in [docs/baseline.md](docs/baseline.md) and
[docs/model_comparison.md](docs/model_comparison.md).

These are validation numbers. The final score will come from 1996.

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
python scripts/compare_models.py    # XGBoost vs logistic regression, logged to MLflow
pytest
```

The tests use made-up rows, so they don't need the Kaggle file.
