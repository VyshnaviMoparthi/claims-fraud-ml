# Claims Fraud ML

Ranks auto insurance claims by fraud risk, to answer one question: if adjusters can only check 5-10% of claims,
which ones should they check first?

**Status:** the data step is done. No final model yet.

## Finding so far

With a random split, a quick model catches 64% of fraud in its top 10% of claims. Tested on the following year, the
same setup catches 18%. Fraud labels in this data come in bursts, and the model was learning the calendar.
Details in [docs/data_findings.md](docs/data_findings.md).

## Run it

```bash
pip install -e ".[dev]"
# download fraud_oracle.csv from Kaggle ("Vehicle Insurance Claim Fraud Detection") into data/raw/
python scripts/check_data.py
pytest
```

The tests use made-up rows, so they don't need the Kaggle file.
