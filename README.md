# Claims Fraud ML

Ranks auto insurance claims by fraud risk, to answer one question: if adjusters can only check 5-10% of claims,
which ones should they check first?

**Status:** the final test is done. Next is showing the reasons behind each score.

## Results

Checking the riskiest 10% of claims:

| | Validation (Jul - Dec 1995) | Final test (1996) |
|---|---|---|
| Random picks | 10% | 10% |
| Simple rule | 20% | 21% |
| Logistic regression (chosen) | 31% | 23% |
| XGBoost | 35% | 27% |

**The model did worse on 1996.** Its lead over a one-line rule there could be luck, and its higher scores stopped
meaning much. I wouldn't launch it as it is. XGBoost's lead over logistic regression could also be luck, so the
simpler model stays. See [docs/final_test.md](docs/final_test.md).

**Fairness:** sex and age aren't inputs, but young drivers are still wrongly flagged more often. See
[docs/review_and_fairness.md](docs/review_and_fairness.md).

Earlier steps: [baseline](docs/baseline.md), [model comparison](docs/model_comparison.md).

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
python scripts/review_scores.py     # review cutoff, calibration and fairness
python scripts/final_test.py        # the 1996 test
pytest
```

The tests use made-up rows, so they don't need the Kaggle file.
