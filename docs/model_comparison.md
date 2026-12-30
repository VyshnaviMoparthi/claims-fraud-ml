# XGBoost vs logistic regression

**Result: logistic regression stays for now.** XGBoost looks a bit better, but its lead at the 10% budget could be
luck.

Reproduce with `python scripts/compare_models.py` (about a minute). Raw numbers:
[reports/model_comparison.json](../reports/model_comparison.json).

## How it was tested

1. Tune on Jan 1994 - Jun 1995 only. Each of the four folds trains on earlier months and scores the next three.
2. XGBoost gets 40 random settings. Logistic regression gets 7 values of C, so it isn't left untuned.
3. Score each winner once on Jul - Dec 1995 (160 frauds).

The rule for choosing was written into the script before scoring on validation: switch to XGBoost only if the 95%
range of its lead over the default logistic regression, in the top 10%, is entirely above zero.

## Results on validation

| | Fraud caught in top 10% | In top 5% | Average precision |
|---|---|---|---|
| Logistic regression | 31% (25-38%) | 15% | 0.170 |
| Logistic regression, tuned | 32% (25-39%) | 16% | 0.180 |
| XGBoost, tuned | 35% (28-41%) | 21% | 0.224 |

At 10%, that's about 55 frauds against 50. The range for XGBoost's lead is -3 to +10 points. It includes zero, so by
the rule it doesn't win.

At 5% it looks stronger: 33 frauds against 24, with a range of +1 to +12 points. But I checked that range after
seeing the results, and picking the cutoff that flatters a model is how you fool yourself. It's a reason to keep
XGBoost in the running, not to switch.

## Other notes

- **Best of 40 is a flattering number.** The best XGBoost setting scored 0.237 in tuning, but the median was 0.196,
  close to logistic regression's 0.190. Bad settings (deep trees, many rounds) were worse than logistic regression.
- **The best trees are small:** depth 3, 200 rounds, learning rate 0.02. There isn't much complex signal here.
- **Both give honest scores.** Average score is 6.0% and 6.2% against a real fraud rate of 6.2%.
- **160 frauds isn't many.** That's the main reason the ranges are wide.

## Tracking

Every run is logged to MLflow: 47 tuning runs and 3 validation runs. To look through them:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Next

Both models go on to the calibration and fairness checks, and both get scored on 1996 at the end. Logistic regression
is the default unless the test year clearly says otherwise.
