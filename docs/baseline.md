# Baseline

Before trying anything fancy: how far do a one-line rule and a logistic regression get? Trained on Jan 1994 - Jun
1995, scored on Jul - Dec 1995 (2,575 claims, 160 frauds). The 1996 test set hasn't been used here.

Reproduce with `python scripts/train_baseline.py`. Raw numbers: [reports/baseline.json](../reports/baseline.json).

## Results

If adjusters check the riskiest 10% of claims (258), how much of the fraud do they find?

| | Fraud found | Share of all fraud | Average precision |
|---|---|---|---|
| Random picks | 16 of 160 | 10% | 0.062 |
| Simple rule | 32 of 160 | 20% | 0.118 |
| Logistic regression | 50 of 160 | 31% (range 25-38%) | 0.170 |

At 5% of claims, it's 10% for the rule and 15% for the model.

The simple rule is "the policy holder was at fault and has more than liability cover". In the training data, 12.9% of
those claims are fraud against 0.8% of the rest. It flags 46% of claims, far more than anyone can check, and can't say
which of those to do first. That's where the model helps. Its lead over the rule is 5 to 18 points (95% bootstrap
range), so it's real but not precisely known.

About 4 in 5 claims the model puts in the top 10% are not fraud. It's a way to order a queue, not to accuse anyone.

July and August 1995 have 1 fraud between them (see [data_findings.md](data_findings.md)). Without them the model
catches 30%, so they aren't driving the result.

## Class weighting: same ranking, wrong scores

The usual advice for rare fraud is `class_weight="balanced"`. Here it doesn't help the ranking, and it breaks the
scores:

| | Fraud caught in top 10% | Average score | Actual fraud rate |
|---|---|---|---|
| No weighting | 31% | 6.0% | 6.2% |
| Balanced | 31% | 32.8% | 6.2% |

With weighting, the average claim looks like it has a 33% chance of fraud. That's fine for sorting, but not if another
system treats the score as a probability. So the baseline doesn't use weighting.

## What it looks at

Being at fault and having a recent address change raise the score. Third-party fault and liability-only cover lower
it. Some coefficients are probably noise, like claims filed on a Saturday (only 127 in the whole dataset).

## Choices

- **Regularization** is scikit-learn's default (C=1). Settings from 0.01 to 10 caught 50 to 56 frauds in validation.
  That gap is too small to trust, so I didn't pick the best one.
- **Ties** are handled by averaging. The rule only gives 0 or 1, so its top 10% would otherwise depend on row order.

## The bar for step 3

XGBoost has to beat 31% at a 10% budget by more than luck. If it doesn't, logistic regression wins, because it's
easier to explain.
