# Final test on 1996

**Result: logistic regression stays, and it does worse on 1996 than validation suggested.** It found 50 of 213
frauds by checking 10% of claims (23%, against 31% in validation). A one-line rule found 44.

The rules for this test were committed before it ran (see the top of
[scripts/final_test.py](../scripts/final_test.py)). Both models were trained on 1994-95 with the settings already
chosen. Raw numbers: [reports/final_test.json](../reports/final_test.json). 1996 had been looked at once before,
to show the time leak in [data_findings.md](data_findings.md).

## Checking the top 10% of claims

| | Fraud caught | 95% range | Without the near-empty months |
|---|---|---|---|
| Random picks | 10% | | 10% |
| Simple rule | 21% | 20-22% | 21% |
| Logistic regression | 23% | 18-28% | 24% |
| XGBoost | 27% | 22-32% | 27% |

- **XGBoost vs logistic regression:** the range for XGBoost's lead is -1 to +9 points. It includes zero, so
  logistic regression stays. XGBoost came out ahead on both validation and test, so it's probably a little better.
  This data is too small to prove it.
- **Logistic regression vs the rule:** the range for the lead is -3 to +8 points. On 1996 I can't say the model
  beats the rule at this budget. I added this check after seeing the result.
- **The near-empty months aren't the reason.** Leaving them out barely changes the share caught.

## The scores drifted

| Logistic score | Claims | Average score | Actual fraud |
|---|---|---|---|
| 0 to 3% | 2,232 | 0.9% | 0.6% |
| 3 to 10% | 905 | 7.2% | 10.9% |
| 10 to 15% | 496 | 12.3% | 9.5% |
| 15 to 20% | 263 | 17.0% | 12.5% |
| above 20% | 187 | 27.0% | 11.2% |

Low scores still mean low risk. Above 3%, the order mostly breaks down: claims scored over 20% were no more often
fraud than claims scored 3 to 10%. So a score shouldn't be read as a probability on newer claims. XGBoost's top
band held up better (27% average, 19% actual) but was also too high.

## Wrong flags by group

| Honest claims sent to review | Logistic | XGBoost |
|---|---|---|
| Women | 7.8% | 10.1% |
| Men | 9.6% | 10.9% |
| Age 16-17 (70 claims) | 41% | 30% |
| Age 18-25 | 12% | 10% |
| Other age groups | 6.5-9.8% | 6.9-11.9% |

The 16-17 group is still flagged far more than anyone else, and it got worse for logistic regression.

## What I'd do with this

- Don't launch on this result. A model that may be no better than one rule isn't worth running.
- Get better labels and more recent data first. The bursts in the labels limit what any model can learn here.
- Watch scores and fraud rates by month, and retrain when they move.
- Deal with the young-driver gap before anyone is affected by it.

I'm not going to tune against 1996 and report a better number. It has been used.
