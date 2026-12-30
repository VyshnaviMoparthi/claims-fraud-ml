# How many claims to review, and who gets flagged

Reproduce with `python scripts/review_scores.py`. Raw numbers: [reports/review.json](../reports/review.json).
None of this uses 1996.

## How many claims to review

Logistic regression on Jul - Dec 1995 (2,575 claims, 160 frauds):

| Review the top | Claims to check | Fraud caught | Fraud among the extra claims |
|---|---|---|---|
| 5% | 129 | 15% | 19% |
| **10%** | 258 | 31% | 20% |
| 15% | 387 | 46% | 19% |
| 20% | 515 | 57% | 13% |
| 30% | 773 | 71% | 9% |

**Decision: 10%, with 15% if there are enough adjusters.** About 1 in 5 checks finds fraud all the way to 15%, then it
drops. The data has no costs in it, so I can't say what a check is worth in money. Someone running this for real
should set the number from the cost of a check and the average loss.

For scoring one claim at a time, 10% means a cutoff of 0.16.

## Does a 20% score mean 20%?

| Score | Claims | Average score | Actual fraud (logistic) |
|---|---|---|---|
| 0 to 3% | 1,381 | 0.8% | 0.9% |
| 3 to 10% | 596 | 7.2% | 8.2% |
| 10 to 15% | 294 | 12.3% | 12.2% |
| 15 to 20% | 174 | 17.1% | 21.8% |
| above 20% | 130 | 26.1% | 18.5% |

Mostly yes, up to about 20%. Above that, logistic regression is too sure of itself, so its very top claims aren't
better than the ones just below. XGBoost doesn't show this (27.5% average score, 29.5% actual, on 61 claims).

I didn't add a correction step. It would be fitted on a handful of frauds, and it wouldn't change who gets reviewed.
The honest reading is "above 20% means high risk", not an exact number.

One warning: these averages include two months with almost no fraud labels. In normal months fraud is more common than
the scores suggest.

## Who gets flagged by mistake

Sex and age aren't inputs, but other fields can still stand in for them. The question is whether honest customers in
one group get sent to review more often than in another.

One validation period has only 19 frauds by women, so this pools Jul 1994 - Dec 1995 (7,971 claims). Each part is
scored by a model that only saw earlier months.

Honest claims sent to review:

| | Logistic | XGBoost |
|---|---|---|
| Women | 6.6% | 9.2% |
| Men | 9.4% | 10.0% |
| 95% range for the gap | +1.2 to +4.4 points | -0.9 to +2.6 points |
| Age 18-25 | 13.8% | 15.4% |
| Age 16-17 (132 claims) | 25.0% | 23.4% |
| Other age groups | 6.8 to 8.9% | 6.2 to 11.2% |

- **Men:** logistic regression wrongly flags men more often than women, and that's more than luck. With XGBoost the
  gap could be zero.
- **Young drivers:** both models wrongly flag them more often. Fraud isn't more common for ages 18-25 in this data
  (5.0%, against 5.3% overall), so the extra flags aren't earned.
- **Fraud caught:** logistic regression catches 18% of women's frauds and 30% of men's, but there are only 49 frauds
  by women, so that gap could be luck.

**Where it leaks in:** 99% of the 16-17 group have a car listed as "new", against 0.3% of everyone else. So
`AgeOfVehicle` tells the model who they are. (Those rows are also the ones with a missing age, so this may be a quirk
of how the data was filled in.) Men also have All Perils cover more often than women (30% against 24%), and that
cover has the highest fraud rate.

**So leaving a column out doesn't make a model fair.** I haven't adjusted the scores by group. Doing that means using
sex or age in the decision, which is a legal and policy question, not a modeling one. For a real insurer this
would need to be settled before launch. Here, the score only orders a queue for a person to check, and it should never
deny a claim.

## Next

The final test on 1996, once, with both models. The fairness gap and the top scores are two more reasons to keep
XGBoost in it.
