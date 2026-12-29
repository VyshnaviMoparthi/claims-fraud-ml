# What's in the data

Source: Kaggle, "Vehicle Insurance Claim Fraud Detection" (`fraud_oracle.csv`). 15,420 auto claims from 1994 to
1996, 33 columns, 923 marked as fraud (6.0%). Every number here comes from `python scripts/check_data.py` or a
simple count on the raw file.

## The big one: fraud labels come in bursts

12 of the 36 months have under 3% fraud. Together they hold 4,529 claims and only 34 frauds. July 1995 has 397
claims and none at all. The other months average about 8%.

Real fraud probably doesn't switch off for five months. A more likely reason is how the claims were investigated or
labeled, but the dataset doesn't say, so that's a guess.

It matters because a model can learn which months had labels instead of what fraud looks like:

| Same model, different setup | Average precision | Fraud caught in top 10% |
|---|---|---|
| Random split, with time columns | 0.454 | 64% |
| Random split, no time columns | 0.205 | 30% |
| Train 1994-95, test 1996, with time columns | 0.115 | 18% |
| Train 1994-95, test 1996, no time columns | 0.159 | 25% |

The 64% looks great and is wrong. On future claims, the same setup catches 18%, and removing the time columns helps.

**Decision:** drop `PolicyNumber`, `Year`, `Month` and `MonthClaimed` from the features, and always test on later
claims than the model trained on.

**Still a problem:** if fraud was missed in the quiet months, some "not fraud" labels are wrong. The test year has
four of those months, so scores will be reported with and without them.

## Smaller problems

| Problem | What we do |
|---|---|
| `Age` is 0 on 320 rows, all in the "16 to 17" group | Treat as missing |
| One row has "0" for the claim day and month | Drop it |
| Makes are misspelled (Accura, Mecedes, Nisson, Porche) | Fix the spelling |
| `PolicyType` and `VehicleCategory` disagree: all 4,987 "Sedan - Liability" rows are listed as Sport | Keep both, but don't read meaning into "Sport" |
| `NumberOfSuppliments` is usually only known after a claim is opened | Leave it out |
| `RepNumber` is an employee ID | Leave it out |

## Sex, marital status and age

These are not model inputs. They stay in the data so we can check whether the model treats groups differently.

## Splits

| Set | Period | Claims | Fraud |
|---|---|---|---|
| Train | Jan 1994 - Jun 1995 | 8,761 | 550 (6.3%) |
| Validation | Jul - Dec 1995 | 2,575 | 160 (6.2%) |
| Test | 1996 | 4,083 | 213 (5.2%) |

The table at the top used 1996 to show the time problem. From here on, model choices use validation only, and the
test set is scored once at the end.
