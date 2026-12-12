# Task 2: final fraud model

Replaces the older fraud models in this repo (`fraud_model/`, `handover/models/fraud.joblib`, `real_data_pipeline/handover/models/fraud.joblib`).
It is not yet combined with the credit model.

| Model | Local official score, March-May 2026 |
|---|---|
| Earlier team model | 0.891 |
| **This model** | **0.943** |

## Use
    python task2_fraud/predict_fraud.py DATA_DIR OUT_DIR
    python task2_fraud/train_fraud.py DATA_DIR               # rebuild the models
Needs lightgbm 4.7, scikit-learn 1.10, pandas, numpy. Run the same code on both portfolios.

## To combine with credit
Copy `fraud_features.py`, `train_fraud.py` and both files in `models/` into the final handover, and use the Task 2 part of
`predict_fraud.py` in its `predict.py`. `features.py` here is an older team version with exact running sums: keep the credit
version's `CreditData`, but check that `_prior`, `_codes` and `read` give the same fraud scores after merging.

## How it works
1. Every input comes from the payment itself or earlier payments. Card, shop and device IDs only group history; they are not inputs.
2. A first set of LightGBM models scores each payment. A second set also sees how suspicious the card's earlier payments looked.
3. Fixed rules and a small outlier model cover fraud the labels never showed.
4. Payments are ranked by chance of fraud x amount.

## The new portfolio
Fraud: the saved models were not retrained. We extended two fixed rules at about 14:45, then rescored and uploaded both portfolios
with the same code.

What is different, as a rate per 100,000 payments (January-May 2026 genuine / original test period / new portfolio):
- A tap at a new shop after 4 or more such taps in the past hour: 0.2 / 0 / 421, about 85 cards. It looks like lost or stolen cards.
- The same amount above KWD 30 charged a third time or more at a card machine within a day: 0 / 0 / 22 (62 payments, 31 cards).

What we changed:
- The tap rule was written before the release and caught most of the first pattern. It now also covers a shop the card already
  knew when the tap is part of such a run.
- The repeated-amount rule now starts at the second charge (chance 0.15) and the third (0.80), instead of the fourth.

Check: March-May 2026 stays at 0.943. In a test that planted both patterns in those months, the score went from 0.868 to 0.910 if
both are fraud, and from 0.904 to 0.895 if the repeated charges are honest. The planted payments came from the new portfolio, so this
is a reason for the choice, not proof. There are no labels: we cannot confirm that either pattern is fraud. The first taps of a run
are still missed, because nothing unusual has happened yet.

