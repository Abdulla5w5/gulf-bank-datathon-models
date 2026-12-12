# Notes for the organisers

Team name: _(fill in)_

## What I built
Task 1 (credit): an equal, pre-set 50/50 blend of two scikit-learn gradient-boosting models, scored at the last month-end.
- A cash-flow classifier (~77 features) for "90+ days past due at any of the next six month-ends". It uses repayment
  behaviour (days past due, late counts, payment ratios, utilisation), the customer's other accounts, and the customer's
  monthly banking flows (salary, cash, debit spending, balances).
- A monthly hazard model: the probability of first reaching 90+ in each of the next six months, combined into a
  six-month probability. It adds most on customers the model has never seen (unseen-customer check 0.6984 to 0.7148).
- Local score with the official scorer: 0.6309 (train to May 2025, check Nov 2025); 0.6423 on the earlier window.

Task 2 (fraud): point-in-time scikit-learn gradient boosting on each payment. Features include the card's habits, speed,
novelty of merchant, country and device, and the merchant's fraud rate from labels already reported. Training is weighted
by log(amount), and p_fraud = v / (v + 50) with v = P(fraud) x amount, so the review list follows money at risk.
Local score 0.892 (Mar to May 2026).

How we decided: a change was kept only if it beat the current model on both time windows, and for credit also on
customers held out from training. More than 25 credit variants were tested and logged in `experiments/RESULTS.md`; most
were rejected. These include calibration (isotonic, Platt, order-preserving), monotone constraints, blend weights,
deeper or larger models, LightGBM, and new feature groups.

## The new portfolio
What I changed after seeing the new files, and why:
- Built before 14:00 because of a stress test: if `customer_months.csv` is missing or empty, credit uses
  `models/credit_nocm.joblib`. This is the same blend trained with the banking data treated as absent. Without it,
  the main model scored 0.42 and under-predicted by about 30%. The fallback scored 0.48 and won all four checks
  (+0.05 to +0.06). It is never used when the file is present.
- `predict.py` also scores accounts with no row at the last month-end from their earlier history, instead of stopping.
  It writes each task's file separately, so one failure cannot block the other.
- _(14:00: note what the new files contained and whether the fallback was used.)_

## What I used
Python with pandas, numpy, scikit-learn (HistGradientBoostingClassifier) and joblib. Saved models are in `models/`:
`credit.joblib`, `credit_nocm.joblib` and `fraud.joblib`. Use the scikit-learn version the models were saved with.
No outside data and no IDs or row order are used as model inputs.

## What limits this work
- Credit ranking is on a plateau: ranking skill stays at 0.649 to 0.652 for every variant we tried, so the remaining
  gains are small.
- The calibration penalty depends on how default rates drift. The model was not re-calibrated to recent months, because
  that did not win on both windows.
- The new-portfolio fallback covers only a missing banking file. Other changes, such as new products or segments, are
  handled as unknown categories, with no special treatment.
- Fraud: a type of fraud not present in training can only be caught through general anomaly features (amount versus
  card history, novelty).

## How to run
`python handover/train.py DATA_DIR` trains credit and fraud. Then run
`python handover/train.py DATA_DIR --task credit_nocm` to train the fallback.
`python handover/predict.py DATA_DIR OUT_DIR` loads the saved models only and writes `credit_submission.csv` and
`fraud_submission.csv`.
