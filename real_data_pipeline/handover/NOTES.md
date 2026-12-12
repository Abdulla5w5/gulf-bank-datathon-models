# Credit early warning and fraud triage

## Credit

We predict the chance of reaching 90 days past due at any of the next six month-ends. A cash-flow classifier and a monthly first-default model give the initial estimate. For overdue accounts, two additional models use payment streaks, movement between delinquency stages, linked-account shortfalls and reserve changes. For accounts that are current, five models trained on different customer groups estimate early stress. We give those estimates less weight for low-risk accounts.

Training for six-month labels uses snapshots with complete follow-up. The monthly models use only observed follow-up months until the first default or the training cutoff. The overdue timing model excludes default times that cannot be reached in 30-day delinquency steps. Features stop at the snapshot. The November 2025 validation score was 0.6358.

## Fraud

We rank payments by estimated fraud probability times amount, mapped to a score between zero and one using value divided by value plus 50 KWD. This helps focus a limited review queue on avoidable losses. The classifier gives larger payments more training weight using log(1 + amount).

Each payment is compared with earlier payments by card, device, country, channel, merchant and category. We measure unusual purchase sizes, repeated amounts, changes in card activity and new-device sequences. We use fixed card limits and stated salaries to interpret payment size. Earlier events must have a strictly smaller timestamp. IDs link histories and never enter a model as predictors. No cross-file ranking or future payment information is needed.

## New portfolio and limits

The same saved models and scoring code apply to both portfolios. The fraud classifier learns from the original labels and needs no fraud labels at scoring time. Historical checks emphasize foreign payments, contactless payments and payments following a small charge. The new portfolio may contain unfamiliar fraud patterns. Historical scores are estimates and the portfolio shift can change them.

## Running the handover

Run `python predict.py DATA_DIR OUT_DIR` from this folder. It loads both saved models and writes credit_submission.csv and fraud_submission.csv. It uses Python, NumPy, pandas, scikit-learn and joblib. Development used AI assistance for code and experiments. All model inputs come from the supplied competition files.
