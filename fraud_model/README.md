# Fraud triage model: submission package

Package `fraud-20261212-0934-4acea0f1`, built 2026-12-12T09:35:05 from `data/practice`.

This folder is complete on its own. It scores the fraud task (the chance that each card payment is fraud, and which payments to review first) and does not need the rest of the project, the credit model or any retraining. It also contains a fallback for the case where the organizers provide no fraud labels at all.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python selfcheck.py                                  # proves the package works on this machine
.venv/bin/python predict.py --data PATH_TO_PORTFOLIO --out outputs
```

`selfcheck.py` should end with "all checks passed". `predict.py` prints a short report to read before uploading. On a Mac, LightGBM needs one library first: `brew install libomp`.

## What goes in and what comes out

| | |
|---|---|
| Input folder (`--data`) | the card transactions, the fraud request file, and merchants and fraud labels if they exist. File and column names are set once in `gbd/config.py` |
| Upload file | `outputs/fraud_submission.csv`: one fraud probability per requested payment, in request order, checked against the request file |
| Review queue | `outputs/fraud_review_queue.csv`: the same payments ranked by `expected_value`; this is a separate file and is never what is uploaded as the probability |
| Also written | `outputs/manifest.json`: fingerprints of both files |

To use a request file with a different name: `--requests FILE_NAME`.

## If there are no fraud labels

The supervised model learns from past fraud labels. If the organizers provide payments with no labels at all, run:

```bash
.venv/bin/python predict_nolabels.py --data PATH_TO_PORTFOLIO --out outputs
```

It ranks payments by how unusual they are (a break from the card's own habits, comparison with the same merchant and category, and an Isolation Forest) and never reads a label. It writes `fraud_submission_nolabels.csv` and `fraud_review_queue_nolabels.csv` with a plain-language reason per payment. It is weaker than the supervised model; use it only when there are no labels. Its score is a relative risk, not a calibrated probability.

## What is in the folder

| Path | Purpose |
|---|---|
| `predict.py` | scores a portfolio with the saved model |
| `predict_nolabels.py` | the no-labels fallback |
| `selfcheck.py` | the safety checks (model fingerprint, reproducible scores, no future information, scoring with no labels, the fallback) |
| `model/fraud.joblib` | the trained model; `model/model_card.json` records its fingerprint, features and validation results |
| `gbd/` | the code: loader, point-in-time features, model wrapper, submission checks, the no-labels scorer |
| `sample/` | a tiny made-up portfolio and the stored expected output, used by `selfcheck.py` |
| `requirements.txt` | the package versions the model was built with |

## How the model works

- **Only the past:** every feature for a payment uses only payments strictly before it. Payments at the same second share the same history. Fraud labels count only after they would have been reported (30 days later when the data gives no report time).
- **Features** (28): the payment itself, how it compares with the card's habits, the card's recent speed (1 hour, 24 hours, 7 days), familiarity with the merchant and channel, the merchant's reported fraud rate (smoothed), and whether the card had earlier fraud. No identifier is a feature.
- **Model:** `LGBMClassifier`, shallow trees and a fixed number of rounds. Trained on 55,207 payments with a 0.89% fraud rate.
- **Review queue:** payments ordered by `expected_value` (set in `gbd/config.py`; the review budget there is 1.0% of payments).

## Validation results when it was built

| Population | Payments (frauds) | Value caught: model vs biggest-first | AP | Frauds found within budget (model) |
|---|---|---|---|---|
| All payments from 2025-03-15 | 9,589 (90) | 90.5% vs 65.1% | 0.712 | 70.0% of all frauds |
| Cards of customers never seen in training | 1,662 (7) | 73.9% vs 0.0% | 0.429 | 57.1% of all frauds |

Value gain over biggest-payments-first: +25.4% ± 4.3% (1 standard error).

"Value caught" is the share of all fraud money found when reviewing only the top 1.0% of payments. The baseline reviews the biggest payments first. AP (average precision) measures how well frauds are concentrated at the top of the ranking; higher is better.

## Read before uploading

- [ ] `selfcheck.py` passes
- [ ] The run printed no WARNING lines
- [ ] Requested payments not found in transactions is 0 (or understood)
- [ ] "labeled payments in this data" is not 0, unless this portfolio really has no labels (then two label-based features use default values, which this model was evaluated with on an unlabeled portfolio)
- [ ] The mean predicted probability is close to the training fraud rate
- [ ] The file's row count equals the request file's

## Limits

- The review budget, the ranking rule and the 30-day label delay are assumptions in `gbd/config.py` until the Technical Appendix confirms them.
- The first-ever payment on a card has no history; the model falls back on the payment itself, the merchant and the time. These were too rare in the public test data to measure.
- Unusual is not the same as fraud for the no-labels fallback; treat its output as a review queue.

Settings used: review budget 1.0%, ranking `expected_value`, label delay 30 days when no report time is given, amount cap quantile 0.95

## Rebuilding

This package is generated from the main project with `scripts/package.py`. To rebuild on new data, run it there; do not edit the files here, because `selfcheck.py` and the model card fingerprint them.

Environment when built: python 3.13.2, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, lightgbm 4.7.0, joblib 1.6.0
