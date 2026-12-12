# Credit early-warning model: submission package

Package `credit-20261212-0934-3e853fb0`, built 2026-12-12T09:34:55 from `data/practice`.

This folder is complete on its own. It scores the credit task (the chance that each loan or card reaches 90+ days past due in the next 6 months) and does not need the rest of the project, the fraud model or any retraining.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python selfcheck.py                                  # proves the package works on this machine
.venv/bin/python predict.py --data PATH_TO_PORTFOLIO --out outputs
```

`selfcheck.py` should end with "all checks passed". `predict.py` prints a short report to read before uploading.

## What goes in and what comes out

| | |
|---|---|
| Input folder (`--data`) | the account history, the credit request file, and accounts and customers if they exist. File and column names are set once in `gbd/config.py` |
| Output | `outputs/credit_submission.csv`: one probability per requested account and month, in request order, checked against the request file |
| Also written | `outputs/manifest.json`: fingerprints of what was written |

To use a request file with a different name: `--requests FILE_NAME`.

## What is in the folder

| Path | Purpose |
|---|---|
| `predict.py` | scores a portfolio with the saved model |
| `selfcheck.py` | the safety checks (model fingerprint, reproducible scores, label rules, no future information) |
| `model/credit.joblib` | the trained model; `model/model_card.json` records its fingerprint, features and validation results |
| `gbd/` | the code: loader, features, labels, model wrapper, submission checks |
| `sample/` | a tiny made-up portfolio and the stored expected output, used by `selfcheck.py` |
| `requirements.txt` | the package versions the model was built with |

## How the model works

- **Label:** 1 if the account reaches 90+ days past due in any of the next 6 months; 0 only when all 6 future months are observed and clean; otherwise unknown and left out of training. Snapshots already at 90+ are not scored as examples.
- **Features** (28, all from months up to the snapshot): current and recent lateness, utilization and its trend, payment behaviour, the same customer's other accounts, customer and product facts. No identifier is a feature.
- **Model:** `HistGradientBoostingClassifier`, shallow trees and a fixed number of rounds. Trained on 87,117 account-months with a 6.71% default rate.

## Validation results when it was built

| Population | Accounts (defaults) | AUC model vs baseline | Brier model vs baseline | Mean predicted vs actual default rate |
|---|---|---|---|---|
| All accounts, month 2024-11 | 4,238 (266) | 0.875 vs 0.741 | 0.0446 vs 0.0463 | 0.067 vs 0.063 |
| Customers never seen in training | 703 (51) | 0.866 vs 0.786 | 0.0451 vs 0.0457 | 0.069 vs 0.073 |

Brier gain over the baseline: +0.00163 ± 0.00094 (1 standard error).

Brier: lower is better. AUC: higher is better. The baseline is the historical default rate for the account's current days past due. The gain is shown with one standard error; more than two standard errors is a real gain.

## Read before uploading

- [ ] `selfcheck.py` passes
- [ ] The run printed no WARNING lines
- [ ] Requests with no account history is 0 (or understood)
- [ ] The mean predicted probability is close to the training default rate shown in the report
- [ ] No unseen product values (or understood)
- [ ] The file's row count equals the request file's

## Limits

- The label rules, horizon and DPD threshold are those in `gbd/config.py` (listed below); confirm them against the Technical Appendix.
- If the official credit metric rewards ranking (AUC, Gini) rather than probability accuracy, a LightGBM version of this model ranks slightly better on real public data. It is built from the main project with `--backend lightgbm`.
- Accounts with under 6 months of history are scored, but their short history is itself a feature; expect wider error there.

Settings used: default threshold 90 days past due, horizon 6 months, exclude snapshots already defaulted: True, held-out customer share 0.15

## Rebuilding

This package is generated from the main project with `scripts/package.py`. To rebuild on new data, run it there; do not edit the files here, because `selfcheck.py` and the model card fingerprint them.

Environment when built: python 3.13.2, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, lightgbm 4.7.0, joblib 1.6.0
