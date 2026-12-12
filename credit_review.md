# Gulf Bank credit early warning

## Monthly default candidate

The candidate averages the current cash-flow probability with the output of a monthly hazard model. The hazard model estimates the probability of first reaching 90 days past due in each of the next six months, conditional on no earlier default. It combines those estimates by multiplying the six survival probabilities. Features are frozen at each prediction snapshot. The model can learn from recent training snapshots with fewer than six months of observed outcomes because its training rows end at the evaluation cutoff or the first default.

| Validation portfolio | Current | Monthly hazard | Equal blend |
|---|---:|---:|---:|
| November 2025, full | 0.6290 | 0.6311 | 0.6309 |
| November 2025, reserved customers | 0.6984 | 0.7154 | 0.7148 |
| May 2025, reserved customers | 0.6262 | 0.6213 | 0.6328 |

These runs use only outcomes observable by the prediction date, including partially observed recent training snapshots. With the kit's stricter rule that every training snapshot have six months of observed outcomes, the blend scored 0.6280 on the full November portfolio, 0.7110 on reserved November customers and 0.6221 on reserved May customers. The candidate remains opt-in. The reserved cohort is the same deterministic customer split used in earlier experiments. The leaderboard score is unknown. [Monthly outcomes](credit_hazard_results.json) and [strict snapshot limit](credit_hazard_mature_results.json).

Run from `real_data_pipeline` with the original labeled kit data and the kit's tools directory.

```sh
python credit_hazard.py compare DATA TOOLS credit_hazard_results.json
python credit_hazard.py compare DATA TOOLS credit_hazard_mature_results.json --mature-only
python credit_hazard.py build-candidate DATA work/hazard_candidate.joblib
python score_portfolio.py PORTFOLIO --out work/hazard_candidate --credit-model work/hazard_candidate.joblib --scorer SCORER
```

## Current model for the 14:00 release

Drag the new portfolio ZIP or extracted folder onto `Score Credit.cmd` on this PC. The verified file appears at `work/new_portfolio/credit_submission.csv`. Check the success message before selecting the CSV. The original submission is in `work/credit_submission.csv`. From a terminal use `python score_portfolio.py NEW.zip --scorer PATH_TO_DS_SCORING`. Both routes load the saved credit model. The complete organizer handover also requires the team's fraud model.

We selected the cash-flow model after comparing six recipes on the same November accounts. The model adds 19 features including changes in withdrawals, deposits and activity relative to a customer's preceding months. February and May loss estimates erred in opposite directions, so we applied no additional calibration. The full November score improved, though loss calibration error rose from 0.0991 to 0.1175.

| Model | November | Unseen mean | Mass and cards scenario | Premium scenario |
|---|---:|---:|---:|---:|
| Previous expanded | 0.6248 | 0.5954 | 0.5898 | 0.5907 |
| Payment pressure | 0.6222 | 0.6019 | 0.5945 | 0.5924 |
| Previous and pressure average | 0.6245 | 0.6032 | 0.5980 | 0.5951 |
| Longer history | 0.6250 | 0.5989 | 0.5966 | 0.5885 |
| Cash flow and pressure average | 0.6280 | 0.6089 | 0.6031 | 0.6007 |
| **Cash flow** | **0.6290** | **0.6111** | **0.6066** | **0.6079** |

The last three columns average five November scores, each from a separate fit excluding every account of the tested owners. Training ends May 2025. The scenarios double weights for Mass customers and credit cards independently, or triple weights for Preferred and Priority customers. Cash flow won against the previous model in four folds and scored 0.6984 versus 0.7080 in the first. These comparisons informed selection, so the results are exploratory. The 14:00 portfolio has no labels.

Reproduce from this directory using `python credit_transfer.py DATA SCORER OUTPUT.json` once per configuration, with no flag, `--history`, or `--cashflow`. See [five-fold results](credit_cashflow_results.json) and [calibration and exposure experiments](credit_portfolio_results.json). A rehearsal using 1,800 main-portfolio accounts with changed identifiers, a different segment mix and an unseen employer category produced byte-identical reruns. Changing the latest DPD to 60 changed 1,798 probabilities by more than 0.0001.

## Previous expanded model

## What changed

The team model already used delinquency, utilization, repayment, salary and linked-account features. We kept its scikit-learn estimator and settings fixed and added ten snapshot features. These measure remaining contractual term, balance in installments, current and recent salary credits relative to stated salary, deposit balance and payment due relative to salary, the previous payment ratio, six-month average payment ratio, six-month peak utilization and the fraction of observed months spent late. Ratios with an unavailable denominator remain missing. We tested the additions together, so the results establish their combined effect.

## Local evidence

The outcome is reaching 90 or more days past due at any of the next six month-ends. Scores below come from the organizer's `CreditEval`. Ranking uses prevalence-adjusted average precision. The calibration penalty measures discrepancies between predicted and observed exposure-weighted loss across ten risk groups.

| Snapshot and population | Last training snapshot | Accounts / defaults | DPD rule | Handover | Expanded | Gain |
|---|---|---:|---:|---:|---:|---:|
| May 2025 development | Nov 2024 | 18,664 / 618 | 0.3472 | 0.6259 | 0.6352 | +0.0093 |
| Nov 2025 full organizer validation | May 2025 | 23,094 / 715 | 0.3063 | 0.6108 | 0.6248 | +0.0141 |
| Nov 2025 reserved customers | May 2025 | 4,632 / 155 | 0.3447 | 0.6819 | 0.7080 | +0.0261 |

We chose the feature set on the May development window. May and November validation outcomes cover consecutive, non-overlapping six-month periods. In the full organizer comparison, customers can recur across snapshots. For the unseen-customer comparison, a deterministic hash reserved approximately 20% of owners, with every account of each reserved owner excluded from that fit and from development. Both November comparisons concern the same historical portfolio. The reserved cohort's absolute score depends on its customer mix.

On the full November window, average precision rose from 0.6412 to 0.6550, ROC-AUC from 0.9254 to 0.9285 and loss calibration error fell from 0.1002 to 0.0991. Most of the gain came from ranking. The [results file](credit_results.json) includes all three models, both November comparisons, Brier scores and paired bootstrap intervals for the score difference. Each interval resamples customers 300 times with both models fixed. Future portfolio shifts and training variability are outside its scope.

The estimated 95% interval for score improvement was +0.0034 to +0.0264 on the full window and +0.0076 to +0.0460 on reserved customers. Labels and exposures matched the kit's own implementation for all 46,421 eligible account-snapshots across the two validation dates. Replacing every subsequent monthly value left the May features identical.

## Independent comparison with real credit-card data

I-Cheng Yeh's Taiwan credit-card dataset contains 30,000 customers and six months of payment records in 2005. Its target is default the following month. The dataset has one prediction date, so we used five stratified customer folds with seed 42. Each model learned exclusively from the Taiwan training fold. The competition model learned exclusively from organizer data. [UCI dataset and attribution](https://doi.org/10.24432/C55S3H)

| Taiwan inputs | Mean ROC-AUC | Mean average precision | Mean Brier score |
|---|---:|---:|---:|
| Credit limit and 18 raw monthly financial fields | 0.7811 | 0.5556 | 0.13427 |
| Same fields plus six repayment and utilization summaries | 0.7834 | 0.5581 | 0.13397 |

This tests the same boosting settings and related feature ideas on real credit records. Taiwan's 22.12% event rate, next-month label and single prediction date limit comparisons with the datathon's six-month forecast. The average improvement was small and average precision improved in two of five folds. [Per-fold results and source file hash](credit_external_results.json)

## Reproduce and score

Run from `real_data_pipeline`. Replace the example paths with your kit locations. On Windows the official scorer may have the extension `.pyw`. For the Taiwan experiment use the [UCI research CSV](https://archive.ics.uci.edu/static/public/350/data.csv).

```sh
python -m unittest discover -s . -p test_credit_experiment.py
python credit_experiment.py PATH_TO_DATA PATH_TO_DS_SCORING credit_results.json
python credit_external_check.py PATH_TO_UCI_CSV credit_external_results.json
python handover/train.py PATH_TO_DATA --task credit --backend sklearn
python handover/predict.py PATH_TO_DATA work --credit-only
```

The trained artifact uses 418,847 eligible account-snapshots between June 2024 and November 2025. Its six-month labels had matured by May 31, 2026. The organizer's submission reader accepted all 23,079 output probabilities for the May 2026 test. A separate check matched every account in the original order of `credit_test_accounts.csv`.
