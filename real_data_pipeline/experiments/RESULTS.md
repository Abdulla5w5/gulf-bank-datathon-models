# Improvement tests (official scorer, two time windows)

## Fraud payment behaviour and affordability

| Model | Dec–Feb | Mar–May | Dec–Feb caught | Mar–May caught |
|---|---:|---:|---:|---:|
| Previous model | 0.86813 | 0.89177 | 536 | 558 |
| Market, merchant and device context | 0.89980 | 0.90839 | 579 | 610 |
| Payment sequences without label predictors | 0.91211 | 0.91335 | 629 | 676 |
| Sequences plus affordability and recurring purchases | 0.92023 | 0.92665 | 648 | 712 |
| Tenfold fraud weighting with corrected odds | 0.92168 | 0.91938 | 727 | 761 |
| Average of the last two classifiers | 0.92354 | 0.92655 | 668 | 737 |

The extra class weighting increased the number caught, but both it and the average lost net savings in March–May. We kept the affordability and recurring purchase model.

The selected fraud classifier uses log-amount training weights. It combines strictly prior merchant, device and card histories with amount relative to salary and limit, repeated purchases and recurring payment times. Training excludes payments whose labels would arrive after the validation cutoff. The selected model requires no labels at prediction time. The original model simulated without historical labels scored 0.85308 and 0.88543. The new model saved an additional 6,822 and 4,275 KWD in these historical windows versus the original model with rolling labels, at the same budgets of 1,308 and 1,341 alerts.

Paired 95% score change intervals across 300 card resamples were +0.02425 to +0.08402 and +0.00926 to +0.05814. The new model also led in both periods when separately increasing the weight of foreign payments, contactless purchases and payments after a small charge. These scenarios are historical sensitivity checks. The hidden portfolio score is unknown.

Run these experiments in order with the same kit. They share local intermediate data in work/context. The final model was fitted on 781,503 payments including 2,716 frauds. The handover passed exact replay, cutoff and reaction checks on the original portfolio.

```sh
python experiments/fraud_context.py DATA SCORER
python experiments/fraud_sequences.py DATA SCORER
python experiments/fraud_ticket.py DATA SCORER
python experiments/fraud_uncertainty.py DATA SCORER
python experiments/fraud_balance.py SCORER
```

## Credit time to first default for overdue accounts

The new model estimates the chance of first default at each future month-end among overdue accounts. Each observation contributes through the first default or the cutoff. The six-month probability gets one quarter of the final weight for accounts 1–89 days late. Other accounts use the existing estimates.

| Check | Previous | With timing |
|---|---:|---:|
| May all | 0.64948 | 0.64971 |
| May held out | 0.64241 | 0.64271 |
| August all | 0.68796 | 0.68848 |
| November all | 0.63503 | 0.63529 |
| November held out | 0.72072 | 0.72077 |

The paired November 95% score difference interval was −0.00345 to +0.00228. The gain is small and uncertain. November average precision slipped from 0.66916 to 0.66860 while loss calibration error fell from 0.11927 to 0.11509. August overlaps both outcome periods and the top 5% caught two fewer defaults there. Group averaging for overdue accounts lost both held-out checks. Payment-stage shrinkage, logistic and shallow-tree payment path models lost all four original checks. Raising probabilities in the high-risk tail helped November but hurt May.

Run credit_stress.py and early_check.py as below, then run each of overdue_hazard.py, overdue_groups.py, severity_check.py and credit_paths.py from experiments with the same DATA and SCORER arguments. The production weight was checked with the deployment code in overdue_hazard.py. The local work folder contains per-account validation outputs and stays outside the repository.

## Accounts current at the scoring date

Five models each train on four of five randomly assigned customer groups. All accounts for a customer stay together. They use only current snapshots with mature labels. Features include card payments relative to prior balances, spending and missed dues across linked cards, and changes in cash withdrawals and debit activity. The average prediction receives one third of the weight at a baseline probability of 10% or higher. Below 10% the weight declines linearly to zero. Overdue accounts retain the overdue specialist blend.

| Credit score | May all | May unseen | Nov all | Nov unseen | August all |
|---|---:|---:|---:|---:|---:|
| Overdue specialist baseline | 0.64536 | 0.64128 | 0.63273 | 0.71765 | 0.68570 |
| Single current-account specialist | 0.65211 | 0.63663 | 0.63540 | 0.71932 | 0.68593 |
| Five models with risk-dependent weight | 0.64948 | 0.64241 | 0.63503 | 0.72072 | 0.68796 |

The selected candidate improved average precision and loss calibration error on each check. In the highest-risk 5%, it caught 564 defaults in May (same), 518 in November (+1), and 549 in August (+5). Each unseen subset lost one capture. The paired November score change had a 95% interval of −0.00198 to +0.00589 from 300 customer resamples. Repeated exploration of model weights on the same snapshots limits confidence. August overlaps both outcome windows.

After rebuilding the team baseline with credit_stress.py, run the following with the same data. The August script can take longer because it also fits the baseline. The saved credit model requires early.py and roll.py in the handover folder.

```sh
python experiments/early_check.py DATA SCORER
python experiments/early_august.py DATA SCORER
python score_portfolio.py DATA --out work/current --scorer SCORER
```

## Overdue account specialist

For accounts 1–89 days past due, average the cash-flow, monthly hazard and overdue specialist probabilities equally. The specialist learns only from overdue snapshots with complete follow-up. It uses four months of transitions between delinquency stages, linked-account payment shortfalls, zero-payment runs and changes in income and reserves. Current accounts use the two-model blend.

| Credit model | May all | May unseen | Nov all | Nov unseen |
|---|---:|---:|---:|---:|
| Team blend | 0.64231 | 0.63280 | 0.63089 | 0.71484 |
| Payment-state model blended for all accounts | 0.64573 | 0.62516 | 0.62928 | 0.70980 |
| Overdue specialist blend | 0.64536 | 0.64128 | 0.63273 | 0.71765 |
| Specialist with additional linked-card activity | 0.64539 | 0.63909 | 0.63281 | 0.71704 |

The credit-stress branch uses the simpler overdue specialist. It gained on all four checks and both unseen scores exceeded the extra card variant. The paired 300-resample customer bootstrap interval for the November full score change was −0.00250 to +0.00626. The estimates are exploratory because these validation windows have been reused. Among Mass customers earning under 1,000 KWD, May moved from 0.64052 to 0.64194 and November from 0.64625 to 0.64623. The highest-risk 5% captured 564 of 783 May defaults and 517 of 715 November defaults with either model.

Run the following from real_data_pipeline. The handover requires roll.py alongside predict.py and train.py. The saved model contains the team classifiers plus the overdue specialist fitted through November 2025. The original team estimators were saved using scikit-learn 1.10.0 and loaded locally with 1.9.1. Recheck replay in the target environment.

```sh
python experiments/credit_stress.py DATA SCORER
python experiments/roll_check.py DATA SCORER
python experiments/credit_card_scope.py DATA SCORER
python score_portfolio.py DATA --out work/overdue --scorer SCORER
```

## Credit stress and intermediate outcomes

The baseline is the equal blend of the cash-flow and first-default models on main at 6389df5. Each unseen check excludes all accounts of the reserved customers during fitting.

| Model | May all | May unseen | Nov all | Nov unseen |
|---|---:|---:|---:|---:|
| Team blend | 0.64231 | 0.63280 | 0.63089 | 0.71484 |
| Spending shifts, equal three-way average | 0.64736 | 0.63147 | 0.62985 | 0.71462 |
| Spending shifts, more weight at higher risk | 0.64076 | 0.63296 | 0.63098 | 0.71556 |
| Reorder accounts above 10% risk | 0.64123 | 0.62965 | 0.63112 | 0.71690 |
| Three-month continuation model | 0.62488 | 0.62235 | 0.61430 | 0.68916 |
| Continuation model, equal three-way average | 0.64012 | 0.62593 | 0.63073 | 0.70501 |

Keep the team blend. Shifts in withdrawals, debit activity and deposits raised average precision in all four checks, but increased loss calibration error in three. The paired November 95% customer bootstrap interval for the equal three-way score change was −0.00459 to +0.00838. The two higher-risk variants were exploratory follow-ups on the same windows. The continuation model estimates the chance of default in the next three months, then uses that estimate at month three to teach a six-month model from partially observed histories.

Run these from real_data_pipeline with the same original kit data and scorer for all three commands. The first command rebuilds the local baseline predictions used by the next two. Only aggregate metrics belong in Git.

```sh
python experiments/credit_stress.py DATA SCORER
python experiments/evaluate_shift.py DATA SCORER
python experiments/credit_bridge.py DATA SCORER
```

Rule: keep a change only if it beats the current model on **both** windows (no tuning to one window, no IDs, no leaderboard).
Credit windows: train to 2024-11 / check 2025-05-31, and train to 2025-05 / check 2025-11-30.
Fraud windows: check Dec 2025–Feb 2026 and Mar–May 2026, training only on payments (and labels) before each window.

## Credit: the cash-flow model stays (nothing beat it on both windows)
| Variant | May 2025 | Nov 2025 | Verdict |
|---|---|---|---|
| **Cash-flow model (current)** | **0.6422** | **0.6290** | kept |
| More trees, slower learning | 0.6399 | 0.6263 | worse |
| Deeper trees | 0.6369 | 0.6253 | worse |
| LightGBM | 0.6429 | 0.6246 | mixed |
| Average of current + LightGBM | 0.6433 | 0.6244 | mixed |
| Average of 4 models | 0.6415 | 0.6292 | mixed |
| Training from 2024-03 (more history) | 0.6389 | 0.6245 | worse |
| Recent snapshots weighted more | 0.6470 | 0.6238 | mixed |
| Loss scale fitted on the earlier window | 0.6429 | 0.6298 | +0.001, noise |
| Fixed loss scale 1.05 / 1.10 | 0.6411 / 0.6323 | 0.6370 / 0.6390 | helps one window only: rejected |
| Drop low-importance features (chosen on May) | 0.6451 / 0.6473 | 0.6207 / 0.6318 | unstable: rejected |

## Fraud: weight training by log(amount) (adopted)
| Variant | Dec–Feb | Mar–May |
|---|---|---|
| Unweighted | 0.8563 | 0.8909 |
| **log(amount) weights** | **0.8660** | **0.8939** |
| sqrt(amount) weights | 0.8401 | 0.8982 |

## Bug fixed
`features._prior` summed each card's history as differences of one global running sum, so removing other cards' later
payments changed rounding: the organizers' "later transactions" check failed on 2 of 333,839 scores. Running sums now
restart for every card; all three `check_handover.py` tests pass (replay, later transactions, reaction).

## Credit: four new feature groups (none kept)
| Group added to the cash-flow model | May 2025 | Nov 2025 |
|---|---|---|
| Current (cash-flow) | **0.6422** | **0.6290** |
| Roll behaviour: slips, cures, arrears vs due | 0.6443 | 0.6218 |
| Credit hunger: customer's new accounts, total limit, balance growth | 0.6433 | 0.6232 |
| Liquidity: deposits vs all dues, salary regularity, months since salary, cash spikes | 0.6398 | 0.6252 |
| Sibling distress: other accounts at 90+ or rising | 0.6433 | 0.6242 |
| All four | 0.6371 | 0.6219 |

Ranking skill stays at 0.649–0.652 with every variant; the score moves mostly through the calibration penalty (0.118–0.150),
which shifts with any change. Conclusion: the credit model is on a plateau for this data; further gains here would be noise.

## Credit: monthly hazard blend (adopted, teammate's model)
An equal (pre-set, untuned) blend of the cash-flow classifier with a monthly first-default hazard model, trained on all outcomes observed by the cutoff.

| Check | Cash-flow | Equal blend |
|---|---|---|
| May 2025, all accounts | 0.6422 | 0.6423 |
| Nov 2025, all accounts (kit validation) | 0.6290 | **0.6309** |
| Nov 2025, unseen customers | 0.6984 | **0.7148** |
| May 2025, unseen customers | 0.6262 | **0.6328** |

Wins all four checks; largest gains on customers never seen, which is what the 14:00 portfolio tests. The stricter
"mature snapshots only" hazard was mixed (May 0.6459, Nov 0.6280) and is not used.
Merged into `real_data_pipeline/handover/train.py` together with the fraud fixes (per-card running sums, log(amount)
weights); the root-level `handover/` upload lacks those fixes, so use `real_data_pipeline/handover/`.
All three `check_handover.py` tests pass.

## Credit robustness: the new portfolio (released 14:00)
The new portfolio is 98% Mass (main 81%), median salary 751 KWD (main 1,293), balances and limits about half, and more
accounts already late (5.6% vs 4.4%). `customer_months.csv` is included, so the main credit model runs (no fallback).
The model's mean predicted risk there is 4.4% (main 3.0%), following the higher lateness.

Honest check on the main data, Nov 2025 validation restricted to customers who look like the new portfolio:

| Nov 2025 check | Accounts | Default rate | Mean predicted | Score | Loss ratio |
|---|---|---|---|---|---|
| All accounts | 23,094 | 3.10% | 2.99% | 0.631 | 0.95 |
| Mass | 18,520 | 3.31% | 3.16% | 0.624 | 0.91 |
| Mass, salary < 1,000 KWD | 6,427 | 3.89% | 3.68% | 0.646 | 1.00 |
| Mass, salary < 1,000 KWD, private sector | 3,953 | 4.30% | 4.24% | 0.652 | 0.99 |

The model ranks and calibrates at least as well on this population as overall, so no robustness-specific change was made:
adapting to the new customers could only risk the original-portfolio score (28 points) for no supported gain.

## Fraud robustness: the new portfolio
Profile of the new portfolio's test payments (June–Nov 2026) against the main test period: amounts about half (median 11.6
vs 20.0 KWD), more foreign (25.5% vs 17.4%) and contactless (26% vs 19%) payments, slightly more 1-hour bursts, the same
device sharing and card novelty. The clearest new signal is **card testing**: payments under 1 KWD are 4x as common
(0.83% vs 0.20%), and payments that follow a tiny one within 24h are 3x as common (0.32% vs 0.11%).

The training labels already contain this pattern: a payment of 2 KWD or more within 24h of a tiny payment on the same card
is fraud 33% of the time (0.27% otherwise). We tested three past-only card-testing features (tiny payments in the last
1h/24h/7d) on both windows, and under a scenario that reweights the validation to the new portfolio's 3x card-testing rate:

| Variant | Dec–Feb | Mar–May | Scenario Dec–Feb | Scenario Mar–May |
|---|---|---|---|---|
| Current fraud model | 0.8681 | 0.8918 | 0.8947 | 0.9032 |
| + card-testing features | 0.8659 | 0.8928 | 0.8941 | 0.9055 |

Mixed on both, so not adopted: the current model already captures card-testing follow-ups through its novelty and speed
features (its scenario scores are higher than its original ones). The fraud model is unchanged for the new portfolio.
