# Improvement tests (official scorer, two time windows)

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

## Credit: monotone constraints (rejected)
`experiments/credit_monotone.py`. Pre-set directions (risk up with lateness/utilisation, down with repayment) on both halves of the blend.

| Check | Current | Monotone |
|---|---|---|
| May 2025, all accounts | **0.6423** | 0.6421 |
| May 2025, unseen customers | **0.6328** | 0.6288 |
| Nov 2025, all accounts | **0.6309** | 0.6282 |
| Nov 2025, unseen customers | **0.7148** | 0.7064 |

Wins 0/4; Nov difference 95% interval [-0.0211, +0.0064]. Rejected.

## Credit: fallback model when customer_months.csv is missing (adopted)
`experiments/credit_nocm.py`. Without the banking file the current blend sees blank banking features it never trained on:
Nov 2025 drops to 0.42 and the mean prediction is ~30% low. The fallback is the same blend trained with the banking data
treated as absent. Scored with customer_months missing at prediction time:

| Check | Current (blank banking) | Fallback |
|---|---|---|
| May 2025, all accounts | 0.4284 | **0.4827** |
| May 2025, unseen customers | 0.4469 | **0.5075** |
| Nov 2025, all accounts | 0.4249 | **0.4775** |
| Nov 2025, unseen customers | 0.4848 | **0.5476** |

Wins 4/4; Nov difference 95% interval [+0.0274, +0.0601]; loss error 0.380 -> 0.145, mean p 0.0314 vs rate 0.0310.
Trained with `python handover/train.py data --task credit_nocm` (writes only models/credit_nocm.joblib). predict.py uses it
only when customer_months.csv is missing or empty; main-data credit output is byte-identical; all three check_handover tests pass.

## Credit: calibration of the blend, fitted out-of-fold on training data (all rejected)
`experiments/credit_calibrate.py`. Run on the user's laptop (scikit-learn 1.8.0, so "current" reads 0.6313 not 0.6309).
The scorer's calibration term is 10 equal-count groups by p, |sum exposure x (p - y)| per group / actual loss; max possible gain
from perfect calibration on Nov 2025 is about +0.024.

| Variant | May all | May unseen | Nov all | Nov unseen | Nov skill / lce |
|---|---|---|---|---|---|
| Current | 0.6405 | 0.6275 | 0.6313 | 0.7162 | 0.6533 / 0.112 |
| Isotonic | 0.6252 | 0.6175 | 0.6226 | 0.7072 | 0.6399 / 0.090 |
| Platt | 0.6407 | 0.6275 | 0.6303 | 0.7170 | 0.6533 / 0.117 |
| Centered isotonic (order kept) | 0.6357 | 0.6296 | 0.6319 | 0.7179 | 0.6533 / 0.109 |

Isotonic ties cost ranking (the scorer treats tied p as one block). Platt 3/4, centered 3/4 with Nov interval [-0.0013, +0.0039]:
noise. Calibration is exhausted as a lever.

## Credit: blend weight / form chosen on training data (all rejected)
`experiments/credit_blendweight.py`. Out-of-fold best weight jumped between windows (0.2, 0.3, 0.8, 0.6).

| Variant | May all | May unseen | Nov all | Nov unseen |
|---|---|---|---|---|
| Current 50/50 | 0.6405 | 0.6275 | 0.6313 | 0.7162 |
| OOF weight | 0.6378 | 0.6249 | 0.6263 | 0.7147 |
| Logit average | 0.6395 | 0.6267 | 0.6312 | 0.7161 |
| Rank blend | 0.6405 | 0.6247 | 0.6305 | 0.7168 |

## Credit: within-snapshot relative-position features (rejected)
`experiments/credit_relative.py`. Percentile of 14 key features within the snapshot and within product.

| Variant | May all | May unseen | Nov all | Nov unseen |
|---|---|---|---|---|
| Current | 0.6405 | 0.6275 | **0.6313** | **0.7162** |
| Relative | **0.6422** | **0.6319** | 0.6310 | 0.7134 |

2/4; Nov interval [-0.0061, +0.0092]. Rejected. Final credit model: the 50/50 blend plus the customer_months fallback.

## Credit: new model families and a near-miss label, Nov 2025 screen (all failed)
Screened on the two Nov 2025 checks first (an idea must win both before the full four).

| Variant | Nov all | Nov unseen | Nov skill / lce |
|---|---|---|---|
| Current 50/50 blend | **0.6313** | **0.7162** | 0.6533 / 0.112 |
| + ExtraTrees, equal thirds (ExtraTrees alone 0.5953) | 0.6301 | 0.7130 | 0.6492 / 0.098 |
| + 60+ DPD near-miss classifier (`credit_aux.py`) | 0.6294 | 0.7104 | 0.6527 / 0.119 |
| + logistic regression, equal thirds (`credit_logreg.py`; alone 0.5258) | 0.6086 | 0.6820 | 0.6380 / 0.154 |

76% of accounts reaching 60+ go on to 90+, so the near-miss label adds little new signal. Weaker model families dilute
the ranking. Final credit model: the 50/50 blend plus the customer_months fallback.
| + feature-bagged classifier half (5 seeds, max_features 0.5; `credit_bag.py`) | 0.6287 | 0.7162 | 0.6539 / 0.129 |

Bagging failed the screen (1/2, Nov interval [-0.0070, +0.0040]). 12 variants tested on Dec 12; none beat the blend.

## Credit: overdue specialist from the `credit-stress` branch (adopted for submission)
Scores are from that branch's log (commit 76d3b65, scripts `credit_stress.py` and `roll_check.py`); not re-scored here.

| Model | May all | May unseen | Nov all | Nov unseen |
|---|---|---|---|---|
| Team blend | 0.6423 | 0.6328 | 0.6309 | 0.7148 |
| **Blend + overdue specialist (accounts 1-89 DPD)** | **0.6454** | **0.6413** | **0.6327** | **0.7177** |

Wins 4/4; Nov interval [-0.0025, +0.0063]. Merged on `claude/credit-overdue-merge` with the hardened predict.py and the
customer_months fallback. Checked on the laptop kit: only the 1,027 overdue test accounts change, the fallback path is
byte-identical, and all three check_handover tests pass. The later current-account ensemble (fe047ef, Nov 0.6350) was
not taken: its weights were explored on the same windows.
