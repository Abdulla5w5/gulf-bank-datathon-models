# Gulf Bank Datathon 2026: credit early-warning (focus: CREDIT ONLY)

Goal: first place. Work only on the credit task unless the user says otherwise.
Read this file and `real_data_pipeline/experiments/RESULTS.md` before proposing any credit change.

## Where the live code is
- Use `real_data_pipeline/handover/` (features.py, train.py, predict.py). The root-level `handover/` is stale.
- `credit_model/` is the old practice-data package: do not use it for scoring.
- Competition data and the organizers' kit are NOT in this repo. Without them, no experiment can be run here:
  ask the user for the data (or run on their machine) instead of guessing scores.

## How credit is scored (28 pts + 4 pts robustness)
- Score = prevalence-adjusted average precision (ranking skill) x penalty for expected-loss calibration across ten groups.
- Robustness: 4 pts x the lower credit score across portfolios (includes the unseen-customer portfolio).
- Submission: `credit_submission.csv` with `account_id,p_default`. Main snapshot 2026-05-31.
- Final training may use snapshots through 2025-11-30 (last fully labelable).

## Current best (keep unless beaten)
Equal, pre-set blend of the cash-flow classifier and the monthly first-default hazard model.
| Check | Score |
|---|---|
| May 2025, all accounts | 0.6423 |
| Nov 2025, all accounts (kit validation) | 0.6309 |
| Nov 2025, unseen customers | 0.7148 |
| May 2025, unseen customers | 0.6328 |

## Rule for accepting a change (non-negotiable)
1. Evaluate with the official scorer on BOTH windows:
   train to 2024-11 -> check 2025-05-31, and train to 2025-05 -> check 2025-11-30.
   Also report the unseen-customer checks.
2. Keep a change only if it beats the current best on both windows. One-window wins are rejected as noise.
3. Never tune anything on the window you report; never use IDs or row order; never judge by the leaderboard (30% of test only).
4. Any hyperparameter, weight or scale must be fixed before looking at the check window (pre-set or fitted on an earlier window).

## What is already known (do not repeat)
Ranking skill is flat at 0.649-0.652 for every variant; the score moves mostly through the calibration penalty
(0.118-0.150). Tried and rejected: more trees/slower learning, deeper trees, LightGBM, model averages, longer history
from 2024-03, recency weighting, fixed loss scale 1.05/1.10, feature dropping, and four feature groups
(roll behaviour, credit hunger, liquidity, sibling distress). The "mature snapshots only" hazard was mixed.

## Most promising open directions
Ranked by expected gain. Update this list as results come in.
1. Calibration of the final blend: isotonic / Platt / beta calibration fitted on an earlier window, applied after blending.
2. Calibration by segment (e.g., product type or delinquency bucket), since the penalty is measured across ten groups.
3. Blend weight fixed on the earlier window only (currently 50/50 untuned).
4. Robustness to new portfolios: features that do not depend on long customer history (the unseen-customer score sets the 4 robustness points).

## Continuous learning protocol (do this every session)
- Every experiment, kept or rejected, gets a row in `real_data_pipeline/experiments/RESULTS.md`
  with both window scores and the verdict. Put the script in `real_data_pipeline/experiments/`.
- When a change is adopted: update "Current best" above, retrain via
  `python handover/train.py data --task credit`, run `python tools/check_handover.py`, and commit models + docs together.
- When a direction fails: move it into "What is already known" so no later session retries it.
- Commit and push at the end of every session; the cloud container is wiped afterwards.
