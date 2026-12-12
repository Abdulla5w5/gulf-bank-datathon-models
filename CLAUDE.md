# Gulf Bank Datathon 2026: credit early-warning (focus: CREDIT ONLY)

Goal: first place. Work only on the credit task unless the user says otherwise.
Read this file and `real_data_pipeline/experiments/RESULTS.md` before proposing any credit change.
Last updated: 2026-12-12 (portfolio day). Deadlines, Kuwait time (UTC+3): new portfolio 14:00, last upload and code freeze 16:00.

## Where the live code is
- Branch with all current credit work: `claude/eloquent-bardeen-qxji99` (not yet merged to main).
  Use `real_data_pipeline/handover/` (features.py, train.py, predict.py, NOTES.md). The root-level `handover/` is stale.
- `credit_model/` is the old practice-data package: do not use it for scoring.
- Competition data, the organizers' scorer (`tools/ds_scoring.py`) and `tools/check_handover.py` are NOT in this repo.
  They are on the team's machines (user's laptop kit, and the teammate's workspace `~/gulfbank_ds_kit`).
  A cloud session cannot score anything: write the experiment script with a `--screen` option, the user runs it
  and pastes the output back. Never guess a score.
- scikit-learn version matters: retrain saved models in the workspace whose version matches the one they were saved
  with (laptop has 1.8.0, so laptop scores read 0.6313 where the kit reads 0.6309).

## How credit is scored (28 pts + 4 pts robustness)
- Score = prevalence-adjusted average precision (ranking skill) x penalty for expected-loss calibration over
  10 equal-count groups by p (|sum exposure x (p - y)| per group / actual loss). Tied p values count as one block.
- Robustness: 4 pts x the lower credit score across portfolios (includes the new 14:00 portfolio).
- Submission: `credit_submission.csv` with `account_id,p_default`. Final training may use snapshots through 2025-11-30.

## Current final model (frozen unless something wins 4/4)
Equal, pre-set 50/50 blend of the cash-flow classifier and the monthly first-default hazard model,
plus a fallback `models/credit_nocm.joblib` used only when `customer_months.csv` is missing or empty.
| Check | Score |
|---|---|
| May 2025, all accounts | 0.6423 |
| May 2025, unseen customers | 0.6328 |
| Nov 2025, all accounts (kit validation) | 0.6309 |
| Nov 2025, unseen customers | 0.7148 |
Fallback, with customer_months missing: Nov all 0.4249 -> 0.4775, wins 4/4. Main-data output is byte-identical.

## Rule for accepting a change (non-negotiable)
1. Evaluate with the official scorer on all four checks: May 2025 and Nov 2025, all accounts and unseen customers
   (train to 2024-11 -> check 2025-05-31; train to 2025-05 -> check 2025-11-30).
2. Keep a change only if it wins all four. Also report the paired 95% interval on Nov; an interval crossing 0 is noise.
3. Never tune on the window you report; never use IDs or row order; never judge by the leaderboard (30% of test only).
4. Any weight, scale or hyperparameter is fixed in advance or chosen on training data only.
5. Log every result, kept or rejected, in `RESULTS.md` with its script in `real_data_pipeline/experiments/`.

## What is already known (do not repeat)
Ranking skill is flat at 0.649-0.653 for every variant. Rejected:
- Model changes: more trees/slower learning, deeper trees, LightGBM, model averages, monotone constraints (0/4).
- Data changes: longer history from 2024-03, recency weighting, "mature snapshots only" hazard, feature dropping.
- Features: roll behaviour, credit hunger, liquidity, sibling distress, within-snapshot relative position (2/4).
- Calibration (fitted out-of-fold): isotonic (ties cost ranking), Platt (3/4), centered isotonic (3/4, noise);
  fixed loss scale 1.05/1.10. Max possible gain from perfect calibration on Nov was ~+0.024. Calibration is exhausted.
- Blend form: out-of-fold weight (unstable 0.2-0.8), logit average, rank blend.

## Open experiments (on `claude/eloquent-bardeen-qxji99`, results pending)
- `experiments/credit_logreg.py`: logistic regression as a third, equal-weight blend member.
- `experiments/credit_aux.py`: auxiliary 60+ DPD classifier (near-miss signal) mixed into the classifier half.
Run `--screen` (Nov only) first; run all four checks only if the screen wins both Nov checks.

## Final-day checklist (the teammate's workspace, ~/gulfbank_ds_kit)
1. Copy the branch's handover files in; keep existing credit.joblib and fraud.joblib.
2. `python handover/train.py data --task credit_nocm`, then `python handover/predict.py data work`.
3. `python tools/check_handover.py --against ...`: all three tests must PASS.
4. New portfolio: `python handover/predict.py NEW_DIR OUT_DIR`; the stderr note says if the fallback was used.
5. Fill the 14:00 line in `handover/NOTES.md`. The final upload before 16:00 must come from this workspace run.

## Continuous learning protocol (every session)
- Read this file and RESULTS.md first. Do not retry anything in "already known".
- When a change wins 4/4: update "Current final model", retrain, run check_handover, commit models and docs together.
- When it fails: move it into "already known" with its score pattern (e.g. 2/4).
- Commit and push before the session ends; the cloud container is wiped afterwards.
