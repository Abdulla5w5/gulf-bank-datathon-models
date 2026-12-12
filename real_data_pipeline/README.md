# Gulf Bank Datathon 2026: real-data pipeline (team working repo)

The competition data and the organizers' kit (`tools/`, `baseline/`) are **not** in this repo. `handover/models/` holds the trained models (scikit-learn 1.10, Python 3.13) that produced the scores below; `train.py` rebuilds them in about a minute.

## Set up
Copy `handover/` into your kit folder so it sits next to `data/` and `tools/` (in the workspace: `~/gulfbank_ds_kit/handover`).

```bash
cd ~/gulfbank_ds_kit
python handover/train.py data --validate      # local check with the official scorer (no upload used)
python handover/train.py data                 # train final models -> handover/models/
python handover/predict.py data work          # writes work/credit_submission.csv and work/fraud_submission.csv
python tools/check_handover.py --against work/credit_submission.csv work/fraud_submission.csv
```

## Files
- `handover/features.py`: credit features at a month-end snapshot (account, customer and monthly banking history) and point-in-time fraud features (card habits, speed, novelty of merchant/country/device, merchant fraud rate from labels already reported).
- `handover/train.py`: training and the honest validation (credit: train ≤ 2025-05-31, check 2025-11-30; fraud: train before 2026-03-01, check Mar–May 2026).
- `handover/predict.py`: the command the organizers run; loads saved models, never trains.

## Baseline to beat (local, official scorer)
| Task | Score | Simple rule |
|---|---|---|
| Credit | 0.611 (skill 0.630, loss error 0.100) | 0.306 (days past due only) |
| Fraud | 0.891 (545 of 943 frauds in 1,341 reviews) | 0.232 (biggest payments first) |

All three handover checks pass (replay, later transactions, reaction).

## Rules for changes
- Every fraud feature may use only earlier payments; run `check_handover.py` after any change.
- Never use IDs or row order as inputs.
- Judge changes with `--validate`, not the leaderboard (it uses only 30% of the test set).
