# Organizer kit integration

Keep the organizer kit in a local folder and point the tooling at its data directory. Each teammate can use their organizer-provided copy. Treat account, customer, and transaction identifiers as join keys.

## Model package changes

- Credit inputs are account_months, accounts, customers, and optionally customer_months. Map month_end, derive utilization from balance and principal_or_limit, and use open_date for account history. credit_test_accounts supplies account_id only. Main scoring snapshot is 2026-05-31. Export credit_submission.csv with account_id,p_default.
- Use the kit's credit label builder and scorer. The suggested validation snapshot is 2025-11-30, with training snapshots through 2025-05-31. The last fully labelable snapshot for final training is 2025-11-30.
- Fraud uses txn_id, account_id, ts, amount_kwd and separate fraud_train_labels. Score only requested IDs from fraud_test_ids, using earlier transactions as feature history. Export fraud_submission.csv with txn_id,p_fraud.
- Fraud uses a priority score in [0,1]. Compare probability and expected value under the official scorer. Any mapping of expected value to [0,1] must be fixed using training information and preserve causal scoring. Keep labels and any data-dependent preprocessing within the applicable cutoff. Test that removing later payments leaves earlier scores intact.

## Official checks

- Credit awards 28 points. Skill uses prevalence-adjusted average precision, multiplied by a penalty for expected-loss calibration across ten groups.
- Fraud awards 28 points. Review capacity is floor(0.005 times scored transactions). Net savings subtract 2 KWD per review and are normalized against the perfect queue.
- Robustness awards 4 points times the lower credit score across portfolios and 10 points times the lower fraud score.
- Validate both files with the organizer tools. Final handover must support one command, python predict.py DATA_DIR OUT_DIR.
