"""Every setting that depends on the organizer's data lives here.

Tomorrow morning: open the real CSVs, then edit FILES and COLUMNS so each
canonical name on the left points at the real column name on the right.
Nothing else in the code should need to change.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "practice"      # change to ROOT / "data" / "real"
OUT_DIR = ROOT / "outputs"
RESULTS_DIR = ROOT / "results"

# File names inside DATA_DIR. Set a value to None if the file does not exist.
FILES = {
    "customers": "customers.csv",
    "accounts": "accounts.csv",
    "history": "account_history.csv",
    "transactions": "transactions.csv",
    "merchants": "merchants.csv",
    "fraud_labels": None,            # None = labels are a column in transactions
    "credit_requests": "credit_requests.csv",
    "fraud_requests": "fraud_requests.csv",
}

# canonical name -> real column name. Edit the right-hand side only.
COLUMNS = {
    "customers": {"customer_id": "customer_id", "age": "age",
                  "tenure_months": "tenure_months", "income_band": "income_band"},
    "accounts": {"account_id": "account_id", "customer_id": "customer_id",
                 "product": "product", "open_month": "open_month"},
    "history": {"account_id": "account_id", "month": "month", "dpd": "dpd",
                "balance": "balance", "limit": "limit", "paid": "paid", "due": "due"},
    "transactions": {"transaction_id": "transaction_id", "card_id": "card_id",
                     "timestamp": "timestamp", "merchant_id": "merchant_id",
                     "amount": "amount", "channel": "channel", "is_fraud": "is_fraud"},
    "merchants": {"merchant_id": "merchant_id", "category": "category"},
    "fraud_labels": {"transaction_id": "transaction_id", "is_fraud": "is_fraud",
                     "label_available_at": "label_available_at"},
    "credit_requests": {"account_id": "account_id", "month": "month"},
    "fraud_requests": {"transaction_id": "transaction_id"},
}

# Columns that are identifiers: always read as strings (keeps leading zeros)
# and never allowed as model features.
ID_COLUMNS = {"customer_id", "account_id", "card_id", "transaction_id", "merchant_id"}

# ---- Credit task rules (confirm against the Technical Appendix) ----
DEFAULT_DPD = 90          # "90+ days past due"
HORIZON_MONTHS = 6        # "in the next six months"
EXCLUDE_ALREADY_DEFAULTED = True   # drop snapshots already at 90+ DPD

# ---- Fraud task rules (confirm against the Technical Appendix) ----
LABEL_DELAY_DAYS = 30     # used only if labels have no availability time
REVIEW_BUDGET = 0.01      # share of payments the fraud team can review
# "expected_value"        p x amount (default)
# "probability"           p alone (when the score counts frauds, not money)
# "capped_expected_value" p x min(amount, cap): one huge payment can't crowd out
#                         the queue. Cap = AMOUNT_CAP_QUANTILE of training amounts.
#                         Teammate's idea (P3); evidence mixed, pick from the Appendix.
QUEUE_RANKING = "expected_value"
AMOUNT_CAP_QUANTILE = 0.95

# ---- Uncertainty (P4): bootstrap draws behind the ± shown by run.py evaluate ----
BOOTSTRAP_DRAWS = 200
BOOTSTRAP_BLOCK_DAYS = 7   # fraud resamples whole 7-day blocks (payments cluster in time)

# ---- Validation ----
HOLDOUT_CUSTOMER_SHARE = 0.15   # customers never seen in training (robustness)
RANDOM_SEED = 42

# ---- Submission format (copy from the official sample submissions) ----
SUBMISSION = {
    "credit": {"file": "credit_submission.csv",
               "id_cols": ["account_id", "month"], "score_col": "probability"},
    "fraud": {"file": "fraud_submission.csv",
              "id_cols": ["transaction_id"], "score_col": "probability"},
}
# Optional: paths to the official sample submissions, used by the validator.
SAMPLE_SUBMISSIONS = {"credit": None, "fraud": None}
