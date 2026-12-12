import unittest

import pandas as pd

from credit_experiment import split_cohorts, training_months


class CreditSplitTests(unittest.TestCase):
    def test_sixth_month_end_must_have_arrived(self):
        months = pd.date_range("2024-06-30", "2025-12-31", freq="ME").strftime("%Y-%m-%d").tolist()
        self.assertEqual(training_months(months, "2025-11-30")[-1], "2025-05-31")
        self.assertEqual(training_months(months, "2025-11-29")[-1], "2025-04-30")
        months.remove("2025-08-31")
        with self.assertRaisesRegex(ValueError, "Incomplete monthly history"):
            training_months(months, "2025-11-30")

    def test_all_accounts_and_snapshots_for_reserved_owner_excluded(self):
        owners = pd.Series({"A": "held", "B": "held", "C": "other"})
        train = pd.DataFrame({"account_id": ["B", "C", "A", "B", "C"]})
        valid = pd.DataFrame({"account_id": ["C", "A", "B"]})
        for stage in ("development", "unseen_customers"):
            fitted, tested = split_cohorts(train, valid, owners, {"held"}, stage)
            self.assertEqual(fitted.account_id.tolist(), ["C", "C"])
            self.assertEqual(tested.account_id.tolist(), ["A", "B"] if stage == "unseen_customers" else ["C"])

    def test_missing_ownership_fails(self):
        unknown = pd.DataFrame({"account_id": ["A"]})
        with self.assertRaisesRegex(ValueError, "missing account-to-customer link"):
            split_cohorts(unknown, unknown, pd.Series({"B": "owner"}), set(), "unseen_customers")


if __name__ == "__main__":
    unittest.main()
