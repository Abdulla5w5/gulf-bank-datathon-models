import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

from credit_experiment import split_cohorts, training_months
from score_portfolio import FILES, prepare_data, verify, score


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


class PortfolioTests(unittest.TestCase):
    def test_zip_reads_only_required_files_and_preserves_ids(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "new.zip"
            with ZipFile(source, "w") as archive:
                for name in FILES:
                    archive.writestr("new/data/" + name, "account_id\n009\n001\n")
                archive.writestr("new/data/unused.csv", "unrelated")
            data = prepare_data(source, folder)
            self.assertFalse((folder / "unused.csv").exists())
            out = folder / "credit_submission.csv"
            out.write_text("account_id,p_default\n009,0.2\n001,0.9\n")
            self.assertEqual(verify(data, out, None), 2)
            for body in ("001,0.2\n009,0.9", "009,NaN\n001,0.2", "009,0.2", "009,1.01\n001,0.1"):
                out.write_text("account_id,p_default\n" + body + "\n")
                with self.assertRaises(ValueError):
                    verify(data, out, None)

    def test_no_mixed_portfolio_folders(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "mixed.zip"
            with ZipFile(source, "w") as archive:
                for name in ("main", "new"):
                    archive.writestr(name + "/credit_test_accounts.csv", "account_id\nA\n")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                prepare_data(source, folder)

    def test_failed_run_preserves_previous_export(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            previous = folder / "credit_submission.csv"
            previous.write_text("previous")
            source = folder / "incomplete.zip"
            with ZipFile(source, "w") as archive:
                archive.writestr("credit_test_accounts.csv", "account_id\nA\n")
            with self.assertRaisesRegex(ValueError, "accounts.csv"):
                score(source, folder)
            self.assertEqual(previous.read_text(), "previous")


if __name__ == "__main__":
    unittest.main()
