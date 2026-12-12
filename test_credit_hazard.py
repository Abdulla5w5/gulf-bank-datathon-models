import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from credit_hazard import fit_hazard, predict_hazard


class HazardTests(unittest.TestCase):
    def test_training_excludes_reserved_owners_post_default_and_unobserved_months(self):
        cd = Mock()
        cd.months = ["2024-06-30", "2024-07-31", "2024-08-31", "2024-09-30"]
        cd.t.side_effect = cd.months.index
        cd.acc = pd.DataFrame({"customer_id": ["a", "b", "held"]})
        cd.D = np.array([[0, 90, 90, 90], [0, 30, 90, 90], [0, 0, 0, 90]])
        cd.alive.side_effect = lambda t: cd.D[:, t] < 90
        cd.features.side_effect = lambda t, cashflow: pd.DataFrame({
            "dpd": cd.D[:, t],
            "product": ["card"] * 3,
            "employer_type": ["private"] * 3,
            "segment": ["mass"] * 3,
        })
        with patch("credit_hazard.make_model") as factory:
            fit_hazard(cd, "2024-08-31", held={"held"})
        x, y = factory.return_value.set_params.return_value.fit.call_args.args
        np.testing.assert_array_equal(x[:, -1], [1, 1, 2, 1])
        np.testing.assert_array_equal(y, [1, 0, 1, 1])
        self.assertEqual(cd.features.call_count, 2)

    def test_default_probability_is_one_minus_survival(self):
        model = Mock()
        model.predict_proba.side_effect = lambda x: np.column_stack((1 - x[:, -1] / 10, x[:, -1] / 10))
        bundle = dict(model=model, cols=["dpd"], cats=[], levels={})
        p = predict_hazard(bundle, pd.DataFrame({"dpd": [0, 30]}))
        np.testing.assert_allclose(p, [1 - np.prod(1 - np.arange(1, 7) / 10)] * 2)


if __name__ == "__main__":
    unittest.main()
