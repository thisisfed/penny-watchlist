import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import strategies as S  # noqa: E402


def planted():
    D, irx = S.mock()
    rng = np.random.default_rng(5)
    C = D["Close"]
    n = len(C)
    r = np.log(C).diff().fillna(0).to_numpy().copy()
    for j in range(C.shape[1] - 1):
        for s0 in range(0, n, 378):
            r[s0:s0 + 378, j] += rng.normal(0, 0.0012)
    k = pd.DataFrame(50 * np.exp(np.cumsum(r, 0)), C.index, C.columns) / C
    for key in ("Open", "High", "Low", "Close"):
        D[key] = D[key] * k
    return D, irx


class Harness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore")
        S.BOOT = 300
        cls.random = S.run(*S.mock(), [])
        cls.planted = S.run(*planted(), [])

    def test_random_data_has_no_winner(self):
        self.assertFalse([k for k, v in self.random.items() if v["tier"] == "works"])

    def test_planted_momentum_is_found(self):
        self.assertEqual(self.planted["mom"]["tier"], "works")

    def test_every_candidate_reports(self):
        self.assertEqual(set(self.random), {c["id"] for c in S.CANDIDATES})
        for v in self.random.values():
            self.assertIn("live", v)
            self.assertEqual(len(v["checks"]), 4)

    def test_costs_cut_returns(self):
        dec = list(range(260, 3000, 21))
        O = pd.DataFrame({"A": np.ones(3100)}); C = O.copy()
        r, _, _ = S.periodic(dec, lambda d: ["A"], O, C, np.zeros(3100), 0.001)
        self.assertAlmostEqual(r[0], -0.001)
        self.assertAlmostEqual(r[1], 0.0)


if __name__ == "__main__":
    unittest.main()
