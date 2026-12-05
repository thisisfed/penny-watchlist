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


class NewCandidates(unittest.TestCase):
    def test_hma_tracks_a_straight_line(self):
        a = np.arange(100, dtype=float)
        self.assertAlmostEqual(S.hma(a, 16)[-1], 99 - 2 / 3, places=6)   # lag on a line: 1/3 - 1 = -2/3

    def _one_stock(self, earn_on_gap: bool):
        idx = pd.bdate_range("2020-01-01", periods=400)
        c = np.linspace(50, 80, 400)
        o, h, l, v = c.copy(), c * 1.01, c * 0.99, np.full(400, 1e6)
        g = 300
        o[g], c[g], h[g], l[g], v[g] = c[g - 1] * 1.08, c[g - 1] * 1.12, c[g - 1] * 1.13, c[g - 1] * 1.07, 5e6
        c[g + 1:] = c[g + 1:] + (c[g] - c[g + 1]) + 2
        o[g + 1:], h[g + 1:], l[g + 1:] = c[g + 1:], c[g + 1:] * 1.01, c[g + 1:] * 0.99
        mk = lambda a: pd.DataFrame({"AAA": a, "SPY": np.linspace(300, 400, 400)}, idx)
        D = {"Open": mk(o), "High": mk(h), "Low": mk(l), "Close": mk(c), "Volume": mk(v)}
        elig = pd.DataFrame({"AAA": True}, idx)
        S.EARN = {"AAA": {"dates": [idx[g - 1].strftime("%Y-%m-%d") if earn_on_gap else idx[100].strftime("%Y-%m-%d")]}}
        return S.peg_events(D, elig, idx)[0], g

    def test_peg_needs_an_earnings_date(self):
        pos, g = self._one_stock(True)
        self.assertEqual(pos, [("AAA", g + 1, g + 41)])
        pos, _ = self._one_stock(False)
        self.assertEqual(pos, [])
