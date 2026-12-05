import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import reversals as rv  # noqa: E402


def bars(closes, vol=1e6, spikes=()):
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    h, l = np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99
    v = np.full(len(c), vol)
    for i, m in spikes:
        v[i] *= m
    return o, h, l, c, v


def crash_then_turn(n_crash=300, extra=()):
    # a year near $10, a slide to ~$2, then a +20% day on 5x volume and a follow-through day
    c = list(np.full(260, 10.0)) + list(np.linspace(10, 2, n_crash - 260)) + [2.0] * 5
    c += [2.4, 2.6] + list(extra)
    k = len(c) - 2 - len(extra)
    return c, k


class Signals(unittest.TestCase):
    def test_trigger_and_confirmation(self):
        c, k = crash_then_turn()
        P = rv.prepare(*bars(c, spikes=[(k, 5)]))
        self.assertTrue(P["trigger"][k])
        self.assertEqual(rv.signals(P, "day1"), [k])
        self.assertEqual(rv.signals(P, "confirmed"), [k + 1])

    def test_no_trigger_without_volume(self):
        c, k = crash_then_turn()
        P = rv.prepare(*bars(c))
        self.assertFalse(P["trigger"].any())

    def test_no_trigger_when_not_crushed(self):
        c = [10.0] * 300 + [9.0] * 5 + [10.0]
        P = rv.prepare(*bars(c, spikes=[(305, 5)]))
        self.assertFalse(P["trigger"].any())

    def test_last_bar_confirmation_is_pending_buy(self):
        c, k = crash_then_turn()
        P = rv.prepare(*bars(c, spikes=[(k, 5)]))
        t = rv.simulate(P, k + 1)
        self.assertEqual((t["status"], t["pending"]), ("pending", "buy"))


class Management(unittest.TestCase):
    def test_trim_then_trailing_stop(self):
        up = [2.8, 3.1, 3.5, 3.8, 4.0, 4.1, 4.0, 2.5, 2.4]   # runs +50%, then collapses
        c, k = crash_then_turn(extra=up)
        P = rv.prepare(*bars(c, spikes=[(k, 5)]))
        t = rv.simulate(P, k + 1)
        self.assertIsNotNone(t["trim"])
        self.assertEqual(t["status"], "closed")
        self.assertEqual(t["why"], "stop")
        # filled at the open after the close that broke the stop
        self.assertEqual(c[t["exit_idx"] - 1], 2.5)
        r = rv.trade_return(t)
        self.assertGreater(r, 0)

    def test_time_stop(self):
        flat = [2.7] * 40
        c, k = crash_then_turn(extra=flat)
        P = rv.prepare(*bars(c, spikes=[(k, 5)]))
        t = rv.simulate(P, k + 1)
        self.assertEqual(t["why"], "time")
        self.assertEqual(t["exit_idx"] - t["entry_idx"], rv.RULES["max_hold"])

    def test_costs_applied(self):
        t = {"entry": 1.0, "exit": 1.0, "trim": None}
        self.assertEqual(rv.trade_return(t), -rv.RULES["cost_pct"])


class Stats(unittest.TestCase):
    def test_verdict_needs_30(self):
        self.assertEqual(rv.verdict({"n": 10}, {"mean": 0}, None)["label"], "Too few trades")

    def test_mock_run_is_json_safe(self):
        b, d = rv.mock_bars()
        res = rv.clean(rv.analyse(b, d))
        import json
        json.dumps(res, allow_nan=False)
        self.assertIn("confirmed", res["variants"])


if __name__ == "__main__":
    unittest.main()
