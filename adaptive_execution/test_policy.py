"""CPU regression tests for the threshold search and the three-trial gate."""

import unittest

from adaptive_execution.policy import choose, fit


def sample(t, d, f, seed):
    times = {"B": {"wall": [100.0]}, "F": {"wall": [f]}}
    if d is not None:
        times["D"] = {"wall": [d]}
    return {"t": t, "kind": "random", "seed": seed, "timing": {"samples_us": times}}


class PolicyTest(unittest.TestCase):
    def test_recovers_each_interval(self):
        rows = [
            sample(t, d, f, seed)
            for seed in (3, 7, 12)
            for t, d, f in ((1, 60, 90), (8, 130, 80), (64, None, 110))
        ]
        rule = fit(rows, "")["rule"]
        self.assertEqual([choose(t, rule) for t in (1, 8, 64)], ["D", "F", "B"])

    def test_no_repeatable_win_keeps_grouped(self):
        rows = [sample(1, d, 100, seed) for seed, d in enumerate((90, 91, 98))]
        rule = fit(rows, "")["rule"]
        self.assertEqual(choose(1, rule), "B")
