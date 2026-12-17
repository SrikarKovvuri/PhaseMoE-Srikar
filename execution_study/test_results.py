"""CPU gates for the saved comparisons. Run python -m unittest execution_study.test_results."""

import copy
import unittest
from collections import defaultdict
from unittest.mock import patch

from . import reduce as audit


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = list(audit.records("h100"))

    def check(self, raw):
        with patch.object(audit, "records", return_value=iter(raw)):
            audit.process("h100", defaultdict(lambda: defaultdict(list)), [])

    def test_missing_or_duplicated(self):
        for recs in (self.raw[:-1], self.raw[:2] + self.raw[3:], self.raw[:3] + self.raw[2:]):
            with self.assertRaises((AssertionError, KeyError)):
                self.check(recs)

    def test_timing_route_tile_and_correctness(self):
        for change in range(6):
            rows = copy.deepcopy(self.raw)
            a = next(x for x in rows if x.get("case") == "trace64")
            if change == 0:
                a["timing"][1].pop("direct/0")
            elif change == 1:
                a["ids"][0].reverse()
            elif change == 2:
                a["timing"][0]["direct/0"][0] = float("nan")
            elif change == 3:
                rows[1]["chosen"]["builder"] = 9
            elif change == 4:
                a["checks"]["builder/0"][1][0] = 0.05
            else:
                a["sg_path"] = "pairwise"
            with self.assertRaises((AssertionError, KeyError)):
                self.check(rows)

    def test_no_false_grouping(self):
        self.assertEqual(audit.label(8, 256, 16), "single_cta")
        self.assertEqual(audit.label(2, 256, 16), "pairwise")
        self.assertNotIn("implicit", audit.methods(7))
        self.assertNotIn("builder", audit.methods(9))
        self.assertNotIn("free", audit.methods(8))

    def test_complete_remote(self):
        self.check(self.raw)
