"""Offline checks on the shipped H100 captures. No GPU or cloud access."""
from contextlib import redirect_stdout
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from t8_nsight import analyze


class Replays(unittest.TestCase):
    def test_overlapping_and_nested_launches(self):
        v = analyze.intervals([(1000, 7000), (2000, 4000), (6000, 9000), (11000, 12000)])
        self.assertEqual(v, dict(span_us=11, union_us=9, sum_us=12, gaps_us=2, overlap_us=3))
        with self.assertRaises(ValueError):
            analyze.intervals([(3000, 1000)])

    def test_archives(self):
        root = analyze.OUT
        ledger = json.loads((root/"ledger.json").read_text())
        self.assertEqual({r["label"] for r in ledger}, {"matched", "frozen", "instruments", "east"})
        for row in ledger:
            self.assertEqual(row["state"], "returned")
            self.assertNotIn("call_id", row)
            path = root/(row["label"]+".zip")
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), row["archive_sha256"])
            with ZipFile(path) as z:
                for name in z.namelist():
                    self.assertFalse(name.endswith((".sqlite", ".nsys-rep", ".ncu-rep")))
                    self.assertNotIn(b"MODAL_IDENTITY_TOKEN=", z.read(name))

    def test_rebuild(self):
        root = analyze.OUT
        # Verify bitwise-agreement flags, original held-out hashes, 432 Nsight tags
        # and all GPU node assignments, then compare every field of every CSV.
        with TemporaryDirectory() as folder, patch.object(analyze, "OUT", Path(folder)):
            with redirect_stdout(io.StringIO()):
                analyze.run([root/(name+".zip") for name in ("matched","frozen","instruments","east")])
            self.assertEqual(len(list(Path(folder).glob("*.csv"))), 10)
            for p in Path(folder).glob("*.csv"):
                self.assertEqual(p.read_text(encoding="utf-8"), (root/p.name).read_text(encoding="utf-8"), p.name)

    def test_grouping_intervention(self):
        with (analyze.OUT/"comparisons.csv").open() as f:
            paired = {(r["base"], int(r["active"])): r for r in csv.DictReader(f)
                      if r["mode"]=="full" and r["clock"]=="event" and r["other"]=="Y"}
        for n in (19,54,62):
            for stock in ("A","G"):
                self.assertEqual(int(paired[stock,n]["wins"]), 71)
        for n,delta in [(62,-0.384), (54,14.048), (19,52.032)]:
            self.assertAlmostEqual(float(paired["D",n]["saved_us"]), delta, places=3)

    def test_traces(self):
        for source in ("cupti", "east"):
            with (analyze.OUT/(source+"_windows.csv")).open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),432)
            self.assertEqual(sum(int(r["nodes"]) for r in rows),3456)
            for r in rows:
                self.assertAlmostEqual(float(r["span_us"]),float(r["union_us"])+float(r["gaps_us"]))
                if r["mode"]=="routed":
                    self.assertEqual(int(r["nodes"]),4 if r["arm"] in ("A","A2","C","G") else 3)


if __name__ == "__main__":
    unittest.main()
