"""Offline checks for the local Nsight Compute controls and CSV validation."""
import csv
from hashlib import sha256
from zipfile import ZipFile
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from t8_nsight.analyze import METRICS, OUT
from t8_nsight.local import cases, reduce_csv


class Profiling(unittest.TestCase):
    def test_4060_counters_and_graph_trials(self):
        from t8_nsight.local_results import ROOT, summarize
        tables = summarize()
        for name, rows in zip(("kernels.csv","trials.csv","summary.csv"), tables):
            with (ROOT/name).open(newline="") as f:
                actual = list(csv.DictReader(f))
            self.assertEqual(actual, [{k:str(v) for k,v in row.items()} for row in rows])
        for r in tables[2]:
            expected_mb = r["active"] * 6 * 2**20 / 1e6
            self.assertLess(abs(r["Y_read_MB"]/expected_mb-1),.001)
            self.assertEqual(r["event_speedup_min"]>1.05,r["active"]!=62)

    def test_failed_probes_stop_before_the_benchmark(self):
        path=OUT/"compute"
        records=json.loads((path/"probes.json").read_text())
        self.assertEqual({r["label"] for r in records},{"native","pin2025","capability"})
        for r in records:
            self.assertNotIn("call_id",r)
            raw=path/(r["label"]+".zip")
            self.assertEqual(sha256(raw.read_bytes()).hexdigest(),r["archive_sha256"])
            with ZipFile(raw) as z:
                calls=json.loads(z.read("status.json"))["calls"]
                self.assertNotIn("compute",{step["step"] for step in calls})
                self.assertIn(b"LibraryNotLoaded",z.read("permission.log"))
                if "support.log" in z.namelist():
                    self.assertIn(b"cuInit=0",z.read("support.log"))
                    self.assertIn(b"cuptiProfilerInitialize=999",z.read("support.log"))

    def test_reference_log(self):
        rows=(OUT/"compute/ada_check.log").read_text().splitlines()
        self.assertEqual(rows[-1],"All six local comparisons passed")
        measurements=list(map(json.loads, rows[1:-1]))
        self.assertEqual(len(measurements),6)
        for case in cases():
            active=int(case["name"])
            group=[r for r in measurements if r["active"]==active]
            self.assertEqual([r["arm"] for r in group],["Y","D"])
            self.assertEqual({r["ids_sha256"] for r in group},{case["ids_sha256"]})
            self.assertTrue(all(r["rel_l2"]<.015 for r in group))

    def test_csv_rejects_missing_or_misassigned_kernels(self):
        # Synthetic CSV fixture only. No fixture values leave the temporary directory.
        cols=["Kernel Name", METRICS["grid"], METRICS["read_B"], METRICS["write_B"]]
        rows=[cols,["","","byte","byte"]]
        for _ in range(3):
            for name in ("_expert","_direct"):
                rows.extend([[name,1024,0,0],[name,2048,0,0],["_combine",128,0,0]])
        with TemporaryDirectory() as folder:
            out=Path(folder)
            def save(data):
                with (out/"raw.csv").open("w",newline="") as f:
                    csv.writer(f).writerows(data)
            save(rows)
            reduce_csv(out)
            with (out/"local_counters.csv").open() as f:
                data=list(csv.DictReader(f))
            self.assertEqual(len(data),18)
            self.assertEqual([r["active"] for r in data[::6]],["62","54","19"])
            save(rows[:-1])
            with self.assertRaisesRegex(ValueError,"18 launches"):
                reduce_csv(out)
            rows[2][0]="_direct"
            save(rows)
            with self.assertRaisesRegex(ValueError,"wrong projection"):
                reduce_csv(out)


if __name__=="__main__":
    unittest.main()
