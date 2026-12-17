"""CPU regression tests for the paired scoring and timing checks."""
from copy import deepcopy
import unittest

from t8_parity.analyze import score_pair
from t8_parity.fixed_stats import compare, extract, digest
from t8_parity.waves import decompose


class Analysis(unittest.TestCase):
    def test_math_pairing(self):
        def cohort(results):
            return [dict(id=i,input_hash=str(i),correct=y,finish="stop",tokens=[y],
                         prediction=str(y),error=None) for i,y in enumerate(results)]
        a,b = cohort([1,0,0,0,0,0,0]), cohort([1]*7)
        result = score_pair(a,b)
        self.assertEqual((result["gains"],result["losses"]), (6,0))
        self.assertEqual(result["mcnemar_two_sided"],2/64)
        self.assertEqual(score_pair(a,a)["mcnemar_two_sided"],1)
        b[0]["input_hash"] = "different"
        with self.assertRaises(ValueError):
            score_pair(a,b)

    def test_replay(self):
        ids = [9]*18
        ref = dict(request_digest="q",requests=[dict(id="a",tokens=ids)])
        request = dict(id="a", tokens=ids.copy(), error=None, finish="length",
                       arrivals_ms=list(range(18)), logprobs=[{"9":-.5,"7":-.5} for _ in ids])
        a = dict(request_digest="q", reference_digest=digest([ids]), scores=True,
                 metrics={"failures":0}, requests=[request])
        b = deepcopy(a)
        b["requests"][0]["logprobs"][1]["9"] = -.75
        l,gap = extract(a,ref)
        r,_ = extract(b,ref)
        self.assertEqual(gap,1.)
        result = compare(l,r)
        self.assertEqual(result["disjoint_argmax"],0)
        self.assertEqual(result["max_abs_nats"],.25)
        b["requests"][0]["tokens"][0] = 7
        with self.assertRaises(ValueError):
            extract(b,ref)

    def test_partition(self):
        sample = dict(concurrency=2,seconds=.101,metrics={"failures":0},
                      requests=[dict(start_ms=i,sent_ms=i,error=None,finish="length",
                          expected=32,arrivals_ms=list(range(10,42))) for i in (0,1,53,54)])
        waves, split = decompose(sample,2)
        self.assertEqual([r["width"] for r in waves],[2,2])
        self.assertEqual(split,dict(opening_ms=33,streaming_ms=62,finish_ms=6,wall_ms=101))
        sample["requests"][-1].update(start_ms=1,sent_ms=1)
        with self.assertRaises(ValueError):
            decompose(sample,2)
