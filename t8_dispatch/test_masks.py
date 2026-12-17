"""CPU specification for the ballot mapping. No Torch or GPU dependency."""
import json
from pathlib import Path
import unittest


def decode(lo, hi):
    """One 32-bit ballot per half, one byte per token. Empty experts own no tile."""
    if not (0 <= lo < 2**32 and 0 <= hi < 2**32):
        raise ValueError("invalid ballot")
    if not lo and not hi:
        return None, []
    first = lo or hi
    owner = (0 if lo else 32) + (first & -first).bit_length() - 1
    result = []
    for tok in range(8):
        byte = ((lo if tok < 4 else hi) >> (8 * (tok % 4))) & 255
        if byte & (byte - 1):
            raise ValueError("duplicate expert in a token")
        if byte:
            result.append(8 * tok + byte.bit_length() - 1)
    return owner, result


class Mapping(unittest.TestCase):
    def check_slots(self, slots):
        mask = sum(1 << j for j in slots)
        owner, actual = decode(mask & 0xffffffff, mask >> 32)
        self.assertEqual(actual, slots)
        self.assertEqual(owner, slots[0] if slots else None)

    def test_all_token_subsets_and_offsets(self):
        for mask in range(256):
            for offset in range(8):
                self.check_slots([t*8+(t+offset)%8 for t in range(8) if mask & (1<<t)])

    def test_duplicate(self):
        for tok in range(8):
            mask = 129 << (tok*8)
            with self.assertRaises(ValueError):
                decode(mask & 0xffffffff, mask >> 32)

    def test_capture(self):
        path = Path(__file__).resolve().parents[1]/"qwen35_validation/results/capture/cases.jsonl"
        with path.open() as stream:
            for row in map(json.loads,stream):
                buckets = {}
                self.assertEqual(len(row["ids"]), 8)
                for tok, expert_ids in enumerate(row["ids"]):
                    self.assertEqual(len(expert_ids), 8)
                    for j,e in enumerate(expert_ids):
                        self.assertTrue(type(e) is int and 0 <= e < 256)
                        buckets.setdefault(e, []).append(8*tok+j)
                for slots in buckets.values():
                    self.check_slots(slots)


if __name__ == "__main__":
    unittest.main()

