"""Prepare the public manifest and private questions. Never publish gsm_inputs.json."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from urllib.request import urlopen

REV = "3101c7d5072418e28b9008a6636bde82a006892c"
SOURCE = f"https://raw.githubusercontent.com/openai/grade-school-math/{REV}/grade_school_math/data/test.jsonl"
SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
SEED = "phasemoe-t8-gsm-v1"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(data, folder):
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("GSM8K source SHA-256 mismatch")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != 1319:
        raise ValueError("Unexpected test set size")
    indexes = sorted(range(len(rows)), key=lambda i: digest(f"{SEED}:{i}"))[:128]
    samples, questions = [], {}
    for i in indexes:
        item = rows[i]
        key = f"gsm8k-test-{i:04d}"
        gold = str(Fraction(item["answer"].rsplit("####", 1)[1].replace(",", "").strip()))
        samples.append(dict(id=key, index=i, question_sha256=digest(item["question"]), gold=gold))
        questions[key] = item["question"]
    manifest = dict(source=SOURCE, revision=REV, source_sha256=SHA, split="test",
                    selection=f"First 128 ascending SHA256 of UTF-8 '{SEED}:<zero-based index>'",
                    samples=samples)
    folder.mkdir(parents=True, exist_ok=True)
    for filename, obj in (("gsm_manifest.json", manifest), ("gsm_inputs.json", questions)):
        (folder / filename).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="Use local test.jsonl instead of pinned download")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    raw = args.source.read_bytes() if args.source else urlopen(SOURCE, timeout=30).read()
    prepare(raw, args.out)

