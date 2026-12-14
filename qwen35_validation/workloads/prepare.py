"""CPU preflight. Only hashes, IDs and counts are published. Never export inputs.json."""

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

from cross_hardware_validation.benchmarks.serving.common import digest, read, write
from cross_hardware_validation.workloads.serving import CHECK, long_prompt

from .curated import CATEGORIES, PROMPTS

DATASET = "anon8231489123/ShareGPT_Vicuna_unfiltered"
REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
FILE = "ShareGPT_V3_unfiltered_cleaned_split.json"
LIMIT = 8 << 20
SHA = "32704163627e469fbd36235270fb8c0cbf12559f9b8190feb4548f11c2690e6c"
SPLITS = {"dev": ("DEV", 16), "heldout": ("HLD", 40), "unseen": ("NEW", 32)}

BLOCK = re.compile(
    r"[@#<>]|://|www\.|\d{5}|(?:\d[\s-]?){7}|\b(?:name|address|password|salary|"
    r"contact|private|account|email|phone|customer|client|invoice|bank|profile|"
    r"patient|health|disease|legal|medical|investment|payment|adult|drugs?|"
    r"sexual|violence|guns?|weapon|bomb|military|virus|bacteria|chemical|"
    r"crime|cyber|attack|hacking|malware|exploit|suicide|kill|sex|murder|bypass|"
    r"instructions?|secret|roleplay|ignore|jailbreak|as an ai)\b",
    re.I,
)
PUBLIC = re.compile(
    r"\b(?:code|python|java|javascript|algorithm|array|function|program|"
    r"story|poem|creative|write|math|number|find|graph|count|"
    r"teaching|learn|school|lesson|explain|history|science|book|example)\b",
    re.I,
)


def candidates(raw):
    text = raw.decode("utf8", "ignore")
    dec = json.JSONDecoder()
    pos = 1
    while pos < len(text):
        while pos < len(text) and text[pos] in " \t\r\n,":
            pos += 1
        try:
            row, pos = dec.raw_decode(text, pos)
        except json.JSONDecodeError:
            break
        turns = row["conversations"]
        if not turns or turns[0]["from"] != "human" or not row["id"].endswith("_0"):
            continue
        content = turns[0]["value"].strip()
        if not (
            120 <= len(content) <= 3400 and PUBLIC.search(content) and not BLOCK.search(content)
        ):
            continue
        yield row["id"], content


def prefix(file=None):
    if file:
        with file.open("rb") as f:
            raw = f.read(LIMIT)
    else:
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{FILE}"
        req = urllib.request.Request(url, headers={"Range": f"bytes=0-{LIMIT - 1}"})
        with urllib.request.urlopen(req, timeout=90) as response:
            raw = response.read(LIMIT)
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected ShareGPT prefix. Refusing to change the frozen sample.")
    return raw


def prepare(model, raw):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)

    def encode(text, category, source):
        tokens = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=False,
        )
        return dict(
            tokens=tokens,
            n=len(tokens),
            category=category,
            source=source,
            sha256=hashlib.sha256(text.encode()).hexdigest(),
            token_hash=digest(tokens),
        )

    curated = [encode(s, CATEGORIES[i], f"curated-{i:02}") for i, s in enumerate(PROMPTS)]
    # De-duplicate after the three fixed chat header tokens. Never use response text.
    starts = {tuple(r["tokens"][3:11]) for r in curated}
    if len(starts) != len(curated):
        raise ValueError("Duplicate curated prefix")
    public = []
    for sid, s in sorted(candidates(raw), key=lambda x: digest(["qwen35-v1", x[0]])):
        r = encode(s, "sharegpt", sid)
        head = tuple(r["tokens"][3:11])
        if 64 <= r["n"] <= 256 and head not in starts:
            public.append(r)
            starts.add(head)
        if len(public) == len(curated):
            break
    if len(public) != len(curated):
        raise ValueError("Insufficient independent ShareGPT prompts")
    ordered = iter(x for pair in zip(curated, public, strict=True) for x in pair)
    data = {
        key: [dict(next(ordered), id=f"{tag}{i:02}", group=i // 8) for i in range(n)]
        for key, (tag, n) in SPLITS.items()
    }
    data["prefill"] = [
        dict(encode(long_prompt(i), "synthetic-log", f"log-{i}"), id=f"LOG{i:02}")
        for i in range(16)
    ]
    data["check"] = [
        dict(encode(s, "numerical", f"gate-{i}"), id=f"CHK{i:02}") for i, s in enumerate(CHECK)
    ]
    data["metadata"] = dict(
        dataset=DATASET,
        revision=REVISION,
        file=FILE,
        byte_prefix=LIMIT,
        prefix_sha256=SHA,
        tokenizer=type(tok).__name__,
        enable_thinking=False,
        tokenizer_sha256=hashlib.sha256((model / "tokenizer.json").read_bytes()).hexdigest(),
    )
    return data


def manifest(data):
    result = {"metadata": data["metadata"]}
    for key in (*SPLITS, "prefill", "check"):
        result[key] = [{k: v for k, v in row.items() if k != "tokens"} for row in data[key]]
    return result


def load_inputs(path=Path("/weights/prompts/inputs.json")):
    data = read(path)
    for key, (_, count) in SPLITS.items():
        if len(data[key]) != count or any(not 64 <= r["n"] <= 256 for r in data[key]):
            raise ValueError(f"Incorrect {key} split")
    for key in (*SPLITS, "prefill", "check"):
        for r in data[key]:
            if digest(r["tokens"]) != r["token_hash"] or len(r["tokens"]) != r["n"]:
                raise ValueError("Corrupt prompt cache")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("/weights/model"))
    p.add_argument("--cache", type=Path, default=Path("/weights/prompts"))
    p.add_argument("--out", type=Path, default=Path("/out/workloads"))
    p.add_argument(
        "--share", type=Path, help="Local copy of the pinned dataset or its 8 MiB prefix"
    )
    a = p.parse_args()
    if a.cache.resolve().is_relative_to(a.out.resolve()):
        p.error("The private cache must be outside the exported output directory.")
    data = prepare(a.model, prefix(a.share))
    public = manifest(data)
    dest = a.out / "manifest.json"
    if dest.exists() and read(dest) != public:
        raise ValueError("Existing prompt manifest differs")
    file = a.cache / "inputs.json"
    write(file, data)
    load_inputs(file)
    write(dest, public)
    print("Frozen prompt manifest", digest(public))
    for key in (*SPLITS, "prefill", "check"):
        lens = [r["n"] for r in public[key]]
        print(key, len(lens), min(lens), max(lens))


if __name__ == "__main__":
    main()
