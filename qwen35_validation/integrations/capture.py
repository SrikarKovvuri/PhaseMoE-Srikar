"""Collect synchronized native BF16 Qwen3.5 groups. Never report serving speed here."""

import argparse
import asyncio
import csv
import gzip
import json
import math
import os
from collections import defaultdict
from pathlib import Path

from .bridge import remaining, start_engine


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    path = Path(path)
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open("r") as f:
        return json.load(f)


def verify(group, outputs, report, raw):
    wanted = {(d, layer) for d in (1, 16, 64, 128) for layer in range(40)}
    cases = report["cases"]
    if len(cases) != len(wanted) or {(r["step"], r["layer"]) for r in cases} != wanted:
        raise RuntimeError("Incomplete reference snapshot grid")
    names = set(outputs)
    if len(names) != 8 or names != {r["id"] for r in group}:
        raise RuntimeError("Request identity mismatch")
    decode = [s for s in raw["steps"] if s["phase"] == "decode"]
    if [s["decode_step"] for s in decode] != list(range(1, 129)):
        raise RuntimeError("Expected 128 synchronized autoregressive forwards")
    for s in decode:
        if s["live"] != 8 or s["executed"] != 8 or set(s["request_ids"]) != names:
            raise RuntimeError("Missing live T8 rows")
        for req, tid in zip(s["request_ids"], s["input_ids"], strict=True):
            if tid != outputs[req][s["decode_step"] - 1]:
                raise RuntimeError("Captured input token does not match its generated prefix")
    if len(raw["rows"]) != len(raw["steps"]) * 40:
        raise RuntimeError("Expected 40 observations per model step")


def rebuild(out, states):
    """Only verified groups enter the index, even after a deadline or failure."""
    all_cases = []
    buckets = defaultdict(lambda: [0, 0, 0, 0, 0])
    for receipt in sorted(out.glob("*_g*.accepted.json")):
        meta = read(receipt)
        tag = meta["tag"]
        report = read(out / f"{tag}.json")
        all_cases.extend(report["cases"])
        raw = read(out / f"{tag}.raw.json.gz")
        for row in raw["rows"]:
            ref = raw["steps"][row["step"]]
            d = ref.get("decode_step")
            period = (
                "prefill" if d is None else "1-16" if d <= 16 else "17-64" if d <= 64 else "65-128"
            )
            for category, ratios in [("all", row), *row["categories"].items()]:
                group_size = (ratios["shared"] + ratios["active"]) // 8
                key = (meta["split"], row["layer"], period, row["live"], group_size, category)
                acc = buckets[key]
                acc[0] += 1
                acc[1] += ratios["active"]
                acc[2] += ratios["shared"]
                acc[3] = max(acc[3], ratios["maximum"])
                acc[4] += ratios["histogram"][1] if len(ratios["histogram"]) > 1 else 0
    contents = "".join(json.dumps(c, allow_nan=False) + "\n" for c in all_cases)
    for path in (states / "index.jsonl", out / "cases.jsonl"):
        tmp = path.with_suffix(".partial")
        tmp.write_text(contents)
        tmp.replace(path)
    with (out / "occupancy.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "split",
                "layer",
                "period",
                "live_batch",
                "category_tokens",
                "category",
                "calls",
                "mean_unique",
                "repeat_fraction",
                "max_load",
                "mean_singletons",
            ]
        )
        for key, (n, unique, shared, peak, singleton) in sorted(buckets.items()):
            writer.writerow([*key, n, unique / n, shared / (unique + shared), peak, singleton / n])
    return len(all_cases)


async def requests(llm, tag, split, group_id, group):
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    queues = {}
    mapping = {}
    await llm.pause_generation(mode="keep", clear_cache=False)
    try:
        for row in group:
            params = SamplingParams(
                temperature=0.0,
                max_tokens=129,
                ignore_eos=True,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            q = await llm.add_request(
                f"{tag}-{row['id']}", {"prompt_token_ids": row["tokens"]}, params
            )
            queues[row["id"]] = q
            mapping[q.request_id] = dict(
                id=row["id"], category=row["category"], length=len(row["tokens"])
            )
        await llm.collective_rpc(
            "phasemoe_mark", args=(tag, dict(mapping=mapping, split=split, group=group_id))
        )
    finally:
        await llm.resume_generation()

    async def consume(row):
        q = queues[row["id"]]
        output = await q.get()
        response = output.outputs[0]
        tokens = list(response.token_ids)
        if (
            not output.finished
            or list(output.prompt_token_ids) != row["tokens"]
            or len(tokens) != 129
            or response.finish_reason != "length"
        ):
            raise RuntimeError(f"Incomplete or mismatched response for {row['id']}")
        return row["id"], tokens

    outputs = dict(await asyncio.gather(*(consume(row) for row in group)))
    await llm.collective_rpc("phasemoe_mark", args=(None,))
    return outputs


def groups(a):
    from qwen35_validation.workloads.prepare import load_inputs

    payload = load_inputs(a.inputs)
    for split in ("dev", "heldout") if a.split == "all" else (a.split,):
        rows = payload[split]
        if len(rows) % 8 or len(rows) != {"dev": 16, "heldout": 40, "unseen": 32}[split]:
            raise ValueError("Unexpected frozen split cardinality")
        for first in range(0, len(rows), 8):
            group_id = first // 8
            tag = f"{split}_g{group_id}"
            group = rows[first : first + 8]
            if sum(len(r["tokens"]) for r in group) > a.batch_tokens:
                raise ValueError("Raise batch_tokens to fit the synchronized prefill")
            if any(len(r["tokens"]) + 129 > a.length for r in group):
                raise ValueError("Insufficient context length")
            signatures = [r["sha256"] for r in group]
            receipt = a.out / f"{tag}.accepted.json"
            if receipt.exists():
                if read(receipt)["signatures"] != signatures:
                    raise ValueError("Manifest changed between capture runs")
                saved = read(a.out / f"{tag}.json")["cases"]
                if all((a.states / c["file"]).exists() for c in saved):
                    continue
                raise ValueError("Resume requires the corresponding state directory")
            yield split, group_id, tag, group, signatures


async def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    a.states.mkdir(parents=True, exist_ok=True)
    tasks = list(groups(a))
    if not tasks:
        print("verified groups already present", rebuild(a.out, a.states), flush=True)
        return
    llm, options = start_engine(
        a.model,
        "A",
        {},
        a.out,
        True,
        eager=True,
        memory=a.memory,
        batch_tokens=a.batch_tokens,
        length=a.length,
        states=a.states,
    )
    try:
        cfg = llm.vllm_config
        meta = dict(
            args=options,
            architecture=cfg.model_config.hf_config.architectures,
            graph=str(cfg.compilation_config.cudagraph_mode),
            cache=str(cfg.cache_config),
            status=await llm.collective_rpc("phasemoe_status"),
        )
        write(a.out / f"deployment_{a.split}.json", meta)
        for split, group_id, tag, group, signatures in tasks:
            seconds = remaining()
            print("capturing", tag, flush=True)
            async with asyncio.timeout(seconds if math.isfinite(seconds) else None):
                outputs = await requests(llm, tag, split, group_id, group)
            report = read(a.out / f"{tag}.json")
            raw = read(a.out / f"{tag}.raw.json.gz")
            verify(group, outputs, report, raw)
            write(
                a.out / f"{tag}.accepted.json",
                dict(
                    split=split,
                    group=group_id,
                    tag=tag,
                    signatures=signatures,
                    token_ids=outputs,
                    checked_decode_rows=8 * 128,
                ),
            )
            print("captured", tag, len(report["cases"]), report["paths"], flush=True)
            # Keep the state index usable after every completed group.
            with (a.states / "index.jsonl").open("a") as f:
                for case in report["cases"]:
                    f.write(json.dumps(case) + "\n")
    finally:
        llm.shutdown(timeout=10)
        print("verified layer snapshots", rebuild(a.out, a.states), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--inputs", type=Path, default=Path("/weights/prompts/inputs.json"))
    p.add_argument("--split", choices=("all", "dev", "heldout", "unseen"), default="all")
    p.add_argument("--memory", type=float, default=float(os.environ.get("QWEN_MEMORY", "0.945")))
    p.add_argument("--batch-tokens", type=int, default=2048)
    p.add_argument("--length", type=int, default=2048)
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
