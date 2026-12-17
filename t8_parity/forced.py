"""Prequeued fixed-continuation check using vLLM 349acd674 native trace replay.

Start both engines with enable_trace_replay=True. Only these diagnostics supply
trace_decode_token_ids. Keep their timing separate from live, greedy serving.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile


def reference_from_archive(path):
    with ZipFile(path) as archive:
        rows = [json.loads(line) for line in archive.read("samples.jsonl").splitlines()]
    refs = [row["sample"] for row in rows if row["arm"] == "A" and row["kind"] == "quality"]
    if len(refs) != 2 or any(r["metrics"]["failures"] for r in refs):
        raise ValueError("Expected both stock control runs")
    def minimal(r):
        return dict(request_digest=r["request_digest"], requests=[
            {k: item[k] for k in ("id", "tokens", "input_tokens")} for item in r["requests"]
        ])
    frozen = minimal(refs[0])
    if minimal(refs[1]) != frozen:
        raise ValueError("Stock controls disagree")
    return frozen


async def replay(llm, checks, reference, key, *, scores=True):
    """Run one fixed wave, validate every token, return raw arrival and score data."""
    import asyncio
    from time import perf_counter
    from cross_hardware_validation.benchmarks.serving.client import queued
    from cross_hardware_validation.benchmarks.serving.common import digest, metrics
    from qwen35_validation.benchmarks.serving.client import numerical, receive, sampling

    model = llm.vllm_config.model_config
    if not getattr(model, "enable_trace_replay", False):
        raise ValueError("Trace replay must be enabled at engine creation")
    vocab = model.hf_text_config.vocab_size
    refs = reference["requests"]
    n = len(refs[0]["tokens"])
    task, bank = numerical(checks, n)
    if (len(refs) != 8 or not n or digest(task) != reference["request_digest"]
            or sum(t["input"] for t in task["requests"]) > 2048):
        raise ValueError("Wrong fixed wave or prompt digest")
    prepared = []
    for i, (spec, ref) in enumerate(zip(task["requests"], refs, strict=True)):
        trace = ref["tokens"]
        prompt = bank[spec["id"]]["tokens"]
        if (ref["id"] != spec["id"] or ref["input_tokens"] != len(prompt)
                or len(trace) != n or len(prompt) + n > model.max_model_len
                or any(type(t) is not int or not 0 <= t < vocab for t in trace)):
            raise ValueError("Invalid forced continuation")
        params = sampling(n, scores)
        params.trace_decode_token_ids = list(trace)
        prepared.append((spec, {"prompt_token_ids": prompt}, params, f"{key}-{i}"))
    pending = []
    await llm.pause_generation(mode="keep", clear_cache=False)
    try:
        for spec, prompt, params, rid in prepared:
            pending.append((spec, await llm.add_request(rid, prompt, params)))
    finally:
        await llm.resume_generation()
    start = perf_counter()
    rows = await asyncio.gather(
        *(receive(queued(q), s, start, start, scores, vocab) for s, q in pending)
    )
    elapsed = perf_counter() - start
    for row, ref in zip(rows, refs, strict=True):
        if (row["error"] or row["finish"] != "length" or row["tokens"] != ref["tokens"]
                or row["id"] != ref["id"] or (scores and len(row["logprobs"]) != n)):
            raise ValueError(f"Fixed continuation mismatch: {row['id']} ({row['error']})")
    result = dict(request_digest=digest(task), reference_digest=digest([r["tokens"] for r in refs]),
                  requests=rows, seconds=elapsed, scores=scores, family="fixed", concurrency=8,
                  repetition=0)
    result["metrics"] = metrics(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frozen = reference_from_archive(args.archive)
    args.output.write_text(json.dumps(frozen, separators=(",", ":")) + "\n", encoding="utf8")
