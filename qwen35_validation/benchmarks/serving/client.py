"""Local token streaming. Keep IDs only for independent numerical prompts."""

import asyncio
import math
from time import perf_counter

from cross_hardware_validation.benchmarks.serving.client import queued
from cross_hardware_validation.benchmarks.serving.common import digest, metrics


def sampling(n, check):
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    return SamplingParams(
        temperature=0.0,
        max_tokens=n,
        ignore_eos=True,
        output_kind=RequestOutputKind.DELTA,
        logprobs=5 if check else None,
    )


async def receive(stream, spec, start, origin, check, vocab):
    ids, times, chunks, logprobs = [], [], [], []
    error = finish = count = None
    try:
        async for packet in stream:
            now = 1000 * (perf_counter() - start)
            if packet.prompt_token_ids is not None:
                count = len(packet.prompt_token_ids)
            for delta in packet.outputs:
                if delta.finish_reason is not None:
                    finish = str(delta.finish_reason)
                tokens = list(delta.token_ids)
                if not tokens:
                    continue
                ids.extend(tokens)
                chunks.append(len(tokens))
                times.extend([now] * len(tokens))
                if check:
                    for token, values in zip(tokens, delta.logprobs, strict=True):
                        scores = {str(k): float(v.logprob) for k, v in values.items()}
                        if str(token) not in scores or not all(map(math.isfinite, scores.values())):
                            raise ValueError("Invalid token score")
                        logprobs.append(scores)
        if finish != "length" or len(ids) != spec["n"] or count != spec["input"]:
            raise ValueError("Incomplete stream or prompt length mismatch")
        if not all(isinstance(i, int) and 0 <= i < vocab for i in ids):
            raise ValueError("Invalid Qwen token")
    except Exception as exc:
        # Do not save request text from tokenizer/engine exceptions.
        error = type(exc).__name__
    return dict(
        id=spec["id"],
        expected=spec["n"],
        input_tokens=count,
        tokens=ids,
        arrivals_ms=times,
        chunks=chunks,
        logprobs=logprobs,
        start_ms=1000 * (start - origin),
        e2e_ms=1000 * (perf_counter() - start),
        finish=finish,
        error=error,
    )


async def stream(llm, task, bank, key, *, check=False, make_params=sampling):
    """Numerical gates are prequeued. Timings always use an unpaused live scheduler."""
    vocab = llm.vllm_config.model_config.hf_text_config.vocab_size
    prepared = []
    for i, spec in enumerate(task["requests"]):
        row = bank[spec["id"]]
        if row["token_hash"] != spec["token_hash"]:
            raise ValueError("Unmatched prompt")
        prepared.append(
            (spec, {"prompt_token_ids": row["tokens"]}, make_params(spec["n"], check), f"{key}-{i}")
        )
    if check:
        await llm.pause_generation(mode="keep", clear_cache=False)
        pending = []
        try:
            for spec, prompt, params, rid in prepared:
                pending.append((spec, await llm.add_request(rid, prompt, params)))
        finally:
            await llm.resume_generation()
        start = perf_counter()
        rows = await asyncio.gather(
            *(receive(queued(q), s, start, start, True, vocab) for s, q in pending)
        )
    else:
        limit = asyncio.Semaphore(task["concurrency"])

        async def run(spec, prompt, params, rid):
            if spec["at"]:
                await asyncio.sleep(max(0, start + spec["at"] - perf_counter()))
            offer = perf_counter()
            async with limit:
                sent = perf_counter()
                src = llm.generate(prompt, params, rid)
                begin = offer if task["family"] == "staggered" else sent
                row = await receive(src, spec, begin, start, False, vocab)
                row.update(offer_ms=1000 * (offer - start), sent_ms=1000 * (sent - start))
                return row

        start = perf_counter()
        rows = await asyncio.gather(*(run(*item) for item in prepared))
    elapsed = perf_counter() - start
    result = dict(
        request_digest=digest(task),
        requests=rows,
        seconds=elapsed,
        family=task["family"],
        concurrency=task["concurrency"],
        repetition=task["repetition"],
    )
    result["metrics"] = metrics(result)
    if not check:
        for r in rows:
            r["output_hash"] = digest(r.pop("tokens"))
            del r["logprobs"]
    return result


def numerical(checks, n=128, reference=None, prefix=0):
    """Construct a teacher-forced prefill from a stock continuation, if supplied."""
    bank = {}
    specs = []
    for i, r in enumerate(checks):
        ids = r["tokens"][:]
        if reference is not None:
            ref = reference["requests"][i]
            if ref["id"] != r["id"] or prefix > len(ref["tokens"]):
                raise ValueError("Unmatched forced continuation")
            ids += ref["tokens"][:prefix]
        bank[r["id"]] = dict(tokens=ids, token_hash=digest(ids))
        specs.append(dict(id=r["id"], n=n, at=0, input=len(ids), token_hash=digest(ids)))
    return dict(family="check", concurrency=8, repetition=0, requests=specs), bank
