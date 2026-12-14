"""One in-host streaming client talking to the production AsyncLLM engine core."""

import asyncio
import math
from time import perf_counter

from .common import digest, metrics


async def consume(stream, spec, start, t0, check):
    """Observe token deliveries. Preserve chunks to make frontend coalescing visible."""
    tokens, chunks, arrivals, scores = [], [], [], []
    prompt_len = None
    finish = None
    err = None
    try:
        async for packet in stream:
            now = (perf_counter() - start) * 1e3
            if packet.prompt_token_ids is not None:
                prompt_len = len(packet.prompt_token_ids)
            for delta in packet.outputs:
                if delta.finish_reason is not None:
                    finish = str(delta.finish_reason)
                if not delta.token_ids:
                    continue
                ids = list(delta.token_ids)
                tokens.extend(ids)
                chunks.append(len(ids))
                arrivals.extend([now] * len(ids))
                if check:
                    for token, dist in zip(ids, delta.logprobs, strict=True):
                        logprobs = {str(k): float(v.logprob) for k, v in dist.items()}
                        if str(token) not in logprobs or not all(
                            math.isfinite(v) for v in logprobs.values()
                        ):
                            raise ValueError("Invalid generated-token log probability")
                        scores.append(logprobs)
        if finish != "length" or len(tokens) != spec["n"] or not prompt_len:
            raise ValueError(f"Invalid finish={finish}, tokens={len(tokens)}, prompt={prompt_len}")
        if not all(isinstance(v, int) and 0 <= v < 50304 for v in tokens):
            raise ValueError("Invalid OLMoE token ID")
    except Exception as exc:
        err = f"{type(exc).__name__}: {str(exc)[:500]}"
    return dict(
        id=spec["id"],
        expected=spec["n"],
        input_tokens=prompt_len,
        start_ms=(start - t0) * 1000,
        e2e_ms=(perf_counter() - start) * 1000,
        finish=finish,
        error=err,
        tokens=tokens,
        arrivals_ms=arrivals,
        chunks=chunks,
        logprobs=scores,
    )


async def queued(collector):
    while True:
        packet = await collector.get()
        yield packet
        if packet.finished:
            return


async def batch(llm, task, key, make_params, *, check=False):
    """Pause only on numerical checks, so the first batch is identical across variants."""
    specs = task["requests"]
    family, c = task["family"], task["concurrency"]
    prepared = [
        (row, make_params(row["n"], check), key + "-" + str(i)) for i, row in enumerate(specs)
    ]
    if check:
        await llm.pause_generation(mode="keep", clear_cache=False)
        streams = []
        try:
            for spec, params, rid in prepared:
                q = await llm.add_request(rid, spec["text"], params)
                streams.append((spec, q))
        finally:
            await llm.resume_generation()
        start = perf_counter()
        rows = await asyncio.gather(
            *[consume(queued(q), spec, start, start, True) for spec, q in streams]
        )
    else:
        gate = asyncio.Semaphore(c)

        async def run(spec, params, rid):
            if family == "mixed":
                await asyncio.sleep(max(0.0, start + spec["at"] - perf_counter()))
            offer = perf_counter()
            async with gate:
                sent = perf_counter()
                stream = llm.generate(spec["text"], params, rid)
                # Mixed traffic includes time in the bounded admission queue.
                t = offer if family == "mixed" else sent
                result = await consume(stream, spec, t, start, False)
                result.update(offer_ms=(offer - start) * 1000, sent_ms=(sent - start) * 1000)
                return result

        start = perf_counter()
        rows = await asyncio.gather(*[run(*arg) for arg in prepared])
    elapsed = perf_counter() - start
    trial = dict(
        family=family,
        concurrency=c,
        repetition=task["repetition"],
        seconds=elapsed,
        request_digest=digest(task),
        requests=rows,
    )
    trial["metrics"] = metrics(trial)
    return trial
