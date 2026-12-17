"""Paired, greedy, zero-shot GSM8K quality check for a local Qwen3.5 AsyncLLM."""
import asyncio
import hashlib
import json
import re
import time
from fractions import Fraction
from pathlib import Path

SUFFIX = "\nSolve briefly. Put only the final numerical answer in \\boxed{...}."
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|[+-]?\.\d+"


def _number(value):
    value = re.sub(r"\\(?:text|mathrm)\{[a-zA-Z\s.$%\\]*\}", "", value)
    value = re.sub(r"\\(?:left|right|,|!|;|quad)|\\?[$%]|\*{2}", "", value)
    value = value.strip().rstrip(".").strip().replace("−", "-")
    frac = re.fullmatch(r"([+-]?)\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", value)
    if frac:
        sign, a, b = frac.groups()
        value = f"{sign}{a}/{b}"
    parts = [s.strip() for s in value.split("/")]
    if len(parts) > 2 or not all(re.fullmatch(NUMBER, part) for part in parts):
        return None
    try:
        values = [Fraction(s.replace(",", "")) for s in parts]
        return str(values[0] / values[-1] if len(values) == 2 else values[0])
    except (ZeroDivisionError, ValueError):
        return None


def extract(text):
    """Only explicit final answers count. Never extract random numbers from reasoning."""
    boxes = list(re.finditer(r"\\boxed\s*\{", text))
    if boxes:
        start, depth = boxes[-1].end(), 1
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if not depth:
                return _number(text[start:i])
        return None
    last = text.strip().split("\n")[-1]
    return _number(re.split(r"####|(?:final\s+)?answer(?:\s+is)?\s*:?\s*", last, flags=re.I)[-1])


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


async def assess(llm, model, *, max_tokens=384, concurrency=8, budget_seconds=60, folder=None):
    from transformers import AutoTokenizer
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    root = Path(folder) if folder else Path(__file__).parent
    manifest = json.loads((root / "gsm_manifest.json").read_text(encoding="utf-8"))
    questions = json.loads((root / "gsm_inputs.json").read_text(encoding="utf-8"))
    if not 1 <= max_tokens <= 384 or not 1 <= concurrency <= 8 or not 0 < budget_seconds <= 60:
        raise ValueError("Invalid quality run limits")
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens,
                            output_kind=RequestOutputKind.FINAL_ONLY)
    semaphore = asyncio.Semaphore(concurrency)
    requests, prompts = [], []
    for sample in manifest["samples"]:
        q = questions[sample["id"]]
        if hashlib.sha256(q.encode()).hexdigest() != sample["question_sha256"]:
            raise ValueError("Question digest mismatch")
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": q + SUFFIX}],
                                               tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        prompts.append(ids)
        requests.append(dict(id=sample["id"], gold=sample["gold"], tokens=[], prediction=None,
                             input_length=len(ids), input_hash=_hash(ids), correct=False,
                             finish=None, error=None))

    async def generate(row, ids):
        async with semaphore:
            try:
                async for output in llm.generate({"prompt_token_ids": ids}, params,
                                                 request_id=row["id"]):
                    answer = output.outputs[0]
                    row["tokens"] = list(answer.token_ids)
                    row["finish"] = answer.finish_reason
                    row["prediction"] = extract(tokenizer.decode(row["tokens"], skip_special_tokens=True))
                    row["correct"] = row["finish"] == "stop" and row["prediction"] == row["gold"]
                if row["finish"] not in ("stop", "length"):
                    row["error"] = "missing_final_output"
            except Exception as exc:
                row["error"] = type(exc).__name__

    start = time.monotonic()
    tasks = [asyncio.create_task(generate(row, ids)) for row, ids in zip(requests, prompts)]
    _, pending = await asyncio.wait(tasks, timeout=budget_seconds)
    for row, task in zip(requests, tasks):
        if task in pending:
            row.update(error="timeout", correct=False)
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    correct = sum(r["correct"] for r in requests)
    errors = sum(r["error"] is not None for r in requests)
    return dict(questions=len(requests), correct=correct, accuracy=correct / len(requests),
                complete=errors == 0, truncated=sum(r["finish"] == "length" for r in requests),
                errors=errors, seconds=time.monotonic() - start, manifest_hash=_hash(manifest),
                concurrency=concurrency, max_tokens=max_tokens, budget_seconds=budget_seconds,
                temperature=0.0, enable_thinking=False, requests=requests)

