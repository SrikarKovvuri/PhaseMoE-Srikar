"""Supplied-route experiments. Results are separate from full live-router timing."""

import argparse
import gc
import hashlib
import os
import random
import time
from pathlib import Path

import torch
from safetensors import safe_open

from .benchmarks.kernel.design import frozen_specs, read, save
from .benchmarks.kernel.engine import Bank, load_cases
from .benchmarks.kernel.run import specs_for
from .rebatch import groups, similarity


def saved(rows):
    data, names = [], []
    for row in sorted(rows, key=lambda r: r["group"]):
        assert hashlib.sha256(row["file"].read_bytes()).hexdigest() == row["sha256"]
        payload = torch.load(row["file"], map_location="cpu", weights_only=True)
        assert payload["ids"].tolist() == row["ids"]
        data.append(payload)
        names.extend(row["request_ids"])
    assert len(names) == len(set(names))
    return names, {k: torch.cat([b[k] for b in data]) for k in ("x", "ids", "weights")}


def semantic_matrix(a):
    requests = read(a.inputs)["heldout"]
    names = [r["id"] for r in requests]
    index = read(a.model / "model.safetensors.index.json")["weight_map"]
    key = "model.language_model.embed_tokens.weight"
    with safe_open(a.model / index[key], framework="pt", device="cpu") as shard:
        embeddings = shard.get_tensor(key)
        cosine = similarity([r["tokens"] for r in requests], embeddings)
    return {(n, m): cosine[i][j] for i, n in enumerate(names) for j, m in enumerate(names)}


def uniform(seed):
    rng = random.Random(seed)
    return torch.tensor([rng.sample(range(256), 8) for _ in range(8)], dtype=torch.int32)


def take(data, indices):
    return {k: v[indices].contiguous() for k, v in data.items()}


def measure(bank, specs, data, seed, a, **metadata):
    if time.time() + 5 > float(os.getenv("PHASE_DEADLINE", "inf")):
        raise TimeoutError("Stopping before the reserved deadline")
    result = bank.measure(
        data["x"], specs, seed, a.rounds, ids=data["ids"], weights=data["weights"]
    )
    assert result["ids"] == data["ids"].tolist()
    if not result["passed"]:
        save(a.out / "controls" / f"failed_{seed}.json.gz", result)
        raise ValueError(f"Failed diagnostic gate for {seed}")
    return dict(**metadata, **result)


def geometry(selection):
    # Hold expert geometry fixed across all Triton variants, both widths and all routes.
    return {k: (k, None if k == "A" else selection["configs"]["B"]) for k in "ABCDE"}


def late_scaling(bank, cohort, dest, selection, a):
    """Sensitivity to unusually high assignment reuse at the first decode step."""
    layer = bank.layer
    out = dest / f"late_l{layer}.json.gz"
    if out.exists():
        return
    prompts, first = cohort(layer, 64)
    tail, last = cohort(layer, 128)
    dev = torch.cat([cohort(layer, i, "dev")[1]["x"] for i in (1, 16, 64, 128)])
    assert len(dev) == 64 and len(prompts) == len(tail) == 40
    x = torch.cat([first["x"], last["x"]])
    cases = []
    for t in (8, 4, 6, 7, 9, 1, 2, 3, 12, 16, 32, 64):
        bank.warm(dev[:t])
        for g in range(5 if t <= 9 else 1):
            indices = [(8 * g + j) % 40 if j < 40 else j for j in range(t)]
            sources = [[(prompts + tail)[j], 64 if j < 40 else 128] for j in indices]
            row = bank.measure(
                x[indices], specs_for(t, selection), 920000 + 10000 * layer + t * 10 + g, a.rounds
            )
            cases.append(dict(group=g, step=64, source=sources, **row))
    save(out, cases)
    print("Late sweep", layer, len(cases), flush=True)


@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cases = load_cases(a.states)
    choice = read(a.out / "selection.json")
    matched, tuned = geometry(choice), frozen_specs(choice)
    dest = a.out / "controls"
    dest.mkdir(exist_ok=True, parents=True)
    props = torch.cuda.get_device_properties(0)
    save(dest / "device.json", dict(device=props.name, uuid=str(props.uuid), rounds=a.rounds))

    def cohort(layer, step, split="heldout"):
        return saved(
            [r for r in cases if r["split"] == split and r["step"] == step and r["layer"] == layer]
        )

    # Pair five independent route seeds with the five intact natural groups.
    _, development = cohort(19, 64, "dev")
    names, natural = cohort(19, 64)
    assert len(names) == 40
    for width in (1024, 512):
        path = dest / f"width_{width}.json.gz"
        if path.exists():
            continue
        bank = Bank(a.model, 19, dest, width=width, synthetic=True)
        bank.warm(development["x"][:8])
        rows = []
        for g in range(5):
            data = take(natural, slice(g * 8, g * 8 + 8))
            data["ids"] = uniform(37200 + g)
            rows.append(
                measure(
                    bank,
                    matched,
                    data,
                    39000 + g,
                    a,
                    family="width",
                    group=g,
                    step=64,
                    route="uniform",
                )
            )
        save(path, rows)
        print("Width control", width, len(rows), flush=True)
        del bank
        gc.collect()
        torch.cuda.empty_cache()

    cosine = semantic_matrix(a)
    for layer in (19, 0, 39, 9, 29):
        bank = Bank(a.model, layer, dest)
        bank.warm(cohort(layer, 64, "dev")[1]["x"][:8])
        if layer in (0, 19, 39):
            late_scaling(bank, cohort, dest, choice, a)
        for step in (64, 16, 128, 1):
            path = dest / f"replay_l{layer}_s{step}.json.gz"
            if path.exists():
                continue
            names, data = cohort(layer, step)
            assert len(names) == 40
            sim = [[cosine[n, m] for m in names] for n in names]
            seed = 1000000 + 100000 * layer + step * 100
            design = list(groups(data["ids"].tolist(), sim, 716))
            jobs = [(m, g, batch) for m, batches in design for g, batch in enumerate(batches)]
            if layer == 19 and step == 64:
                for g in range(5):
                    for m in ("uniform", "learned"):
                        jobs.append((m, g, dict(indices=list(range(8 * g, 8 * g + 8)))))
            random.Random(seed).shuffle(jobs)
            rows = []
            for i, (method, g, batch) in enumerate(jobs):
                index = batch["indices"]
                group = take(data, index)
                route = method in ("uniform", "learned")
                if method == "uniform":
                    group["ids"] = uniform(37200 + g)
                row = measure(
                    bank,
                    matched if route else tuned,
                    group,
                    seed + i,
                    a,
                    family="route" if route else "partition",
                    group=g,
                    step=step,
                    route=method,
                    request_ids=[names[j] for j in index],
                    cosine=batch.get("cosine"),
                )
                if not route:
                    assert 64 - row["active"] == batch["repeats"]
                rows.append(row)
            save(path, rows)
            print("Replayed", layer, step, len(rows), flush=True)
        del bank
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "out", "states"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("/weights/prompts/inputs.json"))
    parser.add_argument("--rounds", type=int, default=30)
    main(parser.parse_args())
