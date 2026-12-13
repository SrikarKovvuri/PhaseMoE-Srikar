"""Within-round factorial effects and totals for a specified real-workload mix."""

from statistics import median


def four_cell(samples, n0, nx, f0, fx, clock):
    """Names include mode when present. Signed interaction is extra X savings under F."""
    cells = {k: samples[k][clock] for k in (n0, nx, f0, fx)}
    sizes = {len(a) for a in cells.values()}
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError("All cells need the same positive number of paired rounds")

    def effect(a, b):
        pairs = list(zip(cells[a], cells[b]))
        return {
            "ratio": median(x / y for x, y in pairs),
            "saved_us": median(x - y for x, y in pairs),
        }

    interaction = [
        (c - d) - (a - b) for a, b, c, d in zip(cells[n0], cells[nx], cells[f0], cells[fx])
    ]
    return {
        "N0/NX": effect(n0, nx),
        "F0/FX": effect(f0, fx),
        "N0/F0": effect(n0, f0),
        "NX/FX": effect(nx, fx),
        "N0/FX": effect(n0, fx),
        "interaction_us": median(interaction),
    }


def fixed_mix(cases):
    """Ratio of summed per-case latencies for a fixed mix of batches.

    Each case is (baseline_us, candidate_us, count) where count is a prespecified
    workload multiplicity. Each latency is a trial's median for that entire batch.
    """
    baseline, candidate = 0.0, 0.0
    for a, b, count in cases:
        if not (a > 0 and b > 0 and count > 0):
            raise ValueError("Latencies and multiplicities must be positive")
        baseline += a * count
        candidate += b * count
    if not candidate:
        raise ValueError("Empty workload mix")
    return baseline / candidate
