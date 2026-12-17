"""CPU check for the proposed T8 mask decoder and useful tile proportions."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean


def require(ok, note):
    if not ok:
        raise ValueError(note)


def claims(ids):
    """Bit i in a 32-bit half means that assignment matched the candidate expert."""
    flat = [v for row in ids for v in row]
    require(
        len(ids) == 8
        and all(len(r) == 8 and len(set(r) - {-1}) == sum(i >= 0 for i in r) for r in ids)
        and all(-1 <= v < 256 for v in flat),
        "unsupported route",
    )
    written = {}
    for candidate, expert in enumerate(flat):
        lo, hi = (
            sum(
                1 << lane
                for lane in range(32)
                if (expert == flat[start + lane] if expert >= 0 else candidate == start + lane)
            )
            for start in (0, 32)
        )
        leader = ((lo & -lo).bit_length() - 1) if lo else 32 + ((hi & -hi).bit_length() - 1)
        if candidate != leader:
            continue
        slots = []
        for t in range(8):
            byte = ((lo if t < 4 else hi) >> (8 * (t % 4))) & 255
            bit = (byte & -byte).bit_length() - 1
            slots.append(8 * t + bit if byte else 64)
        written[candidate] = slots
    # Reference ownership groups by expert. Every -1 owns just its own slot.
    expected = {}
    for i, v in enumerate(flat):
        key = flat.index(v) if v >= 0 else i
        expected.setdefault(key, [64] * 8)[i // 8] = i
    require(written == expected, "bad mask decoder")
    require(
        sorted(j for row in written.values() for j in row if j < 64) == list(range(64)),
        "missing assignment",
    )


def audit(repo, out):
    base = repo / "qwen35_validation/results"
    cfg = json.loads((base / "block/selection.json").read_text())["configs"]["E"]
    require(cfg["BLOCK_SIZE_N"] == 64 and cfg["BLOCK_SIZE_M"] == 16, "tile changed")
    manifest = {}
    for line in (base / "capture/cases.jsonl").read_text().splitlines():
        r = json.loads(line)
        claims(r["ids"])
        key = tuple(r[k] for k in ("split", "group", "step", "layer"))
        require(key not in manifest, "duplicate case")
        manifest[key] = r["histogram"]
    require(len(manifest) == 1760, "manifest incomplete")
    extras = 0
    for mask in range(256):
        for mode in ("disjoint", "identical", "shift"):
            ids = [
                [-1] * 8
                if mask & (1 << t)
                else [
                    t * 8 + j if mode == "disjoint" else j if mode == "identical" else (t + j) % 8
                    for j in range(8)
                ]
                for t in range(8)
            ]
            claims(ids)
            extras += 1
    rows = []
    for split, n in (("dev", 2), ("heldout", 5), ("unseen", 4)):
        counts = {k: [] for k in ("all", "step1", "steps2_128", "timed_positions")}
        for g in range(n):
            with gzip.open(base / f"capture/{split}_g{g}.raw.json.gz", "rt", encoding="utf8") as fp:
                x = json.load(fp)["rows"]
            found = set()
            for r in x:
                if r["phase"] != "decode":
                    continue
                step, layer = r["step"], r["layer"]
                h = r["histogram"]
                require(
                    r["live"] == r["executed"] == 8
                    and sum(h) == 256
                    and sum(i * v for i, v in enumerate(h)) == 64
                    and 256 - h[0] == r["active"]
                    and len(h) <= 9,
                    "bad histogram",
                )
                require((step, layer) not in found, "duplicate")
                found.add((step, layer))
                key = (split, g, step, layer)
                if key in manifest:
                    require(manifest.pop(key) == h, "route mismatch")
                obs = r["active"], h[1]
                counts["all"].append(obs)
                counts["step1" if step == 1 else "steps2_128"].append(obs)
                if step in (1, 16, 64, 128) and layer in (0, 9, 19, 29, 39):
                    counts["timed_positions"].append(obs)
            require(
                found == {(s, l) for s in range(1, 129) for l in range(40)}, "missing positions"
            )
        for period, group in counts.items():
            active = mean(a for a, _ in group)
            single = mean(b for _, b in group)
            rows.append(
                dict(
                    split=split,
                    period=period,
                    observations=len(group),
                    active=active,
                    singletons=single,
                    assignments_singleton_pct=100 * single / 64,
                    owner_singleton_pct=100 * single / active,
                    launched=3072,
                    skipped=48 * (64 - active),
                    skipped_pct=100 * (64 - active) / 64,
                    useful=48 * active,
                    singleton_ctas=48 * single,
                    multiple_ctas=48 * (active - single),
                )
            )
    require(not manifest, "manifest row missing")
    with out.open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Checked {sum(r['observations'] for r in rows if r['period'] == 'all')} actual histograms, 1760 route maps and {extras} padding controls."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("reader_tiles.csv"))
    a = p.parse_args()
    audit(a.repo, a.out)
