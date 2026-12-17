"""Export only named NVTX timestamps from a private host profiler capture."""
import csv
import hashlib
import io
from pathlib import Path
import re
import sqlite3
import zipfile


def nvtx_csv(blob):
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(blob)
        db.execute("PRAGMA query_only=ON")
        rows = db.execute("""
            SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id=textId))
            FROM NVTX_EVENTS WHERE end IS NOT NULL AND eventType=59 ORDER BY start
        """)
        tags = [(a, b, name) for a, b, name in rows
                if re.fullmatch(r"PM_(full|routed)_(19|54|62)_(A2?|[YDCMBG])_\d\d", name or "")]
    finally:
        db.close()
    if len(tags) != 432 or len(set(name for _, _, name in tags)) != len(tags):
        raise ValueError("Incomplete NVTX tag capture")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["start_ns", "end_ns", "tag"])
    writer.writerows(tags)
    return out.getvalue().encode("utf-8")


def filtered_capture(raw):
    # Nsight native and SQLite files may contain the process environment.
    # Never try to scrub in place. Build a fresh zip with an explicit allowlist.
    result = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(
        result, "w", zipfile.ZIP_DEFLATED, compresslevel=3
    ) as dst:
        for name in src.namelist():
            if re.fullmatch(r"(?:cprobe0|sprobe0|cversion0|sversion0|tools|tools_compute|ranges|export_ranges)\.log"
                            r"|ranges\.jsonl|cup\.json|status\.json|factory/qwen_i512_l0\.json", name):
                data = src.read(name)
                if re.search(rb"MODAL_IDENTITY|MODAL_TOKEN|Bearer |hf_[a-zA-Z0-9]{20,}", data):
                    raise ValueError(f"Private data in {name}")
                dst.writestr(name, data)
        dst.writestr("nvtx.csv", nvtx_csv(src.read("ranges.sqlite")))
    return result.getvalue()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    data = filtered_capture(args.private_archive.read_bytes())
    with args.destination.open("xb") as f:
        f.write(data)
    print(hashlib.sha256(data).hexdigest())
