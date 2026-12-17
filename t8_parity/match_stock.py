"""Check which observed outputs also occurred under stock with similar arrival timing."""
from collections import defaultdict
from pathlib import Path
import csv
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from t8_parity.first_group import read


def compare(path, prior=None):
    _, runs, _ = read(path)
    if prior:
        _, history, _ = read(prior, prefix="prior_")
        runs.update(history)
    stock = defaultdict(set)
    for (arm, kind, i), req in runs.items():
        if arm in ("A","prior_A") and kind=="timing":
            for key, (split,value) in req.items():
                if split is not None:
                    stock[key,split].add(value)
    rows = []
    for i in range(5):
        a,y = (runs[name,"timing",i] for name in ("A","Y"))
        if list(a) != list(y):
            raise ValueError("Unmatched wave order")
        for pos,key in enumerate(a):
            s1,h1 = a[key]
            s2,h2 = y[key]
            ref = stock[key,s2]
            rows.append(dict(rep=i,wave=pos//8,slot=pos%8,ordered_group_digest=key[0],
                             stock_split=s1,fused_split=s2,identical=h1==h2,stock_available=bool(ref),
                             different_both_seen=(h1!=h2 and h2 in ref and h1 in stock[key,s1]),
                             changed_same_split=(s1 is not None and s1==s2 and h1!=h2),
                             conflicting_stock=len(ref)>1))
    out = path.with_name(path.stem+"_matched_stock.csv")
    with out.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(path.stem,{k:sum(r[k] for r in rows) for k in
          ("identical","stock_available","different_both_seen","changed_same_split","conflicting_stock")})
    print("Different, stock counterpart unavailable",
          sum(not r["identical"] and not r["stock_available"] for r in rows))


if __name__ == "__main__":
    compare(HERE/"results/serve.zip",HERE.parent/"t8_serving/results/paired/serving.zip")
    repeat = HERE/"results/repeat.zip"
    if repeat.exists():
        compare(repeat)
