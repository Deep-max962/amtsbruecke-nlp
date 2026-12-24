"""How often the first result is wrong, and how often it is an official form instead of the service page, for the
round-1 search the app used (stage 2, fused then reranked) and the round-2 search (stage 7). Reads saved ranked lists
only. Writes kaggle/out_s7/out/top1_errors.csv.   Run:  python -P web/tools/top1_errors.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "kaggle/out_s7/pkg"
sys.path.insert(0, str(PKG))
import nlp_eval as ev  # noqa: E402

rows = []
for s in ("s2026", "smteb"):
    q = pd.read_csv(PKG / "data" / s / "qrels.tsv", sep="\t", dtype=str)
    gold = {}
    for r in q.itertuples(index=False):
        gold.setdefault(r[0], set()).add(r[1])
    for name, path in (("round 1", ROOT / f"kaggle/ds/stages/s2/runs/{s}/mt/rrf3+rerank.tsv"),
                       ("round 2", ROOT / f"kaggle/out_s7/out/runs_v2/{s}.tsv")):
        run = ev.load_run(path)
        wrong = [x for x in gold if run[x][0][0] not in gold[x]]
        rows.append({"setting": s, "search": name, "n": len(gold), "top1_wrong": len(wrong),
                     "form_first": sum(run[x][0][0].startswith("form_") for x in wrong)})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "kaggle/out_s7/out/top1_errors.csv", index=False)
print(out.to_string())
