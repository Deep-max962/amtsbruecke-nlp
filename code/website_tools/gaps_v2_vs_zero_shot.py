"""Paired tests of the round-2 search (stage 7) against plain search by meaning (stage 1, Qwen3-Embedding, English
question machine-translated) and against the German reference, from the run files both stages saved on Kaggle.

Light: reads ranked lists and computes nDCG@10 per question; no model runs. Writes kaggle/out_s7/out/gaps_s7_vs_s1.csv.
Run:  python -P web/tools/gaps_v2_vs_zero_shot.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
S1, S7 = ROOT / "kaggle/out_s1/out", ROOT / "kaggle/out_s7/out"
sys.path.insert(0, str(S7.parent / "pkg"))
import nlp_eval as ev  # noqa: E402

rows = []
for s in ("s2026", "smteb"):
    qrels = ev.load_qrels(S7.parent / "pkg" / "data" / s / "qrels.tsv") if hasattr(ev, "load_qrels") else None
    if qrels is None:
        q = pd.read_csv(S7.parent / "pkg" / "data" / s / "qrels.tsv", sep="\t", dtype=str)
        qrels = {}
        for r in q.itertuples(index=False):
            qrels.setdefault(r[0], {})[r[1]] = int(r[2]) if len(r) > 2 else 1
    v2 = ev.evaluate(ev.load_run(S7 / "runs_v2" / f"{s}.tsv"), qrels, query_ids=list(qrels))["nDCG@10"]
    zs = ev.evaluate(ev.load_run(S1 / "runs" / s / "mt" / "qwen3e.tsv"), qrels, query_ids=list(qrels))["nDCG@10"]
    de = ev.evaluate(ev.load_run(S1 / "runs" / s / "de" / "qwen3e.tsv"), qrels, query_ids=list(qrels))["nDCG@10"]
    for a, b, x, y in (("v2 final", "qwen3e (mt)", v2, zs), ("v2 final", "qwen3e (de)", v2, de)):
        rows.append({"setting": s, "metric": "nDCG@10", "a": a, "b": b, "a_mean": x.mean(), "b_mean": y.mean(),
                     **ev.paired_bootstrap(x, y)})
out = pd.DataFrame(rows)
out.to_csv(S7 / "gaps_s7_vs_s1.csv", index=False)
print(out.round(3).to_string())
