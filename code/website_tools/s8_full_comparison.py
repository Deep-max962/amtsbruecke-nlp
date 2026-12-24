"""Round 2 answers against round 1 on the SAME test questions (stage 8 follow-up, light CPU work).

Why: stage 8's test run lost 66 of 332 S-2026 'top' generations and 24 'nogold' ones to GPU memory shortage (the
longest pages), and its gaps_s8.csv mixes means over different sets (v1 over 332, v2 over 266). The chosen app
(tau = 1.0 on the Qwen3-Reranker-4B score of the best page) almost never reaches the generator, and whether gate 1
passes and whether the right page is among the three links do not depend on the generated text. So the app's
outcome can be computed for every question from the stage-7 candidates; only a question that passes gate 1 needs its
generation (none is missing, see 'unknown').

Also written: the 'unchecked draft' mode (generator + quote check, no gate 1) on the questions whose generation exists.

Writes kaggle/out_s8/out/s8_full_comparison.csv and s8_draft_mode.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kaggle" / "ds" / "app"))
import nlp_eval as ev  # noqa: E402

K = ROOT / "kaggle"
S7, S8 = K / "out_s7" / "out", K / "out_s8" / "out"
CH = json.load(open(S8 / "choice_s8.json"))
TAU = CH["tau"]
cands = {(r["set"], r["query_id"]): r for r in map(json.loads, open(S7 / "cands_s7.jsonl", encoding="utf-8"))}
TS = pd.read_csv(S8 / "scored_s8.csv", dtype={"query_id": str})
V1 = pd.read_csv(K / "out_s5" / "out" / "gen_scored.csv", dtype={"query_id": str})
rows, draft = [], []
for s in ("s2026", "smteb"):
    rr1 = ev.load_run(K / "out_s2" / "out" / "runs" / s / "mt" / "rrf3+rerank.tsv")
    for cond1, cond2 in (("top1", "top"), ("nogold", "nogold")):
        v1 = V1[(V1.setting == s) & (V1.cond == cond1)].set_index("query_id")
        v2g = TS[(TS.set == s) & (TS.cond == cond2)].set_index("query_id")
        recs, unknown = [], 0
        for q in v1.index:
            c = cands[(s, q)]
            gold = set(c["gold"])
            cl = c["cands"] if cond2 == "top" else [x for x in c["cands"] if x["doc_id"] not in gold]
            gate = cl[0]["rr4"] >= TAU
            sup2 = uns2 = False
            if gate:
                if q in v2g.index:
                    g = v2g.loc[q]
                    ans = bool(g.answered0 and g.verbatim)
                    sup2, uns2 = ans and bool(g.page_gold), ans and not bool(g.page_gold)
                else:
                    unknown += 1
            links2 = any(x["doc_id"] in gold for x in cl[:3])
            links1 = any(d in gold for d, _ in rr1.get(q, [])[:3]) if cond2 == "top" else False
            a1 = bool(v1.loc[q, "g12"])
            sup1 = a1 and bool(v1.loc[q, "top_is_gold"]) and cond2 == "top"
            uns1 = a1 and not sup1
            recs.append({"q": q, "sup1": sup1, "uns1": uns1, "use1": sup1 or (not a1 and links1),
                         "sup2": sup2, "uns2": uns2, "use2": sup2 or (not (sup2 or uns2) and links2), "links2": links2})
        R = pd.DataFrame(recs).set_index("q").astype(float)
        mets = [("supported answer", "sup"), ("unsupported answer", "uns")] + ([("useful", "use")] if cond2 == "top" else [])
        for name, k in mets:
            b = ev.paired_bootstrap(R[k + "2"], R[k + "1"])
            rows.append({"setting": s, "cond": cond2, "metric": name, "v2": R[k + "2"].mean(), "v1": R[k + "1"].mean(),
                         **b, "unknown_v2": unknown})
        # unchecked draft: generator + quote check (no gate 1), only where the generation exists
        if len(v2g):
            ans = v2g.answered0 & v2g.verbatim
            draft.append({"setting": s, "cond": cond2, "n": len(v2g), "n_all": len(v1),
                          "answered": ans.mean(), "supported": (ans & v2g.page_gold).mean(),
                          "unsupported": (ans & ~v2g.page_gold).mean()})
out = pd.DataFrame(rows)
out.to_csv(S8 / "s8_full_comparison.csv", index=False)
pd.DataFrame(draft).to_csv(S8 / "s8_draft_mode.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
print(pd.DataFrame(draft).round(3).to_string(index=False))
