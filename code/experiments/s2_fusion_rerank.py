"""Stage 2 (proposal: day 13): fusion (RRF), reranking (Qwen3-Reranker-0.6B), abstention threshold and risk-coverage.

Needs the output of stage 1 (attached as a kernel source). Rules from the proposal:
  * the fusion constant c and the abstention threshold tau are chosen on the DEVELOPMENT split only;
  * the English system = three lists: dense on the English question, dense on its German translation, BM25 on the
    German translation, fused by RRF, top 20 reranked with the ENGLISH question (as the deployed app does).
Outputs (out/): runs, metrics, summary_s2.csv, gaps_s2.csv, rerank_scores/*.tsv, abstention_s2.json, riskcov_s2.csv
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.pip("sentence-transformers>=5.1", "transformers>=4.56", "snowballstemmer", "sacremoses", "sentencepiece")
ev = C.setup("s2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
S1 = C.find_output("summary_s1.csv")           # stage-1 output folder (kernel source)
C.log(f"stage-1 output: {S1}")
for s in ("smteb", "dev"):                      # bring the translated query sets into the package
    for name in ("mt", "mt2de"):
        (C.PKG / "data" / s / f"queries_{name}.jsonl").write_bytes((S1 / "querysets" / s / f"queries_{name}.jsonl").read_bytes())
data = ev.load(C.PKG)
SETTINGS = ("smteb", "s2026", "dev")


def run_of(setting, qset, method):
    return ev.load_run(S1 / "runs" / setting / qset / f"{method}.tsv")


results = {}


def record(setting, qset, name, run):
    st = data[setting]
    p = C.OUT / "runs" / setting / qset
    p.mkdir(parents=True, exist_ok=True)
    ev.save_run(run, p / f"{name}.tsv")
    m = ev.evaluate(run, st.qrels_by_set[qset], query_ids=list(st.queries[qset]))
    (C.OUT / "metrics").mkdir(exist_ok=True)
    m.to_csv(C.OUT / "metrics" / f"{setting}__{qset}__{name}.csv")
    results[(setting, qset, name)] = m
    C.log(f"{setting:6s} {qset:4s} {name:28s} nDCG@10 {m['nDCG@10'].mean():.3f}  R@1 {m['Recall@1'].mean():.3f}  "
          f"R@10 {m['Recall@10'].mean():.3f}  R@20 {recall_at(run, st.qrels_by_set[qset], 20):.3f}")
    return m


def recall_at(run, qrels, k):
    hits = [any(qrels.get(q, {}).get(d, 0) > 0 for d, _ in run.get(q, [])[:k]) for q in qrels]
    return float(np.mean(hits)) if hits else 0.0


# ---------------------------------------------------------------- 1. fusion: lists and ablations
def lists_en(setting, dense="qwen3e"):
    return {"dense_en": run_of(setting, "mt", dense), "dense_de": run_of(setting, "mt2de", dense),
            "bm25_de": run_of(setting, "mt2de", "bm25")}


with C.Timer("choose the fusion constant on dev"):
    L = lists_en("dev")
    c_scores = {}
    for c in (5, 10, 20, 30, 60, 100):
        m = ev.evaluate(ev.rrf(list(L.values()), c=c, k=100), data["dev"].qrels_by_set["mt"])
        c_scores[c] = float(m["nDCG@10"].mean())
    C_BEST = max(c_scores, key=lambda c: (c_scores[c], c == 60))
    C.log(f"dev nDCG@10 by c: {c_scores} -> c = {C_BEST}")

FUSED = {}
with C.Timer("fusion runs"):
    for s in SETTINGS:
        for dense in ("qwen3e", "e5l", "bgem3"):
            L = lists_en(s, dense)
            tag = "" if dense == "qwen3e" else f"_{dense}"
            full = ev.rrf(list(L.values()), c=C_BEST, k=100)
            record(s, "mt", f"rrf3{tag}", full)
            if dense == "qwen3e":
                FUSED[(s, "mt")] = full
                record(s, "mt", "rrf3_c60", ev.rrf(list(L.values()), c=60, k=100))
                for drop in L:   # ablation: remove one list
                    record(s, "mt", f"rrf3_minus_{drop}", ev.rrf([v for k, v in L.items() if k != drop], c=C_BEST, k=100))
        # the German system for German questions: dense-DE + BM25-DE
        FUSED[(s, "de")] = ev.rrf([run_of(s, "de", "qwen3e"), run_of(s, "de", "bm25")], c=C_BEST, k=100)
        record(s, "de", "rrf2", FUSED[(s, "de")])

# ---------------------------------------------------------------- 2. reranker
from sentence_transformers import CrossEncoder  # noqa: E402

RR_NAME, DEPTH, MAXLEN, CHARS = "Qwen/Qwen3-Reranker-0.6B", 20, 1024, 4000


def load_reranker(dtype):
    return CrossEncoder(RR_NAME, device=DEV, model_kwargs={"dtype": dtype}, prompts={"munich": ev.TASK},
                        default_prompt_name="munich", max_length=MAXLEN)


def score_pairs(model, pairs, bs=16):
    order = np.argsort([-len(a) - len(b) for a, b in pairs])
    out = np.zeros(len(pairs))
    for i in range(0, len(pairs), bs):
        idx = order[i:i + bs]
        out[idx] = model.predict([pairs[j] for j in idx], batch_size=bs, show_progress_bar=False,
                                 activation_fn=torch.nn.Sigmoid())
    return out


with C.Timer("fp16 vs fp32 check of the reranker"):
    st = data["s2026"]
    q0 = list(st.queries["mt"])[:10]
    pairs = [(st.queries["mt"][q], st.docs[d][:CHARS]) for q in q0 for d, _ in FUSED[("s2026", "mt")][q][:5]]
    r32 = score_pairs(load_reranker(torch.float32), pairs)
    gc.collect(); torch.cuda.empty_cache()
    r16 = score_pairs(load_reranker(torch.float16), pairs)
    diff = float(np.max(np.abs(r32 - r16)))
    USE16 = bool(np.all(np.isfinite(r16)) and diff < 0.02)
    C.log(f"max |fp32 - fp16| = {diff:.4f} on {len(pairs)} pairs -> use {'fp16' if USE16 else 'fp32'}")
    json.dump({"max_abs_diff": diff, "pairs": len(pairs), "use_fp16": USE16}, open(C.OUT / "reranker_precision_check.json", "w"))
    gc.collect(); torch.cuda.empty_cache()
RR = load_reranker(torch.float16 if USE16 else torch.float32)

SCORES = {}   # (setting, qset, query_variant) -> {qid: {doc: score}}


def rerank_set(setting, qset, query_texts, tag):
    st, fused = data[setting], FUSED[(setting, qset)]
    pairs, keys = [], []
    for q, lst in fused.items():
        if q not in query_texts:
            continue
        for d, _ in lst[:DEPTH]:
            pairs.append((query_texts[q], st.docs[d][:CHARS])); keys.append((q, d))
    sc = score_pairs(RR, pairs)
    S = {}
    for (q, d), v in zip(keys, sc):
        S.setdefault(q, {})[d] = float(v)
    SCORES[(setting, qset, tag)] = S
    pd.DataFrame([(q, d, v) for (q, d), v in zip(keys, sc)], columns=["query_id", "doc_id", "score"]).to_csv(
        C.OUT / "rerank_scores" / f"{setting}__{qset}__{tag}.tsv", sep="\t", index=False)
    rr = {}
    for q, lst in fused.items():   # reranked top 20, then the rest of the fused list (keeps Recall@100 comparable)
        top = sorted(((d, S[q][d]) for d, _ in lst[:DEPTH] if d in S.get(q, {})), key=lambda x: -x[1])
        rr[q] = top + [(d, -1.0 + s) for d, s in lst[DEPTH:]]
    return rr


(C.OUT / "rerank_scores").mkdir(exist_ok=True)
with C.Timer("rerank"):
    for s in SETTINGS:
        st = data[s]
        record(s, "mt", "rrf3+rerank", rerank_set(s, "mt", st.queries["mt"], "q_en"))
        if s == "s2026":   # ablation: rerank with the German translation instead of the English question
            record(s, "mt", "rrf3+rerank_qde", rerank_set(s, "mt", st.queries["mt2de"], "q_mt2de"))
        if s != "dev":
            record(s, "de", "rrf2+rerank", rerank_set(s, "de", st.queries["de"], "q_de"))

# ---------------------------------------------------------------- 3. abstention: tau on dev, then test
def decisions(setting, qset, tag):
    """For every query: best reranker score with the gold page present, whether the top page is gold, and the best
    score once the gold page is removed from the candidates (a question the site cannot answer)."""
    S, qrels = SCORES[(setting, qset, tag)], data[setting].qrels_by_set[qset]
    rows = []
    for q, sc in S.items():
        if not sc:
            continue
        gold = {d for d, r in qrels.get(q, {}).items() if r > 0}
        top = max(sc, key=sc.get)
        no_gold = [v for d, v in sc.items() if d not in gold]
        rows.append({"query_id": q, "best": sc[top], "top_is_gold": top in gold,
                     "best_without_gold": max(no_gold) if no_gold else 0.0})
    return pd.DataFrame(rows)


def decision_accuracy(df, tau):
    """Correct = answer with the gold page on top, or abstain when the page set has no gold (or top is wrong)."""
    ans = df["best"] >= tau
    ok_with_gold = (ans & df["top_is_gold"]) | (~ans & ~df["top_is_gold"])
    ok_without = df["best_without_gold"] < tau
    return float((ok_with_gold.sum() + ok_without.sum()) / (2 * len(df)))


dev_df = decisions("dev", "mt", "q_en")
grid = np.round(np.arange(0.0, 1.0001, 0.01), 2)
acc = [decision_accuracy(dev_df, t) for t in grid]
TAU = float(grid[int(np.argmax(acc))])
C.log(f"tau chosen on dev = {TAU} (decision accuracy {max(acc):.3f}); app default was 0.5 ({decision_accuracy(dev_df, 0.5):.3f})")


def unanswerable_scores():
    """Run the full English pipeline on the out-of-scope questions over the 2026 site and return best reranker scores."""
    from transformers import MarianMTModel, MarianTokenizer
    from sentence_transformers import SentenceTransformer
    U = C.read_jsonl(C.find_input("experiments") / "data_extra" / "queries_unanswerable_en.jsonl")
    en = {r["query_id"]: r["text"] for r in U}
    tok = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-de")
    mt = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-de").to(DEV).eval()
    b = tok(list(en.values()), return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEV)
    with torch.no_grad():
        de = dict(zip(en, tok.batch_decode(mt.generate(**b, num_beams=4, max_new_tokens=200), skip_special_tokens=True)))
    st = data["s2026"]
    emb = np.load(S1 / "emb_s2026_qwen3e.npy").astype(np.float32)
    ids = list(st.docs)
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=DEV, model_kwargs={"dtype": torch.float32},
                                tokenizer_kwargs={"padding_side": "left"})
    qp = ev.PROMPTS["Qwen/Qwen3-Embedding-0.6B"][0]

    def dense(qs):
        e = model.encode(list(qs.values()), prompt=qp, normalize_embeddings=True, convert_to_numpy=True)
        s = e @ emb.T
        return {q: [(ids[i], float(s[j, i])) for i in np.argsort(-s[j])[:100]] for j, q in enumerate(qs)}

    fused = ev.rrf([dense(en), dense(de), ev.BM25(st.docs).search(de, k=100)], c=C_BEST, k=100)
    del model; gc.collect(); torch.cuda.empty_cache()
    out = []
    for q, lst in fused.items():
        sc = score_pairs(RR, [(en[q], st.docs[d][:CHARS]) for d, _ in lst[:DEPTH]])
        out.append({"query_id": q, "text": en[q], "german": de[q], "best": float(sc.max()),
                    "best_doc": lst[int(np.argmax(sc))][0],
                    "best_title": st.doc_meta.set_index("doc_id").loc[lst[int(np.argmax(sc))][0], "title"],
                    "category": next(r["category"] for r in U if r["query_id"] == q)})
    return pd.DataFrame(out)


with C.Timer("abstention on test"):
    report = {"tau": TAU, "tau_grid_accuracy_dev": dict(zip(map(str, grid), acc)), "c": C_BEST, "c_scores_dev": c_scores}
    rc_rows = []
    for s in ("smteb", "s2026"):
        df = decisions(s, "mt", "q_en")
        df.to_csv(C.OUT / f"decisions_{s}_mt.csv", index=False)
        ans = df["best"] >= TAU
        report[s] = {
            "queries": len(df), "coverage": float(ans.mean()),
            "accuracy_answered": float(df.loc[ans, "top_is_gold"].mean()) if ans.any() else None,
            "accuracy_all_without_gate": float(df["top_is_gold"].mean()),
            "abstain_rate_gold_removed": float((df["best_without_gold"] < TAU).mean()),
            "decision_accuracy": decision_accuracy(df, TAU)}
        for t in grid:     # risk-coverage: answering only when best >= t
            a = df["best"] >= t
            rc_rows.append({"setting": s, "tau": float(t), "coverage": float(a.mean()),
                            "risk": float(1 - df.loc[a, "top_is_gold"].mean()) if a.any() else None})
    U = unanswerable_scores()
    U.to_csv(C.OUT / "unanswerable_s2026.csv", index=False)
    report["unanswerable"] = {"n": len(U), "abstained": float((U["best"] < TAU).mean()),
                              "by_category": U.assign(abst=U["best"] < TAU).groupby("category")["abst"].mean().to_dict()}
    pd.DataFrame(rc_rows).to_csv(C.OUT / "riskcov_s2.csv", index=False)
    json.dump(report, open(C.OUT / "abstention_s2.json", "w"), indent=1)
    C.log(f"abstention: {json.dumps({k: v for k, v in report.items() if k not in ('tau_grid_accuracy_dev',)}, default=str)[:1500]}")

# ---------------------------------------------------------------- 4. tables
rows = [{"setting": s, "qset": q, "method": m, **res.mean().round(4).to_dict(), "n": len(res)}
        for (s, q, m), res in results.items()]
pd.DataFrame(rows).to_csv(C.OUT / "summary_s2.csv", index=False)
gaps = []
for s in ("smteb", "s2026"):
    best_single = run_of(s, "mt", "qwen3e")
    base = ev.evaluate(best_single, data[s].qrels_by_set["mt"])["nDCG@10"]
    for name in ("rrf3", "rrf3+rerank"):
        gaps.append({"setting": s, "a": name, "b": "qwen3e (mt, single list)",
                     **ev.paired_bootstrap(results[(s, "mt", name)]["nDCG@10"], base)})
    gaps.append({"setting": s, "a": "rrf3+rerank", "b": "rrf3",
                 **ev.paired_bootstrap(results[(s, "mt", "rrf3+rerank")]["nDCG@10"], results[(s, "mt", "rrf3")]["nDCG@10"])})
    gaps.append({"setting": s, "a": "de rrf2+rerank", "b": "mt rrf3+rerank (gap after the pipeline)",
                 **ev.paired_bootstrap(results[(s, "de", "rrf2+rerank")]["nDCG@10"], results[(s, "mt", "rrf3+rerank")]["nDCG@10"])})
pd.DataFrame(gaps).to_csv(C.OUT / "gaps_s2.csv", index=False)
C.log("=== stage s2 done")
