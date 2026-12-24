"""Stage 1 (proposal: day 12): English query sets by machine translation + every baseline in both settings.

Produces
  pkg/data/smteb/queries_mt.jsonl     Q-MT: the 356 German test questions translated DE->EN (opus-mt-de-en, beam 4)
  pkg/data/smteb/queries_mt2de.jsonl  Q-MT translated back EN->DE (opus-mt-en-de): input of "translate-then-search"
  pkg/data/dev/queries_mt*.jsonl      the same for the development split (thresholds and constants are fixed there)
  out/querysets/train_questions_en_mt.jsonl   the 1,597 training questions in English (fine-tuning ablation "+translated")
  out/runs/<setting>/<qset>/<method>.tsv      top-100 runs, shared format of nlp_eval.save_run
  out/metrics/<setting>__<qset>__<method>.csv per-query nDCG@10, Recall@1, Recall@10, MRR@10
  out/summary_s1.csv, out/gaps_s1.csv         means and paired-bootstrap gaps (German minus English)
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.pip("sentence-transformers>=5.1", "transformers>=4.56", "snowballstemmer", "sacremoses", "sentencepiece")
ev = C.setup("s1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
D = C.PKG / "data"


# ---------------------------------------------------------------- 1. translations
def translate(texts, model_name, batch=32):
    from transformers import MarianMTModel, MarianTokenizer
    tok = MarianTokenizer.from_pretrained(model_name)
    mt = MarianMTModel.from_pretrained(model_name).to(DEV).eval()
    out = []
    for i in range(0, len(texts), batch):
        b = tok(texts[i:i + batch], return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEV)
        with torch.no_grad():
            g = mt.generate(**b, num_beams=4, max_new_tokens=200)
        out += tok.batch_decode(g, skip_special_tokens=True)
    del mt
    torch.cuda.empty_cache()
    return out


with C.Timer("translate DE->EN and back"):
    sets = {s: C.read_jsonl(D / s / "queries_de.jsonl") for s in ("smteb", "dev")}
    train = C.read_jsonl(D / "train" / "questions_de.jsonl")
    src = [r["text"] for s in ("smteb", "dev") for r in sets[s]] + [r["question_de"] for r in train]
    en = translate(src, "Helsinki-NLP/opus-mt-de-en")
    n_sm, n_dev = len(sets["smteb"]), len(sets["dev"])
    en_sets = {"smteb": en[:n_sm], "dev": en[n_sm:n_sm + n_dev]}
    en_train = en[n_sm + n_dev:]
    back = translate(en_sets["smteb"] + en_sets["dev"], "Helsinki-NLP/opus-mt-en-de")
    back_sets = {"smteb": back[:n_sm], "dev": back[n_sm:]}
    for s in ("smteb", "dev"):
        keep = lambda r: {k: r[k] for k in ("query_id", "service") if k in r}  # noqa: E731
        C.write_jsonl(D / s / "queries_mt.jsonl",
                      [{**keep(r), "text": t, "source_de": r["text"]} for r, t in zip(sets[s], en_sets[s])])
        C.write_jsonl(D / s / "queries_mt2de.jsonl",
                      [{**keep(r), "text": t, "via_en": e} for r, t, e in zip(sets[s], back_sets[s], en_sets[s])])
        for name in ("mt", "mt2de"):   # copies for download
            (C.OUT / "querysets" / s).mkdir(parents=True, exist_ok=True)
            (C.OUT / "querysets" / s / f"queries_{name}.jsonl").write_bytes((D / s / f"queries_{name}.jsonl").read_bytes())
    C.write_jsonl(C.OUT / "querysets" / "train_questions_en_mt.jsonl",
                  [{"qid": r["qid"], "question_en": t, "question_de": r["question_de"], "passage_id": r["passage_id"],
                    "title": r["title"]} for r, t in zip(train, en_train)])
    C.log(f"examples: {list(zip(src[:3], en[:3]))}")

data = ev.load(C.PKG)
for s, st in data.items():
    C.log(repr(st))

# ---------------------------------------------------------------- 2. runs
QSETS = ("de", "mt", "mt2de")
results = {}  # (setting, qset, method) -> per-query frame


def record(setting, qset, method, run):
    st = data[setting]
    p = C.OUT / "runs" / setting / qset
    p.mkdir(parents=True, exist_ok=True)
    ev.save_run(run, p / f"{method}.tsv")
    m = ev.evaluate(run, st.qrels_by_set[qset], query_ids=list(st.queries[qset]))
    (C.OUT / "metrics").mkdir(exist_ok=True)
    m.to_csv(C.OUT / "metrics" / f"{setting}__{qset}__{method}.csv")
    results[(setting, qset, method)] = m
    C.log(f"{setting:6s} {qset:6s} {method:8s} nDCG@10 {m['nDCG@10'].mean():.3f}  R@1 {m['Recall@1'].mean():.3f}  "
          f"R@10 {m['Recall@10'].mean():.3f}  n={len(m)}")


with C.Timer("sparse baselines"):
    for s, st in data.items():
        for name, cls in (("tfidf", ev.TfIdf), ("bm25", ev.BM25)):
            r = cls(st.docs)
            for q in QSETS:
                record(s, q, name, r.search(st.queries[q], k=100))

DENSE = {"e5l": "intfloat/multilingual-e5-large-instruct", "bgem3": "BAAI/bge-m3", "qwen3e": "Qwen/Qwen3-Embedding-0.6B"}
for short, name in DENSE.items():
    with C.Timer(f"dense zero-shot {name}"):
        from sentence_transformers import SentenceTransformer
        kw = {"tokenizer_kwargs": {"padding_side": "left"}} if "Qwen3" in name else {}
        model = SentenceTransformer(name, device=DEV, model_kwargs={"dtype": torch.float32}, **kw)
        for s, st in data.items():
            idx = ev.DenseIndex(model, st.docs, model_name=name, batch_size=16, max_seq_length=512)
            np.save(C.OUT / f"emb_{s}_{short}.npy", idx.emb.astype(np.float16)) if s == "s2026" else None
            for q in QSETS:
                record(s, q, short, idx.search(st.queries[q], k=100))
        del model, idx
        gc.collect()
        torch.cuda.empty_cache()

# ---------------------------------------------------------------- 3. tables
rows = [{"setting": s, "qset": q, "method": m, **res.mean().round(4).to_dict(), "n": len(res)}
        for (s, q, m), res in results.items()]
pd.DataFrame(rows).to_csv(C.OUT / "summary_s1.csv", index=False)
gaps = []
for s in data:
    for m in ["tfidf", "bm25", *DENSE]:
        for a, b in (("de", "mt"), ("mt2de", "mt"), ("de", "mt2de")):
            if (s, a, m) in results and (s, b, m) in results:
                g = ev.paired_bootstrap(results[(s, a, m)]["nDCG@10"], results[(s, b, m)]["nDCG@10"])
                gaps.append({"setting": s, "method": m, "a": a, "b": b, **g})
pd.DataFrame(gaps).to_csv(C.OUT / "gaps_s1.csv", index=False)
C.log("=== stage s1 done")
