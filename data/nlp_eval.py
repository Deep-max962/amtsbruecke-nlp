"""Shared retrieval toolkit for the Munich city-service project (English questions -> German official pages).

One file, imported by every notebook of the team, so that every number in the report is computed the same way.

    import nlp_eval as ev
    data = ev.load("/content/nlp_munich_data")          # folder unzipped from nlp_munich_data.zip
    d = data["smteb"]                                   # "smteb", "s2026" or "dev"
    run = ev.BM25(d.docs).search(d.queries["de"], k=100)
    ev.evaluate(run, d.qrels).mean()                    # nDCG@10, Recall@1, Recall@10, MRR@10

Conventions (fixed for the whole team, do not change them inside a notebook):
  * run   = {query_id: [(doc_id, score), ...]} sorted best first; save with save_run() to share it
  * qrels = {query_id: {doc_id: relevance}}
  * a query set is a file  queries_<name>.jsonl  with fields  query_id, text  (+ optional "service");
    translations keep the original query_id, so the German and English versions of a question are paired
  * dense models use the prompts in PROMPTS (one task description for every instruction-following model)
"""
from __future__ import annotations

import json
import math
import re
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "1.0 (2026-12-11)"

TASK = "Given a question about a Munich city service, retrieve the official passage that answers it"
PROMPTS = {  # model name -> (query prefix, document prefix)
    "Qwen/Qwen3-Embedding-0.6B": (f"Instruct: {TASK}\nQuery:", ""),
    "intfloat/multilingual-e5-large-instruct": (f"Instruct: {TASK}\nQuery: ", ""),
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "BAAI/bge-m3": ("", ""),
}
SETTINGS = ("smteb", "s2026", "dev")
METRICS = ("nDCG@10", "Recall@1", "Recall@10", "MRR@10")


# ============================================================================ loading
@dataclass
class Setting:
    name: str
    docs: dict            # doc_id -> text given to every retriever (title + text)
    doc_meta: pd.DataFrame
    qrels: dict           # query_id -> {doc_id: relevance}, for the German queries
    queries: dict = field(default_factory=dict)      # set name -> {query_id: text}
    query_meta: dict = field(default_factory=dict)   # set name -> DataFrame (all fields of the file)
    qrels_by_set: dict = field(default_factory=dict) # set name -> qrels for that set

    def __repr__(self):
        sets = ", ".join(f"{k} ({len(v)})" for k, v in self.queries.items())
        return f"Setting {self.name}: {len(self.docs)} documents; query sets: {sets}"


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def _read_qrels(path):
    q = pd.read_csv(path, sep="\t", dtype={"query_id": str, "doc_id": str})
    out = {}
    for r in q.itertuples():
        out.setdefault(r.query_id, {})[r.doc_id] = int(r.relevance)
    return out


def _doc_text(title, text):
    title, text = (title or "").strip(), (text or "").strip()
    return text if not title or text.startswith(title) else f"{title} {text}"


def load(root, settings=SETTINGS) -> dict:
    """Load the package. Every queries_<name>.jsonl found is loaded as query set <name>.

    Relevance for a query set other than "de": a query whose query_id has German qrels (a translation) uses them;
    otherwise, if it has a "service" field (a dataset service title, see data/meta/service_splits.csv), every
    document of that service is relevant (S-2026: its official page). Queries with neither are skipped with a warning
    (unanswerable questions belong to the abstention test, not to retrieval scoring).
    """
    root = Path(root)
    smap = pd.read_csv(root / "data/meta/service_official_map.csv")
    alias_file = root / "data/s2026/aliases.tsv"   # identical copies of a page merged into one document
    alias = dict(pd.read_csv(alias_file, sep="\t", dtype=str).itertuples(index=False)) if alias_file.exists() else {}
    page_of = {}
    for r in smap.itertuples():
        if pd.notna(r.official_service_id):
            pid = f"page_{int(r.official_service_id)}"
            page_of[r.dataset_title] = alias.get(pid, pid)
    out = {}
    for s in settings:
        folder = root / "data" / s
        meta = _read_jsonl(folder / "corpus.jsonl")
        docs = {r.doc_id: _doc_text(r.title, r.text) for r in meta.itertuples()}
        st = Setting(s, docs, meta, _read_qrels(folder / "qrels.tsv"))
        files = {p.stem[len("queries_"):]: p for p in sorted(folder.glob("queries_*.jsonl"))}
        if s == "s2026":  # English sets are written once, in smteb/, and reused here
            files = {**{p.stem[len("queries_"):]: p for p in sorted((root / "data/smteb").glob("queries_*.jsonl"))},
                     **files}
        for name, path in files.items():
            qm = _read_jsonl(path)
            qm["query_id"] = qm["query_id"].astype(str)
            qrels, keep = {}, []
            for r in qm.to_dict("records"):
                qid, svc = r["query_id"], r.get("service")
                if qid in st.qrels:
                    qrels[qid] = st.qrels[qid]
                elif isinstance(svc, str) and svc:
                    if s == "s2026":
                        rel = {page_of[svc]: 1} if page_of.get(svc) in docs else {}
                    else:
                        rel = {d: 1 for d, t in zip(meta["doc_id"], meta["title"]) if t == svc}
                    if rel:
                        qrels[qid] = rel
                if qid in qrels:
                    keep.append(qid)
            skipped = len(qm) - len(keep)
            if skipped and not (s == "s2026" and name != "de"):
                warnings.warn(f"{s}/{name}: {skipped} queries have no relevant document in this setting and are skipped")
            qm = qm[qm["query_id"].isin(keep)].reset_index(drop=True)
            st.queries[name] = dict(zip(qm["query_id"], qm["text"]))
            st.query_meta[name] = qm
            st.qrels_by_set[name] = qrels
        out[s] = st
    return out


# ============================================================================ German tokenisation
try:
    import snowballstemmer
    _STEM = snowballstemmer.stemmer("german")
except ImportError:  # pip install snowballstemmer
    _STEM = None
    warnings.warn("snowballstemmer not installed: BM25/TF-IDF run WITHOUT German stemming (pip install snowballstemmer)")

_WORD = re.compile(r"\w+", re.UNICODE)


@lru_cache(maxsize=None)
def _stem(word):
    return _STEM.stemWord(word) if _STEM else word


def tokenize_de(text):
    """Lower-case words with German Snowball stemming (umlauts kept; digits kept, e.g. fees and form numbers)."""
    return [_stem(w) for w in _WORD.findall(text.lower())]


# ============================================================================ sparse retrievers
def _top_k(ids, scores_row, k):
    k = min(k, len(ids))
    idx = np.argpartition(-scores_row, k - 1)[:k]
    idx = idx[np.argsort(-scores_row[idx], kind="stable")]
    return [(ids[i], float(scores_row[i])) for i in idx]


class BM25:
    """Okapi BM25 (Lucene idf), k1=1.2, b=0.75, German stemming."""

    def __init__(self, docs: dict, k1=1.2, b=0.75):
        from sklearn.feature_extraction.text import CountVectorizer
        self.ids = list(docs)
        self.vec = CountVectorizer(analyzer=tokenize_de)
        tf = self.vec.fit_transform([docs[i] for i in self.ids]).tocsr().astype(np.float64)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        n = tf.shape[0]
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        norm = k1 * (1 - b + b * dl / dl.mean())
        tf.data = self.idf[tf.indices] * tf.data * (k1 + 1) / (tf.data + norm[rows])
        self.w = tf.T.tocsr()  # terms x docs

    def search(self, queries: dict, k=100) -> dict:
        qids = list(queries)
        q = self.vec.transform([queries[i] for i in qids])
        scores = (q @ self.w).toarray()
        return {qid: _top_k(self.ids, scores[j], k) for j, qid in enumerate(qids)}


class TfIdf:
    """TF-IDF (sublinear tf, l2 norm) with German stemming; cosine similarity."""

    def __init__(self, docs: dict):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.ids = list(docs)
        self.vec = TfidfVectorizer(analyzer=tokenize_de, sublinear_tf=True)
        self.m = self.vec.fit_transform([docs[i] for i in self.ids])

    def search(self, queries: dict, k=100) -> dict:
        qids = list(queries)
        scores = (self.vec.transform([queries[i] for i in qids]) @ self.m.T).toarray()
        return {qid: _top_k(self.ids, scores[j], k) for j, qid in enumerate(qids)}


# ============================================================================ dense retriever
class DenseIndex:
    """Encode the documents once, then search any query set. Uses the prompts in PROMPTS unless given."""

    def __init__(self, model, docs: dict, model_name=None, doc_prompt=None, query_prompt=None, batch_size=32,
                 max_seq_length=512):
        name = model_name or getattr(model, "name_or_path", None) or getattr(model, "_model_card_vars", {}).get("model_id")
        qp, dp = PROMPTS.get(name, ("", ""))
        self.query_prompt = qp if query_prompt is None else query_prompt
        self.doc_prompt = dp if doc_prompt is None else doc_prompt
        if name not in PROMPTS and query_prompt is None:
            warnings.warn(f"no prompts registered for {name!r}: using none (add it to PROMPTS for the whole team)")
        self.model, self.batch_size, self.ids = model, batch_size, list(docs)
        if max_seq_length:
            model.max_seq_length = max_seq_length
        self.emb = model.encode([docs[i] for i in self.ids], prompt=self.doc_prompt, batch_size=batch_size,
                                normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)

    def search(self, queries: dict, k=100) -> dict:
        qids = list(queries)
        q = self.model.encode([queries[i] for i in qids], prompt=self.query_prompt, batch_size=self.batch_size,
                              normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        scores = q @ self.emb.T
        return {qid: _top_k(self.ids, scores[j], k) for j, qid in enumerate(qids)}


# ============================================================================ fusion
def rrf(runs, c=60, k=100) -> dict:
    """Reciprocal Rank Fusion (Cormack et al. 2009): score = sum over runs of 1 / (c + rank). Rank-based only."""
    out = {}
    for qid in set().union(*runs):
        acc = {}
        for run in runs:
            for rank, (d, _) in enumerate(run.get(qid, []), start=1):
                acc[d] = acc.get(d, 0.0) + 1.0 / (c + rank)
        out[qid] = sorted(acc.items(), key=lambda x: -x[1])[:k]
    return out


def rerank(run, scores: dict) -> dict:
    """Reorder each list by new scores {query_id: {doc_id: score}} (e.g. from a cross-encoder); unscored docs dropped."""
    return {q: sorted(((d, scores[q][d]) for d, _ in lst if d in scores.get(q, {})), key=lambda x: -x[1])
            for q, lst in run.items()}


# ============================================================================ metrics
def evaluate(run: dict, qrels: dict, query_ids=None) -> pd.DataFrame:
    """Per-query nDCG@10, Recall@1, Recall@10, MRR@10. Default queries: every query of the run that has qrels.

    A query in query_ids with no results counts as 0. Use .mean() for the table, the frame itself for statistics.
    Recall@k = 1 if at least one relevant document is in the top k. Every German / translated query has exactly one
    gold document (in both settings), where this is the usual recall; for a hand-written query whose whole service is
    relevant it asks "did we reach the service?", not "did we list all its passages?".
    """
    qids = [q for q in (query_ids if query_ids is not None else run) if q in qrels]
    rows = {}
    for q in qids:
        rel = qrels[q]
        ranked = [d for d, _ in run.get(q, [])]
        gains = [rel.get(d, 0) for d in ranked[:10]]
        dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
        first = next((i for i, d in enumerate(ranked[:10]) if rel.get(d, 0) > 0), None)
        rows[q] = {
            "nDCG@10": dcg / idcg if idcg else 0.0,
            "Recall@1": float(first == 0),
            "Recall@10": float(first is not None),
            "MRR@10": 0.0 if first is None else 1.0 / (first + 1),
        }
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(METRICS))


def paired_bootstrap(a: pd.Series, b: pd.Series, n=10000, seed=0, alpha=0.05) -> dict:
    """Mean of (a - b) over the queries both have, with a paired bootstrap interval. Interval containing 0 = inconclusive."""
    a, b = a.align(b, join="inner")
    diff = (a - b).to_numpy()
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n, len(diff)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean_diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi), "n_queries": int(len(diff)),
            "conclusive": bool(lo > 0 or hi < 0)}


def table(results: dict, digits=3) -> pd.DataFrame:
    """{name: per-query frame} -> one row per name with the mean of every metric and the number of queries."""
    t = pd.DataFrame({k: v.mean() for k, v in results.items()}).T.round(digits)
    t["queries"] = [len(v) for v in results.values()]
    return t


# ============================================================================ sharing runs
def save_run(run: dict, path, k=100):
    """TSV: query_id, doc_id, rank, score. Exchange runs (e.g. for fusion) instead of re-encoding."""
    rows = [(q, d, r, s) for q, lst in run.items() for r, (d, s) in enumerate(lst[:k], start=1)]
    pd.DataFrame(rows, columns=["query_id", "doc_id", "rank", "score"]).to_csv(path, sep="\t", index=False)


def load_run(path) -> dict:
    df = pd.read_csv(path, sep="\t", dtype={"query_id": str, "doc_id": str}).sort_values(["query_id", "rank"])
    return {q: list(zip(g["doc_id"], g["score"])) for q, g in df.groupby("query_id", sort=False)}
