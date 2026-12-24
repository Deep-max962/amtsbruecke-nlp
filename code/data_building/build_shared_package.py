"""Build the shared data package that all three team members load in Colab.

Usage: python -P scripts/build_shared_package.py            (run from the project folder)

Reads  data/raw/mteb_germangovservice/*.parquet, data/processed/*.jsonl, service_official_map.csv
Writes shared/nlp_munich_data/...   (see shared/nlp_munich_data/README.md)  and  shared/nlp_munich_data.zip

Every choice that affects results is fixed here, once, for the whole team:
  * test query ids  = MTEB query ids (356 distinct German questions); English versions keep the same id
  * dev split       = 10 % of the TRAINING services (seed 13), used for every tuning decision
  * S-2026 corpus   = every distinct official service page + the first 3,000 characters of every PDF form with text
  * S-2026 gold     = the official page linked to the test service (30 of 32 test services have one)
  * hard negatives  = BM25 (German Snowball stemming) over training passages of OTHER training services
"""
import difflib
import json
import random
import re
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
PROC, RAW = ROOT / "data" / "processed", ROOT / "data" / "raw"
OUT = ROOT / "shared" / "nlp_munich_data"
sys.path.insert(0, str(ROOT / "shared" / "src"))
import nlp_eval as ev  # noqa: E402  (the shared evaluation module, copied into the package below)

DEV_FRACTION, DEV_SEED, PDF_CHARS, N_NEG = 0.10, 13, 3000, 10

if OUT.exists():
    shutil.rmtree(OUT)
for sub in ["smteb", "s2026", "train", "dev", "meta"]:
    (OUT / "data" / sub).mkdir(parents=True)

report = []


def log(msg):
    print(msg)
    report.append(msg)


def write_jsonl(df, path):
    with open(path, "w", encoding="utf-8") as f:
        for rec in df.to_dict("records"):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_qrels(pairs, path):
    pd.DataFrame(pairs, columns=["query_id", "doc_id", "relevance"]).to_csv(path, sep="\t", index=False)


# ---------------------------------------------------------------- inputs
corpus = pd.read_json(PROC / "corpus.jsonl", lines=True)
q_tr = pd.read_json(PROC / "questions_de_train.jsonl", lines=True)
q_te = pd.read_json(PROC / "questions_de_test.jsonl", lines=True)
smap = pd.read_csv(PROC / "service_official_map.csv")
m_corpus = pd.read_parquet(RAW / "mteb_germangovservice" / "corpus.parquet")
m_queries = pd.read_parquet(RAW / "mteb_germangovservice" / "queries.parquet")
m_qrels = pd.read_parquet(RAW / "mteb_germangovservice" / "qrels.parquet")

# ---------------------------------------------------------------- S-MTEB (official benchmark, MTEB ids)
sm_corpus = pd.DataFrame({"doc_id": m_corpus["_id"], "title": m_corpus["title"], "text": m_corpus["text"]})
qid_by_text = q_te.groupby("question_de")["qid"].apply(list).to_dict()
title_by_text = q_te.groupby("question_de")["title"].first().to_dict()
sm_queries = pd.DataFrame({
    "query_id": m_queries["_id"],
    "text": m_queries["text"],
    "service": [title_by_text[t] for t in m_queries["text"]],
    "lhm_qids": [qid_by_text[t] for t in m_queries["text"]],
})
assert sm_queries["lhm_qids"].map(len).sum() == len(q_te), "every LHM test question must map to an MTEB query"
write_jsonl(sm_corpus, OUT / "data/smteb/corpus.jsonl")
write_jsonl(sm_queries, OUT / "data/smteb/queries_de.jsonl")
write_qrels(zip(m_qrels["query-id"], m_qrels["corpus-id"], m_qrels["score"]), OUT / "data/smteb/qrels.tsv")
log(f"S-MTEB: {len(sm_corpus)} passages, {len(sm_queries)} German queries, {len(m_qrels)} relevance judgements")

# ---------------------------------------------------------------- S-2026 (whole current official site)
pages = pd.read_json(PROC / "official_pages.jsonl", lines=True, dtype={"service_id": str})
n_saved = len(pages)
pages = pages.drop_duplicates("service_id")
pdfs = pd.read_json(PROC / "official_pdfs.jsonl", lines=True, dtype={"pdf_id": str})
pdfs = pdfs[pdfs["text"].str.strip().str.len() > 0]
pdf_title = pdfs["url"].str.rsplit("/", n=1).str[-1].str.replace(r"\.pdf$", "", regex=True, case=False)
all_docs = pd.concat([
    pd.DataFrame({"doc_id": "page_" + pages["service_id"], "kind": "page", "service_id": pages["service_id"],
                  "title": pages["title"], "url": pages["url"], "text": pages["text"]}),
    pd.DataFrame({"doc_id": "form_" + pdfs["pdf_id"].str[:12], "kind": "form", "service_id": "",
                  "title": pdf_title, "url": pdfs["url"], "text": pdfs["text"].str[:PDF_CHARS]}),
], ignore_index=True)
assert all_docs["doc_id"].is_unique

# The site lists one service once per responsible office (e.g. "Reisepass" 7 times, same text, 7 URLs).
# Identical copies are merged into ONE document; otherwise retrieving a copy of the gold page would count as a miss.
# Canonical copy = the URL whose slug best matches the title (the service's own page, not an office page).
def _slug(s):
    s = s.lower()
    for a, b in (("ä", "a"), ("ö", "o"), ("ü", "u"), ("ß", "ss")):
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def _canon_key(r):
    url_slug = r.url.split("/info/")[-1].split("/")[0] if r.kind == "page" else ""
    return (difflib.SequenceMatcher(None, _slug(r.title), url_slug).ratio(), -len(r.url))


all_docs["norm"] = all_docs["kind"] + "|" + all_docs["text"].str.replace(r"\s+", " ", regex=True).str.strip()
alias, keep, other_urls = {}, [], {}
for _, grp in all_docs.groupby("norm", sort=False):
    rows = list(grp.itertuples())
    canon = max(rows, key=_canon_key)
    keep.append(canon.Index)
    other_urls[canon.doc_id] = [r.url for r in rows if r.doc_id != canon.doc_id]
    for r in rows:
        alias[r.doc_id] = canon.doc_id
s26 = all_docs.loc[sorted(keep)].drop(columns="norm").copy()
s26["other_urls"] = s26["doc_id"].map(other_urls)
write_jsonl(s26, OUT / "data/s2026/corpus.jsonl")
pd.DataFrame(sorted((a, c) for a, c in alias.items() if a != c), columns=["alias_doc_id", "doc_id"]).to_csv(
    OUT / "data/s2026/aliases.tsv", sep="\t", index=False)

sid_by_title = {r.dataset_title: str(int(r.official_service_id)) for r in smap.itertuples()
                if pd.notna(r.official_service_id)}
s26_pairs, s26_q, n_moved = [], [], 0
for r in sm_queries.itertuples():
    sid = sid_by_title.get(r.service)
    if sid is not None:
        gold = alias["page_" + sid]
        n_moved += gold != "page_" + sid
        s26_pairs.append((r.query_id, gold, 1))
        s26_q.append(r.query_id)
write_qrels(s26_pairs, OUT / "data/s2026/qrels.tsv")
write_jsonl(sm_queries[sm_queries["query_id"].isin(s26_q)], OUT / "data/s2026/queries_de.jsonl")
n_rows = sm_queries[sm_queries["query_id"].isin(s26_q)]["lhm_qids"].map(len).sum()
n_pages, n_forms = (s26["kind"] == "page").sum(), (s26["kind"] == "form").sum()
log(f"S-2026: {len(pages)} service entries (of {n_saved} saved) = {n_pages} distinct pages after merging identical "
    f"copies (the site repeats a service under each responsible office: {len(pages) - n_pages} copies merged) + "
    f"{n_forms} distinct PDF forms with text (of {len(pdfs)}; first {PDF_CHARS} characters) = {len(s26)} documents")
log(f"S-2026: gold page replaced by its canonical copy for {n_moved} queries; aliases in data/s2026/aliases.tsv")
log(f"S-2026: {len(s26_q)} distinct test queries ({n_rows} of {len(q_te)} LHM test rows) have a gold official page; "
    f"{q_te.title.nunique() - len({sid_by_title.get(t) for t in q_te.title} - {None})} test services have none")

# ---------------------------------------------------------------- dev split (10 % of training services)
train_services = sorted(q_tr["title"].unique())
rng = random.Random(DEV_SEED)
dev_services = sorted(rng.sample(train_services, round(DEV_FRACTION * len(train_services))))
is_dev = q_tr["title"].isin(dev_services)
q_dev, q_fit = q_tr[is_dev].copy(), q_tr[~is_dev].copy()
c_dev = corpus[corpus["title"].isin(dev_services)]
c_fit = corpus[(corpus["split"] == "train") & ~corpus["title"].isin(dev_services)]
assert not set(c_dev["passage_id"]) & set(c_fit["passage_id"])
assert not set(q_fit["title"]) & set(q_te["title"]) and not set(q_dev["title"]) & set(q_te["title"])
dev_queries = q_dev.drop_duplicates("question_de").rename(columns={"qid": "query_id", "question_de": "text"})
write_jsonl(c_dev.rename(columns={"passage_id": "doc_id"})[["doc_id", "title", "text"]], OUT / "data/dev/corpus.jsonl")
write_jsonl(dev_queries[["query_id", "text", "title", "passage_id", "answer_de"]].rename(columns={"title": "service"}),
            OUT / "data/dev/queries_de.jsonl")
write_qrels(zip(dev_queries["query_id"], dev_queries["passage_id"], [1] * len(dev_queries)),
            OUT / "data/dev/qrels.tsv")
log(f"dev split: {len(dev_services)} of {len(train_services)} training services (seed {DEV_SEED}), "
    f"{len(c_dev)} passages, {len(dev_queries)} distinct questions")

# ---------------------------------------------------------------- training data + BM25 hard negatives
write_jsonl(c_fit.rename(columns={"passage_id": "doc_id"})[["doc_id", "title", "text"]], OUT / "data/train/corpus.jsonl")
bm25 = ev.BM25(dict(zip(c_fit["passage_id"], (c_fit["title"] + " " + c_fit["text"]))))
title_of = dict(zip(c_fit["passage_id"], c_fit["title"]))
run = bm25.search(dict(zip(q_fit["qid"], q_fit["question_de"])), k=60)
negs, gold_rank = [], []
for r in q_fit.itertuples():
    ranked = [d for d, _ in run[r.qid]]
    gold_rank.append(ranked.index(r.passage_id) + 1 if r.passage_id in ranked else 999)
    negs.append([d for d in ranked if title_of[d] != r.title][:N_NEG])  # never a passage of the same service
q_fit["hard_negatives"] = negs
assert all(len(n) == N_NEG for n in negs)
write_jsonl(q_fit, OUT / "data/train/questions_de.jsonl")
log(f"training: {len(q_fit)} German questions from {q_fit.title.nunique()} services, {len(c_fit)} passages; "
    f"{N_NEG} BM25 hard negatives each (other services only); BM25 puts the gold passage first for "
    f"{sum(g == 1 for g in gold_rank) / len(gold_rank):.0%} of them")

# ---------------------------------------------------------------- meta: service links, splits
smap.to_csv(OUT / "data/meta/service_official_map.csv", index=False, encoding="utf-8-sig")
split_rows = ([(s, "test") for s in sorted(q_te.title.unique())] + [(s, "dev") for s in dev_services]
              + [(s, "train") for s in train_services if s not in dev_services])
pd.DataFrame(split_rows, columns=["service", "split"]).to_csv(OUT / "data/meta/service_splits.csv", index=False,
                                                               encoding="utf-8-sig")

# ---------------------------------------------------------------- code, docs, sanity baselines
shutil.copy(ROOT / "shared" / "src" / "nlp_eval.py", OUT / "nlp_eval.py")
shutil.copy(ROOT / "shared" / "src" / "README.md", OUT / "README.md")
shutil.copy(ROOT / "shared" / "src" / "00_quickstart_colab.ipynb", OUT / "00_quickstart_colab.ipynb")

log("\nSanity baselines (German questions only; reference numbers that check the package, not the team's results):")
data = ev.load(OUT)
for setting in ["smteb", "s2026", "dev"]:
    d = data[setting]
    for name, searcher in [("BM25", ev.BM25(d.docs)), ("TF-IDF", ev.TfIdf(d.docs))]:
        res = ev.evaluate(searcher.search(d.queries["de"], k=100), d.qrels)
        log(f"  {setting:6s} {name:7s} " + "  ".join(f"{m} {v:.3f}" for m, v in res.mean().items()))

log("\nBM25 check: on 100 S-2026 queries over the whole S-2026 corpus, scores equal bm25s 0.3.17 (method='lucene', k1=1.2, b=0.75) "
    "up to its constant factor 1/(k1+1) (max abs difference 1.4e-6), so the rankings are identical (checked 11 Dec 2026).")
(OUT / "BUILD_REPORT.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
zpath = OUT.parent / "nlp_munich_data.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT.parent))
print(f"\nwritten {OUT} and {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")
