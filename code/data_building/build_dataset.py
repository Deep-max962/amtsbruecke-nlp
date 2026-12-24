"""Build the processed project dataset from the raw LHM-Dienstleistungen-QA + MTEB files.

Usage: python -P build_dataset.py <raw_dir> <out_dir>

Writes (UTF-8):
  corpus.jsonl               one line per passage: passage_id, title, text, split
  questions_de_train.jsonl   qid, question_de, passage_id, title, answer_de, answer_start
  questions_de_test.jsonl    same fields; identical questions to the MTEB task
  questions_de_train.csv / questions_de_test.csv / corpus.csv   the same, for viewing in Excel
  build_report.txt           counts and checks
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

tr = pd.read_parquet(raw / "lhm" / "train.parquet")
te = pd.read_parquet(raw / "lhm" / "test.parquet")
m_corpus = pd.read_parquet(raw / "mteb_germangovservice" / "corpus.parquet")
m_queries = pd.read_parquet(raw / "mteb_germangovservice" / "queries.parquet")
m_qrels = pd.read_parquet(raw / "mteb_germangovservice" / "qrels.parquet")

report = []


def log(msg):
    print(msg)
    report.append(msg)


def pid(text):
    return "d_" + hashlib.md5(text.encode("utf-8")).hexdigest()


# --- check whether MTEB passage ids are md5 of the text (so our ids match theirs)
m_text_by_id = dict(zip(m_corpus["_id"], m_corpus["text"]))
matches = sum(pid(t) == i for i, t in m_text_by_id.items())
log(f"MTEB corpus ids equal to d_md5(text): {matches}/{len(m_corpus)}")

# --- corpus: every distinct context, train and test
rows = []
for split, df in [("train", tr), ("test", te)]:
    for (title, ctx), _ in df.groupby(["title", "context"], sort=False):
        rows.append({"passage_id": pid(ctx), "title": title, "text": ctx, "split": split})
corpus = pd.DataFrame(rows).drop_duplicates("passage_id")
log(f"corpus passages: {len(corpus)} (train {sum(corpus.split == 'train')}, test {sum(corpus.split == 'test')}); "
    f"services: {corpus.title.nunique()}")

# Does every LHM test context map onto an MTEB corpus document?
# MTEB text may differ from the LHM context (e.g. title prepended), so compare via the qrels instead.
q_text_by_id = dict(zip(m_queries["_id"], m_queries["text"]))
qrel_doc = {q_text_by_id[q]: d for q, d in zip(m_qrels["query-id"], m_qrels["corpus-id"])}
agree = 0
for _, r in te.iterrows():
    d = qrel_doc.get(r.question)
    if d is not None and (m_text_by_id[d] == r.context or r.context in m_text_by_id[d] or m_text_by_id[d] in r.context):
        agree += 1
log(f"LHM test questions whose context matches their MTEB gold document: {agree}/{len(te)}")


def questions(df, split):
    q = pd.DataFrame({
        "qid": [f"{split}_{i}" for i in df["id"]],
        "question_de": df["question"],
        "passage_id": [pid(c) for c in df["context"]],
        "title": df["title"],
        "answer_de": [a["text"][0] for a in df["answers"]],
        "answer_start": [int(a["answer_start"][0]) for a in df["answers"]],
    })
    return q


q_tr, q_te = questions(tr, "train"), questions(te, "test")
dups_tr = q_tr.duplicated("question_de").sum()
dups_te = q_te.duplicated("question_de").sum()
log(f"train questions: {len(q_tr)} ({dups_tr} repeated texts); test questions: {len(q_te)} ({dups_te} repeated texts)")
assert set(q_tr.passage_id) <= set(corpus.passage_id) and set(q_te.passage_id) <= set(corpus.passage_id)
assert not set(q_tr.title) & set(q_te.title), "test services must not appear in training"
log("check: every question points to a passage in the corpus -> OK")
log("check: no test service appears in training -> OK")

for name, df in [("corpus", corpus), ("questions_de_train", q_tr), ("questions_de_test", q_te)]:
    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for rec in df.to_dict("records"):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")

(out / "build_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
log(f"written to {out}")
