"""Pick 20 City test questions for the general-chatbot comparison.

Writes two files:
  questions_en.json  - only the English questions (what the outside chat model sees)
  key.json           - City answer span, official page, and our round-2 app output (for grading only)
"""
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
S26 = ROOT / "kaggle/ds/nlp_munich_data/data/s2026"

queries = [json.loads(l) for l in open(S26 / "queries_de.jsonl", encoding="utf8")]
qrels = {}
for row in csv.DictReader(open(S26 / "qrels.tsv", encoding="utf8"), delimiter="\t"):
    qrels.setdefault(row["query_id"], []).append(row["doc_id"])
corpus = {d["doc_id"]: d for d in (json.loads(l) for l in open(S26 / "corpus.jsonl", encoding="utf8"))}
answers = {}
for l in open(ROOT / "experiments/data_extra/test_answers_de.jsonl", encoding="utf8"):
    a = json.loads(l)
    answers[a["qid"]] = a
jobs = {}
for l in open(ROOT / "kaggle/out_s8/out/gen_jobs_test.jsonl", encoding="utf8"):
    j = json.loads(l)
    if j["set"] == "s2026" and j["cond"] == "top":
        jobs[j["query_id"]] = j
scored = {}
for row in csv.DictReader(open(ROOT / "kaggle/out_s8/out/scored_s8.csv", encoding="utf8")):
    if row["set"] == "s2026" and row["cond"] == "top":
        scored[row["query_id"]] = row

pool = []
for q in queries:
    qid = q["query_id"]
    lhm = [answers[x] for x in q.get("lhm_qids", []) if x in answers]
    if not lhm or qid not in jobs or qid not in scored:
        continue
    ans = lhm[0]["answer_de"].strip()
    if not (30 <= len(ans) <= 700):
        continue
    gold = [d for d in qrels.get(qid, []) if d.startswith("page_") and d in corpus]
    if not gold:
        continue
    pool.append((q, ans, gold[0]))

rng = random.Random(17)
rng.shuffle(pool)
picked, seen = [], set()
for q, ans, gold in pool:
    if q["service"] in seen:
        continue
    seen.add(q["service"])
    picked.append((q, ans, gold))
    if len(picked) == 20:
        break

qs, key = [], []
for i, (q, ans, gold) in enumerate(picked, 1):
    qid = q["query_id"]
    page = corpus[gold]
    s = scored[qid]
    qs.append({"n": i, "question": jobs[qid]["question"]})
    key.append({
        "n": i, "query_id": qid, "question_en": jobs[qid]["question"], "question_de": q["text"],
        "service": q["service"], "page_title": page["title"], "page_url": page.get("url"),
        "city_answer_de": ans, "page_text": page["text"],
        "app": {"right_page_in_links": s["links_have_gold"] == "True",
                "draft_quote_verbatim": s["verbatim"] == "True",
                "draft_answer": s["answer"], "draft_quote": s["quote"]},
    })

json.dump(qs, open(OUT / "questions_en.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
json.dump(key, open(OUT / "key.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(f"pool {len(pool)}, picked {len(picked)}", file=sys.stderr)
for x in qs:
    print(x["n"], x["question"])
