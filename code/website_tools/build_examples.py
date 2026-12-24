"""Real examples for the website (no invented content). Run from the project folder:

    python -P web/tools/build_examples.py

For test questions of the City of Munich's own question set (LHM-Dienstleistungen-QA), keep those whose answer
span - marked by the City - still occurs word for word on the current official page (2026 crawl). For each:
the German question, its English machine translation (OPUS-MT de-en, the Q-MT setting of the project), the official
page with the span highlighted, and the real BM25 ranking over the whole 2026 site. Writes web/data/examples.json.
"""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
import nlp_eval as ev  # noqa: E402
import pipeline as pl  # noqa: E402

PKG = ROOT / "shared/nlp_munich_data"
WANT = ["Reisepass", "Abgeschleppte Fahrzeuge, zentrale Verwahrstelle", "Wohngeld – Mietzuschuss für Mietwohnungen",
        "Winterdienst und Schneeräumung", "Abmeldung eines Hundes", "Bundesweiter Parkausweis (orange) für Behinderte",
        "Biotonne anmelden oder ummelden", "Änderung im Geburtenregister"]

s26 = ev.load(PKG, settings=("s2026",))["s2026"]
q_test = [json.loads(l) for l in open(ROOT / "data/processed/questions_de_test.jsonl", encoding="utf-8")]
mteb_q = [json.loads(l) for l in open(PKG / "data/smteb/queries_de.jsonl", encoding="utf-8")]
qid_of = {q["text"]: q["query_id"] for q in mteb_q}
docs = {json.loads(l)["doc_id"]: json.loads(l) for l in open(ROOT / "app/index/docs.jsonl", encoding="utf-8")}
bm25 = ev.BM25(s26.docs)

cands = []
for q in q_test:
    if q["title"] not in WANT or q["question_de"] not in qid_of:
        continue
    mq = qid_of[q["question_de"]]
    if mq not in s26.qrels:
        continue
    gold = next(iter(s26.qrels[mq]))
    ok, _, span = pl.verify_quote(q["answer_de"], docs[gold]["text"], min_chars=12)
    if ok:
        cands.append((q, mq, gold, span))

seen, chosen = set(), []
for c in cands:                      # one question per service, in the WANT order
    if c[0]["title"] not in seen:
        seen.add(c[0]["title"])
        chosen.append(c)
chosen.sort(key=lambda c: WANT.index(c[0]["title"]))
print(f"{len(cands)} test questions keep their answer verbatim on the 2026 page; using {len(chosen)}")

from transformers import MarianMTModel, MarianTokenizer  # noqa: E402
tok = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-de-en")
mt = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-de-en").eval()
batch = tok([c[0]["question_de"] for c in chosen], return_tensors="pt", padding=True)
en = tok.batch_decode(mt.generate(**batch, num_beams=4, max_new_tokens=80), skip_special_tokens=True)

out = []
for (q, mq, gold, (a, b)), q_en in zip(chosen, en):
    d = docs[gold]
    page = pl.normalize_lines(d["text"])
    ranked = bm25.search({"q": q["question_de"]}, k=50)["q"]
    rank = next((i + 1 for i, (x, _) in enumerate(ranked) if x == gold), None)
    lo, hi = max(0, a - 260), min(len(page), b + 260)
    before, after = page[lo:a], page[b:hi]
    if lo > 0:
        cut = min([i for i in (before.find("\n"), before.find(". ")) if i >= 0], default=-1)
        before = before[cut + 1:].lstrip() if cut >= 0 else before
    if hi < len(page):
        cut = max(after.rfind("\n"), after.rfind(". ") + 1)
        after = after[:cut] if cut > 0 else after
    out.append({
        "query_id": mq, "service": q["title"], "question_de": q["question_de"], "question_en": q_en,
        "page": {"title": d["title"], "url": d["url"], "fetched": d.get("fetched", ""), "forms": d.get("forms", [])[:4]},
        "excerpt": {"before": before, "quote": page[a:b], "after": after, "cut": [lo > 0, hi < len(page)]},
        "bm25": {"gold_rank": rank, "top": [{"title": docs[x]["title"], "kind": docs[x]["kind"], "is_gold": x == gold}
                                            for x, _ in ranked[:5]]},
    })
    print(f"- {q['title']}: EN «{q_en}» | BM25 rank of the official page: {rank}")

meta = {"built": "2026-12-11", "source": "LHM-Dienstleistungen-QA test split (City of Munich, MIT); answer spans marked "
        "by the City; pages from the 2026 crawl of stadt.muenchen.de; English = OPUS-MT de-en machine translation; "
        "ranking = BM25 with German stemming over the 1,714 documents",
        "n_test_questions_with_span_on_2026_page": len(cands)}
(ROOT / "web/data").mkdir(exist_ok=True)
(ROOT / "web/data/examples.json").write_text(json.dumps({"meta": meta, "examples": out}, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
print("written web/data/examples.json")
