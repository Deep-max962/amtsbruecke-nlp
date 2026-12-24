"""Adds one more real test example to web/data/examples.json, with the same fields build_examples.py and the later
machine-translation pass wrote (question_de_mt, bm25_mt, excerpt.quote_en_mt), then puts the examples in the order
given by ORDER (most useful for a newcomer first). Run from the project folder:

    python -P web/tools/add_example.py
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
import nlp_eval as ev  # noqa: E402
import pipeline as pl  # noqa: E402

ADD = ("Wohnungsbörse", "Wie ist die Wohnungssituation in München?")
ORDER = ["Wohnungsbörse", "Reisepass", "Abgeschleppte Fahrzeuge, zentrale Verwahrstelle", "Winterdienst und Schneeräumung",
         "Bundesweiter Parkausweis (orange) für Behinderte", "Abmeldung eines Hundes", "Biotonne anmelden oder ummelden",
         "Änderung im Geburtenregister"]

PKG = ROOT / "shared/nlp_munich_data"
path = ROOT / "web/data/examples.json"
data = json.loads(path.read_text(encoding="utf-8"))
have = {e["service"] for e in data["examples"]}

if ADD[0] not in have:
    s26 = ev.load(PKG, settings=("s2026",))["s2026"]
    q_test = [json.loads(l) for l in open(ROOT / "data/processed/questions_de_test.jsonl", encoding="utf-8")]
    mteb_q = [json.loads(l) for l in open(PKG / "data/smteb/queries_de.jsonl", encoding="utf-8")]
    qid_of = {q["text"]: q["query_id"] for q in mteb_q}
    docs = {json.loads(l)["doc_id"]: json.loads(l) for l in open(ROOT / "app/index/docs.jsonl", encoding="utf-8")}
    q = next(x for x in q_test if x["title"] == ADD[0] and x["question_de"] == ADD[1])
    mq = qid_of[q["question_de"]]
    gold = next(iter(s26.qrels[mq]))
    ok, _, (a, b) = pl.verify_quote(q["answer_de"], docs[gold]["text"], min_chars=12)
    assert ok, "the City's answer is no longer on the page"
    bm25 = ev.BM25(s26.docs)

    from transformers import MarianMTModel, MarianTokenizer  # noqa: E402

    def mt(name, texts):
        tok = MarianTokenizer.from_pretrained(name)
        model = MarianMTModel.from_pretrained(name).eval()
        batch = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
        return tok.batch_decode(model.generate(**batch, num_beams=4, max_new_tokens=160), skip_special_tokens=True)

    d = docs[gold]
    page = pl.normalize_lines(d["text"])
    q_en, quote_en = mt("Helsinki-NLP/opus-mt-de-en", [q["question_de"], page[a:b]])
    q_de_mt = mt("Helsinki-NLP/opus-mt-en-de", [q_en])[0]

    def ranking(text):
        ranked = bm25.search({"q": text}, k=50)["q"]
        rank = next((i + 1 for i, (x, _) in enumerate(ranked) if x == gold), None)
        return rank, [{"title": docs[x]["title"], "kind": docs[x]["kind"], "is_gold": x == gold} for x, _ in ranked[:5]]

    lo, hi = max(0, a - 260), min(len(page), b + 260)
    before, after = page[lo:a], page[b:hi]
    if lo > 0:
        cut = min([i for i in (before.find("\n"), before.find(". ")) if i >= 0], default=-1)
        before = before[cut + 1:].lstrip() if cut >= 0 else before
    if hi < len(page):
        cut = max(after.rfind("\n"), after.rfind(". ") + 1)
        after = after[:cut] if cut > 0 else after
    r1, top1 = ranking(q["question_de"])
    r2, top2 = ranking(q_de_mt)
    data["examples"].append({
        "query_id": mq, "service": q["title"], "question_de": q["question_de"], "question_en": q_en,
        "page": {"title": d["title"], "url": d["url"], "fetched": d.get("fetched", ""), "forms": d.get("forms", [])[:4]},
        "excerpt": {"before": before, "quote": page[a:b], "after": after, "cut": [lo > 0, hi < len(page)],
                    "quote_en_mt": quote_en},
        "bm25": {"gold_rank": r1, "top": top1},
        "question_de_mt": q_de_mt,
        "bm25_mt": {"query": "question_de_mt", "gold_rank": r2, "top": top2},
    })
    print(f"added {mq}: EN «{q_en}» | DE back «{q_de_mt}» | quote «{page[a:b]}» → «{quote_en}» | BM25 {r1} / {r2}")

data["examples"].sort(key=lambda e: ORDER.index(e["service"]) if e["service"] in ORDER else len(ORDER))
data["meta"]["order"] = "most useful for someone new in Munich first"
path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
print("order:", [e["service"] for e in data["examples"]])
