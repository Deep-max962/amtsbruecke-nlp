"""Writes web/data/recorded.json: replies of the real assistant (round 2, Kaggle T4) to questions students new in
Munich ask, saved exactly as the app returned them (normal reply, and the unchecked draft when one was offered).
Run from the project folder after downloading the live test output:

    python -P web/tools/build_recorded.py kaggle/out_live3/live_results.json [kaggle/out_live4/live_results.json ...]

Later files win. The first live test (out_live3) saved a summary of each reply instead of the reply itself; for those,
the reply is rebuilt from the summary (status, answer, quote, page titles and scores, all as the app returned them)
with the app's own rules for the page excerpt, and the item is marked "rebuilt_from_summary".
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
import pipeline as pl  # noqa: E402

DOCS = [__import__("json").loads(l) for l in open(ROOT / "app/index/docs.jsonl", encoding="utf-8")]
BY_TITLE = {}
for d in DOCS:
    BY_TITLE.setdefault(d["title"], d)


def card(title, rel, full=False):
    d = BY_TITLE[title]
    c = {"doc_id": d["doc_id"], "title": d["title"], "url": d["url"], "kind": d["kind"], "relevance": rel}
    if full:
        c["forms"], c["fetched"] = d.get("forms", []), d.get("fetched", "")
    return c


def rebuild(r):
    """The reply the app sent, from the summary the first live test kept (same fields, same excerpt rules)."""
    alts = [card(t, s) for t, s in r["alternatives"]]
    trace = {"query_de": r["query_de"], "translated": True, "gate1": r["gate1"], "gate2": r["gate2"],
             "reranked": [{"title": a["title"], "relevance": a["relevance"]} for a in alts]}
    base = {"question": r["question"], "trace": trace, "timings": r["timings"], "alternatives": alts,
            "draft": r["draft_asked"], "rebuilt_from_summary": True}
    if r["status"] == "abstained":
        g1 = not r["draft_asked"] and not r["gate1"]["passed"]
        return {**base, "status": "abstained", "gate": 1 if g1 else 2, "draft_available": g1,
                "reason": "The assistant cannot confirm that the best official page is the right one." if g1 else
                          "The answer could not be backed by a sentence copied from an official page."}
    d = BY_TITLE[r["doc"]]
    page = pl.normalize_lines(d["text"])
    ok, _, (a, b) = pl.verify_quote(r["quote"], d["text"], 15)
    assert ok, r["question"]
    before, after = page[max(0, a - 240):a], page[b:b + 240]
    if a > 240:
        cut = min([i for i in (before.find("\n"), before.find(". ")) if i >= 0], default=-1)
        before = before[cut + 1:].lstrip() if cut >= 0 else before
    if b + 240 < len(page):
        cut = max(after.rfind("\n"), after.rfind(". ") + 1)
        after = after[:cut] if cut > 0 else after
    rel = next(s for t, s in r["alternatives"] if t == r["doc"])
    return {**base, "status": r["status"], "answer": r["answer"], "quote": page[a:b], "context_before": before,
            "context_after": after, "excerpt_cut": [a > 240, b + 240 < len(page)], "doc": card(r["doc"], rel, True)}


rows = []
for f in sys.argv[1:]:
    for r in json.loads(Path(f).read_text(encoding="utf-8")):
        if r.get("status") in ("error", "odd", None):
            continue
        if "raw" not in r:
            r = {**r, "raw": rebuild(r)}
        rows = [x for x in rows if not (x["question"] == r["question"] and x["draft_asked"] == r["draft_asked"])] + [r]

CHIPS = [  # key, chip label, question (as asked in the live test), in the order shown; missing replies are skipped
    ("register", "Register my address", "How do I register my address after moving to Munich?"),
    ("register1", "Register my address", "How do I register my new address in Munich?"),
    ("study", "Student residence permit", "What do I need for a residence permit to study in Munich?"),
    ("work", "Working while studying", "Can I work while I am studying in Munich?"),
    ("bluecard", "EU Blue Card", "How do I apply for an EU Blue Card in Munich?"),
    ("visa", "Visa", "Do I need a visa to come to Munich?"),
    ("dticket", "Deutschlandticket", "Can I use the Deutschlandticket on the U-Bahn?"),
    ("lostpermit", "Lost residence permit", "I lost my residence permit card. What do I do?"),
    ("wohngeld", "Housing benefit", "Can I get housing benefit for my rented flat?"),
]

items = []
for key, label, q in CHIPS:
    normal = next((r for r in rows if r["question"] == q and not r["draft_asked"]), None)
    draft = next((r for r in rows if r["question"] == q and r["draft_asked"]), None)
    if not normal:
        print(f"skip {key}: no reply recorded")
        continue
    if key == "register1" and any(i["key"] == "register" for i in items):
        continue
    items.append({"key": key, "label": label, "question": q, "normal": normal["raw"],
                  "draft": draft["raw"] if draft and draft.get("raw") and draft["status"] != "error" else None})
    d = draft["raw"] if draft else {}
    print(f"{key}: {normal['status']} | best page: {(normal['alternatives'] or [['-']])[0][0]} | "
          f"draft: {d.get('status')} | {str(d.get('answer'))[:110]}")



def opening(text, limit=330):
    """The first sentences of a page's description, copied as they are (the page's own words, nothing chosen)."""
    t = pl.normalize_lines(text)
    i = t.find("Beschreibung\n")
    t = t[i + len("Beschreibung\n"):] if i >= 0 else t.split("\n", 1)[-1]
    kept = []
    for x in (y.strip() for y in t.split("\n")):
        if not x:
            continue
        if kept and len(x) < 40 and not x.endswith((".", ":", "!", "?")):   # the next section's heading: stop
            break
        kept.append(x)
    t = " ".join(kept)
    if len(t) <= limit:
        return t
    cut = t.rfind(". ", 0, limit)
    return t[:cut + 1] if cut > 80 else t[:limit].rsplit(" ", 1)[0] + " …"


from transformers import MarianMTModel, MarianTokenizer  # noqa: E402
tok = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-de-en")
mt = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-de-en").eval()
for it in items:
    best = it["normal"]["alternatives"][0]
    d = BY_TITLE[best["title"]]
    de = opening(d["text"])
    parts = [x for x in __import__("re").split(r"(?<=[.!?])\s+", de) if x]
    batch = tok(parts, return_tensors="pt", padding=True, truncation=True, max_length=256)
    en = " ".join(tok.batch_decode(mt.generate(**batch, num_beams=4, max_new_tokens=160), skip_special_tokens=True))
    it["best"] = {"title": d["title"], "url": d["url"], "fetched": d.get("fetched", ""), "opening_de": de, "opening_en": en}
    dr = it["draft"] or {}
    if dr.get("status") == "draft" and (dr.get("trace", {}).get("gate2") or {}).get("passed"):
        qs = [x for x in __import__("re").split(r"(?<=[.!?])\s+", " ".join(dr["quote"].split())) if x]
        batch = tok(qs, return_tensors="pt", padding=True, truncation=True, max_length=256)
        it["quote_en"] = " ".join(tok.batch_decode(mt.generate(**batch, num_beams=4, max_new_tokens=160),
                                                   skip_special_tokens=True))
        print(f"     quote → {it['quote_en'][:120]}")
    print(f"  {it['key']}: {d['title']} | {de[:90]} | {en[:90]}")

meta = {"recorded": "2026-12-13", "where": "Kaggle notebook deepand/amts-live-test, one T4 GPU, round-2 app",
        "note": "replies from the app's /answer endpoint; items marked rebuilt_from_summary were rebuilt from the "
        "summary the first live test kept (same status, answer, quote, pages and scores); best.opening_de = the "
        "first sentences of the best page's description, copied; opening_en = OPUS-MT de-en machine translation; "
        "quote_en = OPUS-MT de-en translation of the sentence the draft quoted, which passed the word-for-word check"}
(ROOT / "web/data/recorded.json").write_text(json.dumps({"meta": meta, "items": items}, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
print("written web/data/recorded.json with", len(items), "replies")
