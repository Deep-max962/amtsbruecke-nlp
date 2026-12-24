"""Prepare the demo's document index (no models needed). Run from the project folder:

    python -P app/tools/build_docs.py

Writes app/index/docs.jsonl (the same 1,714 documents as the S-2026 setting of the shared package, plus the links to
each page's PDF forms and the crawl date) and copies the shared nlp_eval.py into app/ so the demo retrieves exactly
like the evaluation.
"""
import json
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import unquote

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
PKG = ROOT / "shared" / "nlp_munich_data"

pages = {}
with open(ROOT / "data/processed/official_pages.jsonl", encoding="utf-8") as f:
    for line in f:
        p = json.loads(line)
        pages.setdefault(str(p["service_id"]), p)


def form_name(url):
    name = unquote(url.rsplit("/", 1)[-1])
    name = re.sub(r"\.pdf$", "", name, flags=re.I)
    name = re.sub(r"[_\-]+", " ", name).strip()
    return name[:1].upper() + name[1:]


out = []
with open(PKG / "data/s2026/corpus.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        rec = {"doc_id": d["doc_id"], "kind": d["kind"], "title": d["title"], "url": d["url"], "text": d["text"]}
        if d["kind"] == "page":
            p = pages[d["service_id"]]
            rec["forms"] = [{"name": form_name(u), "url": u} for u in p.get("pdf_links") or []][:8]
            rec["fetched"] = p["fetched_at"][:10]
        else:
            rec["title"] = form_name(d["url"])
            rec["forms"], rec["fetched"] = [], "2026-12-11"
        out.append(rec)

(APP / "index").mkdir(exist_ok=True)
with open(APP / "index/docs.jsonl", "w", encoding="utf-8") as f:
    for rec in out:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
shutil.copy(ROOT / "shared/src/nlp_eval.py", APP / "nlp_eval.py")
n_forms = sum(len(r["forms"]) for r in out)
print(f"docs.jsonl: {len(out)} documents ({sum(r['kind'] == 'page' for r in out)} pages, "
      f"{sum(r['kind'] == 'form' for r in out)} forms); {n_forms} form links on pages; nlp_eval.py copied")
