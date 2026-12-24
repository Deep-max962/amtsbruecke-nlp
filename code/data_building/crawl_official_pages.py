"""Download the current official Munich city-service pages (stadt.muenchen.de/service/info/...)
and the official PDF forms they link to.

Usage: python -P crawl_official_pages.py <project_dir>

Polite crawler: one request at a time, 0.8 s pause, identifies itself, resumes from what is
already saved (safe to re-run). robots.txt of stadt.muenchen.de only blocks ia_archiver.

Writes under <project_dir>/data/raw/official/ :
  html/<service_id>.html     raw page
  pdf/<sha1>.pdf             official PDFs linked from the pages (stadt.muenchen.de only)
  urls.txt                   discovered service URLs
  crawl_log.txt              progress log
and <project_dir>/data/processed/official_pages.jsonl  (one service page per line)
    <project_dir>/data/processed/official_pdfs.jsonl   (one PDF per line, with extracted text)
"""
import hashlib
import io
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

sys.stdout.reconfigure(encoding="utf-8")
proj = Path(sys.argv[1])
base = "https://stadt.muenchen.de"
outdir = proj / "data" / "raw" / "official"
(outdir / "html").mkdir(parents=True, exist_ok=True)
(outdir / "pdf").mkdir(parents=True, exist_ok=True)
proc = proj / "data" / "processed"
logf = open(outdir / "crawl_log.txt", "a", encoding="utf-8")

S = requests.Session()
S.headers["User-Agent"] = "Mozilla/5.0 (compatible; student NLP research project, SRH University Munich)"
PAUSE = 0.8
SVC_RE = re.compile(r"/service/info/([a-z0-9-]+)/(\d+)/")


def log(msg):
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    logf.write(line + "\n")
    logf.flush()


def get(url, method="GET", **kw):
    for attempt in range(3):
        try:
            r = S.request(method, url, timeout=30, **kw)
            time.sleep(PAUSE)
            if r.status_code == 200:
                return r
            log(f"HTTP {r.status_code} {url}")
            return None
        except requests.RequestException as e:
            log(f"error {e.__class__.__name__} {url} (try {attempt + 1})")
            time.sleep(5)
    return None


def service_links(html):
    return {f"{base}/service/info/{m.group(1)}/{m.group(2)}/" for m in SVC_RE.finditer(html)
            if m.group(1) != "a-z"}


# ---------------- 1. discover service URLs
urls_file = outdir / "urls.txt"
if urls_file.exists():
    urls = set(urls_file.read_text(encoding="utf-8").split())
    log(f"loaded {len(urls)} known URLs")
else:
    urls = set()
    keywords = set()
    for letter in "abcdefghijklmnopqrstuvwxyz":
        r = get(f"{base}/service/info/a-z/{letter}/")
        if r:
            keywords |= set(re.findall(r'href="(/service/suche/[^"]+)"', r.text))
    log(f"A-Z keywords: {len(keywords)}")
    for k in sorted(keywords):
        r = get(base + k)
        if r:
            urls |= service_links(r.text)
    log(f"after keyword pages: {len(urls)} URLs")
    for topic in ["ausland-migration", "branchen-berufe", "familie-kind", "freizeit-hobby", "gesundheit-soziales",
                  "schule-bildung", "verkehr-mobilitaet", "wirtschaft", "wohnen-meldewesen"]:
        r = get(f"{base}/buergerservice/{topic}.html")
        if r:
            urls |= service_links(r.text)
    log(f"after topic pages: {len(urls)} URLs")
    # search the site for every service title of the LHM dataset
    titles = pd.read_csv(proc / "corpus.csv").title.unique()
    for i, t in enumerate(sorted(titles)):
        r = get(f"{base}/service/suche/", method="POST", data={"query": t})
        if r:
            urls |= service_links(r.text)
        if i % 50 == 0:
            log(f"title search {i}/{len(titles)}: {len(urls)} URLs")
    urls_file.write_text("\n".join(sorted(urls)), encoding="utf-8")
    log(f"discovered {len(urls)} service URLs")


# ---------------- 2. fetch and parse every service page
def clean(t):
    return re.sub(r"[ \t ]+", " ", re.sub(r"\n\s*\n+", "\n", t)).strip()


SKIP_H2 = {"Seiteninhalt", "Ähnliche Leistungen", "Folgen Sie uns auf unseren Social Media Kanälen:",
           "Übergreifende Links"}


def parse(html, url):
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    title = clean(h1.get_text(" ")) if h1 else ""
    main = soup.find("main") or soup
    for tag in main(["script", "style", "svg", "nav", "form"]):
        tag.decompose()
    sections = {}
    # Each section is a <div class="m-textplus">: a first m-content holding the <h2>, then m-content
    # blocks holding the text (sometimes bare text, sometimes <p>/<ul>).
    for block in main.select("div.m-textplus"):
        h2 = block.find("h2")
        if not h2:
            continue
        name = clean(h2.get_text(" "))
        if name in SKIP_H2 or name.startswith("Immer aktuell"):
            continue
        for li in block.find_all("li"):
            li.insert(0, "- ")
        body = [d.get_text("\n") for d in block.find_all("div", class_="m-content") if not d.find("h2")]
        lines = [clean(x) for x in "\n".join(body).split("\n")]
        txt = "\n".join(dict.fromkeys(x for x in lines if x and x != "-"))
        if txt:
            sections[name] = re.sub(r"-\s*\n", "- ", txt)
    pdfs = sorted({a["href"] if a["href"].startswith("http") else base + a["href"]
                   for a in main.find_all("a", href=True) if a["href"].lower().split("?")[0].endswith(".pdf")})
    links = sorted({a["href"] for a in main.find_all("a", href=True) if a["href"].startswith("http")})
    sid = SVC_RE.search(url).group(2)
    full = title + "\n\n" + "\n\n".join(f"{k}\n{v}" for k, v in sections.items())
    return {"service_id": sid, "url": url, "title": title, "sections": sections, "text": full,
            "pdf_links": pdfs, "external_links": links}


pages = []
for i, u in enumerate(sorted(urls)):
    sid = SVC_RE.search(u).group(2)
    f = outdir / "html" / f"{sid}.html"
    if not f.exists():
        r = get(u)
        if not r:
            continue
        f.write_text(r.text, encoding="utf-8")
    rec = parse(f.read_text(encoding="utf-8"), u)
    rec["fetched_at"] = datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
    if rec["title"] and rec["sections"]:
        pages.append(rec)
    if i % 50 == 0:
        log(f"pages {i}/{len(urls)} ({len(pages)} parsed)")

with open(proc / "official_pages.jsonl", "w", encoding="utf-8") as fo:
    for p in pages:
        fo.write(json.dumps(p, ensure_ascii=False) + "\n")
log(f"service pages saved: {len(pages)}")

# ---------------- 3. official PDFs (only from stadt.muenchen.de)
pdf_urls = sorted({u for p in pages for u in p["pdf_links"] if u.startswith(base)})
log(f"PDF links on stadt.muenchen.de: {len(pdf_urls)}")
pdf_recs = []
for i, u in enumerate(pdf_urls):
    h = hashlib.sha1(u.encode()).hexdigest()
    f = outdir / "pdf" / f"{h}.pdf"
    if not f.exists():
        r = get(u)
        if not r or not r.content.startswith(b"%PDF"):
            continue
        f.write_bytes(r.content)
    try:
        reader = PdfReader(io.BytesIO(f.read_bytes()))
        text = clean("\n".join((pg.extract_text() or "") for pg in reader.pages))
        n_pages = len(reader.pages)
    except Exception as e:  # damaged or encrypted PDF: keep the file, note the problem
        text, n_pages = "", 0
        log(f"PDF unreadable {u}: {e.__class__.__name__}")
    used_by = [p["service_id"] for p in pages if u in p["pdf_links"]]
    pdf_recs.append({"pdf_id": h, "url": u, "file": f"pdf/{h}.pdf", "pages": n_pages,
                     "service_ids": used_by, "text": text})
    if i % 50 == 0:
        log(f"pdfs {i}/{len(pdf_urls)}")

with open(proc / "official_pdfs.jsonl", "w", encoding="utf-8") as fo:
    for p in pdf_recs:
        fo.write(json.dumps(p, ensure_ascii=False) + "\n")
log(f"PDFs saved: {len(pdf_recs)} ({sum(1 for p in pdf_recs if p['text'])} with text)")
log("DONE")
