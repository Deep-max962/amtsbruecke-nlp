"""Link the 301 services of the LHM-Dienstleistungen-QA dataset (texts from 2022) to the current
official service pages of stadt.muenchen.de (crawled 2026-12-11).

Matching, in order of trust:
  1. exact          - identical normalised title
  2. title          - nearly identical title (difflib ratio >= 0.90)
  3. title_stems    - the content words of the titles agree (6-letter stems, German compounds allowed):
                      both titles >= 75 % covered by the other and cosine >= 0.20, or one title fully
                      contained in the other (>= 30 % the other way) and cosine >= 0.30
  4. content_strong - same text under a new name (TF-IDF cosine >= 0.70)
  5. content        - cosine >= 0.40, at least one shared title stem, and a lead of >= 0.05 over the best
                      page with a different title (variants of one service share a title)
Everything else is reported as 'unmatched' (the service may have been renamed, merged or removed).

For every matched service the script also measures how much the text changed between 2022 and 2026
(TF-IDF cosine between the dataset passages and the current page text).

Usage: python -P scripts/match_official_pages.py <project_dir>
Outputs: data/processed/service_official_map.csv, data/processed/official_match_report.txt
"""
import json
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.stdout.reconfigure(encoding="utf-8")
root = Path(sys.argv[1])
proc = root / "data" / "processed"


def norm(title):
    t = unicodedata.normalize("NFKC", title).lower()
    t = t.replace("ß", "ss")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


corpus = pd.read_json(proc / "corpus.jsonl", lines=True)
services = (corpus.groupby("title")
            .agg(text=("text", " ".join), split=("split", "first"), n_passages=("passage_id", "size"))
            .reset_index())
pages = pd.read_json(proc / "official_pages.jsonl", lines=True, dtype={"service_id": str})
pages = pages.drop_duplicates("service_id").reset_index(drop=True)
print(f"{len(services)} dataset services, {len(pages)} official pages")

page_norm = pages["title"].map(norm).tolist()
norm_to_page = {}
for i, n in enumerate(page_norm):
    norm_to_page.setdefault(n, i)

# Content similarity: one TF-IDF space over dataset services + official pages
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
vec.fit(pd.concat([services["text"], pages["text"]]))
S = cosine_similarity(vec.transform(services["text"]), vec.transform(pages["text"]))

STOP = {"und", "der", "die", "das", "für", "fur", "von", "in", "im", "an", "am", "zur", "zum", "des", "den", "dem",
        "mit", "auf", "bei", "nach", "eine", "einer", "einen", "ein", "oder", "über", "uber", "aus", "sowie", "abs",
        "beantragen", "einrichten", "lassen", "melden", "innen", "ohne", "eines"}


def stems(title):
    # content words of a title, cut to 6 letters, so "Störung"/"Störungen" or "anmelden"/"Anmeldung" agree
    return {w[:6] for w in norm(title).split() if len(w) >= 4 and w not in STOP}


def coverage(a, b):
    # share of the content words of title a that also appear in title b; a word counts when its stem
    # equals a stem of b, shares the first 5 letters with one, or sits inside a German compound of b
    # ("Wohnsitz" in "Wohnsitzanmeldung", "Rente" in "Rentenauskunft")
    sa, sb = stems(a), stems(b)
    if not sa:
        return 0.0
    nb = norm(b).replace(" ", "")
    hit = [s for s in sa if s in sb or s in nb or any(s[:5] == t[:5] for t in sb if len(s) >= 5 and len(t) >= 5)]
    return len(hit) / len(sa)


def titles_agree(a, b, cos):
    ca, cb = coverage(a, b), coverage(b, a)
    if min(ca, cb) >= 0.75:
        return cos >= 0.20                      # both titles say the same thing
    if max(ca, cb) == 1.0 and min(ca, cb) >= 0.3:
        return cos >= 0.30                      # one title is fully contained in the other
    return False


def stem_overlap(a, b):
    return min(coverage(a, b), coverage(b, a))


def margin_vs_other_titles(i, j, order):
    # lead of page j over the best page with a DIFFERENT title (variants of one service share a title)
    for o in order:
        if page_norm[o] != page_norm[j]:
            return S[i, j] - S[i, o]
    return 1.0


rows = []
for i, svc in services.iterrows():
    n = norm(svc["title"])
    ratios = np.array([SequenceMatcher(None, n, p).ratio() for p in page_norm])
    order = np.argsort(-S[i])
    best_title = int(ratios.argmax())
    best_c = int(order[0])
    # candidates: the 5 most similar pages by content and the 5 most similar by title
    cands = list(dict.fromkeys([int(x) for x in order[:5]] + [int(x) for x in np.argsort(-ratios)[:5]]))
    method, j = "unmatched", None
    if n in norm_to_page:
        method, j = "exact", norm_to_page[n]
    elif ratios[best_title] >= 0.90:
        method, j = "title", best_title
    else:
        # title wording agrees (stems) and the content is not unrelated
        ok = [c for c in cands if titles_agree(svc["title"], pages.at[c, "title"], S[i, c])]
        if ok:
            # several pages can qualify (variants of a service): prefer the closest title, then the closest text
            method, j = "title_stems", max(ok, key=lambda c: ratios[c] + S[i, c])
        elif S[i, best_c] >= 0.70:
            method, j = "content_strong", best_c                     # same text, renamed service
        elif (S[i, best_c] >= 0.40
              and max(coverage(svc["title"], pages.at[best_c, "title"]),
                      coverage(pages.at[best_c, "title"], svc["title"])) > 0
              and margin_vs_other_titles(i, best_c, order) >= 0.05):
            method, j = "content", best_c
    rows.append({
        "dataset_title": svc["title"], "split": svc["split"], "n_passages": svc["n_passages"],
        "method": method,
        "official_title": pages.at[j, "title"] if j is not None else "",
        "official_url": pages.at[j, "url"] if j is not None else "",
        "official_service_id": pages.at[j, "service_id"] if j is not None else "",
        "title_ratio": round(float(ratios[j] if j is not None else ratios[best_title]), 3),
        "content_cosine_2022_vs_2026": round(float(S[i, j]), 3) if j is not None else np.nan,
        "n_pdf_links": len(pages.at[j, "pdf_links"]) if j is not None else 0,
        # candidates for a manual check of unmatched services
        "best_title_candidate": pages.at[best_title, "title"],
        "best_content_candidate": pages.at[best_c, "title"],
        "best_content_cosine": round(float(S[i, best_c]), 3),
    })

m = pd.DataFrame(rows)

# Notes from a manual check of the non-exact matches (2026-12-11). In 2026 some services of 2022 are
# split over several pages; the match then points to the closest one and the note names the others.
NOTES = {
    "Altersrenten": "split in 2026: 'Altersrente (Vor-Ort-Termin)' and 'Altersrente (Telefon-Termin)'",
    "Zufahrtserlaubnis für Oktoberfest und Oide Wiesn":
        "split in 2026: also 'Zufahrtserlaubnis für den Oktoberfest-Sperrring'",
    "Anmeldung einer Eheschließung": "split in 2026: 'ohne Auslandsbezug' and 'mit Auslandsbezug'",
    "Wohnsitz anmelden- ummelden mit Änderung der Fahrzeugpapiere":
        "partial: only the residence part; the vehicle-papers part has no page of its own",
    "Übertragung eines Taxi- oder Mietwagenunternehmens":
        "checked: the 2026 page covers the transfer ('Der Antrag auf Übertragung … ist genehmigt worden')",
    "Arbeitslosengeld II": "renamed by law: Arbeitslosengeld II -> Bürgergeld -> Grundsicherungsgeld",
}
m["note"] = m["dataset_title"].map(NOTES).fillna("")
m["needs_review"] = ~m["method"].isin(["exact", "title"])
m.to_csv(proc / "service_official_map.csv", index=False, encoding="utf-8")

matched = m[m["method"] != "unmatched"]
lines = []
lines.append(f"Official-page coverage of the LHM-Dienstleistungen-QA services (crawl 2026-12-11)")
lines.append(f"Dataset services: {len(m)}  (train {sum(m.split == 'train')}, test {sum(m.split == 'test')})")
lines.append(f"Official service pages crawled: {len(pages)}")
lines.append("")
lines.append("Matches by method:")
for k, v in m["method"].value_counts().items():
    lines.append(f"  {k:<10} {v:>4}")
lines.append(f"Covered: {len(matched)} of {len(m)} services ({len(matched) / len(m):.0%})")
for sp in ["train", "test"]:
    sub = m[m.split == sp]
    lines.append(f"  {sp}: {sum(sub.method != 'unmatched')} of {len(sub)}")
lines.append("")
c = matched["content_cosine_2022_vs_2026"]
lines.append("Text change 2022 -> 2026 for matched services (TF-IDF cosine; 1 = same wording):")
lines.append(f"  median {c.median():.2f} | quartiles {c.quantile(.25):.2f} - {c.quantile(.75):.2f} | "
             f"below 0.5: {int((c < 0.5).sum())} services")
lines.append(f"Matched services with at least one official PDF form: {int((matched.n_pdf_links > 0).sum())}")
lines.append("")
lines.append("Examples per method (dataset title  ->  official title):")
for meth in ["title", "title_stems", "content_strong", "content", "unmatched"]:
    ex = m[m.method == meth].head(6)
    for _, r in ex.iterrows():
        tgt = r["official_title"] or f"(best candidates: '{r['best_title_candidate']}' / '{r['best_content_candidate']}' {r['best_content_cosine']})"
        lines.append(f"  [{meth}] {r['dataset_title']}  ->  {tgt}")
report = "\n".join(lines)
(proc / "official_match_report.txt").write_text(report + "\n", encoding="utf-8")
print(report)
