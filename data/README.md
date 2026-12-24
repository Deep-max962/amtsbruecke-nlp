# nlp_munich_data — shared data package (v1, 11 Dec 2026)

One package for the whole team, so all three of us train and evaluate on the **same files with the same code**.
Counts and reference scores are in `BUILD_REPORT.txt`; it was built by `scripts/build_shared_package.py`.

## Start in Colab (2 minutes)

1. Put `nlp_munich_data.zip` in your Google Drive, e.g. in `MyDrive/NLP_Final_Project/`.
2. Open `00_quickstart_colab.ipynb` in Colab (or copy this cell into your own notebook):

```python
from google.colab import drive; drive.mount("/content/drive")
!unzip -q -o "/content/drive/MyDrive/NLP_Final_Project/nlp_munich_data.zip" -d /content
!pip -q install snowballstemmer
import sys; sys.path.insert(0, "/content/nlp_munich_data")
import nlp_eval as ev
data = ev.load("/content/nlp_munich_data")
d = data["smteb"]
ev.evaluate(ev.BM25(d.docs).search(d.queries["de"]), d.qrels).mean()
```

## The three evaluation settings

| Setting | Index (documents) | Queries with a gold answer | What it measures |
|---|---|---|---|
| `smteb` | the 105 MTEB test passages (official MTEB ids) | 356 German test questions | comparable with the MTEB leaderboard (*GermanGovServiceRetrieval*) |
| `s2026` | the whole current site: 886 distinct official pages + 828 PDF forms (1,714 documents) | 332 of the 356 (their service has a current page) | realistic search; gold = the linked official page |
| `dev`   | the passages of 27 training services held out | their German questions | **every tuning decision** (fusion constant, threshold, prompt, epochs) |

**Rule:** test questions (smteb / s2026) are only for the final numbers. Nothing is tuned on them.
The 32 test services never occur in training or dev.

## Files

```
nlp_eval.py                     shared code: load, BM25, TF-IDF, DenseIndex, rrf, evaluate, paired_bootstrap, save_run
data/smteb/   corpus.jsonl      doc_id, title, text
              queries_de.jsonl  query_id (MTEB id), text, service, lhm_qids
              qrels.tsv         query_id, doc_id, relevance
data/s2026/   corpus.jsonl      doc_id (page_<id> | form_<id>), kind, service_id, title, url, text, other_urls
              aliases.tsv       merged copy -> kept document (see below)
              queries_de.jsonl  the 332 queries with a gold page
              qrels.tsv
data/dev/     corpus.jsonl, queries_de.jsonl (+ passage_id, answer_de), qrels.tsv
data/train/   corpus.jsonl      passages of the 242 training services (dev removed)
              questions_de.jsonl qid, question_de, passage_id, title, answer_de, answer_start, hard_negatives
data/meta/    service_official_map.csv   dataset service -> official page (url, match method, 2022→2026 text change)
              service_splits.csv         every service and its split (train / dev / test)
```

* `hard_negatives`: the 10 passages BM25 ranks highest for the question **among other training services**
  (never the same service, so never the answer itself). Use the first one, or sample, for MNRL triplets.
* PDF forms are cut to their first 3,000 characters (a few are 200 pages long); the 13 PDFs without a text layer are left out.
* Official pages are in German only (the English version of a page shows the same German text).
* **Identical copies are merged.** The site lists a service once per responsible office ("Reisepass" 7 times, same text,
  7 URLs): 1,186 service entries are only 886 distinct pages. Each group is one document, kept under the service's own
  URL (the others are in `other_urls`); otherwise finding a copy of the gold page would count as a miss.
  `aliases.tsv` maps every merged id to the kept one, and `load()` applies it.

## Adding an English query set (Q-MT, Q-HW, Q-STUD)

Write `data/smteb/queries_<name>.jsonl`, one JSON object per line. `load()` picks it up for `smteb` **and** `s2026`.

* **Translation of a test question** (Q-MT): keep its `query_id` → it is paired with the German original and uses its qrels.
  `{"query_id": "q_e57b75f8...", "text": "What do I need to watch out for if I have bought a taxi company?", "checked": true}`
* **New question** (Q-HW, Q-STUD): a new id and the exact service title from `data/meta/service_splits.csv` (test services only).
  Every passage of that service counts as relevant in `smteb`; its official page in `s2026`.
  `{"query_id": "hw_001", "text": "How do I get my towed car back?", "service": "Abgeschleppte Fahrzeuge, zentrale Verwahrstelle", "mixed_german": false}`
* **Unanswerable** questions have no service: keep them in a separate file for the abstention test (`unanswerable.jsonl`), not as `queries_*.jsonl`.

## Dense models: always use the shared prompts

`ev.DenseIndex(model, d.docs, model_name="Qwen/Qwen3-Embedding-0.6B")` applies `ev.PROMPTS` (one task description for
every instruction-following model; `query:`/`passage:` for E5). Register any new model there, not in a notebook.

## Metrics

`ev.evaluate()` gives per-query nDCG@10 (headline), Recall@1, Recall@10 and MRR@10. Every German and translated query
has exactly one gold document, so Recall@k is the share of queries whose gold document is in the top k. For a
hand-written query whose whole service counts as relevant, Recall@k asks whether *any* passage of the service is in
the top k. The checks of this implementation: BM25 ranks are identical to `bm25s` (Lucene variant), see BUILD_REPORT.

## Sharing results

`ev.save_run(run, "runs/smteb_de_bm25.tsv")` and `ev.load_run(...)`: exchange ranked lists (for fusion, reranking and
statistics) instead of re-encoding. Name runs `<setting>_<queryset>_<method>.tsv`.
For a gap or an improvement, report `ev.paired_bootstrap(per_query_a["nDCG@10"], per_query_b["nDCG@10"])`;
an interval containing 0 is inconclusive.

## Licence and sources

LHM-Dienstleistungen-QA (City of Munich, MIT, commit `ed40131`) and MTEB GermanGovServiceRetrieval (MIT, commit `a6cf813`);
official pages and forms © Landeshauptstadt München, crawled 11 Dec 2026, for non-commercial course research only.
Do not publish this package.
