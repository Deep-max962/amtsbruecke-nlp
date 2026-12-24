# Amtsbrücke: Ask in English, Answer from German

**Ask about a Munich city service in English. Get a short English answer from the official German pages, with the German sentence that supports it.**

3-member university team project · Natural Language Processing course · SRH University, Munich campus · December 2026

🌐 **Project website:** https://amtsbruecke.web.app · 💼 **LinkedIn:** [Deepa Narayanaswamy](https://www.linkedin.com/in/deepa-narayanaswamy-351815249)

> Student project. Not a service of the City of Munich. Always check the linked official page.

**▶ 83-second explainer video**: the problem, a recorded example run, the measured results and the limits (no sound; all information is on screen).

https://github.com/user-attachments/assets/dc40132e-a3c6-4914-a023-2e8789c76616

<sub>If the player does not load, download the file: [media/Amtsbruecke_explainer.mp4](media/Amtsbruecke_explainer.mp4).</sub>

> **About this repository:** it holds the team's final notebook, the source code (pipeline, Gradio app, experiment scripts, data-building scripts), the data package built from the City's MIT-licensed question set, and the stage results. Published with the agreement of all three team members. The crawled text of stadt.muenchen.de is **not** included (see "Running the notebooks"), so the notebook needs one rebuilt file before it runs end to end.

---

## The problem

Munich's official city-service information (address registration, residence permits, fees, forms) is published on stadt.muenchen.de in German only. Many people who need it, such as international students, would rather ask in English. Keyword search cannot connect an English question to a German page, because the words do not match.

## Objectives

1. Find out which retrieval approach best connects English questions with German official documents: classical keyword search, translating the question first, multilingual embeddings, or a hybrid of them.
2. Let the assistant hold back instead of inventing an answer when the documents do not support one.

## What the system does

1. Takes a question in English.
2. Finds the matching official German page or form.
3. Writes a short English answer and quotes one German sentence from that page, with a link.
4. If no page answers the question well enough, it does not guess: it shows the closest official pages instead.

In the final configuration the relevance threshold is set strictly, so the app usually shows the three closest official pages first and offers a draft answer only on request, clearly marked as unchecked.

## Architecture and workflow

```mermaid
flowchart TD
    Q[English question] --> T[OPUS-MT<br/>adds a German translation]
    T --> L[Seven ranked lists<br/>3 encoders × EN and DE<br/>+ BM25 on the German]
    L --> F[Reciprocal rank fusion<br/>top 30]
    F --> R[Cross-encoder reranker<br/>Qwen3-Reranker]
    R --> C1{Check 1<br/>best score ≥ threshold?}
    C1 -- no --> N[Show the three closest<br/>official pages]
    C1 -- yes --> G[Qwen3-1.7B reads the best page<br/>English answer + one German sentence]
    G --> C2{Check 2<br/>sentence on the page<br/>word for word?}
    C2 -- no --> X[No answer shown]
    C2 -- yes --> A[English answer<br/>German quote highlighted<br/>link to the official page]
```

| Step | What happens | Model / method |
|---|---|---|
| Translate | The English question gets a German machine translation; the English original is kept too | OPUS-MT (`Helsinki-NLP/opus-mt-en-de`) |
| Search | Seven ranked lists: three sentence encoders, each with the English and the German question, plus keyword search on the German | Qwen3-Embedding-0.6B, a Qwen3-Embedding-0.6B fine-tuned on the City's training questions, BGE-M3; BM25 with German Snowball stemming |
| Fuse | The seven lists are merged so that pages ranked high by several searches rise to the top 30 | Reciprocal rank fusion (RRF) |
| Rerank | A cross-encoder reads the question and each candidate page together and scores the match | Qwen3-Reranker (4B) |
| Check 1 | If the best reranker score is below a threshold, the system abstains and shows the closest pages | Threshold chosen on development questions |
| Answer | A small decoder LLM reads only the best page and writes an English answer plus one German sentence | Qwen3-1.7B |
| Check 2 | The quoted German sentence must occur on the page word for word, or no answer is shown | String matching |

Retrieval does most of the work. The language model only phrases the answer, and every answer shows the evidence it rests on.

## NLP methods used

- **Classical NLP:** regex tokenization, lower-casing, German Snowball stemming, bag of words, TF-IDF and BM25.
- **Machine translation:** OPUS-MT, a Marian encoder-decoder, translates the English question into German.
- **Dense retrieval:** bi-encoders map questions and pages into one vector space; cosine similarity finds neighbours.
- **Transfer learning:** contrastive fine-tuning of Qwen3-Embedding (multiple negatives ranking loss, with hard negatives taken from BM25).
- **Hybrid retrieval:** reciprocal rank fusion of keyword and semantic search lists.
- **Reranking:** a cross-encoder that reads question and page together.
- **Retrieval-augmented generation:** a small LLM answers from the retrieved page only, with a verified quote and abstention when evidence is insufficient.

## Data

- **Questions and answer spans:** `it-at-m/LHM-Dienstleistungen-QA` (City of Munich, MIT licence), German questions with English machine translations (OPUS-MT).
- **Documents:** 1,714 official documents from stadt.muenchen.de (886 service pages and 828 PDF forms), collected in December 2026 for course research. The content belongs to the City of Munich.
- **Two test settings:**

| Setting | What is searched | Test questions |
|---|---|---|
| S-MTEB | 105 passages (MTEB German government-services benchmark) | 356 |
| S-2026 | 1,714 pages and forms of the 2026 site | 332 |

Settings and thresholds were chosen on development questions, not on the test questions.

## Evaluation methodology

- **Retrieval metrics:** nDCG@10, Recall@1, Recall@10 and MRR@10, for English questions and, as a reference, for the original German questions.
- **Baselines:** classical retrieval (TF-IDF, BM25) and zero-shot multilingual encoders, compared with translation, fusion, reranking and fine-tuning.
- **Statistics:** bootstrap confidence intervals and significance tests, with Holm correction for multiple comparisons.
- **Robustness tests** and an **error analysis** of the failures.
- **Answer checks:** abstention on questions the site cannot answer and on off-topic questions, and a small blind comparison (20 questions) of answers with general-purpose chatbots.

## Measured results

All numbers below come from the team's result files and the final notebook. English questions are the City's German test questions machine-translated with OPUS-MT.

**Retrieval on the whole 2026 site (1,714 documents, 332 test questions), nDCG@10**

| Method | German question | English question |
|---|---|---|
| BM25 (keyword search) | 0.554 | 0.002 |
| BM25 on the English question translated back to German | n/a | 0.278 |
| Qwen3-Embedding-0.6B, zero-shot | 0.715 | 0.441 |
| Qwen3-Embedding-0.6B, fine-tuned on German questions + English translations | 0.661 | 0.537 |
| **Final system** (7 lists, RRF, Qwen3-Reranker-4B) | n/a | **0.643** |

With the final system, the right page is among the first three results for **69.9 %** of English test questions (Recall@3). On the smaller S-MTEB setting (105 passages, 356 questions) the final system reaches nDCG@10 **0.911** for English questions.

**Statistical tests** (paired bootstrap over test questions, 95 % confidence intervals, Holm correction for multiple comparisons; whole site, English questions, round 1):

| Comparison | Difference in nDCG@10 | 95 % CI | Significant after Holm |
|---|---|---|---|
| Fusion vs best single list | +0.091 | [+0.063, +0.120] | yes |
| Reranker vs fusion (round 1) | −0.065 | [−0.102, −0.027] | yes: the round-1 reranker made whole-site results **worse** |
| Fine-tuned vs zero-shot encoder | +0.096 | [+0.064, +0.128] | yes |
| Round-1 final system vs zero-shot pipeline | +0.014 | [−0.005, +0.031] | no |

These findings shaped round 2: more lists, a larger reranker and a different fusion constant, chosen on development questions.

**Answers on the whole site (332 English test questions), round 1 → round 2**

| Measure | Round 1 | Round 2 |
|---|---|---|
| Useful reply (right page among the shown links, or a supported answer) | 38.3 % | 69.9 % |
| Answers without valid support | 21.1 % | 0.0 % |
| Answers given without the user asking for a draft | 13.0 % | 0.3 % |

Round 2 is much safer, but it rarely answers on its own: it mostly shows pages and offers drafts marked as unchecked.

**Small chatbot comparison** (20 test questions, graded blind by one AI model): the Amtsbrücke draft was correct 13 times and wrong 3 times; the best general chatbot answering from memory was correct 7 times and wrong 7 times. This is an indication, not a measurement.

Sources: [`results/s6/main_table.csv`](results/s6/main_table.csv), [`results/s6/key_tests.csv`](results/s6/key_tests.csv), [`results/s7/metrics_s7.csv`](results/s7/metrics_s7.csv), [`results/s8/s8_full_comparison.csv`](results/s8/s8_full_comparison.csv), [`results/chat_compare/tally.json`](results/chat_compare/tally.json).

## My contribution

This was a 3-member team project. My part was the evaluation side:

- Classical and zero-shot retrieval baselines
- Evaluation of rank fusion and reranking
- Statistical analysis with Holm correction
- Robustness tests
- Error analysis

The other parts of the system, such as the question sets, the data collection, fine-tuning, the answer model and the app, were built by my teammates.

## Repository contents

| Path | What it is |
|---|---|
| `Amtsbruecke_final.ipynb` | **The final team notebook**, saved with its outputs. It reads the stored stage results and re-runs the classical methods live. |
| `code/experiments/` | Shared pipeline code (`pipeline.py`, `common.py`) and the stage scripts `s1`–`s8` |
| `code/kaggle_kernels/` | One script per stage, exactly as run on free Kaggle GPUs, plus `live/amts_live_demo.ipynb` (the recorded live demo) |
| `code/app/` | The Gradio demo app (`app.py`, `pipeline.py`, `config.json` with the final settings) and its unit tests |
| `code/data_building/` | Scripts that crawled the official pages and built the data package |
| `code/website_tools/` | Scripts behind the figures on the project website |
| `data/` | The data package (questions, relevance labels, MIT-licensed passages) and `nlp_eval.py`: loading, BM25, TF-IDF, dense search, fusion, metrics and paired bootstrap. See `data/NOTICE.md`. |
| `results/` | The stage outputs that the notebook reads (CSV/JSON); two files that quote City page text are left out (see below) |
| `media/` | The explainer video |

### The notebooks

There are two notebooks in the project; nothing else was left out.

**`Amtsbruecke_final.ipynb`**: one notebook for the whole project, in this order:

| Section | Content | Stage script |
|---|---|---|
| 1. Data | the two test settings and the splits | n/a |
| 2. Classical core, re-run live | TF-IDF and BM25 with German and English questions (the cross-lingual gap); stage 1: every encoder zero-shot in both settings | `s1_baselines.py` |
| 3. Fusion and reranking (round 1) | reciprocal rank fusion and the cross-encoder reranker | `s2_fusion_rerank.py` |
| 4. Fine-tuning the encoder | contrastive fine-tuning of Qwen3-Embedding-0.6B | `s3_synthetic.py`, `s4_finetune.py` |
| 5. Answers and the two gates (round 1) | answer generation, relevance gate and quote check | `s5_generate.py` |
| 6. Robustness, statistics and errors | paired bootstrap with Holm correction, robustness tests, error analysis | `s6_robust_stats_errors.py` |
| 7. Round 2 | seven lists, larger reranker, answer settings chosen again | `s7_retrieval_v2.py`, `s8_generate_v2.py` |
| 8. Chatbot comparison | ten systems on 20 test questions | `kaggle_kernels/chat_compare/` |
| 9. Cost per question | cost estimate | n/a |
| 10. Limits | the team's own list of limitations | n/a |

My parts of the work are sections 2, 3 and 6 and their stage scripts (`s1`, `s2`, `s6`).

**`code/kaggle_kernels/live/amts_live_demo.ipynb`**: the live-demo run of the app on a Kaggle T4 GPU (recorded 13 December 2026). It needs a GPU, the models and the search index. Its recorded answers (`results/live_demo/live_results.json`) are not published, because they quote City page text.

## Running the notebooks

**1. Install** (Python 3.12, CPU is enough for the final notebook):

```bash
pip install pandas numpy scikit-learn matplotlib snowballstemmer scipy jupyter
```

**Not included:** `data/data/s2026/corpus.jsonl` (the crawled pages), `results/s8/scored_s8.csv` and `results/live_demo/live_results.json` (both quote City page text). The notebook does not read the last two; `code/website_tools/build_recorded.py` needs `live_results.json`.

**2. Supply the one missing file.** `data/data/s2026/corpus.jsonl` (the 1,714 crawled pages and forms) is not published, because the City's terms of use require its consent for reuse in other publications. The notebook stops at data loading without it (`FileNotFoundError`). An authorised user can rebuild it from the public website with the team's scripts in `code/data_building/`: `crawl_official_pages.py` (polite crawler, one request at a time), then `match_official_pages.py`, `build_dataset.py` and `build_shared_package.py`. These scripts were written for the team's working folder layout, so paths may need adjusting, and the rebuilt pages will differ from December 2026 because the site changes. **This rebuild path was not tested for this release.**

**3. Run** the notebook from the repository root:

```bash
jupyter notebook Amtsbruecke_final.ipynb
```

**What is reproduced:** section 2 recomputes the classical results live; all other sections read the stored stage results in `results/`. The GPU stages (encoders, fine-tuning, reranking, answer generation) are not re-run by the notebook; their scripts are in `code/kaggle_kernels/` and need a GPU, the models below and the corpus.

**Models** (downloaded from Hugging Face by the scripts): Qwen/Qwen3-Embedding-0.6B, BAAI/bge-m3, Qwen/Qwen3-Reranker-4B (round 2; 0.6B in round 1), Qwen/Qwen3-1.7B, Helsinki-NLP/opus-mt-en-de. The fine-tuned encoder is not published; `s4_finetune.py` re-creates it.

**Demo app:** `cd code/app && pip install -r requirements.txt gradio==6.33.0 && python app.py` (GPU), or `APP_BACKEND=tiny python app.py` (CPU stand-in models). The app needs `code/app/index/`, built with `code/app/tools/build_docs.py` and `build_embeddings.py` from the corpus. The full app was not started for this release (no GPU and no corpus here).

### Checks done before publishing (24 December 2026)

- Unit tests on the published files: `cd code/app && python -P -m pytest tests -q` → **22 passed, 12 skipped** (the skipped end-to-end tests need the search index).
- Final notebook on the published files, clean environment, CPU: **stops at data loading without the corpus**; with the corpus file added it runs end to end, **0 errors**, and every result output is identical to the saved notebook (the architecture diagram was redrawn for the final configuration on 24 December 2026; no result changed).
- Both notebooks are valid nbformat 4.5 files; no secrets, tokens, private paths or crawled page text in their outputs. The only e-mail addresses in the data are public City office addresses.

### Licence

The team has not chosen a licence yet, so there is **no LICENSE file**. Being able to view, clone or fork this repository on GitHub does **not** grant any right to reuse, modify or redistribute the code, notebooks or results; all rights stay with the three authors until the team adds a licence. The data built from LHM-Dienstleistungen-QA keeps its MIT licence (`data/NOTICE.md`).

## Limitations

- The English test questions are machine translations of the City's German questions; questions written by real users may be harder.
- The round-2 settings were chosen on development questions, but the round-2 design was made after the first test results.
- On the whole site, no threshold kept wrong answers under 10 % on development questions, so the app shows pages first and marks drafts as unchecked.
- The chatbot comparison is small (20 questions) and was graded by one AI model.
- The pages were collected in December 2026. Fees, deadlines and opening hours can change.
- A verified quote proves the evidence exists, not that the English answer is perfect.
- The system only knows what the City's service pages say. It gives no legal advice.
- The live demo runs only during demonstrations; at other times the website shows recorded example answers.
- The crawled City page corpus is not included, so the notebook needs a rebuilt corpus before it runs end to end, and a rebuilt corpus will not match December 2026 exactly (see "Running the notebooks").

## Possible future work

- Test and simplify the corpus rebuild path, and add a licence once the team has chosen one.
- Re-collect the official pages regularly, so answers stay current.
- Test with more real questions written by English-speaking users.

## Credits

- Course: Natural Language Processing, SRH University, Munich campus.
- Open models: Qwen3-Embedding-0.6B, Qwen3-Reranker, Qwen3-1.7B (Apache 2.0), BGE-M3, OPUS-MT en-de (CC BY 4.0).
- Questions: `it-at-m/LHM-Dienstleistungen-QA`, City of Munich (MIT licence).
- Video: made separately from the team's original film; it quotes one sentence from the City page "Wohnsitzanmeldung" with credit, and uses only text and graphics created for it.
- Page content © Landeshauptstadt München, used for non-commercial course research. Not affiliated with the City of Munich.
