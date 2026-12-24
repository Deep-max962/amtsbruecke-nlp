# Amtsbrücke: Ask in English, Answer from German

**Ask about a Munich city service in English. Get a short English answer from the official German pages, with the German sentence that supports it.**

3-member university team project · Natural Language Processing course · SRH University, Munich campus · December 2026

🌐 **Project website:** https://amtsbruecke.web.app · 💼 **LinkedIn:** [Deepa Narayanaswamy](https://www.linkedin.com/in/deepa-narayanaswamy-351815249)

> Student project. Not a service of the City of Munich. Always check the linked official page.

**▶ 83-second explainer video**: the problem, a recorded example run, the measured results and the limits (no sound; all information is on screen).

https://github.com/user-attachments/assets/dc40132e-a3c6-4914-a023-2e8789c76616

<sub>If the player does not load, download the file: [media/Amtsbruecke_explainer.mp4](media/Amtsbruecke_explainer.mp4).</sub>

> **About this repository:** this is a project overview page. The full source code, experiment scripts and data package are shared team work and include content crawled from stadt.muenchen.de (© City of Munich). They are not published here until the whole team has agreed to a public release and the rights to the crawled page content are clear. Because of this, the project cannot be reproduced from this repository alone.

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

Sources: `results/s6/main_table.csv`, `results/s6/key_tests.csv`, `results/s7/metrics_s7.csv`, `results/s8/s8_full_comparison.csv`, `results/chat_compare/tally.json` in the team's project files (not published here, see below).

## My contribution

This was a 3-member team project. My part was the evaluation side:

- Classical and zero-shot retrieval baselines
- Evaluation of rank fusion and reranking
- Statistical analysis with Holm correction
- Robustness tests
- Error analysis

The other parts of the system, such as the question sets, the data collection, fine-tuning, the answer model and the app, were built by my teammates.

## Reproducibility and code status

- **What is public here:** this overview, the diagram and the explainer video.
- **What is not public yet:** the team's code (pipeline, Gradio app, experiment scripts, notebook) and data package. Publishing them needs the agreement of all three team members and a licence choice, which have not been given yet.
- **City page content:** the crawled text of stadt.muenchen.de cannot be redistributed without the City's consent (its terms of use require consent for reuse in other publications). A future code release would include the crawler scripts instead, so authorised users can rebuild the corpus themselves.
- **Checks already done on the private code (24 Dec 2026):** the app's unit tests pass (22 passed, 12 skipped because they need the search index built from the crawled pages), and the final notebook re-runs end to end on a CPU in a clean environment with identical outputs, when the full data package is present.

## Limitations

- The English test questions are machine translations of the City's German questions; questions written by real users may be harder.
- The round-2 settings were chosen on development questions, but the round-2 design was made after the first test results.
- On the whole site, no threshold kept wrong answers under 10 % on development questions, so the app shows pages first and marks drafts as unchecked.
- The chatbot comparison is small (20 questions) and was graded by one AI model.
- The pages were collected in December 2026. Fees, deadlines and opening hours can change.
- A verified quote proves the evidence exists, not that the English answer is perfect.
- The system only knows what the City's service pages say. It gives no legal advice.
- The live demo runs only during demonstrations; at other times the website shows recorded example answers.
- This repository does not contain the code or data, so the results cannot be reproduced from it alone (see "Reproducibility and code status").

## Possible future work

- Publish the code and the parts of the data that may be shared, with clear setup steps.
- Re-collect the official pages regularly, so answers stay current.
- Test with more real questions written by English-speaking users.

## Credits

- Course: Natural Language Processing, SRH University, Munich campus.
- Open models: Qwen3-Embedding-0.6B, Qwen3-Reranker, Qwen3-1.7B (Apache 2.0), BGE-M3, OPUS-MT en-de (CC BY 4.0).
- Questions: `it-at-m/LHM-Dienstleistungen-QA`, City of Munich (MIT licence).
- Video: made separately from the team's original film; it quotes one sentence from the City page "Wohnsitzanmeldung" with credit, and uses only text and graphics created for it.
- Page content © Landeshauptstadt München, used for non-commercial course research. Not affiliated with the City of Munich.
