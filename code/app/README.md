---
title: Amtsbrücke
emoji: 📄
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: other
short_description: English questions, answers from Munich's German pages
---

# Amtsbrücke — English questions, official German answers

Demo of an NLP course project (SRH University Munich, December 2026). Ask about a Munich city service in English;
the assistant finds the official German service page, answers in English and shows the exact German sentence the
answer relies on, checked word for word on the page. If it cannot confirm that a page is the right one, it shows the
three closest official pages instead and offers an unchecked draft.

**Not a service of the City of Munich.** Student project; always check the linked official page.

## How it runs

- Designed for a Hugging Face Space on **ZeroGPU** (free GPU time per visitor; `tools/publish_space.py` creates it with
  `zero-a10g` hardware), or Colab/Kaggle with one or two GPUs (with two, the generator, BGE-M3 and the translator go to the second).
- Pipeline (final round-2 settings, all in `config.json`):
  1. OPUS-MT en-de translates an English question (German questions are not translated);
  2. seven ranked lists, top 100 each: Qwen3-Embedding-0.6B, the fine-tuned encoder (`models/ft_de_mt`) and BGE-M3, each on
     the English question and its German translation, plus BM25 on the German (a German question uses the four German lists);
  3. reciprocal rank fusion, c = 10, top 30;
  4. Qwen3-Reranker-4B scores question + page (first 4,000 characters); final order = 0.6 × reranker + 0.4 × fusion;
  5. Gate 1: best reranker score ≥ τ = 1.0, otherwise the three closest pages and an optional unchecked draft;
  6. Qwen3-1.7B reads the best page (first 6,000 characters) and writes an answer plus one German sentence;
  7. Gate 2: the sentence must occur word for word on the page (at least 15 characters, not just the title).
- `index/docs.jsonl` holds the 1,714 official documents (886 pages, 828 forms), built with `tools/build_docs.py`;
  `index/emb_*.npy` holds one precomputed embedding file per encoder (built once with `tools/build_embeddings.py` on a GPU).
  The index and the fine-tuned encoder are not in the public repository: the documents are crawled City pages, and the
  encoder is re-created with `code/experiments/s4_finetune.py`.
- `config.json` holds every setting, including the abstention threshold, which was chosen on development questions.

## Run elsewhere

```bash
pip install -r requirements.txt gradio==6.33.0
python app.py                      # with a GPU (Colab: APP_SHARE=1 for a public link)
APP_BACKEND=tiny python app.py     # without a GPU: small stand-in models, interface test only
```

No licence has been chosen for the code yet, so no reuse rights are granted. Page content © Landeshauptstadt München, non-commercial course research use; not affiliated with the City of Munich.
