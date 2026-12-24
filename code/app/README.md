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
license: mit
short_description: English questions, answers from Munich's German pages
---

# Amtsbrücke — English questions, official German answers

Demo of an NLP course project (SRH University Munich, December 2026). Ask about a Munich city service in English;
the assistant finds the official German service page, answers in English and shows the exact German sentence the
answer relies on, checked word for word on the page. If no page answers the question, it says so.

**Not a service of the City of Munich.** Student project; always check the linked official page.

## How it runs

- Hugging Face Space on **ZeroGPU** (free GPU time per visitor). Hardware is chosen in the Space settings.
- Models: Qwen3-Embedding-0.6B (search), Qwen3-Reranker-0.6B (relevance check), Qwen3-1.7B (answer), OPUS-MT en-de (translation).
- `index/docs.jsonl` holds the 1,714 official documents (886 pages, 828 forms); `index/emb_*.npy` their precomputed embeddings
  (built once with `tools/build_embeddings.py` on a GPU).
- `config.json` holds every setting, including the abstention threshold, which is fixed on the development split.

## Run elsewhere

```bash
pip install -r requirements.txt gradio==6.33.0
python app.py                      # with a GPU (Colab: APP_SHARE=1 for a public link)
APP_BACKEND=tiny python app.py     # without a GPU: small stand-in models, interface test only
```

Code: MIT. Page content © Landeshauptstadt München, non-commercial course research use; not affiliated with the City of Munich.
