### What happens when you ask

1. **Translate.** An English question is translated into German with OPUS-MT (`Helsinki-NLP/opus-mt-en-de`), because the official pages exist only in German. The English original is kept as well. A question written in German is not translated.
2. **Search.** Seven ranked lists are built over all 1,714 official pages and forms: three sentence encoders (Qwen3-Embedding-0.6B, a version of it fine-tuned on the City's training questions, and BGE-M3), each on the English question and on its German translation, plus keyword search (BM25 with German word stems) on the German translation. A German question uses the four German lists. Each list keeps its top 100 documents.
3. **Combine.** Reciprocal rank fusion (c = 10) merges the lists; documents ranked high by several searches rise to the top 30.
4. **Check relevance.** A cross-encoder reranker (Qwen3-Reranker-4B) reads the question and each of the 30 documents together and scores how well the document answers it; the final order blends this score with the fusion score (60 % reranker, 40 % fusion). If the best document's reranker score is below the threshold (τ = 1.0), the assistant does not answer: it shows the three closest official pages and offers an unchecked draft.
5. **Write the answer.** A small language model (Qwen3-1.7B) reads only the best page and writes a short answer, in the language of the question, plus one German sentence copied from the page.
6. **Check the quote.** The German sentence must occur on the page word for word (at least 15 characters, and not just the page title). If it does not, the answer is withheld and the closest pages are shown.

The threshold is strict on purpose: on the development questions searched over the whole site, no lower threshold kept wrong answers under 10 %. In practice the assistant therefore usually shows the closest pages first, and its drafts are marked as unchecked.

Retrieval does the real work; the language model only phrases the answer, and every answer shows the evidence it rests on.

### Data

The 886 distinct service pages and 828 PDF forms of the City of Munich's service finder, collected on 11 December 2026 (the site repeats many services under each responsible office; identical copies are merged), and the City of Munich's question–answer dataset *LHM-Dienstleistungen-QA* (MIT licence), which is also the German benchmark *GermanGovServiceRetrieval* of MTEB. The evaluation of every step is in the project notebook.

### Limits

- The pages were collected on 11 December 2026; fees, deadlines and opening hours can change. Always check the linked official page.
- A verified quote proves the evidence exists, not that the English answer is perfect.
- The assistant knows only what the city's service pages say. It gives no legal advice.
- Questions are not saved to disk; the app keeps the last few questions in memory only, to reuse a search when you ask for a draft.

### Who made it

A university team project with three members, NLP course, SRH University Munich, December 2026.
Open models: Qwen3-Embedding-0.6B, Qwen3-Reranker-4B, Qwen3-1.7B (Apache 2.0), BGE-M3 (MIT), OPUS-MT en-de (CC BY 4.0).
Page content © Landeshauptstadt München, used for non-commercial course research. This site is not affiliated with the City of Munich.
