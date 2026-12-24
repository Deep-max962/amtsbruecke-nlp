### What happens when you ask

1. **Translate.** An English question is translated into German with OPUS-MT, because the official pages exist only in German. The English original is kept as well.
2. **Search.** Three searches run over all official pages and forms of stadt.muenchen.de: by meaning with the English question, by meaning with the German translation (Qwen3-Embedding), and by keywords with the German translation (BM25 with German word stems).
3. **Combine.** Reciprocal rank fusion merges the three lists; documents ranked high by several searches rise to the top 20.
4. **Check relevance.** A reranker (Qwen3-Reranker) reads the question and each of the 20 documents together and scores how well the document answers it. Below the threshold, the assistant abstains.
5. **Write the answer.** A small language model (Qwen3) reads only the best page and writes a short answer plus one German sentence copied from the page.
6. **Check the quote.** The German sentence must occur on the page word for word. If it does not, the answer is withheld.

Retrieval does the real work; the language model only phrases the answer, and every answer shows the evidence it rests on.

### Data

The 886 distinct service pages and 828 PDF forms of the City of Munich's service finder, collected on 11 December 2026 (the site repeats many services under each responsible office; identical copies are merged), and the City of Munich's question–answer dataset *LHM-Dienstleistungen-QA* (MIT licence), which is also the German benchmark *GermanGovServiceRetrieval* of MTEB. The evaluation of every step is in the project notebook.

### Limits

- The pages were collected on 11 December 2026; fees, deadlines and opening hours can change. Always check the linked official page.
- A verified quote proves the evidence exists, not that the English answer is perfect.
- The assistant knows only what the city's service pages say. It gives no legal advice.
- Questions are not stored.

### Who made it

Nicolas Bonilla Vargas, Pavithra Koonapalli and Deepa Narayanaswamy, NLP course, SRH University Munich, December 2026.
Open models: Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B, Qwen3-1.7B (Apache 2.0), OPUS-MT en-de (CC BY 4.0).
Page content © Landeshauptstadt München, used for non-commercial course research. This site is not affiliated with the City of Munich.
