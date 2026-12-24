"""Encode the demo's documents once with the configured embedder (needs a GPU for the real models).

    python app/tools/build_embeddings.py            # real Qwen3 embedder (Colab T4 or any GPU, ~1-3 min)
    python app/tools/build_embeddings.py --tiny     # small CPU stand-in, only for testing the interface

Writes app/index/emb_<model>.npy and a check file; the app refuses to start if docs.jsonl changed afterwards.
"""
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import pipeline as pl  # noqa: E402

backend = "tiny" if "--tiny" in sys.argv else "real"
cfg = pl.load_config()
if backend == "tiny":
    models = pl.TinyModels(cfg)
else:  # only the embedder is needed here, not the whole pipeline
    import torch
    from sentence_transformers import SentenceTransformer

    class _Emb:
        def __init__(self):
            bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            dtype = torch.bfloat16 if bf16 else torch.float32
            self.m = SentenceTransformer(cfg["models"]["embedder"], device="cuda" if torch.cuda.is_available() else "cpu",
                                         model_kwargs={"dtype": dtype}, tokenizer_kwargs={"padding_side": "left"})
            self.m.max_seq_length = cfg["max_doc_tokens"]
            self.query_prompt, self.doc_prompt = pl.ev.PROMPTS.get(cfg["prompt_key"], ("", ""))

        def encode(self, texts, query):
            return self.m.encode(texts, prompt=self.query_prompt if query else self.doc_prompt, batch_size=16,
                                 normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    models = _Emb()
t = time.time()
p = pl.build_embeddings(cfg, models, backend)
print(f"written {p} in {time.time() - t:.0f} s")
