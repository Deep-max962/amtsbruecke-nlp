"""Stage 3 (proposal: synthetic English training queries, SWIM-IR style; training services only).

For every one of the 539 training passages, Qwen3-1.7B (prompted, non-thinking) writes three English questions an
international resident could ask and the passage answers. No dev or test service is ever shown to the generator.
Output: out/synthetic/train_synthetic_en.jsonl  (qid, question_en, passage_id, title, raw)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.pip("transformers>=4.56", "accelerate")
ev = C.setup("s3")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = "Qwen/Qwen3-1.7B"
N_PER = 3
SYSTEM = ("You write realistic search questions. You get one passage from an official page of the City of Munich "
          "(in German). Write exactly {n} different questions in English that an international student or new "
          "resident of Munich might type, each answered by this passage. Use everyday English; keep official German "
          "names (offices, documents) only where a resident would. Vary the wording and the detail asked. "
          "Do not copy German sentences. Output one question per line, nothing else.")

corpus = C.read_jsonl(C.PKG / "data" / "train" / "corpus.jsonl")
dev_titles = {d["title"] for d in C.read_jsonl(C.PKG / "data" / "dev" / "corpus.jsonl")}
assert not dev_titles & {d["title"] for d in corpus}, "dev service in training passages"
C.log(f"{len(corpus)} training passages")

tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV).eval()
torch.manual_seed(13)

WORD_DE = re.compile(r"\b(der|die|das|und|ich|nicht|wie|was|wo|wann|ist|mein|meine|für|ein|eine)\b", re.I)


def clean(line: str) -> str | None:
    q = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip().strip('"')
    if not (15 <= len(q) <= 220) or not q.endswith("?"):
        return None
    if len(WORD_DE.findall(q)) >= 3:  # German, not English
        return None
    return q


rows, B = [], 8
with C.Timer("generate"):
    for i in range(0, len(corpus), B):
        batch = corpus[i:i + B]
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM.format(n=N_PER)},
             {"role": "user", "content": f"Page: {d['title']}\n\n{d['text'][:2500]}"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for d in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to(DEV)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=160, do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for d, t in zip(batch, texts):
            seen = set()
            for k, line in enumerate(t.splitlines()):
                q = clean(line)
                if q and q.lower() not in seen:
                    seen.add(q.lower())
                    rows.append({"qid": f"syn_{d['doc_id']}_{len(seen)}", "question_en": q, "passage_id": d["doc_id"],
                                 "title": d["title"]})
        if i % 80 == 0:
            C.log(f"{i + len(batch)}/{len(corpus)} passages, {len(rows)} questions; e.g. {rows[-1]['question_en'] if rows else ''}")
            C.write_jsonl(C.OUT / "synthetic" / "train_synthetic_en.jsonl", rows)   # keep partial work

C.write_jsonl(C.OUT / "synthetic" / "train_synthetic_en.jsonl", rows)
C.log(f"=== stage s3 done: {len(rows)} questions for {len({r['passage_id'] for r in rows})} passages")
