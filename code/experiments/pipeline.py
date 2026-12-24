"""Answer pipeline of the demo: English question -> official German page -> English answer + verified German quote.

    question ─► language check ─► OPUS-MT EN→DE ─► ranked lists (each encoder on the English question and on its
             German translation, plus BM25 on the German) ─► RRF fusion (top 30) ─► reranker, blended with the fusion
             score ─► Gate 1: reranker score of the best page ≥ τ ?
             ─► generator reads the best k pages (JSON: page, answer, one German quote)
             ─► Gate 2: quote verbatim on a shown page ? ─► English answer + German quote + link   (any "no" → abstain)

Every setting (encoders, lists, c, reranker, blend weight, k, τ, generator) comes from config.json; the values there
are the ones chosen on the development questions (see experiments/s7_retrieval_v2.py and s8_generate_v2.py).

Backends: "real" (Qwen models on a GPU: Hugging Face ZeroGPU or Colab) and "tiny" (small CPU stand-ins, used only
to test the code path and the interface; its answers are placeholders).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import numpy as np

import nlp_eval as ev

HERE = Path(__file__).resolve().parent


def load_config(path=HERE / "config.json") -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ============================================================================ text utilities
_TRANS = str.maketrans({"„": '"', "“": '"', "”": '"', "«": '"', "»": '"', "‚": "'", "‘": "'", "’": "'",
                        "–": "-", "—": "-", " ": " ", " ": " ", "­": "", "​": ""})


def normalize(text: str) -> str:
    """Unicode NFKC, one kind of quote mark and dash, single spaces. Applied to page and quote alike."""
    text = unicodedata.normalize("NFKC", text or "").translate(_TRANS)
    return re.sub(r"\s+", " ", text).strip()


def normalize_lines(text: str) -> str:
    """normalize() line by line, keeping line breaks (headings stay on their own line when shown)."""
    return "\n".join(n for n in (normalize(line) for line in (text or "").splitlines()) if n)


def verify_quote(quote: str, page_text: str, min_chars: int = 15):
    """Gate 2. True only if the quote occurs word for word on the page (after normalize(), same case;
    any whitespace, including a line break, matches a space).

    Returns (ok, reason, (start, end) of the quote in normalize_lines(page_text) or None).
    The model may wrap the quote in quotation marks or add a final full stop or ellipsis: those edges are ignored.
    """
    q = normalize(quote).strip(" \"'…")
    q = re.sub(r"^\.\.\.\s*|\s*\.\.\.$", "", q)
    page = normalize_lines(page_text)
    if len(q) < min_chars:
        return False, f"the quote is shorter than {min_chars} characters", None
    for cand in (q, q.rstrip(".")):
        m = re.search(r"\s+".join(map(re.escape, cand.split(" "))), page)
        if m:
            return True, "found word for word on the page", (m.start(), m.end())
    return False, "the quote does not occur word for word on the page", None


_DE_WORDS = set("ich du sie wir ihr der die das den dem des ein eine einen einem einer und oder nicht ist sind "
                "wie was wo wann warum welche welcher welches kann muss brauche benötige mein meine meinen für "
                "mit bei von zu zum zur auf im in an".split())
_EN_WORDS = set("i you he she we they the a an and or not is are how what where when why which can must need "
                "my for with at of to on in do does get".split())


def looks_german(text: str) -> bool:
    """Function-word vote; umlauts and ß count for German. Used only to skip translating German questions."""
    words = re.findall(r"[a-zäöüß]+", text.lower())
    de = sum(w in _DE_WORDS for w in words) + 2 * len(re.findall(r"[äöüß]", text.lower()))
    en = sum(w in _EN_WORDS for w in words)
    return de > en


def parse_json_answer(raw: str) -> dict:
    """Read {"answer": ..., "quote": ...} from the generator output, tolerating code fences or extra text."""
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)
    for m in re.finditer(r"\{.*?\}", raw, flags=re.S):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "answer" in obj:
                return {"answer": str(obj.get("answer", "")).strip(), "quote": str(obj.get("quote", "")).strip()}
        except json.JSONDecodeError:
            continue
    a = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    q = re.search(r'"quote"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    return {"answer": a.group(1).strip() if a else "", "quote": q.group(1).strip() if q else ""}


# ============================================================================ prompts
SYSTEM_PROMPT = """You help international residents of Munich with city services.
You get one official page of the City of Munich (in German) and a question.
Use ONLY that page. Reply with one JSON object and nothing else:
{"answer": "...", "quote": "..."}
- "answer": at most 3 short sentences, written in {lang} (the language of the question), even though the page is in German. Keep official German names of offices, documents and forms, with a short explanation in brackets where helpful.
- "quote": ONE sentence copied EXACTLY, character by character, from the page, in German, that supports the answer. Do not translate, shorten or correct it.
If the page does not answer the question, reply {"answer": "NOT_FOUND", "quote": ""}."""


def user_prompt(question: str, doc: dict, max_chars: int, lang: str = "English") -> str:
    return (f"Official page: {doc['title']}\nURL: {doc['url']}\n\n{doc['text'][:max_chars]}\n\n"
            f"Question: {question}\n\n"
            f'Reply with the JSON object only. The "answer" must be in {lang}; the "quote" stays in German.')


MULTI_SYSTEM = """You help international residents of Munich with city services.
You get up to three official pages of the City of Munich (in German), numbered [1], [2], [3], and a question.
Use ONLY these pages. Reply with one JSON object and nothing else:
{"page": 1, "answer": "...", "quote": "..."}
- "page": the number of the ONE page your answer comes from.
- "answer": at most 3 short sentences, written in {lang} (the language of the question), even though the pages are in German. Keep official German names of offices, documents and forms, with a short explanation in brackets where helpful.
- "quote": ONE sentence copied EXACTLY, character by character, from that page, in German, that supports the answer. Do not translate, shorten or correct it.
If none of the pages answers the question, reply {"page": 0, "answer": "NOT_FOUND", "quote": ""}."""


def multi_user(question: str, docs: list, max_chars: int, lang: str = "English") -> str:
    body = "\n\n".join(f"[{i}] Official page: {d['title']}\nURL: {d['url']}\n\n{d['text'][:max_chars]}"
                       for i, d in enumerate(docs, start=1))
    return (f"{body}\n\nQuestion: {question}\n\n"
            f'Reply with the JSON object only. The "answer" must be in {lang}; the "quote" stays in German.')


def gen_messages(question: str, docs: list, lang: str, cfg: dict) -> list:
    """One page: the round-1 prompt. Several: the numbered-pages prompt (the model says which page it used)."""
    if len(docs) == 1:
        return [{"role": "system", "content": SYSTEM_PROMPT.replace("{lang}", lang)},
                {"role": "user", "content": user_prompt(question, docs[0], cfg["gen_page_chars"], lang)}]
    return [{"role": "system", "content": MULTI_SYSTEM.replace("{lang}", lang)},
            {"role": "user", "content": multi_user(question, docs, cfg.get("gen_page_chars_multi", 4000), lang)}]


def claimed_page(raw: str) -> int:
    m = re.search(r'"page"\s*:\s*(\d+)', raw or "")
    return int(m.group(1)) if m else 1


def embedder_specs(cfg: dict) -> dict:
    """short name -> (model id or folder, prompt key). Old configs name one embedder: it becomes "dense"."""
    m = cfg["models"]
    if "embedders" in m:
        return {k: (v["model"], v.get("prompt_key", v["model"])) for k, v in m["embedders"].items()}
    return {"dense": (m["embedder"], cfg.get("prompt_key", m["embedder"]))}


# ============================================================================ model backends
class RealModels:
    """Encoders, reranker and generator (Qwen3 family, BGE-M3) + OPUS-MT on one or two GPUs.

    Precision: bf16 everywhere on cards that have it (ZeroGPU, A100, L4). On a T4 each model takes the precision the
    experiments used (config "dtypes": encoders fp32, the 4B reranker fp16, ...); cfg["dtype"] fills the gaps.
    Placement: with two GPUs, the roles listed in config "second_gpu" go to the second card.
    """

    def __init__(self, cfg: dict, device: str = "cuda"):
        import torch
        from sentence_transformers import CrossEncoder, SentenceTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer, MarianMTModel, MarianTokenizer

        self.torch, self.cfg = torch, cfg
        cuda = device == "cuda" and torch.cuda.is_available()
        # native bf16 only (Ampere or newer): recent PyTorch reports bf16 as supported on a T4 through slow emulation
        self.bf16 = cuda and torch.cuda.get_device_capability(0)[0] >= 8
        two = cuda and torch.cuda.device_count() > 1
        second = set(cfg.get("second_gpu", []))
        self.dev = lambda role: ("cuda:1" if two and role in second else "cuda:0") if cuda else "cpu"  # noqa: E731
        m = cfg["models"]
        self.embedders, self.prompts = {}, {}
        for key, (name, prompt_key) in embedder_specs(cfg).items():
            kw = {"tokenizer_kwargs": {"padding_side": "left"}} if "Qwen" in prompt_key else {}
            e = SentenceTransformer(_resolve(name), device=self.dev(key), model_kwargs={"dtype": self._dt(key)}, **kw)
            e.max_seq_length = cfg["max_doc_tokens"]
            self.embedders[key], self.prompts[key] = e, ev.PROMPTS.get(prompt_key, ("", ""))
        self.reranker = CrossEncoder(m["reranker"], device=self.dev("reranker"), model_kwargs={"dtype": self._dt("reranker")},
                                     prompts={"munich": ev.TASK}, default_prompt_name="munich",
                                     max_length=cfg["rerank_max_tokens"])
        self.mt_tok = MarianTokenizer.from_pretrained(m["translator"])
        self.mt = MarianMTModel.from_pretrained(m["translator"]).to(self.dev("translator")).eval()
        self.gen_tok = AutoTokenizer.from_pretrained(m["generator"], padding_side="left")
        self.gen = AutoModelForCausalLM.from_pretrained(m["generator"], dtype=self._dt("generator")).to(self.dev("generator")).eval()

    def _dt(self, role):
        if self.bf16:
            return self.torch.bfloat16
        name = self.cfg.get("dtypes", {}).get(role) or self.cfg.get("dtype") or "float32"
        return getattr(self.torch, name)

    @property
    def embedder_keys(self):
        return list(self.embedders)

    def encode(self, texts, query: bool, key: str):
        qp, dp = self.prompts[key]
        return self.embedders[key].encode(texts, prompt=qp if query else dp, batch_size=16, normalize_embeddings=True,
                                          convert_to_numpy=True, show_progress_bar=False)

    def translate(self, text: str) -> str:
        # sentence by sentence: OPUS-MT given two sentences at once often drops the second one
        parts = [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x] or [text]
        with self.torch.no_grad():
            batch = self.mt_tok(parts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.dev("translator"))
            out = self.mt.generate(**batch, num_beams=4, max_new_tokens=160)
        return " ".join(self.mt_tok.decode(o, skip_special_tokens=True) for o in out)

    def rerank(self, query: str, texts: list) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # similar lengths per batch: less padding
        pairs = [(query, texts[i]) for i in order]
        bs = 8
        while True:   # one GPU holds every model: long pages can run it out of memory, so retry in smaller batches
            try:
                sc = self.reranker.predict(pairs, batch_size=bs, show_progress_bar=False,
                                           activation_fn=self.torch.nn.Sigmoid())
                break
            except self.torch.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs //= 2
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        out = np.empty(len(texts), dtype=float)
        out[order] = np.asarray(sc, dtype=float)
        return out

    def generate(self, question: str, docs: list, lang: str) -> str:
        g = self.cfg["generation"]
        text = self.gen_tok.apply_chat_template(gen_messages(question, docs, lang, self.cfg), tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
        inputs = self.gen_tok([text], return_tensors="pt").to(self.dev("generator"))
        self.torch.manual_seed(int(hashlib.md5(question.encode()).hexdigest(), 16) % 2**31)  # same question, same answer
        with self.torch.no_grad():
            out = self.gen.generate(**inputs, max_new_tokens=g["max_new_tokens"], do_sample=True,
                                    temperature=g["temperature"], top_p=g["top_p"], top_k=g["top_k"],
                                    pad_token_id=self.gen_tok.pad_token_id)
        return self.gen_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def _resolve(name: str) -> str:
    """A model folder named relative to the app (e.g. models/ft_de_mt) or found by the APP_MODELS search path."""
    for base in [HERE, *[Path(p) for p in os.environ.get("APP_MODELS", "").split(os.pathsep) if p]]:
        if (base / name).is_dir():
            return str(base / name)
    return name


class TinyModels:
    """CPU stand-ins to test the code path and the interface. NOT the project's method: answers are placeholders."""

    embedder_keys = ["tiny"]

    def __init__(self, cfg: dict):
        from sentence_transformers import SentenceTransformer
        self.cfg = cfg
        self.embedder = SentenceTransformer(cfg["tiny_embedder"], device="cpu")
        self.embedder.max_seq_length = 256

    def encode(self, texts, query: bool, key: str = "tiny"):
        return self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)

    def translate(self, text: str) -> str:
        return text  # no translation model in test mode

    def rerank(self, query: str, texts: list) -> np.ndarray:
        q, d = self.encode([query], True), self.encode(texts, False)
        return np.clip((d @ q.T).ravel() * 1.4 - 0.2, 0, 1)  # cosine mapped to 0..1, a rough stand-in

    def generate(self, question: str, docs: list, lang: str) -> str:
        doc = docs[0]
        qtok = set(ev.tokenize_de(question))
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", doc["text"]) if len(s.strip()) > 30]
        best = max(sents, key=lambda s: len(qtok & set(ev.tokenize_de(s))), default="")
        return json.dumps({"page": 1, "answer": f"[Test mode, no language model] The official page '{doc['title']}' "
                                                f"is the closest match; the highlighted sentence is the most relevant one.",
                           "quote": best}, ensure_ascii=False)


# ============================================================================ index
def docs_path(cfg):
    return HERE / cfg["index_dir"] / "docs.jsonl"


def emb_path(cfg, backend, key="dense"):
    name = cfg["tiny_embedder"] if backend == "tiny" else embedder_specs(cfg)[key][0]
    return HERE / cfg["index_dir"] / f"emb_{re.sub(r'[^A-Za-z0-9]+', '_', name)}.npy"


def load_docs(cfg) -> list:
    with open(docs_path(cfg), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_embeddings(cfg, models, backend, key=None) -> Path:
    """Encode every document once with one encoder (GPU: under a minute each). Stored next to a small check file."""
    key = key or models.embedder_keys[0]
    docs = load_docs(cfg)
    texts = [ev._doc_text(d["title"], d["text"]) for d in docs]
    emb = models.encode(texts, query=False, key=key).astype(np.float16)
    p = emb_path(cfg, backend, key)
    np.save(p, emb)
    sha = hashlib.sha1(docs_path(cfg).read_bytes()).hexdigest()
    p.with_suffix(".json").write_text(json.dumps({"n_docs": len(docs), "docs_sha1": sha, "dim": int(emb.shape[1]),
                                                  "encoder": key}), encoding="utf-8")
    return p


# ============================================================================ the assistant
class Assistant:
    def __init__(self, cfg: dict, backend: str = "real", models=None):
        self.cfg, self.backend = cfg, backend
        self.models = models or (TinyModels(cfg) if backend == "tiny" else RealModels(cfg))
        self.docs = load_docs(cfg)
        self.by_id = {d["doc_id"]: d for d in self.docs}
        self.ids = [d["doc_id"] for d in self.docs]
        sha = hashlib.sha1(docs_path(cfg).read_bytes()).hexdigest()
        self.embs = {}
        for key in self.models.embedder_keys:
            p = emb_path(cfg, backend, key)
            if p.exists() and json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))["docs_sha1"] == sha:
                self.embs[key] = np.load(p).astype(np.float32)
        if backend == "tiny" and not self.embs:
            raise FileNotFoundError("tiny index missing or stale: run tools/build_embeddings.py --tiny")
        # real backend without a stored index (a fresh start): ensure_index() builds it inside the first GPU call
        self.bm25 = ev.BM25({d["doc_id"]: ev._doc_text(d["title"], d["text"]) for d in self.docs})

    @property
    def emb(self):   # kept for app.py: None until every encoder has its document index
        return self.embs if len(self.embs) == len(self.models.embedder_keys) else None

    def ensure_index(self):
        """Encode every document once per encoder on the GPU and keep it for this run of the server."""
        for key in self.models.embedder_keys:
            if key not in self.embs:
                self.embs[key] = np.load(build_embeddings(self.cfg, self.models, self.backend, key)).astype(np.float32)
        return self.embs

    # -- retrieval steps
    def _dense(self, query: str, key: str, k: int):
        s = self.embs[key] @ self.models.encode([query], query=True, key=key)[0].astype(np.float32)
        idx = np.argsort(-s)[:k]
        return [(self.ids[i], float(s[i])) for i in idx]

    def _brief(self, ranked, n=5, score_name="score"):
        return [{"doc_id": d, "title": self.by_id[d]["title"], "kind": self.by_id[d]["kind"],
                 score_name: round(float(s), 4)} for d, s in ranked[:n]]

    def search(self, q: str, q_de: str, is_de: bool):
        """All ranked lists, the fused list and the final order (reranker blended with fusion). Returns a dict."""
        cfg, k = self.cfg, self.cfg["list_depth"]
        lists = {}
        for key in self.models.embedder_keys:
            if not is_de:
                lists[f"{key}_en"] = self._dense(q, key, k)
            lists[f"{key}_de"] = self._dense(q_de, key, k)
        lists["bm25_de"] = self.bm25.search({"q": q_de}, k=k)["q"]
        wanted = cfg.get("fusion_lists") if self.backend == "real" else None
        use = [n for n in (wanted or lists) if n in lists]          # a German question has no *_en lists
        depth = cfg["rerank_depth"]
        fused = ev.rrf([{"q": lists[n]} for n in use], c=cfg["rrf_c"], k=depth)["q"]
        cands = [d for d, _ in fused]
        t0 = time.perf_counter()
        rr = self.models.rerank(q, [ev._doc_text(self.by_id[d]["title"], self.by_id[d]["text"])[: cfg["rerank_chars"]]
                                    for d in cands])
        alpha = cfg.get("rerank_alpha", 1.0)
        mx = max((s for _, s in fused), default=1.0) or 1.0
        final = sorted(((d, alpha * r + (1 - alpha) * s / mx, r) for (d, s), r in zip(fused, rr)), key=lambda x: -x[1])
        return {"lists": lists, "used": use, "fused": fused, "final": final, "t_rerank": time.perf_counter() - t0}

    def answer(self, question: str, draft: bool = False) -> dict:
        """draft=False: the checked answer (both gates). draft=True, asked by the visitor after gate 1 refused: the
        generator still writes from the best page and the quote must still be on it (gate 2), but the result is marked
        as an unchecked draft, because nothing confirmed that the page is the right one. The search of the same
        question is reused, so a draft costs only the generation."""
        cfg, T = self.cfg, {}
        t = time.perf_counter()

        def lap(name):
            nonlocal t
            now = time.perf_counter()
            T[name] = round(now - t, 3)
            t = now

        q = re.sub(r"\s+", " ", (question or "")).strip()[: cfg["max_question_chars"]]
        if len(q) < 3:
            return {"status": "empty", "question": q}
        is_de = looks_german(q)
        lang = "German" if is_de else "English"
        memo = getattr(self, "_memo", {})
        if draft and q in memo:             # the draft button right after the same question: reuse its search
            q_de, S, T0 = memo[q]
            T.update(T0)
            t = time.perf_counter()
        else:
            q_de = q if is_de else self.models.translate(q)
            lap("translate")
            S = self.search(q, q_de, is_de)
            lap("search")
            T["rerank"] = round(S["t_rerank"], 3)
            T["search"] = round(T["search"] - T["rerank"], 3)
            self._memo = {**dict(list(memo.items())[-7:]), q: (q_de, S, dict(T))}
        final = S["final"]
        best_id, _, best_rr = final[0]
        tau = cfg["tiny_tau"] if self.backend == "tiny" else cfg["tau"]   # tiny: stand-in scores are lower
        trace = {
            "question_language": lang, "query_de": q_de, "translated": not is_de,
            "lists": {name: self._brief(r) for name, r in S["lists"].items() if name in S["used"]},
            "fused": self._brief(S["fused"], score_name="rrf"),
            "reranked": [{**b, "relevance": round(float(r), 4)} for b, (_, _, r) in
                         zip(self._brief([(d, s) for d, s, _ in final], score_name="blended"), final)],
            "gate1": {"score": round(float(best_rr), 4), "tau": tau, "tau_note": cfg["tau_note"],
                      "passed": bool(best_rr >= tau)},
            "rrf_c": cfg["rrf_c"], "rerank_depth": cfg["rerank_depth"], "rerank_alpha": cfg.get("rerank_alpha", 1.0),
            "translator": None if self.backend == "tiny" else cfg["models"]["translator"],
            "backend": self.backend, "models": cfg["models"] if self.backend == "real" else {"embedder": cfg["tiny_embedder"]},
            "n_docs": len(self.docs),
        }
        alternatives = [self._card(d, r) for d, _, r in final[:3]]
        base = {"question": q, "trace": trace, "timings": T, "alternatives": alternatives, "draft": False}
        if best_rr < tau and not draft:
            return {**base, "status": "abstained", "gate": 1, "draft_available": True,
                    "reason": "The assistant cannot confirm that the best official page is the right one."}
        if best_rr < tau:
            base["draft"] = True
            trace["draft"] = True

        shown = [d for d, _, _ in final[: cfg.get("gen_pages", 1)]]
        docs = [self.by_id[d] for d in shown]
        raw = self.models.generate(q, docs, lang)
        lap("generate")
        parsed = parse_json_answer(raw)
        claimed = claimed_page(raw)
        trace["generator_raw"] = raw[:1500]
        trace["pages_shown"] = [self.by_id[d]["title"] for d in shown]
        if not parsed["answer"] or parsed["answer"].upper().startswith("NOT_FOUND") or (len(docs) > 1 and claimed == 0):
            trace["gate2"] = {"passed": False, "reason": "the model found no answer on the pages it read"}
            return {**base, "status": "abstained", "gate": 2,
                    "reason": "The best pages do not contain the answer to this question."}
        ok, why, span, used = False, "the quote does not occur word for word on a page shown to the model", None, None
        order = ([claimed - 1] if 0 < claimed <= len(docs) else []) + list(range(len(docs)))
        for i in order:   # the page the model names first; a quote found on another shown page counts for that page
            good, reason, sp = verify_quote(parsed["quote"], docs[i]["text"], cfg["min_quote_chars"])
            if good and normalize(parsed["quote"]).strip(" \"'.…").lower() == normalize(docs[i]["title"]).lower():
                good, reason = False, "the quote is only the page title, which supports nothing"
            if good:
                ok, why, span, used = True, reason, sp, i
                break
            if i == order[0]:
                why = reason
        lap("verify")
        trace["gate2"] = {"passed": ok, "reason": why, "quote": parsed["quote"],
                          "page": None if used is None else used + 1}
        if not ok:
            return {**base, "status": "abstained", "gate": 2,
                    "reason": "The answer could not be backed by a sentence copied from an official page."}
        doc = docs[used]
        page = normalize_lines(doc["text"])
        a, b = span
        before, after = page[max(0, a - 240):a], page[b:b + 240]
        if a > 240:                         # start the excerpt at a line or sentence boundary
            cut = min([i for i in (before.find("\n"), before.find(". ")) if i >= 0], default=-1)
            before = before[cut + 1:].lstrip() if cut >= 0 else before
        if b + 240 < len(page):             # and end it at one
            cut = max(after.rfind("\n"), after.rfind(". ") + 1)
            after = after[:cut] if cut > 0 else after
        rel = next(r for d, _, r in final if d == doc["doc_id"])
        return {**base, "status": "draft" if base["draft"] else "answered", "answer": parsed["answer"], "quote": page[a:b],
                "context_before": before, "context_after": after,
                "excerpt_cut": [a > 240, b + 240 < len(page)],
                "doc": self._card(doc["doc_id"], rel, full=True)}

    def _card(self, doc_id, score, full=False):
        d = self.by_id[doc_id]
        card = {"doc_id": doc_id, "title": d["title"], "url": d["url"], "kind": d["kind"],
                "relevance": round(float(score), 3)}
        if full:
            card["forms"] = d.get("forms", [])
            card["fetched"] = d.get("fetched", "")
        return card
