"""Stage 6 (proposal: days 15-16): robustness, the final system with the fine-tuned encoder, statistics, error analysis.

Needs the outputs of stages 1, 2 and 4 (stage 4 optional: without it the fine-tuned final system is skipped).
  1. Robustness of the deployed English pipeline (three lists -> RRF -> reranker) under
       typos           one to three character edits per question (seeded), and
       code-switching  one key term replaced by the German word of the original question, as students write
                       ("How do I do the Anmeldung?"); rewritten by Qwen3-1.7B (greedy), checked by rule.
     Each perturbed set and the clean set go through the same code path; nDCG@10 drop with a paired bootstrap.
  2. Final system: the dense lists from the fine-tuned encoder chosen on dev, then RRF and the reranker.
  3. Statistics: every per-query metric file of stages 1, 2, 4 and 6 -> one table with 95 % bootstrap intervals;
     the RQ1 comparisons as one family with bootstrap p-values and Holm correction.
  4. Error analysis: every wrong first page of the English pipeline, grouped by cause, with examples.
Outputs (out/): robustness_s6.csv, querysets/*_typo.jsonl, *_cs.jsonl, main_table.csv, key_tests.csv,
error_analysis.csv, error_examples.md, metrics/, runs/
"""
from __future__ import annotations

import gc
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

C.pip("sentence-transformers>=5.1", "transformers>=4.56", "snowballstemmer", "sacremoses", "sentencepiece", "tabulate")
ev = C.setup("s6")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 13
S1, S2 = C.find_output("summary_s1.csv"), C.find_output("abstention_s2.json")
try:
    S4 = C.find_output("summary_s4.csv")
except FileNotFoundError:
    S4 = None
C.log(f"stage outputs: s1 {S1}; s2 {S2}; s4 {S4}")
for s in ("smteb", "dev"):
    for name in ("mt", "mt2de"):
        (C.PKG / "data" / s / f"queries_{name}.jsonl").write_bytes((S1 / "querysets" / s / f"queries_{name}.jsonl").read_bytes())
data = ev.load(C.PKG)
ABST = json.load(open(S2 / "abstention_s2.json"))
C_BEST = int(ABST["c"])
PREC = json.load(open(S2 / "reranker_precision_check.json"))
C.log(f"RRF c = {C_BEST} (chosen on dev in stage 2); reranker in {'fp16' if PREC['use_fp16'] else 'fp32'}")

RESULTS = {}


def record(setting, qset, name, run):
    st = data[setting]
    p = C.OUT / "runs" / setting / qset
    p.mkdir(parents=True, exist_ok=True)
    ev.save_run(run, p / f"{name}.tsv")
    qrels = st.qrels_by_set.get(qset, st.qrels_by_set["mt"])
    m = ev.evaluate(run, qrels, query_ids=[q for q in run if q in qrels])
    (C.OUT / "metrics").mkdir(exist_ok=True)
    m.to_csv(C.OUT / "metrics" / f"{setting}__{qset}__{name}.csv")
    RESULTS[(setting, qset, name)] = m
    C.log(f"{setting:6s} {qset:9s} {name:22s} nDCG@10 {m['nDCG@10'].mean():.3f}  R@1 {m['Recall@1'].mean():.3f}  "
          f"R@10 {m['Recall@10'].mean():.3f}  n={len(m)}")
    return m


# ============================================================================ 1. perturbed question sets
KEYS = "qwertzuiopasdfghjklyxcvbnm"


def typo_word(w, rng):
    i = rng.randrange(1, len(w) - 1)
    op = rng.choice(("swap", "drop", "double", "near"))
    if op == "swap":
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if op == "drop":
        return w[:i] + w[i + 1:]
    if op == "double":
        return w[:i] + w[i] + w[i:]
    k = KEYS.find(w[i].lower())
    return w[:i] + (KEYS[(k + rng.choice((-1, 1))) % len(KEYS)] if k >= 0 else w[i]) + w[i + 1:]


def typos(text, rng):
    """One to three edits on words of four or more letters (about one in five such words, at least one)."""
    words = text.split(" ")
    cand = [i for i, w in enumerate(words) if re.fullmatch(r"[A-Za-z]{4,}", w)]
    if not cand:
        return text
    n = min(len(cand), max(1, min(3, round(0.2 * len(cand)))))
    for i in rng.sample(cand, n):
        words[i] = typo_word(words[i], rng)
    return " ".join(words)


rng = random.Random(SEED)
EN = data["smteb"].queries["mt"]
DE_ORIG = data["smteb"].queries["de"]
TYPO = {q: typos(t, rng) for q, t in EN.items()}

CS_PROMPT = """An international student in Munich asks a question in English but uses ONE German word for the key term
(the service, document or office), the way students do: "How do I get the Anmeldung done?"
Rewrite the English question that way: replace exactly one key term with the German word for it taken from the German
version. Keep the rest in English. Reply with the rewritten question only.

German version: {de}
English question: {en}"""


def code_switch(en, de):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", padding_side="left")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.float32).to(DEV).eval()
    ids = list(en)
    texts = [tok.apply_chat_template([{"role": "user", "content": CS_PROMPT.format(de=de[q], en=en[q])}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False) for q in ids]
    out = {}
    for i in range(0, len(ids), 16):
        b = tok(texts[i:i + 16], return_tensors="pt", padding=True).to(DEV)
        with torch.no_grad():
            g = model.generate(**b, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
        for q, t in zip(ids[i:i + 16], tok.batch_decode(g[:, b["input_ids"].shape[1]:], skip_special_tokens=True)):
            lines = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip().strip('"').splitlines()
            out[q] = lines[0].strip() if lines else ""
    del model
    gc.collect(); torch.cuda.empty_cache()
    return out


def cs_valid(new, en, de):
    """Accepted only if it adds a word (5+ letters) of the German original that was not in the English question,
    stays mostly English, and is not just the German question."""
    if not new or new.strip().lower() == de.strip().lower():
        return False
    de_words = {w.lower() for w in re.findall(r"[A-Za-zÄÖÜäöüß-]{5,}", de)}
    en_words = {w.lower() for w in re.findall(r"[A-Za-zÄÖÜäöüß-]+", en)}
    added = {w.lower() for w in re.findall(r"[A-Za-zÄÖÜäöüß-]{5,}", new)} & de_words - en_words
    return bool(added) and len(new) < 2.5 * len(en) + 20 and sum(w.lower() in de_words for w in new.split()) <= 3


with C.Timer("code-switched questions (Qwen3-1.7B, greedy)"):
    raw_cs = code_switch(EN, DE_ORIG)
    ok = {q: cs_valid(raw_cs[q], EN[q], DE_ORIG[q]) for q in EN}
    CS = {q: raw_cs[q] for q in EN if ok[q]}
    C.log(f"code-switched: {len(CS)} of {len(EN)} accepted by the rule; examples: {list(CS.values())[:4]}")
(C.OUT / "querysets").mkdir(parents=True, exist_ok=True)
C.write_jsonl(C.OUT / "querysets" / "smteb_typo.jsonl", [{"query_id": q, "text": t, "clean": EN[q]} for q, t in TYPO.items()])
C.write_jsonl(C.OUT / "querysets" / "smteb_cs.jsonl",
              [{"query_id": q, "text": raw_cs[q], "clean": EN[q], "accepted": ok[q]} for q in EN])

# ============================================================================ 2. the English pipeline, one code path
from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: E402
from transformers import MarianMTModel, MarianTokenizer  # noqa: E402

mt_tok = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-de")
mt = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-de").to(DEV).eval()


def to_de(qs):
    ids, out = list(qs), {}
    for i in range(0, len(ids), 32):
        b = mt_tok([qs[q] for q in ids[i:i + 32]], return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEV)
        with torch.no_grad():
            g = mt.generate(**b, num_beams=4, max_new_tokens=200)
        out.update(zip(ids[i:i + 32], mt_tok.batch_decode(g, skip_special_tokens=True)))
    return out


RR = CrossEncoder("Qwen/Qwen3-Reranker-0.6B", device=DEV,
                  model_kwargs={"dtype": torch.float16 if PREC["use_fp16"] else torch.float32},
                  prompts={"munich": ev.TASK}, default_prompt_name="munich", max_length=1024)


def rerank(setting, fused, qtexts, depth=20, chars=4000):
    docs = data[setting].docs
    pairs, keys = [], []
    for q, lst in fused.items():
        for d, _ in lst[:depth]:
            pairs.append((qtexts[q], docs[d][:chars])); keys.append((q, d))
    order = np.argsort([-len(a) - len(b) for a, b in pairs])
    sc = np.zeros(len(pairs))
    for i in range(0, len(pairs), 16):
        idx = order[i:i + 16]
        sc[idx] = RR.predict([pairs[j] for j in idx], batch_size=16, show_progress_bar=False,
                             activation_fn=torch.nn.Sigmoid())
    S = {}
    for (q, d), v in zip(keys, sc):
        S.setdefault(q, {})[d] = float(v)
    return {q: sorted(S[q].items(), key=lambda x: -x[1]) + [(d, -1.0 + s) for d, s in lst[depth:]]
            for q, lst in fused.items() if q in S}


def pipeline_runs(setting, index, en, tag):
    de = to_de(en)
    bm = ev.BM25(data[setting].docs).search(de, k=100)
    fused = ev.rrf([index.search(en, k=100), index.search(de, k=100), bm], c=C_BEST, k=100)
    record(setting, tag, "rrf3", fused)
    return record(setting, tag, "rrf3+rerank", rerank(setting, fused, en))


with C.Timer("robustness: clean, typos, code-switching through the deployed pipeline"):
    zs = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=DEV, model_kwargs={"dtype": torch.float32},
                             tokenizer_kwargs={"padding_side": "left"})
    rob = []
    for s in ("smteb", "s2026"):
        idx = ev.DenseIndex(zs, data[s].docs, model_name="Qwen/Qwen3-Embedding-0.6B", batch_size=16, max_seq_length=512)
        clean = pipeline_runs(s, idx, EN, "mt_clean")
        for tag, qs in (("mt_typo", TYPO), ("mt_cs", CS)):
            pert = pipeline_runs(s, idx, qs, tag)
            base = clean.loc[clean.index.isin(pert.index)]
            b = ev.paired_bootstrap(pert["nDCG@10"], base["nDCG@10"])
            rob.append({"setting": s, "perturbation": tag[3:], "n": b["n_queries"],
                        "clean_nDCG@10": float(base["nDCG@10"].mean()), "perturbed_nDCG@10": float(pert["nDCG@10"].mean()),
                        "clean_R@1": float(base["Recall@1"].mean()), "perturbed_R@1": float(pert["Recall@1"].mean()),
                        "change": b["mean_diff"], "ci_low": b["ci_low"], "ci_high": b["ci_high"], "conclusive": b["conclusive"]})
        del idx
    pd.DataFrame(rob).to_csv(C.OUT / "robustness_s6.csv", index=False)
    C.log("robustness:\n" + pd.DataFrame(rob).round(3).to_string())
    del zs; gc.collect(); torch.cuda.empty_cache()

# ============================================================================ 3. final system with the fine-tuned encoder
FT_TAG = None
if S4 is not None and (S4 / "model_best" / "SELECTED.json").exists():
    sel = json.loads((S4 / "model_best" / "SELECTED.json").read_text())
    FT_TAG = sel["tag"]
    with C.Timer(f"final system: fine-tuned encoder {FT_TAG} in the three-list pipeline"):
        ft = SentenceTransformer(str(S4 / "model_best"), device=DEV, model_kwargs={"dtype": torch.float32},
                                 tokenizer_kwargs={"padding_side": "left"})
        for s in ("smteb", "s2026", "dev"):
            st = data[s]
            idx = ev.DenseIndex(ft, st.docs, model_name="Qwen/Qwen3-Embedding-0.6B", batch_size=16, max_seq_length=512)
            bm = ev.load_run(S1 / "runs" / s / "mt2de" / "bm25.tsv")
            fused = ev.rrf([idx.search(st.queries["mt"], k=100), idx.search(st.queries["mt2de"], k=100), bm], c=C_BEST, k=100)
            record(s, "mt", "rrf3ft", fused)
            record(s, "mt", "rrf3ft+rerank", rerank(s, fused, st.queries["mt"]))
            del idx
        del ft; gc.collect(); torch.cuda.empty_cache()
else:
    C.log("no fine-tuned model attached: final system = zero-shot pipeline of stage 2")

# ============================================================================ 3b. POST-HOC: rank pages only (S-2026)
# Found in the error analysis of the TEST results (not planned, not tunable on dev, which has no forms): on the whole
# site the reranker often puts an unrelated PDF form first. Variant: drop the 828 forms from the ranked list (the app
# still links each page's own forms). Reported separately, flagged post hoc, outside the Holm family.
KIND = dict(zip(data["s2026"].doc_meta["doc_id"], data["s2026"].doc_meta["kind"]))


def pages_only(run):
    return {q: [(d, s) for d, s in lst if KIND.get(d) == "page"] for q, lst in run.items()}


POSTHOC = [("mt", "rrf3", S2), ("mt", "rrf3+rerank", S2), ("de", "rrf2", S2), ("de", "rrf2+rerank", S2)]
if FT_TAG:
    POSTHOC += [("mt", "rrf3ft", C.OUT), ("mt", "rrf3ft+rerank", C.OUT)]
for qset, name, folder in POSTHOC:
    f = folder / "runs" / "s2026" / qset / f"{name}.tsv"
    if f.exists():
        record("s2026", qset, f"{name}_pages", pages_only(ev.load_run(f)))

# ============================================================================ 4. statistics
def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def boot_p(a, b, n=10000, seed=0):
    a, b = a.align(b, join="inner")
    d = (a - b).to_numpy()
    m = d[np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    return max(1.0 / n, 2 * min((m <= 0).mean(), (m >= 0).mean()))


MET = {}
for stage, folder in (("s1", S1), ("s2", S2), ("s4", S4), ("s6", C.OUT)):
    if folder is None:
        continue
    for f in sorted((folder / "metrics").glob("*.csv")):
        s, q, m = f.stem.split("__")
        MET[(s, q, m)] = (stage, pd.read_csv(f, index_col=0))
rows = []
for (s, q, m), (stage, df) in sorted(MET.items()):
    r = {"setting": s, "qset": q, "method": m, "stage": stage, "n": len(df)}
    for k in ("nDCG@10", "Recall@1", "Recall@10", "MRR@10"):
        lo, hi = boot_ci(df[k])
        r.update({k: round(float(df[k].mean()), 4), f"{k} lo": round(lo, 4), f"{k} hi": round(hi, 4)})
    rows.append(r)
pd.DataFrame(rows).to_csv(C.OUT / "main_table.csv", index=False)


def nd(s, q, m):
    return MET[(s, q, m)][1]["nDCG@10"] if (s, q, m) in MET else None


final = "rrf3ft+rerank" if FT_TAG else "rrf3+rerank"
FAMILY = []
for s in ("smteb", "s2026"):
    FAMILY += [
        (s, "RQ1 gap, BM25", (s, "de", "bm25"), (s, "mt", "bm25")),
        (s, "RQ1 gap, Qwen3-Embedding zero-shot", (s, "de", "qwen3e"), (s, "mt", "qwen3e")),
        (s, "fusion vs best single list (English)", (s, "mt", "rrf3"), (s, "mt", "qwen3e")),
        (s, "reranker vs fusion (English)", (s, "mt", "rrf3+rerank"), (s, "mt", "rrf3")),
        (s, "remaining gap after the zero-shot pipeline", (s, "de", "rrf2+rerank"), (s, "mt", "rrf3+rerank")),
    ]
    if FT_TAG:
        FAMILY += [
            (s, f"fine-tuned ({FT_TAG}) vs zero-shot encoder (English)", (s, "mt", FT_TAG), (s, "mt", "qwen3e_zs")),
            (s, "final system vs zero-shot pipeline", (s, "mt", "rrf3ft+rerank"), (s, "mt", "rrf3+rerank")),
            (s, "remaining gap after the final system", (s, "de", "rrf2+rerank"), (s, "mt", "rrf3ft+rerank")),
        ]
tests = []
for s, label, a, b in FAMILY:
    A, B = nd(*a), nd(*b)
    if A is None or B is None:
        C.log(f"skipped test (missing run): {label} {a} {b}")
        continue
    bb = ev.paired_bootstrap(A, B)
    tests.append({"setting": s, "comparison": label, "a": "/".join(a[1:]), "b": "/".join(b[1:]), **bb, "p_boot": boot_p(A, B)})
T = pd.DataFrame(tests)
if len(T):   # Holm step-down over the whole family
    order = T["p_boot"].sort_values().index
    m, run_max = len(T), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * T.loc[i, "p_boot"]))
        T.loc[i, "p_holm"] = run_max
    T["significant_holm_0.05"] = T["p_holm"] < 0.05
T.to_csv(C.OUT / "key_tests.csv", index=False)

ph = []
for qset, a, b in (("mt", "rrf3+rerank_pages", "rrf3+rerank"), ("mt", "rrf3_pages", "rrf3"),
                   ("mt", "rrf3+rerank_pages", "rrf3_pages"), ("de", "rrf2+rerank_pages", "rrf2+rerank"),
                   ("mt", "rrf3ft+rerank_pages", "rrf3+rerank_pages")):
    A, B = nd("s2026", qset, a), nd("s2026", qset, b)
    if A is not None and B is not None:
        ph.append({"setting": "s2026", "qset": qset, "a": a, "b": b, "post_hoc": True, **ev.paired_bootstrap(A, B)})
pd.DataFrame(ph).to_csv(C.OUT / "posthoc_tests.csv", index=False)
C.log("post-hoc (pages only, found on test):\n" + pd.DataFrame(ph).round(4).to_string())
C.log("key tests:\n" + T.round(4).to_string())

# ============================================================================ 5. error analysis of the English pipeline
def stems(text):
    return set(ev.tokenize_de(text or ""))


err_rows, examples = [], {}
for s in ("smteb", "s2026"):
    st = data[s]
    src = S2 / "runs" / s
    run = ev.load_run(src / "mt" / "rrf3+rerank.tsv")
    fused = ev.load_run(src / "mt" / "rrf3.tsv")
    de_run = ev.load_run(src / "de" / "rrf2+rerank.tsv")
    meta = st.doc_meta.set_index("doc_id")
    mt2de = st.queries.get("mt2de") or data["smteb"].queries["mt2de"]
    for q, gold_rel in st.qrels_by_set["mt"].items():
        gold = {d for d, r in gold_rel.items() if r > 0}
        if q not in run or not run[q]:
            continue
        top = run[q][0][0]
        if top in gold:
            continue
        gold_title = meta.loc[sorted(gold)[0], "title"]
        top_title = meta.loc[top, "title"]
        key = stems(DE_ORIG.get(q, "")) & stems(gold_title)
        tags = {
            "stage": "gold not among the 20 candidates" if not any(d in gold for d, _ in fused[q][:20])
                     else "reranker put another page first",
            "mt_lost_key_term": bool(key) and not (stems(mt2de.get(q, "")) & key),
            "related_service": len(stems(top_title) & stems(gold_title)) / max(1, len(stems(top_title) | stems(gold_title))) >= 0.4,
            "form_instead_of_page": s == "s2026" and str(meta.loc[top].get("kind", "")) == "form",
            "german_question_fails_too": bool(de_run.get(q)) and de_run[q][0][0] not in gold,
        }
        cause = ("translation lost the key term" if tags["mt_lost_key_term"] else
                 "a related service was chosen" if tags["related_service"] else
                 "an official form was chosen instead of the page" if tags["form_instead_of_page"] else
                 "hard in German too" if tags["german_question_fails_too"] else "other")
        row = {"setting": s, "query_id": q, "cause": cause, **tags, "question_en": EN.get(q, ""),
               "question_de": DE_ORIG.get(q, ""), "system_german_query": mt2de.get(q, ""),
               "gold_title": gold_title, "top_title": top_title, "key_terms": " ".join(sorted(key))}
        err_rows.append(row)
        examples.setdefault((s, cause), []).append(row)
E = pd.DataFrame(err_rows)
E.to_csv(C.OUT / "error_analysis.csv", index=False)
lines = ["# Error analysis: wrong first page of the English pipeline (Q-MT, three lists + RRF + reranker)\n"]
for s in ("smteb", "s2026"):
    e = E[E["setting"] == s]
    n_all = len(data[s].qrels_by_set["mt"])
    lines.append(f"\n## {s}: {len(e)} wrong first pages of {n_all} questions\n")
    lines.append(e["cause"].value_counts().rename("questions").to_frame().to_markdown())
    lines.append("\n" + e["stage"].value_counts().rename("questions").to_frame().to_markdown() + "\n")
    for cause in e["cause"].value_counts().index:
        lines.append(f"\n### {cause}\n")
        for r in examples[(s, cause)][:4]:
            lines.append(f"- EN: {r['question_en']}\n  - DE original: {r['question_de']}\n  - system German query: "
                         f"{r['system_german_query']}\n  - gold: {r['gold_title']} | chosen: {r['top_title']}")
(C.OUT / "error_examples.md").write_text("\n".join(lines), encoding="utf-8")
C.log("errors by cause:\n" + E.groupby(["setting", "cause"]).size().to_string())
C.log("=== stage s6 done")
