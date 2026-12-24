"""Stage 8 (second round, "v2"): the answer step, tuned on DEV-2026, then tested once.

Needs stage 7 (ranked candidates, gate reranker), stage 5 (the round-1 answers, for paired comparison) and stage 2
(round-1 ranking, for the links the app shows), attached as kernel sources. Designed after the first test results.

Options compared on DEV-2026 (every combination, same questions):
  generator  Qwen3-1.7B (round 1, fp32 on a T4)  |  Qwen3-4B-Instruct-2507 (fp16)
  pages      k = 1 (the best page, as round 1)    |  k = 3 (the three best pages; the model says which one it used)
  gate 1     threshold tau on the gate reranker's score of the best page, grid 0 ... 1
Gate 2 is unchanged: the German quote must occur word for word on a shown page; the answer counts as supported only
if that page is the right one.

Selection rule, fixed before any v2 answer was seen: on DEV-2026 maximise the share of answerable questions that get
a supported answer, subject to (a) unsupported answers <= 10 % of answerable questions and (b) answers <= 10 % of
questions the site cannot answer (gold page removed, or service without a page). Ties: smaller generator, k = 1,
higher tau. If nothing meets both limits: the fewest wrong answers, then the most supported.

Conditions: top (the ranking as is), nogold (every gold page removed first: the site cannot answer), nopage (DEV-2026
questions whose service has no page), unans (the 40 out-of-scope questions).
Outputs (out/): gen_jobs_*.jsonl, gen_*.jsonl, scored_s8.csv, dev_grid_s8.csv, choice_s8.json, summary_s8.csv,
gaps_s8.csv
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

GENS = {"g17": ("Qwen/Qwen3-1.7B", "float32", 8), "g4": ("Qwen/Qwen3-4B-Instruct-2507", "float16", 6)}
SEED = 13
PAGE_CHARS = {1: 6000, 3: 4000}

MULTI_SYSTEM = """You help international residents of Munich with city services.
You get up to three official pages of the City of Munich (in German), numbered [1], [2], [3], and a question.
Use ONLY these pages. Reply with one JSON object and nothing else:
{"page": 1, "answer": "...", "quote": "..."}
- "page": the number of the ONE page your answer comes from.
- "answer": at most 3 short sentences, written in {lang} (the language of the question), even though the pages are in German. Keep official German names of offices, documents and forms, with a short explanation in brackets where helpful.
- "quote": ONE sentence copied EXACTLY, character by character, from that page, in German, that supports the answer. Do not translate, shorten or correct it.
If none of the pages answers the question, reply {"page": 0, "answer": "NOT_FOUND", "quote": ""}."""


def multi_user(question, pages, max_chars, lang="English"):
    body = "\n\n".join(f"[{i}] Official page: {p['title']}\nURL: {p['url']}\n\n{p['text'][:max_chars]}"
                       for i, p in enumerate(pages, start=1))
    return (f"{body}\n\nQuestion: {question}\n\n"
            f'Reply with the JSON object only. The "answer" must be in {lang}; the "quote" stays in German.')


# ============================================================================ worker: one generator on one GPU
def worker(gen_key, part, jobs_file, out_file):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(C.PKG))
    import pipeline as pl
    name, dtype, batch = GENS[gen_key]
    cfg = pl.load_config(HERE / "app_config.json")["generation"]
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to("cuda").eval()
    jobs = [j for j in C.read_jsonl(jobs_file) if j["part"] == part and j["gen"] == gen_key]
    done = {json.loads(l)["job_id"] for l in open(out_file, encoding="utf-8")} if out_file.exists() else set()
    jobs = [j for j in jobs if j["job_id"] not in done]
    texts = {}
    for j in jobs:
        if j["k"] == 1:
            msgs = [{"role": "system", "content": pl.SYSTEM_PROMPT.replace("{lang}", "English")},
                    {"role": "user", "content": pl.user_prompt(j["question"], j["pages"][0], PAGE_CHARS[1], "English")}]
        else:
            msgs = [{"role": "system", "content": MULTI_SYSTEM.replace("{lang}", "English")},
                    {"role": "user", "content": multi_user(j["question"], j["pages"], PAGE_CHARS[3])}]
        texts[j["job_id"]] = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    jobs.sort(key=lambda j: len(texts[j["job_id"]]))
    t0 = time.time()

    def run(b, bi):
        enc = tok([texts[j["job_id"]] for j in b], return_tensors="pt", padding=True).to("cuda")
        torch.manual_seed(SEED * 1000 + part * 100000 + bi)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=cfg["max_new_tokens"], do_sample=True, temperature=cfg["temperature"],
                                 top_p=cfg["top_p"], top_k=cfg["top_k"], pad_token_id=tok.pad_token_id)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def run_safe(b, bi, depth=0):
        try:
            return run(b, bi)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(b) == 1:
                raise
            h = len(b) // 2
            return run_safe(b[:h], bi + 50000 * (depth + 1), depth + 1) + run_safe(b[h:], bi + 50000 * (depth + 1) + 25000, depth + 1)

    with open(out_file, "a", encoding="utf-8") as f:
        for bi, i in enumerate(range(0, len(jobs), batch)):
            b = jobs[i:i + batch]
            for j, raw in zip(b, run_safe(b, bi)):
                f.write(json.dumps({"job_id": j["job_id"], "raw": raw}, ensure_ascii=False) + "\n")
            f.flush()
            if bi % 10 == 0:
                print(f"[{gen_key} {part}] {i + len(b)}/{len(jobs)} in {time.time() - t0:.0f} s", flush=True)


if len(sys.argv) > 1 and sys.argv[1] == "--worker":
    worker(sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))
    sys.exit(0)

# ============================================================================ main
C.pip("transformers>=4.56", "snowballstemmer")
ev = C.setup("s8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import pipeline as pl  # noqa: E402

S7, S5, S2 = C.find_output("choices_s7.json"), C.find_output("summary_s5.csv"), C.find_output("abstention_s2.json")
C.log(f"stage outputs: s7 {S7} · s5 {S5} · s2 {S2}")
CH7 = json.load(open(S7 / "choices_s7.json"))
GATE = {v: k for k, v in {"rr06": "Qwen/Qwen3-Reranker-0.6B", "rr4": "Qwen/Qwen3-Reranker-4B"}.items()}[CH7["gate_reranker"]]
C.log(f"stage-7 choices: {json.dumps({k: CH7[k] for k in ('fusion', 'reranker', 'alpha', 'gate_reranker')})}")
data = ev.load(C.PKG, settings=("smteb", "s2026"))
PAGES = {s: {r["doc_id"]: {"title": r["title"], "text": r["text"], "url": r["url"] if isinstance(r.get("url"), str) else ""}
             for r in data[s].doc_meta.to_dict("records")} for s in data}
CORPUS = {"dev26": "s2026", "s2026": "s2026", "unans": "s2026", "smteb": "smteb"}
CANDS = {(r["set"], r["query_id"]): r for r in C.read_jsonl(S7 / "cands_s7.jsonl")}
n_gpu = max(1, torch.cuda.device_count())


def make_jobs(sets, configs, tag):
    jobs = []
    for (s, q), r in CANDS.items():
        if s not in sets:
            continue
        gold = set(r["gold"])
        conds = []
        if gold:
            conds += [("top", r["cands"]), ("nogold", [c for c in r["cands"] if c["doc_id"] not in gold])]
        else:
            conds += [("nopage" if s == "dev26" else ("unans" if s == "unans" else "top"), r["cands"])]
        for cond, cl in conds:
            for gen, k in configs:
                docs = [c["doc_id"] for c in cl[:k]]
                jobs.append({"job_id": f"{s}|{cond}|{q}|{gen}|k{k}", "set": s, "cond": cond, "query_id": q, "gen": gen,
                             "k": k, "question": r["question"], "doc_ids": docs, "gold": sorted(gold),
                             "gate_score": float(cl[0].get(GATE, float("nan"))),
                             "links": [c["doc_id"] for c in cl[:3]],
                             "pages": [PAGES[CORPUS[s]][d] for d in docs]})
    for i, j in enumerate(jobs):
        j["part"] = i % n_gpu
    f = C.OUT / f"gen_jobs_{tag}.jsonl"
    C.write_jsonl(f, jobs)
    C.log(f"{tag}: {len(jobs)} generations " + str(pd.Series([j['set'] + '/' + j['cond'] + '/' + j['gen'] + f"/k{j['k']}"
                                                              for j in jobs]).value_counts().to_dict()))
    return jobs, f


def generate(jobs, jobs_file, tag):
    raw = {}
    for gen in sorted({j["gen"] for j in jobs}):
        outs = [C.OUT / f"gen_{tag}_{gen}_{k}.jsonl" for k in range(n_gpu)]
        with C.Timer(f"generate {tag} {gen}"):
            for attempt in (1, 2):
                procs = [subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", gen, str(k),
                                           str(jobs_file), str(outs[k])], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k)})
                         for k in range(n_gpu)]
                codes = [p.wait() for p in procs]
                C.log(f"{tag} {gen} attempt {attempt}: exit codes {codes}")
                if all(c == 0 for c in codes):
                    break
        for p in outs:
            if p.exists():
                raw.update({r["job_id"]: r["raw"] for r in C.read_jsonl(p)})
    C.log(f"{tag}: {len(raw)} of {len(jobs)} generations present")
    return raw


def score(jobs, raw):
    rows = []
    for j in jobs:
        if j["job_id"] not in raw:
            continue
        r = raw[j["job_id"]]
        parsed = pl.parse_json_answer(r)
        m = re.search(r'"page"\s*:\s*(\d+)', r or "")
        claimed = int(m.group(1)) if m else 1
        self_abst = (not parsed["answer"]) or parsed["answer"].upper().startswith("NOT_FOUND") or (j["k"] > 1 and claimed == 0)
        used, ok = None, False
        order = ([claimed - 1] if 0 < claimed <= len(j["pages"]) else []) + list(range(len(j["pages"])))
        for i in order:   # the claimed page first; a quote found on another shown page is accepted for that page
            p = j["pages"][i]
            good, _, _ = pl.verify_quote(parsed["quote"], p["text"], 15)
            if good and pl.normalize(parsed["quote"]).strip(" \"'.…").lower() != pl.normalize(p["title"]).lower():
                used, ok = i, True
                break
        page_gold = bool(ok and j["doc_ids"][used] in j["gold"])
        rows.append({k: j[k] for k in ("job_id", "set", "cond", "query_id", "gen", "k", "gate_score")}
                    | {"answered0": not self_abst, "verbatim": bool(ok and not self_abst), "page_gold": page_gold,
                       "claimed_page": claimed, "used_page": None if used is None else used + 1,
                       "links_have_gold": any(d in j["gold"] for d in j["links"]),
                       "answer": parsed["answer"], "quote": parsed["quote"]})
    return pd.DataFrame(rows)


def systems(D, tau):
    g0 = D["answered0"]
    g1 = g0 & (D["gate_score"] >= tau)
    return {"generator alone": g0, "+ gate 1 (relevance)": g1, "+ gate 2 (verbatim quote)": g0 & D["verbatim"],
            "both gates (app)": g1 & D["verbatim"]}


# ---------------------------------------------------------------- 1. DEV-2026: every option
CONFIGS = [(g, k) for g in GENS for k in (1, 3)]
dev_jobs, dev_file = make_jobs({"dev26"}, CONFIGS, "dev")
dev_raw = generate(dev_jobs, dev_file, "dev")
DV = score(dev_jobs, dev_raw)
DV.to_csv(C.OUT / "scored_dev_s8.csv", index=False)
grid, TAUS = [], np.round(np.arange(0, 1.0001, 0.02), 2)
for (gen, k), g in DV.groupby(["gen", "k"]):
    top, cant = g[g["cond"] == "top"], g[g["cond"].isin(["nogold", "nopage"])]
    if len(top) < 0.9 * (DV["cond"] == "top").sum() / len(CONFIGS):
        C.log(f"{gen} k={k}: only {len(top)} answers present -> left out of the choice")
        continue
    for tau in TAUS:
        a_top = (top["answered0"] & (top["gate_score"] >= tau) & top["verbatim"])
        a_cant = (cant["answered0"] & (cant["gate_score"] >= tau) & cant["verbatim"])
        sup = a_top & top["page_gold"]
        grid.append({"gen": gen, "k": int(k), "tau": float(tau), "supported": float(sup.mean()),
                     "unsupported": float((a_top & ~top["page_gold"]).mean()), "answers_when_cannot": float(a_cant.mean()),
                     "useful": float((sup | (~a_top & top["links_have_gold"])).mean()),
                     "n_top": len(top), "n_cannot": len(cant)})
G = pd.DataFrame(grid)
G.to_csv(C.OUT / "dev_grid_s8.csv", index=False)
ok = G[(G["unsupported"] <= 0.10) & (G["answers_when_cannot"] <= 0.10)]
rank = lambda df: df.assign(_g=df["gen"].map({"g17": 0, "g4": 1}))  # noqa: E731
if len(ok):
    best = rank(ok).sort_values(["supported", "_g", "k", "tau"], ascending=[False, True, True, False]).iloc[0]
    rule = "max supported with both limits met"
else:
    best = rank(G.assign(wrong=G["unsupported"] + G["answers_when_cannot"])).sort_values(
        ["wrong", "supported", "_g", "k"], ascending=[True, False, True, True]).iloc[0]
    rule = "no option met both limits: fewest wrong answers"
CHOICE = {"gen": best["gen"], "generator": GENS[best["gen"]][0], "k": int(best["k"]), "tau": float(best["tau"]),
          "gate_reranker": CH7["gate_reranker"], "rule": rule, "dev26": {c: float(best[c]) for c in
          ("supported", "unsupported", "answers_when_cannot", "useful")}, "chosen_on": "DEV-2026, before any v2 test answer"}
json.dump(CHOICE, open(C.OUT / "choice_s8.json", "w"), indent=1)
C.log(f"CHOICE: {CHOICE}")
C.log("DEV-2026, best tau per option:\n" + G.sort_values("supported", ascending=False).groupby(["gen", "k"]).head(1).to_string())

# ---------------------------------------------------------------- 2. test, once, with the chosen option
test_jobs, test_file = make_jobs({"s2026", "smteb", "unans"}, [(CHOICE["gen"], CHOICE["k"])], "test")
test_raw = generate(test_jobs, test_file, "test")
TS = score(test_jobs, test_raw)
TS.to_csv(C.OUT / "scored_s8.csv", index=False)
summ = []
for (s, cond), g in TS.groupby(["set", "cond"]):
    for name, a in systems(g, CHOICE["tau"]).items():
        sup = a & g["verbatim"] & g["page_gold"]
        summ.append({"setting": s, "cond": cond, "system": name, "n": len(g), "answered": float(a.mean()),
                     "supported": float(sup.mean()), "unsupported_share_of_all": float((a & ~sup).mean()),
                     "links_have_gold": float(g["links_have_gold"].mean()),
                     "useful": float((sup | (~a & g["links_have_gold"])).mean())})
SUM = pd.DataFrame(summ)
SUM.to_csv(C.OUT / "summary_s8.csv", index=False)

# ---------------------------------------------------------------- 3. v2 against round 1, per question
V1 = pd.read_csv(S5 / "gen_scored.csv", dtype={"query_id": str})
rr1 = {s: ev.load_run(S2 / "runs" / s / "mt" / "rrf3+rerank.tsv") for s in ("s2026", "smteb")}
gaps = []
for s in ("s2026", "smteb"):
    qrels = {q: {d: 1 for d in r["gold"]} for (ss, q), r in CANDS.items() if ss == s and r["gold"]}
    for cond1, cond2 in (("top1", "top"), ("nogold", "nogold")):
        v1 = V1[(V1["setting"] == s) & (V1["cond"] == cond1)].set_index("query_id")
        v2 = TS[(TS["set"] == s) & (TS["cond"] == cond2)].set_index("query_id")
        a2 = systems(v2, CHOICE["tau"])["both gates (app)"]
        sup2 = (a2 & v2["verbatim"] & v2["page_gold"]).astype(float)
        uns2 = (a2 & ~(v2["verbatim"] & v2["page_gold"])).astype(float)
        sup1 = (v1["g12"] & v1["top_is_gold"]).astype(float)
        uns1 = (v1["g12"] & ~v1["top_is_gold"]).astype(float)
        gaps.append({"setting": s, "cond": cond2, "metric": "supported answer (0/1)", "a": "v2", "b": "v1",
                     "a_mean": sup2.mean(), "b_mean": sup1.mean(), **ev.paired_bootstrap(sup2, sup1)})
        gaps.append({"setting": s, "cond": cond2, "metric": "unsupported answer (0/1)", "a": "v2", "b": "v1",
                     "a_mean": uns2.mean(), "b_mean": uns1.mean(), **ev.paired_bootstrap(uns2, uns1)})
        if cond2 == "top":
            l1 = pd.Series({q: float(any(qrels[q].get(d, 0) for d, _ in rr1[s].get(q, [])[:3])) for q in v1.index if q in qrels})
            u1 = ((sup1 > 0) | ((v1["g12"] == False) & l1.reindex(v1.index).fillna(0).astype(bool))).astype(float)  # noqa: E712
            u2 = ((sup2 > 0) | (~a2 & v2["links_have_gold"])).astype(float)
            gaps.append({"setting": s, "cond": cond2, "metric": "useful: supported answer, or right page among 3 links",
                         "a": "v2", "b": "v1", "a_mean": u2.mean(), "b_mean": u1.mean(), **ev.paired_bootstrap(u2, u1)})
pd.DataFrame(gaps).to_csv(C.OUT / "gaps_s8.csv", index=False)
C.log("test summary:\n" + SUM[SUM["system"] == "both gates (app)"].round(3).to_string())
C.log("v2 vs v1:\n" + pd.DataFrame(gaps).round(3).to_string())
C.log("=== stage s8 done")
