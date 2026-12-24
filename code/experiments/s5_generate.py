"""Stage 5 (proposal: days 14-15): the generator with and without the two gates (RQ2), evidence and abstention metrics.

Needs the outputs of stage 1 (translated query sets) and stage 2 (reranker scores, tau, out-of-scope questions),
attached as kernel sources. The generator, its prompt and the quote check are imported from the deployed app
(pipeline.py, copied unchanged into this folder), so the numbers describe the assistant people use.

Conditions (English questions = Q-MT; the page is the one the system would show):
  top1        the best reranked page                                 -> answerable when that page is gold
  nogold      the best page once every gold page is removed          -> the site cannot answer: must abstain
  unans       the 40 out-of-scope questions, their best page (S-2026) -> must abstain
  gold (dev)  the gold page itself                                   -> generator quality without retrieval
Systems compared on the same generations: G0 generator alone (its own NOT_FOUND only), G1 + gate 1 (reranker
score >= tau), G2 + gate 2 (quote verbatim on the page), G12 both gates (the deployed assistant).

Outputs (out/): generations.jsonl, gen_scored.csv, summary_s5.csv, abstention_s5.csv, riskcov_s5.csv, gaps_s5.csv,
ratings_sheet.csv (40 answers for the two human raters), mt_check_sheet.csv (60 translations to check by hand)
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

GEN_NAME = "Qwen/Qwen3-1.7B"
SEED = 13
BATCH = 8


# ============================================================================ worker: one per GPU
def worker(part: int, jobs_file: Path, out_file: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(C.PKG))      # nlp_eval (imported by pipeline.py) lives in the package copy
    import pipeline as pl

    cfg = pl.load_config(HERE / "app_config.json")
    g = cfg["generation"]
    tok = AutoTokenizer.from_pretrained(GEN_NAME, padding_side="left")
    # T4 has no bf16: fp32, as the app does on such GPUs (Qwen3 can overflow in fp16). The Space runs bf16 on A10G.
    dev = "cuda" if torch.cuda.is_available() else "cpu"   # cpu: fallback when no graphics card is free
    model = AutoModelForCausalLM.from_pretrained(GEN_NAME, dtype=torch.float32).to(dev).eval()
    jobs = [j for j in C.read_jsonl(jobs_file) if j["part"] == part]
    done = {json.loads(l)["job_id"] for l in open(out_file, encoding="utf-8")} if out_file.exists() else set()
    jobs = [j for j in jobs if j["job_id"] not in done]
    texts = {}
    for j in jobs:
        msgs = [{"role": "system", "content": pl.SYSTEM_PROMPT.replace("{lang}", j["lang"])},
                {"role": "user", "content": pl.user_prompt(j["question"], j["doc"], cfg["gen_page_chars"], j["lang"])}]
        texts[j["job_id"]] = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False)
    jobs.sort(key=lambda j: len(texts[j["job_id"]]))
    t0 = time.time()

    def run(batch, bi):
        enc = tok([texts[j["job_id"]] for j in batch], return_tensors="pt", padding=True).to(dev)
        torch.manual_seed(SEED * 1000 + part * 100000 + bi)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=g["max_new_tokens"], do_sample=True, temperature=g["temperature"],
                                 top_p=g["top_p"], top_k=g["top_k"], pad_token_id=tok.pad_token_id)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def run_safe(batch, bi, depth=0):
        # out of memory on the longest pages: halve the batch again and again, down to one question
        try:
            return run(batch, bi)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise
            h = len(batch) // 2
            return run_safe(batch[:h], bi + 50000 * (depth + 1), depth + 1) + \
                run_safe(batch[h:], bi + 50000 * (depth + 1) + 25000, depth + 1)

    with open(out_file, "a", encoding="utf-8") as f:
        for bi, i in enumerate(range(0, len(jobs), BATCH)):
            batch = jobs[i:i + BATCH]
            raws = run_safe(batch, bi)
            for j, raw in zip(batch, raws):
                f.write(json.dumps({"job_id": j["job_id"], "raw": raw}, ensure_ascii=False) + "\n")
            f.flush()
            if bi % 10 == 0:
                print(f"[worker {part}] {i + len(batch)}/{len(jobs)} in {time.time() - t0:.0f} s", flush=True)


if len(sys.argv) > 1 and sys.argv[1] == "--worker":
    worker(int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    sys.exit(0)

# ============================================================================ main
C.pip("transformers>=4.56", "snowballstemmer")
ev = C.setup("s5")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import pipeline as pl  # noqa: E402

S1, S2 = C.find_output("summary_s1.csv"), C.find_output("abstention_s2.json")
C.log(f"stage-1 output {S1}; stage-2 output {S2}")
for s in ("smteb", "dev"):
    for name in ("mt", "mt2de"):
        (C.PKG / "data" / s / f"queries_{name}.jsonl").write_bytes((S1 / "querysets" / s / f"queries_{name}.jsonl").read_bytes())
data = ev.load(C.PKG)
ABST = json.load(open(S2 / "abstention_s2.json"))
TAU = float(ABST["tau"])
CFG = pl.load_config(HERE / "app_config.json")
C.log(f"tau (chosen on dev in stage 2) = {TAU}; generator {GEN_NAME}; prompt from the deployed app")


PAGES = {s: {r["doc_id"]: {"title": r["title"], "text": r["text"],
                           "url": r["url"] if isinstance(r.get("url"), str) else ""}
             for r in data[s].doc_meta.to_dict("records")} for s in data}


def page(setting, doc_id):
    return PAGES[setting][doc_id]


def scores(setting, tag="q_en"):
    df = pd.read_csv(S2 / "rerank_scores" / f"{setting}__mt__{tag}.tsv", sep="\t", dtype={"query_id": str, "doc_id": str})
    return {q: dict(zip(g["doc_id"], g["score"])) for q, g in df.groupby("query_id")}


# ---------------------------------------------------------------- gold German answer spans
test_ans = {r["qid"]: r["answer_de"] for r in C.read_jsonl(HERE / "data_extra" / "test_answers_de.jsonl")}
GOLD_SPAN = {}
for qid, lhm in zip(data["smteb"].query_meta["de"]["query_id"], data["smteb"].query_meta["de"]["lhm_qids"]):
    GOLD_SPAN[("smteb", qid)] = GOLD_SPAN[("s2026", qid)] = [test_ans[x] for x in lhm if x in test_ans]
for qid, a in zip(data["dev"].query_meta["de"]["query_id"], data["dev"].query_meta["de"]["answer_de"]):
    GOLD_SPAN[("dev", qid)] = [a]

# ---------------------------------------------------------------- jobs
jobs = []


def add(setting, cond, qid, question, doc_id, score, gold):
    jobs.append({"job_id": f"{setting}|{cond}|{qid}", "setting": setting, "cond": cond, "query_id": qid,
                 "question": question, "lang": "English", "doc_id": doc_id, "score": float(score),
                 "top_is_gold": bool(doc_id in gold), "doc": page(setting, doc_id)})


for s in ("smteb", "s2026", "dev"):
    st, S = data[s], scores(s)
    for q, text in st.queries["mt"].items():
        sc = S.get(q)
        if not sc:
            continue
        gold = {d for d, r in st.qrels_by_set["mt"].get(q, {}).items() if r > 0}
        top = max(sc, key=sc.get)
        add(s, "top1", q, text, top, sc[top], gold)
        if s != "dev":
            rest = {d: v for d, v in sc.items() if d not in gold}
            if rest:
                d2 = max(rest, key=rest.get)
                add(s, "nogold", q, text, d2, rest[d2], gold)
        else:
            for d in sorted(gold)[:1]:
                add(s, "gold", q, text, d, sc.get(d, float("nan")), gold)
U = pd.read_csv(S2 / "unanswerable_s2026.csv", dtype={"query_id": str})
for r in U.itertuples():
    add("s2026", "unans", r.query_id, r.text, r.best_doc, r.best, set())
n_gpu = max(1, torch.cuda.device_count())
for i, j in enumerate(jobs):
    j["part"] = i % n_gpu
jobs_file = C.OUT / "gen_jobs.jsonl"
C.write_jsonl(jobs_file, jobs)
C.log(f"{len(jobs)} generations: {pd.Series([j['setting'] + '/' + j['cond'] for j in jobs]).value_counts().to_dict()}; "
      f"{n_gpu} GPU worker(s)")

# Resume: generations of an earlier run of this stage (same jobs, same order) are reused; workers skip them.
PREV = HERE / "data_extra" / "s5_prev"
part_of = {j["job_id"]: j["part"] for j in jobs}
if PREV.exists():
    prev_rows = [r for p in sorted(PREV.glob("gen_part*.jsonl")) for r in C.read_jsonl(p)]
    for k in range(n_gpu):
        rows = [r for r in prev_rows if part_of.get(r["job_id"]) == k]
        C.write_jsonl(C.OUT / f"gen_part{k}.jsonl", rows)
        C.log(f"resumed worker {k} with {len(rows)} earlier generations")

with C.Timer("generate"):
    for attempt in (1, 2):
        procs = []
        for k in range(n_gpu):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(k)}
            procs.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", str(k),
                                           str(jobs_file), str(C.OUT / f"gen_part{k}.jsonl")], env=env))
        codes = [p.wait() for p in procs]
        C.log(f"attempt {attempt}: workers finished with exit codes {codes}")
        if all(c == 0 for c in codes):
            break
raw = {}
for k in range(n_gpu):
    p = C.OUT / f"gen_part{k}.jsonl"
    if p.exists():
        raw.update({r["job_id"]: r["raw"] for r in C.read_jsonl(p)})
C.log(f"{len(raw)} of {len(jobs)} generations present")

# ---------------------------------------------------------------- scoring
rows = []
for j in jobs:
    if j["job_id"] not in raw:
        continue
    r = raw[j["job_id"]]
    parsed = pl.parse_json_answer(r)
    self_abst = (not parsed["answer"]) or parsed["answer"].upper().startswith("NOT_FOUND")
    ok, why, span = pl.verify_quote(parsed["quote"], j["doc"]["text"], CFG["min_quote_chars"])
    if ok and pl.normalize(parsed["quote"]).strip(" \"'.…").lower() == pl.normalize(j["doc"]["title"]).lower():
        ok, why = False, "quote is only the page title"
    gold_on_page, overlap, inside = False, None, None
    for a in GOLD_SPAN.get((j["setting"], j["query_id"]), []):
        gok, _, gspan = pl.verify_quote(a, j["doc"]["text"], 1)
        if gok:
            gold_on_page = True
            if ok and span:
                inter = max(0, min(span[1], gspan[1]) - max(span[0], gspan[0]))
                overlap = inter > 0
                inside = inter / max(1, span[1] - span[0]) >= 0.5
            break
    rows.append({k: j[k] for k in ("job_id", "setting", "cond", "query_id", "question", "doc_id", "score", "top_is_gold")}
                | {"answer": parsed["answer"], "quote": parsed["quote"], "self_abstain": self_abst,
                   "json_ok": bool(parsed["answer"]), "quote_verbatim": bool(ok and not self_abst), "quote_reason": why,
                   "answer_looks_german": bool(parsed["answer"] and not self_abst and pl.looks_german(parsed["answer"])),
                   "gold_span_on_page": gold_on_page, "quote_overlaps_gold": overlap, "quote_mostly_in_gold": inside,
                   "doc_title": j["doc"]["title"], "doc_url": j["doc"]["url"]})
D = pd.DataFrame(rows)
D["g0"] = ~D["self_abstain"]
D["g1"] = D["g0"] & (D["score"] >= TAU)
D["g2"] = D["g0"] & D["quote_verbatim"]
D["g12"] = D["g1"] & D["quote_verbatim"]
D.to_csv(C.OUT / "gen_scored.csv", index=False)
with open(C.OUT / "generations.jsonl", "w", encoding="utf-8") as f:
    for j in jobs:
        if j["job_id"] in raw:
            f.write(json.dumps({"job_id": j["job_id"], "raw": raw[j["job_id"]]}, ensure_ascii=False) + "\n")

SYS = {"g0": "generator alone", "g1": "+ gate 1 (relevance)", "g2": "+ gate 2 (verbatim quote)", "g12": "both gates (app)"}
summ = []
for (s, cond), g in D.groupby(["setting", "cond"]):
    for k, name in SYS.items():
        a = g[k]
        row = {"setting": s, "cond": cond, "system": name, "n": len(g), "answered": float(a.mean()),
               "abstained": float(1 - a.mean())}
        if a.any():
            ga = g[a]
            row.update(answered_from_gold_page=float(ga["top_is_gold"].mean()),
                       answered_with_verbatim_quote=float(ga["quote_verbatim"].mean()),
                       answer_in_german_share=float(ga["answer_looks_german"].mean()))
            m = ga["quote_overlaps_gold"].dropna()
            if len(m):
                row.update(quote_overlaps_gold_span=float(m.astype(bool).mean()),
                           quote_mostly_inside_gold_span=float(ga["quote_mostly_in_gold"].dropna().astype(bool).mean()),
                           n_with_gold_span=int(len(m)))
        # unsupported answer: given on a page that is not gold, or (on a gold page) without a verbatim quote
        unsup = a & (~g["top_is_gold"] | ~g["quote_verbatim"])
        row["unsupported_share_of_all"] = float(unsup.mean())
        summ.append(row)
    C.log(f"{s:6s} {cond:6s} json ok {g['json_ok'].mean():.3f}  verbatim quote {g['quote_verbatim'].mean():.3f}  "
          f"self-abstain {g['self_abstain'].mean():.3f}  gold span on page {g['gold_span_on_page'].mean():.3f}")
SUM = pd.DataFrame(summ)
SUM.to_csv(C.OUT / "summary_s5.csv", index=False)

# ---------------------------------------------------------------- abstention precision / recall
ab = []
for s in ("smteb", "s2026"):
    g = D[D["setting"] == s].copy()
    # should abstain: page not gold (top1 with a wrong page, every nogold, every out-of-scope question)
    g["should_abstain"] = (g["cond"] != "top1") | ~g["top_is_gold"]
    for k, name in SYS.items():
        abst = ~g[k]
        tp = int((abst & g["should_abstain"]).sum()); fp = int((abst & ~g["should_abstain"]).sum())
        fn = int((~abst & g["should_abstain"]).sum())
        row = {"setting": s, "system": name, "n": len(g), "n_should_abstain": int(g["should_abstain"].sum()),
               "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
               "correct_answers_share_of_answerable": float((g[k] & ~g["should_abstain"]).sum() / max(1, (~g["should_abstain"]).sum()))}
        for cond in ("nogold", "unans"):
            c = g[g["cond"] == cond]
            if len(c):
                row[f"abstain_rate_{cond}"] = float((~c[k]).mean())
        ab.append(row)
pd.DataFrame(ab).to_csv(C.OUT / "abstention_s5.csv", index=False)
C.log("abstention:\n" + pd.DataFrame(ab).round(3).to_string())

# ---------------------------------------------------------------- risk-coverage with both gates
rc = []
for s in ("smteb", "s2026"):
    g = D[(D["setting"] == s) & (D["cond"] == "top1")]
    for t in np.round(np.arange(0, 1.0001, 0.02), 2):
        for name, a in (("gate1 only", g["g0"] & (g["score"] >= t)), ("both gates", g["g2"] & (g["score"] >= t))):
            ok = a & g["top_is_gold"] & g["quote_verbatim"]
            rc.append({"setting": s, "curve": name, "tau": float(t), "coverage": float(a.mean()),
                       "risk": float(1 - ok[a].mean()) if a.any() else None})
pd.DataFrame(rc).to_csv(C.OUT / "riskcov_s5.csv", index=False)

# ---------------------------------------------------------------- paired comparisons (per question)
gaps = []
for s in ("smteb", "s2026"):
    for cond in ("top1", "nogold"):
        g = D[(D["setting"] == s) & (D["cond"] == cond)].set_index("query_id")
        unsup = {k: (g[k] & (~g["top_is_gold"] | ~g["quote_verbatim"])).astype(float) for k in SYS}
        for k in ("g1", "g2", "g12"):
            gaps.append({"setting": s, "cond": cond, "metric": "unsupported answer (0/1)", "a": SYS[k], "b": SYS["g0"],
                         **ev.paired_bootstrap(unsup[k], unsup["g0"])})
        gaps.append({"setting": s, "cond": cond, "metric": "answered (0/1)", "a": SYS["g12"], "b": SYS["g0"],
                     **ev.paired_bootstrap(g["g12"].astype(float), g["g0"].astype(float))})
pd.DataFrame(gaps).to_csv(C.OUT / "gaps_s5.csv", index=False)

# ---------------------------------------------------------------- sheets for the human tasks
rng = random.Random(SEED)
ans = D[(D["setting"] == "s2026") & (D["cond"] == "top1") & D["g12"]]
pick = ans.sample(n=min(40, len(ans)), random_state=SEED)
sheet = pick[["job_id", "question", "answer", "quote", "doc_title", "doc_url"]].copy()
sheet["rater1 (supported / partly / unsupported)"] = ""
sheet["rater2 (supported / partly / unsupported)"] = ""
sheet.sample(frac=1, random_state=SEED).to_csv(C.OUT / "ratings_sheet.csv", index=False)
mt = data["smteb"].query_meta["mt"].sample(n=60, random_state=SEED)[["query_id", "source_de", "text"]]
mt = mt.rename(columns={"source_de": "german original", "text": "machine translation (opus-mt-de-en)"})
mt["error? (none / minor / meaning changed)"] = ""
mt.to_csv(C.OUT / "mt_check_sheet.csv", index=False)
C.log("summary (top1, both gates):\n" + SUM[SUM["cond"] != "gold"].round(3).to_string())
C.log("=== stage s5 done")
