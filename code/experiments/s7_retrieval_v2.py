"""Stage 7 (second round, "v2"): retrieval tuned on a development split that looks like real use.

Why a second round. Every choice of round 1 was made on the development split (the passages of 27 held-out
services, 176 questions). The first test run showed that this split does not resemble the deployed setting (search
over the whole 2026 site, 1,714 documents): there the reranker lowered nDCG@10, and the page shown first was right
for only a third of the English questions. Round 2 was designed AFTER seeing those test results (reported as such);
its choices are made only on DEV-2026, below, and test questions are used once, at the end, to report.

DEV-2026 = the dev questions searched over the whole 2026 site. Gold = the official page of their service, by the
same rule that built the test qrels (it reproduces all 332 test qrels). 121 questions (21 services) have a page;
the other 55 (6 services) have none on today's site and serve as "the site cannot answer" questions.

Steps (every choice on DEV-2026, English questions machine-translated as Q-MT):
  1. dense runs (Qwen3-Embedding zero-shot, its fine-tuned version from stage 4, BGE-M3) + BM25 on the German
     translation, for DEV-2026, S-2026, S-MTEB and the 40 out-of-scope questions;
  2. fusion: which lists, which RRF constant c;
  3. reranking the top 30: Qwen3-Reranker-0.6B or -4B, blended with the fusion score (weight alpha);
  4. the gate signal: the reranker whose top score best separates "right page first" from "no page" on DEV-2026;
  5. test once: v2 against the deployed v1, paired bootstrap.
Outputs (out/): runs_v2/*.tsv, metrics_s7.csv, choices_s7.json, gaps_s7.csv, rr_scores/*.tsv, cands_s7.jsonl
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

RERANKERS = {"rr06": "Qwen/Qwen3-Reranker-0.6B", "rr4": "Qwen/Qwen3-Reranker-4B"}
DEPTH, MAXLEN, CHARS = 30, 1024, 4000


# ============================================================================ worker: rerank on one GPU
def rr_worker(model_key: str, part: int, nparts: int, pairs_file: Path, out_file: Path):
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder
    sys.path.insert(0, str(C.PKG))
    import nlp_eval as ev
    rows = C.read_jsonl(pairs_file)
    mine = [i for i in range(len(rows)) if i % nparts == part]
    model = CrossEncoder(RERANKERS[model_key], device="cuda", model_kwargs={"dtype": torch.float16},
                         prompts={"munich": ev.TASK}, default_prompt_name="munich", max_length=MAXLEN)
    order = sorted(mine, key=lambda i: -len(rows[i]["q"]) - len(rows[i]["d"]))
    bs = 4 if model_key == "rr4" else 16
    out = {}
    for s in range(0, len(order), bs * 8):
        idx = order[s:s + bs * 8]
        sc = model.predict([(rows[i]["q"], rows[i]["d"]) for i in idx], batch_size=bs, show_progress_bar=False,
                           activation_fn=torch.nn.Sigmoid())
        for i, v in zip(idx, np.asarray(sc, dtype=float)):
            out[i] = float(v)
        if (s // (bs * 8)) % 20 == 0:
            print(f"[{model_key} {part}] {len(out)}/{len(mine)}", flush=True)
    json.dump(out, open(out_file, "w"))


if len(sys.argv) > 1 and sys.argv[1] == "--rr":
    rr_worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]))
    sys.exit(0)


# ============================================================================ worker: retrain the stage-4 encoder
def train_worker(s1_dir: Path, out_dir: Path):
    """The stage-4 model chosen on dev (ft_de_mt), trained again with the identical recipe and seed on one GPU.
    (Kaggle would not start a GPU session that mounts the 1.2 GB stage-4 output; retraining takes about 30 min.)"""
    import math
    import random
    import numpy as np
    import pandas as pd
    import torch
    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    from sentence_transformers.training_args import BatchSamplers
    from transformers import PreTrainedModel
    sys.path.insert(0, str(C.PKG))
    import nlp_eval as ev
    SEED, NAME = 13, "Qwen/Qwen3-Embedding-0.6B"
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    QP, DP = ev.PROMPTS[NAME]
    train_q = C.read_jsonl(C.PKG / "data" / "train" / "questions_de.jsonl")
    docs = {d["doc_id"]: ev._doc_text(d["title"], d["text"]) for d in C.read_jsonl(C.PKG / "data" / "train" / "corpus.jsonl")}
    neg_of_q = {r["qid"]: r["hard_negatives"][0] for r in train_q if r.get("hard_negatives")}
    mt = {r["qid"]: r["question_en"] for r in C.read_jsonl(s1_dir / "querysets" / "train_questions_en_mt.jsonl")}
    rows = []
    for r in train_q:
        rows.append((r["question_de"], r["passage_id"], neg_of_q.get(r["qid"])))
        if r["qid"] in mt:
            rows.append((mt[r["qid"]], r["passage_id"], neg_of_q.get(r["qid"])))
    rows = [(a, docs[p], docs[n]) for a, p, n in rows if p in docs and n in docs]
    df = pd.DataFrame(rows, columns=["anchor", "positive", "negative"]).drop_duplicates("anchor")
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    model = SentenceTransformer(NAME, device="cuda", model_kwargs={"dtype": torch.float32},
                                tokenizer_kwargs={"padding_side": "left"})
    model.max_seq_length = 512
    hf = next(m for m in model.modules() if isinstance(m, PreTrainedModel))
    hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    hf.config.use_cache = False
    batch = 32
    args = SentenceTransformerTrainingArguments(
        output_dir="/tmp/ft_de_mt", num_train_epochs=1, per_device_train_batch_size=batch, learning_rate=2e-5,
        warmup_steps=max(1, round(0.1 * math.ceil(len(df) / batch))), fp16=True, bf16=False,
        gradient_checkpointing=False, batch_sampler=BatchSamplers.NO_DUPLICATES,
        prompts={"anchor": QP, **({"positive": DP, "negative": DP} if DP else {})}, logging_steps=10,
        save_strategy="no", report_to="none", seed=SEED, dataloader_num_workers=0)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=Dataset.from_pandas(df, preserve_index=False),
                                         loss=losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=8))
    trainer.train()
    curve = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    model.save(str(out_dir))
    (out_dir / "TRAINED.json").write_text(json.dumps({"tag": "ft_de_mt (retrained)", "pairs": len(df),
                                                      "loss_first": curve[0], "loss_last": curve[-1]}))


if len(sys.argv) > 1 and sys.argv[1] == "--train":
    train_worker(Path(sys.argv[2]), Path(sys.argv[3]))
    sys.exit(0)

# ============================================================================ main
C.pip("sentence-transformers>=5.1", "transformers>=4.56", "snowballstemmer", "sacremoses", "sentencepiece",
      "datasets", "accelerate")
ev = C.setup("s7")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
S1, S2 = C.find_output("summary_s1.csv"), C.find_output("abstention_s2.json")
C.log(f"stage outputs: s1 {S1} · s2 {S2}")
FT_DIR = C.WORK / "ft_de_mt"
with C.Timer("retrain the stage-4 encoder ft_de_mt (same recipe and seed, one GPU)"):
    code = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--train", str(S1), str(FT_DIR)],
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}).returncode
    C.log(f"training exit code {code}; {(FT_DIR / 'TRAINED.json').read_text() if code == 0 else 'FAILED'}")
for s in ("smteb", "dev"):
    for name in ("mt", "mt2de"):
        (C.PKG / "data" / s / f"queries_{name}.jsonl").write_bytes((S1 / "querysets" / s / f"queries_{name}.jsonl").read_bytes())
data = ev.load(C.PKG)

# ---------------------------------------------------------------- 0. the query sets
smap = pd.read_csv(C.PKG / "data/meta/service_official_map.csv")
alias = dict(pd.read_csv(C.PKG / "data/s2026/aliases.tsv", sep="\t", dtype=str).itertuples(index=False))
page_of = {}
for r in smap.itertuples():
    if pd.notna(r.official_service_id):
        pid = f"page_{int(r.official_service_id)}"
        page_of[r.dataset_title] = alias.get(pid, pid)
S26 = data["s2026"]
dev_en = {r["query_id"]: r for r in C.read_jsonl(C.PKG / "data/dev/queries_mt.jsonl")}
dev_de2 = {r["query_id"]: r["text"] for r in C.read_jsonl(C.PKG / "data/dev/queries_mt2de.jsonl")}
dev_qrels = {q: {page_of[r["service"]]: 1} for q, r in dev_en.items() if page_of.get(r["service"]) in S26.docs}
dev_nopage = [q for q in dev_en if q not in dev_qrels]
U = pd.read_csv(S2 / "unanswerable_s2026.csv", dtype={"query_id": str})

SETS = {   # name -> corpus setting, English questions, German translation, qrels (empty = no gold page exists)
    "dev26": ("s2026", {q: r["text"] for q, r in dev_en.items()}, dev_de2, dev_qrels),
    "s2026": ("s2026", S26.queries["mt"], S26.queries["mt2de"], S26.qrels_by_set["mt"]),
    "smteb": ("smteb", data["smteb"].queries["mt"], data["smteb"].queries["mt2de"], data["smteb"].qrels_by_set["mt"]),
    "unans": ("s2026", dict(zip(U["query_id"], U["text"])), dict(zip(U["query_id"], U["german"])), {}),
}
C.log(f"DEV-2026: {len(dev_qrels)} questions with a page ({len({dev_en[q]['service'] for q in dev_qrels})} services), "
      f"{len(dev_nopage)} without ({sorted({dev_en[q]['service'] for q in dev_nopage})})")
json.dump({"dev26_with_page": sorted(dev_qrels), "dev26_no_page": dev_nopage}, open(C.OUT / "dev26_split.json", "w"))

# ---------------------------------------------------------------- 1. lists
LISTS = {}   # (set, list name) -> run


def dense_runs(short, model, name):
    for corpus in ("s2026", "smteb"):
        idx = ev.DenseIndex(model, data[corpus].docs, model_name=name, batch_size=16, max_seq_length=512)
        for sname, (c, en, de2, _) in SETS.items():
            if c != corpus:
                continue
            LISTS[(sname, f"{short}_en")] = idx.search(en, k=100)
            LISTS[(sname, f"{short}_de")] = idx.search(de2, k=100)


ENCODERS = {"qwen3e": "Qwen/Qwen3-Embedding-0.6B", "ft": str(FT_DIR), "bgem3": "BAAI/bge-m3"}
if not (FT_DIR / "TRAINED.json").exists():
    ENCODERS.pop("ft")
from sentence_transformers import SentenceTransformer  # noqa: E402
for short, path in ENCODERS.items():
    with C.Timer(f"dense {short}"):
        kw = {"tokenizer_kwargs": {"padding_side": "left"}} if short != "bgem3" else {}
        model = SentenceTransformer(path, device=DEV, model_kwargs={"dtype": torch.float32}, **kw)
        dense_runs(short, model, "Qwen/Qwen3-Embedding-0.6B" if short == "ft" else path)
        if short == "ft":   # same model as stage 4? stage 4 had dev mt 0.907, S-2026 mt 0.537
            di = ev.DenseIndex(model, data["dev"].docs, model_name="Qwen/Qwen3-Embedding-0.6B", batch_size=16, max_seq_length=512)
            dm = ev.evaluate(di.search(data["dev"].queries["mt"], k=100), data["dev"].qrels_by_set["mt"])["nDCG@10"].mean()
            sm = ev.evaluate(LISTS[("s2026", "ft_en")], SETS["s2026"][3])["nDCG@10"].mean()
            C.log(f"retrained ft_de_mt: dev mt nDCG@10 {dm:.3f} (stage 4: 0.907), S-2026 mt {sm:.3f} (stage 4: 0.537)")
        del model; gc.collect(); torch.cuda.empty_cache()
for sname, (c, en, de2, _) in SETS.items():
    LISTS[(sname, "bm25_de")] = ev.BM25(data[c].docs).search(de2, k=100)

rows = []


def score(sname, name, run, stage):
    qrels = SETS[sname][3]
    if not qrels:
        return None
    m = ev.evaluate(run, qrels, query_ids=list(qrels))
    r3 = float(np.mean([any(qrels[q].get(d, 0) for d, _ in run.get(q, [])[:3]) for q in qrels]))
    rows.append({"set": sname, "stage": stage, "method": name, **m.mean().round(4).to_dict(), "Recall@3": round(r3, 4),
                 "n": len(m)})
    return m


for (sname, name), run in LISTS.items():
    score(sname, name, run, "list")

# ---------------------------------------------------------------- 2. fusion, chosen on DEV-2026
COMBOS = {k: v for k, v in {
    "rrf3_qwen3e (v1 lists)": ["qwen3e_en", "qwen3e_de", "bm25_de"],
    "rrf3_ft": ["ft_en", "ft_de", "bm25_de"],
    "rrf3_bgem3": ["bgem3_en", "bgem3_de", "bm25_de"],
    "rrf5_ft_bgem3": ["ft_en", "ft_de", "bgem3_en", "bgem3_de", "bm25_de"],
    "rrf7_all": ["qwen3e_en", "qwen3e_de", "ft_en", "ft_de", "bgem3_en", "bgem3_de", "bm25_de"],
}.items() if all(("dev26", l) in LISTS for l in v)}
CS = (5, 10, 20, 60)
FUSED, dev_fusion = {}, {}
for combo, lists in COMBOS.items():
    for c in CS:
        for sname in SETS:
            run = ev.rrf([LISTS[(sname, l)] for l in lists], c=c, k=100)
            FUSED[(sname, combo, c)] = run
            m = score(sname, f"{combo} c={c}", run, "fusion")
            if sname == "dev26":
                dev_fusion[(combo, c)] = float(m["nDCG@10"].mean())
BEST_F = max(dev_fusion, key=lambda k: (round(dev_fusion[k], 4), -len(COMBOS[k[0]]), k[1] == 60))
C.log("DEV-2026 nDCG@10 by fusion: " + ", ".join(f"{k[0]} c={k[1]}: {v:.3f}" for k, v in dev_fusion.items()))
C.log(f"chosen fusion: {BEST_F}")

# ---------------------------------------------------------------- 3. rerank the top 30 with both rerankers
pairs, keys = [], []
for sname, (c, en, de2, _) in SETS.items():
    st = data[c]
    for q, lst in FUSED[(sname, *BEST_F)].items():
        for d, _ in lst[:DEPTH]:
            pairs.append({"q": en[q], "d": st.docs[d][:CHARS]}); keys.append((sname, q, d))
pairs_file = C.OUT / "rr_pairs.jsonl"
C.write_jsonl(pairs_file, pairs)
n_gpu = max(1, torch.cuda.device_count())
RR = {}
for mk in ("rr06", "rr4"):
    with C.Timer(f"rerank {mk} ({len(pairs)} pairs, {n_gpu} GPU)"):
        procs = [subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--rr", mk, str(k), str(n_gpu),
                                   str(pairs_file), str(C.OUT / f"rr_{mk}_{k}.json")],
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k)}) for k in range(n_gpu)]
        codes = [p.wait() for p in procs]
        C.log(f"{mk}: exit codes {codes}")
        sc = {}
        for k in range(n_gpu):
            p = C.OUT / f"rr_{mk}_{k}.json"
            if p.exists():
                sc.update({int(i): v for i, v in json.load(open(p)).items()})
        if len(sc) < len(pairs) or not all(np.isfinite(list(sc.values()))):
            C.log(f"{mk}: {len(sc)} of {len(pairs)} scores, finite={all(np.isfinite(list(sc.values())))} -> left out")
            continue
        RR[mk] = {}
        for i, (sname, q, d) in enumerate(keys):
            RR[mk].setdefault((sname, q), {})[d] = sc[i]
(C.OUT / "rr_scores").mkdir(exist_ok=True)
for mk, S in RR.items():
    pd.DataFrame([(s, q, d, v) for (s, q), dd in S.items() for d, v in dd.items()],
                 columns=["set", "query_id", "doc_id", "score"]).to_csv(C.OUT / "rr_scores" / f"{mk}.tsv", sep="\t", index=False)
if "rr06" in RR and "rr4" in RR:
    a = [RR["rr06"][(s, q)][d] for s, q, d in keys]; b = [RR["rr4"][(s, q)][d] for s, q, d in keys]
    C.log(f"Spearman rr06 vs rr4 over all pairs: {pd.Series(a).corr(pd.Series(b), method='spearman'):.3f}")


def blended(sname, mk, alpha):
    """alpha * reranker score + (1 - alpha) * fusion score scaled to 0..1 within the top 30; then the rest."""
    out = {}
    for q, lst in FUSED[(sname, *BEST_F)].items():
        top = lst[:DEPTH]
        mx = max(s for _, s in top) if top else 1.0
        sc = [(d, alpha * (RR[mk][(sname, q)][d] if mk else 0.0) + (1 - alpha) * s / mx) for d, s in top]
        out[q] = sorted(sc, key=lambda x: -x[1]) + [(d, -1.0 + s) for d, s in lst[DEPTH:]]
    return out


dev_rr = {(None, 0.0): dev_fusion[BEST_F]}
for mk in RR:
    for alpha in np.round(np.arange(0.1, 1.0001, 0.1), 1):
        for sname in SETS:
            m = score(sname, f"fusion + {mk} alpha={alpha}", blended(sname, mk, alpha), "rerank")
            if sname == "dev26":
                dev_rr[(mk, float(alpha))] = float(m["nDCG@10"].mean())
BEST_R = max(dev_rr, key=lambda k: (round(dev_rr[k], 4), k[0] is None, k[0] == "rr06", -k[1]))
C.log("DEV-2026 nDCG@10 by reranker/alpha: " + ", ".join(f"{k}: {v:.3f}" for k, v in dev_rr.items()))
C.log(f"chosen: reranker {BEST_R[0]} alpha {BEST_R[1]}")
FINAL = {s: blended(s, BEST_R[0], BEST_R[1]) if BEST_R[0] else FUSED[(s, *BEST_F)] for s in SETS}
for s in SETS:
    score(s, "v2 final", FINAL[s], "final")


# ---------------------------------------------------------------- 4. gate signal: which reranker separates best
def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


gate_auc = {}
for mk in RR:
    pos, neg = [], []
    for q, lst in FINAL["dev26"].items():
        top = lst[0][0]
        s = RR[mk][("dev26", q)].get(top)
        if q in dev_qrels and top in dev_qrels[q]:
            pos.append(s)
        elif q in dev_qrels:   # wrong page first: should not answer either
            neg.append(s)
        else:
            neg.append(s)
        if q in dev_qrels:     # the same question once its gold page is removed (the site could not answer)
            rest = [d for d, _ in lst[:DEPTH] if d not in dev_qrels[q]]
            neg.append(RR[mk][("dev26", q)][rest[0]])
    gate_auc[mk] = auc(pos, neg)
GATE = max(gate_auc, key=lambda k: (gate_auc[k], k == "rr06")) if gate_auc else None
C.log(f"gate signal AUC on DEV-2026 (right page first vs should not answer): {gate_auc} -> {GATE}")

# ---------------------------------------------------------------- 5. save, compare with v1 on test (once)
(C.OUT / "runs_v2").mkdir(exist_ok=True)
for s in SETS:
    ev.save_run(FINAL[s], C.OUT / "runs_v2" / f"{s}.tsv")
with open(C.OUT / "cands_s7.jsonl", "w", encoding="utf-8") as f:   # for the generator stage: top 30 + both scores
    for s in SETS:
        for q, lst in FINAL[s].items():
            f.write(json.dumps({"set": s, "query_id": q, "question": SETS[s][1][q],
                                "gold": sorted(SETS[s][3].get(q, {})) if SETS[s][3] else [],
                                "cands": [{"doc_id": d, "score": round(float(v), 5),
                                           **{mk: round(RR[mk][(s, q)][d], 5) for mk in RR if d in RR[mk].get((s, q), {})}}
                                          for d, v in lst[:DEPTH]]}, ensure_ascii=False) + "\n")
choices = {"fusion": {"lists": COMBOS[BEST_F[0]], "name": BEST_F[0], "c": BEST_F[1]},
           "reranker": RERANKERS.get(BEST_R[0]), "alpha": BEST_R[1], "gate_reranker": RERANKERS.get(GATE),
           "gate_auc_dev26": gate_auc, "dev26_nDCG_fusion": {f"{k[0]} c={k[1]}": v for k, v in dev_fusion.items()},
           "dev26_nDCG_rerank": {f"{k[0]} alpha={k[1]}": v for k, v in dev_rr.items()},
           "chosen_on": "DEV-2026 (dev questions over the whole 2026 site); test used once, after the choice",
           "rerankers_scored": sorted(RR)}
json.dump(choices, open(C.OUT / "choices_s7.json", "w"), indent=1)
M = pd.DataFrame(rows)
M.to_csv(C.OUT / "metrics_s7.csv", index=False)

gaps = []
for s in ("s2026", "smteb"):
    qrels = SETS[s][3]
    v1 = ev.evaluate(ev.load_run(S2 / "runs" / s / "mt" / "rrf3+rerank.tsv"), qrels, query_ids=list(qrels))
    v1f = ev.evaluate(ev.load_run(S2 / "runs" / s / "mt" / "rrf3.tsv"), qrels, query_ids=list(qrels))
    v2 = ev.evaluate(FINAL[s], qrels, query_ids=list(qrels))
    de = ev.evaluate(ev.load_run(S2 / "runs" / s / "de" / "rrf2.tsv"), data[s].qrels_by_set["de"])
    for met in ("nDCG@10", "Recall@1"):
        gaps.append({"setting": s, "metric": met, "a": "v2 final", "b": "v1 deployed (rrf3 + reranker)",
                     **ev.paired_bootstrap(v2[met], v1[met])})
        gaps.append({"setting": s, "metric": met, "a": "v2 final", "b": "v1 fusion only (rrf3)",
                     **ev.paired_bootstrap(v2[met], v1f[met])})
        gaps.append({"setting": s, "metric": met, "a": "German questions (v1 rrf2)", "b": "v2 final (English)",
                     **ev.paired_bootstrap(de[met], v2[met])})
pd.DataFrame(gaps).to_csv(C.OUT / "gaps_s7.csv", index=False)
C.log("test, once:\n" + pd.DataFrame(gaps).round(3).to_string())
C.log("final rows:\n" + M[M["stage"].isin(["final"])].to_string())
C.log("=== stage s7 done")
