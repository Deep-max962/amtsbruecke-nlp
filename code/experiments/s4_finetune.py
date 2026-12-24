"""Stage 4 (proposal: days 13-14): contrastive fine-tuning of Qwen3-Embedding-0.6B and its ablations.

Training data (training services only; dev and test services never seen):
  de   = the 1,597 German training questions
  mt   = their English machine translations (stage 1)
  syn  = synthetic English questions written from training passages (stage 3)
Loss: cached MultipleNegativesRankingLoss (batch 32, mini-batch 8), one BM25 hard negative from another service,
1 epoch, lr 2e-5, 10 % warm-up, fp16 mixed precision (T4), gradient checkpointing, seed 13, same prompts as at test.
Runs (ablations of the proposal): ft_de · ft_de_mt · ft_de_mt_syn (full) · ft_de_mt_syn_nohn (no hard negative).
Day-1 criteria checked on the first run (peak memory < 14.5 GiB, finite loss, weights updated, dev nDCG@10 >=
zero-shot - 0.02); if full fine-tuning fails them, LoRA (r=16) is used for every run, as the proposal's fallback.
The configuration for the app is chosen on the DEVELOPMENT split (English questions), never on test.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # one T4, as in the proposal (Kaggle gives two; the trainer would use DataParallel)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

C.pip("sentence-transformers>=5.1", "transformers>=4.56", "snowballstemmer", "sacremoses", "sentencepiece",
      "datasets", "peft", "accelerate")
ev = C.setup("s4")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses  # noqa: E402
from sentence_transformers.training_args import BatchSamplers  # noqa: E402

SEED = 13
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
GPU = torch.cuda.is_available()
NAME = "Qwen/Qwen3-Embedding-0.6B"
QP, DP = ev.PROMPTS[NAME]
S1, S3 = C.find_output("summary_s1.csv"), None
for p in Path("/kaggle/input").rglob("train_synthetic_en.jsonl"):
    S3 = p
C.log(f"stage-1 output {S1}; synthetic file {S3}")
for s in ("smteb", "dev"):
    for name in ("mt", "mt2de"):
        (C.PKG / "data" / s / f"queries_{name}.jsonl").write_bytes((S1 / "querysets" / s / f"queries_{name}.jsonl").read_bytes())
data = ev.load(C.PKG)

# ---------------------------------------------------------------- training pairs
train_q = C.read_jsonl(C.PKG / "data" / "train" / "questions_de.jsonl")
docs = {d["doc_id"]: ev._doc_text(d["title"], d["text"]) for d in C.read_jsonl(C.PKG / "data" / "train" / "corpus.jsonl")}
neg_of_q = {r["qid"]: r["hard_negatives"][0] for r in train_q if r.get("hard_negatives")}
neg_of_passage = {}
for r in train_q:
    if r.get("hard_negatives"):
        neg_of_passage.setdefault(r["passage_id"], r["hard_negatives"][0])
mt = {r["qid"]: r["question_en"] for r in C.read_jsonl(S1 / "querysets" / "train_questions_en_mt.jsonl")}
syn = C.read_jsonl(S3) if S3 else []
C.log(f"pairs available: de {len(train_q)}, mt {len(mt)}, syn {len(syn)}")


def pairs(parts):
    rows = []
    for r in train_q:
        if "de" in parts:
            rows.append((r["question_de"], r["passage_id"], neg_of_q.get(r["qid"])))
        if "mt" in parts and r["qid"] in mt:
            rows.append((mt[r["qid"]], r["passage_id"], neg_of_q.get(r["qid"])))
    if "syn" in parts:
        rows += [(r["question_en"], r["passage_id"], neg_of_passage.get(r["passage_id"])) for r in syn]
    rows = [(a, docs[p], docs[n]) for a, p, n in rows if p in docs and n in docs]
    df = pd.DataFrame(rows, columns=["anchor", "positive", "negative"]).drop_duplicates("anchor")
    return df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


# ---------------------------------------------------------------- evaluation of an encoder
QSETS = ("de", "mt", "mt2de")


def evaluate_model(model, tag):
    model.eval()
    out = {}
    for s, st in data.items():
        idx = ev.DenseIndex(model, st.docs, model_name=NAME, batch_size=16, max_seq_length=512)
        if not np.isfinite(idx.emb).all():
            C.log(f"{tag}: NON-FINITE embeddings in {s}")
        for q in QSETS:
            run = idx.search(st.queries[q], k=100)
            p = C.OUT / "runs" / s / q
            p.mkdir(parents=True, exist_ok=True)
            ev.save_run(run, p / f"{tag}.tsv")
            m = ev.evaluate(run, st.qrels_by_set[q], query_ids=list(st.queries[q]))
            (C.OUT / "metrics").mkdir(exist_ok=True)
            m.to_csv(C.OUT / "metrics" / f"{s}__{q}__{tag}.csv")
            out[(s, q)] = m
            C.log(f"{tag:22s} {s:6s} {q:6s} nDCG@10 {m['nDCG@10'].mean():.3f}  R@1 {m['Recall@1'].mean():.3f}  R@10 {m['Recall@10'].mean():.3f}")
    return out


def load_model():
    return SentenceTransformer(NAME, device="cuda" if GPU else "cpu", model_kwargs={"dtype": torch.float32},
                               tokenizer_kwargs={"padding_side": "left"})


def free():
    gc.collect()
    if GPU:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


def train(tag, parts, hard_negative=True, lora=False, epochs=1):
    free()
    df = pairs(parts)
    cols = ["anchor", "positive"] + (["negative"] if hard_negative else [])
    rec = {"tag": tag, "parts": parts, "hard_negative": hard_negative, "lora": lora, "pairs": len(df), "epochs": epochs}
    model = load_model()
    model.max_seq_length = 512
    if lora:
        from peft import LoraConfig, TaskType
        model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=16, lora_alpha=32, lora_dropout=0.05,
                                     target_modules="all-linear"))
    if GPU and not lora:
        # Gradient checkpointing is switched on directly on the Hugging Face model inside the SentenceTransformer:
        # the trainer's own switch passes an argument (every_n_layers, transformers 5.x) that
        # SentenceTransformer.gradient_checkpointing_enable does not accept (sentence-transformers 5.7).
        from transformers import PreTrainedModel
        hf = next(m for m in model.modules() if isinstance(m, PreTrainedModel))
        hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        hf.config.use_cache = False
    watched = [p for p in model.parameters() if p.requires_grad][-4:]
    before = [p.detach().float().clone() for p in watched]
    batch = 32
    args = SentenceTransformerTrainingArguments(
        output_dir=f"/tmp/{tag}", num_train_epochs=epochs, per_device_train_batch_size=batch,
        learning_rate=1e-4 if lora else 2e-5, warmup_steps=max(1, round(0.1 * math.ceil(len(df) / batch) * epochs)),
        fp16=GPU, bf16=False, gradient_checkpointing=False, batch_sampler=BatchSamplers.NO_DUPLICATES,
        prompts={"anchor": QP, **({"positive": DP, "negative": DP} if DP else {})}, logging_steps=10,
        save_strategy="no", report_to="none", seed=SEED, dataloader_num_workers=0)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=Dataset.from_pandas(df[cols], preserve_index=False),
                                         loss=losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=8))
    t = time.time()
    trainer.train()
    curve = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    rec.update(seconds=round(time.time() - t, 1), loss_first=curve[0] if curve else None, loss_last=curve[-1] if curve else None,
               loss_finite=bool(curve) and all(math.isfinite(x) for x in curve),
               weights_changed=max(float((p.detach().float() - b).abs().max()) for p, b in zip(watched, before)) > 0,
               peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2) if GPU else None)
    C.log(f"trained {tag}: {rec}")
    if lora:
        model = model  # adapters stay attached; encoding works with them
    res = evaluate_model(model, tag)
    rec["dev_mt_nDCG"] = float(res[("dev", "mt")]["nDCG@10"].mean())
    rec["dev_de_nDCG"] = float(res[("dev", "de")]["nDCG@10"].mean())
    del trainer
    return model, rec, res


# ---------------------------------------------------------------- zero-shot reference on dev (same code path)
zs = load_model()
zs_res = evaluate_model(zs, "qwen3e_zs")
ZS_DEV = float(zs_res[("dev", "de")]["nDCG@10"].mean())
del zs
records = []

# ---------------------------------------------------------------- the ladder + ablations
RUNS = [("ft_de_mt_syn", ("de", "mt", "syn"), True), ("ft_de", ("de",), True), ("ft_de_mt", ("de", "mt"), True),
        ("ft_de_mt_syn_nohn", ("de", "mt", "syn"), False)]
if not syn:
    RUNS = [r for r in RUNS if "syn" not in r[1]]
    C.log("no synthetic questions found: the +synthetic ablations are skipped")
LORA = False
best = (None, -1.0)
for i, (tag, parts, hn) in enumerate(RUNS):
    try:
        model, rec, res = train(tag, parts, hard_negative=hn, lora=LORA)
    except torch.cuda.OutOfMemoryError as e:
        C.log(f"{tag}: out of memory ({str(e)[:120]}) -> LoRA fallback for every run")
        free(); LORA = True
        model, rec, res = train(tag, parts, hard_negative=hn, lora=True)
    if i == 0:
        ok = rec["loss_finite"] and rec["weights_changed"] and (rec["peak_GiB"] or 0) < 14.5 and rec["dev_de_nDCG"] >= ZS_DEV - 0.02
        rec["day1_criteria_met"] = bool(ok)
        C.log(f"day-1 criteria on the first run: {ok} (zero-shot dev de {ZS_DEV:.3f})")
        if not ok and not LORA:
            del model; free(); LORA = True
            model, rec, res = train(tag + "_lora", parts, hard_negative=hn, lora=True)
            rec["day1_criteria_met"] = None
    records.append(rec)
    json.dump(records, open(C.OUT / "finetune_records.json", "w"), indent=1, default=str)
    if rec["dev_mt_nDCG"] > best[1]:      # selection on DEV only
        best = (rec["tag"], rec["dev_mt_nDCG"])
        out_dir = C.OUT / "model_best"
        if out_dir.exists():
            import shutil; shutil.rmtree(out_dir)
        if not LORA:
            model.half()          # 1.2 GB instead of 2.4 GB; the app loads it in bf16 anyway
        model.save(str(out_dir))  # with LoRA this stores the adapters next to the base model name
        (out_dir / "SELECTED.json").write_text(json.dumps({"tag": rec["tag"], "dev_mt_nDCG": rec["dev_mt_nDCG"],
                                                           "chosen_on": "development split, English questions"}))
    del model; free()

# ---------------------------------------------------------------- tables
rows = []
for f in sorted((C.OUT / "metrics").glob("*.csv")):
    s, q, tag = f.stem.split("__")
    m = pd.read_csv(f, index_col=0)
    rows.append({"setting": s, "qset": q, "method": tag, **m.mean().round(4).to_dict(), "n": len(m)})
pd.DataFrame(rows).to_csv(C.OUT / "summary_s4.csv", index=False)
gaps = []
for s in ("smteb", "s2026"):
    for q in ("mt", "de"):
        base = pd.read_csv(C.OUT / "metrics" / f"{s}__{q}__qwen3e_zs.csv", index_col=0)["nDCG@10"]
        for rec in records:
            f = C.OUT / "metrics" / f"{s}__{q}__{rec['tag']}.csv"
            if f.exists():
                gaps.append({"setting": s, "qset": q, "a": rec["tag"], "b": "qwen3e zero-shot",
                             **ev.paired_bootstrap(pd.read_csv(f, index_col=0)["nDCG@10"], base)})
pd.DataFrame(gaps).to_csv(C.OUT / "gaps_s4.csv", index=False)
C.log(f"=== stage s4 done; selected on dev: {best}")
