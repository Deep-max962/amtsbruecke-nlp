"""Inspect the raw LHM-Dienstleistungen-QA and MTEB GermanGovServiceRetrieval files.

Usage: python -I inspect_data.py <raw_data_dir>
Read-only: prints a report, writes nothing.
"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
raw = Path(sys.argv[1])

tr = pd.read_parquet(raw / "lhm" / "train.parquet")
te = pd.read_parquet(raw / "lhm" / "test.parquet")
corpus = pd.read_parquet(raw / "mteb_germangovservice" / "corpus.parquet")
queries = pd.read_parquet(raw / "mteb_germangovservice" / "queries.parquet")
qrels = pd.read_parquet(raw / "mteb_germangovservice" / "qrels.parquet")

print("=== LHM-Dienstleistungen-QA")
for name, df in [("train", tr), ("test", te)]:
    print(f"{name}: {len(df)} rows, columns {list(df.columns)}")
    print(f"  distinct titles {df.title.nunique()}, distinct contexts {df.context.nunique()}, "
          f"distinct questions {df.question.nunique()}, distinct ids {df.id.nunique()}")
    n_ans = df.answers.apply(lambda a: len(a["text"]))
    print(f"  answers per question: min {n_ans.min()}, max {n_ans.max()}")
    ok = sum(
        all(ctx[s:s + len(t)] == t for s, t in zip(a["answer_start"], a["text"]))
        for ctx, a in zip(df.context, df.answers)
    )
    print(f"  answer spans that match the context exactly: {ok}/{len(df)}")
    clen = df.drop_duplicates("context").context.str.len()
    print(f"  context length (chars): min {clen.min()}, median {int(clen.median())}, max {clen.max()}")
    alen = df.answers.apply(lambda a: len(a["text"][0]))
    print(f"  answer length (chars): min {alen.min()}, median {int(alen.median())}, max {alen.max()}")

all_titles = set(tr.title) | set(te.title)
print(f"distinct services (titles) in train+test: {len(all_titles)}")
print(f"test titles also in train: {len(set(te.title) & set(tr.title))} of {te.title.nunique()}")
print(f"test contexts also in train: {len(set(te.context) & set(tr.context))} of {te.context.nunique()}")
print(f"test questions also in train (exact): {len(set(te.question) & set(tr.question))}")
same_title_diff_ctx = (pd.concat([tr, te]).groupby("title").context.nunique() > 1).sum()
print(f"titles with more than one context version: {same_title_diff_ctx}")

print("\n=== MTEB GermanGovServiceRetrieval")
print(f"corpus {len(corpus)} rows {list(corpus.columns)}; queries {len(queries)} {list(queries.columns)}; "
      f"qrels {len(qrels)} {list(qrels.columns)}")
print(f"queries equal to LHM test questions: {len(set(queries.text) & set(te.question))} of {len(queries)}")
print(f"queries equal to LHM train questions: {len(set(queries.text) & set(tr.question))}")
print(f"corpus titles in LHM test: {len(set(corpus.title) & set(te.title))} of {len(corpus)}; "
      f"in LHM train: {len(set(corpus.title) & set(tr.title))}")

print("\n=== Examples (train)")
for _, r in tr.sample(3, random_state=1).iterrows():
    print(f"- [{r.title}] Q: {r.question}\n  A: {r.answers['text'][0][:160]}")
print("\n=== Most frequent first words of questions")
print(pd.concat([tr, te]).question.str.split().str[0].value_counts().head(8).to_string())
