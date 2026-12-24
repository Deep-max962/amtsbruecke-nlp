"""Collect the experiment outputs (downloaded from Kaggle into kaggle/out_s*/out/) into web/data/results.json.

Only real numbers from the stage outputs go in; a stage that has not run yet is simply absent from the file,
and the website hides its figure. Run:  python -P web/tools/build_results.py
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
K = ROOT / "kaggle"
OUT = ROOT / "web" / "data" / "results.json"
LABEL = {"tfidf": "TF-IDF", "bm25": "BM25", "e5l": "multilingual-e5-large", "bgem3": "BGE-M3",
         "qwen3e": "Qwen3-Embedding-0.6B"}
SETTING = {"smteb": "S-MTEB (105 passages)", "s2026": "S-2026 (whole site, 1,714 documents)", "dev": "development split"}


MARKER = {1: "summary_s1.csv", 2: "summary_s2.csv", 4: "summary_s4.csv", 5: "summary_s5.csv", 6: "key_tests.csv",
          7: "choices_s7.json", 8: "gaps_s8.csv"}


def stage(n):
    """The stage's output folder, only if the stage finished (its last file exists)."""
    p = K / f"out_s{n}" / "out"
    return p if (p / MARKER[n]).exists() else None


def r(x, d=3):
    return None if x is None or pd.isna(x) else round(float(x), d)


res = {"note": "All numbers are computed by the project's experiment stages on Kaggle; see the report for the method.",
       "settings": SETTING}

s1 = stage(1)
if s1:
    s = pd.read_csv(s1 / "summary_s1.csv")
    g = pd.read_csv(s1 / "gaps_s1.csv")
    gap = {}
    for st in ("smteb", "s2026"):
        rows = []
        for m in LABEL:
            q = s[(s.setting == st) & (s.method == m)].set_index("qset")
            if q.empty:
                continue
            t = g[(g.setting == st) & (g.method == m) & (g.a == "de") & (g.b == "mt")]
            rows.append({"method": m, "label": LABEL[m], "kind": "keyword" if m in ("tfidf", "bm25") else "dense",
                         "de": r(q.loc["de", "nDCG@10"]), "mt": r(q.loc["mt", "nDCG@10"]),
                         "mt2de": r(q.loc["mt2de", "nDCG@10"]),
                         "gap": r(t.mean_diff.iloc[0]) if len(t) else None,
                         "gap_ci": [r(t.ci_low.iloc[0]), r(t.ci_high.iloc[0])] if len(t) else None,
                         "n": int(q.loc["de", "n"]) if "n" in q.columns else None})
        gap[st] = rows
    res["gap"] = gap

s2 = stage(2)
if s2:
    s = pd.read_csv(s2 / "summary_s2.csv")
    res["pipeline"] = {st: s[s.setting == st][["qset", "method", "nDCG@10", "Recall@1", "Recall@10", "MRR@10"]]
                       .round(3).to_dict("records") for st in ("smteb", "s2026", "dev")}
    a = json.load(open(s2 / "abstention_s2.json"))
    res["abstention_s2"] = {k: a[k] for k in a if k != "tau_grid_accuracy_dev"}
    res["riskcov_s2"] = pd.read_csv(s2 / "riskcov_s2.csv").round(4).to_dict("records")
    res["gaps_s2"] = pd.read_csv(s2 / "gaps_s2.csv").round(4).to_dict("records")

s4 = stage(4)
if s4:
    res["finetune"] = pd.read_csv(s4 / "summary_s4.csv").round(3).to_dict("records")
    res["gaps_s4"] = pd.read_csv(s4 / "gaps_s4.csv").round(4).to_dict("records")
    sel = s4 / "model_best" / "SELECTED.json"
    if sel.exists():
        res["finetune_selected"] = json.loads(sel.read_text())

# ---- "steps": English-question score of each way of searching, against the German reference (stage 1, 2, 4)
if s1 and s2:
    s1s = pd.read_csv(s1 / "summary_s1.csv")
    s2s = pd.read_csv(s2 / "summary_s2.csv")
    g2 = pd.read_csv(s2 / "gaps_s2.csv")
    s4s = pd.read_csv(s4 / "summary_s4.csv") if s4 else None
    g4 = pd.read_csv(s4 / "gaps_s4.csv") if s4 else None
    ft_tag = json.loads((s4 / "model_best" / "SELECTED.json").read_text())["tag"] if s4 else None

    def val(df, st, qset, m):
        x = df[(df.setting == st) & (df.qset == qset) & (df.method == m)]["nDCG@10"]
        return r(x.iloc[0]) if len(x) else None

    def diff(row):
        if row is None or not len(row):
            return None
        row = row.iloc[0]
        return {"d": r(row.mean_diff), "ci": [r(row.ci_low), r(row.ci_high)], "clear": bool(row.conclusive)}

    steps = {}
    for st in ("smteb", "s2026"):
        rows = [{"key": "zs", "label": "Search by meaning", "sub": "Qwen3-Embedding, as downloaded",
                 "en": val(s1s, st, "mt", "qwen3e"), "vs": None}]
        rows.append({"key": "rrf3", "label": "Three lists fused", "sub": "English, German translation, keywords",
                     "en": val(s2s, st, "mt", "rrf3"),
                     "vs": diff(g2[(g2.setting == st) & (g2.a == "rrf3") & g2.b.str.startswith("qwen3e")])})
        rows.append({"key": "rrf3_rerank", "label": "Fused, then reranked", "sub": "Qwen3-Reranker reorders the top 20",
                     "en": val(s2s, st, "mt", "rrf3+rerank"),
                     "vs": diff(g2[(g2.setting == st) & (g2.a == "rrf3+rerank") & g2.b.str.startswith("qwen3e")])})
        if s4 is not None:
            rows.append({"key": "ft", "label": "Fine-tuned search", "sub": "trained on German and translated questions",
                         "en": val(s4s, st, "mt", ft_tag),
                         "vs": diff(g4[(g4.setting == st) & (g4.qset == "mt") & (g4.a == ft_tag)])})
        s7 = stage(7)
        if s7 is not None and (s7 / "gaps_s7_vs_s1.csv").exists():
            m7 = pd.read_csv(s7 / "metrics_s7.csv")
            g7 = pd.read_csv(s7 / "gaps_s7_vs_s1.csv")
            x = m7[(m7.set == st) & (m7.method == "v2 final")]["nDCG@10"]
            rows.append({"key": "v2", "label": "Second round", "round2": True,
                         "sub": "seven lists, a larger reranker; designed after the first test",
                         "en": r(x.iloc[0]), "vs": diff(g7[(g7.setting == st) & (g7.b == "qwen3e (mt)")])})
        steps[st] = {"de_ref": val(s1s, st, "de", "qwen3e"), "rows": rows}
    res["steps"] = steps

s5 = stage(5)
DRAFT5 = False
if s5 is None and os.environ.get("S5_DRAFT") == "1" and (K / "out_s5" / "out" / "summary_s5.v1_incomplete.csv").exists():
    # local preview only, never published: the first, incomplete run of stage 5
    s5, DRAFT5 = K / "out_s5" / "out", True
if s5:
    summ5 = pd.read_csv(s5 / ("summary_s5.v1_incomplete.csv" if DRAFT5 else "summary_s5.csv"))
    gp5 = pd.read_csv(s5 / "gaps_s5.csv")
    SYS = [("generator alone", "Generator alone", "answers from the page search found first"),
           ("+ gate 1 (relevance)", "+ relevance check", "answers only if the reranker score passes the threshold"),
           ("+ gate 2 (verbatim quote)", "+ quote check", "answers only if its German quote is on the page, word for word"),
           ("both gates (app)", "Both checks", "what the assistant on this site does")]
    gf = {}
    for st in ("smteb", "s2026"):
        groups = []
        for cond, title in (("top1", "Questions the site can answer"), ("nogold", "Questions the site cannot answer"),
                            ("unans", "Questions about other things")):
            g = summ5[(summ5.setting == st) & (summ5.cond == cond)]
            if g.empty:
                continue
            rows = []
            for key, label, sub in SYS:
                x = g[g.system == key]
                if x.empty:
                    continue
                x = x.iloc[0]
                row = {"key": key, "label": label, "sub": sub, "answered": r(x.answered),
                       "unsupported": r(x.unsupported_share_of_all), "n": int(x.n)}
                d = gp5[(gp5.setting == st) & (gp5.cond == cond) & (gp5.a == key) & (gp5.b == "generator alone")
                        & gp5.metric.str.startswith("unsupported")]
                if len(d):
                    d = d.iloc[0]
                    row["vs"] = {"d": r(d.mean_diff), "ci": [r(d.ci_low), r(d.ci_high)], "clear": bool(d.conclusive)}
                rows.append(row)
            groups.append({"cond": cond, "title": title, "rows": rows})
        gf[st] = groups
    s8 = stage(8)
    if s8 is not None and (s8 / "s8_full_comparison.csv").exists():   # round 2 answers, same questions as round 1
        fc, dm = pd.read_csv(s8 / "s8_full_comparison.csv"), pd.read_csv(s8 / "s8_draft_mode.csv")
        for st in ("smteb", "s2026"):
            f = fc[(fc.setting == st) & (fc.cond == "top")].set_index("metric")
            fn = fc[(fc.setting == st) & (fc.cond == "nogold")].set_index("metric")
            d = dm[(dm.setting == st) & (dm.cond == "top")].iloc[0]
            n = int(f.loc["useful", "n_queries"])
            u = f.loc["unsupported answer"]
            gf[st].append({"cond": "round2", "title": "Second round, questions the site can answer", "rows": [
                {"key": "v1 app", "label": "First round, both checks", "sub": "what the first version did",
                 "answered": r(f.loc["supported answer", "v1"] + u.v1), "unsupported": r(u.v1), "n": n, "note": "first round"},
                {"key": "v2 app", "label": "Second round, both checks", "sub": "threshold chosen on whole-site development "
                 "questions; it shows the three closest pages instead of an answer",
                 "answered": r(f.loc["supported answer", "v2"] + u.v2), "unsupported": r(u.v2), "n": n,
                 "vs": {"d": r(u.mean_diff), "ci": [r(u.ci_low), r(u.ci_high)], "clear": bool(u.conclusive)},
                 "vs_name": "the first round"},
                {"key": "v2 draft", "label": "Unchecked draft", "sub": "only when the visitor asks; marked as unchecked; "
                 "the quote check stays", "answered": r(d.answered), "unsupported": r(d.unsupported), "n": int(d.n),
                 "note": "on request"}],
                "useful": {"v2": r(f.loc["useful", "v2"]), "v1": r(f.loc["useful", "v1"]), "d": r(f.loc["useful", "mean_diff"]),
                           "ci": [r(f.loc["useful", "ci_low"]), r(f.loc["useful", "ci_high"])],
                           "clear": bool(f.loc["useful", "conclusive"])},
                "cannot": {"v2": r(fn.loc["unsupported answer", "v2"]), "v1": r(fn.loc["unsupported answer", "v1"])},
                "draft_missing": int(d.n_all - d.n)})
        res["round2_answers"] = {"choice": json.load(open(s8 / "choice_s8.json")),
                                 "full": fc.round(4).to_dict("records"), "draft_mode": dm.round(4).to_dict("records")}
    res["gates_fig"] = {"draft": DRAFT5, "by_setting": gf}
if s5 and not DRAFT5:
    res["gates"] = pd.read_csv(s5 / "summary_s5.csv").round(3).to_dict("records")
    res["abstention_s5"] = pd.read_csv(s5 / "abstention_s5.csv").round(3).to_dict("records")
    res["riskcov_s5"] = pd.read_csv(s5 / "riskcov_s5.csv").round(4).to_dict("records")

s6 = stage(6)
if s6:
    res["robustness"] = pd.read_csv(s6 / "robustness_s6.csv").round(3).to_dict("records")
    e = pd.read_csv(s6 / "error_analysis.csv")
    res["errors"] = e.groupby(["setting", "cause"]).size().rename("n").reset_index().to_dict("records")
    res["key_tests"] = pd.read_csv(s6 / "key_tests.csv").round(4).to_dict("records")

s7 = stage(7)
if s6:   # fourth figure: where it still goes wrong (stage 6 causes and robustness; first-result errors per round)
    e = pd.read_csv(s6 / "error_analysis.csv")
    rb = pd.read_csv(s6 / "robustness_s6.csv")
    t1 = pd.read_csv(s7 / "top1_errors.csv") if s7 and (s7 / "top1_errors.csv").exists() else None
    PERT = {"typo": ("Typing errors", "one to three letters changed in the English question"),
            "cs": ("One German word", "the key term written in German, as students often do")}
    ef = {}
    for st in ("smteb", "s2026"):
        causes = e[e.setting == st].groupby("cause").size().sort_values(ascending=False)
        ef[st] = {
            "top1": [] if t1 is None else [{"round": x.search, "n": int(x.n), "wrong": int(x.top1_wrong),
                                            "form": int(x.form_first)} for x in t1[t1.setting == st].itertuples()],
            "causes": [{"cause": c, "n": int(v)} for c, v in causes.items()], "n_wrong": int(causes.sum()),
            "perturbed": [{"key": x.perturbation, "label": PERT[x.perturbation][0], "sub": PERT[x.perturbation][1],
                        "n": int(x.n), "clean": r(x["clean_nDCG@10"]), "changed": r(x["perturbed_nDCG@10"]),
                        "d": r(x.change), "ci": [r(x.ci_low), r(x.ci_high)], "clear": bool(x.conclusive)}
                       for _, x in rb[rb.setting == st].iterrows()]}
    res["errors_fig"] = ef
if s7:
    ch = json.load(open(s7 / "choices_s7.json"))
    res["round2_search"] = {
        "choices": {k: ch[k] for k in ("fusion", "reranker", "alpha", "gate_reranker", "gate_auc_dev26", "chosen_on")},
        "metrics": pd.read_csv(s7 / "metrics_s7.csv").query("stage == 'final' or method.str.startswith('rrf3_qwen3e (v1 lists) c=5')",
                                                            engine="python").round(3).to_dict("records"),
        "gaps_vs_v1": pd.read_csv(s7 / "gaps_s7.csv").round(4).to_dict("records"),
        "gaps_vs_s1": pd.read_csv(s7 / "gaps_s7_vs_s1.csv").round(4).to_dict("records")
                      if (s7 / "gaps_s7_vs_s1.csv").exists() else None}

OUT.parent.mkdir(parents=True, exist_ok=True)
def clean(o):
    """Missing values become null: browsers refuse NaN in JSON."""
    if isinstance(o, float) and o != o or o in (float("inf"), float("-inf")):
        return None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


OUT.write_text(json.dumps(clean(res), ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
print("wrote", OUT, "with", [k for k in res if k not in ("note", "settings")], file=sys.stderr)
