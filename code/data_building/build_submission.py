"""Assemble the final submission folder submission/<NAME>/ and zip it.

Copies only small, final files: the data package, the English query sets, the code of every stage,
the app, the stage outputs the notebook reads, the chatbot comparison, and the slides PDF.
Run:  python -X utf8 scripts/build_submission.py [GroupX_Amtsbruecke]
"""
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = sys.argv[1] if len(sys.argv) > 1 else "GroupX_Amtsbruecke"
OUT = ROOT / "submission" / NAME
SKIP = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"}


def cp(src, dst):
    src, dst = ROOT / src, OUT / dst
    if not src.exists():
        raise SystemExit(f"missing: {src}")
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*SKIP, "*.npy"))
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


OUT.mkdir(parents=True, exist_ok=True)
for child in OUT.iterdir():  # empty it (the folder itself may be in use)
    shutil.rmtree(child) if child.is_dir() else child.unlink()

# ---- data: the shared package + English query sets + City answer spans + off-topic questions
cp("kaggle/ds/nlp_munich_data", "data")
for s in ("smteb", "dev"):
    for q in ("mt", "mt2de"):
        cp(f"kaggle/ds/stages/s1/querysets/{s}/queries_{q}.jsonl", f"data/data/{s}/queries_{q}.jsonl")
cp("experiments/data_extra/test_answers_de.jsonl", "data/extra/test_answers_de.jsonl")
cp("experiments/data_extra/queries_unanswerable_en.jsonl", "data/extra/queries_unanswerable_en.jsonl")

# ---- code
for f in ("common.py", "pipeline.py", "app_config.json", "s1_baselines.py", "s2_fusion_rerank.py", "s3_synthetic.py",
          "s4_finetune.py", "s5_generate.py", "s6_robust_stats_errors.py", "s7_retrieval_v2.py", "s8_generate_v2.py"):
    cp(f"experiments/{f}", f"code/experiments/{f}")
for k in ("s1", "s2", "s3", "s4", "s5", "s5_cpu", "s6", "s7", "s8", "live", "chat_compare"):
    cp(f"kaggle/{k}", f"code/kaggle_kernels/{k}")
cp("scripts", "code/data_building")
cp("web/tools", "code/website_tools")
for f in ("app.py", "pipeline.py", "nlp_eval.py", "config.json", "requirements.txt", "README.md", "about.md",
          "assets", "tests", "tools"):
    cp(f"app/{f}", f"code/app/{f}")

# ---- results the notebook reads
R = {
    "s1": ["summary_s1.csv", "gaps_s1.csv"],
    "s2": ["summary_s2.csv", "gaps_s2.csv", "abstention_s2.json"],
    "s4": ["summary_s4.csv", "gaps_s4.csv", "finetune_records.json"],
    "s5": ["summary_s5.csv", "gaps_s5.csv", "abstention_s5.csv", "riskcov_s5.csv"],
    "s6": ["main_table.csv", "key_tests.csv", "posthoc_tests.csv", "robustness_s6.csv", "error_analysis.csv",
           "error_examples.md"],
    "s7": ["choices_s7.json", "gaps_s7.csv", "gaps_s7_vs_s1.csv", "metrics_s7.csv", "top1_errors.csv"],
    "s8": ["choice_s8.json", "dev_grid_s8.csv", "gaps_s8.csv", "s8_draft_mode.csv", "s8_full_comparison.csv",
           "summary_s8.csv", "scored_s8.csv"],
}
for st, files in R.items():
    for f in files:
        cp(f"kaggle/out_{st}/out/{f}", f"results/{st}/{f}")
cp("kaggle/out_live3/live_results.json", "results/live_demo/live_results.json")
for f in ("select.py", "blind_bundle.py", "tally.py", "questions_en.json", "key.json", "chat_answers.json",
          "answers_claude_sonnet.json", "answers_claude_haiku.json", "blind_input.md", "blind_map.json",
          "blind_grades.json", "tally.json", "results.md"):
    cp(f"experiments/chat_compare/{f}", f"results/chat_compare/{f}")
for f in ("open_answers.json", "log.txt"):
    cp(f"kaggle/out_chat_compare/{f}", f"results/chat_compare/open_models/{f}")

# ---- notebook, slides, readme (built separately)
for src, dst in (("notebooks/Amtsbruecke_final.ipynb", "Amtsbruecke_final.ipynb"),
                 ("submission_extra/Amtsbruecke_slides.pdf", "slides/Amtsbruecke_slides.pdf"),
                 ("submission_extra/README.md", "README.md")):
    cp(src, dst)

# ---- zip
z = ROOT / "submission" / f"{NAME}.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(OUT.parent))
n = sum(1 for p in OUT.rglob("*") if p.is_file())
print(f"{n} files, zip {z.stat().st_size / 1e6:.1f} MB -> {z}")
