"""Writes amts_live_demo.ipynb: starts the Amtsbrücke app on a Kaggle T4 and prints a temporary public link.

Open the notebook in Kaggle (Edit), check Accelerator = GPU T4 and Internet = on, then Run all. A scheduled/batch
run (what `kaggle kernels push` triggers) stops at once, so it never holds a GPU for hours.
"""
import json
from pathlib import Path

MD = """# Amtsbrücke — live demo (Kaggle T4)

English question → official German page of the City of Munich → English answer with a German quote checked word for word.

**How to start it (about 20 minutes: start it at least 30 minutes before the talk):**
1. Click **Edit** (top right). In the right panel: **Accelerator → GPU T4 x2**, **Internet → On**.
2. Click **Run all**.
3. Wait: loading the models takes about 5 minutes, and the first question builds the search index (about 12 minutes).
4. The last cell prints two links: the app itself, and the project website connected to it.
   The links work while this notebook keeps running (the tab stays open); they end when the session stops.

Student project, not a service of the City of Munich."""

CELLS = [
    ("markdown", MD),
    ("code", """import os, sys, glob, re, shutil, subprocess, time
BATCH = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "") == "Batch"
print("run type:", os.environ.get("KAGGLE_KERNEL_RUN_TYPE"), "->", "nothing to do in a batch run" if BATCH else "starting the demo")"""),
    ("code", """if not BATCH:
    src = sorted(glob.glob("/kaggle/input/**/app/app.py", recursive=True))[0]
    APP = "/kaggle/working/app"
    shutil.rmtree(APP, ignore_errors=True)
    shutil.copytree(os.path.dirname(src), APP)
    reqs = [l.strip() for l in open(f"{APP}/requirements.txt") if l.strip() and not l.startswith("torch")]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio==6.33.0", *reqs], check=True)
    import torch
    print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or "NONE - switch Accelerator to GPU T4 x2")
    # the Munich-tuned encoder (retrained in stage 7) comes from that stage's output, attached as an input
    ft = sorted(glob.glob("/kaggle/input/**/ft_de_mt/TRAINED.json", recursive=True))
    if not ft:
        raise RuntimeError("attach the output of the notebook amts-s7-retrieval-c (Add input -> Notebook outputs)")
    os.makedirs(f"{APP}/models", exist_ok=True)
    os.symlink(os.path.dirname(ft[0]), f"{APP}/models/ft_de_mt")
    print("tuned encoder:", os.path.dirname(ft[0]))"""),
    ("code", """if not BATCH:
    env = {**os.environ, "APP_SHARE": "1", "APP_BACKEND": "real", "PYTHONUNBUFFERED": "1",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}   # per-model precision comes from config.json
    log = open("/kaggle/working/app.log", "w")
    proc = subprocess.Popen([sys.executable, "app.py"], cwd=APP, env=env, stdout=log, stderr=subprocess.STDOUT)
    url, t0 = None, time.time()
    while time.time() - t0 < 1500 and proc.poll() is None:
        text = open("/kaggle/working/app.log").read()
        m = re.search(r"https://[a-z0-9-]+\\.gradio\\.live", text)
        if m:
            url = m.group(0); break
        time.sleep(5)
    if not url:
        print(open("/kaggle/working/app.log").read()[-4000:])
        raise RuntimeError("the app did not start (log above)")
    print("App started; building the search index on the GPU with a first question (about 12 minutes) ...")
    from gradio_client import Client
    try:
        r = Client("http://127.0.0.1:7860", verbose=False).predict(   # local: the public tunnel may drop a long request
            question="How do I register my new address in Munich?", api_name="/answer")
        print("warm-up answer status:", (r or {}).get("status") if isinstance(r, dict) else type(r))
    except Exception as e:
        print("warm-up failed (the first visitor will wait about a minute):", repr(e)[:300])
    print("\\nAPP:     ", url)
    print("WEBSITE: ", "https://amtsbruecke.web.app/?backend=" + url)"""),
    ("code", """if not BATCH:   # keeps the session busy so the links stay up; stop this cell to end the demo
    while proc.poll() is None:
        time.sleep(600)
        print(time.strftime("%H:%M"), "demo still running:", url, flush=True)
    print(open("/kaggle/working/app.log").read()[-3000:])"""),
]

nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, (kind, src) in enumerate(CELLS):
    cell = {"cell_type": kind, "id": f"c{i}", "metadata": {}, "source": src}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)
out = Path(__file__).with_name("amts_live_demo.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out)
