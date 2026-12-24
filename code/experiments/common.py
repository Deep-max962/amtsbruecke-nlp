"""Shared helpers for the experiment stages (run on Kaggle; no computation on the laptop).

Layout on Kaggle:
    /kaggle/input/<dataset>/nlp_munich_data/   the team package (read-only)
    /kaggle/input/<dataset>/experiments/       this code
    /kaggle/working/pkg/                       writable copy of the package (new query sets are added here)
    /kaggle/working/out/                       everything a stage produces (downloaded afterwards)
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
WORK = Path("/kaggle/working") if ON_KAGGLE else Path(__file__).resolve().parent / "_work"
OUT = WORK / "out"
PKG = WORK / "pkg"


def find_input(name: str) -> Path:
    """Locate a folder of the attached dataset (Kaggle mounts datasets under /kaggle/input/<slug>/)."""
    roots = [Path("/kaggle/input")] if ON_KAGGLE else [Path(__file__).resolve().parents[1] / "shared"]
    for root in roots:          # Kaggle (2026): /kaggle/input/datasets/<owner>/<slug>/<name>, kernels similar
        for depth in range(0, 6):
            for p in sorted(root.glob("/".join(["*"] * depth + [name]))):
                if p.is_dir():
                    return p
    raise FileNotFoundError(name)


def find_output(marker: str) -> Path:
    """Output folder of an earlier stage, identified by a file only that stage writes (e.g. summary_s1.csv).
    Several earlier stages can be attached at once and all name their folder "out"; the marker tells them apart."""
    root = Path("/kaggle/input") if ON_KAGGLE else WORK
    hits = sorted(root.rglob(marker))
    if not hits:
        raise FileNotFoundError(f"no attached stage output contains {marker}")
    return hits[0].parent


def setup(stage: str):
    """Copy the package to a writable place, import nlp_eval, open the log. Returns the nlp_eval module."""
    OUT.mkdir(parents=True, exist_ok=True)
    if not PKG.exists():
        shutil.copytree(find_input("nlp_munich_data"), PKG)
    sys.path.insert(0, str(PKG))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import nlp_eval as ev  # noqa: E402
    log(f"=== stage {stage} start · nlp_eval {ev.__version__} · python {platform.python_version()}")
    env = {"stage": stage, "python": platform.python_version(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import torch
        env.update(torch=torch.__version__, cuda=torch.cuda.is_available(),
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        import transformers, sentence_transformers
        env.update(transformers=transformers.__version__, sentence_transformers=sentence_transformers.__version__)
    except Exception as e:  # noqa: BLE001
        env["import_error"] = repr(e)
    (OUT / f"env_{stage}.json").write_text(json.dumps(env, indent=1))
    log(f"env: {env}")
    return ev


def log(msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


class Timer:
    def __init__(self, what):
        self.what = what

    def __enter__(self):
        self.t = time.time()
        log(f"> {self.what}")
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t
        log(f"< {self.what}: {self.s:.1f} s")
