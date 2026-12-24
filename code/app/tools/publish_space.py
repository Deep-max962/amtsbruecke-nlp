"""Publish the app folder as a public Hugging Face ZeroGPU Space (uses the token saved by `huggingface_hub.login()`).

    HF_SPACE_REPO=<your-hf-user>/amtsbruecke python -P tools/publish_space.py   # create or update that Space
"""
import os
from pathlib import Path

from huggingface_hub import HfApi

REPO = os.environ["HF_SPACE_REPO"]  # the Hugging Face Space to publish to, e.g. "<user>/amtsbruecke"
HERE = Path(__file__).resolve().parents[1]

api = HfApi()
me = api.whoami()
print("account:", me.get("name"), "| email verified:", me.get("emailVerified"), "| PRO:", me.get("isPro"))
api.create_repo(REPO, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", private=False, exist_ok=True)
info = api.upload_folder(
    repo_id=REPO, repo_type="space", folder_path=str(HERE),
    allow_patterns=["app.py", "pipeline.py", "nlp_eval.py", "config.json", "about.md", "README.md",
                    "requirements.txt", "assets/*", "index/docs.jsonl"],
    commit_message="Amtsbrücke demo: models on ZeroGPU, index built on the first call")
print("uploaded:", info)
rt = api.get_space_runtime(REPO)
print("hardware requested:", rt.requested_hardware, "| stage:", rt.stage)
