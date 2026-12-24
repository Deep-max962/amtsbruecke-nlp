"""Answer the 20 comparison questions with open chat models on a plain Kaggle CPU (no GPU).

Uses the official llama.cpp CPU build (llama-server) and 4-bit GGUF files from public
Hugging Face repos (no token). Records answer text, token counts and seconds per question,
so cost per question can be computed from measured time.
"""
import json, os, re, shutil, subprocess, sys, time, urllib.request, zipfile, glob, platform

OUT = "/kaggle/working/open_answers.json"
LOG = "/kaggle/working/log.txt"
QS = [
    "When do I get my too much paid dog tax contributions back?",
    "Does a correction on the birth certificate cost what?",
    "What is considered a medicine?",
    "How long does the probation period at the BOS last?",
    "Is a declaration of concern possible even before birth?",
    "How long does it take to register to rent rooms in schools?",
    "Can my child pick up his passport without my escort?",
    "What am I supposed to do when my car is no longer where I parked it?",
    "When can I join the apartment exchange?",
    "What documents do I need for my child if I apply for a housing allowance?",
    "What law is the temporary restaurant permit based on?",
    "Can I receive a telephone consultation in advance if my child suffers from a developmental impairment?",
    "At what age can my child go to high school?",
    "What do I have to do if a PSA doesn't print a parking ticket?",
    "On which law is the admission of grocery stores based?",
    "What are the legal bases for a funeral without a commission?",
    "What grades does my child need if he wants to switch from high school to business school?",
    "In which holiday projects is the Department looking for holiday offers/family pass supervisors:innen?",
    "Do I also need a explosives permit for the transport of explosives?",
    "What do I have to pay attention to when I buy a taxi or car rental company?",
]
SYSTEM = ("You are a helpful general-purpose chat assistant. The user lives in Munich, Germany. "
          "Answer concretely and practically (offices, fees, deadlines, documents, laws, ages), "
          "in English, in 1-4 sentences. Some questions are awkward translations from German; "
          "interpret them sensibly.")
# (label, maker, repo, filename pattern, max_tokens)
MODELS = [
    ("gpt-oss-20b", "OpenAI (open weights)", "ggml-org/gpt-oss-20b-GGUF", r"^gpt-oss-20b-MXFP4\.gguf$", 1200),
    ("Llama-3.1-8B-Instruct", "Meta", "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", r"Q4_K_M\.gguf$", 300),
    ("Gemma-2-9B-it", "Google", "bartowski/gemma-2-9b-it-GGUF", r"Q4_K_M\.gguf$", 300),
    ("Mistral-7B-Instruct-v0.3", "Mistral AI", "bartowski/Mistral-7B-Instruct-v0.3-GGUF", r"Q4_K_M\.gguf$", 300),
    ("Qwen2.5-7B-Instruct", "Alibaba", "bartowski/Qwen2.5-7B-Instruct-GGUF", r"Q4_K_M\.gguf$", 300),
    ("Phi-4-mini-instruct", "Microsoft", "bartowski/microsoft_Phi-4-mini-instruct-GGUF", r"Q4_K_M\.gguf$", 300),
]


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")


def get_json(url, data=None, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json", "User-Agent": "kaggle-notebook"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def setup_llama():
    # pinned build that ships a plain CPU x64 Linux archive (the "latest" release can be a tag-only release)
    rel = get_json("https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13265")
    assets = [a for a in rel["assets"] if re.search(r"^llama-b\d+-bin-ubuntu-x64\.(zip|tar\.gz)$", a["name"])]
    a = assets[0]
    log("llama.cpp release", rel["tag_name"], a["name"])
    path = "/tmp/" + a["name"]
    urllib.request.urlretrieve(a["browser_download_url"], path)
    os.makedirs("/tmp/llama", exist_ok=True)
    if path.endswith(".zip"):
        zipfile.ZipFile(path).extractall("/tmp/llama")
    else:
        subprocess.run(["tar", "xzf", path, "-C", "/tmp/llama"], check=True)
    srv = [p for p in glob.glob("/tmp/llama/**/llama-server", recursive=True)][0]
    os.chmod(srv, 0o755)
    for p in glob.glob(os.path.dirname(srv) + "/*"):
        os.chmod(p, 0o755)
    return srv, rel["tag_name"]


def find_file(repo, pat):
    info = get_json(f"https://huggingface.co/api/models/{repo}")
    files = [s["rfilename"] for s in info["siblings"] if re.search(pat, s["rfilename"])]
    return sorted(files, key=len)[0]


def main():
    open(LOG, "w").close()
    cpu = subprocess.run("lscpu | grep 'Model name'; nproc; free -g | head -2", shell=True,
                         capture_output=True, text=True).stdout
    log(cpu)
    srv, tag = setup_llama()
    results = {"llama_cpp": tag, "cpu": cpu, "system_prompt": SYSTEM, "models": []}
    threads = str(os.cpu_count() or 4)
    for label, maker, repo, pat, max_tok in MODELS:
        t_model = time.time()
        try:
            fname = find_file(repo, pat)
            url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
            local = "/tmp/model.gguf"
            t0 = time.time()
            urllib.request.urlretrieve(url, local)
            size_gb = os.path.getsize(local) / 1e9
            log(label, fname, f"{size_gb:.1f} GB downloaded in {time.time()-t0:.0f}s")
            env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(srv))
            proc = subprocess.Popen([srv, "-m", local, "-c", "4096", "-t", threads, "--jinja",
                                     "--port", "8080", "--host", "127.0.0.1"],
                                    env=env, stdout=open(f"/kaggle/working/server_{label}.log", "w"),
                                    stderr=subprocess.STDOUT)
            t0 = time.time()
            while True:
                try:
                    if get_json("http://127.0.0.1:8080/health", timeout=5).get("status") == "ok":
                        break
                except Exception:
                    pass
                if proc.poll() is not None or time.time() - t0 > 600:
                    raise RuntimeError("server did not start")
                time.sleep(3)
            load_s = time.time() - t0
            answers = []
            for i, q in enumerate(QS, 1):
                body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                        "temperature": 0, "max_tokens": max_tok}
                if label.startswith("gpt-oss"):
                    body["chat_template_kwargs"] = {"reasoning_effort": "low"}
                t0 = time.time()
                r = get_json("http://127.0.0.1:8080/v1/chat/completions", body, timeout=1800)
                sec = time.time() - t0
                msg = r["choices"][0]["message"]
                ans = (msg.get("content") or "").strip()
                ans = re.sub(r"<think>.*?</think>", "", ans, flags=re.S).strip()
                answers.append({"n": i, "answer": ans, "seconds": round(sec, 2),
                                "prompt_tokens": r.get("usage", {}).get("prompt_tokens"),
                                "completion_tokens": r.get("usage", {}).get("completion_tokens"),
                                "finish": r["choices"][0].get("finish_reason")})
                log(f"  {label} q{i} {sec:.1f}s tok={answers[-1]['completion_tokens']}")
                if time.time() - t_model > 3600:
                    log("  model time budget hit, stopping this model")
                    break
            proc.terminate()
            proc.wait(30)
            results["models"].append({"label": label, "maker": maker, "repo": repo, "file": fname,
                                      "size_gb": round(size_gb, 2), "load_seconds": round(load_s, 1),
                                      "answers": answers})
        except Exception as e:
            log("FAILED", label, repr(e))
            results["models"].append({"label": label, "maker": maker, "repo": repo, "error": repr(e)})
        finally:
            if os.path.exists("/tmp/model.gguf"):
                os.remove("/tmp/model.gguf")
            json.dump(results, open(OUT, "w"), ensure_ascii=False, indent=1)
    log("all done")


if __name__ == "__main__":
    main()
