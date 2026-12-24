"""Un-blind the grades, tally per system, and compute cost per question.
Writes tally.json and prints a markdown table."""
import json
from collections import Counter, defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
grades = json.load(open(D / "blind_grades.json", encoding="utf8"))
bmap = json.load(open(D / "blind_map.json", encoding="utf8"))
key = json.load(open(D / "key.json", encoding="utf8"))
assert len(grades) == 200, len(grades)

per = defaultdict(Counter)
cw = Counter()
rows = defaultdict(dict)
for g in grades:
    name = bmap[str(g["n"])][g["letter"]]
    per[name][g["grade"]] += 1
    cw[name] += bool(g["confident_wrong"])
    rows[name][g["n"]] = (g["grade"], g["confident_wrong"], g["note"])

# ---- tokens per question ----
tok = {}
SYS_IN_EST = 90  # input tokens estimate for Claude (system prompt + question), from measured open-model prompts (77-146)
for f, name in [("chat_answers.json", "Claude Opus 5.5 (no sources)"),
                ("answers_claude_sonnet.json", "Claude Sonnet 5.5 (no sources)"),
                ("answers_claude_haiku.json", "Claude Haiku 5.5 (no sources)")]:
    a = json.load(open(D / f, encoding="utf8"))
    tok[name] = dict(inp=SYS_IN_EST, out=sum(len(x["answer"]) for x in a) / len(a) / 4, measured=False)
om = json.load(open(ROOT / "kaggle/out_chat_compare/open_answers.json", encoding="utf8"))["models"]
secs = {}
for m in om:
    name = f"{m['label']} ({m['maker']}, no sources)"
    A = m["answers"]
    tok[name] = dict(inp=sum(x["prompt_tokens"] for x in A) / 20, out=sum(x["completion_tokens"] for x in A) / 20, measured=True)
    secs[name] = sum(x["seconds"] for x in A) / 20

# ---- prices, USD per 1M tokens (in, out) ----
API = {  # official pages
    "Claude Opus 5.5 (no sources)": (4, 20),
    "Claude Sonnet 5.5 (no sources)": (2, 10),
    "Claude Haiku 5.5 (no sources)": (0.10, 0.50),
}
HOSTED_OPEN = {  # third-party host prices from aggregator listings (not official pages)
    "gpt-oss-20b (OpenAI (open weights), no sources)": (0.03, 0.14),
    "Llama-3.1-8B-Instruct (Meta, no sources)": (0.02, 0.05),
}
CPU_EUR_H = 0.518 / 2  # 4 vCPU high-memory VM, half of the n2-highmem-8 price seen in our GCP project
cost = {}
for name, t in tok.items():
    c = {}
    if name in API:
        pi, po = API[name]
        c["api_usd"] = (t["inp"] * pi + t["out"] * po) / 1e6
    if name in HOSTED_OPEN:
        pi, po = HOSTED_OPEN[name]
        c["hosted_usd"] = (t["inp"] * pi + t["out"] * po) / 1e6
    if name in secs:
        c["cpu_eur"] = secs[name] * CPU_EUR_H / 3600
        c["cpu_seconds"] = secs[name]
    cost[name] = c

# ChatGPT-equivalent via API (chat-latest $5/$30), using Opus answer length as the stand-in length
op = tok["Claude Opus 5.5 (no sources)"]
chatgpt_api = (op["inp"] * 5 + op["out"] * 30) / 1e6

# ---- our system ----
GPU_VM_USD_H = 0.80  # T4 $0.35/h (official page) + ~8 vCPU/30 GB host (estimate)
SEC_Q = 10
ours = dict(
    busy_usd=GPU_VM_USD_H * SEC_Q / 3600,
    always_on_month=GPU_VM_USD_H * 730,
    office_month=GPU_VM_USD_H * 5 * 10 * 4.345,
    cloudrun_l4_busy_usd=0.0001867 * SEC_Q,
    api_draft_haiku_usd=(1500 * 0.10 + 150 * 0.50) / 1e6,
)
for qpd in (100, 1000):
    qm = qpd * 30
    ours[f"always_on_per_q_{qpd}"] = ours["always_on_month"] / qm
    ours[f"office_per_q_{qpd}"] = ours["office_month"] / qm

order = sorted(per, key=lambda n: (-per[n]["correct"] - 0.5 * per[n]["partial"], cw[n]))
out = dict(per={n: dict(per[n]) for n in per}, confident_wrong=dict(cw), tokens=tok, cost=cost,
           chatgpt_api_usd=chatgpt_api, ours=ours, rows={n: rows[n] for n in rows}, order=order)
json.dump(out, open(D / "tally.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)

print("| System | Correct | Partial | Wrong | No fact | Confident wrong | tokens in/out | cost/question |")
print("|---|---|---|---|---|---|---|---|")
for n in order:
    p, t, c = per[n], tok.get(n), cost.get(n, {})
    tt = f"{t['inp']:.0f}/{t['out']:.0f}{'' if t['measured'] else ' (est.)'}" if t else "-"
    cs = []
    if "api_usd" in c: cs.append(f"API ${c['api_usd']:.5f}")
    if "hosted_usd" in c: cs.append(f"hosted ${c['hosted_usd']:.6f}")
    if "cpu_eur" in c: cs.append(f"own CPU €{c['cpu_eur']:.4f} ({c['cpu_seconds']:.0f}s)")
    print(f"| {n} | {p['correct']} | {p['partial']} | {p['wrong']} | {p['no_fact']} | {cw[n]} | {tt} | {'; '.join(cs) or '-'} |")
print("\nChatGPT model via API (chat-latest), same length as Opus:", f"${chatgpt_api:.5f}")
print("Ours:", json.dumps({k: round(v, 5) for k, v in ours.items()}, indent=1))
