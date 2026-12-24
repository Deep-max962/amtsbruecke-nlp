"""Build a blinded grading bundle: per question, the City answer + page excerpt and all system
answers shuffled under letters. The letter->system map is written to a separate file the grader never sees."""
import json
import random
from pathlib import Path

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
key = json.load(open(D / "key.json", encoding="utf8"))

systems = {
    "Claude Opus 5.5 (no sources)": {a["n"]: a["answer"] for a in json.load(open(D / "chat_answers.json", encoding="utf8"))},
    "Claude Sonnet 5.5 (no sources)": {a["n"]: a["answer"] for a in json.load(open(D / "answers_claude_sonnet.json", encoding="utf8"))},
    "Claude Haiku 5.5 (no sources)": {a["n"]: a["answer"] for a in json.load(open(D / "answers_claude_haiku.json", encoding="utf8"))},
    "Amtsbrücke draft (round 2)": {k["n"]: k["app"]["draft_answer"] for k in key},
}
open_path = ROOT / "kaggle/out_chat_compare/open_answers.json"
if open_path.exists():
    for m in json.load(open(open_path, encoding="utf8"))["models"]:
        if m.get("answers") and len(m["answers"]) == 20:
            systems[f"{m['label']} ({m['maker']}, no sources)"] = {a["n"]: a["answer"] for a in m["answers"]}

rng = random.Random(2026)
letters = "ABCDEFGHIJKLMNOP"
mapping, parts = {}, []
for k in key:
    n = k["n"]
    names = list(systems)
    rng.shuffle(names)
    mapping[n] = {letters[i]: name for i, name in enumerate(names)}
    t = k["page_text"]
    excerpt = t if len(t) <= 3500 else t[:3500] + " [...]"
    block = [f"## Question {n}", f"Question (English, as asked): {k['question_en']}",
             f"Original German question: {k['question_de']}",
             f"Official page: {k['page_title']}",
             f"CITY-MARKED ANSWER (German, ground truth): {k['city_answer_de']}",
             f"Official page text (excerpt, German): {excerpt}", "", "Answers to grade:"]
    for i, name in enumerate(names):
        block.append(f"[{letters[i]}] {systems[name][n].strip() or '(empty answer)'}")
    parts.append("\n".join(block))

(D / "blind_input.md").write_text("\n\n".join(parts), encoding="utf8")
json.dump(mapping, open(D / "blind_map.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(len(systems), "systems:", list(systems))
