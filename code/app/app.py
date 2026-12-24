"""Amtsbrücke — demo web app of the NLP final project (SRH University Munich, Dec 2026).

Runs on a Hugging Face ZeroGPU Space (free GPU time per visitor) or in Colab (share link). Locally, without a GPU:
    APP_BACKEND=tiny python app/app.py        # small stand-in models, only to test the interface
"""
from __future__ import annotations

import html
import os
import sys
from pathlib import Path

try:                                       # Hugging Face ZeroGPU: `spaces` must be imported before torch touches CUDA
    import spaces
except ImportError:                        # Colab or local
    spaces = None

import gradio as gr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pipeline as pl  # noqa: E402
BACKEND = os.environ.get("APP_BACKEND", "real")
CFG = pl.load_config()
if os.environ.get("APP_TAU"):              # override the abstention threshold (tests, threshold demos)
    CFG["tau"] = CFG["tiny_tau"] = float(os.environ["APP_TAU"])

ASSISTANT = pl.Assistant(CFG, BACKEND)     # models are created at import time, as ZeroGPU requires


def gpu_seconds(question: str = "") -> int:
    """GPU time to reserve: more on the first call after a start, which also encodes the 1,714 documents."""
    return 100 if ASSISTANT.emb is None else 35


if spaces is not None:                     # ZeroGPU: the GPU exists only inside decorated calls
    gpu = spaces.GPU(duration=gpu_seconds)
else:                                      # Colab or local: plain function
    def gpu(f):
        return f


@gpu
def run_pipeline(question: str, draft: bool = False) -> dict:
    ASSISTANT.ensure_index()
    return ASSISTANT.answer(question, draft=draft)


E = html.escape
N_DOCS = len(ASSISTANT.docs)
N_PAGES = sum(d["kind"] == "page" for d in ASSISTANT.docs)
ENCODER_NAMES = {"qwen3e": "Qwen3 encoder", "ft": "Qwen3 encoder tuned on Munich questions", "bgem3": "BGE-M3 encoder",
                 "dense": "Meaning", "tiny": "Small test encoder"}


def list_name(key: str) -> str:
    if key == "bm25_de":
        return "Keywords, German translation"
    enc, lang = key.rsplit("_", 1)
    return f'{ENCODER_NAMES.get(enc, enc)}, {"English question" if lang == "en" else "German translation"}'


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


# ============================================================================ rendering
def fmt_date(iso):
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    try:
        y, m, d = iso.split("-")
        return f"{int(d)} {months[int(m) - 1]} {y}"
    except ValueError:
        return iso


def render_answer(r: dict) -> str:
    if r["status"] == "empty":
        return '<div class="ab-empty">Type a question about a city service, or pick one of the examples.</div>'
    if r["status"] == "abstained":
        alts = "".join(
            f'<li><a href="{E(a["url"])}" target="_blank" rel="noopener">{E(a["title"])}</a>'
            f'<span class="ab-rel">relevance {a["relevance"]:.2f}</span></li>' for a in r["alternatives"])
        return f"""
<div class="ab-abstain" role="status">
  <p class="ab-status ab-status-no">No reliable answer</p>
  <p class="ab-reason">{E(r["reason"])} Rather than guess, it shows the closest official pages. On whole-site
  test questions the right page was among these three for 7 in 10 questions.</p>
  <p class="ab-alts-head">Closest official pages:</p>
  <ul class="ab-alts">{alts}</ul>
</div>"""
    d = r["doc"]
    forms = ""
    if d.get("forms"):
        items = "".join(f'<li><a href="{E(f["url"])}" target="_blank" rel="noopener">{E(f["name"])}</a></li>'
                        for f in d["forms"])
        forms = (f'<details class="ab-forms"><summary>Official forms for this service ({len(d["forms"])})</summary>'
                 f'<ul>{items}</ul></details>')
    kind = "official form (PDF)" if d["kind"] == "form" else "official page"
    draft = r["status"] == "draft"
    status = (f'<p class="ab-status ab-status-draft">Unchecked draft from one {kind}. It may not be the right page '
              f'for your question: check its title and open it.</p>' if draft else
              f'<p class="ab-status ab-status-ok">Answered from one {kind}</p>')
    stamp = ("Quote found word for word<br>on this page" if draft else "Found word for word<br>on the official page")
    return f"""
<div class="ab-bridge{' ab-is-draft' if draft else ''}">
  <section class="ab-side ab-en" aria-label="{'Unchecked draft' if draft else 'Answer'} in English">
    {status}
    <p class="ab-answer">{E(r["answer"])}</p>
    <a class="ab-open" href="{E(d["url"])}" target="_blank" rel="noopener">Open the {kind}</a>
    <p class="ab-meta">{E(d["title"])}<br>stadt.muenchen.de, page as of {fmt_date(d.get("fetched", ""))}</p>
    {forms}
  </section>
  <section class="ab-side ab-de" aria-label="German evidence">
    <figure class="ab-slip">
      <figcaption>{E(d["title"])}</figcaption>
      <blockquote lang="de">{"…" if r["excerpt_cut"][0] else ""}{E(r["context_before"])}<mark>{E(r["quote"])}</mark>{E(r["context_after"])}{"…" if r["excerpt_cut"][1] else ""}</blockquote>
      <div class="ab-stamp" aria-label="quote verified">{stamp}</div>
    </figure>
  </section>
</div>"""


def _mini_list(rows, score_key, top=3):
    return "".join(f'<li><span class="ab-n">{i}</span><span class="ab-t" title="{E(x["title"])}">{E(x["title"])}</span>'
                   f'<span class="ab-s">{x[score_key]:.3f}</span></li>' for i, x in enumerate(rows[:top], start=1))


def render_trace(r: dict) -> str:
    if r.get("status") == "empty" or "trace" not in r:
        return ""
    t, T = r["trace"], r["timings"]
    g1 = t["gate1"]
    steps = []
    if t["translated"] and t.get("translator"):
        steps.append(("Translate the question", f'English to German with OPUS-MT: <q lang="de">{E(t["query_de"])}</q>',
                      T.get("translate")))
    elif t["translated"]:
        steps.append(("Translate the question", "Test mode has no translation model: the German searches use the "
                      "English question.", T.get("translate")))
    else:
        steps.append(("Language", "The question is in German, so no translation is needed.", T.get("translate")))
    cols = "".join(f'<div class="ab-col"><p class="ab-col-h">{E(list_name(k))}</p><ol>{_mini_list(v, "score")}</ol></div>'
                   for k, v in t["lists"].items())
    steps.append((f"Search {t['n_docs']:,} official documents in {plural(len(t['lists']), 'way')}",
                  f'<div class="ab-cols">{cols}</div>', T.get("search")))
    steps.append(("Combine the lists", f"Reciprocal rank fusion (c = {t.get('rrf_c', 60)}) keeps the "
                  f"{t.get('rerank_depth', 20)} documents ranked high by several searches."
                  f'<ol class="ab-inline">{_mini_list(t["fused"], "rrf")}</ol>', None))
    bars = "".join(
        f'<li><span class="ab-t">{E(x["title"])}</span><span class="ab-bar"><i style="width:{max(2, x["relevance"] * 100):.0f}%"></i>'
        f'<b style="left:{g1["tau"] * 100:.0f}%"></b></span><span class="ab-s">{x["relevance"]:.2f}</span></li>'
        for x in t["reranked"][:5])
    verdict = ("passed" if g1["passed"] else "not passed: the visitor asked for an unchecked draft" if t.get("draft")
               else "not passed: the assistant shows the closest pages instead of an answer")
    mix = t.get("rerank_alpha", 1.0)
    order = ("" if mix >= 1 else f" The final order mixes its score ({mix:.0%}) with the fusion score ({1 - mix:.0%}).")
    steps.append(("Check relevance", f'A reranker reads question and document together.{order} Score of the best page '
                  f'{g1["score"]:.2f} against the threshold {g1["tau"]:.2f}: {verdict}.<ul class="ab-bars">{bars}</ul>'
                  f'<p class="ab-note">Threshold {E(g1["tau_note"])}.</p>', T.get("rerank")))
    if "gate2" in t or r["status"] in ("answered", "draft"):
        gen = t["models"].get("generator", "The test stand-in")
        shown = t.get("pages_shown", [])
        reads = ("only the best page" if len(shown) <= 1 else
                 f"the best {len(shown)} pages, says which one it used,")
        steps.append(("Write the answer", f"{E(gen)} reads {reads} and returns an answer plus one German "
                      "sentence copied from it.", T.get("generate")))
        g2 = t.get("gate2", {})
        where = f" (page {g2['page']} of {len(shown)})" if g2.get("passed") and len(shown) > 1 else ""
        steps.append(("Check the quote", f'Is the sentence on the page, word for word? '
                      f'{"Yes" if g2.get("passed") else "No"}{where}: {E(g2.get("reason", ""))}.', T.get("verify")))
    lis = "".join(f'<li><p class="ab-step-h">{E(h)}<span class="ab-time">{"" if s is None else f"{s:.2f} s"}</span></p>'
                  f'<div class="ab-step-b">{b}</div></li>' for h, b, s in steps)
    total = sum(v for v in T.values() if v)
    return f'<ol class="ab-steps">{lis}</ol><p class="ab-note">Total {total:.1f} s on this machine.</p>'


def respond(question):
    q = (question or "").strip()
    hide = gr.update(visible=False)
    if not q:
        r = {"status": "empty"}
        yield render_answer(r), "", hide
        return
    yield (f'<div class="ab-working" role="status">Searching {N_DOCS:,} official documents for '
           f'<q>{E(q[:120])}</q></div>', "", hide)
    r = run_pipeline(q)
    yield render_answer(r), render_trace(r), gr.update(visible=bool(r.get("draft_available")))


def respond_draft(question):
    q = (question or "").strip()
    hide = gr.update(visible=False)
    if not q:
        yield render_answer({"status": "empty"}), "", hide
        return
    yield (f'<div class="ab-working" role="status">Writing an unchecked draft from the best page for '
           f'<q>{E(q[:120])}</q></div>', "", hide)
    r = run_pipeline(q, draft=True)
    yield render_answer(r), render_trace(r), hide


# ============================================================================ page
EXAMPLES = [   # most useful for someone new in Munich first; all six tried on the real models on 13 Dec 2026
    "How do I register my new address in Munich?",
    "I lost my residence permit card. What do I do?",
    "Can I get housing benefit for my rented flat?",
    "My car was towed away. Where can I get it back?",
    "Who clears the snow on the pavement in front of my house?",
    "Which beer garden has the cheapest beer?",
]
TEST_BANNER = ('<p class="ab-test">Test mode: small stand-in models on a CPU. Search is real, answers are '
               'placeholders.</p>') if BACKEND == "tiny" else ""
HEADER = f"""
<header class="ab-head">
  <div>
    <h1>Amtsbrücke</h1>
    <p class="ab-lede">Ask about Munich city services in English. Every answer comes from one of the city's
    {N_PAGES:,} official German service pages, together with the exact German sentence it relies on.
    When it cannot confirm that a page is the right one, it shows the closest official pages instead of guessing,
    and you can ask for an unchecked draft.</p>
  </div>
  <p class="ab-disclaimer">Student project, SRH University Munich.<br>Not a service of the City of Munich.
  Always check the official page.</p>
</header>{TEST_BANNER}"""
ABOUT = (HERE / "about.md").read_text(encoding="utf-8")
ARCH = (HERE / "assets" / "architecture.svg").read_text(encoding="utf-8")

with gr.Blocks(title="Amtsbrücke · English questions, official German answers", fill_width=False) as demo:
    gr.HTML(HEADER)
    with gr.Tab("Ask"):
        with gr.Row(elem_classes="ab-ask"):
            box = gr.Textbox(show_label=False, placeholder="For example: How do I register my new address?",
                             max_lines=2, scale=8, autofocus=True, elem_id="ab-q")
            ask = gr.Button("Ask", variant="primary", scale=1, min_width=110, elem_id="ab-ask-btn")
        with gr.Row(elem_classes="ab-examples"):
            ex_buttons = [gr.Button(e, size="sm", elem_classes="ab-ex") for e in EXAMPLES]
        out = gr.HTML(render_answer({"status": "empty"}), elem_id="ab-out")
        draft_btn = gr.Button("Show an unchecked draft from the best page", visible=False, size="sm",
                              elem_id="ab-draft-btn")
        with gr.Accordion("How this answer was found", open=False, elem_id="ab-trace-acc"):
            trace = gr.HTML("")
    with gr.Tab("How it works"):
        gr.HTML(f'<div class="ab-arch">{ARCH}</div>')
        gr.Markdown(ABOUT, elem_classes="ab-about")

    def answer(question: str, draft: bool = False) -> dict:
        """JSON endpoint for the website (Firebase): the full result, rendered by the site itself."""
        q = (question or "").strip()
        return run_pipeline(q, draft=bool(draft)) if q else {"status": "empty"}

    gr.api(answer, api_name="answer")

    outs = [out, trace, draft_btn]
    ask.click(respond, box, outs)
    box.submit(respond, box, outs)
    draft_btn.click(respond_draft, box, outs)
    for b, e in zip(ex_buttons, EXAMPLES):
        b.click(lambda e=e: e, None, box).then(respond, box, outs)
    if os.environ.get("APP_PREFILL"):        # screenshots: answer one question on page load
        demo.load(lambda: os.environ["APP_PREFILL"], None, box).then(respond, box, outs)

THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(c50="#eef1fb", c100="#dbe1f6", c200="#b7c3ec", c300="#8ea0df", c400="#5f78cf",
                                c500="#2743a6", c600="#223a91", c700="#1c307a", c800="#172763", c900="#111d4b",
                                c950="#0b1433"),
    font=[gr.themes.GoogleFont("Atkinson Hyperlegible"), "system-ui", "sans-serif"],
)
HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:ital,wght@0,400;0,700;1,400'
        '&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap" rel="stylesheet">')

# The design is a light "paper" page: keep it light even when the visitor's system asks for dark mode.
FORCE_LIGHT = """() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') { url.searchParams.set('__theme', 'light'); window.location.replace(url.href); }
}"""

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        theme=THEME, css_paths=[HERE / "assets" / "style.css"], head=HEAD, js=FORCE_LIGHT,
        share=os.environ.get("APP_SHARE") == "1", server_port=int(os.environ.get("PORT", 7860)))
