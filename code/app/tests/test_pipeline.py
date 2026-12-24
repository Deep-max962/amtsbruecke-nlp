"""Tests of the demo pipeline. Run from the project folder:  python -P -m pytest app/tests -q
The end-to-end tests use the tiny CPU backend (needs index/emb_*MiniLM*.npy from build_embeddings.py --tiny)."""
import json
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import pipeline as pl  # noqa: E402

PAGE = ("Reisepass\n\nBeschreibung\nDer Reisepass kostet für Personen ab 24 Jahren 70 Euro.\n"
        "Die Bearbeitungszeit beträgt  etwa „drei bis vier“ Wochen – im Sommer länger.")


# ----------------------------------------------------------------------------- Gate 2: quote check
@pytest.mark.parametrize("quote", [
    "Der Reisepass kostet für Personen ab 24 Jahren 70 Euro.",
    "Der Reisepass kostet für Personen ab 24 Jahren 70 Euro",           # missing final full stop
    "\"Der Reisepass kostet für Personen ab 24 Jahren 70 Euro.\"",      # wrapped in quotation marks
    "Die Bearbeitungszeit beträgt etwa \"drei bis vier\" Wochen - im Sommer länger.",  # other quote marks, dash, spaces
    "...Die Bearbeitungszeit beträgt etwa",                              # leading ellipsis
])
def test_quote_accepted(quote):
    ok, _, span = pl.verify_quote(quote, PAGE)
    assert ok and span is not None


@pytest.mark.parametrize("quote,why", [
    ("Der Reisepass kostet 70 Euro.", "words left out"),
    ("Der Reisepass kostet für Personen ab 24 Jahren 60 Euro.", "a changed number"),
    ("The passport costs 70 euros.", "a translation"),
    ("der reisepass kostet für personen ab 24 jahren 70 euro.", "changed case"),
    ("70 Euro.", "too short"),
    ("", "empty"),
])
def test_quote_rejected(quote, why):
    ok, _, _ = pl.verify_quote(quote, PAGE)
    assert not ok, why


def test_span_points_at_quote():
    ok, _, (a, b) = pl.verify_quote("Der Reisepass kostet für Personen ab 24 Jahren 70 Euro.", PAGE)
    assert pl.normalize_lines(PAGE)[a:b].startswith("Der Reisepass kostet")


# ----------------------------------------------------------------------------- generator output parsing
@pytest.mark.parametrize("raw", [
    '{"answer": "It costs 70 euros.", "quote": "Der Reisepass kostet 70 Euro."}',
    '```json\n{"answer": "It costs 70 euros.", "quote": "Der Reisepass kostet 70 Euro."}\n```',
    '<think></think>\nSure! {"answer": "It costs 70 euros.", "quote": "Der Reisepass kostet 70 Euro."} Hope this helps.',
])
def test_parse_answer(raw):
    assert pl.parse_json_answer(raw) == {"answer": "It costs 70 euros.", "quote": "Der Reisepass kostet 70 Euro."}


def test_parse_not_found_and_garbage():
    assert pl.parse_json_answer('{"answer": "NOT_FOUND", "quote": ""}')["answer"] == "NOT_FOUND"
    assert pl.parse_json_answer("no json at all") == {"answer": "", "quote": ""}


# ----------------------------------------------------------------------------- language check
@pytest.mark.parametrize("text,german", [
    ("How do I register my address?", False),
    ("My car was towed away. Where can I get it back?", False),
    ("Wie melde ich meinen Wohnsitz an?", True),
    ("Was kostet ein Reisepass für Kinder?", True),
    ("Anmeldung Wohnsitz how long does it take", False),
])
def test_looks_german(text, german):
    assert pl.looks_german(text) is german


# ----------------------------------------------------------------------------- end to end (tiny backend)
@pytest.fixture(scope="module")
def tiny():
    cfg = pl.load_config()
    if not pl.emb_path(cfg, "tiny").exists():
        pytest.skip("tiny embeddings not built")
    return pl.Assistant(cfg, "tiny")


def test_answer_has_verified_quote_and_link(tiny):
    r = tiny.answer("Mein Auto wurde abgeschleppt, wo kann ich es abholen?")
    assert r["status"] in {"answered", "abstained"}
    assert len(r["trace"]["lists"]) == 2 and r["trace"]["translated"] is False   # German: no dense-EN list
    if r["status"] == "answered":
        ok, _, _ = pl.verify_quote(r["quote"], tiny.by_id[r["doc"]["doc_id"]]["text"])
        assert ok and r["doc"]["url"].startswith("https://stadt.muenchen.de/")


def test_english_question_uses_three_lists(tiny):
    r = tiny.answer("How much does a passport cost?")
    assert set(r["trace"]["lists"]) == {"tiny_en", "tiny_de", "bm25_de"}
    assert len(r["trace"]["fused"]) == 5 and r["timings"]["search"] >= 0


def test_abstains_below_threshold(tiny):
    old = tiny.cfg["tiny_tau"]
    tiny.cfg["tiny_tau"] = 1.01                      # nothing can pass
    try:
        r = tiny.answer("How much does a passport cost?")
    finally:
        tiny.cfg["tiny_tau"] = old
    assert r["status"] == "abstained" and r["gate"] == 1 and len(r["alternatives"]) == 3


def test_empty_question(tiny):
    assert tiny.answer("  ")["status"] == "empty"


def test_quote_across_line_break():
    page = "Benötigte Unterlagen\nPersonalausweis oder Reisepass\nFührerschein"
    ok, _, (a, b) = pl.verify_quote("Benötigte Unterlagen Personalausweis oder Reisepass", page)
    assert ok and "\n" in pl.normalize_lines(page)[a:b]


def test_title_only_quote_is_rejected(tiny):
    real = tiny.models
    class Stub:
        def __getattr__(self, n): return getattr(real, n)
        def generate(self, q, docs, lang): return '{"answer": "x", "quote": "%s"}' % docs[0]["title"].replace('"', "")
    old, tiny.models = tiny.models, Stub()
    old_tau = tiny.cfg["tiny_tau"]; tiny.cfg["tiny_tau"] = 0.0
    try:
        r = tiny.answer("How much does a passport cost?")
    finally:
        tiny.models, tiny.cfg["tiny_tau"] = old, old_tau
    assert r["status"] == "abstained" and r["gate"] == 2 and "title" in r["trace"]["gate2"]["reason"]


def test_german_question_has_no_english_lists(tiny):
    r = tiny.answer("Wie viel kostet ein Reisepass?")
    assert set(r["trace"]["lists"]) == {"tiny_de", "bm25_de"} and not r["trace"]["translated"]


def test_blend_orders_by_mixed_score(tiny):
    old = tiny.cfg.get("rerank_alpha")
    try:
        for alpha in (1.0, 0.0, 0.6):
            tiny.cfg["rerank_alpha"] = alpha
            S = tiny.search("How much does a passport cost?", "Wie viel kostet ein Reisepass?", False)
            mx = max(s for _, s in S["fused"])
            rrf = dict(S["fused"])
            for d, b, r in S["final"]:
                assert abs(b - (alpha * r + (1 - alpha) * rrf[d] / mx)) < 1e-9
            assert [b for _, b, _ in S["final"]] == sorted((b for _, b, _ in S["final"]), reverse=True)
            if alpha == 0.0:          # no reranker weight: the fusion order is kept
                assert [d for d, _, _ in S["final"]] == [d for d, _ in S["fused"]]
    finally:
        tiny.cfg["rerank_alpha"] = old if old is not None else 1.0


def test_quote_from_another_shown_page_counts_for_that_page(tiny):
    real = tiny.models
    seen = {}

    class Stub:
        def __getattr__(self, n): return getattr(real, n)

        def generate(self, q, docs, lang):
            seen["n"] = len(docs)
            sent = next(s.strip() for s in docs[1]["text"].split("\n")
                        if len(s.strip()) > 40 and pl.normalize(s).lower() != pl.normalize(docs[1]["title"]).lower())
            return json.dumps({"page": 1, "answer": "x", "quote": sent}, ensure_ascii=False)   # names page 1, quotes page 2
    old, tiny.models = tiny.models, Stub()
    old_tau, old_k = tiny.cfg["tiny_tau"], tiny.cfg.get("gen_pages", 1)
    tiny.cfg["tiny_tau"], tiny.cfg["gen_pages"] = 0.0, 3
    try:
        r = tiny.answer("How much does a passport cost?")
    finally:
        tiny.models, tiny.cfg["tiny_tau"], tiny.cfg["gen_pages"] = old, old_tau, old_k
    assert seen["n"] == 3 and r["status"] == "answered", r.get("trace", {}).get("gate2")
    assert r["trace"]["gate2"]["page"] == 2 and r["doc"]["title"] == r["trace"]["pages_shown"][1]


def test_page_zero_means_not_found(tiny):
    real = tiny.models

    class Stub:
        def __getattr__(self, n): return getattr(real, n)

        def generate(self, q, docs, lang): return '{"page": 0, "answer": "NOT_FOUND", "quote": ""}'
    old, tiny.models = tiny.models, Stub()
    old_tau, old_k = tiny.cfg["tiny_tau"], tiny.cfg.get("gen_pages", 1)
    tiny.cfg["tiny_tau"], tiny.cfg["gen_pages"] = 0.0, 3
    try:
        r = tiny.answer("How much does a passport cost?")
    finally:
        tiny.models, tiny.cfg["tiny_tau"], tiny.cfg["gen_pages"] = old, old_tau, old_k
    assert r["status"] == "abstained" and r["gate"] == 2


# ----------------------------------------------------------------------------- unchecked draft after gate 1
def _sentence_stub(real):
    class Stub:
        calls = 0
        def __getattr__(self, n): return getattr(real, n)
        def translate(self, text):
            Stub.calls += 1
            return real.translate(text)
        def generate(self, q, docs, lang):
            line = next(l for l in docs[0]["text"].splitlines() if len(l.strip()) > 25 and l.strip() != docs[0]["title"])
            return '{"answer": "Draft.", "quote": "%s"}' % line.strip().replace('"', "")
    return Stub()


def test_gate1_refusal_offers_a_draft(tiny):
    old = tiny.cfg["tiny_tau"]; tiny.cfg["tiny_tau"] = 1.01
    try:
        r = tiny.answer("Who clears the snow in front of my house?")
    finally:
        tiny.cfg["tiny_tau"] = old
    assert r["status"] == "abstained" and r["gate"] == 1 and r["draft_available"] and r["draft"] is False


def test_draft_keeps_gate2_and_is_marked(tiny):
    real = tiny.models
    stub = _sentence_stub(real)
    tiny.models, old = stub, tiny.cfg["tiny_tau"]
    tiny.cfg["tiny_tau"] = 1.01
    try:
        q = "Which documents do I need for an identity card?"
        r0 = tiny.answer(q)
        n = type(stub).calls
        r = tiny.answer(q, draft=True)
    finally:
        tiny.models, tiny.cfg["tiny_tau"] = real, old
    assert r0["status"] == "abstained" and r0["gate"] == 1
    assert r["status"] == "draft" and r["draft"] and r["trace"]["gate1"]["passed"] is False
    assert r["trace"]["gate2"]["passed"] and type(stub).calls == n          # search reused, not repeated
    ok, _, _ = pl.verify_quote(r["quote"], tiny.by_id[r["doc"]["doc_id"]]["text"])
    assert ok


def test_draft_still_refuses_a_quote_not_on_the_page(tiny):
    real = tiny.models
    class Stub:
        def __getattr__(self, n): return getattr(real, n)
        def generate(self, q, docs, lang): return '{"answer": "x", "quote": "Dieser Satz steht auf keiner Seite der Stadt."}'
    tiny.models, old = Stub(), tiny.cfg["tiny_tau"]
    tiny.cfg["tiny_tau"] = 1.01
    try:
        r = tiny.answer("How much does a passport cost?", draft=True)
    finally:
        tiny.models, tiny.cfg["tiny_tau"] = real, old
    assert r["status"] == "abstained" and r["gate"] == 2
