# General chatbot vs Amtsbrücke on 20 City test questions (13 Dec 2026)

**Setup.** 20 questions drawn at random (seed 17, one per service) from the City of Munich test set
that have a City-marked answer span (`select.py`). The English text is the same machine translation
our system received.

- **General chatbot:** a large general chat model (Claude, run as a separate agent), answering from
  its own knowledge only. It had no web search and no files. It is **not ChatGPT**, and a chatbot
  with web search could score differently. Its answers are in `chat_answers.json`.
- **Amtsbrücke:** the round-2 output for the same questions, taken from `kaggle/out_s8/out/scored_s8.csv`
  (condition `top`).

**Grading.** Each answer was graded against the City-marked answer span. Where needed, the full
official page was checked as well. Grades:

- **correct:** gives the key fact;
- **partial:** gives part of it or the right yes/no for a wrong reason;
- **wrong:** contradicts the City or misses the point.

The grader was one person, not blind. Treat the result as an indication, not a measurement.

| n | Question (short) | City says | Chatbot | Amtsbrücke draft | Right page in our 3 links | Verified quote answers |
|---|---|---|---|---|---|---|
| 1 | Dog tax refund when | notice; up to 3 months | wrong (4–6 weeks) | correct | yes | yes |
| 2 | Birth-register correction cost | 10–220 € if intentional/grossly negligent | wrong (20–60 €) | correct | yes | yes |
| 3 | "Medicine" (= Heilkunde, bad translation) | definition of Heilkunde | wrong | wrong | no | no |
| 4 | BOS probation period | until 15 Dec | wrong (mid-Feb) | wrong ("two years", from the driving-licence page) | yes | no (wrong page sentence) |
| 5 | Custody declaration before birth | yes, before and after | correct | correct | yes | yes |
| 6 | Renting school rooms: lead time | at least 8 weeks | wrong (4–6 weeks) | correct | yes | yes |
| 7 | Child picks up passport alone | minors only with a guardian | wrong ("from 16 yes") | partial (right "no", wrong reason) | no | no |
| 8 | Car not where I parked it | contact the police first | correct | correct | yes | yes |
| 9 | Joining the flat exchange | valid lease, GWG/Gewofag, free-financed flat | wrong (says subsidised flats) | partial | yes | yes |
| 10 | Child documents for housing allowance | proof of child benefit | correct | wrong | yes | no |
| 11 | Temporary restaurant permit law | § 12 GastG | correct | partial (GastG, quote § 2) | yes | no |
| 12 | Phone consultation for impaired child | yes, on request | partial (other services) | partial (invented hours) | no | no |
| 13 | Age for Gymnasium | after grade 4 | correct | partial | no | no |
| 14 | Parking machine prints no ticket | other machine or parking disc | correct | partial | yes | no |
| 15 | Law for food-business approval | Reg. (EC) 853/2004 | wrong (852/2004, trade law) | correct | yes | yes |
| 16 | Legal basis, funeral by the city | Art. 14/15 BestG, § 15 BestV | correct | correct | yes | yes |
| 17 | Gymnasium → business school grades | "ausreichend" in German, maths, English | partial | wrong | yes | no |
| 18 | Holiday projects needing supervisors | camps, day trips, circus | partial | correct | yes | yes |
| 19 | Explosives permit for transport | yes | correct | correct | yes | yes |
| 20 | Buying a taxi company | start operating within the permit's deadline | partial | partial | yes | no |

**Totals (20 questions)**

| | Correct | Partial | Wrong |
|---|---|---|---|
| General chatbot (no sources) | 8 | 4 | 8 |
| Amtsbrücke draft | 9 | 7 | 4 |

- **Right official page among our three links:** 16 of 20.
- **Word-for-word official sentence that answers the question:** 10 of 20.

**Reading.** The chatbot is fluent and often adds useful context. But in 8 of 20 cases it gave a
confident wrong fact with no source to check:

- a deadline of 4–6 weeks instead of 8;
- a passport rule saying 16-year-olds may collect alone;
- the wrong EU regulation;
- a fee range of 20–60 € instead of 10–220 €.

**Limits.**

- Twenty questions is small.
- The comparison model was not ChatGPT and had no web search.
- The grader was not blind.
- The word-for-word check proves a sentence is on an official page, not that it answers the question
  (question 4).

---

# Round B (2026-12-14): ten systems, blind grading, cost per question

**Setup.** Same 20 questions. Systems: Claude Opus 5.5 / Sonnet 5.5 / Haiku 5.5 (no tools, closed-book), six open models run free on a Kaggle CPU kernel (`kaggle/chat_compare/`, llama.cpp b13265, Q4_K_M / MXFP4, temperature 0, outputs in `kaggle/out_chat_compare/`), and the Amtsbrücke round-2 draft. All answers shuffled under letters per question (`blind_bundle.py`, seed 2026; map in `blind_map.json`). One independent Claude grader saw only the letters, the City-marked answer and the page text, and wrote `blind_grades.json` (correct / partial / wrong / no_fact, plus confident_wrong). `tally.py` un-blinds and computes costs (`tally.json`).

**Results and costs** (output of `tally.py`):

| System | Correct | Partial | Wrong | No fact | Confident wrong | tokens in/out | cost/question |
|---|---|---|---|---|---|---|---|
| Amtsbrücke draft (round 2) | 13 | 4 | 3 | 0 | 3 | - | - |
| Claude Opus 5.5 (no sources) | 7 | 6 | 7 | 0 | 7 | 90/122 (est.) | API $0.00279 |
| Claude Sonnet 5.5 (no sources) | 4 | 11 | 5 | 0 | 5 | 90/97 (est.) | API $0.00115 |
| Claude Haiku 5.5 (no sources) | 4 | 4 | 12 | 0 | 10 | 90/99 (est.) | API $0.00006 |
| Mistral-7B-Instruct-v0.3 (Mistral AI, no sources) | 1 | 5 | 13 | 1 | 11 | 85/98 | own CPU €0.0022 (30s) |
| Llama-3.1-8B-Instruct (Meta, no sources) | 1 | 3 | 14 | 2 | 12 | 108/86 | hosted $0.000006; own CPU €0.0021 (29s) |
| Phi-4-mini-instruct (Microsoft, no sources) | 0 | 4 | 13 | 3 | 8 | 77/74 | own CPU €0.0010 (14s) |
| Gemma-2-9B-it (Google, no sources) | 0 | 4 | 12 | 4 | 9 | 81/49 | own CPU €0.0023 (32s) |
| Qwen2.5-7B-Instruct (Alibaba, no sources) | 0 | 3 | 15 | 2 | 13 | 86/71 | own CPU €0.0017 (24s) |
| gpt-oss-20b (OpenAI (open weights), no sources) | 0 | 3 | 17 | 0 | 15 | 146/240 | hosted $0.000038; own CPU €0.0033 (46s) |

ChatGPT model via API (chat-latest), same length as Opus: $0.00410
Ours: {
 "busy_usd": 0.00222,
 "always_on_month": 584.0,
 "office_month": 173.8,
 "cloudrun_l4_busy_usd": 0.00187,
 "api_draft_haiku_usd": 0.00022,
 "always_on_per_q_100": 0.19467,
 "office_per_q_100": 0.05793,
 "always_on_per_q_1000": 0.01947,
 "office_per_q_1000": 0.00579
}

**Paired view, Amtsbrücke vs Opus 5.5 (correct):** 7 questions only Amtsbrücke correct (1, 2, 6, 7, 15, 18, 19), 1 only Opus (10). Two-sided sign test p ≈ 0.07: a lead, not conclusive at n = 20.

**Spot checks of the blind grades (by hand):** q7 Amtsbrücke correct (minors only with a guardian) even though the gold page was not in the three links; q13 correct; q20 wrong (invented 25 EUR fee). The earlier non-blind grading (top of this file) gave Amtsbrücke 9 correct and Opus 8; the blind grader is stricter on Opus (e.g. q19 wrong office) and gives the draft credit on q7, q13, q14.

**Cost notes.**
- API prices from official pages (Claude: skill table cached 2026-11-03; OpenAI chat-latest $5/$30 per 1M tokens). Claude token counts are estimates (input 90, output = characters / 4); thinking tokens are billed but not visible, so Claude costs are minimums.
- Open models: measured tokens and seconds; rented-CPU cost = seconds × €0.259/h (half of the n2-highmem-8 price seen in our GCP project). Hosted prices for gpt-oss-20b and Llama 3.1 8B are from third-party listings, not official pages.
- Amtsbrücke: 10 s per question measured on a Kaggle T4. VM price $0.80/h = T4 $0.35/h (official GPU page) + host machine (estimate). Always on 730 h, office hours 10 h × 5 days. Scale-to-zero option: Cloud Run L4 $0.0001867/s (GPU only); first start measured 325 s on Kaggle, index build 721 s; not built.
- This comparison cost €0 (free Kaggle CPU, agents within the plan).

**Limits.** n = 20; grader is a Claude model and three systems are Claude; ChatGPT's website not tested (no automated access); open models are small quantised versions run on CPU; English questions are machine translations.
