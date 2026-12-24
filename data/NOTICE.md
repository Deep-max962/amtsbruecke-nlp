# Data notice

## What is in this folder
- `data/smteb/`, `data/dev/`, `data/train/` (all under `data/data/`) and `extra/test_answers_de.jsonl` are built from the dataset
  **LHM-Dienstleistungen-QA** by it@M InnovationLab, Landeshauptstadt München
  (https://huggingface.co/datasets/it-at-m/LHM-Dienstleistungen-QA), published under the **MIT licence**.
  The English files (`queries_mt*.jsonl`) are machine translations made by the team with OPUS-MT.
- `data/data/s2026/` holds the queries, relevance labels and alias table for the whole 2026 site, but **not** its corpus.
- `extra/queries_unanswerable_en.jsonl`: 40 off-topic questions written for the project.

## What is not in this folder, and why
`data/data/s2026/corpus.jsonl` (the text of 1,714 pages and forms of stadt.muenchen.de, crawled in December 2026) is not
published. The City's terms of use say that reusing protected content from its pages in other publications needs the
City's consent. Rebuild it yourself with the scripts in `code/data_building/` (see the main README).

## MIT licence of LHM-Dienstleistungen-QA

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
