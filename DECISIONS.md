# Decisions

## 2026-11-29: Split by question, stratified by type

**Decision.** 40 dev, 110 test (no questions dropped), stratified on `question_type`. Seed in config.yaml; IDs committed in splits/split.json.

**Why.** The use case is new questions about filings already indexed. Everything tuned on dev (chunk size, k, prompts, tolerance) is global, not filing-specific. Exact dev size and type balance matter with 110 test questions.

**Rejected.** By document: tests unseen filings, but uneven dev size and type balance. By company: dev would come from a handful of companies.

**Cost.** Dev and test share filings, so the test score doesn't measure performance on unseen filings.

**Open.** Questions from the same filing aren't independent; consider resampling filings in the bootstrap.

## 2026-11-29: Extract text with pypdf

**Decision.** `PdfReader(path).pages[i].extract_text()`.

**Why.** On table pages from two companies (3M_2018_10K p.59, COCACOLA_2017_10K p.73), pypdf keeps row labels and figures on one line and preserves parenthesised negatives. PyMuPDF puts each cell on its own line. pypdf is BSD; PyMuPDF is AGPL.

**Limits.** Footnote markers attach to figures ("$ 0.29 3"). Long labels can push figures to the next line. On some filings pypdf splits words ("compr ehensive", "dec ember" in BLOCK_2016_10K); check recall by filing. About a minute per filing, versus seconds for PyMuPDF; a one-time cost.

## 2026-11-29: Rule for matching evidence pages

**Decision.** An evidence entry passes if our page contains FinanceBench's `evidence_text_full_page`, after reducing both to numbers and words (dropping whitespace, punctuation, $, dashes, parentheses, case, Unicode variants, commas in numbers):
- every evidence number with 2+ digits appears on our page;
- at most 5% of the evidence page's distinct words are missing.

Entries that fail are checked against the 3 pages either side (scripts/diagnose_failures.py).

**Why.** Different extractors never match exactly, and a similarity score can't separate cosmetic differences from a changed figure. So cosmetic differences are removed and figures must match exactly.

**Result.** 172 of 189 entries passed. In all 17 failures, the dataset's page was missing 0 to 4 figures, against 5 to 132 (mostly 50+) on neighbouring pages: every one is the correct page.

**Finding.** Figures identify the page; words don't. FinanceBench's text glues words ("accountspayable"), so correct pages missed up to 72% of words, overlapping with wrong pages (0.43 to 0.47). The few missing figures are punctuation artifacts ("December 31,2016" read as 31,201; years glued to figures in FinanceBench's text).

**Limits.** Signs aren't checked ("(370)" = "370"). Single-digit figures get only the word tolerance.

**Drop rule.** Drop a question only if a flagged entry isn't confirmed as the correct page. None were: all 150 kept. Another study reported 141 usable; the encrypted Adobe PDF, which fails to open without the `cryptography` package, may explain part of the difference.

## 2026-11-29: Two-stage extraction

**Decision.** The broken-document check extracts only the evidence pages. The full extraction runs in parallel and saves each filing to `data/pages/<doc_name>.parquet`, skipping finished filings on rerun.

**Why.** Full extraction is slow, and a run that saves only at the end loses everything if interrupted.

## Data notes

- 150 questions, 50 per `question_type`.
- 84 filings, 32 companies; up to 7 questions per filing.
- All evidence is in the question's own filing.
- 35 questions have evidence on 2+ distinct pages; this affects how recall@k is defined.
- `evidence_page_num` is zero-indexed and matches pypdf's page index.
- `pdfs/` holds unused filings; only the 84 are extracted.
- ADOBE_2022_10K is encrypted; pypdf needs the `cryptography` package to open it.