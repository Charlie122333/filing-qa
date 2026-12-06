# Decisions

Every choice in the project, with its reason and the evidence behind it, in the order they were made.

## 2026-11-29: Split by question, stratified by type

**Decision.** 40 dev, 110 test (no questions dropped), stratified on `question_type`. Seed in config.yaml; IDs committed in splits/split.json.

**Why.** The use case is new questions about filings already indexed. Everything tuned on dev (chunk size, k, prompts, tolerance) is global, not filing-specific. Exact dev size and type balance matter with 110 test questions.

**Rejected.** By document: tests unseen filings, but uneven dev size and type balance. By company: dev would come from a handful of companies.

**Cost.** Dev and test share filings, so the test score doesn't measure performance on unseen filings.

**Dependence.** Questions from the same filing aren't independent, so the test analysis resamples filings in the bootstrap. This barely widened the intervals (see 2026-12-04).

## 2026-11-29: Extract text with pypdf

**Decision.** `PdfReader(path).pages[i].extract_text()`.

**Why.** On table pages from two companies (3M_2018_10K p.59, COCACOLA_2017_10K p.73), pypdf keeps row labels and figures on one line and preserves parenthesised negatives. PyMuPDF puts each cell on its own line. pypdf is BSD; PyMuPDF is AGPL.

**Limits.** Footnote markers attach to figures ("$ 0.29 3"). Long labels can push figures to the next line. On some filings pypdf splits words ("compr ehensive", "dec ember" in BLOCK_2016_10K); recall was not analysed by filing. About a minute per filing, versus seconds for PyMuPDF; a one-time cost.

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

**Decision.** The evidence check extracts only the evidence pages. The full extraction runs in parallel and saves each filing to `data/pages/<doc_name>.parquet`, skipping finished filings on rerun.

**Why.** Full extraction is slow, and a run that saves only at the end loses everything if interrupted.

## 2026-12-01: Retrieval searches chunks and returns pages

**Decision.** Embed sub-page chunks. `search` ranks chunks, keeps the best score per page, and returns the top-k pages; B and C read whole pages.

**Chunking.** Whole lines packed up to a token budget, never crossing a page break; a line over the budget is split by tokens. Compared on dev filings only: budgets of 128, 256 and 500 tokens, with and without the model's query prefix.

**Why.** 75.6% of pages (in a sample of 500) exceed bge-small's 512-token limit, so whole-page embeddings would drop the bottom of most pages. Small chunks embed sharply; whole pages keep table headers (year columns) that a lower chunk loses. pypdf puts table rows on separate lines, so line-based chunks don't split rows.

**Consequences.** k counts pages, so the model's context is about k × 725 tokens whatever the chunk size, and chunk sizes compare fairly at equal k. Recall is measured in pages, matching the evidence labels.

**Settings.** 500-token budget, no query prefix, k = 10 pages for condition B. Chosen by a rule fixed before seeing results: highest dev recall@5, then the smallest k within 5 points of recall@10. Dev recall@5 / @10: 0.55 / 0.65. The prefix never helped.

**Why 500 tokens.** Highest dev recall@5 (0.55, against 0.475 for 128 and 256) and recall@10 (0.65). The margin is small (3 of 40 questions), but cost points the same way: the model reads whole pages at any budget, so a smaller budget doesn't reduce what it reads, while it multiplies the chunks to embed and search (3M_2018_10K: 1,112 chunks at 128, 325 at 500).

**Pipeline check.** Searching with each evidence passage finds its own page at rank 1 for 45/51 entries; misses are explained by FinanceBench's glued words and 512-token truncation.

**Finding.** Recall depends on question type. Best evidence page in the top 10: metrics-generated 12/13, novel-generated 8/13, domain-relevant 6/14. Metrics questions name line items printed on the page; domain-relevant questions name concepts ("capital intensive", "what drove margin change") whose evidence pages don't share the question's words. Remaining misses rank 11 to 140.

**Prediction.** B accuracy will be highest on metrics-generated and lowest on domain-relevant questions; C's gain over B will be largest on domain-relevant questions, since the agent can rewrite queries into the filing's terms.

## 2026-12-02: Model settings

**Decision.** claude-haiku-5-5, effort low, max_tokens 4096, identical for all conditions. No temperature: Haiku 5.5 rejects non-default sampling parameters.

**Why.** The same settings everywhere means the conditions differ only in what the model is given. Low effort keeps cost and latency down.

**Consequence.** Calls aren't deterministic. Reproducibility comes from the response cache: every result can be recomputed from saved responses.

**Prompt.** Pages labelled with their stored index (matching `evidence_page_num`), in rank order, question last. The model cites label numbers, not printed page numbers.

**Not done.** Query rewriting as a separate condition (B′), to save time. Partly covered by comparing C's recall on its first search with recall across all its searches.

## 2026-12-02: Agent design (condition C)

**Decision.** Two strict tools: `search_filing(query)`, with the filing fixed by code and 5 pages per search; and `calculate(operation, a, b)` with add, subtract, multiply, divide. At most 6 model calls; the 6th uses `tool_choice: none` to force an answer. C's instructions are the shared ones plus a paragraph on the tools: search before answering, reword if needed, search once per figure, use the calculator for calculations.

**Why.** Fixing the filing prevents searches of the wrong one. 5 pages per search instead of 10, because the agent can search again. A calculator means any arithmetic error comes from wrong inputs. Every search's query and pages are saved, so recall can be measured on the first search and across all searches.

**Dev tuning.** After a 3-question trial, the calculator instruction was relaxed ("not needed when the answer is a figure stated on a page"); the agent had multiplied 1577 by 1.

## 2026-12-02: Dev observations, A and B (by eye, before the grader existed)

- On the 15 dev questions with numeric gold answers: B about 12 correct, A about 5 (within 1%).
- 7 of B's 9 refusals are questions whose evidence ranked below 10, so retrieval misses mostly become refusals rather than wrong answers. A answers several of the same questions by guessing.
- B never cited a page it wasn't given.
- For grading: gold answers are strings ("$1577.00", "65.4%"), with the scale often only in the question. A 1% tolerance lets memorised near-misses through (A's COGS 32,702 vs 32,780). Non-numeric questions must be judged on the answer text even when the model gives a figure.

## 2026-12-02: Dev observations, condition C (by eye, before the grader existed)

- Evidence page seen: B 0.650, C first search 0.725, C all searches 0.850. Domain-relevant: 0.429 → 0.571 → 0.857. The first search (5 pages) beats B's 10 pages, so query wording matters, not just volume.
- Numeric questions with numeric gold: C about 15/15, B 12, A 5. One (General Mills, 54.03 vs 0.54) depends on percent/ratio conversion in grading.
- C refused 0 questions (B: 9), including about 6 where no labelled evidence page appeared in any search. On test, most such answers cited another page reporting the same figure (see 2026-12-04).
- Calculator used 0.2 times per question; the model mostly does arithmetic in its reasoning.
- Cost per question: A $0.0003, B $0.0015, C $0.0021. Median latency: 3.0 s, 2.4 s, 4.8 s.

## 2026-12-03: Grading

**Decision.** A refusal is graded refused. Otherwise, if the gold answer is a single number and the model gave a value, a numeric rule decides: convert the value into the gold's units (scale from the question's wording; percent and ratio interchangeable), then correct if within 1% or if it rounds to the gold at the gold's own precision. Everything else goes to an LLM judge (claude-sonnet-5-5, effort low) that returns correct, incorrect or refused against the reference answer.

**Why.** A deterministic rule for numbers avoids judge error where an exact check is possible. The rounding clause respects golds stated with few digits ("0.4%"). Signs aren't compared, because FinanceBench states amounts as magnitudes. Sonnet as judge, so the answering model doesn't grade itself.

**Judge validation.** Against FinanceBench's human labels on other models' answers, sampled equally across the three labels.
- Tuning sample (dev questions, n = 45): agreement 0.933, κ = 0.900. 3 disagreements with no common pattern, so the prompt was left unchanged.
- Reported sample (test questions, n = 150): agreement 0.900, κ = 0.850. Text-gold questions, the ones the judge decides in our grading: agreement 0.871.
- Errors lean strict: 7/50 human-correct answers judged incorrect; 2/50 human-incorrect judged correct.

**Limit.** The validation answers come from 2023 models and are longer than ours; the judge's decisions on our own test answers get a separate spot check (see 2026-12-04).

## 2026-12-03: Dev results, graded

| Dev accuracy | A | B | C |
|---|---|---|---|
| All 40 | 0.375 | 0.600 | 0.925 |
| Domain-relevant (14) | 0.429 | 0.429 | 0.929 |
| Metrics-generated (13) | 0.308 | 0.846 | 1.000 |
| Novel-generated (13) | 0.385 | 0.538 | 0.846 |

- Numeric rule: every numeric answer graded incorrect is a genuine miss (relative errors 1.6% to 150%); no scale-conversion errors. C's 54.03% vs gold 0.54 graded correct, as intended.
- B gains on metrics questions (retrieval works) and not on domain-relevant ones (retrieval fails); C's gain over B is largest on domain-relevant, as predicted.
- Optimistic: dev was used for tuning, n = 40, and the judge decided 26 of C's grades.

Settings frozen after this entry (git tag `frozen-before-test`).

## 2026-12-04: Test results (110 questions, run once with frozen settings)

| | Accuracy | 95% CI (filing bootstrap) |
|---|---|---|
| A, closed book | 0.282 | 0.18 to 0.38 |
| B, fixed retrieval | 0.682 | 0.58 to 0.78 |
| C, agent | 0.827 | 0.75 to 0.90 |

| Comparison | Difference | 95% CI | Gained / lost | McNemar p |
|---|---|---|---|---|
| A to B | +0.400 | +0.28 to +0.53 | 49 / 5 | 4e-10 |
| B to C | +0.145 | +0.05 to +0.24 | 19 / 3 | 0.0009 |

- By type, C − B: domain-relevant +0.222, metrics +0.135, novel +0.081.
- Evidence page seen: B 0.718, C first search 0.800, C all searches 0.864 (domain-relevant 0.583 → 0.806).
- Resampling filings instead of questions barely widened the intervals (B: 0.591–0.764 → 0.579–0.782).
- Cost per correct answer: A $0.0011, B $0.0021, C $0.0024. Median latency: 2.9 s, 2.0 s, 4.4 s. Refusals: 5, 12, 2. C hit the 6-step limit twice.

**Predictions vs results.** The predictions logged on 2026-12-01 held: B was highest on metrics questions (0.811) and lowest on domain-relevant ones (0.556), and C's gain over B was largest on domain-relevant questions (+0.222).

**Decomposition.** With the labelled evidence page seen, B and C were about equally accurate (0.823 vs 0.842). Without it, B mostly fails (0.323, close to A) but C mostly succeeds (0.733). Giving B the agent's recall at B's own conditional accuracies yields 0.755, so about half of C's gain comes from finding the labelled page more often, and half from succeeding without it.

**Finding: labelled-page recall is a lower bound.** In 10 of C's 11 correct answers without the labelled page, C cited a different page, typically another place the filing reports the same figure (for example, the cash-flow discussion instead of the cash-flow statement); the 11th was a conceptual answer needing no figure. FinanceBench labels one page per answer, so recall against it understates how often the information was found.

**After the agent, errors move from retrieval to reading.** 15 of C's 19 failures happened with the labelled evidence page in view; B's failures are mostly questions where the evidence never arrived.

## 2026-12-04: Error analysis of C's 19 test failures

| Category | Count |
|---|---|
| Definition mismatch | 8 |
| Conclusion disagreement | 2 |
| Refusal (after the evidence wasn't found) | 2 |
| Retrieval miss | 1 |
| Headline framing | 1 |
| Partial match | 1 |
| Arithmetic or units | 1 |
| Wrong reading | 1 |
| Ambiguous question | 1 |
| Grader error | 1 |

- The largest group: the agent used a standard definition of a metric (quick ratio, working capital, ROA, book value) where the gold uses an unstated convention. Mostly benchmark ambiguity rather than model error; a fix would be stating definitions in the question, or having the agent state which it used.
- Only 3 failures involve not finding the evidence, consistent with the shift from retrieval to reading. One involves arithmetic or units (a sign convention).
- On "is X healthy, based on metric Y" questions, the agent tends to widen to overall context and soften the verdict (00216, 00807).
- 2 to 4 failures are arguable (05718, 00460, 01328); a lenient grader would put C at about 0.85 to 0.86, consistent with the judge leaning strict.
- Per-failure notes in results/error_analysis.csv.

## 2026-12-04: Judge spot-check (20 random judge decisions on test answers, across A, B and C)

- Agree with the judge on 18/20.
- 2 debatable, both strict: 00460 (C answered "yes, declined" and included the gold's 982→969, but led with another figure) and 00757 (B answered "yes" correctly, without the 16% figure). One from each of B and C, so no sign of bias toward a condition.
- Consistent with the validation finding that the judge's errors lean strict.

## Data notes

- 150 questions, 50 per `question_type`.
- 84 filings, 32 companies; up to 7 questions per filing.
- All evidence is in the question's own filing.
- 35 questions have evidence on 2+ distinct pages; this affects how recall@k is defined.
- `evidence_page_num` is zero-indexed and matches pypdf's page index.
- `pdfs/` holds unused filings; only the 84 are extracted.
- ADOBE_2022_10K is encrypted; pypdf needs the `cryptography` package to open it.
- Page length in model tokens (sample of 500): median 725, 90th percentile about 1,100, max 2,705; 75.6% exceed the 512-token limit.
