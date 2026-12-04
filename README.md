# filing-qa

Question answering over SEC filings: how much does retrieval help a language model, and how much more does an agent help?

On 110 held-out FinanceBench questions, the same model (Claude Haiku 5.5) answered 28% correctly from memory, 68% with ten retrieved pages, and 83% as an agent that writes its own searches. The agent's gain over plain retrieval, +14.5 points (95% CI +5 to +24), is concentrated in questions that name a concept rather than a line item, where plain retrieval often fails to find the evidence.

## Results

| Condition | What the model gets | Accuracy | 95% CI |
|---|---|---|---|
| A. Closed book | The question only | 0.282 (31/110) | 0.18 to 0.38 |
| B. Fixed retrieval | The question and the 10 pages a search returned for it | 0.682 (75/110) | 0.58 to 0.78 |
| C. Agent | The question, a search tool and a calculator, up to 6 steps | 0.827 (91/110) | 0.75 to 0.90 |

Intervals are from 10,000 bootstrap resamples of filings, with all of a filing's questions resampled together; resampling individual questions gives nearly identical intervals.

| Comparison | Difference | 95% CI | Questions gained / lost | McNemar exact p |
|---|---|---|---|---|
| A to B | +0.400 | +0.28 to +0.53 | 49 / 5 | 4 × 10⁻¹⁰ |
| B to C | +0.145 | +0.05 to +0.24 | 19 / 3 | 0.0009 |

| Question type (n) | A | B | C |
|---|---|---|---|
| Domain-relevant (36) | 0.389 | 0.556 | 0.778 |
| Metrics-generated (37) | 0.135 | 0.811 | 0.946 |
| Novel-generated (37) | 0.324 | 0.676 | 0.757 |

| | Cost per question | Cost per correct answer | Median latency | Refusals |
|---|---|---|---|---|
| A | $0.0003 | $0.0011 | 2.9 s | 5 |
| B | $0.0014 | $0.0021 | 2.0 s | 12 |
| C | $0.0020 | $0.0024 | 4.4 s | 2 |

For context, the FinanceBench paper reported that GPT-4-Turbo with its retrieval system answered 81% of questions incorrectly or refused. The model and the retrieval setup here are different, so this is context rather than a comparison.

## Findings

1. **Plain retrieval fails on questions that name a concept.** The evidence page was among the 10 retrieved pages for 81% of metrics questions ("What was total current liabilities?") but only 58% of domain-relevant ones ("Is 3M capital-intensive?"). A metrics question uses the words printed on its evidence page; a concept question's evidence page holds the figures, not the concept's name.

2. **The agent fixes much of this by rewording its searches.** It searched in the filing's own terms, for example "purchases of property, plant and equipment" for capital expenditure. Its first search alone, returning 5 pages, found the evidence more often than B's 10 pages (0.800 against 0.718). Across all its searches it reached 0.864, and 0.806 on domain-relevant questions.

3. **About half of the agent's gain comes from finding the evidence more often, and half from succeeding without the labelled page.** When the labelled evidence page was seen, B and C were about equally accurate (0.823 and 0.842). When it wasn't, B was mostly wrong (0.323) and C mostly right (0.733).

4. **Recall against the labelled page understates retrieval.** In 10 of the 11 questions C answered correctly without seeing the labelled page, it cited a different page with the same information, for example the cash-flow discussion instead of the cash-flow statement. FinanceBench labels one page per answer, so the recall figures are a lower bound.

5. **The agent's remaining errors are mostly about definitions, not retrieval or arithmetic.** In 8 of its 19 failures, it used a standard definition of a metric (quick ratio, working capital, return on assets, book value) where the analyst's gold answer used a different, unstated convention. Only 3 failures involved not finding the evidence, and none were pure arithmetic errors.

6. **Retrieval misses in B become refusals, while the agent rarely refuses.** B refused 12 questions, mostly ones whose evidence it was never given. C refused 2, both after extended searching.

## How it works

**Data.** FinanceBench's open sample: 150 analyst questions over 84 filings (10-Ks, 10-Qs, 8-Ks and earnings releases) from 32 companies, each with a gold answer and its evidence page. Every evidence page was checked against the extracted text before use, and all 150 questions were usable. The questions were split by question, stratified by type: 40 dev questions for all tuning, and 110 test questions, run once after every setting was frozen (git tag `frozen-before-test`).

**Text.** Page text extracted with pypdf, which keeps each table row on one line: 12,013 pages.

**Retrieval.** Pages are cut into chunks of whole lines, at most 500 tokens, and embedded with `BAAI/bge-small-en-v1.5`. A search ranks the chunks in the question's filing by cosine similarity to the query, and returns whole pages, ranked by their best chunk. Search uses chunks because 76% of pages exceed the embedding model's 512-token limit; the model reads whole pages because table headers sit far from the rows they label. The chunk size, the number of pages and the query prefix were chosen on dev, using a rule fixed before seeing the results.

**Conditions.** All three use the same model (`claude-haiku-5-5`, effort low), the same instructions and the same JSON answer schema (`answer`, `value`, `unit`, `pages`, `refused`). In C, `search_filing(query)` returns 5 pages from the question's filing and `calculate(operation, a, b)` does one arithmetic operation. Both tools have strict schemas. The agent gets at most 6 model calls, the last of which is forced to answer.

**Grading.** If the gold answer is a single number, an exact rule decides: convert the model's value into the gold's units, using the scale stated in the question, then count it correct if it's within 1% of the gold or rounds to it at the gold's precision. Otherwise an LLM judge (`claude-sonnet-5-5`, a different model from the one being graded) labels the answer correct, incorrect or refused against the gold answer.

**Checking the judge.** On FinanceBench's human-labelled answers from other models to the test questions, sampled equally across the three labels, the judge agreed with the humans on 90% (κ = 0.85, n = 150), and on 87% of text-gold questions, which are the ones it decides here. Its errors lean strict. In a spot-check of 20 of its decisions on this project's answers, I agreed with 18; the other 2 were strict.

## Error analysis: C's 19 test failures

| Category | Count |
|---|---|
| Definition mismatch | 8 |
| Conclusion disagreement | 2 |
| Refusal, after the evidence wasn't found | 2 |
| Retrieval miss | 1 |
| Headline framing | 1 |
| Partial match | 1 |
| Arithmetic or units | 1 |
| Wrong reading | 1 |
| Ambiguous question | 1 |
| Grader error | 1 |

Per-question notes are in `results/error_analysis.csv`. On questions of the form "is X healthy, based on metric Y", the agent tends to widen its answer to overall context and soften the verdict. Two to four of the failures are arguable; a lenient grader would put C at about 0.85 to 0.86.

## Limitations

- **Sample size.** 110 test questions, so accuracies carry intervals of roughly ±7 to 10 points.
- **Scope.** One model, and FinanceBench's 150-question public sample. Its gold answers embed analysts' conventions that the questions don't always state.
- **The judge** decides about 60% of the grades, and leans strict.
- **Reproducibility.** Claude Haiku 5.5 has no temperature setting, so a fresh run will differ slightly. The reported results reproduce exactly from the saved responses.
- **Recall** is measured against one labelled page per answer, so it's a lower bound.
- **Tuning on dev.** Settings were tuned on the 40 dev questions; C's dev accuracy, 0.925, was higher than its test accuracy.

## Reproducing

Tested on Python 3.14, CPU only. Exact package versions are in `requirements-lock.txt`.

```bash
git clone https://github.com/Charlie122333/filing-qa.git
cd filing-qa
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, much smaller
pip install -r requirements.txt
pip install -e .
cp .env.example .env    # then add your ANTHROPIC_API_KEY
git clone --depth 1 https://github.com/patronus-ai/financebench.git data/financebench

python scripts/prepare_data.py           # evidence check and dev/test split
python scripts/extract_pages.py          # page text for all 84 filings (slow; resumable)
python scripts/build_index.py all 500    # chunk and embed
for c in A B C; do python scripts/run_condition.py $c test; done
for c in A B C; do python scripts/grade.py $c test; done
python scripts/analyze.py test           # tables written to results/summary_test.md
```

A full test run costs under $3 in API fees.

## Repository layout

```
config.yaml              all settings: paths, seed, retrieval, model, judge, tolerance
DECISIONS.md             every choice, with its reason and the evidence behind it
src/filing_qa/
  data.py                questions, split
  pdf_text.py            page extraction, evidence-page check
  index.py               chunking, embedding, search
  llm.py                 every model call: disk cache, token and time logging, traces
  agent.py               answer schema, instructions, conditions A, B and C, tools
  grading.py             numeric rule, LLM judge
  stats.py               bootstrap intervals, McNemar's test
scripts/                 entry points (data preparation, indexing, runs, grading, analysis)
tests/                   calculator and numeric-grading tests (pytest)
results/                 answers, grades, traces, summaries, error analysis
splits/split.json        dev and test question IDs
```

## Data and licence

FinanceBench (Islam et al., 2023, "FinanceBench: A New Benchmark for Financial Question Answering") is released under CC BY-NC 4.0. It isn't redistributed here; the reproduce steps clone it separately.

## How this was built

Built with an AI coding assistant (Claude), which proposed options and wrote much of the code. The design choices, the checks behind them, and their reasons are recorded in `DECISIONS.md`.