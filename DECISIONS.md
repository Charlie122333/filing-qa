# Decisions

## 2026-11-29: Dev/test split by question, stratified by question type

**Decision.** After dropping questions with broken documents, split by question: 40 dev, the rest test, stratified on `question_type` (metrics-generated, domain-relevant, novel-generated; 50 each before dropping). Seed in config.yaml. IDs saved to splits/split.json and committed.

**Why.**
- The test score should represent the intended use: a team indexes its filings once, then asks new questions about them. A question-level split tests exactly that.
- Everything tuned on dev is global (chunk size, k, prompts, numeric tolerance). Nothing is fitted to a particular filing, so dev and test sharing filings gives little advantage.
- With about 100 test questions, an exact dev size and type balance matter for the per-type comparisons.

**Alternatives considered.**
- By document: tests filings never seen during tuning, such as a new quarter's 10-Q. Costs an exact dev size (one filing has up to 7 questions) and exact type balance, and the same company's other years can still land in both sets.
- By company: strictest, but there are few, large groups, so a handful of companies would make up all of dev and the tuned settings would reflect their layouts.

**Known cost.** Dev and test share filings, so a setting could happen to suit those filings' layouts. The test score doesn't show performance on filings never seen before.

**Open.** Questions about the same filing aren't independent. Consider resampling filings rather than questions in the bootstrap (decide by Fri Dec 4).

**Interview answer.** "I split by question because the use case is new questions about filings that are already indexed, and nothing I tuned was specific to a filing. The cost is that my test number doesn't measure performance on unseen filings. A document-level split would, at the price of uneven dev size and type balance."


## 2026-11-29: PDF text extraction with pypdf

**Decision.** Extract page text with pypdf (`PdfReader(path).pages[i].extract_text()`).

**Why.** On table pages from two companies (3M_2018_10K page 59, COCACOLA_2017_10K page 73), pypdf keeps each row label on the same line as its figures, keeps the year header on one line, and preserves negative figures in parentheses. PyMuPDF's default output puts every table cell on its own line, so a reader has to count positions to match figures to rows and years. pypdf is also BSD-licensed; PyMuPDF is AGPL.

**Risk.** Some tables may still extract badly. Known quirks: footnote markers attach to labels and figures (e.g. "$ 0.29 3", where 3 is a footnote), and a long row label occasionally pushes its figures onto the next line. Wrong-figure errors in the traces get checked against the extracted page text, and extraction problems are counted separately in the error analysis.

**Interview answer.** "A PDF stores characters at positions, not tables, so every extractor is reconstructing the layout. I compared two libraries on financial-statement pages from two companies and picked the one that kept each row's label and figures together, because a scrambled table shows up downstream as the model picking the wrong figure."

## Data notes

- 150 questions, 50 of each `question_type` (metrics-generated, domain-relevant, novel-generated).
- 84 filings from 32 companies; 1 to 5 filings per company and up to 7 questions per filing.
- Every evidence entry is in the question's own filing, so searching only that filing can always reach the evidence.
- 35 questions have evidence on two or more distinct pages (31 with two evidence entries, 4 with three; 2 of them repeat a page). This matters for how recall@k is defined.
- `evidence_page_num` is zero-indexed and matches pypdf's page index: page 59 of 3M_2018_10K extracted with pypdf is the evidence page.
- `pdfs/` contains filings the questions don't use; only the 84 in the questions get extracted.