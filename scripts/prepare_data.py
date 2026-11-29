"""Check FinanceBench's evidence pages against our extraction, then make the dev/test split."""
from filing_qa.data import load_config, load_questions, save_split, split_questions
from filing_qa.pdf_text import check_evidence, evidence_pages

cfg = load_config()
questions = load_questions(cfg)

# 1. Check every evidence entry against our extracted page.
pages, n_pages, failures = evidence_pages(cfg, questions)
print(f"extracted {len(pages)} evidence pages from {len(n_pages)} filings")
print(f"{len(failures)} PDFs failed to open")
if len(failures):
    print(failures.to_string())

checks = check_evidence(questions, pages, n_pages)
checks.to_csv("data/evidence_check.csv", index=False)
print(f"evidence entries: {len(checks)}, passed: {checks['passed'].sum()}")
print("flagged entries:")
cols = ["financebench_id", "doc_name", "page", "reason", "missing_word_share"]
print(checks.loc[~checks["passed"], cols].to_string())

# 2. Drop broken questions. The 17 flagged entries were each confirmed as the
# correct page by scripts/diagnose_failures.py, so none are dropped (see DECISIONS.md).
dropped_ids = []
usable = questions[~questions["financebench_id"].isin(dropped_ids)]

# 3. Split and save.
dev, test = split_questions(usable, cfg["n_dev"], cfg["seed"])
save_split(dev, test, dropped_ids, cfg["paths"]["split"])
print(f"\nsplit: {len(dev)} dev, {len(test)} test, {len(dropped_ids)} dropped -> {cfg['paths']['split']}")
print("dev question types:")
print(dev["question_type"].value_counts().to_string())