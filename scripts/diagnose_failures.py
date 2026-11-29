"""For each failed evidence entry, look for the evidence on nearby pages and show what's missing."""
import pandas as pd
from pypdf import PdfReader

from filing_qa.data import load_config, load_questions, pdf_path
from filing_qa.pdf_text import compare_page

WINDOW = 3  # pages either side of the dataset's page

cfg = load_config()
questions = load_questions(cfg).set_index("financebench_id")
checks = pd.read_csv("data/evidence_check.csv")

# Passes closest to the word threshold, to check they're genuine.
print("passing entries with the highest word share:")
print(checks[checks["passed"]].sort_values("missing_word_share").tail(5).to_string())

for row in checks[~checks["passed"]].itertuples():
    ev = next(e for e in questions.loc[row.financebench_id, "evidence"]
              if e["evidence_page_num"] == row.page)
    reader = PdfReader(pdf_path(cfg, row.doc_name))
    print(f"\n{row.financebench_id}  {row.doc_name}  dataset page {row.page}  ({len(reader.pages)} pages)")

    for p in range(max(0, row.page - WINDOW), min(len(reader.pages), row.page + WINDOW + 1)):
        r = compare_page(ev["evidence_text_full_page"], reader.pages[p].extract_text() or "")
        marker = "   <- dataset's page" if p == row.page else ""
        print(f"  page {p:>4}: passed={r['passed']!s:5}  missing numbers={len(r['missing_numbers']):>3}"
              f"  word share={r['missing_word_share']}{marker}")

    r = compare_page(ev["evidence_text_full_page"], reader.pages[row.page].extract_text() or "")
    print(f"  missing numbers on dataset's page (first 10): {r['missing_numbers'][:10]}")