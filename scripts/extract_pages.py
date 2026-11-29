"""Extract every page of every filing the questions use, for the retrieval index.

Slow (pypdf is pure Python), so filings run in parallel and each is saved as it finishes.
Rerunning skips filings already done.
"""
from filing_qa.data import load_config, load_questions
from filing_qa.pdf_text import extract_all

if __name__ == "__main__":
    cfg = load_config()
    questions = load_questions(cfg)
    failures = extract_all(cfg, questions["doc_name"].unique())
    print(f"\n{len(failures)} filings failed")
    if len(failures):
        print(failures.to_string())