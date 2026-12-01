"""Build chunk indexes.

Usage:
  python scripts/build_index.py dev 128 256 500   (dev filings only, for tuning)
  python scripts/build_index.py all 256           (every filing, chosen budget)
"""
import json
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

from filing_qa.data import load_config, load_questions
from filing_qa.index import build_index
from filing_qa.pdf_text import load_pages

which, budgets = sys.argv[1], [int(b) for b in sys.argv[2:]]
cfg = load_config()
pages = load_pages(cfg)

if which == "dev":
    questions = load_questions(cfg)
    split = json.loads(Path(cfg["paths"]["split"]).read_text())
    dev_docs = questions.loc[questions["financebench_id"].isin(split["dev"]), "doc_name"].unique()
    pages = pages[pages["doc_name"].isin(dev_docs)]

model = SentenceTransformer(cfg["retrieval"]["model"])
for budget in budgets:
    print(f"\n== {budget} tokens, {pages['doc_name'].nunique()} filings ==")
    build_index(cfg, pages, model, budget)