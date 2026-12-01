"""Two checks on retrieval: search with the evidence text itself, and where evidence pages rank."""
import json
import sys
from pathlib import Path

import pandas as pd

from filing_qa.data import load_config, load_questions
from filing_qa.index import Retriever

BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 500

cfg = load_config()
questions = load_questions(cfg)
split = json.loads(Path(cfg["paths"]["split"]).read_text())
dev = questions[questions["financebench_id"].isin(split["dev"])]
retriever = Retriever(cfg, BUDGET, use_prefix=False)

# 1. Pipeline check: the evidence passage as the query should find its own page first.
hits = []
for q in dev.itertuples():
    for ev in q.evidence:
        top = retriever.search(q.doc_name, ev["evidence_text"], 1)[0]["page"]
        hits.append(top == ev["evidence_page_num"])
print(f"pipeline check: evidence text finds its own page at rank 1 for {sum(hits)}/{len(hits)} entries\n")

# 2. Rank of each question's best evidence page, searching with the question.
rows = []
for q in dev.itertuples():
    evidence = {ev["evidence_page_num"] for ev in q.evidence}
    ranked = [r["page"] for r in retriever.search(q.doc_name, q.question, 100_000)]  # every page
    ranks = [ranked.index(p) + 1 for p in evidence if p in ranked]
    rows.append({
        "financebench_id": q.financebench_id,
        "doc_name": q.doc_name,
        "type": q.question_type,
        "best_rank": min(ranks) if ranks else None,
        "n_pages": len(ranked),
        "question": q.question[:100],
    })
ranks = pd.DataFrame(rows).sort_values("best_rank")

bins = pd.cut(ranks["best_rank"], [0, 1, 3, 5, 10, 20, 50, 100_000],
              labels=["1", "2-3", "4-5", "6-10", "11-20", "21-50", "51+"])
print("rank of the best evidence page:")
print(bins.value_counts().sort_index().to_string())
print()
pd.set_option("display.max_colwidth", 100)
print(ranks.to_string(index=False))