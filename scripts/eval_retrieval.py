"""Recall@k on dev, for each chunk budget, with and without the query prefix."""
import json
import sys
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer

from filing_qa.data import load_config, load_questions
from filing_qa.index import Retriever

BUDGETS = [int(b) for b in sys.argv[1:]] or [128, 256, 500]
KS = [1, 3, 5, 10]

cfg = load_config()
questions = load_questions(cfg)
split = json.loads(Path(cfg["paths"]["split"]).read_text())
dev = questions[questions["financebench_id"].isin(split["dev"])]
model = SentenceTransformer(cfg["retrieval"]["model"])

rows = []
for budget in BUDGETS:
    for use_prefix in [False, True]:
        retriever = Retriever(cfg, budget, use_prefix, model=model)
        for q in dev.itertuples():
            evidence = {ev["evidence_page_num"] for ev in q.evidence}
            ranked = [r["page"] for r in retriever.search(q.doc_name, q.question, max(KS))]
            for k in KS:
                top = set(ranked[:k])
                rows.append({
                    "budget": budget, "prefix": use_prefix, "k": k,
                    "financebench_id": q.financebench_id, "doc_name": q.doc_name,
                    "question_type": q.question_type, "multi": len(evidence) > 1,
                    "hit_any": bool(top & evidence),   # at least one evidence page retrieved
                    "hit_all": evidence <= top,        # every evidence page retrieved
                })

results = pd.DataFrame(rows)
results.to_csv("data/retrieval_dev.csv", index=False)

print("Recall@k on dev (any evidence page):")
print(results.pivot_table(index=["budget", "prefix"], columns="k", values="hit_any").round(3).to_string())

multi = results[results["multi"]]
print(f"\nMulti-evidence questions only ({multi['financebench_id'].nunique()} in dev), all pages retrieved:")
print(multi.pivot_table(index=["budget", "prefix"], columns="k", values="hit_all").round(3).to_string())