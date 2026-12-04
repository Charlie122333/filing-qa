"""Print answers for manual review.

Usage: python scripts/review.py failures    (every failed C test answer, with retrieval details)
       python scripts/review.py spotcheck   (20 random judge decisions across A, B and C)
"""
import json
import sys

import pandas as pd

from filing_qa.data import load_config, load_questions

mode = sys.argv[1]
cfg = load_config()
q = load_questions(cfg).set_index("financebench_id")
evidence = q["evidence"].map(lambda evs: sorted({e["evidence_page_num"] for e in evs}))


def show(qid, row, extra=""):
    print("=" * 100)
    print(f"{qid} | {row['condition']} | {row['question_type']} | grade: {row['grade']} ({row['method']}){extra}")
    print("Q:     ", q.loc[qid, "question"][:400])
    print("GOLD:  ", str(row["gold"])[:400])
    print("ANSWER:", str(row["answer"])[:600])
    if pd.notna(row.get("judge_reasoning")):
        print("JUDGE: ", row["judge_reasoning"])


if mode == "failures":
    c = pd.read_csv("results/graded_C_test.csv").set_index("financebench_id")
    for qid, row in c[~c["correct"]].iterrows():
        ev = evidence[qid]
        seen = sorted(set(json.loads(row["retrieved_pages"])) & set(ev))
        show(qid, row,
             f"\n  evidence pages {ev}; seen in searches: {seen or 'none'}; cited {json.loads(row['pages'])}"
             f"\n  queries: {json.loads(row['search_queries'])}"
             f"\n  value {row['value']} {row['unit']}, rel_error {row['rel_error']}")
elif mode == "spotcheck":
    g = pd.concat([pd.read_csv(f"results/graded_{c}_test.csv") for c in "ABC"]).set_index("financebench_id")
    sample = g[g["method"] == "judge"].sample(20, random_state=cfg["seed"])
    for i, (qid, row) in enumerate(sample.iterrows(), start=1):
        show(qid, row, f"  [{i}/20]")