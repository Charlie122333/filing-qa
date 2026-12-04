"""Results analysis: accuracy with intervals, paired tests, recall, cost, latency.

Usage: python scripts/analyze.py test
Prints every table and writes them to results/summary_<split>.md.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from filing_qa.data import load_config, load_questions
from filing_qa.stats import bootstrap_ci, mcnemar_exact, paired_diff_ci

split_name = sys.argv[1] if len(sys.argv) > 1 else "test"
cfg = load_config()
seed = cfg["seed"]
questions = load_questions(cfg).set_index("financebench_id")
evidence = questions["evidence"].map(lambda evs: {e["evidence_page_num"] for e in evs})

g = {c: pd.read_csv(f"results/graded_{c}_{split_name}.csv").set_index("financebench_id") for c in "ABC"}
ids = g["A"].index
g = {c: df.loc[ids] for c, df in g.items()}          # same question order in every condition
filings = g["A"]["doc_name"].to_numpy()
types = g["A"]["question_type"]
correct = {c: g[c]["correct"].to_numpy(dtype=bool) for c in "ABC"}

sections = []
def show(title, df):
    print(f"\n== {title} ==\n{df.to_string()}")
    sections.append(f"## {title}\n\n{df.to_markdown()}\n")

# 1. Accuracy with intervals
rows = []
for c in "ABC":
    acc, qlo, qhi = bootstrap_ci(correct[c], None, seed=seed)
    _, flo, fhi = bootstrap_ci(correct[c], filings, seed=seed)
    rows.append({"condition": c, "accuracy": round(acc, 3), "correct": int(correct[c].sum()),
                 "n": len(ids), "95% CI, questions": f"{qlo:.3f} to {qhi:.3f}",
                 "95% CI, filings": f"{flo:.3f} to {fhi:.3f}"})
show("Accuracy", pd.DataFrame(rows).set_index("condition"))

# 2. By question type
by_type = pd.DataFrame({c: pd.Series(correct[c], index=ids).groupby(types).mean() for c in "ABC"})
by_type["n"] = types.value_counts()
show("Accuracy by question type", by_type.round(3))

# 3. Paired comparisons
rows = []
for x, y in [("A", "B"), ("B", "C"), ("A", "C")]:
    diff, lo, hi = paired_diff_ci(correct[x], correct[y], filings, seed=seed)
    lost, gained, p = mcnemar_exact(correct[x], correct[y])
    rows.append({"comparison": f"{x} to {y}", "difference": round(diff, 3),
                 "95% CI, filings": f"{lo:+.3f} to {hi:+.3f}",
                 "gained": gained, "lost": lost, "McNemar p": f"{p:.2g}"})
show("Paired comparisons", pd.DataFrame(rows).set_index("comparison"))

# 4. Retrieval recall: was an evidence page among the pages the model saw?
def seen(pages_json, qid):
    return bool(set(json.loads(pages_json)) & evidence[qid])

rec = pd.DataFrame({
    "B, 10 pages": [seen(g["B"].loc[q, "retrieved_pages"], q) for q in ids],
    "C, first search": [seen(g["C"].loc[q, "first_search_pages"], q) for q in ids],
    "C, all searches": [seen(g["C"].loc[q, "retrieved_pages"], q) for q in ids],
}, index=ids)
recall = pd.concat([rec.mean().rename("all").to_frame().T, rec.groupby(types).mean()])
show("Evidence page seen (retrieval recall)", recall.round(3))

# 5. Cost, latency, refusals (answering only; grading cost excluded)
p_in, p_out = cfg["llm"]["price_input_per_mtok"], cfg["llm"]["price_output_per_mtok"]
rows = []
for c in "ABC":
    df = g[c]
    cost = (df["input_tokens"] * p_in + df["output_tokens"] * p_out) / 1e6
    rows.append({"condition": c,
                 "cost per question ($)": round(cost.mean(), 5),
                 "cost per correct answer ($)": round(cost.sum() / max(correct[c].sum(), 1), 5),
                 "median seconds": round(df["seconds"].median(), 1),
                 "p90 seconds": round(df["seconds"].quantile(0.9), 1),
                 "refused": int((df["grade"] == "refused").sum())})
show("Cost, latency and refusals", pd.DataFrame(rows).set_index("condition"))

# 6. Agent behaviour
c = g["C"]
show("Agent behaviour (C)", pd.DataFrame([{
    "mean steps": round(c["n_steps"].mean(), 2), "max steps": int(c["n_steps"].max()),
    "mean searches": round(c["n_searches"].mean(), 2),
    "mean calculations": round(c["n_calcs"].mean(), 2),
    "forced stops": int(c["forced_stop"].sum())}]))

# 7. How each answer was graded
show("Grading method", pd.DataFrame({c: g[c]["method"].value_counts() for c in "ABC"}).fillna(0).astype(int))

out = Path(f"results/summary_{split_name}.md")
out.write_text(f"# Results: {split_name} set\n\n" + "\n".join(sections))
print(f"\nsaved {out}")