"""Compare conditions A, B and C on dev: answers, cost, agent behaviour, retrieval recall, citations."""
import json

import pandas as pd

from filing_qa.data import load_config, load_questions

cfg = load_config()
questions = load_questions(cfg).set_index("financebench_id")
evidence = questions["evidence"].map(lambda evs: {e["evidence_page_num"] for e in evs})

d = {c: pd.read_csv(f"results/answers_{c}_dev.csv").set_index("financebench_id") for c in "ABC"}
ids = d["C"].index
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 45)

# 1. Answers side by side
print("== Answers ==")
side = pd.DataFrame({
    "type": d["C"]["question_type"].str[:6],
    "A": d["A"]["value"], "B": d["B"]["value"], "C": d["C"]["value"],
    "B_ref": d["B"]["refused"], "C_ref": d["C"]["refused"],
    "C_srch": d["C"]["n_searches"],
    "gold": d["C"]["gold"].str.replace("\n", " "),
})
print(side.to_string())

# 2. Refusals, cost, latency
print("\n== Cost and latency ==")
p_in, p_out = cfg["llm"]["price_input_per_mtok"], cfg["llm"]["price_output_per_mtok"]
rows = []
for c, df in d.items():
    cost = (df["input_tokens"] * p_in + df["output_tokens"] * p_out) / 1e6
    rows.append({
        "condition": c,
        "refusals": int((df["refused"] == True).sum()),
        "parse_errors": int(df["parse_error"].notna().sum()),
        "mean_input_tokens": round(df["input_tokens"].mean()),
        "cost_per_question": round(cost.mean(), 5),
        "median_seconds": round(df["seconds"].median(), 1),
        "p90_seconds": round(df["seconds"].quantile(0.9), 1),
    })
print(pd.DataFrame(rows).to_string(index=False))

# 3. Agent behaviour
c = d["C"]
print("\n== Agent behaviour ==")
print(f"steps: mean {c['n_steps'].mean():.1f}, max {c['n_steps'].max()} | "
      f"searches: mean {c['n_searches'].mean():.1f} | calculations: mean {c['n_calcs'].mean():.1f} | "
      f"forced stops: {int(c['forced_stop'].sum())}")

# 4. Retrieval recall: was any evidence page among the pages the model saw?
def hit(pages_json, qid):
    return bool(set(json.loads(pages_json)) & evidence[qid])

rec = pd.DataFrame({
    "type": d["C"]["question_type"],
    "B_top10": [hit(d["B"].loc[q, "retrieved_pages"], q) for q in ids],
    "C_first_search": [hit(d["C"].loc[q, "first_search_pages"], q) for q in ids],
    "C_all_searches": [hit(d["C"].loc[q, "retrieved_pages"], q) for q in ids],
}, index=ids)
print("\n== Retrieval recall on dev (any evidence page seen) ==")
print(rec.drop(columns="type").mean().round(3).to_string())
by_type = rec.groupby("type").mean().round(3)
by_type["n"] = rec.groupby("type").size()
print(by_type.to_string())

# 5. Citations
print("\n== Citations ==")
for cond in "BC":
    df = d[cond]
    cites_evidence = sum(bool(set(json.loads(df.loc[q, "pages"])) & evidence[q]) for q in ids)
    only_given = sum(set(json.loads(df.loc[q, "pages"])) <= set(json.loads(df.loc[q, "retrieved_pages"]))
                     for q in ids)
    print(f"{cond}: cites an evidence page {cites_evidence}/{len(ids)}; "
          f"cites only pages it was given {only_given}/{len(ids)}")