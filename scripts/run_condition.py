"""Run one condition on dev or test.

Usage: python scripts/run_condition.py A dev
"""
import json
import sys
from pathlib import Path

import pandas as pd

from filing_qa.agent import answer_question
from filing_qa.data import load_config, load_questions
from filing_qa.index import Retriever
from filing_qa.llm import TRACE_DIR

condition, split_name = sys.argv[1], sys.argv[2]
cfg = load_config()
questions = load_questions(cfg)
ids = json.loads(Path(cfg["paths"]["split"]).read_text())[split_name]
qs = questions[questions["financebench_id"].isin(ids)]

retriever = None
if condition == "B":
    retriever = Retriever(cfg, cfg["retrieval"]["max_tokens"], cfg["retrieval"]["use_prefix"])

# Start a fresh trace for this run; cached calls are logged again with cached=true.
(TRACE_DIR / f"{condition}_{split_name}.jsonl").unlink(missing_ok=True)

rows = []
for i, q in enumerate(qs.itertuples(), start=1):
    row = answer_question(cfg, condition, q, split_name, retriever)
    rows.append(row)
    print(f"[{i}/{len(qs)}] {q.financebench_id}: refused={row['refused']}, "
          f"value={row['value']} {row['unit']}", flush=True)

df = pd.DataFrame(rows)
out = Path("results") / f"answers_{condition}_{split_name}.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)

cost = (df["input_tokens"].sum() * cfg["llm"]["price_input_per_mtok"]
        + df["output_tokens"].sum() * cfg["llm"]["price_output_per_mtok"]) / 1e6
print(f"\nsaved {out}")
print(f"parse errors: {df['parse_error'].notna().sum()}, refusals: {(df['refused'] == True).sum()}")
print(f"tokens in/out: {df['input_tokens'].sum()} / {df['output_tokens'].sum()}, cost if uncached: ${cost:.4f}")