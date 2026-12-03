"""Grade one condition's answers.

Usage: python scripts/grade.py C dev
"""
import sys
from pathlib import Path

import pandas as pd

from filing_qa.data import load_config, load_questions
from filing_qa.grading import grade_answer
from filing_qa.llm import TRACE_DIR

condition, split_name = sys.argv[1], sys.argv[2]
cfg = load_config()
questions = load_questions(cfg).set_index("financebench_id", drop=False)
answers = pd.read_csv(f"results/answers_{condition}_{split_name}.csv")

trace_file = f"judge_{condition}_{split_name}.jsonl"
(TRACE_DIR / trace_file).unlink(missing_ok=True)

rows = []
for row in answers.to_dict("records"):
    q = questions.loc[row["financebench_id"]]
    rows.append(grade_answer(cfg, q, row, trace_file=trace_file))

graded = pd.concat([answers, pd.DataFrame(rows)], axis=1)
graded["correct"] = graded["grade"] == "correct"
out = Path(f"results/graded_{condition}_{split_name}.csv")
graded.to_csv(out, index=False)

print(f"{condition} {split_name}: accuracy {graded['correct'].mean():.3f} "
      f"({graded['correct'].sum()}/{len(graded)})")
print(graded.groupby("question_type")["correct"].agg(["mean", "sum", "count"]).round(3).to_string())
print("\nmethod:", graded["method"].value_counts().to_dict())
print("grade:", graded["grade"].value_counts().to_dict())

# Numeric answers marked wrong, to check the conversion did what it should.
wrong = graded[(graded["method"] == "numeric") & ~graded["correct"]]
if len(wrong):
    print("\nnumeric answers graded incorrect:")
    print(wrong[["financebench_id", "value", "unit", "gold", "rel_error"]].to_string(index=False))
print(f"\nsaved {out}")